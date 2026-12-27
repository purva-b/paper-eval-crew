"""R4 spend and token caps: reserve-then-reconcile on the one SQLite file (spec §6.6, §7.3 R4, §7.5).

Only the host process opens SQLite. The proxy sidecar reaches this module through the internal
listener (`pec.internal_api`). Every operation opens its own connection and runs in one
`BEGIN IMMEDIATE` transaction, so two threads (or two processes) cannot both pass the cap check.

Config lives in `runs.config_json`:
    {"token_cap": int,                     # run-wide token cap, free or paid (default DEFAULT_TOKEN_CAP)
     "role_token_caps": {"builder": int},  # per role; required for a paid model with no known price
     "models": [...]}                      # not read here (R7 uses r7_allowed)
and the dollar cap is `runs.budget_usd` (default 0: a priced paid model is refused).
"""

from __future__ import annotations

import fnmatch
import json
import math
import uuid
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

from pec.store import connect

ROOT = Path(__file__).resolve().parents[2]
PRICES_PATH = ROOT / "prices.json"
FREE_PATH = ROOT / "free_models.yaml"
DEFAULT_TOKEN_CAP = 2_000_000   # shortcut: placeholder until day-4 per-role data exists (spec §6.6.4 MEASURE THIS)
DEFAULT_MAX_TOKENS = 4096       # used (and injected by the proxy) when a call sets none
WARN_AT = 0.8


def estimate_input_tokens(text: str) -> int:
    """Characters / 4 plus 20% (spec §6.6.4) when no provider tokenizer is available."""
    return math.ceil(len(text) / 4 * 1.2)


class FreeModels:
    def __init__(self, entries: list[dict]):
        self.entries = entries

    @classmethod
    def load(cls, path: str | Path = FREE_PATH) -> FreeModels:
        return cls(yaml.safe_load(Path(path).read_text())["entries"])

    def kind(self, provider: str, model: str) -> str | None:
        """'guaranteed', 'free_if_no_billing', or None (= paid; when unsure it is paid)."""
        for e in self.entries:
            if e["provider"] == provider and fnmatch.fnmatchcase(model, e["model"]):
                return e["kind"]
        return None

    def is_free(self, provider: str, model: str) -> bool:
        return self.kind(provider, model) is not None

    def exact_ids(self) -> set[str]:
        return {f"{e['provider']}:{e['model']}" for e in self.entries if not any(c in e["model"] for c in "*?[")}


class Prices:
    """Pinned LiteLLM list. Never fetched at run time."""

    def __init__(self, table: dict):
        self.table = table

    @classmethod
    def load(cls, path: str | Path = PRICES_PATH) -> Prices:
        return cls(json.loads(Path(path).read_text()))

    @property
    def source(self) -> dict:
        return self.table.get("_source", {})

    def lookup(self, provider: str, model: str) -> tuple[float, float] | None:
        """(input $/token, output $/token) or None when unknown."""
        bare = model.split("/")[-1] if provider == "openrouter" else model
        for key in (model, f"{provider}/{model}", f"{provider}/{bare}", bare):
            e = self.table.get(key)
            if isinstance(e, dict) and "input_cost_per_token" in e and "output_cost_per_token" in e:
                return float(e["input_cost_per_token"]), float(e["output_cost_per_token"])
        return None


@lru_cache(maxsize=1)
def default_prices() -> Prices:
    return Prices.load()


@lru_cache(maxsize=1)
def default_free() -> FreeModels:
    return FreeModels.load()


def r7_allowed(spec: str, run_models: list[str] | set[str], free: FreeModels | None = None) -> bool:
    """R7: the model must be one this run named, or an exact free default from free_models.yaml."""
    free = free or default_free()
    return spec in set(run_models) or spec in free.exact_ids()


@dataclass
class ReserveResult:
    ok: bool
    status: int = 200
    code: str = ""
    reason: str = ""
    reservation_id: str = ""
    warn: str = ""
    est_usd: float = 0.0
    est_tokens: int = 0
    priced: bool = True

    def to_json(self) -> dict:
        return self.__dict__.copy()


@dataclass
class _Caps:
    budget_usd: float
    token_cap: int | None
    role_caps: dict = field(default_factory=dict)


class Budget:
    def __init__(self, db_path: str | Path, prices: Prices | None = None, free: FreeModels | None = None):
        self.db_path = str(db_path)
        self.prices = prices or default_prices()
        self.free = free or default_free()

    # -- pricing -----------------------------------------------------------------------------
    def price(self, provider: str, model: str) -> tuple[float, float] | None:
        """(in, out) $/token. Free entries are 0 even if LiteLLM has a paid price (§6.6.3). None = unknown."""
        if self.free.is_free(provider, model):
            return 0.0, 0.0
        return self.prices.lookup(provider, model)

    def cost(self, provider: str, model: str, input_tokens: int, output_tokens: int) -> float | None:
        p = self.price(provider, model)
        return None if p is None else input_tokens * p[0] + output_tokens * p[1]

    # -- reserve -----------------------------------------------------------------------------
    def reserve(self, run_id: str, role: str, provider: str, model: str, input_tokens: int,
                max_tokens: int | None) -> ReserveResult:
        max_tokens = max_tokens or DEFAULT_MAX_TOKENS
        est_tokens = int(input_tokens) + int(max_tokens)
        price = self.price(provider, model)
        est_usd = 0.0 if price is None else input_tokens * price[0] + max_tokens * price[1]
        db = connect(self.db_path)
        try:
            db.execute("BEGIN IMMEDIATE")
            try:
                res = self._reserve_tx(db, run_id, role, provider, model, price, est_usd, est_tokens)
                db.execute("COMMIT")
                return res
            except BaseException:
                db.execute("ROLLBACK")
                raise
        finally:
            db.close()

    def _reserve_tx(self, db, run_id, role, provider, model, price, est_usd, est_tokens) -> ReserveResult:
        row = db.execute("SELECT budget_usd, spent_usd, spent_tokens_json, config_json FROM runs WHERE run_id=?",
                         (run_id,)).fetchone()
        base = dict(est_usd=est_usd, est_tokens=est_tokens, priced=price is not None)
        if row is None:
            return ReserveResult(False, 404, "unknown_run", f"no run {run_id}", **base)
        budget_usd, spent_usd, spent_json, cfg_json = row
        cfg = json.loads(cfg_json or "{}")
        spent_t = json.loads(spent_json or "{}")
        total_spent_t = int(spent_t.get("total", 0))
        role_spent_t = int(spent_t.get("roles", {}).get(role, 0))
        res_usd, res_tok = db.execute(
            "SELECT COALESCE(SUM(est_usd),0), COALESCE(SUM(est_tokens),0) FROM reservations WHERE run_id=? AND open=1",
            (run_id,)).fetchone()
        role_res_tok = db.execute(
            "SELECT COALESCE(SUM(est_tokens),0) FROM reservations WHERE run_id=? AND open=1 AND role=?",
            (run_id, role)).fetchone()[0]
        role_caps = cfg.get("role_token_caps", {})
        role_cap = role_caps.get(role)
        run_cap = cfg.get("token_cap")
        if price is None and role_cap is None and run_cap is None:
            self._event(db, run_id, "budget_ask", {"kind": "tokens", "role": role, "model": f"{provider}:{model}",
                                                   "reason": "unknown_price_needs_token_cap"},
                        once_key=("kind", "role", "reason"))
            return ReserveResult(False, 402, "cap_reached", "unknown_price_needs_token_cap", **base)
        if run_cap is None:
            run_cap = DEFAULT_TOKEN_CAP
        checks: list[tuple[str, float, float, float]] = []   # kind, used, estimate, cap
        if price is not None and est_usd > 0:
            checks.append(("usd", (spent_usd or 0.0) + res_usd, est_usd, budget_usd or 0.0))
        checks.append(("tokens", total_spent_t + res_tok, est_tokens, run_cap))
        if role_cap is not None:
            checks.append((f"role_tokens:{role}", role_spent_t + role_res_tok, est_tokens, role_cap))
        warn = ""
        for kind, used, est, cap in checks:
            if used + est > cap + 1e-12:
                self._event(db, run_id, "budget_ask", {"kind": kind, "used": used, "estimate": est, "cap": cap,
                                                       "role": role, "model": f"{provider}:{model}"},
                            once_key=("kind", "cap", "role"))
                return ReserveResult(False, 402, "cap_reached", f"{kind} cap {cap} reached (used {used}, "
                                     f"call needs {est})", **base)
        for kind, used, est, cap in checks:
            if cap and (used + est) / cap >= WARN_AT:
                warn = f"{kind} at {round(100 * (used + est) / cap)}% of cap {cap}"
                self._event(db, run_id, "budget_warn", {"kind": kind, "cap": cap, "pct": round(100 * (used + est) / cap)},
                            once_key=("kind", "cap"))
        rid = uuid.uuid4().hex
        db.execute("INSERT INTO reservations (reservation_id, run_id, role, model, est_usd, est_tokens, open)"
                   " VALUES (?,?,?,?,?,?,1)", (rid, run_id, role, f"{provider}:{model}", est_usd, est_tokens))
        db.execute("UPDATE runs SET reserved_usd=? WHERE run_id=?", (res_usd + est_usd, run_id))
        return ReserveResult(True, 200, reservation_id=rid, warn=warn, **base)

    # -- reconcile ---------------------------------------------------------------------------
    def reconcile(self, reservation_id: str, input_tokens: int | None = None, output_tokens: int | None = None,
                  failed: bool = False) -> dict:
        """Close a reservation. `failed` (no completed call) releases it at 0. No usage on a completed call
        closes it at the estimate. Closing twice is a no-op."""
        db = connect(self.db_path)
        try:
            db.execute("BEGIN IMMEDIATE")
            try:
                out = self._close(db, reservation_id, input_tokens, output_tokens, failed)
                db.execute("COMMIT")
                return out
            except BaseException:
                db.execute("ROLLBACK")
                raise
        finally:
            db.close()

    def _close(self, db, reservation_id, input_tokens, output_tokens, failed) -> dict:
        r = db.execute("SELECT run_id, role, model, est_usd, est_tokens, open FROM reservations WHERE reservation_id=?",
                       (reservation_id,)).fetchone()
        if r is None:
            return {"closed": False, "reason": "unknown_reservation"}
        run_id, role, spec, est_usd, est_tokens, is_open = r
        if not is_open:
            return {"closed": False, "reason": "already_closed"}
        provider, _, model = spec.partition(":")
        if failed:
            real_usd, real_tok = 0.0, 0
        elif input_tokens is None or output_tokens is None:
            real_usd, real_tok = est_usd, est_tokens
        else:
            real_tok = int(input_tokens) + int(output_tokens)
            c = self.cost(provider, model, int(input_tokens), int(output_tokens))
            real_usd = 0.0 if c is None else c
        db.execute("UPDATE reservations SET open=0, real_usd=?, real_tokens=?, closed_at=CURRENT_TIMESTAMP"
                   " WHERE reservation_id=?", (real_usd, real_tok, reservation_id))
        self._add_spent(db, run_id, role, real_usd, real_tok)
        return {"closed": True, "real_usd": real_usd, "real_tokens": real_tok}

    def _add_spent(self, db, run_id, role, usd, tokens) -> None:
        spent_json = db.execute("SELECT spent_tokens_json FROM runs WHERE run_id=?", (run_id,)).fetchone()[0]
        st = json.loads(spent_json or "{}")
        st["total"] = int(st.get("total", 0)) + tokens
        roles = st.setdefault("roles", {})
        roles[role] = int(roles.get(role, 0)) + tokens
        db.execute("UPDATE runs SET spent_usd=COALESCE(spent_usd,0)+?, spent_tokens_json=?,"
                   " reserved_usd=(SELECT COALESCE(SUM(est_usd),0) FROM reservations WHERE run_id=? AND open=1)"
                   " WHERE run_id=?", (usd, json.dumps(st), run_id, run_id))

    # -- crash recovery ----------------------------------------------------------------------
    def recover(self, run_id: str | None = None, in_flight: set[str] | frozenset[str] = frozenset()) -> int:
        """After a crash: close every open reservation whose call is not in flight, at its reserved estimate
        (est_usd is 0 for free models, so they count 0 dollars; tokens count at the estimate for all, since the
        token cap is the control for free models). Then recompute reserved_usd from the open rows."""
        db = connect(self.db_path)
        try:
            db.execute("BEGIN IMMEDIATE")
            try:
                q = "SELECT reservation_id FROM reservations WHERE open=1"
                args: tuple = ()
                if run_id:
                    q += " AND run_id=?"
                    args = (run_id,)
                ids = [r[0] for r in db.execute(q, args).fetchall() if r[0] not in in_flight]
                for rid in ids:
                    self._close(db, rid, None, None, False)
                runs = [run_id] if run_id else [r[0] for r in db.execute("SELECT run_id FROM runs").fetchall()]
                for rn in runs:
                    db.execute("UPDATE runs SET reserved_usd=(SELECT COALESCE(SUM(est_usd),0) FROM reservations"
                               " WHERE run_id=? AND open=1) WHERE run_id=?", (rn, rn))
                db.execute("COMMIT")
                return len(ids)
            except BaseException:
                db.execute("ROLLBACK")
                raise
        finally:
            db.close()

    # -- user approval -----------------------------------------------------------------------
    def raise_cap(self, run_id: str, *, budget_usd: float | None = None, token_cap: int | None = None,
                  role: str | None = None, role_token_cap: int | None = None) -> None:
        """Apply an approved increase (the answer to a cap_reached ask)."""
        db = connect(self.db_path)
        try:
            db.execute("BEGIN IMMEDIATE")
            cfg = json.loads(db.execute("SELECT config_json FROM runs WHERE run_id=?", (run_id,)).fetchone()[0] or "{}")
            if token_cap is not None:
                cfg["token_cap"] = token_cap
            if role is not None and role_token_cap is not None:
                cfg.setdefault("role_token_caps", {})[role] = role_token_cap
            db.execute("UPDATE runs SET config_json=? WHERE run_id=?", (json.dumps(cfg), run_id))
            if budget_usd is not None:
                db.execute("UPDATE runs SET budget_usd=? WHERE run_id=?", (budget_usd, run_id))
            db.execute("COMMIT")
        finally:
            db.close()

    def totals(self, run_id: str) -> dict:
        db = connect(self.db_path)
        try:
            spent_usd, reserved_usd, st = db.execute(
                "SELECT spent_usd, reserved_usd, spent_tokens_json FROM runs WHERE run_id=?", (run_id,)).fetchone()
            open_tok = db.execute("SELECT COALESCE(SUM(est_tokens),0) FROM reservations WHERE run_id=? AND open=1",
                                  (run_id,)).fetchone()[0]
            return {"spent_usd": spent_usd or 0.0, "reserved_usd": reserved_usd or 0.0,
                    "reserved_tokens": open_tok, "spent_tokens": json.loads(st or "{}")}
        finally:
            db.close()

    # -- events ------------------------------------------------------------------------------
    @staticmethod
    def _event(db, run_id: str, etype: str, payload: dict, once_key: tuple[str, ...] = ()) -> None:
        if once_key:
            for (p,) in db.execute("SELECT payload_json FROM events WHERE run_id=? AND type=?", (run_id, etype)):
                old = json.loads(p)
                if all(old.get(k) == payload.get(k) for k in once_key):
                    return
        seq = db.execute("SELECT COALESCE(MAX(seq),0)+1 FROM events WHERE run_id=?", (run_id,)).fetchone()[0]
        db.execute("INSERT INTO events (run_id, seq, type, payload_json) VALUES (?,?,?,?)",
                   (run_id, seq, etype, json.dumps(payload)))
