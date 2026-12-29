"""Local web API (spec §10, §7.7). W7.

Codes against `pec.runapi` only (never imports `pec.run`). The engine is injected:

    create_app(db_path, bootstrap_code=..., start_run=runapi.start_run, ...)

`resume` / `cancel` / ask-answer record state in SQLite (the source of truth) and then call an optional
hook. The engine (W5) is expected to poll the `runs.status` and `asks` rows; a hook can make it immediate.
New tables owned here: `idempotency_keys`.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import statistics
import threading
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from pec import runapi
from pec.store import connect

ALLOWED_HOSTS = {"127.0.0.1", "localhost"}
TERMINAL = {"done", "failed", "cancelled", "stopped_at_cap"}
ROLES = ("reader", "builder", "targets", "grader", "baseline")
CATEGORIES = {"A": "Text / multiple choice, code-scored", "B": "Model-graded text", "C": "Agent, no code tools",
              "D": "Image input", "E": "Audio input", "F": "Runs model-written code"}
RULES = [  # fallback when rules.yaml (W4) does not exist yet
    ("R1", "Code runs only in the sandbox", "block"), ("R2", "Network only through the allowlist", "block"),
    ("R3", "File writes only inside workdir/", "block"), ("R4", "Spend and token caps", "warn 80% / ask 100%"),
    ("R5", "No public actions", "block"), ("R6", "No known implementations (benchmark mode)", "block"),
    ("R7", "Only the run's own models", "block")]

_IDEM = ("CREATE TABLE IF NOT EXISTS idempotency_keys "
         "(key TEXT PRIMARY KEY, body_hash TEXT, run_id TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP)")


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


def _err(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


def default_static_dir() -> Path:
    return Path(__file__).parent / "web_dist"


def _badge(spec: str) -> str:
    """Spec §6.6.1."""
    prov, _, model = spec.partition(":")
    if prov in ("fake", "ollama") or (prov == "openrouter" and model.endswith(":free")):
        return "free"
    if prov in ("groq", "gemini"):
        return "free_if_no_billing"
    return "paid"


def validate_models(models: dict[str, Any]) -> dict[str, str]:
    """422 on an unknown role, bad `provider:model` string or unknown provider. Returns role -> str ("a,b" for targets)."""
    from pec.models import UnknownProvider, parse_model  # noqa: PLC0415
    out: dict[str, str] = {}
    for role, val in models.items():
        if role not in ROLES:
            raise ApiError(422, "invalid_model", f"unknown role {role!r}")
        specs = val if isinstance(val, list) else [val]
        if not specs or not all(isinstance(s, str) for s in specs):
            raise ApiError(422, "invalid_model", f"role {role!r}: expected a provider:model string")
        for s in specs:
            try:
                parse_model(s)
            except (ValueError, UnknownProvider) as e:
                raise ApiError(422, "invalid_model", str(e)) from None
        if role == "targets" and len(specs) < 2:
            raise ApiError(422, "invalid_model", "targets needs at least two models")
        out[role] = ",".join(specs)
    return out


def _valid_url(u: Any) -> bool:
    if not isinstance(u, str) or len(u) > 500:
        return False
    p = urlparse(u)
    return p.scheme in ("http", "https") and bool(p.hostname) and "." in p.hostname


def create_app(db_path: str | Path, *, bootstrap_code: str | None = None, token: str | None = None,
               start_run: Callable[[runapi.RunConfig, str], str] | None = None,
               on_resume: Callable[[str], None] | None = None, on_cancel: Callable[[str], None] | None = None,
               on_answer: Callable[[str, str, str, dict | None], None] | None = None,
               static_dir: str | Path | None = None, demos_dir: str | Path = "demos",
               entries_file: str | Path = "entries.yaml", rules_file: str | Path = "rules.yaml",
               ) -> FastAPI:
    db_path = str(db_path)
    # The engine (pec.run) keeps each run in <db dir>/<run_id>/; `<db dir>/runs/<run_id>/` is the older layout.
    db_dir = Path(db_path).resolve().parent

    def run_dir(run_id: str) -> Path:
        return db_dir / run_id if (db_dir / run_id).is_dir() else db_dir / "runs" / run_id

    st = {"code": bootstrap_code, "token": token or secrets.token_urlsafe(32), "lock": threading.Lock(), "idem_lock": threading.Lock()}
    connect(db_path).execute(_IDEM)
    app = FastAPI(title="pec", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.pec = st
    app.state.keys: dict[str, dict[str, str]] = {}  # run_id -> provider -> key. Memory only, never written (spec §6.5).

    def db() -> sqlite3.Connection:
        return connect(db_path)

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, e: ApiError):
        return _err(e.status, e.code, e.message)

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, e: RequestValidationError):
        return _err(422, "invalid_request", "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()))

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, e: StarletteHTTPException):
        return _err(e.status_code, "not_found" if e.status_code == 404 else "http_error", str(e.detail))

    @app.middleware("http")
    async def guard(request: Request, call_next):
        hh = request.headers.get("host") or ""
        host = hh.rsplit(":", 1)[0] if ":" in hh else hh
        if host not in ALLOWED_HOSTS:
            return _err(403, "bad_host", "Host must be 127.0.0.1 or localhost")
        path = request.url.path
        if path.startswith("/v1") and path != "/v1/session":
            sent = request.headers.get("x-pec-token", "")
            if not sent or not hmac.compare_digest(sent, st["token"]):
                return _err(401, "unauthorized", "missing or invalid X-PEC-Token")
        return await call_next(request)

    # ---- session -------------------------------------------------------------------------
    @app.post("/v1/session")
    async def session(request: Request):
        try:
            body = await request.json()
        except Exception:
            body = {}
        code = body.get("code") if isinstance(body, dict) else None
        with st["lock"]:
            ok = bool(st["code"]) and isinstance(code, str) and hmac.compare_digest(code, st["code"])
            if ok:
                st["code"] = None  # one-time
        if not ok:
            raise ApiError(403, "bad_code", "bootstrap code invalid or already used")
        return {"token": st["token"]}

    # ---- runs ----------------------------------------------------------------------------
    @app.post("/v1/runs")
    async def create_run(request: Request):
        try:
            body = await request.json()
        except Exception:
            raise ApiError(422, "invalid_request", "body must be JSON") from None
        if not isinstance(body, dict):
            raise ApiError(422, "invalid_request", "body must be an object")
        if not _valid_url(body.get("paper_url")):
            raise ApiError(422, "invalid_url", "paper_url must be an http(s) URL")
        models = body.get("models") or {}
        if not isinstance(models, dict):
            raise ApiError(422, "invalid_model", "models must be an object role -> provider:model")
        validate_models(models)
        budget = body.get("budget_usd", 0.0)
        if isinstance(budget, bool) or not isinstance(budget, (int, float)) or budget < 0:
            raise ApiError(422, "invalid_budget", "budget_usd must be a number >= 0")
        keys = body.pop("keys", None)
        cfg: dict[str, Any] = {"paper_url": body["paper_url"], "benchmark": bool(body.get("benchmark", False)),
                               "models": {r: (v if isinstance(v, str) else ",".join(v)) for r, v in models.items()},
                               "budget_usd": float(budget)}
        if body.get("entry"):
            cfg["entry"] = str(body["entry"])
        if isinstance(body.get("limit"), int) and body["limit"] > 0:
            cfg["limit"] = body["limit"]
        idem = request.headers.get("idempotency-key")
        h = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
        conn = db()

        def create() -> str:
            rid = (start_run or runapi.start_run)(cfg, db_path)  # type: ignore[arg-type]
            if isinstance(keys, dict):
                app.state.keys[rid] = {str(k): str(v) for k, v in keys.items()}
            return rid

        if idem and len(idem) > 200:
            raise ApiError(422, "invalid_request", "Idempotency-Key too long")

        def claim_and_create() -> tuple[str, bool]:
            c = db()  # worker thread: own connection. Lock makes claim + create atomic per process.
            with st["idem_lock"]:
                if idem:
                    row = c.execute("SELECT body_hash, run_id FROM idempotency_keys WHERE key=?", (idem,)).fetchone()
                    if row:
                        if row[0] != h:
                            raise ApiError(409, "idempotency_conflict", "Idempotency-Key reused with a different body")
                        return row[1], True
                rid_ = create()
                if idem:
                    c.execute("INSERT INTO idempotency_keys (key, body_hash, run_id) VALUES (?,?,?)", (idem, h, rid_))
                return rid_, False

        rid, replay = await asyncio.to_thread(claim_and_create)
        if replay:
            return JSONResponse(_run_row(conn, rid) | {"idempotent_replay": True}, status_code=200)
        return JSONResponse(_run_row(conn, rid), status_code=201)

    def _run_row(conn: sqlite3.Connection, rid: str) -> dict:
        r = conn.execute("SELECT run_id, paper_url, entry, config_json, status, budget_usd, spent_usd, reserved_usd,"
                         " spent_tokens_json, error, created_at FROM runs WHERE run_id=?", (rid,)).fetchone()
        if not r:
            raise ApiError(404, "run_not_found", f"no run {rid!r}")
        k = ["run_id", "paper_url", "entry", "config", "status", "budget_usd", "spent_usd", "reserved_usd",
             "spent_tokens", "error", "created_at"]
        d = dict(zip(k, r, strict=True))
        d["config"] = json.loads(d["config"] or "{}")
        d["spent_tokens"] = json.loads(d["spent_tokens"] or "{}")
        return d

    @app.get("/v1/runs")
    def list_runs(limit: int = 20, cursor: int | None = None):
        limit = max(1, min(limit, 100))
        conn = db()
        rows = conn.execute("SELECT rowid, run_id FROM runs WHERE (? IS NULL OR rowid < ?) ORDER BY rowid DESC LIMIT ?",
                            (cursor, cursor, limit + 1)).fetchall()
        more = len(rows) > limit
        rows = rows[:limit]
        return {"runs": [_run_row(conn, r[1]) for r in rows], "next_cursor": rows[-1][0] if more else None}

    @app.get("/v1/runs/{run_id}")
    def get_run(run_id: str):
        conn = db()
        d = _run_row(conn, run_id)
        d["stages"] = [dict(zip(("stage", "attempt", "status", "cost_usd", "tokens", "started_at", "ended_at"), r, strict=True))
                       for r in conn.execute("SELECT stage, attempt, status, cost_usd, tokens, started_at, ended_at"
                                             " FROM stages WHERE run_id=? ORDER BY started_at, stage, attempt", (run_id,))]
        d["asks"] = [dict(zip(("ask_id", "node", "rule_id", "summary", "args", "status", "decision", "created_at"), r, strict=True))
                     for r in conn.execute("SELECT ask_id, node, rule_id, summary, args_json, status, decision, created_at"
                                           " FROM asks WHERE run_id=? ORDER BY created_at, ask_id", (run_id,))]
        for a in d["asks"]:
            a["args"] = json.loads(a["args"] or "null")
        d["guard"] = [dict(zip(("ts", "agent", "tool", "rule_id", "decision", "reason"), r, strict=True))
                      for r in conn.execute("SELECT ts, agent, tool, rule_id, decision, reason FROM guard_log"
                                            " WHERE run_id=? AND decision!='allow' ORDER BY ts LIMIT 200", (run_id,))]
        d["has_package"] = (run_dir(run_id) / "package.zip").is_file()
        return d

    @app.get("/v1/runs/{run_id}/results")
    def results(run_id: str):
        conn = db()
        _run_row(conn, run_id)
        groups: dict[tuple, list[float]] = {}
        for side, task, model, run, score in conn.execute(
                "SELECT side, task, model, eval_run, score FROM scores WHERE run_id=?", (run_id,)):
            try:
                groups.setdefault((side, task, model, run), []).append(float(score))
            except (TypeError, ValueError):
                continue
        per: dict[tuple, list[float]] = {}
        for (side, task, model, _r), vals in groups.items():  # one mean per eval run, then mean ± SEM over runs
            per.setdefault((side, task, model), []).append(sum(vals) / len(vals))
        rows = []
        for (side, task, model), means in sorted(per.items()):
            sem = statistics.stdev(means) / len(means) ** 0.5 if len(means) > 1 else None
            rows.append({"side": side, "task": task, "model": model, "mean": sum(means) / len(means), "sem": sem, "runs": len(means)})
        extra: dict[str, Any] = {}
        jf = run_dir(run_id) / "judge.json"  # optional: {"reasons": [...], "missing_details": [...], "paper": {task: score}}
        if jf.is_file():
            try:
                extra = json.loads(jf.read_text())
            except ValueError:
                extra = {}
        reasons = extra.get("reasons") or ([extra["reason"]] if extra.get("reason") else [])  # engine writes one templated reason
        return {"scores": rows, "reasons": reasons, "missing_details": extra.get("missing_details", []),
                "paper": extra.get("paper", {})}

    # ---- events (SSE) --------------------------------------------------------------------
    @app.get("/v1/runs/{run_id}/events")
    async def events(run_id: str, request: Request, after: int | None = None):
        _run_row(db(), run_id)
        last = request.headers.get("last-event-id")
        try:
            seq = int(last) if last not in (None, "") else (after or 0)
        except ValueError:
            raise ApiError(422, "invalid_request", "Last-Event-ID must be an integer") from None

        async def gen():
            nonlocal seq
            idle = 0

            def poll(after: int):  # own connection per call: sqlite connections are thread-bound
                c = db()
                try:
                    st_ = c.execute("SELECT status FROM runs WHERE run_id=?", (run_id,)).fetchone()  # status first, then events
                    return runapi.events_after(c, run_id, after), (st_[0] if st_ else None)
                finally:
                    c.close()

            while not await request.is_disconnected():
                batch, status = await asyncio.to_thread(poll, seq)
                for ev in batch:
                    seq = ev["seq"]
                    yield f"id: {ev['seq']}\nevent: {ev['type']}\ndata: {json.dumps(ev)}\n\n"
                if batch:
                    idle = 0
                    continue
                if status in TERMINAL:
                    return
                idle += 1
                if idle % 20 == 0:
                    yield ": keepalive\n\n"
                await asyncio.sleep(0.25)

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    # ---- asks, resume, cancel ------------------------------------------------------------
    @app.post("/v1/runs/{run_id}/asks/{ask_id}")
    async def answer(run_id: str, ask_id: str, request: Request):
        try:
            body = await request.json()
        except Exception:
            body = None
        if not isinstance(body, dict) or body.get("decision") not in ("approve", "deny", "edit"):
            raise ApiError(422, "invalid_request", "decision must be approve, deny or edit")
        decision, edited = body["decision"], body.get("args")
        if decision == "edit" and not isinstance(edited, dict):
            raise ApiError(422, "invalid_request", "edit needs an args object")
        conn = db()
        row = conn.execute("SELECT status FROM asks WHERE ask_id=? AND run_id=?", (ask_id, run_id)).fetchone()
        if not row:
            raise ApiError(404, "ask_not_found", "no such ask for this run")
        with conn:  # atomic: only one answer can flip pending -> answered
            n = conn.execute("UPDATE asks SET status='answered', decision=?, edited_args_json=?, answered_at=CURRENT_TIMESTAMP"
                             " WHERE ask_id=? AND run_id=? AND status='pending'",
                             (decision, json.dumps(edited) if edited is not None else None, ask_id, run_id)).rowcount
        if n == 0:
            raise ApiError(409, "already_answered", "this ask was already answered")
        runapi.emit(conn, run_id, "ask", {"ask_id": ask_id, "status": "answered", "decision": decision})
        if on_answer:
            await asyncio.to_thread(on_answer, run_id, ask_id, decision, edited)
        return {"ask_id": ask_id, "status": "answered", "decision": decision}

    @app.post("/v1/runs/{run_id}/resume")
    async def resume(run_id: str):
        conn = db()
        status = _run_row(conn, run_id)["status"]
        if status in ("running", "queued", "done", "cancelled", "failed"):
            return {"run_id": run_id, "status": status, "noop": True}
        # interrupted / waiting_for_approval / stopped_at_cap: ask the engine to continue.
        # shortcut: keys are not re-prompted here; after a server restart the UI re-posts them via /v1/runs/{id}/keys.
        if on_resume:
            await asyncio.to_thread(on_resume, run_id)
        else:
            with conn:
                conn.execute("UPDATE runs SET status='queued' WHERE run_id=? AND status=?", (run_id, status))
            runapi.emit(conn, run_id, "run_status", {"status": "queued", "reason": "resume requested"})
        return {"run_id": run_id, "status": _run_row(conn, run_id)["status"], "noop": False,
                "needs_keys": run_id not in app.state.keys}

    @app.post("/v1/runs/{run_id}/keys")
    async def put_keys(run_id: str, request: Request):
        _run_row(db(), run_id)
        body = await request.json()
        if not isinstance(body, dict):
            raise ApiError(422, "invalid_request", "body must be provider -> key")
        app.state.keys.setdefault(run_id, {}).update({str(k): str(v) for k, v in body.items()})
        return {"providers": sorted(app.state.keys[run_id])}  # never echo the keys

    @app.post("/v1/runs/{run_id}/cancel")
    async def cancel(run_id: str):
        conn = db()
        status = _run_row(conn, run_id)["status"]
        if status in TERMINAL:
            return {"run_id": run_id, "status": status, "noop": True}
        if on_cancel:
            await asyncio.to_thread(on_cancel, run_id)
        with conn:
            conn.execute("UPDATE runs SET status='cancelled' WHERE run_id=? AND status NOT IN ('done','failed','cancelled','stopped_at_cap')",
                         (run_id,))
        runapi.emit(conn, run_id, "run_status", {"status": "cancelled"})
        return {"run_id": run_id, "status": "cancelled", "noop": False}

    @app.get("/v1/runs/{run_id}/package")
    def package(run_id: str):
        _run_row(db(), run_id)
        f = run_dir(run_id) / "package.zip"
        if not f.is_file():
            raise ApiError(404, "no_package", "package not built yet")
        return FileResponse(f, media_type="application/zip", filename=f"{run_id}-package.zip")

    # ---- demo, health, models, rules, coverage -------------------------------------------
    @app.get("/v1/demo")
    def demo_list():
        names = set()
        for d in _demo_dirs():
            names |= {p.stem for p in d.glob("*.json")}
        return {"demos": sorted(names)}

    def _demo_dirs() -> list[Path]:
        sd = Path(static_dir) if static_dir else default_static_dir()
        return [d for d in (Path(demos_dir), sd / "demos") if d.is_dir()]

    @app.get("/v1/demo/{name}")
    def demo(name: str):
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", name) or ".." in name:
            raise ApiError(404, "demo_not_found", "no such demo")
        for d in _demo_dirs():
            f = d / f"{name}.json"
            if f.is_file():
                return JSONResponse(json.loads(f.read_text()))
        raise ApiError(404, "demo_not_found", "no such demo")

    @app.get("/v1/health")
    async def health():
        out: dict[str, Any] = {}
        try:
            db().execute("SELECT 1").fetchone()
            out["db"] = {"ok": True}
        except Exception as e:  # noqa: BLE001
            out["db"] = {"ok": False, "error": str(e)}
        out["ollama"] = await asyncio.to_thread(_probe, "http://127.0.0.1:11434/api/tags")
        out["docker"] = {"ok": _any_exists("/var/run/docker.sock", str(Path.home() / ".docker/run/docker.sock"))}
        out["proxy"] = {"ok": None, "note": "reported by the run engine"}
        return out

    @app.get("/v1/models")
    def models_list():
        from pec.models import FREE_DEFAULTS, PROVIDERS  # noqa: PLC0415
        roles = []
        for r in ROLES:
            v = FREE_DEFAULTS.get(r, FREE_DEFAULTS["builder"])
            specs = v if isinstance(v, list) else [v]
            roles.append({"role": r, "default": specs, "badges": [_badge(s) for s in specs]})
        return {"roles": roles, "providers": sorted(PROVIDERS)}

    @app.post("/v1/models/test")
    async def models_test(request: Request):
        body = await request.json()
        spec = body.get("model") if isinstance(body, dict) else None
        if not isinstance(spec, str):
            raise ApiError(422, "invalid_model", "model must be a string")
        validate_models({"builder": spec})
        prov, _, model = spec.partition(":")
        res: dict[str, Any] = {"model": spec, "badge": _badge(spec), "format_ok": True}
        if prov == "ollama":  # only local, no-cost probe; hosted providers are tested by `pec models check`
            info = await asyncio.to_thread(_probe, "http://127.0.0.1:11434/api/tags", True)
            res["reachable"] = info["ok"]
            res["pulled"] = model in info.get("models", [])
        else:
            res["reachable"] = None
        return res

    @app.get("/v1/rules")
    def rules():
        counts: dict[str, dict[str, int]] = {}
        for rid, dec, n in db().execute("SELECT rule_id, decision, COUNT(*) FROM guard_log GROUP BY rule_id, decision"):
            counts.setdefault(rid, {})[dec] = n
        rf = Path(rules_file)
        if rf.is_file():
            data = yaml.safe_load(rf.read_text()) or {}
            items = data.get("rules", data) if isinstance(data, dict) else data
            listed = [{"id": str(x.get("id", "")), "rule": str(x.get("rule") or x.get("name") or x.get("description") or ""),
                       "on_break": str(x.get("on_break") or x.get("action") or "")} for x in items if isinstance(x, dict)]
            source = str(rf)
        else:
            listed = [{"id": i, "rule": r, "on_break": o} for i, r, o in RULES]
            source = "built-in (rules.yaml not present)"
        for x in listed:
            x["fired"] = counts.get(x["id"], {})
            x["fired_total"] = sum(x["fired"].values())
        return {"source": source, "rules": listed}

    @app.get("/v1/coverage")
    def coverage():
        ef = Path(entries_file)
        entries = yaml.safe_load(ef.read_text()) if ef.is_file() else []
        conn = db()
        checks = {r[0]: r[1:] for r in conn.execute("SELECT entry, scan_category, static_status, reason FROM register_checks")}
        latest: dict[str, tuple] = {}
        for rid, entry, status in conn.execute("SELECT run_id, entry, status FROM runs WHERE entry IS NOT NULL ORDER BY rowid"):
            latest[entry] = (rid, status)
        out = []
        for e in entries:
            name = e["entry"]
            chk = checks.get(name, (None, None, None))
            item = {"entry": name, "category": chk[0], "static_status": chk[1], "static_reason": chk[2],
                    "run_id": None, "status": None, "covered": False, "failed_step": None}
            if name in latest:
                rid, status = latest[name]
                item["run_id"], item["status"] = rid, status
                # run_status events carry {"covered": bool, "reason": str} when the engine finishes an entry
                for ev in runapi.events_after(conn, rid, 0):
                    if ev["type"] == "run_status" and "covered" in ev["payload"]:
                        item["covered"] = bool(ev["payload"]["covered"])
                        item["failed_step"] = ev["payload"].get("reason")
                if status in ("failed", "stopped_at_cap") and not item["failed_step"]:
                    item["failed_step"] = status
            out.append(item)
        cats: dict[str, dict] = {}
        for it in out:
            c = cats.setdefault(it["category"] or "?", {"category": it["category"] or "?", "total": 0, "covered": 0,
                                                       "label": CATEGORIES.get(it["category"] or "", "Not yet classified")})
            c["total"] += 1
            c["covered"] += int(it["covered"])
        return {"total": len(out), "covered": sum(it["covered"] for it in out),
                "categories": sorted(cats.values(), key=lambda c: c["category"]), "entries": out}

    # ---- static UI (no token; no secrets inside) ------------------------------------------
    sd = Path(static_dir) if static_dir else default_static_dir()
    if (sd / "index.html").is_file():
        app.mount("/", StaticFiles(directory=sd, html=True), name="ui")
    else:
        @app.get("/")
        def no_ui():
            return JSONResponse({"error": {"code": "no_ui", "message": "UI bundle not built: cd web && npm run build"}},
                                status_code=404)
    return app


def _any_exists(*paths: str) -> bool:
    for p in paths:
        try:
            if Path(p).exists():
                return True
        except OSError:
            continue
    return False


def _probe(url: str, names: bool = False) -> dict:
    try:
        with urllib.request.urlopen(url, timeout=1.5) as r:  # noqa: S310 - fixed loopback URL
            data = json.loads(r.read())
        out: dict[str, Any] = {"ok": True}
        if names:
            out["models"] = [m["name"] for m in data.get("models", [])]
        return out
    except Exception:  # noqa: BLE001
        return {"ok": False}
