"""Unattended batch runner (spec §11.9, §11.10).

Codes against `pec.runapi.run_entry` (looked up at call time, so tests pass a
fake). State lives in `batch_entries` (frozen store) plus three tables created
here: `batch_results`, `batch_decisions`, `batch_providers`.
"""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
import uuid
from collections.abc import Callable
from pathlib import Path

import yaml

from pec import runapi
from pec.laptop import Env, in_window, next_window_start, parse_between

EXTRA_SCHEMA = """
CREATE TABLE IF NOT EXISTS batch_results (
  batch_id TEXT, entry TEXT, run_status TEXT, covered INTEGER, parity TEXT, calls INTEGER, seconds REAL,
  PRIMARY KEY (batch_id, entry));
CREATE TABLE IF NOT EXISTS batch_decisions (
  batch_id TEXT, seq INTEGER, ts TEXT, entry TEXT, kind TEXT, action TEXT, detail TEXT,
  PRIMARY KEY (batch_id, seq));
CREATE TABLE IF NOT EXISTS batch_providers (
  batch_id TEXT, provider TEXT, reset_at TEXT, PRIMARY KEY (batch_id, provider));
"""

# §11.9 as data: situation -> automatic action.
POLICY: dict[str, str] = {
    "cap_100": "stop_entry",            # entry marked "stopped at cap", go to next
    "probe_confirm": "accept_if_under_cap",
    "guard_ask": "deny",                # logged, agent gets the reason
    "category_tie": "model_tiebreak",
    "scraped_scores": "score_check",
    "pdf_text_empty": "no_usable_paper_text",
    "daily_cap": "provider_exhausted_until_reset",
    "service_down": "retry_then_halt",
    "restart": "resume_from_batch_entries",
}


def unattended_policy(kind: str, **ctx) -> dict:
    """The automatic decision for one §11.9 situation. W5 may call this from the run engine."""
    action = POLICY[kind]
    if kind == "probe_confirm":
        est, cap = ctx["estimate_usd"], ctx["cap_usd"]
        action = "accept" if est <= cap else "stop_entry"
    return {"kind": kind, "action": action}


class ServiceDown(Exception):
    def __init__(self, service: str):
        super().__init__(service)
        self.service = service


class _Halt(Exception):
    pass


class ProviderExhausted(Exception):
    def __init__(self, provider: str, reset_at: dt.datetime):
        super().__init__(provider)
        self.provider, self.reset_at = provider, reset_at


def _ensure(db: sqlite3.Connection) -> None:
    db.executescript(EXTRA_SCHEMA)


def _now_s(env: Env) -> str:
    return env.now().isoformat(timespec="seconds")


def decide(db: sqlite3.Connection, env: Env, batch_id: str, entry: str | None, kind: str, action: str,
           detail: str = "") -> None:
    with db:
        seq = db.execute("SELECT COALESCE(MAX(seq),0)+1 FROM batch_decisions WHERE batch_id=?", (batch_id,)).fetchone()[0]
        db.execute("INSERT INTO batch_decisions VALUES (?,?,?,?,?,?,?)",
                   (batch_id, seq, _now_s(env), entry, kind, action, detail))


# ---------------------------------------------------------------- creating and loading

def load_entries(path: str | Path, only: list[str] | None = None) -> list[dict]:
    raw = yaml.safe_load(Path(path).read_text()) or []
    if isinstance(raw, dict):
        raw = raw.get("entries", [])
    entries = [e if isinstance(e, dict) else {"entry": str(e)} for e in raw]
    for e in entries:
        if "entry" not in e:
            raise ValueError(f"entry without a name in {path}: {e}")
    if only:
        missing = set(only) - {e["entry"] for e in entries}
        if missing:
            raise ValueError(f"not in {path}: {sorted(missing)}")
        entries = [e for e in entries if e["entry"] in only]
    return entries


def create_batch(db: sqlite3.Connection, entries_file: str | Path, only: list[str] | None = None,
                 models: dict[str, str] | None = None, limit: int | None = None, batch_id: str | None = None) -> str:
    _ensure(db)
    entries = load_entries(entries_file, only)
    batch_id = batch_id or "b-" + uuid.uuid4().hex[:8]
    with db:
        db.execute("INSERT INTO batches (batch_id, entries_file, status) VALUES (?,?,'queued')",
                   (batch_id, str(Path(entries_file).resolve())))
        for e in entries:
            db.execute("INSERT INTO batch_entries (batch_id, entry, status) VALUES (?,?,'pending')",
                       (batch_id, e["entry"]))
    # per-batch overrides are stored beside the entries file content so --resume needs only the id
    meta = {"models": models or {}, "limit": limit, "entries": {e["entry"]: e for e in entries}}
    with db:
        db.execute("CREATE TABLE IF NOT EXISTS batch_meta (batch_id TEXT PRIMARY KEY, json TEXT)")
        db.execute("INSERT OR REPLACE INTO batch_meta VALUES (?,?)", (batch_id, json.dumps(meta)))
    return batch_id


def _meta(db: sqlite3.Connection, batch_id: str) -> dict:
    row = db.execute("SELECT json FROM batch_meta WHERE batch_id=?", (batch_id,)).fetchone()
    if not row:
        raise KeyError(f"unknown batch {batch_id}")
    return json.loads(row[0])


def entry_config(meta: dict, entry: str) -> runapi.RunConfig:
    e = meta["entries"][entry]
    models = {**meta.get("models", {}), **(e.get("models") or {})}
    cfg: runapi.RunConfig = {"paper_url": e.get("arxiv") or e.get("paper_url") or "", "entry": entry,
                             "benchmark": True, "models": models, "unattended": True,
                             "budget_usd": float(e.get("budget_usd", 0.0))}
    limit = e.get("limit", meta.get("limit"))
    if limit:
        cfg["limit"] = int(limit)
    return cfg


def providers_of(cfg: runapi.RunConfig) -> set[str]:
    return {v.split(":", 1)[0] for v in cfg["models"].values()} or {"ollama"}


def _set_batch(db: sqlite3.Connection, batch_id: str, status: str) -> None:
    with db:
        db.execute("UPDATE batches SET status=? WHERE batch_id=?", (status, batch_id))


def batch_status(db: sqlite3.Connection, batch_id: str) -> str:
    return db.execute("SELECT status FROM batches WHERE batch_id=?", (batch_id,)).fetchone()[0]


# ---------------------------------------------------------------- the loop

def run_batch(db_path: str, batch_id: str, *, env: Env | None = None,
              run_entry: Callable[[runapi.RunConfig, str], runapi.EntryResult] | None = None,
              max_hours: float | None = None, between: str | None = None,
              on_status: Callable[[str], None] = lambda s: None) -> str:
    """Run (or resume) a batch. Returns the final batch status:
    done | halted | time_limit. Killing the process leaves 'running' entries, which resume re-queues."""
    from pec.store import connect  # noqa: PLC0415
    env = env or Env()
    db = connect(db_path)
    _ensure(db)
    meta = _meta(db, batch_id)
    window = parse_between(between) if between else None
    start = env.now()
    deadline = start + dt.timedelta(hours=max_hours) if max_hours is not None else None

    def sleep_until(t: dt.datetime) -> None:
        env.sleep(max((t - env.now()).total_seconds(), 0.0))

    def out_of_time() -> bool:
        return deadline is not None and env.now() >= deadline

    stale = db.execute("SELECT entry FROM batch_entries WHERE batch_id=? AND status='running'", (batch_id,)).fetchall()
    for (e,) in stale:
        with db:
            db.execute("UPDATE batch_entries SET status='pending' WHERE batch_id=? AND entry=?", (batch_id, e))
        decide(db, env, batch_id, e, "restart", POLICY["restart"], "entry was running when the process stopped; run again")
    prior = batch_status(db, batch_id)
    if prior in ("halted", "time_limit", "paused_battery", "paused_disk", "running"):
        decide(db, env, batch_id, None, "restart", POLICY["restart"], f"batch was {prior}")

    _set_batch(db, batch_id, "running")
    with env.wake_lock(), _Nice(env):
        while True:
            pending = [r[0] for r in db.execute(
                "SELECT entry FROM batch_entries WHERE batch_id=? AND status='pending' ORDER BY rowid", (batch_id,))]
            if not pending:
                return _finish(db, batch_id, "done", on_status)
            if out_of_time():
                decide(db, env, batch_id, None, "max_hours", "stop", f"{max_hours} h reached; {len(pending)} entries left")
                return _finish(db, batch_id, "time_limit", on_status)

            # --between window
            if not in_window(env.now(), window):
                nxt = next_window_start(env.now(), window)  # type: ignore[arg-type]
                if deadline is not None and nxt >= deadline:
                    decide(db, env, batch_id, None, "between", "stop", f"next window {nxt:%H:%M} is past --max-hours")
                    return _finish(db, batch_id, "time_limit", on_status)
                decide(db, env, batch_id, None, "between", "sleep", f"outside {between}; sleeping until {nxt:%Y-%m-%d %H:%M}")
                sleep_until(nxt)
                continue

            # battery: pause after the current entry, resume on its own
            if env.power() == "battery":
                _set_batch(db, batch_id, "paused_battery")
                on_status("paused_battery")
                decide(db, env, batch_id, None, "battery", "pause", "on battery; waiting for power")
                while env.power() == "battery":
                    if out_of_time():
                        return _finish(db, batch_id, "time_limit", on_status)
                    env.sleep(env.power_poll_s)
                decide(db, env, batch_id, None, "battery", "resume", "power is back")
                _set_batch(db, batch_id, "running")
                on_status("running")
                continue

            # low disk: prune reference images, pause (not fail) if still low
            if env.free_disk_gb() < _min_disk():
                n = env.prune()
                if env.free_disk_gb() < _min_disk():
                    _set_batch(db, batch_id, "paused_disk")
                    on_status("paused_disk")
                    decide(db, env, batch_id, None, "disk", "pause", f"free disk below {_min_disk()} GB; pruned {n} images")
                    env.sleep(env.power_poll_s)
                    continue
                decide(db, env, batch_id, None, "disk", "prune", f"pruned {n} reference images")
            if batch_status(db, batch_id) == "paused_disk":
                _set_batch(db, batch_id, "running")

            # pick an entry whose providers are not exhausted
            exhausted = _exhausted(db, batch_id, env)
            pick = next((e for e in pending if not (providers_of(entry_config(meta, e)) & exhausted.keys())), None)
            if pick is None:
                nxt = min(exhausted.values())
                if deadline is not None and nxt >= deadline:
                    decide(db, env, batch_id, None, "daily_cap", "stop", "reset is past --max-hours")
                    return _finish(db, batch_id, "time_limit", on_status)
                decide(db, env, batch_id, None, "daily_cap", "sleep", f"all providers exhausted; sleeping until {nxt:%Y-%m-%d %H:%M}")
                sleep_until(nxt)
                continue

            down = _wait_services(db, env, batch_id)
            if down:
                with db:
                    db.execute("UPDATE batches SET status='halted' WHERE batch_id=?", (batch_id,))
                decide(db, env, batch_id, None, "service_down", "halted", f"still down after retries: {', '.join(down)}")
                on_status("halted")
                return "halted"

            try:
                _run_one(db, env, batch_id, pick, meta, run_entry)
            except _Halt:
                return _finish(db, batch_id, "halted", on_status)


def _min_disk() -> float:
    from pec.laptop import MIN_FREE_DISK_GB  # noqa: PLC0415
    return MIN_FREE_DISK_GB


class _Nice:
    def __init__(self, env: Env):
        self.env = env

    def __enter__(self):
        self.env.nice()

    def __exit__(self, *a):
        return None


def _finish(db: sqlite3.Connection, batch_id: str, status: str, on_status: Callable[[str], None]) -> str:
    _set_batch(db, batch_id, status)
    on_status(status)
    return status


def _exhausted(db: sqlite3.Connection, batch_id: str, env: Env) -> dict[str, dt.datetime]:
    now = env.now()
    out = {}
    for prov, reset in db.execute("SELECT provider, reset_at FROM batch_providers WHERE batch_id=?", (batch_id,)):
        t = dt.datetime.fromisoformat(reset)
        if t.tzinfo is None:
            t = t.replace(tzinfo=now.tzinfo)
        if t > now:
            out[prov] = t
    return out


def _wait_services(db: sqlite3.Connection, env: Env, batch_id: str) -> list[str]:
    """Check once; if something is down retry 3 times with backoff (10 min total). Returns what is still down."""
    down = env.services_down()
    for delay in env.service_backoff_s:
        if not down:
            return []
        decide(db, env, batch_id, None, "service_down", "retry", f"{', '.join(down)} down; retrying in {int(delay)} s")
        env.sleep(delay)
        down = env.services_down()
    return down


def _mark_exhausted(db: sqlite3.Connection, env: Env, batch_id: str, entry: str, provider: str, reset_at: dt.datetime) -> None:
    with db:
        db.execute("INSERT OR REPLACE INTO batch_providers VALUES (?,?,?)", (batch_id, provider, reset_at.isoformat()))
        db.execute("UPDATE batch_entries SET status='pending', run_id=NULL WHERE batch_id=? AND entry=?", (batch_id, entry))
    decide(db, env, batch_id, entry, "daily_cap", POLICY["daily_cap"], f"{provider} exhausted until {reset_at.isoformat(timespec='minutes')}")


def _run_one(db: sqlite3.Connection, env: Env, batch_id: str, entry: str, meta: dict, run_entry) -> None:
    cfg = entry_config(meta, entry)
    with db:
        db.execute("UPDATE batch_entries SET status='running', started_at=? WHERE batch_id=? AND entry=?",
                   (_now_s(env), batch_id, entry))
    fn = run_entry or runapi.run_entry
    try:
        res = fn(cfg, _db_path(db))
    except ProviderExhausted as ex:
        _mark_exhausted(db, env, batch_id, entry, ex.provider, ex.reset_at)
        return
    except ServiceDown as ex:
        with db:
            db.execute("UPDATE batch_entries SET status='pending' WHERE batch_id=? AND entry=?", (batch_id, entry))
        decide(db, env, batch_id, entry, "service_down", "requeue", f"{ex.service} went down during the entry")
        return
    except (ImportError, NotImplementedError) as ex:      # no run engine at all: every entry would fail the same way
        with db:
            db.execute("UPDATE batch_entries SET status='pending' WHERE batch_id=? AND entry=?", (batch_id, entry))
        decide(db, env, batch_id, entry, "engine_missing", "halted", f"{type(ex).__name__}: {ex}"[:200])
        raise _Halt from ex
    except Exception as ex:  # noqa: BLE001 - one bad entry must not stop the batch
        _store(db, env, batch_id, entry, None, "failed", f"exception: {type(ex).__name__}: {ex}"[:300], None)
        return

    reason = res.get("reason") or ""
    if reason.startswith("daily_cap:"):          # daily_cap:<provider>:<reset ISO time>
        _, prov, reset = reason.split(":", 2)
        _mark_exhausted(db, env, batch_id, entry, prov, dt.datetime.fromisoformat(reset))
        return
    if reason in ("ollama_down", "docker_down"):
        with db:
            db.execute("UPDATE batch_entries SET status='pending' WHERE batch_id=? AND entry=?", (batch_id, entry))
        decide(db, env, batch_id, entry, "service_down", "requeue", reason)
        return
    status = res["status"]
    if reason.startswith("no_usable_text"):
        status = "no_usable_paper_text"
        decide(db, env, batch_id, entry, "pdf_text_empty", POLICY["pdf_text_empty"], "no usable paper text")
    elif status == "stopped_at_cap":
        decide(db, env, batch_id, entry, "cap_100", POLICY["cap_100"], reason or "cap reached")
    _store(db, env, batch_id, entry, res, status, reason or None, res.get("category"))


def _db_path(db: sqlite3.Connection) -> str:
    return db.execute("PRAGMA database_list").fetchone()[2]


def _store(db: sqlite3.Connection, env: Env, batch_id: str, entry: str, res: runapi.EntryResult | None,
           status: str, reason: str | None, category: str | None) -> None:
    with db:
        db.execute("UPDATE batch_entries SET status=?, reason=?, run_id=?, category=?, ended_at=? WHERE batch_id=? AND entry=?",
                   (status, reason, res["run_id"] if res else None, category, _now_s(env), batch_id, entry))
        if res:
            db.execute("INSERT OR REPLACE INTO batch_results VALUES (?,?,?,?,?,?,?)",
                       (batch_id, entry, res["status"], int(res["covered"]), res["parity"], res["calls"], res["seconds"]))


# ---------------------------------------------------------------- GitHub Actions offload (§11.10)

# Free hosted providers only: secret name per provider. Ollama is rejected (runners are too slow).
CI_SECRETS = {"groq": "GROQ_API_KEY", "gemini": "GEMINI_API_KEY", "openrouter": "OPENROUTER_API_KEY"}
CI_DEFAULT_MODELS = {"reader": "groq:openai/gpt-oss-20b", "builder": "groq:openai/gpt-oss-20b",
                     "targets": "groq:openai/gpt-oss-20b", "grader": "groq:openai/gpt-oss-20b"}
CI_MAX_JOBS = 256          # GitHub: at most 256 jobs from one workflow
CI_TIMEOUT_MIN = 360       # GitHub: 6 hours per job


def check_ci_models(models: dict[str, str]) -> None:
    for role, m in models.items():
        prov, _, name = m.partition(":")
        if prov not in CI_SECRETS:
            raise ValueError(f"--ci uses free hosted models only; {role}={m!r} is not (allowed: {sorted(CI_SECRETS)})")
        if prov == "openrouter" and not name.endswith(":free"):
            raise ValueError(f"--ci: OpenRouter model for {role} must end in ':free', got {m!r}")


def _job_id(entry: str) -> str:
    return "entry-" + "".join(c if c.isalnum() or c in "-_" else "-" for c in entry)


def generate_ci_workflow(entries: list[dict], models: dict[str, str] | None = None, limit: int | None = None) -> str:
    """One job per entry; keys are referenced as `${{ secrets.NAME }}`, never written out. Manual trigger only."""
    models = {**CI_DEFAULT_MODELS, **(models or {})}
    check_ci_models(models)
    if len(entries) > CI_MAX_JOBS:
        raise ValueError(f"a workflow can fan out to {CI_MAX_JOBS} jobs at most; got {len(entries)}")
    used = sorted({m.split(":", 1)[0] for m in models.values()})
    env = {CI_SECRETS[p]: "${{ secrets.%s }}" % CI_SECRETS[p] for p in used}
    model_flags = " ".join(f"--model {r}={m}" for r, m in models.items())
    jobs = {}
    for e in entries:
        name = e["entry"]
        cmd = (f"pec batch entries.yaml --only {name} --db runs/pec.sqlite {model_flags}"
               + (f" --limit {limit}" if limit else "") + f" --result-dir out/{name}")
        jobs[_job_id(name)] = {
            "runs-on": "ubuntu-latest",
            "timeout-minutes": CI_TIMEOUT_MIN,
            "env": dict(env),
            "steps": [
                {"uses": "actions/checkout@v4"},
                {"uses": "astral-sh/setup-uv@v5"},
                {"name": "Install", "run": "uv sync --python 3.12"},
                {"name": f"Run {name}", "run": f"uv run {cmd}"},
                {"name": "Upload run folder", "if": "always()", "uses": "actions/upload-artifact@v4",
                 "with": {"name": f"pec-{name}", "path": f"out/{name}\nruns/", "if-no-files-found": "warn"}},
            ],
        }
    wf = {"name": "pec batch", "on": {"workflow_dispatch": {}}, "permissions": {"contents": "read"}, "jobs": jobs}
    header = ("# Generated by `pec batch --ci`. Add the keys named below as repository secrets (Settings > Secrets).\n"
              "# Manual trigger only, so a pull request can never read the secrets. Load results with `pec import <run-id>`.\n")
    return header + yaml.safe_dump(wf, sort_keys=False, width=10000)
