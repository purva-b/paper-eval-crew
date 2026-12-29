"""W5 pipeline driver: implements `runapi.start_run` and `runapi.run_entry` (spec 6, 6.2, 6.3, 6.4).

* `start_run` writes the run row and starts `python -m pec.run worker <db> <run_id>` as a detached process
  (so `kill -9` of the worker is a real crash and the API process is untouched).
* `run_entry` runs the same pipeline in this process (batch).
* One run at a time: a file lock `<db dir>/run.lock` is held by the running worker (dies with the process).
* The run directory is `<db dir>/<run_id>/`. The LangGraph checkpoint is `<run dir>/graph.sqlite`.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import datetime
import os
import re
import secrets
import signal
import sqlite3
import subprocess
import sys
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pec import dockerenv  # noqa: F401  (must come before pec.nodes.reference)
from pec import models, runapi, store
from pec.models import CallMeter
from pec.runapi import EntryResult, RunConfig, emit
from pec.sandbox import LABEL, Stack, docker, sweep_orphans
from pec.internal_api import InternalServer

REPO_ROOT = Path(__file__).resolve().parents[2]
LIVE = ("running", "waiting_for_approval")


class Cancelled(BaseException):  # not an Exception: node-level `except Exception` must not swallow it
    pass


class WaitingForApproval(BaseException):
    """A guard ask is pending (spec 7.6). The worker stops here with status waiting_for_approval; the answer
    (API, `pec approve`) resumes the run, and the Builder's checkpointed `interrupt` continues."""

    def __init__(self, ask_id: str) -> None:
        super().__init__(ask_id)
        self.ask_id = ask_id


DAY_MARKERS = re.compile(r"per day|per-day|daily|\bTPD\b|\bRPD\b|PerDay|free-models-per-day", re.I)
DOWN_MARKERS = (("docker_down", re.compile(r"Cannot connect to the Docker daemon|docker daemon is not running|Is the docker daemon running", re.I)),
                ("ollama_down", re.compile(r"APIConnectionError|ConnectError|Connection refused|upstream_unreachable|11434", re.I)))


def parse_reset(text: str, now: datetime.datetime | None = None, provider: str = "") -> str:
    """Reset time of a daily cap as an ISO string: 'try again in 1h2m3.5s' -> now + that; Gemini -> next midnight
    Pacific (when its free daily quota resets); else next 00:00 UTC."""
    now = now or datetime.datetime.now(datetime.timezone.utc)
    if provider == "gemini":
        from zoneinfo import ZoneInfo
        pt = now.astimezone(ZoneInfo("America/Los_Angeles"))
        nxt = (pt + datetime.timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        return (nxt + datetime.timedelta(minutes=5)).astimezone(datetime.timezone.utc).isoformat(timespec="seconds")
    m = re.search(r"try again in\s+(?:(\d+)h)?\s*(?:(\d+)m(?!s))?\s*(?:([\d.]+)s)?", text, re.I)
    if m and any(m.groups()):
        h, mi, sec = (float(x) if x else 0.0 for x in m.groups())
        return (now + datetime.timedelta(hours=h, minutes=mi, seconds=sec)).isoformat(timespec="seconds")
    nxt = (now + datetime.timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return nxt.isoformat(timespec="seconds")


def classify_down(text: str) -> str | None:
    """'docker_down' / 'ollama_down' when an error text says the service is unreachable (spec 11.9)."""
    for code, rx in DOWN_MARKERS:
        if rx.search(text):
            return code
    return None


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_json(path: Path, obj: Any) -> None:
    atomic_write(path, json.dumps(obj, indent=2, default=str))


def sha(*parts: Any) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p if isinstance(p, bytes) else json.dumps(p, sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- model calls: durable call log, reader cache


def messages_hash(messages: Any) -> str:
    flat = []
    for m in messages:
        flat.append([getattr(m, "type", "?"), str(getattr(m, "content", m)), getattr(m, "tool_calls", None) or []])
    return sha(flat)


@dataclass
class LoggedMeter(CallMeter):
    """CallMeter that also appends one fsynced line per call start/end to `path` (survives kill -9).
    The file is how the crash test counts repeated calls (same request hash started twice)."""

    path: Path | None = None
    role: str = ""
    _h: dict = field(default_factory=dict)
    conn_failed: bool = False     # the latest call failed to connect (Ollama or the proxy is down)

    def _w(self, **kw: Any) -> None:
        if self.path is None:
            return
        with open(self.path, "a") as f:
            f.write(json.dumps({"t": round(time.time(), 3), "role": self.role, **kw}) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):  # noqa: ANN001
        super().on_chat_model_start(serialized, messages, run_id=run_id, **kwargs)
        self._h[run_id] = messages_hash(messages[0])
        self._w(ev="start", h=self._h[run_id])

    def on_llm_end(self, response, *, run_id, **kwargs):  # noqa: ANN001
        super().on_llm_end(response, run_id=run_id, **kwargs)
        self.conn_failed = False
        self._w(ev="end", h=self._h.pop(run_id, ""))

    def on_llm_error(self, error, *, run_id, **kwargs):  # noqa: ANN001
        super().on_llm_error(error, run_id=run_id, **kwargs)
        self.conn_failed = type(error).__name__ in ("APIConnectionError", "ConnectError", "APITimeoutError")
        self._w(ev="error", h=self._h.pop(run_id, ""), err=type(error).__name__)


def read_call_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:  # a line cut off by kill -9
            pass
    return rows


def repeated_calls(rows: list[dict]) -> dict:
    """Calls whose request hash was started more than once. `after_end` counts repeats of a call that had
    already finished (violates G5: a finished call must not be sent again); `in_flight` counts repeats of a call
    that was started but never finished (allowed: at most one per kill)."""
    seen_end: set[str] = set()
    started: dict[str, int] = {}
    after_end = in_flight = 0
    for r in rows:
        if r["ev"] == "start":
            if r["h"] in seen_end:
                after_end += 1
            elif started.get(r["h"], 0) > 0 and r["h"] not in seen_end:
                in_flight += 1
            started[r["h"]] = started.get(r["h"], 0) + 1
        elif r["ev"] == "end":
            seen_end.add(r["h"])
    return {"starts": sum(started.values()), "after_end": after_end, "in_flight": in_flight}


class CachingLLM:
    """Wraps a chat model for the Reader, which is not a LangGraph cycle in W2's code: every finished
    reply is appended (fsync) to a file keyed by request hash, so a restarted Reader repeats at most the one
    call that was in flight. shortcut: spec 6.3 dropped a model-call cache for graph nodes; the Reader needs one
    because it checkpoints nothing between its 7 calls. Drop it if the Reader becomes a graph."""

    def __init__(self, inner: Any, path: Path, bound: dict | None = None) -> None:
        self.inner, self.path, self.bound = inner, path, bound or {}
        self.cache: dict[str, str] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                try:
                    r = json.loads(line)
                    self.cache[r["k"]] = r["v"]
                except ValueError:
                    pass

    def bind(self, **kw: Any) -> CachingLLM:
        c = CachingLLM(self.inner, self.path, {**self.bound, **kw})
        c.cache = self.cache
        return c

    def invoke(self, messages: list) -> Any:
        from langchain_core.messages import AIMessage

        key = sha(messages_hash(messages), self.bound)
        if key in self.cache:
            return AIMessage(content=self.cache[key])
        reply = self.inner.bind(**self.bound).invoke(messages) if self.bound else self.inner.invoke(messages)
        text = str(reply.content)
        with open(self.path, "a") as f:
            f.write(json.dumps({"k": key, "v": text}) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.cache[key] = text
        return reply


# ---------------------------------------------------------------- docker stack with a host-reachable proxy


@dataclass
class PublishedStack(Stack):
    """`Stack` plus a loopback-published proxy port, so host agents (Reader, Builder) reach the proxy
    (spec 6.4). `sandbox.py` belongs to W3, so the change lives here."""

    internal_url: str = ""      # W9: the host's internal listener as the sidecar sees it (R4/R7 budget path)
    internal_token: str = ""
    provider: str = ""

    def old_proxy_log(self) -> list[dict]:
        out = docker("logs", self.proxy, check=False)
        rows = []
        for line in (out.stdout + out.stderr).splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
        return rows

    def start(self) -> None:
        self.stop()
        docker("network", "create", "--internal", *self.labels(), self.internal)
        docker("network", "create", *self.labels(), self.egress)
        env = {"PEC_SECRET": self.secret, "SUBSTITUTE_SECRET": self.ref_secret, "UPSTREAM": self.upstream,
               "UPSTREAM_KEY": self.upstream_key, "ALLOWED_MODELS": ",".join(self.allowed_models),
               "GRADER_MODEL": self.grader_model, "ROUTES": json.dumps(self.routes)}
        if self.internal_url:
            env |= {"INTERNAL_URL": self.internal_url, "INTERNAL_TOKEN": self.internal_token, "RUN_ID": self.run_id,
                    "PROVIDER": self.provider}
        envargs = [x for k, v in env.items() for x in ("-e", f"{k}={v}")]
        envargs += [x for k in self.key_names for x in ("-e", k)]  # key VALUE comes from our env, never the command line
        from pec.sandbox import PROXY_IMAGE, PROXY_PY
        host_gw = ["--add-host", "host.docker.internal:host-gateway"] if self.linux else []
        docker("run", "-d", "--name", self.proxy, "--network", self.egress, *self.labels(), *host_gw,
               "-p", "127.0.0.1::8080", "--memory", "256m", "--cpus", "1",
               "-v", f"{PROXY_PY.resolve()}:/app/proxy.py:ro", *envargs, PROXY_IMAGE, "python", "/app/proxy.py")
        docker("network", "connect", "--alias", "pec-proxy", self.internal, self.proxy)
        self._wait_proxy()

    @property
    def host_url(self) -> str:
        out = docker("port", self.proxy, "8080/tcp").stdout.split()[0]
        return "http://127.0.0.1:" + out.rsplit(":", 1)[1]


# ---------------------------------------------------------------- run context


class RunCtx:
    def __init__(self, run_id: str, db_path: str | Path, config: RunConfig) -> None:
        self.run_id, self.db_path, self.config = run_id, str(db_path), config
        self.db = store.connect(db_path)
        self.run_dir = Path(db_path).resolve().parent / run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.stack: PublishedStack | None = None
        self.t0 = time.time()
        self.meters: dict[str, LoggedMeter] = {}
        self.ref_image: str | None = None
        self.limit = int(config.get("limit") or 20)
        self.internal: InternalServer | None = None

    # -- models
    def role(self, name: str) -> str:
        m = models.role_model(name, dict(self.config.get("models") or {}))
        return m[0] if isinstance(m, list) else m

    def targets(self) -> list[str]:
        m = models.role_model("targets", dict(self.config.get("models") or {}))
        return [m] if isinstance(m, str) else list(m)

    @staticmethod
    def bare(spec: str) -> str:
        return models.parse_model(spec)[1]

    def allowed(self) -> list[str]:
        specs = {self.role("reader"), self.role("builder"), self.role("grader"), *self.targets()}
        return sorted(self.bare(s) for s in specs)

    # -- docker
    def ensure_stack(self) -> PublishedStack:
        if self.stack is None:
            # W9: R4 budget through the internal listener (own port, own token, Host allowlist). Docker Desktop
            # forwards host.docker.internal to a service bound on host loopback (measured, docs/W9.md).
            self.internal = InternalServer(self.db_path, secrets.token_hex(16), host=os.environ.get("PEC_INTERNAL_BIND", "127.0.0.1")).start()
            specs = [self.role("reader"), self.role("builder"), self.role("grader"), *self.targets()]
            routes, key_names = models.routes_for(specs)  # raises MissingKey -> reason missing_key:<provider>:<ENV>
            st = PublishedStack(run_id=self.run_id, allowed_models=self.allowed(), grader_model=self.bare(self.role("grader")),
                                routes=routes, key_names=key_names,
                                upstream=os.environ.get("PEC_UPSTREAM", "http://host.docker.internal:11434/v1"),
                                internal_url=f"http://host.docker.internal:{self.internal.port}", internal_token=self.internal.token,
                                provider=self.provider())
            self.append_proxy_log(st.old_proxy_log())  # a worker killed earlier left its sidecar behind
            st.start()
            self.stack = st
            self.event("log", msg="stack started", proxy=st.proxy)
        return self.stack

    def append_proxy_log(self, rows: list[dict]) -> None:
        if not rows:
            return
        with open(self.run_dir / "proxy.jsonl", "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    def proxy_counts(self) -> dict:
        rows = read_call_log(self.run_dir / "proxy.jsonl")
        if self.stack is not None:
            rows += self.stack.proxy_log()
        fw = [r for r in rows if r.get("event") == "forward"]
        return {"calls": len(fw), "ok": sum(1 for r in fw if r.get("status") == 200),
                "tokens": sum((r.get("usage") or {}).get("total_tokens", 0) for r in fw),
                "by_model": {m: sum(1 for r in fw if r.get("model") == m) for m in {r.get("model") for r in fw}},
                "denied": sum(1 for r in rows if r.get("event") == "deny")}

    def provider(self) -> str:
        """One upstream per stack, so one provider for the budget (the Builder's)."""
        return models.parse_model(self.role("builder"))[0]

    def hard_stop(self) -> tuple[str, str] | None:
        """Reasons that end the entry whatever the node was doing: R4 cap reached (spec 6.6, 11.9), a provider's daily
        cap (batch waits for the reset), Ollama unreachable. Read from the guard log, the proxy log and the call meters."""
        row = self.db.execute("SELECT reason FROM guard_log WHERE run_id=? AND rule_id='R4' AND decision='block' LIMIT 1",
                              (self.run_id,)).fetchone()
        if row:
            return "cap_reached", row[0] or "cap reached"
        rows = read_call_log(self.run_dir / "proxy.jsonl") + (self.stack.proxy_log() if self.stack else [])
        for r in rows:
            if r.get("event") == "forward" and r.get("status") == 429 and DAY_MARKERS.search(r.get("body") or ""):
                prov = self.provider()  # the provider of the role whose model hit the cap (the log has the bare name)
                for role in ("builder", "reader"):
                    p, name = models.parse_model(self.role(role))[:2]
                    if name == r.get("model"):
                        prov = p
                        break
                return "daily_cap", f"{prov}:{parse_reset(r['body'], provider=prov)}"
        if any(m.conn_failed for m in self.meters.values()):
            return "ollama_down", "the model server did not answer"
        return None

    def chat(self, role: str, temperature: float = 0.0) -> Any:
        st = self.ensure_stack()
        meter = self.meters.setdefault(role, LoggedMeter(path=self.run_dir / "llm_calls.jsonl", role=role))
        return models.make_chat_model(self.role(role), proxy_url=st.host_url, secret=st.secret, meter=meter, timeout=600,
                                      temperature=temperature, role=role)

    def close(self, keep_stack: bool = False) -> None:
        if self.ref_image:
            from pec.nodes import reference
            reference.delete_image(self.ref_image)
            self.ref_image = None
        if self.stack is not None:
            self.append_proxy_log(self.stack.proxy_log())
            self.stack.stop()
            self.stack = None
        if self.internal is not None:
            self.internal.stop()
            self.internal = None
        self.add_wall()

    def add_wall(self) -> None:
        """Add the time since the last call to wall.json (called after every stage, so a kill loses at most the
        time inside the stage it interrupted)."""
        wall = self.run_dir / "wall.json"
        prev = json.loads(wall.read_text())["seconds"] if wall.exists() else 0.0
        atomic_json(wall, {"seconds": round(prev + time.time() - self.t0, 1)})
        self.t0 = time.time()

    # -- events, status, cancel
    def event(self, type_: str, **payload: Any) -> None:
        emit(self.db, self.run_id, type_, payload)  # type: ignore[arg-type]

    def set_status(self, status: str, error: str | None = None, **extra: Any) -> None:
        with self.db:
            self.db.execute("UPDATE runs SET status=?, error=COALESCE(?, error) WHERE run_id=?", (status, error, self.run_id))
        self.event("run_status", status=status, **extra)

    def check_cancel(self) -> None:
        row = self.db.execute("SELECT status FROM runs WHERE run_id=?", (self.run_id,)).fetchone()
        if row and row[0] == "cancelled":
            raise Cancelled()

    def tokens(self) -> int:
        return self.proxy_counts()["tokens"]

    # -- stage contract (spec 6.2)
    def stage(self, name: str, attempt: int, input_hash: str, output: Path, fn: Any) -> Any:
        """Skip when the stage row is done, the input hash matches and the output exists. Otherwise mark
        started, run `fn()` (which writes `output`), then set the row done in one transaction."""
        self.check_cancel()
        row = self.db.execute("SELECT status, input_hash, output_path FROM stages WHERE run_id=? AND stage=? AND attempt=?",
                              (self.run_id, name, attempt)).fetchone()
        if row and row[0] == "done" and row[1] == input_hash and row[2] == str(output) and output.exists():
            self.event("log", msg=f"{name}#{attempt} skipped (done)")
            return None
        with self.db:
            self.db.execute(
                "INSERT INTO stages (run_id, stage, attempt, input_hash, output_path, status, started_at) VALUES (?,?,?,?,?,'started',?) "
                "ON CONFLICT (run_id, stage, attempt) DO UPDATE SET status='started', input_hash=excluded.input_hash, "
                "output_path=excluded.output_path, started_at=excluded.started_at, ended_at=NULL",
                (self.run_id, name, attempt, input_hash, str(output), now()))
        self.event("node_start", node=name, attempt=attempt)
        tok0 = self.tokens() if self.stack else 0
        result = fn()
        tok = (self.tokens() - tok0) if self.stack else 0
        with self.db:
            self.db.execute("UPDATE stages SET status='done', ended_at=?, tokens=? WHERE run_id=? AND stage=? AND attempt=?",
                            (now(), tok, self.run_id, name, attempt))
        self.event("node_end", node=name, attempt=attempt, tokens=tok)
        self.add_wall()
        return result


# ---------------------------------------------------------------- entry points


def _new_run(config: RunConfig, db: sqlite3.Connection, status: str = "queued") -> str:
    run_id = time.strftime("%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    with db:
        db.execute("INSERT INTO runs (run_id, paper_url, entry, config_json, thread_id, status, budget_usd) VALUES (?,?,?,?,?,?,?)",
                   (run_id, config.get("paper_url", ""), config.get("entry"), json.dumps(config), run_id, status,
                    config.get("budget_usd", 0.0)))
    emit(db, run_id, "run_status", {"status": status})
    return run_id


def start_run(config: RunConfig, db_path: str) -> str:
    Path(db_path).resolve().parent.mkdir(parents=True, exist_ok=True)
    db = store.connect(db_path)
    run_id = _new_run(config, db)
    spawn_worker(db_path, run_id)
    return run_id


def spawn_worker(db_path: str, run_id: str) -> int:
    run_dir = Path(db_path).resolve().parent / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    log = open(run_dir / "worker.log", "ab")
    p = subprocess.Popen([sys.executable, "-m", "pec.run", "worker", str(db_path), run_id], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                         start_new_session=True, cwd=REPO_ROOT, env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")})
    atomic_write(run_dir / "worker.pid", str(p.pid))
    return p.pid


def run_entry(config: RunConfig, db_path: str) -> EntryResult:
    Path(db_path).resolve().parent.mkdir(parents=True, exist_ok=True)
    db = store.connect(db_path)
    run_id = _new_run(config, db)
    execute(run_id, str(db_path))
    return result_for(run_id, str(db_path))


def pid_alive(run_dir: Path) -> bool:
    try:
        pid = int((run_dir / "worker.pid").read_text())
        os.kill(pid, 0)
        return True
    except (OSError, ValueError):
        return False


def execute(run_id: str, db_path: str) -> None:
    """Run (or resume) one run to its end in this process. Holds the one-run-at-a-time lock."""
    from langgraph.checkpoint.sqlite import SqliteSaver

    from pec import graph

    db = store.connect(db_path)
    row = db.execute("SELECT config_json, status FROM runs WHERE run_id=?", (run_id,)).fetchone()
    if row is None:
        raise KeyError(run_id)
    config: RunConfig = json.loads(row[0])
    lock = open(Path(db_path).resolve().parent / "run.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)  # queued runs wait here
    ctx = RunCtx(run_id, db_path, config)
    if ctx.db.execute("SELECT status FROM runs WHERE run_id=?", (run_id,)).fetchone()[0] == "cancelled":
        return
    pending = ctx.db.execute("SELECT COUNT(*) FROM asks WHERE run_id=? AND status='pending'", (run_id,)).fetchone()[0]
    if pending:  # resumed before the ask was answered: stay parked (spec 7.6)
        ctx.set_status("waiting_for_approval")
        fcntl.flock(lock, fcntl.LOCK_UN)
        return
    ctx.set_status("running")
    live = {r[0] for r in db.execute("SELECT run_id FROM runs WHERE status IN ('running','waiting_for_approval')")}
    try:
        # containers of runs that are not live (spec 6.4). Assumes one run store per Docker name prefix.
        from pec import sandbox
        sweep_orphans(live | {run_id}, name_prefix=sandbox.PREFIX)  # own leftovers: ensure_stack reads, then removes
        with SqliteSaver.from_conn_string(str(ctx.run_dir / "graph.sqlite")) as saver:
            g = graph.build(ctx, saver)
            cfg = {"configurable": {"thread_id": run_id}, "recursion_limit": 200}
            fresh = saver.get_tuple(cfg) is None
            g.invoke(graph.initial_state() if fresh else None, cfg)
        final, err = "done", None
        jf = ctx.run_dir / "judge.json"
        if jf.exists() and json.loads(jf.read_text()).get("reason_code") == "cap_reached":
            final = "stopped_at_cap"  # spec 11.9: a cap stops the entry; the batch goes on
    except Cancelled:
        final, err = "cancelled", None
    except WaitingForApproval as w:
        ctx.event("ask", ask_id=w.ask_id, status="pending")
        final, err = "waiting_for_approval", None
    except Exception:
        err = traceback.format_exc()
        (ctx.run_dir / "error.txt").write_text(err)
        final = "failed"
    finally:
        ctx.close()  # before the status, so a reader of 'done' sees the final wall time and proxy log
        fcntl.flock(lock, fcntl.LOCK_UN)
    jf = ctx.run_dir / "judge.json"
    outcome = {}
    if final in ("done", "stopped_at_cap") and jf.exists():  # the Coverage page reads covered / reason from this event
        jd = json.loads(jf.read_text())
        outcome = {"covered": bool(jd.get("covered")), "reason": jd.get("failing_step") or jd.get("reason_code")}
    ctx.set_status(final, err[-1500:] if err else None, **outcome)
    if final == "waiting_for_approval":  # answered while this worker was still shutting down: nobody else would resume
        left = db.execute("SELECT COUNT(*) FROM asks WHERE run_id=? AND status='pending'", (run_id,)).fetchone()[0]
        if not left:
            resume(run_id, db_path)


def result_for(run_id: str, db_path: str) -> EntryResult:
    db = store.connect(db_path)
    status, entry = db.execute("SELECT status, entry FROM runs WHERE run_id=?", (run_id,)).fetchone()
    run_dir = Path(db_path).resolve().parent / run_id
    j = json.loads((run_dir / "judge.json").read_text()) if (run_dir / "judge.json").exists() else {}
    cat = None
    if (run_dir / "category.json").exists():
        cat = json.loads((run_dir / "category.json").read_text())["category"]
    wall = json.loads((run_dir / "wall.json").read_text())["seconds"] if (run_dir / "wall.json").exists() else 0.0
    calls = RunCtx.__new__(RunCtx)
    calls.run_dir, calls.stack = run_dir, None
    n = RunCtx.proxy_counts(calls)["calls"]
    reason = j.get("reason_code")
    if reason == "daily_cap":
        reason = f"daily_cap:{j.get('detail', '')}"  # daily_cap:<provider>:<reset ISO>, what `pec batch` parses
    if status == "failed" and not reason:
        err = (run_dir / "error.txt").read_text() if (run_dir / "error.txt").exists() else ""
        reason = classify_down(err) if "Docker daemon" in err or "APIConnectionError" in err or "ConnectError" in err else None
        reason = reason or "internal_error"
    return EntryResult(entry=entry or "", run_id=run_id, category=cat, status=status, covered=bool(j.get("covered")),  # type: ignore[typeddict-item]
                       parity=j.get("parity", "not_run"), reason=reason, calls=n, seconds=wall)


# ---------------------------------------------------------------- cancel, resume, status


def cancel(run_id: str, db_path: str) -> None:
    """Stop the worker, remove the run's containers and networks, close open reservations, set cancelled."""
    db = store.connect(db_path)
    run_dir = Path(db_path).resolve().parent / run_id
    with db:
        db.execute("UPDATE runs SET status='cancelled' WHERE run_id=?", (run_id,))
        db.execute("UPDATE reservations SET open=0, closed_at=CURRENT_TIMESTAMP WHERE run_id=? AND open=1", (run_id,))
    try:
        os.killpg(int((run_dir / "worker.pid").read_text()), signal.SIGKILL)
    except (OSError, ValueError):
        pass
    ids = docker("ps", "-aq", "--filter", f"label={LABEL}={run_id}", check=False).stdout.split()
    if ids:
        docker("rm", "-f", *ids, check=False)
    nets = docker("network", "ls", "-q", "--filter", f"label={LABEL}={run_id}", check=False).stdout.split()
    if nets:
        docker("network", "rm", *nets, check=False)
    emit(db, run_id, "run_status", {"status": "cancelled"})


def resume(run_id: str, db_path: str) -> int:
    db = store.connect(db_path)
    with db:
        db.execute("UPDATE runs SET status='queued' WHERE run_id=? AND status IN "
                   "('interrupted','running','failed','queued','waiting_for_approval','stopped_at_cap')", (run_id,))
    return spawn_worker(db_path, run_id)


def mark_interrupted(db_path: str) -> list[str]:
    """Runs that say 'running' but whose worker is gone show as 'interrupted' (spec 6.4)."""
    db = store.connect(db_path)
    out = []
    for rid, st in db.execute("SELECT run_id, status FROM runs WHERE status IN ('running','waiting_for_approval')").fetchall():
        if not pid_alive(Path(db_path).resolve().parent / rid):
            with db:
                db.execute("UPDATE runs SET status='interrupted' WHERE run_id=?", (rid,))
            emit(db, rid, "run_status", {"status": "interrupted"})
            out.append(rid)
    return out


def api_hooks(db_path: str) -> dict:
    """What `pec serve` passes to `api.create_app` so the API drives this engine (W9): a started run, a resume,
    a cancel and an ask answer all reach the worker. The API has already written the `asks` / `runs` rows."""
    def on_resume(run_id: str) -> None:
        resume(run_id, db_path)

    def on_cancel(run_id: str) -> None:
        cancel(run_id, db_path)

    def on_answer(run_id: str, ask_id: str, decision: str, edited: dict | None) -> None:
        db = store.connect(db_path)
        status = db.execute("SELECT status FROM runs WHERE run_id=?", (run_id,)).fetchone()[0]
        left = db.execute("SELECT COUNT(*) FROM asks WHERE run_id=? AND status='pending'", (run_id,)).fetchone()[0]
        if status == "waiting_for_approval" and not left:
            resume(run_id, db_path)

    mark_interrupted(db_path)
    return {"start_run": start_run, "on_resume": on_resume, "on_cancel": on_cancel, "on_answer": on_answer}


def main(argv: list[str] | None = None) -> int:
    a = sys.argv[1:] if argv is None else argv
    if len(a) == 3 and a[0] == "worker":
        execute(a[2], a[1])
        return 0
    print("usage: python -m pec.run worker <db> <run_id>", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
