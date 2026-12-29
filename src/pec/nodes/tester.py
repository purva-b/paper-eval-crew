"""Tester node (spec 6.1, 6.2, 7.0, 7.8): runs `inspect eval` INSIDE the sandbox container.

Each `inspect eval` call is a substage row (probe, c1_null, c1_shuffled, c1_oracle, parity). A done row is
skipped on resume. A started row whose log directory already holds a log is continued with
`inspect eval-retry`, which writes a NEW log; `log_path` is then updated to that new file before anyone
reads it. Inspect runs with --max-retries 0 (retries live in the proxy only, spec 6.5).
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

from pec import parity
from pec.checks import validity
from pec.sandbox import Mount, Stack

CHECKS_DIR = Path(__file__).resolve().parents[1] / "checks"
MODEL_PREFIX = "openai-api/pec/"  # Inspect's OpenAI-compatible provider; PEC_BASE_URL / PEC_API_KEY env


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def latest_log(log_dir: Path) -> Path | None:
    logs = sorted(log_dir.glob("*.eval")) + sorted(log_dir.glob("*.json"))
    return max(logs, key=lambda p: p.stat().st_mtime_ns) if logs else None


def log_status(log: Path | None) -> str | None:
    if log is None:
        return None
    from inspect_ai.log import read_eval_log

    try:
        return read_eval_log(str(log), header_only=True).status
    except Exception:  # unreadable or truncated log: treat as not done
        return "unreadable"


def mark_stage(db: sqlite3.Connection, run_id: str, stage: str, attempt: int, status: str,
               output_path: str = "", input_hash: str = "") -> None:
    db.execute(
        "INSERT INTO stages (run_id, stage, attempt, input_hash, output_path, status, started_at, ended_at) "
        "VALUES (?,?,?,?,?,?,?,?) ON CONFLICT (run_id, stage, attempt) DO UPDATE SET "
        "status=excluded.status, output_path=excluded.output_path, input_hash=excluded.input_hash, "
        "ended_at=excluded.ended_at",
        (run_id, stage, attempt, input_hash, output_path, status, now(), now() if status != "started" else None))


def atomic_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


@dataclass
class EvalJob:
    """Everything one container needs to run an eval. Shared by the Tester and the Reference."""
    run_id: str
    stage: str
    attempt: int
    stack: Stack
    image: str
    task: str                     # path@name as seen inside the container
    workdir: Path                 # host dir mounted rw at /work (logs go under it)
    mounts: list[Mount] = field(default_factory=list)
    env: dict = field(default_factory=dict)
    secret: str | None = None     # proxy secret; the Reference gets the substitution secret
    cwd: str | None = None
    cpus: float = 2
    memory: str = "2g"
    timeout: float = 900


def run_eval_substage(db: sqlite3.Connection, job: EvalJob, substage: str, *, model: str,  # full Inspect model string
                      sample_ids: list[str] | None = None, solver: str | None = None,
                      solver_args: dict | None = None, extra: list[str] | None = None,
                      max_samples: int = 4) -> dict:
    """One `inspect eval` (or eval-retry) with a substages row. Returns a dict with log_path and timing."""
    key = (job.run_id, job.stage, job.attempt, substage)
    row = db.execute("SELECT log_path, status FROM substages WHERE run_id=? AND stage=? AND attempt=? AND substage=?",
                     key).fetchone()
    rel = f"logs/{job.stage}-{job.attempt}-{substage}"
    log_dir = job.workdir / rel
    if row and row[1] == "done" and row[0] and Path(row[0]).exists():
        return {"log_path": row[0], "skipped": True, "seconds": 0.0, "returncode": 0, "resumed": False}
    log_dir.mkdir(parents=True, exist_ok=True)
    previous = latest_log(log_dir)  # a started-but-not-done substage left a log behind
    db.execute("INSERT INTO substages (run_id, stage, attempt, substage, log_path, status, started_at) "
               "VALUES (?,?,?,?,?,'started',?) ON CONFLICT (run_id, stage, attempt, substage) DO UPDATE SET "
               "status='started', started_at=excluded.started_at",
               (*key, str(previous or log_dir), now()))
    c_log_dir = f"/work/{rel}"
    if previous is not None:
        cmd = ["inspect", "eval-retry", f"{c_log_dir}/{previous.name}", "--log-dir", c_log_dir,
               "--max-retries", "0", "--display", "plain"]
    else:
        cmd = ["inspect", "eval", job.task, "--model", model, "--log-dir", c_log_dir,
               "--max-retries", "0", "--max-samples", str(max_samples), "--display", "plain",
               "--log-level", "warning"]
        if sample_ids:
            cmd += ["--sample-id", ",".join(sample_ids)]
        if solver:
            cmd += ["--solver", solver]
            for k, v in (solver_args or {}).items():
                cmd += ["-S", f"{k}={v}"]
        cmd += extra or []
    t0 = time.time()
    proc = job.stack.run(f"{job.stage}-{substage}", job.image, cmd,
                         mounts=[*job.mounts, Mount(job.workdir, "/work", rw=True)],
                         env=job.env, secret=job.secret, cpus=job.cpus, memory=job.memory,
                         timeout=job.timeout, workdir=job.cwd or "/work")
    seconds = round(time.time() - t0, 2)
    log = latest_log(log_dir)
    status = log_status(log)
    # `inspect eval` can exit 0 with an errored log, so the log's own status decides
    ok = proc.returncode == 0 and status == "success"
    db.execute("UPDATE substages SET log_path=?, status=?, ended_at=? WHERE run_id=? AND stage=? AND attempt=? AND substage=?",
               (str(log or log_dir), "done" if ok else "failed", now(), *key))
    return {"log_path": str(log) if log else None, "skipped": False, "resumed": previous is not None,
            "seconds": seconds, "returncode": proc.returncode, "log_status": status, "stderr_tail": proc.stderr[-1500:],
            "stdout_tail": proc.stdout[-500:], "ok": ok}


def score_fraction(samples: dict[str, dict]) -> float:
    """Share of samples scored correct (errored or unscored samples count as incorrect)."""
    return sum(1 for s in samples.values() if s["verdict"]) / len(samples) if samples else 0.0


@dataclass
class TesterCtx:
    job: EvalJob                  # image, repo mount etc.; stage must be "tester"
    model: str
    sample_ids: list[str]
    spec: dict                    # answer_format, empty_answer_ok
    probe_n: int = 5
    repo: Path | None = None      # host path of the eval repo, for C2


def c1_mounts(job: EvalJob) -> list[Mount]:
    return [*job.mounts, Mount(CHECKS_DIR, "/pec_checks")]


def run_tester(db: sqlite3.Connection, ctx: TesterCtx) -> dict:
    """Probe, C1 (null, shuffled, oracle; no model calls) and C2. Writes tester.json atomically, then sets the
    stage row done. Safe to call again after a crash: done substages are skipped."""
    job = ctx.job
    job.mounts = c1_mounts(job)
    mark_stage(db, job.run_id, "tester", job.attempt, "started")
    out: dict = {"substages": {}}
    ids = ctx.sample_ids

    probe = run_eval_substage(db, job, "probe", model=MODEL_PREFIX + ctx.model, sample_ids=ids[: ctx.probe_n])
    out["substages"]["probe"] = probe
    out["probe_ok"] = bool(probe.get("ok") or probe.get("skipped"))

    c1_runs = {}
    # null first: its log supplies the targets for the shuffle map
    for mode in ("null", "oracle"):
        c1_runs[mode] = _c1_run(db, job, mode, ids, ctx.model)
    # targets come from the oracle run's samples (every sample, errored or not, carries its target)
    targets = {i: s["target"] if isinstance(s["target"], str) else s["target"][0]
               for i, s in c1_runs["oracle"]["samples"].items() if s["target"] not in ("", [])}
    map_path = job.workdir / "c1_map.json"
    atomic_json(map_path, validity.shuffle_map(targets))
    job.env = {**job.env, "PEC_C1_MAP": "/work/c1_map.json"}
    c1_runs["shuffled"] = _c1_run(db, job, "shuffled", ids, ctx.model)
    for mode, r in c1_runs.items():
        out["substages"][f"c1_{mode}"] = {k: v for k, v in r.items() if k != "samples"}

    c1 = validity.evaluate_c1(
        answer_format=ctx.spec["answer_format"], empty_answer_ok=bool(ctx.spec.get("empty_answer_ok")),
        null=c1_runs["null"]["score"], shuffled=c1_runs["shuffled"]["score"], oracle=c1_runs["oracle"]["score"],
        chance=validity.chance_rate(list(targets.values())))
    errored = {m: sum(1 for x in r["samples"].values() if x["error"]) for m, r in c1_runs.items()}
    if any(errored.values()):  # an errored C1 sample is not evidence; fail instead of counting it wrong
        c1 = {**c1, "pass": False, "reasons": c1["reasons"] + [f"c1_{m}: {n} errored samples" for m, n in errored.items() if n]}
    out["c1"] = c1
    out["c2"] = validity.check_c2(ctx.repo) if ctx.repo else {"pass": None, "skipped": True}
    out["pass"] = bool(out["probe_ok"] and c1["pass"] and out["c2"]["pass"] is not False)
    out["reasons"] = c1["reasons"] + [p["problem"] for p in out["c2"].get("problems", [])]
    path = job.workdir / "tester.json"
    atomic_json(path, out)
    mark_stage(db, job.run_id, "tester", job.attempt, "done", str(path),
               hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16])
    return out


def _c1_run(db, job: EvalJob, mode: str, ids: list[str], model: str) -> dict:
    r = run_eval_substage(db, job, f"c1_{mode}", model="mockllm/model", sample_ids=ids,
                          solver="/pec_checks/c1_solvers.py@c1", solver_args={"mode": "empty" if mode == "null" else mode},
                          )
    if not r.get("log_path"):
        raise RuntimeError(f"C1 {mode} run produced no log (usually: none of the fixed sample ids exist in the eval; "
                           f"ids must follow dataset.sample_id_rule, e.g. {ids[:2]}): {r.get('stderr_tail')}")
    samples = parity.load_samples(r["log_path"])
    r["samples"] = samples
    r["score"] = score_fraction(samples)
    r["n"] = len(samples)
    return r
