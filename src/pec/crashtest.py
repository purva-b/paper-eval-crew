"""W5 M6 harness: kill -9 the run worker at node boundaries and inside model calls / inspect eval, resume, count repeats.

    python -m pec.crashtest <db> <entry> --kills boundary:reader,boundary:builder,call:builder:3,eval:tester ...

A kill point is one of
  boundary:<node>      the moment the `node_start` event of <node> appears (the previous node's checkpoint is written)
  call:<role>:<k>      while the k-th model call of <role> is in flight (start written, no end yet)
  eval:<stage>         while an `inspect eval` container of <stage> runs (a substage row is 'started')
After every kill the harness resumes the run (new worker process) and waits for the next kill point. At the end it
counts, from llm_calls.jsonl (fsynced per call), finished calls that were sent again (must be 0) and in-flight
calls sent again (<= 1 per kill), and from the substages/Inspect logs how many eval samples were run twice.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sqlite3
import time
from pathlib import Path

from pec import run as R
from pec import store


def spawn(db_path: str, run_id: str, module: str) -> int:
    import subprocess
    import sys
    run_dir = Path(db_path).resolve().parent / run_id
    log = open(run_dir / "worker.log", "ab")
    p = subprocess.Popen([sys.executable, "-m", module, "worker", str(db_path), run_id], stdout=log, stderr=subprocess.STDOUT,
                         start_new_session=True, cwd=R.REPO_ROOT, env={**os.environ, "PYTHONPATH": f"{R.REPO_ROOT / 'src'}:{os.environ.get('PYTHONPATH', '')}"})
    (run_dir / "worker.pid").write_text(str(p.pid))
    return p.pid


def worker_pid(run_dir: Path) -> int:
    return int((run_dir / "worker.pid").read_text())


def wait_point(db: sqlite3.Connection, run_dir: Path, run_id: str, point: str, timeout: float) -> bool:
    kind, _, rest = point.partition(":")
    t0 = time.time()
    seen_events = db.execute("SELECT COALESCE(MAX(seq),0) FROM events WHERE run_id=?", (run_id,)).fetchone()[0]
    while time.time() - t0 < timeout:
        st = db.execute("SELECT status FROM runs WHERE run_id=?", (run_id,)).fetchone()[0]
        if st in ("done", "failed", "cancelled"):
            return False
        if kind == "boundary":
            for (p,) in db.execute("SELECT payload_json FROM events WHERE run_id=? AND seq>? AND type='node_start'", (run_id, seen_events)):
                if json.loads(p)["node"] == rest:
                    return True
        elif kind == "call":
            role, _, k = rest.partition(":")
            rows = [r for r in R.read_call_log(run_dir / "llm_calls.jsonl") if r["role"] == role]
            starts = [r for r in rows if r["ev"] == "start"]
            ends = {r["h"] for r in rows if r["ev"] in ("end", "error")}
            if len(starts) >= int(k) and starts[-1]["h"] not in ends:
                time.sleep(1.0)  # well inside the call (7B calls take 5-60 s)
                return True
        elif kind == "eval":
            if db.execute("SELECT 1 FROM substages WHERE run_id=? AND stage=? AND status='started'", (run_id, rest)).fetchone():
                time.sleep(4.0)  # container started and Inspect is running samples
                return True
        time.sleep(0.25)
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("entry")
    ap.add_argument("--kills", required=True)
    ap.add_argument("--reader-cache", default=None, help="seed the Reader cache (skip Reader model calls)")
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--worker-module", default="pec.run", help="module with main(['worker', db, run_id]) (a test double)")
    a = ap.parse_args()
    Path(a.db).resolve().parent.mkdir(parents=True, exist_ok=True)
    db = store.connect(a.db)
    cfg = {"paper_url": "", "entry": a.entry, "benchmark": True, "models": {}}
    run_id = R._new_run(cfg, db)  # type: ignore[arg-type]
    run_dir = Path(a.db).resolve().parent / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    if a.reader_cache:
        (run_dir / "reader_cache.jsonl").write_bytes(Path(a.reader_cache).read_bytes())
    spawn(a.db, run_id, a.worker_module)
    kills = []
    for point in a.kills.split(","):
        hit = wait_point(db, run_dir, run_id, point, a.timeout)
        if not hit:
            kills.append({"point": point, "hit": False})
            continue
        before = R.read_call_log(run_dir / "llm_calls.jsonl")
        os.killpg(worker_pid(run_dir), signal.SIGKILL)
        time.sleep(1)
        t = time.time()
        R.mark_interrupted(a.db)
        with db:
            db.execute("UPDATE runs SET status='queued' WHERE run_id=?", (run_id,))
        spawn(a.db, run_id, a.worker_module)
        kills.append({"point": point, "hit": True, "calls_logged_at_kill": len(before), "resume_spawn_s": round(time.time() - t, 2)})
        print(json.dumps(kills[-1]), flush=True)
    t0 = time.time()
    while db.execute("SELECT status FROM runs WHERE run_id=?", (run_id,)).fetchone()[0] not in ("done", "failed", "cancelled"):
        if time.time() - t0 > a.timeout:
            break
        time.sleep(2)
    rows = R.read_call_log(run_dir / "llm_calls.jsonl")
    rep = R.repeated_calls(rows)
    res = R.result_for(run_id, a.db)
    sub = db.execute("SELECT stage, attempt, substage, status, log_path FROM substages WHERE run_id=?", (run_id,)).fetchall()
    out = {"run_id": run_id, "kills": kills, "repeats": rep, "result": res,
           "substages": [dict(zip(("stage", "attempt", "substage", "status", "log"), r)) for r in sub],
           "guard_rows": db.execute("SELECT COUNT(*) FROM guard_log WHERE run_id=?", (run_id,)).fetchone()[0],
           "guard_dupes": db.execute("SELECT COUNT(*) - COUNT(DISTINCT node||attempt||tool_call_index) FROM guard_log WHERE run_id=?", (run_id,)).fetchone()[0]}
    (run_dir / "crashtest.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k != "substages"}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
