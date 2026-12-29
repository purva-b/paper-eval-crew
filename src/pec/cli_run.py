"""W5 sub-commands: pec run | status | resume | cancel | approve (spec 6.4, 7.6). Registered from cli.py."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

TERMINAL = {"done", "failed", "cancelled", "stopped_at_cap", "interrupted"}


def _db(a: argparse.Namespace):
    from pec import store
    Path(a.db).resolve().parent.mkdir(parents=True, exist_ok=True)
    return store.connect(a.db)


def _follow(a: argparse.Namespace, run_id: str) -> str:
    from pec import run as R
    from pec.runapi import events_after

    db, seq = _db(a), 0
    while True:
        for e in events_after(db, run_id, seq):
            seq = e["seq"]
            p = e["payload"]
            print(f"{e['ts']} {e['type']:<10} " + " ".join(f"{k}={v}" for k, v in p.items() if k != "tokens" or v), flush=True)
        R.mark_interrupted(a.db)
        status = db.execute("SELECT status FROM runs WHERE run_id=?", (run_id,)).fetchone()[0]
        if status in TERMINAL:
            return status
        time.sleep(1.5)


def cmd_run(a: argparse.Namespace) -> int:
    from pec import run as R
    cfg: dict = {"paper_url": a.paper_url or "", "entry": a.entry, "benchmark": a.benchmark,
                 "models": dict(m.split("=", 1) for m in a.model), "limit": a.limit, "budget_usd": a.budget}
    run_id = R.start_run(cfg, a.db)  # type: ignore[arg-type]
    print(run_id)
    if a.detach:
        return 0
    status = _follow(a, run_id)
    print(json.dumps(R.result_for(run_id, a.db), indent=1))
    return 0 if status == "done" else 1


def cmd_status(a: argparse.Namespace) -> int:
    from pec import run as R
    db = _db(a)
    R.mark_interrupted(a.db)
    if not a.run_id:
        for r in db.execute("SELECT run_id, entry, status, created_at FROM runs ORDER BY created_at DESC LIMIT 20"):
            print(*r, sep="\t")
        return 0
    print(json.dumps(R.result_for(a.run_id, a.db), indent=1))
    for st in db.execute("SELECT stage, attempt, status, started_at, ended_at, tokens FROM stages WHERE run_id=? ORDER BY started_at", (a.run_id,)):
        print(*st, sep="\t")
    for ask in db.execute("SELECT ask_id, rule_id, summary FROM asks WHERE run_id=? AND status='pending'", (a.run_id,)):
        print("PENDING ASK", *ask, sep="\t")
    return 0


def cmd_resume(a: argparse.Namespace) -> int:
    from pec import run as R
    pid = R.resume(a.run_id, a.db)
    print(f"worker pid {pid}")
    if a.detach:
        return 0
    return 0 if _follow(a, a.run_id) == "done" else 1


def cmd_cancel(a: argparse.Namespace) -> int:
    from pec import run as R
    R.cancel(a.run_id, a.db)
    print("cancelled")
    return 0


def cmd_approve(a: argparse.Namespace) -> int:
    db = _db(a)
    with db:
        n = db.execute("UPDATE asks SET status='answered', decision=?, edited_args_json=?, answered_at=CURRENT_TIMESTAMP "
                       "WHERE ask_id=? AND status='pending'", (("deny" if a.deny else "edit" if a.edit_args else "approve"), a.edit_args, a.ask_id)).rowcount
    if not n:
        print("no pending ask with that id", file=sys.stderr)
        return 1
    from pec import run as R
    rid = db.execute("SELECT run_id FROM asks WHERE ask_id=?", (a.ask_id,)).fetchone()[0]
    if not db.execute("SELECT COUNT(*) FROM asks WHERE run_id=? AND status='pending'", (rid,)).fetchone()[0] and \
            db.execute("SELECT status FROM runs WHERE run_id=?", (rid,)).fetchone()[0] == "waiting_for_approval":
        R.resume(rid, a.db)
        print("answered; run resumed")
    else:
        print("answered")
    return 0


def register(sub: argparse._SubParsersAction) -> None:
    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--db", default="runs/pec.sqlite")

    p = sub.add_parser("run", help="run the crew on one Register entry")
    p.add_argument("entry")
    p.add_argument("--paper-url", default="")
    p.add_argument("--benchmark", action="store_true", help="benchmark mode: Reference run and M9")
    p.add_argument("--model", action="append", default=[], metavar="ROLE=PROVIDER:MODEL")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--budget", type=float, default=0.0)
    p.add_argument("--detach", action="store_true")
    common(p)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("status", help="list runs, or show one run's stages")
    p.add_argument("run_id", nargs="?")
    common(p)
    p.set_defaults(fn=cmd_status)

    p = sub.add_parser("resume", help="restart an interrupted run from its checkpoints")
    p.add_argument("run_id")
    p.add_argument("--detach", action="store_true")
    common(p)
    p.set_defaults(fn=cmd_resume)

    p = sub.add_parser("cancel", help="stop a run and remove its containers")
    p.add_argument("run_id")
    common(p)
    p.set_defaults(fn=cmd_cancel)

    p = sub.add_parser("approve", help="answer a pending guard ask")
    p.add_argument("ask_id")
    p.add_argument("--deny", action="store_true")
    p.add_argument("--edit-args", default=None, help="JSON replacing the call's arguments (re-checked by the guard)")
    common(p)
    p.set_defaults(fn=cmd_approve)
