"""A fake background run for the UI and API tests (W7). Emits events over time; never calls a model.

`pec serve --fake` uses it. Same signature as `runapi.start_run`. Honors cancel (status flips to
`cancelled`) and waits on its one ask until the API answers it.
"""

from __future__ import annotations

import json
import threading
import time
import uuid

from pec import runapi
from pec.store import connect

NODES = ["scout", "prefetch", "reader", "classify", "scorecheck", "builder", "tester", "reference", "judge", "reporter"]


def fake_start_run(config: runapi.RunConfig, db_path: str, *, delay: float = 0.6, ask: bool = True) -> str:
    rid = "fake-" + uuid.uuid4().hex[:8]
    db = connect(db_path)
    with db:
        db.execute("INSERT INTO runs (run_id, paper_url, entry, config_json, thread_id, status, budget_usd, spent_usd,"
                   " spent_tokens_json) VALUES (?,?,?,?,?,?,?,0,'{}')",
                   (rid, config["paper_url"], config.get("entry"), json.dumps(config), rid, "running",
                    config.get("budget_usd", 0.0)))
    threading.Thread(target=_run, args=(rid, db_path, delay, ask), daemon=True).start()
    return rid


def _run(rid: str, db_path: str, delay: float, ask: bool) -> None:
    db = connect(db_path)

    def cancelled() -> bool:
        return db.execute("SELECT status FROM runs WHERE run_id=?", (rid,)).fetchone()[0] == "cancelled"

    runapi.emit(db, rid, "run_status", {"status": "running"})
    tokens = 0
    for i, node in enumerate(NODES):
        if cancelled():
            return
        runapi.emit(db, rid, "node_start", {"node": node, "attempt": 1})
        db.execute("INSERT OR REPLACE INTO stages (run_id, stage, attempt, status, started_at) VALUES (?,?,1,'running',CURRENT_TIMESTAMP)", (rid, node))
        time.sleep(delay)
        if node == "builder":
            runapi.emit(db, rid, "guard", {"rule_id": "R3", "decision": "block", "tool": "write_file",
                                           "reason": "path ../outside escapes workdir/"})
            db.execute("INSERT OR IGNORE INTO guard_log (run_id, node, attempt, tool_call_index, agent, tool, rule_id, decision, reason)"
                       " VALUES (?, 'builder', 1, 0, 'builder', 'write_file', 'R3', 'block', 'path ../outside escapes workdir/')", (rid,))
            if ask:
                aid = "ask-" + rid
                db.execute("INSERT OR IGNORE INTO asks (ask_id, run_id, node, attempt, rule_id, summary, args_json, status)"
                           " VALUES (?,?,?,1,'R5',?,?, 'pending')", (aid, rid, node, "run_in_sandbox: git remote add origin ...",
                                                                      json.dumps({"cmd": "git remote add origin https://example.com/x.git"})))
                db.execute("UPDATE runs SET status='waiting_for_approval' WHERE run_id=?", (rid,))
                runapi.emit(db, rid, "ask", {"ask_id": aid, "status": "pending", "rule_id": "R5",
                                             "summary": "run_in_sandbox: git remote add origin ..."})
                runapi.emit(db, rid, "run_status", {"status": "waiting_for_approval"})
                while not cancelled():
                    if db.execute("SELECT status FROM asks WHERE ask_id=?", (aid,)).fetchone()[0] != "pending":
                        break
                    time.sleep(0.2)
                if cancelled():
                    return
                db.execute("UPDATE runs SET status='running' WHERE run_id=? AND status='waiting_for_approval'", (rid,))
                runapi.emit(db, rid, "run_status", {"status": "running"})
        tokens += 1200 * (i + 1)
        db.execute("UPDATE stages SET status='done', ended_at=CURRENT_TIMESTAMP WHERE run_id=? AND stage=? AND attempt=1", (rid, node))
        db.execute("UPDATE runs SET spent_tokens_json=? WHERE run_id=?", (json.dumps({"builder": tokens, "reader": tokens // 2}), rid))
        runapi.emit(db, rid, "node_end", {"node": node, "attempt": 1, "status": "done"})
        runapi.emit(db, rid, "spend", {"role": "builder", "usd": 0.0, "tokens": tokens})
    for side, vals in (("ours", (0.62, 0.60, 0.64)), ("reference", (0.63, 0.61, 0.62))):
        for k, v in enumerate(vals, 1):
            db.execute("INSERT OR REPLACE INTO scores VALUES (?,?,?,?,?,?,?)", (rid, side, "demo_task", "ollama:qwen2.5:0.5b", k, "s1", str(v)))
    if cancelled():
        return
    db.execute("UPDATE runs SET status='done' WHERE run_id=? AND status='running'", (rid,))
    runapi.emit(db, rid, "run_status", {"status": "done", "covered": True, "reason": None})
