"""Spike A: LangGraph checkpointer + interrupt + kill -9 (spec §6.3, §7.6, §14 day 1).

Graph: step1 -> slow -> guard (interrupt) -> act.
Each node appends its name to exec.log so tests can count how often it ran.
The guard node writes an `asks` row with a deterministic id and INSERT OR IGNORE
before calling interrupt(), the pattern the spec relies on.
"""

import hashlib
import json
import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

WORK = Path(os.environ.get("SPIKE_DIR", "."))
EXEC_LOG = WORK / "exec.log"
APP_DB = WORK / "app.sqlite"
CKPT_DB = WORK / "ckpt.sqlite"
THREAD = {"configurable": {"thread_id": "run-1"}}


class State(TypedDict, total=False):
    done: list[str]
    decision: str


def log(name: str) -> None:
    with EXEC_LOG.open("a") as f:
        f.write(name + "\n")
        f.flush()
        os.fsync(f.fileno())


def app_db() -> sqlite3.Connection:
    db = sqlite3.connect(APP_DB)
    db.execute(
        "CREATE TABLE IF NOT EXISTS asks (ask_id TEXT PRIMARY KEY, status TEXT, decision TEXT)"
    )
    return db


def step1(state: State) -> State:
    log("step1")
    return {"done": state.get("done", []) + ["step1"]}


def slow(state: State) -> State:
    log("slow")
    time.sleep(float(os.environ.get("SLOW_SECONDS", "0")))
    return {"done": state["done"] + ["slow"]}


def guard(state: State) -> State:
    log("guard")
    ask_id = hashlib.sha256(b"run-1|guard|1|0").hexdigest()[:16]
    with app_db() as db:
        db.execute("INSERT OR IGNORE INTO asks VALUES (?, 'pending', NULL)", (ask_id,))
    resumed_with = interrupt({"ask_id": ask_id})
    # Never trust the resume value alone: read the decision from the asks row.
    with app_db() as db:
        row = db.execute("SELECT decision FROM asks WHERE ask_id=?", (resumed_with,)).fetchone()
    return {"decision": row[0] if row else "missing"}


def act(state: State) -> State:
    log("act")
    return {"done": state["done"] + [f"act:{state['decision']}"]}


def build(saver):
    g = StateGraph(State)
    for name, fn in [("step1", step1), ("slow", slow), ("guard", guard), ("act", act)]:
        g.add_node(name, fn)
    g.add_edge(START, "step1")
    g.add_edge("step1", "slow")
    g.add_edge("slow", "guard")
    g.add_edge("guard", "act")
    g.add_edge("act", END)
    return g.compile(checkpointer=saver)


def main(cmd: str) -> None:
    with SqliteSaver.from_conn_string(str(CKPT_DB)) as saver:
        graph = build(saver)
        if cmd == "start":
            out = graph.invoke({"done": []}, THREAD)
        elif cmd == "continue":  # resume after a crash: no new input
            out = graph.invoke(None, THREAD)
        elif cmd == "answer":
            ask_id = sys.argv[2]
            with app_db() as db:
                db.execute("UPDATE asks SET status='answered', decision='approve' WHERE ask_id=?", (ask_id,))
            out = graph.invoke(Command(resume=ask_id), THREAD)
        else:
            raise SystemExit(f"unknown command {cmd}")
        snap = graph.get_state(THREAD)
        interrupts = [i.value for i in out.get("__interrupt__", [])]
        result = {k: v for k, v in out.items() if k != "__interrupt__"}
        print(json.dumps({"out": result, "interrupts": interrupts, "next": list(snap.next)}))


if __name__ == "__main__":
    main(sys.argv[1])
