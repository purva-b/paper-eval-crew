"""Guard primitives: ToolCall, Decision, guard_log write. The real guard is `pec.guard.engine.Guard`
(rules in `pec.guard.rules`, config in `rules.yaml`). `check()` below is the day-3 stub kept for
compatibility: with no rules it allows everything, so new code must use `Guard`.

Original day-3 note: allow-all, with the hook points the real guard (day 5) fills in.

What exists now: the call shape, the `guard_log` write (INSERT OR IGNORE keyed by
run_id, node, attempt, tool_call_index, so a node re-run after an interrupt adds no
duplicate row, spec §6.3), and `RULES`, the list where R1-R3, R5, R6 will plug in.
Nothing here blocks anything.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

ALLOW, BLOCK, ASK = "allow", "block", "ask"


@dataclass(frozen=True)
class ToolCall:
    run_id: str
    node: str
    attempt: int
    index: int          # tool_call_index: position of this call within the node's run
    agent: str
    tool: str
    args: dict[str, Any]


@dataclass(frozen=True)
class Decision:
    decision: str = ALLOW
    rule_id: str = ""
    reason: str = ""
    url: str | None = None
    ask_id: str = ""


# A rule takes a ToolCall and returns a Decision, or None for "no opinion".
Rule = Callable[[ToolCall], Decision | None]
RULES: list[Rule] = []  # HOOK: day-5 rules R1, R2, R3, R5, R6 are registered here.


def args_hash(args: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(args, sort_keys=True, default=str).encode()).hexdigest()[:16]


def evaluate(call: ToolCall, rules: list[Rule] | None = None) -> Decision:
    """First rule that has an opinion wins; with no rules, allow."""
    for rule in RULES if rules is None else rules:
        d = rule(call)
        if d is not None:
            return d
    return Decision()


def log_decision(db: sqlite3.Connection, call: ToolCall, d: Decision, latency_ms: float) -> None:
    db.execute(
        "INSERT OR IGNORE INTO guard_log (run_id, node, attempt, tool_call_index, agent, tool, args_hash,"
        " url, rule_id, decision, reason, latency_ms) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (call.run_id, call.node, call.attempt, call.index, call.agent, call.tool, args_hash(call.args),
         d.url, d.rule_id, d.decision, d.reason, latency_ms),
    )


def check(db: sqlite3.Connection, call: ToolCall) -> Decision:
    """The guard node's body: decide, then log. No side effect happens before the log row."""
    t0 = time.monotonic()
    d = evaluate(call)
    log_decision(db, call, d, (time.monotonic() - t0) * 1000)
    # HOOK: an `ask` decision becomes a LangGraph `interrupt` here (spec §7.6), day 5.
    return d
