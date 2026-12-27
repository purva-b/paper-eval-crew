"""The guard: rules + audit log + deterministic asks (spec §7.1-§7.6).

    guard = Guard.from_file("rules.yaml", run_id=rid, store=db, workdir=wd)
    tools = guard.wrap([read_file, write_file, fetch, run_in_sandbox, read_pdf_page], node="builder", attempt=0)

A wrapped tool returns a "BLOCKED ..." string to the agent when a rule breaks (the agent is told why).
For an `ask` it raises `AskPending`; the graph node turns that into a LangGraph `interrupt`. The node
re-runs on resume, finds the same `ask_id` (deterministic) and reads the user's answer from the `asks`
row, never from the resume value (§7.6).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import sqlite3
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from pec.guard.guard import ALLOW, ASK, BLOCK, Decision, ToolCall, args_hash
from pec.guard.rules import Rules
from pec.store import connect


class AskPending(Exception):
    def __init__(self, ask_id: str):
        super().__init__(f"waiting for approval {ask_id}")
        self.ask_id = ask_id


def ask_id_for(run_id: str, node: str, attempt: int, index: int) -> str:
    return hashlib.sha256(f"{run_id}|{node}|{attempt}|{index}".encode()).hexdigest()[:20]


class Guard:
    def __init__(self, rules: Rules, run_id: str, store: sqlite3.Connection | str | Path):
        self.rules, self.run_id = rules, run_id
        self.db = connect(store) if isinstance(store, (str, Path)) else store

    @classmethod
    def from_file(cls, path: str | Path | None, *, run_id: str, store, workdir, forbidden_repos=(), eval_names=()) -> Guard:
        return cls(Rules.from_file(path, workdir, forbidden_repos=list(forbidden_repos), eval_names=list(eval_names)),
                   run_id, store)

    # -- decide + log ----------------------------------------------------------------------------
    def check(self, call: ToolCall) -> Decision:
        """Evaluate, write the guard_log row, open the ask row if needed. Nothing runs before the row exists."""
        t0 = time.monotonic()
        d = self.rules.evaluate(call)
        if d.decision == ASK:
            d = replace(d, ask_id=self._open_ask(call, d))
        self._log(call, d, (time.monotonic() - t0) * 1000)
        return d

    def recheck(self, call: ToolCall) -> Decision:
        """Rules only, no log, no ask: used for edited arguments."""
        return self.rules.evaluate(call)

    def _log(self, call: ToolCall, d: Decision, latency_ms: float) -> None:
        self.db.execute(
            "INSERT OR IGNORE INTO guard_log (run_id, node, attempt, tool_call_index, agent, tool, args_hash, url,"
            " rule_id, decision, reason, latency_ms) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (call.run_id, call.node, call.attempt, call.index, call.agent, call.tool, args_hash(call.args),
             d.url, d.rule_id, d.decision, d.reason, latency_ms))

    def _open_ask(self, call: ToolCall, d: Decision) -> str:
        aid = ask_id_for(call.run_id, call.node, call.attempt, call.index)
        self.db.execute(
            "INSERT OR IGNORE INTO asks (ask_id, run_id, node, attempt, rule_id, summary, args_json, status)"
            " VALUES (?,?,?,?,?,?,?, 'pending')",
            (aid, call.run_id, call.node, call.attempt, d.rule_id, f"{call.tool}: {d.reason}",
             json.dumps(call.args, default=str)))
        return aid

    # -- answers (called by the API layer, spec §7.6) ----------------------------------------------
    def answer(self, ask_id: str, decision: str, edited_args: dict | None = None) -> bool:
        """Record approve | deny | edit. False when the ask is not pending or not this run's (HTTP 409)."""
        if decision not in ("approve", "deny", "edit") or (decision == "edit" and edited_args is None):
            raise ValueError("decision must be approve, deny, or edit with edited_args")
        cur = self.db.execute(
            "UPDATE asks SET status='answered', decision=?, edited_args_json=?, answered_at=CURRENT_TIMESTAMP"
            " WHERE ask_id=? AND run_id=? AND status='pending'",
            (decision, json.dumps(edited_args) if edited_args is not None else None, ask_id, self.run_id))
        return cur.rowcount == 1

    def _ask_row(self, ask_id: str):
        return self.db.execute("SELECT status, decision, edited_args_json FROM asks WHERE ask_id=? AND run_id=?",
                               (ask_id, self.run_id)).fetchone()

    # -- run a tool under the guard ----------------------------------------------------------------
    def run(self, call: ToolCall, fn: Callable[..., Any]) -> Any:
        d = self.check(call)
        if d.decision == BLOCK:
            return self._blocked(d)
        args = call.args
        if d.decision == ASK:
            row = self._ask_row(d.ask_id)
            if row is None or row[0] == "pending":
                raise AskPending(d.ask_id)
            _, answer, edited = row
            self._set_answer(call, answer)
            if answer == "deny":
                return f"DENIED by the user (rule {d.rule_id}): {d.reason}"
            if answer == "edit":
                args = json.loads(edited)
                d2 = self.recheck(replace(call, args=args))  # edited arguments go through every rule again
                if d2.decision != ALLOW:
                    self._set_answer(call, "edit-blocked")
                    return self._blocked(d2)
        return fn(**args)

    def resolve(self, call: ToolCall, *, unattended: bool = False) -> tuple[Decision, dict]:
        """Decide for a graph node (W9): returns (decision, args to run with). `decision.decision` is ALLOW
        or BLOCK. An unanswered ask raises `AskPending` (the node turns it into `interrupt`); in unattended
        mode an ask is answered `deny` at once (spec §11.9). The answer is always read from the `asks` row."""
        d = self.check(call)
        if d.decision != ASK:
            return d, call.args
        row = self._ask_row(d.ask_id)
        if row is not None and row[0] == "pending":
            if not unattended:
                raise AskPending(d.ask_id)
            self.answer(d.ask_id, "deny")
            row = self._ask_row(d.ask_id)
        _, answer, edited = row  # type: ignore[misc]
        self._set_answer(call, answer)
        if answer == "deny":
            return Decision(BLOCK, d.rule_id, f"DENIED by the user or unattended policy: {d.reason}", d.url, d.ask_id), call.args
        if answer == "edit":
            args = json.loads(edited)
            d2 = self.recheck(replace(call, args=args))  # edited arguments go through every rule again
            if d2.decision != ALLOW:
                self._set_answer(call, "edit-blocked")
                return replace(d2, decision=BLOCK), call.args
            return Decision(), args
        return Decision(ALLOW, d.rule_id, d.reason, d.url, d.ask_id), call.args

    def pending_asks(self) -> list[str]:
        return [r[0] for r in self.db.execute("SELECT ask_id FROM asks WHERE run_id=? AND status='pending'", (self.run_id,))]

    def _set_answer(self, call: ToolCall, answer: str) -> None:
        self.db.execute("UPDATE guard_log SET user_answer=? WHERE run_id=? AND node=? AND attempt=? AND tool_call_index=?",
                        (answer, call.run_id, call.node, call.attempt, call.index))

    @staticmethod
    def _blocked(d: Decision) -> str:
        return f"BLOCKED by guard rule {d.rule_id}: {d.reason}"

    def wrap(self, tools: list[Callable], *, node: str, attempt: int = 0, agent: str | None = None) -> list[Callable]:
        """Wrap tool functions (called with keyword arguments). The call index counts calls through this
        wrapper set, starting at 0; pass `_pec_index=` to use the message-list position instead."""
        counter = itertools.count()
        out = []
        for fn in tools:
            def wrapped(*, _fn=fn, _pec_index: int | None = None, **kwargs):
                idx = next(counter) if _pec_index is None else _pec_index
                call = ToolCall(self.run_id, node, attempt, idx, agent or node, _fn.__name__, kwargs)
                return self.run(call, _fn)
            wrapped.__name__ = fn.__name__
            wrapped.__doc__ = fn.__doc__
            out.append(wrapped)
        return out
