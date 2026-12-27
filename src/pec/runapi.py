"""Run-engine interface shared by the API, the CLI and the batch runner.

W5 implements `start_run` and `run_entry` in `pec.run`. Until then they raise
NotImplementedError, so W7 (web) and W8 (batch) code against this file and
use the fakes below in their tests. Frozen: do not change signatures; add
new optional fields to RunConfig only.
"""

from __future__ import annotations

import itertools
import json
import sqlite3
from typing import Literal, NotRequired, TypedDict

RunStatus = Literal["queued", "running", "waiting_for_approval", "interrupted",
                    "cancelled", "done", "failed", "stopped_at_cap"]


class RunConfig(TypedDict):
    paper_url: str
    entry: NotRequired[str]                 # Register entry name (benchmark mode)
    benchmark: bool
    models: dict[str, str]                  # role -> "provider:model"; missing roles use free defaults
    budget_usd: NotRequired[float]          # default 0.0
    unattended: NotRequired[bool]           # batch mode policy (spec §11.9)
    limit: NotRequired[int]                 # samples; default 20


class EntryResult(TypedDict):
    entry: str
    run_id: str
    category: str | None
    status: RunStatus
    covered: bool                           # M9
    parity: Literal["pass", "fail", "inconclusive", "unavailable", "not_run"]
    reason: str | None                      # first failing step / reason code
    calls: int
    seconds: float


# Event types written to the `events` table and streamed over SSE.
EventType = Literal["node_start", "node_end", "guard", "ask", "spend", "log", "run_status"]


def emit(db: sqlite3.Connection, run_id: str, type_: EventType, payload: dict) -> int:
    """Append one event with the next sequence number. Returns seq."""
    with db:
        seq = db.execute("SELECT COALESCE(MAX(seq), 0) + 1 FROM events WHERE run_id=?", (run_id,)).fetchone()[0]
        db.execute("INSERT INTO events (run_id, seq, type, payload_json) VALUES (?,?,?,?)",
                   (run_id, seq, type_, json.dumps(payload)))
    return seq


def events_after(db: sqlite3.Connection, run_id: str, after_seq: int = 0) -> list[dict]:
    rows = db.execute("SELECT seq, ts, type, payload_json FROM events WHERE run_id=? AND seq>? ORDER BY seq",
                      (run_id, after_seq)).fetchall()
    return [{"seq": s, "ts": t, "type": ty, "payload": json.loads(p)} for s, t, ty, p in rows]


def start_run(config: RunConfig, db_path: str) -> str:
    """Create the run row, start it in the background, return run_id. Implemented in pec.run."""
    from pec import run as _run  # noqa: PLC0415
    return _run.start_run(config, db_path)


def run_entry(config: RunConfig, db_path: str) -> EntryResult:
    """Run one entry to completion in this process (used by batch). Implemented in pec.run."""
    from pec import run as _run  # noqa: PLC0415
    return _run.run_entry(config, db_path)


# ---- fakes for tests of the API and batch runner -------------------------------------------

_ids = itertools.count(1)


def fake_run_entry(config: RunConfig, db_path: str) -> EntryResult:
    rid = f"fake-{next(_ids)}"
    return EntryResult(entry=config.get("entry", "x"), run_id=rid, category="A", status="done",
                       covered=True, parity="pass", reason=None, calls=3, seconds=0.01)
