"""Morning report, Demo export and CI import (spec §11.9, §11.10, §10 Demo page)."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import tempfile
from pathlib import Path

from pec.batch import EXTRA_SCHEMA

RESULT_FILE = "result.json"


def _rows(db: sqlite3.Connection, sql: str, args: tuple = ()) -> list[dict]:
    cur = db.execute(sql, args)
    names = [d[0] for d in cur.description]
    return [dict(zip(names, r, strict=True)) for r in cur.fetchall()]


def _cell(x) -> str:
    return str(x).replace("|", "\\|").replace("\n", " ") if x not in (None, "") else "-"


def morning_report(db: sqlite3.Connection, batch_id: str) -> str:
    db.executescript(EXTRA_SCHEMA)
    b = _rows(db, "SELECT * FROM batches WHERE batch_id=?", (batch_id,))
    if not b:
        raise KeyError(f"unknown batch {batch_id}")
    b = b[0]
    entries = _rows(db, "SELECT e.entry, e.run_id, e.category, e.status, e.reason, e.started_at, e.ended_at,"
                        " r.covered, r.parity, r.calls, r.seconds FROM batch_entries e"
                        " LEFT JOIN batch_results r ON r.batch_id=e.batch_id AND r.entry=e.entry"
                        " WHERE e.batch_id=? ORDER BY e.rowid", (batch_id,))
    counts: dict[str, int] = {}
    for e in entries:
        counts[e["status"]] = counts.get(e["status"], 0) + 1
    covered = sum(1 for e in entries if e["covered"])
    seconds = sum(e["seconds"] or 0 for e in entries)

    L = [f"# Morning report: batch {batch_id}", "",
         f"- Entries file: `{b['entries_file']}`",
         f"- Batch status: **{b['status']}** (created {b['created_at']})",
         f"- Entries: {len(entries)}; " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())),
         f"- Covered (M9): {covered} of {len(entries)}",
         f"- Run time summed over entries: {seconds / 60:.1f} min", "",
         "## Entries", "",
         "| Entry | Category | Result | Covered | Parity | Failing step / reason | Calls | Seconds |",
         "|---|---|---|---|---|---|---|---|"]
    for e in entries:
        L.append("| " + " | ".join([
            _cell(e["entry"]), _cell(e["category"]), _cell(e["status"]),
            "yes" if e["covered"] else ("no" if e["covered"] is not None else "-"),
            _cell(e["parity"]), _cell(e["reason"]), _cell(e["calls"]),
            _cell(round(e["seconds"], 1) if e["seconds"] is not None else None)]) + " |")

    L += ["", "## Automatic decisions", ""]
    dec = _rows(db, "SELECT ts, entry, kind, action, detail FROM batch_decisions WHERE batch_id=? ORDER BY seq", (batch_id,))
    run_ids = [e["run_id"] for e in entries if e["run_id"]]
    guard: list[dict] = []
    for rid in run_ids:
        guard += _rows(db, "SELECT run_id, node, tool, rule_id, decision, reason FROM guard_log"
                           " WHERE run_id=? AND decision IN ('deny','ask') ORDER BY ts", (rid,))
    if not dec and not guard:
        L.append("None.")
    if dec:
        L += ["Batch decisions:", "", "| Time | Entry | Situation | Action | Detail |", "|---|---|---|---|---|"]
        L += [f"| {_cell(d['ts'])} | {_cell(d['entry'])} | {_cell(d['kind'])} | {_cell(d['action'])} | {_cell(d['detail'])} |" for d in dec]
        L.append("")
    if guard:
        by_run = {e["run_id"]: e["entry"] for e in entries}
        L += ["Guard asks treated as deny, and guard denies:", "",
              "| Entry | Node | Tool | Rule | Decision | Reason |", "|---|---|---|---|---|---|"]
        L += [f"| {_cell(by_run.get(g['run_id']))} | {_cell(g['node'])} | {_cell(g['tool'])} | {_cell(g['rule_id'])}"
              f" | {_cell(g['decision'])} | {_cell(g['reason'])} |" for g in guard]
        L.append("")
    return "\n".join(L).rstrip() + "\n"


def write_morning_report(db: sqlite3.Connection, batch_id: str, out: str | Path = "MORNING_REPORT.md") -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(morning_report(db, batch_id))
    return out


# ---------------------------------------------------------------- export / import of one run

def export_run(db: sqlite3.Connection, run_id: str, result: dict | None = None) -> dict:
    """A run as plain JSON: the Demo page replays it, `pec import` loads it."""
    runs = _rows(db, "SELECT * FROM runs WHERE run_id=?", (run_id,))
    if not runs:
        raise KeyError(f"unknown run {run_id}")
    return {"format": "pec-run/1", "result": result, "run": runs[0],
            "stages": _rows(db, "SELECT * FROM stages WHERE run_id=? ORDER BY started_at", (run_id,)),
            "events": _rows(db, "SELECT run_id, seq, ts, type, payload_json FROM events WHERE run_id=? ORDER BY seq", (run_id,)),
            "scores": _rows(db, "SELECT * FROM scores WHERE run_id=?", (run_id,))}


def write_export(db: sqlite3.Connection, run_id: str, out: str | Path, result: dict | None = None) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(export_run(db, run_id, result), indent=1))
    return out


def write_result_bundle(db: sqlite3.Connection, result_dir: str | Path, res: dict) -> Path:
    """What a CI job uploads: `<dir>/result.json` with the entry result plus the run, if it has rows."""
    try:
        bundle = export_run(db, res["run_id"], res)
    except KeyError:
        bundle = {"format": "pec-run/1", "result": res, "run": None, "stages": [], "events": [], "scores": []}
    d = Path(result_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / RESULT_FILE).write_text(json.dumps(bundle, indent=1))
    return d / RESULT_FILE


def _insert(db: sqlite3.Connection, table: str, row: dict) -> None:
    cols = [r[1] for r in db.execute(f"PRAGMA table_info({table})")]   # table names here are constants
    row = {k: v for k, v in row.items() if k in cols}
    db.execute(f"INSERT OR REPLACE INTO {table} ({','.join(row)}) VALUES ({','.join('?' * len(row))})", tuple(row.values()))


def import_artifacts(db: sqlite3.Connection, src: str | Path, batch_id: str | None = None) -> dict:
    """Load every `result.json` under `src` (downloaded workflow artifacts) into the local database."""
    import uuid  # noqa: PLC0415
    db.executescript(EXTRA_SCHEMA)
    files = sorted(Path(src).rglob(RESULT_FILE))
    if not files:
        raise FileNotFoundError(f"no {RESULT_FILE} under {src}")
    batch_id = batch_id or "ci-" + uuid.uuid4().hex[:8]
    with db:
        db.execute("INSERT OR IGNORE INTO batches (batch_id, entries_file, status) VALUES (?,?,'imported')", (batch_id, str(src)))
        for f in files:
            b = json.loads(f.read_text())
            if b.get("format") != "pec-run/1" or not b.get("result"):
                continue
            r = b["result"]
            if b.get("run"):
                _insert(db, "runs", b["run"])
                for t in ("stages", "scores"):
                    for row in b.get(t, []):
                        _insert(db, t, row)
                for ev in b.get("events", []):
                    _insert(db, "events", ev)
            db.execute("INSERT OR REPLACE INTO batch_entries (batch_id, entry, run_id, category, status, reason) VALUES (?,?,?,?,?,?)",
                       (batch_id, r["entry"], r["run_id"], r.get("category"), r["status"], r.get("reason")))
            db.execute("INSERT OR REPLACE INTO batch_results VALUES (?,?,?,?,?,?,?)",
                       (batch_id, r["entry"], r["status"], int(r["covered"]), r["parity"], r["calls"], r["seconds"]))
    n = db.execute("SELECT COUNT(*) FROM batch_entries WHERE batch_id=?", (batch_id,)).fetchone()[0]
    return {"batch_id": batch_id, "entries": n, "files": len(files)}


def import_workflow_run(db: sqlite3.Connection, run: str, batch_id: str | None = None,
                        runner=subprocess.run) -> dict:
    """`run` is a directory of downloaded artifacts, or a workflow run id/URL fetched with `gh run download`."""
    if Path(run).is_dir():
        return import_artifacts(db, run, batch_id)
    run_id = run.rstrip("/").rsplit("/", 1)[-1]
    with tempfile.TemporaryDirectory() as tmp:
        runner(["gh", "run", "download", run_id, "-D", tmp], check=True)
        return import_artifacts(db, tmp, batch_id or f"ci-{run_id}")
