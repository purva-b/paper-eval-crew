"""W8 sub-commands: batch, report, export, import, doctor, and `check-register --reference`.

Registered from `cli.py` with one line: `cli_batch.register(sub)`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

DB_DEFAULT = "runs/pec.sqlite"


def _models(pairs: list[str] | None) -> dict[str, str]:
    out = {}
    for p in pairs or []:
        role, sep, val = p.partition("=")
        if not sep or not val:
            raise SystemExit(f"--model expects role=provider:model, got {p!r}")
        out[role] = val
    return out


def _cmd_batch(a: argparse.Namespace) -> int:
    from pec import batch as B  # noqa: PLC0415
    from pec.store import connect  # noqa: PLC0415
    models = _models(a.model)
    if a.ci:
        entries = B.load_entries(a.entries, a.only)
        wf = B.generate_ci_workflow(entries, models, a.limit)
        out = Path(a.ci_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(wf)
        print(f"wrote {out}: {len(entries)} jobs. Add secrets: "
              + ", ".join(sorted({B.CI_SECRETS[m.split(':')[0]] for m in {**B.CI_DEFAULT_MODELS, **models}.values()})))
        return 0
    db = connect(a.db)
    if a.resume:
        batch_id = a.resume
    else:
        batch_id = B.create_batch(db, a.entries, a.only, models, a.limit)
    print(f"batch {batch_id}. Keep the lid open and the laptop plugged in; the batch pauses on battery.", flush=True)
    status = B.run_batch(a.db, batch_id, max_hours=a.max_hours, between=a.between,
                         on_status=lambda s: print(f"[{batch_id}] {s}", flush=True))
    if a.result_dir:
        _write_ci_result(a, db, batch_id)
    from pec import report as R  # noqa: PLC0415
    p = R.write_morning_report(db, batch_id, a.report_out)
    print(f"batch {batch_id}: {status}. Report: {p}")
    return 0 if status in ("done", "time_limit") else 2


def _write_ci_result(a: argparse.Namespace, db, batch_id: str) -> None:
    from pec import report as R  # noqa: PLC0415
    row = db.execute("SELECT e.entry, e.run_id, e.category, e.status, e.reason, r.covered, r.parity, r.calls, r.seconds"
                     " FROM batch_entries e LEFT JOIN batch_results r USING (batch_id, entry) WHERE e.batch_id=?",
                     (batch_id,)).fetchone()
    if row:
        res = {"entry": row[0], "run_id": row[1] or "", "category": row[2], "status": row[3], "reason": row[4],
               "covered": bool(row[5]), "parity": row[6] or "not_run", "calls": row[7] or 0, "seconds": row[8] or 0.0}
        R.write_result_bundle(db, a.result_dir, res)


def _cmd_report(a: argparse.Namespace) -> int:
    from pec import report as R  # noqa: PLC0415
    from pec.store import connect  # noqa: PLC0415
    db = connect(a.db)
    batch_id = a.batch_id or (db.execute("SELECT batch_id FROM batches ORDER BY created_at DESC LIMIT 1").fetchone() or [None])[0]
    if not batch_id:
        print("no batches yet")
        return 1
    print(R.write_morning_report(db, batch_id, a.out))
    return 0


def _cmd_export(a: argparse.Namespace) -> int:
    from pec import report as R  # noqa: PLC0415
    from pec.store import connect  # noqa: PLC0415
    print(R.write_export(connect(a.db), a.run_id, a.out or f"demo/{a.run_id}.json"))
    return 0


def _cmd_import(a: argparse.Namespace) -> int:
    from pec import report as R  # noqa: PLC0415
    from pec.store import connect  # noqa: PLC0415
    print(json.dumps(R.import_workflow_run(connect(a.db), a.workflow_run, a.batch_id)))
    return 0


def _cmd_doctor(a: argparse.Namespace) -> int:
    from pec import doctor as D  # noqa: PLC0415
    d = D.doctor()
    print(json.dumps(d, indent=1) if a.json else D.render(d))
    return 0


# ---------------------------------------------------------------- check-register --reference

def reference_pass(db, limit: int = 10, check: Callable[[str], tuple[str, str]] | None = None,
                   entries_file: str = "entries.yaml") -> list[tuple[str, str]]:
    """For entries that passed the static pass and have no reference_status yet, check the reference
    source builds. Writes `register_checks.reference_status` ('build_ok' or 'build_failed') and returns the rows."""
    check = check or (lambda e: _default_reference_check(e, entries_file))
    names = [r[0] for r in db.execute("SELECT entry FROM register_checks WHERE static_status='pass'"
                                      " AND reference_status IS NULL ORDER BY entry LIMIT ?", (limit,))]
    out = []
    for n in names:
        try:
            status, reason = check(n)
        except Exception as ex:  # noqa: BLE001
            status, reason = "build_failed", f"{type(ex).__name__}: {ex}"[:200]
        with db:
            db.execute("UPDATE register_checks SET reference_status=? WHERE entry=?",
                       (status if status == "build_ok" else f"{status}: {reason}", n))
        out.append((n, status))
    return out


def _default_reference_check(name: str, entries_file: str) -> tuple[str, str]:
    import tempfile  # noqa: PLC0415

    from pec import register as REG  # noqa: PLC0415
    from pec.nodes import reference as REF  # noqa: PLC0415
    entry = next(e for e in REG.read_entries(entries_file) if e["entry"] == name)
    with tempfile.TemporaryDirectory() as tmp:
        co = REF.checkout(entry, Path(tmp) / "src")
        r = REF.build_image(entry, co)
        REF.delete_image(REF.image_tag(entry))
    return ("build_ok", "") if r.get("ok", True) else ("build_failed", str(r)[:200])


def _cmd_check_register_reference(orig: Callable[[argparse.Namespace], int]):
    def run(a: argparse.Namespace) -> int:
        if not getattr(a, "reference", False):
            return orig(a)
        if not a.foreground:        # background job: relaunch ourselves detached, log next to the db
            log = Path(a.db).with_suffix(".reference.log")
            log.parent.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, "-m", "pec.cli", "check-register", "--reference", "--foreground", "--db", a.db,
                   "--entries", a.entries, "--limit", str(a.limit)]
            p = subprocess.Popen(cmd, stdout=open(log, "ab"), stderr=subprocess.STDOUT, start_new_session=True)  # noqa: SIM115
            print(f"reference pass started in the background (pid {p.pid}); log: {log}")
            return 0
        from pec.store import connect  # noqa: PLC0415
        from pec import laptop  # noqa: PLC0415
        laptop.lower_priority()
        for n, s in reference_pass(connect(a.db), a.limit, entries_file=a.entries):
            print(n, s, flush=True)
        return 0
    return run


def register(sub: argparse._SubParsersAction) -> None:
    cr = sub.choices.get("check-register")
    if cr is not None:
        cr.add_argument("--reference", action="store_true", help="background reference-build pass (W8)")
        cr.add_argument("--foreground", action="store_true", help="with --reference: run here, not detached")
        cr.add_argument("--limit", type=int, default=10, help="with --reference: entries to check")
        cr.set_defaults(fn=_cmd_check_register_reference(cr.get_default("fn")))

    b = sub.add_parser("batch", help="run entries unattended (spec §11.9), or write a CI workflow with --ci")
    b.add_argument("entries", nargs="?", default="entries.yaml")
    b.add_argument("--db", default=DB_DEFAULT)
    b.add_argument("--resume", metavar="BATCH_ID")
    b.add_argument("--only", action="append", help="run only this entry (repeatable)")
    b.add_argument("--model", action="append", metavar="ROLE=PROVIDER:MODEL")
    b.add_argument("--limit", type=int)
    b.add_argument("--max-hours", type=float)
    b.add_argument("--between", metavar="HH:MM-HH:MM", help="only run inside this daily window, e.g. 22:00-07:00")
    b.add_argument("--report-out", default="MORNING_REPORT.md")
    b.add_argument("--result-dir", help="write result.json here (used by CI jobs)")
    b.add_argument("--ci", action="store_true", help="write a GitHub Actions workflow, one job per entry")
    b.add_argument("--ci-out", default=".github/workflows/pec-batch.yml")
    b.set_defaults(fn=_cmd_batch)

    r = sub.add_parser("report", help="write MORNING_REPORT.md for a batch")
    r.add_argument("batch_id", nargs="?", help="default: the latest batch")
    r.add_argument("--db", default=DB_DEFAULT)
    r.add_argument("--out", default="MORNING_REPORT.md")
    r.set_defaults(fn=_cmd_report)

    e = sub.add_parser("export", help="export one run as JSON for the Demo page")
    e.add_argument("run_id")
    e.add_argument("--db", default=DB_DEFAULT)
    e.add_argument("--out")
    e.set_defaults(fn=_cmd_export)

    i = sub.add_parser("import", help="load results from a GitHub Actions run (id, URL, or a folder of artifacts)")
    i.add_argument("workflow_run")
    i.add_argument("--db", default=DB_DEFAULT)
    i.add_argument("--batch-id")
    i.set_defaults(fn=_cmd_import)

    d = sub.add_parser("doctor", help="chip, RAM, Docker VM memory, free disk, largest local model that fits")
    d.add_argument("--json", action="store_true")
    d.set_defaults(fn=_cmd_doctor)
