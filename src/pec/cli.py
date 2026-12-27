"""pec command line. W1 owns: check-register, scout, prefetch, classify."""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path


def _cmd_check_register(a: argparse.Namespace) -> int:
    from pec import register as R
    f = R.LiveFetcher()
    entries = R.fetch_entries(f)
    R.write_entries(entries, a.entries)
    scan = R.load_scan_categories(a.candidates)
    results = R.check_all(entries, f, scan)
    from pec.store import connect
    db = connect(a.db)
    R.store_results(db, results)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(R.render_markdown(results, datetime.date.today().isoformat()))
    Path(a.out).with_suffix(".json").write_text(json.dumps([R.result_to_json(r) for r in results], indent=1))
    print(json.dumps(R.summarize(results), indent=1))
    return 0


def _find(a: argparse.Namespace):
    from pec import register as R
    entries = {e["entry"]: e for e in R.read_entries(a.entries)}
    if a.entry not in entries:
        sys.exit(f"entry {a.entry!r} not in {a.entries}")
    return R, entries[a.entry]


def _cmd_scout(a: argparse.Namespace) -> int:
    from pec.nodes import scout
    R, e = _find(a)
    out = scout.run(e, Path(a.run_dir), R.LiveFetcher(), R.load_scan_categories(a.candidates).get(e["entry"]))
    print(json.dumps(out, indent=1))
    return 0


def _cmd_prefetch(a: argparse.Namespace) -> int:
    from pec.nodes import prefetch
    out = prefetch.run(Path(a.run_dir), run_id=a.run_id, db_path=a.db)
    print(json.dumps({k: (v if k != "sample_ids" else f"{len(v)} ids") for k, v in out.items()}, indent=1))
    return 0


def _cmd_classify(a: argparse.Namespace) -> int:
    from pec.nodes import classify
    out = classify.run(Path(a.run_dir))
    print(json.dumps(out, indent=1))
    return 0


def _cmd_classify_all(a: argparse.Namespace) -> int:
    from pec import register as R
    from pec.nodes import classify_eval as CE
    results = json.loads(Path(a.static_json).read_text())
    entries = {e["entry"]: e for e in R.read_entries(a.entries)}
    samples = CE.collect(results, entries)
    md, stats = CE.compare_markdown(results, samples)
    Path("docs/classify_vs_scan.md").write_text(md)
    Path("docs/classify_label_sheet.md").write_text(CE.label_sheet(results, samples, entries))
    print(json.dumps(stats, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="pec")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check-register", help="static pass over every Register entry")
    c.add_argument("--entries", default="entries.yaml")
    c.add_argument("--candidates", default="REGISTER_CANDIDATES.md")
    c.add_argument("--db", default="runs/pec.sqlite")
    c.add_argument("--out", default="docs/register_static.md")
    c.set_defaults(fn=_cmd_check_register)

    for name, fn in (("scout", _cmd_scout), ("prefetch", _cmd_prefetch), ("classify", _cmd_classify)):
        s = sub.add_parser(name)
        s.add_argument("run_dir", help="runs/<run_id>")
        if name == "scout":
            s.add_argument("entry")
            s.add_argument("--entries", default="entries.yaml")
            s.add_argument("--candidates", default="REGISTER_CANDIDATES.md")
        if name == "prefetch":
            s.add_argument("--run-id", default=None)
            s.add_argument("--db", default="runs/pec.sqlite")
        s.set_defaults(fn=fn)

    c = sub.add_parser("classify-all", help="informational: Classify vs scan categories, and the label sheet")
    c.add_argument("--static-json", default="docs/register_static.json")
    c.add_argument("--entries", default="entries.yaml")
    c.set_defaults(fn=_cmd_classify_all)

    from pec import cli_batch; cli_batch.register(sub)  # noqa: E702  W8: batch, report, export, import, doctor
    from pec import cli_serve; cli_serve.add_parser(sub)  # W7
    from pec import cli_run; cli_run.register(sub)  # noqa: E702  W5: run, status, resume, cancel, approve

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
