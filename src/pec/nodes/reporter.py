"""Reporter (spec 6.1, 9.1): REPORT.md, the submission package (zip) and a Register issue draft.
Template code, no model. Reads only files the earlier nodes wrote."""

from __future__ import annotations

import json
import os
import time
import zipfile
from pathlib import Path
from typing import Any

SKIP_DIRS = {"__pycache__", "logs", ".pytest_cache", ".git"}


def _j(p: Path) -> Any:
    return json.loads(p.read_text()) if p.exists() else None


def _atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def make_package(workdir: Path, dest: Path) -> int:
    """Zip the eval repo (no logs, no caches). Returns the number of files."""
    tmp = dest.with_name(dest.name + ".tmp")
    n = 0
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(workdir.rglob("*")):
            if f.is_file() and not (SKIP_DIRS & set(f.relative_to(workdir).parts)):
                z.write(f, f"{workdir.name}/{f.relative_to(workdir)}")
                n += 1
    os.replace(tmp, dest)
    return n


def write_report(ctx: Any, workdir: Path | None) -> None:
    rd: Path = ctx.run_dir
    entry = _j(rd / "entry.json") or {"entry": ctx.config.get("entry"), "arxiv": None}
    judge = _j(rd / "judge.json") or {}
    spec, cat = _j(rd / "spec.json"), _j(rd / "category.json")
    sc = _j(rd / "scorecheck.json")
    counts = ctx.proxy_counts()
    stages = ctx.db.execute("SELECT stage, attempt, status, started_at, ended_at, tokens FROM stages WHERE run_id=? ORDER BY rowid",
                            (ctx.run_id,)).fetchall()
    guard = ctx.db.execute("SELECT decision, COUNT(*) FROM guard_log WHERE run_id=? GROUP BY decision", (ctx.run_id,)).fetchall()
    L: list[str] = [f"# Report: {entry['entry']}", ""]
    covered = bool(judge.get("covered"))
    L += [f"**Result (M9, Register coverage): {'COVERED' if covered else 'NOT COVERED'}**", "",
          f"- Reason: {judge.get('reason', 'n/a')}",
          f"- Failing step: {judge.get('failing_step') or 'none'}",
          f"- Mode: {'benchmark' if ctx.config.get('benchmark') else 'normal (no reference run)'}",
          f"- Paper: {entry.get('arxiv')}", ""]
    if cat:
        L += [f"## Category", f"{cat['category']} (ranked {', '.join(cat['ranked'])}); evidence {cat['evidence']}", ""]
    if spec:
        L += ["## What the Reader found",
              f"- answer_format `{spec['answer_format']}`, input `{spec['input_type']}`, model graded {spec['model_graded']}",
              f"- scoring rule: {spec['scoring_rule']}"]
        if sc:
            L.append(f"- reported scores: {sc['total']} found, {sc['verified']} verified, {sc['total'] - sc['verified']} unverified "
                     "(unverified scores are kept and flagged, and skipped in any comparison with the paper)")
        L.append("")
    builds = sorted(rd.glob("builder_*.json"))
    testers = sorted(rd.glob("tester_*.json"), key=lambda p: int(p.stem.split("_")[1]))
    if builds:
        L += ["## Build and test"]
        for b in builds:
            att = b.stem.split("_")[1]
            bj, tj = _j(b), _j(rd / f"tester_{att}.json")
            L.append(f"- attempt {att}: Builder {bj['steps']} steps, in-Builder pytest ok={bj['pytest_ok']}, eval ok={bj['eval_ok']}; "
                     + (f"Tester pass={tj['pass']}" + (f" ({'; '.join(tj['reasons'])[:200]})" if tj and tj['reasons'] else "") if tj else "Tester not run"))
        if testers and _j(testers[-1]) and _j(testers[-1]).get("c1"):
            t = _j(testers[-1])
            L += ["", f"Last Tester run: C1 {t['c1']}, C2 {t['c2']}"]
        L.append("")
    v = judge.get("verdict")
    if v:
        ds, scp, ctl = v["dataset_parity"], v["scorer_parity"], v["negative_controls"]
        L += ["## Parity with the reference (M9)",
              f"- Target model: {v.get('target_model')}",
              f"- Dataset parity: {'pass' if ds['pass'] else 'FAIL'} ({ds['shared']} shared ids, {len(ds['mismatches'])} mismatches)",
              f"- Scorer parity: {scp['status']}, kappa {scp.get('kappa')} (K0 {scp.get('k0')}), "
              f"{scp.get('ref_correct')} correct / {scp.get('ref_incorrect')} incorrect reference verdicts, agreement {scp.get('agreement')}",
              f"- Negative controls (must fail): accept-anything kappa {ctl['accept_anything'].get('kappa')}, "
              f"constant kappa {ctl['constant'].get('kappa')}; gate power ok: {ctl['gate_power_ok']}",
              "", "A pass means our dataset and scorer reproduce the reference's verdicts on these samples. "
              "Prompts and solvers are not compared. With few samples it means 'not clearly different', not 'equal'.", ""]
    L += ["## Measurements",
          f"- Model calls through the proxy: {counts['calls']} ({counts['ok']} ok), tokens {counts['tokens']}, by model {counts['by_model']}",
          f"- Wall time: {round((_j(rd / 'wall.json') or {}).get('seconds', 0) + time.time() - ctx.t0, 1)} s (sum over worker processes; time between a kill and its resume, and the part of a killed stage before the kill, are not counted)",
          f"- Guard decisions: {dict(guard)}", "", "| stage | attempt | status | tokens |", "|---|---|---|---|"]
    L += [f"| {s} | {a} | {st} | {tok} |" for s, a, st, _b, _e, tok in stages]
    L.append("")
    if workdir and workdir.exists():
        n = make_package(workdir, rd / "package.zip")
        L += ["## Package", f"`package.zip`: {n} files from `{workdir.name}`. Review before submitting (spec 9.1).", ""]
    _atomic(rd / "REPORT.md", "\n".join(L))
    _atomic(rd / "REGISTER_ISSUE.md", issue_draft(entry, judge, covered))


def issue_draft(entry: dict, judge: dict, covered: bool) -> str:
    """Draft only. Nothing is posted anywhere."""
    status = "reproduces the reference's verdicts on the shared samples" if covered else f"is not covered: {judge.get('reason')}"
    return (f"DRAFT (not posted)\n\nTitle: Re-implementation of `{entry['entry']}` built by the Paper-to-Eval Crew\n\n"
            f"Paper: {entry.get('arxiv')}\n\nResult: the rebuilt eval {status}\n\n"
            "The attached package.zip holds the eval repo. Prompts and solvers were not compared with the reference.\n")
