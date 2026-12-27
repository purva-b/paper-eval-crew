"""Scout (spec §6.1): Register lookup, license, dataset reachable. Code only, no model.

In benchmark mode the license is recorded and never stops the run.
Writes runs/<id>/scout.json (contracts.Scout) and scout_extra.json (the
dataset hints Prefetch needs: config, split, repo, commit, grader choice).
"""

from __future__ import annotations

import json
from pathlib import Path

from pec import register as R
from pec.contracts import Entry, Scout


def build(entry: Entry, res: R.StaticResult) -> tuple[Scout, dict]:
    hint = dict(res.dataset_hint)
    ref = res.dataset_ref
    if ref and ref.startswith("hf:"):
        rev = hint.get("revision") or hint.get("revision_pinned")
        ref = f"{ref}@{rev}" if rev else ref
    reachable = bool(ref) and not any(c in res.reasons for c in ("data_unreachable", "data_gated", "data_unresolved", "data_not_found"))
    out = Scout(entry=entry["entry"], in_register=True, license=res.license,
                dataset_reachable=reachable, dataset_ref=ref if reachable or ref else None)
    reason = ",".join(c for c in res.reasons if c.startswith("data_"))
    if reason:
        out["reason"] = reason
    extra = {"hint": hint, "repo": R.repo_slug(entry["repo_url"]), "commit": entry["commit"],
             "grader_choice": res.grader_choice, "static_status": res.static_status}
    return out, extra


def run(entry: Entry, run_dir: Path, fetcher: R.Fetcher, scan_category: str | None = None) -> Scout:
    res = R.inspect_entry(entry, fetcher, scan_category)
    out, extra = build(entry, res)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "scout.json").write_text(json.dumps(out, indent=1))
    (run_dir / "scout_extra.json").write_text(json.dumps(extra, indent=1))
    return out
