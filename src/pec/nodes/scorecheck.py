"""Score check node (spec §6.1): mark reported scores verified or unverified. Code only.

A score is `verified` when both extraction passes (text and table) found it AND its
raw snippet contains the number. Unverified scores are kept; the report flags them
and the paper comparison skips them.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from pec.contracts import ReportedScore, Spec
from pec.nodes.reader import snippet_has_number


def is_verified(score: ReportedScore) -> bool:
    return {"text", "table"} <= set(score["passes"]) and snippet_has_number(score["snippet"], score["value"])


def check_scores(spec: Spec) -> Spec:
    """Return a copy of `spec` with every `reported_scores[i].verified` set."""
    out: Spec = dict(spec)  # type: ignore[assignment]
    out["reported_scores"] = [{**s, "verified": is_verified(s)} for s in spec["reported_scores"]]  # type: ignore[typeddict-item]
    return out


def run_scorecheck(run_dir: str | Path) -> Spec:
    """Read spec.json from the run directory, write it back with `verified` set (atomic rename)."""
    path = Path(run_dir) / "spec.json"
    checked = check_scores(json.loads(path.read_text()))
    tmp = path.with_name("spec.json.tmp")
    with open(tmp, "w") as f:
        json.dump(checked, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return checked
