"""Validity checks C1 and C2 (spec 7.8). Pure functions; the Tester feeds them scores from its sandbox runs."""

from __future__ import annotations

import ast
import re
from collections import Counter
from pathlib import Path

NULL_LIMIT = 0.05       # starting values, to be set from day-4 data (spec 7.8) [MEASURE THIS]
EMPTY_OK_MIN = 0.95
D = 0.30                # points, as a fraction
ORACLE_MIN = 1.0

LOADERS = {"hf_dataset", "load_dataset", "hf_hub_download", "snapshot_download"}
SHA40 = re.compile(r"/[0-9a-f]{40}(/|$)")
RAW_URL = re.compile(r"""https?://(?:raw\.githubusercontent\.com|github\.com)/[^\s'"]+""")


def chance_rate(targets: list[str]) -> float:
    """Majority-class rate."""
    return max(Counter(map(str, targets)).values()) / len(targets) if targets else 0.0


def shuffle_map(targets: dict[str, str]) -> dict[str, str]:
    """Each sample gets another sample's target (cyclic shift over sorted ids). If every target is
    identical there is nothing to shuffle and the map is the identity (the check then cannot drop)."""
    ids = sorted(targets)
    if not ids:
        return {}
    shifted = ids[1:] + ids[:1]
    m = {i: targets[j] for i, j in zip(ids, shifted)}
    # make sure at least some answers actually change, else try a larger shift
    for k in range(2, len(ids)):
        if any(m[i] != targets[i] for i in ids):
            break
        shifted = ids[k:] + ids[:k]
        m = {i: targets[j] for i, j in zip(ids, shifted)}
    return m


def evaluate_c1(*, answer_format: str, empty_answer_ok: bool, null: float, shuffled: float,
                oracle: float | None, chance: float, benchmark_ref_null: float | None = None,
                null_limit: float = NULL_LIMIT, d: float = D) -> dict:
    """Scores are fractions in [0,1]. Returns {pass, checks: {name: {pass, ...}}, reasons}."""
    checks: dict[str, dict] = {}
    reasons: list[str] = []

    if answer_format == "direct":
        ok = oracle is not None and oracle >= ORACLE_MIN
        checks["oracle"] = {"pass": ok, "score": oracle, "required": ORACLE_MIN}
        if not ok:
            reasons.append(f"oracle scored {oracle}, must be 100% when answer_format=direct")
    else:
        checks["oracle"] = {"pass": True, "skipped": True, "score": oracle,
                            "note": f"required only for answer_format=direct (got {answer_format})"}

    if empty_answer_ok:
        ok = null >= EMPTY_OK_MIN
        checks["null"] = {"pass": ok, "score": null, "required_min": EMPTY_OK_MIN}
        if not ok:
            reasons.append(f"empty answer scored {null:.3f}, must be >= {EMPTY_OK_MIN} when empty_answer_ok")
    else:
        ok = null <= null_limit
        checks["null"] = {"pass": ok, "score": null, "limit": null_limit}
        if not ok:
            reasons.append(f"empty answer scored {null:.3f}, limit {null_limit}")
    if benchmark_ref_null is not None:
        ok = abs(benchmark_ref_null - null) < 1e-9
        checks["null_vs_reference"] = {"pass": ok, "ours": null, "reference": benchmark_ref_null}
        if not ok:
            reasons.append("reference scorer and ours disagree on empty answers")

    base = oracle if oracle is not None else 1.0
    required_drop = min(d, 0.5 * (base - chance))
    drop = base - shuffled
    ok = drop >= required_drop - 1e-9
    checks["shuffled"] = {"pass": ok, "score": shuffled, "baseline": base, "drop": round(drop, 4),
                          "required_drop": round(required_drop, 4), "chance": chance}
    if not ok:
        reasons.append(f"shuffled targets dropped only {drop:.3f}, need {required_drop:.3f}")
    return {"pass": all(c["pass"] for c in checks.values()), "checks": checks, "reasons": reasons}


def check_c2(repo: str | Path) -> dict:
    """C2: Hugging Face loads use revision=; raw GitHub URLs contain a commit SHA. Static scan of *.py."""
    problems: list[dict] = []
    n_loaders = 0
    for path in sorted(Path(repo).rglob("*.py")):
        if any(part in {".venv", "node_modules", ".git"} for part in path.parts):
            continue
        try:
            src = path.read_text()
            tree = ast.parse(src)
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
                if name in LOADERS:
                    n_loaders += 1
                    kw = {k.arg for k in node.keywords}
                    if "revision" not in kw and None not in kw:  # None = **kwargs, cannot tell
                        problems.append({"file": str(path), "line": node.lineno, "problem": f"{name}() without revision="})
        for m in RAW_URL.finditer(src):
            url = m.group(0)
            if "raw.githubusercontent.com" in url and not SHA40.search(url):
                problems.append({"file": str(path), "problem": f"raw URL without commit SHA: {url}"})
    return {"pass": not problems, "loaders_seen": n_loaders, "problems": problems}
