"""Dataset and scorer parity (spec 11.2 M9). Host side, pure Python plus Inspect log reading.

Dataset parity: for shared sample ids, input, choices and target are equal.
Scorer parity: per-sample verdicts of two scorers on the same recorded outputs, Cohen's kappa, and the
5-correct / 5-incorrect minimum on the reference verdicts. Two negative controls must fail.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

CORRECT_VALUES = {"C", "c", 1, 1.0, True, "1", "correct", "CORRECT"}
MIN_PER_CLASS = 5


def is_correct(value) -> bool:
    return value in CORRECT_VALUES if not isinstance(value, (dict, list)) else False


def _text(inp) -> str:
    if isinstance(inp, str):
        return inp
    return "\n".join(f"{m.get('role')}: {m.get('content')}" if isinstance(m, dict) else str(m) for m in inp)


def load_samples(log_path: str | Path) -> dict[str, dict]:
    """Read an Inspect log into {id: {input, choices, target, messages, output, store, verdict, completion}}.
    Only the host reads logs; it never executes code named by them."""
    from inspect_ai.log import read_eval_log

    log = read_eval_log(str(log_path))
    out: dict[str, dict] = {}
    for s in log.samples or []:
        score = next(iter((s.scores or {}).values()), None)
        target = s.target if isinstance(s.target, str) else list(s.target)
        out[str(s.id)] = {
            "id": str(s.id),
            "input": _text(s.input if isinstance(s.input, str) else [m.model_dump(mode="json") for m in s.input]),
            "choices": list(s.choices or []),
            "target": target,
            "messages": [m.model_dump(mode="json") for m in s.messages],
            "output": s.output.model_dump(mode="json"),
            "completion": s.output.completion,
            "store": dict(s.store or {}),
            "verdict": None if score is None else is_correct(score.value),
            "score_value": None if score is None else score.value,
            "error": bool(s.error),
        }
    return out


def write_replay(samples: dict[str, dict], path: str | Path) -> None:
    """The recorded messages/output/store the replay solver restores (also the stored reference samples)."""
    rec = {i: {"messages": s["messages"], "output": s["output"], "store": s["store"], "verdict": s["verdict"]}
           for i, s in samples.items()}
    p = Path(path)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(rec))
    os.replace(tmp, p)


def dataset_parity(ref: dict[str, dict], ours: dict[str, dict]) -> dict:
    shared = sorted(set(ref) & set(ours))
    diffs = []
    for i in shared:
        for f in ("input", "choices", "target"):
            if ref[i][f] != ours[i][f]:
                diffs.append({"id": i, "field": f, "ref": ref[i][f], "ours": ours[i][f]})
    return {"shared": len(shared), "ref_only": len(set(ref) - set(ours)), "ours_only": len(set(ours) - set(ref)),
            "mismatches": diffs, "pass": bool(shared) and not diffs}


def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    """Cohen's kappa for two binary raters. If expected agreement is 1 (both constant and equal) it is 1.0."""
    if len(a) != len(b) or not a:
        raise ValueError("verdict lists must be the same non-zero length")
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    if pe == 1:
        return 1.0 if po == 1 else 0.0
    return (po - pe) / (1 - pe)


def class_counts(verdicts: list[bool]) -> tuple[int, int]:
    return sum(verdicts), len(verdicts) - sum(verdicts)


def scorer_parity(ref_verdicts: dict[str, bool], our_verdicts: dict[str, bool], k0: float) -> dict:
    """Pass when kappa >= k0 and the reference verdicts hold >= 5 correct and >= 5 incorrect;
    below the 5/5 minimum the result is 'inconclusive' (spec 11.2 M9)."""
    ids = sorted(set(ref_verdicts) & set(our_verdicts))
    if not ids:
        return {"status": "fail", "reason": "no shared sample ids", "n": 0, "kappa": None}
    r = [ref_verdicts[i] for i in ids]
    o = [our_verdicts[i] for i in ids]
    kappa = cohen_kappa(r, o)
    n_c, n_i = class_counts(r)
    agree = sum(x == y for x, y in zip(r, o))
    out = {"n": len(ids), "kappa": round(kappa, 4), "k0": k0, "ref_correct": n_c, "ref_incorrect": n_i,
           "agreement": round(agree / len(ids), 4), "disagreements": [i for i, x, y in zip(ids, r, o) if x != y]}
    if min(n_c, n_i) < MIN_PER_CLASS:
        out.update(status="inconclusive", reason=f"need >= {MIN_PER_CLASS} correct and incorrect reference verdicts")
    else:
        out.update(status="pass" if kappa >= k0 else "fail", reason="")
    return out


# Negative controls (spec 11.2 M9): scorers that must NOT reach parity with the reference.
def control_accept_anything(samples: dict[str, dict]) -> dict[str, bool]:
    return {i: bool((s["completion"] or "").strip()) for i, s in samples.items()}


def control_constant(samples: dict[str, dict], value: bool = True) -> dict[str, bool]:
    return {i: value for i in samples}


def negative_controls(ref_samples: dict[str, dict], k0: float) -> dict:
    ref_v = {i: bool(s["verdict"]) for i, s in ref_samples.items()}
    res = {}
    for name, verdicts in (("accept_anything", control_accept_anything(ref_samples)),
                           ("constant", control_constant(ref_samples))):
        r = scorer_parity(ref_v, verdicts, k0)
        r["control_failed_as_required"] = r["status"] != "pass"
        res[name] = r
    res["gate_power_ok"] = all(v["control_failed_as_required"] for v in res.values())
    return res
