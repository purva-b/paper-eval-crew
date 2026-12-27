"""Judge: parity math only (spec 6.1 Judge, 11.2 M9). The templated reasons and checklist items are day 6.

Takes samples from `parity.load_samples` for the reference and for our side (or the replay of the
reference), and produces the M9 verdict, including the two negative controls.
"""

from __future__ import annotations

from pec import parity

DEFAULT_K0 = 0.8  # [MEASURE THIS] spec 11.2 M9: set from reference-vs-itself and the negative controls


def judge_parity(ref_samples: dict[str, dict], our_samples: dict[str, dict], k0: float = DEFAULT_K0) -> dict:
    ds = parity.dataset_parity(ref_samples, our_samples)
    ref_v = {i: bool(s["verdict"]) for i, s in ref_samples.items() if s["verdict"] is not None}
    our_v = {i: bool(s["verdict"]) for i, s in our_samples.items() if s["verdict"] is not None}
    sc = parity.scorer_parity(ref_v, our_v, k0)
    ctl = parity.negative_controls(ref_samples, k0)
    if not ctl["gate_power_ok"]:
        note = "gate power too low: a negative control passed"
    else:
        note = ""
    status = "pass" if ds["pass"] and sc["status"] == "pass" and ctl["gate_power_ok"] else (
        "inconclusive" if ds["pass"] and sc["status"] == "inconclusive" else "fail")
    return {"status": status, "dataset_parity": ds, "scorer_parity": sc, "negative_controls": ctl, "note": note,
            "claim": "our dataset and scorer reproduce the reference's verdicts on these samples; "
                     "prompts and solvers are not compared"}
