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


# ---------------------------------------------------------------- W5: M9 decision and templated reasons (spec 6.1, 11.2)

REASONS = {
    "covered": "Covered: the built eval passes M1, C1 and C2, and its dataset and scorer reproduce the reference's verdicts on {n} shared samples (kappa {kappa}).",
    "not_benchmark": "Benchmark mode is off, so no reference run was made and M9 is not decided. Build result: {detail}.",
    "no_usable_paper": "No usable paper for this entry, so nothing was built.",
    "dataset_unreachable": "Scout could not reach the dataset ({detail}).",
    "prefetch_failed": "Prefetch failed: {detail}.",
    "reader_failed": "Reader failed: {detail}.",
    "no_usable_text": "The paper's PDF has no usable text ({detail}); nothing was built.",
    "daily_cap": "A provider's daily cap was reached ({detail}); the entry waits for the reset.",
    "cap_reached": "The run's spend or token cap was reached ({detail}); the entry stopped.",
    "ollama_down": "The model server did not answer ({detail}); the entry should be retried.",
    "docker_down": "Docker did not answer ({detail}); the entry should be retried.",
    "no_template": "No template exists for category {detail}; nothing to build from.",
    "build_failed": "The Builder's eval did not pass the Tester after {detail}.",
    "reference_build_failed": "The reference could not be built into an image: {detail}.",
    "reference_run_failed": "The reference did not run on the shared samples: {detail}.",
    "reference_unavailable": "M2/M9 unavailable: the reference did not score the shared sample ids ({detail}).",
    "our_replay_failed": "Our eval could not score the recorded reference outputs: {detail}.",
    "dataset_parity_fail": "Dataset parity failed: {detail}.",
    "scorer_parity_fail": "Scorer parity failed: kappa {kappa} is below K0 {k0} ({detail}).",
    "inconclusive": "Scorer parity is inconclusive on both target models: fewer than 5 correct or 5 incorrect reference verdicts.",
    "gate_power_low": "Our scorer matched the reference, but a negative control also passed, so the gate's power is too low to count it.",
}


def decide_m9(*, benchmark: bool, failure: tuple[str, str] | None, verdict: dict | None) -> dict:
    """One result for M9. `failure` = (reason_code, detail) from the first failing step before the parity check;
    `verdict` = judge_parity() output. Returns covered, parity, reason_code, reason (templated), failing_step."""
    def out(covered: bool, parity_status: str, code: str, step: str | None, **kw) -> dict:
        kw.setdefault("detail", ""); kw.setdefault("n", 0); kw.setdefault("kappa", None); kw.setdefault("k0", DEFAULT_K0)
        return {"covered": covered, "parity": parity_status, "reason_code": None if covered else code,
                "failing_step": step, "reason": REASONS[code].format(**kw), "detail": kw["detail"]}

    if failure:
        code, detail = failure
        step = {"build_failed": "builder/tester", "reference_build_failed": "reference", "reference_run_failed": "reference",
                "reference_unavailable": "reference"}.get(code, code.split("_")[0])
        return out(False, "unavailable" if code.startswith(("reference", "our_replay")) else "not_run", code, step, detail=detail)
    if not benchmark or verdict is None:
        return out(False, "not_run", "not_benchmark", None, detail="passed")
    sc, ds = verdict["scorer_parity"], verdict["dataset_parity"]
    kw = {"n": sc.get("n", 0), "kappa": sc.get("kappa"), "k0": sc.get("k0", DEFAULT_K0)}
    if not ds["pass"]:
        bad = ds["mismatches"][:2]
        return out(False, "fail", "dataset_parity_fail", "dataset_parity",
                   detail=f"{len(ds['mismatches'])} field mismatches on {ds['shared']} shared ids, e.g. {bad}", **kw)
    if verdict["status"] == "pass":
        return out(True, "pass", "covered", None, **kw)
    if sc["status"] == "inconclusive":
        return out(False, "inconclusive", "inconclusive", "scorer_parity", **kw)
    if not verdict["negative_controls"]["gate_power_ok"]:
        return out(False, "fail", "gate_power_low", "scorer_parity", **kw)
    return out(False, "fail", "scorer_parity_fail", "scorer_parity",
               detail=f"disagreeing ids: {sc.get('disagreements', [])[:5]}", **kw)
