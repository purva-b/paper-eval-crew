import pytest

from pec import parity
from pec.nodes import judge


def _samples(verdicts, completion="ANSWER: A"):
    return {str(i): {"id": str(i), "input": f"q{i}", "choices": ["a", "b"], "target": "A", "messages": [],
                     "output": {}, "completion": completion, "store": {}, "verdict": v}
            for i, v in enumerate(verdicts)}


def test_kappa_perfect_and_chance():
    assert parity.cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    # observed agreement equals expected agreement -> 0
    assert parity.cohen_kappa([True, True, False, False], [True, False, True, False]) == pytest.approx(0.0)


def test_kappa_known_value():
    # 2x2 table a=20 b=5 c=10 d=15 (n=50): po=0.7, pe=0.5 -> kappa 0.4
    a = [True] * 25 + [False] * 25
    b = [True] * 20 + [False] * 5 + [True] * 10 + [False] * 15
    assert parity.cohen_kappa(a, b) == pytest.approx(0.4)


def test_kappa_constant_rater_is_zero():
    assert parity.cohen_kappa([True] * 6 + [False] * 6, [True] * 12) == pytest.approx(0.0)


def test_scorer_parity_needs_five_of_each_class():
    ref = {str(i): i < 4 for i in range(20)}  # only 4 correct
    r = parity.scorer_parity(ref, dict(ref), k0=0.8)
    assert r["status"] == "inconclusive" and r["kappa"] == 1.0
    ref = {str(i): i < 5 for i in range(20)}
    assert parity.scorer_parity(ref, dict(ref), k0=0.8)["status"] == "pass"


def test_scorer_parity_fails_below_k0():
    ref = {str(i): i < 10 for i in range(20)}
    ours = {k: (not v if k in {"0", "1", "2", "10", "11", "12"} else v) for k, v in ref.items()}
    r = parity.scorer_parity(ref, ours, k0=0.8)
    assert r["status"] == "fail" and r["kappa"] == pytest.approx(0.4)


def test_negative_controls_fail_on_mixed_verdicts():
    ref = _samples([True] * 8 + [False] * 12)
    ctl = parity.negative_controls(ref, k0=0.8)
    assert ctl["accept_anything"]["status"] == "fail"
    assert ctl["constant"]["status"] == "fail"
    assert ctl["gate_power_ok"]


def test_negative_control_passing_flags_low_power():
    # if every reference verdict is correct and non-empty, accept-anything matches: inconclusive, not pass
    ref = _samples([True] * 20)
    ctl = parity.negative_controls(ref, k0=0.8)
    assert ctl["accept_anything"]["status"] == "inconclusive"
    assert ctl["gate_power_ok"]  # inconclusive is not a pass; the 5/5 minimum guards it


def test_dataset_parity_detects_field_mismatch():
    ref = _samples([True, False])
    ours = _samples([True, False])
    assert parity.dataset_parity(ref, ours)["pass"]
    ours["1"]["target"] = "B"
    r = parity.dataset_parity(ref, ours)
    assert not r["pass"] and r["mismatches"][0]["field"] == "target"


def test_dataset_parity_no_shared_ids_fails():
    assert not parity.dataset_parity(_samples([True]), {})["pass"]


def test_judge_self_parity_passes_and_controls_fail():
    ref = _samples([True] * 7 + [False] * 13)
    r = judge.judge_parity(ref, ref)
    assert r["status"] == "pass"
    assert r["negative_controls"]["gate_power_ok"]


def test_judge_accept_anything_scorer_as_ours_fails():
    ref = _samples([True] * 7 + [False] * 13)
    ours = {k: {**v, "verdict": True} for k, v in ref.items()}
    assert judge.judge_parity(ref, ours)["status"] == "fail"
