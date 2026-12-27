import json

from pec.nodes import classify, prefetch


def test_native_ids_and_comma_fallback():
    rows = [{"id": "a", "question": "q1"}, {"id": "b", "question": "q2"}]
    assert prefetch.build_ids(rows) == (["a", "b"], "native")
    rows[1]["id"] = "b,c"
    ids, src = prefetch.build_ids(rows)
    assert src == "content_hash" and ids[0] == prefetch.sha1_text("q1")


def test_duplicate_or_missing_ids_use_hash():
    assert prefetch.build_ids([{"id": "a", "q": "x"}, {"id": "a", "q": "y"}])[1] == "content_hash"
    assert prefetch.build_ids([{"question": "x"}])[1] == "content_hash"


def test_pick_fixed_is_deterministic_and_capped():
    ids = [str(i) for i in range(100)]
    a = prefetch.pick_fixed(ids)
    assert a == prefetch.pick_fixed(list(reversed(ids))) and len(a) == 20
    assert len(prefetch.pick_fixed(["1", "2"])) == 2


def test_parse_rows_formats():
    assert prefetch.parse_rows("a.csv", b"a,b\n1,2\n") == [{"a": "1", "b": "2"}]
    assert prefetch.parse_rows("a.tsv", b"a\tb\n1\t2\n")[0]["b"] == "2"
    assert prefetch.parse_rows("a.jsonl", b'{"a":1}\n{"a":2}\n')[1]["a"] == 2
    assert prefetch.parse_rows("a.json", b'{"data":[{"a":1}]}') == [{"a": 1}]


def S(fields, rows, types=None):
    return {"fields": fields, "rows": rows, "feature_types": types or {}}


def test_mcq_is_A():
    d = classify.classify(S(["question", "choices", "answer"], [{"answer": "B"}] * 3), None)
    assert d["category"] == "A" and not d["tie_broken_by_model"]


def test_image_and_audio():
    assert classify.classify(S(["image", "q"], [{}], {"image": "Image"}), None)["category"] == "D"
    assert classify.classify(S(["audio", "q"], [{}], {"audio": "Audio"}), None)["category"] == "E"


def test_long_targets_and_rubric_are_B():
    long = " ".join(["w"] * 60)
    d = classify.classify(S(["prompt", "target", "rubric"], [{"target": long}]), None)
    assert d["category"] == "B"


def test_spec_alone_and_both():
    assert classify.classify(None, {"runs_code": True})["category"] == "F"
    assert classify.classify(None, {"tools_needed": ["search"]})["category"] == "C"
    d = classify.classify(S(["question", "choices"], [{}]), {"model_graded": True, "answer_format": "free_text"})
    assert d["category"] == "B" and d["ranked"][0] == "B" and d["ranked"][1] == "A"


def test_tie_uses_hook_and_rank_follows():
    ev = {"choices_field->A": 2, "rubric_field->B": 2}
    calls = []

    def fake(evidence, tied):
        calls.append(tied)
        return "B"
    d = classify.decide(ev, fake)
    assert d["category"] == "B" and d["tie_broken_by_model"] and d["ranked"][:2] == ["B", "A"] and calls == [["A", "B"]]
    # hook returning something outside the tie is ignored
    assert classify.decide(ev, lambda e, t: "F")["tie_broken_by_model"] is False
    # no hook: prior order wins, not flagged as model-broken
    assert classify.decide(ev)["category"] == "A"


def test_no_signal_defaults_and_run_files(tmp_path):
    assert classify.classify(S(["x"], [{"x": "y"}]), None)["category"] == "A"
    (tmp_path / "prefetch_sample.json").write_text(json.dumps(S(["image"], [{}], {"image": "Image"})))
    assert classify.run(tmp_path)["category"] == "D"
    assert json.loads((tmp_path / "category.json").read_text())["category"] == "D"


import pytest


@pytest.mark.network
def test_prefetch_cti_mcq_network(tmp_path):
    import httpx
    url = "https://raw.githubusercontent.com/maveryn/cti-bench/4543e5b6560d3204e1205ced4fa286adc7452d07/data/cti-mcq.tsv"
    run = tmp_path / "r"
    run.mkdir()
    (run / "scout.json").write_text(json.dumps({"entry": "cti_mcq", "dataset_ref": f"url:{url}"}))
    (run / "scout_extra.json").write_text("{}")
    out = prefetch.run(run, db_path=str(tmp_path / "t.sqlite"))
    assert out["id_source"] == "content_hash" and len(out["sample_ids"]) == 20
