import json

import pytest

from pec import models
from pec.nodes import reader, scorecheck

PAGE = "Table 4: Solver Dev Test\nHuman solver 89.3 91.7\nESIM 53.9 48.9\nOther 1.1 2.2 3.3\n"


def test_parse_model_splits_on_first_colon():
    assert models.parse_model("openrouter:meta/llama:free") == ("openrouter", "meta/llama:free")
    assert models.parse_model("ollama:qwen2.5-coder:7b") == ("ollama", "qwen2.5-coder:7b")


@pytest.mark.parametrize("bad", ["nocolon", ":x", "ollama:", "nope:model"])
def test_parse_model_rejects(bad):
    with pytest.raises((ValueError, models.UnknownProvider)):
        models.parse_model(bad)


def test_role_defaults_and_override():
    assert models.role_model("reader") == models.FREE_DEFAULTS["reader"]
    assert models.role_model("builder", {"builder": "groq:x"}) == "groq:x"
    assert models.role_model("baseline", {"builder": "groq:x"}) == "groq:x"  # baseline follows builder


def test_factory_points_at_proxy_without_retries():
    m = models.make_chat_model("ollama:qwen2.5:0.5b", proxy_url="http://127.0.0.1:1/", secret="s3cret")
    assert str(m.openai_api_base) == "http://127.0.0.1:1/v1"
    assert m.max_retries == 0
    assert m.model_name == "qwen2.5:0.5b"


def test_inspect_model_form():
    assert models.inspect_model("ollama:llama3.2") == "openai-api/pec/llama3.2"


SPEC_REPLY = json.dumps({
    "input_type": "text", "answer_format": "choice", "scoring_rule": "accuracy", "model_graded": False,
    "grader_prompt": None, "tools_needed": [], "runs_code": False, "empty_answer_ok": False,
    "missing_details": [],
})


def _score(model, value, snippet):
    return {"task": "t", "model": model, "value": value, "snippet": snippet}


def test_reader_two_passes_and_validation(tmp_path, monkeypatch):
    tables = [[[["Solver Dev Test"], ["Human solver 89.3 91.7\nESIM 53.9 48.9\nOther 1.1 2.2 3.3"]]]]
    monkeypatch.setattr(reader, "read_pages", lambda p: ([PAGE], tables))
    text_reply = json.dumps({"scores": [
        _score("Human solver", 89.3, "Human solver 89.3 91.7"),
        _score("ESIM", 53.9, "ESIM 53.9 48.9"),
        _score("Ghost", 99.9, "Ghost 99.9"),             # snippet not on the page: dropped
        _score("Other", 7.0, "Other 1.1 2.2 3.3"),       # number not in snippet: dropped
    ]})
    table_reply = json.dumps({"scores": [_score("Human solver", 89.3, "Human solver 89.3 91.7")]})
    llm = models.ScriptedChatModel(replies=[SPEC_REPLY, text_reply, table_reply])
    spec = reader.run_reader("x.pdf", entry="demo-eval", task_name="demo", llm=llm, out_dir=tmp_path)
    assert spec["answer_format"] == "choice" and spec["empty_answer_ok"] is False
    by_model = {s["model"]: s for s in spec["reported_scores"]}
    assert set(by_model) == {"Human solver", "ESIM"}
    assert by_model["Human solver"]["passes"] == ["table", "text"]
    assert by_model["ESIM"]["passes"] == ["text"]
    assert json.loads((tmp_path / "spec.json").read_text())["entry"] == "demo-eval"
    plan = json.loads((tmp_path / "plan.json").read_text())
    assert plan["order"][0].endswith("eval.yaml") and "src/demo_eval/demo_eval.py" in plan["order"]

    checked = scorecheck.run_scorecheck(tmp_path)
    ver = {s["model"]: s["verified"] for s in checked["reported_scores"]}
    assert ver == {"Human solver": True, "ESIM": False}
    assert json.loads((tmp_path / "spec.json").read_text())["reported_scores"][0]["verified"] is True


def test_reader_repairs_invalid_json_once():
    bad = json.dumps({"input_type": "video"})
    llm = models.ScriptedChatModel(replies=[bad, SPEC_REPLY])
    out = reader._ask_json(llm, "spec", reader.SPEC_SCHEMA, "s", "u", reader.validate_spec_fields)
    assert out["answer_format"] == "choice"
    with pytest.raises(reader.ReaderError):
        reader._ask_json(models.ScriptedChatModel(replies=[bad, bad]), "spec", reader.SPEC_SCHEMA, "s", "u",
                         reader.validate_spec_fields)


def test_snippet_has_number_is_exact():
    assert reader.snippet_has_number("ESIM 53.9±0.4", 53.9)
    assert not reader.snippet_has_number("ESIM 153.9", 53.9)
    assert not reader.snippet_has_number("ESIM 53.95", 53.9)


def test_scorecheck_needs_both_passes_and_number():
    s = {"task": "t", "model": "m", "value": 5.0, "page": 1, "snippet": "m 5.0", "passes": ["text"], "verified": False}
    assert not scorecheck.is_verified(s)
    assert scorecheck.is_verified({**s, "passes": ["text", "table"]})
    assert not scorecheck.is_verified({**s, "passes": ["text", "table"], "snippet": "m 6.0"})
