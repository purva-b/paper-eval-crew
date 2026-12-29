"""Per-model provider routing: the Builder can use Gemini while targets stay on Ollama."""

import importlib.util
import json
from pathlib import Path

import pytest

from pec import models

PROXY = Path(__file__).resolve().parents[1] / "src/pec/proxy/proxy.py"


def test_routes_for_mixed_providers():
    routes, keys = models.routes_for(
        ["gemini:gemini-3.5-flash-lite", "ollama:qwen2.5:0.5b"], environ={"GEMINI_API_KEY": "x"})
    assert routes["gemini-3.5-flash-lite"][1] == "GEMINI_API_KEY"
    assert routes["qwen2.5:0.5b"] == ["http://host.docker.internal:11434/v1", None, "ollama"]
    assert routes["gemini-3.5-flash-lite"][2] == "gemini"
    assert keys == ["GEMINI_API_KEY"]


def test_missing_key_is_a_clear_reason():
    with pytest.raises(models.MissingKey, match="missing_key:gemini:GEMINI_API_KEY"):
        models.routes_for(["gemini:gemini-3.5-flash-lite"], environ={})


def load_proxy(monkeypatch, routes):
    monkeypatch.setenv("PEC_SECRET", "s")
    monkeypatch.setenv("UPSTREAM", "http://ollama.local/v1")
    monkeypatch.setenv("UPSTREAM_KEY", "")
    monkeypatch.setenv("ROUTES", json.dumps(routes))
    monkeypatch.setenv("GEMINI_API_KEY", "gem-key")
    spec = importlib.util.spec_from_file_location("proxy_under_test", PROXY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_gemini_thought_signature_round_trip(monkeypatch):
    p = load_proxy(monkeypatch, {})
    resp = {"choices": [{"message": {"tool_calls": [
        {"id": "call_1", "function": {"name": "read_file"}, "extra_content": {"google": {"thought_signature": "SIG1"}}}]}}]}
    assert p.remember_thought_signatures(resp) == 1
    req = {"messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "tool_calls": [{"id": "call_1", "function": {"name": "read_file"}},
                                             {"id": "recovered_9", "function": {"name": "write_file"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "x"}]}
    out = p.add_thought_signatures(req)
    calls = out["messages"][1]["tool_calls"]
    assert calls[0]["extra_content"]["google"]["thought_signature"] == "SIG1"
    assert calls[1]["extra_content"]["google"]["thought_signature"] == p.SKIP_SIGNATURE


def test_proxy_routes_by_model_and_reads_key_by_name(monkeypatch):
    p = load_proxy(monkeypatch, {"gemini-3.5-flash-lite": ["https://gemini.example/openai", "GEMINI_API_KEY"],
                                 "qwen2.5:0.5b": ["http://ollama.local/v1", None]})
    assert p.route("gemini-3.5-flash-lite") == ("https://gemini.example/openai", "gem-key")
    assert p.route("qwen2.5:0.5b") == ("http://ollama.local/v1", "")
    assert p.route("unlisted") == ("http://ollama.local/v1", "")  # falls back to UPSTREAM


def test_budget_provider_is_per_model(monkeypatch):
    monkeypatch.setenv("PROVIDER", "gemini")
    p = load_proxy(monkeypatch, {"gemini-3.5-flash-lite": ["https://g", "GEMINI_API_KEY", "gemini"],
                                 "qwen2.5:0.5b": ["http://ollama.local/v1", None, "ollama"]})
    assert p.provider_of("qwen2.5:0.5b") == "ollama"   # was priced as gemini:qwen2.5:0.5b and blocked
    assert p.provider_of("gemini-3.5-flash-lite") == "gemini"
