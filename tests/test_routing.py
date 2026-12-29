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
    assert routes["qwen2.5:0.5b"] == ["http://host.docker.internal:11434/v1", None]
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


def test_proxy_routes_by_model_and_reads_key_by_name(monkeypatch):
    p = load_proxy(monkeypatch, {"gemini-3.5-flash-lite": ["https://gemini.example/openai", "GEMINI_API_KEY"],
                                 "qwen2.5:0.5b": ["http://ollama.local/v1", None]})
    assert p.route("gemini-3.5-flash-lite") == ("https://gemini.example/openai", "gem-key")
    assert p.route("qwen2.5:0.5b") == ("http://ollama.local/v1", "")
    assert p.route("unlisted") == ("http://ollama.local/v1", "")  # falls back to UPSTREAM
