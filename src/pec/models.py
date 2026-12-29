"""Roles, `provider:model` parsing and chat-model factory (spec §6.5).

Every agent call is an OpenAI-compatible call to the proxy sidecar. The proxy
holds the provider key and the upstream URL; the client only knows the proxy
base URL and the per-run secret. `max_retries=0` because retries live in the
proxy (spec §6.5 "Timeouts and retries").
"""

from __future__ import annotations

import os

import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler, CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

ROLES = ("reader", "builder", "targets", "grader", "baseline")

# provider -> (LangChain provider name, base-URL parameter name, Inspect form).
# Every provider is reached through the proxy, so all of them use the OpenAI
# client; the table records what each one would be called elsewhere.
# `{model}` in the Inspect form is replaced by the model id.
PROVIDERS: dict[str, tuple[str, str, str]] = {
    "ollama": ("openai", "base_url", "openai-api/pec/{model}"),
    "groq": ("openai", "base_url", "openai-api/pec/{model}"),
    "gemini": ("openai", "base_url", "openai-api/pec/{model}"),
    "openrouter": ("openai", "base_url", "openai-api/pec/{model}"),
    "fake": ("fake", "", "mockllm/model"),
}

# Built-in free defaults (spec §6.5). Day 3 measured only the Ollama one.
# shortcut: free_models.yaml does not exist yet, so the defaults live here; move them there on day 5.
FREE_DEFAULTS: dict[str, str | list[str]] = {
    "reader": "ollama:qwen2.5-coder:7b",
    "builder": "ollama:qwen2.5-coder:7b",
    "targets": ["ollama:qwen2.5:0.5b", "ollama:qwen2.5-coder:7b"],
    "grader": "ollama:qwen2.5-coder:7b",
    "baseline": "ollama:qwen2.5-coder:7b",
}


class UnknownProvider(ValueError):
    """Maps to HTTP 422 at the API layer."""


# Where the proxy sends each provider's calls, and which environment variable holds its key.
# Keys are read from the user's own shell and passed to the proxy container by name only.
PROVIDER_ROUTES: dict[str, tuple[str, str | None]] = {
    "ollama": ("http://host.docker.internal:11434/v1", None),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}


class MissingKey(RuntimeError):
    """A role names a hosted provider whose key is not in the environment."""


def routes_for(specs: list[str], environ: dict | None = None) -> tuple[dict[str, list], list[str]]:
    """Map each bare model name to [base_url, key_env_name]; return (routes, key names to pass)."""
    env = os.environ if environ is None else environ
    routes: dict[str, list] = {}
    keys: set[str] = set()
    for spec in specs:
        provider, model = parse_model(spec)
        if provider == "fake":
            continue
        base, key_name = PROVIDER_ROUTES[provider]
        if key_name and not env.get(key_name):
            raise MissingKey(f"missing_key:{provider}:{key_name}")
        routes[model] = [base, key_name, provider]
        if key_name:
            keys.add(key_name)
    return routes, sorted(keys)


def parse_model(spec: str) -> tuple[str, str]:
    """Split `provider:model` on the FIRST colon only."""
    provider, sep, model = spec.partition(":")
    if not sep or not provider or not model:
        raise ValueError(f"model must be 'provider:model', got {spec!r}")
    if provider not in PROVIDERS:
        raise UnknownProvider(f"unknown provider {provider!r}; known: {sorted(PROVIDERS)}")
    return provider, model


def role_model(role: str, overrides: dict[str, Any] | None = None) -> str | list[str]:
    """Resolve one role: caller override first, then free default."""
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}")
    if overrides and overrides.get(role):
        return overrides[role]
    if role == "baseline":  # same as builder, so the comparison is fair
        return role_model("builder", overrides)
    return FREE_DEFAULTS[role]


def inspect_model(spec: str) -> str:
    """The `--model` string Inspect needs for this `provider:model`."""
    provider, model = parse_model(spec)
    return PROVIDERS[provider][2].format(model=model)


@dataclass
class CallMeter(BaseCallbackHandler):
    """Counts model calls, seconds and tokens (day-3 measurement)."""

    calls: list[dict[str, Any]] = field(default_factory=list)
    _t0: dict[Any, float] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):  # noqa: ANN001
        self._t0[run_id] = time.monotonic()

    def on_llm_end(self, response, *, run_id, **kwargs):  # noqa: ANN001
        secs = time.monotonic() - self._t0.pop(run_id, time.monotonic())
        usage: dict[str, Any] = {}
        try:
            msg = response.generations[0][0].message
            usage = dict(getattr(msg, "usage_metadata", None) or {})
        except (IndexError, AttributeError):
            pass
        with self._lock:
            self.calls.append(
                {
                    "seconds": round(secs, 3),
                    "input_tokens": usage.get("input_tokens", 0),
                    "output_tokens": usage.get("output_tokens", 0),
                }
            )

    def on_llm_error(self, error, *, run_id, **kwargs):  # noqa: ANN001
        secs = time.monotonic() - self._t0.pop(run_id, time.monotonic())
        with self._lock:
            self.calls.append({"seconds": round(secs, 3), "error": type(error).__name__})

    def summary(self) -> dict[str, Any]:
        ok = [c for c in self.calls if "error" not in c]
        n = len(ok)
        secs = sum(c["seconds"] for c in ok)
        return {
            "calls": len(self.calls),
            "errors": len(self.calls) - n,
            "seconds_total": round(secs, 2),
            "seconds_per_call": round(secs / n, 2) if n else None,
            "input_tokens": sum(c["input_tokens"] for c in ok),
            "output_tokens": sum(c["output_tokens"] for c in ok),
        }


class ScriptedChatModel(BaseChatModel):
    """Fake model for tests: returns the scripted replies in order, no network.

    A reply is an `AIMessage`, a `str`, or a `dict` with `content` / `tool_calls`.
    Every request it received is kept in `seen` so tests can assert on prompts.
    """

    replies: list[Any]
    cursor: int = 0
    seen: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "pec-scripted-fake"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> ScriptedChatModel:  # noqa: ARG002
        return self

    def bind(self, **kwargs: Any) -> ScriptedChatModel:  # response_format etc. are ignored
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,  # noqa: ARG002
        run_manager: CallbackManagerForLLMRun | None = None,  # noqa: ARG002
        **kwargs: Any,  # noqa: ARG002
    ) -> ChatResult:
        self.seen.append(list(messages))
        if self.cursor >= len(self.replies):
            raise RuntimeError("ScriptedChatModel ran out of replies")
        reply = self.replies[self.cursor]
        self.cursor += 1
        if callable(reply):
            reply = reply(messages)
        if isinstance(reply, str):
            reply = AIMessage(content=reply)
        elif isinstance(reply, dict):
            reply = AIMessage(**reply)
        return ChatResult(generations=[ChatGeneration(message=reply)])


def make_chat_model(
    spec: str,
    *,
    proxy_url: str,
    secret: str,
    temperature: float = 0.0,
    timeout: float = 300.0,
    meter: CallMeter | None = None,
    fake_replies: list[Any] | None = None,
    role: str | None = None,
) -> BaseChatModel:
    """Chat model for a `provider:model` string, always pointed at the proxy.

    `proxy_url` is the sidecar origin (e.g. http://127.0.0.1:18291); `/v1` is added here.
    """
    provider, model = parse_model(spec)
    cb = [meter] if meter else []
    if provider == "fake":
        return ScriptedChatModel(replies=list(fake_replies or []), callbacks=cb)
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model,
        base_url=proxy_url.rstrip("/") + "/v1",
        api_key=secret,  # type: ignore[arg-type]  # the run secret, not a provider key
        max_retries=0,
        temperature=temperature,
        timeout=timeout,
        callbacks=cb,
        default_headers={"X-PEC-Role": role} if role else None,  # the proxy books spend per role (R4)
    )

