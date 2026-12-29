"""Spike B: minimal model proxy sidecar (spec §6.4, §7.0, §7.3 R7).

Standard library only, so it runs in a plain python:3.12-slim image.
Checks the per-run secret and the Host header, enforces the run's model list,
then forwards OpenAI-compatible requests to the upstream and adds the real key.
"""

import json
import math
import os
import sys
import time
import random
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SECRET = os.environ["PEC_SECRET"]
UPSTREAM = os.environ["UPSTREAM"].rstrip("/")
UPSTREAM_KEY = os.environ.get("UPSTREAM_KEY", "")
# Per-model routes: {"<bare model>": ["<base url>", "<KEY_ENV_NAME or null>"]}. Unlisted models use UPSTREAM.
ROUTES = json.loads(os.environ.get("ROUTES") or "{}")


def route(model):
    r = ROUTES.get(model or "", [UPSTREAM, None])
    base, key_name = r[0], r[1]
    key = os.environ.get(key_name, "") if key_name else UPSTREAM_KEY
    return base.rstrip("/"), key


def provider_of(model):
    """The model's own provider for budget pricing (spec 6.6); falls back to the stack's PROVIDER."""
    r = ROUTES.get(model or "")
    return r[2] if r and len(r) > 2 and r[2] else PROVIDER
ALLOWED_HOSTS = set(os.environ.get("ALLOWED_HOSTS", "pec-proxy,127.0.0.1,localhost").split(","))
ALLOWED_MODELS = set(filter(None, os.environ.get("ALLOWED_MODELS", "").split(",")))
# Grader substitution (spec 11.7). Only requests that carry SUBSTITUTE_SECRET (given to the
# Reference container alone) are aliased; every other caller still gets 403 for unknown models.
SUBSTITUTE_SECRET = os.environ.get("SUBSTITUTE_SECRET", "")
GRADER_MODEL = os.environ.get("GRADER_MODEL", "")
# Budget (spec §7.5, R4). With INTERNAL_URL unset the proxy does no budget accounting (spike mode).
# Otherwise every model call reserves before it is forwarded and reconciles after; if the internal
# listener cannot be reached, the call is refused.
INTERNAL_URL = os.environ.get("INTERNAL_URL", "").rstrip("/")
INTERNAL_TOKEN = os.environ.get("INTERNAL_TOKEN", "")
INTERNAL_HOST = os.environ.get("INTERNAL_HOST", "")  # Host header to send; empty = URL's own host
RUN_ID = os.environ.get("RUN_ID", "")
PROVIDER = os.environ.get("PROVIDER", "")
DEFAULT_MAX_TOKENS = 4096  # keep equal to pec.budget.DEFAULT_MAX_TOKENS (the sidecar cannot import pec)


# Gemini 3 through its OpenAI-compatible endpoint returns a thought signature on each tool call
# (tool_calls[i].extra_content.google.thought_signature) and rejects the next turn with 400 unless
# it is sent back. LangChain drops that field, so the proxy keeps it, keyed by tool call id, and
# puts it back. A tool call with no stored signature (for example one recovered from text) gets
# Google's documented sentinel instead.
RETRY_STATUSES = {429, 500, 502, 503, 504}
RETRIES = int(os.environ.get("PROXY_RETRIES", "3"))
BACKOFF_BASE = float(os.environ.get("PROXY_BACKOFF_BASE", "4"))  # seconds: 4, 8, 16

THOUGHT_SIGNATURES: dict[str, str] = {}
SKIP_SIGNATURE = "skip_thought_signature_validator"


def remember_thought_signatures(resp: dict) -> int:
    n = 0
    for choice in resp.get("choices") or []:
        for tc in (choice.get("message") or {}).get("tool_calls") or []:
            sig = ((tc.get("extra_content") or {}).get("google") or {}).get("thought_signature")
            if sig and tc.get("id"):
                THOUGHT_SIGNATURES[tc["id"]] = sig
                n += 1
    return n


def add_thought_signatures(req: dict) -> dict:
    for msg in req.get("messages") or []:
        if msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            google = tc.setdefault("extra_content", {}).setdefault("google", {})
            if not google.get("thought_signature"):
                google["thought_signature"] = THOUGHT_SIGNATURES.get(tc.get("id") or "", SKIP_SIGNATURE)
    return req


def resolve_model(model, allowed, grader, substitute):
    """Return (model_to_forward, substituted). A model outside the run's list is aliased to the
    run's grader when substitution is on for this caller. Otherwise it is returned unchanged."""
    if substitute and grader and model is not None and allowed and model not in allowed:
        return grader, True
    return model, False


def estimate_input_tokens(payload: dict) -> int:
    """No tokenizer in the sidecar: characters / 4 plus 20% (spec §6.6.4)."""
    text = json.dumps(payload.get("messages") if "messages" in payload else payload.get("prompt", ""))
    return math.ceil(len(text) / 4 * 1.2)


def _text_tool_call(content: str, names: set) -> tuple[str, dict] | None:
    """One tool call printed as text: {"name": ..., "arguments": {...}} (also "parameters"), bare, in a ```json
    fence, or inside <tool_call>...</tool_call>. Returns (text before the call, call) or None."""
    dec = json.JSONDecoder()
    for i, ch in enumerate(content):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(content[i:])
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        args = obj.get("arguments", obj.get("parameters", obj.get("args")))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = None
        if obj.get("name") in names and isinstance(args, dict):
            head = content[:i].replace("<tool_call>", "").replace("```json", "").replace("```", "").strip()
            return head, {"name": obj["name"], "arguments": args}
    return None


def recover_tool_calls(req: dict, resp: dict) -> bool:
    """Local models (measured: qwen2.5-coder:7b on Ollama) often answer a tool request with the call as JSON text and
    no structured `tool_calls`; Inspect's react agent and the Builder then never run a tool. Rewrite such a reply, in
    place, into a structured one. Only when the request offered tools, the reply has none, and the JSON names an offered
    tool. Returns True when the reply was changed."""
    try:
        names = {t["function"]["name"] for t in req.get("tools") or [] if t.get("type", "function") == "function"}
        msg = resp["choices"][0]["message"]
    except (KeyError, IndexError, TypeError, AttributeError):
        return False
    content = msg.get("content")
    if not names or msg.get("tool_calls") or not isinstance(content, str):
        return False
    found = _text_tool_call(content, names)
    if not found:
        return False
    head, call = found
    msg["tool_calls"] = [{"id": "call_" + os.urandom(6).hex(), "type": "function",
                          "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])}}]
    msg["content"] = head or None
    resp["choices"][0]["finish_reason"] = "tool_calls"
    return True


def internal_call(path: str, obj: dict) -> tuple[int, dict]:
    """POST to the host's internal listener. Raises OSError when it cannot be reached."""
    req = urllib.request.Request(INTERNAL_URL + path, data=json.dumps(obj).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("X-PEC-Internal-Token", INTERNAL_TOKEN)
    if INTERNAL_HOST:
        req.add_header("Host", INTERNAL_HOST)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except ValueError:
            return e.code, {}


def log(**fields) -> None:
    print(json.dumps(fields), file=sys.stdout, flush=True)


class Handler(BaseHTTPRequestHandler):
    def _deny(self, code: int, reason: str) -> None:
        body = json.dumps({"error": {"code": reason}}).encode()
        rule = {"model_not_allowed": "R7", "cap_reached": "R4"}.get(reason)
        if INTERNAL_URL and rule:  # best effort: the audit row (spec §7.4); the denial already happened
            try:
                internal_call("/v1/internal/log", {"run_id": RUN_ID, "rule_id": rule, "decision": "block",
                                                   "reason": reason, "tool": "model_call"})
            except OSError:
                pass
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        log(event="deny", code=code, reason=reason, path=self.path)

    def _reconcile(self, reservation_id, usage, failed: bool) -> None:
        if not reservation_id:
            return
        u = usage or {}
        try:
            internal_call("/v1/internal/reconcile", {
                "reservation_id": reservation_id, "failed": failed,
                "input_tokens": u.get("prompt_tokens"), "output_tokens": u.get("completion_tokens")})
        except OSError:
            pass  # the reservation stays open; Budget.recover() closes it at the estimate after a crash

    def _handle(self) -> None:
        host = (self.headers.get("Host") or "").split(":")[0]
        if host not in ALLOWED_HOSTS:
            return self._deny(403, "bad_host")
        auth = self.headers.get("Authorization")
        substitute = bool(SUBSTITUTE_SECRET) and auth == f"Bearer {SUBSTITUTE_SECRET}"
        if auth != f"Bearer {SECRET}" and not substitute:
            return self._deny(401, "bad_secret")
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else None
        model = None
        if body:
            try:
                model = json.loads(body).get("model")
            except ValueError:
                return self._deny(400, "bad_json")
        requested = model
        model, substituted = resolve_model(model, ALLOWED_MODELS, GRADER_MODEL, substitute)
        if substituted:
            body = json.dumps({**json.loads(body), "model": model}).encode()
            log(event="substitute", requested=requested, used=model)
        if model is not None and ALLOWED_MODELS and model not in ALLOWED_MODELS:
            return self._deny(403, "model_not_allowed")  # rule R7
        if not self.path.startswith("/v1/"):
            return self._deny(404, "unknown_path")
        reservation_id = None
        if INTERNAL_URL and self.command == "POST" and body:
            try:
                payload = json.loads(body)
                if not payload.get("max_tokens") and not payload.get("max_completion_tokens"):
                    payload["max_tokens"] = DEFAULT_MAX_TOKENS  # every call sets max_tokens (spec §6.6.4)
                    body = json.dumps(payload).encode()
                role = self.headers.get("X-PEC-Role") or "unknown"
                status_r, r = internal_call("/v1/internal/reserve", {
                    "run_id": RUN_ID, "role": role, "provider": provider_of(model), "model": model or "",
                    "input_tokens": estimate_input_tokens(payload),
                    "max_tokens": payload.get("max_tokens") or payload.get("max_completion_tokens")})
            except (OSError, ValueError):
                return self._deny(503, "internal_unreachable")  # fail closed
            if status_r == 402:
                return self._deny(402, "cap_reached")  # answered at once, never held (R4)
            if status_r != 200:
                return self._deny(503, f"reserve_failed_{status_r}")
            reservation_id = r["reservation_id"]
        # UPSTREAM is the provider's OpenAI-compatible base URL, e.g.
        # https://api.groq.com/openai/v1 or .../v1beta/openai (Gemini).
        base, key = route(model)
        gemini = "generativelanguage.googleapis.com" in base
        if gemini and body and self.path.endswith("/chat/completions"):
            body = json.dumps(add_thought_signatures(json.loads(body))).encode()
        req = urllib.request.Request(base + self.path[len("/v1"):], data=body, method=self.command)
        req.add_header("Content-Type", "application/json")
        if key:
            req.add_header("Authorization", f"Bearer {key}")
        # Retries live in the proxy only (spec 6.5): 429 and 5xx get up to RETRIES more tries with
        # exponential backoff and jitter, honouring Retry-After. Callers run with max_retries=0.
        attempt = 0
        while True:
            try:
                with urllib.request.urlopen(req, timeout=300) as resp:
                    data, status = resp.read(), resp.status
                retry_after = None
            except urllib.error.HTTPError as e:
                data, status = e.read(), e.code
                retry_after = e.headers.get("Retry-After") if e.headers else None
            except OSError as e:
                self._reconcile(reservation_id, None, failed=True)
                return self._deny(502, f"upstream_unreachable:{type(e).__name__}")
            if status not in RETRY_STATUSES or attempt >= RETRIES:
                break
            attempt += 1
            try:
                wait = float(retry_after)
            except (TypeError, ValueError):
                wait = BACKOFF_BASE * (2 ** (attempt - 1))
            wait = min(wait, 60.0) + random.uniform(0, 1)
            log(event="retry", model=model, status=status, attempt=attempt, wait_s=round(wait, 1))
            time.sleep(wait)
        usage = {}
        recovered = False
        try:
            parsed = json.loads(data)
            usage = parsed.get("usage") or {}
            if status == 200 and self.command == "POST" and body and self.path.endswith("/chat/completions"):
                if gemini:
                    remember_thought_signatures(parsed)
                recovered = recover_tool_calls(json.loads(body), parsed)
                if recovered:
                    data = json.dumps(parsed).encode()
        except (ValueError, AttributeError):
            pass
        self._reconcile(reservation_id, usage, failed=status >= 400)  # before replying: spend is current
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        extra = {"body": data[:3000].decode("utf-8", "replace")} if status >= 400 else {}  # lets the host see a daily cap (429)
        log(event="forward", model=model, status=status, path=self.path, usage=usage, recovered_tool_call=recovered, **extra)

    do_GET = _handle
    do_POST = _handle

    def log_message(self, *args) -> None:  # silence default stderr access log
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 8080), Handler).serve_forever()
