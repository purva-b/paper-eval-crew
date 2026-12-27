"""Spike B: minimal model proxy sidecar (spec §6.4, §7.0, §7.3 R7).

Standard library only, so it runs in a plain python:3.12-slim image.
Checks the per-run secret and the Host header, enforces the run's model list,
then forwards OpenAI-compatible requests to the upstream and adds the real key.
"""

import json
import os
import sys
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SECRET = os.environ["PEC_SECRET"]
UPSTREAM = os.environ["UPSTREAM"].rstrip("/")
UPSTREAM_KEY = os.environ.get("UPSTREAM_KEY", "")
ALLOWED_HOSTS = set(os.environ.get("ALLOWED_HOSTS", "pec-proxy,127.0.0.1,localhost").split(","))
ALLOWED_MODELS = set(filter(None, os.environ.get("ALLOWED_MODELS", "").split(",")))
# Grader substitution (spec 11.7). Only requests that carry SUBSTITUTE_SECRET (given to the
# Reference container alone) are aliased; every other caller still gets 403 for unknown models.
SUBSTITUTE_SECRET = os.environ.get("SUBSTITUTE_SECRET", "")
GRADER_MODEL = os.environ.get("GRADER_MODEL", "")


def resolve_model(model, allowed, grader, substitute):
    """Return (model_to_forward, substituted). A model outside the run's list is aliased to the
    run's grader when substitution is on for this caller. Otherwise it is returned unchanged."""
    if substitute and grader and model is not None and allowed and model not in allowed:
        return grader, True
    return model, False


def log(**fields) -> None:
    print(json.dumps(fields), file=sys.stdout, flush=True)


class Handler(BaseHTTPRequestHandler):
    def _deny(self, code: int, reason: str) -> None:
        body = json.dumps({"error": {"code": reason}}).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        log(event="deny", code=code, reason=reason, path=self.path)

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
        # UPSTREAM is the provider's OpenAI-compatible base URL, e.g.
        # https://api.groq.com/openai/v1 or .../v1beta/openai (Gemini).
        req = urllib.request.Request(UPSTREAM + self.path[len("/v1"):], data=body, method=self.command)
        req.add_header("Content-Type", "application/json")
        if UPSTREAM_KEY:
            req.add_header("Authorization", f"Bearer {UPSTREAM_KEY}")
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                data, status = resp.read(), resp.status
        except urllib.error.HTTPError as e:
            data, status = e.read(), e.code
        except OSError as e:
            return self._deny(502, f"upstream_unreachable:{type(e).__name__}")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        usage = {}
        try:
            usage = json.loads(data).get("usage") or {}
        except (ValueError, AttributeError):
            pass
        log(event="forward", model=model, status=status, path=self.path, usage=usage)

    do_GET = _handle
    do_POST = _handle

    def log_message(self, *args) -> None:  # silence default stderr access log
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 8080), Handler).serve_forever()
