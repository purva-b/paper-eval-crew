"""Spike B with a real free hosted provider: sandbox -> proxy sidecar -> provider.

Run it yourself with your key in the environment, for example:
    PEC_PROVIDER=groq PEC_KEY=... .venv/bin/python -m pytest spikes/b/test_spike_b_hosted.py -q -s
Skipped when PEC_PROVIDER or PEC_KEY is not set. The key is passed only to the
proxy container, never to the sandbox, and is never printed.
"""

import json
import os
import secrets
import subprocess
import time

import pytest

PROVIDERS = {
    # name: (OpenAI-compatible base URL, default free model)
    "groq": ("https://api.groq.com/openai/v1", "llama-3.1-8b-instant"),
    # gemini-2.5-flash-lite returned 404 "no longer available to new users" (2026-12-27)
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-3.5-flash-lite"),
    "openrouter": ("https://openrouter.ai/api/v1", "google/gemma-4-26b-a4b-it:free"),
}
PROVIDER = os.environ.get("PEC_PROVIDER", "")
KEY = os.environ.get("PEC_KEY", "")
pytestmark = pytest.mark.skipif(not (PROVIDER and KEY), reason="set PEC_PROVIDER and PEC_KEY to run")

IMAGE = "python:3.12-slim"
INTERNAL, EGRESS = "pec-spike-host-internal", "pec-spike-host-egress"
PROXY, SANDBOX = "pec-spike-host-proxy", "pec-spike-host-sandbox"
SECRET = secrets.token_hex(16)
HERE = os.path.dirname(__file__)


def docker(*args, check=True, env=None):
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=check, env=env)


def cleanup():
    docker("rm", "-f", PROXY, SANDBOX, check=False)
    docker("network", "rm", INTERNAL, EGRESS, check=False)


@pytest.fixture(scope="module")
def stack():
    assert PROVIDER in PROVIDERS, f"PEC_PROVIDER must be one of {sorted(PROVIDERS)}"
    base, default_model = PROVIDERS[PROVIDER]
    model = os.environ.get("PEC_MODEL", default_model)
    cleanup()
    docker("network", "create", "--internal", INTERNAL)
    docker("network", "create", EGRESS)
    # The key goes in by name (-e UPSTREAM_KEY), read from this process's env,
    # so it never appears on a command line or in output.
    env = {**os.environ, "UPSTREAM_KEY": KEY}
    docker(
        "run", "-d", "--name", PROXY, "--network", EGRESS,
        "-v", f"{HERE}/../../src/pec/proxy/proxy.py:/app/proxy.py:ro",
        "-e", f"PEC_SECRET={SECRET}", "-e", f"UPSTREAM={base}", "-e", "UPSTREAM_KEY",
        "-e", f"ALLOWED_MODELS={model}",
        IMAGE, "python", "/app/proxy.py", env=env,
    )
    docker("network", "connect", "--alias", "pec-proxy", INTERNAL, PROXY)
    docker("run", "-d", "--name", SANDBOX, "--network", INTERNAL, "--user", "65534:65534", IMAGE, "sleep", "600")
    time.sleep(2)
    yield model
    cleanup()


PROBE = r'''
import json, sys, time, urllib.request, urllib.error
body = json.dumps({"model": sys.argv[2], "max_tokens": 20,
                   "messages": [{"role": "user", "content": "Reply with the single word: pong"}]}).encode()
req = urllib.request.Request("http://pec-proxy:8080/v1/chat/completions", data=body, method="POST")
req.add_header("Content-Type", "application/json")
req.add_header("Authorization", "Bearer " + sys.argv[1])
t = time.time()
try:
    with urllib.request.urlopen(req, timeout=60) as r:
        out = json.loads(r.read())
        print(json.dumps({"status": r.status, "text": out["choices"][0]["message"]["content"],
                          "usage": out.get("usage"), "seconds": round(time.time() - t, 2)}))
except urllib.error.HTTPError as e:
    print(json.dumps({"status": e.code, "error": e.read().decode()[:300]}))
'''


def test_free_hosted_model_from_sandbox_via_proxy(stack):
    r = json.loads(docker("exec", SANDBOX, "python", "-c", PROBE, SECRET, stack).stdout.strip())
    print({"provider": PROVIDER, "model": stack, **r})
    assert r["status"] == 200, r
    assert "pong" in (r["text"] or "").lower()
    assert (r.get("usage") or {}).get("total_tokens", 0) > 0


def test_key_never_enters_sandbox(stack):
    assert KEY not in docker("exec", SANDBOX, "env").stdout
