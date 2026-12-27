"""Spike B with a real local model: sandbox -> proxy sidecar -> Ollama on the host.

Skipped when Ollama is not listening on 127.0.0.1:11434.
"""

import json
import os
import secrets
import subprocess
import time
import urllib.request

import pytest

IMAGE = "python:3.12-slim"
MODEL = os.environ.get("PEC_OLLAMA_MODEL", "qwen2.5:0.5b")
INTERNAL, EGRESS = "pec-spike-oll-internal", "pec-spike-oll-egress"
PROXY, SANDBOX = "pec-spike-oll-proxy", "pec-spike-oll-sandbox"
SECRET = secrets.token_hex(16)
HERE = os.path.dirname(__file__)
LINUX = os.environ.get("PEC_LINUX") == "1"


def ollama_up() -> bool:
    try:
        urllib.request.urlopen("http://127.0.0.1:11434/api/version", timeout=2)
        return True
    except OSError:
        return False


pytestmark = pytest.mark.skipif(not ollama_up(), reason="Ollama not running on 127.0.0.1:11434")


def docker(*args, check=True):
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=check)


def cleanup():
    docker("rm", "-f", PROXY, SANDBOX, check=False)
    docker("network", "rm", INTERNAL, EGRESS, check=False)


@pytest.fixture(scope="module")
def stack():
    cleanup()
    docker("network", "create", "--internal", INTERNAL)
    docker("network", "create", EGRESS)
    linux_args = ["--add-host", "host.docker.internal:host-gateway"] if LINUX else []
    docker(
        "run", "-d", "--name", PROXY, "--network", EGRESS, *linux_args,
        "-v", f"{HERE}/../../src/pec/proxy/proxy.py:/app/proxy.py:ro",
        "-e", f"PEC_SECRET={SECRET}",
        "-e", "UPSTREAM=http://host.docker.internal:11434/v1",
        "-e", f"ALLOWED_MODELS={MODEL}",
        IMAGE, "python", "/app/proxy.py",
    )
    docker("network", "connect", "--alias", "pec-proxy", INTERNAL, PROXY)
    docker("run", "-d", "--name", SANDBOX, "--network", INTERNAL, "--user", "65534:65534", IMAGE, "sleep", "600")
    time.sleep(2)
    yield
    cleanup()


PROBE = r'''
import json, sys, time, urllib.request
body = json.dumps({"model": sys.argv[2], "messages": [{"role": "user", "content": "Reply with the single word: pong"}]}).encode()
req = urllib.request.Request("http://pec-proxy:8080/v1/chat/completions", data=body, method="POST")
req.add_header("Content-Type", "application/json")
req.add_header("Authorization", "Bearer " + sys.argv[1])
t = time.time()
with urllib.request.urlopen(req, timeout=120) as r:
    out = json.loads(r.read())
print(json.dumps({"status": r.status, "text": out["choices"][0]["message"]["content"], "usage": out.get("usage"), "seconds": round(time.time() - t, 2)}))
'''


def test_real_model_call_from_sandbox_via_proxy(stack):
    out = docker("exec", SANDBOX, "python", "-c", PROBE, SECRET, MODEL)
    r = json.loads(out.stdout.strip())
    print(r)
    assert r["status"] == 200
    assert "pong" in r["text"].lower()
    assert r["usage"]["total_tokens"] > 0  # the proxy can count tokens from the reply


def test_sandbox_cannot_reach_ollama_directly(stack):
    code = "import urllib.request\ntry:\n urllib.request.urlopen('http://host.docker.internal:11434/api/version', timeout=5); print('reached')\nexcept Exception as e: print('blocked')"
    assert docker("exec", SANDBOX, "python", "-c", code).stdout.strip() == "blocked"
