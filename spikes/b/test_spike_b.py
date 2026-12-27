"""Spike B acceptance (spec §7.0, day 1):

From the sandbox container, a model call through the proxy sidecar works,
and every direct route (internet, host machine) fails.
"""

import json
import os
import secrets
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

HERE = Path(__file__).parent
IMAGE = "python:3.12-slim"
INTERNAL, EGRESS = "pec-spike-internal", "pec-spike-egress"
PROXY, SANDBOX = "pec-spike-proxy", "pec-spike-sandbox"
UPSTREAM_PORT, PUBLISHED_PORT = 18089, 18090
SECRET = secrets.token_hex(16)
LINUX = os.environ.get("PEC_LINUX") == "1"  # Linux Docker Engine needs host-gateway (spec §7.0)
REAL_KEY = "real-key-only-the-proxy-holds"


def docker(*args, check=True):
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=check)


def cleanup():
    docker("rm", "-f", PROXY, SANDBOX, check=False)
    docker("network", "rm", INTERNAL, EGRESS, check=False)


@pytest.fixture(scope="module")
def stack():
    cleanup()
    docker("pull", "-q", IMAGE)
    docker("network", "create", "--internal", INTERNAL)
    docker("network", "create", EGRESS)
    bind = "0.0.0.0" if LINUX else "127.0.0.1"
    upstream = subprocess.Popen([sys.executable, str(HERE / "mock_upstream.py"), str(UPSTREAM_PORT), bind])
    linux_args = ["--add-host", "host.docker.internal:host-gateway"] if LINUX else []
    docker(
        "run", "-d", "--name", PROXY, "--network", EGRESS, *linux_args,
        "-p", f"127.0.0.1:{PUBLISHED_PORT}:8080",
        "-v", f"{HERE.parent.parent / "src/pec/proxy/proxy.py"}:/app/proxy.py:ro",
        "-e", f"PEC_SECRET={SECRET}",
        "-e", f"UPSTREAM=http://host.docker.internal:{UPSTREAM_PORT}/v1",
        "-e", f"UPSTREAM_KEY={REAL_KEY}",
        "-e", "ALLOWED_MODELS=free-model-a",
        IMAGE, "python", "/app/proxy.py",
    )
    docker("network", "connect", "--alias", "pec-proxy", INTERNAL, PROXY)
    docker(
        "run", "-d", "--name", SANDBOX, "--network", INTERNAL, "--user", "65534:65534",
        "-e", f"PEC_SECRET={SECRET}", IMAGE, "sleep", "600",
    )
    time.sleep(2)
    yield
    upstream.kill()
    cleanup()


PROBE = r'''
import json, os, sys, urllib.request
url, secret, model = sys.argv[1], sys.argv[2], sys.argv[3]
body = json.dumps({"model": model, "messages": [{"role": "user", "content": "ping"}]}).encode() if model else None
req = urllib.request.Request(url, data=body, method="POST" if body else "GET")
req.add_header("Content-Type", "application/json")
if secret:
    req.add_header("Authorization", "Bearer " + secret)
try:
    with urllib.request.urlopen(req, timeout=5) as r:
        print(json.dumps({"status": r.status, "body": json.loads(r.read() or b"null")}))
except urllib.error.HTTPError as e:
    print(json.dumps({"status": e.code}))
except Exception as e:
    print(json.dumps({"status": "unreachable", "error": type(e).__name__}))
'''


def probe(url, secret="", model=""):
    out = docker("exec", SANDBOX, "python", "-c", PROBE, url, secret, model)
    return json.loads(out.stdout.strip())


def test_model_call_through_proxy_works(stack):
    r = probe("http://pec-proxy:8080/v1/chat/completions", SECRET, "free-model-a")
    assert r["status"] == 200
    assert r["body"]["choices"][0]["message"]["content"] == "pong"
    # the sandbox only had the placeholder secret; the proxy added the real key
    assert r["body"]["auth_seen"] == f"Bearer {REAL_KEY}"


def test_sandbox_has_no_real_key(stack):
    env = docker("exec", SANDBOX, "env").stdout
    assert REAL_KEY not in env


def test_wrong_secret_rejected(stack):
    assert probe("http://pec-proxy:8080/v1/chat/completions", "wrong", "free-model-a")["status"] == 401


def test_model_not_in_run_rejected(stack):  # rule R7
    assert probe("http://pec-proxy:8080/v1/chat/completions", SECRET, "paid-model-x")["status"] == 403


def test_internet_unreachable_from_sandbox(stack):
    assert probe("https://example.com")["status"] == "unreachable"


def test_host_machine_unreachable_from_sandbox(stack):
    assert probe(f"http://host.docker.internal:{UPSTREAM_PORT}/v1/chat/completions", SECRET, "free-model-a")["status"] == "unreachable"


def test_host_agents_reach_proxy_on_loopback(stack):
    body = json.dumps({"model": "free-model-a", "messages": [{"role": "user", "content": "ping"}]}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PUBLISHED_PORT}/v1/chat/completions", data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", f"Bearer {SECRET}")
    with urllib.request.urlopen(req, timeout=5) as r:
        assert r.status == 200
