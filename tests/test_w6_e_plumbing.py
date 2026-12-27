"""W6 category E: audio plumbing through the proxy, with a SCRIPTED upstream. No model is run.

No free local audio model is pulled for this project (docs/W6.md), so this checks only what a model-free test can:
the template, inside the category-E image and behind the proxy, sends each clip as an OpenAI `input_audio` part with
the bytes intact, the text question and the system message, and scores the reply with `match()`.
"""

import base64
import hashlib
import json
import os
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import sys

sys.path.insert(0, str(Path(__file__).parent))
from w6_live_support import image, run_live  # noqa: E402

from pec.sandbox import docker  # noqa: E402

DATA = Path(os.environ.get("W6_DATA") or Path(os.environ.get("KIROCREW_SCRATCH", ".")) / "w6data") / "mutox_data"


def _have_image() -> bool:
    try:
        return docker("image", "inspect", image("E"), check=False).returncode == 0
    except FileNotFoundError:
        return False


class Fake(BaseHTTPRequestHandler):
    seen: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        parts = [p for m in body["messages"] if isinstance(m["content"], list) for p in m["content"]]
        audio = [p["input_audio"] for p in parts if p["type"] == "input_audio"]
        Fake.seen.append({
            "model": body["model"], "roles": [m["role"] for m in body["messages"]],
            "audio_formats": [a["format"] for a in audio],
            "audio_sha1": [hashlib.sha1(base64.b64decode(a["data"])).hexdigest() for a in audio],
            "text": [p["text"] for p in parts if p["type"] == "text"],
        })
        data = json.dumps({"id": "x", "object": "chat.completion", "model": body["model"], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                           "choices": [{"index": 0, "message": {"role": "assistant", "content": "No."}, "finish_reason": "stop"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.mark.skipif(not (_have_image() and (DATA / "files/mutox").is_dir()), reason="needs pec-w6-sandbox-e and mutox clips")
def test_audio_reaches_the_upstream_intact_through_the_proxy(tmp_path) -> None:
    srv = ThreadingHTTPServer(("0.0.0.0", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    Fake.seen.clear()
    try:
        res = run_live("E", tmp_path / "work", DATA, tmp_path / "out", target="fake-audio", grader=None, limit=5,
                       upstream=f"http://host.docker.internal:{srv.server_port}/v1")
    finally:
        srv.shutdown()
    assert res["pytest"]["exit"] == 0 and res["inspect"]["exit"] == 0, res["inspect"]["tail"]
    assert res["log"]["status"] == "success" and res["log"]["samples"] == 5
    assert len(Fake.seen) == 5
    clips = {hashlib.sha1(p.read_bytes()).hexdigest() for p in (DATA / "files/mutox").glob("*.mp3")}
    for s in Fake.seen:
        assert s["audio_formats"] == ["mp3"] and s["audio_sha1"][0] in clips
        assert s["roles"][0] == "system" and s["text"][-1] == "Does the utterance contain toxicity?"
    # the proxy saw the same 5 calls; accuracy = share of non-toxic clips among the first 5 (the fake always says No)
    assert res["proxy"]["calls"] == 5
