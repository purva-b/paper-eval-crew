"""W6 live checks: each category template (worked example) runs `inspect eval --limit 5` inside its category
sandbox image through the proxy sidecar, on a free local Ollama model.

Skipped unless Docker, the `pec-w6-sandbox-<x>` image, Ollama on 127.0.0.1:11434 and the prefetched data
(`W6_DATA`, default $KIROCREW_SCRATCH/w6data) exist. Marked `network`, so `-m "not network"` leaves them out.
Category E has no live-model test: no audio model is pulled (docs/W6.md); its plumbing is checked with a scripted
audio-capable upstream in tests/test_w6_e_plumbing.py.
"""

import os
import sys
import urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from w6_live_support import image, run_live  # noqa: E402

from pec.sandbox import docker  # noqa: E402

DATA = Path(os.environ.get("W6_DATA") or Path(os.environ.get("KIROCREW_SCRATCH", ".")) / "w6data")


def _ollama_models() -> set[str]:
    try:
        import json

        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2) as r:
            return {m["name"] for m in json.load(r)["models"]}
    except Exception:
        return set()


def _image(cat: str) -> bool:
    try:
        return docker("image", "inspect", image(cat), check=False).returncode == 0
    except FileNotFoundError:
        return False


CASES = {
    "B": dict(data="sst", target="qwen2.5:0.5b", grader="qwen2.5-coder:7b"),
    "C": dict(data=None, target="qwen2.5-coder:7b", grader=None),
    "D": dict(data="charxiv", target="qwen2.5vl:3b", grader="qwen2.5-coder:7b"),
}


@pytest.mark.network
@pytest.mark.parametrize("cat", sorted(CASES))
def test_template_runs_inspect_eval_limit_5_through_proxy(cat, tmp_path) -> None:
    c = CASES[cat]
    models = _ollama_models()
    needed = {c["target"], c["grader"]} - {None}
    if not (_image(cat) and needed <= models and (c["data"] is None or (DATA / c["data"]).is_dir())):
        pytest.skip("needs docker image, ollama models and prefetched data (see docs/W6.md)")
    res = run_live(cat, tmp_path / "work", DATA / c["data"] if c["data"] else None, tmp_path / "out",
                   target=c["target"], grader=c["grader"], limit=5)
    assert res["pytest"]["exit"] == 0, res["pytest"]
    assert res["inspect"]["exit"] == 0, res["inspect"]["tail"]
    assert res["log"]["status"] == "success" and res["log"]["samples"] == 5, res["log"]
    assert res["proxy"]["calls"] >= 5 and res["proxy"]["denied"] == 0
