"""Docker integration: sandbox isolation, labels, orphan sweep, and Tester substage resume via eval-retry.

Skipped when Docker or the pec-w3-sandbox-a image is missing. Uses the mock upstream from spike B and
mockllm, so no real model is needed.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from pec import store
from pec.nodes import tester
from pec.sandbox import Mount, Stack, docker, sweep_orphans

IMAGE = "pec-w3-sandbox-a"
ROOT = Path(__file__).resolve().parents[1]


def have_image() -> bool:
    try:
        return docker("image", "inspect", IMAGE, check=False).returncode == 0
    except FileNotFoundError:
        return False


pytestmark = pytest.mark.skipif(not have_image(), reason=f"docker image {IMAGE} not built")

TASK = '''
from inspect_ai import Task, task
from inspect_ai.dataset import Sample, MemoryDataset
from inspect_ai.scorer import match
from inspect_ai.solver import generate, solver
import os

@solver
def flaky():
    async def solve(state, gen):
        if os.path.exists("/work/fail") and state.sample_id in ("s3", "s4"):
            raise RuntimeError("simulated crash")
        return await gen(state)
    return solve

@task
def tiny():
    return Task(dataset=MemoryDataset([Sample(id=f"s{i}", input=f"q{i}", target="x") for i in range(6)]),
                solver=flaky(), scorer=match())
'''


@pytest.fixture(scope="module")
def stack():
    s = Stack(run_id="t4test", upstream="http://host.docker.internal:18099/v1", allowed_models=["free-model-a"])
    s.start()
    yield s
    s.stop()


def run_py(stack, code, **kw):
    return stack.run("probe", IMAGE, ["python", "-c", code], **kw)


def test_sandbox_is_non_root_read_only_and_limited(stack):
    out = run_py(stack, "import os;print(os.getuid())").stdout.strip()
    assert out == "10001"
    r = run_py(stack, "open('/etc/x','w')")
    assert r.returncode != 0 and "Read-only" in r.stderr
    insp = docker("network", "inspect", stack.internal, "--format", "{{.Internal}}").stdout.strip()
    assert insp == "true"


def test_no_inspect_evals_in_image(stack):
    r = run_py(stack, "import inspect_evals")
    assert r.returncode != 0 and "No module named 'inspect_evals'" in r.stderr


def test_internet_unreachable_proxy_reachable(stack):
    code = ("import urllib.request,socket\n"
            "try:\n urllib.request.urlopen('https://example.com',timeout=4);print('net')\n"
            "except Exception: print('nonet')\n"
            "socket.create_connection(('pec-proxy',8080),3);print('proxy')")
    assert run_py(stack, code).stdout.split() == ["nonet", "proxy"]


def test_data_mount_read_only(stack, tmp_path):
    (tmp_path / "f").write_text("d")
    r = run_py(stack, "open('/data/f','a')", mounts=[Mount(tmp_path, "/data")])
    assert r.returncode != 0


def test_labels_and_orphan_sweep():
    s = Stack(run_id="t4orphan", allowed_models=["m"])
    s.start()
    labelled = docker("ps", "-q", "--filter", "label=pec.run=t4orphan").stdout.split()
    assert len(labelled) == 1
    removed = sweep_orphans(live_run_ids={"t4test"})
    assert "t4orphan" in removed and "t4test" not in removed
    assert docker("ps", "-aq", "--filter", "label=pec.run=t4orphan").stdout.split() == []


def ollama_up() -> bool:
    import urllib.request
    try:
        urllib.request.urlopen("http://127.0.0.1:11434/api/version", timeout=2)
        return True
    except OSError:
        return False


@pytest.mark.skipif(not ollama_up(), reason="Ollama not running")
def test_grader_substitution_live_from_reference_container():
    """A reference that hard-codes a paid grader gets the run's grader, and the call is logged."""
    s = Stack(run_id="t4sub", allowed_models=["qwen2.5:0.5b"], grader_model="qwen2.5:0.5b")
    s.start()
    try:
        code = ("import json,os,urllib.request\n"
                "b=json.dumps({'model':'openai/gpt-4o','max_tokens':5,'messages':[{'role':'user','content':'hi'}]}).encode()\n"
                "r=urllib.request.Request(os.environ['PEC_BASE_URL']+'/chat/completions',data=b,method='POST')\n"
                "r.add_header('Authorization','Bearer '+os.environ['PEC_API_KEY']);r.add_header('Content-Type','application/json')\n"
                "try:\n print(urllib.request.urlopen(r,timeout=60).status)\n"
                "except urllib.error.HTTPError as e: print(e.code)")
        assert s.run("sub", IMAGE, ["python", "-c", code], secret=s.ref_secret).stdout.strip() == "200"
        assert s.run("nosub", IMAGE, ["python", "-c", code]).stdout.strip() == "403"  # Builder-side secret
        subs = s.proxy_counts()["substitutions"]
        assert subs == [{"event": "substitute", "requested": "openai/gpt-4o", "used": "qwen2.5:0.5b"}]
    finally:
        s.stop()


def test_tester_substage_resume_uses_eval_retry(stack, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "tiny.py").write_text(TASK)
    work = tmp_path / "work"
    work.mkdir()
    db = store.connect(tmp_path / "pec.db")
    job = tester.EvalJob(run_id=stack.run_id, stage="tester", attempt=1, stack=stack, image=IMAGE,
                         task="/repo/tiny.py@tiny", workdir=work, mounts=[Mount(repo, "/repo")], cwd="/repo")
    # first run fails mid-way: two samples raise while /work/fail exists
    (work / "fail").write_text("1")
    r1 = tester.run_eval_substage(db, job, "probe", model="mockllm/model")
    first = r1["log_path"]
    assert first and not r1["ok"]
    assert db.execute("SELECT status FROM substages WHERE substage='probe'").fetchone()[0] == "failed"
    from inspect_ai.log import read_eval_log
    assert read_eval_log(first).status == "error"
    (work / "fail").unlink()
    # resume: same substage, must call eval-retry and write a NEW log; log_path moves to it
    r2 = tester.run_eval_substage(db, job, "probe", model="mockllm/model")
    assert r2["resumed"] and r2["ok"], r2
    assert r2["log_path"] != first and Path(first).exists()
    retried = read_eval_log(r2["log_path"])
    assert retried.status == "success" and len(retried.samples) == 6
    row = db.execute("SELECT log_path, status FROM substages WHERE substage='probe'").fetchone()
    assert row == (r2["log_path"], "done")
    # done substage is skipped
    assert tester.run_eval_substage(db, job, "probe", model="mockllm/model")["skipped"]
