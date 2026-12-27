"""Reference node (spec 6.1 Reference, 6.2): harness only, no agent.

1. Check out the Register source at its pinned commit (host, with network).
2. Build one image per entry from that checkout WITH network (timeout, size limit). A failed or oversized
   build marks the entry "reference build failed".
3. Run the reference WITHOUT network, in its own container on the internal network, through the proxy
   (holding the grader-substitution secret). Its folder is never mounted: the code lives in the image.
4. Store every logged sample (input, choices, target, messages, output, store, verdict).
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
import time
from pathlib import Path

import yaml

from pec import parity
from pec.contracts import Entry
from pec.nodes.tester import MODEL_PREFIX, EvalJob, atomic_json, run_eval_substage
from pec.sandbox import PREFIX, Mount, Stack, docker

DOCKERFILE = Path(__file__).resolve().parents[3] / "sandbox" / "reference" / "Dockerfile"
CHECKS_DIR = Path(__file__).resolve().parents[1] / "checks"
MAX_IMAGE_BYTES = 6 * 1024**3


def entry_from_yaml(register_dir_name: str, eval_yaml: str | Path, task_index: int = 0) -> Entry:
    d = yaml.safe_load(Path(eval_yaml).read_text())
    t = d["tasks"][task_index]
    return Entry(entry=register_dir_name, arxiv=d.get("arxiv"), task_name=t["name"], task_path=t["task_path"],
                 repo_url=d["source"]["repository_url"], commit=d["source"]["repository_commit"])


def checkout(entry: Entry, dest: str | Path, timeout: float = 300) -> Path:
    dest = Path(dest)
    if not (dest / ".git").exists():
        subprocess.run(["git", "clone", "-q", entry["repo_url"], str(dest)], check=True, timeout=timeout)
    subprocess.run(["git", "-C", str(dest), "checkout", "-q", entry["commit"]], check=True, timeout=timeout)
    head = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != entry["commit"]:
        raise RuntimeError(f"checkout is at {head}, pinned {entry['commit']}")
    return dest


def image_tag(entry: Entry) -> str:
    return f"{PREFIX}ref-{entry['entry'].lower().replace('_', '-')}"


def image_size(tag: str) -> int:
    out = docker("image", "inspect", tag, "--format", "{{.Size}}", check=False)
    return int(out.stdout.strip() or 0)


def build_image(entry: Entry, checkout_dir: str | Path, timeout: float = 900) -> dict:
    """Build with the host's network. Returns {ok, tag, seconds, size_bytes, reason}."""
    tag = image_tag(entry)
    t0 = time.time()
    try:
        p = docker("build", "-q", "-t", tag, "-f", str(DOCKERFILE), str(checkout_dir), check=False, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"ok": False, "tag": tag, "seconds": round(time.time() - t0, 1), "size_bytes": 0,
                "reason": "reference build failed: timeout"}
    size = image_size(tag) if p.returncode == 0 else 0
    ok = p.returncode == 0 and size <= MAX_IMAGE_BYTES
    reason = "" if ok else ("reference build failed: image too large" if p.returncode == 0
                            else "reference build failed: " + p.stderr[-400:])
    if p.returncode == 0 and not ok:
        delete_image(tag)
    return {"ok": ok, "tag": tag, "seconds": round(time.time() - t0, 1), "size_bytes": size, "reason": reason}


def delete_image(tag: str) -> None:
    docker("rmi", "-f", tag, check=False)


def dir_bytes(path: str | Path) -> int:
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())


def reference_job(stack: Stack, entry: Entry, image: str, run_id: str, workdir: Path, data_dir: Path | None,
                  attempt: int = 1, stage: str = "reference") -> EvalJob:
    mounts = [Mount(CHECKS_DIR, "/pec_checks")]
    if data_dir:
        mounts.append(Mount(data_dir, "/data"))
    return EvalJob(run_id=run_id, stage=stage, attempt=attempt, stack=stack, image=image,
                   task=f"{entry['task_path']}@{entry['task_name']}", workdir=workdir, mounts=mounts,
                   secret=stack.ref_secret, cwd="/src")


def discover_sample_ids(db: sqlite3.Connection, job: EvalJob, n: int) -> list[str]:
    """First n ids (sorted) of the dataset, found by a no-model pass (mockllm) over the whole dataset.
    Stands in for Prefetch's fixed list (W1) until it exists."""
    from inspect_ai.log import read_eval_log

    r = run_eval_substage(db, job, "ids", model="mockllm/model", extra=["--no-score", "--no-fail-on-error"])
    if not r.get("log_path"):
        raise RuntimeError(f"id discovery failed: {r.get('stderr_tail')}")
    # the log header lists every dataset id, whatever happened to the one sample
    ids = read_eval_log(r["log_path"], header_only=True).eval.dataset.sample_ids or []
    return sorted(map(str, ids))[:n]


def run_reference(db: sqlite3.Connection, job: EvalJob, model: str, sample_ids: list[str]) -> dict:
    """Run the reference once on `sample_ids` with one target model; store the logged samples."""
    stack = job.stack
    before = stack.proxy_counts()["calls"]
    r = run_eval_substage(db, job, "run", model=MODEL_PREFIX + model, sample_ids=sample_ids)
    if not r.get("log_path"):
        return {**r, "ok": False, "reason": "reference run failed"}
    samples = parity.load_samples(r["log_path"])
    atomic_json(job.workdir / "reference_samples.json", samples)
    parity.write_replay(samples, job.workdir / "replay.json")
    n_ok = sum(1 for s in samples.values() if s["verdict"])
    return {**r, "ok": True, "samples": len(samples), "correct": n_ok,
            "calls": stack.proxy_counts()["calls"] - before,
            "log_bytes": dir_bytes(job.workdir / "logs")}


def run_replay(db: sqlite3.Connection, job: EvalJob, sample_ids: list[str], substage: str = "parity") -> dict:
    """Score the recorded samples again with the task in `job` (reference itself, or the built eval), via the
    replay solver. No model calls: the model is mockllm."""
    r = run_eval_substage(db, job, substage, model="mockllm/model", sample_ids=sample_ids,
                          solver="/pec_checks/replay_solver.py@replay", solver_args={"replay_file": "/work/replay.json"})
    if not r.get("log_path"):
        return {**r, "ok": False}
    return {**r, "ok": True, "samples": parity.load_samples(r["log_path"])}
