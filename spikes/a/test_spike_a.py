"""Spike A acceptance: pauses, resumes, survives kill -9, no duplicate ask rows."""

import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

GRAPH = Path(__file__).with_name("graph.py")


def run(tmp: Path, *args: str, env_extra: dict | None = None) -> dict:
    env = {**os.environ, "SPIKE_DIR": str(tmp), **(env_extra or {})}
    out = subprocess.run([sys.executable, str(GRAPH), *args], env=env, capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def execs(tmp: Path) -> list[str]:
    return (tmp / "exec.log").read_text().split()


def asks(tmp: Path) -> list[tuple]:
    return sqlite3.connect(tmp / "app.sqlite").execute("SELECT * FROM asks").fetchall()


def test_pause_and_resume_without_duplicate_ask(tmp_path):
    first = run(tmp_path, "start")
    assert first["next"] == ["guard"]  # paused at the interrupt
    ask_id = first["interrupts"][0]["ask_id"]
    assert len(asks(tmp_path)) == 1

    done = run(tmp_path, "answer", ask_id)
    assert done["next"] == []
    assert done["out"]["done"] == ["step1", "slow", "act:approve"]
    # guard re-ran from its first line on resume (spec §6.3) ...
    assert execs(tmp_path).count("guard") == 2
    # ... but INSERT OR IGNORE kept exactly one ask row (spec §7.6)
    assert len(asks(tmp_path)) == 1
    # earlier nodes were not repeated
    assert execs(tmp_path).count("step1") == 1
    assert execs(tmp_path).count("slow") == 1


def test_kill_9_mid_node_then_resume(tmp_path):
    env = {**os.environ, "SPIKE_DIR": str(tmp_path), "SLOW_SECONDS": "30"}
    proc = subprocess.Popen([sys.executable, str(GRAPH), "start"], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(100):  # wait until 'slow' has started
        if (tmp_path / "exec.log").exists() and "slow" in execs(tmp_path):
            break
        time.sleep(0.1)
    os.kill(proc.pid, signal.SIGKILL)
    proc.wait()
    assert execs(tmp_path) == ["step1", "slow"]

    resumed = run(tmp_path, "continue", env_extra={"SLOW_SECONDS": "0"})
    assert resumed["next"] == ["guard"]
    # step1 finished before the kill and was checkpointed: not repeated.
    # slow was in flight at the kill: repeated exactly once (spec G5).
    assert execs(tmp_path).count("step1") == 1
    assert execs(tmp_path).count("slow") == 2
