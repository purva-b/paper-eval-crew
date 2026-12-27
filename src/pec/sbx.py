"""W5: connects the Builder's `run_in_sandbox` tool to the sandbox (spec 6.1 Builder, 7.0).

Each call copies the Builder's working directory to a fresh host directory, mounts the copy read-write at
/work in a throwaway container on the internal network (no internet, proxy reachable), runs `sh -c <cmd>`
and returns the exit code, the output tail and, for `inspect eval`, the status of the log it wrote.
The Builder's own files are never changed by a sandbox run.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from pec.sandbox import Mount, Stack

OUT_TAIL = 3500
IGNORE = shutil.ignore_patterns("__pycache__", "logs", ".pytest_cache", "*.pyc")


def log_summary(log_dir: Path) -> str:
    """Status and first errors of the newest Inspect log under `log_dir` ('' when there is none)."""
    logs = sorted([*log_dir.glob("*.eval"), *log_dir.glob("*.json")], key=lambda p: p.stat().st_mtime_ns)
    if not logs:
        return ""
    from inspect_ai.log import read_eval_log

    try:
        log = read_eval_log(str(logs[-1]))
    except Exception as e:  # truncated or unreadable
        return f"LOG unreadable: {type(e).__name__}"
    lines = [f"LOG status: {log.status}"]
    if log.error:
        lines.append(f"LOG error: {log.error.message[:600]}")
    errs = [s for s in (log.samples or []) if s.error]
    if errs:
        lines.append(f"{len(errs)} of {len(log.samples or [])} samples errored. First: {errs[0].error.message[:600]}")
        if errs[0].error.traceback:
            lines.append(errs[0].error.traceback[-800:])
    if log.results and log.results.scores:
        sc = log.results.scores[0]
        lines.append("LOG metrics: " + ", ".join(f"{k}={m.value:.3f}" for k, m in sc.metrics.items()))
    return "\n".join(lines)


class SandboxRunner:
    """Callable `cmd -> str` handed to `builder.make_tools(sandbox_runner=...)`."""

    def __init__(self, stack: Stack, image: str, workdir: Path, data_dir: Path | None, scratch: Path,
                 timeout: float = 420, start_index: int = 0) -> None:
        self.stack, self.image, self.workdir, self.data_dir = stack, image, Path(workdir), data_dir
        self.scratch, self.timeout, self.n = Path(scratch), timeout, start_index
        self.pytest_ok = False
        self.eval_ok = False
        self.history: list[dict] = []

    def __call__(self, cmd: str) -> str:
        self.n += 1
        copy = self.scratch / f"copy{self.n}"
        shutil.rmtree(copy, ignore_errors=True)
        shutil.copytree(self.workdir, copy, ignore=IGNORE)
        mounts = [Mount(copy, "/work", rw=True)]
        if self.data_dir:
            mounts.append(Mount(self.data_dir, "/data"))
        try:
            p = self.stack.run(f"sbx{self.n}", self.image, ["sh", "-c", cmd], mounts=mounts,
                               env={"PYTHONPATH": "/work/src"}, workdir="/work", timeout=self.timeout)
            out = (p.stdout + p.stderr)[-OUT_TAIL:]
            summary = log_summary(copy / "logs")
            ok = p.returncode == 0
            if "pytest" in cmd:
                self.pytest_ok = ok
            if "inspect eval" in cmd:
                self.eval_ok = ok and "LOG status: success" in summary and "samples errored" not in summary
            self.history.append({"n": self.n, "cmd": cmd[:200], "rc": p.returncode})
            return f"exit code {p.returncode}\n{out}\n{summary}".strip()
        finally:
            shutil.rmtree(copy, ignore_errors=True)

    def pending(self) -> str:
        """Reminder text while the Builder has not seen both sandbox checks succeed ('' when it has)."""
        todo = [name for name, ok in (("pytest", self.pytest_ok), ("inspect eval --limit 5", self.eval_ok)) if not ok]
        if not todo:
            return ""
        return ("You are not finished: these checks have not passed yet: " + ", ".join(todo) +
                ". Call run_in_sandbox with the exact command from sandbox_commands, read the output, and fix the code "
                "with write_file if it fails. Tool calls only.")
