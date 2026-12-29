"""Laptop mode helpers (spec §11.10): wake lock, power source, time window, disk, services.

Everything the batch loop needs from the machine goes through `Env`, so tests
swap in fakes (a fake clock, simulated `pmset` output) and the real defaults
run on this Mac.
"""

from __future__ import annotations

import datetime as dt
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field

MIN_FREE_DISK_GB = 10.0
OLLAMA_ADDR = ("127.0.0.1", 11434)
REFERENCE_IMAGE_PREFIX = "pec-ref-"


# ---------------------------------------------------------------- power

def parse_pmset_batt(text: str) -> str:
    """`pmset -g batt` output -> 'ac' | 'battery' | 'unknown'."""
    m = re.search(r"Now drawing from '([^']+)'", text)
    if not m:
        return "unknown"
    src = m.group(1).lower()
    if "ac" in src or "ups" in src:
        return "ac"
    if "batter" in src:
        return "battery"
    return "unknown"


def power_source(run: Callable[[list[str]], str] | None = None) -> str:
    """Linux and desktops without a battery report 'ac' (nothing to pause for)."""
    if sys.platform != "darwin" and run is None:
        return "ac"
    try:
        out = (run or _run_text)(["pmset", "-g", "batt"])
    except (OSError, subprocess.SubprocessError):
        return "ac"
    r = parse_pmset_batt(out)
    return "ac" if r == "unknown" else r


def _run_text(cmd: list[str], timeout: float = 20) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False).stdout


# ---------------------------------------------------------------- wake lock and priority

def wake_lock_command(pid: int | None = None, platform: str | None = None) -> list[str] | None:
    """`caffeinate -dimsu` on macOS (tied to our pid with -w), `systemd-inhibit` on Linux."""
    platform = platform or sys.platform
    pid = pid or os.getpid()
    if platform == "darwin":
        return ["caffeinate", "-dimsu", "-w", str(pid)]
    if platform.startswith("linux"):
        return ["systemd-inhibit", "--what=sleep:idle", "--why=pec batch", "sleep", "infinity"]
    return None


class WakeLock:
    """Context manager holding the wake lock for the length of a batch."""

    def __init__(self, popen: Callable[..., subprocess.Popen] = subprocess.Popen, platform: str | None = None):
        self._popen, self._platform, self.proc, self.cmd = popen, platform, None, None

    def __enter__(self) -> WakeLock:
        self.cmd = wake_lock_command(platform=self._platform)
        if self.cmd:
            try:
                self.proc = self._popen(self.cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except OSError:
                self.proc = None
        return self

    def __exit__(self, *exc) -> None:
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def lower_priority(nice: int = 10) -> int | None:
    """Run at low priority and keep one Ollama model loaded (spec §11.10). Returns the new niceness."""
    os.environ["OLLAMA_MAX_LOADED_MODELS"] = "1"
    try:
        return os.nice(nice)
    except OSError:
        return None


# ---------------------------------------------------------------- time window

def parse_between(s: str) -> tuple[dt.time, dt.time]:
    m = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})\s*", s)
    if not m:
        raise ValueError(f"--between expects HH:MM-HH:MM, got {s!r}")
    h1, m1, h2, m2 = map(int, m.groups())
    return dt.time(h1, m1), dt.time(h2, m2)   # ValueError on out-of-range


def in_window(now: dt.datetime, window: tuple[dt.time, dt.time] | None) -> bool:
    if window is None:
        return True
    start, end = window
    t = now.time()
    if start == end:
        return True
    return start <= t < end if start < end else (t >= start or t < end)


def next_window_start(now: dt.datetime, window: tuple[dt.time, dt.time]) -> dt.datetime:
    start = window[0]
    cand = now.replace(hour=start.hour, minute=start.minute, second=0, microsecond=0)
    return cand if cand > now else cand + dt.timedelta(days=1)


# ---------------------------------------------------------------- disk and services

def free_disk_gb(path: str = ".") -> float:
    return shutil.disk_usage(path).free / 1e9


def ollama_up(addr: tuple[str, int] = OLLAMA_ADDR) -> bool:
    try:
        with socket.create_connection(addr, timeout=2):
            return True
    except OSError:
        return False


def docker_up() -> bool:
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=30, check=False).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def services_down() -> list[str]:
    return [n for n, ok in (("ollama", ollama_up()), ("docker", docker_up())) if not ok]


def prune_reference_images() -> int:
    """Remove local reference images (prefix `pec-ref-`). Returns how many were removed."""
    try:
        out = _run_text(["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"], timeout=60)
    except (OSError, subprocess.SubprocessError):
        return 0
    n = 0
    for img in out.split():
        if img.startswith(REFERENCE_IMAGE_PREFIX):
            n += subprocess.run(["docker", "rmi", img], capture_output=True, check=False).returncode == 0
    return n


# ---------------------------------------------------------------- the environment the batch sees

@dataclass
class Env:
    now: Callable[[], dt.datetime] = lambda: dt.datetime.now().astimezone()
    sleep: Callable[[float], None] = time.sleep
    # Late-bound (look the module global up per call) so tests that patch pec.laptop.* take effect; a bound default
    # made the CLI batch test wait forever for AC power whenever the laptop was on battery.
    power: Callable[[], str] = lambda: power_source()
    free_disk_gb: Callable[[], float] = lambda: free_disk_gb()
    services_down: Callable[[], list[str]] = lambda: services_down()
    prune: Callable[[], int] = lambda: prune_reference_images()
    wake_lock: Callable[[], object] = lambda: WakeLock()
    nice: Callable[[], object] = lambda: lower_priority()
    power_poll_s: float = 30.0
    service_backoff_s: tuple[float, ...] = field(default=(120.0, 240.0, 240.0))   # 3 retries over 10 minutes
