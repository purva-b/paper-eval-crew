"""`pec doctor`: chip, RAM, Docker VM memory, free disk, largest local model that fits beside Docker (spec §11.10)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import urllib.request
from collections.abc import Callable

GB = 1e9
OS_RESERVE_GB = 4.0          # left for macOS and the app itself
OVERHEAD = 1.2               # weights + KV cache, measured rule of thumb for Ollama models


def _run(cmd: list[str], timeout: float = 30) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def chip() -> str:
    if sys.platform == "darwin":
        return _run(["sysctl", "-n", "machdep.cpu.brand_string"]) or "unknown"
    m = re.search(r"model name\s*:\s*(.+)", _read("/proc/cpuinfo"))
    return m.group(1) if m else "unknown"


def _read(p: str) -> str:
    try:
        return open(p).read()
    except OSError:
        return ""


def ram_bytes() -> int | None:
    if sys.platform == "darwin":
        s = _run(["sysctl", "-n", "hw.memsize"])
        return int(s) if s.isdigit() else None
    m = re.search(r"MemTotal:\s+(\d+) kB", _read("/proc/meminfo"))
    return int(m.group(1)) * 1024 if m else None


def docker_vm_bytes() -> int | None:
    s = _run(["docker", "info", "--format", "{{.MemTotal}}"])
    return int(s) if s.isdigit() else None


def local_models(host: str = "http://127.0.0.1:11434") -> list[dict] | None:
    """[{name, size_bytes}] from Ollama, or None if Ollama does not answer."""
    try:
        with urllib.request.urlopen(host + "/api/tags", timeout=3) as r:
            return [{"name": m["name"], "size_bytes": m["size"]} for m in json.load(r)["models"]]
    except (OSError, ValueError, KeyError):
        return None


def largest_fitting(models: list[dict], ram: int, docker_vm: int | None) -> dict | None:
    budget = ram - (docker_vm or 0) - OS_RESERVE_GB * GB
    fits = [m for m in models if m["size_bytes"] * OVERHEAD <= budget]
    return max(fits, key=lambda m: m["size_bytes"], default=None)


def doctor(path: str = ".", *, models_fn: Callable[[], list[dict] | None] = local_models) -> dict:
    ram, vm = ram_bytes(), docker_vm_bytes()
    models = models_fn()
    best = largest_fitting(models, ram, vm) if models is not None and ram else None
    du = shutil.disk_usage(path)
    return {
        "chip": chip(),
        "ram_gb": round(ram / GB, 1) if ram else None,
        "docker_vm_gb": round(vm / GB, 1) if vm else None,
        "docker": vm is not None,
        "ollama": models is not None,
        "free_disk_gb": round(du.free / GB, 1),
        "disk_ok_for_batch": du.free / GB >= 10.0,
        "ollama_models": models or [],
        "largest_model_that_fits": best["name"] if best else None,
        "model_budget_gb": round((ram - (vm or 0) - OS_RESERVE_GB * GB) / GB, 1) if ram else None,
    }


def render(d: dict) -> str:
    return "\n".join([
        f"chip:               {d['chip']}",
        f"RAM:                {d['ram_gb']} GB",
        f"Docker VM memory:   {d['docker_vm_gb'] if d['docker'] else 'Docker not reachable'} GB",
        f"free disk:          {d['free_disk_gb']} GB ({'ok' if d['disk_ok_for_batch'] else 'below the 10 GB batch minimum'})",
        f"Ollama:             {'up' if d['ollama'] else 'not reachable'}; models: {', '.join(m['name'] for m in d['ollama_models']) or '-'}",
        f"largest model that fits beside Docker (budget {d['model_budget_gb']} GB): {d['largest_model_that_fits'] or '-'}",
    ])
