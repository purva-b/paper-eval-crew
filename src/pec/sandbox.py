"""Sandbox and proxy-sidecar lifecycle on Docker (spec 6.4, 7.0).

One `Stack` per run: an `internal: true` network (no route to the internet or the host), a normal
"egress" network, and the proxy sidecar on both (alias `pec-proxy` on the internal one). Code that
executes (inspect eval, pytest, the Reference) runs in throwaway containers on the internal network.

Every container and network carries the label `pec.run=<run_id>`. Names start with `pec-w3-`.
Shells out to the `docker` CLI, as the spec's threat model describes (7.7).
"""

from __future__ import annotations

import json
import secrets
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

PREFIX = "pec-w3-"
PROXY_PY = Path(__file__).parent / "proxy" / "proxy.py"
PROXY_IMAGE = "python:3.12-slim"
PROXY_URL = "http://pec-proxy:8080/v1"  # same name and port on every restart (eval-retry needs that)
LABEL = "pec.run"


def docker(*args: str, check: bool = True, timeout: float | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=check, timeout=timeout)


@dataclass
class Mount:
    host: Path
    container: str
    rw: bool = False

    def arg(self) -> str:
        return f"{Path(self.host).resolve()}:{self.container}:{'rw' if self.rw else 'ro'}"


@dataclass
class Stack:
    run_id: str
    upstream: str = "http://host.docker.internal:11434/v1"
    upstream_key: str = ""
    routes: dict = field(default_factory=dict)        # bare model -> [base_url, key_env_name]
    key_names: list[str] = field(default_factory=list)  # env vars passed by NAME to the proxy only
    allowed_models: list[str] = field(default_factory=list)
    grader_model: str = ""
    linux: bool = False  # Linux Docker Engine needs host-gateway (spec 7.0)
    secret: str = field(default_factory=lambda: secrets.token_hex(16))
    ref_secret: str = field(default_factory=lambda: secrets.token_hex(16))  # grader substitution on

    @property
    def internal(self) -> str:
        return f"{PREFIX}{self.run_id}-int"

    @property
    def egress(self) -> str:
        return f"{PREFIX}{self.run_id}-egress"

    @property
    def proxy(self) -> str:
        return f"{PREFIX}{self.run_id}-proxy"

    def labels(self) -> list[str]:
        return ["--label", f"{LABEL}={self.run_id}"]

    def start(self) -> None:
        self.stop()
        docker("network", "create", "--internal", *self.labels(), self.internal)
        docker("network", "create", *self.labels(), self.egress)
        env = {
            "PEC_SECRET": self.secret, "SUBSTITUTE_SECRET": self.ref_secret,
            "UPSTREAM": self.upstream, "UPSTREAM_KEY": self.upstream_key,
            "ALLOWED_MODELS": ",".join(self.allowed_models), "GRADER_MODEL": self.grader_model,
            "ROUTES": json.dumps(self.routes),
        }
        envargs = [x for k, v in env.items() for x in ("-e", f"{k}={v}")]
        envargs += [x for k in self.key_names for x in ("-e", k)]  # value comes from our env, never the command line
        host_gw = ["--add-host", "host.docker.internal:host-gateway"] if self.linux else []
        docker("run", "-d", "--name", self.proxy, "--network", self.egress, *self.labels(), *host_gw,
               "--memory", "256m", "--cpus", "1", "-v", f"{PROXY_PY.resolve()}:/app/proxy.py:ro",
               *envargs, PROXY_IMAGE, "python", "/app/proxy.py")
        docker("network", "connect", "--alias", "pec-proxy", self.internal, self.proxy)
        self._wait_proxy()

    def _wait_proxy(self, seconds: float = 20) -> None:
        deadline = time.time() + seconds
        while time.time() < deadline:
            if docker("exec", self.proxy, "python", "-c",
                      "import socket;socket.create_connection(('127.0.0.1',8080),1)", check=False).returncode == 0:
                return
            time.sleep(0.3)
        raise RuntimeError("proxy sidecar did not start")

    def stop(self) -> None:
        ids = docker("ps", "-aq", "--filter", f"label={LABEL}={self.run_id}").stdout.split()
        if ids:
            docker("rm", "-f", *ids, check=False)
        docker("network", "rm", self.internal, self.egress, check=False)

    def proxy_log(self) -> list[dict]:
        out = docker("logs", self.proxy, check=False)
        rows = []
        for line in (out.stdout + out.stderr).splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
        return rows

    def proxy_counts(self) -> dict:
        """Model calls and tokens seen by the proxy (what 'calls per entry' means in DAY4)."""
        rows = self.proxy_log()
        fw = [r for r in rows if r.get("event") == "forward"]
        return {
            "calls": len(fw),
            "ok": sum(1 for r in fw if r.get("status") == 200),
            "tokens": sum((r.get("usage") or {}).get("total_tokens", 0) for r in fw),
            "substitutions": [r for r in rows if r.get("event") == "substitute"],
            "denied": [r for r in rows if r.get("event") == "deny"],
        }

    def run(self, name: str, image: str, cmd: list[str], *, mounts: list[Mount] = (), env: dict | None = None,
            secret: str | None = None, cpus: float = 2, memory: str = "2g", timeout: float = 600,
            workdir: str | None = None, network: bool = True) -> subprocess.CompletedProcess:
        """Run `cmd` in a throwaway container on the internal network: non-root, read-only root fs,
        no capabilities, CPU/memory/pids limits, wall-clock timeout (container is removed on timeout)."""
        cname = f"{PREFIX}{self.run_id}-{name}"
        docker("rm", "-f", cname, check=False)
        envd = {"PEC_BASE_URL": PROXY_URL, "PEC_API_KEY": secret or self.secret, "HF_HUB_OFFLINE": "1",
                "HF_HUB_CACHE": "/data/hub", "HF_DATASETS_CACHE": "/tmp/hfds", "HOME": "/home/pec",
                **(env or {})}
        args = ["run", "--name", cname, *self.labels(), "--network", self.internal if network else "none",
                "--user", "10001:10001", "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                "--cpus", str(cpus), "--memory", memory, "--pids-limit", "512",
                "--tmpfs", "/tmp:rw,size=1g,mode=1777", "--tmpfs", "/home/pec:rw,size=512m,uid=10001"]
        for m in mounts:
            args += ["-v", m.arg()]
        for k, v in envd.items():
            args += ["-e", f"{k}={v}"]
        if workdir:
            args += ["-w", workdir]
        # shortcut: `datasets` needs a writable cache for lock files even offline, so the read-only
        # /data/datasets is copied to tmpfs at start. Fine for small datasets; upgrade to an overlay
        # mount when a prefetched dataset is larger than the 1 GB tmpfs.
        prelude = 'if [ -d /data/datasets ]; then cp -r /data/datasets /tmp/hfds; fi; exec "$@"'
        args += ["--entrypoint", "sh", image, "-c", prelude, "pec", *cmd]
        try:
            return docker(*args, check=False, timeout=timeout)
        except subprocess.TimeoutExpired as e:
            docker("rm", "-f", cname, check=False)
            return subprocess.CompletedProcess(args, 124, e.stdout or "", f"timeout after {timeout}s")
        finally:
            docker("rm", "-f", cname, check=False)


def sweep_orphans(live_run_ids: set[str] | frozenset[str] = frozenset(), name_prefix: str = PREFIX) -> list[str]:
    """Remove containers and networks labelled pec.run=<id> whose run is not live (spec 6.4).
    Only names starting with `name_prefix` are touched. Returns the removed run ids."""
    removed: set[str] = set()
    out = docker("ps", "-a", "--filter", f"label={LABEL}", "--filter", f"name={name_prefix}",
                 "--format", '{{.ID}} {{.Label "pec.run"}}', check=False)
    for line in out.stdout.splitlines():
        cid, _, rid = line.partition(" ")
        if rid and rid not in live_run_ids:
            docker("rm", "-f", cid, check=False)
            removed.add(rid)
    nets = docker("network", "ls", "--filter", f"label={LABEL}", "--filter", f"name={name_prefix}", "--format", '{{.ID}} {{.Label "pec.run"}}', check=False)
    for line in nets.stdout.splitlines():
        nid, _, rid = line.partition(" ")
        if rid and rid not in live_run_ids:
            docker("network", "rm", nid, check=False)
            removed.add(rid)
    return sorted(removed)
