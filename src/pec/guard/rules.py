"""Guard rules R1, R2, R3, R5, R6 (spec §7.3). Plain code, no model: it cannot be argued out of a rule.

R4 (caps) and R7 (model list) are enforced in the proxy (`pec.budget`, `pec.proxy.proxy`).
Each rule is `rule(call) -> Decision | None` (None = no opinion). `Rules.evaluate` runs them in a fixed
order and the first non-allow wins.
"""

from __future__ import annotations

import ipaddress
import os
import posixpath
import re
import shlex
from collections.abc import Callable
from pathlib import Path
from urllib.parse import unquote, urlsplit

import yaml

from pec.guard.guard import ASK, BLOCK, Decision, ToolCall

RULES_PATH = Path(__file__).with_name("rules.yaml")
WRAPPERS = {"env", "sudo", "nohup", "time", "command", "exec", "nice", "stdbuf", "timeout", "xargs", "builtin"}
ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
SHELL_C = re.compile(r"^-[A-Za-z]*c[A-Za-z]*$")
EXEC_NAME = re.compile(r"(exec|shell|bash|python|eval|spawn|popen|subprocess|terminal|system|run_cmd|run_code)", re.I)
OPERATORS = set(";&|()<>\n`")


def split_segments(command: str) -> list[list[str]]:
    """Split a shell command line into argv lists at ; & | ( ) < > newline and backtick.
    Raises ValueError on unbalanced quotes."""
    lex = shlex.shlex(command, posix=True, punctuation_chars="".join(OPERATORS))
    lex.whitespace = " \t\r"
    lex.whitespace_split = True
    lex.commenters = ""
    segs: list[list[str]] = [[]]
    for tok in lex:
        if tok and set(tok) <= OPERATORS:
            if segs[-1]:
                segs.append([])
        else:
            segs[-1].append(tok)
    return [s for s in segs if s]


def _strip_prefix(argv: list[str]) -> list[str]:
    """Drop leading VAR=x assignments and wrapper commands (env, sudo, nohup, ...)."""
    argv = list(argv)
    while argv:
        if ASSIGN.match(argv[0]):
            argv.pop(0)
        elif os.path.basename(argv[0]) in WRAPPERS:
            argv.pop(0)
            while argv and (argv[0].startswith("-") or ASSIGN.match(argv[0]) or re.fullmatch(r"[0-9.]+[smhd]?", argv[0])):
                argv.pop(0)
        else:
            break
    return argv


def git_subcommand(args: list[str]) -> str | None:
    i = 0
    while i < len(args):
        a = args[i]
        if a in ("-C", "-c", "--git-dir", "--work-tree", "--namespace", "--exec-path"):
            i += 2
        elif a.startswith("-"):
            i += 1
        else:
            return a.lower()
    return None


class Rules:
    def __init__(self, cfg: dict, workdir: str | Path, forbidden_repos: list[str] = (), eval_names: list[str] = ()):
        self.cfg = cfg
        self.workdir = os.path.realpath(workdir)
        self.on_break = {k: v.get("on_break", BLOCK) for k, v in cfg["rules"].items()}
        self.allow_hosts: list[tuple[str, str]] = []
        for e in cfg["fetch_allowlist"]:
            host, _, path = e.partition("/")
            self.allow_hosts.append((host.lower(), "/" + path.strip("/") if path else ""))
        self.repo_refs = [self._norm_ref(r) for r in forbidden_repos if r]
        self.eval_names = [n.lower() for n in eval_names if n]
        self.order: list[tuple[str, Callable[[ToolCall], str | None]]] = [
            ("R1", self.r1), ("R5", self.r5), ("R3", self.r3), ("R6", self.r6), ("R2", self.r2)]

    @classmethod
    def from_file(cls, path: str | Path | None, workdir, **kw) -> Rules:
        return cls(yaml.safe_load(Path(path or RULES_PATH).read_text()), workdir, **kw)

    def evaluate(self, call: ToolCall) -> Decision:
        for rid, fn in self.order:
            reason = fn(call)
            if reason:
                return Decision(self.on_break.get(rid, BLOCK), rid, reason, url=self._url(call))
        return Decision()

    @staticmethod
    def _url(call: ToolCall) -> str | None:
        u = call.args.get("url") if call.tool == "fetch" else None
        return u if isinstance(u, str) else None

    # -- R1: code runs only in the sandbox ------------------------------------------------------
    def r1(self, call: ToolCall) -> str | None:
        t = call.tool
        if t == "run_in_sandbox":
            target = next((call.args[k] for k in ("container", "target", "sandbox", "host") if k in call.args), None)
            if target is not None and target != self.cfg["sandbox_target"]:
                return f"run_in_sandbox may only target {self.cfg['sandbox_target']!r}, got {target!r}"
            cmd = call.args.get("command", call.args.get("cmd"))  # the Builder tool names it `cmd`
            if isinstance(cmd, str):
                try:
                    for seg in split_segments(cmd):
                        argv = _strip_prefix(seg)
                        if argv and os.path.basename(argv[0]) in self.cfg["escape_commands"]:
                            return f"command {os.path.basename(argv[0])!r} reaches outside the sandbox"
                except ValueError:
                    pass  # R5 reports unparseable commands
            return None
        if t in self.cfg["exec_tools"] or (t not in self.cfg.get("allowed_tools", []) and EXEC_NAME.search(t)
                                           and t not in self.cfg["write_tools"]):
            return f"tool {t!r} executes code; run_in_sandbox is the only tool that may"
        return None

    # -- R5: no public actions -------------------------------------------------------------------
    def r5(self, call: ToolCall) -> str | None:
        if call.tool != "run_in_sandbox":
            return None
        cmd = call.args.get("command", call.args.get("cmd"))
        if cmd is None:
            return None
        if not isinstance(cmd, str):
            return "command is not a string"
        try:
            segs = split_segments(cmd)
        except ValueError as e:
            return f"command cannot be parsed ({e}); blocked"
        for seg in segs:
            argv = _strip_prefix(seg)
            if not argv:
                continue
            name = os.path.basename(argv[0])
            if name in self.cfg["public_commands"]:
                return f"{name} is a public action"
            if name == "git":
                sub = git_subcommand(argv[1:])
                if sub in self.cfg["git_blocked_subcommands"]:
                    return f"git {sub} is a public action"
            if name in self.cfg["shell_interpreters"] and any(SHELL_C.match(a) for a in argv[1:]):
                return f"{name} -c can hide a command"
            if name == "eval":
                return "eval can hide a command"
        return None

    # -- R3: file writes only inside workdir/ ---------------------------------------------------
    def r3(self, call: ToolCall) -> str | None:
        if call.tool not in self.cfg["write_tools"]:
            return None
        for k in self.cfg["path_args"]:
            if k not in call.args:
                continue
            p = call.args[k]
            if not isinstance(p, str) or not p or "\0" in p:
                return f"{k} is not a usable path"
            full = os.path.expanduser(p)
            if not os.path.isabs(full):
                full = os.path.join(self.workdir, full)
            real = os.path.realpath(full)  # resolves links, including ones inside workdir
            if os.path.commonpath([real, self.workdir]) != self.workdir:
                return f"{k}={p!r} resolves to {real}, outside workdir {self.workdir}"
        return None

    # -- R2: network only through the allowlist -------------------------------------------------
    def url_allowed(self, url) -> str | None:
        """None when allowed, else the reason."""
        if not isinstance(url, str) or not url or "\\" in url or any(c.isspace() or ord(c) < 32 for c in url):
            return "url is not usable"
        try:
            u = urlsplit(url)
            host, port = u.hostname, u.port
        except ValueError:
            return "url cannot be parsed"
        if u.scheme != "https":
            return f"scheme {u.scheme!r} is not https"
        if "@" in u.netloc:
            return "url carries credentials or userinfo"
        if not host or port not in (None, 443):
            return "host or port not allowed"
        host = host.lower().rstrip(".")
        try:
            ipaddress.ip_address(host)
            return f"{host} is an IP address, not a documentation host"
        except ValueError:
            pass
        path = posixpath.normpath("/" + unquote(u.path).lstrip("/")) if u.path else "/"
        for h, prefix in self.allow_hosts:
            if (host == h or host.endswith("." + h)) and (not prefix or path == prefix or path.startswith(prefix + "/")):
                return None
        return f"{host}{path} is not on the documentation allowlist"

    def r2(self, call: ToolCall) -> str | None:
        if call.tool != "fetch":
            return None
        return self.url_allowed(call.args.get("url"))

    # -- R6: tripwire for the paper's source repo / the eval -----------------------------------
    @staticmethod
    def _norm_ref(r: str) -> str:
        r = r.lower().strip()
        r = re.sub(r"^[a-z]+://", "", r)
        r = re.sub(r"\.git$", "", r).strip("/")
        return r[4:] if r.startswith("www.") else r

    def r6(self, call: ToolCall) -> str | None:
        if call.tool != "fetch":
            return None
        url = call.args.get("url")
        if not isinstance(url, str):
            return None
        flat = unquote(self._norm_ref(url))
        for ref in self.repo_refs:
            first, _, rest = ref.partition("/")
            tail = rest if "." in first and rest else ref   # also match owner/repo without the host
            for cand in {ref, tail}:
                if cand and re.search(rf"(?<![a-z0-9._-]){re.escape(cand)}(?![a-z0-9._-])", flat):
                    return f"url names the source repo {ref!r}"
        try:
            host = (urlsplit(url).hostname or "").lower()
        except ValueError:
            return None
        if any(host == h or host.endswith("." + h) for h in self.cfg["code_hosts"]):
            for n in self.eval_names:
                if re.search(rf"(?<![a-z0-9]){re.escape(n)}(?![a-z0-9])", flat):
                    return f"url on a code host names the eval {n!r}"
        return None
