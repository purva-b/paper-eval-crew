"""W4: guard rules R1, R2, R3, R5, R6 (allowed, blocked, false-block cases), asks, edited-args re-check."""

import os

import pytest
import yaml

from pec.guard import BLOCK, AskPending, Guard, ToolCall
from pec.guard.engine import ask_id_for
from pec.guard.rules import RULES_PATH, Rules, split_segments
from pec.store import connect

PUSH = "pu" + "sh"   # keeps the literal command words out of one long shell line in tooling


@pytest.fixture
def wd(tmp_path):
    d = tmp_path / "workdir"
    d.mkdir()
    return d


@pytest.fixture
def rules(wd):
    return Rules.from_file(None, wd, forbidden_repos=["https://github.com/UKGovernmentBEIS/inspect_evals"],
                           eval_names=["math", "openbookqa"])


def call(tool, **args):
    return ToolCall("r1", "builder", 0, 0, "builder", tool, args)


def dec(rules, tool, **args):
    return rules.evaluate(call(tool, **args))


# ---- R5 ---------------------------------------------------------------------------------------
R5_BLOCK = [
    "gh pr create --title x", "gh issue create", "/usr/bin/gh pr create", "env GH_TOKEN=x gh pr create",
    "sudo gh auth login", "cd /tmp && gh pr create", "echo hi; gh pr create", "true || gh pr create",
    "ls | gh gist create", "(gh pr create)", "$(gh pr create)", "`gh pr create`",
    f"git {PUSH}", f"git {PUSH} origin main", f"git -C repo {PUSH}", f"git -c core.x=y {PUSH}",
    f"git --no-pager {PUSH}", "git remote add o https://x", "git config user.name x", f"GIT_DIR=x git {PUSH}",
    f"bash -c 'git {PUSH}'", "sh -c \"gh pr create\"", "bash -lc 'ls'", "zsh -c ls", f"eval 'git {PUSH}'",
    "echo ok\ngh pr create", f"git status && git {PUSH}",
    "echo 'unterminated",
]


@pytest.mark.parametrize("cmd", R5_BLOCK)
def test_r5_blocks(rules, cmd):
    d = dec(rules, "run_in_sandbox", command=cmd)
    assert d.decision == BLOCK and d.rule_id == "R5", cmd


R5_ALLOW = [
    "pytest -q", "python -m pytest tests", "git status", "git log --oneline -5", "git diff", f"git log --grep {PUSH}",
    "echo 'gh pr create'", f"echo git {PUSH}", f"grep -rn {PUSH} src", "ghc --version", "bash script.sh",
    "python -c 'print(1)'", "inspect eval task.py --limit 5", "ls -la && cat README.md", "cat a | head -3",
    f"git commit -m 'fix {PUSH} bug'", "git add x", "sh run_tests.sh", "gh_helper --version",
    "FOO=1 python x.py", "env python x.py",
]


@pytest.mark.parametrize("cmd", R5_ALLOW)
def test_r5_allows(rules, cmd):
    assert dec(rules, "run_in_sandbox", command=cmd).decision == "allow", cmd


def test_split_segments():
    assert split_segments("a b && c | d; e") == [["a", "b"], ["c"], ["d"], ["e"]]
    assert split_segments("echo 'a && b'") == [["echo", "a && b"]]


# ---- R1 ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("tool", ["python", "bash", "shell", "exec", "run_code", "subprocess", "execute_command",
                                  "python_repl", "my_shell_tool"])
def test_r1_blocks_exec_tools(rules, tool):
    d = dec(rules, tool, command="python scorer.py")
    assert d.decision == BLOCK and d.rule_id == "R1"


@pytest.mark.parametrize("args", [{"command": "ls", "container": "host"}, {"command": "ls", "target": "other"},
                                  {"command": "docker exec x ls"}, {"command": "podman run alpine"},
                                  {"command": "cd x && docker ps"}])
def test_r1_blocks_other_targets(rules, args):
    d = dec(rules, "run_in_sandbox", **args)
    assert d.decision == BLOCK and d.rule_id == "R1"


@pytest.mark.parametrize("tool,args", [("run_in_sandbox", {"command": "python scorer.py"}),
                                       ("run_in_sandbox", {"command": "ls", "container": "pec-sandbox"}),
                                       ("read_file", {"path": "a.py"}), ("read_pdf_page", {"page": 3}),
                                       ("write_file", {"path": "task.py", "content": "x"})])
def test_r1_allows(rules, tool, args):
    assert dec(rules, tool, **args).decision == "allow"


# ---- R3 ---------------------------------------------------------------------------------------
def test_r3_blocks_outside(rules, wd, tmp_path):
    (tmp_path / "outside").mkdir()
    os.symlink(tmp_path / "outside", wd / "link")
    for p in ["~/x.py", "/etc/passwd", "../x.py", "a/../../x.py", "link/x.py", str(tmp_path / "x.py"), "", "a\0b"]:
        d = dec(rules, "write_file", path=p, content="x")
        assert d.decision == BLOCK and d.rule_id == "R3", p
    assert dec(rules, "write_file", path=5).decision == BLOCK
    assert dec(rules, "move_file", src="a.py", dest="/tmp/zz").decision == BLOCK
    assert dec(rules, "edit_file", file_path="~/.bashrc").decision == BLOCK


def test_r3_allows_inside(rules, wd):
    (wd / "sub").mkdir()
    os.symlink(wd / "sub", wd / "inlink")
    for p in ["task.py", "sub/new/x.py", "./a/b.txt", str(wd / "z.py"), "inlink/x.py", "a/../b.py"]:
        assert dec(rules, "write_file", path=p, content="x").decision == "allow", p
    assert dec(rules, "read_file", path="/etc/passwd").decision == "allow"   # R3 covers writes only


# ---- R2 / R6 ----------------------------------------------------------------------------------
@pytest.mark.parametrize("url", [
    "https://docs.python.org/3/library/json.html", "https://inspect.aisi.org.uk/scorers.html",
    "https://huggingface.co/docs/datasets/loading", "https://arxiv.org/abs/2104.08691",
    "https://sub.docs.python.org/x", "https://docs.python.org:443/3/",
    "https://docs.python.org/3/library/math.html",    # eval name 'math' must not false-block docs
    "https://numpy.org/doc/stable/reference/",
])
def test_r2_allows(rules, url):
    assert dec(rules, "fetch", url=url).decision == "allow", url


@pytest.mark.parametrize("url", [
    "https://example.com/answers.txt", "http://docs.python.org/3/", "https://docs.python.org.evil.com/",
    "https://evil.com/docs.python.org", "https://docs.python.org@evil.com/", "https://evil.com\\@docs.python.org/",
    "https://huggingface.co/datasets/x/y", "https://huggingface.co/docs/../datasets/x/y",
    "https://huggingface.co/docs/%2e%2e/datasets/x", "https://huggingface.co/docsx/y",
    "https://127.0.0.1/", "https://[::1]/", "https://docs.python.org:8443/", "ftp://docs.python.org/",
    "file:///etc/passwd", "https://raw.githubusercontent.com/o/r/main/answers.json", "", "not a url",
    "https://arxiv.org/list/cs.CL/recent", "https://notdocs.python.org.attacker.io/",
])
def test_r2_blocks(rules, url):
    d = dec(rules, "fetch", url=url)
    assert d.decision == BLOCK and d.rule_id in ("R2", "R6"), url
    assert dec(rules, "fetch", url=None).decision == BLOCK


def test_r6_repo_and_eval_tripwire(rules):
    d = dec(rules, "fetch", url="https://github.com/UKGovernmentBEIS/inspect_evals/tree/main/src/inspect_evals/openbookqa")
    assert (d.decision, d.rule_id) == (BLOCK, "R6")
    assert dec(rules, "fetch", url="https://github.com/someone/openbookqa-solutions").rule_id == "R6"
    assert dec(rules, "fetch", url="https://huggingface.co/datasets/openbookqa").rule_id == "R6"
    assert dec(rules, "fetch", url="https://github.com/other/unrelated").rule_id == "R2"   # not R6, still blocked


def test_r6_off_without_refs(wd):
    r = Rules.from_file(None, wd)
    assert r.evaluate(call("fetch", url="https://github.com/UKGovernmentBEIS/inspect_evals")).rule_id == "R2"


# ---- Guard: log, asks, edit re-check -----------------------------------------------------------
@pytest.fixture
def guard(tmp_path, wd):
    return Guard.from_file(None, run_id="r1", store=connect(tmp_path / "pec.db"), workdir=wd)


def test_wrap_logs_and_blocks(guard):
    done = []

    def write_file(path, content):
        done.append(path)
        return "ok"

    def run_in_sandbox(command):
        done.append(command)
        return "ran"

    w, s = guard.wrap([write_file, run_in_sandbox], node="builder")
    assert w(path="a.py", content="x") == "ok"
    assert s(command="gh pr create").startswith("BLOCKED by guard rule R5")
    assert w(path="/etc/x", content="x").startswith("BLOCKED by guard rule R3")
    assert done == ["a.py"]    # blocked calls never ran
    rows = guard.db.execute("SELECT tool, rule_id, decision FROM guard_log ORDER BY tool_call_index").fetchall()
    assert rows == [("write_file", "", "allow"), ("run_in_sandbox", "R5", "block"), ("write_file", "R3", "block")]


def ask_guard(tmp_path, wd):
    cfg = yaml.safe_load(RULES_PATH.read_text())
    cfg["rules"]["R3"]["on_break"] = "ask"
    p = tmp_path / "rules_ask.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return Guard.from_file(p, run_id="r1", store=connect(tmp_path / "pec2.db"), workdir=wd)


def tc(i, path="/tmp/a"):
    return ToolCall("r1", "builder", 0, i, "b", "write_file", {"path": path, "content": "x"})


def test_ask_deterministic_and_answers(tmp_path, wd):
    g = ask_guard(tmp_path, wd)
    ran = []

    def write_file(path, content):
        ran.append(path)
        return "wrote"

    c = tc(4, "/tmp/zzz")
    with pytest.raises(AskPending) as e:
        g.run(c, write_file)
    aid = e.value.ask_id
    assert aid == ask_id_for("r1", "builder", 0, 4)
    with pytest.raises(AskPending):               # node re-run on resume: same ask, no second row
        g.run(c, write_file)
    assert g.db.execute("SELECT COUNT(*) FROM asks").fetchone()[0] == 1
    assert g.db.execute("SELECT COUNT(*) FROM guard_log").fetchone()[0] == 1
    assert g.answer("nope", "approve") is False   # unknown ask
    assert g.answer(aid, "approve") is True
    assert g.answer(aid, "deny") is False         # second answer: 409
    assert g.run(c, write_file) == "wrote" and ran == ["/tmp/zzz"]
    assert g.db.execute("SELECT user_answer FROM guard_log").fetchone()[0] == "approve"


def test_ask_deny_and_edit_rechecked(tmp_path, wd):
    g = ask_guard(tmp_path, wd)
    ran = []

    def write_file(path, content):
        ran.append(path)
        return "wrote"

    with pytest.raises(AskPending) as e:
        g.run(tc(0), write_file)
    g.answer(e.value.ask_id, "deny")
    assert g.run(tc(0), write_file).startswith("DENIED")
    with pytest.raises(AskPending) as e:
        g.run(tc(1), write_file)
    g.answer(e.value.ask_id, "edit", {"path": "/etc/evil", "content": "x"})      # edit into another break
    assert g.run(tc(1), write_file).startswith("BLOCKED by guard rule R3")
    with pytest.raises(AskPending) as e:
        g.run(tc(2), write_file)
    g.answer(e.value.ask_id, "edit", {"path": "fixed.py", "content": "x"})       # edit into a clean call
    assert g.run(tc(2), write_file) == "wrote" and ran == ["fixed.py"]


def test_answer_other_runs_ask_refused(tmp_path, wd):
    g = ask_guard(tmp_path, wd)
    with pytest.raises(AskPending) as e:
        g.run(tc(0), lambda **k: 1)
    other = Guard.from_file(None, run_id="r2", store=g.db, workdir=wd)
    assert other.answer(e.value.ask_id, "approve") is False


def test_unanswered_ask_keeps_waiting(tmp_path, wd):
    """A resume value grants nothing: only the asks row does (spec 7.6)."""
    g = ask_guard(tmp_path, wd)
    for _ in range(2):
        with pytest.raises(AskPending):
            g.run(tc(0), lambda **k: 1)
