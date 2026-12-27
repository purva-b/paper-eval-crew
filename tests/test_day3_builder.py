import ast

import pytest

from pec import store
from pec.models import ScriptedChatModel
from pec.nodes import builder

SPEC = {"entry": "demo-eval", "task_name": "demo", "answer_format": "choice", "scoring_rule": "acc",
        "model_graded": False}
PLAN = {"order": []}


def call(name, **args):
    return {"content": "", "tool_calls": [{"name": name, "args": args, "id": f"id-{name}-{len(args)}"}]}


def run(tmp_path, replies, plan=PLAN, **kw):
    db = store.connect(tmp_path / "pec.db")
    llm = ScriptedChatModel(replies=replies)
    out = builder.run_builder(spec=SPEC, plan=plan, dataset_info={"description": "demo"}, llm=llm,
                              workdir=tmp_path / "work", db=db, run_id="r1", attempt=1,
                              checkpoint_db=tmp_path / "ckpt.db", thread_id="t1", **kw)
    return out, db, llm


def test_nudges_until_plan_files_are_written(tmp_path):
    out, _, llm = run(tmp_path, [
        {"content": "I will start now."},                       # no tool call, file untouched -> nudged
        call("write_file", path="src/demo_eval/demo_eval.py", content="X = 2\n"),
        {"content": "done"},
    ], plan={"order": ["src/demo_eval/demo_eval.py"]})
    assert out["final"] == "done" and llm.cursor == 3
    assert "still unchanged" in llm.seen[1][-1].content


def test_nudges_are_capped(tmp_path):
    out, _, llm = run(tmp_path, [{"content": "no"}] * 4, plan={"order": ["README.md"]})
    assert llm.cursor == 4 and out["final"] == "no"  # 1 call + 3 nudged retries, then it ends


def test_text_tool_call_is_recovered():
    ai = builder.AIMessage(content='Sure.\n{"name": "read_file", "arguments": {"path": "a"}}')
    got = builder.recover_tool_call(ai, {"read_file"})
    assert got.tool_calls[0]["name"] == "read_file" and got.tool_calls[0]["args"] == {"path": "a"}
    assert not builder.recover_tool_call(ai, {"write_file"}).tool_calls


def test_template_renders_and_parses(tmp_path):
    files = builder.render_template("A", tmp_path, eval_name="demo-eval", description="Demo")
    assert "src/demo_eval/demo_eval.py" in files and "pyproject.toml" in files
    for f in files:
        assert "__PKG__" not in f and "__EVAL__" not in f
        if f.endswith(".py"):
            ast.parse((tmp_path / f).read_text())


def test_loop_tools_guard_log_and_one_call_per_step(tmp_path):
    two = {"content": "", "tool_calls": [
        {"name": "read_file", "args": {"path": "README.md"}, "id": "a"},
        {"name": "read_file", "args": {"path": "pyproject.toml"}, "id": "b"}]}
    out, db, llm = run(tmp_path, [
        call("read_file", path="src/demo_eval/demo_eval.py"),
        two,
        call("write_file", path="src/demo_eval/demo_eval.py", content="X = 1\n"),
        call("read_file", path="../../etc/passwd"),          # escapes workdir
        call("run_in_sandbox", cmd="pytest"),                 # not implemented yet
        call("fetch", url="https://evil.example.com/x"),      # not on the allowlist
        {"content": "done"},
    ])
    assert out["final"] == "done" and out["steps"] == 6
    assert (tmp_path / "work/src/demo_eval/demo_eval.py").read_text() == "X = 1\n"
    tool_msgs = [m for m in llm.seen[-1] if m.type == "tool"]
    texts = [m.content for m in tool_msgs]
    assert any(t.startswith("skipped: one tool call per step") for t in texts)
    assert any("PermissionError" in t and "workdir" in t for t in texts)
    assert any("NotImplementedError" in t for t in texts)
    assert any(t.startswith("BLOCKED by guard") and "R2" in t for t in texts)  # W9: the real guard, not the allow-all stub
    rows = db.execute("SELECT tool_call_index, tool, decision FROM guard_log ORDER BY tool_call_index").fetchall()
    assert [r[0] for r in rows] == [0, 1, 2, 3, 4, 5]
    assert [r[2] for r in rows] == ["allow"] * 5 + ["block"]


def test_guard_log_insert_is_idempotent(tmp_path):
    from pec.guard import guard
    db = store.connect(tmp_path / "pec.db")
    c = guard.ToolCall("r", "builder", 1, 0, "builder", "read_file", {"path": "a"})
    guard.check(db, c)
    guard.check(db, c)  # node re-run after an interrupt
    assert db.execute("SELECT count(*) FROM guard_log").fetchone()[0] == 1


def test_step_limit_is_reported_not_raised(tmp_path):
    out, _, _ = run(tmp_path, [call("read_file", path="README.md")] * 10, max_steps=2)
    assert out["final"] == "step limit reached"


def test_write_file_cannot_escape(tmp_path):
    t = builder.make_tools(tmp_path / "w")
    (tmp_path / "w").mkdir()
    with pytest.raises(PermissionError):
        t["write_file"].invoke({"path": "../x", "content": "no"})
    assert not (tmp_path / "x").exists()


def test_fetch_allowlist_uses_injected_getter(tmp_path):
    t = builder.make_tools(tmp_path, http_get=lambda u: "DOC " + u)
    assert t["fetch"].invoke({"url": "https://inspect.aisi.org.uk/tasks.html"}).startswith("DOC ")
    with pytest.raises(PermissionError):
        t["fetch"].invoke({"url": "http://inspect.aisi.org.uk/tasks.html"})  # not https


def test_resume_does_not_repeat_finished_model_calls(tmp_path):
    """Crash after step 2's tool ran: resume replays nothing that was checkpointed."""
    replies = [call("read_file", path="README.md"), call("read_file", path="pyproject.toml"), {"content": "done"}]
    db = store.connect(tmp_path / "pec.db")
    boom = {"n": 0}
    llm1 = ScriptedChatModel(replies=replies[:2] + [lambda m: (_ for _ in ()).throw(RuntimeError("crash"))])
    kw = dict(spec=SPEC, plan=PLAN, dataset_info={}, workdir=tmp_path / "work", db=db, run_id="r", attempt=1,
              checkpoint_db=tmp_path / "ckpt.db", thread_id="t")
    with pytest.raises(RuntimeError):
        builder.run_builder(llm=llm1, **kw)
    llm2 = ScriptedChatModel(replies=[replies[2]])  # only the in-flight call is asked again
    out = builder.run_builder(llm=llm2, resume=True, **kw)
    assert out["final"] == "done" and llm2.cursor == 1 and boom["n"] == 0


def test_write_file_undoes_double_escaped_newlines(tmp_path):
    t = builder.make_tools(tmp_path)
    t["write_file"].invoke({"path": "a.py", "content": 'x = 1\\ny = "a"\\n'})
    assert (tmp_path / "a.py").read_text() == 'x = 1\ny = "a"\n'
    t["write_file"].invoke({"path": "b.py", "content": "s = 'a\\nb'\nz = 1\n"})  # real newlines: untouched
    assert (tmp_path / "b.py").read_text() == "s = 'a\\nb'\nz = 1\n"


def test_mixed_escapes_are_undone_when_literals_dominate(tmp_path):
    t = builder.make_tools(tmp_path)
    t["write_file"].invoke({"path": "c.yaml", "content": 'title: "x"\ndescription: |\\n  d\\ngroup: K\\n'})
    assert (tmp_path / "c.yaml").read_text() == 'title: "x"\ndescription: |\n  d\ngroup: K\n'
