"""W5 tests: no Docker, no Ollama, no network."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from pec import run as R
from pec import store
from pec.models import ScriptedChatModel
from pec.nodes import builder as B
from pec.nodes import judge
from pec.nodes import reporter
from pec.sbx import SandboxRunner


def make_ctx(tmp_path: Path, cfg=None) -> R.RunCtx:
    db = tmp_path / "pec.sqlite"
    s = store.connect(db)
    rid = R._new_run(cfg or {"paper_url": "x", "entry": "e", "benchmark": True, "models": {}}, s)
    return R.RunCtx(rid, db, cfg or {"paper_url": "x", "entry": "e", "benchmark": True, "models": {}})


def test_stage_contract_skip_rerun_and_hash(tmp_path):
    ctx = make_ctx(tmp_path)
    out = ctx.run_dir / "o.json"
    calls = []

    def fn():
        calls.append(1)
        R.atomic_json(out, {"x": 1})

    ctx.stage("scout", 1, "h1", out, fn)
    ctx.stage("scout", 1, "h1", out, fn)          # done, same hash, file exists: skipped
    assert len(calls) == 1
    ctx.stage("scout", 1, "h2", out, fn)          # input changed: runs again
    assert len(calls) == 2
    out.unlink()
    ctx.stage("scout", 1, "h2", out, fn)          # row done but file gone: runs again
    assert len(calls) == 3
    assert ctx.db.execute("SELECT status FROM stages").fetchone()[0] == "done"
    types = [e["type"] for e in __import__("pec.runapi", fromlist=["x"]).events_after(ctx.db, ctx.run_id)]
    assert types.count("node_start") == 3 and types.count("node_end") == 3


def test_stage_crash_leaves_started_row_and_reruns(tmp_path):
    ctx = make_ctx(tmp_path)
    out = ctx.run_dir / "o.json"

    def boom():
        raise RuntimeError("x")

    with pytest.raises(RuntimeError):
        ctx.stage("reader", 1, "h", out, boom)
    assert ctx.db.execute("SELECT status FROM stages").fetchone()[0] == "started"
    ran = []
    ctx.stage("reader", 1, "h", out, lambda: (ran.append(1), R.atomic_json(out, {})))
    assert ran


def test_cancel_is_not_swallowed(tmp_path):
    ctx = make_ctx(tmp_path)
    ctx.db.execute("UPDATE runs SET status='cancelled' WHERE run_id=?", (ctx.run_id,))
    with pytest.raises(R.Cancelled):
        ctx.stage("scout", 1, "h", ctx.run_dir / "o", lambda: None)


def test_repeated_calls_counting():
    rows = [{"ev": "start", "h": "a"}, {"ev": "end", "h": "a"},
            {"ev": "start", "h": "b"},                      # in flight at the kill
            {"ev": "start", "h": "b"}, {"ev": "end", "h": "b"},   # sent again: allowed once
            {"ev": "start", "h": "a"}]                       # a finished call sent again: violation
    r = R.repeated_calls(rows)
    assert r == {"starts": 4, "after_end": 1, "in_flight": 1}


def test_caching_llm_replays_finished_calls(tmp_path):
    inner = ScriptedChatModel(replies=["one", "two"])
    path = tmp_path / "c.jsonl"
    c = R.CachingLLM(inner, path)
    msgs = [HumanMessage(content="q1")]
    assert c.bind(response_format={"a": 1}).invoke(msgs).content == "one"
    c2 = R.CachingLLM(inner, path)                      # new process after a crash
    assert c2.bind(response_format={"a": 1}).invoke(msgs).content == "one"
    assert inner.cursor == 1                            # no second model call
    assert c2.bind(response_format={"a": 1}).invoke([HumanMessage(content="q2")]).content == "two"


class FakeStack:
    def __init__(self, rc=0, out=""):
        self.rc, self.out, self.calls = rc, out, []

    def run(self, name, image, cmd, **kw):
        self.calls.append((name, cmd, [str(m.container) for m in kw["mounts"]]))
        return SimpleNamespace(returncode=self.rc, stdout=self.out, stderr="")


def test_sandbox_runner_fresh_copy_and_flags(tmp_path):
    wd = tmp_path / "wd"
    (wd / "src").mkdir(parents=True)
    (wd / "src" / "a.py").write_text("x")
    (wd / "logs").mkdir()
    st = FakeStack(out="1 passed")
    r = SandboxRunner(st, "img", wd, None, tmp_path / "scratch")
    assert "Run the" not in r.pending() and "pytest" in r.pending()
    out = r("python -m pytest -q tests")
    assert out.startswith("exit code 0") and r.pytest_ok and not r.eval_ok
    assert "inspect eval" in r.pending()
    assert not (tmp_path / "scratch" / "copy1").exists()      # the copy is removed
    assert st.calls[0][2] == ["/work"]
    SandboxRunner(FakeStack(rc=1), "img", wd, None, tmp_path / "s2")("python -m pytest")


def test_builder_runs_sandbox_and_is_nudged_until_checks_pass(tmp_path, monkeypatch):
    monkeypatch.setattr('pec.sbx.log_summary', lambda d: 'LOG status: success')
    wd = tmp_path / "work"
    runner = SandboxRunner(FakeStack(out="ok"), "img", wd, None, tmp_path / "sbx")
    wd.mkdir()
    (wd / "f.py").write_text("old")

    def call(name, i, **args):
        return {"content": "", "tool_calls": [{"name": name, "args": args, "id": f"c{i}"}]}

    llm = ScriptedChatModel(replies=[
        {"content": "I am done"},                                  # no tool call, nothing verified: nudged
        call("run_in_sandbox", 1, cmd="python -m pytest -q tests"),
        {"content": "done"},                                       # eval still missing: nudged again
        call("run_in_sandbox", 2, cmd="inspect eval x --limit 5"),
        {"content": "done"},
    ])
    db = store.connect(tmp_path / "d.sqlite")
    spec = {"entry": "demo", "task_name": "demo", "answer_format": "choice", "scoring_rule": "", "model_graded": False}
    out = B.run_builder(spec=spec, plan={"order": []}, dataset_info={}, llm=llm, workdir=wd, db=db, run_id="r", attempt=2,
                        checkpoint_db=tmp_path / "ck.sqlite", thread_id="t", category="A", tools=B.make_tools(wd, sandbox_runner=runner),
                        feedback="pytest failed: KeyError", verify_pending=runner.pending)
    assert out["final"] == "done" and out["steps"] == 2
    assert runner.pytest_ok
    first_human = [m for m in llm.seen[0] if isinstance(m, HumanMessage)][0].content
    assert "KeyError" in first_human                                # fix round carries the failure
    assert (wd / "f.py").read_text() == "old"                       # fix round does not re-render the template


def test_decide_m9():
    d = judge.decide_m9(benchmark=True, failure=("build_failed", "3 attempts"), verdict=None)
    assert not d["covered"] and d["reason_code"] == "build_failed" and d["failing_step"] == "builder/tester"
    ok = {"status": "pass", "dataset_parity": {"pass": True, "shared": 20, "mismatches": []},
          "scorer_parity": {"status": "pass", "n": 20, "kappa": 1.0, "k0": 0.8},
          "negative_controls": {"gate_power_ok": True}}
    d = judge.decide_m9(benchmark=True, failure=None, verdict=ok)
    assert d["covered"] and d["parity"] == "pass" and "kappa 1.0" in d["reason"]
    bad = {**ok, "status": "fail", "dataset_parity": {"pass": False, "shared": 20, "mismatches": [{"id": "1"}]}}
    d = judge.decide_m9(benchmark=True, failure=None, verdict=bad)
    assert d["reason_code"] == "dataset_parity_fail" and d["failing_step"] == "dataset_parity"
    inc = {**ok, "status": "inconclusive", "scorer_parity": {"status": "inconclusive", "n": 20, "kappa": 1.0, "k0": 0.8}}
    assert judge.decide_m9(benchmark=True, failure=None, verdict=inc)["parity"] == "inconclusive"
    low = {**ok, "status": "fail", "negative_controls": {"gate_power_ok": False}}
    assert judge.decide_m9(benchmark=True, failure=None, verdict=low)["reason_code"] == "gate_power_low"
    assert judge.decide_m9(benchmark=False, failure=None, verdict=None)["parity"] == "not_run"


def test_reporter_writes_report_package_and_issue(tmp_path):
    ctx = make_ctx(tmp_path)
    rd = ctx.run_dir
    wd = rd / "eval_A"
    (wd / "src").mkdir(parents=True)
    (wd / "src" / "x.py").write_text("print(1)")
    (wd / "logs").mkdir()
    (wd / "logs" / "big.eval").write_text("zzz")
    R.atomic_json(rd / "entry.json", {"entry": "e", "arxiv": "https://arxiv.org/abs/1"})
    R.atomic_json(rd / "judge.json", judge.decide_m9(benchmark=True, failure=("build_failed", "x"), verdict=None))
    reporter.write_report(ctx, wd)
    assert "NOT COVERED" in (rd / "REPORT.md").read_text()
    import zipfile
    names = zipfile.ZipFile(rd / "package.zip").namelist()
    assert names == ["eval_A/src/x.py"]
    assert (rd / "REGISTER_ISSUE.md").read_text().startswith("DRAFT (not posted)")


def test_run_entry_and_start_run_contract(tmp_path, monkeypatch):
    """run_entry returns an EntryResult built from judge.json; start_run creates the row and spawns a worker."""
    from pec import graph
    from langgraph.graph import END, START, StateGraph

    def fake_build(ctx, saver):
        def node(s):
            R.atomic_json(ctx.run_dir / "judge.json", {"covered": True, "parity": "pass", "reason_code": None})
            return {}
        g = StateGraph(graph.State)
        g.add_node("n", node)
        g.add_edge(START, "n")
        g.add_edge("n", END)
        return g.compile(checkpointer=saver)

    monkeypatch.setattr(graph, "build", fake_build)
    monkeypatch.setattr(R, "sweep_orphans", lambda live, **kw: [])
    res = R.run_entry({"paper_url": "p", "entry": "e", "benchmark": True, "models": {}}, str(tmp_path / "pec.sqlite"))
    assert res["status"] == "done" and res["covered"] is True and res["parity"] == "pass" and res["entry"] == "e"
    spawned = []
    monkeypatch.setattr(R, "spawn_worker", lambda db, rid: spawned.append(rid) or 1)
    rid = R.start_run({"paper_url": "p", "entry": "e", "benchmark": False, "models": {}}, str(tmp_path / "pec.sqlite"))
    assert spawned == [rid]
    assert store.connect(tmp_path / "pec.sqlite").execute("SELECT status FROM runs WHERE run_id=?", (rid,)).fetchone()[0] == "queued"


def test_cancel_closes_reservations(tmp_path, monkeypatch):
    ctx = make_ctx(tmp_path)
    ctx.db.execute("INSERT INTO reservations (reservation_id, run_id, open) VALUES ('r1', ?, 1)", (ctx.run_id,))
    monkeypatch.setattr(R, "docker", lambda *a, **k: SimpleNamespace(stdout="", returncode=0))
    R.cancel(ctx.run_id, str(tmp_path / "pec.sqlite"))
    assert ctx.db.execute("SELECT status FROM runs").fetchone()[0] == "cancelled"
    assert ctx.db.execute("SELECT open FROM reservations").fetchone()[0] == 0


def test_edit_file_rules(tmp_path):
    (tmp_path / "a.py").write_text("x = record['q']\ny = 1\ny = 1\n")
    t = B.make_tools(tmp_path)["edit_file"]
    assert t.invoke({"path": "a.py", "old": 'record["q"]', "new": 'record["question_stem"]'}) == "edited a.py"  # quote swap
    assert "record['question_stem']" in (tmp_path / "a.py").read_text()
    with pytest.raises(Exception, match="more surrounding"):
        t.invoke({"path": "a.py", "old": "y = 1", "new": "y = 2"})
    with pytest.raises(Exception, match="same"):
        t.invoke({"path": "a.py", "old": "x", "new": "x"})


def test_builder_round_ends_on_repeated_failing_call(tmp_path):
    wd = tmp_path / "w"
    wd.mkdir()
    (wd / "f.py").write_text("a")
    bad = {"content": "", "tool_calls": [{"name": "edit_file", "args": {"path": "f.py", "old": "zz", "new": "y"}, "id": "x"}]}
    llm = ScriptedChatModel(replies=[bad] * 10)
    db = store.connect(tmp_path / "d.sqlite")
    spec = {"entry": "demo", "task_name": "demo", "answer_format": "choice", "scoring_rule": "", "model_graded": False}
    out = B.run_builder(spec=spec, plan={"order": []}, dataset_info={}, llm=llm, workdir=wd, db=db, run_id="r", attempt=2,
                        checkpoint_db=tmp_path / "ck.sqlite", thread_id="t", tools=B.make_tools(wd), feedback="x")
    assert out["steps"] == B.MAX_REPEATS          # three failing tries, the fourth identical call ends the round
    assert llm.cursor == B.MAX_REPEATS + 1
