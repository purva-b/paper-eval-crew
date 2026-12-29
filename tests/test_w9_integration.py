"""W9: the merged pieces working together. No Docker, Ollama or network.

1. the real guard in the Builder loop, ask -> LangGraph interrupt -> answer read from the asks row -> resume
2. proxy: text tool calls become structured calls; 429 bodies are logged; hard stops come from the logs
3. API hooks reach pec.run (answer resumes, cancel, resume)
4. reason codes pec.run emits are the ones `pec batch` parses
"""

import datetime as dt
import importlib.util
import json
import os
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from pec import batch as B
from pec import run as R
from pec import runapi, store
from pec.api import create_app
from pec.guard.engine import Guard
from pec.models import ScriptedChatModel
from pec.nodes import builder, judge

ROOT = Path(__file__).resolve().parent.parent
SPEC = {"entry": "demo-eval", "task_name": "demo", "answer_format": "choice", "scoring_rule": "acc", "model_graded": False}
PLAN = {"order": []}


def call(name, **args):
    return {"content": "", "tool_calls": [{"name": name, "args": args, "id": f"id-{name}-{len(args)}"}]}


def ask_guard(tmp_path, db, run_id="r1", rule="R3"):
    cfg = yaml.safe_load((ROOT / "src/pec/guard/rules.yaml").read_text())
    cfg["rules"][rule] = {"on_break": "ask"}
    f = tmp_path / "rules_ask.yaml"
    f.write_text(yaml.safe_dump(cfg))
    return Guard.from_file(f, run_id=run_id, store=db, workdir=tmp_path / "work")


def build(tmp_path, replies, db, guard=None, resume=False, **kw):
    llm = ScriptedChatModel(replies=replies)
    out = builder.run_builder(spec=SPEC, plan=PLAN, dataset_info={"description": "demo"}, llm=llm, workdir=tmp_path / "work",
                              db=db, run_id="r1", attempt=1, checkpoint_db=tmp_path / "ckpt.db", thread_id="t1",
                              guard=guard, resume=resume, **kw)
    return out, llm


# ---------------------------------------------------------------- 1. guard in the loop


def test_real_guard_blocks_public_action_in_the_builders_tool_arg_name(tmp_path):
    """The Builder's tool is run_in_sandbox(cmd); the rules used to read `command`, so R5 never fired."""
    db = store.connect(tmp_path / "pec.db")
    out, llm = build(tmp_path, [call("run_in_sandbox", cmd="git push origin main"), {"content": "done"}], db)
    tool_msg = [m for m in llm.seen[-1] if m.type == "tool"][0].content
    assert tool_msg.startswith("BLOCKED by guard") and "R5" in tool_msg
    assert db.execute("SELECT rule_id, decision FROM guard_log").fetchall() == [("R5", "block")]


def test_ask_becomes_interrupt_then_approve_resumes(tmp_path):
    db = store.connect(tmp_path / "pec.db")
    g = ask_guard(tmp_path, db)
    out, llm = build(tmp_path, [call("write_file", path="../outside.txt", content="x")], db, guard=g)
    assert out["interrupted"]
    ask_id = out["interrupted"]
    assert db.execute("SELECT status, rule_id FROM asks WHERE ask_id=?", (ask_id,)).fetchone() == ("pending", "R3")
    assert g.pending_asks() == [ask_id]
    assert g.answer(ask_id, "approve") is True
    assert g.answer(ask_id, "approve") is False  # a second answer is a 409
    # resume: the pending call is NOT sent to the model again; the next scripted reply is the one after the tool
    out2, llm2 = build(tmp_path, [{"content": "finished"}], db, guard=g, resume=True)
    assert out2["final"] == "finished" and llm2.cursor == 1
    tool_msg = [m for m in llm2.seen[-1] if m.type == "tool"][0].content
    assert "PermissionError" in tool_msg  # approved, so the tool ran (and its own workdir check still refused)
    assert db.execute("SELECT user_answer FROM guard_log WHERE decision='ask'").fetchone() == ("approve",)
    assert db.execute("SELECT COUNT(*) FROM guard_log").fetchone()[0] == 1  # re-run added no second row


def test_deny_and_edit_answers(tmp_path):
    db = store.connect(tmp_path / "pec.db")
    g = ask_guard(tmp_path, db)
    out, _ = build(tmp_path, [call("write_file", path="../o.txt", content="x")], db, guard=g)
    g.answer(out["interrupted"], "deny")
    out2, llm2 = build(tmp_path, [{"content": "ok"}], db, guard=g, resume=True)
    assert [m for m in llm2.seen[-1] if m.type == "tool"][0].content.startswith("BLOCKED by guard")

    db2 = store.connect(tmp_path / "pec2.db")
    t2 = tmp_path / "e"
    t2.mkdir()
    g2 = ask_guard(t2, db2)
    out, _ = build(t2, [call("write_file", path="../o.txt", content="x")], db2, guard=g2)
    g2.answer(out["interrupted"], "edit", {"path": "ok.txt", "content": "edited"})  # edited args pass the rules again
    build(t2, [{"content": "ok"}], db2, guard=g2, resume=True)
    assert (t2 / "work" / "ok.txt").read_text() == "edited"
    assert not (t2 / "outside.txt").exists()


def test_unattended_ask_is_a_deny(tmp_path):
    db = store.connect(tmp_path / "pec.db")
    g = ask_guard(tmp_path, db)
    out, llm = build(tmp_path, [call("write_file", path="../o.txt", content="x"), {"content": "done"}], db, guard=g,
                     unattended=True)
    assert "interrupted" not in out and out["final"] == "done"
    assert [m for m in llm.seen[-1] if m.type == "tool"][0].content.startswith("BLOCKED by guard")
    assert db.execute("SELECT status, decision FROM asks").fetchone() == ("answered", "deny")


def test_r6_gets_the_source_repo(tmp_path):
    db = store.connect(tmp_path / "pec.db")
    out, llm = build(tmp_path, [call("fetch", url="https://huggingface.co/datasets/ahb"), {"content": "done"}], db,
                     forbidden_repos=("https://github.com/icaro-lab/ahb",), eval_names=("ahb",))
    assert "R6" in [m for m in llm.seen[-1] if m.type == "tool"][0].content
    t2 = tmp_path / "b"
    t2.mkdir()
    out, llm = build(t2, [call("fetch", url="https://github.com/icaro-lab/ahb/blob/main/x.py"), {"content": "done"}],
                     store.connect(t2 / "pec.db"), forbidden_repos=("https://github.com/icaro-lab/ahb",), eval_names=("ahb",))
    assert "R6" in [m for m in llm.seen[-1] if m.type == "tool"][0].content


# ---------------------------------------------------------------- 2. proxy and hard stops


def load_proxy(monkeypatch):
    for k, v in {"PEC_SECRET": "s", "UPSTREAM": "http://x/v1"}.items():
        monkeypatch.setenv(k, v)
    spec = importlib.util.spec_from_file_location("pec_proxy_w9", ROOT / "src/pec/proxy/proxy.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TOOLS = [{"type": "function", "function": {"name": "hangman_guess", "parameters": {}}}]


def reply(content):
    return {"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}]}


@pytest.mark.parametrize("text", [
    '{"name": "hangman_guess", "arguments": {"letter": "a"}}',
    '```json\n{"name": "hangman_guess", "arguments": {"letter": "a"}}\n```',
    '<tool_call>\n{"name": "hangman_guess", "arguments": "{\\"letter\\": \\"a\\"}"}\n</tool_call>',
    'I will guess.\n{"name": "hangman_guess", "parameters": {"letter": "a"}}',
])
def test_proxy_recovers_text_tool_calls(monkeypatch, text):
    p = load_proxy(monkeypatch)
    r = reply(text)
    assert p.recover_tool_calls({"tools": TOOLS}, r)
    m = r["choices"][0]["message"]
    assert json.loads(m["tool_calls"][0]["function"]["arguments"]) == {"letter": "a"}
    assert m["tool_calls"][0]["function"]["name"] == "hangman_guess" and r["choices"][0]["finish_reason"] == "tool_calls"


def test_proxy_leaves_other_replies_alone(monkeypatch):
    p = load_proxy(monkeypatch)
    for req, r in (({}, reply('{"name": "hangman_guess", "arguments": {}}')),                      # no tools offered
                   ({"tools": TOOLS}, reply('{"name": "other_tool", "arguments": {}}')),           # tool not offered
                   ({"tools": TOOLS}, reply("just words")),
                   ({"tools": TOOLS}, {"choices": [{"message": {"content": None, "tool_calls": [{"id": "1"}]}}]})):
        before = json.dumps(r)
        assert not p.recover_tool_calls(req, r) and json.dumps(r) == before


def test_parse_reset_and_down_markers():
    now = dt.datetime(2026, 12, 27, 20, 0, tzinfo=dt.UTC)
    assert R.parse_reset("Rate limit reached ... Please try again in 1h2m3.5s.", now) == "2026-12-27T21:02:03+00:00"
    assert R.parse_reset("try again in 45m10s", now) == "2026-12-27T20:45:10+00:00"
    assert R.parse_reset("quota exceeded", now) == "2026-12-28T00:00:00+00:00"
    assert R.classify_down("Cannot connect to the Docker daemon at unix:///x") == "docker_down"
    assert R.classify_down("openai.APIConnectionError: Connection error.") == "ollama_down"
    assert R.classify_down("ImportError: cannot import name x") is None


def make_ctx(tmp_path, config=None):
    dbp = tmp_path / "pec.sqlite"
    config = config or {"paper_url": "", "entry": "e", "benchmark": False, "models": {}}
    db = store.connect(dbp)
    rid = R._new_run(config, db)
    return R.RunCtx(rid, dbp, config), rid


def test_hard_stop_reads_r4_daily_cap_and_down(tmp_path):
    ctx, rid = make_ctx(tmp_path)
    assert ctx.hard_stop() is None
    ctx.append_proxy_log([{"event": "forward", "status": 429, "body": '{"error":{"message":"requests per minute"}}'}])
    assert ctx.hard_stop() is None  # a per-minute 429 is not a daily cap
    ctx.append_proxy_log([{"event": "forward", "status": 429, "body": "Rate limit reached on tokens per day (TPD). Please try again in 3h0m0s"}])
    code, detail = ctx.hard_stop()
    assert code == "daily_cap" and detail.startswith("ollama:") and "T" in detail
    (tmp_path / "x").mkdir()
    ctx2, rid2 = make_ctx(tmp_path / "x")
    ctx2.db.execute("INSERT INTO guard_log (run_id,node,attempt,tool_call_index,rule_id,decision,reason) "
                    "VALUES (?,'proxy',0,0,'R4','block','cap_reached')", (rid2,))
    assert ctx2.hard_stop()[0] == "cap_reached"


def test_chat_model_sends_the_role_header(tmp_path):
    from pec import models
    m = models.make_chat_model("ollama:x", proxy_url="http://127.0.0.1:1", secret="s", role="builder")
    assert m.default_headers["X-PEC-Role"] == "builder"


# ---------------------------------------------------------------- 3. API -> engine


@pytest.fixture
def api(tmp_path, monkeypatch):
    dbp = str(tmp_path / "pec.sqlite")
    spawned = []
    monkeypatch.setattr(R, "spawn_worker", lambda db, rid: spawned.append(rid) or 1)
    killed = []
    monkeypatch.setattr(R.os, "killpg", lambda pid, sig: killed.append(pid))
    monkeypatch.setattr(R, "docker", lambda *a, **k: type("P", (), {"stdout": ""})())
    app = create_app(dbp, bootstrap_code="c", token="tok", **R.api_hooks(dbp))
    c = TestClient(app, base_url="http://127.0.0.1")
    return c, dbp, spawned, {"X-PEC-Token": "tok"}


def test_api_start_run_reaches_the_engine(api):
    c, dbp, spawned, h = api
    r = c.post("/v1/runs", json={"paper_url": "https://arxiv.org/abs/1", "entry": "openbookqa", "benchmark": True, "models": {}}, headers=h)
    assert r.status_code in (200, 201)
    rid = r.json()["run_id"]
    assert spawned == [rid]
    assert store.connect(dbp).execute("SELECT status, entry FROM runs WHERE run_id=?", (rid,)).fetchone() == ("queued", "openbookqa")


def test_api_answer_resumes_a_waiting_run_and_cancel_stops_it(api):
    c, dbp, spawned, h = api
    db = store.connect(dbp)
    rid = R._new_run({"paper_url": "", "entry": "e", "benchmark": False, "models": {}}, db)
    db.execute("UPDATE runs SET status='waiting_for_approval' WHERE run_id=?", (rid,))
    for a in ("a1", "a2"):
        db.execute("INSERT INTO asks (ask_id,run_id,node,attempt,rule_id,summary,args_json,status) VALUES (?,?,?,?,?,?,?,?)",
                   (a, rid, "builder", 1, "R3", "s", "{}", "pending"))
    assert c.post(f"/v1/runs/{rid}/asks/a1", json={"decision": "approve"}, headers=h).status_code == 200
    assert spawned == []  # one ask is still pending
    assert c.post(f"/v1/runs/{rid}/asks/a2", json={"decision": "deny"}, headers=h).status_code == 200
    assert spawned == [rid]
    assert db.execute("SELECT status FROM runs WHERE run_id=?", (rid,)).fetchone()[0] == "queued"
    assert c.post(f"/v1/runs/{rid}/asks/a2", json={"decision": "deny"}, headers=h).status_code == 409
    # cancel
    Path(dbp).parent.joinpath(rid).mkdir(exist_ok=True)
    Path(dbp).parent.joinpath(rid, "worker.pid").write_text("4242")
    assert c.post(f"/v1/runs/{rid}/cancel", headers=h).json()["status"] == "cancelled"
    assert db.execute("SELECT status FROM runs WHERE run_id=?", (rid,)).fetchone()[0] == "cancelled"


def test_api_resume_of_interrupted_run(api):
    c, dbp, spawned, h = api
    db = store.connect(dbp)
    rid = R._new_run({"paper_url": "", "entry": "e", "benchmark": False, "models": {}}, db)
    db.execute("UPDATE runs SET status='interrupted' WHERE run_id=?", (rid,))
    assert c.post(f"/v1/runs/{rid}/resume", headers=h).json()["noop"] is False
    assert spawned == [rid]


def test_worker_parks_on_a_pending_ask(tmp_path, monkeypatch):
    """execute() on a run with an unanswered ask must not start work (resume before the answer)."""
    dbp = str(tmp_path / "pec.sqlite")
    db = store.connect(dbp)
    rid = R._new_run({"paper_url": "", "entry": "e", "benchmark": False, "models": {}}, db)
    db.execute("INSERT INTO asks (ask_id,run_id,node,attempt,rule_id,summary,args_json,status) VALUES ('a',?,?,?,?,?,?,'pending')",
               (rid, "builder", 1, "R3", "s", "{}"))
    R.execute(rid, dbp)
    assert db.execute("SELECT status FROM runs WHERE run_id=?", (rid,)).fetchone()[0] == "waiting_for_approval"


# ---------------------------------------------------------------- 4. reason codes -> batch


def fake_execute(code_detail, status="done"):
    def execute(run_id, db_path):
        rd = Path(db_path).resolve().parent / run_id
        rd.mkdir(exist_ok=True)
        code, detail = code_detail
        (rd / "judge.json").write_text(json.dumps(judge.decide_m9(benchmark=True, failure=(code, detail), verdict=None)))
        db = store.connect(db_path)
        db.execute("UPDATE runs SET status=? WHERE run_id=?", ("stopped_at_cap" if code == "cap_reached" else status, run_id))
    return execute


@pytest.mark.parametrize("failure,status,reason", [
    (("no_usable_text", "no text extracted from the PDF"), "done", "no_usable_text"),
    (("daily_cap", "groq:2026-12-28T00:00:00+00:00"), "done", "daily_cap:groq:2026-12-28T00:00:00+00:00"),
    (("cap_reached", "token cap"), "stopped_at_cap", "cap_reached"),
    (("ollama_down", "no answer"), "done", "ollama_down"),
])
def test_result_for_reason_codes(tmp_path, monkeypatch, failure, status, reason):
    monkeypatch.setattr(R, "execute", fake_execute(failure))
    res = R.run_entry({"paper_url": "", "entry": "e", "benchmark": True, "models": {}}, str(tmp_path / "pec.sqlite"))
    assert res["reason"] == reason and not res["covered"]
    if failure[0] == "cap_reached":
        assert res["status"] == "stopped_at_cap"


def test_batch_parses_what_the_engine_emits(tmp_path, monkeypatch):
    """`pec batch` -> runapi.run_entry -> pec.run.run_entry (real) with the pipeline stubbed at execute()."""
    from tests.test_w8_batch import make_env  # noqa: PLC0415
    f = tmp_path / "entries.yaml"
    f.write_text(yaml.safe_dump([{"entry": n, "arxiv": "https://arxiv.org/abs/1"} for n in ("a", "b", "c")]))
    dbp = str(tmp_path / "pec.sqlite")
    db = store.connect(dbp)
    plan = {"a": ("no_usable_text", "scanned"), "b": ("daily_cap", "groq:2026-12-28T06:00:00+00:00"), "c": ("cap_reached", "cap")}

    def execute(run_id, db_path):
        entry = store.connect(db_path).execute("SELECT entry FROM runs WHERE run_id=?", (run_id,)).fetchone()[0]
        fake_execute(plan[entry])(run_id, db_path)

    monkeypatch.setattr(R, "execute", execute)
    bid = B.create_batch(db, f)
    env = make_env()
    B.run_batch(dbp, bid, env=env, run_entry=runapi.run_entry)
    rows = dict((e, (s, r)) for e, s, r in db.execute("SELECT entry, status, reason FROM batch_entries WHERE batch_id=?", (bid,)))
    assert rows["a"][0] == "no_usable_paper_text"
    assert rows["c"][0] == "stopped_at_cap"
    assert db.execute("SELECT provider FROM batch_providers").fetchone() == ("groq",)  # b waits for the reset


# ---- 2b. the internal budget listener is reachable from a container (Docker Desktop) --------

def _docker_ok() -> bool:
    import subprocess
    try:
        return subprocess.run(["docker", "image", "inspect", "pec-sandbox-a"], capture_output=True, timeout=20,
                              env={**os.environ, "DOCKER_CONFIG": os.environ.get("DOCKER_CONFIG", "")}).returncode == 0
    except Exception:
        return False


@pytest.mark.skipif(not _docker_ok(), reason="needs Docker and the pec-sandbox-a image")
def test_internal_listener_reachable_from_a_container(tmp_path):
    import secrets
    import subprocess

    from pec.internal_api import InternalServer
    db = str(tmp_path / "pec.sqlite")
    store.connect(db).close()
    srv = InternalServer(db, secrets.token_hex(8)).start()  # bound to host loopback, like RunCtx.ensure_stack
    try:
        code = ("import urllib.request as u,json;"
                f"r=u.Request('http://host.docker.internal:{srv.port}/v1/internal/reserve',data=b'{{}}',method='POST',"
                f"headers={{'X-PEC-Internal-Token':'wrong'}});\n"
                "try: u.urlopen(r,timeout=10)\n"
                "except Exception as e: print('HTTP',getattr(e,'code',e))")
        out = subprocess.run(["docker", "run", "--rm", "--name", f"pec-w9-reach-{os.getpid()}", "--entrypoint", "python",
                              "pec-sandbox-a", "-c", code], capture_output=True, text=True, timeout=120)
        assert out.stdout.strip().startswith("HTTP 40"), (out.stdout, out.stderr)  # reached the listener; the token was refused
    finally:
        srv.stop()
