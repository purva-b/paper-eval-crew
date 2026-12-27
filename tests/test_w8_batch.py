"""W8: batch loop, §11.9 policy rows, laptop mode (battery, --between, --max-hours). No network."""

import contextlib
import datetime as dt
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import yaml

from pec import batch as B
from pec import laptop as L
from pec import runapi
from pec.store import connect

ROOT = Path(__file__).resolve().parent.parent
T0 = dt.datetime(2026, 12, 27, 23, 0, tzinfo=dt.UTC)


class FakeClock:
    def __init__(self, start=T0):
        self.t, self.slept = start, []

    def now(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += dt.timedelta(seconds=s)


def make_env(clock=None, **kw):
    clock = clock or FakeClock()
    e = L.Env(now=clock.now, sleep=clock.sleep, power=lambda: "ac", free_disk_gb=lambda: 100.0,
              services_down=lambda: [], prune=lambda: 0, wake_lock=contextlib.nullcontext, nice=lambda: None)
    for k, v in kw.items():
        setattr(e, k, v)
    e.clock = clock
    return e


@pytest.fixture
def setup(tmp_path):
    names = ["a", "b", "c", "d"]
    f = tmp_path / "entries.yaml"
    f.write_text(yaml.safe_dump([{"entry": n, "arxiv": f"https://arxiv.org/abs/{i}"} for i, n in enumerate(names)]))
    dbp = str(tmp_path / "pec.sqlite")
    db = connect(dbp)
    return f, dbp, db


def result(entry, **kw):
    base = dict(entry=entry, run_id=f"r-{entry}", category="A", status="done", covered=True, parity="pass",
                reason=None, calls=3, seconds=1.0)
    base.update(kw)
    return runapi.EntryResult(**base)


def statuses(db, bid):
    return dict(db.execute("SELECT entry, status FROM batch_entries WHERE batch_id=?", (bid,)).fetchall())


def decisions(db, bid, kind=None):
    q = "SELECT entry, kind, action, detail FROM batch_decisions WHERE batch_id=?" + (" AND kind=?" if kind else "")
    return db.execute(q, (bid, kind) if kind else (bid,)).fetchall()


def test_fake_run_entry_full_batch(setup):
    f, dbp, db = setup
    bid = B.create_batch(db, f)
    assert B.run_batch(dbp, bid, env=make_env(), run_entry=runapi.fake_run_entry) == "done"
    assert set(statuses(db, bid).values()) == {"done"}
    assert db.execute("SELECT COUNT(*) FROM batch_results WHERE batch_id=?", (bid,)).fetchone()[0] == 4


def test_config_is_unattended_benchmark(setup):
    f, dbp, db = setup
    seen = []
    bid = B.create_batch(db, f, only=["b"], models={"targets": "groq:x"}, limit=5)
    B.run_batch(dbp, bid, env=make_env(), run_entry=lambda c, p: seen.append(c) or result(c["entry"]))
    assert seen == [{"paper_url": "https://arxiv.org/abs/1", "entry": "b", "benchmark": True,
                     "models": {"targets": "groq:x"}, "unattended": True, "budget_usd": 0.0, "limit": 5}]


def test_resume_after_exception_kill(setup):
    f, dbp, db = setup
    bid = B.create_batch(db, f)
    calls = []

    def dies_on_c(cfg, p):
        calls.append(cfg["entry"])
        if cfg["entry"] == "c":
            raise KeyboardInterrupt  # not caught by the loop, like a kill
        return result(cfg["entry"])

    with pytest.raises(KeyboardInterrupt):
        B.run_batch(dbp, bid, env=make_env(), run_entry=dies_on_c)
    assert statuses(db, bid) == {"a": "done", "b": "done", "c": "running", "d": "pending"}
    calls.clear()
    assert B.run_batch(dbp, bid, env=make_env(), run_entry=lambda c, p: calls.append(c["entry"]) or result(c["entry"])) == "done"
    assert calls == ["c", "d"]          # a and b are not run again
    assert any(d[1] == "restart" for d in decisions(db, bid))


def test_resume_after_real_kill_9(setup, tmp_path):
    f, dbp, db = setup
    script = tmp_path / "killme.py"
    script.write_text(textwrap.dedent(f"""
        import contextlib, os, signal, sys
        from pec import batch as B, laptop as L, runapi
        from pec.store import connect
        env = L.Env(power=lambda: "ac", free_disk_gb=lambda: 99.0, services_down=lambda: [],
                    wake_lock=contextlib.nullcontext, nice=lambda: None)
        db = connect({dbp!r})
        bid = B.create_batch(db, {str(f)!r}, batch_id="b-kill")
        def run(cfg, p):
            if cfg["entry"] == "c":
                os.kill(os.getpid(), signal.SIGKILL)
            return runapi.fake_run_entry(cfg, p)
        B.run_batch({dbp!r}, bid, env=env, run_entry=run)
    """))
    p = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, cwd=ROOT)
    assert p.returncode == -9, p.stderr
    assert statuses(db, "b-kill") == {"a": "done", "b": "done", "c": "running", "d": "pending"}
    calls = []
    B.run_batch(dbp, "b-kill", env=make_env(), run_entry=lambda c, p: calls.append(c["entry"]) or result(c["entry"]))
    assert calls == ["c", "d"] and set(statuses(db, "b-kill").values()) == {"done"}


# ---- §11.9 policy rows -----------------------------------------------------------------------

def test_policy_table_rows():
    assert B.unattended_policy("cap_100")["action"] == "stop_entry"
    assert B.unattended_policy("probe_confirm", estimate_usd=0.5, cap_usd=1.0)["action"] == "accept"
    assert B.unattended_policy("probe_confirm", estimate_usd=2.0, cap_usd=1.0)["action"] == "stop_entry"
    assert B.unattended_policy("guard_ask")["action"] == "deny"
    assert B.unattended_policy("category_tie")["action"] == "model_tiebreak"
    assert B.unattended_policy("scraped_scores")["action"] == "score_check"
    assert B.unattended_policy("pdf_text_empty")["action"] == "no_usable_paper_text"
    assert B.unattended_policy("daily_cap")["action"] == "provider_exhausted_until_reset"
    assert B.unattended_policy("service_down")["action"] == "retry_then_halt"
    assert B.unattended_policy("restart")["action"] == "resume_from_batch_entries"
    assert set(B.POLICY) == {"cap_100", "probe_confirm", "guard_ask", "category_tie", "scraped_scores",
                             "pdf_text_empty", "daily_cap", "service_down", "restart"}


def test_cap_stops_entry_and_goes_next(setup):
    f, dbp, db = setup
    bid = B.create_batch(db, f)
    run = lambda c, p: result(c["entry"], status="stopped_at_cap", covered=False, reason="cap_reached") if c["entry"] == "b" else result(c["entry"])  # noqa: E731
    assert B.run_batch(dbp, bid, env=make_env(), run_entry=run) == "done"
    s = statuses(db, bid)
    assert s["b"] == "stopped_at_cap" and s["c"] == "done" and s["d"] == "done"
    assert decisions(db, bid, "cap_100")[0][0] == "b"


def test_no_usable_paper_text_marks_and_continues(setup):
    f, dbp, db = setup
    bid = B.create_batch(db, f)
    run = lambda c, p: result(c["entry"], status="failed", covered=False, reason="no_usable_text") if c["entry"] == "a" else result(c["entry"])  # noqa: E731
    B.run_batch(dbp, bid, env=make_env(), run_entry=run)
    assert statuses(db, bid)["a"] == "no_usable_paper_text" and statuses(db, bid)["b"] == "done"


def test_exception_in_entry_fails_entry_not_batch(setup):
    f, dbp, db = setup
    bid = B.create_batch(db, f)

    def run(c, p):
        if c["entry"] == "a":
            raise RuntimeError("boom")
        return result(c["entry"])

    assert B.run_batch(dbp, bid, env=make_env(), run_entry=run) == "done"
    assert statuses(db, bid)["a"] == "failed"
    assert "boom" in db.execute("SELECT reason FROM batch_entries WHERE entry='a'").fetchone()[0]


def test_daily_cap_provider_exhausted_others_run_then_sleep_until_reset(setup):
    f, dbp, db = setup
    models = {"targets": "groq:m"}
    # entry a uses groq; others use the default (ollama)
    ef = Path(f)
    ef.write_text(yaml.safe_dump([{"entry": "a", "models": {"targets": "groq:m"}}, {"entry": "b"}, {"entry": "c"}]))
    bid = B.create_batch(db, ef)
    clock = FakeClock()
    reset = T0 + dt.timedelta(hours=3)
    order, state = [], {"a_tries": 0}

    def run(c, p):
        order.append((c["entry"], clock.now()))
        if c["entry"] == "a" and state["a_tries"] == 0:
            state["a_tries"] += 1
            return result("a", status="failed", covered=False, reason=f"daily_cap:groq:{reset.isoformat()}")
        return result(c["entry"])

    assert B.run_batch(dbp, bid, env=make_env(clock), run_entry=run) == "done"
    names = [o[0] for o in order]
    assert names == ["a", "b", "c", "a"]            # others ran while groq was exhausted
    assert order[-1][1] >= reset                    # slept until the reset, then continued
    assert sum(clock.slept) == pytest.approx(3 * 3600)
    assert models  # silence unused
    assert {d[1] for d in decisions(db, bid)} >= {"daily_cap"}


def test_daily_cap_via_exception(setup):
    f, dbp, db = setup
    bid = B.create_batch(db, f, only=["a"])
    clock = FakeClock()
    n = {"i": 0}

    def run(c, p):
        n["i"] += 1
        if n["i"] == 1:
            raise B.ProviderExhausted("ollama", T0 + dt.timedelta(minutes=30))
        return result("a")

    assert B.run_batch(dbp, bid, env=make_env(clock), run_entry=run) == "done"
    assert clock.now() >= T0 + dt.timedelta(minutes=30)


def test_services_down_retry_three_times_then_halt(setup):
    f, dbp, db = setup
    bid = B.create_batch(db, f)
    clock = FakeClock()
    checks = []

    def down():
        checks.append(clock.now())
        return ["ollama"]

    ran = []
    st = B.run_batch(dbp, bid, env=make_env(clock, services_down=down),
                     run_entry=lambda c, p: ran.append(c) or result(c["entry"]))
    assert st == "halted" and not ran
    assert clock.slept == [120.0, 240.0, 240.0]                       # 3 retries over 10 minutes
    assert len(checks) == 4
    assert B.batch_status(db, bid) == "halted"
    assert "ollama" in decisions(db, bid, "service_down")[-1][3]
    assert set(statuses(db, bid).values()) == {"pending"}              # nothing lost; resumable


def test_services_recover_within_retries(setup):
    f, dbp, db = setup
    bid = B.create_batch(db, f, only=["a"])
    answers = iter([["docker"], ["docker"], []])
    assert B.run_batch(dbp, bid, env=make_env(services_down=lambda: next(answers, [])), run_entry=runapi.fake_run_entry) == "done"


def test_halted_batch_resumes_when_services_return(setup):
    f, dbp, db = setup
    bid = B.create_batch(db, f)
    assert B.run_batch(dbp, bid, env=make_env(services_down=lambda: ["docker"]), run_entry=runapi.fake_run_entry) == "halted"
    assert B.run_batch(dbp, bid, env=make_env(), run_entry=runapi.fake_run_entry) == "done"


def test_service_down_reason_requeues_entry(setup):
    f, dbp, db = setup
    bid = B.create_batch(db, f, only=["a"])
    n = {"i": 0}

    def run(c, p):
        n["i"] += 1
        return result("a", status="failed", covered=False, reason="ollama_down") if n["i"] == 1 else result("a")

    B.run_batch(dbp, bid, env=make_env(), run_entry=run)
    assert n["i"] == 2 and statuses(db, bid)["a"] == "done"


# ---- laptop mode ------------------------------------------------------------------------------

PMSET_AC = "Now drawing from 'AC Power'\n -InternalBattery-0 (id=1)\t46%; charging; 1:19 remaining present: true\n"
PMSET_BATT = "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1)\t80%; discharging; 3:00 remaining present: true\n"


def test_parse_pmset():
    assert L.parse_pmset_batt(PMSET_AC) == "ac"
    assert L.parse_pmset_batt(PMSET_BATT) == "battery"
    assert L.parse_pmset_batt("") == "unknown"
    assert L.power_source(lambda cmd: PMSET_BATT) == "battery"


def test_battery_pauses_after_entry_and_resumes_on_power(setup):
    f, dbp, db = setup
    bid = B.create_batch(db, f)
    clock = FakeClock()
    # simulated pmset: AC, then unplugged for a while, then AC again
    outputs = iter([PMSET_AC, PMSET_AC, PMSET_BATT, PMSET_BATT, PMSET_BATT, PMSET_AC] + [PMSET_AC] * 50)
    power = lambda: L.power_source(lambda cmd: next(outputs))  # noqa: E731
    seen_status, ran_at = [], []

    def run(c, p):
        ran_at.append((c["entry"], clock.now()))
        return result(c["entry"])

    st = B.run_batch(dbp, bid, env=make_env(clock, power=power, power_poll_s=30.0), run_entry=run,
                     on_status=seen_status.append)
    assert st == "done"
    assert "paused_battery" in seen_status and "running" in seen_status
    assert [r[0] for r in ran_at] == ["a", "b", "c", "d"]
    assert ran_at[2][1] - ran_at[1][1] >= dt.timedelta(seconds=60)    # c waited while on battery (2 polls)
    kinds = [(d[1], d[2]) for d in decisions(db, bid)]
    assert ("battery", "pause") in kinds and ("battery", "resume") in kinds


def test_max_hours_stops_and_resume_continues(setup):
    f, dbp, db = setup
    bid = B.create_batch(db, f)
    clock = FakeClock()

    def run(c, p):
        clock.t += dt.timedelta(minutes=40)      # each entry takes 40 minutes
        return result(c["entry"])

    st = B.run_batch(dbp, bid, env=make_env(clock), run_entry=run, max_hours=1.0)
    assert st == "time_limit"
    assert list(statuses(db, bid).values()).count("done") == 2    # 0:00 and 0:40 start; 1:20 is past the limit
    assert decisions(db, bid, "max_hours")
    assert B.run_batch(dbp, bid, env=make_env(clock), run_entry=run) == "done"
    assert set(statuses(db, bid).values()) == {"done"}


def test_parse_and_window_math():
    w = L.parse_between("22:00-07:00")
    assert L.in_window(dt.datetime(2026, 12, 27, 23, 0), w) and L.in_window(dt.datetime(2026, 12, 28, 6, 59), w)
    assert not L.in_window(dt.datetime(2026, 12, 27, 12, 0), w)
    assert L.in_window(dt.datetime(2026, 12, 27, 12, 0), None)
    day = L.parse_between("09:00-17:00")
    assert L.in_window(dt.datetime(2026, 12, 27, 9, 0), day) and not L.in_window(dt.datetime(2026, 12, 27, 17, 0), day)
    assert L.next_window_start(dt.datetime(2026, 12, 27, 12, 0), w) == dt.datetime(2026, 12, 27, 22, 0)
    assert L.next_window_start(dt.datetime(2026, 12, 27, 23, 0), w) == dt.datetime(2026, 12, 28, 22, 0)
    with pytest.raises(ValueError):
        L.parse_between("noon-midnight")


def test_between_sleeps_until_window_opens(setup):
    f, dbp, db = setup
    bid = B.create_batch(db, f, only=["a", "b"])
    clock = FakeClock(dt.datetime(2026, 12, 27, 12, 0))   # naive local, noon
    ran = []
    st = B.run_batch(dbp, bid, env=make_env(clock), between="22:00-07:00",
                     run_entry=lambda c, p: ran.append(clock.now()) or result(c["entry"]))
    assert st == "done"
    assert ran[0] == dt.datetime(2026, 12, 27, 22, 0)
    assert sum(clock.slept) == 10 * 3600


def test_between_window_closing_stops_with_max_hours(setup):
    f, dbp, db = setup
    bid = B.create_batch(db, f, only=["a"])
    clock = FakeClock(dt.datetime(2026, 12, 27, 12, 0))
    ran = []
    st = B.run_batch(dbp, bid, env=make_env(clock), between="22:00-07:00", max_hours=2,
                     run_entry=lambda c, p: ran.append(1) or result("a"))
    assert st == "time_limit" and not ran and not clock.slept


def test_low_disk_prunes_then_continues_or_pauses(setup):
    f, dbp, db = setup
    bid = B.create_batch(db, f, only=["a"])
    free = iter([5.0, 50.0] + [50.0] * 10)
    pruned = []
    env = make_env(free_disk_gb=lambda: next(free), prune=lambda: pruned.append(1) or 3)
    assert B.run_batch(dbp, bid, env=env, run_entry=runapi.fake_run_entry) == "done" and pruned
    # still low after pruning: paused, not failed, until space appears
    bid2 = B.create_batch(db, f, only=["b"])
    free2 = iter([5.0, 5.0, 5.0, 5.0, 40.0] + [40.0] * 10)
    seen = []
    B.run_batch(dbp, bid2, env=make_env(free_disk_gb=lambda: next(free2)), run_entry=runapi.fake_run_entry, on_status=seen.append)
    assert "paused_disk" in seen and statuses(db, bid2) == {"b": "done"}


def test_wake_lock_command_and_context():
    assert L.wake_lock_command(123, "darwin") == ["caffeinate", "-dimsu", "-w", "123"]
    assert L.wake_lock_command(1, "linux")[0] == "systemd-inhibit"
    started = []

    class P:
        def terminate(self): started.append("terminated")
        def wait(self, timeout=None): pass

    with L.WakeLock(popen=lambda cmd, **kw: started.append(cmd) or P(), platform="darwin"):
        assert started[0][:2] == ["caffeinate", "-dimsu"]
    assert started[-1] == "terminated"


@pytest.mark.skipif(sys.platform != "darwin", reason="caffeinate is macOS")
def test_real_caffeinate_runs_and_stops():
    with L.WakeLock() as w:
        assert w.proc is not None and w.proc.poll() is None
    assert w.proc.poll() is not None


def test_lower_priority_sets_ollama_env(monkeypatch):
    monkeypatch.delenv("OLLAMA_MAX_LOADED_MODELS", raising=False)
    monkeypatch.setattr("os.nice", lambda n: n)
    assert L.lower_priority(7) == 7
    import os
    assert os.environ["OLLAMA_MAX_LOADED_MODELS"] == "1"


def test_missing_run_engine_halts_instead_of_failing_every_entry(setup):
    f, dbp, db = setup
    bid = B.create_batch(db, f)

    def run(c, p):
        raise NotImplementedError

    assert B.run_batch(dbp, bid, env=make_env(), run_entry=run) == "halted"
    assert set(statuses(db, bid).values()) == {"pending"}
    assert decisions(db, bid, "engine_missing")
