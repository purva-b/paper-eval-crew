"""W8: morning report, CI workflow generator, export/import, doctor (real values on this machine), CLI."""

import json
import re
import shutil
import subprocess
import sys

import pytest
import yaml

from pec import batch as B
from pec import cli, cli_batch, doctor as D, report as R, runapi
from pec.store import connect
from test_w8_batch import make_env, result


@pytest.fixture
def db(tmp_path):
    return connect(tmp_path / "pec.sqlite"), str(tmp_path / "pec.sqlite"), tmp_path


def entries_file(tmp_path, names):
    f = tmp_path / "entries.yaml"
    f.write_text(yaml.safe_dump([{"entry": n, "arxiv": "https://arxiv.org/abs/1"} for n in names]))
    return f


def test_morning_report_contents(db):
    conn, path, tmp = db
    f = entries_file(tmp, ["ok", "capped", "notext", "boom"])
    bid = B.create_batch(conn, f, batch_id="b-rep")
    for n in ("ok", "capped", "notext"):     # a guard ask that the unattended run denied, on 'ok'
        conn.execute("INSERT INTO runs (run_id, entry, status) VALUES (?,?,'done')", (f"r-{n}", n))
    conn.execute("INSERT INTO guard_log (run_id,node,attempt,tool_call_index,tool,rule_id,decision,reason)"
                 " VALUES ('r-ok','builder',1,1,'bash','R2','ask','network write')")

    def run(c, p):
        e = c["entry"]
        if e == "capped":
            return result(e, status="stopped_at_cap", covered=False, parity="not_run", reason="cap_reached", category="B")
        if e == "notext":
            return result(e, status="failed", covered=False, parity="not_run", reason="no_usable_text", category=None)
        if e == "boom":
            raise RuntimeError("kaput")
        return result(e)

    B.run_batch(path, bid, env=make_env(), run_entry=run)
    md = R.morning_report(conn, bid)
    assert "# Morning report: batch b-rep" in md
    assert "Covered (M9): 1 of 4" in md
    row = lambda e: next(line for line in md.splitlines() if line.startswith(f"| {e} |"))  # noqa: E731
    assert "| A | done | yes | pass |" in row("ok")
    assert "| B | stopped_at_cap | no | not_run | cap_reached |" in row("capped")
    assert "no_usable_paper_text" in row("notext") and "no_usable_text" in row("notext")
    assert "failed" in row("boom") and "kaput" in row("boom")
    assert "## Automatic decisions" in md
    assert "cap_100" in md and "pdf_text_empty" in md          # batch decisions
    assert "| ok | builder | bash | R2 | ask | network write |" in md   # guard ask treated as deny
    out = R.write_morning_report(conn, bid, tmp / "MORNING_REPORT.md")
    assert out.read_text() == md


def test_report_unknown_batch(db):
    with pytest.raises(KeyError):
        R.morning_report(db[0], "nope")


# ---- CI workflow -------------------------------------------------------------------------------

def test_ci_workflow_one_job_per_entry_free_models_secrets_by_name(tmp_path):
    entries = [{"entry": n} for n in ("alpha", "beta", "gamma")]
    text = B.generate_ci_workflow(entries, {"targets": "gemini:gemini-2.0-flash", "grader": "openrouter:meta/x:free"}, limit=5)
    wf = yaml.safe_load(text)
    assert set(wf["jobs"]) == {"entry-alpha", "entry-beta", "entry-gamma"}
    assert wf[True if True in wf else "on"] == {"workflow_dispatch": {}}       # PyYAML reads `on` as True
    for name, job in wf["jobs"].items():
        assert job["runs-on"] == "ubuntu-latest" and job["timeout-minutes"] == 360
        assert set(job["env"]) == {"GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY"}
        for k, v in job["env"].items():
            assert v == "${{ secrets.%s }}" % k                          # by name only
        run = next(s["run"] for s in job["steps"] if "Run " in s.get("name", ""))
        assert f"--only {name[len('entry-'):]}" in run and "--limit 5" in run
        assert "ollama" not in run
        assert any(s.get("uses", "").startswith("actions/upload-artifact") for s in job["steps"])
    assert "pull_request" not in text
    assert not re.search(r"(sk-|gsk_|AIza)[A-Za-z0-9]{8,}", text)


def test_ci_rejects_local_and_paid_models_and_too_many_jobs():
    with pytest.raises(ValueError, match="free hosted"):
        B.generate_ci_workflow([{"entry": "a"}], {"targets": "ollama:qwen2.5:0.5b"})
    with pytest.raises(ValueError, match="free hosted"):
        B.generate_ci_workflow([{"entry": "a"}], {"builder": "anthropic:claude"})
    with pytest.raises(ValueError, match=":free"):
        B.generate_ci_workflow([{"entry": "a"}], {"builder": "openrouter:meta/x"})
    with pytest.raises(ValueError, match="256"):
        B.generate_ci_workflow([{"entry": f"e{i}"} for i in range(257)])


def test_cli_batch_ci_writes_file(tmp_path, capsys):
    f = entries_file(tmp_path, ["a", "b"])
    out = tmp_path / "wf" / "pec.yml"
    assert cli.main(["batch", str(f), "--ci", "--ci-out", str(out), "--only", "b"]) == 0
    assert list(yaml.safe_load(out.read_text())["jobs"]) == ["entry-b"]
    assert "GROQ_API_KEY" in capsys.readouterr().out


# ---- export / import ---------------------------------------------------------------------------

def fake_artifact(root, entry, run_id):
    """What a CI job uploads: result.json holding the entry result and the run's rows."""
    d = root / f"pec-{entry}" / "out" / entry
    d.mkdir(parents=True)
    res = result(entry, run_id=run_id)
    (d / "result.json").write_text(json.dumps({
        "format": "pec-run/1", "result": res,
        "run": {"run_id": run_id, "paper_url": "https://arxiv.org/abs/1", "entry": entry, "status": "done"},
        "stages": [{"run_id": run_id, "stage": "reader", "attempt": 1, "status": "done", "started_at": "t0"}],
        "events": [{"run_id": run_id, "seq": 1, "ts": "t0", "type": "log", "payload_json": "{\"m\": 1}"}],
        "scores": [{"run_id": run_id, "side": "ref", "task": "t", "model": "m", "eval_run": 1, "sample_id": "s1", "score": "C"}]}))


def test_import_fake_artifact(db):
    conn, path, tmp = db
    art = tmp / "download"
    fake_artifact(art, "alpha", "ci-run-1")
    fake_artifact(art, "beta", "ci-run-2")
    out = R.import_workflow_run(conn, str(art), "ci-test")
    assert out == {"batch_id": "ci-test", "entries": 2, "files": 2}
    assert conn.execute("SELECT status FROM runs WHERE run_id='ci-run-1'").fetchone() == ("done",)
    assert [e["type"] for e in runapi.events_after(conn, "ci-run-2")] == ["log"]
    assert conn.execute("SELECT stage FROM stages WHERE run_id='ci-run-1'").fetchone() == ("reader",)
    assert conn.execute("SELECT entry, status FROM batch_entries WHERE batch_id='ci-test' ORDER BY entry").fetchall() == [
        ("alpha", "done"), ("beta", "done")]
    assert "| alpha | A | done | yes | pass |" in R.morning_report(conn, "ci-test")
    assert R.import_artifacts(conn, art, "ci-test")["entries"] == 2          # idempotent


def test_import_by_workflow_id_calls_gh_download(db):
    conn, _, tmp = db
    calls = []

    def fake_gh(cmd, check):
        calls.append(cmd)
        fake_artifact(__import__("pathlib").Path(cmd[-1]), "alpha", "ci-9")

    out = R.import_workflow_run(conn, "https://github.com/me/repo/actions/runs/12345", runner=fake_gh)
    assert calls[0][:4] == ["gh", "run", "download", "12345"] and out["batch_id"] == "ci-12345"


def test_import_empty_dir_errors(db):
    with pytest.raises(FileNotFoundError):
        R.import_artifacts(db[0], db[2])


def test_ci_job_result_bundle_roundtrip_and_export(db):
    conn, path, tmp = db
    conn.execute("INSERT INTO runs (run_id, entry, status) VALUES ('r1','x','done')")
    runapi.emit(conn, "r1", "log", {"hello": 1})
    res = result("x", run_id="r1")
    R.write_result_bundle(conn, tmp / "out" / "x", res)
    other = connect(tmp / "other.sqlite")
    assert R.import_artifacts(other, tmp / "out")["entries"] == 1
    assert runapi.events_after(other, "r1")[0]["payload"] == {"hello": 1}
    p = R.write_export(conn, "r1", tmp / "demo" / "r1.json")
    demo = json.loads(p.read_text())
    assert demo["run"]["run_id"] == "r1" and demo["events"][0]["type"] == "log"
    with pytest.raises(KeyError):
        R.export_run(conn, "missing")


# ---- end-to-end through the CLI (fake run engine) ----------------------------------------------

def test_cli_batch_report_export_roundtrip(tmp_path, monkeypatch, capsys):
    f = entries_file(tmp_path, ["a", "b"])
    path = str(tmp_path / "pec.sqlite")
    monkeypatch.setattr(runapi, "run_entry", runapi.fake_run_entry)
    monkeypatch.setattr("pec.laptop.services_down", lambda: [])
    monkeypatch.setattr("pec.laptop.lower_priority", lambda *a, **k: None)
    monkeypatch.setattr("pec.laptop.WakeLock", __import__("contextlib").nullcontext)
    monkeypatch.setattr("pec.laptop.free_disk_gb", lambda *a: 100.0)
    monkeypatch.setattr("pec.laptop.power_source", lambda *a: "ac")
    rep = tmp_path / "M.md"
    assert cli.main(["batch", str(f), "--db", path, "--report-out", str(rep), "--result-dir", str(tmp_path / "res")]) == 0
    assert "Covered (M9): 2 of 2" in rep.read_text()
    assert (tmp_path / "res" / "result.json").exists()
    bid = connect(path).execute("SELECT batch_id FROM batches").fetchone()[0]
    out = tmp_path / "again.md"
    assert cli.main(["report", bid, "--db", path, "--out", str(out)]) == 0 and out.read_text() == rep.read_text()


def test_reference_pass_writes_status(db):
    conn, _, _ = db
    for n, s in (("a", "pass"), ("b", "pass"), ("c", "fail")):
        conn.execute("INSERT INTO register_checks (entry, static_status) VALUES (?,?)", (n, s))
    done = cli_batch.reference_pass(conn, 10, check=lambda e: ("build_failed", "no dockerfile") if e == "b" else ("build_ok", ""))
    assert done == [("a", "build_ok"), ("b", "build_failed")]
    got = dict(conn.execute("SELECT entry, reference_status FROM register_checks").fetchall())
    assert got == {"a": "build_ok", "b": "build_failed: no dockerfile", "c": None}


def test_check_register_gets_reference_flag():
    import argparse
    p = argparse.ArgumentParser()
    sub = p.add_subparsers()
    c = sub.add_parser("check-register")
    c.set_defaults(fn=lambda a: 7)
    cli_batch.register(sub)
    a = p.parse_args(["check-register", "--reference", "--limit", "3"])
    assert a.reference and a.limit == 3
    assert p.parse_args(["check-register"]).fn(p.parse_args(["check-register"])) == 7


# ---- doctor, real values -----------------------------------------------------------------------

@pytest.mark.skipif(sys.platform != "darwin", reason="reads macOS values")
def test_doctor_reports_this_macs_real_values(tmp_path):
    d = D.doctor(str(tmp_path))
    sysctl = lambda k: subprocess.run(["sysctl", "-n", k], capture_output=True, text=True).stdout.strip()  # noqa: E731
    assert d["chip"] == sysctl("machdep.cpu.brand_string") and "Apple" in d["chip"]
    assert d["ram_gb"] == round(int(sysctl("hw.memsize")) / 1e9, 1)
    assert d["free_disk_gb"] == pytest.approx(shutil.disk_usage(tmp_path).free / 1e9, abs=1.0)
    assert d["disk_ok_for_batch"] == (d["free_disk_gb"] >= 10)
    if shutil.which("docker"):
        info = subprocess.run(["docker", "info", "--format", "{{.MemTotal}}"], capture_output=True, text=True)
        if info.returncode == 0:
            assert d["docker_vm_gb"] == round(int(info.stdout) / 1e9, 1)
    if d["ollama"]:
        assert d["largest_model_that_fits"] in {m["name"] for m in d["ollama_models"]}
    assert "RAM:" in D.render(d)


def test_largest_fitting_math():
    GB = 1e9
    ms = [{"name": "tiny", "size_bytes": 0.4 * GB}, {"name": "mid", "size_bytes": 4.7 * GB}, {"name": "big", "size_bytes": 19 * GB}]
    assert D.largest_fitting(ms, int(24 * GB), int(8 * GB))["name"] == "mid"       # budget 12 GB
    assert D.largest_fitting(ms, int(24 * GB), None)["name"] == "mid"               # 20 GB budget; 19*1.2 > 20
    assert D.largest_fitting(ms, int(48 * GB), int(8 * GB))["name"] == "big"
    assert D.largest_fitting(ms, int(6 * GB), int(4 * GB)) is None


def test_doctor_no_ollama(tmp_path):
    d = D.doctor(str(tmp_path), models_fn=lambda: None)
    assert d["ollama"] is False and d["largest_model_that_fits"] is None
