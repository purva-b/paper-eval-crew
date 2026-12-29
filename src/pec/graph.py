"""W5: the run graph (spec 6): Scout -> Prefetch -> Reader -> Classify -> Score check -> Builder <-> Tester
(fix loop <= 3, category fallback <= 2) -> Reference -> Judge -> Reporter.

Every node runs through `RunCtx.stage` (spec 6.2). The graph state holds only routing facts; everything else
is a file in the run directory. The graph is checkpointed after each node (LangGraph SqliteSaver), and the
Builder has its own checkpointed inner graph (spec 6.3), so a restart repeats at most one in-flight call.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import TypedDict

import httpx
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from pec import dockerenv, parity
from pec import register as R
from pec.nodes import builder as B
from pec.nodes import classify, judge, prefetch, reader, reference, reporter, scorecheck, scout, tester
from pec.run import CachingLLM, RunCtx, WaitingForApproval, atomic_json, classify_down, sha
from pec.sandbox import Mount
from pec.sbx import SandboxRunner

MAX_FIX = 3          # fix rounds per category (spec 6, 11.4)
MAX_FALLBACK = 2     # extra categories tried after the first
PYTEST_CMD = "python -m pytest -q -p no:cacheprovider tests"
CHOICE_FIELD = classify.CHOICE_NAME


class State(TypedDict):
    stop: str        # "<reason_code>|<detail>" once a step cannot go on; routes to the Judge
    cat_i: int       # index into the category sequence
    attempt: int     # global Builder/Tester attempt number (stage key)
    fix: int         # fix rounds used in this category
    feedback: str    # Tester failure text for the next Builder round
    ti: int          # index of the target model used for the reference run
    tester_pass: bool


def initial_state() -> State:
    return State(stop="", cat_i=0, attempt=1, fix=0, feedback="", ti=0, tester_pass=False)


def load_entry(ctx: RunCtx) -> dict | None:
    name = ctx.config.get("entry")
    path = Path(os.environ["PEC_ENTRIES"]) if os.environ.get("PEC_ENTRIES") else None
    for p in [path, Path.cwd() / "entries.yaml", Path(__file__).resolve().parents[2] / "entries.yaml"]:
        if p and p.exists():
            for e in R.read_entries(p):
                if e["entry"] == name:
                    return dict(e)
    return None


def pdf_url(arxiv: str) -> str:
    """arXiv abs -> pdf; ACL Anthology landing page .../2026.findings-acl.1759/ -> .../2026.findings-acl.1759.pdf."""
    if "aclanthology.org/" in arxiv and not arxiv.endswith(".pdf"):
        return arxiv.rstrip("/") + ".pdf"
    return arxiv.replace("/abs/", "/pdf/")


def has_checkpoint(path: Path, thread: str) -> bool:
    if not path.exists():
        return False
    with SqliteSaver.from_conn_string(str(path)) as s:
        return s.get_tuple({"configurable": {"thread_id": thread}}) is not None


def pkg_of(entry: str) -> str:
    return entry.replace("-", "_")


def category_a_test(pkg: str, row: dict, id_check: str) -> str:
    """Template-A pytest: the REAL first row from Prefetch and structural checks from the template's rules
    (explicit id from the row, choices are answer strings from the row, target is the letter of one choice)."""
    return (f"from {pkg}.{pkg} import record_to_sample\n\n"
            f"# One real row of the dataset (from Prefetch).\nROW = {row!r}\n\n\n"
            "def _leaves(x):\n"
            "    if isinstance(x, dict):\n        return [v for y in x.values() for v in _leaves(y)]\n"
            "    if isinstance(x, list):\n        return [v for y in x for v in _leaves(y)]\n"
            "    return [x]\n\n\n"
            "def test_record_to_sample() -> None:\n"
            "    s = record_to_sample(ROW)\n"
            + id_check +
            "    assert isinstance(s.input, str) and s.input\n"
            "    assert isinstance(s.choices, list) and len(s.choices) >= 2\n"
            "    assert all(isinstance(c, str) for c in s.choices)\n"
            "    assert len(s.target) == 1 and s.target in \"ABCDEFGHIJ\"[: len(s.choices)]\n"
            "    assert all(c in _leaves(ROW) for c in s.choices)  # answer strings from the row, not field names\n")


def build(ctx: RunCtx, saver):  # noqa: C901
    rd = ctx.run_dir
    lim = ctx.limit

    def j(name: str):
        return json.loads((rd / name).read_text())

    def stop(code: str, detail: str = "") -> dict:
        down = classify_down(detail) if code not in ("cap_reached", "daily_cap") else None  # service unreachable (spec 11.9)
        if down:
            code = down
        ctx.event("log", msg=f"stop: {code}", detail=detail[:300])
        return {"stop": f"{code}|{detail[:600]}"}

    # ------------------------------------------------------------ Scout, Prefetch
    def n_scout(s: State) -> dict:
        entry = load_entry(ctx)
        if entry is None:
            return stop("no_usable_paper", f"entry {ctx.config.get('entry')!r} is not in entries.yaml")
        atomic_json(rd / "entry.json", entry)
        try:
            ctx.stage("scout", 1, sha(entry), rd / "scout.json",
                      lambda: scout.run(entry, rd, R.LiveFetcher(), None))
        except Exception as e:
            return stop("dataset_unreachable", f"{type(e).__name__}: {e}")
        sc = j("scout.json")
        if not entry.get("arxiv"):
            return stop("no_usable_paper", "no arXiv URL in the Register entry")
        if not sc.get("dataset_reachable"):
            return stop("dataset_unreachable", sc.get("reason", "unknown"))
        return {}

    def n_prefetch(s: State) -> dict:
        try:
            ctx.stage("prefetch", 1, sha((rd / "scout.json").read_bytes()), rd / "prefetch.json",
                      lambda: prefetch.run(rd, run_id=ctx.run_id, db_path=ctx.db_path))
        except Exception as e:
            return stop("prefetch_failed", f"{type(e).__name__}: {e}")
        return {}

    # ------------------------------------------------------------ Reader, Classify, Score check
    def n_reader(s: State) -> dict:
        entry = j("entry.json")

        def fn() -> None:
            pdf = rd / "paper.pdf"
            if not pdf.exists() or pdf.stat().st_size < 10_000:
                r = httpx.get(pdf_url(entry["arxiv"]), timeout=120, follow_redirects=True)
                r.raise_for_status()
                if not r.content.startswith(b"%PDF"):
                    raise RuntimeError(f"paper URL did not return a PDF: {pdf_url(entry['arxiv'])}")
                pdf.write_bytes(r.content)
            llm = CachingLLM(ctx.chat("reader"), rd / "reader_cache.jsonl")
            spec = reader.run_reader(pdf, entry=entry["entry"], task_name=entry["task_name"], llm=llm, out_dir=rd)
            # Code check on the 7B Reader's answer_format (day-3 finding): a dataset with a choices field is `choice`.
            fields = j("prefetch.json").get("fields", [])
            if spec["answer_format"] == "direct" and any(CHOICE_FIELD.match(f.strip()) for f in fields):
                spec["answer_format"] = "choice"
                spec["answer_format_source"] = "dataset field override"  # type: ignore[typeddict-unknown-key]
                atomic_json(rd / "spec.json", spec)

        try:
            ctx.stage("reader", 1, sha((rd / "prefetch.json").read_bytes(), ctx.role("reader")), rd / "spec.json", fn)
        except Exception as e:
            if "no text extracted" in str(e):  # scanned PDF: batch skips the entry (spec 11.9)
                return stop("no_usable_text", str(e))
            return stop("reader_failed", f"{type(e).__name__}: {e}")
        return {}

    def n_classify(s: State) -> dict:
        def fn() -> None:
            dec = classify.run(rd)
            spec = j("spec.json")
            atomic_json(rd / "plan.json", reader.build_plan(spec["entry"], dec["category"], spec["answer_format"]))

        ctx.stage("classify", 1, sha((rd / "spec.json").read_bytes(), (rd / "prefetch_sample.json").read_bytes()),
                  rd / "category.json", fn)
        dec = j("category.json")
        seq = [c for c in [dec["category"], *[c for c in dec["ranked"] if c != dec["category"]]]
               if (B.TEMPLATES / c).is_dir()][: 1 + MAX_FALLBACK]
        if not seq or seq[0] != dec["category"]:
            return stop("no_template", dec["category"])
        atomic_json(rd / "categories.json", seq)
        return {}

    def n_scorecheck(s: State) -> dict:
        def fn() -> None:
            spec = scorecheck.run_scorecheck(rd)
            rs = spec["reported_scores"]
            atomic_json(rd / "scorecheck.json", {"total": len(rs), "verified": sum(1 for x in rs if x.get("verified"))})

        ctx.stage("scorecheck", 1, sha((rd / "category.json").read_bytes()), rd / "scorecheck.json", fn)
        return {}

    # ------------------------------------------------------------ Builder <-> Tester
    def category(s: State) -> str:
        return j("categories.json")[s["cat_i"]]

    def workdir_of(s: State) -> Path:
        return rd / f"eval_{category(s)}"

    def image() -> str:
        return dockerenv.SANDBOX_IMAGE

    def data_dir() -> Path:
        return Path(j("prefetch.json")["data_dir"])

    def sample_ids() -> list[str]:
        return j("prefetch.json")["sample_ids"][:lim]

    def guard_repos() -> list[str]:
        e = j("entry.json")  # R6 tripwire: the Register entry's own source repo (benchmark mode) and its name
        return [e["repo_url"]] if ctx.config.get("benchmark") and e.get("repo_url") else []

    def guard_names() -> list[str]:
        e = j("entry.json")
        return [e["entry"], e.get("task_name", "")] if ctx.config.get("benchmark") else []

    def n_builder(s: State) -> dict:
        spec, plan, cat, att = j("spec.json"), j("plan.json"), category(s), s["attempt"]
        # eval.yaml and README are filled by the template and Prefetch; the Builder's work is the loader and the tests
        pk = pkg_of(spec["entry"])
        plan = {**plan, "category": cat, "template": cat, "order": [f"src/{pk}/{pk}.py"]}
        wd = workdir_of(s)
        pkg = pkg_of(spec["entry"])
        target = ctx.bare(ctx.targets()[0])
        pe, ps = j("prefetch_extra.json"), j("prefetch_sample.json")
        info = {"hf_path": pe.get("hf_id"), "config_name": pe.get("config"), "split": pe.get("split"),
                "revision": pe.get("revision"), "fields": ps["fields"], "feature_types": ps["feature_types"],
                "example_row": (ps["rows"] or [{}])[0], "description": spec["task_name"],
                "sample_id_rule": j("prefetch.json").get("id_rule") or {"kind": "native"},
                "example_sample_ids": (j("prefetch.json").get("sample_ids") or [])[:3]}
        if pe.get("file"):  # a file from the reference repo or a URL, not a Hugging Face dataset
            rel = Path(pe["file"]).relative_to(data_dir())  # files/<path>; data_dir is mounted at /data
            ref = j("scout.json")["dataset_ref"]
            ex = j("scout_extra.json")
            url = (f"https://raw.githubusercontent.com/{ex['repo']}/{ex['commit']}/{ref[5:]}" if ref.startswith("repo:") else ref[4:])
            info = {**{k: v for k, v in info.items() if k not in ("hf_path", "config_name", "split", "revision")},
                    "file_url": url, "offline_copy_in_sandbox": f"/data/{rel}",
                    "loader_note": "load the pinned file_url (C2: raw GitHub URLs need the commit SHA); the sandbox has no "
                                   "internet, so fall back to offline_copy_in_sandbox when that path exists"}
        extra = {"sandbox_commands": {
            "pytest": PYTEST_CMD,
            "eval": (f"inspect eval src/{pkg}/{pkg}.py@{pkg} --model openai-api/pec/{target} --limit 5 "
                     "--max-retries 0 --max-samples 4 --display plain --log-dir /work/logs")}}

        def prefill(w: Path) -> None:
            f = w / "src" / pkg / f"{pkg}.py"
            if not info.get("hf_path"):
                return  # only Hugging Face constants are filled in deterministically
            t = f.read_text()
            for old, new in (('DATASET_PATH = "OWNER/DATASET"', f'DATASET_PATH = {info["hf_path"]!r}'),
                             ("DATASET_NAME: str | None = None", f"DATASET_NAME: str | None = {info['config_name']!r}"),
                             ('DATASET_REVISION = "0000000000000000000000000000000000000000"', f"DATASET_REVISION = {info['revision']!r}"),
                             ('DATASET_SPLIT = "test"', f"DATASET_SPLIT = {info['split']!r}")):
                t = t.replace(old, new)
            f.write_text(t)
            # the test gets the REAL first row from Prefetch and structural checks from the template's rules
            # (explicit id from the row, choices are strings, target is a letter of one choice); no answers leak
            row = info["example_row"]
            idcol = next((c for c in prefetch.ID_COLUMNS if c in row), None) if pe.get("id_source") == "native" else None
            id_check = (f"    assert s.id == {str(row[idcol])!r}\n" if idcol
                        else f"    assert s.id == {prefetch.sha1_text(prefetch.input_text(row))!r}  # sha1 of the input text\n")
            if cat == "A":  # choice-task checks; other templates (W6) keep their own test
                tf = w / "tests" / f"test_{pkg}.py"
                tf.write_text(category_a_test(pkg, row, id_check))
            y = w / "src" / pkg / "eval.yaml"
            y.write_text(y.read_text().replace("dataset_samples: 0 # BUILDER: set to the number of samples in the evaluated split",
                                               f"dataset_samples: {pe.get('rows', 0)}"))

        def fn() -> None:
            st = ctx.ensure_stack()
            wd.mkdir(parents=True, exist_ok=True)
            runner = SandboxRunner(st, image(), wd, data_dir(), rd / f"sbx_b{att}")
            tools = B.make_tools(wd, sandbox_runner=runner)
            thread = f"{ctx.run_id}-b{att}"
            ck = rd / "builder.sqlite"
            # fix rounds sample (temperature 0.5): at 0 the same failing prompt gives the same failing edit
            llm = ctx.chat("builder", temperature=0.5 if s["feedback"] else 0.0)
            try:
                res = B.run_builder(spec=spec, plan=plan, dataset_info=info, llm=llm, workdir=wd, db=ctx.db,
                                    run_id=ctx.run_id, attempt=att, checkpoint_db=ck, thread_id=thread, category=cat,
                                    max_steps=25, tools=tools, prefill=prefill, resume=has_checkpoint(ck, thread), extra=extra,
                                    feedback=s["feedback"] or None, verify_pending=runner.pending,
                                    forbidden_repos=guard_repos(), eval_names=guard_names(), unattended=bool(ctx.config.get("unattended")),
                                    emit=lambda t, p: ctx.event(t, **p))
                if res.get("interrupted"):  # a guard ask is pending: park the run (spec 6.3, 7.6)
                    raise WaitingForApproval(res["interrupted"])
            except Exception as e:  # a model/provider error ends this round; the Tester still judges the files (spec 6.7)
                res = {"final": f"builder round ended by {type(e).__name__}: {str(e)[:300]}", "steps": -1, "files": []}
                ctx.event("log", msg="builder round error", error=res["final"])
            atomic_json(rd / f"builder_{att}.json", {**res, "sandbox_calls": runner.history, "pytest_ok": runner.pytest_ok,
                                                      "eval_ok": runner.eval_ok})

        try:
            ctx.stage("builder", att, sha(s["feedback"], (rd / "spec.json").read_bytes(), cat), rd / f"builder_{att}.json", fn)
        except Exception as e:
            return stop("build_failed", f"Builder crashed: {type(e).__name__}: {e}")
        return {}

    def tester_feedback(res: dict) -> str:
        parts = []
        if res.get("pytest") and not res["pytest"]["ok"]:
            parts.append("pytest failed:\n" + res["pytest"]["output"])
        for name, sub in res.get("substages", {}).items():
            if sub.get("ok") is False or (sub.get("returncode") not in (0, None) and not sub.get("skipped")):
                parts.append(f"{name} failed (exit {sub.get('returncode')}, log {sub.get('log_status')}):\n{sub.get('stderr_tail', '')}")
        parts += [f"check: {r}" for r in res.get("reasons", [])]
        return "\n".join(parts) or "tester failed without a reason"

    def n_tester(s: State) -> dict:
        att, wd, spec = s["attempt"], workdir_of(s), j("spec.json")
        pkg = pkg_of(spec["entry"])
        out = rd / f"tester_{att}.json"

        def fn() -> None:
            st = ctx.ensure_stack()
            runner = SandboxRunner(st, image(), wd, data_dir(), rd / f"sbx_t{att}")
            txt = runner(PYTEST_CMD)
            res: dict = {"pytest": {"ok": runner.pytest_ok, "output": txt[-2500:]}, "substages": {}, "pass": False, "reasons": []}
            if runner.pytest_ok:
                twork = rd / f"tester_{att}"
                twork.mkdir(exist_ok=True)
                job = tester.EvalJob(run_id=ctx.run_id, stage="tester", attempt=att, stack=st, image=image(),
                                     task=f"/repo/src/{pkg}/{pkg}.py@{pkg}", workdir=twork,
                                     mounts=[Mount(wd, "/repo"), Mount(data_dir(), "/data")],
                                     env={"PYTHONPATH": "/repo/src"}, cwd="/repo")
                spec_t = {"answer_format": spec["answer_format"], "empty_answer_ok": bool(spec.get("empty_answer_ok"))}
                try:
                    t = tester.run_tester(ctx.db, tester.TesterCtx(job=job, model=ctx.bare(ctx.targets()[0]),
                                                                   sample_ids=sample_ids(), spec=spec_t, repo=wd))
                    res.update({k: t[k] for k in ("substages", "c1", "c2", "pass", "reasons", "probe_ok")})
                except RuntimeError as e:  # e.g. a C1 run produced no log because the task does not load
                    probe = runner(f"inspect eval src/{pkg}/{pkg}.py@{pkg} --model mockllm/model --limit 2 "
                                   "--max-retries 0 --display plain --log-dir /work/logs")
                    res["reasons"] = [str(e)[:300], "inspect eval output: " + probe[-1500:]]
                    res["pass"] = False
            res["pass"] = bool(res["pass"] and runner.pytest_ok)
            res["feedback"] = tester_feedback(res) if not res["pass"] else ""
            atomic_json(out, res)

        try:
            ctx.stage("tester", att, sha(att, (rd / f"builder_{att}.json").read_bytes()), out, fn)
        except Exception as e:
            return {"tester_pass": False, "feedback": f"Tester crashed: {type(e).__name__}: {e}"}
        res = json.loads(out.read_text())
        return {"tester_pass": res["pass"], "feedback": res.get("feedback", "")}

    def after_tester(s: State) -> str:
        if s["tester_pass"]:
            return "reference" if ctx.config.get("benchmark") else "judge"
        if s["fix"] < MAX_FIX:
            return "fix"
        return "fallback" if s["cat_i"] + 1 < len(j("categories.json")) else "exhausted"

    def n_next_round(s: State) -> dict:
        """Fix round: same category, new attempt. Fallback: next category, fresh working copy."""
        if s["fix"] < MAX_FIX and not s["tester_pass"]:
            return {"attempt": s["attempt"] + 1, "fix": s["fix"] + 1}
        return {"attempt": s["attempt"] + 1, "fix": 0, "cat_i": s["cat_i"] + 1, "feedback": ""}

    def n_exhausted(s: State) -> dict:
        errs = [ln.strip() for ln in s["feedback"].splitlines() if ln.lstrip().startswith(("E ", "check:", "Task named"))][:2]
        return stop("build_failed", f"{s['attempt']} attempts over {s['cat_i'] + 1} categor{'y' if s['cat_i'] == 0 else 'ies'}; "
                                    "last error: " + (" | ".join(errs) or s["feedback"][-300:]))

    # ------------------------------------------------------------ Reference, Judge
    def n_reference(s: State) -> dict:
        entry = j("entry.json")
        ti = s["ti"]
        model = ctx.bare(ctx.targets()[ti])
        ref_work = rd / f"reference_{ti}"

        def fn() -> None:
            st = ctx.ensure_stack()
            ref_work.mkdir(exist_ok=True)
            try:
                ck = reference.checkout(entry, rd / "ref_src")
            except Exception:  # a kill during `git clone` leaves a broken repo (measured in the M6 test); clone again
                shutil.rmtree(rd / "ref_src", ignore_errors=True)
                ck = reference.checkout(entry, rd / "ref_src")
            tag = reference.image_tag(entry)
            if not reference.image_size(tag):
                img = reference.build_image(entry, ck)
                if not img["ok"]:
                    atomic_json(ref_work / "build_failed.json", img)
                    return
            ctx.ref_image = tag
            job = reference.reference_job(st, entry, tag, ctx.run_id, ref_work, data_dir(), attempt=ti + 1)
            r = reference.run_reference(ctx.db, job, model, sample_ids())
            atomic_json(ref_work / "reference_run.json", {k: v for k, v in r.items() if k != "samples"})

        try:
            ctx.stage("reference", ti + 1, sha(ti, entry, sample_ids()), ref_work / "reference_run.json", fn)
        except Exception as e:
            return stop("reference_run_failed", f"{type(e).__name__}: {e}")
        if (ref_work / "build_failed.json").exists():
            return stop("reference_build_failed", j(f"reference_{ti}/build_failed.json")["reason"][-300:])
        r = j(f"reference_{ti}/reference_run.json")
        if not r.get("ok"):
            return stop("reference_run_failed", f"{r.get('reason')}: {(r.get('stderr_tail') or '')[-300:]}")
        return {}

    def n_judge(s: State) -> dict:
        ti, att = s["ti"], s["attempt"]
        out = rd / f"judge_t{ti}.json"
        failure = tuple(s["stop"].split("|", 1)) if s["stop"] else None
        bench = bool(ctx.config.get("benchmark"))

        def fn() -> None:
            verdict = None
            fail = failure
            if not fail and bench:
                st = ctx.ensure_stack()
                ref_work = rd / f"reference_{ti}"
                ref_samples = json.loads((ref_work / "reference_samples.json").read_text())
                ids = sample_ids()
                missing = [i for i in ids if i not in ref_samples]
                if missing:
                    fail = ("reference_unavailable", f"{len(missing)} of {len(ids)} ids missing, e.g. {missing[:3]}")
                else:
                    wd, spec = workdir_of(s), j("spec.json")
                    pkg = pkg_of(spec["entry"])
                    pw = rd / f"parity_ours_{ti}"
                    pw.mkdir(exist_ok=True)
                    shutil.copy(ref_work / "replay.json", pw / "replay.json")
                    job = tester.EvalJob(run_id=ctx.run_id, stage="parity_ours", attempt=ti + 1, stack=st, image=image(),
                                         task=f"/repo/src/{pkg}/{pkg}.py@{pkg}", workdir=pw,
                                         mounts=[Mount(wd, "/repo"), Mount(data_dir(), "/data"), Mount(tester.CHECKS_DIR, "/pec_checks")],
                                         env={"PYTHONPATH": "/repo/src"}, cwd="/repo")
                    rep = reference.run_replay(ctx.db, job, ids)
                    if not rep.get("ok"):
                        fail = ("our_replay_failed", (rep.get("stderr_tail") or rep.get("stdout_tail") or "no log")[-400:])
                    else:
                        verdict = judge.judge_parity(ref_samples, rep["samples"])
                        verdict["target_model"] = ctx.bare(ctx.targets()[ti])
            dec = judge.decide_m9(benchmark=bench, failure=fail, verdict=verdict)  # type: ignore[arg-type]
            dec["verdict"] = verdict
            atomic_json(out, dec)

        try:
            ctx.stage("judge", ti + 1, sha(ti, s["stop"], bench), out, fn)
        except Exception as e:
            atomic_json(out, judge.decide_m9(benchmark=bench, failure=("our_replay_failed", f"{type(e).__name__}: {e}"), verdict=None))
        dec = json.loads(out.read_text())
        if dec["parity"] == "inconclusive" and ti + 1 < len(ctx.targets()):
            ctx.event("log", msg="inconclusive; trying the second target model")
            return {"ti": ti + 1}
        atomic_json(rd / "judge.json", {**dec, "target_index": ti, "checks": {"M1": s["tester_pass"], "tester_attempts": att}})
        if (rd / "entry.json").exists():  # spec 6.1: the reference image is deleted once the M9 result is stored
            reference.delete_image(reference.image_tag(j("entry.json")))
            ctx.ref_image = None
        return {}

    def n_reporter(s: State) -> dict:
        ctx.stage("reporter", 1, sha((rd / "judge.json").read_bytes()), rd / "REPORT.md",
                  lambda: reporter.write_report(ctx, workdir_of(s) if (rd / "categories.json").exists() else None))
        return {}

    def route(nxt: str):
        return lambda s: "judge" if s["stop"] else nxt

    def hard(fn):
        """After the node: a cap, a daily cap or a dead model server ends the entry (routes to the Judge)."""
        def wrapped(s: State) -> dict:
            out = fn(s)
            if not s["stop"] and not out.get("stop"):
                hs = ctx.hard_stop()
                if hs:
                    return {**out, **stop(*hs)}
            return out
        return wrapped

    g = StateGraph(State)
    for name, fn in (("scout", n_scout), ("prefetch", n_prefetch), ("reader", n_reader), ("classify", n_classify),
                     ("scorecheck", n_scorecheck), ("builder", n_builder), ("tester", n_tester), ("next_round", n_next_round),
                     ("exhausted", n_exhausted), ("reference", n_reference), ("judge", n_judge), ("reporter", n_reporter)):
        g.add_node(name, hard(fn) if name in ("scout", "prefetch", "reader", "classify", "scorecheck", "builder", "tester", "reference") else fn)
    g.add_edge(START, "scout")
    for a, b in (("scout", "prefetch"), ("prefetch", "reader"), ("reader", "classify"), ("classify", "scorecheck"),
                 ("scorecheck", "builder"), ("builder", "tester")):
        g.add_conditional_edges(a, route(b), {b: b, "judge": "judge"})
    g.add_conditional_edges("tester", after_tester, {"reference": "reference", "judge": "judge", "fix": "next_round",
                                                     "fallback": "next_round", "exhausted": "exhausted"})
    g.add_edge("exhausted", "judge")
    g.add_conditional_edges("next_round", lambda s: "builder", {"builder": "builder"})
    g.add_conditional_edges("reference", route("judge"), {"judge": "judge"})
    g.add_conditional_edges("judge", lambda s: "reference" if (s["stop"] == "" and not (rd / "judge.json").exists()) else "reporter",
                            {"reference": "reference", "reporter": "reporter"})
    g.add_edge("reporter", END)
    return g.compile(checkpointer=saver)
