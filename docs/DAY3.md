# Day 3 results (2026-12-27)

Machine: Apple M4 Pro, 24 GB RAM. Model for every real call: `qwen2.5-coder:7b` on Ollama 0.40.26 (pulled today, 4.7 GB), reached **only through the proxy sidecar** (`pec-w2-proxy`, `python:3.12-slim`, `proxy.py` unchanged, published on 127.0.0.1:18291, `ALLOWED_MODELS` set). Agent clients use `ChatOpenAI(base_url=<proxy>/v1, api_key=<run secret>, max_retries=0)`. The Inspect runs used `openai-api/pec/<model>` with `PEC_BASE_URL`/`PEC_API_KEY` pointing at the same proxy and `--max-retries 0`.

## Verdict

| Day-3 target | Result |
|---|---|
| Reader reads a paper, two independent passes, writes spec.json + plan.json | **Works** on the openbookqa paper (see below). Two fields of `spec.json` came out wrong (7B model). |
| Score check | **Works** (code only). |
| Template A runs with `inspect eval` through the proxy | **Works** when filled in by hand (5 samples, 10 s). |
| Builder produces a category-A eval for openbookqa with a real local model | **Not achieved.** The loop runs and writes all 4 plan files, the files parse and the task loads, but `record_to_sample` is wrong, so `inspect eval --limit 5` fails on the first sample. Failing step: the model's edit of `record_to_sample` (`list(record["choices"])` on a dict). No feedback loop existed to catch it, because `run_in_sandbox` is stubbed. |

## What was built (files, all W2-owned)

- `src/pec/models.py`: `parse_model` (split on first `:`), provider table (provider -> LangChain name, base-URL param, Inspect form), role defaults, `make_chat_model`, `CallMeter` (calls, seconds, tokens), `ScriptedChatModel` (fake for tests).
- `src/pec/nodes/reader.py`, `scorecheck.py`, `builder.py`.
- `src/pec/guard/guard.py`: allow-all stub. `RULES` list is the hook for R1-R3, R5, R6. `check()` writes `guard_log` with `INSERT OR IGNORE` on (run_id, node, attempt, tool_call_index). The `ask` -> `interrupt` hook is a comment.
- `src/pec/templates/A/`: template A (placeholders `__EVAL__`, `__PKG__`, `__DESC__`), rendered by `builder.render_template`.
- Tests: `tests/test_day3_models_reader.py`, `tests/test_day3_builder.py`: 24 pass, fake model only, no network (`.venv/bin/python -m pytest tests -q`, 0.6 s).
- Evidence copied to `docs/day3/`: `openbookqa_spec.json`, `openbookqa_plan.json`, `builder_output_openbookqa.py.txt`.

## Reader on openbookqa (arXiv 1809.02789, 14 pages, `qwen2.5-coder:7b`)

- pdfplumber with `x_tolerance=1.5` (the default 3.0 drops spaces in this two-column PDF). Tables found on pages 4 (1 table) and 8 (1 table, Table 4: the solver scores).
- Model calls: 7 (1 spec call, then one call per selected page in each pass; pages are chosen by number density, capped at 5 per pass). Final run: 116 s wall, 16.5 s per call, 9,454 input tokens, 4,079 output tokens. First run (earlier prompt): 7 calls, 85 s, 12.1 s per call, 9,272 in / 2,837 out.
- Extracted from Table 4 (page 8): 36 reported scores (Dev and Test column per solver, e.g. Human solver 89.3 / 91.7, ESIM 53.9 / 48.9, f + k 80.2 / 76.9). After Score check: **35 verified, 1 unverified.** The unverified one is the "Guess All 25.0" duplicate, found twice by the text pass and once by the table pass; the merge matches one-to-one-first, so the second 25.0 stays text-only. Known limit.
- With the first prompt the table pass returned only the first number column, so 18 of 30 were verified and the text pass had 12 text-only scores. Telling the model "one item per score column" fixed it. This is a prompt effect on a 7B model, not a guarantee.
- **Wrong fields in `spec.json`:** `answer_format: "direct"` (should be `choice`; the prompt was changed to define `choice` and the model still answered `direct`) and `scoring_rule: "exact_match"`/`"correctness"` (the paper says accuracy over choices). `model_graded=false`, `runs_code=false`, `empty_answer_ok=false`, `input_type=text` are correct. Classify (W1) decides the category from the dataset, so this did not change the template used. Not fixed: a stronger Reader model or a code check on `answer_format` against the dataset fields.
- Validation in code: a score is dropped unless its snippet contains the number as its own number and the snippet occurs (whitespace-insensitive) in the text the pass was shown. Invalid JSON gets one repair retry, then `ReaderError`.

## Real `copier` output (single-eval layout)

Command that works: `uvx copier copy gh:Generality-Labs/inspect-evals-template <dest> --trust --defaults -d layout=single-eval -d eval_name=openbookqa -d eval_description=... -d author_name=... -d author_email=... -d github_owner=...`. `--defaults` alone fails (`eval_name` is required), so the Builder must pass `-d` for those five. Template version `v2.0.0`. 43 files:

```
.claude/settings.json  .copier-answers.yml  .gitattributes  .gitignore  .mdformat.toml
.pre-commit-config.yaml  .python-version  AGENTS.md  CLAUDE.md  CONTRIBUTING.md  LICENSE  Makefile
README.md  pyproject.toml
.github/{dependabot.yml, zizmor.yml, workflows/{ci,eval-checks,template-update}.yml}
agent_artefacts/trajectory_analysis/inspect_scout/{analyze_validity,extract_results,run_all_scanners,scanners,utils}.py
src/openbookqa/{__init__.py, eval.yaml, openbookqa.py}
src/examples/{__init__.py, agentic/{Dockerfile,__init__,agentic.py,compose.yaml,eval.yaml}, gpqa/{README.md,__init__,eval.yaml,gpqa.py}}
tests/{__init__.py, conftest.py, test_openbookqa.py, examples/{__init__,test_agentic,test_gpqa}.py}
```

Differences from SPEC §9 (SPEC not edited):

1. No `dataset.py` and no `scorer.py`: the dataset loader and `@task` live in `src/<pkg>/<pkg>.py`. My template A follows the real layout.
2. The package directory uses underscores (`src/<pkg>/`); the distribution/eval name is kebab-case.
3. No per-eval `REPORT.md`, and `tests/test_<pkg>.py` is flat, not `tests/test_dataset.py` + `test_scorer.py`.
4. `eval.yaml` is inside the package (`src/<pkg>/eval.yaml`), has `title, description, group, contributors, version, tasks[].dataset_samples`.
5. Extras SPEC §9 does not list: `src/examples/` (two example evals), `.github/`, `agent_artefacts/`, `AGENTS.md`/`CLAUDE.md`, `Makefile`, pre-commit config. `include_examples` is a copier question and can be turned off.
6. `pyproject.toml` uses setuptools (not hatch), declares `inspect_ai>=0.3.262` and `inspect-evals-utils[huggingface]==0.3.0`, and registers an `inspect_ai` entry point so `inspect eval <pkg>/<task>` works. Its stub scorer is `match()` on 2 in-memory samples.
7. `layout=single-eval` choice also needs `inspect-evals-lint==0.13.0` preset `single-eval` (kept in template A).

Template A (`src/pec/templates/A/`) is a lean hand-built subset of that tree: `pyproject.toml, README.md, src/__PKG__/{__init__,__PKG__,eval.yaml}, tests/test___PKG__.py`. It uses `hf_dataset` from `inspect_evals_utils.huggingface` (which refuses a call without `revision=`), `multiple_choice()` and `choice()`. `tests/test_openbookqa.py` from the real template runs `mockllm/model`; template A's test does not.

**Template A run (hand-filled for openbookqa, HF revision `388097ea...`, config `main`, split `test`):** `inspect eval openbookqa/openbookqa --model openai-api/pec/qwen2.5:0.5b --limit 5 --max-retries 0`: 5 samples, total time 10 s, 1,285 tokens (302 in, 264 cached, 719 out), accuracy 0.4. Needs `openai` installed in the eval's environment (`inspect` says so for `openai-api/`). Its pytest takes about 22 s on the first run (dataset-free, import cost only).

## Builder measurements (`qwen2.5-coder:7b`, temperature 0, through the proxy)

Final configuration, run 3 times with the same result (deterministic at temperature 0):

| | |
|---|---|
| Model calls per build | 12 (10 tool steps + 2 reminder rounds) |
| Seconds per call | 3.44 mean (41.3 s total; build wall time 41.4 s) |
| Tokens | 27,306 input, 1,478 output |
| Guard log rows | 10 (`read_file` and `write_file`, all `allow`) |
| Plan files written | 4 of 4 |
| `inspect eval --limit 5` on the host | **Fails**: `ValueError: 'B' is not in list` in `record_to_sample` |

What went wrong along the way (each is a real finding, in the order hit):

1. The 7B model printed tool calls as JSON text instead of structured calls (the Ollama chat template for this model does that; `tool_choice` has no effect). Fix: `recover_tool_call` accepts one `{"name", "arguments"}` JSON object in the reply text.
2. With the long system prompt it announced steps ("Let's read ...") and stopped. Fix: the prompt says every reply must be a tool call; the graph answers a no-tool reply with a reminder, up to 3 times, while a plan file is still unchanged.
3. It double-escaped file bodies (literal `\n`, which broke `eval.yaml`). Fix: `write_file` undoes it when literal `\n` outnumber real newlines (marked `shortcut:` in code).
4. The produced `record_to_sample` does `list(record["choices"])`, which takes the keys of the choices dict, and then looks for the answer letter in them. The dataset facts were in the prompt. The tests it wrote have the right row and assertions, but nothing ran them.

Two of those fixes are workarounds for one local model. Hosted free models (Gemini, Groq) were not available to me, so they were not measured.

## Not done, and why

- `run_in_sandbox` raises `NotImplementedError` (the tool reply to the model is `ERROR NotImplementedError: ...`). It needs W3's `src/pec/sandbox.py` (day 4). Without it the Builder cannot run pytest or `inspect eval` and so cannot fix its own mistakes. This is the likely reason the day-3 build failed; the Day-4 gate will show whether the fix loop recovers it.
- The Builder's "unfinished files" check keeps its baseline in memory, so after a resume (`resume=True`) the reminders are off. Checkpointed state itself resumes correctly (tested: a finished model call is not repeated).
- Guard is allow-all. Allowlist and workdir checks exist only inside the tools (`fetch` allows https on a fixed set of documentation hosts; `read_file`/`write_file` resolve symlinks and reject paths outside `workdir`).
- Prefetch (W1) did not exist, so the Builder was given dataset facts by hand (`dataset_info` argument: HF path, revision, config, split, row example).
- Reader spec fields `answer_format` and `scoring_rule` are wrong on this paper (above).
- The default free model in `models.py` is the local one; hosted free defaults and `free_models.yaml` are not written.
- No `ruff`/lint run on the Builder output or on template A.
