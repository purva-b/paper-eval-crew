# Day 4 results (W3, 2026-12-27)

Machine: Apple M4 Pro, 24 GB RAM, Docker Desktop. Model: Ollama `qwen2.5:0.5b` (local, $0) through the proxy sidecar. No paid model was called.

## What works

| Part | Where | Evidence |
|---|---|---|
| Category-A sandbox image: `inspect_ai==0.3.298`, `datasets`, `openai` (Inspect's OpenAI-compatible provider), `tiktoken` with encodings baked in. **No `inspect_evals`.** | `sandbox/A/Dockerfile`, `sandbox/A/requirements.txt` | `tests/test_day4_sandbox.py::test_no_inspect_evals_in_image` |
| Sandbox lifecycle: `internal: true` network + egress network, proxy sidecar on both (alias `pec-proxy`), throwaway containers as uid 10001, `--read-only` root, `--cap-drop ALL`, `no-new-privileges`, CPU/memory/pids limits, wall-clock timeout, label `pec.run=<run_id>`, names `pec-w3-*`, orphan sweep | `src/pec/sandbox.py` | `test_sandbox_is_non_root_read_only_and_limited`, `test_internet_unreachable_proxy_reachable`, `test_data_mount_read_only`, `test_labels_and_orphan_sweep` |
| Prefetched data mounted read-only with `HF_HUB_OFFLINE=1` | `sandbox.py` (`Stack.run`) | Reference and Tester runs load `allenai/openbookqa@388097e…` with no network |
| Tester: `inspect eval` inside the sandbox; substage rows `probe`, `c1_null`, `c1_oracle`, `c1_shuffled`; `--sample-id` from a list; `--max-retries 0`; done substages skipped; a started/failed substage resumes with `inspect eval-retry`, which writes a new log, and `log_path` is updated to it | `src/pec/nodes/tester.py` | `test_tester_substage_resume_uses_eval_retry` (2 of 6 samples crash, retry completes 6/6 into a new file, old log kept, row points at the new one) |
| C1 (oracle only when `answer_format=direct`; null ≤ 5%, or ≥ 95% when `empty_answer_ok`; reference-vs-ours null check; shuffled drop ≥ min(D, 0.5 × (oracle − chance)), chance = majority-class rate) and C2 (HF loads need `revision=`, raw GitHub URLs need a 40-char SHA) | `src/pec/checks/validity.py`, `src/pec/checks/c1_solvers.py` (no-model solvers that run inside the sandbox) | `tests/test_day4_validity.py` (8 tests) |
| Reference: clone at the pinned commit (HEAD checked), build a per-entry image **with** network (timeout 900 s, 6 GB size cap, else "reference build failed"), run it **without** network on the internal network via the proxy, holding the grader-substitution secret; the checkout is never mounted (code lives in the image); store every logged sample (input, choices, target, messages, output, store, verdict) to `reference_samples.json` and `replay.json`; image deleted after the run | `src/pec/nodes/reference.py`, `sandbox/reference/Dockerfile` | Gate run below |
| Grader substitution in the proxy: only callers holding `SUBSTITUTE_SECRET` (the Reference container) get any non-run model aliased to `GRADER_MODEL`; each one is logged as `{"event": "substitute", "requested", "used"}`. Builder-side callers still get 403 (R7). The proxy also logs `usage` per call now, for call/token counts. | `src/pec/proxy/proxy.py` | `tests/test_day4_proxy_substitution.py` (4 tests, no Docker); `test_grader_substitution_live_from_reference_container` (live, Ollama) |
| Dataset parity (input, choices, target equal on shared ids) and scorer parity via a replay solver that restores recorded `messages`, `output`, `store` (choice tasks go through Inspect's `multiple_choice()` parsing with the recorded output); Cohen's κ; 5-correct / 5-incorrect minimum → "inconclusive"; negative controls accept-anything and constant | `src/pec/parity.py`, `src/pec/checks/replay_solver.py`, `src/pec/nodes/judge.py` | `tests/test_day4_parity.py` (11 tests) |
| Day-4 gate harness | `src/pec/day4_gate.py` (`python -m pec.day4_gate …`) | below |

Tests: `.venv/bin/python -m pytest tests -q` → **30 passed** (10.9 s). The Docker tests skip when the `pec-w3-sandbox-a` image is missing; the live substitution test skips when Ollama is down.

## Day-4 gate (openbookqa, Register reference `Sammy-Dabbas/openbookqa-eval@52222db`)

Because W2's Builder output is not available, the gate uses (a) the reference scored against itself and (b) the two negative controls. The Tester's probe and C1 ran on the reference repo as a stand-in for a built eval, in the category-A image (not the reference image).

Command:

```
PYTHONPATH=src .venv/bin/python -m pec.day4_gate --entry-yaml <register/openbookqa/eval.yaml> \
  --name openbookqa --checkout <dir> --data <hf cache dir> --out <dir>   # --model qwen2.5:0.5b --n 20
```

Measured on the final run (exit 0):

| Measure | Value |
|---|---|
| Samples (N = min(20, available)) | 20, the first 20 sorted native ids |
| Reference verdicts | 7 correct, 13 incorrect (qwen2.5:0.5b, temperature 0) |
| Dataset parity, reference vs itself | pass, 20 shared ids, 0 mismatches |
| Scorer parity, reference vs itself (replay) | **pass, κ = 1.00**, agreement 1.00 |
| Negative control: accept any non-empty answer | **fail as required**, κ = 0.00, agreement 0.35 |
| Negative control: constant "correct" | **fail as required**, κ = 0.00, agreement 0.35 |
| C1 on the reference repo | pass: oracle 1.00 (reported, not required: openbookqa is `choice`), null 0.00 (limit 0.05), shuffled 0.00 (needed drop 0.25 = min(0.30, 0.5 × (1.00 − 0.50))) |
| C2 on the reference repo | pass, 1 loader seen, it has `revision=` |
| Model calls per entry (counted by the proxy) | 25 (20 reference run + 5 probe), all 200, 5,508 tokens. C1 and replay make no model calls. Grader substitutions: 0 (openbookqa is not model-graded). |
| Seconds per call | 11.21 s for the 20-sample reference run with `max_samples=4` → 0.56 s per call wall time; probe 4.81 s for 5 calls |
| Reference image build (with network) | 51.0 s (40.7 s and 44.7 s on earlier runs); image 263 MB (`docker image inspect` Size) |
| Wall time per entry, after the image build | 30.0 s: id discovery, reference run, replay, probe, C1 ×3 (each no-model substage is 2.2–2.3 s, mostly container start) |
| Whole gate, end to end | 82.5 s including the build and the image deletion |
| Disk per entry | reference image 263 MB (deleted after); checkout 49 KB; reference logs 1.39 MB (most of it the id-discovery log of 500 mock samples); tester logs 103 KB; prefetched data 1.7 MB. Shared category-A image: 263 MB. |

Starting value **K0 = 0.8** (`judge.DEFAULT_K0`). Self-parity gives κ = 1.00 and both controls give κ = 0.00, so any K0 in (0, 1] separates them on this entry. 0.8 is a placeholder until a real Builder output gives a "ours vs reference" κ; it should be re-set on day 5 with both dev entries.

## Problems found and fixed today

- `datasets` 4.8.5 needs a writable cache even offline (lock files), and a bare hub snapshot is not enough offline: it needs the `datasets` cache built by `load_dataset(..., revision=)`. The sandbox copies the read-only `/data/datasets` to tmpfs at start (`shortcut:` comment in `sandbox.py`; switch to an overlay for datasets above the 1 GB tmpfs). **W1's Prefetch should write the `datasets` cache (`HF_HOME` layout with `datasets/`), not only `snapshot_download`.**
- `tiktoken` downloads its encodings from the internet on first use (Inspect's mockllm hit it). Encodings are now baked into both images.
- `inspect eval` can exit 0 with an errored log, so a substage is `done` only when the log header status is `success`.
- The Register reference does not depend on `openai`, but Inspect's `openai-api` provider (used to reach the proxy) needs it; the reference image adds `openai` and `tiktoken` on top of the reference's own `pyproject.toml`.

## Not done, and why

| Item | Status |
|---|---|
| Our built eval vs the reference | Not run: W2's Builder output does not exist yet. `judge.judge_parity(ref_samples, our_samples)` takes our side's replay samples unchanged; the only new step is `reference.run_replay` with the built eval's image/task. |
| Template's pinned deps in the category-A image | `sandbox/A/requirements.txt` pins `inspect_ai==0.3.298` and loose ranges for the rest. Replace with the template's lock once `src/pec/templates/A/` (W2) exists. |
| Prefetch's fixed sample-id list | `reference.discover_sample_ids` reads all dataset ids from a no-model Inspect log header and takes the first 20 sorted. Replace with W1's `Prefetch.sample_ids`. The comma rule for `--sample-id` (switch to hash ids) is not implemented here. |
| Reference build hardening | No lockfile-only index restriction yet: the image installs from PyPI with the reference's version ranges (openbookqa has no lockfile). No credentials are passed; timeout and size cap are in place. |
| C1 null run of the reference scorer in benchmark mode | `evaluate_c1(benchmark_ref_null=…)` checks it, but the gate did not run it (it would compare the reference with itself). |
| Substages and stages for the Reference | Written to the frozen `store.py` schema (`stages`, `substages`); the scores table is not filled yet. |
| Linux host-gateway path | `Stack(linux=True)` adds `--add-host host.docker.internal:host-gateway`; not run on Linux. |

## New modules (shared files untouched)

`contracts.py` and `store.py` are unchanged. New files of mine beyond the ownership table, all under my areas: `src/pec/checks/c1_solvers.py`, `src/pec/checks/replay_solver.py` (both run inside containers and import only `inspect_ai`), `src/pec/checks/__init__.py`, and `src/pec/day4_gate.py` (the gate harness, since `cli.py` belongs to W1).
