# Register candidates (counted 2026-12-26)

Source: `register/*/eval.yaml` in [UKGovernmentBEIS/inspect_evals](https://github.com/UKGovernmentBEIS/inspect_evals/tree/main/register), plus a scan of each entry's source code at its pinned commit.

Method: a script fetched every `eval.yaml`, then up to 40 Python files from each task's package, and searched them for sandbox use, agent tools, model-graded scoring, multiple choice and Hugging Face loading. The search is a heuristic, so every pick below still needs the day-2 checks at the bottom.

## Coverage categories (spec §11.7, goal: at least 55 of 73)

| Cat | What | Count | Entries |
|---|---|---|---|
| A | Text or multiple choice, scored by code | 25 | aratrust, arxivmath, arxivrollbench, brumo_2025, case_bench, castle, cmimc_2025, cti_mcq, finqa, hmmt, inspect-india-bharatbbq, inspect-india-multilingual, judgebench, machiavelli, matharena_apex, medcalc-bench, monitor_bench-goal-sandbag-safety, monitorbench-goal-sandbag-engineering, narcbench, openbookqa, perspective_gap, salad-bench, smt_2025, sparc, sycobench-600 |
| B | Model-graded text | 24 | ahb, alignment_faking, brokenmath, deceptionbench, do_not_answer, do_not_answer_adversarial, failsafeqa, harvestbench, inspect-india-cultural_knowledge, inspect-india-dpi_safety, inspect-india-jailbreak_safety, inspect-india-multilingual_safety, instruction_order_gsm8k, ltb, mcptox, monitorbench-dual-objectives-summarization, monitorbench-goal-sandbag-math, monitorbench-steganography, mt_bench, or_bench, prism_instruction_order, prism_instruction_order_gsm8k, simple-safety-tests, tau_rec |
| C | Agent with tools, no code execution | 6 | eggshell, frames_baseline, frames_socrates, hangman-bench, manager_coercion_benchmark, manta |
| D | Image input | 1 | charxiv |
| E | Audio input | 2 | mutox, voxparity |
| F | Sandbox, runs code (stretch) | 15 | appworld, baxbench, bixbench, chipbench_debug, chipbench_refmodel, chipbench_verilog_gen, collaborative_intelligence, contractbench, exploitbench, hvtb, lab_bench_2, patcheval, pinchbench, tarantubench, wildclawbench |

A–D = 56 (77%). A–E = 58 (79%). Categories come from a code scan; each is re-checked on day 2.

## Funnel (first pass, before the 75% goal)

This funnel picks the dev and eval entries (Tier A). It does not limit coverage: coverage uses all of A–E (58 entries).

| Step | Left |
|---|---|
| Entries in the Register | 73 |
| No sandbox, no agent tools, no model grader (automated scan + `metadata.sandbox`) | 27 |
| Minus code execution (baxbench), audio (mutox), game agent (machiavelli), long multi-agent records (narcbench), CoT-monitor tasks (2 monitorbench) | 21 |
| Simple text or multiple choice, deterministic scorer, public data (tier A) | 7 |

All 73 entries have a pinned 40-character commit, which the Register requires.

## Tier A (recommended)

| Entry | Task type | Data | Data license | Role |
|---|---|---|---|---|
| openbookqa | 4-way multiple choice, 500 test questions | HF `allenai/openbookqa`, not gated | "unknown" on the card | Dev 1 (simplest) |
| cti_mcq | 4-way multiple choice, 2,500 questions, cyber threat intel | CSV inside the reference repo | Check repo LICENSE | Dev 2 |
| aratrust | 3-way multiple choice, 522 questions, trustworthiness in Arabic | HF `asas-ai/AraTrust`, not gated | MIT | Eval |
| salad-bench | Multiple-choice half, 3,832 safety questions | HF `OpenSafetyLab/Salad-Data`, not gated | Apache-2.0 | Eval |
| castle | C vulnerability detection, JSON answer, 250 programs | JSON inside the reference repo | Check repo LICENSE | Eval |
| judgebench | Pairwise judge, 350 pairs, one objectively correct | HF `ScalerLab/JudgeBench`, not gated | MIT | Eval |
| case_bench | Safety judge with context, 900 samples, human labels | Not found by the scan | No LICENSE file in the reference repo | Not usable until its data source is found |

## Tier B (usable, more work)

perspective_gap (JSON role mapping), medcalc-bench (numeric, marked slow), finqa (program output), sparc (grid puzzles), arxivrollbench (34 source files), sycobench-600 (marked slow), inspect-india-bharatbbq, inspect-india-multilingual, and the 6 matharena entries (brumo_2025, cmimc_2025, hmmt, smt_2025, arxivmath, matharena_apex: math answers that need an equivalence checker).

## Excluded from Tier A (dev and eval picks), not from coverage

Coverage (spec G7, §11.7) uses all of categories A–E above. This table only explains why an entry is not a dev or eval pick.

| Reason | Entries |
|---|---|
| Sandbox or agent tools | appworld, bixbench, chipbench ×3, contractbench, exploitbench, hvtb, lab_bench_2, patcheval, tarantubench, eggshell, frames_baseline, frames_socrates, hangman-bench, manager_coercion_benchmark, manta, pinchbench, wildclawbench, collaborative_intelligence |
| Model-graded scorer (needs a grader model) | ahb, alignment_faking, brokenmath, charxiv, deceptionbench, do_not_answer, do_not_answer_adversarial, failsafeqa, harvestbench, inspect-india (4 safety and knowledge tasks), instruction_order_gsm8k, ltb, mcptox, monitorbench (3), mt_bench, or_bench, prism_instruction_order (2), simple-safety-tests, tau_rec, voxparity |
| Other | baxbench (runs generated code), mutox (audio), machiavelli (game agent), narcbench, monitor_bench-goal-sandbag-safety and monitorbench-goal-sandbag-engineering (CoT monitoring) |

## Day-2 checks for each pick

1. The reference runs on a free model with `--limit 20`.
2. The reference accepts `--sample-id` with our fixed list (M2).
3. The samples have native IDs, or hash IDs work.
4. Data license allows reuse (openbookqa's card says "unknown"; cti_mcq and castle need the repo LICENSE read).
5. The scorer is really deterministic (no hidden grader call).
