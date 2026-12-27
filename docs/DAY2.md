# Day 2 (W1): Register static pass, Scout, Prefetch, Classify

Branch `day2`. Tests: `.venv/bin/python -m pytest tests -q -m "not network"` -> 19 passed; `-m network` (cti_mcq prefetch) -> 1 passed.

## What works

| Piece | Where | Proven on |
|---|---|---|
| `pec check-register` | `src/pec/register.py`, `src/pec/cli.py` | all 73 live entries (about 50 s); writes `entries.yaml`, `register_checks` rows (reference_status NULL), `docs/register_static.md` (+ `.json`) |
| Scout | `src/pec/nodes/scout.py`, `pec scout runs/<id> <entry>` | openbookqa, cti_mcq; writes `scout.json` + `scout_extra.json` (hints for Prefetch). License is recorded only, never stops a run |
| Prefetch | `src/pec/nodes/prefetch.py`, `pec prefetch runs/<id>` | openbookqa: HF `allenai/openbookqa@388097ea…`, config main, split test, 500 rows, native ids, **reloaded in a fresh process with HF_HUB_OFFLINE=1 (offline_ok true)**. cti_mcq: TSV from `maveryn/cti-bench` at the pinned revision, 2500 rows, no id column, so sha1 ids. 20 ids per run in `prefetch.json` and `sample_ids` rows |
| Classify | `src/pec/nodes/classify.py`, `pec classify runs/<id>` | signal table of SPEC §11.8; works with sample only, spec only, or both; ranked fallback; tie hook `tiebreak(evidence, tied) -> category` (tests use a scripted fake; no model is wired in) |
| Informational compare + label sheet | `src/pec/nodes/classify_eval.py`, `pec classify-all` | `docs/classify_vs_scan.md`, `docs/classify_label_sheet.md` |

Offline cache use: `HF_HUB_OFFLINE=1 HF_HUB_CACHE=<run>/data/hub HF_DATASETS_CACHE=<run>/data/datasets`, loaders keep `revision=`. Exact values are in `prefetch_extra.json`. Files from a repo or URL are in `<run>/data/files/`. `prefetch_sample.json` holds the first 20 rows, which Classify reads.

Sample ids: if a known id column exists on every row, is unique and has no comma, ids are native; otherwise sha1 of the input text. The fixed list is the 20 ids with the smallest sha1(id). Note for W3: hash ids are ours; a reference that only knows its own native ids cannot take them via `--sample-id` (M2 then records "not available").

## Measured: static pass (73 entries, 2026-12-27)

63 of 73 pass. By scan category (REGISTER_CANDIDATES.md, planning only):

| Cat | Entries | Pass | Fail |
|---|---|---|---|
| A | 25 | 24 | 1 |
| B | 24 | 23 | 1 |
| C | 6 | 5 | 1 |
| D | 1 | 1 | 0 |
| E | 2 | 2 | 0 |
| F | 15 | 8 | 7 |

By reason code (an entry can carry two): data_not_found 7, no_arxiv 3, data_gated 1, data_unresolved 1. Notes that do not fail an entry: license_missing 12, license_unknown 1. Grader choice: none 43, model_role 12, hard_coded 18 (`default_model`, i.e. graded by the model under test, matched 0 entries). Failing entries and codes: see `docs/register_static.md`. License here is the HF card license, else the reference repo LICENSE (shown as `repo:<spdx>`).

The static pass is regex-based reading of the reference source. Known weakness: `data_not_found` (appworld, contractbench, exploitbench, hangman-bench, harvestbench, pinchbench, wildclawbench) may be entries that generate or bundle data in ways the regexes miss; mostly category F or agent tasks. `data_unresolved` (arxivrollbench) builds the HF id at runtime. `no_arxiv` is real (eval.yaml has none: hangman-bench, pinchbench, tarantubench). Reachability of repo files is by tree listing; the cti_mcq repo file guess was superseded by its real URL, which shows "file in repo" detection can guess wrong (marked `guess` in the hint).

## Classify vs scan categories (informational, NOT ground truth)

Dataset signals only (no spec.json exists, so no C/F/B-from-grader signal can fire): **27 of 55 entries that had a dataset sample agree with the scan category** (18 of 73 had no sample: repo-less, templated, unreachable or gated). Per scan category: A 20/21, B 5/20, C 0/5, D 1/1, E 1/2, F 0/6. About 12 of the 20 A matches had no signal at all and fell to the default A, so the A figure is inflated. As expected, B, C and F are invisible from dataset fields; they need the Reader's spec. `MARGIN = 2.0` is a placeholder: it is **not measured**, because the 73 scan categories are not ground truth and the margin needs spec.json signals.

## Accuracy check (SPEC §11.8)

Not done: hand labels need the owner. `docs/classify_label_sheet.md` has 20 entries (A5, B5, C3, D1, E2, F4 by scan category, picked by sha1 order, category hidden) with paper URL, dataset fields and one example row, and an empty "owner label" column. Classify correct/20 is therefore **unmeasured**.

## Not done, and why

- Reference pass (`--limit 10`): out of scope by instruction; `reference_status` stays NULL.
- Real model tie-break: only the hook exists.
- Classify on spec.json: code is tested with hand-made specs only; Reader does not exist yet.
- Prefetch for HF datasets downloads the chosen config and split only; datasets whose loader needs scripts or several splits were not tried beyond openbookqa.
- Only openbookqa and cti_mcq were prefetched end to end.
- `datasets` is imported by Prefetch but `pyproject.toml` (shared, frozen) does not list it; I installed it in the venv. Someone with ownership should add `datasets` and `huggingface_hub`.
- I added `pytest.ini` (registers the `network` marker), `src/pec/nodes/classify_eval.py` and `entries.yaml` (generated, committed).
