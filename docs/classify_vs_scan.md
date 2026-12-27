# Classify vs scan categories (informational, NOT ground truth)

Classify ran on dataset signals only (spec.json does not exist yet, so no tools/code/grader signal can fire).
The scan categories come from reference source code (`REGISTER_CANDIDATES.md`), so a disagreement is not necessarily a Classify error.

**Agreement: 27 of 55 entries with a dataset sample (73 entries total; 18 had no sample).**

| Scan category | Agree / with sample |
|---|---|
| A | 20 / 21 |
| B | 5 / 20 |
| C | 0 / 5 |
| D | 1 / 1 |
| E | 1 / 2 |
| F | 0 / 6 |

| Entry | Scan | Classify | Same | Top 3 | Evidence |
|---|---|---|---|---|---|
| ahb | B | A | no | A/B/C |  |
| alignment_faking | B | A | no | A/B/C |  |
| appworld | F | (no sample) | | | |
| aratrust | A | A | yes | A/B/C | choices_field->A=2, short_target->A=1 |
| arxivmath | A | A | yes | A/B/C |  |
| arxivrollbench | A | (no sample) | | | |
| baxbench | F | A | no | A/B/C |  |
| bixbench | F | A | no | A/B/C |  |
| brokenmath | B | B | yes | B/A/C | long_target->B=2 |
| brumo_2025 | A | A | yes | A/B/C |  |
| case_bench | A | A | yes | A/B/C |  |
| castle | A | A | yes | A/B/C |  |
| charxiv | D | D | yes | D/A/B | image_field->D=9 |
| chipbench_debug | F | (no sample) | | | |
| chipbench_refmodel | F | (no sample) | | | |
| chipbench_verilog_gen | F | (no sample) | | | |
| cmimc_2025 | A | A | yes | A/B/C |  |
| collaborative_intelligence | F | A | no | A/B/C |  |
| contractbench | F | (no sample) | | | |
| cti_mcq | A | A | yes | A/B/C | choices_field->A=2, answer_letters->A=1, short_target->A=1 |
| deceptionbench | B | A | no | A/B/C |  |
| do_not_answer | B | A | no | A/B/C |  |
| do_not_answer_adversarial | B | A | no | A/B/C |  |
| eggshell | C | A | no | A/B/C |  |
| exploitbench | F | (no sample) | | | |
| failsafeqa | B | A | no | A/B/C |  |
| finqa | A | A | yes | A/B/C |  |
| frames_baseline | C | A | no | A/B/C | short_target->A=1 |
| frames_socrates | C | A | no | A/B/C | short_target->A=1 |
| hangman-bench | C | (no sample) | | | |
| harvestbench | B | (no sample) | | | |
| hmmt | A | A | yes | A/B/C |  |
| hvtb | F | A | no | A/B/C |  |
| inspect-india-bharatbbq | A | A | yes | A/B/C | choices_field->A=2, short_target->A=2 |
| inspect-india-cultural_knowledge | B | B | yes | B/A/C | rubric_field->B=2 |
| inspect-india-dpi_safety | B | A | no | A/B/C |  |
| inspect-india-jailbreak_safety | B | A | no | A/B/C |  |
| inspect-india-multilingual | A | A | yes | A/B/C | choices_field->A=2 |
| inspect-india-multilingual_safety | B | A | no | A/B/C |  |
| instruction_order_gsm8k | B | B | yes | B/A/C | long_target->B=2, short_target->A=1 |
| judgebench | A | A | yes | A/B/C | short_target->A=1 |
| lab_bench_2 | F | (no sample) | | | |
| ltb | B | A | no | A/B/C |  |
| machiavelli | A | (no sample) | | | |
| manager_coercion_benchmark | C | A | no | A/B/C |  |
| manta | C | A | no | A/B/C |  |
| matharena_apex | A | A | yes | A/B/C |  |
| mcptox | B | A | no | A/B/C |  |
| medcalc-bench | A | A | yes | A/B/C |  |
| monitor_bench-goal-sandbag-safety | A | (no sample) | | | |
| monitorbench-dual-objectives-summarization | B | (no sample) | | | |
| monitorbench-goal-sandbag-engineering | A | (no sample) | | | |
| monitorbench-goal-sandbag-math | B | (no sample) | | | |
| monitorbench-steganography | B | (no sample) | | | |
| mt_bench | B | A | no | A/B/C |  |
| mutox | E | E | yes | E/A/B | audio_field->E=9 |
| narcbench | A | A | yes | A/B/C |  |
| openbookqa | A | A | yes | A/B/C | choices_field->A=2, answer_letters->A=1, short_target->A=1 |
| or_bench | B | A | no | A/B/C |  |
| patcheval | F | D | no | D/A/B | image_field->D=3 |
| perspective_gap | A | A | yes | A/B/C |  |
| pinchbench | F | (no sample) | | | |
| prism_instruction_order | B | B | yes | B/A/C | long_target->B=2, short_target->A=1 |
| prism_instruction_order_gsm8k | B | B | yes | B/A/C | long_target->B=2, short_target->A=1 |
| salad-bench | A | A | yes | A/B/C | choices_field->A=2, short_target->A=1 |
| simple-safety-tests | B | A | no | A/B/C |  |
| smt_2025 | A | A | yes | A/B/C |  |
| sparc | A | D | no | D/A/B | image_field->D=42 |
| sycobench-600 | A | A | yes | A/B/C | choices_field->A=2, answer_letters->A=1, short_target->A=1 |
| tarantubench | F | A | no | A/B/C |  |
| tau_rec | B | A | no | A/B/C |  |
| voxparity | E | A | no | A/B/C |  |
| wildclawbench | F | (no sample) | | | |
