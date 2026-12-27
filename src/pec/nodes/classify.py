"""Classify (spec §11.8): category A-F from spec.json + the dataset sample. Code first.

It NEVER reads the reference source or REGISTER_CANDIDATES.md. Inputs:
  runs/<id>/prefetch_sample.json  (written by Prefetch: fields, feature types, first 20 rows)
  runs/<id>/spec.json             (optional: Reader may not have run yet)
Output: runs/<id>/category.json (contracts.CategoryDecision).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

from pec.contracts import Category, CategoryDecision

ORDER: list[Category] = ["A", "B", "C", "D", "E", "F"]   # prior order when points tie exactly
MARGIN = 2.0   # [MEASURE THIS] lead needed over the runner-up; 2.0 = one strong signal. See docs/DAY2.md.

IMG_NAME = re.compile(r"(^|_)(image|img|images|picture|figure|photo)s?($|_)", re.I)
AUD_NAME = re.compile(r"(^|_)(audio|speech|wav|sound)s?($|_)", re.I)
CHOICE_NAME = re.compile(r"^(choices?|options?|candidates|option [a-e]|option_[a-e]|[a-e])$", re.I)
TARGET_NAME = re.compile(r"^(answer|answerkey|answer_key|target|label|gt|solution|correct|correct_answer|output|response)$", re.I)
RUBRIC_NAME = re.compile(r"rubric|criteria|grading|judge_prompt", re.I)

TieBreak = Callable[[dict[str, float], list[Category]], Category]


def _strs(rows: list[dict], col: str) -> list[str]:
    return [v for r in rows if isinstance(v := r.get(col), str)]


def dataset_signals(sample: dict) -> dict[str, float]:
    fields: list[str] = sample.get("fields", [])
    types: dict[str, str] = sample.get("feature_types", {})
    rows: list[dict] = sample.get("rows", [])
    ev: dict[str, float] = {}

    def add(k: str, v: float):
        ev[k] = ev.get(k, 0) + v

    for f in fields:
        t = types.get(f, "")
        vals = _strs(rows, f)
        if t == "Image" or IMG_NAME.search(f) or any(re.search(r"\.(png|jpe?g|gif|webp)$", v, re.I) for v in vals):
            add("image_field->D", 3)
        if t == "Audio" or AUD_NAME.search(f) or any(re.search(r"\.(wav|mp3|flac|ogg)$", v, re.I) for v in vals):
            add("audio_field->E", 3)
    if any(CHOICE_NAME.match(f.strip()) for f in fields):
        add("choices_field->A", 2)
    for f in fields:
        if not TARGET_NAME.match(f):
            continue
        vals = _strs(rows, f)
        if not vals:
            continue
        if all(re.fullmatch(r"[A-Ea-e]", v.strip()) for v in vals):
            add("answer_letters->A", 1)
        avg_words = sum(len(v.split()) for v in vals) / len(vals)
        if avg_words <= 3:
            add("short_target->A", 1)
        elif avg_words >= 30:
            add("long_target->B", 2)
    if any(RUBRIC_NAME.search(f) for f in fields):
        add("rubric_field->B", 2)
    return ev


def spec_signals(spec: dict) -> dict[str, float]:
    ev: dict[str, float] = {}
    if spec.get("runs_code"):
        ev["spec_runs_code->F"] = 5
    if spec.get("tools_needed"):
        ev["spec_tools->C"] = 4
    if spec.get("model_graded") or spec.get("grader_prompt"):
        ev["spec_model_graded->B"] = 4
    if spec.get("input_type") == "image":
        ev["spec_input_image->D"] = 4
    elif spec.get("input_type") == "audio":
        ev["spec_input_audio->E"] = 4
    fmt = spec.get("answer_format")
    if fmt in ("choice", "direct") and not spec.get("model_graded"):
        ev["spec_answer_format->A"] = 1
    elif fmt == "rubric":
        ev["spec_rubric->B"] = 2
    return ev


def decide(evidence: dict[str, float], tiebreak: TieBreak | None = None) -> CategoryDecision:
    pts: dict[str, float] = {c: 0.0 for c in ORDER}
    for k, v in evidence.items():
        pts[k.rsplit("->", 1)[1]] += v
    ranked = sorted(ORDER, key=lambda c: (-pts[c], ORDER.index(c)))
    top, second = ranked[0], ranked[1]
    by_model = False
    cat = top
    if not (pts[top] - pts[second] >= MARGIN and pts[top] > 0):
        tied = [c for c in ranked if pts[top] - pts[c] < MARGIN][:2]
        if tiebreak is not None:
            choice = tiebreak(evidence, tied)
            if choice in tied:
                cat, by_model = choice, True
                ranked = [cat] + [c for c in ranked if c != cat]
    return CategoryDecision(category=cat, ranked=ranked, evidence=evidence, tie_broken_by_model=by_model)


def classify(sample: dict | None, spec: dict | None, tiebreak: TieBreak | None = None) -> CategoryDecision:
    ev = dataset_signals(sample) if sample else {}
    if spec:
        ev.update(spec_signals(spec))
    return decide(ev, tiebreak)


def run(run_dir: Path, tiebreak: TieBreak | None = None) -> CategoryDecision:
    sp = run_dir / "prefetch_sample.json"
    spec_p = run_dir / "spec.json"
    sample = json.loads(sp.read_text()) if sp.exists() else None
    spec = json.loads(spec_p.read_text()) if spec_p.exists() else None
    if sample is None and spec is None:
        raise FileNotFoundError(f"neither prefetch_sample.json nor spec.json in {run_dir}")
    out = classify(sample, spec, tiebreak)
    (run_dir / "category.json").write_text(json.dumps(out, indent=1))
    return out
