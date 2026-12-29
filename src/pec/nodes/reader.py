"""Reader node (spec §6.1): paper PDF -> spec.json + plan.json.

Text comes from `pdfplumber`, per page. Reported scores come from two
independent passes over the same PDF: a text pass (page text) and a table pass
(only `pdfplumber` table cells). Each pass asks the model for strict JSON and
every item is validated in code: the value must occur in its snippet and the
snippet must occur on the cited page. Score check (scorecheck.py) then decides
which scores are `verified`.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import pdfplumber
from langchain_core.messages import HumanMessage, SystemMessage

from pec.contracts import ReportedScore, Spec

MAX_SCORE_PAGES = 5  # model calls per pass are bounded by this
SPEC_CONTEXT_CHARS = 7000

ANSWER_FORMATS = ("direct", "choice", "free_text", "rubric")
INPUT_TYPES = ("text", "image", "audio")

SPEC_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "input_type", "answer_format", "scoring_rule", "model_graded", "grader_prompt",
        "tools_needed", "runs_code", "empty_answer_ok", "missing_details",
    ],
    "properties": {
        "input_type": {"type": "string", "enum": list(INPUT_TYPES)},
        "answer_format": {"type": "string", "enum": list(ANSWER_FORMATS)},
        "scoring_rule": {"type": "string"},
        "model_graded": {"type": "boolean"},
        "grader_prompt": {"type": ["string", "null"]},
        "tools_needed": {"type": "array", "items": {"type": "string"}},
        "runs_code": {"type": "boolean"},
        "empty_answer_ok": {"type": "boolean"},
        "missing_details": {"type": "array", "items": {"type": "string"}},
    },
}

SCORES_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["scores"],
    "properties": {
        "scores": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["task", "model", "value", "snippet"],
                "properties": {
                    "task": {"type": "string"},
                    "model": {"type": "string"},
                    "value": {"type": "number"},
                    "snippet": {"type": "string"},
                },
            },
        }
    },
}


class ReaderError(RuntimeError):
    pass


# ---------------------------------------------------------------- PDF text


def read_pages(pdf_path: str | Path) -> tuple[list[str], list[list[list[list[str]]]]]:
    """Per-page text and per-page tables (rows of cell strings). Page n is index n-1."""
    texts: list[str] = []
    tables: list[list[list[list[str]]]] = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages:
            # x_tolerance 1.5 keeps the spaces that the 3.0 default drops in two-column PDFs.
            texts.append(page.extract_text(x_tolerance=1.5) or "")
            tables.append(
                [[[(c or "") for c in row] for row in t] for t in page.extract_tables()]
            )
    return texts, tables


def _flat(s: str) -> str:
    return re.sub(r"\s+", "", s).lower()


def _table_text(tables: list[list[list[str]]]) -> str:
    out = []
    for ti, t in enumerate(tables, 1):
        out.append(f"[table {ti}]")
        for row in t:
            out.append(" | ".join(c for c in row))
    return "\n".join(out)


def _number_density(s: str) -> int:
    return len(re.findall(r"\b\d{1,3}\.\d\b", s))


# ---------------------------------------------------------------- model calls


def _bind_json(llm: Any, name: str, schema: dict[str, Any]) -> Any:
    return llm.bind(
        response_format={
            "type": "json_schema",
            "json_schema": {"name": name, "schema": schema, "strict": True},
        }
    )


def _parse_json(text: str) -> Any:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1).strip()
    return json.loads(text)


def _ask_json(llm: Any, name: str, schema: dict[str, Any], system: str, user: str,
              validate: Any, retries: int = 1) -> Any:
    """One strict-JSON call, validated in code; on a bad reply, one repair retry."""
    bound = _bind_json(llm, name, schema)
    msgs: list[Any] = [SystemMessage(content=system), HumanMessage(content=user)]
    err = ""
    for _ in range(retries + 1):
        try:
            reply = bound.invoke(msgs)
        except Exception as e:  # the reply hit max_tokens (often a repeat loop): ask again, shorter
            if type(e).__name__ != "LengthFinishReasonError":
                raise
            err = "reply was cut off at the length limit"
            msgs = msgs[:2] + [HumanMessage(content="Your last reply was too long and was cut off. Reply again with "
                                                    "valid JSON only, at most 25 items, short strings, no repetition.")]
            continue
        try:
            return validate(_parse_json(str(reply.content)))
        except (ValueError, KeyError, TypeError) as e:
            err = f"{type(e).__name__}: {e}"
            msgs += [reply, HumanMessage(content=f"Invalid reply ({err}). Reply again with valid JSON only.")]
    raise ReaderError(f"model reply for {name} stayed invalid: {err}")


def validate_spec_fields(d: Any) -> dict[str, Any]:
    if not isinstance(d, dict):
        raise ValueError("not an object")
    req = SPEC_SCHEMA["required"]
    missing = [k for k in req if k not in d]
    if missing:
        raise ValueError(f"missing keys {missing}")
    if d["input_type"] not in INPUT_TYPES:
        raise ValueError(f"input_type {d['input_type']!r}")
    if d["answer_format"] not in ANSWER_FORMATS:
        raise ValueError(f"answer_format {d['answer_format']!r}")
    for k in ("model_graded", "runs_code", "empty_answer_ok"):
        if not isinstance(d[k], bool):
            raise ValueError(f"{k} must be boolean")
    if not isinstance(d["scoring_rule"], str) or not d["scoring_rule"].strip():
        raise ValueError("scoring_rule must be a non-empty string")
    for k in ("tools_needed", "missing_details"):
        if not isinstance(d[k], list) or not all(isinstance(x, str) for x in d[k]):
            raise ValueError(f"{k} must be a list of strings")
    if d["grader_prompt"] is not None and not isinstance(d["grader_prompt"], str):
        raise ValueError("grader_prompt must be string or null")
    if d["model_graded"] and not d["grader_prompt"]:
        d["missing_details"] = [*d["missing_details"], "grader_prompt not found in the paper"]
    if not d["model_graded"]:
        d["grader_prompt"] = None
    return {k: d[k] for k in req}


def _num_forms(v: float) -> list[str]:
    forms = {f"{v:g}", f"{v:.1f}", f"{v:.2f}", repr(v)}
    if abs(v) < 1:
        forms.add(f"{v * 100:g}")
    return [f for f in forms if f]


def snippet_has_number(snippet: str, value: float) -> bool:
    """True when `value` appears in `snippet` as its own number (not inside a longer one)."""
    for f in _num_forms(value):
        if re.search(rf"(?<![\d.]){re.escape(f)}(?![\d]|\.\d)", snippet):
            return True
    return False


def _scores_validator(page_text: str, page: int, pass_name: str):
    flat_page = _flat(page_text)

    def validate(d: Any) -> list[ReportedScore]:
        if not isinstance(d, dict) or not isinstance(d.get("scores"), list):
            raise ValueError("expected {'scores': [...]}")
        out: list[ReportedScore] = []
        for s in d["scores"]:
            if not isinstance(s, dict):
                raise ValueError("score item is not an object")
            task, model, snip = s["task"], s["model"], s["snippet"]
            value = float(s["value"])
            if not (isinstance(task, str) and isinstance(model, str) and isinstance(snip, str)):
                raise ValueError("task/model/snippet must be strings")
            # Drop items the paper does not support; do not fail the whole page.
            if not snippet_has_number(snip, value):
                continue
            if _flat(snip) not in flat_page:
                continue
            out.append(
                ReportedScore(task=task, model=model, value=value, page=page,
                              snippet=snip, passes=[pass_name], verified=False)  # type: ignore[typeddict-item]
            )
        return out

    return validate


SCORES_SYSTEM = (
    "You extract benchmark scores that a paper REPORTS, from the text given. "
    "Reply with JSON only: {\"scores\": [{\"task\": ..., \"model\": ..., \"value\": <number>, \"snippet\": ...}]}. "
    "`model` is the system or solver the score belongs to. `value` is the number exactly as printed. "
    "`snippet` is copied VERBATIM from the text (one line or sentence) and must contain the number. "
    "A row with several score columns (for example Dev and Test) gives one item per column; put the column name in `task`. "
    "Skip numbers that are not scores (counts, sizes, years, percentages of facts). If none, return {\"scores\": []}."
)


def _score_pass(llm: Any, pass_name: str, page_texts: dict[int, str], task_name: str) -> list[ReportedScore]:
    found: list[ReportedScore] = []
    for page, text in page_texts.items():
        user = f"Task of interest: {task_name}\nPage {page} ({pass_name} pass):\n{text[:6000]}"
        found += _ask_json(llm, "scores", SCORES_SCHEMA, SCORES_SYSTEM, user,
                           _scores_validator(page_text=text, page=page,
                                             pass_name=pass_name))
    return found


def text_pass(llm: Any, texts: list[str], task_name: str) -> list[ReportedScore]:
    cand = sorted(range(len(texts)), key=lambda i: -_number_density(texts[i]))[:MAX_SCORE_PAGES]
    cand = [i for i in sorted(cand) if _number_density(texts[i]) >= 3]
    return _score_pass(llm, "text", {i + 1: texts[i] for i in cand}, task_name)


def table_pass(llm: Any, tables: list[list[list[list[str]]]], task_name: str) -> list[ReportedScore]:
    pages = {i + 1: _table_text(t) for i, t in enumerate(tables) if t and _number_density(_table_text(t)) >= 3}
    pages = dict(sorted(pages.items(), key=lambda kv: -_number_density(kv[1]))[:MAX_SCORE_PAGES])
    return _score_pass(llm, "table", dict(sorted(pages.items())), task_name)


# ---------------------------------------------------------------- merge


def _norm_name(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def merge_scores(a: list[ReportedScore], b: list[ReportedScore]) -> list[ReportedScore]:
    """Union of two passes. Same page + same value + compatible solver name = one score with both passes."""
    merged: list[ReportedScore] = [dict(s) for s in a]  # type: ignore[misc]
    for s in b:
        for m in merged:
            na, nb = _norm_name(m["model"]), _norm_name(s["model"])
            if (m["page"] == s["page"] and abs(m["value"] - s["value"]) < 1e-9
                    and (not na or not nb or na in nb or nb in na)):
                m["passes"] = sorted({*m["passes"], *s["passes"]})  # type: ignore[typeddict-item]
                break
        else:
            merged.append(dict(s))  # type: ignore[arg-type]
    return merged  # type: ignore[return-value]


# ---------------------------------------------------------------- plan


def build_plan(entry: str, category: str, answer_format: str) -> dict[str, Any]:
    """plan.json: files the Builder must produce, in order. Day 3 covers category A only."""
    pkg = entry.replace("-", "_")
    files = [
        {"path": f"src/{pkg}/eval.yaml", "purpose": "title, description, version, task list"},
        {"path": f"src/{pkg}/{pkg}.py", "purpose": "dataset loader (pinned revision, explicit ids), @task, scorer"},
        {"path": f"tests/test_{pkg}.py", "purpose": "record_to_sample and scorer tests that need no network"},
        {"path": "README.md", "purpose": "what the eval measures and how to run it"},
    ]
    return {"entry": entry, "category": category, "answer_format": answer_format, "template": category,
            "files": files, "order": [f["path"] for f in files]}


# ---------------------------------------------------------------- node


SPEC_SYSTEM = (
    "You read the start of a benchmark paper and describe the ONE task to rebuild as an evaluation. "
    "Reply with JSON only, matching the schema. answer_format: 'choice' when the solver picks one of several listed answer options (multiple choice, even if the options are answered by a letter), 'direct' for a short "
    "exact answer, 'free_text' for long text, 'rubric' when a rubric or grader scores it. model_graded is true only "
    "if a language model scores the answers. empty_answer_ok is true only for refusal-target safety evals. "
    "List anything a builder would need that the paper does not say in missing_details."
)


def run_reader(
    pdf_path: str | Path,
    *,
    entry: str,
    task_name: str,
    llm: Any,
    out_dir: str | Path,
    category: str = "A",
) -> Spec:
    """Read the paper and write `spec.json` and `plan.json` into `out_dir` (atomic rename)."""
    texts, tables = read_pages(pdf_path)
    if not any(texts):
        raise ReaderError("no text extracted from the PDF (scanned paper?)")
    context = "\n\n".join(f"--- page {i + 1} ---\n{t}" for i, t in enumerate(texts[:3]))[:SPEC_CONTEXT_CHARS]
    fields = _ask_json(llm, "spec", SPEC_SCHEMA, SPEC_SYSTEM,
                       f"Entry: {entry}\nTask: {task_name}\n\n{context}", validate_spec_fields)
    t_scores = text_pass(llm, texts, task_name)
    b_scores = table_pass(llm, tables, task_name)
    scores = merge_scores(t_scores, b_scores)
    spec = Spec(entry=entry, task_name=task_name, reported_scores=scores, **fields)  # type: ignore[typeddict-item]
    plan = build_plan(entry, category, spec["answer_format"])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "spec.json", spec)
    _write_json(out / "plan.json", plan)
    return spec


def _write_json(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
