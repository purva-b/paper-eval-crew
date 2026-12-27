"""Informational checks for Classify (spec §11.8 accuracy check). Not part of a run.

``compare_all``: Classify (dataset signals only, no spec.json) vs the REGISTER_CANDIDATES.md scan
categories for every entry. The scan comes from reference source, so this is NOT ground truth.
``label_sheet``: 20 entries for the owner to label by hand from paper + dataset.
Samples come from the HF datasets-server (first rows) or the head of the dataset file: no download of full data.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from pec.nodes import classify, prefetch

N_ROWS = 20


def light_sample(res: dict, entry: dict) -> dict | None:
    ref = res.get("dataset_ref")
    if not ref:
        return None
    try:
        if ref.startswith("hf:"):
            ident = ref[3:]
            hint = res.get("dataset_hint", {})
            sp = httpx.get("https://datasets-server.huggingface.co/splits", params={"dataset": ident}, timeout=60).json().get("splits", [])
            if not sp:
                return None
            cfgs = [s for s in sp if s["config"] == hint.get("name")] or [s for s in sp if s["config"] in ("main", "default")] or sp
            pick = next((s for s in cfgs if s["split"] == hint.get("split")), None) or next((s for s in cfgs if s["split"] == "test"), cfgs[0])
            j = httpx.get("https://datasets-server.huggingface.co/first-rows", timeout=60,
                          params={"dataset": ident, "config": pick["config"], "split": pick["split"]}).json()
            feats = {f["name"]: f["type"].get("_type", "") if isinstance(f["type"], dict) else "" for f in j["features"]}
            types = {k: ("Image" if v == "Image" else "Audio" if v == "Audio" else v) for k, v in feats.items()}
            rows = [r["row"] for r in j["rows"][:N_ROWS]]
            return {"fields": list(feats), "feature_types": types, "rows": [prefetch._jsonable(r) for r in rows]}
        if ref.startswith("repo:"):
            repo = re.sub(r"^https?://github\.com/", "", entry["repo_url"]).removesuffix(".git")
            url = f"https://raw.githubusercontent.com/{repo}/{entry['commit']}/{ref[5:]}"
            name = ref[5:]
        else:
            url = ref[4:]
            name = url
        if "{" in url:
            return None
        r = httpx.get(url, timeout=120, follow_redirects=True)
        r.raise_for_status()
        rows = prefetch.parse_rows(name, r.content)
        first = rows[:N_ROWS]
        return {"fields": list(first[0].keys()) if first else [], "feature_types": {}, "rows": [prefetch._jsonable(x) for x in first]}
    except Exception:
        return None


def collect(results: list[dict], entries: dict[str, dict]) -> dict[str, dict | None]:
    with ThreadPoolExecutor(6) as ex:
        samples = list(ex.map(lambda r: light_sample(r, entries[r["entry"]]), results))
    return {r["entry"]: s for r, s in zip(results, samples)}


def compare_markdown(results: list[dict], samples: dict[str, dict | None]) -> tuple[str, dict]:
    rows, agree, with_sample = [], 0, 0
    for r in results:
        s = samples[r["entry"]]
        scan = r.get("scan_category")
        if s is None:
            rows.append(f"| {r['entry']} | {scan} | (no sample) | | | |")
            continue
        d = classify.classify(s, None)
        with_sample += 1
        ok = d["category"] == scan
        agree += ok
        ev = ", ".join(f"{k}={v:g}" for k, v in d["evidence"].items())
        rows.append(f"| {r['entry']} | {scan} | {d['category']} | {'yes' if ok else 'no'} | {'/'.join(d['ranked'][:3])} | {ev} |")
    by = {}
    for r in results:
        s = samples[r["entry"]]
        if s is None:
            continue
        c = by.setdefault(r.get("scan_category"), [0, 0])
        c[1] += 1
        c[0] += classify.classify(s, None)["category"] == r.get("scan_category")
    md = [
        "# Classify vs scan categories (informational, NOT ground truth)",
        "",
        "Classify ran on dataset signals only (spec.json does not exist yet, so no tools/code/grader signal can fire).",
        "The scan categories come from reference source code (`REGISTER_CANDIDATES.md`), so a disagreement is not necessarily a Classify error.",
        "",
        f"**Agreement: {agree} of {with_sample} entries with a dataset sample ({len(results)} entries total; "
        f"{len(results) - with_sample} had no sample).**",
        "",
        "| Scan category | Agree / with sample |", "|---|---|",
        *[f"| {k} | {v[0]} / {v[1]} |" for k, v in sorted(by.items(), key=lambda kv: str(kv[0]))],
        "",
        "| Entry | Scan | Classify | Same | Top 3 | Evidence |", "|---|---|---|---|---|---|",
        *rows, "",
    ]
    return "\n".join(md), {"agree": agree, "with_sample": with_sample, "total": len(results), "by_scan_category": by}


QUOTA = {"A": 5, "B": 5, "C": 3, "D": 1, "E": 2, "F": 4}


def label_sheet(results: list[dict], samples: dict[str, dict | None], entries: dict[str, dict]) -> str:
    chosen: list[dict] = []
    for cat, n in QUOTA.items():
        pool = [r for r in results if r.get("scan_category") == cat and samples.get(r["entry"])]
        pool.sort(key=lambda r: prefetch.sha1_text(r["entry"]))   # deterministic, not hand-picked
        chosen += pool[:n]
    chosen.sort(key=lambda r: prefetch.sha1_text("sheet" + r["entry"]))   # hide category order
    out = [
        "# Classify label sheet (owner fills the last column)",
        "",
        "Label each entry A-F from the **paper and dataset fields only** (do not open the reference source).",
        "Categories (SPEC §11.7): A text/multiple choice scored by code; B model-graded text; C agent with tools, no code execution; "
        "D image input; E audio input; F runs model-written code in a sandbox.",
        "The scan category is deliberately not shown. Nothing here is a label until the owner writes it.",
        "",
        "| # | Entry | Paper | Dataset fields | Example row (truncated) | Owner label |",
        "|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(chosen, 1):
        s = samples[r["entry"]]
        row = json.dumps(s["rows"][0], ensure_ascii=False)[:300].replace("|", "\\|").replace("\n", " ") if s["rows"] else ""
        out.append(f"| {i} | {r['entry']} | {entries[r['entry']]['arxiv']} | {', '.join(s['fields'])} | {row} | |")
    return "\n".join(out) + "\n"
