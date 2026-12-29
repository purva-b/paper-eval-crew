"""Prefetch (spec §6.1): dataset at a pinned revision -> runs/<id>/data as an offline HF cache,
plus the fixed sample-ID list (native id, or sha1 of the input text).

Offline use: HF_HUB_OFFLINE=1 HF_HUB_CACHE=<data>/hub HF_DATASETS_CACHE=<data>/datasets
(``cache_env`` below). Files from the reference repo or a URL go to <data>/files/.
Code only, no model.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx

from pec.contracts import Prefetch
from pec.store import connect

SAMPLE_N = 20
ID_COLUMNS = ("id", "ID", "Id", "question_id", "qid", "uid", "sample_id", "idx", "index", "_id", "example_id")
INPUT_COLUMNS = ("question", "question_stem", "prompt", "input", "query", "instruction", "text", "problem",
                 "Question", "Prompt", "Input", "goal", "task", "statement", "sentence", "content")


def cache_env(data_dir: Path) -> dict[str, str]:
    return {"HF_HUB_CACHE": str(data_dir / "hub"), "HF_DATASETS_CACHE": str(data_dir / "datasets")}


def sha1_text(x: Any) -> str:
    return hashlib.sha1(str(x).encode("utf-8")).hexdigest()


def input_text(row: dict) -> str:
    for c in INPUT_COLUMNS:
        if isinstance(row.get(c), str) and row[c]:
            return row[c]
    for v in row.values():
        if isinstance(v, str) and v:
            return v
    return json.dumps(row, sort_keys=True, default=str)


def id_rule(rows: list[dict]) -> dict:
    """The exact rule build_ids used, written so the Builder can copy it into the eval (M2/M9 need equal ids)."""
    for col in ID_COLUMNS:
        if rows and all(col in r and r[col] not in (None, "") for r in rows):
            ids = [str(r[col]) for r in rows]
            if len(set(ids)) == len(ids) and not any("," in i for i in ids):
                return {"kind": "native", "column": col, "code": f"id=str(record[{col!r}])"}
            break
    row = rows[0] if rows else {}
    col = next((c for c in INPUT_COLUMNS if isinstance(row.get(c), str) and row[c]), None) \
        or next((k for k, v in row.items() if isinstance(v, str) and v), None)
    if col is None:
        return {"kind": "sha1_json", "code": "id=hashlib.sha1(json.dumps(record, sort_keys=True, default=str).encode('utf-8')).hexdigest()"}
    return {"kind": "sha1", "column": col,
            "code": f"id=hashlib.sha1(str(record[{col!r}]).encode('utf-8')).hexdigest()  # import hashlib"}


def build_ids(rows: list[dict]) -> tuple[list[str], str]:
    """All sample ids for the dataset and where they came from ('native' | 'content_hash').

    Native ids are used only when a known id column exists on every row, all values are
    unique and none contains a comma (a comma breaks ``--sample-id a,b,c``)."""
    for col in ID_COLUMNS:
        if rows and all(col in r and r[col] not in (None, "") for r in rows):
            ids = [str(r[col]) for r in rows]
            if len(set(ids)) == len(ids) and not any("," in i for i in ids):
                return ids, "native"
            break
    return [sha1_text(input_text(r)) for r in rows], "content_hash"


def pick_fixed(ids: list[str], n: int = SAMPLE_N) -> list[str]:
    """Deterministic spread: the n ids with the smallest sha1(id)."""
    return sorted(ids, key=sha1_text)[:n]


def _jsonable(v: Any, limit: int = 2000) -> Any:
    if isinstance(v, (int, float, bool)) or v is None:
        return v
    if isinstance(v, str):
        return v[:limit]
    if isinstance(v, (list, tuple)):
        return [_jsonable(x, limit) for x in v[:50]]
    if isinstance(v, dict):
        return {str(k): _jsonable(x, limit) for k, x in list(v.items())[:50]}
    return f"<{type(v).__name__}>"


def parse_rows(name: str, data: bytes) -> list[dict]:
    low = name.lower()
    text = data.decode("utf-8-sig", errors="replace")
    if low.endswith((".csv", ".tsv")):
        return list(csv.DictReader(io.StringIO(text), delimiter="\t" if low.endswith(".tsv") else ","))
    if low.endswith(".jsonl"):
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    obj = json.loads(text)
    if isinstance(obj, dict):
        for v in obj.values():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                return v
        return [dict(id=k, **(v if isinstance(v, dict) else {"value": v})) for k, v in obj.items()]
    return obj


def _fetch_file(extra: dict, ref: str, data_dir: Path) -> tuple[Path, list[dict]]:
    if ref.startswith("repo:"):
        path = ref[5:]
        url = f"https://raw.githubusercontent.com/{extra['repo']}/{extra['commit']}/{path}"
    else:
        url = ref[4:]
        path = url.rsplit("/", 1)[-1]
    r = httpx.get(url, timeout=120, follow_redirects=True)
    r.raise_for_status()
    dest = data_dir / "files" / path
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(r.content)
    return dest, parse_rows(path, r.content)


def _load_hf(ref: str, hint: dict, data_dir: Path) -> tuple[list[dict], dict, dict]:
    os.environ.update(cache_env(data_dir))
    import datasets
    ident, _, rev = ref[3:].partition("@")
    rev = rev or None
    config = hint.get("name")
    names = datasets.get_dataset_config_names(ident, revision=rev)
    if config not in names:  # no name, or the source's name is not a config here (often a subset or task name)
        config = (next((n for n in ("all", "main", "default") if n in names), names[0])) if len(names) > 1 else None
    splits = datasets.get_dataset_split_names(ident, config, revision=rev)
    split = hint.get("split") if hint.get("split") in splits else ("test" if "test" in splits else splits[0])
    ds = datasets.load_dataset(ident, config, split=split, revision=rev)
    types = {k: type(v).__name__ for k, v in ds.features.items()}
    return [dict(r) for r in ds], types, {"config": config, "split": split, "revision": rev, "hf_id": ident}


def verify_offline(ref: str, load: dict, data_dir: Path) -> bool:
    """Reload the dataset in a fresh process with HF_HUB_OFFLINE=1 and the cache env."""
    code = ("import datasets,sys;"
            f"ds=datasets.load_dataset({load['hf_id']!r},{load['config']!r},split={load['split']!r},revision={load['revision']!r});"
            "print(len(ds))")
    env = {**os.environ, **cache_env(data_dir), "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300)
    return p.returncode == 0


def run(run_dir: Path, run_id: str | None = None, db_path: str | None = None) -> Prefetch:
    scout = json.loads((run_dir / "scout.json").read_text())
    extra = json.loads((run_dir / "scout_extra.json").read_text())
    ref = scout.get("dataset_ref")
    if not ref:
        raise RuntimeError(f"no dataset_ref for {scout['entry']}: {scout.get('reason')}")
    data_dir = (run_dir / "data").resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    detail: dict = {"ref": ref}
    if ref.startswith("hf:"):
        rows, types, load = _load_hf(ref, extra.get("hint", {}), data_dir)
        detail.update(load)
        detail["offline_ok"] = verify_offline(ref, load, data_dir)
        detail["env"] = {**cache_env(data_dir), "HF_HUB_OFFLINE": "1"}
    else:
        dest, rows = _fetch_file(extra, ref, data_dir)
        types = {}
        detail["file"] = str(dest)
    ids, source = build_ids(rows)
    fixed = pick_fixed(ids)
    first = rows[:20]
    fields = list(first[0].keys()) if first else []
    out = Prefetch(data_dir=str(data_dir), sample_ids=fixed, id_source=source, fields=fields)
    detail.update(rows=len(rows), feature_types=types, id_source=source)
    (run_dir / "prefetch.json").write_text(json.dumps({**out, "id_rule": id_rule(rows)}, indent=1))
    (run_dir / "prefetch_extra.json").write_text(json.dumps(detail, indent=1))
    (run_dir / "prefetch_sample.json").write_text(json.dumps(
        {"fields": fields, "feature_types": types, "rows": [_jsonable(r) for r in first]}, indent=1))
    if db_path:
        db = connect(db_path)
        rid = run_id or run_dir.name
        for sid in fixed:
            db.execute("INSERT OR REPLACE INTO sample_ids (run_id, sample_id, source) VALUES (?,?,?)", (rid, sid, source))
    return out
