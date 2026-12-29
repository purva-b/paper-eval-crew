"""Register static pass (spec §6.1 Scout, §11.7, §14 day 2).

Fetches every ``register/*/eval.yaml`` from UKGovernmentBEIS/inspect_evals, then
checks each entry WITHOUT running anything: data reachable, license recorded,
arXiv URL, pinned 40-char commit, and how the grader is chosen.

All network access goes through a ``Fetcher`` so unit tests can use a fake.
Reading the reference source here is allowed (it is the Register check and
Scout/Prefetch); Classify must never use it.
"""

from __future__ import annotations

import base64
import json
import re
import subprocess
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol
from urllib.parse import quote

import httpx
import yaml

from pec.contracts import Entry
from pec.store import connect

REGISTER_REPO = "UKGovernmentBEIS/inspect_evals"
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
# downloads that are tools or models, not the eval's dataset (monitor-bench fetches nltk punkt_tab)
NOT_DATA_URL = re.compile(r"nltk_data|punkt|tokenizer|/models?/|huggingface\.co/[^/]+/[^/]+/resolve", re.I)
DATA_EXT = (".csv", ".tsv", ".json", ".jsonl", ".parquet", ".arrow", ".txt")
MAX_PY_FILES = 40
MAX_FILE_BYTES = 80_000

# Reason codes. BLOCKING ones make static_status 'fail'; NOTES keep 'pass'.
BLOCKING = {
    "no_arxiv": "eval.yaml has no arXiv URL",
    "no_commit": "no pinned repository_commit",
    "bad_commit": "repository_commit is not 40 hex chars",
    "source_unreachable": "reference repo or commit cannot be read",
    "data_not_found": "no dataset reference found in the reference source",
    "data_unresolved": "an HF loader call exists but the dataset id is computed at runtime",
    "data_unreachable": "dataset reference found but HF/URL does not answer",
    "data_gated": "HF dataset is gated",
}
NOTES = {
    "license_missing": "no license found on the HF card or in the repo",
    "license_unknown": "license recorded as 'unknown'",
}


class Fetcher(Protocol):
    def register_dirs(self) -> list[str]: ...
    def register_yaml(self, name: str) -> str: ...
    def tree(self, repo: str, sha: str) -> list[str] | None: ...
    def text(self, repo: str, sha: str, path: str) -> str | None: ...
    def repo_license(self, repo: str) -> str | None: ...
    def hf_info(self, dataset_id: str) -> dict | None: ...
    def url_ok(self, url: str) -> bool: ...


class LiveFetcher:
    """gh api for GitHub, httpx for Hugging Face. No credentials are read here."""

    def _gh(self, args: list[str]) -> str | None:
        for _ in range(3):
            p = subprocess.run(["gh", "api", *args], capture_output=True, text=True, timeout=120)
            if p.returncode == 0:
                return p.stdout
        return None

    def register_dirs(self) -> list[str]:
        out = self._gh([f"repos/{REGISTER_REPO}/contents/register", "--jq", '.[]|select(.type=="dir")|.name'])
        return sorted((out or "").split())

    def register_yaml(self, name: str) -> str:
        out = self._gh([f"repos/{REGISTER_REPO}/contents/register/{name}/eval.yaml", "--jq", ".content"])
        if out is None:
            raise RuntimeError(f"cannot fetch eval.yaml for {name}")
        return base64.b64decode(out).decode()

    def tree(self, repo: str, sha: str) -> list[str] | None:
        out = self._gh([f"repos/{repo}/git/trees/{sha}?recursive=1", "--jq", "[.tree[]|select(.type==\"blob\")|.path]"])
        return json.loads(out) if out else None

    def text(self, repo: str, sha: str, path: str) -> str | None:
        out = self._gh([f"repos/{repo}/contents/{quote(path)}?ref={sha}", "-H", "Accept: application/vnd.github.raw"])
        return out

    def repo_license(self, repo: str) -> str | None:
        out = self._gh([f"repos/{repo}/license", "--jq", ".license.spdx_id"])
        return out.strip() if out and out.strip() else None

    def hf_info(self, dataset_id: str) -> dict | None:
        for _ in range(3):
            try:
                r = httpx.get(f"https://huggingface.co/api/datasets/{dataset_id}", timeout=30)
            except httpx.HTTPError:
                continue
            if r.status_code == 200:
                return r.json()
            if r.status_code in (401, 403, 404):
                return {"_status": r.status_code}
        return None

    def url_ok(self, url: str) -> bool:
        try:
            return httpx.head(url, timeout=30, follow_redirects=True).status_code < 400
        except httpx.HTTPError:
            return False


@dataclass
class StaticResult:
    entry: str
    scan_category: str | None = None
    static_status: str = "fail"
    reasons: list[str] = field(default_factory=list)   # blocking codes
    notes: list[str] = field(default_factory=list)     # non-blocking codes
    license: str | None = None
    arxiv: str | None = None
    grader_choice: str = "none"        # none | model_role | hard_coded | default_model
    dataset_ref: str | None = None     # "hf:<id>" | "repo:<path>" | "url:<url>"
    dataset_hint: dict = field(default_factory=dict)   # config / split / revision / path seen in source

    @property
    def reason(self) -> str:
        return ",".join(self.reasons or self.notes)


# ---------------------------------------------------------------- scan helpers

def parse_entry(name: str, raw: str) -> Entry | None:
    """eval.yaml text -> contracts.Entry (None when it cannot be parsed at all)."""
    d = yaml.safe_load(raw) or {}
    src = d.get("source") or {}
    tasks = d.get("tasks") or [{}]
    return Entry(
        entry=name,
        arxiv=d.get("arxiv") or None,
        task_name=str(tasks[0].get("name", name)),
        task_path=str(tasks[0].get("task_path", "")),
        repo_url=str(src.get("repository_url", "")),
        commit=str(src.get("repository_commit", "")),
    )


def repo_slug(repo_url: str) -> str:
    return re.sub(r"^https?://github\.com/", "", repo_url).removesuffix(".git").strip("/")


def load_scan_categories(md_path: str | Path) -> dict[str, str]:
    """Entry -> category letter from the table in REGISTER_CANDIDATES.md (planning only)."""
    out: dict[str, str] = {}
    for line in Path(md_path).read_text().splitlines():
        m = re.match(r"^\| ([A-F]) \|[^|]*\|\s*\d+ \|\s*(.*?)\s*\|$", line)
        if not m:
            continue
        for name in m.group(2).split(","):
            out[name.strip()] = m.group(1)
    return out


def _consts(src: str) -> dict[str, str]:
    return {m.group(1): m.group(3) for m in re.finditer(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?::\s*\w+)?\s*=\s*([\"'])([^\"'\n]+)\2\s*(?:#.*)?$", src, re.M)}


_HF_CALLS = [
    re.compile(r"\bhf_hub_download\(\s*(?:repo_id\s*=\s*)?([\"']?)([A-Za-z0-9_./-]+)\1"),
    re.compile(r"\bhf_dataset\(\s*(?:path\s*=\s*)?([\"']?)([A-Za-z0-9_./-]+)\1"),
    re.compile(r"\bload_dataset\(\s*(?:path\s*=\s*)?([\"']?)([A-Za-z0-9_./-]+)\1"),
    re.compile(r"\b(?:snapshot_download|hf_hub_download)\([^)]*?repo_id\s*=\s*([\"']?)([A-Za-z0-9_./-]+)\1", re.S),
]


def join_literals(src: str) -> str:
    """Join implicit string concatenation across lines: "a" \n "b" -> "ab"."""
    return re.sub(r"([\"'])\s*\n\s*f?\1", "", src)


_ID_RE = re.compile(r"^[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*$")
_CONST_NAME = re.compile(r"DATASET|HF_REPO|REPO_ID|DATA_PATH|HF_PATH", re.I)


def _dict_ids(src: str) -> list[str]:
    """owner/name keys of dicts named *REVISION* / *DATASET* (e.g. HF_REVISIONS = {"org/ds": "sha"})."""
    out: list[str] = []
    for m in re.finditer(r"\b[A-Z_]*(?:REVISION|DATASET)[A-Z_]*\s*(?::[^=\n]+)?=\s*\{(.*?)\n\}", src, re.S):
        out += [k for k in re.findall(r"[\"']([^\"'\s]+)[\"']\s*:", m.group(1)) if _ID_RE.match(k)]
    return out


def find_hf_datasets(sources: list[str]) -> list[dict]:
    """HF dataset ids used by the source, in order, with config/split/revision hints."""
    found: list[dict] = []
    unresolved: list[bool] = []
    sources = [join_literals(x) for x in sources]
    consts: dict[str, str] = {}
    for s in sources:
        consts.update(_consts(s))
    local_loader = re.search(r"def load_dataset\b|from\s+(?!datasets\b)[\w.]+\s+import[^\n]*\bload_dataset\b", "\n".join(sources))
    for s in sources:
        for rx in _HF_CALLS:
            if local_loader and "load_dataset" in rx.pattern and "hf_dataset" not in rx.pattern:
                continue
            for m in rx.finditer(s):
                quoted, token = m.group(1), m.group(2)
                ident = token if quoted else consts.get(token)
                if not ident or (not _ID_RE.match(ident) and not quoted):
                    # variable passed through a parameter: use a dataset-like constant with an owner/name value
                    ident = next((v for k, v in consts.items() if _CONST_NAME.search(k) and _ID_RE.match(v)), None)
                if not ident:
                    ident = next(iter(_dict_ids(s)), None)
                if not ident:
                    unresolved.append(True)
                    continue
                if ident.endswith((".py", ".json", ".csv", ".jsonl")):
                    continue
                window = s[m.start(): m.start() + 600]
                hint = {"id": ident}
                for key in ("name", "split", "revision"):
                    km = re.search(rf"\b{key}\s*=\s*([\"'])([^\"']+)\1", window) or \
                        re.search(rf"\b{key}\s*=\s*([A-Za-z_]\w*)", window)
                    if km:
                        v = km.group(2) if km.lastindex == 2 else consts.get(km.group(1))
                        if v:
                            hint[key] = v
                if "revision" not in hint:
                    rv = next((v for k, v in consts.items() if "REVISION" in k.upper() and re.fullmatch(r"[0-9a-f]{40}", v)), None)
                    if rv:
                        hint["revision"] = rv
                if all(f["id"] != ident for f in found):
                    found.append(hint)
    for s in sources:  # direct huggingface.co/datasets/<id>/resolve/ URLs
        for m in re.finditer(r"huggingface\.co/datasets/([\w.-]+/[\w.-]+)/resolve/([\w.{}-]+)", s):
            if all(f["id"] != m.group(1) for f in found):
                found.append({"id": m.group(1), "revision": m.group(2)} if re.fullmatch(r"[0-9a-f]{40}", m.group(2)) else {"id": m.group(1)})
    if not found and unresolved:
        found.append({"id": "", "unresolved": True})
    return found


def find_grader(sources: list[str]) -> str:
    """none | model_role | hard_coded | default_model, from the source text."""
    text = "\n".join(sources)
    graded = re.search(r"model_graded_(qa|fact)|\bllm_judge|\bjudge_model|grader_model|\bget_model\(", text)
    if not graded:
        return "none"
    if re.search(r"role\s*=\s*[\"'](grader|judge)|model_role|\bmodel_roles?\b|\"grader\"|'grader'", text):
        return "model_role"
    if re.search(r"(?:get_model\(\s*|model\s*=\s*|model_name\s*=\s*)[\"'][a-z0-9_-]+/[^\"']+[\"']", text):
        return "hard_coded"
    if re.search(r"model_graded_(qa|fact)", text):
        return "default_model"
    return "hard_coded" if "get_model(" in text else "none"


def _data_files(tree: list[str], task_path: str) -> list[str]:
    cand = [p for p in tree if p.lower().endswith(DATA_EXT)
            and not re.search(r"(^|/)(tests?|docs?|\.github)/|(^|/)(requirements|package|tsconfig|pyproject)[^/]*$|\.lock$", p, re.I)
            and not p.lower().endswith(("readme.txt", "license.txt", "requirements.txt"))]
    pkg = task_path.split("/")[0] if "/" in task_path else ""
    cand.sort(key=lambda p: (not p.startswith(pkg + "/") if pkg else False, p.count("/"), p))
    return cand


def find_sources(f: Fetcher, repo: str, sha: str, task_path: str) -> tuple[list[str] | None, list[str]]:
    tree = f.tree(repo, sha)
    if tree is None:
        return None, []
    parts = task_path.split("/")
    pkg_dir = "/".join(parts[:2]) if len(parts) > 2 else (parts[0] if len(parts) == 2 else "")
    pys = [p for p in tree if p.endswith(".py") and (not pkg_dir or p.startswith(pkg_dir + "/") or p == task_path)]
    pys.sort(key=lambda p: (p != task_path, p.count("/"), p))
    texts = []
    for p in pys[:MAX_PY_FILES]:
        t = f.text(repo, sha, p)
        if t:
            texts.append(t[:MAX_FILE_BYTES])
    return tree, texts


def _repo_data_ref(tree: list[str], sources: list[str], task_path: str) -> tuple[str | None, dict]:
    """A dataset file inside the reference repo, or a raw URL the source downloads."""
    text = join_literals("\n".join(sources))
    for m in re.finditer(r"[\"'](https?://[^\"'\s]+\.(?:csv|tsv|json|jsonl|parquet))[\"']", text):
        if NOT_DATA_URL.search(m.group(1)):
            continue
        consts = {}
        for src in sources:
            consts.update(_consts(src))
        url = re.sub(r"\{(\w+)\}", lambda g: consts.get(g.group(1), g.group(0)), m.group(1))
        return f"url:{url}", {}
    for m in re.finditer(r"(?:csv_dataset|json_dataset|read_csv|read_json|open)\(\s*[^\"')]*[\"']([^\"']+\.(?:csv|tsv|json|jsonl|parquet))[\"']", text):
        base = m.group(1).split("/")[-1]
        for p in tree:
            if p.endswith("/" + base) or p == base:
                return f"repo:{p}", {"path": p}
    files = _data_files(tree, task_path)
    # prefer a file named in the task's own source (sources[0]), then one whose name has the task's folder words
    # (tasks/goal_sandbag/safety/eval.py -> goal_sandbag_safety.json); several tasks can share one package
    own = join_literals(sources[0]) if sources else ""
    for p in files:
        if p.split("/")[-1] in own:
            return f"repo:{p}", {"path": p}
    words = [w for w in re.split(r"[/]", task_path.rsplit("/", 1)[0]) if w and w not in ("src", "tasks", "task")][1:]
    if words:
        for p in files:
            stem = p.split("/")[-1].rsplit(".", 1)[0].lower()
            if all(w.lower() in stem for w in words):
                return f"repo:{p}", {"path": p}
        for p in files:
            if words[-1].lower() in p.split("/")[-1].lower():
                return f"repo:{p}", {"path": p}
    # the source may name a file only through a constant; accept a data file whose base name appears in the source
    for p in files:
        if p.split("/")[-1] in text:
            return f"repo:{p}", {"path": p}
    for p in files:
        if re.search(r"(^|/)(data|datasets?|assets)(/|$)", p) and p.endswith((".csv", ".json", ".jsonl", ".parquet")):
            return f"repo:{p}", {"path": p, "guess": True}
    return None, {}


def inspect_entry(entry: Entry, f: Fetcher, scan_category: str | None = None) -> StaticResult:
    r = StaticResult(entry=entry["entry"], scan_category=scan_category, arxiv=entry["arxiv"])
    if not entry["arxiv"]:
        r.reasons.append("no_arxiv")
    if not entry["commit"]:
        r.reasons.append("no_commit")
    elif not SHA_RE.match(entry["commit"]):
        r.reasons.append("bad_commit")
    repo = repo_slug(entry["repo_url"])
    if "no_commit" in r.reasons or "bad_commit" in r.reasons:
        r.static_status = "fail"
        return r
    tree, sources = find_sources(f, repo, entry["commit"], entry["task_path"])
    if tree is None:
        r.reasons.append("source_unreachable")
        return r
    r.grader_choice = find_grader(sources)

    # data
    hf = find_hf_datasets(sources)
    lic: str | None = None
    if hf and hf[0].get("unresolved"):
        r.reasons.append("data_unresolved")
    elif hf:
        info = f.hf_info(hf[0]["id"])
        r.dataset_ref = f"hf:{hf[0]['id']}"
        r.dataset_hint = hf[0]
        if info is None or info.get("_status") in (404,):
            r.reasons.append("data_unreachable")
        elif info.get("_status") in (401, 403) or info.get("gated"):
            r.reasons.append("data_gated")
        else:
            card = info.get("cardData") or {}
            v = card.get("license")
            lic = ",".join(v) if isinstance(v, list) else v
            if not lic:
                for t in info.get("tags", []):
                    if t.startswith("license:"):
                        lic = t.split(":", 1)[1]
            r.dataset_hint["revision_pinned"] = info.get("sha")
    else:
        ref, hint = _repo_data_ref(tree, sources, entry["task_path"])
        if ref is None:
            r.reasons.append("data_not_found")
        else:
            r.dataset_ref, r.dataset_hint = ref, hint
            if ref.startswith("url:") and "{" not in ref and not f.url_ok(ref[4:]):
                r.reasons.append("data_unreachable")

    # license: HF card first, then the reference repo's LICENSE (marked "repo:")
    if not lic:
        repo_lic = f.repo_license(repo)
        if repo_lic and repo_lic != "NOASSERTION":
            lic = f"repo:{repo_lic}"
    r.license = lic
    if not lic:
        r.notes.append("license_missing")
    elif lic.lower() == "unknown":
        r.notes.append("license_unknown")
    r.static_status = "fail" if r.reasons else "pass"
    return r


# ---------------------------------------------------------------- batch + output

def fetch_entries(f: Fetcher) -> list[Entry]:
    names = f.register_dirs()
    with ThreadPoolExecutor(8) as ex:
        raws = list(ex.map(f.register_yaml, names))
    return [e for n, raw in zip(names, raws) if (e := parse_entry(n, raw))]


def check_all(entries: list[Entry], f: Fetcher, scan: dict[str, str]) -> list[StaticResult]:
    with ThreadPoolExecutor(6) as ex:
        return list(ex.map(lambda e: inspect_entry(e, f, scan.get(e["entry"])), entries))


def write_entries(entries: list[Entry], path: str | Path) -> None:
    Path(path).write_text(yaml.safe_dump([dict(e) for e in entries], sort_keys=False))


def read_entries(path: str | Path) -> list[Entry]:
    return yaml.safe_load(Path(path).read_text())


def store_results(db: sqlite3.Connection, results: list[StaticResult]) -> None:
    for r in results:
        db.execute(
            "INSERT OR REPLACE INTO register_checks (entry, scan_category, static_status, reason, license, arxiv,"
            " grader_choice, reference_status) VALUES (?,?,?,?,?,?,?,NULL)",
            (r.entry, r.scan_category, r.static_status, r.reason, r.license, r.arxiv, r.grader_choice))


def summarize(results: list[StaticResult]) -> dict:
    cats: dict[str, dict[str, int]] = {}
    reasons: dict[str, int] = {}
    notes: dict[str, int] = {}
    for r in results:
        c = cats.setdefault(r.scan_category or "?", {"pass": 0, "fail": 0})
        c[r.static_status] += 1
        for x in r.reasons:
            reasons[x] = reasons.get(x, 0) + 1
        for x in r.notes:
            notes[x] = notes.get(x, 0) + 1
    return {"categories": dict(sorted(cats.items())), "reasons": reasons, "notes": notes}


def render_markdown(results: list[StaticResult], when: str = "") -> str:
    s = summarize(results)
    n_pass = sum(r.static_status == "pass" for r in results)
    out = [
        "# Register static pass",
        "",
        f"Generated by `pec check-register` {when}. Static only: nothing was run, `reference_status` is NULL.",
        "`scan category` comes from REGISTER_CANDIDATES.md (a code scan, for planning, not ground truth).",
        "",
        f"**{n_pass} of {len(results)} entries pass the static checks.**",
        "",
        "## Counts per scan category",
        "",
        "| Category | Entries | Pass | Fail |",
        "|---|---|---|---|",
    ]
    for c, v in s["categories"].items():
        out.append(f"| {c} | {v['pass'] + v['fail']} | {v['pass']} | {v['fail']} |")
    out += ["", "## Counts per reason code", "", "| Code | Kind | Entries | Meaning |", "|---|---|---|---|"]
    for k, v in sorted(s["reasons"].items()):
        out.append(f"| {k} | blocking | {v} | {BLOCKING[k]} |")
    for k, v in sorted(s["notes"].items()):
        out.append(f"| {k} | note (still passes) | {v} | {NOTES[k]} |")
    if not s["reasons"] and not s["notes"]:
        out.append("| none | | 0 | |")
    out += ["", "## Grader choice", "", "| Grader | Entries |", "|---|---|"]
    gc: dict[str, int] = {}
    for r in results:
        gc[r.grader_choice] = gc.get(r.grader_choice, 0) + 1
    for k, v in sorted(gc.items()):
        out.append(f"| {k} | {v} |")
    out += ["", "## All entries", "",
            "| Entry | Scan cat | Static | Reason / note | Data | License | arXiv | Grader |",
            "|---|---|---|---|---|---|---|---|"]
    for r in results:
        out.append(f"| {r.entry} | {r.scan_category or '?'} | {r.static_status} | {r.reason or ''} | "
                   f"{r.dataset_ref or ''} | {r.license or ''} | {'yes' if r.arxiv else 'no'} | {r.grader_choice} |")
    return "\n".join(out) + "\n"


def result_to_json(r: StaticResult) -> dict:
    d = asdict(r)
    d["reason"] = r.reason
    return d
