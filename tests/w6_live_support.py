"""Support for the W6 live checks: render a category template, overlay its worked example, and run
`pytest` and `inspect eval --limit N` inside the category sandbox image, through the proxy sidecar.

Not a test module (no `test_` prefix). Used by tests/test_w6_live.py and runnable directly:

    PYTHONPATH=src .venv/bin/python tests/w6_live_support.py B --work <dir> --data <dir> --out <dir>

Docker names use the prefix `pec-w6-` (docs/BUILD_BRIEF2.md).
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from pec import sandbox
from pec.nodes.builder import render_template
from pec.sandbox import Mount, Stack

W6_PREFIX = "pec-w6-"  # sandbox.PREFIX names every container; set only while run_live runs

TEMPLATES = Path(__file__).resolve().parents[1] / "src" / "pec" / "templates"
EXAMPLES = {c: next((TEMPLATES / "examples").glob(f"{c}_*")) for c in "BCDE"}
MODEL_PREFIX = "openai-api/pec/"


def image(cat: str) -> str:
    return f"pec-w6-sandbox-{cat.lower()}"


def render_example(cat: str, dest: Path) -> dict:
    """Render template `cat` for the example's eval name, then overlay the example's files."""
    ex = EXAMPLES[cat]
    meta = json.loads((ex / "example.json").read_text())
    if dest.exists():
        shutil.rmtree(dest)
    render_template(cat, dest, eval_name=meta["eval_name"], description=meta["description"])
    for f in sorted(p for p in ex.rglob("*") if p.is_file() and p.name != "example.json"):
        out = dest / f.relative_to(ex)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, out)
    # the template's eval.yaml and package files stay; the example only replaces the module and tests
    meta["pkg"] = meta["eval_name"].replace("-", "_")
    return meta


def run_live(cat: str, work: Path, data: Path | None, out: Path, *, target: str, grader: str | None,
             limit: int = 5, upstream: str = "http://host.docker.internal:11434/v1", env: dict | None = None,
             run_id: str | None = None, timeout: float = 1500) -> dict:
    work, out = Path(work).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    repo = work / "repo"
    meta = render_example(cat, repo)
    pkg, task = meta["pkg"], meta.get("task", meta["pkg"])
    models = [target] + ([grader] if grader else [])
    run_id = run_id or f"t{cat.lower()}{int(time.time()) % 100000}"
    saved, sandbox.PREFIX = sandbox.PREFIX, W6_PREFIX
    stack = Stack(run_id=run_id, upstream=upstream, allowed_models=list(dict.fromkeys(models)))
    mounts = [Mount(repo, "/repo"), Mount(out, "/out", rw=True)]
    if data:
        mounts.append(Mount(data, "/data"))
    result: dict = {"category": cat, "entry": meta["entry"], "target": target, "grader": grader, "limit": limit}
    try:
        stack.start()
        base = {"PYTHONPATH": "/repo/src", **(env or {})}
        t = time.time()
        p = stack.run("pytest", image(cat), ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "/repo/tests"],
                      mounts=mounts, env=base, workdir="/repo", timeout=600)
        result["pytest"] = {"exit": p.returncode, "seconds": round(time.time() - t, 1),
                            "tail": (p.stdout + p.stderr).strip().splitlines()[-3:]}
        cmd = ["inspect", "eval", f"/repo/src/{pkg}/{pkg}.py@{task}", "--model", MODEL_PREFIX + target,
               "--limit", str(limit), "--max-retries", "0", "--log-dir", "/out/logs", "--no-log-images",
               "--display", "plain"]
        if grader:
            cmd += ["--model-role", f"grader={MODEL_PREFIX}{grader}"]
        t = time.time()
        p = stack.run("inspect", image(cat), cmd, mounts=mounts, env=base, workdir="/repo", timeout=timeout)
        result["inspect"] = {"exit": p.returncode, "seconds": round(time.time() - t, 1),
                             "tail": (p.stdout + p.stderr).strip().splitlines()[-25:]}
        result["proxy"] = {k: v for k, v in stack.proxy_counts().items() if k != "substitutions"}
        result["proxy"]["denied"] = len(result["proxy"]["denied"])
        result["proxy_log"] = stack.proxy_log()
        result.update(read_log(out / "logs"))
    finally:
        stack.stop()
        sandbox.PREFIX = saved
    return result


def read_log(log_dir: Path) -> dict:
    from inspect_ai.log import list_eval_logs, read_eval_log

    logs = list_eval_logs(str(log_dir))
    if not logs:
        return {"log": None}
    log = read_eval_log(logs[0])
    scores = {}
    if log.results:
        for s in log.results.scores:
            scores[s.name] = {k: round(m.value, 4) for k, m in s.metrics.items()}
    errs = [s.error.message[:200] for s in (log.samples or []) if s.error]
    return {"log": {"status": log.status, "samples": len(log.samples or []), "scores": scores,
                    "sample_errors": errs, "stats": {k: v.model_dump(mode="json") if hasattr(v, "model_dump") else v
                                                     for k, v in (log.stats.model_usage or {}).items()}}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("category", choices=list("BCDE"))
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data")
    ap.add_argument("--target", required=True)
    ap.add_argument("--grader")
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--env", action="append", default=[], help="KEY=VALUE for the container")
    a = ap.parse_args()
    res = run_live(a.category, Path(a.work), Path(a.data) if a.data else None, Path(a.out), target=a.target,
                   grader=a.grader, limit=a.limit, env=dict(e.split("=", 1) for e in a.env))
    Path(a.out, "result.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != "proxy_log"}, indent=2, default=str))
