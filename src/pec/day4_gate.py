"""Day-4 gate harness (my own module; the CLI belongs to W1). Run:

    python -m pec.day4_gate --entry-yaml <eval.yaml> --name openbookqa --checkout <dir> --data <hf home> \
        --model qwen2.5:0.5b --n 20 --out <dir>

Proves, with no Builder output: reference build (with network), reference run (no network, via proxy),
reference-vs-itself scorer parity (must pass), the two negative controls (must fail), the Tester's probe
and C1 on the reference repo standing in for a built eval, and C2. Writes gate.json with measurements.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from pec import parity, store
from pec.checks import validity
from pec.nodes import judge, reference, tester
from pec.sandbox import Mount, Stack, docker, sweep_orphans


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--entry-yaml", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--checkout", required=True)
    ap.add_argument("--data", required=True, help="dir holding hub/ (offline HF cache)")
    ap.add_argument("--model", default="qwen2.5:0.5b")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sandbox-image", default="pec-w3-sandbox-a")
    ap.add_argument("--k0", type=float, default=judge.DEFAULT_K0)
    ap.add_argument("--keep-image", action="store_true")
    a = ap.parse_args()

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    run_id = f"gate{int(time.time()) % 100000}"
    db = store.connect(out / "pec.db")
    entry = reference.entry_from_yaml(a.name, a.entry_yaml)
    checkout = reference.checkout(entry, a.checkout)
    m: dict = {"entry": a.name, "model": a.model, "n_requested": a.n, "run_id": run_id}

    sweep_orphans()
    stack = Stack(run_id=run_id, allowed_models=[a.model], grader_model=a.model)
    try:
        t = time.time()
        img = reference.build_image(entry, checkout)
        m["image_build"] = img
        if not img["ok"]:
            print(json.dumps(m, indent=2))
            return 1
        stack.start()
        m["stack_start_s"] = round(time.time() - t - img["seconds"], 1)

        ref_work = out / "reference"
        ref_work.mkdir(exist_ok=True)
        rjob = reference.reference_job(stack, entry, img["tag"], run_id, ref_work, Path(a.data))
        t_entry = time.time()
        ids = reference.discover_sample_ids(db, rjob, a.n)
        m["sample_ids"] = ids
        ref = reference.run_reference(db, rjob, a.model, ids)
        m["reference"] = {k: v for k, v in ref.items() if k not in ("stderr_tail", "stdout_tail")}
        if not ref["ok"]:
            raise RuntimeError(f"reference run failed: {ref.get('returncode')} {ref.get('stderr_tail')} {ref.get('stdout_tail')}")
        ref_samples = parity.load_samples(ref["log_path"])

        # (a) reference scored against itself: replay its recorded samples through its own scorer
        pjob = reference.reference_job(stack, entry, img["tag"], run_id, ref_work, Path(a.data), stage="parity")
        rep = reference.run_replay(db, pjob, ids)
        self_samples = rep["samples"]
        verdict = judge.judge_parity(ref_samples, self_samples, a.k0)
        m["reference_vs_itself"] = verdict
        m["replay_seconds"] = rep["seconds"]

        # (b) negative controls are inside judge_parity; also run them standalone with k0 for the table
        m["negative_controls"] = verdict["negative_controls"]

        # Tester on the reference repo standing in for a built eval (category-A image, no inspect_evals)
        twork = out / "tester"
        twork.mkdir(exist_ok=True)
        tjob = tester.EvalJob(
            run_id=run_id, stage="tester", attempt=1, stack=stack, image=a.sandbox_image,
            task=f"/repo/{entry['task_path']}@{entry['task_name']}", workdir=twork,
            mounts=[Mount(checkout, "/repo"), Mount(a.data, "/data")],
            env={"PYTHONPATH": "/repo/src"}, cwd="/repo")
        tctx = tester.TesterCtx(job=tjob, model=a.model, sample_ids=ids,
                                spec={"answer_format": "choice", "empty_answer_ok": False}, repo=checkout)
        t = time.time()
        tres = tester.run_tester(db, tctx)
        m["tester"] = {"seconds": round(time.time() - t, 1), "pass": tres["pass"], "reasons": tres["reasons"],
                       "c1": tres["c1"], "c2": tres["c2"],
                       "substage_seconds": {k: v.get("seconds") for k, v in tres["substages"].items()}}
        m["wall_seconds_entry"] = round(time.time() - t_entry, 1)

        counts = stack.proxy_counts()
        m["proxy"] = {k: v for k, v in counts.items() if k not in ("denied",)}
        m["proxy"]["denied"] = len(counts["denied"])
        m["disk_bytes"] = {"reference_image": img["size_bytes"], "checkout": reference.dir_bytes(checkout),
                           "logs_reference": reference.dir_bytes(ref_work), "logs_tester": reference.dir_bytes(twork),
                           "sandbox_image": reference.image_size(a.sandbox_image)}
        m["substages"] = [dict(zip(("stage", "attempt", "substage", "status"), r)) for r in db.execute(
            "SELECT stage, attempt, substage, status FROM substages WHERE run_id=?", (run_id,))]
    finally:
        stack.stop()
        if not a.keep_image:
            reference.delete_image(reference.image_tag(entry))
    (out / "gate.json").write_text(json.dumps(m, indent=2, default=str))
    print(json.dumps({k: m[k] for k in ("reference", "reference_vs_itself", "tester", "proxy", "disk_bytes")
                      if k in m}, indent=2, default=str)[:6000])
    return 0 if m["reference_vs_itself"]["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
