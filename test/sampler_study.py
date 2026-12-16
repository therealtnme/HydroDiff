"""
Runs a list of sampler settings through test/evaluate.py in parallel and prints a table.

    python test/sampler_study.py --ckpt runs/base/ema --n 5000 --workers 4 --results runs/sampler.jsonl \
        "dense-euler-32: steps=32 adaptive=false" \
        "adaptive-32: steps=32 adaptive=true max_rate=2"

Each setting is `name: key=value ...` (passed to `generate`; `seed=N` sets the sampling seed instead). Settings already in
the results file (same name, checkpoint id, n, and seed) are skipped, so a study can be extended and re-run.
"""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hydrodiff.resources import split_worker_budget  # noqa: E402


def run(spec: str, args) -> dict | None:
    name, _, gen = spec.partition(":")
    seed = [kv.split("=", 1)[1] for kv in gen.split() if kv.startswith("seed=")]
    gen = " ".join(kv for kv in gen.split() if not kv.startswith("seed="))
    cmd = [
        sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "evaluate.py"),
        "--ckpt", args.ckpt, "--n", str(args.n), "--threads", str(args.worker_threads), "--tag", name.strip(),
        "--results", args.results, "--seed", seed[0] if seed else "0", "--eval-id", args.eval_id, "--gen", *gen.split(),
    ]
    if args.model_id:
        cmd.extend(["--model-id", args.model_id])
    if args.compare:
        cmd.append("--compare")
    env = os.environ.copy()
    env["HYDRODIFF_RESOURCE_FRACTION"] = str(args.worker_fraction)
    out = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if out.returncode:
        print(f"[{name}] failed:\n{out.stderr[-2000:]}", flush=True)
        return None
    result = json.loads(out.stdout.strip().splitlines()[-1])
    print(json.dumps(result), flush=True)
    return result


def result_key(spec: str, model_id: str, n: int, eval_id: str) -> tuple[str, str, int, str, int]:
    name, _, gen = spec.partition(":")
    seed = next((kv.split("=", 1)[1] for kv in gen.split() if kv.startswith("seed=")), "0")
    return name.strip(), model_id, n, eval_id, int(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model-id", default=None, help="path-free checkpoint label used in the result log")
    ap.add_argument("--eval-id", default="default", help="opaque data/reference label stored in the result log")
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=None, help="upper bound per worker")
    ap.add_argument("--results", required=True)
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("specs", nargs="+")
    args = ap.parse_args()

    try:
        worker_budget = split_worker_budget(args.workers, args.threads)
    except ValueError as exc:
        ap.error(str(exc))
    args.workers = worker_budget.workers
    args.worker_threads = worker_budget.threads_per_worker
    args.worker_fraction = worker_budget.fraction_per_worker

    done = set()
    if os.path.exists(args.results):
        for line in open(args.results):
            r = json.loads(line)
            model_id = r.get("model_id", os.path.basename(os.path.normpath(r.get("ckpt", ""))))
            done.add((r["tag"], model_id, r["n"], r.get("eval_id", "default"), int(r.get("seed", 0))))
    model_id = args.model_id or "checkpoint"
    todo = [s for s in args.specs if result_key(s, model_id, args.n, args.eval_id) not in done]
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(lambda s: run(s, args), todo))

    rows = [json.loads(line) for line in open(args.results)]
    rows = [
        r for r in rows
        if r.get("model_id", os.path.basename(os.path.normpath(r.get("ckpt", "")))) == model_id
        and r["n"] == args.n and r.get("eval_id", "default") == args.eval_id
    ]
    print(f"\n| setting | FID | compute | ms / image |{' PSNR vs dense |' if args.compare else ''}")
    print(f"|---|---|---|---|{'---|' if args.compare else ''}")
    for r in rows:
        extra = f" {r.get('psnr_vs_dense', '')} |" if args.compare else ""
        print(f"| {r['tag']} | {r.get('fid', '-')} | {r['compute']} | {r['ms_per_image']} |{extra}")


if __name__ == "__main__":
    main()
