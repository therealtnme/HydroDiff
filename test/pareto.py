"""Report sampler settings on the FID/latency Pareto frontier.

    python test/pareto.py runs/sampler.jsonl

Only compares runs with the same checkpoint id and FID reference label. It uses
only seeds present for every setting, so a frontier cannot favor a setting
that happened to use easier random samples. Run at least 3 shared seeds; this
tool reports measurements, not statistical significance.
"""

import argparse
import json
import math
import statistics
from collections import defaultdict


CONTEXT_KEYS = ("model_id", "n", "eval_id", "ref_size")


def dominates(a: dict, b: dict) -> bool:
    """True when a is no worse on FID and latency, and strictly better on one."""
    return (
        a["fid"] <= b["fid"]
        and a["ms_per_image"] <= b["ms_per_image"]
        and (a["fid"] < b["fid"] or a["ms_per_image"] < b["ms_per_image"])
    )


def frontier(rows: list[dict]) -> list[dict]:
    return [row for row in rows if not any(dominates(other, row) for other in rows if other is not row)]


def analyze(rows: list[dict]) -> list[dict]:
    """Aggregate paired seeds then return one measured frontier per eval context."""
    contexts = defaultdict(list)
    for row in rows:
        if "fid" not in row:
            continue
        if "seed" not in row:
            raise ValueError("result lacks seed metadata; rerun evaluate.py to create comparable results")
        for key in CONTEXT_KEYS:
            if key not in row:
                raise ValueError(f"result lacks {key!r}; rerun evaluate.py to create comparable results")
        if not isinstance(row.get("gen"), dict):
            raise ValueError("result lacks generation settings")
        if (
            not math.isfinite(float(row["fid"]))
            or not math.isfinite(float(row["ms_per_image"]))
            or float(row["ms_per_image"]) <= 0
        ):
            raise ValueError("FID must be finite and latency must be finite and positive")
        try:
            compute = float(row["compute"])
        except (KeyError, TypeError, ValueError, OverflowError):
            raise ValueError("compute must be present, finite, and non-negative") from None
        if not math.isfinite(compute) or compute < 0:
            raise ValueError("compute must be present, finite, and non-negative")
        context = tuple(row[k] for k in CONTEXT_KEYS)
        config = json.dumps(row["gen"], sort_keys=True, separators=(",", ":"))
        contexts[context].append((config, row))

    reports = []
    for context, items in contexts.items():
        by_config = defaultdict(dict)
        for config, row in items:
            seed = row["seed"]
            if seed in by_config[config]:
                raise ValueError(f"duplicate result for generation settings {config}, seed {seed}")
            by_config[config][seed] = row
        if len(by_config) < 2:
            continue
        shared_seeds = set.intersection(*(set(runs) for runs in by_config.values()))
        if not shared_seeds:
            raise ValueError("settings have no shared seeds; rerun all settings with matching --seed values")
        means = []
        for config, runs in by_config.items():
            paired = [runs[s] for s in sorted(shared_seeds)]
            means.append({
                "gen": json.loads(config),
                "seeds": len(shared_seeds),
                "fid": round(statistics.fmean(float(r["fid"]) for r in paired), 4),
                "ms_per_image": round(statistics.fmean(float(r["ms_per_image"]) for r in paired), 4),
                "compute": round(statistics.fmean(float(r["compute"]) for r in paired), 4),
            })
        reports.append({
            "context": dict(zip(CONTEXT_KEYS, context)),
            "shared_seeds": sorted(shared_seeds),
            "frontier": sorted(frontier(means), key=lambda r: (r["fid"], r["ms_per_image"])),
            "dominated": sorted(
                [r for r in means if any(dominates(other, r) for other in means if other is not r)],
                key=lambda r: (r["fid"], r["ms_per_image"]),
            ),
        })
    return reports


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results", help="JSONL written by test/evaluate.py --results")
    args = ap.parse_args()
    with open(args.results) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    reports = analyze(rows)
    if not reports:
        raise SystemExit("need at least two FID settings with matching checkpoint, reference, sample count, and seeds")
    for report in reports:
        print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
