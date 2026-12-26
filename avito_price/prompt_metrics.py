"""Measure label quality and agreement with rankings from frozen Pair predictions."""

import argparse
import csv
import json
import random
from collections import Counter
from dataclasses import replace
from itertools import combinations
from pathlib import Path

from . import pseudo_labels as pl
from .prompt_pilot import select


def agreement(ds, labels, bundle):
    index = {str(k): i for i, k in enumerate(bundle["ids"])}
    if len(index) != len(bundle["ids"]):
        raise ValueError("Duplicate prediction IDs")
    proxy = [replace(d, target=y) for d, y in zip(ds, labels)]
    scores = {}
    for key, values in bundle["answers"].items():
        if len(values) != len(index):
            raise ValueError(key)
        pred = [values[index[d.chat_id]] for d in ds]
        scores[key] = [pl.exact_macro_f1(rows, pred)["macro_f1"] for rows in (ds, proxy)]
    counts = Counter()
    for (a, x), (b, y) in combinations(scores.values(), 2):
        if abs(a - b) < 1e-12:
            counts["gold_tie"] += 1
        elif abs(x - y) < 1e-12:
            counts["proxy_tie"] += 1
        elif (a - b) * (x - y) > 0:
            counts["same"] += 1
        else:
            counts["flip"] += 1
    n = counts["same"] + counts["flip"] + counts["proxy_tie"]
    return dict(
        pairs=dict(counts),
        scores=scores,
        agreement=(counts["same"] + 0.5 * counts["proxy_tie"]) / n if n else None,
    )


def paired_interval(ds, first, second, repeats=5000):
    rng = random.Random(42)
    # Compress identical outcomes inside each vertical for resampling.
    delta = [0.0] * repeats
    for v in pl.VERTICALS:
        groups = Counter(
            (
                d.target != pl.NONE,
                a != pl.NONE,
                b != pl.NONE,
                a == d.target != pl.NONE,
                b == d.target != pl.NONE,
            )
            for d, a, b in zip(ds, first, second)
            if d.vertical == v
        )
        keys = list(groups)
        if not keys:
            continue
        n = sum(groups.values())
        for i in range(repeats):
            draws = rng.choices(keys, weights=list(groups.values()), k=n)
            t, p, q, x, y = map(sum, zip(*draws))
            delta[i] += (2 * y / (t + q or 1) - 2 * x / (t + p or 1)) / len(pl.VERTICALS)
    delta.sort()
    return [delta[int(repeats * q)] for q in (0.025, 0.975)]


def contrast(ds, first, second):
    if len(first) != len(ds) or len(second) != len(ds):
        raise ValueError("Both runs must cover the same dialogues")
    return {
        "delta": pl.exact_macro_f1(ds, second)["macro_f1"]
        - pl.exact_macro_f1(ds, first)["macro_f1"],
        "interval": paired_interval(ds, first, second),
        "fixed": sum(a != d.target == b for d, a, b in zip(ds, first, second)),
        "broken": sum(a == d.target != b for d, a, b in zip(ds, first, second)),
        "changed": sum(a != b for a, b in zip(first, second)),
    }


def compare(ds, path, bundle, baseline=None):
    labels = pl.aligned(path, ds, "pseudo_target")
    result = agreement(ds, labels, bundle)
    result.update(pl.exact_macro_f1(ds, labels))
    counts = Counter()
    for d, y in zip(ds, labels):
        if d.target == y:
            counts["exact"] += 1
        elif y == pl.NONE:
            counts["missed"] += 1
        elif d.target == pl.NONE:
            counts["false"] += 1
        elif y in d.target or d.target in y:
            counts["nested"] += 1
        else:
            counts["other"] += 1
    result["counts"] = dict(counts)
    with path.open() as f:
        rows = list(csv.DictReader(f))
    result["tokens"] = sum(int(r["tokens"] or 0) for r in rows)
    result["returned"] = dict(Counter(r["returned"] for r in rows))
    if baseline is not None:
        result["ci_vs_p0"] = paired_interval(ds, baseline, labels)
        result["fixed"] = sum(a != d.target == b for d, a, b in zip(ds, baseline, labels))
        result["broken"] = sum(a == d.target != b for d, a, b in zip(ds, baseline, labels))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/pseudo/prompts"))
    p.add_argument("--baseline", type=Path, default=Path("runs/pseudo/opus55/pilot.csv"))
    p.add_argument("--pair", type=Path, default=Path("runs/pair/ablation_v1/predictions.json"))
    p.add_argument("--profiles", nargs="+", default=["P1", "P2", "P3"])
    p.add_argument("--split", choices=["pilot", "remaining"], default="pilot")
    args = p.parse_args()
    ds = select(pl.load_dialogues(args.data / "val.csv", True), args.split)
    bundle = json.loads(args.pair.read_text())
    reports = {}
    baseline = None
    if args.split == "pilot":
        reports["P0"] = compare(ds, args.baseline, bundle)
        baseline = pl.aligned(args.baseline, ds, "pseudo_target")
    predictions = {}
    for profile in args.profiles:
        path = args.out / (profile + "_" + args.split + ".csv")
        reports[profile] = compare(ds, path, bundle, baseline)
        predictions[profile] = pl.aligned(path, ds, "pseudo_target")
    for before, after in (("P1", "P2"), ("P2", "P3"), ("P1", "P3")):
        if before in predictions and after in predictions:
            reports[after]["vs_" + before] = contrast(ds, predictions[before], predictions[after])
    for name, result in reports.items():
        print(name, result["macro_f1"], result["agreement"], result["pairs"])
    (args.out / ("comparison_" + args.split + ".json")).write_text(json.dumps(reports, indent=2))
