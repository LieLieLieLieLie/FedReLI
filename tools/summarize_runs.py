"""Aggregate newly generated seed records without substituting reported values."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--pattern", default="release_*.json")
    args = parser.parse_args()
    groups = defaultdict(list)
    for path in sorted((args.results / "models").glob(args.pattern)):
        record = json.loads(path.read_text(encoding="utf-8"))
        if "config" not in record or "final" not in record:
            continue
        c = record["config"]
        key = (c["dataset"], c["method"], c["target_domain"], c["variant"], c["tag"])
        groups[key].append(record)
    if not groups:
        raise SystemExit("No run records found. Run reproduce.py first, or set --results and --pattern.")
    rows = []
    for key, records in sorted(groups.items()):
        if len({r['config']['seed'] for r in records}) != len(records):
            raise ValueError(f"Duplicate seed in group {key}")
        for metric in records[0]["final"]:
            values = [r["final"].get(metric) for r in records]
            if not all(isinstance(v, (float, int)) and not isinstance(v, bool) for v in values):
                continue
            values = np.asarray(values, dtype=float)
            if not np.isfinite(values).all():
                continue
            n = len(values)
            sd = float(values.std(ddof=1)) if n > 1 else None
            ci = float(t.ppf(.975, n - 1) * sd / np.sqrt(n)) if n > 1 else None
            rows.append(dict(zip(["dataset", "method", "target_domain", "variant", "tag"], key),
                             metric=metric, n_seeds=n, mean=float(values.mean()),
                             sample_std=sd, ci95_half_width=ci))
    output = args.results / "tables" / "reproduced_summary.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(output)


if __name__ == "__main__":
    main()
