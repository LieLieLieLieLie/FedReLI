"""Run portable, configuration-driven reviewer experiments on CUDA."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_runs(path, suite, methods=None, datasets=None, seeds=None):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    runs = []
    for recipe in manifest["recipes"]:
        if suite != "all" and recipe["suite"] != suite:
            continue
        cfg = {**manifest.get("defaults", {}), **recipe["config"]}
        if methods and cfg["method"] not in methods:
            continue
        if datasets and cfg["dataset"] not in datasets:
            continue
        for seed in recipe["seeds"]:
            if seeds is not None and seed not in seeds:
                continue
            runs.append({**cfg, "seed": seed})
    return runs


def record_path(cfg):
    stem = (f"{cfg.tag}_{cfg.dataset}_{cfg.method}_s{cfg.seed}"
            f"_a{cfg.alpha:g}_q{cfg.shift_strength:g}_p{cfg.participation:g}")
    if cfg.target_domain >= 0:
        stem += f"_d{cfg.target_domain}"
    if cfg.variant != "full":
        stem += f"_v{cfg.variant}"
    return Path(cfg.output_dir) / "models" / f"{stem}.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default="controlled",
                        choices=["controlled", "officehome", "pacs18", "pacs50", "all"])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/benchmark_recipes.json")
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--limit", type=int, help="Run only the first N configurations for a smoke check.")
    parser.add_argument("--rounds", type=int, help="Override rounds for a smoke check, not the paper protocol.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.rounds is not None and args.rounds < 1:
        parser.error("--rounds must be positive")
    runs = load_runs(args.config, args.suite, args.methods, args.datasets, args.seeds)
    if not runs:
        parser.error("No configurations match the requested filters.")
    if args.limit:
        runs = runs[:args.limit]
    print(json.dumps({"runs": len(runs), "by_method": dict(Counter(c["method"] for c in runs)),
                      "by_dataset": dict(Counter(c["dataset"] for c in runs))}, indent=2), flush=True)
    if args.dry_run:
        return

    import torch
    from fedstencil import ExperimentConfig, run_experiment
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-enabled PyTorch installation and NVIDIA GPU are required.")
    torch.set_num_threads(1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_sha = hashlib.sha256(args.config.read_bytes()).hexdigest()
    for index, raw in enumerate(runs, 1):
        settings = {**raw, "data_root": str(args.data_root.resolve()),
                    "output_dir": str(args.output_dir.resolve())}
        if args.rounds is not None:
            settings.update(rounds=args.rounds, tag=f"smoke_r{args.rounds}_" + raw["tag"])
        cfg = ExperimentConfig(**settings)
        path = record_path(cfg)
        if path.exists() and path.with_suffix(".pt").exists() and not args.force:
            saved = json.loads(path.read_text(encoding="utf-8"))
            from dataclasses import asdict
            if saved["config"] != asdict(cfg):
                raise RuntimeError(f"Configuration mismatch at {path}; use a new output directory.")
            print(f"[{index}/{len(runs)}] cached {path.name}", flush=True)
            continue
        result = run_experiment(cfg)
        print(f"[{index}/{len(runs)}] {cfg.dataset}/{cfg.method}/s{cfg.seed}: "
              f"shifted accuracy={100 * result['final']['stress_accuracy']:.2f}%", flush=True)
    (args.output_dir / "reproduction_manifest.json").write_text(json.dumps({
        "configuration_sha256": manifest_sha, "runs_requested": len(runs),
        "suite": args.suite, "rounds_override": args.rounds,
        "device": torch.cuda.get_device_name(0)}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
