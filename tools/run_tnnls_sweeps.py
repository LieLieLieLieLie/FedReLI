from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fedstencil import ExperimentConfig, run_experiment


def main():
    results_dir = str(ROOT / "results")
    data_dir = str(ROOT / "data")
    configs = []

    # 1. OfficeHome participation sweep using the 12-round source-selected OfficeHome recipe
    for p in [0.25, 0.5, 0.75, 1.0]:
        for s in [0, 1, 2]:
            configs.append(ExperimentConfig(
                dataset="officehome", method="FedSTENCIL", seed=s,
                alpha=0.1, shift_strength=1.0, participation=p, rounds=12,
                lr=0.15, hidden=160, slots=80, rank=20,
                intervention_weight=0.15, aggregation_power=0.0,
                select_checkpoint=True,
                tag="tnnls_part", data_root=data_dir, output_dir=results_dir,
            ))

    # 2. CIFAR-100 label-skew sweep using the matched higher-capacity source-selected recipe
    for a in [0.03, 0.1, 0.3, 0.6]:
        for s in [0, 1, 2]:
            configs.append(ExperimentConfig(
                dataset="cifar100", method="FedSTENCIL", seed=s,
                alpha=a, shift_strength=1.0, participation=0.5, rounds=12,
                lr=0.055, hidden=160, slots=80, rank=20,
                intervention_weight=0.15, aggregation_power=0.0,
                select_checkpoint=True,
                tag="tnnls_alpha", data_root=data_dir, output_dir=results_dir,
            ))

    for i, cfg in enumerate(configs, 1):
        res = run_experiment(cfg)
        f = res["final"]
        print(f"[{i}/{len(configs)}] {cfg.tag} {cfg.dataset} a={cfg.alpha} p={cfg.participation} s={cfg.seed} "
              f"-> shift={100*f['stress_accuracy']:.2f} worst={100*f['worst_client']:.2f}", flush=True)


if __name__ == "__main__":
    main()
