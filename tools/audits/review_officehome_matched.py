"""Reproduce the Main Table 3 Office-Home recipe with matched ablations."""
from dataclasses import replace
import json

from review_alignment_audit import ROOT, saved
from fedstencil.trainer import run_experiment
import numpy as np
from scipy.stats import t, ttest_rel
import torch

MODELS = ROOT / "results/models"
TABLES = ROOT / "results/tables"
VARIANTS = ("full", "no_intervention", "random_stencil", "no_aggregation", "replace_global")


def main():
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("The matched ablation requires CUDA.")
    records = {variant: [] for variant in VARIANTS}
    for seed in range(5):
        pattern = f"r66_controlled_officehome_final_officehome_FedSTENCIL_s{seed}_*.json"
        reference = next(MODELS.glob(pattern))
        recipe = saved(pattern)
        assert (recipe.hidden, recipe.slots, recipe.rank, recipe.lr) == (160, 80, 20, .08)
        assert recipe.select_checkpoint and recipe.seed == seed
        for variant in VARIANTS:
            if variant == "full":
                path = reference
            else:
                config = replace(recipe, tag="r75_officehome_matched", variant=variant)
                stem = f"{config.tag}_officehome_FedSTENCIL_s{seed}_a{config.alpha:g}_q{config.shift_strength:g}_p{config.participation:g}_v{variant}"
                path = MODELS / f"{stem}.json"
                if not (path.exists() and path.with_suffix(".pt").exists()):
                    run_experiment(config)
            record = json.loads(path.read_text(encoding="utf-8"))
            assert record["device"] == "cuda" and path.with_suffix(".pt").stat().st_size
            assert record["config"]["variant"] == variant
            for key, value in vars(recipe).items():
                if key not in {"tag", "variant", "data_root", "output_dir", "audit_coordinates"}:
                    archived_default = 1.0 if key == "peer_bank_fraction" else None
                    assert record["config"].get(key, archived_default) == value, (path, key)
            print(seed, variant, 100 * record["final"]["stress_accuracy"], flush=True)
            records[variant].append((path.name, record))
    export(records)


def export(records):
    accuracies = {variant: np.array([100*r["final"]["stress_accuracy"] for _, r in runs])
                  for variant, runs in records.items()}
    summary = {}
    for variant, values in accuracies.items():
        summary[variant] = {
            "run_records": [name for name, _ in records[variant]],
            "selected_rounds": [r["final"]["selected_round"] for _, r in records[variant]],
            "accuracy_percent": values.tolist(),
            "mean_percent": float(values.mean()),
            "std_percent": float(values.std(ddof=1)),
        }
        if variant != "full":
            delta = accuracies["full"] - values
            half_width = t.ppf(.975, len(delta)-1) * delta.std(ddof=1)/np.sqrt(len(delta))
            summary[variant].update(
                full_minus_variant_pp=delta.tolist(),
                mean_difference_pp=float(delta.mean()),
                paired_ci95_pp=[float(delta.mean()-half_width), float(delta.mean()+half_width)],
                paired_p=float(ttest_rel(accuracies["full"], values).pvalue),
            )
    (MODELS/"officehome_matched_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    from analyze_results import ranked
    ranks = ranked([r["mean_percent"] for r in summary.values()])
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r"Seed & Full & No peer & Random & Uniform & Global \\", r"\midrule"]
    for seed in range(5):
        values = [f"{row['accuracy_percent'][seed]:.2f}" for row in summary.values()]
        lines.append(" & ".join([str(seed), *values])+r" \\")
    lines.append(r"\midrule")
    means = []
    for rank, row in zip(ranks, summary.values()):
        value = f"{row['mean_percent']:.2f}"
        if rank == 0:
            value = r"\textbf{" + value + "}"
        elif rank == 1:
            value = r"\underline{" + value + "}"
        means.append(value)
    lines.append(" & ".join(["Mean", *means])+r" \\")
    lines.append(" & ".join(["SD", *[f"{row['std_percent']:.2f}" for row in summary.values()]])+r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    output = "\n".join(lines) + "\n"
    for destination in (TABLES, ROOT.parent/"paper/CVPR/tables"):
        (destination/"officehome_matched.tex").write_text(output, encoding="utf-8")


if __name__ == "__main__":
    main()
