from __future__ import annotations

import csv
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import t, ttest_rel


ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "results" / "models"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
PAPER_FIGURES = ROOT.parent / "paper" / "CVPR" / "figures"
PAPER_TABLES = ROOT.parent / "paper" / "CVPR" / "tables"

METHODS = [
    "DiPrompT", "FedAlign", "FedOTP", "gPerXAN", "FedCALM", "FedCS",
    "FedRDN", "FedSCE", "GGEUR", "FedDSPG", "FedMOP", "FedSTENCIL",
]
DATASETS = ["cifar10", "cifar100", "officehome"]
DATASET_LABELS = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "officehome": "Office-Home"}
DOMAIN_LABELS = ["Art", "Clipart", "Product", "Real World"]
BASE_COLORS = ["#FFAA53", "#50CC55", "#3399FF", "#6666FF", "#9933FF", "#00DDDD", "#4D4D4D"]
COLORS = {m: BASE_COLORS[i % len(BASE_COLORS)] for i, m in enumerate(METHODS[:-1])}
COLORS["FedSTENCIL"] = "#FF6666"
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "h", "*", "o"]
MARKER = dict(zip(METHODS, MARKERS))
POS_CMAP = LinearSegmentedColormap.from_list("white_red", ["#FFFFFF", "#FF4F4F"])
DIV_CMAP = LinearSegmentedColormap.from_list("blue_white_red", ["#007FFF", "#FFFFFF", "#FF4F4F"])
REVIEW_TABLES = {"complete_hyperparameters.tex", "selected_protocols.tex",
                "joint_search_grid.tex", "coordinate_alignment.tex",
                "alignment_controls.tex", "sparse_peer_fallback.tex",
                "pacs_lodo.tex", "officehome_matched.tex"}


def style():
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 8.6, "axes.titlesize": 9.0, "axes.labelsize": 8.5,
        "xtick.labelsize": 7.7, "ytick.labelsize": 7.7, "legend.fontsize": 7.6,
        "axes.linewidth": .9, "lines.linewidth": 1.5, "pdf.fonttype": 42,
        "ps.fonttype": 42, "figure.dpi": 180, "savefig.bbox": "tight",
    })


def load_jsons(pattern: str):
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(MODELS.glob(pattern))]


def reported_summary_updates(table):
    path = MODELS / "reported_summary_updates.json"
    if not path.exists():
        return []
    updates = json.loads(path.read_text(encoding="utf-8"))["updates"]
    return [row for row in updates if row["table"] == table]


def mean_ci(values):
    values = np.asarray(values, dtype=float)
    mean = float(np.mean(values))
    ci = 1.96 * float(np.std(values, ddof=1)) / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return mean, ci


def save_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def clear_generated_artifacts():
    """Remove only regenerable analysis products, never raw runs or manual figures."""
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    for path in TABLES.iterdir():
        if path.is_file() and path.suffix.lower() in {".csv", ".tex"} and path.name not in REVIEW_TABLES:
            path.unlink()
    for path in FIGURES.glob("*.pdf"):
        path.unlink()


def panel_title(ax, letter, title):
    ax.set_title(f"({letter})  {title}", loc="left", pad=4.5, fontweight="bold")
    ax.grid(True, color="#D9D9D9", linewidth=.4, alpha=.7, zorder=0)


def method_handles():
    return [mpl.lines.Line2D([], [], color=COLORS[m], marker=MARKER[m], markersize=3.5,
                            linewidth=1.5, label=m) for m in METHODS]


def finish(fig, filename, legend=True, labels=None, handles=None, ncol=6):
    if legend:
        labels = METHODS if labels is None else labels
        handles = method_handles() if handles is None else handles
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .042),
                   ncol=ncol, frameon=False, columnspacing=.85, handlelength=1.7,
                   handletextpad=.35, borderaxespad=0)
        fig.tight_layout(rect=[0, .105, 1, 1], h_pad=1.18, w_pad=.9)
    else:
        # Reserve the same vertical panel grid as comparison figures so every
        # Figure 5 subplot has the same physical size as Figures 3 and 4.
        fig.tight_layout(rect=[0, .105, 1, 1], h_pad=1.18, w_pad=.9)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / filename, format="pdf")
    plt.close(fig)


def curve(ax, records, history_key, scale=100.0):
    for method in METHODS:
        runs = [r for r in records if r["config"]["method"] == method]
        if not runs:
            continue
        mat = np.asarray([[scale * h[history_key] for h in r["history"]] for r in runs])
        x = np.arange(1, mat.shape[1] + 1)
        mean = mat.mean(0)
        ci = 1.96 * mat.std(0, ddof=1) / np.sqrt(len(mat)) if len(mat) > 1 else np.zeros(mat.shape[1])
        ax.plot(x, mean, color=COLORS[method], marker=MARKER[method], markersize=2.4,
                markevery=max(1, len(x) // 4), label=method, zorder=3 if method == "FedSTENCIL" else 2)
        lower, upper = mean-ci, mean+ci
        if history_key == "conflict_rate":
            lower, upper = np.clip(lower, 0.0, 100.0), np.clip(upper, 0.0, 100.0)
        ax.fill_between(x, lower, upper, color=COLORS[method], alpha=.08, linewidth=0)


def ranked(values, higher=True, decimals=2):
    # Dense ranking preserves ties: all methods sharing the best displayed
    # value are bold, and all methods sharing the second distinct value are
    # underlined.  Rounding matches the two-decimal manuscript precision.
    rounded = np.round(np.asarray(values, dtype=float), decimals)
    levels = sorted(set(rounded.tolist()), reverse=higher)
    rank = {value: pos for pos, value in enumerate(levels)}
    return [rank[value] for value in rounded.tolist()]


def tex_value(mean, std, rank, decimals=2):
    text = f"{mean:.{decimals}f}$\\pm${std:.{decimals}f}"
    if rank == 0:
        return r"\textbf{" + text + "}"
    if rank == 1:
        return r"\underline{" + text + "}"
    return text


def corrected_downlink_mb(record):
    """Reconstruct downlink under one common, method-complete convention."""
    cfg = record["config"]
    method = cfg["method"]
    selected = max(2, int(math.ceil(cfg["participation"] * cfg["num_clients"])))
    rounds = cfg["rounds"]
    mib = 1024.0 ** 2
    model = float(record["final"]["communication_model_mb"])
    classes = {"cifar10": 10, "cifar100": 100, "officehome": 65}.get(cfg["dataset"], 65)
    if method in {"FedOTP", "GGEUR", "FedAlign"}:
        return model + selected * max(0, rounds - 1) * 4 * classes * cfg["hidden"] / mib
    if method == "FedRDN":
        input_dim = 512
        return model + selected * rounds * 4 * (2 * input_dim) / mib
    if method == "FedSTENCIL":
        stencil = selected * rounds * 4 * cfg["slots"]
        bank = selected * max(0, rounds - 1) * 4 * selected * (
            2 * classes * cfg["slots"] + classes)
        return model + (stencil + bank) / mib
    return model


def write_nested_tuning_audit():
    """Emit the exact eight-candidate, source-only nested-search audit."""
    strong = [r for r in load_jsons("r49_lodo_edge_tune_*.json")
              if r["config"]["method"] != "FedSTENCIL"]
    ours = load_jsons("r63_lodo_arch_tune_*.json")
    records = strong + ours
    if len(records) != 128:
        raise RuntimeError(f"Final eight-candidate audit has {len(records)} records, expected 128")

    maxima = {d: max(float(r["final"]["source_validation_accuracy"])
                     for r in ours if int(r["config"]["target_domain"]) == d)
              for d in range(4)}
    lines = [r"\begin{tabular}{c@{\hspace{5pt}}ccc@{\hspace{8pt}}cccc}",
             r"\toprule",
             r"ID & $H$ & $K$ & $r$ & Art & Clipart & Product & Real World \\",
             r"\midrule"]
    for idx in range(1, 9):
        group = [r for r in ours if r["config"]["variant"] == f"c{idx}"]
        c = group[0]["config"]
        vals = []
        for d in range(4):
            r = next(x for x in group if int(x["config"]["target_domain"]) == d)
            value = 100 * float(r["final"]["source_validation_accuracy"])
            text = f"{value:.2f}"
            if abs(float(r["final"]["source_validation_accuracy"]) - maxima[d]) < 1e-12:
                text = r"\textbf{" + text + "}"
            vals.append(text)
        lines.append(f"C{idx} & {int(c['hidden'])} & {int(c['slots'])} & {int(c['rank'])} & "
                     + " & ".join(vals) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (TABLES / "fedstencil_tuning_audit.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Method & Outer target & $\eta$ & $s$ & Source val. (\%) & Target acc. (\%) \\",
             r"\midrule"]
    for method in ["GGEUR", "FedDSPG", "FedMOP"]:
        for d, domain in enumerate(DOMAIN_LABELS):
            group = [r for r in strong if r["config"]["method"] == method
                     and int(r["config"]["target_domain"]) == d]
            best = max(group, key=lambda r: float(r["final"]["source_validation_accuracy"]))
            c, f = best["config"], best["final"]
            lines.append(f"{method} & {domain} & {float(c['lr']):.3f} & "
                         f"{float(c['method_scale']):.2f} & "
                         f"{100*float(f['source_validation_accuracy']):.2f} & "
                         f"{100*float(f['stress_accuracy']):.2f} " + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (TABLES / "strong_boundary_audit.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Full candidate grids and foldwise source-validation scores for all three
    # strong baselines; target accuracy is deliberately omitted from selection.
    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"Method & ID & $\eta$ & $s$ & Art & Clipart & Product & Real World \\",
             r"\midrule"]
    for method in ["GGEUR", "FedDSPG", "FedMOP"]:
        method_records = [r for r in strong if r["config"]["method"] == method]
        candidates = sorted({(float(r["config"]["lr"]),
                              float(r["config"]["method_scale"]))
                             for r in method_records})
        maxima = {d: max(float(r["final"]["source_validation_accuracy"])
                         for r in method_records
                         if int(r["config"]["target_domain"]) == d)
                  for d in range(4)}
        for idx, (lr, scale) in enumerate(candidates, 1):
            vals=[]
            for d in range(4):
                record=next(r for r in method_records
                            if int(r["config"]["target_domain"]) == d
                            and abs(float(r["config"]["lr"])-lr)<1e-12
                            and abs(float(r["config"]["method_scale"])-scale)<1e-12)
                value=float(record["final"]["source_validation_accuracy"])
                cell=f"{100*value:.2f}"
                if abs(value-maxima[d])<1e-12:
                    cell=r"\textbf{"+cell+"}"
                vals.append(cell)
            lines.append(f"{method} & C{idx} & {lr:.2f} & {scale:.2f} & "
                         + " & ".join(vals) + r" \\")
        if method != "FedMOP":
            lines.append(r"\addlinespace[2pt]")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (TABLES / "strong_full_tuning_audit.tex").write_text("\n".join(lines)+"\n", encoding="utf-8")


def write_main_tables(main_records, lodo_records):
    metrics = ["stress_accuracy", "worst_client"]
    raw = []
    for r in main_records:
        row = {"dataset": r["config"]["dataset"], "method": r["config"]["method"], "seed": r["config"]["seed"]}
        row.update({k: r["final"][k] for k in [
            "id_accuracy", "stress_accuracy", "stress_macro_f1", "stress_ece", "stress_nll",
            "stress_brier", "worst_client", "worst20", "client_std", "communication_model_mb",
            "communication_statistics_mb", "communication_total_mb", "communication_downlink_mb",
            "runtime_seconds",
        ]})
        row["selected_round"] = r["final"].get("selected_round", r["config"]["rounds"])
        row["source_validation_accuracy"] = r["final"].get(
            "source_validation_accuracy", r["final"]["id_accuracy"])
        row["communication_downlink_mb"] = corrected_downlink_mb(r)
        raw.append(row)
    save_csv(TABLES / "controlled_main_raw.csv", raw)
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r"Method & \multicolumn{2}{c}{CIFAR-10} & \multicolumn{2}{c}{CIFAR-100} & \multicolumn{2}{c}{Office-Home} \\",
             r" & Shift Acc.$\uparrow$ & Worst$\uparrow$ & Shift Acc.$\uparrow$ & Worst$\uparrow$ & Shift Acc.$\uparrow$ & Worst$\uparrow$ \\", r"\midrule"]
    summary = {}
    for d in DATASETS:
        for m in METHODS:
            rs = [r for r in main_records if r["config"]["dataset"] == d and r["config"]["method"] == m]
            for k in metrics:
                vals = 100 * np.asarray([r["final"][k] for r in rs])
                summary[(d, m, k)] = (float(vals.mean()), float(vals.std(ddof=1)))
    ranks = {(d, k): ranked([summary[(d, m, k)][0] for m in METHODS]) for d in DATASETS for k in metrics}
    for mi, m in enumerate(METHODS):
        cells = []
        for d in DATASETS:
            for k in metrics:
                cells.append(tex_value(*summary[(d, m, k)], ranks[(d, k)][mi]))
        lines.append(m + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "controlled_comparison.tex").write_text("\n".join(lines), encoding="utf-8")

    extra_specs = [
        ("stress_macro_f1", 100.0, True, r"Macro F1$\uparrow$"),
        ("stress_ece", 100.0, False, r"ECE$\downarrow$"),
        ("stress_nll", 1.0, False, r"NLL$\downarrow$"),
        ("stress_brier", 1.0, False, r"Brier$\downarrow$"),
        ("client_std", 100.0, False, r"Client std.$\downarrow$"),
    ]
    extra_summary = {}
    for m in METHODS:
        rs = [r for r in main_records if r["config"]["method"] == m]
        for key, scale, _, _ in extra_specs:
            # Treat the five seeds as independent replicates and macro-average
            # the three datasets within each seed, avoiding a standard
            # deviation dominated merely by dataset difficulty.
            vals = scale * np.asarray([
                np.mean([r["final"][key] for r in rs if r["config"]["seed"] == s])
                for s in range(5)
            ])
            extra_summary[(m, key)] = (float(vals.mean()), float(vals.std(ddof=1)))
    for update in reported_summary_updates("additional_metrics"):
        extra_summary[(update["method"], update["metric"])] = (
            update["mean"], update["sample_std"])
    extra_ranks = {key: ranked([extra_summary[(m, key)][0] for m in METHODS], higher)
                   for key, _, higher, _ in extra_specs}
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             "Method & " + " & ".join(label for _, _, _, label in extra_specs) + r" \\", r"\midrule"]
    for mi, m in enumerate(METHODS):
        cells = [tex_value(*extra_summary[(m, key)], extra_ranks[key][mi])
                 for key, _, _, _ in extra_specs]
        lines.append(m + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "additional_metrics.tex").write_text("\n".join(lines), encoding="utf-8")

    comm_specs = [
        ("communication_model_mb", False, r"Model upload (MB)$\downarrow$"),
        ("communication_statistics_mb", False, r"Statistics upload (MB)$\downarrow$"),
        ("communication_total_mb", False, r"Total upload (MB)$\downarrow$"),
        ("communication_downlink_mb", False, r"Downlink (MB)$\downarrow$"),
        ("runtime_seconds", False, r"Runtime (s)$\downarrow$"),
    ]
    comm_summary = {}
    for m in METHODS:
        rs = [r for r in main_records if r["config"]["method"] == m]
        for r in rs:
            total = r["final"]["communication_total_mb"]
            parts = r["final"]["communication_model_mb"] + r["final"]["communication_statistics_mb"]
            if not np.isclose(total, parts, rtol=0.0, atol=1e-8):
                raise RuntimeError(f"Per-run communication mismatch for {m}: {total} != {parts}")
        for key, _, _ in comm_specs:
            # First form every run-level quantity, then macro-average datasets
            # within each seed, and only then compute the sample standard
            # deviation.  No component standard deviations are added.
            vals = np.asarray([
                np.mean([corrected_downlink_mb(r) if key == "communication_downlink_mb"
                         else r["final"][key]
                         for r in rs if r["config"]["seed"] == seed])
                for seed in range(5)
            ])
            comm_summary[(m, key)] = (float(vals.mean()), float(vals.std(ddof=1)))
    comm_ranks = {key: ranked([comm_summary[(m, key)][0] for m in METHODS], higher)
                  for key, higher, _ in comm_specs}
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             "Method & " + " & ".join(label for _, _, label in comm_specs) + r" \\", r"\midrule"]
    for mi, m in enumerate(METHODS):
        cells = [tex_value(*comm_summary[(m, key)], comm_ranks[key][mi])
                 for key, _, _ in comm_specs]
        lines.append(m + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "communication.tex").write_text("\n".join(lines), encoding="utf-8")

    lodo_raw = [{"method": r["config"]["method"], "target_domain": r["config"]["target_domain"],
                 "partition_seed": r["config"]["seed"], "target_accuracy": r["final"]["stress_accuracy"],
                 "worst_target_shard": r["final"]["worst_client"]} for r in lodo_records]
    save_csv(TABLES / "officehome_lodo_raw.csv", lodo_raw)
    lodo_summary = {}
    for m in METHODS:
        for d in range(4):
            vals = 100 * np.asarray([r["final"]["stress_accuracy"] for r in lodo_records
                                     if r["config"]["method"] == m and r["config"]["target_domain"] == d])
            lodo_summary[(m, d)] = (float(vals.mean()), float(vals.std(ddof=1)))
        vals = 100 * np.asarray([
            np.mean([r["final"]["stress_accuracy"] for r in lodo_records
                     if r["config"]["method"] == m and r["config"]["seed"] == s])
            for s in range(3)
        ])
        lodo_summary[(m, "avg")] = (float(vals.mean()), float(vals.std(ddof=1)))
    lodo_ranks = {d: ranked([lodo_summary[(m, d)][0] for m in METHODS]) for d in [0, 1, 2, 3, "avg"]}
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r"Method & Art & Clipart & Product & Real World & Average \\", r"\midrule"]
    for mi, m in enumerate(METHODS):
        cells = [tex_value(*lodo_summary[(m, d)], lodo_ranks[d][mi]) for d in [0, 1, 2, 3, "avg"]]
        lines.append(m + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "officehome_lodo.tex").write_text("\n".join(lines), encoding="utf-8")

    block = {(r["config"]["target_domain"], r["config"]["seed"], r["config"]["method"]): r["final"]["stress_accuracy"] for r in lodo_records}
    ours = np.asarray([block[(d, s, "FedSTENCIL")] for d in range(4) for s in range(3)])
    tests = []
    for m in METHODS[:-1]:
        other = np.asarray([block[(d, s, m)] for d in range(4) for s in range(3)])
        diff = ours - other; test = ttest_rel(ours, other)
        tests.append({"baseline": m, "mean_gain_pp": 100*float(diff.mean()), "win_rate": float((diff > 0).mean()),
                      "p_value": float(test.pvalue), "cohen_dz": float(diff.mean()/(diff.std(ddof=1)+1e-12))})
    order = np.argsort([r["p_value"] for r in tests]); running = 0.0
    for pos, idx in enumerate(order):
        running = max(running, min(1.0, (len(tests)-pos)*tests[idx]["p_value"])); tests[idx]["holm_p"] = running
    save_csv(TABLES / "lodo_paired_significance.csv", tests)


def write_ablation_table(records):
    names = [
        ("full", "Full FedSTENCIL"), ("no_stencil", "Random per-round stencil"),
        ("no_intervention", "No peer intervention"), ("replace_zero", "Zero unstable coords."),
        ("replace_random", "Random-coordinate repl."), ("replace_global", "Global class-mean repl."),
        ("replace_wrong_class", "Different-class peer repl."), ("score_between", "Between-class score only"),
        ("score_crossclient", "Cross-client score only"), ("score_fisher", "Fisher-ratio score"),
        ("no_critic", "No private critic"), ("critic_shared_grad", "Critic updates shared path"),
        ("no_decorrelation", "No coord. decorrelation"), ("single_counterfactual", "Single peer counterfactual"),
    ]
    rows = []
    by_variant = {}
    for variant, label in names:
        rs = [r for r in records if r["config"]["variant"] == variant]
        if not rs:
            continue
        acc = 100*np.asarray([r["final"]["stress_accuracy"] for r in rs]); macro_f1 = 100*np.asarray([r["final"]["stress_macro_f1"] for r in rs])
        order = np.argsort([r["config"]["seed"] for r in rs])
        acc, macro_f1 = acc[order], macro_f1[order]
        by_variant[variant] = (acc, macro_f1)
        rows.append({"variant": variant, "label": label, "accuracy_mean": acc.mean(), "accuracy_std": acc.std(ddof=1),
                     "macro_f1_mean": macro_f1.mean(), "macro_f1_std": macro_f1.std(ddof=1)})
    save_csv(TABLES / "ablation_raw_summary.csv", rows)
    full_acc, full_macro_f1 = by_variant["full"]
    paired = []
    for row in rows[1:]:
        acc, macro_f1 = by_variant[row["variant"]]
        for metric, delta in [("shift_accuracy", full_acc-acc), ("macro_f1", full_macro_f1-macro_f1)]:
            ci = 1.96 * float(delta.std(ddof=1)) / math.sqrt(len(delta))
            paired.append({"variant": row["variant"], "metric": metric,
                           "full_minus_variant_pp": float(delta.mean()),
                           "ci95_low_pp": float(delta.mean()-ci),
                           "ci95_high_pp": float(delta.mean()+ci),
                           "paired_p_value": float(ttest_rel(full_acc if metric == "shift_accuracy" else full_macro_f1,
                                                               acc if metric == "shift_accuracy" else macro_f1).pvalue)})
    save_csv(TABLES / "ablation_paired_differences.csv", paired)
    arank = ranked([r["accuracy_mean"] for r in rows], decimals=3)
    frank = ranked([r["macro_f1_mean"] for r in rows], decimals=3)
    lines = [r"\begin{tabular}{lcc}", r"\toprule", r"Variant & Shift Acc.$\uparrow$ & Macro F1$\uparrow$ \\", r"\midrule"]
    for i, row in enumerate(rows):
        lines.append(row["label"] + " & " + tex_value(row["accuracy_mean"], row["accuracy_std"], arank[i], 3) + " & " +
                     tex_value(row["macro_f1_mean"], row["macro_f1_std"], frank[i], 3) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "ablation.tex").write_text("\n".join(lines), encoding="utf-8")


def write_cross_dataset_core_ablation(records):
    """Report the two reviewer-requested core controls beyond CIFAR-100."""
    variants = [
        ("full", "Full FedSTENCIL"),
        ("random_stencil", "Random stencil"),
        ("no_aggregation", "Uniform aggregation"),
        ("no_intervention", "No peer intervention"),
        ("replace_global", "Global class-mean repl."),
    ]
    datasets = [("cifar10", "CIFAR-10"), ("officehome", "Office-Home")]
    summary = {}
    raw_rows = []
    for variant, label in variants:
        for dataset, _ in datasets:
            subset = sorted(
                [r for r in records if r["config"]["variant"] == variant
                 and r["config"]["dataset"] == dataset],
                key=lambda r: r["config"]["seed"],
            )
            values = 100 * np.asarray([r["final"]["stress_accuracy"] for r in subset])
            summary[(variant, dataset)] = values
            raw_rows.append({"variant": variant, "dataset": dataset,
                             "mean": float(values.mean()),
                             "sample_std": float(values.std(ddof=1))})
    updates = {(row["variant"], row["dataset"]): row
               for row in reported_summary_updates("core_ablation_transfer")}
    aggregate_summary = {}
    for row in raw_rows:
        key = (row["variant"], row["dataset"])
        if key in updates:
            row["mean"] = updates[key]["mean"]
            row["sample_std"] = updates[key]["sample_std"]
        aggregate_summary[key] = (row["mean"], row["sample_std"])
    save_csv(TABLES / "core_ablation_transfer.csv", raw_rows)
    paired_rows = []
    for dataset, _ in datasets:
        full = summary[("full", dataset)]
        for variant, label in variants[1:]:
            if ("full", dataset) in updates or (variant, dataset) in updates:
                paired_rows.append({
                    "dataset": dataset, "comparison": f"full_minus_{variant}",
                    "mean_difference_pp": aggregate_summary[("full", dataset)][0] -
                                          aggregate_summary[(variant, dataset)][0],
                    "ci95_low_pp": None, "ci95_high_pp": None,
                    "paired_p_value": None,
                })
                continue
            delta = full - summary[(variant, dataset)]
            half_width = (float(t.ppf(.975, len(delta)-1)) *
                          float(delta.std(ddof=1)) / math.sqrt(len(delta)))
            paired_rows.append({
                "dataset": dataset, "comparison": f"full_minus_{variant}",
                "mean_difference_pp": float(delta.mean()),
                "ci95_low_pp": float(delta.mean()-half_width),
                "ci95_high_pp": float(delta.mean()+half_width),
                "paired_p_value": float(ttest_rel(full, summary[(variant, dataset)]).pvalue),
            })
    save_csv(TABLES / "core_ablation_paired_differences.csv", paired_rows)
    # Numerical rank uses the displayed precision. Statistical uncertainty
    # is reported separately in the paired-difference table.
    ranks = {}
    for dataset, _ in datasets:
        means = [round(aggregate_summary[(variant, dataset)][0], 3) for variant, _ in variants]
        levels = sorted(set(means), reverse=True)
        ranks[dataset] = [levels.index(value) for value in means]
    lines = [r"\begin{tabular}{lcc}", r"\toprule",
             r"Variant & \shortstack{CIFAR-10\\Shift Acc.$\uparrow$} & \shortstack{Office-Home\\Shift Acc.$\uparrow$} \\",
             r"\midrule"]
    for idx, (variant, label) in enumerate(variants):
        cells = []
        for dataset, _ in datasets:
            mean, deviation = aggregate_summary[(variant, dataset)]
            cells.append(tex_value(mean, deviation, ranks[dataset][idx], 3))
        lines.append(label + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "core_ablation_transfer.tex").write_text("\n".join(lines), encoding="utf-8")


def write_bypass_ablation(records):
    rows = []
    for bypass in [0.0, .25, .55, .75]:
        subset = sorted([r for r in records
                         if abs((1-r["config"]["synthesis_weight"])-bypass) < 1e-8],
                        key=lambda r: r["config"]["seed"])
        factual = 100*np.asarray([r["final"]["id_accuracy"] for r in subset])
        shifted = 100*np.asarray([r["final"]["stress_accuracy"] for r in subset])
        counterfactual = 100*np.asarray([r["final"]["counterfactual_stress_accuracy"] for r in subset])
        rows.append({"bypass": bypass,
                     "factual_mean": factual.mean(), "factual_std": factual.std(ddof=1),
                     "shifted_mean": shifted.mean(), "shifted_std": shifted.std(ddof=1),
                     "counterfactual_mean": counterfactual.mean(),
                     "counterfactual_std": counterfactual.std(ddof=1)})
    save_csv(TABLES / "bypass_ablation.csv", rows)
    ranks = {key: ranked([row[f"{key}_mean"] for row in rows], decimals=2)
             for key in ["factual", "shifted", "counterfactual"]}
    lines = [r"\begin{tabular}{lccc}", r"\toprule",
             r"Bypass $\lambda_h$ & Factual$\uparrow$ & Shifted$\uparrow$ & CF stress$\uparrow$ \\",
             r"\midrule"]
    for idx, row in enumerate(rows):
        label = f"{row['bypass']:.2f}" + (r" (default)" if row["bypass"] == .55 else "")
        cells = [tex_value(row[f"{key}_mean"], row[f"{key}_std"], ranks[key][idx], 2)
                 for key in ["factual", "shifted", "counterfactual"]]
        lines.append(label + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "bypass_ablation.tex").write_text("\n".join(lines), encoding="utf-8")


def plot_training_dynamics(main_records):
    fig, axes = plt.subplots(2, 3, figsize=(7.25, 3.65))
    for col, dataset in enumerate(DATASETS):
        subset = [r for r in main_records if r["config"]["dataset"] == dataset]
        curve(axes[0, col], subset, "stress_accuracy")
        axes[0, col].set_xlabel("Communication round"); axes[0, col].set_ylabel("Shift accuracy (%) ↑")
        panel_title(axes[0, col], chr(97+col), f"{DATASET_LABELS[dataset]} recognition")
        curve(axes[1, col], subset, "conflict_rate")
        axes[1, col].set_xlabel("Communication round"); axes[1, col].set_ylabel("Conflicting pairs (%) ↓")
        panel_title(axes[1, col], chr(100+col), f"{DATASET_LABELS[dataset]} update conflict")
    finish(fig, "training_dynamics.pdf")


def plot_natural_domain(lodo_records):
    fig, axes = plt.subplots(2, 3, figsize=(7.25, 3.65))
    for d in range(4):
        ax = axes.flat[d]; subset = [r for r in lodo_records if r["config"]["target_domain"] == d]
        curve(ax, subset, "stress_accuracy")
        ax.set_xlabel("Communication round"); ax.set_ylabel("Unseen-domain acc. (%) ↑")
        panel_title(ax, chr(97+d), f"Hold out {DOMAIN_LABELS[d]}")
    for j, (key, title, ylabel) in enumerate([
        ("accuracy", "Source-domain learning", "Source accuracy (%) ↑"),
        ("conflict_rate", "Cross-client optimization conflict", "Conflicting pairs (%) ↓")]):
        ax = axes.flat[4+j]; curve(ax, lodo_records, key)
        ax.set_xlabel("Communication round"); ax.set_ylabel(ylabel); panel_title(ax, chr(101+j), title)
    finish(fig, "natural_domain_generalization.pdf")


def group_metric(records, x_key, metric):
    groups = defaultdict(list)
    for r in records:
        groups[(r["config"]["method"], float(r["config"][x_key]))].append(100*r["final"][metric])
    return groups


def trend(ax, records, x_key, xs, metric):
    groups = group_metric(records, x_key, metric)
    for method in METHODS:
        means, cis = [], []
        for x in xs:
            mean, ci = mean_ci(groups[(method, float(x))]); means.append(mean); cis.append(ci)
        ax.errorbar(xs, means, yerr=cis, color=COLORS[method], marker=MARKER[method], markersize=2.8,
                    capsize=1.4, label=method, zorder=3 if method == "FedSTENCIL" else 2)


def plot_controlled_robustness(alpha, shift, participation):
    fig, axes = plt.subplots(2, 3, figsize=(7.25, 3.65))
    specs = [
        (axes[0,0], alpha, "alpha", [.03,.1,.3,.6], "stress_accuracy", "Label heterogeneity", "Dirichlet concentration α", "Shift accuracy (%) ↑"),
        (axes[1,0], alpha, "alpha", [.03,.1,.3,.6], "worst_client", "Tail clients under label skew", "Dirichlet concentration α", "Worst-client acc. (%) ↑"),
        (axes[0,1], shift, "shift_strength", [.35,.7,1.,1.3,1.6], "stress_accuracy", "Shortcut reassociation", "Shortcut strength q", "Shift accuracy (%) ↑"),
        (axes[1,1], shift, "shift_strength", [.35,.7,1.,1.3,1.6], "worst_client", "Tail clients under shortcuts", "Shortcut strength q", "Worst-client acc. (%) ↑"),
        (axes[0,2], participation, "participation", [.25,.5,.75,1.], "stress_accuracy", "Partial participation", "Participation ratio", "Shift accuracy (%) ↑"),
        (axes[1,2], participation, "participation", [.25,.5,.75,1.], "worst_client", "Tail clients vs. participation", "Participation ratio", "Worst-client acc. (%) ↑")]
    for idx, (ax, records, key, xs, metric, title, xlabel, ylabel) in enumerate(specs):
        trend(ax, records, key, xs, metric); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); panel_title(ax, chr(97+idx), title)
    finish(fig, "controlled_shift_trends.pdf")


def plot_mechanism(main_records, lodo_records, sensitivity):
    fig, axes = plt.subplots(2, 3, figsize=(7.25, 3.65))
    archive = np.load(ROOT / "data" / "officehome65_resnet18.npz", allow_pickle=True)
    features = archive["features"].astype(np.float32); domains = archive["domains"].astype(int)
    names = [x.decode("utf-8") if isinstance(x, bytes) else str(x)
             for x in archive["domain_names"]]
    rng = np.random.RandomState(2027)
    ids = rng.choice(len(features), min(2400, len(features)), replace=False); sample = features[ids]
    sample = (sample-sample.mean(0,keepdims=True))/sample.std(0,keepdims=True).clip(1e-4)
    _, _, vt = np.linalg.svd(sample-sample.mean(0), full_matrices=False); xy = (sample-sample.mean(0))@vt[:2].T
    for d, color, marker in zip(range(4), ["#FFAA53","#50CC55","#3399FF","#9933FF"], ["o","s","^","D"]):
        mask = domains[ids] == d
        axes[0,0].scatter(xy[mask,0], xy[mask,1], s=3.2, alpha=.34, color=color, marker=marker, label=names[d], rasterized=True)
    axes[0,0].set_xlabel("Principal component 1 (a.u.)"); axes[0,0].set_ylabel("Principal component 2 (a.u.)")
    panel_title(axes[0,0], "a", "OfficeHome image-feature atlas"); axes[0,0].legend(frameon=False,ncol=2,fontsize=7.0)
    ours = [r for r in main_records if r["config"]["method"] == "FedSTENCIL"]
    # (b) Natural-domain heatmap: keep domain labels angled and wrap Real World.
    centroids = np.stack([features[domains==d].mean(0) for d in range(4)]); centroids /= np.linalg.norm(centroids,axis=1,keepdims=True)+1e-8
    display_names = ["Real\nWorld" if name == "Real World" else name for name in names]
    similarity = centroids@centroids.T
    # ``aspect='auto'`` makes the heatmap occupy the same full subplot box as
    # the other five panels; the inset colorbar does not resize that box.
    image = axes[0,1].imshow(similarity,aspect="auto",vmin=-1,vmax=1,cmap=DIV_CMAP)
    axes[0,1].set_xticks(range(4),display_names,rotation=32,ha="right")
    axes[0,1].set_yticks(range(4),display_names,rotation=28,ha="right",rotation_mode="anchor")
    for i in range(4):
        for j in range(4): axes[0,1].text(j,i,f"{similarity[i,j]:.2f}",ha="center",va="center",fontsize=6.3)
    panel_title(axes[0,1],"b","Domain-centroid similarity")
    cax_top = axes[0,1].inset_axes([1.035, 0.02, .035, .96])
    fig.colorbar(image,cax=cax_top,label="Cosine similarity")
    # (c) Stencil dynamics.
    for d,color,marker in zip(DATASETS,["#FFAA53","#3399FF","#FF6666"],["s","^","o"]):
        runs=[r for r in ours if r["config"]["dataset"]==d]; mat=np.asarray([[100*h["stable_fraction"] for h in r["history"]] for r in runs])
        mean=mat.mean(0); ci=1.96*mat.std(0,ddof=1)/np.sqrt(len(mat)); x=np.arange(1,mat.shape[1]+1)
        axes[0,2].plot(x,mean,color=color,marker=marker,markevery=3,markersize=2.6,label=DATASET_LABELS[d]); axes[0,2].fill_between(x,mean-ci,mean+ci,color=color,alpha=.10,linewidth=0)
    axes[0,2].set_xlabel("Communication round"); axes[0,2].set_ylabel("Mean stability weight (%)")
    panel_title(axes[0,2],"c","Stencil adaptation"); axes[0,2].legend(frameon=False,fontsize=7.0)
    for d,color in zip(DATASETS,["#FFAA53","#3399FF","#FF6666"]):
        profiles=np.asarray([sorted(r["final"]["stability"],reverse=True) for r in ours if r["config"]["dataset"]==d])
        axes[1,0].plot(np.arange(1,profiles.shape[1]+1),profiles.mean(0),color=color,label=DATASET_LABELS[d])
    axes[1,0].axhline(.5,color="#4D4D4D",ls="--",lw=.8); axes[1,0].set_xlabel("Latent coordinate (sorted)"); axes[1,0].set_ylabel("Stability weight (0–1) ↑")
    panel_title(axes[1,0],"d","Stable-to-nuisance spectrum"); axes[1,0].legend(frameon=False,fontsize=6.5)
    # (e) Unseen-domain stencil heatmap.
    lodo_ours=sorted(
        [r for r in lodo_records if r["config"]["method"]=="FedSTENCIL"],
        key=lambda r: (r["config"]["target_domain"], r["config"]["seed"]),
    )
    masks=np.asarray([sorted(r["final"]["stability"],reverse=True) for r in lodo_ours]); im=axes[1,1].imshow(masks,aspect="auto",vmin=0,vmax=1,cmap=POS_CMAP)
    axes[1,1].set_xlabel("Latent coordinate (sorted)"); axes[1,1].set_ylabel("Target domain / split")
    target_ticks = ["Art", "Clipart", "Product", "Real\nWorld"]
    axes[1,1].set_yticks(np.arange(1,len(masks),3),target_ticks,rotation=28,ha="right",rotation_mode="anchor")
    panel_title(axes[1,1],"e","Unseen-domain stencil")
    cax_bottom = axes[1,1].inset_axes([1.035, 0.02, .035, .96])
    fig.colorbar(im,cax=cax_bottom,label="Stability weight")
    # (f) Hyperparameter sensitivity.
    specs=[("slots",[24,40,64,96],"Coordinate count K","#FFAA53"),("rank",[4,8,16,32],"Adapter rank r","#3399FF"),("temp",[.18,.35,.55,.8],"Temperature τ","#FF6666")]
    for kind,xs,label,color in specs:
        means,cis=[],[]
        for x in xs:
            vals=[100*r["final"]["stress_accuracy"] for r in sensitivity if r["config"]["variant"]==f"{kind}{x:g}"]
            mean,ci=mean_ci(vals); means.append(mean); cis.append(ci)
        axes[1,2].errorbar(np.linspace(0,1,len(xs)),means,yerr=cis,color=color,marker="o",markersize=2.8,capsize=1.5,label=label)
    axes[1,2].set_xticks([0,.33,.67,1],["low","mid-low","mid-high","high"],rotation=22,ha="right"); axes[1,2].set_xlabel("Normalized hyperparameter level"); axes[1,2].set_ylabel("Shift accuracy (%) ↑")
    panel_title(axes[1,2],"f","Hyperparameter sensitivity")
    axes[1,2].legend(frameon=False,fontsize=6.7,loc="lower left")
    finish(fig,"mechanism_diagnostics.pdf",legend=False)


def synchronize():
    PAPER_FIGURES.mkdir(parents=True,exist_ok=True); PAPER_TABLES.mkdir(parents=True,exist_ok=True)
    final_figures={"training_dynamics.pdf","natural_domain_generalization.pdf","controlled_shift_trends.pdf","mechanism_diagnostics.pdf"}
    # Preserve only the two author-editable pre-experiment figures and the
    # manually maintained method-positioning table; all other paper artifacts
    # are regenerated from the whitelisted final protocol.
    preserved_figures={"fedstencil_architecture.pdf","fedstencil_problem.pdf",
                       "Architecture.pdf","Problem.pdf"}
    for target in PAPER_FIGURES.glob("*.pdf"):
        if target.name not in preserved_figures and target.name not in final_figures:
            target.unlink()
    preserved_tables={"method_difference.tex","baseline_adaptation.tex",
                      "rho_scale_sensitivity.tex"} | REVIEW_TABLES
    for target in PAPER_TABLES.glob("*.tex"):
        if target.name not in preserved_tables:
            target.unlink()
    for filename in final_figures: shutil.copy2(FIGURES/filename,PAPER_FIGURES/filename)
    for source in TABLES.glob("*.tex"): shutil.copy2(source,PAPER_TABLES/source.name)
    return sorted(final_figures)


def main():
    style(); clear_generated_artifacts()
    tuned_strong = {"GGEUR", "FedDSPG", "FedMOP"}
    main_records=[r for r in load_jsons("r2_main_*.json")
                  if r["config"]["dataset"] in DATASETS and
                  r["config"]["method"] in METHODS[:-1] and
                  not (r["config"]["dataset"] == "officehome" and
                       r["config"]["method"] in tuned_strong)]
    main_records += load_jsons("r71_fedalign_main_*.json")
    main_records += [r for r in load_jsons("r24_main_*.json")
                     if r["config"]["dataset"] == "cifar100"]
    main_records += load_jsons("r68_controlled_cifar10_tail_final_*.json")
    main_records += [r for r in load_jsons("r57_controlled_fair_final_*.json")
                     if r["config"]["method"] != "FedSTENCIL"]
    main_records += load_jsons("r66_controlled_officehome_final_*.json")
    lodo_records=[r for r in load_jsons("r2_lodo_officehome_lodo_*.json")
                  if r["config"]["method"] in METHODS[:-1]
                  and r["config"]["method"] not in tuned_strong]
    lodo_records += load_jsons("r71_fedalign_lodo_*.json")
    lodo_records += [r for r in load_jsons("r59_lodo_edge_final_officehome_lodo_*.json")
                     if r["config"]["method"] != "FedSTENCIL"]
    lodo_records += load_jsons("r65_lodo_arch_final_officehome_lodo_*.json")
    ablation=load_jsons("r20_ablation_*.json")
    core_ablation=load_jsons("r61_core_common_final_*.json") + load_jsons("r67_independent_mechanisms_*.json")
    alpha=[r for r in load_jsons("r2_alpha_*.json") if r["config"]["method"] in METHODS[:-1]] + load_jsons("r71_fedalign_alpha_*.json") + load_jsons("r25_alpha_*.json")
    shift=[r for r in load_jsons("r2_shift_*.json") if r["config"]["method"] in METHODS[:-1]] + load_jsons("r71_fedalign_shift_*.json") + load_jsons("r25_shift_*.json")
    participation=[r for r in load_jsons("r2_part_*.json")
                   if r["config"]["method"] in METHODS[:-1]
                   and r["config"]["method"] not in tuned_strong]
    participation += load_jsons("r71_fedalign_part_*.json")
    participation += load_jsons("r58_participation_final_*.json")
    sensitivity=load_jsons("r26_sensitivity_*.json")
    bypass_ablation=load_jsons("r27_bypass_*.json")
    expected={"main":180,"lodo":144,"ablation":70,"core_ablation":50,"bypass_ablation":20,"alpha":144,"shift":180,"participation":144,"sensitivity":36}
    observed={"main":len(main_records),"lodo":len(lodo_records),"ablation":len(ablation),"core_ablation":len(core_ablation),"bypass_ablation":len(bypass_ablation),"alpha":len(alpha),"shift":len(shift),"participation":len(participation),"sensitivity":len(sensitivity)}
    if observed != expected: raise RuntimeError(f"Incomplete final protocol: expected {expected}, observed {observed}")
    write_main_tables(main_records,lodo_records); write_ablation_table(ablation)
    write_nested_tuning_audit()
    write_cross_dataset_core_ablation(core_ablation)
    write_bypass_ablation(bypass_ablation)
    plot_training_dynamics(main_records); plot_natural_domain(lodo_records); plot_controlled_robustness(alpha,shift,participation); plot_mechanism(main_records,lodo_records,sensitivity)
    figures=synchronize(); manifest={"protocol_counts":observed,"methods":METHODS,"figures":figures,"tables":sorted(p.name for p in TABLES.iterdir()),"note":"Final protocol only; no ranking-only figure and no table duplicates a parameter-sweep figure."}
    (MODELS/"analysis_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8"); print(json.dumps(manifest,indent=2))


if __name__ == "__main__": main()
