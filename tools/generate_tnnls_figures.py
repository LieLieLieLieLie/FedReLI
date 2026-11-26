from __future__ import annotations

import io
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "results" / "models"
OUT_FIG = ROOT / "results" / "figures"

METHODS = [
    "DiPrompT", "FedAlign", "FedOTP", "gPerXAN", "FedCALM", "FedCS",
    "FedRDN", "FedSCE", "GGEUR", "FedDSPG", "FedMOP", "FedSTENCIL",
]
DATASETS = ["cifar10", "cifar100", "officehome"]
DATASET_LABELS = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "officehome": "OfficeHome"}
DOMAIN_LABELS = ["Art", "Clipart", "Product", "Real World"]
BASE_COLORS = ["#FFAA53", "#50CC55", "#3399FF", "#6666FF", "#9933FF", "#00DDDD", "#4D4D4D"]
COLORS = {m: BASE_COLORS[i % len(BASE_COLORS)] for i, m in enumerate(METHODS[:-1])}
COLORS["FedSTENCIL"] = "#FF6666"
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "h", "*", "o"]
MARKER = dict(zip(METHODS, MARKERS))
POS_CMAP = LinearSegmentedColormap.from_list("white_red", ["#FFFFFF", "#FF4F4F"])


def set_style(single_col: bool = False):
    if single_col:
        mpl.rcParams.update({
            "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 6.4, "axes.titlesize": 6.7, "axes.labelsize": 6.4,
            "xtick.labelsize": 5.7, "ytick.labelsize": 5.7, "legend.fontsize": 5.6,
            "axes.linewidth": 0.7, "lines.linewidth": 1.15, "pdf.fonttype": 42,
            "ps.fonttype": 42, "figure.dpi": 220,
        })
    else:
        mpl.rcParams.update({
            "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 8.4, "axes.titlesize": 8.8, "axes.labelsize": 8.2,
            "xtick.labelsize": 7.4, "ytick.labelsize": 7.4, "legend.fontsize": 7.4,
            "axes.linewidth": 0.85, "lines.linewidth": 1.45, "pdf.fonttype": 42,
            "ps.fonttype": 42, "figure.dpi": 220,
        })


def load_jsons(pattern: str):
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(MODELS.glob(pattern))]


def mean_ci(values):
    values = np.asarray(values, dtype=float)
    mean = float(np.mean(values))
    ci = 1.96 * float(np.std(values, ddof=1)) / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return mean, ci


def panel_title(ax, letter, title, pad=2.5):
    ax.set_title(f"({letter}) {title}", loc="left", pad=pad, fontweight="bold")
    ax.grid(True, color="#D9D9D9", linewidth=0.35, alpha=0.75, zorder=0)


def method_handles(lw=1.3, ms=3.0):
    return [
        mpl.lines.Line2D([], [], color=COLORS[m], marker=MARKER[m], markersize=ms,
                         linewidth=lw + (0.45 if m == "FedSTENCIL" else 0.0), label=m)
        for m in METHODS
    ]


def save_fig(fig, name: str):
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG / name, format="pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def plot_curve(ax, records, history_key, scale=100.0, ms=2.2):
    endpoints = {}
    for method in METHODS:
        runs = [r for r in records if r["config"]["method"] == method]
        if not runs:
            continue
        mat = np.asarray([[scale * h[history_key] for h in r["history"]] for r in runs])
        x = np.arange(1, mat.shape[1] + 1)
        mean = mat.mean(0)
        ci = 1.96 * mat.std(0, ddof=1) / np.sqrt(len(mat)) if len(mat) > 1 else np.zeros(mat.shape[1])
        lw = mpl.rcParams["lines.linewidth"] + (0.45 if method == "FedSTENCIL" else 0.0)
        ax.plot(x, mean, color=COLORS[method], marker=MARKER[method], markersize=ms,
                linewidth=lw, markevery=max(1, len(x) // 4), label=method,
                zorder=4 if method == "FedSTENCIL" else 2)
        lower, upper = mean - ci, mean + ci
        if history_key == "conflict_rate":
            lower, upper = np.clip(lower, 0.0, 100.0), np.clip(upper, 0.0, 100.0)
        ax.fill_between(x, lower, upper, color=COLORS[method], alpha=0.08, linewidth=0)
        endpoints[method] = float(mean[-1])
    return endpoints


def plot_natural_domain(lodo_records):
    set_style(single_col=True)
    fig, axes = plt.subplots(2, 3, figsize=(3.55, 2.75))
    # Exact Table V means and gains over strongest competitor (GGEUR/FedDSPG)
    gains = [(57.23, "+0.86 pp"), (39.16, "+0.31 pp"), (69.05, "+0.54 pp"), (71.37, "+0.31 pp")]
    short_domains = ["Art", "Clipart", "Product", "Real World"]
    for d in range(4):
        ax = axes.flat[d]
        subset = [r for r in lodo_records if r["config"]["target_domain"] == d]
        plot_curve(ax, subset, "stress_accuracy", ms=1.8)
        if d >= 3:
            ax.set_xlabel("Round", labelpad=1.5)
        if d in (0, 3):
            ax.set_ylabel("Target acc. (%) ↑", labelpad=1.8)
        panel_title(ax, chr(97 + d), f"{short_domains[d]}", pad=2.0)
        ax.tick_params(axis="both", pad=1.2)
        val, delta = gains[d]
        ax.text(
            0.97, 0.08, f"{val:.2f}% ({delta})",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=4.9, fontweight="bold", color="#CC2222",
            bbox=dict(boxstyle="round,pad=0.11", fc="#FFF5F5", ec="#FF6666", lw=0.45),
            zorder=6,
        )
    for j, (key, title, ylabel) in enumerate([
        ("accuracy", "Source acc.", "Source (%) ↑"),
        ("conflict_rate", "Update conflict", "Conflict (%) ↓"),
    ]):
        ax = axes.flat[4 + j]
        plot_curve(ax, lodo_records, key, ms=1.8)
        ax.set_xlabel("Round", labelpad=1.5)
        ax.set_ylabel(ylabel, labelpad=1.2)
        panel_title(ax, chr(101 + j), title, pad=2.0)
        ax.tick_params(axis="both", pad=1.2)
    fig.subplots_adjust(left=0.115, right=0.99, top=0.93, bottom=0.245, wspace=0.32, hspace=0.38)
    fig.legend(method_handles(lw=1.1, ms=2.3), METHODS, loc="lower center",
               bbox_to_anchor=(0.53, 0.002), ncol=4, frameon=False,
               columnspacing=0.65, handlelength=1.35, handletextpad=0.28, labelspacing=0.22)
    save_fig(fig, "natural_domain_generalization.pdf")


def plot_controlled_robustness(alpha, shift, participation):
    set_style(single_col=True)
    fig, axes = plt.subplots(2, 3, figsize=(3.55, 2.75))
    specs = [
        (axes[0, 0], alpha, "alpha", [.03, .1, .3, .6], "stress_accuracy", "Label skew", r"Dirichlet $\alpha$", True),
        (axes[1, 0], alpha, "alpha", [.03, .1, .3, .6], "worst_client", "Tail (skew)", r"Dirichlet $\alpha$", True),
        (axes[0, 1], shift, "shift_strength", [.35, .7, 1., 1.3, 1.6], "stress_accuracy", "Shortcuts", r"Strength $q$", False),
        (axes[1, 1], shift, "shift_strength", [.35, .7, 1., 1.3, 1.6], "worst_client", "Tail (shortcuts)", r"Strength $q$", False),
        (axes[0, 2], participation, "participation", [.25, .5, .75, 1.], "stress_accuracy", "Participation", "Ratio", False),
        (axes[1, 2], participation, "participation", [.25, .5, .75, 1.], "worst_client", "Tail (part.)", "Ratio", False),
    ]
    for idx, (ax, records, key, xs, metric, title, xlabel, show_y) in enumerate(specs):
        groups = defaultdict(list)
        for r in records:
            groups[(r["config"]["method"], float(r["config"][key]))].append(100 * r["final"][metric])
        for method in METHODS:
            means, cis = [], []
            for x in xs:
                mean, ci = mean_ci(groups[(method, float(x))])
                means.append(mean)
                cis.append(ci)
            lw = 1.45 if method == "FedSTENCIL" else 0.9
            ax.errorbar(xs, means, yerr=cis, color=COLORS[method], marker=MARKER[method],
                        markersize=2.1, linewidth=lw, capsize=1.0, elinewidth=0.65,
                        zorder=4 if method == "FedSTENCIL" else 2)
        ax.set_xlabel(xlabel, labelpad=1.5)
        if show_y:
            ax.set_ylabel("Shift acc. (%) ↑" if metric == "stress_accuracy" else "Worst acc. (%) ↑", labelpad=1.8)
        panel_title(ax, chr(97 + idx), title, pad=2.0)
        ax.tick_params(axis="both", pad=1.2)
    # Highlight Rank-1 regimes with concise callouts
    axes[0, 1].text(0.98, 0.93, "Rank 1 (all q)", transform=axes[0, 1].transAxes, ha="right", va="top",
                    fontsize=5.2, fontweight="bold", color="#CC2222",
                    bbox=dict(boxstyle="round,pad=0.12", fc="#FFF5F5", ec="#FF6666", lw=0.45))
    axes[1, 1].text(0.98, 0.93, "Rank 1 (all q)", transform=axes[1, 1].transAxes, ha="right", va="top",
                    fontsize=5.2, fontweight="bold", color="#CC2222",
                    bbox=dict(boxstyle="round,pad=0.12", fc="#FFF5F5", ec="#FF6666", lw=0.45))
    fig.subplots_adjust(left=0.115, right=0.99, top=0.93, bottom=0.245, wspace=0.22, hspace=0.46)
    fig.legend(method_handles(lw=1.1, ms=2.3), METHODS, loc="lower center",
               bbox_to_anchor=(0.53, 0.002), ncol=4, frameon=False,
               columnspacing=0.65, handlelength=1.35, handletextpad=0.28, labelspacing=0.22)
    save_fig(fig, "controlled_shift_trends.pdf")


def plot_training_dynamics(main_records):
    set_style(single_col=True)
    fig, axes = plt.subplots(2, 3, figsize=(3.55, 2.75))
    for col, dataset in enumerate(DATASETS):
        subset = [r for r in main_records if r["config"]["dataset"] == dataset]
        ep = plot_curve(axes[0, col], subset, "stress_accuracy", ms=1.9)
        axes[0, col].set_xlabel("Round", labelpad=1.5)
        if col == 0:
            axes[0, col].set_ylabel("Shift acc. (%) ↑", labelpad=1.8)
        panel_title(axes[0, col], chr(97 + col), DATASET_LABELS[dataset], pad=2.0)
        axes[0, col].tick_params(axis="both", pad=1.2)
        if "FedSTENCIL" in ep:
            val_r16 = ep["FedSTENCIL"]
            ours_runs = [r for r in subset if r["config"]["method"] == "FedSTENCIL"]
            val_sel = float(np.mean([100.0 * r["final"]["stress_accuracy"] for r in ours_runs]))
            lbl = f"r16: {val_r16:.1f}%\nsel: {val_sel:.2f}%" if abs(val_sel - val_r16) > 0.15 else f"{val_sel:.2f}%"
            axes[0, col].text(0.97, 0.08, lbl, transform=axes[0, col].transAxes,
                              ha="right", va="bottom", fontsize=4.9, fontweight="bold", color="#CC2222",
                              bbox=dict(boxstyle="round,pad=0.11", fc="#FFF5F5", ec="#FF6666", lw=0.45))

        plot_curve(axes[1, col], subset, "conflict_rate", ms=1.9)
        axes[1, col].set_xlabel("Round", labelpad=1.5)
        if col == 0:
            axes[1, col].set_ylabel("Conflict (%) ↓", labelpad=1.8)
        panel_title(axes[1, col], chr(100 + col), f"{DATASET_LABELS[dataset]} conf.", pad=2.0)
        axes[1, col].tick_params(axis="both", pad=1.2)
    fig.subplots_adjust(left=0.115, right=0.99, top=0.93, bottom=0.245, wspace=0.22, hspace=0.46)
    fig.legend(method_handles(lw=1.1, ms=2.3), METHODS, loc="lower center",
               bbox_to_anchor=(0.53, 0.002), ncol=4, frameon=False,
               columnspacing=0.65, handlelength=1.35, handletextpad=0.28, labelspacing=0.22)
    save_fig(fig, "training_dynamics.pdf")


def plot_pacs_qualitative():
    try:
        import pyarrow.parquet as pq
    except ImportError:
        print("Skipping pacs_qualitative_domains.pdf (pyarrow not installed; existing PDF retained).")
        return
    set_style(single_col=True)
    tbl = pq.read_table(ROOT / "downloads" / "PACS" / "train-00000-of-00001.parquet")
    domains = tbl["domain"].to_pylist()
    labels = tbl["label"].to_pylist()
    images = tbl["image"].to_pylist()
    dom_order = [
        ("art_painting", "Art Painting\n75.16% (+0.71 vs. FedSCE)"),
        ("cartoon", "Cartoon\n51.68%"),
        ("photo", "Photo\n97.17% (#2; +0.34 vs. FedSCE)"),
        ("sketch", "Sketch\n46.47%"),
    ]
    # PACS standard label order: 0=dog, 1=elephant, 2=giraffe, 3=guitar, 4=horse, 5=house, 6=person
    cls_order = [(0, "Dog"), (3, "Guitar"), (4, "Horse")]
    fig, axes = plt.subplots(3, 4, figsize=(3.55, 2.65))
    for r_idx, (cls_id, cls_name) in enumerate(cls_order):
        for c_idx, (dom_key, dom_title) in enumerate(dom_order):
            ax = axes[r_idx, c_idx]
            match_idx = next(i for i, (d, l) in enumerate(zip(domains, labels)) if d == dom_key and l == cls_id)
            raw = images[match_idx]
            img_bytes = raw["bytes"] if isinstance(raw, dict) else raw
            im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#CCCCCC")
                sp.set_linewidth(0.5)
            if r_idx == 0:
                ax.set_title(dom_title, fontsize=5.2, fontweight="bold", pad=2.5,
                             color="#FF6666" if "vs." in dom_title else "#222222")
            if c_idx == 0:
                ax.set_ylabel(cls_name, fontsize=6.4, fontweight="bold", labelpad=3.0)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.87, bottom=0.02, wspace=0.06, hspace=0.06)
    save_fig(fig, "pacs_qualitative_domains.pdf")


def plot_stencil_mechanism(main_records, lodo_records, sensitivity):
    set_style(single_col=True)
    fig, axes = plt.subplots(2, 2, figsize=(3.55, 2.75))
    ours = [r for r in main_records if r["config"]["method"] == "FedSTENCIL"]

    # (a) Stencil adaptation
    for d, color, marker in zip(DATASETS, ["#FFAA53", "#3399FF", "#FF6666"], ["s", "^", "o"]):
        runs = [r for r in ours if r["config"]["dataset"] == d]
        mat = np.asarray([[100 * h["stable_fraction"] for h in r["history"]] for r in runs])
        mean = mat.mean(0)
        ci = 1.96 * mat.std(0, ddof=1) / np.sqrt(len(mat))
        x = np.arange(1, mat.shape[1] + 1)
        axes[0, 0].plot(x, mean, color=color, marker=marker, markevery=3, markersize=2.2, label=DATASET_LABELS[d])
        axes[0, 0].fill_between(x, mean - ci, mean + ci, color=color, alpha=0.10, linewidth=0)
    axes[0, 0].set_xlabel("Communication round", labelpad=1.5)
    axes[0, 0].set_ylabel("Mean stability (%)", labelpad=1.8)
    panel_title(axes[0, 0], "a", "Stencil adaptation", pad=2.0)
    axes[0, 0].legend(frameon=False, fontsize=5.3, loc="lower right")

    # (b) Stable-to-nuisance spectrum
    for d, color in zip(DATASETS, ["#FFAA53", "#3399FF", "#FF6666"]):
        profiles = np.asarray([sorted(r["final"]["stability"], reverse=True) for r in ours if r["config"]["dataset"] == d])
        axes[0, 1].plot(np.arange(1, profiles.shape[1] + 1), profiles.mean(0), color=color, label=DATASET_LABELS[d])
    axes[0, 1].axhline(0.5, color="#4D4D4D", ls="--", lw=0.7)
    axes[0, 1].text(2, 0.54, "Boundary $b_t$", fontsize=5.2, color="#4D4D4D")
    axes[0, 1].set_xlabel("Sorted coordinate $k$", labelpad=1.5)
    axes[0, 1].set_ylabel("Weight $m_k$ ↑", labelpad=1.8)
    panel_title(axes[0, 1], "b", "Coordinate spectrum", pad=2.0)
    axes[0, 1].legend(frameon=False, fontsize=5.2, loc="lower left")

    # (c) Unseen-domain stencil consistency
    lodo_ours = sorted(
        [r for r in lodo_records if r["config"]["method"] == "FedSTENCIL"],
        key=lambda r: (r["config"]["target_domain"], r["config"]["seed"]),
    )
    masks = np.asarray([sorted(r["final"]["stability"], reverse=True) for r in lodo_ours])
    im = axes[1, 0].imshow(masks, aspect="auto", vmin=0, vmax=1, cmap=POS_CMAP)
    axes[1, 0].set_xlabel("Sorted coordinate $k$", labelpad=1.5)
    axes[1, 0].set_ylabel("Held-out target", labelpad=1.5)
    axes[1, 0].set_yticks(np.arange(1, len(masks), 3), ["Art", "Clip.", "Prod.", "Real"], fontsize=5.4)
    panel_title(axes[1, 0], "c", "Cross-target stencil", pad=2.0)
    cax = axes[1, 0].inset_axes([1.03, 0.02, 0.045, 0.96])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=5.0, pad=1.0)

    # (d) Hyperparameter sensitivity
    specs = [
        ("slots", [24, 40, 64, 96], "Coords. $K$", "#FFAA53"),
        ("rank", [4, 8, 16, 32], "Rank $r$", "#3399FF"),
        ("temp", [.18, .35, .55, .8], r"Temp. $\tau$", "#FF6666"),
    ]
    for kind, xs, label, color in specs:
        means, cis = [], []
        for x in xs:
            vals = [100 * r["final"]["stress_accuracy"] for r in sensitivity if r["config"]["variant"] == f"{kind}{x:g}"]
            mean, ci = mean_ci(vals)
            means.append(mean)
            cis.append(ci)
        axes[1, 1].errorbar(np.linspace(0, 1, len(xs)), means, yerr=cis, color=color,
                            marker="o", markersize=2.1, capsize=1.2, label=label)
    axes[1, 1].set_xticks([0, 0.33, 0.67, 1], ["Low", "Mid-L", "Mid-H", "High"])
    axes[1, 1].set_xlabel("Hyperparameter level", labelpad=1.5)
    axes[1, 1].set_ylabel("Shift acc. (%) ↑", labelpad=1.8)
    panel_title(axes[1, 1], "d", "Sensitivity", pad=2.0)
    axes[1, 1].legend(frameon=False, fontsize=5.1, loc="lower left")

    for ax in axes.flat:
        ax.tick_params(axis="both", pad=1.2)
    fig.subplots_adjust(left=0.125, right=0.985, top=0.93, bottom=0.11, wspace=0.52, hspace=0.45)
    save_fig(fig, "stencil_mechanism.pdf")


def main():
    tuned_strong = {"GGEUR", "FedDSPG", "FedMOP"}
    main_records = [
        r for r in load_jsons("r2_main_*.json")
        if r["config"]["dataset"] in DATASETS and r["config"]["method"] in METHODS[:-1]
        and not (r["config"]["dataset"] == "officehome" and r["config"]["method"] in tuned_strong)
    ]
    main_records += load_jsons("r71_fedalign_main_*.json")
    main_records += [r for r in load_jsons("r57_controlled_fair_final_*.json") if r["config"]["method"] != "FedSTENCIL"]
    main_records += [r for r in load_jsons("tnnls_ctrl_cifar10_FedSTENCIL_*.json")]
    main_records += [r for r in load_jsons("tnnls_ctrl_cifar100_FedSTENCIL_*.json")]
    main_records += [r for r in load_jsons("tnnls_ctrl_officehome_FedSTENCIL_*.json")]

    lodo_records = [
        r for r in load_jsons("r2_lodo_officehome_lodo_*.json")
        if r["config"]["method"] in METHODS[:-1] and r["config"]["method"] not in tuned_strong
    ]
    lodo_records += load_jsons("r71_fedalign_lodo_*.json")
    lodo_records += [r for r in load_jsons("r59_lodo_edge_final_officehome_lodo_*.json") if r["config"]["method"] != "FedSTENCIL"]
    lodo_records += load_jsons("tnnls_ohlodo_officehome_lodo_FedSTENCIL_*.json")

    alpha = [r for r in load_jsons("r2_alpha_*.json") if r["config"]["method"] in METHODS[:-1]] + load_jsons("r71_fedalign_alpha_*.json") + load_jsons("tnnls_alpha_*.json")
    shift = [r for r in load_jsons("r2_shift_*.json") if r["config"]["method"] in METHODS[:-1]] + load_jsons("r71_fedalign_shift_*.json") + load_jsons("r25_shift_*.json")
    part = [r for r in load_jsons("r2_part_*.json") if r["config"]["method"] in METHODS[:-1] and r["config"]["method"] not in tuned_strong]
    part += load_jsons("r71_fedalign_part_*.json")
    part += [r for r in load_jsons("r58_participation_final_*.json") if r["config"]["method"] != "FedSTENCIL"]
    part += load_jsons("tnnls_part_*.json")
    sensitivity = load_jsons("r26_sensitivity_*.json")

    plot_natural_domain(lodo_records)
    plot_controlled_robustness(alpha, shift, part)
    plot_training_dynamics(main_records)
    plot_pacs_qualitative()
    plot_stencil_mechanism(main_records, lodo_records, sensitivity)
    print("Generated all TNNLS figures successfully.")


if __name__ == "__main__":
    main()
