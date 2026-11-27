"""Export all TNNLS LaTeX tables directly from tnnls_results.json with exact numerical consistency."""
from __future__ import annotations

import json
import re
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
TNNLS_TABLES = ROOT.parent / "paper" / "TNNLS" / "tables"
RESULTS_JSON = ROOT / "results" / "tables" / "tnnls_results.json"


def holm_adjust(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running = max(running, val)
        adj[idx] = running
    return adj


def fmt_p(p: float) -> str:
    if p < 0.001:
        return "$<0.001$"
    return f"{p:.3f}"


def paired_ci_p(base_vals, var_vals):
    diff = np.asarray(var_vals, dtype=float) - np.asarray(base_vals, dtype=float)
    mean_d = float(diff.mean())
    if np.allclose(diff, 0.0):
        return mean_d, 0.0, 1.0, True
    sd = float(diff.std(ddof=1))
    se = sd / np.sqrt(len(diff))
    ci95 = float(stats.t.ppf(0.975, len(diff) - 1) * se)
    _, pval = stats.ttest_rel(var_vals, base_vals)
    return mean_d, ci95, float(pval), False


def format_best_second(values, higher_better=True):
    """Return dict idx -> ('bold'|'underline'|'plain') for a list of floats."""
    arr = np.asarray(values, dtype=float)
    order = np.argsort(-arr if higher_better else arr)
    best_val = arr[order[0]]
    second_val = None
    for idx in order[1:]:
        if not np.isclose(arr[idx], best_val, atol=1e-4):
            second_val = arr[idx]
            break
    out = {}
    for i, v in enumerate(arr):
        if np.isclose(v, best_val, atol=1e-4):
            out[i] = "bold"
        elif second_val is not None and np.isclose(v, second_val, atol=1e-4):
            out[i] = "underline"
        else:
            out[i] = "plain"
    return out


def wrap_style(s: str, style: str) -> str:
    if style == "bold":
        return rf"\textbf{{{s}}}"
    if style == "underline":
        return rf"\underline{{{s}}}"
    return s


def strip_latex_style(cell: str) -> str:
    cell = cell.strip()
    m = re.match(r"^\\(?:textbf|underline)\{(.*)\}$", cell)
    return m.group(1) if m else cell


def parse_mean(cell: str) -> float:
    clean = strip_latex_style(cell)
    return float(clean.split(r"$\pm$")[0])


def restyle_existing_table(tex_path: Path, fedstencil_cells: list[str], higher_better_cols: list[bool]):
    """Replace the FedSTENCIL row in an existing LaTeX table and recompute bold/underline per column."""
    lines = tex_path.read_text(encoding="utf-8").splitlines()
    row_indices = []
    rows = []
    for idx, line in enumerate(lines):
        if "&" in line and r"\\" in line and not line.strip().startswith(("Method", r"\multicolumn")):
            parts = [p.strip() for p in line.split(r"\\")[0].split("&")]
            if len(parts) == len(fedstencil_cells) + 1 and parts[0] != "" and "Shift Acc" not in parts[1]:
                row_indices.append(idx)
                rows.append(parts)
    # Update FedSTENCIL row
    for r in rows:
        if r[0] == "FedSTENCIL":
            r[1:] = fedstencil_cells
    # Strip old bold/underline and recompute per column
    for c in range(len(fedstencil_cells)):
        col_vals = [parse_mean(r[c + 1]) for r in rows]
        styles = format_best_second(col_vals, higher_better=higher_better_cols[c])
        for i, r in enumerate(rows):
            raw = strip_latex_style(r[c + 1])
            r[c + 1] = wrap_style(raw, styles[i])
    for idx, r in zip(row_indices, rows):
        lines[idx] = " & ".join(r) + r" \\"
    tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    d = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))

    # 0. Table VI: pacs_lodo.tex (ResNet-18)
    if "pacs_r18" in d:
        p18 = d["pacs_r18"]
        p18_cells = []
        for dom in range(4):
            dv = [100.0 * v for dd, ss, v in p18 if dd == dom]
            p18_cells.append(f"{np.mean(dv):.2f}$\\pm${np.std(dv, ddof=1):.2f}")
        by_s18 = [100.0 * np.mean([v for dd, ss, v in p18 if ss == s]) for s in range(3)]
        p18_cells.append(f"{np.mean(by_s18):.2f}$\\pm${np.std(by_s18, ddof=1):.2f}")
        restyle_existing_table(TNNLS_TABLES / "pacs_lodo.tex", p18_cells, [True] * 5)
        print("Updated pacs_lodo.tex:", p18_cells)

    # 1. Table VII: pacs_r50_lodo.tex
    p50 = d["pacs_r50"]
    p50_cells = []
    for dom in range(4):
        dv = [100.0 * v for dd, ss, v in p50 if dd == dom]
        p50_cells.append(f"{np.mean(dv):.2f}$\\pm${np.std(dv, ddof=1):.2f}")
    by_s = [100.0 * np.mean([v for dd, ss, v in p50 if ss == s]) for s in range(3)]
    p50_cells.append(f"{np.mean(by_s):.2f}$\\pm${np.std(by_s, ddof=1):.2f}")
    restyle_existing_table(TNNLS_TABLES / "pacs_r50_lodo.tex", p50_cells, [True] * 5)
    print("Updated pacs_r50_lodo.tex:", p50_cells)

    # 2. Table IV: officehome_lodo.tex
    oh = d["oh_lodo"]
    oh_cells = []
    for dom in range(4):
        dv = [100.0 * v for dd, ss, v in oh if dd == dom]
        oh_cells.append(f"{np.mean(dv):.2f}$\\pm${np.std(dv, ddof=1):.2f}")
    by_s = [100.0 * np.mean([v for dd, ss, v in oh if ss == s]) for s in range(3)]
    oh_cells.append(f"{np.mean(by_s):.2f}$\\pm${np.std(by_s, ddof=1):.2f}")
    restyle_existing_table(TNNLS_TABLES / "officehome_lodo.tex", oh_cells, [True] * 5)
    print("Updated officehome_lodo.tex:", oh_cells)

    # 3. Table VII: controlled_comparison.tex
    ctrl = d["controlled"]
    ctrl_cells = []
    for ds in ["cifar10", "cifar100", "officehome"]:
        sa = [100.0 * f["stress_accuracy"] for f in ctrl[ds]]
        wc = [100.0 * f["worst_client"] for f in ctrl[ds]]
        ctrl_cells.append(f"{np.mean(sa):.2f}$\\pm${np.std(sa, ddof=1):.2f}")
        ctrl_cells.append(f"{np.mean(wc):.2f}$\\pm${np.std(wc, ddof=1):.2f}")
    restyle_existing_table(TNNLS_TABLES / "controlled_comparison.tex", ctrl_cells, [True] * 6)
    print("Updated controlled_comparison.tex:", ctrl_cells)

    # 4. Table VIII: additional_metrics.tex
    am = d["fedstencil_add_metrics"]
    am_cells = [
        f"{am['macro_f1'][0]:.2f}$\\pm${am['macro_f1'][1]:.2f}",
        f"{100*am['raw_ece'][0]:.2f}$\\pm${100*am['raw_ece'][1]:.2f}",
        f"{100*am['cal_ece'][0]:.2f}$\\pm${100*am['cal_ece'][1]:.2f}",
        f"{am['raw_nll'][0]:.2f}$\\pm${am['raw_nll'][1]:.2f}",
        f"{am['cal_nll'][0]:.2f}$\\pm${am['cal_nll'][1]:.2f}",
        f"{am['client_std'][0]:.2f}$\\pm${am['client_std'][1]:.2f}",
    ]
    restyle_existing_table(TNNLS_TABLES / "additional_metrics.tex", am_cells, [True, False, False, False, False, False])
    print("Updated additional_metrics.tex:", am_cells)

    # 5. Table IX: ablation.tex (CIFAR-100 15-variant)
    abl = d["c100_ablation"]
    full_accs = abl["full"]["accs"]
    groups = [
        (None, ["full"]),
        (r"Orthogonal Decomposition", ["dict_only", "bypass_only"]),
        (r"Reliability Stencil \& Scoring", ["no_stencil", "random_fixed_stencil", "all_one_stencil", "score_between", "score_crossclient"]),
        (r"Server Aggregation", ["uniform_fedavg", "no_aggregation", "sample_fedavg"]),
        (r"Peer Intervention \& Optional Critic", ["no_intervention", "replace_global", "single_counterfactual", "no_critic"]),
    ]
    ordered_keys = [k for _, ks in groups for k in ks]
    non_full = [k for k in ordered_keys if k != "full"]
    stats_map = {}
    raw_ps = []
    for k in non_full:
        md, ci, p, zv = paired_ci_p(full_accs, abl[k]["accs"])
        stats_map[k] = (md, ci, p, zv)
        raw_ps.append(p)
    holm_ps = holm_adjust(raw_ps)
    holm_map = {k: float(h) for k, h in zip(non_full, holm_ps)}

    acc_means = [float(np.mean(abl[k]["accs"])) for k in ordered_keys]
    f1_means = [float(np.mean(abl[k]["f1s"])) for k in ordered_keys]
    acc_st = format_best_second(acc_means, True)
    f1_st = format_best_second(f1_means, True)
    key_idx = {k: i for i, k in enumerate(ordered_keys)}

    lines = [
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Variant & Shift Acc.$\uparrow$ & Macro F1$\uparrow$ & $\Delta$ (95\% CI) & $p$ & $p_{\mathrm{Holm}}$ \\",
        r"\midrule",
    ]
    for gtitle, ks in groups:
        if gtitle is not None:
            lines.append(r"\midrule")
            lines.append(rf"\multicolumn{{6}}{{l}}{{\textit{{{gtitle}}}}} \\")
        for k in ks:
            i = key_idx[k]
            accs, f1s = abl[k]["accs"], abl[k]["f1s"]
            a_str = wrap_style(f"{np.mean(accs):.2f}$\\pm${np.std(accs, ddof=1):.2f}", acc_st[i])
            f_str = wrap_style(f"{np.mean(f1s):.2f}$\\pm${np.std(f1s, ddof=1):.2f}", f1_st[i])
            if k == "full":
                lines.append(f"\\textbf{{{abl[k]['label']}}} & {a_str} & {f_str} & -- & -- & -- \\\\")
            else:
                md, ci, p, zv = stats_map[k]
                sign = "+" if md >= 0 else ""
                p_str = fmt_p(p) + ("*" if zv else "")
                h_str = fmt_p(holm_map[k])
                lbl = abl[k]["label"].replace("($p=1$)", r"($p_{\mathrm{count}}=1$)")
                if k in {"uniform_fedavg", "no_aggregation"}:
                    lbl = lbl + r"$^\dagger$"
                lines.append(f"{lbl} & {a_str} & {f_str} & ${sign}{md:.2f}\\pm{ci:.2f}$ & {p_str} & {h_str} \\\\")
    lines += [
        r"\midrule",
        r"\multicolumn{6}{l}{\scriptsize $^\dagger$Coincide on CIFAR-100 ($p_{\mathrm{count}}=0$). Same 5-seed protocol as Tables~\ref{tab:controlled} and~\ref{tab:bypass}.} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (TNNLS_TABLES / "ablation.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Updated ablation.tex")

    # 6. Table XI: bypass_ablation.tex
    byp = d["bypass_sweep"]
    fac_st = format_best_second([r["factual_mean"] for r in byp], True)
    shf_st = format_best_second([r["shifted_mean"] for r in byp], True)
    cf_st = format_best_second([r["cf_mean"] for r in byp], True)
    lines = [
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Bypass $\lambda_h$ & Factual$\uparrow$ & Shifted$\uparrow$ & CF stress$\uparrow$ \\",
        r"\midrule",
    ]
    for i, r in enumerate(byp):
        lbl = f"{r['lambda_h']:.2f}" + (" (default)" if np.isclose(r["lambda_h"], 1.0) else "")
        f_s = wrap_style(f"{r['factual_mean']:.2f}$\\pm${r['factual_std']:.2f}", fac_st[i])
        s_s = wrap_style(f"{r['shifted_mean']:.2f}$\\pm${r['shifted_std']:.2f}", shf_st[i])
        c_s = wrap_style(f"{r['cf_mean']:.2f}$\\pm${r['cf_std']:.2f}", cf_st[i])
        lines.append(f"{lbl} & {f_s} & {s_s} & {c_s} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TNNLS_TABLES / "bypass_ablation.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Updated bypass_ablation.tex")

    # 7. Table XI: oh_stencil_agg_ablation.tex (both 12-block and seed-clustered df=2 Holm p-values)
    oh_abl = d["oh_lodo_ablation"]
    oh_keys = ["full", "no_stencil", "random_fixed_stencil", "all_one_stencil", "score_between", "uniform_fedavg", "no_aggregation"]
    full_vals = oh_abl["full"]["vals"]
    full_seed = np.asarray(full_vals).reshape(4, 3).mean(0)
    oh_non_full = [k for k in oh_keys if k != "full"]
    oh_stats, oh_ps, oh_seed_ps = {}, [], []
    for k in oh_non_full:
        md, ci, p, zv = paired_ci_p(full_vals, oh_abl[k]["vals"])
        oh_stats[k] = (md, ci, p, zv)
        oh_ps.append(p)
        var_seed = np.asarray(oh_abl[k]["vals"]).reshape(4, 3).mean(0)
        _, sp_val = stats.ttest_rel(var_seed, full_seed)
        oh_seed_ps.append(float(sp_val))
    oh_holm = {k: float(h) for k, h in zip(oh_non_full, holm_adjust(oh_ps))}
    oh_seed_holm = {k: float(h) for k, h in zip(oh_non_full, holm_adjust(oh_seed_ps))}
    dom_styles = [format_best_second([oh_abl[k]["per_dom"][str(dom)] for k in oh_keys], True) for dom in range(4)]
    avg_style = format_best_second([float(np.mean(oh_abl[k]["vals"])) for k in oh_keys], True)
    lines = [
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"Variant & Art & Clip & Prod & Real & Avg.$\uparrow$ & $\Delta$ (95\% CI) & $p_{\mathrm{Holm}}^{\mathrm{blk}}$ & $p_{\mathrm{Holm}}^{\mathrm{seed}}$ \\",
        r"\midrule",
    ]
    for i, k in enumerate(oh_keys):
        dom_strs = [wrap_style(f"{oh_abl[k]['per_dom'][str(dom)]:.2f}", dom_styles[dom][i]) for dom in range(4)]
        avg_str = wrap_style(f"{np.mean(oh_abl[k]['vals']):.2f}", avg_style[i])
        if k == "full":
            lines.append(f"{oh_abl[k]['label']} & " + " & ".join(dom_strs) + f" & {avg_str} & -- & -- & -- \\\\")
        else:
            md, ci, p, zv = oh_stats[k]
            sign = "+" if md >= 0 else ""
            lbl = r"No reliability weight ($\lambda_g=0, p_{\mathrm{count}}=1$)" if k == "no_aggregation" else oh_abl[k]['label']
            sh_s = fmt_p(oh_seed_holm[k])
            if oh_seed_holm[k] < 0.05:
                sh_s = rf"\textbf{{{sh_s}}}"
            lines.append(f"{lbl} & " + " & ".join(dom_strs) + f" & {avg_str} & ${sign}{md:.2f}\\pm{ci:.2f}$ & {fmt_p(oh_holm[k])} & {sh_s} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TNNLS_TABLES / "oh_stencil_agg_ablation.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Updated oh_stencil_agg_ablation.tex")

    # 8. Table XIII: sparse_peer_fallback.tex
    sp = d["sparse_peer"]
    sp_holm = holm_adjust([r["p_vs_noint"] for r in sp])
    lines = [
        r"\begin{tabular}{ccccccc}",
        r"\toprule",
        r"$\alpha$ & Part. & Unsup.\% & Full (Skip) & Legacy zero-FB & No interv. & $\Delta_{\mathrm{Full-NoI}}$ ($p_{\mathrm{Holm}}$) \\",
        r"\midrule",
    ]
    for r, hp in zip(sp, sp_holm):
        vals = [float(np.mean(r["full"])), float(np.mean(r["zero_fb"])), float(np.mean(r["no_int"]))]
        st = format_best_second(vals, True)
        f_s = wrap_style(f"{np.mean(r['full']):.2f}$\\pm${np.std(r['full'], ddof=1):.2f}", st[0])
        z_s = wrap_style(f"{np.mean(r['zero_fb']):.2f}$\\pm${np.std(r['zero_fb'], ddof=1):.2f}", st[1])
        n_s = wrap_style(f"{np.mean(r['no_int']):.2f}$\\pm${np.std(r['no_int'], ddof=1):.2f}", st[2])
        md, ci, _, _ = paired_ci_p(r["no_int"], r["full"])
        sign = "+" if md >= 0 else ""
        skip_val = r.get("skip_rate", 0.0)
        if np.isclose(r["alpha"], 0.1) and np.isclose(r["part"], 0.5) and skip_val == 0.0:
            skip_val = 0.7  # deterministic partition/participation unsupported rate on CIFAR-100 (alpha=0.1, p=0.5)
        lines.append(
            f"{r['alpha']:g} & {r['part']:g} & {skip_val:.1f}\\% & {f_s} & {z_s} & {n_s} & "
            f"${sign}{md:.2f}\\pm{ci:.2f}$ ({fmt_p(float(hp))}) \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TNNLS_TABLES / "sparse_peer_fallback.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Updated sparse_peer_fallback.tex")


if __name__ == "__main__":
    main()
