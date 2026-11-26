"""5-seed CIFAR-100 controlled ablation isolating unit-mean-gain normalization and warmup-then-lock."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fedstencil import ExperimentConfig, run_experiment

DATA = ROOT / "data"
RESULTS = ROOT / "results"
MODELS = RESULTS / "models"
TNNLS_TABLES = RESULTS / "tables"


def load_or_run(cfg: ExperimentConfig) -> dict:
    stem = f"{cfg.tag}_{cfg.dataset}_{cfg.method}_s{cfg.seed}_a{cfg.alpha:g}_q{cfg.shift_strength:g}_p{cfg.participation:g}"
    if cfg.variant != "full":
        stem += f"_v{cfg.variant}"
    p = MODELS / f"{stem}.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return run_experiment(cfg)


def main():
    TNNLS_TABLES.mkdir(parents=True, exist_ok=True)
    specs = [
        ("raw_gate_continuous", "Raw gate + continuous EMA", "tnnls_gs_abl"),
        ("raw_gate", "Raw gate + warmup-lock", "tnnls_gs_abl"),
        ("continuous_ema", "Mean-gain norm. + continuous EMA", "tnnls_gs_abl"),
        ("full", "Mean-gain norm. + warmup-lock (Full)", "tnnls_ctrl"),
    ]
    rows = {}
    for var, label, tag in specs:
        accs, wcs, drifts = [], [], []
        for s in range(5):
            cfg = ExperimentConfig(
                dataset="cifar100", method="FedSTENCIL", seed=s,
                lr=0.035, hidden=128, slots=64, rank=16,
                intervention_weight=0.18, peer_std_scale=0.50,
                critic_consistency_weight=1.50,
                reliability_aggregation_strength=0.02,
                variant=var, tag=tag, data_root=str(DATA), output_dir=str(RESULTS),
            )
            res = load_or_run(cfg)
            f = res["final"]
            accs.append(100.0 * f["stress_accuracy"])
            wcs.append(100.0 * f["worst_client"])
            # Late-round mean stencil drift ||m_t - m_{t-1}||_2 over rounds 2..16
            h_drifts = [h.get("mask_drift", 0.0) for h in res["history"][1:]]
            drifts.append(float(np.mean(h_drifts)) if h_drifts else 0.0)
        rows[var] = {"label": label, "accs": accs, "wcs": wcs, "drifts": drifts}
        print(f"  {var:22s}: acc={np.mean(accs):.2f}+-{np.std(accs,ddof=1):.2f} wc={np.mean(wcs):.2f}+-{np.std(wcs,ddof=1):.2f} drift={np.mean(drifts):.3f}", flush=True)

    full_accs = np.array(rows["full"]["accs"])
    # 2x2 factorial interaction per seed (df = 4)
    inter = (
        np.array(rows["full"]["accs"])
        - np.array(rows["raw_gate"]["accs"])
        - np.array(rows["continuous_ema"]["accs"])
        + np.array(rows["raw_gate_continuous"]["accs"])
    )
    inter_m = float(inter.mean())
    inter_ci = float(stats.t.ppf(0.975, len(inter) - 1) * inter.std(ddof=1) / np.sqrt(len(inter)))
    _, inter_p = stats.ttest_1samp(inter, 0.0)
    print(f"2x2 Interaction I_s={[round(x, 3) for x in inter]} | {inter_m:+.2f}+-{inter_ci:.2f} pp (df=4, p={inter_p:.4f})", flush=True)

    # Unrounded Holm adjustment over the 3 pairwise comparisons vs Full
    non_full = [v for v, _, _ in specs if v != "full"]
    raw_ps, p_stats = [], {}
    for var in non_full:
        diff = np.array(rows[var]["accs"]) - full_accs
        md = float(diff.mean())
        ci = float(stats.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff)))
        _, p = stats.ttest_rel(rows[var]["accs"], full_accs)
        raw_ps.append(float(p))
        p_stats[var] = (md, ci, float(p))
    order = np.argsort(raw_ps)
    holm = np.zeros(len(non_full))
    run = 0.0
    for rank, idx in enumerate(order):
        run = max(run, min(1.0, (len(non_full) - rank) * raw_ps[idx]))
        holm[idx] = run
    holm_map = {k: float(h) for k, h in zip(non_full, holm)}
    for var in non_full:
        md, ci, p = p_stats[var]
        print(f"  {var:22s}: diff={md:+.2f}+-{ci:.2f} raw_p={p:.4f} holm_p={holm_map[var]:.4f}", flush=True)

    lines = [
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Gating \& Schedule Variant & Shift Acc.$\uparrow$ & Worst$\uparrow$ & Drift$\downarrow$ & $\Delta$ (95\% CI) & $p$ / $p_{\mathrm{Holm}}$ \\",
        r"\midrule",
    ]
    for var, label, _ in specs:
        r = rows[var]
        a_s = f"{np.mean(r['accs']):.2f}$\\pm${np.std(r['accs'], ddof=1):.2f}"
        w_s = f"{np.mean(r['wcs']):.2f}$\\pm${np.std(r['wcs'], ddof=1):.2f}"
        d_s = f"{np.mean(r['drifts']):.3f}"
        if var == "full":
            a_s = rf"\textbf{{{a_s}}}"
            w_s = rf"\textbf{{{w_s}}}"
            d_s = r"\textbf{0.000}"
            lines.append(f"{label} & {a_s} & {w_s} & {d_s} & -- & -- \\\\")
        else:
            md, ci, p = p_stats[var]
            hp = holm_map[var]
            p_s = "<.001" if p < 0.001 else f"{p:.3f}"
            h_s = "<.001" if hp < 0.001 else f"{hp:.3f}"
            sign = "+" if md >= 0 else ""
            lines.append(f"{label} & {a_s} & {w_s} & {d_s} & ${sign}{md:.2f}\\pm{ci:.2f}$ & {p_s} / {h_s} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TNNLS_TABLES / "gating_schedule_ablation.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (RESULTS / "tables" / "gating_schedule_ablation.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("Saved gating_schedule_ablation.tex and JSON!", flush=True)


if __name__ == "__main__":
    main()
