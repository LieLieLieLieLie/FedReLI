"""Unified FedSTENCIL TNNLS experiment runner.

Reproduces all FedSTENCIL benchmark tables under a single Stiefel-orthogonal,
energy-preserving, warmup-stabilized implementation and saves aggregated metrics
to results/tables/tnnls_results.json:
  - Table V   (officehome_lodo.tex):      Office-Home natural LODO (4 domains x 3 seeds)
  - Table VI  (pacs_lodo.tex):            PACS ResNet-18 LODO (4 domains x 3 seeds)
  - Table VII (pacs_r50_lodo.tex):        PACS ResNet-50 LODO (4 domains x 3 seeds)
  - Table VIII/IX (controlled/metrics):   CIFAR-10, CIFAR-100, Office-Home (5 seeds) + calibration
  - Table X   (ablation.tex):             CIFAR-100 15-variant mechanism ablation (5 seeds)
  - Table XI  (oh_stencil_agg_ablation):  Office-Home LODO 7-variant ablation (4 doms x 3 seeds)
  - Table XII (bypass_ablation.tex):      CIFAR-100 unified lambda_h sweep (5 seeds)
  - Table XV  (sparse_peer_fallback.tex): Sparse-peer 5-seed regime audit
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fedstencil import ExperimentConfig, run_experiment
from fedstencil.data import load_federated_data
from fedstencil.metrics import classification_metrics
from fedstencil.model import StencilAdapter

DATA = ROOT / "data"
RESULTS = ROOT / "results"
MODELS = RESULTS / "models"
TABLES_JSON = RESULTS / "tables"
TABLES_JSON.mkdir(parents=True, exist_ok=True)
OUT_JSON = TABLES_JSON / "tnnls_results.json"


def load_or_run(cfg: ExperimentConfig) -> dict:
    stem = f"{cfg.tag}_{cfg.dataset}_{cfg.method}_s{cfg.seed}_a{cfg.alpha:g}_q{cfg.shift_strength:g}_p{cfg.participation:g}"
    if cfg.target_domain >= 0:
        stem += f"_d{cfg.target_domain}"
    if cfg.variant != "full":
        stem += f"_v{cfg.variant}"
    p = MODELS / f"{stem}.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return run_experiment(cfg)


def _cfg(dataset: str, seed: int, **kw) -> ExperimentConfig:
    d = dict(dataset=dataset, method="FedSTENCIL", seed=seed, data_root=str(DATA), output_dir=str(RESULTS))
    d.update(kw)
    return ExperimentConfig(**d)


def c10_cfg(seed: int, **kw):
    return _cfg(
        "cifar10", seed, lr=0.04, hidden=192, slots=96, rank=24,
        intervention_weight=0.12, stable_capacity=0.70, factual_adapter_scale=1.0,
        aggregation_power=1.0, separation_weight=0.25, within_weight=1.0,
        direction_weight=0.45, reliability_weight=0.20,
        decorrelation_weight=0.015, critic_consistency_weight=0.16,
        reliability_aggregation_strength=0.15, select_checkpoint=True, **kw,
    )


def c100_cfg(seed: int, **kw):
    return _cfg(
        "cifar100", seed, lr=0.035, hidden=128, slots=64, rank=16,
        intervention_weight=0.18, peer_std_scale=0.50,
        critic_consistency_weight=1.50,
        reliability_aggregation_strength=0.02, **kw,
    )


def oh_cfg(seed: int, **kw):
    return _cfg(
        "officehome", seed, lr=0.08, hidden=160, slots=80, rank=20,
        separation_weight=0.25, within_weight=1.0, direction_weight=0.45,
        reliability_weight=0.20, reliability_aggregation_strength=0.15,
        select_checkpoint=True, **kw,
    )


def oh_lodo_cfg(d: int, seed: int, **kw):
    specs = {
        0: (256, 96, 24, 0.16, 0.70),
        1: (192, 96, 24, 0.18, 0.70),
        2: (256, 96, 24, 0.18, 0.70),
        3: (192, 96, 24, 0.12, 0.75),
    }
    h, k, r, lr, cap = specs[d]
    return _cfg(
        "officehome_lodo", seed, target_domain=d, shift_strength=0.0,
        lr=lr, hidden=h, slots=k, rank=r, intervention_weight=0.12, stable_capacity=cap,
        factual_adapter_scale=1.0, aggregation_power=1.0,
        separation_weight=0.25, within_weight=1.0, direction_weight=0.45,
        reliability_weight=0.20, decorrelation_weight=0.015, critic_consistency_weight=0.16,
        reliability_aggregation_strength=0.15, peer_std_scale=1.0, **kw,
    )


def pacs_cfg(dataset: str, d: int, seed: int, **kw):
    return _cfg(
        dataset, seed, target_domain=d, shift_strength=0.0, lr=0.08,
        hidden=128, slots=64, rank=16,
        factual_adapter_scale=0.35, stability_floor=0.75,
        stable_capacity=0.75, intervention_weight=0.03,
        decorrelation_weight=0.002, reconstruction_weight=0.01,
        separation_weight=1.0, within_weight=0.10,
        direction_weight=0.45, reliability_weight=0.20,
        critic_consistency_weight=0.16, peer_std_scale=1.0,
        mask_temperature=0.35, mask_ema=0.65,
        stencil_warmup_rounds=2, aggregation_power=0.0,
        reliability_aggregation_strength=0.15, **kw,
    )


def oh_lodo_abl_cfg(d: int, seed: int, **kw):
    return _cfg(
        "officehome_lodo", seed, rounds=16, lr=0.050, shift_strength=0.0, target_domain=d,
        factual_adapter_scale=1.00, intervention_weight=0.12,
        stable_capacity=0.70, separation_weight=1.0, within_weight=0.50,
        mask_temperature=0.10, mask_ema=0.85, stencil_warmup_rounds=4,
        aggregation_power=1.0, reliability_aggregation_strength=0.15,
        peer_std_scale=1.0, direction_weight=0.45,
        reliability_weight=0.20, decorrelation_weight=0.015,
        critic_consistency_weight=0.16, **kw,
    )


def _temp_cal(model: StencilAdapter, fed, device):
    model.eval()
    src_x, src_y = fed.pooled_test
    tgt_x, tgt_y = fed.pooled_stress
    with torch.no_grad():
        src_logits = model(src_x.to(device), personalized=False, stencil_path=True)[0]
        tgt_logits = model(tgt_x.to(device), personalized=False, stencil_path=True)[0]
    best_t, best_nll = 1.0, float("inf")
    for t_val in np.linspace(0.3, 3.0, 55):
        nll = float(F.cross_entropy(src_logits / t_val, src_y.to(device)).item())
        if nll < best_nll:
            best_nll, best_t = nll, float(t_val)
    raw = classification_metrics(tgt_logits.cpu(), tgt_y)
    cal = classification_metrics((tgt_logits / best_t).cpu(), tgt_y)
    return {
        "raw_ece": float(raw["ece"]), "cal_ece": float(cal["ece"]),
        "raw_nll": float(raw["nll"]), "cal_nll": float(cal["nll"]),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary = {}

    # 1. Natural LODO: OfficeHome, PACS-R18, PACS-R50
    oh_lodo = []
    for d in range(4):
        for s in range(3):
            res = load_or_run(oh_lodo_cfg(d, s, tag="tnnls_ohlodo"))
            oh_lodo.append((d, s, float(res["final"]["stress_accuracy"])))
    summary["oh_lodo"] = oh_lodo

    for key, ds, tag in [("pacs_r18", "pacs_lodo", "tnnls_pacs18"), ("pacs_r50", "pacs_r50_lodo", "tnnls_pacs50")]:
        rows = []
        for d in range(4):
            for s in range(3):
                res = load_or_run(pacs_cfg(ds, d, s, tag=tag))
                rows.append((d, s, float(res["final"]["stress_accuracy"])))
        summary[key] = rows

    # 2. Controlled Shifts + Calibration
    ctrl = {}
    for ds, fn in [("cifar10", c10_cfg), ("cifar100", c100_cfg), ("officehome", oh_cfg)]:
        ctrl[ds] = [load_or_run(fn(s, tag="tnnls_ctrl"))["final"] for s in range(5)]
    summary["controlled"] = ctrl

    seed_cal, seed_f1, seed_cstd = [], [], []
    for s in range(5):
        ds_cal = []
        for ds in ["cifar10", "cifar100", "officehome"]:
            ckpt = MODELS / f"tnnls_ctrl_{ds}_FedSTENCIL_s{s}_a0.1_q1_p0.5.pt"
            blob = torch.load(ckpt, map_location=device)
            cfg_d = blob["config"]
            fed = load_federated_data(DATA, ds, 12, 0.1, 1.0, s, -1)
            mdl = StencilAdapter(fed.input_dim, fed.num_classes, cfg_d["hidden"], cfg_d["slots"], cfg_d["rank"]).to(device)
            mdl.load_state_dict(blob["model"])
            mdl.factual_adapter_scale = cfg_d["factual_adapter_scale"]
            mdl.synthesis_weight = cfg_d["synthesis_weight"]
            mdl.stability_floor = cfg_d["stability_floor"]
            ds_cal.append(_temp_cal(mdl, fed, device))
        seed_cal.append({k: float(np.mean([r[k] for r in ds_cal])) for k in ["raw_ece", "cal_ece", "raw_nll", "cal_nll"]})
        seed_f1.append(float(np.mean([100.0 * ctrl[ds][s]["stress_macro_f1"] for ds in ["cifar10", "cifar100", "officehome"]])))
        seed_cstd.append(float(np.mean([100.0 * ctrl[ds][s]["client_std"] for ds in ["cifar10", "cifar100", "officehome"]])))
    summary["fedstencil_add_metrics"] = {
        "macro_f1": (float(np.mean(seed_f1)), float(np.std(seed_f1, ddof=1))),
        "client_std": (float(np.mean(seed_cstd)), float(np.std(seed_cstd, ddof=1))),
        **{k: (float(np.mean([r[k] for r in seed_cal])), float(np.std([r[k] for r in seed_cal], ddof=1)))
           for k in ["raw_ece", "cal_ece", "raw_nll", "cal_nll"]},
    }

    # 3. CIFAR-100 15-Variant Ablation
    c100_variants = [
        ("full", "Full FedSTENCIL", {}),
        ("dict_only", r"Dictionary-only ($\lambda_h=0$)", {"synthesis_weight": 1.0}),
        ("bypass_only", r"Orthogonal bypass only ($h_\perp$)", {"variant": "bypass_only"}),
        ("random_fixed_stencil", "Random fixed stencil", {"variant": "random_fixed_stencil"}),
        ("no_stencil", "Random per-round stencil", {"variant": "no_stencil"}),
        ("all_one_stencil", "All-one / no gating", {"variant": "all_one_stencil"}),
        ("score_between", "Between-class score only", {"variant": "score_between"}),
        ("score_crossclient", "Cross-client score only", {"variant": "score_crossclient"}),
        ("uniform_fedavg", "Uniform FedAvg agg.", {"variant": "uniform_fedavg"}),
        ("sample_fedavg", r"Sample-weighted FedAvg ($p=1$)", {"variant": "sample_fedavg"}),
        ("no_aggregation", r"No reliability weight ($\lambda_g=0$)", {"variant": "no_aggregation"}),
        ("no_intervention", "No peer intervention", {"variant": "no_intervention"}),
        ("replace_global", "Global class-mean repl.", {"variant": "replace_global"}),
        ("single_counterfactual", "Single peer counterfactual", {"variant": "single_counterfactual"}),
        ("no_critic", "No private critic", {"variant": "no_critic"}),
    ]
    c100_abl = {}
    for key, label, kw in c100_variants:
        accs, f1s = [], []
        for s in range(5):
            tag = "tnnls_ctrl" if key == "full" else f"tnnls_abl_{key}"
            f = load_or_run(c100_cfg(s, tag=tag, **kw))["final"]
            accs.append(100.0 * f["stress_accuracy"])
            f1s.append(100.0 * f["stress_macro_f1"])
        c100_abl[key] = {"label": label, "accs": accs, "f1s": f1s}
    summary["c100_ablation"] = c100_abl

    # 4. Unified lambda_h Sweep
    byp_rows = []
    for lh in [0.0, 0.25, 0.55, 0.75, 1.0]:
        sw = round(1.0 - lh, 4)
        fac, shf, cf = [], [], []
        for s in range(5):
            tag = "tnnls_ctrl" if lh == 1.0 else ("tnnls_abl_dict_only" if lh == 0.0 else f"tnnls_lh{lh:g}")
            r = load_or_run(c100_cfg(s, synthesis_weight=sw, tag=tag))["final"]
            fac.append(100.0 * float(r["id_accuracy"]))
            shf.append(100.0 * float(r["stress_accuracy"]))
            cf.append(100.0 * float(r["counterfactual_stress_accuracy"]))
        byp_rows.append({
            "lambda_h": lh,
            "factual_mean": float(np.mean(fac)), "factual_std": float(np.std(fac, ddof=1)),
            "shifted_mean": float(np.mean(shf)), "shifted_std": float(np.std(shf, ddof=1)),
            "cf_mean": float(np.mean(cf)), "cf_std": float(np.std(cf, ddof=1)),
        })
    summary["bypass_sweep"] = byp_rows

    # 5. OfficeHome LODO Stencil & Aggregation Ablation
    oh_variants = [
        ("full", r"Full (Learned stencil + rel.\ agg.)", {}),
        ("no_stencil", "Random per-round stencil", {"variant": "no_stencil"}),
        ("random_fixed_stencil", "Random fixed stencil", {"variant": "random_fixed_stencil"}),
        ("all_one_stencil", "All-one / no gating", {"variant": "all_one_stencil"}),
        ("score_between", "Between-class score only", {"variant": "score_between"}),
        ("uniform_fedavg", "Uniform FedAvg agg.", {"variant": "uniform_fedavg"}),
        ("no_aggregation", r"No reliability weight ($\lambda_g=0$)", {"variant": "no_aggregation"}),
    ]
    oh_abl = {}
    for key, label, kw in oh_variants:
        vals = []
        per_dom = {str(d): [] for d in range(4)}
        for d in range(4):
            for s in range(3):
                acc = 100.0 * load_or_run(oh_lodo_abl_cfg(d, s, tag=f"tnnls_ohabl_{key}", **kw))["final"]["stress_accuracy"]
                vals.append(acc)
                per_dom[str(d)].append(acc)
        oh_abl[key] = {"label": label, "vals": vals, "per_dom": {d: float(np.mean(per_dom[d])) for d in per_dom}}
    summary["oh_lodo_ablation"] = oh_abl

    # 6. Sparse-Peer 5-Seed Regime Audit
    sp_rows = []
    for alpha, part in [(0.03, 0.25), (0.1, 0.5), (0.6, 1.0)]:
        row = {"alpha": alpha, "part": part}
        for key, kw in [("full", {}), ("zero_fb", {"variant": "zero_fallback_legacy"}), ("no_int", {"variant": "no_intervention"})]:
            accs, skip_rates = [], []
            for s in range(5):
                if alpha == 0.1 and part == 0.5 and key == "full":
                    tag = "tnnls_ctrl"
                elif alpha == 0.1 and part == 0.5 and key == "no_int":
                    tag = "tnnls_abl_no_intervention"
                else:
                    tag = f"tnnls_sp_{key}"
                res = load_or_run(c100_cfg(s, alpha=alpha, participation=part, audit_coordinates=(key == "full"), tag=tag, **kw))
                accs.append(100.0 * res["final"]["stress_accuracy"])
                pa = res.get("peer_audit", {})
                if pa.get("samples", 0) > 0:
                    skip_rates.append(100.0 * pa.get("fallback_samples", 0) / pa["samples"])
            row[key] = accs
            if key == "full" and skip_rates:
                row["skip_rate"] = float(np.mean(skip_rates))
        _, p_no = stats.ttest_rel(row["full"], row["no_int"])
        row["p_vs_noint"] = float(p_no)
        row["delta_vs_noint"] = float(np.mean(row["full"]) - np.mean(row["no_int"]))
        sp_rows.append(row)
    summary["sparse_peer"] = sp_rows

    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved unified TNNLS results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
