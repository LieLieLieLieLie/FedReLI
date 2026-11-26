"""5-seed CIFAR-100 Stiefel retraction ablation (Full vs row_norm vs no_stiefel) + h_perp paired CI."""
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
from fedstencil.model import StencilAdapter

DATA = ROOT / "data"
RESULTS = ROOT / "results"
MODELS = RESULTS / "models"


def load_or_run(cfg: ExperimentConfig) -> dict:
    stem = f"{cfg.tag}_{cfg.dataset}_{cfg.method}_s{cfg.seed}_a{cfg.alpha:g}_q{cfg.shift_strength:g}_p{cfg.participation:g}"
    if cfg.variant != "full":
        stem += f"_v{cfg.variant}"
    p = MODELS / f"{stem}.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return run_experiment(cfg)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=== 1. h_perp 5-seed paired ID vs Shifted difference & 95% CI ===", flush=True)
    hp_id, hp_st, dd_id, dd_st = [], [], [], []
    for s in range(5):
        ckpt = MODELS / f"tnnls_ctrl_cifar100_FedSTENCIL_s{s}_a0.1_q1_p0.5.pt"
        blob = torch.load(ckpt, map_location=device)
        cfg_d = blob["config"]
        fed = load_federated_data(DATA, "cifar100", 12, 0.1, 1.0, s, -1)
        mdl = StencilAdapter(fed.input_dim, fed.num_classes, cfg_d["hidden"], cfg_d["slots"], cfg_d["rank"]).to(device)
        mdl.load_state_dict(blob["model"])
        mdl.factual_adapter_scale = cfg_d["factual_adapter_scale"]
        mdl.synthesis_weight = cfg_d["synthesis_weight"]
        mdl.stability_floor = cfg_d["stability_floor"]
        mdl.eval()
        with torch.no_grad():
            for arr_h, arr_d, (sx, sy) in [(hp_id, dd_id, fed.pooled_test), (hp_st, dd_st, fed.pooled_stress)]:
                h = mdl.projector(sx.to(device))
                c = mdl.dictionary(h)
                hp = h - F.linear(c, mdl.dictionary.weight.T)
                stable = mdl.stability.clamp(0.02, 0.98)
                rg = mdl.stability_floor + (1.0 - mdl.stability_floor) * stable
                ng = rg / rg.mean().clamp_min(1e-4)
                sc = c * ng
                gd = F.linear(sc, mdl.dictionary.weight.T) + mdl.factual_adapter_scale * mdl.global_adapter(sc)
                arr_h.append(100.0 * float((mdl.classifier(hp).argmax(1).cpu() == sy).float().mean()))
                arr_d.append(100.0 * float((mdl.classifier(gd).argmax(1).cpu() == sy).float().mean()))
    diff_hp = np.array(hp_st) - np.array(hp_id)
    ci_hp = float(stats.t.ppf(0.975, 4) * diff_hp.std(ddof=1) / np.sqrt(5))
    _, p_hp = stats.ttest_rel(hp_st, hp_id)
    print(f"  h_perp (stress - id): {diff_hp.mean():+.2f}+-{ci_hp:.2f} pp (p={p_hp:.3f}) | diffs={[round(x,2) for x in diff_hp]}", flush=True)

    print("\n=== 2. 5-seed CIFAR-100 Stiefel Constraint Ablation ===", flush=True)
    specs = [
        ("no_stiefel", "Unconstrained dictionary", "tnnls_stiefel_abl"),
        ("row_norm", "Row-normalized (non-orthogonal)", "tnnls_stiefel_abl"),
        ("full", "Stiefel polar retraction (Full)", "tnnls_ctrl"),
    ]
    out = {}
    for var, label, tag in specs:
        accs, wcs, ortho_errs, leak_ratios = [], [], [], []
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
            # Load checkpoint to measure exact ||D D^T - I||_F and leakage ||D h_perp||_F / ||h_perp||_F
            stem = f"{tag}_cifar100_FedSTENCIL_s{s}_a0.1_q1_p0.5" + ("" if var == "full" else f"_v{var}")
            blob = torch.load(MODELS / f"{stem}.pt", map_location=device)
            fed = load_federated_data(DATA, "cifar100", 12, 0.1, 1.0, s, -1)
            mdl = StencilAdapter(fed.input_dim, fed.num_classes, 128, 64, 16).to(device)
            mdl.load_state_dict(blob["model"])
            mdl.eval()
            ortho_errs.append(mdl.orthogonality_error())
            with torch.no_grad():
                h = mdl.projector(fed.pooled_stress[0].to(device))
                c = mdl.dictionary(h)
                hp = h - F.linear(c, mdl.dictionary.weight.T)
                dhp = mdl.dictionary(hp)
                leak_ratios.append(float(dhp.norm() / hp.norm().clamp_min(1e-8)))
        out[var] = {"accs": accs, "wcs": wcs, "ortho": ortho_errs, "leak": leak_ratios}
        print(f"  {var:14s}: acc={np.mean(accs):.2f}+-{np.std(accs,ddof=1):.2f} wc={np.mean(wcs):.2f}+-{np.std(wcs,ddof=1):.2f} ||DD^T-I||={np.mean(ortho_errs):.2e} ||Dh_p||/||h_p||={np.mean(leak_ratios):.4f}", flush=True)

    full_a = np.array(out["full"]["accs"])
    for var in ["no_stiefel", "row_norm"]:
        diff = np.array(out[var]["accs"]) - full_a
        ci = float(stats.t.ppf(0.975, 4) * diff.std(ddof=1) / np.sqrt(5))
        _, p = stats.ttest_rel(out[var]["accs"], full_a)
        print(f"  {var:14s} vs Full: {diff.mean():+.2f}+-{ci:.2f} pp (p={p:.4f})", flush=True)


if __name__ == "__main__":
    main()
