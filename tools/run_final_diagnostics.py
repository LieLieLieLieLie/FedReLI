"""Fast final diagnostics for TNNLS submission:
1. Exact 5-seed Table XIII 2x2 factorial main effects + interaction + Holm family (df=4).
2. Orthogonal complement h_perp vs gated dictionary shortcut/client-ID probe on cached 5-seed C100 models.
3. Fixed-(alpha=0.1, p=0.5) peer-bank coverage de-confounding (peer_bank_fraction in {0.25, 0.50, 1.00}).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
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


def holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * pvals[i]))
        adj[i] = run
    return adj


def one_sample_ci_p(arr):
    arr = np.asarray(arr, dtype=float)
    m = float(arr.mean())
    ci = float(stats.t.ppf(0.975, len(arr) - 1) * arr.std(ddof=1) / np.sqrt(len(arr)))
    _, p = stats.ttest_1samp(arr, 0.0)
    return m, ci, float(p)


def part1_factorial():
    print("=== 1. Table XIII 2x2 Factorial Main Effects & Interaction (5 seeds, df=4) ===", flush=True)
    R = json.loads((RESULTS / "tables" / "gating_schedule_ablation.json").read_text(encoding="utf-8"))
    a00 = np.array(R["raw_gate_continuous"]["accs"])
    a01 = np.array(R["raw_gate"]["accs"])
    a10 = np.array(R["continuous_ema"]["accs"])
    a11 = np.array(R["full"]["accs"])
    m_norm = 0.5 * ((a11 - a01) + (a10 - a00))
    m_lock = 0.5 * ((a11 - a10) + (a01 - a00))
    inter = a11 - a01 - a10 + a00
    items = [("Norm main effect", m_norm), ("Lock main effect", m_lock), ("Interaction I_s", inter)]
    res = [one_sample_ci_p(v) for _, v in items]
    hp = holm([p for _, _, p in res])
    for (name, v), (m, ci, p), h in zip(items, res, hp):
        print(f"  {name:18s}: {m:+.2f}+-{ci:.2f} pp | raw_p={p:.4f} | p_Holm={h:.4f} | per-seed={[round(x,2) for x in v]}", flush=True)


def fit_linear_probe(x_tr, y_tr, x_te, y_te, num_classes, device, steps=200):
    clf = nn.Linear(x_tr.shape[1], num_classes).to(device)
    opt = torch.optim.Adam(clf.parameters(), lr=0.05, weight_decay=1e-4)
    x_tr, y_tr = x_tr.to(device), y_tr.to(device)
    x_te, y_te = x_te.to(device), y_te.to(device)
    for _ in range(steps):
        opt.zero_grad()
        F.cross_entropy(clf(x_tr), y_tr).backward()
        opt.step()
    with torch.no_grad():
        return float((clf(x_te).argmax(1) == y_te).float().mean().item()) * 100.0


def part2_hperp_probe():
    print("\n=== 2. Orthogonal Complement h_perp vs Dictionary Subspace Diagnostic (5-seed C100) ===", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res_rows = {k: [] for k in [
        "hperp_class_id", "hperp_class_stress", "dict_class_id", "dict_class_stress",
        "full_class_id", "full_class_stress",
        "hperp_client_acc", "rawdict_client_acc", "gateddict_client_acc",
    ]}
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

        # 2a. Deployed classifier stability under shortcut reassociation (ID vs Stress)
        with torch.no_grad():
            for split_name, (sx, sy) in [("id", fed.pooled_test), ("stress", fed.pooled_stress)]:
                x_d = sx.to(device)
                h = mdl.projector(x_d)
                c = mdl.dictionary(h)
                raw_dict = F.linear(c, mdl.dictionary.weight.T)
                h_perp = h - raw_dict
                stable = mdl.stability.clamp(0.02, 0.98)
                rg = mdl.stability_floor + (1.0 - mdl.stability_floor) * stable
                ng = rg / rg.mean().clamp_min(1e-4)
                sc = c * ng
                gated_dict = F.linear(sc, mdl.dictionary.weight.T) + mdl.factual_adapter_scale * mdl.global_adapter(sc)
                full_r = h_perp + gated_dict
                res_rows[f"hperp_class_{split_name}"].append(100.0 * float((mdl.classifier(h_perp).argmax(1).cpu() == sy).float().mean()))
                res_rows[f"dict_class_{split_name}"].append(100.0 * float((mdl.classifier(gated_dict).argmax(1).cpu() == sy).float().mean()))
                res_rows[f"full_class_{split_name}"].append(100.0 * float((mdl.classifier(full_r).argmax(1).cpu() == sy).float().mean()))

            # 2b. Client-ID linear probe on pooled client train/val features (controlling for class via residualizing class means)
            hp_tr, rd_tr, gd_tr, cid_tr, y_tr_all = [], [], [], [], []
            hp_te, rd_te, gd_te, cid_te, y_te_all = [], [], [], [], []
            for cid, cdata in fed.clients.items():
                for is_tr, cx, cy in [(True, cdata.train_x, cdata.train_y), (False, cdata.test_x, cdata.test_y)]:
                    h = mdl.projector(cx.to(device))
                    c = mdl.dictionary(h)
                    rd = F.linear(c, mdl.dictionary.weight.T)
                    hp = h - rd
                    stable = mdl.stability.clamp(0.02, 0.98)
                    rg = mdl.stability_floor + (1.0 - mdl.stability_floor) * stable
                    ng = rg / rg.mean().clamp_min(1e-4)
                    gd = F.linear(c * ng, mdl.dictionary.weight.T)
                    if is_tr:
                        hp_tr.append(hp.cpu()); rd_tr.append(rd.cpu()); gd_tr.append(gd.cpu())
                        cid_tr.append(torch.full((len(cy),), cid, dtype=torch.long)); y_tr_all.append(cy)
                    else:
                        hp_te.append(hp.cpu()); rd_te.append(rd.cpu()); gd_te.append(gd.cpu())
                        cid_te.append(torch.full((len(cy),), cid, dtype=torch.long)); y_te_all.append(cy)
            hp_tr, rd_tr, gd_tr = torch.cat(hp_tr), torch.cat(rd_tr), torch.cat(gd_tr)
            hp_te, rd_te, gd_te = torch.cat(hp_te), torch.cat(rd_te), torch.cat(gd_te)
            cid_tr, cid_te = torch.cat(cid_tr), torch.cat(cid_te)
            y_tr_all, y_te_all = torch.cat(y_tr_all), torch.cat(y_te_all)
            # Class-conditional centering to control for label skew across clients
            for feat_tr, feat_te in [(hp_tr, hp_te), (rd_tr, rd_te), (gd_tr, gd_te)]:
                for cls in range(fed.num_classes):
                    mtr = (y_tr_all == cls)
                    if mtr.any():
                        mu = feat_tr[mtr].mean(0, keepdim=True)
                        feat_tr[mtr] -= mu
                        mte = (y_te_all == cls)
                        if mte.any():
                            feat_te[mte] -= mu
        res_rows["hperp_client_acc"].append(fit_linear_probe(hp_tr, cid_tr, hp_te, cid_te, 12, device))
        res_rows["rawdict_client_acc"].append(fit_linear_probe(rd_tr, cid_tr, rd_te, cid_te, 12, device))
        res_rows["gateddict_client_acc"].append(fit_linear_probe(gd_tr, cid_tr, gd_te, cid_te, 12, device))

    for k, v in res_rows.items():
        print(f"  {k:22s}: {np.mean(v):.2f}+-{np.std(v, ddof=1):.2f}%", flush=True)


def part3_deconfounded_coverage():
    print("\n=== 3. De-confounded Peer-Bank Coverage (fixed alpha=0.1, p=0.5, 5 seeds) ===", flush=True)
    no_int = [100.0 * json.loads((MODELS / f"tnnls_abl_no_intervention_cifar100_FedSTENCIL_s{s}_a0.1_q1_p0.5_vno_intervention.json").read_text())["final"]["stress_accuracy"] for s in range(5)]
    full_100 = [100.0 * json.loads((MODELS / f"tnnls_ctrl_cifar100_FedSTENCIL_s{s}_a0.1_q1_p0.5.json").read_text())["final"]["stress_accuracy"] for s in range(5)]
    print(f"  frac=0.00 (No interv.): {np.mean(no_int):.2f}+-{np.std(no_int, ddof=1):.2f}%", flush=True)
    for frac in [0.25, 0.50]:
        vals = []
        for s in range(5):
            cfg = ExperimentConfig(
                dataset="cifar100", method="FedSTENCIL", seed=s,
                alpha=0.1, participation=0.5, lr=0.035, hidden=128, slots=64, rank=16,
                intervention_weight=0.18, peer_std_scale=0.50,
                critic_consistency_weight=1.50,
                reliability_aggregation_strength=0.02, peer_bank_fraction=frac,
                tag=f"tnnls_cov_{int(frac*100)}", data_root=str(DATA), output_dir=str(RESULTS),
            )
            vals.append(100.0 * run_experiment(cfg)["final"]["stress_accuracy"])
        diff = np.array(vals) - np.array(no_int)
        m, ci, p = one_sample_ci_p(diff)
        print(f"  frac={frac:.2f}             : {np.mean(vals):.2f}+-{np.std(vals, ddof=1):.2f}% | vs NoInt: {m:+.2f}+-{ci:.2f} pp (p={p:.3f})", flush=True)
    diff100 = np.array(full_100) - np.array(no_int)
    m, ci, p = one_sample_ci_p(diff100)
    print(f"  frac=1.00 (Full)      : {np.mean(full_100):.2f}+-{np.std(full_100, ddof=1):.2f}% | vs NoInt: {m:+.2f}+-{ci:.2f} pp (p={p:.3f})", flush=True)


if __name__ == "__main__":
    part1_factorial()
    part2_hperp_probe()
    part3_deconfounded_coverage()
