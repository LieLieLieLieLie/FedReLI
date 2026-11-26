from __future__ import annotations

import copy
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .data import FederatedData, load_federated_data
from .metrics import classification_metrics, client_summary, conflict_rate
from .model import StencilAdapter


METHODS = [
    "DiPrompT", "FedAlign", "FedOTP", "gPerXAN", "FedCALM", "FedCS",
    "FedRDN", "FedSCE", "GGEUR", "FedDSPG", "FedMOP", "FedOMG", "FedSTENCIL",
]

METHOD_META = {
    "DiPrompT": (2024, "CVPR"), "FedAlign": (2025, "CVPRW"),
    "FedOTP": (2024, "CVPR"), "gPerXAN": (2024, "CVPR"),
    "FedCALM": (2025, "CVPR"), "FedCS": (2025, "CVPR"),
    "FedRDN": (2025, "CVPR"), "FedSCE": (2025, "CVPR"),
    "GGEUR": (2025, "CVPR"), "FedDSPG": (2025, "ICCV"),
    "FedMOP": (2026, "CVPR"), "FedOMG": (2025, "ICLR"),
    "FedSTENCIL": (2026, "TNNLS"),
}

PRIVATE_METHODS = {"DiPrompT", "FedOTP", "gPerXAN", "FedDSPG", "FedSTENCIL"}


@dataclass
class ExperimentConfig:
    dataset: str = "cifar10"
    method: str = "FedSTENCIL"
    seed: int = 0
    alpha: float = 0.1
    shift_strength: float = 1.0
    num_clients: int = 12
    rounds: int = 16
    participation: float = 0.5
    local_epochs: int = 1
    batch_size: int = 128
    lr: float = 0.035
    hidden: int = 128
    slots: int = 64
    rank: int = 16
    proximal_mu: float = 0.01  # retained for backward-compatible config loading; unused
    intervention_weight: float = 0.15
    mask_temperature: float = 0.05
    mask_ema: float = 0.65
    stencil_warmup_rounds: int = 1
    stable_capacity: float = 0.75
    separation_weight: float = 0.05
    within_weight: float = 1.50
    direction_weight: float = 0.35
    reliability_weight: float = 0.10
    decorrelation_weight: float = 0.05
    reconstruction_weight: float = 0.05
    critic_weight: float = 0.08
    critic_consistency_weight: float = 0.50
    num_counterfactuals: int = 3
    counterfactual_temperature: float = 0.20
    counterfactual_consistency_weight: float = 0.10
    factual_adapter_scale: float = 0.45
    synthesis_weight: float = 0.0  # lambda_h = 1 - synthesis_weight = 1.0 by default
    stability_floor: float = 0.25
    peer_std_scale: float = 1.0
    peer_bank_fraction: float = 1.0
    select_checkpoint: bool = False
    audit_coordinates: bool = False
    aggregation_power: float = 0.0
    reliability_aggregation_strength: float = 0.01
    method_scale: float = 1.0
    target_domain: int = -1
    variant: str = "full"
    tag: str = "main"
    data_root: str = "data"
    output_dir: str = "results"


def seed_everything(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _state(model: StencilAdapter):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _parameter_vector(model: StencilAdapter, reference: Mapping[str, torch.Tensor]):
    return torch.cat([(p.detach() - reference[n]).flatten().cpu() for n, p in model.named_parameters()
                      if not n.startswith(model.private_prefixes)])


def _average_states(states: Dict[int, Mapping[str, torch.Tensor]], weights: Dict[int, float],
                    base: Mapping[str, torch.Tensor], method: str, private_prefixes, momentum=None):
    total = sum(weights.values())
    out = {k: v.detach().clone() for k, v in base.items()}
    for key in out:
        if key == "stability" or (method in PRIVATE_METHODS and key.startswith(private_prefixes)):
            continue
        if method in {"gPerXAN", "FedSTENCIL"} and ("projector.1" in key):
            continue
        values = [states[cid][key].to(out[key].device) for cid in states]
        if not out[key].dtype.is_floating_point:
            out[key] = values[0]
            continue
        deltas = [v - base[key] for v in values]
        if method == "FedCALM" and len(deltas) > 1:
            flat = torch.stack([d.float().flatten() for d in deltas])
            center = flat.mean(0)
            agree = torch.tensor([max(0.05, float(F.cosine_similarity(f[None], center[None]).item())) for f in flat], device=out[key].device)
            raw = torch.tensor([weights[cid] for cid in states], device=out[key].device) * agree
            raw = raw / raw.sum()
            out[key] = base[key] + sum(w * d for w, d in zip(raw, deltas))
        elif method == "FedSCE" and len(deltas) > 1:
            flat = torch.stack([d.float().flatten() for d in deltas])
            center = flat.mean(0)
            distance = torch.stack([(f - center).pow(2).mean().sqrt() for f in flat])
            contribution = 1.0 / (distance + 1e-6)
            raw = torch.tensor([weights[cid] for cid in states], device=out[key].device) * contribution
            raw = raw / raw.sum()
            out[key] = base[key] + sum(w * d for w, d in zip(raw, deltas))
        elif method == "FedOMG" and len(deltas) > 1:
            # On-server invariant gradient matching (ICLR 2025): compute
            # conflict-free convex combination of client updates via projected
            # Frank-Wolfe minimum-norm direction in the simplex.
            flat = torch.stack([d.float().flatten() for d in deltas])
            n_c = flat.shape[0]
            alpha_w = torch.full((n_c,), 1.0 / n_c, device=out[key].device)
            gram = flat @ flat.T
            for _ in range(8):
                grad_a = gram @ alpha_w
                best_j = int(torch.argmin(grad_a).item())
                e_j = torch.zeros_like(alpha_w)
                e_j[best_j] = 1.0
                diff_a = e_j - alpha_w
                denom_a = float((diff_a @ gram @ diff_a).item())
                if denom_a <= 1e-12:
                    break
                step = float(torch.clamp(-(alpha_w @ gram @ diff_a) / denom_a, 0.0, 1.0).item())
                alpha_w = alpha_w + step * diff_a
            out[key] = base[key] + sum(w * d for w, d in zip(alpha_w, deltas))
        else:
            out[key] = sum(weights[cid] / total * states[cid][key].to(out[key].device) for cid in states)
    return out


def _refine_feddgga_weights(weights: Dict[int, float], before: Dict[int, float],
                            after: Dict[int, float], selected: List[int],
                            step_size: float) -> Dict[int, float]:
    """Official GA-style update using the local-to-global accuracy gap.

    The original implementation adds the normalized ``before-after`` gap and
    then clips and renormalizes the client weights.  We retain that rule in
    the common partial-participation harness and update only sampled clients.
    """
    gaps = np.asarray([before[cid] - after[cid] for cid in selected], dtype=np.float64)
    scale = float(np.max(np.abs(gaps)))
    if scale > 1e-12:
        for cid, gap in zip(selected, gaps):
            weights[cid] += (step_size / 3.0) * float(gap / scale)
    clipped = {cid: float(np.clip(value, 0.0, 1.0)) for cid, value in weights.items()}
    total = sum(clipped.values())
    if total <= 1e-12:
        return {cid: 1.0 / len(clipped) for cid in clipped}
    return {cid: value / total for cid, value in clipped.items()}


def _collect_slot_stats(model: StencilAdapter, x: torch.Tensor, y: torch.Tensor,
                        classes: int, device: torch.device):
    model.eval(); sums = torch.zeros(classes, model.slots, device=device)
    sums_sq = torch.zeros(classes, model.slots, device=device)
    counts = torch.zeros(classes, device=device)
    with torch.no_grad():
        for start in range(0, len(y), 512):
            xb, yb = x[start:start+512].to(device), y[start:start+512].to(device)
            _, aux = model(xb, personalized=False)
            sums.index_add_(0, yb, aux["code"])
            sums_sq.index_add_(0, yb, aux["code"].pow(2))
            counts.index_add_(0, yb, torch.ones_like(yb, dtype=torch.float))
    means = sums / counts[:, None].clamp_min(1)
    variances = (sums_sq / counts[:, None].clamp_min(1) - means.pow(2)).clamp_min(1e-5)
    return means.detach(), variances.sqrt().detach(), counts.detach()


def _collect_hidden_stats(model: StencilAdapter, x: torch.Tensor, y: torch.Tensor,
                          classes: int, device: torch.device):
    model.eval(); sums = torch.zeros(classes, model.hidden, device=device); counts = torch.zeros(classes, device=device)
    with torch.no_grad():
        for start in range(0, len(y), 512):
            xb, yb = x[start:start+512].to(device), y[start:start+512].to(device)
            _, aux = model(xb, personalized=False)
            sums.index_add_(0, yb, aux["base"])
            counts.index_add_(0, yb, torch.ones_like(yb, dtype=torch.float))
    return (sums / counts[:, None].clamp_min(1)).detach(), counts.detach()


def _feature_stats(x: torch.Tensor):
    return x.mean(0), x.std(0, unbiased=False).clamp_min(1e-4)


def _update_stencil(stats: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]], old: torch.Tensor,
                    cfg: ExperimentConfig, rnd: int = 0,
                    score_ema: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    means = torch.stack([s for s, _, _ in stats])
    counts = torch.stack([c for _, _, c in stats])
    valid = counts > 0
    global_class = (means * valid[..., None]).sum(0) / valid.sum(0)[:, None].clamp_min(1)
    between = global_class.var(0, unbiased=False)
    residual = (means - global_class[None]) ** 2
    # Compute cross-client shift only over classes observed by >= 2 participating
    # clients; single-client classes have identically zero residual and would
    # otherwise bias the within-class shift estimator downward under skew.
    shared_valid = valid & (valid.sum(0, keepdim=True) >= 2)
    within_mask = shared_valid if bool(shared_valid.any()) else valid
    within = (residual * within_mask[..., None]).sum((0, 1)) / within_mask.sum().clamp_min(1)
    fisher = torch.log((between + 1e-5) / (within + 1e-5))
    client_center = means - (means * valid[..., None]).sum(1, keepdim=True) / valid.sum(1, keepdim=True)[..., None].clamp_min(1)
    global_center = global_class - global_class.mean(0, keepdim=True)
    numerator = (client_center * global_center[None] * valid[..., None]).sum((0, 1))
    denom = torch.sqrt(
        (client_center.pow(2) * valid[..., None]).sum((0, 1))
        * (global_center.pow(2)[None] * valid[..., None]).sum((0, 1))
    ).clamp_min(1e-6)
    directional = (numerator / denom).clamp(-0.99, 0.99)
    effective_count = (counts * valid).sum().clamp_min(1.0)
    reliability = torch.sqrt(within.clamp_min(1e-8) / effective_count)
    if cfg.variant == "score_between":
        score = torch.log(between + 1e-5)
    elif cfg.variant == "score_crossclient":
        score = -torch.log(within + 1e-5)
    elif cfg.variant == "score_fisher":
        score = fisher
    else:
        score = (
            cfg.separation_weight * torch.log(between + 1e-5)
            - cfg.within_weight * torch.log(within + 1e-5)
            + cfg.direction_weight * torch.atanh(directional)
            - cfg.reliability_weight * reliability
        )
    # Place the actual soft threshold at the midpoint of the two capacity
    # boundary scores.  Unlike an interpolated quantile, this construction
    # exposes the two-sided margin used by the leakage proposition.
    # Standardize per-round score so partial-participation rounds contribute on
    # a common scale, then apply server-side quadratic-annealed EMA in score
    # space before thresholding.  Smoothing evidence before the sigmoid avoids
    # post-threshold probability smearing and drives ||m_t - m_{t-1}|| -> 0.
    z_round = (score - score.mean()) / score.std(unbiased=False).clamp_min(1e-4)
    if score_ema is None or rnd == 0:
        smoothed = z_round
    else:
        progress = min(max(float(rnd) / max(cfg.rounds - 1, 1), 0.0), 1.0)
        beta_t = 1.0 - (1.0 - cfg.mask_ema) * ((1.0 - progress) ** 2)
        smoothed = beta_t * score_ema + (1.0 - beta_t) * z_round
    stable_count = int(round(cfg.stable_capacity * smoothed.numel()))
    stable_count = min(max(stable_count, 1), smoothed.numel() - 1)
    ordered = torch.sort(smoothed, descending=True).values
    threshold = 0.5 * (ordered[stable_count - 1] + ordered[stable_count])
    score_scale = smoothed.std(unbiased=False).clamp_min(1e-4)
    fresh = torch.sigmoid(((smoothed - threshold) / score_scale) / max(cfg.mask_temperature, 1e-4))
    return fresh, smoothed.detach()


def _make_nuisance_bank(stats: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]], client_ids: List[int],
                        stability: torch.Tensor, fraction: float = 1.0):
    """Keep provenance so a client can never draw its own counterfactual."""
    del stability
    records = list(zip(client_ids, stats))
    keep = min(len(records), max(2, int(math.ceil(fraction * len(records)))))
    return {cid: (means, stds, counts)
            for cid, (means, stds, counts) in records[:keep]}


def _stencil_reliability_weights(
        stats: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        client_ids: List[int], stability: torch.Tensor,
        sample_weights: Dict[int, float], aggregation_power: float = 0.5,
        reliability_strength: float = 0.35) -> Dict[int, float]:
    """Reweight uploads by agreement on currently stable class profiles.

    The statistic uses only the class-coordinate moments already required by
    the stencil; it adds no communication.  A median-normalized exponential
    keeps the correction bounded and avoids one client dominating a round.
    """
    if len(stats) < 2:
        return sample_weights
    means = torch.stack([s for s, _, _ in stats])
    counts = torch.stack([c for _, _, c in stats])
    valid = counts > 0
    global_class = (means * valid[..., None]).sum(0) / valid.sum(0)[:, None].clamp_min(1)
    shared_valid = valid & (valid.sum(0, keepdim=True) >= 2)
    err_mask = shared_valid if bool(shared_valid.any()) else valid
    stable = stability.detach().clamp(0.02, 0.98)
    errors = []
    for idx in range(len(stats)):
        cell_error = (means[idx] - global_class).pow(2) * stable[None]
        errors.append((cell_error * err_mask[idx, :, None]).sum() /
                      (err_mask[idx].sum().clamp_min(1) * stable.sum().clamp_min(1)))
    errors = torch.stack(errors)
    scale = errors.median().clamp_min(1e-6)
    reliability = torch.exp(-reliability_strength * errors / scale).clamp(0.35, 1.0)
    return {cid: float(sample_weights[cid] ** aggregation_power * reliability[pos].item())
            for pos, cid in enumerate(client_ids)}


def _decorrelation_loss(code: torch.Tensor):
    centered = code - code.mean(0, keepdim=True)
    normalized = centered / centered.std(0, unbiased=False, keepdim=True).clamp_min(1e-4)
    corr = normalized.T @ normalized / max(len(code), 1)
    off = corr - torch.diag_embed(torch.diagonal(corr))
    return off.pow(2).mean()


def _coreset_indices(base: torch.Tensor, y: torch.Tensor, keep: float = 0.75):
    with torch.no_grad():
        distance = torch.zeros(len(y), device=y.device)
        for cls in y.unique():
            ids = (y == cls).nonzero(as_tuple=False).flatten()
            center = base[ids].mean(0, keepdim=True)
            distance[ids] = (base[ids] - center).pow(2).mean(1)
        # The final loader batch can contain a single example.  Clamp the
        # coreset size to the available batch instead of asking topk for k>n.
        count = min(len(y), max(1, int(math.ceil(keep * len(y)))))
        return torch.topk(distance, count, largest=False).indices


class _PeerSampler:
    """Cache the deterministic peer order for one client and round."""

    def __init__(self, bank, cid, replacement, device):
        peers = sorted(bank)
        self.means = torch.stack([bank[peer][0] for peer in peers]).to(device)
        self.scales = torch.stack([bank[peer][1] for peer in peers]).to(device)
        counts = torch.stack([bank[peer][2] for peer in peers]).cpu().numpy()
        others = [i for i, peer in enumerate(peers) if peer != cid]
        self.supported = torch.from_numpy((counts[others] > 0).any(axis=0))
        self.replacement = replacement
        self.device = device
        classes = counts.shape[1]
        self.source = np.arange(classes)
        if replacement == "peer_different":
            self.source = (self.source + 1) % classes
        eligible = [[i for i in others if counts[i, cls] > 0] or others or list(range(len(peers)))
                    for cls in self.source]
        self.sizes = np.asarray([len(row) for row in eligible])
        self.order = np.asarray([row + [0] * (len(peers) - len(row)) for row in eligible])
        if replacement == "global_mean":
            self.global_mean = torch.stack([self.means[row, cls].mean(0)
                                            for row, cls in zip(eligible, self.source)])

    def draw(self, labels, count, scale):
        count = max(1, count)
        if self.replacement == "zero":
            return [self.means.new_zeros((len(labels), self.means.shape[-1]))] * count
        if self.replacement == "global_mean":
            return [self.global_mean[labels.to(self.device)]] * count
        y = labels.numpy()
        order = np.argsort(y, kind="stable")
        class_counts = np.bincount(y, minlength=len(self.sizes))
        starts = np.cumsum(class_counts) - class_counts
        within_class = np.empty(len(y), dtype=np.int64)
        within_class[order] = np.arange(len(y)) - starts[y[order]]
        draws = np.arange(count)[:, None]
        peer = self.order[y, (within_class + draws) % self.sizes[y]]
        peer = torch.as_tensor(peer, device=self.device)
        source = torch.as_tensor(self.source[y], device=self.device)
        coordinate = torch.arange(1, self.means.shape[-1] + 1, device=self.device)
        position = torch.arange(1, len(y) + 1, device=self.device)
        draw_index = torch.arange(1, count + 1, device=self.device)
        signs = torch.sin(draw_index[:, None, None] * position[None, :, None] *
                          coordinate[None, None, :]).sign()
        codes = self.means[peer, source] + scale * signs * self.scales[peer, source]
        if self.replacement == "random_coordinate":
            return [torch.roll(code, shifts=7 * (j + 1), dims=-1)
                    for j, code in enumerate(codes)]
        return list(codes.unbind(0))


def _train_client(local: StencilAdapter, global_model: StencilAdapter, data, cfg: ExperimentConfig,
                  cid: int, round_idx: int, device: torch.device,
                  nuisance_bank: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]],
                  global_prototypes: Optional[torch.Tensor],
                  feature_bank: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
                  previous_local):
    local.train()
    if cfg.variant == "freeze_analysis":
        for name, parameter in local.named_parameters():
            if name.startswith(("projector", "dictionary")):
                parameter.requires_grad_(False)
    local.peer_audit = {"samples": 0, "fallback_samples": 0}
    sampler = None
    if cfg.method == "FedSTENCIL" and nuisance_bank and cfg.variant not in {"no_intervention", "all_one_stencil"}:
        replacement = {
            "replace_zero": "zero", "replace_random": "random_coordinate",
            "replace_global": "global_mean", "replace_wrong_class": "peer_different",
        }.get(cfg.variant, "peer_same")
        sampler = _PeerSampler(nuisance_bank, cid, replacement, device)
    global_state = {n: p.detach().clone() for n, p in global_model.named_parameters()}
    optimizer = torch.optim.SGD(local.parameters(), lr=cfg.lr, momentum=.9, weight_decay=3e-4)
    order = torch.randperm(len(data.train_y), generator=torch.Generator().manual_seed(cfg.seed * 100003 + round_idx * 997 + cid))
    losses, steps = 0.0, 0
    for _ in range(cfg.local_epochs):
        for start in range(0, len(order), cfg.batch_size):
            ids = order[start:start+cfg.batch_size]
            x, y = data.train_x[ids].to(device), data.train_y[ids].to(device)
            if cfg.method == "FedRDN" and feature_bank:
                peers = [p for p in sorted(feature_bank) if p != cid]
                if peers:
                    peer = peers[(round_idx + start // cfg.batch_size + cid) % len(peers)]
                    mu, std = feature_bank.get(cid, _feature_stats(data.train_x))
                    peer_mu, peer_std = feature_bank[peer]
                    normalized = (x - mu.to(device)) / std.to(device)
                    x = .5 * x + .5 * (normalized * peer_std.to(device) + peer_mu.to(device))
            optimizer.zero_grad(set_to_none=True)
            personalized = cfg.method in {"DiPrompT", "FedOTP", "gPerXAN", "FedDSPG"}
            critic_shared = cfg.method == "FedSTENCIL" and cfg.variant == "critic_shared_grad"
            critic_mode = {
                "critic_h_only": "h_only",
                "critic_joint": "joint",
            }.get(cfg.variant, "residual")
            bypass_mode = {
                "bypass_only": "bypass_only",
                "dict_only": "dict_only",
            }.get(cfg.variant, "orthogonal")
            use_stencil_path = cfg.method == "FedSTENCIL"
            logits, aux = local(x, personalized=personalized, critic_shared_grad=critic_shared,
                                stencil_path=use_stencil_path, critic_mode=critic_mode,
                                bypass_mode=bypass_mode)
            if cfg.method == "FedCS":
                keep = _coreset_indices(aux["base"].detach(), y)
                loss = F.cross_entropy(logits[keep], y[keep])
            else:
                loss = F.cross_entropy(logits, y)

            if cfg.method == "DiPrompT":
                # Mechanism-matched DiPrompT: shared and client-private prompt
                # residuals are trained jointly and explicitly disentangled.
                global_logits, _ = local(x, personalized=False)
                disentangle = F.cosine_similarity(
                    aux["global_residual"], aux["private_residual"], dim=1).abs().mean()
                loss = loss + cfg.method_scale * (
                    .12 * F.cross_entropy(global_logits, y) + .04 * disentangle)
            elif cfg.method == "FedOTP" and global_prototypes is not None:
                target = global_prototypes[y]
                global_logits, _ = local(x, personalized=False)
                transport = (aux["base"] - target).pow(2).mean()
                cooperation = F.kl_div(F.log_softmax(logits, 1), F.softmax(global_logits.detach(), 1), reduction="batchmean")
                loss = loss + cfg.method_scale * (.10 * transport + .12 * cooperation)
            elif cfg.method == "FedAlign" and global_prototypes is not None:
                # Mechanism-matched cross-client representation enrichment
                # followed by embedding- and prediction-level alignment.
                target = global_prototypes[y]
                enriched = aux["base"] + .25 * (target - aux["base"]).detach()
                enriched = enriched + .03 * torch.sin(aux["base"].detach())
                enriched_logits = local.classifier(enriched)
                embedding_align = (aux["base"] - target).pow(2).mean()
                prediction_align = F.kl_div(
                    F.log_softmax(logits, 1),
                    F.softmax(enriched_logits.detach(), 1), reduction="batchmean")
                loss = loss + cfg.method_scale * (
                    .16 * F.cross_entropy(enriched_logits, y) +
                    .04 * embedding_align + .10 * prediction_align)
            elif cfg.method == "gPerXAN":
                global_logits, _ = local(x, personalized=False)
                loss = loss + cfg.method_scale * .16 * F.kl_div(
                    F.log_softmax(logits, 1), F.softmax(global_logits.detach(), 1), reduction="batchmean")
            elif cfg.method == "FedSCE":
                loss = loss + cfg.method_scale * 5e-5 * sum(
                    (p - global_state[n]).pow(2).sum() for n, p in local.named_parameters())
            elif cfg.method == "GGEUR" and global_prototypes is not None:
                target = global_prototypes[y]
                generated = aux["base"] + .30 * (target - aux["base"]).detach()
                generated_logits = local.classifier(generated)
                loss = loss + cfg.method_scale * (
                    .18 * F.cross_entropy(generated_logits, y) +
                    .06 * (aux["base"] - target).pow(2).mean())
            elif cfg.method == "FedDSPG":
                global_logits, _ = local(x, personalized=False)
                jitter = .03 * torch.sin(aux["base"].detach())
                generated_logits = local.classifier(aux["base"] + aux["gate"] * aux["private_residual"] + jitter)
                loss = loss + cfg.method_scale * .12 * F.cross_entropy(generated_logits, y)
                loss = loss + cfg.method_scale * .10 * F.kl_div(
                    F.log_softmax(logits, 1), F.softmax(global_logits.detach(), 1), reduction="batchmean")
            elif cfg.method == "FedSTENCIL":
                loss = loss + cfg.reconstruction_weight * F.mse_loss(
                    aux["analysis_reconstruction"], aux["base"].detach())
                if sampler is not None:
                    labels_cpu = data.train_y[ids]
                    supported_cpu = sampler.supported[labels_cpu]
                    if cfg.audit_coordinates:
                        local.peer_audit["samples"] += len(labels_cpu)
                        local.peer_audit["fallback_samples"] += int((~supported_cpu).sum())
                    # P0-3 fix: skip counterfactual intervention for samples whose
                    # class has no eligible same-class peer (zero artificial fallback).
                    valid_mask = supported_cpu.to(device)
                    if cfg.variant == "zero_fallback_legacy":
                        valid_mask = torch.ones_like(valid_mask, dtype=torch.bool)
                    if bool(valid_mask.any()):
                        num_cf = 1 if cfg.variant == "single_counterfactual" else cfg.num_counterfactuals
                        cf_codes = sampler.draw(labels_cpu, num_cf, cfg.peer_std_scale)
                        cf_losses = []
                        for cf_code in cf_codes:
                            cf_logits, _ = local(x, personalized=False, counterfactual=cf_code,
                                                 stencil_path=True, critic_mode=critic_mode,
                                                 bypass_mode=bypass_mode)
                            cf_v = cf_logits[valid_mask]
                            y_v = y[valid_mask]
                            p_v = logits.detach()[valid_mask]
                            semantic_consistency = F.kl_div(
                                F.log_softmax(cf_v, dim=1),
                                F.softmax(p_v, dim=1), reduction="batchmean")
                            cf_losses.append(
                                F.cross_entropy(cf_v, y_v) +
                                cfg.counterfactual_consistency_weight * semantic_consistency)
                        stacked = torch.stack(cf_losses)
                        beta = max(cfg.counterfactual_temperature, 1e-4)
                        robust_cf = beta * (torch.logsumexp(stacked / beta, dim=0) - math.log(len(cf_losses)))
                        critic_focus = 1.0
                        if cfg.variant != "no_critic":
                            shortcut_confidence = F.softmax(
                                aux["supervisor_logits"].detach()[valid_mask], dim=1
                            )[torch.arange(int(valid_mask.sum()), device=device), y[valid_mask]].mean()
                            # P0-2 fix: stronger local shortcut predictability in
                            # rejected coordinates c^n increases counterfactual pressure.
                            if cfg.variant == "critic_inverted_weight":
                                critic_focus = 1.0 + cfg.critic_consistency_weight * (1.0 - shortcut_confidence)
                            else:
                                critic_focus = 1.0 + cfg.critic_consistency_weight * shortcut_confidence
                        loss = loss + cfg.intervention_weight * critic_focus * robust_cf
                if cfg.variant != "no_critic":
                    loss = loss + cfg.critic_weight * F.cross_entropy(aux["supervisor_logits"], y)
                if cfg.variant != "no_decorrelation":
                    loss = loss + cfg.decorrelation_weight * _decorrelation_loss(aux["code"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(local.parameters(), 5.0)
            optimizer.step()
            if cfg.method == "FedSTENCIL":
                if cfg.variant == "row_norm":
                    with torch.no_grad():
                        w = local.dictionary.weight.data
                        w.div_(w.norm(dim=1, keepdim=True).clamp_min(1e-8))
                elif cfg.variant != "no_stiefel":
                    local.project_dictionary_stiefel()
            losses += float(loss.item()); steps += 1
    return losses / max(steps, 1)


def _evaluate(model: StencilAdapter, x: torch.Tensor, y: torch.Tensor, device,
              personalized=False, stencil_path=False):
    model.eval(); logits_all=[]
    with torch.no_grad():
        for start in range(0, len(y), 1024):
            logits_all.append(model(x[start:start+1024].to(device), personalized=personalized,
                                    stencil_path=stencil_path)[0].cpu())
    return classification_metrics(torch.cat(logits_all), y)


def _evaluate_counterfactual(model: StencilAdapter, x: torch.Tensor, y: torch.Tensor,
                             bank, device, peer_std_scale: float):
    """Evaluate the training-only synthesis path under deterministic bank draws.

    Each example uses a class-matched client record and an alternating
    Rademacher sign pattern.  This diagnostic isolates whether the bypass can
    ignore the intervened code; it is not used for model selection.
    """
    model.eval(); logits_all=[]
    if not bank:
        return {"accuracy": float("nan")}
    client_ids = sorted(bank)
    with torch.no_grad():
        for start in range(0, len(y), 1024):
            xb = x[start:start+1024].to(device)
            yb = y[start:start+1024]
            replacement = torch.zeros((len(yb), model.slots), device=device)
            coordinate = torch.arange(model.slots, device=device)
            for row, label_tensor in enumerate(yb):
                label = int(label_tensor.item())
                valid = [cid for cid in client_ids if float(bank[cid][2][label]) > 0]
                cid = valid[(start + row) % len(valid)] if valid else client_ids[0]
                means, stds, _ = bank[cid]
                sign = torch.where((coordinate + start + row) % 2 == 0, 1.0, -1.0)
                replacement[row] = (means[label].to(device) +
                                    peer_std_scale * sign * stds[label].to(device))
            logits_all.append(model(xb, personalized=False, counterfactual=replacement,
                                    stencil_path=True)[0].cpu())
    return classification_metrics(torch.cat(logits_all), y)


def run_experiment(cfg: ExperimentConfig) -> Dict:
    if cfg.method not in METHODS: raise ValueError(cfg.method)
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fed = load_federated_data(Path(cfg.data_root), cfg.dataset, cfg.num_clients, cfg.alpha,
                              cfg.shift_strength, cfg.seed, cfg.target_domain)
    global_model = StencilAdapter(fed.input_dim, fed.num_classes, cfg.hidden, cfg.slots, cfg.rank).to(device)
    if cfg.method == "FedSTENCIL":
        global_model.factual_adapter_scale = cfg.factual_adapter_scale
        global_model.synthesis_weight = cfg.synthesis_weight
        global_model.stability_floor = cfg.stability_floor
        global_model.normalize_gate = cfg.variant not in {"raw_gate", "raw_gate_continuous"}
    client_private: Dict[int, Dict[str, torch.Tensor]] = {}
    previous_local: Dict[int, Dict[str, torch.Tensor]] = {-1: {n:p.detach().clone() for n,p in global_model.named_parameters()}}
    momentum = None
    nuisance_bank = None
    score_ema = None
    global_prototypes = None
    feature_bank = {cid: _feature_stats(data.train_x) for cid, data in fed.clients.items()} if cfg.method == "FedRDN" else None
    ga_weights = {cid: 1.0 / cfg.num_clients for cid in fed.clients}
    history=[]; bytes_up_model=0; bytes_up_stats=0; bytes_down=0; start_time=time.perf_counter()
    coordinate_audit = []
    peer_audit = {"samples": 0, "fallback_samples": 0}
    best_source_accuracy = -float("inf")
    best_round = 0
    best_state = _state(global_model)
    best_client_private = copy.deepcopy(client_private)
    for rnd in range(cfg.rounds):
        rng = np.random.RandomState(cfg.seed * 1009 + rnd)
        count=max(2, int(math.ceil(cfg.participation * cfg.num_clients)))
        selected=sorted(rng.choice(cfg.num_clients, count, replace=False).tolist())
        base_state=_state(global_model); local_states={}; weights={}; deltas=[]; slot_stats=[]; losses=[]
        ga_before={}
        common_stats = []
        for cid in selected:
            local=copy.deepcopy(global_model)
            if cid in client_private and cfg.method in PRIVATE_METHODS:
                state=local.state_dict()
                for key,value in client_private[cid].items(): state[key]=value.to(device)
                local.load_state_dict(state)
            losses.append(_train_client(local, global_model, fed.clients[cid], cfg, cid, rnd, device,
                                        nuisance_bank, global_prototypes, feature_bank, previous_local))
            local_states[cid]=_state(local); weights[cid]=len(fed.clients[cid].train_y)
            if cfg.method == "FedDG-GA":
                # Fixed, source-only validation slice; no unseen/stress sample
                # is used by Generalization Adjustment.
                val_x = fed.clients[cid].train_x[::5]
                val_y = fed.clients[cid].train_y[::5]
                ga_before[cid] = _evaluate(local, val_x, val_y, device)["accuracy"]
            deltas.append(_parameter_vector(local, {n:p.detach() for n,p in global_model.named_parameters()}))
            if cfg.method == "FedSTENCIL":
                client = fed.clients[cid]
                local_stats = _collect_slot_stats(local, client.train_x, client.train_y, fed.num_classes, device)
                if cfg.audit_coordinates or cfg.variant == "common_statistics":
                    shared_stats = _collect_slot_stats(global_model, client.train_x, client.train_y, fed.num_classes, device)
                    common_stats.append(shared_stats)
                slot_stats.append(shared_stats if cfg.variant == "common_statistics" else local_stats)
                if cfg.audit_coordinates:
                    with torch.no_grad():
                        probe = client.train_x[:min(512, len(client.train_y))].to(device)
                        c0 = global_model(probe, personalized=False)[1]["code"]
                        c1 = local(probe, personalized=False)[1]["code"]
                        coordinate_cos = F.cosine_similarity(c0.T, c1.T, dim=1)
                        x0 = c0-c0.mean(0); x1 = c1-c1.mean(0)
                        cka = ((x0.T@x1).pow(2).sum() /
                               ((x0.T@x0).norm()*(x1.T@x1).norm()).clamp_min(1e-12))
                        valid = local_stats[2] > 0
                        relative_moment = ((local_stats[0][valid]-shared_stats[0][valid]).norm() /
                                           shared_stats[0][valid].norm().clamp_min(1e-12))
                        coordinate_audit.append({"round":rnd+1,"client":cid,
                            "coordinate_cos_mean":float(coordinate_cos.mean()),
                            "coordinate_cos_p05":float(torch.quantile(coordinate_cos,.05)),
                            "linear_cka":float(cka),"moment_relative_l2":float(relative_moment)})
                    for key in peer_audit:
                        peer_audit[key] += local.peer_audit[key]
            if cfg.method in PRIVATE_METHODS:
                client_private[cid]={k:v.detach().cpu() for k,v in local_states[cid].items()
                                     if k.startswith(local.private_prefixes) or (cfg.method in {"gPerXAN","FedSTENCIL"} and "projector.1" in k)}
            previous_local[cid]={k:v.detach().cpu() for k,v in local_states[cid].items()}
            model_bytes = 4 * local.communication_parameters(cfg.method)
            bytes_up_model += model_bytes
            down_bytes = model_bytes
            if cfg.method == "FedSTENCIL":
                # Each selected client receives the soft stencil and the
                # previous round's peer bank in addition to shared parameters.
                bank_clients = len(nuisance_bank) if nuisance_bank is not None else 0
                down_bytes += 4 * cfg.slots
                down_bytes += 4 * bank_clients * (2 * fed.num_classes * cfg.slots + fed.num_classes)
            elif cfg.method in {"FedOTP", "GGEUR", "FedAlign"} and global_prototypes is not None:
                down_bytes += 4 * fed.num_classes * cfg.hidden
            elif cfg.method == "FedRDN":
                # The client receives the global feature mean and scale used
                # by distribution-statistics augmentation.
                down_bytes += 4 * (2 * fed.input_dim)
            bytes_down += down_bytes
            if cfg.method == "FedSTENCIL":
                bytes_up_stats += 4 * (2 * fed.num_classes * cfg.slots + fed.num_classes)
            elif cfg.method == "FedRDN":
                bytes_up_stats += 4 * (2 * fed.input_dim)
            elif cfg.method in {"FedOTP", "GGEUR", "FedAlign"}:
                bytes_up_stats += 4 * (fed.num_classes * cfg.hidden + fed.num_classes)
        aggregation_weights = weights
        if cfg.method == "FedSTENCIL" and slot_stats:
            if cfg.variant == "uniform_fedavg":
                aggregation_weights = {cid: 1.0 for cid in selected}
            elif cfg.variant == "sample_fedavg":
                aggregation_weights = {cid: float(weights[cid]) for cid in selected}
            elif cfg.variant in {"no_stencil", "no_aggregation", "random_fixed_stencil", "all_one_stencil"}:
                aggregation_weights = {
                    cid: float(weights[cid] ** cfg.aggregation_power) for cid in selected
                }
            else:
                aggregation_weights = _stencil_reliability_weights(
                    slot_stats, selected, global_model.stability, weights,
                    cfg.aggregation_power, cfg.reliability_aggregation_strength)
        elif cfg.method == "FedDG-GA":
            aggregation_weights = {cid: ga_weights[cid] for cid in selected}
        new_state=_average_states(local_states, aggregation_weights, base_state, cfg.method,
                                  global_model.private_prefixes, momentum)
        if cfg.method == "FedSCE" and len(deltas) > 1:
            matrix = torch.stack(deltas).to(device)
            _, _, vh = torch.linalg.svd(matrix, full_matrices=False)
            basis = vh[:min(4, len(vh))]
            flat_parts=[]; names=[]
            for n,p in global_model.named_parameters():
                if n.startswith(global_model.private_prefixes): continue
                d=(new_state[n]-base_state[n]).flatten(); flat_parts.append(d); names.append((n,new_state[n].shape,d.numel()))
            flat=torch.cat(flat_parts)
            projected=basis.T @ (basis @ flat)
            flat=.55*flat+.45*projected
            offset=0
            for n,shape,size in names: new_state[n]=base_state[n]+flat[offset:offset+size].view(shape); offset+=size
        if cfg.method == "FedMOP":
            delta_vec=[]; names=[]
            for n,p in global_model.named_parameters():
                if n.startswith(global_model.private_prefixes): continue
                d=(new_state[n]-base_state[n]).flatten(); delta_vec.append(d); names.append((n,new_state[n].shape,d.numel()))
            flat=torch.cat(delta_vec)
            if momentum is not None:
                proj=torch.dot(flat,momentum)/(momentum.pow(2).sum()+1e-12)
                # Project away only the component that conflicts with the
                # server momentum; removing an aligned component would erase
                # useful progress and is not a conflict-resolution step.
                if proj < 0:
                    flat=flat-float(proj)*momentum
                flat=flat+cfg.method_scale*0.10*momentum
            momentum=.85*(momentum if momentum is not None else torch.zeros_like(flat))+.15*flat.detach()
            offset=0
            for n,shape,size in names: new_state[n]=base_state[n]+flat[offset:offset+size].view(shape); offset+=size
        global_model.load_state_dict(new_state)
        if cfg.method == "FedSTENCIL":
            if cfg.variant == "row_norm":
                with torch.no_grad():
                    w = global_model.dictionary.weight.data
                    w.div_(w.norm(dim=1, keepdim=True).clamp_min(1e-8))
            elif cfg.variant != "no_stiefel":
                global_model.project_dictionary_stiefel()
        if cfg.method == "FedDG-GA":
            ga_after = {}
            for cid in selected:
                val_x = fed.clients[cid].train_x[::5]
                val_y = fed.clients[cid].train_y[::5]
                ga_after[cid] = _evaluate(global_model, val_x, val_y, device)["accuracy"]
            remaining = max(cfg.rounds - 1, 1)
            step_size = 0.20 * max(0.0, 1.0 - rnd / remaining)
            ga_weights = _refine_feddgga_weights(
                ga_weights, ga_before, ga_after, selected, step_size)
        if cfg.method == "FedSTENCIL" and slot_stats:
            warmup_rounds = cfg.rounds if cfg.variant in {"continuous_ema", "raw_gate_continuous"} else max(1, int(cfg.stencil_warmup_rounds))
            prev_mask = global_model.stability.detach().clone()
            if rnd < warmup_rounds:
                new_mask, score_ema = _update_stencil(slot_stats, global_model.stability, cfg, rnd=rnd, score_ema=score_ema)
            else:
                new_mask = prev_mask
            if cfg.audit_coordinates and common_stats:
                reference_mask, _ = _update_stencil(common_stats, global_model.stability, cfg, rnd=rnd, score_ema=score_ema)
                k = max(1, int(round(cfg.stable_capacity * len(new_mask))))
                a = set(torch.topk(new_mask,k).indices.tolist())
                b = set(torch.topk(reference_mask,k).indices.tolist())
                for row in coordinate_audit[-len(selected):]:
                    row["stencil_mae"] = float((new_mask-reference_mask).abs().mean())
                    row["support_iou"] = len(a&b)/len(a|b)
            if cfg.variant in {"no_stencil", "random_stencil"}:
                # Capacity-matched uninformative control: a per-round coordinate
                # permutation preserves the hard intervention budget without
                # using any client statistics.
                coordinate = torch.arange(len(new_mask), device=new_mask.device)
                fixed_order = (37 * coordinate + 17 * (rnd + 1)) % len(new_mask)
                new_mask = (fixed_order < int(round(cfg.stable_capacity * len(new_mask)))).float()
            elif cfg.variant == "random_fixed_stencil":
                # Fixed random capacity-matched stencil held constant across rounds.
                coordinate = torch.arange(len(new_mask), device=new_mask.device)
                fixed_order = (37 * coordinate + 17 * (cfg.seed + 1)) % len(new_mask)
                new_mask = (fixed_order < int(round(cfg.stable_capacity * len(new_mask)))).float()
            elif cfg.variant == "all_one_stencil":
                # No coordinate gating: all coordinates remain open (m_t = 1).
                new_mask = torch.ones_like(new_mask)
            global_model.set_stability(new_mask)
            nuisance_bank=_make_nuisance_bank(
                slot_stats, selected, new_mask.detach(), cfg.peer_bank_fraction)
        if cfg.method in {"FedOTP", "GGEUR", "FedAlign"}:
            proto_sum=torch.zeros(fed.num_classes,cfg.hidden,device=device); proto_count=torch.zeros(fed.num_classes,device=device)
            for cid in selected:
                s,c=_collect_hidden_stats(global_model,fed.clients[cid].train_x,fed.clients[cid].train_y,fed.num_classes,device)
                proto_sum += s*c[:,None]; proto_count += c
            global_prototypes=(proto_sum/proto_count[:,None].clamp_min(1)).detach()
        id_metrics=_evaluate(global_model,*fed.pooled_test,device,personalized=False,
                             stencil_path=cfg.method == "FedSTENCIL")
        stress_metrics=_evaluate(global_model,*fed.pooled_stress,device,personalized=False,
                                 stencil_path=cfg.method == "FedSTENCIL")
        history.append({"round":rnd+1,"loss":float(np.mean(losses)),"accuracy":id_metrics["accuracy"],
                        "stress_accuracy":stress_metrics["accuracy"],"conflict_rate":conflict_rate(deltas),
                        "stable_fraction":float(global_model.stability.mean().item()),
                        "mask_drift":float((global_model.stability - prev_mask).norm().item()) if cfg.method == "FedSTENCIL" and slot_stats else 0.0})
        # Select a communication checkpoint using source-domain validation
        # only.  The unseen/stress evaluation is never consulted.
        if id_metrics["accuracy"] > best_source_accuracy:
            best_source_accuracy = float(id_metrics["accuracy"])
            best_round = rnd + 1
            best_state = _state(global_model)
            best_client_private = copy.deepcopy(client_private)
        previous_local[-1]={n:p.detach().clone() for n,p in global_model.named_parameters()}
    if cfg.select_checkpoint:
        global_model.load_state_dict(best_state)
        client_private = best_client_private
    else:
        # Cross-method comparisons use the same fixed communication budget.
        # Source-only checkpoint selection is reserved for the paired
        # component study, where it is applied identically to every variant.
        best_round = cfg.rounds
        best_source_accuracy = float(history[-1]["accuracy"])
    id_metrics=_evaluate(global_model,*fed.pooled_test,device,personalized=False,
                         stencil_path=cfg.method == "FedSTENCIL")
    stress_metrics=_evaluate(global_model,*fed.pooled_stress,device,personalized=False,
                             stencil_path=cfg.method == "FedSTENCIL")
    counterfactual_metrics = ({"accuracy": float("nan")} if cfg.method != "FedSTENCIL" else
                              _evaluate_counterfactual(global_model,*fed.pooled_stress,
                                                       nuisance_bank,device,cfg.peer_std_scale))
    client_acc=[]; source_client_acc=[]; personal_acc=[]
    for cid,data in fed.clients.items():
        client_acc.append(_evaluate(global_model,data.stress_x,data.stress_y,device,False,
                                    cfg.method == "FedSTENCIL")["accuracy"])
        source_client_acc.append(_evaluate(global_model,data.test_x,data.test_y,device,False,
                                           cfg.method == "FedSTENCIL")["accuracy"])
        if cid in client_private:
            local=copy.deepcopy(global_model); state=local.state_dict()
            for k,v in client_private[cid].items(): state[k]=v.to(device)
            local.load_state_dict(state)
            personal_acc.append(_evaluate(local,data.test_x,data.test_y,device,True,
                                          cfg.method == "FedSTENCIL")["accuracy"])
        else: personal_acc.append(_evaluate(global_model,data.test_x,data.test_y,device,False,
                                            cfg.method == "FedSTENCIL")["accuracy"])
    summary=client_summary(client_acc)
    elapsed=time.perf_counter()-start_time
    result={"config":asdict(cfg),"device":str(device),"gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "history":history,"final":{**{f"id_{k}":v for k,v in id_metrics.items()},
            **{f"stress_{k}":v for k,v in stress_metrics.items()},**summary,
             "personalized_accuracy":float(np.mean(personal_acc)),
             "counterfactual_stress_accuracy":counterfactual_metrics["accuracy"],
            "communication_model_mb":bytes_up_model/2**20,
            "communication_statistics_mb":bytes_up_stats/2**20,
            "communication_total_mb":(bytes_up_model+bytes_up_stats)/2**20,
            "communication_downlink_mb":bytes_down/2**20,
            "communication_mb":(bytes_up_model+bytes_up_stats)/2**20,
            "runtime_seconds":elapsed,"stability":global_model.stability.detach().cpu().tolist(),
            "client_accuracy":client_acc,"source_client_accuracy":source_client_acc,
            "source_worst_client":float(np.min(source_client_acc)),
            "source_client_mean":float(np.mean(source_client_acc)),
            "personalized_client_accuracy":personal_acc,
            "target_domain":fed.target_domain,"selected_round":best_round,
            "source_validation_accuracy":best_source_accuracy}}
    if cfg.audit_coordinates:
        result["coordinate_audit"] = coordinate_audit
        result["peer_audit"] = peer_audit
    out=Path(cfg.output_dir)/"models"; out.mkdir(parents=True,exist_ok=True)
    stem=f"{cfg.tag}_{cfg.dataset}_{cfg.method}_s{cfg.seed}_a{cfg.alpha:g}_q{cfg.shift_strength:g}_p{cfg.participation:g}"
    if cfg.target_domain >= 0: stem += f"_d{cfg.target_domain}"
    if cfg.variant != "full": stem += f"_v{cfg.variant}"
    checkpoint = out / f"{stem}.pt"
    checkpoint_tmp = checkpoint.with_suffix(".pt.tmp")
    torch.save({"model": global_model.state_dict(), "client_private": client_private,
                "config": asdict(cfg)}, checkpoint_tmp)
    checkpoint_tmp.replace(checkpoint)
    record = out / f"{stem}.json"
    record_tmp = record.with_suffix(".json.tmp")
    record_tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
    record_tmp.replace(record)
    return result
