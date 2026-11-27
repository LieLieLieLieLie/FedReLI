from __future__ import annotations

from typing import Dict, Iterable, List

import numpy as np
import torch
import torch.nn.functional as F


def classification_metrics(logits: torch.Tensor, y: torch.Tensor) -> Dict[str, float]:
    probs = F.softmax(logits, dim=1)
    pred = probs.argmax(1)
    acc = (pred == y).float().mean().item()
    classes = int(logits.shape[1])
    f1s = []
    for cls in range(classes):
        tp = ((pred == cls) & (y == cls)).sum().item()
        fp = ((pred == cls) & (y != cls)).sum().item()
        fn = ((pred != cls) & (y == cls)).sum().item()
        if tp + fp + fn:
            f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    confidence, correctness = probs.max(1).values, (pred == y).float()
    ece = torch.zeros((), device=logits.device)
    for lo in torch.linspace(0, .9, 10, device=logits.device):
        mask = (confidence >= lo) & (confidence < lo + .1)
        if mask.any():
            ece += mask.float().mean() * (confidence[mask].mean() - correctness[mask].mean()).abs()
    nll = F.cross_entropy(logits, y).item()
    brier = ((probs - F.one_hot(y, classes).float()) ** 2).sum(1).mean().item()
    return {"accuracy": acc, "macro_f1": float(np.mean(f1s)), "ece": ece.item(), "nll": nll, "brier": brier}


def client_summary(client_values: Iterable[float]) -> Dict[str, float]:
    values = np.asarray(list(client_values), dtype=np.float64)
    return {
        "worst_client": float(values.min()),
        "worst20": float(np.mean(np.sort(values)[:max(1, int(np.ceil(.2 * len(values))))])),
        "client_std": float(values.std()),
        "client_mean": float(values.mean()),
    }


def conflict_rate(deltas: List[torch.Tensor]) -> float:
    if len(deltas) < 2:
        return 0.0
    normalized = [d / (d.norm() + 1e-12) for d in deltas]
    vals = [float(torch.dot(normalized[i], normalized[j]) < 0)
            for i in range(len(deltas)) for j in range(i + 1, len(deltas))]
    return float(np.mean(vals))
