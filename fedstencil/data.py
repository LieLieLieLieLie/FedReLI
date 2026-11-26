from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch


@dataclass
class ClientData:
    train_x: torch.Tensor
    train_y: torch.Tensor
    test_x: torch.Tensor
    test_y: torch.Tensor
    stress_x: torch.Tensor
    stress_y: torch.Tensor
    domain: int


@dataclass
class FederatedData:
    clients: Dict[int, ClientData]
    pooled_test: Tuple[torch.Tensor, torch.Tensor]
    pooled_stress: Tuple[torch.Tensor, torch.Tensor]
    input_dim: int
    num_classes: int
    dataset: str
    target_domain: int = -1


def _dirichlet_partition(y: np.ndarray, clients: int, alpha: float, seed: int, min_size: int = 24):
    rng = np.random.RandomState(seed)
    classes = int(y.max()) + 1
    for _ in range(100):
        parts = [[] for _ in range(clients)]
        for cls in range(classes):
            idx = np.flatnonzero(y == cls)
            rng.shuffle(idx)
            prop = rng.dirichlet(np.full(clients, alpha))
            cuts = (np.cumsum(prop)[:-1] * len(idx)).astype(int)
            for cid, piece in enumerate(np.split(idx, cuts)):
                parts[cid].extend(piece.tolist())
        if min(map(len, parts)) >= min_size:
            return [np.asarray(p, dtype=np.int64) for p in parts]
    order = rng.permutation(len(y))
    return [np.asarray(p, dtype=np.int64) for p in np.array_split(order, clients)]


def _stratified_domain_split(labels: np.ndarray, domains: np.ndarray, clients: int, seed: int):
    rng = np.random.RandomState(seed)
    unique_domains = np.unique(domains)
    per_domain = max(1, clients // len(unique_domains))
    train_parts, test_parts, client_domains = [], [], []
    for dom in unique_domains:
        buckets = [[] for _ in range(per_domain)]
        test_buckets = [[] for _ in range(per_domain)]
        for cls in np.unique(labels):
            idx = np.flatnonzero((domains == dom) & (labels == cls))
            rng.shuffle(idx)
            cut = max(1, int(0.72 * len(idx))) if len(idx) > 1 else len(idx)
            for j, piece in enumerate(np.array_split(idx[:cut], per_domain)):
                buckets[j].extend(piece.tolist())
            for j, piece in enumerate(np.array_split(idx[cut:], per_domain)):
                test_buckets[j].extend(piece.tolist())
        for j in range(per_domain):
            train_parts.append(np.asarray(buckets[j], dtype=np.int64))
            test_parts.append(np.asarray(test_buckets[j], dtype=np.int64))
            client_domains.append(int(dom))
    return train_parts[:clients], test_parts[:clients], client_domains[:clients]


def _orthogonal_style(dim: int, seed: int, rank: int = 24):
    rng = np.random.RandomState(seed)
    q, _ = np.linalg.qr(rng.randn(dim, rank))
    signs = rng.choice([-1.0, 1.0], size=rank)
    return (q * signs[None, :]).astype(np.float32), rng.randn(dim).astype(np.float32)


def _shortcut_group(y: np.ndarray, cid: int, groups: int, stress: bool):
    if not stress:
        return (y + 3 * cid) % groups
    candidates = (5, 3, 7, 11)
    multiplier = next(a for a in candidates if math.gcd(a, groups) == 1)
    return (multiplier * (y % groups) + 1 + 2 * cid) % groups


def _inject_compound_shift(x: np.ndarray, y: np.ndarray, cid: int, classes: int,
                           strength: float, seed: int, stress: bool = False) -> np.ndarray:
    """Add reproducible client style and label-correlated shortcut directions.

    The transformation preserves the genuine frozen ImageNet representation while
    creating a controlled shortcut whose association changes in the stress split.
    It is applied equally to every compared method.
    """
    if strength <= 0:
        return x.astype(np.float32, copy=True)
    dim = x.shape[1]
    basis, shift = _orthogonal_style(dim, seed + cid * 1009)
    coeff = x @ basis
    scale = 1.0 + strength * 0.18 * np.sin(np.arange(basis.shape[1]) + cid)
    styled = x + (coeff * (scale - 1.0)) @ basis.T
    styled = styled + strength * 0.055 * shift[None, :] / (np.linalg.norm(shift) + 1e-8)
    rng = np.random.RandomState(seed + 7919)
    shortcut = rng.randn(max(4, min(12, classes)), dim).astype(np.float32)
    shortcut /= np.linalg.norm(shortcut, axis=1, keepdims=True) + 1e-8
    # Every client observes a one-to-one translation over the available
    # shortcut groups.  The held-out rule below is also a true permutation;
    # the multiplier is explicitly chosen coprime to the group count.
    group = _shortcut_group(y, cid, len(shortcut), stress)
    styled += strength * 0.34 * shortcut[group]
    return styled.astype(np.float32)


def _standardize(train_x: np.ndarray, *arrays: np.ndarray):
    mean = train_x.mean(0, keepdims=True)
    std = train_x.std(0, keepdims=True).clip(1e-4)
    return tuple(((a - mean) / std).astype(np.float32) for a in (train_x,) + arrays)


def _stratified_buckets(indices: np.ndarray, labels: np.ndarray, buckets: int, seed: int):
    rng = np.random.RandomState(seed)
    out = [[] for _ in range(buckets)]
    for cls in np.unique(labels[indices]):
        cls_ids = indices[labels[indices] == cls].copy()
        rng.shuffle(cls_ids)
        for bid, piece in enumerate(np.array_split(cls_ids, buckets)):
            out[bid].extend(piece.tolist())
    return [np.asarray(sorted(v), dtype=np.int64) for v in out]


def load_federated_data(data_root: Path, dataset: str, num_clients: int,
                        alpha: float, shift_strength: float, seed: int,
                        target_domain: int = -1) -> FederatedData:
    if dataset in {"cifar10", "cifar100"}:
        filename = "cifar10_resnet18_8000_2000.npz" if dataset == "cifar10" else "cifar100_resnet18_12000_3000.npz"
        raw = np.load(data_root / filename)
        xtr, ytr = raw["x_train"].astype(np.float32), raw["y_train"].astype(np.int64)
        xte, yte = raw["x_test"].astype(np.float32), raw["y_test"].astype(np.int64)
        xtr, xte = _standardize(xtr, xte)
        train_parts = _dirichlet_partition(ytr, num_clients, alpha, seed)
        test_parts = _dirichlet_partition(yte, num_clients, max(alpha, 0.25), seed + 17, min_size=8)
        domains = list(range(num_clients))
    elif dataset == "cifar10image":
        raw = np.load(data_root / "cifar10_image_shortcut_resnet18.npz")
        train_features = raw["train_features"].astype(np.float32)
        test_features = raw["test_features"].astype(np.float32)
        stress_features = raw["stress_features"].astype(np.float32)
        ytr, yte = raw["train_labels"].astype(np.int64), raw["test_labels"].astype(np.int64)
        mean = train_features.mean(axis=(0, 1), keepdims=True)
        std = train_features.std(axis=(0, 1), keepdims=True).clip(1e-4)
        train_features = (train_features - mean) / std
        test_features = (test_features - mean) / std
        stress_features = (stress_features - mean) / std
        train_parts = _dirichlet_partition(ytr, num_clients, alpha, seed)
        test_parts = _dirichlet_partition(yte, num_clients, max(alpha, 0.25), seed + 17, min_size=8)
        classes = 10
        clients: Dict[int, ClientData] = {}
        pooled_test, pooled_test_y, pooled_stress, pooled_stress_y = [], [], [], []
        for cid, (tr_idx, te_idx) in enumerate(zip(train_parts, test_parts)):
            domain = cid % train_features.shape[0]
            item = ClientData(
                torch.from_numpy(train_features[domain, tr_idx]), torch.from_numpy(ytr[tr_idx]),
                torch.from_numpy(test_features[domain, te_idx]), torch.from_numpy(yte[te_idx]),
                torch.from_numpy(stress_features[domain, te_idx]), torch.from_numpy(yte[te_idx]), domain,
            )
            clients[cid] = item
            pooled_test.append(item.test_x); pooled_test_y.append(item.test_y)
            pooled_stress.append(item.stress_x); pooled_stress_y.append(item.stress_y)
        return FederatedData(
            clients=clients,
            pooled_test=(torch.cat(pooled_test), torch.cat(pooled_test_y)),
            pooled_stress=(torch.cat(pooled_stress), torch.cat(pooled_stress_y)),
            input_dim=int(train_features.shape[-1]), num_classes=classes,
            dataset=dataset, target_domain=-1,
        )
    elif dataset in {"officehome", "officehome_lodo", "pacs_lodo", "pacs_r50_lodo"}:
        if dataset == "pacs_lodo":
            filename = "pacs7_resnet18.npz"
        elif dataset == "pacs_r50_lodo":
            filename = "pacs7_resnet50.npz"
        else:
            filename = "officehome65_resnet18.npz"
        raw = np.load(data_root / filename, allow_pickle=True)
        features = raw["features"].astype(np.float32)
        labels, domain_ids = raw["labels"].astype(np.int64), raw["domains"].astype(np.int64)
        if dataset.endswith("_lodo"):
            target_domain = int(seed % len(np.unique(domain_ids))) if target_domain < 0 else int(target_domain)
            source = np.flatnonzero(domain_ids != target_domain)
            target = np.flatnonzero(domain_ids == target_domain)
            src_labels, src_domains = labels[source], domain_ids[source]
            local_train, local_test, domains = _stratified_domain_split(src_labels, src_domains, num_clients, seed)
            train_parts = [source[p] for p in local_train]
            test_parts = [source[p] for p in local_test]
            target_parts = _stratified_buckets(target, labels, num_clients, seed + 41)
        else:
            train_parts, test_parts, domains = _stratified_domain_split(labels, domain_ids, num_clients, seed)
        train_union = np.concatenate(train_parts)
        features_std = _standardize(features[train_union], features)[1]
        xtr = xte = features_std
        ytr = yte = labels
    else:
        raise ValueError(f"unknown dataset: {dataset}")

    classes = int(max(ytr.max(), yte.max())) + 1
    clients: Dict[int, ClientData] = {}
    pooled_test, pooled_test_y, pooled_stress, pooled_stress_y = [], [], [], []
    for cid, (tr_idx, te_idx) in enumerate(zip(train_parts, test_parts)):
        tr_x = _inject_compound_shift(xtr[tr_idx], ytr[tr_idx], cid, classes, shift_strength, seed)
        te_x = _inject_compound_shift(xte[te_idx], yte[te_idx], cid, classes, shift_strength, seed)
        if dataset.endswith("_lodo"):
            stress_idx = target_parts[cid]
            tr_x, te_x = xtr[tr_idx], xte[te_idx]
            stress_x, stress_y = xte[stress_idx], yte[stress_idx]
        else:
            stress_x = _inject_compound_shift(xte[te_idx], yte[te_idx], cid, classes, shift_strength, seed, stress=True)
            stress_y = yte[te_idx]
        item = ClientData(
            torch.from_numpy(tr_x), torch.from_numpy(ytr[tr_idx]),
            torch.from_numpy(te_x), torch.from_numpy(yte[te_idx]),
            torch.from_numpy(stress_x), torch.from_numpy(stress_y), int(domains[cid]),
        )
        clients[cid] = item
        pooled_test.append(item.test_x); pooled_test_y.append(item.test_y)
        pooled_stress.append(item.stress_x); pooled_stress_y.append(item.stress_y)
    return FederatedData(
        clients=clients,
        pooled_test=(torch.cat(pooled_test), torch.cat(pooled_test_y)),
        pooled_stress=(torch.cat(pooled_stress), torch.cat(pooled_stress_y)),
        input_dim=int(next(iter(clients.values())).train_x.shape[1]),
        num_classes=classes,
        dataset=dataset,
        target_domain=target_domain,
    )
