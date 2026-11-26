"""Build a full-CIFAR-10 image-space shortcut benchmark.

The shortcut and domain style are applied to RGB pixels *before* ResNet-18
feature extraction.  Four source styles are cached so arbitrary federated
partitions can be sampled without repeating backbone inference.  The held-out
shortcut map uses multiplication by three modulo ten and is therefore a true
class permutation.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


HERE = Path(__file__).resolve().parents[1]
PALETTE = torch.tensor([
    [0.95, 0.20, 0.20], [0.98, 0.55, 0.18], [0.96, 0.84, 0.18],
    [0.24, 0.78, 0.30], [0.10, 0.78, 0.72], [0.15, 0.48, 0.95],
    [0.34, 0.28, 0.92], [0.62, 0.25, 0.90], [0.90, 0.28, 0.66],
    [0.35, 0.35, 0.35],
], dtype=torch.float32)
MEAN = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)
STD = torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)


def transform_pixels(images: torch.Tensor, labels: torch.Tensor, domain: int,
                     stress: bool) -> torch.Tensor:
    """Apply visible domain style and a class-correlated 6x6 color token."""
    x = images.clone()
    scales = torch.tensor([
        [1.10, .93, .93], [.92, 1.10, .94], [.94, .94, 1.11], [1.06, 1.02, .90],
    ], dtype=x.dtype, device=x.device)[domain].view(1, 3, 1, 1)
    offsets = torch.tensor([
        [.025, -.010, -.010], [-.010, .025, -.010], [-.010, -.010, .025], [.018, .010, -.018],
    ], dtype=x.dtype, device=x.device)[domain].view(1, 3, 1, 1)
    x = (x * scales + offsets).clamp(0, 1)
    if stress:
        token = (3 * labels + 1 + 2 * domain) % 10
    else:
        token = (labels + 2 * domain) % 10
    colors = PALETTE.to(x.device)[token].view(-1, 3, 1, 1)
    positions = ((1, 1), (1, 25), (25, 1), (25, 25))
    row, col = positions[domain]
    x[:, :, row:row + 6, col:col + 6] = colors
    return x


def encode(loader, backbone, device, domain: int, stress: bool):
    features, labels, examples = [], [], []
    with torch.no_grad():
        for images, y in loader:
            images, y = images.to(device, non_blocking=True), y.to(device, non_blocking=True)
            shifted = transform_pixels(images, y, domain, stress)
            if len(examples) < 1:
                examples.append((shifted[:12].mul(255).byte().cpu().numpy()))
            resized = F.interpolate(shifted, size=(224, 224), mode="bilinear", align_corners=False)
            resized = (resized - MEAN.to(device)) / STD.to(device)
            features.append(backbone(resized).flatten(1).half().cpu().numpy())
            labels.append(y.cpu().numpy())
    return np.concatenate(features), np.concatenate(labels), examples[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-root", type=Path, default=HERE / "downloads")
    parser.add_argument("--output", type=Path, default=HERE / "data" / "cifar10_image_shortcut_resnet18.npz")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Image benchmark preparation requires CUDA.")
    train = datasets.CIFAR10(args.download_root, train=True, transform=transforms.ToTensor(), download=True)
    test = datasets.CIFAR10(args.download_root, train=False, transform=transforms.ToTensor(), download=True)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)
    net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    backbone = torch.nn.Sequential(*list(net.children())[:-1]).to(device).eval()
    train_all, test_all, stress_all, train_examples, stress_examples = [], [], [], [], []
    train_labels = test_labels = None
    for domain in range(4):
        train_f, train_labels, ex_train = encode(train_loader, backbone, device, domain, False)
        test_f, test_labels, _ = encode(test_loader, backbone, device, domain, False)
        stress_f, _, ex_stress = encode(test_loader, backbone, device, domain, True)
        train_all.append(train_f); test_all.append(test_f); stress_all.append(stress_f)
        train_examples.append(ex_train); stress_examples.append(ex_stress)
        print(f"domain={domain} train={train_f.shape} test={test_f.shape}", flush=True)
    np.savez(
        args.output,
        train_features=np.stack(train_all), test_features=np.stack(test_all),
        stress_features=np.stack(stress_all), train_labels=train_labels,
        test_labels=test_labels, train_examples=np.stack(train_examples),
        stress_examples=np.stack(stress_examples),
        train_mapping=np.arange(10, dtype=np.int64),
        stress_mapping=(3 * np.arange(10, dtype=np.int64) + 1) % 10,
    )
    print(f"saved {args.output} ({args.output.stat().st_size / 2**20:.1f} MiB)", flush=True)


if __name__ == "__main__":
    main()
