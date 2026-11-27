"""Create frozen visual feature caches used by FedSTENCIL.

Supported datasets:
  - cifar10 / cifar100: downloaded via torchvision, extracted with ResNet-18 (IMAGENET1K_V1).
  - officehome: extracted from local ``root/domain/class/image`` with ResNet-18 (IMAGENET1K_V1).
  - pacs: downloaded from the verified Flower Labs PACS parquet mirror and extracted with
    ResNet-18 (IMAGENET1K_V1) or ResNet-50 (IMAGENET1K_V2).
"""
from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, models, transforms


HERE = Path(__file__).resolve().parent
TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

PACS_DOMAINS = ["art_painting", "cartoon", "photo", "sketch"]
PACS_DOMAIN_NAMES = ["Art Painting", "Cartoon", "Photo", "Sketch"]
PACS_SOURCE = (
    "https://huggingface.co/datasets/flwrlabs/pacs/resolve/main/"
    "data/train-00000-of-00001.parquet?download=true"
)
PACS_EXPECTED_SHA256 = "4fc041ee92eec6043fe6e2859e8bdd138e5f958bc621afd153879812cbe65ff5"


class OfficeHome(Dataset):
    def __init__(self, root: Path):
        domains = sorted(p for p in root.iterdir() if p.is_dir())
        classes = sorted({p.name for d in domains for p in d.iterdir() if p.is_dir()})
        class_id = {name: i for i, name in enumerate(classes)}
        self.items = []
        for did, domain in enumerate(domains):
            for cls in sorted(p for p in domain.iterdir() if p.is_dir()):
                for image in sorted(cls.rglob("*")):
                    if image.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                        self.items.append((image, class_id[cls.name], did))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, label, domain = self.items[index]
        return TRANSFORM(Image.open(path).convert("RGB")), label, domain


class PACSImages(Dataset):
    def __init__(self, rows: dict):
        self.rows = rows

    def __len__(self):
        return len(self.rows["label"])

    def __getitem__(self, index):
        image = Image.open(io.BytesIO(self.rows["image"][index]["bytes"])).convert("RGB")
        return TRANSFORM(image), self.rows["label"][index], PACS_DOMAINS.index(self.rows["domain"][index])


def encoder(device: torch.device, backbone: str = "resnet18") -> torch.nn.Module:
    if backbone == "resnet18":
        net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    elif backbone == "resnet50":
        net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")
    return torch.nn.Sequential(*list(net.children())[:-1]).to(device).eval()


def extract(dataset: Dataset, net: torch.nn.Module, device: torch.device, batch: int = 256):
    loader = DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=0, pin_memory=True)
    xs, ys, ds = [], [], []
    with torch.no_grad():
        for item in loader:
            image, label = item[:2]
            xs.append(net(image.to(device, non_blocking=True)).flatten(1).cpu().numpy())
            ys.append(np.asarray(label))
            if len(item) == 3:
                ds.append(np.asarray(item[2]))
    return np.concatenate(xs), np.concatenate(ys), (np.concatenate(ds) if ds else None)


def stratified_subset(labels: np.ndarray, count: int, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    picked = []
    per_class = count // len(np.unique(labels))
    for cls in np.unique(labels):
        ids = np.flatnonzero(labels == cls)
        rng.shuffle(ids)
        picked.extend(ids[:per_class])
    return np.asarray(picked[:count], dtype=np.int64)


def make_cifar(name: str, train_count: int, test_count: int, net: torch.nn.Module,
               device: torch.device, download_root: Path, output: Path):
    cls = datasets.CIFAR10 if name == "cifar10" else datasets.CIFAR100
    train = cls(download_root, train=True, transform=TRANSFORM, download=True)
    test = cls(download_root, train=False, transform=TRANSFORM, download=True)
    train_ids = stratified_subset(np.asarray(train.targets), train_count, 11)
    test_ids = stratified_subset(np.asarray(test.targets), test_count, 29)
    xtr, ytr, _ = extract(Subset(train, train_ids), net, device)
    xte, yte, _ = extract(Subset(test, test_ids), net, device)
    np.savez_compressed(output, x_train=xtr, y_train=ytr, x_test=xte, y_test=yte)


def make_pacs(backbone: str, device: torch.device, download_root: Path, output: Path, batch: int = 128):
    import pyarrow.parquet as pq
    import requests

    pacs_dir = download_root / "PACS"
    pacs_dir.mkdir(parents=True, exist_ok=True)
    parquet = pacs_dir / "train-00000-of-00001.parquet"
    if not parquet.exists():
        tmp = parquet.with_suffix(".download")
        with requests.get(PACS_SOURCE, stream=True, timeout=(20, 45)) as response:
            response.raise_for_status()
            with tmp.open("wb") as handle:
                for chunk in response.iter_content(65536):
                    handle.write(chunk)
        tmp.replace(parquet)
    digest = hashlib.sha256(parquet.read_bytes()).hexdigest()
    if digest != PACS_EXPECTED_SHA256:
        raise RuntimeError(f"PACS archive checksum mismatch: {digest}")
    rows = pq.read_table(parquet).to_pydict()
    dataset = PACSImages(rows)
    assert len(dataset) == 9991
    net = encoder(device, backbone=backbone)
    x, y, d = extract(dataset, net, device, batch=batch)
    np.savez_compressed(
        output,
        features=x,
        labels=y,
        domains=d,
        domain_names=np.asarray(PACS_DOMAIN_NAMES),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["cifar10", "cifar100", "officehome", "pacs", "all"], default="all")
    p.add_argument("--backbone", choices=["resnet18", "resnet50"], default="resnet18",
                   help="Backbone for PACS extraction (ResNet-18 uses IMAGENET1K_V1; ResNet-50 uses IMAGENET1K_V2).")
    p.add_argument("--officehome-root", type=Path)
    p.add_argument("--download-root", type=Path, default=HERE / "downloads")
    p.add_argument("--output", type=Path, default=HERE / "data")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.dataset in {"cifar10", "cifar100", "officehome", "all"}:
        net18 = encoder(device, backbone="resnet18")
        if args.dataset in {"cifar10", "all"}:
            make_cifar("cifar10", 8000, 2000, net18, device, args.download_root,
                       args.output / "cifar10_resnet18_8000_2000.npz")
        if args.dataset in {"cifar100", "all"}:
            make_cifar("cifar100", 12000, 3000, net18, device, args.download_root,
                       args.output / "cifar100_resnet18_12000_3000.npz")
        if args.dataset in {"officehome", "all"}:
            if args.officehome_root is None:
                if args.dataset == "officehome":
                    raise ValueError("--officehome-root is required")
            else:
                x, y, d = extract(OfficeHome(args.officehome_root), net18, device)
                np.savez_compressed(args.output / "officehome65_resnet18.npz", features=x, labels=y, domains=d)

    if args.dataset == "pacs":
        make_pacs(args.backbone, device, args.download_root, args.output / f"pacs7_{args.backbone}.npz")
    elif args.dataset == "all":
        for bb in ("resnet18", "resnet50"):
            make_pacs(bb, device, args.download_root, args.output / f"pacs7_{bb}.npz")


if __name__ == "__main__":
    main()
