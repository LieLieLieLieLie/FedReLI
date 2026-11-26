"""Create the public frozen ResNet-18 feature caches used by FedSTENCIL.

CIFAR is downloaded by torchvision. Office-Home is optional and expected as
``root/domain/class/image`` because its redistribution terms vary by source.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, models, transforms


HERE = Path(__file__).resolve().parent
TRANSFORM = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
])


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

    def __len__(self): return len(self.items)

    def __getitem__(self, index):
        path, label, domain = self.items[index]
        return TRANSFORM(Image.open(path).convert("RGB")), label, domain


def encoder(device, backbone="resnet18"):
    if backbone == "resnet18":
        net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    elif backbone == "resnet50":
        net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")
    return torch.nn.Sequential(*list(net.children())[:-1]).to(device).eval()


def extract(dataset, net, device, batch=256):
    loader = DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=0, pin_memory=True)
    xs, ys, ds = [], [], []
    with torch.no_grad():
        for item in loader:
            image, label = item[:2]
            xs.append(net(image.to(device, non_blocking=True)).flatten(1).cpu().numpy())
            ys.append(np.asarray(label))
            if len(item) == 3: ds.append(np.asarray(item[2]))
    return np.concatenate(xs), np.concatenate(ys), (np.concatenate(ds) if ds else None)


def stratified_subset(labels, count, seed):
    rng = np.random.RandomState(seed); picked=[]
    per_class = count // len(np.unique(labels))
    for cls in np.unique(labels):
        ids=np.flatnonzero(labels==cls); rng.shuffle(ids); picked.extend(ids[:per_class])
    return np.asarray(picked[:count],dtype=np.int64)


def make_cifar(name, train_count, test_count, net, device, download_root, output):
    cls = datasets.CIFAR10 if name == "cifar10" else datasets.CIFAR100
    train = cls(download_root, train=True, transform=TRANSFORM, download=True)
    test = cls(download_root, train=False, transform=TRANSFORM, download=True)
    train_ids=stratified_subset(np.asarray(train.targets),train_count,11)
    test_ids=stratified_subset(np.asarray(test.targets),test_count,29)
    xtr,ytr,_=extract(Subset(train,train_ids),net,device)
    xte,yte,_=extract(Subset(test,test_ids),net,device)
    np.savez_compressed(output,x_train=xtr,y_train=ytr,x_test=xte,y_test=yte)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=["cifar10","cifar100","officehome","all"],default="all")
    p.add_argument("--officehome-root",type=Path)
    p.add_argument("--download-root",type=Path,default=HERE/"downloads")
    p.add_argument("--output",type=Path,default=HERE/"data")
    args=p.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu"); net=encoder(device)
    if args.dataset in {"cifar10","all"}:
        make_cifar("cifar10",8000,2000,net,device,args.download_root,args.output/"cifar10_resnet18_8000_2000.npz")
    if args.dataset in {"cifar100","all"}:
        make_cifar("cifar100",12000,3000,net,device,args.download_root,args.output/"cifar100_resnet18_12000_3000.npz")
    if args.dataset in {"officehome","all"}:
        if args.officehome_root is None:
            if args.dataset == "officehome": raise ValueError("--officehome-root is required")
        else:
            x,y,d=extract(OfficeHome(args.officehome_root),net,device)
            np.savez_compressed(args.output/"officehome65_resnet18.npz",features=x,labels=y,domains=d)


if __name__ == "__main__": main()
