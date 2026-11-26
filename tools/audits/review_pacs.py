"""PACS natural-domain evaluation with an equal source-only search budget."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from PIL import Image
import pyarrow.parquet as pq
import requests
from torch.utils.data import DataLoader, Dataset

from prepare_features import TRANSFORM, encoder
from fedstencil.trainer import ExperimentConfig, METHODS, run_experiment

DOMAINS = ["art_painting", "cartoon", "photo", "sketch"]
LABELS = ["Art", "Cartoon", "Photo", "Sketch"]
SOURCE = "https://huggingface.co/datasets/flwrlabs/pacs/resolve/main/data/train-00000-of-00001.parquet?download=true"
EXPECTED_SHA256 = "4fc041ee92eec6043fe6e2859e8bdd138e5f958bc621afd153879812cbe65ff5"
MODELS = ROOT / "results/models"


class PACSImages(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows["label"])

    def __getitem__(self, index):
        image = Image.open(io.BytesIO(self.rows["image"][index]["bytes"])).convert("RGB")
        return TRANSFORM(image), self.rows["label"][index], DOMAINS.index(self.rows["domain"][index])


def prepare(backbone="resnet18"):
    destination = ROOT / f"data/pacs7_{backbone}.npz"
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    downloads = ROOT / "downloads/PACS"
    downloads.mkdir(parents=True, exist_ok=True)
    parquet = downloads / "train-00000-of-00001.parquet"
    if not parquet.exists():
        temporary = parquet.with_suffix(".download")
        print("Downloading verified PACS archive", flush=True)
        with requests.get(SOURCE, stream=True, timeout=(20, 45)) as response:
            response.raise_for_status()
            print(f"Download response {response.status_code}", flush=True)
            with temporary.open("wb") as handle:
                received = 0
                for chunk in response.iter_content(65536):
                    handle.write(chunk)
                    received += len(chunk)
                    if received % (8 * 2**20) == 0:
                        print(f"Downloaded {received/2**20:.0f} MiB", flush=True)
        temporary.replace(parquet)
    digest = hashlib.sha256(parquet.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise RuntimeError(f"PACS archive checksum mismatch: {digest}")
    rows = pq.read_table(parquet).to_pydict()
    dataset = PACSImages(rows)
    assert len(dataset) == 9991
    assert sorted(set(rows["domain"])) == DOMAINS
    assert sorted(set(rows["label"])) == list(range(7))
    net = encoder(torch.device("cuda"), backbone=backbone)
    features, labels, domains = [], [], []
    loader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=0, pin_memory=True)
    with torch.inference_mode():
        for images, y, d in loader:
            features.append(net(images.cuda()).flatten(1).cpu().numpy())
            labels.append(y.numpy())
            domains.append(d.numpy())
            if len(features) % 10 == 0:
                print(f"Extracted {sum(len(batch) for batch in features)}/9991 PACS images", flush=True)
    np.savez_compressed(destination, features=np.concatenate(features),
                        labels=np.concatenate(labels), domains=np.concatenate(domains))
    manifest = {
        "source": SOURCE, "archive_sha256": digest, "domains": DOMAINS,
        "class_names": ["dog", "elephant", "giraffe", "guitar", "horse", "house", "person"],
        "domain_counts": {d: rows["domain"].count(d) for d in DOMAINS},
        "encoder": f"ImageNet1K_V1 {backbone}",
        "transform": "Resize(256), CenterCrop(224), ImageNet normalization",
        "feature_shape": list(np.concatenate(features).shape),
        "feature_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "device": "cuda",
    }
    (MODELS / f"pacs_{backbone}_data_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def run_config(method, target, seed, lr):
    cfg = ExperimentConfig(dataset="pacs_lodo", method=method, seed=seed,
                           target_domain=target, shift_strength=0, lr=lr,
                           tag=f"r74_pacs_lr{lr:g}", data_root=str(ROOT/"data"),
                           output_dir=str(ROOT/"results"))
    stem = f"{cfg.tag}_pacs_lodo_{method}_s{seed}_a0.1_q0_p0.5_d{target}"
    path = MODELS / f"{stem}.json"
    if path.exists() and path.with_suffix(".pt").exists():
        return json.loads(path.read_text(encoding="utf-8"))
    result = run_experiment(cfg)
    # Print source validation only while selecting the recipe.
    print(f"{method} / {DOMAINS[target]} / s{seed} / lr{lr:g}: "
          f"source={100*result['final']['id_accuracy']:.3f}", flush=True)
    return result


def experiment():
    selections = []
    for target in range(4):
        for method in METHODS:
            candidates = [run_config(method, target, 0, lr) for lr in [.035, .08]]
            chosen = max(candidates, key=lambda record: record["final"]["id_accuracy"])
            selections.append({"method": method, "target_domain": target,
                               "lr": chosen["config"]["lr"],
                               "candidate_source_accuracy": [
                                   record["final"]["id_accuracy"] for record in candidates]})
    selection_path = MODELS / "pacs_source_selections.json"
    selection_path.write_text(json.dumps(selections, indent=2), encoding="utf-8")
    for selection in selections:
        for seed in [1, 2]:
            run_config(selection["method"], selection["target_domain"], seed, selection["lr"])
    export()


def export():
    selections = json.loads((MODELS/"pacs_source_selections.json").read_text(encoding="utf-8"))
    assert len(selections) == len(METHODS) * len(DOMAINS)
    selected = {}
    for entry in selections:
        scores = entry["candidate_source_accuracy"]
        expected_lr = [.035, .08][int(np.argmax(scores))]
        assert entry["lr"] == expected_lr
        for seed in range(3):
            lr = entry["lr"]
            stem = f"r74_pacs_lr{lr:g}_pacs_lodo_{entry['method']}_s{seed}_a0.1_q0_p0.5_d{entry['target_domain']}"
            record = json.loads((MODELS/f"{stem}.json").read_text(encoding="utf-8"))
            assert record["device"] == "cuda"
            assert record["config"]["shift_strength"] == 0
            assert record["final"]["selected_round"] == 16
            assert record["config"]["target_domain"] == entry["target_domain"]
            assert (MODELS/f"{stem}.pt").stat().st_size > 0
            selected[(entry["method"], entry["target_domain"], seed)] = record
    from analyze_results import ranked, tex_value
    means, deviations = {}, {}
    for method in METHODS:
        matrix = np.array([[100*selected[(method,d,s)]["final"]["stress_accuracy"]
                            for d in range(4)] for s in range(3)])
        values = np.column_stack([matrix, matrix.mean(1)])
        means[method], deviations[method] = values.mean(0), values.std(0, ddof=1)
    ranks = [ranked([means[m][i] for m in METHODS]) for i in range(5)]
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r"Method & Art & Cartoon & Photo & Sketch & Average \\", r"\midrule"]
    for mi, method in enumerate(METHODS):
        cells = [tex_value(means[method][i], deviations[method][i], ranks[i][mi]) for i in range(5)]
        lines.append(method+" & "+" & ".join(cells)+r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    output = ROOT / "results/tables/pacs_lodo.tex"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    paper_tables = ROOT.parent / "paper/CVPR/tables"
    if paper_tables.is_dir():
        shutil.copy2(output, paper_tables / output.name)
    summary = {method: {"mean_percent": means[method].tolist(),
                        "std_percent": deviations[method].tolist()} for method in METHODS}
    (MODELS/"pacs_final_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["FedSTENCIL"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["all", "prepare", "run", "export"], default="all")
    parser.add_argument("--backbone", choices=["resnet18", "resnet50"], default="resnet18")
    args = parser.parse_args()
    if args.backbone != "resnet18" and args.phase != "prepare":
        parser.error("ResNet-50 extraction uses --phase prepare; evaluate it with reproduce.py --suite pacs50.")
    torch.set_num_threads(1)
    assert torch.cuda.is_available(), "PACS preparation and evaluation require CUDA."
    MODELS.mkdir(parents=True, exist_ok=True)
    if args.phase in ["all", "prepare"]:
        prepare(args.backbone)
    if args.phase in ["all", "run"]:
        experiment()
    if args.phase == "export":
        export()
