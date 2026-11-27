# FedSTENCIL

Code accompanying **Reliability-Aware Latent Interventions for Federated Visual Domain Generalization**, by Zilong Yin, Yuanqiang Zhou, and Hong Chen.

FedSTENCIL combines a Stiefel-orthogonal analysis–synthesis adapter, a cross-client reliability stencil, supported same-class peer interventions, and an optional gradient-quarantined local residual critic. Experiments operate on frozen ImageNet-pretrained visual representations.

**Use restriction:** this release is provided for editors, assigned reviewers, and artifact evaluators to reproduce and assess the accompanying manuscript. See [LICENSE](LICENSE). Other research, redistribution, commercial use, and deployment require prior written permission. This is a source-available evaluation release, not an open-source release. Public visibility does not restrict who can view the code; GitHub's platform-level viewing and forking rights remain applicable, as described in [GitHub's licensing documentation](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository).

Datasets, downloaded archives, feature caches, experimental results, logs, plots, and trained checkpoints are **not included**. They are generated locally and excluded by `.gitignore`.

## Environment

Use Python 3.9 and CUDA-enabled PyTorch. From the repository root:

```bash
conda create -n fedstencil python=3.9
conda activate fedstencil
python -m pip install torch==2.0.0 torchvision==0.15.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

`reproduce.py` requires CUDA for execution. A dry run inspects configurations without datasets or a GPU. Seeds are set by the trainer; actual timings depend on hardware and software versions.

## Dataset preparation

Obtain datasets independently under their original terms. The code license does not grant rights to datasets or pretrained weights.

### CIFAR-10 and CIFAR-100

The preparation script uses torchvision to obtain the [CIFAR datasets](https://www.cs.toronto.edu/~kriz/cifar.html) and public ImageNet-pretrained ResNet-18 weights (`ResNet18_Weights.IMAGENET1K_V1`):

```bash
python prepare_features.py --dataset cifar10
python prepare_features.py --dataset cifar100
```

The protocol uses stratified subsets of 8,000/2,000 train/test images for CIFAR-10 and 12,000/3,000 for CIFAR-100, with subset seeds 11/29. Preprocessing is resize to 256, center crop to 224, and ImageNet normalization.

### Office-Home

Download [Office-Home from its dataset page](https://www.hemanthdv.org/officeHomeDataset.html), extract it, and pass the directory containing the four domain folders:

```text
OfficeHomeDataset/
  Art/<class>/<image>
  Clipart/<class>/<image>
  Product/<class>/<image>
  Real_World/<class>/<image>
```

```bash
python prepare_features.py --dataset officehome --officehome-root /path/to/OfficeHomeDataset
```

Domain and class indices follow sorted folder names. Preserve domain names and image ordering across runs.

### PACS with ResNet-18 and ResNet-50

`prepare_features.py` reads the [Flower Labs PACS mirror](https://huggingface.co/datasets/flwrlabs/pacs). Obtain permission under the original dataset terms before using the mirror. Extraction verifies SHA-256 `4fc041ee92eec6043fe6e2859e8bdd138e5f958bc621afd153879812cbe65ff5` and expects 9,991 images. A checksum failure stops extraction.

```bash
python prepare_features.py --dataset pacs --backbone resnet18
python prepare_features.py --dataset pacs --backbone resnet50
```

Domain order is `art_painting`, `cartoon`, `photo`, `sketch`; class order is dog, elephant, giraffe, guitar, horse, house, person. ResNet-18 uses `ResNet18_Weights.IMAGENET1K_V1` (512-d) and ResNet-50 uses `ResNet50_Weights.IMAGENET1K_V2` (2048-d), both with the same resize (256), center crop (224), and ImageNet normalization.

Expected local feature caches:

```text
data/
  cifar10_resnet18_8000_2000.npz
  cifar100_resnet18_12000_3000.npz
  officehome65_resnet18.npz
  pacs7_resnet18.npz
  pacs7_resnet50.npz
```

## Running experiments

`configs/benchmark_recipes.json` records complete fixed training settings and seed lists, without performance measurements. Paths resolve relative to the repository; separate data and result directories are supported.

```bash
# Inspect configurations without training.
python reproduce.py --suite all --dry-run

# GPU execution check: these two-round runs are not paper results.
python reproduce.py --suite controlled --datasets cifar10 --seeds 0 --rounds 2 --output-dir results/smoke

# Main fixed-configuration evaluations.
python reproduce.py --suite controlled
python reproduce.py --suite officehome
python reproduce.py --suite pacs18
python reproduce.py --suite pacs50

# Select a method or seeds.
python reproduce.py --suite controlled --methods FedSTENCIL --seeds 0 1 2 3 4

# Summarize newly generated seed-level records.
python tools/summarize_runs.py
```

The controlled suite runs 3 datasets × 13 methods × 5 seeds; each natural-domain suite runs 4 held-out domains × 13 methods × 3 seeds. Training uses 12 clients, 16 communication rounds, participation 0.5, one local epoch, and batch size 128 unless a recipe specifies otherwise. Source-selected and fixed-round endpoints are explicit per recipe.

The 12 baselines are **DiPrompT, FedAlign, FedOTP, gPerXAN, FedCALM, FedCS, FedRDN, FedSCE, GGEUR, FedDSPG, FedMOP, and FedOMG**, adapted within the common frozen-feature adapter harness. PACS-50 baseline recipes reuse the PACS-18 source-selected learning rates for the released harness; no new PACS-50 hyperparameter search is performed by the manifest. `--rounds` overrides the budget and adds a smoke-test prefix to output filenames.

A result is reused only when its checkpoint and record are present and the configuration matches. Use `--force` to rerun or `--output-dir` for an independent evaluation. `tools/summarize_runs.py` reports sample standard deviations and Student-t 95% confidence intervals across seeds, aggregating newly measured records without substituting manuscript values.

On Windows:

```powershell
.\run_all.ps1 -Python python -Suite controlled
```

## Component studies and diagnostics

```bash
python tools/run_tnnls_experiments.py
python tools/run_gating_schedule_ablation.py
python tools/run_stiefel_ablation.py
python tools/run_final_diagnostics.py
python tools/run_tnnls_sweeps.py
```

Run `tools/run_tnnls_experiments.py` first; subsequent diagnostics read its locally generated checkpoints. `tools/run_gating_schedule_ablation.py` precedes `tools/run_final_diagnostics.py`. Table and figure generation utilities are provided in `tools/export_tnnls_tables.py` and `tools/generate_tnnls_figures.py`.

## Repository layout

| Location | Role |
| --- | --- |
| `reproduce.py` | Portable CUDA experiment entry point |
| `prepare_features.py` | Frozen ResNet-18 (V1) and ResNet-50 (V2) feature extraction |
| `configs/benchmark_recipes.json` | Fixed training settings and seed lists |
| `fedstencil/model.py` | Orthogonal analysis–synthesis architecture and Stiefel retraction |
| `fedstencil/trainer.py` | Federated training, baseline adaptations, peer sampling |
| `fedstencil/data.py` | Client partitions, domain splits, controlled shifts |
| `fedstencil/metrics.py` | Recognition, calibration, and worst-client metrics |
| `tools/` | Ablations, sweeps, diagnostics, summary, table/figure utilities, and invariant tests |
| `results/` | Locally generated records, checkpoints, tables, and figures (gitignored) |

After preparing CIFAR-10, set `PYTHONPATH` to the repository root and run `python tools/test_invariants.py` for a local invariant check.

The manuscript is under review. Please cite the accompanying manuscript when discussing the method. Questions and requests for use beyond editorial reproduction: **zhouyuanq@tongji.edu.cn**.
