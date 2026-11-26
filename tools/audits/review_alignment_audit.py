"""Direct coordinate and sparse-peer audits using saved, preselected recipes."""
from pathlib import Path
import json
import sys
from dataclasses import replace, fields

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
from fedstencil.trainer import ExperimentConfig, run_experiment


def saved(pattern):
    paths = sorted((ROOT / 'results/models').glob(pattern))
    if not paths:
        raise FileNotFoundError(pattern)
    raw = json.loads(paths[0].read_text(encoding='utf-8'))
    known = {field.name for field in fields(ExperimentConfig)}
    extra = {k:v for k,v in raw['config'].items() if k not in known}
    if extra not in ({}, {'peer_shrinkage':0.0}):
        raise ValueError(f'Unsupported historical parameters: {extra}')
    recipe = {k:v for k,v in raw['config'].items() if k in known}
    recipe.update(data_root=str(ROOT/'data'), output_dir=str(ROOT/'results'))
    return ExperimentConfig(**recipe)


def run():
    torch.set_num_threads(1)
    assert torch.cuda.is_available(), 'A CUDA device is required for this audit.'
    configs = []
    for pattern in ['r68_controlled*cifar10*_s0_*.json',
                    'r24_main_cifar100*_s0_*.json',
                    'r66_controlled*_s0_*.json',
                    'r65_lodo*_s0_*_d0.json']:
        recipe = saved(pattern)
        for seed in range(3):
            for variant in ['full', 'common_statistics', 'freeze_analysis']:
                configs.append(replace(recipe, seed=seed, variant=variant,
                    audit_coordinates=variant=='full', tag='r72_alignment', select_checkpoint=False))
    recipe = saved('r24_main_cifar100*_s0_*.json')
    for alpha, participation in [(.03,.25),(.1,.5),(.6,1.)]:
        for seed in range(3):
            for variant in ['full','replace_global','no_intervention']:
                if alpha == .1 and variant == 'full':
                    continue  # the matched full run is already in r72
                configs.append(replace(recipe, seed=seed, alpha=alpha,
                    participation=participation, variant=variant,
                    audit_coordinates=variant=='full', tag='r73_sparse_peer', select_checkpoint=False))
    for index, cfg in enumerate(configs, 1):
        stem=f'{cfg.tag}_{cfg.dataset}_{cfg.method}_s{cfg.seed}_a{cfg.alpha:g}_q{cfg.shift_strength:g}_p{cfg.participation:g}'
        if cfg.target_domain >= 0:
            stem += f'_d{cfg.target_domain}'
        if cfg.variant != 'full':
            stem += f'_v{cfg.variant}'
        path=ROOT/'results/models'/f'{stem}.json'
        if path.exists() and path.with_suffix('.pt').exists():
            print(f'[{index}/{len(configs)}] existing {stem}',flush=True)
            continue
        result=run_experiment(cfg)
        print(f'[{index}/{len(configs)}] {stem}: {100*result["final"]["stress_accuracy"]:.3f}',flush=True)


if __name__ == '__main__':
    run()
