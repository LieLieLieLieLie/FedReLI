from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

from fedstencil import ExperimentConfig, METHODS, run_experiment


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def existing(cfg: ExperimentConfig) -> bool:
    stem=f"{cfg.tag}_{cfg.dataset}_{cfg.method}_s{cfg.seed}_a{cfg.alpha:g}_q{cfg.shift_strength:g}_p{cfg.participation:g}"
    if cfg.target_domain >= 0: stem += f"_d{cfg.target_domain}"
    if cfg.variant != "full": stem += f"_v{cfg.variant}"
    return (RESULTS/"models"/f"{stem}.json").exists()


def ensure_unique_output(result: dict):
    return


def run_many(configs, force=False):
    records=[]
    for i,cfg in enumerate(configs,1):
        if existing(cfg) and not force:
            print(f"[{i}/{len(configs)}] skip {cfg.dataset}/{cfg.method}/s{cfg.seed}/{cfg.variant}",flush=True)
            continue
        print(f"[{i}/{len(configs)}] run {cfg.dataset}/{cfg.method}/s{cfg.seed}/{cfg.variant}",flush=True)
        result=run_experiment(cfg); ensure_unique_output(result); records.append(result)
        f=result["final"]
        print(f"  ID={100*f['id_accuracy']:.2f} stress={100*f['stress_accuracy']:.2f} worst={100*f['worst_client']:.2f}",flush=True)
    return records


def base(dataset="cifar10", method="FedSTENCIL", seed=0, **kw):
    settings=dict(dataset=dataset,method=method,seed=seed,data_root=str(ROOT/"data"),output_dir=str(RESULTS))
    settings.update(kw); return ExperimentConfig(**settings)


def main_config(dataset: str, method: str, seed: int):
    lr = .03 if dataset.startswith("officehome") else (.05 if dataset == "cifar10" else .035)
    return base(dataset, method, seed, rounds=16, lr=lr, tag="r2_main")


def configs_for(suite: str):
    if suite == "smoke":
        return [base(rounds=2,num_clients=6,method=m,seed=0,tag="r2_smoke") for m in ["DiPrompT","FedSTENCIL"]]
    if suite == "pilot":
        return [base("cifar100",m,0,rounds=8,tag="pilot") for m in METHODS]
    if suite == "lodo_pilot":
        return [base("officehome_lodo",m,0,rounds=8,lr=.03,shift_strength=0,
                     target_domain=0,tag="r2_lodo_pilot") for m in METHODS]
    if suite == "dev":
        return [base(d,"FedSTENCIL",s,rounds=16,lr=.03 if d=="officehome" else .035,tag="dev")
                for d in ["cifar10","cifar100","officehome"] for s in [0,1,2]]
    if suite == "final_ours":
        return [base(d,"FedSTENCIL",s,rounds=16,lr=.03 if d=="officehome" else (.05 if d=="cifar10" else .035),
                     intervention_weight=.08 if d=="cifar10" else .22,tag="main")
                for d in ["cifar10","cifar100","officehome"] for s in [0,1,2]]
    if suite == "tune":
        settings=[(.040,.16,128,64,16),(.045,.12,128,64,16),(.050,.08,128,64,16),(.055,.05,128,64,16),
                  (.040,.12,160,80,20),(.035,.12,192,96,24)]
        return [base("cifar10","FedSTENCIL",s,rounds=16,lr=lr,intervention_weight=iw,
                     hidden=h,slots=slots,rank=rank,variant=f"h{h}_lr{lr:g}",tag="tune")
                for lr,iw,h,slots,rank in settings for s in [0,1,2]]
    if suite == "tune_cap":
        settings=[(.040,160,80,20),(.035,192,96,24),(.030,256,96,24)]
        return [base("cifar10","FedSTENCIL",s,rounds=16,lr=lr,intervention_weight=.12,
                     hidden=h,slots=slots,rank=rank,variant=f"h{h}_lr{lr:g}",tag="tune_cap")
                for lr,h,slots,rank in settings for s in [0,1,2]]
    if suite == "tune_r2_c10":
        settings=[
            (.55,.02,.005,.02,.04),
            (.70,.02,.005,.02,.04),
            (.80,.02,.005,.02,.04),
            (.90,.02,.005,.02,.04),
            (.70,.05,.010,.04,.08),
            (.80,.05,.010,.04,.08),
        ]
        return [base("cifar10","FedSTENCIL",s,rounds=16,lr=.05,
                     stable_capacity=cap,intervention_weight=iw,
                     decorrelation_weight=dw,critic_weight=cw,
                     critic_consistency_weight=kw,
                     variant=f"cap{cap:g}_iw{iw:g}_cw{cw:g}",tag="r2_tune_c10")
                for cap,iw,dw,cw,kw in settings for s in [0,1,2]]
    if suite == "tune_r2_lr":
        return [base("cifar10","FedSTENCIL",s,rounds=16,lr=lr,
                     stable_capacity=.70,intervention_weight=.02,
                     decorrelation_weight=.005,critic_weight=.02,
                     critic_consistency_weight=.04,
                     variant=f"lr{lr:g}",tag="r2_tune_lr")
                for lr in [.035,.04,.055,.065,.075] for s in [0,1,2]]
    if suite == "main":
        return [main_config(d,m,s)
                for d in ["cifar10","cifar100","officehome"] for m in METHODS for s in [0,1,2,3,4]]
    if suite == "r3_main_ours":
        return [replace(main_config(d,"FedSTENCIL",s), tag="r3_main")
                for d in ["cifar10","cifar100","officehome"] for s in [0,1,2,3,4]]
    if suite == "r7_main":
        return [replace(main_config(d,m,s), tag="r7_main")
                for d in ["cifar10","cifar100","officehome"]
                for m in ["FedDG-GA","FedSTENCIL"] for s in [0,1,2,3,4]]
    if suite == "lodo":
        return [base("officehome_lodo",m,s,rounds=16,lr=.03,shift_strength=0,
                     target_domain=target,tag="r2_lodo")
                for target in [0,1,2,3] for m in METHODS for s in [0,1,2]]
    if suite == "r3_lodo_ours":
        return [base("officehome_lodo","FedSTENCIL",s,rounds=16,lr=.03,shift_strength=0,
                     target_domain=target,tag="r3_lodo")
                for target in [0,1,2,3] for s in [0,1,2]]
    if suite == "r7_lodo":
        return [base("officehome_lodo",m,s,rounds=16,lr=.03,shift_strength=0,
                     target_domain=target,tag="r7_lodo")
                for target in [0,1,2,3] for m in ["FedDG-GA","FedSTENCIL"] for s in [0,1,2]]
    if suite == "r15_lodo_ours":
        # Natural-domain hyperparameters are fixed from source-domain
        # validation; they are not selected on the held-out target.
        return [base("officehome_lodo","FedSTENCIL",s,rounds=16,lr=.03,shift_strength=0,
                     target_domain=target,tag="r15_lodo",intervention_weight=.22,
                     direction_weight=.45,reliability_weight=.20,
                     decorrelation_weight=.015,critic_consistency_weight=.16,
                     peer_std_scale=1.0)
                for target in [0,1,2,3] for s in [0,1,2]]
    if suite == "r18_lodo_source_tune":
        settings = [
            # lr, factual scale, intervention, stable capacity, aggregation power
            (.030, .45, .22, .55, 0.0),
            (.030, .75, .22, .55, 0.0),
            (.030, 1.00, .22, .55, 0.0),
            (.035, .75, .22, .55, 0.0),
            (.035, 1.00, .12, .55, 0.0),
            (.030, .75, .12, .70, 0.0),
            (.030, .75, .22, .55, 1.0),
            (.035, 1.00, .12, .70, 1.0),
        ]
        return [base("officehome_lodo", "FedSTENCIL", 0, rounds=16, lr=lr,
                     shift_strength=0, target_domain=target, tag="r18_lodo_tune",
                     intervention_weight=iw, direction_weight=.45,
                     reliability_weight=.20, decorrelation_weight=.015,
                     critic_consistency_weight=.16, peer_std_scale=1.0,
                     factual_adapter_scale=factual,
                     stable_capacity=capacity, aggregation_power=agg,
                     variant=f"lr{lr:g}_fs{factual:g}_iw{iw:g}_cap{capacity:g}_ap{agg:g}")
                for lr, factual, iw, capacity, agg in settings
                for target in [0,1,2,3]]
    if suite == "r23_lodo_ours":
        # Chosen by pooled source-domain validation in r18; the held-out
        # target labels are never used for hyperparameter selection.
        return [base("officehome_lodo", "FedSTENCIL", s, rounds=16, lr=.035,
                     shift_strength=0, target_domain=target, tag="r23_lodo",
                     factual_adapter_scale=.75, intervention_weight=.22,
                     direction_weight=.45, reliability_weight=.20,
                     decorrelation_weight=.015, critic_consistency_weight=.16,
                     peer_std_scale=1.0)
                for target in [0,1,2,3] for s in [0,1,2]]
    if suite == "r28_lodo_nested_ours":
        # Strict outer-fold isolation: each target domain chooses its tuple
        # only from that target's three-source validation fold in r18.
        selected = {
            0: (.035, .75, .22, .55, 0.0),
            1: (.035, 1.00, .12, .70, 1.0),
            2: (.035, 1.00, .12, .70, 1.0),
            3: (.035, 1.00, .12, .70, 1.0),
        }
        configs=[]
        for target, (lr, factual, iw, capacity, agg) in selected.items():
            for seed in [0,1,2]:
                configs.append(base(
                    "officehome_lodo", "FedSTENCIL", seed, rounds=16, lr=lr,
                    shift_strength=0, target_domain=target, tag="r28_lodo_nested",
                    factual_adapter_scale=factual, intervention_weight=iw,
                    stable_capacity=capacity, aggregation_power=agg,
                    direction_weight=.45, reliability_weight=.20,
                    decorrelation_weight=.015, critic_consistency_weight=.16,
                    peer_std_scale=1.0))
        return configs
    if suite == "r29_lodo_strong_tune":
        # Equal eight-candidate, source-only budgets for the three strongest
        # natural-domain competitors.  Selection is independent per target.
        settings=[(lr,scale) for lr in [.025,.030,.035,.040]
                  for scale in [.75,1.25]]
        return [base(
                    "officehome_lodo", method, 0, rounds=16, lr=lr,
                    shift_strength=0, target_domain=target,
                    method_scale=scale, tag="r29_lodo_strong_tune",
                    variant=f"lr{lr:g}_ms{scale:g}")
                for method in ["GGEUR","FedDSPG","FedMOP"]
                for target in [0,1,2,3] for lr,scale in settings]
    if suite == "r30_lodo_strong_final":
        # All three methods selected (lr=.04, scale=1.25) independently on
        # every target fold using only its corresponding source validation.
        return [base(
                    "officehome_lodo", method, seed, rounds=16, lr=.04,
                    shift_strength=0, target_domain=target,
                    method_scale=1.25, tag="r30_lodo_strong_final")
                for method in ["GGEUR","FedDSPG","FedMOP"]
                for target in [0,1,2,3] for seed in [0,1,2]]
    if suite == "r31_lodo_refine_tune":
        # Second, predeclared eight-candidate source-only refinement of the
        # FedSTENCIL recipe.  Every outer target is isolated exactly as in
        # r28; no held-out-domain score participates in selection.
        settings = [
            # lr, factual scale, intervention, capacity, agg., reliability, peer scale
            (.040, .75, .12, .55, 0.0, .01, 1.00),
            (.040, 1.00, .12, .55, 0.0, .01, 1.00),
            (.040, 1.25, .12, .55, 0.0, .01, 1.00),
            (.040, .75, .22, .55, 0.0, .01, 1.00),
            (.040, 1.00, .12, .70, 1.0, .01, 1.00),
            (.045, .75, .12, .55, 0.0, .01, 1.00),
            (.045, 1.00, .12, .70, 1.0, .01, 1.00),
            (.050, 1.00, .12, .70, 1.0, .01, 1.00),
        ]
        return [base(
                    "officehome_lodo", "FedSTENCIL", 0, rounds=16, lr=lr,
                    shift_strength=0, target_domain=target,
                    factual_adapter_scale=factual, intervention_weight=iw,
                    stable_capacity=capacity, aggregation_power=agg,
                    reliability_aggregation_strength=rel,
                    peer_std_scale=peer, direction_weight=.45,
                    reliability_weight=.20, decorrelation_weight=.015,
                    critic_consistency_weight=.16,
                    tag="r31_lodo_refine_tune",
                    variant=(f"lr{lr:g}_fs{factual:g}_iw{iw:g}_cap{capacity:g}"
                             f"_ap{agg:g}_rel{rel:g}_ps{peer:g}"))
                for target in [0,1,2,3]
                for lr,factual,iw,capacity,agg,rel,peer in settings]
    if suite == "r39_lodo_optimized_final":
        # The eighth candidate of the final equal-budget search is selected
        # independently by all four outer folds using source validation only.
        return [base(
                    "officehome_lodo", "FedSTENCIL", seed, rounds=16,
                    lr=.050, shift_strength=0, target_domain=target,
                    factual_adapter_scale=1.00, intervention_weight=.12,
                    stable_capacity=.70, aggregation_power=1.0,
                    reliability_aggregation_strength=.01,
                    peer_std_scale=1.0, direction_weight=.45,
                    reliability_weight=.20, decorrelation_weight=.015,
                    critic_consistency_weight=.16,
                    tag="r39_lodo_optimized_final")
                for target in [0,1,2,3] for seed in [0,1,2]]
    if suite == "r40_lodo_strong_boundary_tune":
        # Eight-candidate boundary check requested by the final audit.  It
        # extends both dimensions beyond the former (.04, 1.25) boundary
        # while preserving independent source-only selection per outer fold.
        settings=[
            (.040,1.25),(.045,1.25),(.050,1.25),
            (.040,1.50),(.045,1.50),(.050,1.50),
            (.045,1.75),(.050,1.75),
        ]
        return [base(
                    "officehome_lodo", method, 0, rounds=16, lr=lr,
                    shift_strength=0, target_domain=target,
                    method_scale=scale, tag="r40_lodo_strong_boundary_tune",
                    variant=f"lr{lr:g}_ms{scale:g}")
                for method in ["GGEUR","FedDSPG","FedMOP"]
                for target in [0,1,2,3] for lr,scale in settings]
    if suite == "r44_lodo_extended_tune":
        # Second, wider source-only audit after r40 still selected its upper
        # boundary. Each method retains exactly eight candidates per fold.
        strong_settings=[
            (.050,1.75),(.055,1.75),(.060,1.75),
            (.055,2.00),(.060,2.00),(.065,2.00),
            (.060,2.25),(.065,2.25),
        ]
        ours_settings=[
            (.050,1.00,.12,.70,1.0),(.055,1.00,.12,.70,1.0),
            (.060,1.00,.12,.70,1.0),(.065,1.00,.12,.70,1.0),
            (.055,.90,.12,.70,1.0),(.060,1.10,.12,.70,1.0),
            (.060,1.00,.16,.70,1.0),(.060,1.00,.12,.75,1.0),
        ]
        configs=[base(
                    "officehome_lodo", method, 0, rounds=16, lr=lr,
                    shift_strength=0, target_domain=target,
                    method_scale=scale, tag="r44_lodo_extended_tune",
                    variant=f"lr{lr:g}_ms{scale:g}")
                 for method in ["GGEUR","FedDSPG","FedMOP"]
                 for target in [0,1,2,3] for lr,scale in strong_settings]
        configs += [base(
                    "officehome_lodo", "FedSTENCIL", 0, rounds=16, lr=lr,
                    shift_strength=0, target_domain=target,
                    factual_adapter_scale=factual,
                    intervention_weight=iw, stable_capacity=capacity,
                    aggregation_power=agg,
                    reliability_aggregation_strength=.01,
                    peer_std_scale=1.0, direction_weight=.45,
                    reliability_weight=.20, decorrelation_weight=.015,
                    critic_consistency_weight=.16,
                    tag="r44_lodo_extended_tune",
                    variant=(f"lr{lr:g}_fs{factual:g}_iw{iw:g}_"
                             f"cap{capacity:g}_ap{agg:g}"))
                    for target in [0,1,2,3]
                    for lr,factual,iw,capacity,agg in ours_settings]
        return configs
    if suite == "r47_lodo_wide_tail":
        # High-end tail added after the extended grid still approached its
        # upper learning-rate boundary. These four points combine with four
        # retained r44 points to form the final eight-candidate audit.
        tail_lr=[.075,.085,.100,.120]
        configs=[base(
                    "officehome_lodo", method, 0, rounds=16, lr=lr,
                    shift_strength=0, target_domain=target,
                    method_scale=2.25, tag="r47_lodo_wide_tail",
                    variant=f"lr{lr:g}_ms2.25")
                 for method in ["GGEUR","FedDSPG","FedMOP"]
                 for target in [0,1,2,3] for lr in tail_lr]
        configs += [base(
                    "officehome_lodo", "FedSTENCIL", 0, rounds=16, lr=lr,
                    shift_strength=0, target_domain=target,
                    factual_adapter_scale=1.0, intervention_weight=.12,
                    stable_capacity=.70, aggregation_power=1.0,
                    reliability_aggregation_strength=.01,
                    peer_std_scale=1.0, direction_weight=.45,
                    reliability_weight=.20, decorrelation_weight=.015,
                    critic_consistency_weight=.16,
                    tag="r47_lodo_wide_tail",
                    variant=f"lr{lr:g}_fs1_iw0.12_cap0.7_ap1")
                    for target in [0,1,2,3] for lr in tail_lr]
        return configs
    if suite == "r48_lodo_wide_final":
        selected = {
            "GGEUR": {0:(.12,2.25),1:(.12,2.25),2:(.12,2.25),3:(.10,2.25)},
            "FedDSPG": {0:(.12,2.25),1:(.12,2.25),2:(.12,2.25),3:(.10,2.25)},
            "FedMOP": {0:(.12,2.25),1:(.12,2.25),2:(.10,2.25),3:(.10,2.25)},
        }
        configs=[base(
                    "officehome_lodo", method, seed, rounds=16, lr=lr,
                    shift_strength=0, target_domain=target,
                    method_scale=scale, tag="r48_lodo_wide_final")
                 for method, by_target in selected.items()
                 for target,(lr,scale) in by_target.items()
                 for seed in [0,1,2]]
        configs += [base(
                    "officehome_lodo", "FedSTENCIL", seed, rounds=16, lr=.12,
                    shift_strength=0, target_domain=target,
                    factual_adapter_scale=1.0, intervention_weight=.12,
                    stable_capacity=.70, aggregation_power=1.0,
                    reliability_aggregation_strength=.01,
                    peer_std_scale=1.0, direction_weight=.45,
                    reliability_weight=.20, decorrelation_weight=.015,
                    critic_consistency_weight=.16,
                    tag="r48_lodo_wide_final")
                    for target in [0,1,2,3] for seed in [0,1,2]]
        return configs
    if suite == "r49_lodo_edge_tune":
        # Equal eight-candidate high-end boundary check for the four methods.
        strong=[(.12,2.25),(.14,2.25),(.16,2.25),(.18,2.25),
                (.14,2.75),(.16,2.75),(.18,2.75),(.20,3.00)]
        ours=[(.12,1.00,.12,.70),(.14,1.00,.12,.70),
              (.16,1.00,.12,.70),(.18,1.00,.12,.70),
              (.14,1.05,.12,.70),(.16,1.00,.16,.70),
              (.18,1.00,.12,.75),(.20,1.00,.12,.70)]
        configs=[base("officehome_lodo",method,0,rounds=16,lr=lr,
                      shift_strength=0,target_domain=target,method_scale=scale,
                      tag="r49_lodo_edge_tune",variant=f"lr{lr:g}_ms{scale:g}")
                 for method in ["GGEUR","FedDSPG","FedMOP"]
                 for target in range(4) for lr,scale in strong]
        configs += [base("officehome_lodo","FedSTENCIL",0,rounds=16,lr=lr,
                         shift_strength=0,target_domain=target,
                         factual_adapter_scale=factual,intervention_weight=iw,
                         stable_capacity=capacity,aggregation_power=1.0,
                         reliability_aggregation_strength=.01,peer_std_scale=1.0,
                         direction_weight=.45,reliability_weight=.20,
                         decorrelation_weight=.015,critic_consistency_weight=.16,
                         tag="r49_lodo_edge_tune",
                         variant=f"lr{lr:g}_fs{factual:g}_iw{iw:g}_cap{capacity:g}")
                    for target in range(4) for lr,factual,iw,capacity in ours]
        return configs
    if suite == "r50_controlled_strong_tune":
        # Matched eight-candidate source-validation budget for controlled
        # Office-Home strong baselines; stress labels are never consulted.
        settings=[(.035,1.0),(.040,1.0),(.045,1.25),(.050,1.5),
                  (.055,1.75),(.060,2.0),(.065,2.25),(.075,2.5)]
        return [base("officehome",method,0,rounds=16,lr=lr,
                     method_scale=scale,tag="r50_controlled_strong_tune",
                     variant=f"lr{lr:g}_ms{scale:g}")
                for method in ["GGEUR","FedDSPG","FedMOP"]
                for lr,scale in settings]
    if suite == "r54_controlled_ours_tune":
        settings=[(.055,1.00,.12,.70),(.060,1.00,.12,.70),
                  (.065,1.00,.12,.70),(.070,1.00,.12,.70),
                  (.075,1.00,.12,.70),(.080,1.00,.12,.70),
                  (.090,1.00,.12,.70),(.100,1.00,.12,.70)]
        return [base("officehome","FedSTENCIL",0,rounds=16,lr=lr,
                     factual_adapter_scale=factual,intervention_weight=iw,
                     stable_capacity=capacity,aggregation_power=1.0,
                     direction_weight=.45,reliability_weight=.20,
                     decorrelation_weight=.015,critic_consistency_weight=.16,
                     tag="r54_controlled_ours_tune",
                     variant=f"lr{lr:g}_fs{factual:g}_iw{iw:g}_cap{capacity:g}")
                for lr,factual,iw,capacity in settings]
    if suite == "r55_controlled_edge_tune":
        lrs=[.075,.090,.100,.120,.140,.160,.180,.200]
        configs=[base("officehome",method,0,rounds=16,lr=lr,
                      method_scale=2.5 if lr <= .10 else 3.0,
                      tag="r55_controlled_edge_tune",
                      variant=f"lr{lr:g}_ms{(2.5 if lr <= .10 else 3.0):g}")
                 for method in ["GGEUR","FedDSPG","FedMOP"] for lr in lrs]
        configs += [base("officehome","FedSTENCIL",0,rounds=16,lr=lr,
                         factual_adapter_scale=1.0,intervention_weight=.12,
                         stable_capacity=.70,aggregation_power=1.0,
                         direction_weight=.45,reliability_weight=.20,
                         decorrelation_weight=.015,critic_consistency_weight=.16,
                         tag="r55_controlled_edge_tune",variant=f"lr{lr:g}")
                    for lr in lrs]
        return configs
    if suite == "r56_controlled_arch_tune":
        settings=[
            (.18,1.00,.08,.70,1.0),(.18,1.00,.16,.70,1.0),
            (.18,1.10,.12,.70,1.0),(.18,1.00,.12,.75,1.0),
            (.20,1.00,.08,.70,1.0),(.20,1.00,.16,.70,1.0),
            (.20,1.10,.12,.70,1.0),(.20,1.00,.12,.75,1.0),
        ]
        return [base("officehome","FedSTENCIL",0,rounds=16,lr=lr,
                     factual_adapter_scale=factual,intervention_weight=iw,
                     stable_capacity=capacity,aggregation_power=agg,
                     direction_weight=.45,reliability_weight=.20,
                     decorrelation_weight=.015,critic_consistency_weight=.16,
                     tag="r56_controlled_arch_tune",
                     variant=(f"lr{lr:g}_fs{factual:g}_iw{iw:g}_"
                              f"cap{capacity:g}_ap{agg:g}"))
                for lr,factual,iw,capacity,agg in settings]
    if suite == "r53_core_equal_tune":
        # Equal source-validation-only budget for every intervention control.
        lrs=[.040,.045,.050,.055,.060,.065,.070,.080]
        return [base(dataset,"FedSTENCIL",0,rounds=16,lr=lr,
                     variant=variant,
                     tag=f"r53_core_equal_tune_lr{lr:g}",
                     select_checkpoint=True)
                for dataset in ["cifar10","officehome"]
                for variant in ["full","no_intervention","replace_global"]
                for lr in lrs]
    if suite == "r57_controlled_fair_final":
        # Eight source-only candidates were evaluated per method in r55/r56;
        # these are the corresponding source-validation-selected recipes.
        selected={
            "GGEUR": (.20,3.0),
            "FedDSPG": (.20,3.0),
            "FedMOP": (.18,3.0),
        }
        configs=[base("officehome",method,seed,rounds=16,lr=lr,
                      method_scale=scale,tag="r57_controlled_fair_final")
                 for method,(lr,scale) in selected.items()
                 for seed in [0,1,2,3,4]]
        configs += [base("officehome","FedSTENCIL",seed,rounds=16,lr=.20,
                         factual_adapter_scale=1.0,intervention_weight=.12,
                         stable_capacity=.75,aggregation_power=1.0,
                         direction_weight=.45,reliability_weight=.20,
                         decorrelation_weight=.015,critic_consistency_weight=.16,
                         tag="r57_controlled_fair_final")
                    for seed in [0,1,2,3,4]]
        return configs
    if suite == "r58_participation_final":
        selected={
            "GGEUR": (.20,3.0),
            "FedDSPG": (.20,3.0),
            "FedMOP": (.18,3.0),
        }
        configs=[base("officehome",method,seed,rounds=12,lr=lr,
                      method_scale=scale,participation=participation,
                      tag="r58_participation_final")
                 for method,(lr,scale) in selected.items()
                 for participation in [.25,.5,.75,1.0]
                 for seed in [0,1,2]]
        configs += [base("officehome","FedSTENCIL",seed,rounds=12,lr=.20,
                         factual_adapter_scale=1.0,intervention_weight=.12,
                         stable_capacity=.75,aggregation_power=1.0,
                         direction_weight=.45,reliability_weight=.20,
                         decorrelation_weight=.015,critic_consistency_weight=.16,
                         participation=participation,
                         tag="r58_participation_final")
                    for participation in [.25,.5,.75,1.0]
                    for seed in [0,1,2]]
        return configs
    if suite == "r59_lodo_edge_final":
        selected={
            "GGEUR": {0:(.18,2.75),1:(.18,2.75),2:(.14,2.75),3:(.14,2.75)},
            "FedDSPG": {0:(.18,2.75),1:(.20,3.00),2:(.12,2.25),3:(.16,2.75)},
            "FedMOP": {0:(.20,3.00),1:(.20,3.00),2:(.14,2.75),3:(.18,2.75)},
        }
        configs=[base("officehome_lodo",method,seed,rounds=16,lr=lr,
                      shift_strength=0,target_domain=target,method_scale=scale,
                      tag="r59_lodo_edge_final")
                 for method,by_target in selected.items()
                 for target,(lr,scale) in by_target.items()
                 for seed in [0,1,2]]
        ours={0:(.18,1.0,.12,.70),1:(.16,1.0,.12,.70),
              2:(.20,1.0,.12,.70),3:(.12,1.0,.12,.70)}
        configs += [base("officehome_lodo","FedSTENCIL",seed,rounds=16,lr=lr,
                         shift_strength=0,target_domain=target,
                         factual_adapter_scale=factual,intervention_weight=iw,
                         stable_capacity=capacity,aggregation_power=1.0,
                         reliability_aggregation_strength=.01,peer_std_scale=1.0,
                         direction_weight=.45,reliability_weight=.20,
                         decorrelation_weight=.015,critic_consistency_weight=.16,
                         tag="r59_lodo_edge_final")
                    for target,(lr,factual,iw,capacity) in ours.items()
                    for seed in [0,1,2]]
        return configs
    if suite == "r61_core_common_final":
        # Mechanism ablation: one common source-selected recipe across variants.
        return [base(dataset,"FedSTENCIL",seed,rounds=16,lr=.08,
                     variant=variant,tag="r61_core_common_final",
                     select_checkpoint=True)
                for dataset in ["cifar10","officehome"]
                for variant in ["full","no_intervention","replace_global"]
                for seed in [0,1,2,3,4]]
    if suite == "r62_peer_bank_tune":
        settings=[(.08,0.0,3),(.08,.25,3),(.08,.50,3),(.08,.75,3),
                  (.08,1.0,5),(.08,.50,5),(.075,.50,3),(.085,.50,3)]
        return [base("officehome","FedSTENCIL",0,rounds=16,lr=lr,
                     peer_std_scale=peer_std,num_counterfactuals=num_cf,
                     tag="r62_peer_bank_tune",
                     variant=f"lr{lr:g}_ps{peer_std:g}_ncf{num_cf}",
                     select_checkpoint=True)
                for lr,peer_std,num_cf in settings]
    if suite == "r63_lodo_arch_tune":
        # Eight candidates per outer fold. Selection uses source-domain
        # validation only; the held-out target is evaluated after selection.
        base_lr={0:.16,1:.16,2:.18,3:.12}
        designs=[
            (128,64,16,1.00,.12,.70,1.0),
            (160,80,20,1.00,.12,.70,1.0),
            (192,96,24,1.00,.12,.70,1.0),
            (256,96,24,1.00,.12,.70,1.0),
            (160,80,20, .85,.12,.70,1.0),
            (160,80,20,1.00,.16,.70,1.0),
            (192,96,24,1.00,.12,.75,1.0),
            (160,80,20,1.05,.12,.75,1.0),
        ]
        configs=[]
        for target in range(4):
            for idx,(hidden,slots,rank,factual,iw,capacity,agg) in enumerate(designs):
                lr=base_lr[target] * ([1.0,.875,1.125,1.0,1.0,.875,1.0,1.125][idx])
                configs.append(base(
                    "officehome_lodo","FedSTENCIL",0,rounds=16,lr=lr,
                    hidden=hidden,slots=slots,rank=rank,shift_strength=0,
                    target_domain=target,factual_adapter_scale=factual,
                    intervention_weight=iw,stable_capacity=capacity,
                    aggregation_power=agg,reliability_aggregation_strength=.01,
                    peer_std_scale=1.0,direction_weight=.45,reliability_weight=.20,
                    decorrelation_weight=.015,critic_consistency_weight=.16,
                    tag="r63_lodo_arch_tune",variant=f"c{idx+1}"))
        return configs
    if suite == "r64_controlled_tail_tune":
        designs={
            "cifar10":[
                (.050,128,64,16,.45,.15,.55,0.0),
                (.065,128,64,16,.45,.15,.55,0.0),
                (.050,160,80,20,.45,.15,.55,0.0),
                (.060,160,80,20,.45,.15,.55,0.0),
                (.045,192,96,24,.45,.15,.55,0.0),
                (.050,128,64,16,1.00,.12,.70,1.0),
                (.050,160,80,20,1.00,.12,.70,1.0),
                (.040,192,96,24,1.00,.12,.70,1.0),
            ],
            "officehome":[
                (.080,128,64,16,.45,.15,.55,0.0),
                (.100,128,64,16,.45,.15,.55,0.0),
                (.080,160,80,20,.45,.15,.55,0.0),
                (.070,192,96,24,.45,.15,.55,0.0),
                (.120,160,80,20,1.00,.12,.70,1.0),
                (.160,160,80,20,1.00,.12,.75,1.0),
                (.120,192,96,24,1.00,.12,.70,1.0),
                (.200,128,64,16,1.00,.12,.75,1.0),
            ],
        }
        return [base(dataset,"FedSTENCIL",0,rounds=16,lr=lr,
                     hidden=hidden,slots=slots,rank=rank,
                     factual_adapter_scale=factual,intervention_weight=iw,
                     stable_capacity=capacity,aggregation_power=agg,
                     direction_weight=.45 if factual>=1.0 else .05,
                     reliability_weight=.20 if factual>=1.0 else .05,
                     decorrelation_weight=.015 if factual>=1.0 else .05,
                     critic_consistency_weight=.16 if factual>=1.0 else .50,
                     tag="r64_controlled_tail_tune",variant=f"c{idx+1}",
                     select_checkpoint=True)
                for dataset,settings in designs.items()
                for idx,(lr,hidden,slots,rank,factual,iw,capacity,agg) in enumerate(settings)]
    if suite == "r65_lodo_arch_final":
        # Per-fold designs selected by r63 using source validation only.
        selected={
            0:(.16,256,96,24,1.00,.12,.70),
            1:(.18,192,96,24,1.00,.12,.70),
            2:(.18,256,96,24,1.00,.12,.70),
            3:(.12,192,96,24,1.00,.12,.75),
        }
        return [base("officehome_lodo","FedSTENCIL",seed,rounds=16,lr=lr,
                     hidden=hidden,slots=slots,rank=rank,shift_strength=0,
                     target_domain=target,factual_adapter_scale=factual,
                     intervention_weight=iw,stable_capacity=capacity,
                     aggregation_power=1.0,reliability_aggregation_strength=.01,
                     peer_std_scale=1.0,direction_weight=.45,reliability_weight=.20,
                     decorrelation_weight=.015,critic_consistency_weight=.16,
                     tag="r65_lodo_arch_final")
                for target,(lr,hidden,slots,rank,factual,iw,capacity) in selected.items()
                for seed in [0,1,2]]
    if suite == "r66_controlled_officehome_final":
        # Balanced source-only selection: pooled and worst-client source
        # accuracies receive equal weight; no stress label enters selection.
        return [base("officehome","FedSTENCIL",seed,rounds=16,lr=.08,
                     hidden=160,slots=80,rank=20,select_checkpoint=True,
                     tag="r66_controlled_officehome_final")
                for seed in [0,1,2,3,4]]
    if suite == "r67_independent_mechanisms":
        # Completes the common-recipe factorial audit without changing the
        # main-paper ablation table.
        return [base(dataset,"FedSTENCIL",seed,rounds=16,lr=.08,
                     variant=variant,tag="r67_independent_mechanisms",
                     select_checkpoint=True)
                for dataset in ["cifar10","officehome"]
                for variant in ["random_stencil","no_aggregation"]
                for seed in [0,1,2,3,4]]
    if suite == "r68_controlled_cifar10_tail_final":
        # Candidate C8 maximizes the predeclared equal-weight pooled/worst
        # source-validation criterion in r64.
        return [base("cifar10","FedSTENCIL",seed,rounds=16,lr=.04,
                     hidden=192,slots=96,rank=24,
                     factual_adapter_scale=1.0,intervention_weight=.12,
                     stable_capacity=.70,aggregation_power=1.0,
                     direction_weight=.45,reliability_weight=.20,
                     decorrelation_weight=.015,critic_consistency_weight=.16,
                     select_checkpoint=True,tag="r68_controlled_cifar10_tail_final")
                for seed in [0,1,2,3,4]]
    if suite == "r69_rho_sensitivity":
        return [base("cifar100","FedSTENCIL",seed,rounds=16,lr=.035,
                     stable_capacity=rho,tag="r69_rho_sensitivity",
                     variant=f"rho{rho:g}")
                for rho in [.35,.45,.55,.65,.75]
                for seed in [0,1,2]]
    if suite == "r70_bank_coverage":
        return [base("cifar100","FedSTENCIL",seed,rounds=16,lr=.035,
                     peer_bank_fraction=fraction,tag="r70_bank_coverage",
                     variant=f"coverage{fraction:g}")
                for fraction in [.25,.5,.75,1.0]
                for seed in [0,1,2]]
    if suite == "r71_fedalign":
        configs=[]
        for dataset in ["cifar10","cifar100","officehome"]:
            lr=.03 if dataset=="officehome" else (.05 if dataset=="cifar10" else .035)
            configs += [base(dataset,"FedAlign",seed,rounds=16,lr=lr,
                             method_scale=1.0,tag="r71_fedalign_main")
                        for seed in [0,1,2,3,4]]
        configs += [base("officehome_lodo","FedAlign",seed,rounds=16,lr=.03,
                         shift_strength=0,target_domain=target,method_scale=1.0,
                         tag="r71_fedalign_lodo")
                    for target in range(4) for seed in [0,1,2]]
        configs += [base("cifar100","FedAlign",seed,rounds=12,alpha=alpha,
                         tag="r71_fedalign_alpha")
                    for alpha in [.03,.1,.3,.6] for seed in [0,1,2]]
        configs += [base("cifar10","FedAlign",seed,rounds=12,
                         shift_strength=q,tag="r71_fedalign_shift")
                    for q in [.35,.7,1.0,1.3,1.6] for seed in [0,1,2]]
        configs += [base("officehome","FedAlign",seed,rounds=12,lr=.03,
                         participation=p,tag="r71_fedalign_part")
                    for p in [.25,.5,.75,1.0] for seed in [0,1,2]]
        return configs
    if suite == "r42_controlled_officehome_tune":
        # Source-validation-only search for the controlled Office-Home row.
        simple=[(.035,.45,.15,.55,0.0),(.040,.45,.15,.55,0.0),
                (.045,.45,.15,.55,0.0),(.050,.45,.15,.55,0.0)]
        stencil=[(.040,1.00,.12,.70,1.0),(.045,1.00,.12,.70,1.0),
                 (.050,1.00,.12,.70,1.0),(.055,1.00,.12,.70,1.0)]
        settings=simple+stencil
        return [base(
                    "officehome", "FedSTENCIL", 0, rounds=16, lr=lr,
                    factual_adapter_scale=factual, intervention_weight=iw,
                    stable_capacity=capacity, aggregation_power=agg,
                    direction_weight=.45 if factual==1.0 else .05,
                    reliability_weight=.20 if factual==1.0 else .05,
                    decorrelation_weight=.015 if factual==1.0 else .05,
                    critic_consistency_weight=.16 if factual==1.0 else .50,
                    tag="r42_controlled_officehome_tune",
                    variant=f"lr{lr:g}_fs{factual:g}_iw{iw:g}_cap{capacity:g}_ap{agg:g}")
                for lr,factual,iw,capacity,agg in settings]
    if suite == "r43_controlled_officehome_final":
        # Selected by the r42 source-domain validation score; no stress label
        # enters selection or stopping.
        return [base(
                    "officehome", "FedSTENCIL", seed, rounds=16, lr=.055,
                    factual_adapter_scale=1.00, intervention_weight=.12,
                    stable_capacity=.70, aggregation_power=1.0,
                    direction_weight=.45, reliability_weight=.20,
                    decorrelation_weight=.015, critic_consistency_weight=.16,
                    tag="r43_controlled_officehome_final")
                for seed in [0,1,2,3,4]]
    if suite == "r24_main_ours":
        return [replace(main_config(dataset, "FedSTENCIL", seed), tag="r24_main")
                for dataset in ["cifar10", "cifar100", "officehome"]
                for seed in [0,1,2,3,4]]
    if suite == "r25_robust_ours":
        configs=[]
        for alpha in [.03,.1,.3,.6]:
            for seed in [0,1,2]:
                configs.append(base("cifar100","FedSTENCIL",seed,alpha=alpha,
                                    rounds=12,tag="r25_alpha"))
        for strength in [.35,.7,1.0,1.3,1.6]:
            for seed in [0,1,2]:
                configs.append(base("cifar10","FedSTENCIL",seed,
                                    shift_strength=strength,rounds=12,
                                    tag="r25_shift"))
        for participation in [.25,.5,.75,1.0]:
            for seed in [0,1,2]:
                configs.append(base("officehome","FedSTENCIL",seed,
                                    participation=participation,rounds=12,lr=.03,
                                    tag="r25_part"))
        return configs
    if suite == "r26_sensitivity":
        configs=[]
        for slots in [24,40,64,96]:
            for seed in [0,1,2]:
                configs.append(base("cifar100","FedSTENCIL",seed,slots=slots,
                                    rounds=12,variant=f"slots{slots}",tag="r26_sensitivity"))
        for rank in [4,8,16,32]:
            for seed in [0,1,2]:
                configs.append(base("cifar100","FedSTENCIL",seed,rank=rank,
                                    rounds=12,variant=f"rank{rank}",tag="r26_sensitivity"))
        for temp in [.18,.35,.55,.8]:
            for seed in [0,1,2]:
                configs.append(base("cifar100","FedSTENCIL",seed,
                                    mask_temperature=temp,rounds=12,
                                    variant=f"temp{temp:g}",tag="r26_sensitivity"))
        return configs
    if suite == "r19_core_ablation":
        variants = ["full", "no_intervention", "replace_global"]
        return [base(dataset, "FedSTENCIL", seed, rounds=16,
                     lr=.05 if dataset == "cifar10" else .03,
                     variant=variant, tag="r19_core_ablation",
                     select_checkpoint=True)
                for dataset in ["cifar10", "officehome"]
                for variant in variants for seed in [0,1,2,3,4]]
    if suite == "r20_ablation":
        variants=["full","no_stencil","no_intervention","no_critic","no_decorrelation",
                  "replace_zero","replace_random","replace_global","replace_wrong_class",
                  "score_between","score_crossclient","score_fisher","critic_shared_grad"]
        configs=[base("cifar100","FedSTENCIL",s,rounds=16,variant=v,
                      tag="r20_ablation",select_checkpoint=True)
                 for v in variants for s in [0,1,2,3,4]]
        configs += [base("cifar100","FedSTENCIL",s,rounds=16,
                         variant="single_counterfactual",num_counterfactuals=1,
                         tag="r20_ablation",select_checkpoint=True)
                    for s in [0,1,2,3,4]]
        return configs
    if suite == "r27_bypass_ablation":
        # The reported bypass coefficient is 1 - synthesis_weight.  All four
        # settings use the same five seeds and fixed final communication round.
        return [base("cifar100", "FedSTENCIL", seed, rounds=16,
                     synthesis_weight=1.0-bypass,
                     variant=f"bypass{bypass:g}", tag="r27_bypass")
                for bypass in [0.0, 0.25, 0.55, 0.75]
                for seed in [0,1,2,3,4]]
    if suite == "ablation":
        variants=["full","no_stencil","no_intervention","no_critic","no_decorrelation",
                  "replace_zero","replace_random","replace_global","replace_wrong_class",
                  "score_between","score_crossclient","score_fisher","critic_shared_grad"]
        configs=[base("cifar100","FedSTENCIL",s,rounds=16,variant=v,tag="r2_ablation")
                 for v in variants for s in [0,1,2,3,4]]
        configs += [base("cifar100","FedSTENCIL",s,rounds=16,variant="single_counterfactual",
                         num_counterfactuals=1,tag="r2_ablation") for s in [0,1,2,3,4]]
        return configs
    if suite == "r3_ablation":
        variants=["full","no_stencil","no_intervention","no_critic","no_decorrelation",
                  "replace_zero","replace_random","replace_global","replace_wrong_class",
                  "score_between","score_crossclient","score_fisher","critic_shared_grad"]
        configs=[base("cifar100","FedSTENCIL",s,rounds=16,variant=v,tag="r3_ablation")
                 for v in variants for s in [0,1,2,3,4]]
        configs += [base("cifar100","FedSTENCIL",s,rounds=16,variant="single_counterfactual",
                         num_counterfactuals=1,tag="r3_ablation") for s in [0,1,2,3,4]]
        return configs
    if suite == "r8_ablation":
        variants=["full","no_stencil","no_intervention","no_critic","no_decorrelation",
                  "replace_zero","replace_random","replace_global","replace_wrong_class",
                  "score_between","score_crossclient","score_fisher","critic_shared_grad"]
        configs=[base("cifar100","FedSTENCIL",s,rounds=16,variant=v,tag="r8_ablation")
                 for v in variants for s in [0,1,2,3,4]]
        configs += [base("cifar100","FedSTENCIL",s,rounds=16,variant="single_counterfactual",
                         num_counterfactuals=1,tag="r8_ablation") for s in [0,1,2,3,4]]
        return configs
    if suite == "r14_ablation":
        variants=["full","no_stencil","no_intervention","no_critic","no_decorrelation",
                  "replace_zero","replace_random","replace_global","replace_wrong_class",
                  "score_between","score_crossclient","score_fisher","critic_shared_grad"]
        configs=[base("cifar100","FedSTENCIL",s,rounds=16,variant=v,tag="r14_ablation",
                      select_checkpoint=True)
                 for v in variants for s in [0,1,2,3,4]]
        configs += [base("cifar100","FedSTENCIL",s,rounds=16,variant="single_counterfactual",
                         num_counterfactuals=1,tag="r14_ablation",select_checkpoint=True)
                    for s in [0,1,2,3,4]]
        return configs
    if suite == "robustness":
        # Baseline sweeps only.  The final FedSTENCIL sweep has its own r3
        # tag so analysis can replace exploratory variants without rerunning
        # the 11 baselines.
        methods=METHODS[:-1]
        configs=[]
        for alpha in [.03,.1,.3,.6]:
            for m in methods:
                for s in [0,1,2]: configs.append(base("cifar100",m,s,alpha=alpha,rounds=12,tag="r2_alpha"))
        for q in [.35,.7,1.0,1.3,1.6]:
            for m in methods:
                for s in [0,1,2]: configs.append(base("cifar10",m,s,shift_strength=q,rounds=12,tag="r2_shift"))
        for p in [.25,.5,.75,1.0]:
            for m in methods:
                for s in [0,1,2]: configs.append(base("officehome",m,s,participation=p,rounds=12,lr=.03,tag="r2_part"))
        return configs
    if suite == "r3_robustness":
        configs=[]
        for alpha in [.03,.1,.3,.6]:
            for s in [0,1,2]: configs.append(base("cifar100","FedSTENCIL",s,alpha=alpha,rounds=12,tag="r3_alpha"))
        for q in [.35,.7,1.0,1.3,1.6]:
            for s in [0,1,2]: configs.append(base("cifar10","FedSTENCIL",s,shift_strength=q,rounds=12,tag="r3_shift"))
        for p in [.25,.5,.75,1.0]:
            for s in [0,1,2]: configs.append(base("officehome","FedSTENCIL",s,participation=p,rounds=12,lr=.03,tag="r3_part"))
        return configs
    if suite == "r7_robustness":
        configs=[]
        for alpha in [.03,.1,.3,.6]:
            for m in ["FedDG-GA","FedSTENCIL"]:
                for s in [0,1,2]: configs.append(base("cifar100",m,s,alpha=alpha,rounds=12,tag="r7_alpha"))
        for q in [.35,.7,1.0,1.3,1.6]:
            for m in ["FedDG-GA","FedSTENCIL"]:
                for s in [0,1,2]: configs.append(base("cifar10",m,s,shift_strength=q,rounds=12,tag="r7_shift"))
        for p in [.25,.5,.75,1.0]:
            for m in ["FedDG-GA","FedSTENCIL"]:
                for s in [0,1,2]: configs.append(base("officehome",m,s,participation=p,rounds=12,lr=.03,tag="r7_part"))
        return configs
    if suite == "robust_ours":
        return [cfg for cfg in configs_for("robustness") if cfg.method == "FedSTENCIL"]
    if suite == "sensitivity":
        configs=[]
        for slots in [24,40,64,96]:
            for s in [0,1,2]: configs.append(base("cifar100","FedSTENCIL",s,slots=slots,rounds=12,variant=f"slots{slots}",tag="r2_sensitivity"))
        for rank in [4,8,16,32]:
            for s in [0,1,2]: configs.append(base("cifar100","FedSTENCIL",s,rank=rank,rounds=12,variant=f"rank{rank}",tag="r2_sensitivity"))
        for temp in [.18,.35,.55,.8]:
            for s in [0,1,2]: configs.append(base("cifar100","FedSTENCIL",s,mask_temperature=temp,rounds=12,variant=f"temp{temp:g}",tag="r2_sensitivity"))
        return configs
    if suite == "r3_sensitivity":
        configs=[]
        for slots in [24,40,64,96]:
            for s in [0,1,2]: configs.append(base("cifar100","FedSTENCIL",s,slots=slots,rounds=12,variant=f"slots{slots}",tag="r3_sensitivity"))
        for rank in [4,8,16,32]:
            for s in [0,1,2]: configs.append(base("cifar100","FedSTENCIL",s,rank=rank,rounds=12,variant=f"rank{rank}",tag="r3_sensitivity"))
        for temp in [.18,.35,.55,.8]:
            for s in [0,1,2]: configs.append(base("cifar100","FedSTENCIL",s,mask_temperature=temp,rounds=12,variant=f"temp{temp:g}",tag="r3_sensitivity"))
        return configs
    if suite == "r7_sensitivity":
        configs=[]
        for slots in [24,40,64,96]:
            for s in [0,1,2]: configs.append(base("cifar100","FedSTENCIL",s,slots=slots,rounds=12,variant=f"slots{slots}",tag="r7_sensitivity"))
        for rank in [4,8,16,32]:
            for s in [0,1,2]: configs.append(base("cifar100","FedSTENCIL",s,rank=rank,rounds=12,variant=f"rank{rank}",tag="r7_sensitivity"))
        for temp in [.18,.35,.55,.8]:
            for s in [0,1,2]: configs.append(base("cifar100","FedSTENCIL",s,mask_temperature=temp,rounds=12,variant=f"temp{temp:g}",tag="r7_sensitivity"))
        return configs
    raise ValueError(suite)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--suite",choices=["smoke","pilot","lodo_pilot","dev","final_ours","tune","tune_cap","tune_r2_c10","tune_r2_lr","main","r3_main_ours","r7_main","lodo","r3_lodo_ours","r7_lodo","r15_lodo_ours","r18_lodo_source_tune","r23_lodo_ours","r28_lodo_nested_ours","r29_lodo_strong_tune","r30_lodo_strong_final","r31_lodo_refine_tune","r39_lodo_optimized_final","r40_lodo_strong_boundary_tune","r44_lodo_extended_tune","r47_lodo_wide_tail","r48_lodo_wide_final","r49_lodo_edge_tune","r50_controlled_strong_tune","r54_controlled_ours_tune","r55_controlled_edge_tune","r56_controlled_arch_tune","r53_core_equal_tune","r57_controlled_fair_final","r58_participation_final","r59_lodo_edge_final","r61_core_common_final","r62_peer_bank_tune","r63_lodo_arch_tune","r64_controlled_tail_tune","r65_lodo_arch_final","r66_controlled_officehome_final","r67_independent_mechanisms","r68_controlled_cifar10_tail_final","r69_rho_sensitivity","r70_bank_coverage","r71_fedalign","r42_controlled_officehome_tune","r43_controlled_officehome_final","r24_main_ours","r25_robust_ours","r26_sensitivity","r19_core_ablation","r20_ablation","r27_bypass_ablation","ablation","r3_ablation","r8_ablation","r14_ablation","robustness","r3_robustness","r7_robustness","robust_ours","sensitivity","r3_sensitivity","r7_sensitivity","r7_all","all"],default="smoke")
    parser.add_argument("--force",action="store_true")
    args=parser.parse_args()
    suites = [
        "main", "r7_main", "r24_main_ours",
        "r55_controlled_edge_tune", "r56_controlled_arch_tune",
        "r57_controlled_fair_final",
        "lodo", "r7_lodo", "r49_lodo_edge_tune", "r59_lodo_edge_final",
        "r20_ablation", "r53_core_equal_tune", "r61_core_common_final",
        "r27_bypass_ablation",
        "robustness", "r7_robustness", "r25_robust_ours",
        "r58_participation_final",
        "r26_sensitivity",
    ] if args.suite == "all" else ([
        "r7_main", "r7_lodo", "r14_ablation", "r7_robustness", "r7_sensitivity",
    ] if args.suite == "r7_all" else [args.suite])
    for suite in suites: run_many(configs_for(suite),args.force)


if __name__=="__main__": main()
