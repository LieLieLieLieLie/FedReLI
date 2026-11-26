"""Export paper tables directly from recorded configurations and GPU audits."""
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
MODELS=ROOT/'results/models'
TABLES=ROOT/'results/tables'
PAPER=ROOT.parent/'paper/CVPR/tables'

def records(pattern):
    return [json.loads(p.read_text(encoding='utf-8')) for p in sorted(MODELS.glob(pattern))]

def tex(name, text):
    for dest in [TABLES,PAPER]:
        (dest/(name+'.tex')).write_text(text,encoding='utf-8')

def pm(values,scale=1,places=2):
    a=np.array(values)*scale
    return f'{a.mean():.{places}f}$\\pm${a.std(ddof=1):.{places}f}'

def parameters():
    cohorts=[records(p)[0] for p in ['r68_controlled*_s0_*.json',
             'r24_main_cifar100*_s0_*.json','r66_controlled*_s0_*.json',
             'r65_lodo*_s0_*_d0.json']]
    params=[(r'$\lambda_A$','direction_weight'),(r'$\lambda_R$','reliability_weight'),
            (r'$\tau$','mask_temperature'),(r'$\beta$','mask_ema'),
            (r'$\lambda_{\rm sem}$','counterfactual_consistency_weight'),
            (r'$\gamma$','counterfactual_temperature'),(r'$\lambda_{\rm cf}$','intervention_weight'),
            (r'$\lambda_q$','critic_weight'),(r'$\lambda_{\rm rec}$','reconstruction_weight'),
            (r'$\lambda_{\rm dec}$','decorrelation_weight'),(r'$\lambda_d$','critic_consistency_weight'),
            ('$L$','num_counterfactuals'),(r'$\kappa$','peer_std_scale'),
            (r'$\alpha_f$','factual_adapter_scale'),(r'$\rho$','stable_capacity'),
            ('$p$ (sample-count power)','aggregation_power'),
            (r'$\lambda_g$','reliability_aggregation_strength')]
    rows=[r'\begin{tabular}{lcccc}',r'\toprule',
          r'Parameter & CIFAR-10 & CIFAR-100 & Office-Home & Natural LODO \\',r'\midrule']
    for label,key in params:
        vals=[r['config'][key] for r in cohorts]
        strings=[f'{v:g}' for v in vals]
        if key=='stable_capacity': strings[-1]='.70 / .75'
        rows.append(label+' & '+' & '.join(strings)+r' \\')
    rows += [r'\midrule',r'\multicolumn{5}{l}{Shared: $\lambda_h=.55$, gate floor $.25$, $\epsilon=10^{-5}$, $m_0=\mathbf1$.} \\',
             r'\multicolumn{5}{l}{SGD: momentum $.9$, weight decay $3\!\times\!10^{-4}$, gradient clip $5$.} \\',
             r'\multicolumn{5}{l}{12 clients; batch 128; 1 local epoch; 16 rounds; participation $.5$.} \\',
             r'\bottomrule',r'\end{tabular}']
    tex('complete_hyperparameters','\n'.join(rows))
    selected=[]
    for i,r in enumerate(cohorts[:3]):
        c=r['config']; selected.append([['CIFAR-10','CIFAR-100','Office-Home'][i],c])
    for d in range(4):
        selected.append(['LODO '+['Art','Clipart','Product','Real World'][d],records(f'r65_lodo*_s0_*_d{d}.json')[0]['config']])
    selected.append(['Common control',records('r61_core_common_final_cifar10*_s0_*.json')[0]['config']])
    rows=[r'\begin{tabular}{lccccc}',r'\toprule',r'Protocol & $H$ & $K$ & $r$ & $\eta$ & Endpoint \\',r'\midrule']
    for label,c in selected:
        endpoint='Source' if c['select_checkpoint'] else 'Round 16'
        rows.append(f'{label} & {c["hidden"]} & {c["slots"]} & {c["rank"]} & {c["lr"]:g} & {endpoint}'+r' \\')
    rows += [r'\bottomrule',r'\end{tabular}']
    tex('selected_protocols','\n'.join(rows))
    grids=[]
    for pattern in ['r63_lodo_arch_tune_*.json','r64_controlled_tail_tune_*.json']:
        grids+=records(pattern)
    (MODELS/'review_configuration_manifest.json').write_text(json.dumps({
        'selected':{label:c for label,c in selected},'source_search':[r['config'] for r in grids]},indent=2),encoding='utf-8')
    rows=[r'\begin{tabular}{llrrrrrrrr}',r'\toprule',
          r'Grid & ID & $\eta$ & $H/K/r$ & $\alpha_f$ & $\lambda_{\rm cf}$ & $\rho$ & $p$ & $\lambda_A$ & $\lambda_d$ \\',r'\midrule']
    for dataset,label in [('cifar10','C10'),('officehome','OH'),('officehome_lodo','LODO')]:
        subset=[r for r in grids if r['config']['dataset']==dataset and r['config']['target_domain'] in [-1,0]]
        subset.sort(key=lambda r:int(r['config']['variant'][1:]))
        for r in subset:
            c=r['config']; eta=f'{c["lr"]:g}' if dataset!='officehome_lodo' else f'${c["lr"]/.16:g}b_d$'
            rows.append(f'{label} & {c["variant"].upper()} & {eta} & {c["hidden"]}/{c["slots"]}/{c["rank"]} & {c["factual_adapter_scale"]:g} & {c["intervention_weight"]:g} & {c["stable_capacity"]:g} & {c["aggregation_power"]:g} & {c["direction_weight"]:g} & {c["critic_consistency_weight"]:g}'+r' \\')
    rows += [r'\bottomrule',r'\end{tabular}']
    tex('joint_search_grid','\n'.join(rows))

def audits():
    data=records('r72_alignment_*.json')
    sparse_data=records('r73_sparse_peer_*.json')
    if len(data)!=36 or len(sparse_data)!=24:
        raise RuntimeError(f'Expected 36 alignment and 24 sparse-peer runs, got {len(data)} and {len(sparse_data)}.')
    if any(r['device']!='cuda' for r in data+sparse_data):
        raise RuntimeError('Audit inputs must be GPU runs.')
    cohorts=[('cifar10',-1,'CIFAR-10'),('cifar100',-1,'CIFAR-100'),('officehome',-1,'Office-Home'),('officehome_lodo',0,'LODO Art')]
    rows=[r'\begin{tabular}{lcccccc}',r'\toprule',
        r'Dataset & Cosine$\uparrow$ & 5th pct.$\uparrow$ & CKA$\uparrow$ & Moment error$\downarrow$ & Mask MAE$\downarrow$ & IoU$\uparrow$ \\',r'\midrule']
    summary={}
    for dataset,target,label in cohorts:
        full=[r for r in data if r['config']['dataset']==dataset and r['config']['target_domain']==target and r['config']['variant']=='full']
        if len(full)!=3: continue
        metrics=['coordinate_cos_mean','coordinate_cos_p05','linear_cka','moment_relative_l2','stencil_mae','support_iou']
        means={k:[np.mean([a[k] for a in r['coordinate_audit']]) for r in full] for k in metrics}
        summary[label]=means
        rows.append(label+' & '+' & '.join(pm(means[k],places=3) for k in metrics)+r' \\')
    rows += [r'\bottomrule',r'\end{tabular}']
    tex('coordinate_alignment','\n'.join(rows))
    rows=[r'\begin{tabular}{lccc}',r'\toprule',r'Dataset & Local moments & Common-map moments & Frozen analysis \\',r'\midrule']
    for dataset,target,label in cohorts:
        cells=[]
        mean_values=[]
        for variant in ['full','common_statistics','freeze_analysis']:
            rr=[r for r in data if r['config']['dataset']==dataset and r['config']['target_domain']==target and r['config']['variant']==variant]
            cells.append(pm([r['final']['stress_accuracy'] for r in rr],100) if len(rr)==3 else '--')
            mean_values.append(np.mean([r['final']['stress_accuracy'] for r in rr]) if len(rr)==3 else -np.inf)
        if np.isfinite(mean_values).all():
            shown=[round(v*100,2) for v in mean_values]
            levels=sorted(set(shown),reverse=True)
            for index,value in enumerate(shown):
                if levels.index(value)==0: cells[index]=r'\textbf{'+cells[index]+'}'
                elif levels.index(value)==1: cells[index]=r'\underline{'+cells[index]+'}'
        rows.append(label+' & '+' & '.join(cells)+r' \\')
    rows += [r'\bottomrule',r'\end{tabular}']
    tex('alignment_controls','\n'.join(rows))
    sparse=sparse_data+[r for r in data if r['config']['dataset']=='cifar100']
    rows=[r'\begin{tabular}{cccccc}',r'\toprule',r'$\alpha$ & Participation & Fallback (\%) & Full & Global mean & No intervention \\',r'\midrule']
    for alpha,part in [(.03,.25),(.1,.5),(.6,1.)]:
        rr=[r for r in sparse if r['config']['alpha']==alpha and r['config']['participation']==part]
        full=[r for r in rr if r['config']['variant']=='full']
        rate=pm([r['peer_audit']['fallback_samples']/max(1,r['peer_audit']['samples']) for r in full],100,3) if len(full)==3 else '--'
        cells=[]
        mean_values=[]
        for variant in ['full','replace_global','no_intervention']:
            v=[r for r in rr if r['config']['variant']==variant]
            cells.append(pm([r['final']['stress_accuracy'] for r in v],100) if len(v)==3 else '--')
            mean_values.append(np.mean([r['final']['stress_accuracy'] for r in v]) if len(v)==3 else -np.inf)
        if np.isfinite(mean_values).all():
            shown=[round(v*100,2) for v in mean_values]
            levels=sorted(set(shown),reverse=True)
            for index,value in enumerate(shown):
                if levels.index(value)==0: cells[index]=r'\textbf{'+cells[index]+'}'
                elif levels.index(value)==1: cells[index]=r'\underline{'+cells[index]+'}'
        rows.append(f'{alpha:g} & {part:g} & {rate} & '+' & '.join(cells)+r' \\')
    rows += [r'\bottomrule',r'\end{tabular}']
    tex('sparse_peer_fallback','\n'.join(rows))
    (MODELS/'review_alignment_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    parameters()
    audits()
