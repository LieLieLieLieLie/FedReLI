from pathlib import Path

import torch
import torch.nn.functional as F

from fedstencil.data import _shortcut_group, load_federated_data
from fedstencil.model import StencilAdapter
from fedstencil.trainer import ExperimentConfig, _make_nuisance_bank, _update_stencil


root=Path(__file__).resolve().parents[1]
data=load_federated_data(root/"data","cifar10",6,.2,1.0,7)
assert len(data.clients)==6
model=StencilAdapter(data.input_dim,data.num_classes,hidden=64,slots=24,rank=8)
x=next(iter(data.clients.values())).train_x[:11]
logits,aux=model(x)
assert logits.shape==(11,data.num_classes)
assert aux["code"].shape==(11,24)
assert torch.isfinite(logits).all()
model.set_stability(torch.linspace(.05,.95,24))
cf=torch.zeros_like(aux["code"])
cf_logits,_=model(x,personalized=False,counterfactual=cf)
assert torch.isfinite(cf_logits).all()
shared=model.shared_state()
assert not any(k.startswith(model.private_prefixes) for k in shared)
stats=[(torch.ones(10,24),.25*torch.ones(10,24),torch.ones(10)),
       (2*torch.ones(10,24),.50*torch.ones(10,24),torch.ones(10))]
bank=_make_nuisance_bank(stats,[2,5],model.stability)
assert set(bank)=={2,5} and bank[2][0].shape==(10,24)

# The held-out CIFAR-10 map must be a true permutation, not the previous
# many-to-one mapping induced by multiplication by five modulo ten.
mapped=_shortcut_group(torch.arange(10).numpy(),0,10,True)
assert len(set(mapped.tolist()))==10

# Critic-only supervision cannot update the shared dictionary unless the
# explicit gradient-flow ablation is enabled.
model.zero_grad(set_to_none=True)
_,aux=model(x,personalized=False,critic_shared_grad=False)
F.cross_entropy(aux["supervisor_logits"],torch.zeros(len(x),dtype=torch.long)).backward()
assert model.dictionary.weight.grad is None or model.dictionary.weight.grad.abs().max()==0
assert model.private_adapter.up.weight.grad is not None
model.zero_grad(set_to_none=True)
with torch.no_grad(): model.private_adapter.up.weight.fill_(.01)
_,aux=model(x,personalized=False,critic_shared_grad=True)
F.cross_entropy(aux["supervisor_logits"],torch.zeros(len(x),dtype=torch.long)).backward()
assert model.dictionary.weight.grad is not None and model.dictionary.weight.grad.abs().sum()>0

# The implemented soft stencil is finite and bounded. Evidence is smoothed
# in score space before the capacity-boundary midpoint and sigmoid.
cfg=ExperimentConfig(slots=24,mask_temperature=.35,mask_ema=.65)
mask, score_ema=_update_stencil(stats,torch.full((24,),.5),cfg)
assert torch.isfinite(mask).all() and torch.all((mask>0)&(mask<1))
assert torch.isfinite(score_ema).all() and score_ema.shape==mask.shape
print("FedSTENCIL invariants: PASS")
