#!/usr/bin/env python3
"""Dependency-free synthetic CPU integration check (no datasets or generation)."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'vendor/ncm')]
import numpy as np
import torch
from brainncm.soft_prefix import ADASoftPrefix
from brainncm.dataset_indicator import DatasetIndicatorPrefix,append_domain
import evaluate_dataset_indicator as evaluator

torch.set_num_threads(2)
torch.manual_seed(82)
base=ADASoftPrefix(hidden_dim=8)
rng=torch.get_rng_state().clone()
tagged=DatasetIndicatorPrefix(base)
assert torch.equal(rng,torch.get_rng_state())
ada=torch.randn(4,1536);ids=torch.tensor([0,0,1,1])
values=append_domain(ada,ids)
assert torch.equal(base(ada)[0],tagged(values)[0])
tagged(values)[0].sum().backward()
assert (tagged.dataset_bias.grad.abs().sum((1,2))>0).all()
with torch.no_grad():tagged.dataset_bias[1].fill_(.25)
assert torch.equal(tagged(values,force_null=True)[0],tagged(values,dropout_mask=torch.ones(4,dtype=torch.bool))[0])

seen=[]
def synthetic_generate(net,tk,bridge,condition,batch_size,force_null=False):
    assert torch.equal(condition[:,-1],ids.float())
    for start in range(0,len(condition),batch_size):bridge(condition[start:start+batch_size],force_null=force_null)
    seen.append(condition.clone())
    return ['Holmes']*len(condition)
evaluator.generate_batched=synthetic_generate
evaluator.teacher_forced_loss=lambda *args,**kwargs: 1.0
evaluator.derangements=lambda groups,seed:(np.asarray([3,2,1,0]),np.asarray([2,3,0,1]),'global_capacity_only')
result=evaluator.evaluate(net=None,tk=None,bridge=tagged,val_ada_cpu=values,
    val_codes_cpu=torch.zeros(4,200,dtype=torch.long),targets=['Holmes arrived']*4,
    groups=np.asarray(['a','b','c','d']),mean_ada_cpu=append_domain(ada.mean(0,keepdim=True),torch.zeros(1)),
    frequency_text='letter',train_ada_np=ada.numpy(),val_ada_np=ada.numpy(),seed=82,
    device=torch.device('cpu'),batch_size=2)
assert len(seen)==5 and len(result['outputs'])==6
assert set(result['outputs'])=={'matched','circular','shuffled','absent','mean_prediction','frequency_prior'}
print('PASS: base initialization, RNG, gradients, null/dropout, all evaluator routes and dataset identity')
