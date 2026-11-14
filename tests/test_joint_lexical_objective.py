import sys
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from brainncm.joint_lexical_objective import PairedWordHead,make_targets,paired_presence_loss,training_step,LocalGateRun

def test_common_words_are_supervised_separately_and_dropped_rows_are_excluded():
    labels=make_targets(['The door opened','A door'],['chair','door','opened'],['a','door','opened','the'])
    assert labels.tolist()==[[0,1,1,0,1,1,1],[0,1,0,1,1,0,0]]
    logits=torch.zeros_like(labels,requires_grad=True)
    total,strict,allword=paired_presence_loss(logits,labels,torch.tensor([True,False]),3,.1)
    assert torch.allclose(total,.2*strict+.1*allword)
    total.backward();assert logits.grad[0,:3].abs().sum()>0 and logits.grad[0,3:].abs().sum()>0
    assert logits.grad[1].abs().sum()==0

def test_auxiliary_initialization_and_state_are_paired_and_rng_independent():
    torch.manual_seed(789);before=torch.get_rng_state();a=PairedWordHead(3);b=PairedWordHead(3,5)
    assert torch.equal(torch.get_rng_state(),before)
    assert torch.equal(a.strict_head.weight,b.strict_head.weight)
    restored=PairedWordHead(3,5);restored.load_state_dict(b.state_dict())
    prefix=torch.randn(2,16,384);assert torch.equal(b(prefix),restored(prefix))

def test_capacity_update_covers_all32_rows_in_small_microbatches_with_gradients():
    class Conformer(nn.Module):
        def __init__(self):super().__init__();self.linear=nn.Linear(6,8);self.seen=[]
        def forward(self,x,**kwargs):self.seen.extend(x[:,0].tolist());return self.linear(x)
    class Bridge(nn.Module):
        def __init__(self):super().__init__();self.linear=nn.Linear(8,384)
        def forward(self,x,dropout_mask):
            p=self.linear(x).unsqueeze(1).expand(-1,16,-1)
            return p,torch.zeros(len(x),16,dtype=torch.bool)
    c=Conformer();b=Bridge();net=nn.Linear(384,4);head=PairedWordHead(3,4)
    signals=torch.randn(32,6);signals[:,0]=torch.arange(32)
    codes=torch.randint(0,4,(32,2));targets=torch.zeros(32,7);targets[:,0]=1;targets[:,3]=1
    def forward(net,inputs,prefix,mask):return net(prefix.mean(1)).unsqueeze(1).expand(-1,2,-1)
    def inputs_from_codes(vq,codes,net):return torch.zeros(len(codes),2,1),codes
    values=training_step(conformer=c,net=net,bridge=b,head=head,signals=signals,target_ada=torch.randn(32,8),positions=torch.arange(32),lengths=[1]*32,
        train_codes=codes,targets=targets,domain_ids=torch.zeros(32,dtype=torch.long),condition=lambda p,ids:p,tk=SimpleNamespace(vqvae=None),
        optimizer_spec={'condition_dropout':0.,'semantic_cosine_weight':3.,'semantic_contrastive_weight':2.,'contrastive_temperature':.07},
        objective={'all_word_weight':.1,'margin_weight':.1},inputs_from_codes=inputs_from_codes,forward=forward,
        contrastive=lambda p,t,temp:(p-t).square().mean(),device=torch.device('cpu'))
    assert c.seen==list(range(32)) and all(torch.isfinite(v) for v in values)
    for module in [c,b,net,head.strict_head,head.all_head]:
        assert sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None)>0
    assert head.last_losses['train/meg_margin']>=0

def test_runtime_removes_fitted_initialization_and_gate_publication():
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    from run_joint_lexical import build_source
    source=build_source()
    assert 'saved_parent' not in source and 'ncm034_epoch20' not in source
    assert 'run = LocalGateRun()' in source and 'all_word_vocabulary' in source
    gate=LocalGateRun();assert gate.summary=={}
    try:gate.log({'epoch':1})
    except ValueError:pass
    else:raise AssertionError('A gate published a trajectory')

def test_reporting_retains_both_f1s_for_every_control():
    from brainncm.joint_lexical_objective import paired_validation_epoch_row
    from brainncm.wandb_validation_contract import CONTROLS
    refs=['The door opened']*400
    panel={'targets':refs,'outputs':{c:(refs if c=='matched' else ['The chair']*400) for c in CONTROLS}}
    row=paired_validation_epoch_row(epoch=1,optimizer_update=100,validation400=panel)
    assert row['validation400/f1_all_words']==1. and row['validation400/f1_content']==1.
    for c in CONTROLS:
        assert 'validation400/f1_all_words_'+c in row
        if c!='matched':
            assert row['validation400/f1_all_words_uplift_vs_'+c]>0
            assert row['validation400/f1_content_uplift_vs_'+c]>0
