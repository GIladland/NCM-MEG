"""Preparation-only fresh O768 p05 model with 12+12 mixed prefix.

This file neither registers nor launches experiments. Scientific training needs
an independently registered, audited worker, original gates and telemetry.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .soft_prefix import ADASoftPrefix
from .direct_o768_p05_runtime import Models as BaselineModels

class EqualMixedPrefix(nn.Module):
    def __init__(self, seed=82):
        super().__init__()
        self.ordered=True; self.width=384; self.prefix_len=512
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(12000+seed)
            self.semantic=ADASoftPrefix(prefix_tokens=12,vq_dim=384,prefix_len=512)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(13000+seed)
            self.side=nn.Sequential(nn.LayerNorm(1536),nn.Linear(1536,768),nn.GELU(),nn.Linear(768,12*384))
            self.null_side=nn.Parameter(torch.randn(1,12,384)*.02)

    def forward(self,prediction,*,force_null=False,dropout_mask=None):
        if prediction.ndim!=2 or prediction.shape[1]!=3072:
            raise ValueError('Expected semantic1536 and eight temporal192 bins')
        if dropout_mask is not None and dropout_mask.shape!=(len(prediction),):
            raise ValueError('Invalid row dropout mask')
        semantic,_=self.semantic(prediction[:,:1536],force_null=force_null,dropout_mask=dropout_mask)
        side=self.side(prediction[:,1536:]).reshape(-1,12,384)
        null=self.null_side.expand(len(prediction),-1,-1).to(side.dtype)
        if force_null:side=null
        elif dropout_mask is not None:side=torch.where(dropout_mask[:,None,None],null,side)
        active=torch.cat((semantic[:,:12],side),dim=1)
        prefix=F.pad(active,(0,0,0,488))
        mask=torch.arange(512,device=prediction.device)[None]>=24
        return prefix,mask.expand(len(prediction),-1)

class Models(BaselineModels):
    """Reference O768 encoder and generator with a fresh 12/12 bridge."""
    def __init__(self,family,seed,root,vocabulary,device):
        if family!='O768_EQUAL12_CC05_NOAUX':raise ValueError('Incorrect preparation family')
        super().__init__('O768_CC05_NOAUX',seed,root,vocabulary,device)
        self.family=family
        self.bridge=EqualMixedPrefix(seed).to(device)
        if self.head is not None:raise ValueError('Unexpected old content auxiliary')
        self.groups={'conformer':list(self.encoder.parameters()),'bridge':list(self.bridge.parameters()),'decoder':list(self.decoder.parameters())}
        ids=[id(p) for ps in self.groups.values() for p in ps]
        if len(ids)!=len(set(ids)):raise ValueError('Overlapping trainable parameters')
        self.modules=[self.encoder,self.bridge,self.decoder]
