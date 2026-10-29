"""MEG-only memory resampling and gated NCM cross-attention.

The free-generation interface accepts only predicted MEG memory and the null
prefix. References, semantic targets, and target VQ labels are not accepted.
"""
import contextlib
import math
import torch
from torch import nn


class ConformerCapture:
    """Observe existing pooling inputs/outputs without changing MEG2SEM source."""
    def __init__(self,encoder):
        self.sequence=self.pooled=self.mask=None
        self.pre=encoder.pool_attn.register_forward_pre_hook(self.before,with_kwargs=True)
        self.post=encoder.pool_attn.register_forward_hook(self.after)

    def before(self,module,args,kwargs):
        self.sequence=args[1]
        self.mask=kwargs.get('key_padding_mask')
        if self.mask is None or self.mask.all(1).any():
            raise ValueError('temporal memory requires a nonempty true-length mask')

    def after(self,module,args,output):
        self.pooled=output[0]

    def take(self):
        values=self.sequence,self.pooled,self.mask
        if any(v is None for v in values):raise RuntimeError('pooling capture incomplete')
        self.sequence=self.pooled=self.mask=None
        return values


class ResampleLayer(nn.Module):
    def __init__(self,dim=256):
        super().__init__()
        self.qnorm=nn.LayerNorm(dim);self.knorm=nn.LayerNorm(dim)
        self.attn=nn.MultiheadAttention(dim,8,dropout=0,batch_first=True)
        self.norm=nn.LayerNorm(dim)
        self.ff=nn.Sequential(nn.Linear(dim,dim*4),nn.GELU(),nn.Linear(dim*4,dim))

    def forward(self,q,source,mask):
        keys=self.knorm(source)
        q=q+self.attn(self.qnorm(q),keys,keys,key_padding_mask=mask,need_weights=False)[0]
        return q+self.ff(self.norm(q))


class MEGMemory(nn.Module):
    def __init__(self,null_prefix,input_dim=192,dim=256,out_dim=768,tokens=32):
        super().__init__()
        self.input_dim=input_dim
        self.project=nn.Sequential(nn.LayerNorm(input_dim),nn.Linear(input_dim,dim))
        self.queries=nn.Parameter(torch.randn(1,tokens,dim)*.02)
        self.layers=nn.ModuleList([ResampleLayer(dim) for _ in range(2)])
        self.output=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,out_dim))
        self.null_memory=nn.Parameter(torch.randn(1,tokens,out_dim)*.02)
        self.null_prefix=nn.Parameter(null_prefix.detach().clone())

    def forward(self,sequence,pooled,mask,mode):
        if mode not in ('temporal','pooled'):raise ValueError(mode)
        if sequence.ndim!=3 or mask.shape!=sequence.shape[:2]:raise ValueError('memory shape/mask mismatch')
        if mask.all(1).any():raise ValueError('empty MEG memory')
        source=sequence if mode=='temporal' else pooled
        if mode=='pooled':mask=torch.zeros(source.shape[:2],dtype=torch.bool,device=source.device)
        # Relative position within the MEG window, never acquisition timestamps.
        positions=torch.arange(source.shape[1],device=source.device,dtype=source.dtype)[:,None]
        rates=torch.exp(torch.arange(0,self.input_dim,2,device=source.device,dtype=source.dtype)*(-math.log(10000)/self.input_dim))
        pe=source.new_zeros(source.shape[1],self.input_dim)
        pe[:,0::2]=torch.sin(positions*rates);pe[:,1::2]=torch.cos(positions*rates)
        source=self.project(source+pe[None])
        q=self.queries.expand(source.shape[0],-1,-1)
        for layer in self.layers:q=layer(q,source,mask)
        return self.output(q)

    def condition(self,memory,dropout_mask=None,force_null=False):
        null=self.null_memory.expand(memory.shape[0],-1,-1)
        if force_null:return null
        if dropout_mask is None:return memory
        return torch.where(dropout_mask[:,None,None],null,memory)

    def prefix(self,batch,prefix_len):
        active=self.null_prefix.expand(batch,-1,-1)
        padding=active.new_zeros(batch,prefix_len-active.shape[1],active.shape[2])
        mask=torch.ones(batch,prefix_len,dtype=torch.bool,device=active.device)
        mask[:,:active.shape[1]]=False
        return torch.cat([active,padding],1),mask


class MemoryBlock(nn.Module):
    def __init__(self,base,dim,prefix_len):
        super().__init__()
        self.base=base;self.prefix_len=prefix_len
        self.norm=nn.LayerNorm(dim)
        self.cross=nn.MultiheadAttention(dim,8,dropout=0,batch_first=True)
        self.gate=nn.Parameter(torch.tensor(.01))
        self.memory=None

    def adapter_parameters(self):
        return list(self.norm.parameters())+list(self.cross.parameters())+[self.gate]

    def forward(self,x,**kwargs):
        h=self.base(x,**kwargs)
        if self.memory is None:raise RuntimeError('missing explicit MEG/control memory')
        target=h[:,self.prefix_len:]
        delta=self.cross(self.norm(target),self.memory,self.memory,need_weights=False)[0]
        return torch.cat([h[:,:self.prefix_len],target+torch.tanh(self.gate)*delta],1)


def install_cross_attention(net,indices=(2,5,8,11)):
    wrappers=[]
    for i in indices:
        old=net.transformer.blocks[i]
        if isinstance(old,MemoryBlock):raise ValueError('cross-attention already installed')
        wrapped=MemoryBlock(old,int(net.config.n_embd),net.prefix_len).to(next(net.parameters()).device)
        net.transformer.blocks[i]=wrapped;wrappers.append(wrapped)
    return wrappers


@contextlib.contextmanager
def use_memory(wrappers,memory):
    for block in wrappers:
        if block.memory is not None:raise RuntimeError('nested memory context')
        block.memory=memory
    try:yield
    finally:
        for block in wrappers:block.memory=None
