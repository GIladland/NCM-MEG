"""Training-only word supervision at target-free NCM level-zero queries."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class DecoderWordHead(nn.Module):
    def __init__(self,vocabulary_size,width,seed=10082):
        super().__init__();self.width=int(width)
        generator=torch.Generator(device='cpu').manual_seed(seed)
        self.weight=nn.Parameter(torch.empty(vocabulary_size,width).normal_(0,.02,generator=generator))
        self.bias=nn.Parameter(torch.zeros(vocabulary_size))
    def forward(self,features):
        if features.ndim!=2 or features.shape[-1]!=self.width:raise ValueError('decoder feature shape changed')
        return F.linear(features,self.weight,self.bias)


def assert_target_free_queries(net,inputs):
    if not net.query_level0 or net.use_flex_attention:raise ValueError('unsupported target-free query interface')
    l0=int(net.levels[0]);p=int(net.prefix_len)
    if not torch.equal(inputs[:,:l0],net.build_l0_query_input(len(inputs),inputs.dtype)):
        raise ValueError('level0 inputs contain more than the learned queries')
    mask=net.attn_mask_for_masking
    if (not torch.isneginf(mask[...,p:p+l0,p+l0:]).all()
            or not torch.isneginf(mask[...,:p,p:]).all()):
        raise ValueError('target codes can reach decoder word features')


def forward_decoder_words(net,inputs,prefix,pad_mask,forward):
    assert_target_free_queries(net,inputs)
    captured=[];p=int(net.prefix_len);l0=int(net.levels[0])
    def capture(module,args,output):
        if output.ndim!=3 or output.shape[1]!=p+net.L:raise ValueError('unexpected NCM stack features')
        captured.append(output[:,p:p+l0].mean(1))
    handle=net.transformer.ln_f.register_forward_hook(capture)
    try:logits=forward(net,inputs,prefix,pad_mask)
    finally:handle.remove()
    if len(captured)!=1:raise ValueError('decoder feature hook count changed')
    return logits,captured[0]


def audit_word_route(net,inputs,prefix,mask,head,targets,keep,groups,forward,loss_fn):
    """No optimizer update; verify label isolation and actual lexical gradients."""
    modes=[(module,module.training) for module in net.modules()]
    try:
        net.eval()
        _,features=forward_decoder_words(net,inputs,prefix,mask,forward)
        changed=inputs.detach().clone();l0=int(net.levels[0])
        changed[:,l0:]=torch.linspace(-3,3,changed[:,l0:].numel(),device=inputs.device,dtype=inputs.dtype).reshape_as(changed[:,l0:])
        with torch.no_grad():_,other=forward_decoder_words(net,changed,prefix.detach(),mask,forward)
        difference=float((features.detach()-other).abs().max())
        if not torch.allclose(features.detach(),other,atol=1e-6,rtol=1e-6):
            raise ValueError('future teacher labels influence word features')
        lexical=loss_fn(head(features),targets,keep)
        flat=[q for values in groups.values() for q in values]
        gradients=torch.autograd.grad(lexical,flat,retain_graph=True,allow_unused=True)
        offset=0;norms={}
        for name,parameters in groups.items():
            selected=gradients[offset:offset+len(parameters)];offset+=len(parameters)
            norm=math.sqrt(sum(float(g.detach().float().square().sum()) for g in selected if g is not None))
            if not math.isfinite(norm) or norm<=0:raise ValueError('lexical gradient absent: '+name)
            norms[name]=norm
        return {'target_input_invariance_max_abs':difference,'target_input_invariance_passed':True,
                'lexical_only_gradient_norms':norms,'optimizer_updates_performed':0}
    finally:
        for module,mode in modes:module.training=mode
