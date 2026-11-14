import pytest
import torch
from torch import nn
from brainncm.decoder_word_supervision import DecoderWordHead,forward_decoder_words,assert_target_free_queries
from brainncm.decoder_word_supervision import audit_word_route
from brainncm.content_word_auxiliary import balanced_presence_loss


class Toy(nn.Module):
    def __init__(self,leak=False):
        super().__init__();self.query_level0=True;self.use_flex_attention=False
        self.levels=[2,2];self.L=4;self.prefix_len=2
        self.transformer=nn.ModuleDict({'ln_f':nn.Identity()})
        mask=torch.full((1,1,6,6),float('-inf'));mask[...,:2,:2]=0;mask[...,2:4,:4]=0;mask[...,4:,:]=0
        if leak:mask[...,2:4,4:]=0
        self.register_buffer('attn_mask_for_masking',mask)
    def build_l0_query_input(self,batch,dtype):return torch.zeros(batch,2,3,dtype=dtype)


def toy_forward(net,inputs,prefix,mask):
    # Mimic the registered mask: first-level queries see only prefix/query states.
    queries=inputs[:,:2]+prefix.mean(1,keepdim=True)
    full=torch.cat([prefix,queries,inputs[:,2:]],1)
    return net.transformer.ln_f(full)[:,2:]


def test_head_private_rng_and_features_carry_prefix_gradient():
    torch.manual_seed(82);before=torch.get_rng_state().clone();head=DecoderWordHead(4,3)
    assert torch.equal(before,torch.get_rng_state())
    net=Toy();inputs=torch.zeros(2,4,3);prefix=torch.randn(2,2,3,requires_grad=True)
    _,features=forward_decoder_words(net,inputs,prefix,None,toy_forward)
    head(features).sum().backward()
    assert prefix.grad.norm()>0 and head.weight.grad.norm()>0
    assert len(net.transformer.ln_f._forward_hooks)==0


def test_future_codes_do_not_affect_features_and_query_codes_are_rejected():
    net=Toy();inputs=torch.zeros(1,4,3);prefix=torch.randn(1,2,3)
    _,one=forward_decoder_words(net,inputs,prefix,None,toy_forward)
    inputs[:,2:]=100
    _,two=forward_decoder_words(net,inputs,prefix,None,toy_forward)
    assert torch.equal(one,two)
    inputs[:,0]=1
    with pytest.raises(ValueError,match='learned queries'):assert_target_free_queries(net,inputs)
    with pytest.raises(ValueError,match='target codes'):assert_target_free_queries(Toy(leak=True),torch.zeros(1,4,3))


def test_hook_is_removed_if_forward_fails():
    net=Toy()
    def failed(*a):raise RuntimeError('failed')
    with pytest.raises(RuntimeError):forward_decoder_words(net,torch.zeros(1,4,3),None,None,failed)
    assert len(net.transformer.ln_f._forward_hooks)==0


@pytest.mark.parametrize('frozen',[False,True])
def test_lexical_only_gradient_reaches_encoder_through_frozen_or_trainable_ncm(frozen):
    encoder=nn.Linear(3,3);bridge=nn.Linear(3,6);net=Toy();net.core=nn.Linear(3,3)
    net.core.requires_grad_(not frozen);head=DecoderWordHead(4,3)
    prefix=bridge(encoder(torch.randn(2,3))).view(2,2,3)
    inputs=torch.zeros(2,4,3)
    def forward(net,inputs,prefix,mask):
        query=net.core(prefix.mean(1)).unsqueeze(1).expand(-1,2,-1)
        full=torch.cat([prefix,query,inputs[:,2:]],1)
        return net.transformer.ln_f(full)[:,2:]
    groups={'encoder':list(encoder.parameters()),'bridge':list(bridge.parameters()),'head':list(head.parameters())}
    if not frozen:groups['ncm']=list(net.core.parameters())
    targets=torch.tensor([[1.,0.,0.,0.],[0.,1.,0.,0.]])
    before=torch.get_rng_state().clone()
    result=audit_word_route(net,inputs,prefix,None,head,targets,torch.ones(2,dtype=torch.bool),groups,forward,balanced_presence_loss)
    assert result['target_input_invariance_passed']
    assert all(v>0 for v in result['lexical_only_gradient_norms'].values())
    assert torch.equal(before,torch.get_rng_state())
    _,features=forward_decoder_words(net,inputs,prefix,None,forward)
    balanced_presence_loss(head(features),targets,torch.ones(2,dtype=torch.bool)).backward()
    assert encoder.weight.grad.norm()>0
    assert (net.core.weight.grad is None)==frozen
