import copy
import unittest
import torch
from torch import nn
from brainncm.temporal_memory import MEGMemory,MemoryBlock,use_memory,ConformerCapture


class Base(nn.Module):
    def forward(self,x,**kwargs):return x


class TemporalMemoryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(82);torch.set_num_threads(2)

    def test_padding_cannot_change_memory(self):
        model=MEGMemory(torch.zeros(1,2,4),input_dim=8,dim=16,out_dim=8,tokens=4).eval()
        x=torch.randn(2,7,8);mask=torch.tensor([[False]*3+[True]*4,[False]*5+[True]*2])
        pooled=torch.randn(2,1,8)
        changed=x.clone();changed[mask]=1000*torch.randn_like(changed[mask])
        a=model(x,pooled,mask,'temporal');b=model(changed,pooled,mask,'temporal')
        self.assertTrue(torch.equal(a,b))

    def test_temporal_and_pooled_sources_are_distinct_with_identical_interface(self):
        model=MEGMemory(torch.zeros(1,2,4),input_dim=8,dim=16,out_dim=8,tokens=4).eval()
        x=torch.randn(2,7,8);pool=x.mean(1,keepdim=True);mask=torch.zeros(2,7,dtype=torch.bool)
        a=model(x,pool,mask,'temporal');b=model(x,pool,mask,'pooled')
        self.assertEqual(a.shape,b.shape);self.assertFalse(torch.equal(a,b))

    def test_empty_memory_is_rejected(self):
        model=MEGMemory(torch.zeros(1,2,4),input_dim=8,dim=16,out_dim=8,tokens=4)
        with self.assertRaises(ValueError):model(torch.randn(1,3,8),torch.randn(1,1,8),torch.ones(1,3,dtype=torch.bool),'temporal')

    def test_cross_attention_uses_memory_and_preserves_prefix(self):
        block=MemoryBlock(Base(),8,2);x=torch.randn(2,5,8);mem=torch.randn(2,4,8,requires_grad=True)
        with use_memory([block],mem):a=block(x)
        with use_memory([block],mem+10):b=block(x)
        self.assertTrue(torch.equal(a[:,:2],x[:,:2]));self.assertFalse(torch.equal(a[:,2:],b[:,2:]))
        a.square().mean().backward();self.assertGreater(float(mem.grad.abs().sum()),0)
        self.assertGreater(float(block.gate.grad.abs()),0);self.assertIsNone(block.memory)
        with self.assertRaises(RuntimeError):block(x)

    def test_memory_context_clears_on_exception_and_checkpoint_replays(self):
        block=MemoryBlock(Base(),8,2);other=MemoryBlock(Base(),8,2);other.load_state_dict(copy.deepcopy(block.state_dict()))
        x=torch.randn(1,5,8);mem=torch.randn(1,4,8)
        with use_memory([block],mem):a=block(x)
        with use_memory([other],mem):b=other(x)
        self.assertTrue(torch.equal(a,b))
        with self.assertRaises(ValueError):
            with use_memory([block],mem):raise ValueError('exercise cleanup')
        self.assertIsNone(block.memory)

    def test_null_condition_is_independent_of_row_memory(self):
        model=MEGMemory(torch.zeros(1,2,4),input_dim=8,dim=16,out_dim=8,tokens=4)
        x=torch.randn(2,4,8)
        self.assertTrue(torch.equal(model.condition(x,force_null=True),model.condition(x+100,force_null=True)))

    def test_capture_preserves_temporal_mask_and_pooled_state(self):
        class Encoder(nn.Module):
            def __init__(self):
                super().__init__();self.pool_attn=nn.MultiheadAttention(8,2,batch_first=True)
        encoder=Encoder();capture=ConformerCapture(encoder)
        sequence=torch.randn(2,5,8);query=torch.randn(2,1,8);mask=torch.tensor([[False]*3+[True]*2,[False]*5])
        pooled=encoder.pool_attn(query,sequence,sequence,key_padding_mask=mask,need_weights=False)[0]
        s,p,m=capture.take()
        self.assertTrue(torch.equal(s,sequence));self.assertTrue(torch.equal(p,pooled));self.assertTrue(torch.equal(m,mask))
        capture.pre.remove();capture.post.remove()


if __name__=='__main__':unittest.main()
