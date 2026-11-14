import inspect
import unittest
import torch
from torch.nn import functional as F
from brainncm.principled_runtime import Prefix,Models,LEVELS,telemetry_row


class PrincipledRuntimeTests(unittest.TestCase):
    def test_same_semantic_initialization_width_pair_private_rng_and_null(self):
        torch.manual_seed(981);before=torch.get_rng_state().clone()
        a=Prefix('O768',82);b=Prefix('O3072',82)
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        for p,q in zip(a.semantic.parameters(),b.semantic.parameters()):self.assertTrue(torch.equal(p,q))
        x=torch.randn(2,3072)
        y,mask=a(x);self.assertEqual(y.shape,(2,512,384));self.assertTrue(((~mask).sum(1)==24).all())
        null,_=a(x,force_null=True);dropped,_=a(x,dropout_mask=torch.ones(2,dtype=torch.bool))
        torch.testing.assert_close(null,dropped,rtol=0,atol=0)
        self.assertTrue(torch.equal(null[0],null[1]))

    def test_t5_memory_and_seed_replication(self):
        a=Prefix('T5O768',82);b=Prefix('T5O768',83)
        y,mask=a(torch.randn(2,3072))
        self.assertEqual(y.shape,(2,24,512));self.assertFalse(mask.any())
        self.assertFalse(torch.equal(a.side[1].weight,b.side[1].weight))
        self.assertFalse(torch.equal(a.null_side,b.null_side))

    def test_nine_level_loss_reconstructs_original_ce_and_gradient(self):
        m=object.__new__(Models);m.t5=False;m.device=torch.device('cpu')
        logits=torch.randn(2,200,7,requires_grad=True);labels=torch.randint(7,(2,200))
        levels,counts=m.nll(logits,labels);actual=m.aggregate_nll(levels,counts)
        expected=F.cross_entropy(logits.flatten(0,1),labels.flatten())
        torch.testing.assert_close(actual,expected)
        ga=torch.autograd.grad(actual,logits,retain_graph=True)[0]
        ge=torch.autograd.grad(expected,logits)[0];torch.testing.assert_close(ga,ge)
        self.assertEqual(levels.shape,(2,9));self.assertEqual(sum(LEVELS),200)

    def test_t5_ce_excludes_padding_and_weights_tokens(self):
        m=object.__new__(Models);m.t5=True;m.device=torch.device('cpu')
        logits=torch.randn(2,5,7,requires_grad=True)
        labels=torch.tensor([[1,2,-100,-100,-100],[1,2,3,4,5]])
        nll,counts=m.nll(logits,labels)
        torch.testing.assert_close(m.aggregate_nll(nll,counts),F.cross_entropy(logits.flatten(0,1),labels.flatten(),ignore_index=-100))
        self.assertEqual(counts.tolist(),[2,5])

    def test_generation_signature_has_no_reference_or_teacher_inputs(self):
        names=set(inspect.signature(Models.generate).parameters)
        self.assertEqual(names,{'self','prediction','force_null','profile','audit'})

    def test_partial_validation_is_rejected(self):
        with self.assertRaises(ValueError):telemetry_row({'rows':277},1,100)


if __name__=='__main__':unittest.main()
