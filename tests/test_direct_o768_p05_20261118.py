import ast,json,sys,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from torch import nn
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from brainncm.direct_o768_p05_runtime import Models
from brainncm.principled_runtime import Models as Base,Prefix
from brainncm.conditioning_code_corruption import corrupt_conditioning_codes
from brainncm.contrastive_code_corruption_source import transformed_main

class P05PairTests(unittest.TestCase):
 def test_same_semantic_prefix_initialization_and_temporal_only_influence(self):
  direct=Prefix('DIRECT',82);ordered=Prefix('O768',82);x=torch.randn(3,1536);temporal=torch.randn(3,1536)
  self.assertTrue(all(torch.equal(v,ordered.semantic.state_dict()[k])for k,v in direct.semantic.state_dict().items()))
  direct.eval();ordered.eval();a,am=direct(x);b,bm=ordered(torch.cat([x,temporal],1));changed,_=ordered(torch.cat([x,temporal+1],1))
  self.assertTrue(torch.equal(a[:,:16],b[:,:16]));self.assertTrue(torch.equal(b[:,:16],changed[:,:16]))
  # LayerNorm cancels a constant offset, so alter the temporal pattern itself.
  changed,_=ordered(torch.cat([x,temporal*torch.linspace(.5,2,1536)],1))
  self.assertFalse(torch.equal(b[:,16:24],changed[:,16:24]));self.assertEqual((~am).sum(1).tolist(),[16]*3);self.assertEqual((~bm).sum(1).tolist(),[24]*3)
  b[:,16:24].sum().backward();self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum())for p in ordered.side.parameters()))
 def test_shared_null_dropout_masks_both_ordered_paths(self):
  model=Prefix('O768',82);x=torch.randn(2,3072)
  null,nmask=model(x,force_null=True);drop,dmask=model(x,dropout_mask=torch.ones(2,dtype=torch.bool))
  self.assertTrue(torch.equal(null,drop));self.assertTrue(torch.equal(nmask,dmask));self.assertTrue(nmask[:,24:].all())
 def test_probability_clean_labels_codebooks_and_rng(self):
  labels=torch.randint(0,16,(3000,200));before=labels.clone();torch.manual_seed(82)
  lo,tele=corrupt_conditioning_codes(labels,[16]*9,.05);lo_rng=torch.get_rng_state();torch.manual_seed(82)
  hi,_=corrupt_conditioning_codes(labels,[16]*9,.1)
  self.assertTrue(torch.equal(lo_rng,torch.get_rng_state()));self.assertTrue(torch.equal(labels,before));self.assertTrue(torch.equal(lo[:,152:],labels[:,152:]));self.assertFalse(bool(((lo!=labels)&(hi==labels)).any()));self.assertLess(abs(tele['conditioning_code_corruption_fraction']-.05),.002)
  self.assertTrue(bool(((lo>=0)&(lo<16)).all()))
 def test_both_models_have_no_head_or_head_optimizer_groups(self):
  def init(m,family,*args):
   m.encoder=nn.Linear(2,2);m.bridge=nn.Linear(2,2);m.bridge.ordered=family=='O768';m.decoder=nn.Linear(2,2);m.head=nn.Linear(2,2);m.family=family
  with patch.object(Base,'__init__',init):
   for arm,architecture in [('DIRECT_CC05','DIRECT'),('O768_CC05_NOAUX','O768')]:
    m=Models(arm,82,None,[],None);self.assertIsNone(m.head);self.assertEqual(set(m.groups),{'conformer','bridge','decoder'});self.assertEqual(len(m.modules),3);self.assertEqual(m.family,architecture)
 def test_eval_and_no_grad_are_clean_and_generation_is_inherited(self):
  m=object.__new__(Models);m.decoder=nn.Linear(1,1)
  with patch.object(Base,'logits',return_value='clean')as original:
   m.decoder.eval();self.assertEqual(m.logits(None,None),'clean')
   m.decoder.train()
   with torch.no_grad():self.assertEqual(m.logits(None,None),'clean')
   self.assertEqual(original.call_count,2)
  self.assertIs(Models.generate,Base.generate)
 def test_gradient_forward_changes_inputs_only(self):
  m=object.__new__(Models);m.device=torch.device('cpu');m.decoder=nn.Linear(1,1);m.vq=nn.Linear(1,1);m.vq.requires_grad_(False);m.vq.vq=SimpleNamespace(embeddings=[SimpleNamespace(num_embeddings=16)]*9)
  m.bridge=lambda p,**kw:(p,torch.zeros(p.shape[:2],dtype=torch.bool));labels=torch.randint(0,16,(16,200));clean=labels.clone();captured={}
  def inputs(vq,conditioning,decoder):captured['conditioning']=conditioning.clone();return conditioning,conditioning
  module=SimpleNamespace(inputs_from_codes=inputs)
  with patch.dict(sys.modules,{'train_validation_pilot':module}),patch('brainncm.direct_o768_p05_runtime.forward_with_soft_prefix',return_value='logits'):
   self.assertEqual(m.logits(torch.randn(16,3,4),labels)[0],'logits')
  self.assertTrue(torch.equal(labels,clean));self.assertFalse(torch.equal(captured['conditioning'],labels));self.assertTrue(torch.equal(captured['conditioning'][:,152:],labels[:,152:]))
 def test_frozen_trainer_retains_labels_loss_and_epoch_telemetry(self):
  text=transformed_main();compile(text,'p05_trainer','exec');self.assertNotIn('cosine_similarity(',text);self.assertIn('2*cont',text);self.assertIn('nll,ns=models.nll(logits,teacher)',text);self.assertIn('models.corruption_telemetry.items()',text);self.assertIn('epoch_loss_dynamics_row(',text);self.assertIn("if models.head is not None",text)
 def test_manifest_telemetry_dependency_is_explicitly_bound(self):
  from brainncm.loss_dynamics_v2 import validate_future_manifest
  m=json.loads((ROOT/'experiment-manifests/NCM-347.json').read_text());m['experiment_id']='NCM-377';m['loss_telemetry']['trainer_source']='scripts/train_direct_o768_p05_20261118.py';m['sources'][m['loss_telemetry']['trainer_source']]='pre-registration-test-only'
  validate_future_manifest(m,ROOT)
 def test_registered_scientific_boundaries(self):
  p=json.loads((ROOT/'experiment-plans/direct_o768_p05_20261118_v1.json').read_text());self.assertEqual(p['objective'],{'prediction_CE':1,'cosine':0,'contrastive':2,'strict_presence':0});self.assertEqual(p['gates']['full']['updates'],83220);self.assertFalse(p['final_test_opened']);self.assertEqual(p['conditioning_code_corruption']['probability'],.05)
  self.assertEqual(p['resource_policy']['maximum_project_GPU_requests'],4);self.assertEqual(p['resource_policy']['maximum_NAD_GPU_requests'],3)
if __name__=='__main__':unittest.main()
