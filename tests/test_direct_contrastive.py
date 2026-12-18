import ast,sys,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from brainncm.direct_contrastive_runtime import Models
from brainncm.principled_runtime import Models as Base
from brainncm.contrastive_code_corruption_runtime import Models as Corrupt
from brainncm.direct_contrastive_source import transformed_main
from brainncm.contrastive_only_source import transformed_main as original
from train_contrastive_profiles_v2 import source

class DirectTests(unittest.TestCase):
 def test_actual_DIRECT_initialization_has_no_temporal_or_word_head(self):
  def initialize(obj,family,*args):
   self.assertEqual(family,'DIRECT');obj.head=None;obj.bridge=SimpleNamespace(ordered=False);obj.family=family
  with patch.object(Base,'__init__',initialize):
   for family in ['DIRECT_CONTRASTIVE','DIRECT_CONTRASTIVE_CC10']:
    model=Models(family,82,None,[],None);self.assertEqual(model.family,'DIRECT');self.assertEqual(model.corruption_enabled,family.endswith('_CC10'))
 def test_optional_corruption_changes_only_training_logits_route(self):
  m=object.__new__(Models)
  with patch.object(Base,'logits',return_value='plain') as a,patch.object(Corrupt,'logits',return_value='corrupt') as b:
   m.corruption_enabled=False;self.assertEqual(m.logits(None,None),'plain')
   m.corruption_enabled=True;self.assertEqual(m.logits(None,None),'corrupt')
   self.assertEqual(a.call_count,1);self.assertEqual(b.call_count,1)
  self.assertIs(Models.generate,Base.generate)
 def test_both_objectives_retain_contrastive_and_clean_labels_with_full_telemetry(self):
  for corrupt in [False,True]:
   text=transformed_main(corrupt);compile(text,'direct','exec')
   self.assertNotIn('cosine_similarity(',text);self.assertIn('2*cont',text);self.assertIn('nll,ns=models.nll(logits,teacher)',text)
   self.assertIn('epoch_loss_dynamics_row(',text);self.assertEqual('models.corruption_telemetry.items()' in text,corrupt)
 def test_restoring_coarse_profiles_preserves_exact_training_loop(self):
  before=ast.parse(original());after=ast.parse(source(38))
  find=lambda tree:next(n for n in ast.walk(tree) if isinstance(n,ast.While))
  self.assertEqual(ast.dump(find(before)),ast.dump(find(after)))
  self.assertIn("if epoch>=38 and epoch%2==0 and 'coarse12' in m['profiles']:required.append",source(38))
  self.assertIn("state['epoch']>=10 and state['epoch']%2==0 and 'coarse12' in m['profiles']",source(38))
if __name__=='__main__':unittest.main()
