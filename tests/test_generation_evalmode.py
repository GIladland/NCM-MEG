import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import saturation_support_evalmode as recovery


class EvalModeTests(unittest.TestCase):
    def test_generation_disables_nested_dropout_without_consuming_rng(self):
        model=nn.Sequential(nn.Linear(4,4),nn.Sequential(nn.Dropout(.9)))
        model.train();state=torch.get_rng_state().clone()
        recovery.eval_generation_modules(model)
        x=torch.ones(3,4);a=model(x);b=model(x)
        self.assertTrue(torch.equal(a,b));self.assertTrue(torch.equal(state,torch.get_rng_state()))
        self.assertFalse(any(m.training for m in model.modules()))
        model.train();self.assertTrue(model[1][0].training)

    def test_corrected_history_quarantines_old_draws_but_preserves_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);parent=root/'parent';parent.mkdir();out=root/'out';manifest=root/'m.json';manifest.write_text('{}')
            state={'manifest_sha256':'original','update':60000,'epoch':43,'cursor':4560,'order':[2,1,0],
                   'optimizer':{'state':{0:{'step':torch.tensor(60000.)}}},'scheduler':{'last_epoch':60000},
                   'torch_rng':torch.tensor([1,2],dtype=torch.uint8)}
            source=parent/'resume.pt';torch.save(state,source)
            for epoch in range(37,43):
                (parent/f'held_full_400_epoch_{epoch:03d}.json').write_text(json.dumps({'epoch':epoch,'margin':-.01,'strict_f1':{'matched':.03},'validation_teacher_forced_loss':.8}))
            m={'experiment_id':'NCM-069','artifact_root':str(out),'lineage_parent':{'resume':str(source),'manifest_sha256':'original'}}
            with patch.object(recovery,'validate',return_value=m):recovery.prepare(manifest)
            saved=torch.load(out/'resume.pt',weights_only=False)
            self.assertEqual(saved['saturation_history'],[]);self.assertEqual(saved['scheduler'],state['scheduler'])
            self.assertEqual(saved['order'],state['order']);self.assertEqual(saved['cursor'],4560)
            self.assertTrue(torch.equal(saved['torch_rng'],state['torch_rng']))
            self.assertEqual(json.loads((out/'parent_seal.json').read_text())['quarantined_parent_diagnostic_epochs'],6)


if __name__=='__main__':unittest.main()
