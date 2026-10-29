import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from saturation_support import prepare, digest


class ResumeBindingTests(unittest.TestCase):
    def check_binding(self,kind):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);parent=root/'parent';parent.mkdir();out=root/'extension'
            manifest=root/'extension.json';manifest.write_text('{}')
            state={'manifest_sha256':'parent-sha','epoch':50 if kind=='NCM-058' else 43,
              'models':{'weight':torch.tensor([1.,2.])},'optimizer':{'state':{0:{'step':torch.tensor(123.),'exp_avg':torch.tensor([.1,.2])}}},
              'python_rng':('preserved',),'numpy_rng':('preserved',),'torch_rng':torch.tensor([1,2],dtype=torch.uint8),
              'cuda_rng':[torch.tensor([3,4],dtype=torch.uint8)]}
            if kind=='NCM-058':
                state.update(global_step=203800,order=None,next_batch=0)
                pattern='sessions11_12_epoch_{:03d}.json';epochs=range(45,51)
            else:
                state.update(update=60000,order=[3,1,2],cursor=4560,scheduler={'last_epoch':60000,'_last_lr':[1e-5,3e-6,1e-7]})
                pattern='held_full_400_epoch_{:03d}.json';epochs=range(37,43)
            checkpoint=parent/'resume.pt';torch.save(state,checkpoint);before=digest(checkpoint)
            for e in epochs:
                (parent/pattern.format(e)).write_text(json.dumps({'epoch':e,'margin':-.02,'strict_f1':{'matched':.01},'validation_teacher_forced_loss':.9}))
            m={'experiment_id':kind,'artifact_root':str(out),'lineage_parent':{'resume':str(checkpoint),'manifest_sha256':'parent-sha'}}
            with patch('saturation_support.validate',return_value=m):prepare(manifest)
            got=torch.load(out/'resume.pt',weights_only=False)
            self.assertEqual(digest(checkpoint),before)
            self.assertTrue(torch.equal(got['models']['weight'],state['models']['weight']))
            self.assertTrue(torch.equal(got['optimizer']['state'][0]['exp_avg'],state['optimizer']['state'][0]['exp_avg']))
            self.assertTrue(torch.equal(got['torch_rng'],state['torch_rng']))
            self.assertEqual(got['order'],state['order'])
            if kind=='NCM-059':
                self.assertEqual(got['scheduler'],state['scheduler']);self.assertEqual(got['cursor'],4560)
            self.assertEqual(got['manifest_sha256'],digest(manifest))
            self.assertEqual(json.loads((out/'parent_seal.json').read_text())['parent_checkpoint_sha256'],before)

    def test_legacy_optimizer_rng_state_are_preserved(self):self.check_binding('NCM-058')
    def test_raw_scheduler_partial_epoch_and_rng_are_preserved(self):self.check_binding('NCM-059')


if __name__=='__main__':unittest.main()
