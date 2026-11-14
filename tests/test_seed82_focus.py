import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import dispatch_seed82_focus as focus


class Seed82FocusTests(unittest.TestCase):
    def test_completed_full_seed82_does_not_start_seed83(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'experiment-manifests').mkdir();(root/'artifacts').mkdir()
            p=root/'experiment-manifests/NCM-1.json'
            m={'updates':83220,'segment_ends':[5000,83220],'seed':82,'artifact_root':str(root/'artifacts')}
            p.write_text(json.dumps(m))
            r={'manifest_sha256':focus.base.sha(p),'update':83220,'status':'COMPLETED_FIXED60'}
            (root/'artifacts/result.json').write_text(json.dumps(r))
            prior={'experiment_id':'NCM-1','end_update':83220,'attempt':1}
            sequences={'82':['NCM-a','NCM-b','NCM-c','NCM-1'],'83':['NCM-must-not-open']}
            with patch.object(focus.base,'ROOT',root):
                request,record=focus.next_request_seed82(prior,'COMPLETED','0:0',sequences)
                self.assertIsNone(request)
                self.assertEqual(record['status'],'COMPLETED_FIXED60')
                request,_=focus.next_request_seed82(prior,'TIMEOUT','0:0',sequences)
                self.assertEqual(request,{**prior,'attempt':2})
                request,_=focus.next_request_seed82({**prior,'attempt':2},'TIMEOUT','0:0',sequences)
                self.assertIsNone(request)

    def test_successful_seed82_segment_keeps_exact_next_endpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'experiment-manifests').mkdir();(root/'artifacts').mkdir()
            p=root/'experiment-manifests/NCM-1.json'
            p.write_text(json.dumps({'updates':83220,'segment_ends':[5000,10000,83220],
                'seed':82,'artifact_root':str(root/'artifacts')}))
            (root/'artifacts/SEGMENT_005000.json').write_text(json.dumps({
                'manifest_sha256':focus.base.sha(p),'update':5000,'status':'SEGMENT_COMPLETE'}))
            with patch.object(focus.base,'ROOT',root):
                request,_=focus.next_request_seed82({'experiment_id':'NCM-1',
                    'end_update':5000,'attempt':1},'COMPLETED','0:0',{})
                self.assertEqual(request,{'experiment_id':'NCM-1','end_update':10000,'attempt':1})

    def test_submission_guard_blocks_seed83_before_sbatch(self):
        with patch.object(focus.base,'read',return_value={'seed':83}),patch.object(focus.base,'run') as run:
            with self.assertRaises(ValueError):
                focus.guarded_run(['sbatch','--export=ALL,PNT_MANIFEST=experiment-manifests/NCM-83.json'])
            run.assert_not_called()
        with patch.object(focus.base,'read',return_value={'seed':82}),patch.object(focus.base,'run',return_value='123') as run:
            self.assertEqual(focus.guarded_run(['sbatch','--export=ALL,PNT_MANIFEST=experiment-manifests/NCM-82.json']),'123')
            run.assert_called_once()


if __name__=='__main__':
    unittest.main()
