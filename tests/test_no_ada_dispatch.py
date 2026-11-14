import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('dispatch', Path(__file__).resolve().parents[1] / 'scripts/dispatch_no_ada.py')
dispatch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dispatch)


class DispatchTests(unittest.TestCase):
    def test_failed_gate_never_advances_to_full_and_other_seed_is_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'experiment-manifests').mkdir()
            folder = root / 'artifacts/NCM-1'
            folder.mkdir(parents=True)
            first = {'experiment_id': 'NCM-1', 'updates': 10000, 'seed': 82,
                     'segment_ends': [10000], 'artifact_root': str(folder)}
            second = {'experiment_id': 'NCM-5', 'segment_ends': [2]}
            for name, data in [('NCM-1', first), ('NCM-5', second)]:
                (root / f'experiment-manifests/{name}.json').write_text(json.dumps(data))
            marker = {'manifest_sha256': dispatch.sha(root / 'experiment-manifests/NCM-1.json'),
                      'status': 'COMPLETED_FAILED_GATE', 'update': 10000}
            (folder / 'result.json').write_text(json.dumps(marker))
            sequences = {'82': ['NCM-0', 'NCM-x', 'NCM-1', 'NCM-2'], '83': ['NCM-5']}
            prior = {'experiment_id': 'NCM-1', 'end_update': 10000, 'attempt': 1}
            with patch.object(dispatch, 'ROOT', root):
                request, _ = dispatch.next_request(prior, 'COMPLETED', '0:0', sequences)
                self.assertEqual(request['experiment_id'], 'NCM-5')
                request, _ = dispatch.next_request(prior, 'TIMEOUT', '0:0', sequences)
                self.assertEqual(request, {**prior, 'attempt': 2})
                request, _ = dispatch.next_request(prior, 'FAILED', '1:0', sequences)
                self.assertEqual(request['experiment_id'], 'NCM-5')

    def test_successful_segment_resumes_exact_endpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'experiment-manifests').mkdir()
            folder = root / 'artifacts/NCM-1'
            folder.mkdir(parents=True)
            m = {'updates': 83220, 'seed': 82, 'segment_ends': [5000, 10000, 83220],
                 'artifact_root': str(folder)}
            path = root / 'experiment-manifests/NCM-1.json'
            path.write_text(json.dumps(m))
            marker = {'manifest_sha256': dispatch.sha(path), 'status': 'SEGMENT_COMPLETE', 'update': 5000}
            (folder / 'SEGMENT_005000.json').write_text(json.dumps(marker))
            with patch.object(dispatch, 'ROOT', root):
                request, _ = dispatch.next_request({'experiment_id': 'NCM-1',
                    'end_update': 5000, 'attempt': 1}, 'COMPLETED', '0:0', {})
                self.assertEqual(request, {'experiment_id': 'NCM-1', 'end_update': 10000, 'attempt': 1})
                marker['update'] = 4999
                (folder / 'SEGMENT_005000.json').write_text(json.dumps(marker))
                with self.assertRaises(ValueError):
                    dispatch.next_request({'experiment_id': 'NCM-1', 'end_update': 5000,
                        'attempt': 1}, 'COMPLETED', '0:0', {})


if __name__ == '__main__':
    unittest.main()
