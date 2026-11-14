import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from monitor_epoch30_code_corruption import milestone_ready, next_request, sha
from brainncm.code_corruption_source import transformed_main


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


class Epoch30Tests(unittest.TestCase):
    def test_generated_source_compiles_with_epoch_corruption_telemetry(self):
        source = transformed_main()
        compile(source, '<corruption trainer>', 'exec')
        self.assertIn('models.corruption_telemetry.items()', source)
        self.assertIn("loss_record['conditioning_code_corruption']", source)

    def test_missing_or_partial_or_mismatched_epoch30_never_launches(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root/'experiment-manifests/NCM-298.json'
            write(manifest, {'experiment_id': 'NCM-298'})
            reg = {'delay_until': {'experiment_id': 'NCM-298'}}
            self.assertFalse(milestone_ready(reg, root))
            folder = root/'artifacts/NCM-298'
            p = {'epoch': 30, 'update': 41610, 'rows': 278,
                 'manifest_sha256': sha(manifest), 'model_state_sha256': 'same'}
            for filename in ('validation278_native_epoch_030.json',
                             'validation278_coarse12_epoch_030.json', 'loss_epoch_030.json'):
                write(folder/filename, p)
            self.assertFalse(milestone_ready(reg, root))
            with zipfile.ZipFile(folder/'model_epoch_030.pt', 'w') as archive:
                archive.writestr('checkpoint/data.pkl', b'test')
            self.assertTrue(milestone_ready(reg, root))
            p['model_state_sha256'] = 'other'
            write(folder/'loss_epoch_030.json', p)
            with self.assertRaises(ValueError):
                milestone_ready(reg, root)

    def test_negative_capacity_gate_blocks_later_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root/'experiment-manifests/NCM-327.json'
            folder = root/'artifacts/NCM-327'
            write(path, {'updates': 5000, 'segment_ends': [5000], 'artifact_root': str(folder)})
            write(folder/'result.json', {'update': 5000, 'manifest_sha256': sha(path), 'status': 'COMPLETED_FAILED_GATE'})
            prior = {'experiment_id': 'NCM-327', 'end_update': 5000, 'attempt': 1}
            request, _ = next_request(prior, 'COMPLETED', '0:0', {'arms': {'82': ['NCM-327','NCM-328']}}, root)
            self.assertIsNone(request)

    def test_successful_full_completion_does_not_start_deferred_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root/'experiment-manifests/NCM-330.json'
            folder = root/'artifacts/NCM-330'
            write(path, {'updates': 83220, 'segment_ends': [83220], 'artifact_root': str(folder)})
            write(folder/'result.json', {'update': 83220, 'manifest_sha256': sha(path), 'status': 'COMPLETED_FIXED60'})
            prior = {'experiment_id': 'NCM-330', 'end_update': 83220, 'attempt': 1}
            request, _ = next_request(prior, 'COMPLETED', '0:0', {'arms': {'82': ['NCM-327','NCM-328','NCM-329','NCM-330']}}, root)
            self.assertIsNone(request)

    def test_one_exact_retry_for_infrastructure_and_none_for_implementation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root/'experiment-manifests/NCM-327.json'
            folder = root/'artifacts/NCM-327'
            write(path, {'updates': 5000, 'segment_ends': [5000], 'artifact_root': str(folder)})
            folder.mkdir(parents=True)
            (folder/'resume.pt').write_bytes(b'exact-state')
            prior = {'experiment_id': 'NCM-327', 'end_update': 5000, 'attempt': 1}
            request, _ = next_request(prior, 'TIMEOUT', '0:0', {}, root)
            self.assertEqual(request['attempt'], 2)
            self.assertIsNone(next_request(request, 'TIMEOUT', '0:0', {}, root)[0])
            self.assertIsNone(next_request(prior, 'FAILED', '1:0', {}, root)[0])


if __name__ == '__main__':
    unittest.main()
