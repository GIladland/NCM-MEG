import unittest
import copy
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

from brainncm import dual_semantic36_lineage_20261203 as lineage


class ProducerAccountingTests(unittest.TestCase):
    def test_exact_completed_producer_required(self):
        with patch.object(lineage.subprocess, 'run', return_value=SimpleNamespace(stdout='9541687|COMPLETED|0:0|\n')):
            self.assertEqual(lineage.require_completed_producer()['job_id'], 9541687)

    def test_failed_missing_duplicate_or_similar_job_rejected(self):
        for output in ['9541687|FAILED|1:0|\n', '', '9541687.batch|COMPLETED|0:0|\n',
                       '9541687|COMPLETED|0:0|\n9541687|COMPLETED|0:0|\n']:
            with self.subTest(output=output), patch.object(lineage.subprocess, 'run', return_value=SimpleNamespace(stdout=output)):
                with self.assertRaises(ValueError):
                    lineage.require_completed_producer()


class TargetBoundaryTests(unittest.TestCase):
    def fixture(self):
        files = {}
        for role in ['train', 'validation']:
            for name in ['metadata.npz', 'embedding_positions.npy', 'source_indices.npy', 'signals.json', 'embeddings_ada.npy']:
                files[role + '/' + name] = role + '_' + name
        qfiles = dict(files)
        for role in ['train', 'validation']:
            qfiles[role + '/embeddings_ada.npy'] += '_qwen'
        receipt = {
            'status': 'PASSED_QWEN_TARGET_PREPARATION', 'repo': lineage.REPO, 'revision': lineage.REVISION,
            'release_manifest_sha256': lineage.PINS['campaign-status/qwen8b_11k_20261130/qwen_release.json'],
            'dimensions': 1536, 'fitted_optimizer_updates': 0, 'MEG_arrays_read': False, 'protected_opened': False,
            'inherited_files_before_semantic_audit_annotation': files,
            'roles': {role: {'rows': rows, 'sha256': qfiles[role + '/embeddings_ada.npy'],
                             'ordered_group_text_sha256': role + '_ordered_text'}
                      for role, rows in [('train', 11092), ('validation', 278)]}}
        content = {
            'artifacts/NCM-261/READY.json': {'status': 'PASSED', 'files': files},
            'artifacts/qwen8b_11k_targets_20261130/READY.json': {
                'status': 'PASSED', 'files': qfiles,
                'parent_ready_sha256': lineage.PINS['artifacts/NCM-261/READY.json'],
                'target_receipt_sha256': lineage.PINS['artifacts/qwen8b_11k_targets_20261130/semantic_target_receipt.json']},
            'artifacts/qwen8b_11k_targets_20261130/semantic_target_receipt.json': receipt,
            'campaign-status/qwen8b_11k_20261130/qwen_release.json': {
                'status': 'VERIFIED_RELEASE_DOWNLOAD', 'repo': lineage.REPO,
                'revision': lineage.REVISION, 'files': lineage.SHARDS},
            'campaign-status/load_ahead_cached_targets_20261130/registration.json': {
                'target_producer_job': lineage.PRODUCER, 'target_vectors_or_text_used_as_generation_inputs': False}}
        return content

    def validate(self, content, registration=None, corrupt_payload=False):
        root = Path('/fixture')
        def digest(path):
            rel = str(Path(path).relative_to(root))
            if rel in lineage.PINS:
                return lineage.PINS[rel]
            if corrupt_payload and rel.endswith('train/embeddings_ada.npy'):
                return 'changed'
            prefix = 'artifacts/qwen8b_11k_targets_20261130/'
            ready = content[prefix + 'READY.json'] if rel.startswith(prefix) else content['artifacts/NCM-261/READY.json']
            asset_relative = rel.removeprefix(prefix).removeprefix('artifacts/NCM-261/')
            return ready['files'][asset_relative]
        with patch.object(lineage, 'read', side_effect=lambda path: content[str(Path(path).relative_to(root))]), \
                patch.object(lineage, 'sha', side_effect=digest), \
                patch.object(lineage, 'require_completed_producer', return_value={'job_id': lineage.PRODUCER, 'state': 'COMPLETED', 'exit_code': '0:0'}):
            return lineage.validate_target_lineage(registration, root=root)

    def test_original_row_join_and_label_only_descriptor(self):
        result = self.validate(self.fixture())
        self.assertEqual(result['semantic_targets']['ada_qwen']['role'], 'labels_only')
        self.assertEqual(result['semantic_targets']['ada_qwen']['training']['rows'], 11092)
        self.validate(self.fixture(), registration=result)

    def test_changed_row_metadata_and_actual_target_bytes_rejected(self):
        content = self.fixture()
        content['artifacts/qwen8b_11k_targets_20261130/READY.json']['files']['train/metadata.npz'] = 'different_order'
        with self.assertRaises(ValueError):
            self.validate(content)
        with self.assertRaises(ValueError):
            self.validate(self.fixture(), corrupt_payload=True)

    def test_fitted_producer_and_registered_descriptor_change_rejected(self):
        content = self.fixture()
        content['artifacts/qwen8b_11k_targets_20261130/semantic_target_receipt.json']['fitted_optimizer_updates'] = 1
        with self.assertRaises(ValueError):
            self.validate(content)
        result = copy.deepcopy(self.validate(self.fixture()))
        result['semantic_targets']['ada_qwen']['training']['path'] = '/unregistered/labels.npy'
        with self.assertRaises(ValueError):
            self.validate(self.fixture(), registration=result)


if __name__ == '__main__':
    unittest.main()
