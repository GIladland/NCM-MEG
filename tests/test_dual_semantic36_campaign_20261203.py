"""Fresh-stage, paired-arm and bounded-scheduler regressions; no scientific jobs."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
spec = importlib.util.spec_from_file_location('dual_semantic36_campaign_tested',
                                             ROOT / 'scripts/dual_semantic36_campaign_20261203.py')
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)


def registration():
    return {'sources': {}, 'principal_change': 'secondary teacher ADA versus Qwen',
            'authorization': 'User authorized two fresh matched40-epoch arms',
            'transformed_main_sha256': 'a' * 64, 'trainable_parameter_groups': list(c.GROUPS),
            'retention': 'Every exact full epoch; never prune', 'primary_metric': 'content-v2 strongest-control margin',
            'semantic_targets': {arm: {'role': 'labels_only', 'training': {'path': arm},
                                       'development': {'path': arm}} for arm in c.ARMS},
            'wandb': {arm: {'run_id': 'stable-' + arm, 'run_name': arm} for arm in c.ARMS},
            'max_GPU_allocations': 60, 'max_watch_allocations': 336}


def calibration(registration_hash):
    return {'status': 'CALIBRATED_TRAINING32_ONLY', 'registration_sha256': registration_hash,
            'arms': {arm: {'coefficients': {'primary': 1.25, 'secondary': .75},
                           'equal_head_shared_trunk_gradient_norms': True,
                           'joint_shared_trunk_gradient_matches_baseline': True,
                           'training_RNG_unchanged': True, 'encoder_state_unchanged': True,
                           'probe_rows': 32, 'calibration_microbatch_rows': 8, 'calibration_microbatches': 4,
                           'baseline_weight': 2, 'optimizer_updates': 0, 'scientific_optimizer_updates': 0,
                           'probe_original_training_indices': list(range(32)),
                           'equalized_joint_to_sum_norm_ratio': .8, 'near_cancellation_minimum_ratio': .1,
                           'weighted_primary_shared_trunk_gradient_norm': 1.,
                           'weighted_secondary_shared_trunk_gradient_norm': 1.,
                           'baseline_ADA2_shared_trunk_gradient_norm': 1.6,
                           'joint_weighted_shared_trunk_gradient_norm': 1.6} for arm in c.ARMS},
            'targets_audit': {'status': 'PASSED_TRAINING_ONLY_TARGET_ALIGNMENT', 'training_only': True,
                              'no_development_arrays_read': True, 'rows': 11092, 'dimensions': 1536}}


class CampaignTests(unittest.TestCase):
    def test_pending_project_GPU_requests_close_admission_before_work(self):
        state = {'jobs': []}
        with patch.object(c, 'gpu_inventory', return_value=[('1', 'PNT_a')] * 4), \
                patch.object(c, 'run') as run, patch.object(c, 'verify_registration') as verify:
            self.assertFalse(c.submit(state, 'proof'))
        run.assert_not_called()
        verify.assert_not_called()
        self.assertEqual(state, {'jobs': []})

    def test_failed_proof_never_registers_scientific_stages(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            c.save(out / 'state.json', {'status': 'ACTIVE', 'jobs': [{'job_id': 77, 'kind': 'proof'}],
                                      'processed': [], 'arms': {}, 'events': []})
            with patch.object(c, 'OUT', out), patch.object(c, 'LOCK', out / 'lock'), \
                    patch.object(c, 'verify_registration'), patch.object(c, 'account', return_value=('FAILED', '1:0')), \
                    patch.object(c, 'register_stages') as register, patch.object(c, 'submit') as submit:
                c.route()
            register.assert_not_called()
            submit.assert_not_called()
            self.assertEqual(c.read(out / 'state.json')['status'], 'STOPPED_EXECUTION_FAILURE')

    def test_blocked_or_stopped_campaign_is_not_revived(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            c.save(out / 'state.json', {'status': 'BLOCKED', 'reason': 'USER_STOP', 'jobs': []})
            with patch.object(c, 'OUT', out), patch.object(c, 'LOCK', out / 'lock'), \
                    patch.object(c, 'verify_registration'), patch.object(c, 'submit') as submit:
                c.route()
            submit.assert_not_called()
            self.assertEqual(c.read(out / 'state.json')['reason'], 'USER_STOP')

    def test_static_budget_requires_joint_vector_norm_proof(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            c.save(out / 'registration.json', registration())
            value = calibration(c.sha(out / 'registration.json'))
            value['arms']['ada_qwen']['joint_shared_trunk_gradient_matches_baseline'] = False
            c.save(out / 'calibration.json', value)
            with patch.object(c, 'OUT', out), self.assertRaisesRegex(ValueError, 'joint semantic gradient budget'):
                c.verify_calibration(registration())

    def test_static_budget_rejects_zero_nonfinite_or_foreign_coefficients(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            c.save(out / 'registration.json', registration())
            valid = calibration(c.sha(out / 'registration.json'))
            for number in [0, -1, float('inf')]:
                value = copy.deepcopy(valid)
                value['arms']['ada_qwen']['coefficients']['secondary'] = number
                c.save(out / 'calibration.json', value)
                with patch.object(c, 'OUT', out), self.assertRaises(ValueError):
                    c.verify_calibration(registration())
            value = copy.deepcopy(valid)
            value['registration_sha256'] = 'foreign'
            c.save(out / 'calibration.json', value)
            with patch.object(c, 'OUT', out), self.assertRaises(ValueError):
                c.verify_calibration(registration())

    def test_measured_calibration_accepts_original32_and_rejects_cancellation_or_unequal_budget(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            c.save(out / 'registration.json', registration())
            valid = calibration(c.sha(out / 'registration.json'))
            c.save(out / 'calibration.json', valid)
            with patch.object(c, 'OUT', out):
                self.assertEqual(c.verify_calibration(registration()), valid)
            for key, value in [('equalized_joint_to_sum_norm_ratio', .09), ('probe_rows', 8),
                               ('joint_weighted_shared_trunk_gradient_norm', 1.7),
                               ('weighted_secondary_shared_trunk_gradient_norm', 1.1)]:
                changed = copy.deepcopy(valid)
                changed['arms']['ada_qwen'][key] = value
                c.save(out / 'calibration.json', changed)
                with patch.object(c, 'OUT', out), self.assertRaises(ValueError):
                    c.verify_calibration(registration())

    def test_objective_retains_p05_and_reports_both_semantic_losses(self):
        m = c.objective_manifest({'conditioning_code_corruption': {'probability': .05}, 'strict_weight': .2},
                                 {'primary': 1.25, 'secondary': .75})
        self.assertEqual(m['conditioning_code_corruption']['probability'], .05)
        self.assertEqual(m['strict_weight'], 0)
        self.assertEqual(m['ADA_supervision']['contrastive_weight'], 1.25)
        self.assertEqual(m['loss_telemetry']['component_weights'],
                         {'prediction_CE': 1, 'cosine': 0, 'contrastive': 1.25,
                          'strict_presence': 0, 'secondary_contrastive': .75})
        self.assertEqual(m['loss_telemetry']['ncm_level_count'], 9)

    def test_real_forward_telemetry_validator_accepts_new_trainer(self):
        m = c.objective_manifest({'experiment_id': 'NCM-999999', 'phase': 'full', 'updates': 55480,
                                 'sources': {'brainncm/loss_dynamics_v2.py': 'bound', c.TRAINER: 'bound'}},
                                 {'primary': 1.25, 'secondary': .75})
        c.validate_future_manifest(m, ROOT)

    def test_clean278_entry_requires_same_arm_identity_and_population(self):
        m = {'phase': 'full', 'profiles': ['native'], 'coarse_wandb': None,
             'content_metric_version': 'core_lexical_relational_v2',
             'validation_contract_override': 'user_20261125_clean_278_validation278',
             'wandb': {'phase': 'full', 'namespace': 'validation278', 'expected_rows': 278, 'run_id': 'one'}}
        c.validate_clean278_entry(m, 'one')
        with self.assertRaises(ValueError):
            c.validate_clean278_entry(m, 'other-arm')
        m['wandb']['expected_rows'] = 400
        with self.assertRaises(ValueError):
            c.validate_clean278_entry(m, 'one')

    def test_watch_successor_is_deduplicated_by_parent(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            c.save(out / 'state.json', {'watch_jobs': [41], 'successors': [{'parent': 40, 'child': 41}]})
            with patch.object(c, 'OUT', out), patch.object(c, 'run') as run:
                self.assertEqual(c.submit_watch(40), 41)
            run.assert_not_called()

    def test_watch_prequeues_successor_before_routing_and_never_cancels(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            c.save(out / 'state.json', {'status': 'ACTIVE', 'jobs': [], 'arms': {}})
            order = []

            def route():
                order.append('route')
                c.save(out / 'state.json', {'status': 'COMPLETED_FIXED40', 'jobs': [], 'arms': {}})

            with patch.object(c, 'OUT', out), patch.object(c, 'LOCK', out / 'lock'), \
                    patch.object(c, 'verify_registration'), patch.dict(c.os.environ, {'SLURM_JOB_ID': '40'}), \
                    patch.object(c, 'submit_watch', side_effect=lambda parent: order.append(('successor', parent)) or 41), \
                    patch.object(c, 'route', side_effect=route), patch.object(c, 'run') as run:
                c.watch()
            self.assertEqual(order, [('successor', 40), 'route'])
            run.assert_not_called()

    def test_registered_pair_has_independent_fresh_fixed_gates_and_one_identity_each(self):
        with tempfile.TemporaryDirectory() as td:
            root, r = Path(td), registration()
            out = root / 'campaign'
            out.mkdir()
            (root / 'experiment-manifests').mkdir()
            for eid in c.BASE:
                c.save(root / 'experiment-manifests' / f'{eid}.json',
                       json.loads((ROOT / 'experiment-manifests' / f'{eid}.json').read_text()))
            c.save(out / 'proof.json', {'status': 'PASSED'})
            c.save(out / 'calibration.json', {'status': 'bound'})
            proof = {'arms': {arm: {'calibration': {'coefficients': {'primary': 1.25, 'secondary': .75}}}
                              for arm in c.ARMS}}
            with patch.object(c, 'ROOT', root), patch.object(c, 'OUT', out), \
                    patch.object(c, 'verify_registration', return_value=r), \
                    patch.object(c, 'verify_proof', return_value=proof), patch.object(c, 'validate_future_manifest'):
                sr = c.register_stages()
                all_manifests = []
                for arm, ids in sr['arms'].items():
                    manifests = [c.read(root / 'experiment-manifests' / f'{eid}.json') for eid in ids]
                    all_manifests.extend(manifests)
                    for m in manifests:
                        c.verify_stage(m)
                    self.assertEqual([m['updates'] for m in manifests], [2, 5000, 10000, 55480])
                    self.assertEqual([m['gate'] for m in manifests], [None, {'F1_min': .8, 'margin_min': .5},
                                                                    {'F1_min': .5, 'margin_min': .25}, None])
                    self.assertEqual({m['wandb']['run_id'] for m in manifests}, {'stable-' + arm})
                    self.assertIsNone(manifests[0]['prerequisite'])
                    self.assertEqual(manifests[3]['prerequisite']['manifest'], f'experiment-manifests/{ids[2]}.json')
                    self.assertEqual(manifests[-1]['optimizer']['cosine_horizon'], 60000)
                    self.assertEqual(manifests[-1]['full_epochs'], 40)
                self.assertEqual(len(all_manifests), 8)
                self.assertEqual(len({m['artifact_root'] for m in all_manifests}), 8)
                self.assertTrue(all(m['dual_semantic_prefix'] == c.PREFIX for m in all_manifests))
                self.assertTrue(all(m['conditioning_code_corruption']['probability'] == .05 for m in all_manifests))
                self.assertEqual({m['wandb']['run_id'] for m in all_manifests}, {'stable-ada_ada', 'stable-ada_qwen'})

    def test_failed_gate_stops_only_its_arm_and_is_not_promoted(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = root / 'campaign'
            (root / 'experiment-manifests').mkdir()
            (out / 'allocations').mkdir(parents=True)
            artifacts = root / 'weights'
            artifacts.mkdir()
            mp = root / 'experiment-manifests/NCM-998.json'
            c.save(mp, {'artifact_root': str(artifacts), 'phase': 'capacity4', 'updates': 5000, 'segment_ends': [5000]})
            c.save(out / 'registration.json', {})
            c.save(out / 'allocations/77.json', {'job_id': 77, 'manifest_sha256': c.sha(mp),
                    'registration_sha256': c.sha(out / 'registration.json'),
                    'status': 'COMPLETED_STAGE', 'last_completed_end': 5000})
            c.save(artifacts / 'result.json', {'status': 'COMPLETED_FAILED_GATE',
                                             'manifest_sha256': c.sha(mp), 'update': 5000})
            state = {'status': 'ACTIVE', 'processed': [], 'arms': {
                'ada_ada': {'status': 'ACTIVE', 'next_request': {'arm': 'ada_ada', 'experiment_id': 'NCM-998', 'end': 5000}},
                'ada_qwen': {'status': 'READY', 'next_request': {'arm': 'ada_qwen', 'experiment_id': 'NCM-999', 'end': 2}}},
                'jobs': [{'job_id': 77, 'kind': 'train', 'request': {'arm': 'ada_ada', 'experiment_id': 'NCM-998', 'end': 5000, 'attempt': 1}}]}
            other = copy.deepcopy(state['arms']['ada_qwen'])
            with patch.object(c, 'ROOT', root), patch.object(c, 'OUT', out), \
                    patch.object(c, 'account', return_value=('COMPLETED', '0:0')):
                self.assertFalse(c.process_arm(state, 'ada_ada', {'arms': {'ada_ada': ['NCM-998']}}))
            self.assertEqual(state['arms']['ada_ada']['status'], 'COMPLETED_FAILED_GATE')
            self.assertIsNone(state['arms']['ada_ada']['next_request'])
            self.assertEqual(state['arms']['ada_qwen'], other)

    def test_retry_requires_exact_own_state_and_uses_resident_frontier(self):
        with tempfile.TemporaryDirectory() as td:
            root, out = Path(td), Path(td) / 'campaign'
            (root / 'experiment-manifests').mkdir()
            (out / 'allocations').mkdir(parents=True)
            weights = root / 'weights'
            weights.mkdir()
            mp = root / 'experiment-manifests/NCM-998.json'
            c.save(mp, {'artifact_root': str(weights), 'segment_ends': [5000, 10000, 15000]})
            c.save(out / 'registration.json', {})
            c.save(out / 'allocations/77.json', {'manifest_sha256': c.sha(mp),
                    'registration_sha256': c.sha(out / 'registration.json'),
                    'current_end': 15000, 'last_completed_end': 10000})
            job = {'job_id': 77, 'request': {'arm': 'ada_ada', 'experiment_id': 'NCM-998', 'end': 5000, 'attempt': 1}}
            with patch.object(c, 'ROOT', root), patch.object(c, 'OUT', out):
                with self.assertRaisesRegex(ValueError, 'requires an exact own'):
                    c.exact_retry_request(job)
                (weights / 'resume.pt').write_bytes(b'checkpoint-fixture')
                with patch('brainncm.checkpoint_metadata_20261128.read_metadata',
                           return_value=({'manifest_sha256': c.sha(mp), 'state': {'update': 12600}}, 1)):
                    request = c.exact_retry_request(job)
                self.assertEqual(request['end'], 15000)
                self.assertEqual(request['attempt'], 2)
                self.assertEqual(request['arm'], 'ada_ada')
                with patch('brainncm.checkpoint_metadata_20261128.read_metadata',
                           return_value=({'manifest_sha256': 'foreign', 'state': {'update': 12600}}, 1)), \
                        self.assertRaises(ValueError):
                    c.exact_retry_request(job)


if __name__ == '__main__':
    unittest.main()
