import ast
import copy
import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT/path)
    result = importlib.util.module_from_spec(spec); spec.loader.exec_module(result)
    return result


class CampaignTests(unittest.TestCase):
    def test_single_arm_original_gates_and_complete_sources(self):
        campaign = module('sequence_campaign_test', 'scripts/ada8_t5seq12_temp16_campaign_20261205.py')
        self.assertEqual(campaign.ARMS, ('ada_t5',))
        self.assertEqual(campaign.END, 55480)
        self.assertEqual(campaign.BASE, ['NCM-381','NCM-382','NCM-383','NCM-384'])
        self.assertEqual(campaign.PREFIX['total_tokens'], 36)
        self.assertEqual(campaign.PREFIX['secondary_target_width'], 512)
        self.assertEqual(campaign.PREFIX['secondary_alignment'], 'relative_token_progress_not_audio_time')
        self.assertFalse([p for p in campaign.FILES if not (ROOT/p).is_file()])
        plan = json.loads((ROOT/campaign.PLAN).read_text())
        original = json.loads((ROOT/'experiment-plans/dual_semantic36_20261203.json').read_text())
        self.assertEqual(plan['gates'], original['gates'])
        self.assertIn('Every completed full epoch1..40', plan['checkpoint_retention'])
        self.assertEqual(campaign.PREFIX['primary_semantic_tokens'], 8)
        self.assertEqual(campaign.PREFIX['secondary_semantic_tokens'], 12)
        self.assertEqual(campaign.PREFIX['temporal_tokens'], 16)
        self.assertEqual(plan['resources']['campaign_GPU_requests'], 1)

    def test_real_production_source_is_inspectable_and_proof_compiles(self):
        import inspect
        from brainncm.ada8_t5seq12_temp16_worker_source_20261205 import (
            training_main, calculate_dev_objective, calculate_secondary_route_diagnostic,
        )
        proof = module('sequence_proof_test', 'scripts/proof_ada8_t5seq12_temp16_20261205.py')
        ast.parse(proof.technical_source(training_main()))
        resized = proof.resize_function(calculate_dev_objective)
        self.assertEqual(resized.__name__, 'calculate_dev_objective')
        self.assertIn('ada8_t5seq12_temp16_20261205', inspect.getsource(calculate_dev_objective))
        self.assertIn('[1536, 7680]', inspect.getsource(calculate_secondary_route_diagnostic))
        self.assertIn('ordered = {c:', inspect.getsource(calculate_secondary_route_diagnostic))
        source = training_main()
        self.assertNotIn('early_checker', source)
        self.assertIn('legacy_gate_pass(after,m)', source)

    def test_json_roundtrip_objective_validates_without_scientific_mutation(self):
        campaign = module('sequence_campaign_schema_test', 'scripts/ada8_t5seq12_temp16_campaign_20261205.py')
        from brainncm.dual_semantic36_schema_view_20261203 import canonical_validation_view
        manifest = campaign.objective_manifest({}, {'primary':1.5,'secondary':.3})
        saved = json.loads(json.dumps(manifest, sort_keys=True)); before = copy.deepcopy(saved)
        view = canonical_validation_view(saved)
        self.assertEqual(saved, before)
        self.assertEqual(view['loss_telemetry']['component_weights'], saved['loss_telemetry']['component_weights'])
        self.assertEqual(view['loss_telemetry']['raw_and_weighted_components'], list(view['loss_telemetry']['component_weights']))


if __name__ == '__main__':
    unittest.main()
