"""Boundary checks for population changes, target isolation and admission policy."""
import ast,inspect,json,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from brainncm.t5_scaling_runtime_20261207 import production_source,namespace,technical_source,score_outputs
from t5_scaling_worker_20261207 import proof_source,resize_function
class ScalingExecution(unittest.TestCase):
    def test_production_population_only(self):
        a=production_source(278);b=production_source(1027)
        self.assertEqual(ast.dump(ast.parse(a)),ast.dump(ast.parse(b.replace('1027','278'))))
        self.assertIn("horizon=int(m['optimizer']['cosine_horizon'])",b)
        self.assertNotIn('validation278',b)
        self.assertIn('secondary_cont',b);self.assertIn('retain_model_checkpoint',b)
    def test_both_actual_proofs_compile(self):
        for n in [278,1027]:
            source=proof_source(n);compile(source,'<proof>','exec')
            self.assertIn("{**m,'phase':'technical_training32'}",source)
            self.assertNotIn('        verify_pack,',source)
            self.assertIn('all9level_control_loss_reload_exact',source)
            technical=technical_source(production_source(n));compile(technical,'<technical>','exec')
            self.assertIn('len(val)!=32',technical);self.assertIn('COMPLETED_TECHNICAL4',technical)
            ns=namespace(n);f=resize_function(ns['calculate_dev_objective']);self.assertIn('count != 32',inspect.getsource(f))
    def test_1027_control_policy_including_recordings(self):
        targets=['Holmes spoke Watson']*1027;groups=['a']*402+['b']*625
        outputs={c:['nothing']*1027 for c in ['matched','circular','shuffled','duration_matched','absent','mean_prediction']};outputs['frequency_prior']=targets
        r=score_outputs(outputs,targets,groups)
        for p in [r,*r['per_group'].values()]:
            self.assertNotEqual(p['worst_control'],'frequency_prior');self.assertNotEqual(p['legacy_core_lexical_v1']['worst_control'],'frequency_prior')
            self.assertLess(p['content_v2_frequency_inclusive_margin'],0)
    def test_native278_scoring_remains_exact(self):
        from brainncm.qwen8b_11k_metrics_20261130 import score_outputs as old
        targets=['Holmes spoke Watson']*278;groups=['a']*139+['b']*139
        outputs={c:['nothing']*278 for c in ['matched','circular','shuffled','duration_matched','absent','mean_prediction']};outputs['frequency_prior']=targets
        self.assertEqual(score_outputs(outputs,targets,groups),old(outputs,targets,groups))
    def test_no_repeated_long_capacity_or_larger_auto_admission(self):
        plan=json.loads((ROOT/'experiment-plans/t5_scaling_execution_20261207.json').read_text());self.assertEqual(plan['first_pass_seed'],84)
        for n in ['22184','33276']:self.assertIn('USER_REVIEW',plan['scales'][n]['launch_policy'])
        import t5_scaling_campaign_20261207 as c
        self.assertIn("if cell['training_rows']>11092:raise ValueError",inspect.getsource(c.submit_gpu))
        self.assertIn('len(inv)>4',inspect.getsource(c.submit_gpu))
        self.assertIn('STOPPED_EXECUTION_FAILURE',inspect.getsource(c.tick))
    def test_lower_label_override_has_no_generation_path(self):
        import t5_scaling_worker_20261207 as w
        src=inspect.getsource(w.install_rows);self.assertIn('self.ada=np.load',src)
        self.assertNotIn('generate(',src);self.assertNotIn('predict(',src)
        self.assertIn('HOLD_PAIRED_NATIVE84_COEFFICIENTS_FIXED',inspect.getsource(w.calibrate))
if __name__=='__main__':unittest.main()
