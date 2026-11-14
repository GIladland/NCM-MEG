"""Run synthetic CPU checks and full provenance preflight on an allocated worker."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from clean_sentence_night import OUT,register,validate_decoder
from submit_joint_lexical import save
from validate_clean_direct import sha


def main():
    spec=importlib.util.spec_from_file_location('night_checks',ROOT/'tests/test_clean_sentence_night.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    tests=unittest.defaultTestLoader.loadTestsFromTestCase(module.CleanSentenceNightTests)
    result=unittest.TextTestRunner(verbosity=2).run(tests)
    receipt={'status':'PASSED' if result.wasSuccessful() else 'FAILED','tests_run':result.testsRun,
        'failures':len(result.failures),'errors':len(result.errors),'slurm_job_id':os.environ.get('SLURM_JOB_ID'),
        'synthetic_only':True,'scientific_optimizer_updates':0,'real_data_generations':0,'final_test_opened':False}
    save(OUT/'technical_cpu_checks.json',receipt)
    if not result.wasSuccessful():raise RuntimeError('CPU checks failed before registration')
    if not (OUT/'registration.json').exists():register()
    proofs=[validate_decoder(ROOT/f'experiment-manifests/NCM-{n}.json')[1] for n in [227,228]]
    receipt.update(registration_sha256=sha(OUT/'registration.json'),lineage_audits=proofs)
    save(OUT/'cpu_checks.json',receipt)
    from report_clean_sentence_night import report
    baseline=report(baseline_only=True)
    print(json.dumps({'status':'PREFLIGHT_PASSED','tests_run':result.testsRun,
        'baseline_availability':baseline['baseline_pool_availability']['conditions']['matched']}),flush=True)


if __name__=='__main__':main()
