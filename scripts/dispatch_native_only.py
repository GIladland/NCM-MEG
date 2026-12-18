#!/usr/bin/env python3
"""Keep the existing gate/segment dispatchers; route future work native-only."""
import argparse
import importlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from brainncm.native_only_execution import verify_registration, amendment

MODULES = {'existing': 'dispatch_noada_priority_v3', 'dual': 'dispatch_dual_encoder',
           'contrastive_cc10': 'dispatch_contrastive_code_corruption'}
MODEL_SCRIPTS = {'submit-jobs/contrastive_only_model.sbatch', 'submit-jobs/dual_encoder_model.sbatch',
                 'submit-jobs/contrastive_corruption_model.sbatch'}
ROUTE_SCRIPTS = {'submit-jobs/noada_priority_v3.sbatch', 'submit-jobs/dual_encoder_route.sbatch',
                 'submit-jobs/contrastive_corruption_route.sbatch'}


def rewrite_submission(args, lane):
    result = list(args)
    if result and result[0] == 'sbatch':
        if result[-1] in MODEL_SCRIPTS:
            result[-1] = 'submit-jobs/native_only_model.sbatch'
        elif result[-1] in ROUTE_SCRIPTS:
            result[-1] = 'submit-jobs/native_only_route.sbatch'
            export = '--export=ALL,NCM_NATIVE_ONLY_LANE=' + lane
            positions = [i for i, item in enumerate(result) if item.startswith('--export=')]
            if positions:
                result[positions[0]] = export
            else:
                result.insert(-1, export)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lane', choices=MODULES, required=True)
    lane = parser.parse_args().lane
    registration = verify_registration()
    module = importlib.import_module(MODULES[lane])
    backend = module.base if lane == 'existing' else module
    original_run, original_save = backend.run, backend.save
    def run(args):
        rewritten = rewrite_submission(args, lane)
        if isinstance(args, list):
            args[:] = rewritten
        return original_run(rewritten)
    def save(path, value):
        if isinstance(value, dict) and Path(path).name.startswith('lane_'):
            value = {**value, 'native_only_execution_amendment': amendment(registration)}
        return original_save(path, value)
    backend.run, backend.save = run, save
    module.main()


if __name__ == '__main__':
    main()
