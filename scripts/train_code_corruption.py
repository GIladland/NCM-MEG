#!/usr/bin/env python3
"""noADA COMBINED + training-only conditioning-code corruption p10."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import train_principled as original
from brainncm.code_corruption_runtime import Models
from brainncm.no_ada_runtime import Rows
from brainncm.code_corruption_source import transformed_main


def score_outputs(outputs, targets, groups):
    result = original.score_outputs(outputs, targets, groups)
    if len(targets) == 278:
        # User-directed v2 interpretation applies to full development only.
        # Preserve original fitted gates and every original absolute operand.
        result['legacy_frequency_inclusive_margin'] = result['margin']
        result['legacy_frequency_inclusive_worst_control'] = result['worst_control']
        controls = ['shuffled', 'circular', 'duration_matched', 'absent', 'mean_prediction']
        worst = max(controls, key=lambda c: result['strict_f1'][c])
        result.update(worst_control=worst, worst_control_f1=result['strict_f1'][worst],
                      margin=result['strict_f1']['matched']-result['strict_f1'][worst],
                      primary_control_policy='capability_matched_epoch_selection_v2',
                      frequency_prior_role='PRIVILEGED_TRAINING_CORPUS_STATISTICS_LEXICAL_REFERENCE')
    return result


def verify(path):
    m = original.verify(path)
    plan = json.loads((ROOT / 'experiment-plans/noada_conditioning_code_corruption_v1.json').read_text())
    if m.get('arm_set') != plan['campaign'] or m['family'] != 'NAD_COMBINED':
        raise ValueError('Wrong conditioning-code corruption arm')
    if m.get('ADA_supervision') != plan['ADA_supervision']:
        raise ValueError('NoADA policy changed')
    if m.get('conditioning_code_corruption') != plan['conditioning_code_corruption']:
        raise ValueError('Corruption probabilities/labels/evaluation policy changed')
    if m.get('transformed_main_sha256') != hashlib.sha256(transformed_main().encode()).hexdigest():
        raise ValueError('Corruption training implementation changed')
    if m['seed'] != 82 or m['strict_weight'] != .2:
        raise ValueError('Seed focus or objective changed')
    return m


def main():
    namespace = dict(vars(original))
    namespace.update(Models=Models, Rows=Rows, verify=verify, score_outputs=score_outputs)
    exec(compile(transformed_main(), __file__, 'exec'), namespace)
    namespace['main']()


if __name__ == '__main__':
    main()
