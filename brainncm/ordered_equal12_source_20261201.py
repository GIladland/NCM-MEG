"""Exact-source reuse of the matched pooled campaign for the original ordered arm."""

from pathlib import Path
from .direct_equal12_source_20261201 import training_main, proof_main as pooled_proof


def proof_main(root):
    source = pooled_proof(root)
    source = source.replace('direct_equal12_campaign_20261201', 'ordered_equal12_campaign_20261201')
    source = source.replace('brainncm.direct_equal12_source_20261201', 'brainncm.ordered_equal12_source_20261201')
    source = source.replace('brainncm.direct_equal12_20261201', 'brainncm.ordered_equal12_replay_20261201')
    source = source.replace('verify_pooled_route', 'verify_ordered_route').replace('pooled_route', 'ordered_route')
    source = source.replace('DIRECT_EQUAL12_POOLED_PROOF_PASSED', 'ORDERED_EQUAL12_PROOF_PASSED')
    if source.count('ordered_route=verify_ordered_route(model,ss,ll)') != 1:
        raise ValueError('Bound ordered route proof site has changed')
    compile(source, '<ordered-equal12-proof>', 'exec')
    return source


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError('Matched campaign source site changed: ' + before)
    return source.replace(before, after)


def campaign_main(root):
    source = (Path(root) / 'scripts/direct_equal12_campaign_20261201.py').read_text()
    source = source.replace('Register and route the capacity-matched pooled-only 12+12 control.',
                            'Register and route the fresh ordered-bin 12+12 control.')
    # Included paths for the pooled template remain as explicitly bound sources.
    source = source.replace('from brainncm.direct_equal12_source_20261201 import', 'from brainncm.ordered_equal12_source_20261201 import')
    source = source.replace("OUT=ROOT/'campaign-status/direct_equal12_20261201';FAMILY='DIRECT_EQUAL12_POOLED_P05_38'",
                            "OUT=ROOT/'campaign-status/ordered_equal12_20261201';FAMILY='O768_EQUAL12_CC05_NOAUX'")
    source = source.replace("PLAN='experiment-plans/direct_equal12_pooled_20261201.json'",
                            "PLAN='experiment-plans/ordered_equal12_replay_20261201.json'")
    source = source.replace("TRAINER='scripts/train_direct_equal12_20261201.py'",
                            "TRAINER='scripts/train_ordered_equal12_20261201.py'")
    source = replace_once(source, "FILES=['scripts/direct_equal12_campaign_20261201.py', TRAINER, 'scripts/run_direct_equal12_20261201.py',",
        """FILES=['scripts/ordered_equal12_campaign_20261201.py', TRAINER, 'scripts/run_ordered_equal12_20261201.py',
 'brainncm/ordered_equal12_source_20261201.py', 'brainncm/ordered_equal12_replay_20261201.py',
 'scripts/direct_equal12_campaign_20261201.py','scripts/run_direct_equal12_20261201.py',""")
    source = source.replace('submit-jobs/direct_equal12_gpu_20261201.sbatch', 'submit-jobs/ordered_equal12_gpu_20261201.sbatch')
    source = source.replace('submit-jobs/direct_equal12_cpu_20261201.sbatch', 'submit-jobs/ordered_equal12_cpu_20261201.sbatch')
    source = source.replace('DIRECT_EQUAL12_ACTION', 'ORDERED_EQUAL12_ACTION').replace('PNT_DIRECT_equal12_', 'PNT_ORDERED_equal12_')
    source = source.replace('pnt-direct-equal12-pooled-p05-38-v1-native-s82', 'pnt-ordered-equal12-replay-p05-38-v1-native-s82')
    source = source.replace('O768 DIRECT pooled 12+12 p05 contrastive', 'O768 ordered 12+12 p05 contrastive replay')
    source = source.replace("arm_set='direct_equal12_20261201'", "arm_set='ordered_equal12_20261201'")
    source = source.replace("raise ValueError('Only the intended pooled route change is permitted')",
                            "raise ValueError('Original ordered architecture or optimization drift')")
    source = source.replace("if m['balanced_prefix']!={**base['balanced_prefix'],'temporal_mode':'pooled_repeat8'}:raise ValueError('Pooled-only bridge contract changed')",
                            "if m['balanced_prefix']!=base['balanced_prefix']:raise ValueError('Original ordered bridge contract changed')")
    source = replace_once(source, "  m['balanced_prefix']['temporal_mode']='pooled_repeat8'\n", "")
    source = source.replace('pool_capture_exact_repeat8', 'eight_ordered_masked_means_exact').replace("proof['pooled_route']", "proof['ordered_route']")
    source = source.replace('Missing pooled route proof', 'Missing ordered route proof')
    compile(source, '<matched-ordered-campaign>', 'exec')
    return source
