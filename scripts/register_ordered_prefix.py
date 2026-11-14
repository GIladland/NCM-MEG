#!/usr/bin/env python3
"""Register the MEG-only hybrid/ordered/width study before fitting."""
import datetime
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from validate_clean_direct import sha
from register_collapse_day import write_new
REMOTE = '/data/engs-pnpl/glandau/BrainNCM'
OUT = ROOT / 'campaign-status/ordered_prefix_20261108'
CONTRACT = 'experiment-manifests/ordered_prefix_v1.contract.json'
FILES = ['brainncm/ordered_prefix.py', 'brainncm/temporal_memory.py',
    'scripts/register_ordered_prefix.py', 'scripts/validate_ordered_prefix.py',
    'scripts/run_ordered_prefix.py', 'scripts/check_ordered_prefix.py',
    'scripts/submit_ordered_prefix.py', 'submit-jobs/ordered_prefix.sbatch', 'submit-jobs/ordered_prefix_preflight.sbatch',
    'scripts/run_collapse_day.py', 'scripts/run_clean_loss_guarded.py',
    'scripts/clean_contender_support.py', 'scripts/validate_no_meg_leak.py',
    'scripts/register_collapse_day.py', 'scripts/validate_clean_direct.py',
    'scripts/submit_joint_lexical.py', 'scripts/start_ncm204_early_transition.py',
    'brainncm/capacity_cache.py', 'brainncm/checkpoint_cadence.py',
    'scripts/supervise_registered_overnight.py', CONTRACT]


def main():
    if str(ROOT) != REMOTE:
        raise ValueError('ARC audit assets required')
    if any((ROOT / f'experiment-manifests/NCM-{n}.json').exists() for n in range(230, 242)):
        raise FileExistsError('Identifiers already registered')
    numerical = json.loads((OUT / 'numerical_checks.json').read_text())
    if numerical['status'] != 'PASSED' or not numerical['synthetic_only']:
        raise ValueError('Numerical preflight not passed')
    for rel, digest in numerical['source_sha256'].items():
        if sha(ROOT / rel) != digest:
            raise ValueError('Numerical check source changed: ' + rel)
    from clean_contender_support import audit_parent
    proof = audit_parent(ROOT / 'experiment-manifests/NCM-192.json', pending=True)
    baseline = json.loads((ROOT / 'experiment-manifests/NCM-192.json').read_text())
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    arms = {
        'pooled768': {'experiments': [f'NCM-{n}' for n in range(230, 234)],
            'architecture': {'mode': 'pooled', 'side_width': 768},
            'baseline': 'NCM192; the pooled branch also supplies the24-token comparator for ordered768.',
            'principal_change': 'Concatenate8 pooled-MEG bypass prefix tokens to the ordinary16 predicted-semantic tokens.'},
        'ordered768': {'experiments': [f'NCM-{n}' for n in range(234, 238)],
            'architecture': {'mode': 'ordered', 'side_width': 768},
            'baseline': 'NCM233 pooled768: same24 tokens, parameter shapes, initialization, losses and budgets.',
            'principal_change': 'Replace8 copies of pooledMEG by8 ordered true-length-masked bin means before the identical side bridge.'},
        'ordered3072': {'experiments': [f'NCM-{n}' for n in range(238, 242)],
            'architecture': {'mode': 'ordered', 'side_width': 3072},
            'baseline': 'NCM237 ordered768; all inputs and prefix counts unchanged.',
            'principal_change': 'Widen only the temporal side-bridge hidden representation768 to3072; ADA supervision stays1536.'}}
    contract = {'campaign': 'ordered_prefix_v1', 'registered_at_utc': now, 'arms': arms,
        'authorization': 'User2026-11-08: try alternative temporal capture without leaks, changed dimensionality and concatenatedMEG2SEM prefix tonight.',
        'budgets': [2, 5000, 10000, 60000],
        'success_gates': [{'diagnostic_only': True}, {'matched_strict_f1_min': .8, 'worst_control_margin_min': .5},
            {'matched_strict_f1_min': .5, 'worst_control_margin_min': .25}, {'diagnostic_only': True}],
        'initialization': 'Released XSum NCM/VQ, fresh encoder and all bridges each stage; NO fittedMEG2SEM/055/034 weights; capacity weights never promoted.',
        'shared_semantic_path': 'Same normalized MEG prediction1536 and16-token ADASoftPrefix as192; supervised ADA is a training label only.',
        'side_path': 'Conformer pooling-input sequence192 features; pooled attention output repeated8 times or8 ordered means. Flatten1536 -> LayerNorm -> Linear(width) -> GELU -> Linear(8*384).',
        'masking': 'Contiguous true-length mask required; average only valid frames. Adaptive bin floor-start/ceil-end permits boundary overlap and short windows. No external context, target length, acquisition time or neighboring recording.',
        'representation_limit': '3072 is a learned side hidden width, not added observations or guaranteed information gain; post-conformer channel width remains192. Ordered rows preserve multiple time locations before pooling.',
        'controls': 'Permute or circular-shift the complete packedMEG row, both branches together; training-only mean of complete packed rows; shared row dropout/null applies to both branches. Preserve duration control and every historical condition. Frequency strings retained as lexical reference; inherited conservative fitted gate unchanged.',
        'selection': 'Fixed60k and complete epoch trajectory; strict content uplift primary. Judge reduced whole-sentence collapse with content/all-word uplift, not unique sentences alone; no peak mixing.',
        'reporting': 'Both matched/shuffled F1s/uplifts, all conditions, unique/effective modes/top1/top10, repeats/empties, generated word/content types, correct content tokens/types/hit rows, examples.',
        'execution': {'max_campaign_gpus': 4, 'qos': 'standard', 'smoke_wall': '00:45:00',
            'capacity4_wall': '08:00:00', 'capacity32_wall': '12:00:00', 'full_segment_wall': '06:00:00',
            'infrastructure_retries': 1, 'worker_free_floor_GiB': 5,
            'overnight_scope': 'Register all gates; launch smoke and capacity4 tonight on one serial lane. If repaired227/228 primary remains unstarted, put the3 short smokes before it, preserving existing dependencies; otherwise append smokes after its retry. Capacity4 follows both repair and new smokes. Later capacity32/full remain registered, not submitted until storage and completed capacity4 are reviewed.',
            'retention': 'Complete exact resume for each stage, omit redundant last.pt; no old records deleted.'},
        'final_test_opened': False, 'public_pretraining_text_exposure': 'UNKNOWN'}
    write_new(ROOT / CONTRACT, contract)
    sources = {**baseline['sources'], **{rel: sha(ROOT / rel) for rel in FILES},
               'experiment-manifests/NCM-192.json': sha(ROOT / 'experiment-manifests/NCM-192.json')}
    for name, arm in arms.items():
        for phase, eid in enumerate(arm['experiments']):
            m = json.loads((ROOT / f'experiment-manifests/NCM-{189 + phase}.json').read_text())
            m.update(experiment_id=eid, campaign='ordered_prefix_v1', arm=name,
                registration_date=now, user_authorization=contract['authorization'],
                principal_change=arm['principal_change'], baseline=arm['baseline'], architecture=arm['architecture'],
                sources=sources, artifact_root=REMOTE + '/artifacts/' + eid,
                success_gate=contract['success_gates'][phase])
            m['parameter_group_details'] = {'conformer': 'Fresh original encoder, no hidden fitted branch.',
                'bridge': 'Original16-token semantic bridge plus fresh8-token side bridge and null tokens.',
                'ncm': 'Released transformer fine-tuned.', 'content_head': 'Strict presence supervision only; no all-word head.'}
            predecessor = 'NCM-188' if phase == 0 else arm['experiments'][phase - 1]
            filename = ['READY.json', 'SMOKE_PASSED.json', 'PASSED_FITTED.json', 'PASSED_FITTED.json'][phase]
            status = ['PASSED', 'SMOKE_PASSED', 'PASSED_FITTED', 'PASSED_FITTED'][phase]
            m['runtime_prerequisite'] = {'experiment_id': predecessor,
                'marker': REMOTE + '/artifacts/' + predecessor + '/' + filename, 'allowed_status': [status]}
            if phase == 3:
                rid = eid.lower().replace('-', '') + '-' + name + '-s82'
                m['wandb'].update(experiment_key=rid, run_id=rid,
                    run_name='Sherlock | hybrid ' + name + ' | clean released XSum | seed82')
            write_new(ROOT / f'experiment-manifests/{eid}.json', m)
    write_new(OUT / 'registration.json', {'registered_at_utc': now, 'sources': sources,
        'manifest_sha256': {f'NCM-{n}': sha(ROOT / f'experiment-manifests/NCM-{n}.json') for n in range(230, 242)},
        'lineage_audit': proof, 'numerical_checks_sha256': sha(OUT / 'numerical_checks.json'),
        'scientific_updates_before_registration': 0, 'final_test_opened': False})
    print(json.dumps({'status': 'REGISTERED', 'full_arms': [233, 237, 241], 'lineage_audit': proof}))


if __name__ == '__main__':
    main()
