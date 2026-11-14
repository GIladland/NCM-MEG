#!/usr/bin/env python3
"""Preregister the complete 2x2 coarse-supervision study before any update."""
import copy
import datetime
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from validate_clean_direct import sha

REMOTE = '/data/engs-pnpl/glandau/BrainNCM'
OUT = ROOT / 'campaign-status/collapse_day_20261107'


def write_new(path, value):
    if path.exists():
        raise FileExistsError('Immutable registration already exists: ' + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def main():
    if str(ROOT) != REMOTE:
        raise ValueError('Registration requires ARC provenance assets')
    if any((ROOT / f'experiment-manifests/NCM-{n}.json').exists() for n in range(209, 224)):
        raise FileExistsError('Study identifiers already exist')
    from clean_contender_support import audit_parent
    baseline_path = ROOT / 'experiment-manifests/NCM-196.json'
    proof = audit_parent(baseline_path, pending=True)
    base = json.loads(baseline_path.read_text())
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    objective = {'strict_word_weight': .2, 'all_word_weight': .1, 'margin_weight': 0.,
                 'margin_nll_gap': .2, 'code_reduction': 'per_position', 'margin_scope': 'coarse_level0_only'}
    arms = {
        'level_balanced': {'experiments': [f'NCM-{n}' for n in range(209, 213)],
            'baseline': 'NCM-196 balanced all/strict-word objective, same released-only initialization.',
            'principal_change': 'Replace per-position code CE with the mean of nine per-level mean CEs; all other objectives unchanged.',
            'objective': {**objective, 'code_reduction': 'per_level'}},
        'coarse_margin': {'experiments': [f'NCM-{n}' for n in range(213, 217)],
            'baseline': 'NCM-196 balanced all/strict-word objective; NCM-200 is the separate full-code-margin comparator.',
            'principal_change': 'Add weight.10 correct-versus-shifted-MEG NLL hinge, fixed.20 gap, on the first four code queries only.',
            'objective': {**objective, 'margin_weight': .1}},
        'level_balanced_coarse_margin': {'experiments': [f'NCM-{n}' for n in range(217, 221)],
            'baseline': 'NCM-216 coarse-margin arm, with only code CE aggregation changed; completes2x2 with196/212/216.',
            'principal_change': 'Replace per-position code CE with equal-per-level CE in the coarse-margin objective.',
            'objective': {**objective, 'code_reduction': 'per_level', 'margin_weight': .1}},
    }
    gates = [{'diagnostic_only': True}, {'matched_strict_f1_min': .8, 'worst_control_margin_min': .5},
             {'matched_strict_f1_min': .5, 'worst_control_margin_min': .25}, {'diagnostic_only': True}]
    contract = {'campaign': 'collapse_day_v1', 'registered_at_utc': now,
        'authorization': 'User: carry out the experiments for today, fight collapse while maintaining all/content-word F1.',
        'arms': arms, 'existing_baseline': {'experiment': 'NCM-196', 'manifest_sha256': sha(baseline_path)},
        'existing_comparators': ['NCM-192 strict words', 'NCM-200 all-code conditional margin', 'NCM-204 direct', 'NCM-206 frozen coarse'],
        'success_gates': gates, 'budgets': [2, 5000, 10000, 60000],
        'independent_released_restart_every_stage': True, 'gate_waivers': 0,
        'levels': [4, 6, 10, 14, 20, 26, 32, 40, 48],
        'code_loss': 'Mean across rows and positions per level, then equal mean over9 levels; per-position comparator preserves originalCE kernel.',
        'coarse_margin': 'Same active-row cyclic derangement as200; deterministic eval-mode paired forwards, gradients enabled. Onlyfirst4 queried-code labels contribute. Teacher-forced labels never enter generation.',
        'anti_collapse_scope': 'Target generic output across MEG inputs via coarse decisions; do not penalize repeated VQ IDs or reward uniqueness alone.',
        'deferred_sequence_training': 'Decoded-text sequence reward/unlikelihood is not part of this study; develop separately after conditioning arms. Repetition already largely removed by frozen206 decoding.',
        'technical_checks': 'Local pytest suite plus synthetic-only CPU numerical checks on ARC in the training environment; zero scientific updates or real-data generations.',
        'selection': 'Fixed60000 endpoint and every complete epoch preserved. Primary strict contentF1 versus strongest control; joint same-checkpoint F1 and collapse comparisons. No mixing peaks or outcome-dependent budgets.',
        'reporting': 'Both F1s, each condition/uplift plus duration control, unique/effective modes/top1/top10/repetition/empty, per-group, hitrows/types/WER and codeNLL perlevel. All400 are development exposed.',
        'coarse_decoding': {'221': 212, '222': 216, '223': 220,
            'policy': 'Identical NCM206 twelve proposals and code.25/repetition1 selector, no lexical ranking, no fitted update. Train32 all-condition replay and native400 equality mandatory before new pools.'},
        'execution': {'max_campaign_gpus': 4, 'qos': 'standard', 'smoke_wall': '00:45:00',
            'capacity4_wall': '08:00:00', 'capacity32_wall': '12:00:00', 'full_segment_wall': '06:00:00',
            'full_segment_endpoints': list(range(5000, 60001, 5000)), 'coarse_wall': '04:00:00',
            'infrastructure_retries_per_allocation': 1, 'retry_states': ['TIMEOUT', 'NODE_FAIL', 'PREEMPTED', 'BOOT_FAIL'],
            'initial_resource_lane': 'New serial smoke/capacity4 work precedes pendingNCM200 primary9291418; preserve its own199 scientific gate.',
            'remaining_resource_lane': 'After both initial new lane and NCM205 terminal9288737, serial capacity32 then round-robin full5000 segments, then frozen decoding. Reuses freed205 lane.',
            'active_writer_mutations': 0, 'minimum_prelaunch_free_GiB': 22, 'worker_atomic_state_floor_GiB': 5,
            'retention': 'Every new complete/interrupted full-state resume and all scores retained. Prospectively omit redundant last.pt exports; frozenVQ stays hash-pinned.',
            'cleanup': 'Standing2026-10-30 user policy, only obsolete completed113/114/115/117/119/128 capacity checkpoint files after livequeue/manifest/inode/baseline checks; retain all current clean gates.'},
        'observer': {'windows': 24, 'observations_per_window': 6, 'interval_seconds': 600,
            'expires_at_utc': (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=48)).isoformat(),
            'saved_artifacts_only': True, 'scientific_mutations': 0},
        'final_test_opened': False, 'public_pretraining_text_exposure': 'UNKNOWN'}
    contract_path = ROOT / 'experiment-manifests/collapse_day_v1.contract.json'
    write_new(contract_path, contract)
    files = ['brainncm/collapse_day_objective.py', 'scripts/validate_collapse_day.py', 'scripts/run_collapse_day.py',
        'scripts/evaluate_collapse_day.py', 'scripts/register_collapse_day.py', 'scripts/submit_collapse_day.py',
        'scripts/watch_collapse_day.py', 'scripts/cleanup_collapse_day_space.py', 'scripts/check_collapse_day_cpu.py', 'tests/test_collapse_day.py',
        'submit-jobs/collapse_day.sbatch', 'submit-jobs/collapse_day_coarse.sbatch', 'submit-jobs/watch_collapse_day.sbatch',
        'scripts/run_clean_loss_guarded.py', 'scripts/clean_contender_support.py', 'scripts/evaluate_clean_coarse.py',
        'scripts/cleanup_completed_capacity_weights.py', 'scripts/start_ncm204_early_transition.py',
        'brainncm/capacity_cache.py', 'brainncm/checkpoint_cadence.py', 'scripts/validate_no_meg_leak.py',
        'brainncm/coarse_code_branching.py', 'brainncm/soft_prefix_cfg.py', 'brainncm/lexical_candidate_ranking.py',
        'scripts/evaluate_soft_prefix_cfg.py', 'scripts/train_raw_meg_ncm_saturation_evalmode.py',
        'scripts/supervise_registered_overnight.py', 'experiment-manifests/NCM-196.json',
        'experiment-manifests/collapse_day_v1.contract.json']
    sources = {**base['sources'], **{p: sha(ROOT / p) for p in files}}
    for name, arm in arms.items():
        for phase, eid in enumerate(arm['experiments']):
            m = json.loads((ROOT / f'experiment-manifests/NCM-{193 + phase}.json').read_text())
            m.update(experiment_id=eid, campaign='collapse_day_v1', arm=name, registration_date=now,
                user_authorization=contract['authorization'], principal_change=arm['principal_change'],
                baseline=arm['baseline'], objective=arm['objective'], sources=sources,
                artifact_root=REMOTE + '/artifacts/' + eid, success_gate=gates[phase])
            predecessor = 'NCM-188' if phase == 0 else arm['experiments'][phase - 1]
            filename = ['READY.json', 'SMOKE_PASSED.json', 'PASSED_FITTED.json', 'PASSED_FITTED.json'][phase]
            status = ['PASSED', 'SMOKE_PASSED', 'PASSED_FITTED', 'PASSED_FITTED'][phase]
            m['runtime_prerequisite'] = {'experiment_id': predecessor, 'marker': REMOTE + '/artifacts/' + predecessor + '/' + filename,
                                        'allowed_status': [status]}
            if phase == 3:
                rid = eid.lower().replace('-', '') + '-' + name.replace('_', '-') + '-s82'
                m['wandb'].update(experiment_key=rid, run_id=rid,
                    run_name='Sherlock | ' + name.replace('_', ' ') + ' | released XSum | seed82')
            write_new(ROOT / f'experiment-manifests/{eid}.json', m)
    frozen_base = json.loads((ROOT / 'experiment-manifests/NCM-206.json').read_text())
    for number, parent_id in [(221, 212), (222, 216), (223, 220)]:
        parent = ROOT / f'experiment-manifests/NCM-{parent_id}.json'
        m = copy.deepcopy(frozen_base); eid = f'NCM-{number}'
        m.update(experiment_id=eid, campaign='collapse_day_frozen_v1', registration_date=now,
            user_authorization=contract['authorization'], sources=sources, data=base['data'], parents=base['parents'],
            principal_change=f'Apply exactlyNCM206 code/repetition decoding to cleanNCM{parent_id}60000, zero optimization.',
            baseline=f'NCM-{parent_id} native greedy at60000; same fixed decoder as206.',
            artifact_root=REMOTE + '/artifacts/' + eid, protocol_status='All own-arm independent fitted gates required.')
        m['parent_snapshot'] = {**m['parent_snapshot'], 'experiment_id': f'NCM-{parent_id}', 'manifest_sha256': sha(parent),
            'checkpoint': REMOTE + f'/artifacts/NCM-{parent_id}/resume.pt',
            'result': REMOTE + f'/artifacts/NCM-{parent_id}/result.json',
            'native_panel': REMOTE + f'/artifacts/NCM-{parent_id}/held_full_400.json'}
        rid = f'ncm{number}-clean-coarse-code-repeat-s82'
        m['wandb'].update(run_id=rid, experiment_key=rid, run_name=f'Sherlock | clean coarse | NCM{parent_id}60k | seed82')
        write_new(ROOT / f'experiment-manifests/{eid}.json', m)
    write_new(OUT / 'registration.json', {'registered_at_utc': now, 'authorization': contract['authorization'],
        'sources': sources, 'manifest_sha256': {f'NCM-{n}': sha(ROOT / f'experiment-manifests/NCM-{n}.json') for n in range(209, 224)},
        'lineage_audit': proof, 'scientific_updates_before_registration': 0, 'final_test_opened': False})
    print(json.dumps({'status': 'REGISTERED', 'trained_full_arms': [212, 216, 220], 'frozen_decoders': [221, 222, 223], 'gate_waivers': 0}))


if __name__ == '__main__':
    main()
