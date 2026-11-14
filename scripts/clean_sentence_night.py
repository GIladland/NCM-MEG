"""Hash-bound clean frozen sentence-collapse comparisons, NCM227/228."""
import copy
import datetime
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from validate_clean_direct import sha
from submit_joint_lexical import save

OUT = ROOT / 'campaign-status/clean_sentence_night_20261107'
POOL = ROOT / 'artifacts/clean_coarse_direct_v1/candidate_pools.json'
PARENT_SHA = '349276080be6640cb761746a41ee836b5c7bec46a2e820bd1fd23267477c5a72'
POOL_SHA = '356a39b8d80528d15c566e7f761018bf0a739e32e16809ef20e0cc2405c062ed'
ARMS = {
    227: ('conditional-code12', 'Replace absolute code likelihood by conditional minus training-mean code likelihood on the unchanged twelve candidates.'),
    228: ('first-level-cfg14', 'Add first-level CFG strengths0.5 and1.0 to the original twelve candidates; unchanged code/repetition selector and later CFG1.'),
}


def register():
    from clean_contender_support import validate_decoder
    base, audit = validate_decoder(ROOT / 'experiment-manifests/NCM-206.json', pending=False)
    if sha(base['parent_snapshot']['checkpoint']) != PARENT_SHA or sha(POOL) != POOL_SHA:
        raise ValueError('Retained baseline bytes changed')
    if any((ROOT / f'experiment-manifests/NCM-{n}.json').exists() for n in ARMS):
        raise FileExistsError('Immutable night arms already registered')
    sources = dict(base['sources'])
    sources.update({p: sha(ROOT / p) for p in [
        'scripts/clean_sentence_night.py', 'scripts/run_clean_sentence_night.py',
        'scripts/submit_clean_sentence_night.py', 'scripts/report_clean_sentence_night.py',
        'submit-jobs/clean_sentence_night.sbatch', 'tests/test_clean_sentence_night.py',
        'brainncm/coarse_followup.py', 'brainncm/collapse_diagnostics.py',
        'brainncm/frozen_text_metrics.py', 'brainncm/strict_content_words.py',
        'scripts/evaluate_clean_coarse.py', 'scripts/clean_contender_support.py',
        'scripts/watch_clean_sentence_night.py', 'submit-jobs/watch_clean_sentence_night.sbatch',
        'scripts/check_clean_sentence_night.py',
    ]})
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    for n, (suffix, change) in ARMS.items():
        m = copy.deepcopy(base)
        rid = f'ncm{n}-clean-{suffix}-s82'
        m.update(experiment_id=f'NCM-{n}', campaign='clean_sentence_night_v1',
            registration_date=now, status='REGISTERED',
            user_authorization='2026-11-07: user grants the night for experiments following requested sentence-collapse/CFG comparisons.',
            principal_change=change, baseline='NCM-206 exact clean NCM-204 update60000', sources=sources,
            artifact_root=str(ROOT / f'artifacts/NCM-{n}'),
            primary_metric='Strict generated content F1 relative to strongest registered generative control; preserve legacy all-condition margin separately.',
            reporting_priority=['content and all-word matched/shuffled F1 and uplift', 'effective sentence modes',
                'top1/top5/top10 sentence shares', 'unique sentences', 'correct content tokens/types/hit rows',
                'generated all/content vocabulary', 'adjacent repeats and empties'],
            decision_rule={'descriptive_candidate_retention_only': True,
                'content_guard': 'Matched strict-content F1 and matched-minus-shuffled uplift both at least NCM206.',
                'sentence_improvement': 'Effective modes increase and top1/top5/top10 shares do not increase.',
                'all_word_guard': 'Matched all-word F1 and matched-minus-shuffled uplift both at least NCM206.',
                'tradeoffs': 'Preserve and report every failed guard; no formal pass or automatic promotion.'},
            controls_note='frequency_prior is a lexical reference only; retain legacy values without treating it as a generative control.',
            intervention={'candidate_count': 12 if n == 227 else 14,
                'first_level_strengths': [] if n == 227 else [.5, 1.],
                'code_score': 'conditional_minus_training_mean' if n == 227 else 'conditional',
                'code_weight': .25, 'repeat_weight': 1., 'lexical_weight': 0.,
                'later_cfg': 1., 'tie_break': 'first maximum in original order',
                'train_mean': 'Predicted conditions of all11315 training rows only, same frozen conformer.',
                'generation_inputs': 'MEG predictions or registered negatives; self-generated codes only for ranking.',
                'original12_replay_tolerance': 1e-4},
            resources={'wall_hours_per_attempt': 6, 'max_infrastructure_retries': 1,
                'max_campaign_gpus': 4, 'qos': 'standard', 'gpu_lanes': 1},
            fixed_inputs={str(POOL.relative_to(ROOT)): POOL_SHA,
                'artifacts/NCM-206/validation400.json': sha(ROOT / 'artifacts/NCM-206/validation400.json'),
                'artifacts/clean_coarse_direct_v1/seal.json': sha(ROOT / 'artifacts/clean_coarse_direct_v1/seal.json'),
                'artifacts/clean_coarse_direct_v1/COMPLETED.json': sha(ROOT / 'artifacts/clean_coarse_direct_v1/COMPLETED.json'),
                'artifacts/NCM-172/result.json': sha(ROOT / 'artifacts/NCM-172/result.json')})
        m['parent_snapshot']['checkpoint_sha256'] = PARENT_SHA
        m['proposal_policy'] = 'Original NCM206 four CFG anchors plus eight coarse branches; NCM228 adds two first-level guided proposals.' if n == 228 else base['proposal_policy']
        m['selection_rule'] = m['intervention']
        m['completion_gate'].update(original12_all400_all_routes_equal_baseline=True,
            original12_conditional_likelihood_tolerance=1e-4, both_arms_complete=True)
        m['wandb'].update(run_id=rid, experiment_key=rid, run_name=f'Sherlock | clean {suffix} | NCM20460k | seed82')
        save(ROOT / f'experiment-manifests/NCM-{n}.json', m)
    receipt = {'registered_at_utc': now, 'sources': sources, 'lineage_audit': audit,
        'manifest_sha256': {f'NCM-{n}': sha(ROOT / f'experiment-manifests/NCM-{n}.json') for n in ARMS},
        'parent_checkpoint_sha256': PARENT_SHA, 'final_test_opened': False}
    receipt['observer']={'windows':12,'observations_per_window':6,'interval_seconds':600,
        'expires_at_utc':(datetime.datetime.now(datetime.timezone.utc)+datetime.timedelta(hours=24)).isoformat(),
        'gpus':0,'scientific_mutations':0}
    save(OUT / 'registration.json', receipt)
    return receipt


def registration():
    r = json.loads((OUT / 'registration.json').read_text())
    for p, digest in r['sources'].items():
        if sha(ROOT / p) != digest:
            raise ValueError('Night source drift: ' + p)
    for eid, digest in r['manifest_sha256'].items():
        if sha(ROOT / f'experiment-manifests/{eid}.json') != digest:
            raise ValueError('Night manifest drift: ' + eid)
    return r


def validate_decoder(path, pending=False):
    r = registration()
    m = json.loads(Path(path).read_text())
    if m['experiment_id'] not in r['manifest_sha256'] or sha(path) != r['manifest_sha256'][m['experiment_id']]:
        raise ValueError('Unregistered night manifest')
    from clean_contender_support import validate_decoder as original
    base, audit = original(ROOT / 'experiment-manifests/NCM-206.json', pending=False)
    for key in ['data', 'parents', 'controls', 'additional_control', 'trainable_parameters', 'optimizer_updates']:
        if m[key] != base[key]:
            raise ValueError('Clean boundary changed: ' + key)
    if m['final_test_opened'] or m['parent_snapshot']['update'] != 60000:
        raise ValueError('Frozen endpoint/test lock differs')
    if sha(m['parent_snapshot']['checkpoint']) != PARENT_SHA:
        raise ValueError('Frozen parent changed')
    for p, digest in m['fixed_inputs'].items():
        if sha(ROOT / p) != digest:
            raise ValueError('Frozen input drift: ' + p)
    return m, audit


def assert_original_pool(routes, maps):
    saved = json.loads(POOL.read_text())
    if maps != saved['maps'] or set(routes) != set(saved['routes']):
        raise ValueError('Original control maps/routes differ')
    for name, rows in routes.items():
        if len(rows) != 400 or len(saved['routes'][name]) != 400:
            raise ValueError('Original12 incomplete panel')
        for row, old in zip(rows, saved['routes'][name]):
            if len(row['candidates']) != 14 or len(old['candidates']) != 12:
                raise ValueError('Wrong original/expanded candidate count')
            if row['baseline_text'] != old['control_text'] or row['baseline_index'] != old['control_index']:
                raise ValueError('Original12 selection changed')
            for c, prior in zip(row['candidates'][:12], old['candidates']):
                if any(c[k] != prior[k] for k in ['text', 'proposal', 'generated_codes']):
                    raise ValueError('Original12 generation changed')
                if abs(c['code_mean_logp'] - prior['code_mean_logp']) > 1e-4:
                    raise ValueError('Original12 conditional likelihood drift')


if __name__ == '__main__':
    if sys.argv[1:] == ['--register']:
        r = register()
        print(json.dumps({'status': 'REGISTERED', 'manifests': r['manifest_sha256']}))
    else:
        for n in ARMS:
            validate_decoder(ROOT / f'experiment-manifests/NCM-{n}.json')
        print('VALID clean sentence night')
