#!/usr/bin/env python3
"""Immutable execution registration after the user's start-now instruction."""
import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REMOTE = '/data/engs-pnpl/glandau/BrainNCM'


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    folder = ROOT/'campaign-status/principled_start_20261110'
    receipt = json.loads((folder/'stop_summary.json').read_text())
    if receipt['status'] != 'STOPPED_BY_USER' or receipt['remaining_scoped_jobs']:
        raise ValueError('Old workload has not stopped')
    parents = json.loads((folder/'upstream_identities.json').read_text())
    sources = ['scripts/prepare_principled_assets.py', 'scripts/register_principled_assets.py',
               'tests/test_principled_assets.py', 'submit-jobs/principled_assets.sbatch',
               'brainncm/strict_content_words.py', 'brainncm/duration_matched_control.py',
               'experiment-plans/principledNCMtests_v1.json',
               'experiment-plans/epoch_selection_validation278_v1.json', 'NO_MEG_LEAK_POLICY.md']
    m = {'experiment_id': 'NCM-261', 'campaign': 'principledNCMtests_v1',
         'stage': '0-principled-assets', 'registered_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
         'user_authorization': '2026-11-10: stop all current BrainNCM work and START PrincipledNCM Trials NOW, aiming for results by end of week. Supersedes planning-only and preserve-running-job clauses; scientific gates and closed confirmation remain.',
         'principal_change': 'Fresh recording split, corpus eligibility and training-only normalization for the approved clean campaign.',
         'baseline': 'NCM188 historical400 development assets; no fitted normalizer or model is reused.',
         'source_assets': '/data/engs-pnpl/glandau/elf-cache/pbd001_simple_sentence_meg2sem_20261018',
         'artifact_root': REMOTE+'/artifacts/NCM-261', 'sources': {p:sha(ROOT/p) for p in sources},
         'parents': parents, 'optimizer_updates': 0, 'new_generations': 0,
         'trainable_parameter_groups': [], 'fitted_artifacts': ['Training-only306-channel mean/std'],
         'eligibility': 'Rebuild from pre-word-filter raw inventory; unchanged deterministic corpus tiers, timing agreement, <=10sec with .5sec tail. Exclude held recordings before new frequency>=5 criterion. Purge exact/eightgram and >=.8 fivegram Jaccard overlap. Preserve all278/345 prespecified held rows; reject overlength without truncation.',
         'supervised_ADA': 'Existing row-independent text embeddings are labels only. Do not read old selected-word targets, fitted projections or MEG caches; no new embedding API request.',
         'normalization': 'Recompute full recording moments from training H5 values only; ignore all cached H5 means/stds. Audit canonical aliases before fitting and stat identities before/after each streamed recording.',
         'split': {'validation': {'0:11:Sherlock1:2':55,'0:3:Sherlock9:1':223},
                   'locked_confirmation': {'0:12:Sherlock1:2':39,'0:6:Sherlock8:1':306},
                   'excluded_recording': '0:11:Sherlock9:1', 'training_expected_before_new_purge':11092,
                   'actual_training_count': 'Determined by registered audit; bind to later scientific manifests before fitting models.'},
         'completion_gate': {'status':'PASSED', 'requirement':'Source hashes, eligibility, row/group/canonical recording exclusions, isolated artifacts, recomputed normalization, length audits and frozen control maps; write hash-bound READY only after all pass.'},
         'controls': ['No generations; audit fixed circular/shuffled/duration maps for validation278'],
         'primary_metric': 'Provenance/recording exclusion pass; generated strict-content endpoint applies to later stages.',
         'wandb': {'entry_role':'disabled_shared_asset_audit','project':'Principled_BrainNCM'},
         'execution': {'CPU':4, 'memory_GiB':16, 'GPUs':0, 'walltime':'04:00:00', 'qos':'standard',
                       'retry':'None automatically: inspect failure and register any exact continuation.'},
         'test_lock_state':'LOCKED_UNAVAILABLE', 'confirmation_evaluated':False, 'final_test_opened':False,
         'public_pretraining_text_exposure':'UNKNOWN'}
    destination = ROOT/'experiment-manifests/NCM-261.json'
    if destination.exists():
        raise FileExistsError(destination)
    destination.write_text(json.dumps(m,indent=2,sort_keys=True)+'\n')
    launch = {'campaign':'principledNCMtests_v1','status':'STARTED_ASSET_AUDIT_REGISTERED',
              'start_date_local':'2026-11-10','timezone':'Europe/London',
              'user_authorization':m['user_authorization'],
              'prepared_plan_sha256':sha(ROOT/'experiment-plans/principledNCMtests_v1.json'),
              'asset_experiment':'NCM-261','asset_manifest_sha256':sha(destination),
              'old_workload_stop_receipt':receipt['receipt'],
              'families':['O768','O3072','DIRECT','T5O768'],'seeds':[82,83],
              'budget_full_epochs':60,'max_GPUs':4,
              'target_results_date_local':'2026-11-13',
              'deadline_note':'Target, not guaranteed. Publish measured runtime/queue projection; do not weaken gates/budgets to meet it.',
              'required_next':['NCM261 pass','implementation/interface/telemetry checks','per-family/per-seed independent technical and fitted gates','fresh full training','validation-only selection and lock'],
              'confirmation_opened':False,'new_training_jobs_submitted':0}
    path = folder/'launch_registration.json'
    if path.exists(): raise FileExistsError(path)
    path.write_text(json.dumps(launch,indent=2)+'\n')
    print(json.dumps(launch,indent=2))


if __name__=='__main__': main()
