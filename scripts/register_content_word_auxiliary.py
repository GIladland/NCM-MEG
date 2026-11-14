"""Freeze NCM-121--124 only after the training-only derived vocabulary audit."""
import copy
import json
from pathlib import Path
import hashlib
ROOT=Path(__file__).resolve().parents[1]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    base=json.loads((ROOT/'experiment-manifests/NCM-055.json').read_text())
    if any((ROOT/f'experiment-manifests/NCM-{n:03d}.json').exists() for n in range(121,125)):raise FileExistsError('immutable registrations exist')
    keep=['collapse_diagnostics','conformer_source','ncm034_epoch20','ncm034_manifest','raw_asset_audit','raw_metadata','raw_signals_manifest','raw_train_indices','raw_validation_indices','stage0_audit','stage0_ready','xsum_manifest']
    parents={k:base['parents'][k] for k in keep}
    sources=['scripts/train_content_word_auxiliary.py','scripts/validate_content_word_auxiliary.py',
        'scripts/register_content_word_auxiliary.py','scripts/build_content_word_trainer.py',
        'scripts/check_content_word_auxiliary_cpu.py','scripts/prepare_content_word_auxiliary.py',
        'brainncm/content_word_auxiliary.py','brainncm/checkpoint_io.py',
        'submit-jobs/content_word_auxiliary.sbatch','experiment-manifests/content_word_auxiliary_v1.contract.md',
        'scripts/train_dataset_indicator.py','scripts/evaluate_dataset_indicator.py','scripts/train_capacity.py',
        'scripts/train_validation_pilot.py','scripts/audit_legacy56_corpus.py','scripts/validate_dataset_indicator.py',
        'scripts/validate_sherlock_moth_ncm.py','brainncm/soft_prefix.py','brainncm/strict_content_words.py',
        'brainncm/generation_diagnostics.py','brainncm/wandb_validation_contract.py',
        'brainncm/dataset_indicator.py','brainncm/mixed_moth_dataset.py']
    for i,name in enumerate(sources):parents[f'source_{i}']={'path':str(ROOT/name),'sha256':sha(ROOT/name),'required_now':True}
    for name in ['vocabulary.json','direct_epoch44_reference.json','READY.json']:
        p=ROOT/'artifacts/content_word_auxiliary_v1'/name
        parents['derived_'+name]={'path':str(p),'sha256':sha(p),'required_now':True}
    baseline=json.loads((ROOT/'artifacts/content_word_auxiliary_v1/direct_epoch44_reference.json').read_text())
    for offset in range(4):
        n=121+offset;m=copy.deepcopy(base);phase=['smoke','capacity4','capacity32','full'][offset]
        m.update(experiment_id=f'NCM-{n:03d}',campaign='content_word_auxiliary_v1',registration_date='2026-10-30',status='REGISTERED',
            stage=['1-content-word-smoke','2a-content-word-capacity4','2b-content-word-capacity32','3-content-word-fixed60k'][offset],
            parents=copy.deepcopy(parents),artifact_root=str(ROOT/f'artifacts/NCM-{n:03d}'),
            question='Does training-only strict content-word supervision improve literal content and collapse over direct epoch44?',
            principal_change='Add weight.20 balanced strict-word presence loss from mean MEG prefix and a training-only auxiliary head.',
            baseline='Fixed deterministic NCM-069 epoch44 on the identical development-exposed400 rows.',
            no_exact_generation=True,test_lock_state='LOCKED_UNAVAILABLE',
            objective={'kind':'strict_content_word_presence','weight':.20,'minimum_document_frequency':2,'head_seed':10082,'dropped_rows':'excluded'},
            completion_gate={'optimizer_updates':[2,5000,10000,60000][offset],'early_stopping':False,
                'evaluation_updates':[[2],list(range(500,5001,500)),list(range(500,10001,500)),[]][offset]},
            success_gate=({'matched_strict_f1_min':[.8,.5][offset-1],'worst_control_margin_min':[.5,.25][offset-1]} if offset in (1,2) else {'diagnostic_only':True}),
            source_revision='Individual runtime source hashes bound in parents',
            user_authorization='2026-10-30 user requests one additional anti-collapse/content-word experiment.',
            text_exposure_policy='Only original Sherlock training text supplies code/ADA/strict-word labels. The auxiliary head never enters generation; validation text scorer-only; all protected panels closed.',
            trainable_parameters=base['trainable_parameters']+['training-only384-to-vocabulary strict-word auxiliary head'],
            initialization={'conformer':'fresh seed82','bridge_ncm_vq':'fixed NCM-034 epoch20; independent restart per stage','auxiliary_head':'local CPU generator10082; no global RNG consumption'},
            scheduler_segments={'segment_end_updates':list(range(5000,60001,5000)) if offset==3 else [],'qos':'standard','max_campaign_gpus':2},
            selection_rule='Fixed registered endpoint; all development trajectories preserved; no outcome-dependent stopping or budget changes.',
            development_reference=baseline)
        m['data'].update(validation_rows=400,moth_rows=0,selection_root=str(ROOT/'artifacts/NCM-046'),
                         vocabulary_path=str(ROOT/'artifacts/content_word_auxiliary_v1/vocabulary.json'))
        pred='NCM-046' if offset==0 else f'NCM-{n-1:03d}'
        marker=['READY.json','SMOKE_PASSED.json','PASSED_FITTED.json','PASSED_FITTED.json'][offset]
        required=['PASSED','SMOKE_PASSED','PASSED_FITTED','PASSED_FITTED'][offset]
        m['runtime_prerequisite']={'marker':str(ROOT/'artifacts'/pred/marker),'allowed_status':[required],'experiment_id':pred}
        m['prerequisites']={'previous_stage':copy.deepcopy(m['runtime_prerequisite'])}
        m['wandb']={'entry_role':'shared_experiment_run','project':'Principled_BrainNCM','entity':'giladland-university-of-oxford',
            'group':'ncm095-unified-validation-trajectories','experiment_key':'content_word_auxiliary_s82',
            'run_id':'ncm124-content-word-auxiliary-s82','run_name':'Sherlock | content-word auxiliary loss | seed82',
            'schema':'validation400_simple_v1','phase':phase,'resume':'allow_exact_identity_only','publish_gate_trajectory':False}
        if offset==3:m['wandb'].update(trajectory_panel='validation400',trajectory_frequency='every_complete_epoch')
        for key in ['operational_recovery','scope_replacement','supersedes','user_override']:m.pop(key,None)
        (ROOT/f'experiment-manifests/NCM-{n:03d}.json').write_text(json.dumps(m,indent=2,sort_keys=True)+'\n')
    print('REGISTERED NCM-121--124')

if __name__=='__main__':main()
