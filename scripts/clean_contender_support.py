"""Complete-lineage guard for existing clean loss arms and frozen decoders."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
OUT=ROOT/'campaign-status/clean_contenders_20261107'
from validate_clean_direct import sha


def registration():
    r=json.loads((OUT/'registration.json').read_text())
    for rel,digest in r['sources'].items():
        if sha(ROOT/rel)!=digest:raise ValueError('Contender execution source drift: '+rel)
    for eid,digest in r['manifest_sha256'].items():
        if sha(ROOT/f'experiment-manifests/{eid}.json')!=digest:raise ValueError('Contender manifest drift: '+eid)
    return r


def audit_recording_boundaries(rows,groups,train,dev):
    from validate_no_meg_leak import check_recordings
    if set(train)&set(dev):raise ValueError('MEG row overlap')
    if {groups[i] for i in train}&{groups[i] for i in dev}:raise ValueError('MEG recording-group overlap')
    # File identity depends on the raw path, not the selected window. Check
    # every distinct path/alias once after checking full row/group membership.
    def representatives(indices):
        by_path={}
        for i in indices:by_path.setdefault(rows[i]['h5'],i)
        return list(by_path.values())
    left,right=representatives(train),representatives(dev)
    check_recordings(rows,groups,left,right)
    return {'distinct_training_raw_paths':len(left),'distinct_development_raw_paths':len(right)}


def audit_parent(path,pending=False):
    import numpy as np
    from validate_no_meg_leak import validate_initialization
    m=json.loads(Path(path).read_text())
    if m['campaign']=='joint_lexical_v1':
        from validate_joint_lexical import validate
    elif m['campaign']=='clean_direct_retrain_v1':
        from validate_clean_direct import validate
    else:raise ValueError('Unregistered clean fitted lineage')
    m=validate(path,pending=pending);validate_initialization(m)
    assets=Path(m['data']['assets']);selection=Path(m['data']['selection_root'])
    train=np.load(selection/'train_indices.npy').astype(int).tolist()
    dev=np.load(assets/'validation_indices.npy').astype(int).tolist()
    with np.load(assets/'metadata.npz',allow_pickle=True) as z:groups=[str(x) for x in z['group']]
    signals=json.loads((assets/'signals.json').read_text())
    boundary=audit_recording_boundaries(signals['rows'],groups,train,dev)
    for name,count in [('capacity4',4),('capacity32',32)]:
        indices=np.load(selection/(name+'_indices.npy')).astype(int).tolist()
        if len(indices)!=count or not set(indices)<=set(train):raise ValueError('Probe outside training')
    original=json.loads((assets/'audit.json').read_text());a=json.loads((selection/'audit.json').read_text())
    if (len(train)!=11315 or len(dev)!=400 or original['normalization_recordings']!=105
            or a['train_recordings']!=105 or original.get('confirmation_used_for_fitting') is not False
            or original.get('confirmation_used_for_selection') is not False
            or 'training recordings only' not in signals['normalization']):
        raise ValueError('Normalization/population/protected-data provenance changed')
    source=Path(m['parents']['normalization_preparation_source']['path']).read_text()
    if 'recording_paths = sorted({rows[int(index)]["h5"] for index in train})' not in source:
        raise ValueError('Normalization membership unverified')
    return {'status':'PASSED','experiment_id':m['experiment_id'],'manifest_sha256':sha(path),
        'train_rows':11315,'development_rows':400,'normalization_training_recordings':105,
        'row_group_and_canonical_recording_overlap':0,'foreign_fitted_initializers':[],
        'public_pretraining_text_exposure':'UNKNOWN','final_test_opened':False,**boundary}


def validate_decoder(path,pending=False):
    r=registration();m=json.loads(Path(path).read_text());eid=m['experiment_id']
    if eid not in ['NCM-206','NCM-207','NCM-208'] or sha(path)!=r['manifest_sha256'][eid]:
        raise ValueError('Unregistered frozen decoder')
    parent=ROOT/f"experiment-manifests/{m['parent_snapshot']['experiment_id']}.json"
    audit=audit_parent(parent,pending=True);base=json.loads(parent.read_text())
    if sha(parent)!=m['parent_snapshot']['manifest_sha256']:raise ValueError('Decoder parent drift')
    if m['data']!=base['data'] or m['parents']!=base['parents'] or m['trainable_parameters']:
        raise ValueError('Frozen data/weight boundary changed')
    if m['optimizer_updates']!=0 or m['parent_snapshot']['update']!=60000 or m['final_test_opened']:
        raise ValueError('Frozen budget/test boundary changed')
    from brainncm.wandb_validation_contract import PROJECT,SCHEMA,TRAJECTORY_GROUP
    w=m['wandb']
    if (w['project']!=PROJECT or w['group']!=TRAJECTORY_GROUP or w['schema']!=SCHEMA
            or w['phase']!='frozen_decoding_snapshots' or w['step_metric']!='checkpoint_update'
            or w['run_id']!=w['experiment_key'] or w['resume']!='allow_exact_identity_only'):
        raise ValueError('Frozen-decoding W&B contract changed')
    if not pending:
        audit=audit_parent(parent,pending=False)
        result=json.loads(Path(m['parent_snapshot']['result']).read_text())
        if (result['manifest_sha256']!=sha(parent) or result['updates_completed']!=60000
                or result['status']!='COMPLETED_HISTORICAL_DIAGNOSTIC'):
            raise ValueError('Clean fixed60k parent is incomplete')
    return m,audit
