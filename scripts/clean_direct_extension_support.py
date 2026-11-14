"""Exact NCM204 continuation to60 completed epochs; preserve original60k path."""
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from validate_clean_direct import sha
from submit_joint_lexical import save
from supervise_registered_overnight import checkpoint_cursor

OUT = ROOT / 'campaign-status/clean_direct_extension60_20261106'
ENDS = [60000, 65000, 70000, 75000, 80000, 84900]
UNCHANGED = ('objective', 'parents', 'data', 'optimizer', 'seeds',
    'controls', 'additional_control', 'trainable_parameters', 'frozen_parameters',
    'primary_metric', 'checkpoint_interval_updates', 'wandb', 'no_exact_generation',
    'test_lock_state', 'final_test_opened', 'protocol_status', 'protocol_amendment')


def original_schedule_ratio(step, minimum=.1):
    return minimum + (1-minimum)*.5*(1+math.cos(math.pi*min(step,60000)/60000))


def previous_endpoint(end):
    if end not in ENDS[1:]: raise ValueError('Unregistered extension segment')
    return ENDS[ENDS.index(end)-1]


def validate(path, pending=False):
    path = Path(path); m = json.loads(path.read_text())
    r = json.loads((OUT / 'registration.json').read_text())
    if sha(path) != r['manifest_sha256']: raise ValueError('Extension manifest drift')
    for rel, digest in r['source_sha256'].items():
        if sha(ROOT / rel) != digest: raise ValueError('Extension source drift: ' + rel)
    base_path = ROOT / 'experiment-manifests/NCM-204.json'
    if sha(base_path) != r['parent_manifest_sha256']: raise ValueError('Parent manifest drift')
    from validate_no_meg_leak import audit
    audit(base_path, pending=False)
    base = json.loads(base_path.read_text())
    expected_parent = {'experiment_id':'NCM-204','manifest':str(base_path),
        'manifest_sha256':r['parent_manifest_sha256'],
        'resume':str(Path(base['artifact_root'])/'resume.pt'),
        'result':str(Path(base['artifact_root'])/'result.json')}
    if m['lineage_parent'] != expected_parent or m['artifact_root'] != str(ROOT/'artifacts/NCM-205'):
        raise ValueError('Unapproved fitted continuation parent/output root')
    expected_initialization = {'kind':'exact_full_state_continuation',
        'parent':'NCM-204 completed60000-update state',
        'ancestral_initialization':base['initialization'],
        'foreign_fitted_ancestors_allowed':False}
    if m['initialization'] != expected_initialization:
        raise ValueError('Continuation initialization changed')
    for key in UNCHANGED:
        if m[key] != base[key]: raise ValueError('Scientific recipe changed: ' + key)
    for rel, digest in m['sources'].items():
        if sha(ROOT / rel) != digest: raise ValueError('Scientific source drift: ' + rel)
    if (m['experiment_id'] != 'NCM-205' or m['stage'] != '3-direct-extension60epochs'
            or m['completion_gate'] != {'optimizer_updates':84900,'early_stopping':False,'evaluation_updates':[]}
            or m['scheduler_segments']['segment_end_updates'] != ENDS[1:]
            or m['extension']['original_cosine_horizon_updates'] != 60000
            or m['extension']['completed_epoch_target'] != 60
            or m['extension']['additional_updates'] != 24900
            or math.ceil(m['data']['train_rows']/m['optimizer']['batch_size'])*60 != 84900):
        raise ValueError('Extension identity/budget/schedule changed')
    from brainncm.wandb_validation_contract import validate_manifest
    validate_manifest(m)
    if not pending:
        result = json.loads(Path(m['lineage_parent']['result']).read_text())
        if (result.get('status') != 'COMPLETED_HISTORICAL_DIAGNOSTIC'
                or result.get('updates_completed') != 60000
                or result.get('manifest_sha256') != r['parent_manifest_sha256']):
            raise ValueError('Original60k endpoint not completed')
        cursor = checkpoint_cursor(Path(m['lineage_parent']['resume']), r['parent_manifest_sha256'],60000,'updates')
        if cursor['update'] != 60000: raise ValueError('Parent is not exact60k state')
    return m


def seal_parent_checkpoint(parent, output, parent_hash, extension_hash):
    """Hard-link exact bytes; the atomic trainer saves cannot overwrite parent."""
    parent, output = Path(parent), Path(output)
    cursor = checkpoint_cursor(parent,parent_hash,60000,'updates')
    if cursor['update'] != 60000: raise ValueError('Incomplete parent checkpoint')
    digest = sha(parent); output.mkdir(parents=True,exist_ok=True)
    seal_path = output/'parent_seal.json'
    if seal_path.exists():
        seal = json.loads(seal_path.read_text())
        if (seal['parent_checkpoint_sha256'] != digest or seal['parent_manifest_sha256'] != parent_hash
                or seal['extension_manifest_sha256'] != extension_hash):
            raise ValueError('Parent seal changed')
        destination = output/'resume.pt'
        try:
            child = checkpoint_cursor(destination,parent_hash,60000,'updates')
        except ValueError:
            child = checkpoint_cursor(destination,extension_hash,84900,'updates')
            if child['update'] < 60000: raise ValueError('Extension cursor regressed')
        else:
            if child['update'] != 60000 or sha(destination) != digest:
                raise ValueError('Initial extension state changed')
    else:
        destination = output/'resume.pt'
        if not destination.exists(): os.link(parent,destination)
        if sha(destination) != digest or sha(parent) != digest: raise ValueError('Parent handoff changed')
        seal = {'parent_checkpoint':str(parent),'parent_checkpoint_sha256':digest,
            'parent_manifest_sha256':parent_hash,'extension_manifest_sha256':extension_hash,
            'source_cursor':cursor,'mode':'Exact bytes, no model/optimizer/scheduler/RNG/order/cursor transform'}
        save(seal_path,seal)
    marker = output/'SEGMENT_060000.json'
    if not marker.exists():
        save(marker,{'status':'SEGMENT_COMPLETE','updates_completed':60000,
            'manifest_sha256':extension_hash,'parent_checkpoint_sha256':digest,'handoff_only':True})
    else:
        d = json.loads(marker.read_text())
        if d['manifest_sha256'] != extension_hash or d['updates_completed'] != 60000:
            raise ValueError('Extension handoff marker changed')
    return seal


def validate_resume_payload(state, manifest_hash, manifest):
    required = {'conformer','bridge','ncm','optimizer','scheduler','python_rng','numpy_rng',
        'torch_rng','cuda_rng','order','cursor','update','epoch'}
    if not required <= state.keys() or not state['optimizer'].get('state'):
        raise ValueError('Incomplete exact-state continuation')
    own = state.get('manifest_sha256') == manifest_hash and 60000 <= state['update'] <= 84900
    parent = (state.get('manifest_sha256') == manifest['lineage_parent']['manifest_sha256']
              and state['update'] == 60000)
    if not (own or parent): raise ValueError('Wrong continuation lineage/cursor')

