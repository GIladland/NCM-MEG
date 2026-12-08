"""CPU-safe original-row / frozen-T5 target lineage audit, no MEG reads."""
import json
from pathlib import Path
import subprocess
from scripts.register_code_corruption import sha

ROOT = Path(__file__).resolve().parents[1]
REPO = 'google-t5/t5-small'
REVISION = 'df1b051c49625cf57a3d0d8d3863ed4d13564fe4'
PARENT_READY = '128222859e1f42d0282b8327db75b2569c66b405c6caeb0f36ea467bfe5326ee'


def read(path):
    return json.loads(Path(path).read_text())


def validate_target_lineage(registration=None, hash_payloads=True, *, root=None):
    root = Path(root or ROOT)
    campaign = root/'campaign-status/ada_t5_sequence36_20261204'
    asset = root/'artifacts/ada_t5_sequence36_targets_20261204'
    parent = root/'artifacts/NCM-261'
    if sha(parent/'READY.json') != PARENT_READY:
        raise ValueError('Original clean data identity changed')
    ready, original = read(asset/'READY.json'), read(parent/'READY.json')
    receipt = read(asset/'target_receipt.json')
    preparation = read(campaign/'preparation_registration_v2.json')
    for name, digest in preparation['source_sha256'].items():
        if sha(root/name) != digest:
            raise ValueError('Source-bound teacher preparation changed: '+name)
    if (ready['status'] != 'PASSED_LABEL_PRODUCTION_NOT_SCIENCE_GATE'
            or ready['receipt_sha256'] != sha(asset/'target_receipt.json')
            or receipt['original_READY_sha256'] != PARENT_READY
            or receipt['preparation_registration_sha256'] != sha(campaign/'preparation_registration_v2.json')
            or receipt['teacher_release_sha256'] != sha(campaign/'teacher_release.json')
            or receipt['role'] != 'labels_only' or receipt['MEG_arrays_read']
            or receipt['fitted_optimizer_updates'] != 0 or receipt['protected_opened']
            or receipt['alignment'] != 'relative_token_progress_not_audio_time'):
        raise ValueError('Teacher producer/parent/scope identity changed')
    release = read(campaign/'teacher_release.json')
    if release['repo'] != REPO or release['revision'] != REVISION:
        raise ValueError('Teacher release revision differs')
    for name, digest in release['files'].items():
        if sha(root/'artifacts/t5_small_df1b051c_sequence_teacher'/name) != digest:
            raise ValueError('Released T5 teacher asset changed: '+name)
    producer = str(receipt['producer_job'])
    result = subprocess.run(['sacct','-M','htc','-X','-n','-P','-j',producer,
                             '--format=JobIDRaw,State,ExitCode'], text=True,
                            capture_output=True, timeout=60, check=True)
    rows = [row.split('|') for row in result.stdout.splitlines() if row.split('|')[0] == producer]
    if len(rows) != 1 or rows[0][1:3] != ['COMPLETED','0:0']:
        raise ValueError('Frozen target producer must be COMPLETED0:0')
    descriptor = {'role': 'labels_only'}
    for key, role, expected in [('training','train',11092),('development','validation',278)]:
        entry = dict(receipt[key])
        if entry['rows'] != expected or entry['shape'] != [expected,12,512]:
            raise ValueError('Wrong target coverage/shape')
        for name, field in [('metadata.npz','original_metadata_sha256'),
                            ('source_indices.npy','original_source_indices_sha256'),
                            ('signals.json','original_signals_descriptor_sha256')]:
            if entry[field] != original['files'][role+'/'+name]:
                raise ValueError('Original source/metadata fingerprint drift')
            if hash_payloads and sha(parent/role/name) != entry[field]:
                raise ValueError('Actual original source metadata changed')
        if (entry['base_row_ids_path'] != str(parent/role/'embedding_positions.npy')
                or entry['base_row_ids_sha256'] != original['files'][role+'/embedding_positions.npy']
                or entry['row_ids_sha256'] != entry['base_row_ids_sha256']
                or entry['path'] != str(asset/role/'contextual_sequence.npy')
                or entry['row_ids_path'] != str(asset/role/'embedding_positions.npy')):
            raise ValueError('Original/teacher row identity mismatch')
        for field, digest_field in [('path','sha256'),('row_ids_path','row_ids_sha256')]:
            path = Path(entry[field]); relative = str(path.relative_to(asset))
            if ready['files'].get(relative) != entry[digest_field]:
                raise ValueError('Target payload receipt/READY disagreement')
            if hash_payloads and sha(path) != entry[digest_field]:
                raise ValueError('Actual target payload drift')
        entry.update(metadata_sha256=entry['original_metadata_sha256'],
                     source_indices_sha256=entry['original_source_indices_sha256'],
                     original_metadata_path=str(parent/role/'metadata.npz'),
                     original_source_indices_path=str(parent/role/'source_indices.npy'))
        descriptor[key] = entry
    value = {'semantic_targets': {'ada_t5': descriptor}, 'target_lineage': {
        'schema':'original_row_aligned_contextual_T5_sequence_labels_v1',
        'repo':REPO,'revision':REVISION,'dimensions':[12,512],
        'teacher_release_sha256':sha(campaign/'teacher_release.json'),
        'target_receipt_sha256':sha(asset/'target_receipt.json'),
        'target_READY_sha256':sha(asset/'READY.json'),'original_READY_sha256':PARENT_READY,
        'producer_accounting':{'job_id':int(producer),'state':'COMPLETED','exit_code':'0:0'},
        'MEG_arrays_read_by_label_producer':False,'fitted_optimizer_updates':0,
        'generation_inputs':'MEG_predictions_or_registered_controls_only',
        'alignment':'relative_token_progress_not_audio_time',
        'public_pretraining_text_exposure':'UNKNOWN','protected_opened':False}}
    if registration is not None and any(registration.get(k) != v for k,v in value.items()):
        raise ValueError('Registered target lineage differs')
    return value
