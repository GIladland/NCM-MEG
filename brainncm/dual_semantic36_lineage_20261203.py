"""CPU-safe, immutable supervision-cache audit for the two-teacher comparison.

This reads receipts, metadata fingerprints and cached label bytes, never MEG
arrays or producer model weights. Original complete MEG/normalizer/generator
ancestry is additionally checked by provenance_verify on every actual worker.
"""
import hashlib
import json
from pathlib import Path
import subprocess

from brainncm.cached_semantic_lineage_20261130 import validate_lineage

ROOT = Path(__file__).resolve().parents[1]
REPO = 'Qwen/Qwen3-Embedding-8B'
REVISION = '1d8ad4ca9b3dd8059ad90a75d4983776a23d44af'
PRODUCER = 9541687
PINS = {
    'artifacts/NCM-261/READY.json': '128222859e1f42d0282b8327db75b2569c66b405c6caeb0f36ea467bfe5326ee',
    'artifacts/qwen8b_11k_targets_20261130/READY.json': '7409fdd6728705edf381a0ecd0af7b099a13535eec53a80afdb4434519c6aded',
    'artifacts/qwen8b_11k_targets_20261130/semantic_target_receipt.json': '759bc03a36d9f0db07b930f651ca72571a8ba38add3615c3203f440b28cde3d0',
    'campaign-status/qwen8b_11k_20261130/qwen_release.json': '95fd843332190218c29707a67fd9a89f2f5e85b233e3da9c7d69f951551766a3',
    'campaign-status/load_ahead_cached_targets_20261130/registration.json': '956313f66e191154b9f49d3949a1ce77188c52c3f5d134afe84c48b2d9087ec3',
    'experiment-manifests/NCM-449.json': '36ead3b318ee6917c02d20bdec5477a6ac89eb262bc642166c24574249e75998',
}
SHARDS = {
    'model-00001-of-00004.safetensors': '99b343597fe840706146144699a8b9188dd3387e43eb61faf0231b70b249d451',
    'model-00002-of-00004.safetensors': 'dff635b0f6dbbaad2a2d633ef037ec0a39bc165cc1806c712fbd6fcbcb4526c0',
    'model-00003-of-00004.safetensors': '30b1d4c53d84eb018f642cad7b373f0aabf79699872d8702c1f38577c0a59a2f',
    'model-00004-of-00004.safetensors': '36cbc9c60375693629f25743c1e77ebb1724af58e671b2376463193c7fd21ef6',
}


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def require_completed_producer():
    result = subprocess.run(['sacct', '--clusters=htc', '-n', '-X', '-j', str(PRODUCER),
                             '--format=JobIDRaw,State,ExitCode', '--parsable2'],
                            text=True, capture_output=True, check=True, timeout=60)
    rows = [line.strip().split('|') for line in result.stdout.splitlines() if line.strip()]
    exact = [row for row in rows if row[0] == str(PRODUCER)]
    if len(exact) != 1 or exact[0][1:3] != ['COMPLETED', '0:0']:
        raise ValueError('Frozen Qwen target producer is not verified COMPLETED0:0')
    return {'job_id': PRODUCER, 'state': 'COMPLETED', 'exit_code': '0:0'}


def validate_target_lineage(registration=None, hash_payloads=True, *, root=None):
    root = Path(root or ROOT)
    for relative, digest in PINS.items():
        if sha(root / relative) != digest:
            raise ValueError('Pinned supervision lineage changed: ' + relative)
    ada = root / 'artifacts/NCM-261'
    qwen = root / 'artifacts/qwen8b_11k_targets_20261130'
    original, ready = read(ada / 'READY.json'), read(qwen / 'READY.json')
    receipt = read(qwen / 'semantic_target_receipt.json')
    release = read(root / 'campaign-status/qwen8b_11k_20261130/qwen_release.json')
    consumer = read(root / 'campaign-status/load_ahead_cached_targets_20261130/registration.json')
    if original.get('status') != 'PASSED' or ready.get('status') != 'PASSED':
        raise ValueError('Unpassed original/semantic asset')
    if ready.get('parent_ready_sha256') != PINS['artifacts/NCM-261/READY.json']:
        raise ValueError('Original target parent changed')
    if ready.get('target_receipt_sha256') != sha(qwen / 'semantic_target_receipt.json'):
        raise ValueError('Qwen READY target receipt identity changed')
    if (consumer.get('target_producer_job') != PRODUCER
            or consumer.get('target_vectors_or_text_used_as_generation_inputs') is not False):
        raise ValueError('Frozen target consumer boundary changed')
    validate_lineage(release, receipt,
                     release_sha256=sha(root / 'campaign-status/qwen8b_11k_20261130/qwen_release.json'),
                     repo=REPO, revision=REVISION, official_shards=SHARDS)
    descriptors = {}
    for arm, asset in [('ada_ada', ada), ('ada_qwen', qwen)]:
        descriptor = {'role': 'labels_only'}
        for role, label, rows in [('train', 'training', 11092), ('validation', 'development', 278)]:
            for name in ['metadata.npz', 'embedding_positions.npy', 'source_indices.npy', 'signals.json']:
                relative = role + '/' + name
                digest = original['files'][relative]
                if ready['files'].get(relative) != digest or receipt['inherited_files_before_semantic_audit_annotation'].get(relative) != digest:
                    raise ValueError('ADA/Qwen canonical row/source/order mismatch: ' + relative)
                if hash_payloads and (sha(ada / relative) != digest or sha(qwen / relative) != digest):
                    raise ValueError('Actual canonical source metadata bytes changed: ' + relative)
            relative = role + '/embeddings_ada.npy'
            selected_ready = original if asset == ada else ready
            digest = selected_ready['files'][relative]
            if receipt['roles'][role]['rows'] != rows or receipt['roles'][role]['sha256'] != ready['files'][relative]:
                raise ValueError('Qwen target cohort/payload receipt mismatch')
            if hash_payloads and sha(asset / relative) != digest:
                raise ValueError('Actual supervision vector bytes changed: ' + relative)
            descriptor[label] = {
                'path': str(asset / relative), 'sha256': digest, 'rows': rows,
                'row_ids_path': str(asset / role / 'embedding_positions.npy'),
                'row_ids_sha256': selected_ready['files'][role + '/embedding_positions.npy'],
                'base_row_ids_path': str(ada / role / 'embedding_positions.npy'),
                'base_row_ids_sha256': original['files'][role + '/embedding_positions.npy'],
                'metadata_sha256': original['files'][role + '/metadata.npz'],
                'source_indices_sha256': original['files'][role + '/source_indices.npy'],
                'ordered_group_text_sha256': receipt['roles'][role]['ordered_group_text_sha256'],
            }
        descriptors[arm] = descriptor
    result = {
        'semantic_targets': descriptors,
        'target_lineage': {
            'schema': 'original_row_aligned_dual_semantic_labels_v1',
            'pins': PINS, 'repo': REPO, 'revision': REVISION,
            'dimensions_per_teacher': 1536,
            'producer_accounting': require_completed_producer(),
            'fitted_optimizer_updates': 0, 'MEG_arrays_read_by_label_producer': False,
            'generation_inputs': 'MEG_predictions_or_registered_controls_only',
            'public_pretraining_text_exposure': 'UNKNOWN', 'protected_opened': False,
        },
    }
    if registration is not None:
        for field in result:
            if registration.get(field) != result[field]:
                raise ValueError('Registered target descriptor/lineage drift: ' + field)
    return result
