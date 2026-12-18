"""CPU-only frozen contextual-T5 supervision producer, fail closed on lineage.

No MEG/model-generation weights or protected inputs are read. This entrypoint
requires a source-bound preparation registration, and never starts training.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts')]
from register_code_corruption import provenance_verify, read, sha, write_new

OUT = ROOT/'campaign-status/ada_t5_sequence36_20261204'
ASSET = ROOT/'artifacts/ada_t5_sequence36_targets_20261204'
MODEL = ROOT/'artifacts/t5_small_df1b051c_sequence_teacher'
REPO = 'google-t5/t5-small'
REVISION = 'df1b051c49625cf57a3d0d8d3863ed4d13564fe4'


def verify():
    registration = read(OUT/'preparation_registration_v2.json')
    if registration['status'] != 'SOURCE_BOUND_PREPARATION_ONLY_NOT_SCIENTIFIC_REGISTRATION':
        raise ValueError('Wrong preparation authorization boundary')
    for name, digest in registration['source_sha256'].items():
        if sha(ROOT/name) != digest:
            raise ValueError('Preparation source drift: ' + name)
    manifest = provenance_verify(ROOT/'experiment-manifests/NCM-384.json')
    parent = Path(manifest['data_root'])
    if sha(parent/'READY.json') != registration['original_READY_sha256']:
        raise ValueError('Original clean cohort identity changed')
    return registration, parent


def download():
    verify()
    if (OUT/'teacher_release.json').exists():
        verify_release()
        return
    from huggingface_hub import snapshot_download
    snapshot_download(REPO, revision=REVISION, local_dir=MODEL, max_workers=2,
                      allow_patterns=['config.json', 'model.safetensors', 'tokenizer.json',
                                      'tokenizer_config.json', 'spiece.model', 'README.md'])
    config = read(MODEL/'config.json')
    if config['d_model'] != 512 or config['model_type'] != 't5':
        raise ValueError('Wrong frozen T5-small release')
    files = {str(p.relative_to(MODEL)): sha(p) for p in MODEL.rglob('*')
             if p.is_file() and '.cache' not in p.parts}
    if any(name not in files for name in ['config.json', 'model.safetensors', 'tokenizer.json']):
        raise ValueError('Incomplete released teacher files')
    write_new(OUT/'teacher_release.json', {'repo': REPO, 'revision': REVISION,
              'files': files, 'source': 'huggingface_hub revision-pinned snapshot download',
              'locally_fitted_MEG_ancestor': False, 'public_pretraining_text_exposure': 'UNKNOWN'})


def verify_release():
    release = read(OUT/'teacher_release.json')
    if release['repo'] != REPO or release['revision'] != REVISION:
        raise ValueError('Teacher revision drift')
    for name, digest in release['files'].items():
        if sha(MODEL/name) != digest:
            raise ValueError('Teacher asset drift: ' + name)
    return release


def embed():
    registration, parent = verify()
    verify_release()
    if ASSET.exists():
        raise FileExistsError('Preserve existing target producer, including partial failure')
    import numpy as np
    import torch
    from transformers import AutoTokenizer, T5EncoderModel
    from brainncm.ada_t5_sequence36_20261204 import token_sequence_targets, TOKENS, T5_WIDTH
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, use_fast=True,
                                             trust_remote_code=False)
    model = T5EncoderModel.from_pretrained(MODEL, local_files_only=True,
                                           torch_dtype=torch.float32).eval().requires_grad_(False)
    ready = read(parent/'READY.json')
    ASSET.mkdir()
    roles = {}
    for role, key, expected in [('train', 'training', 11092), ('validation', 'development', 278)]:
        metadata_files = ['metadata.npz', 'embedding_positions.npy', 'source_indices.npy', 'signals.json']
        for name in metadata_files:
            if sha(parent/role/name) != ready['files'][role+'/'+name]:
                raise ValueError('Original row/source identity changed: '+role+'/'+name)
        with np.load(parent/role/'metadata.npz', allow_pickle=False) as metadata:
            texts = metadata['sentence'].astype(str).tolist()
            groups = metadata['group'].astype(str).tolist()
        ids = np.load(parent/role/'embedding_positions.npy', allow_pickle=False)
        if len(texts) != expected or len(ids) != expected or len(set(ids.tolist())) != expected:
            raise ValueError('Incomplete or duplicate original target row inventory')
        dest = ASSET/role; dest.mkdir()
        shutil.copyfile(parent/role/'embedding_positions.npy', dest/'embedding_positions.npy')
        target_path = dest/'contextual_sequence.npy'
        target = np.lib.format.open_memmap(target_path, mode='w+', dtype=np.float32,
                                           shape=(expected, TOKENS, T5_WIDTH))
        lengths = []
        for start in range(0, expected, 16):
            encoded = tokenizer(texts[start:start+16], padding=True, truncation=False,
                                return_special_tokens_mask=True, return_tensors='pt')
            if encoded['input_ids'].shape[1] > 512:
                raise ValueError('Teacher context exceeds512; no truncation or row dropping')
            special = encoded.pop('special_tokens_mask')
            with torch.inference_mode():
                hidden = model(**encoded).last_hidden_state
                values = token_sequence_targets(hidden, encoded['attention_mask'], special).numpy()
            if not np.isfinite(values).all():
                raise ValueError('Nonfinite contextual targets')
            target[start:start+len(values)] = values; target.flush()
            lengths.extend((encoded['attention_mask'].bool() & ~special.bool()).sum(1).tolist())
        del target
        np.save(dest/'teacher_token_lengths.npy', np.asarray(lengths, dtype=np.int32))
        roles[key] = {'path': str(target_path), 'sha256': sha(target_path), 'rows': expected,
            'shape': [expected, TOKENS, T5_WIDTH],
            'row_ids_path': str(dest/'embedding_positions.npy'),
            'row_ids_sha256': sha(dest/'embedding_positions.npy'),
            'base_row_ids_path': str(parent/role/'embedding_positions.npy'),
            'base_row_ids_sha256': ready['files'][role+'/embedding_positions.npy'],
            'original_metadata_sha256': ready['files'][role+'/metadata.npz'],
            'original_source_indices_sha256': ready['files'][role+'/source_indices.npy'],
            'original_signals_descriptor_sha256': ready['files'][role+'/signals.json'],
            'ordered_group_text_sha256': hashlib.sha256(json.dumps(list(zip(groups,texts)), ensure_ascii=False).encode()).hexdigest(),
            'teacher_lengths_path': str(dest/'teacher_token_lengths.npy'),
            'teacher_lengths_sha256': sha(dest/'teacher_token_lengths.npy'),
            'shorter_than12_rows': sum(n < TOKENS for n in lengths)}
    receipt = {'status': 'COMPLETED_CONTEXTUAL_T5_LABEL_PRODUCTION',
        'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'producer_job': os.environ.get('SLURM_JOB_ID'),
        'preparation_registration_sha256': sha(OUT/'preparation_registration_v2.json'),
        'teacher_release_sha256': sha(OUT/'teacher_release.json'),
        'original_READY_sha256': registration['original_READY_sha256'],
        'role': 'labels_only', **roles, 'MEG_arrays_read': False,
        'fitted_optimizer_updates': 0, 'new_generations': 0, 'protected_opened': False,
        'alignment': 'relative_token_progress_not_audio_time',
        'torch': torch.__version__}
    write_new(ASSET/'target_receipt.json', receipt)
    write_new(ASSET/'READY.json', {'status': 'PASSED_LABEL_PRODUCTION_NOT_SCIENCE_GATE',
        'files': {str(p.relative_to(ASSET)): sha(p) for p in ASSET.rglob('*') if p.is_file()},
        'receipt_sha256': sha(ASSET/'target_receipt.json')})
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['download', 'embed'])
    args = parser.parse_args()
    download() if args.action == 'download' else embed()
