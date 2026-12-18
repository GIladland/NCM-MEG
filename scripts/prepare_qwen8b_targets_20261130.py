"""Pinned released Qwen produces training/development supervision vectors only."""
import gc
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from register_code_corruption import read, sha, write_new, provenance_verify

OUT = ROOT / 'campaign-status/qwen8b_11k_20261130'
ASSET = ROOT / 'artifacts/qwen8b_11k_targets_20261130'
MODEL = ROOT / 'artifacts/qwen3_embedding_8b_1d8ad4ca'
REPO = 'Qwen/Qwen3-Embedding-8B'
REVISION = '1d8ad4ca9b3dd8059ad90a75d4983776a23d44af'
SHARDS = {
    'model-00001-of-00004.safetensors': '99b343597fe840706146144699a8b9188dd3387e43eb61faf0231b70b249d451',
    'model-00002-of-00004.safetensors': 'dff635b0f6dbbaad2a2d633ef037ec0a39bc165cc1806c712fbd6fcbcb4526c0',
    'model-00003-of-00004.safetensors': '30b1d4c53d84eb018f642cad7b373f0aabf79699872d8702c1f38577c0a59a2f',
    'model-00004-of-00004.safetensors': '36cbc9c60375693629f25743c1e77ebb1724af58e671b2376463193c7fd21ef6',
}


def verify_sources():
    registration = read(OUT / 'registration.json')
    for path, digest in registration['sources'].items():
        if sha(ROOT / path) != digest:
            raise ValueError('Qwen preparation source drift: ' + path)
    provenance_verify(ROOT / 'experiment-manifests/NCM-408.json')
    return registration


def verify_release():
    release = read(OUT / 'qwen_release.json')
    if release['repo'] != REPO or release['revision'] != REVISION or release['status'] != 'VERIFIED_RELEASE_DOWNLOAD':
        raise ValueError('Wrong Qwen release')
    for name, digest in release['files'].items():
        if sha(MODEL / name) != digest:
            raise ValueError('Qwen release file changed: ' + name)
    if any(release['files'].get(name) != digest for name, digest in SHARDS.items()):
        raise ValueError('Official weight fingerprints changed')
    return release


def download():
    verify_sources()
    if (OUT / 'qwen_release.json').exists():
        verify_release()
        return
    from huggingface_hub import snapshot_download
    snapshot_download(REPO, revision=REVISION, local_dir=MODEL, max_workers=2,
                      allow_patterns=['*.json', '*.safetensors', 'merges.txt', 'vocab.json', 'tokenizer.model', 'README.md', 'LICENSE'])
    files = {str(p.relative_to(MODEL)): sha(p) for p in MODEL.rglob('*') if p.is_file() and '.cache' not in p.parts}
    for name, digest in SHARDS.items():
        if files.get(name) != digest:
            raise ValueError('Downloaded Qwen weights differ from official pinned release')
    if read(MODEL / 'config.json')['hidden_size'] != 4096:
        raise ValueError('Wrong released embedding width')
    write_new(OUT / 'qwen_release.json', {'status': 'VERIFIED_RELEASE_DOWNLOAD', 'repo': REPO, 'revision': REVISION,
                                       'files': files, 'locally_fitted_MEG_ancestor': False, 'public_pretraining_text_exposure': 'UNKNOWN'})


def embed():
    verify_sources()
    release = verify_release()
    if ASSET.exists():
        raise FileExistsError('Preserve existing target-production files')
    import numpy as np
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer
    if not torch.cuda.is_available():
        raise ValueError('Registered GPU required for Qwen labels')
    parent_manifest = provenance_verify(ROOT / 'experiment-manifests/NCM-408.json')
    parent = Path(parent_manifest['data_root'])
    parent_ready = read(parent / 'READY.json')
    ASSET.mkdir()
    copied = {}
    for relative in parent_ready['files']:
        if relative.endswith('embeddings_ada.npy') or relative.startswith('confirmation'):
            continue
        destination = ASSET / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(parent / relative, destination)
        if sha(destination) != parent_ready['files'][relative]:
            raise ValueError('Inherited clean asset changed: ' + relative)
        copied[relative] = sha(destination)
    identity = parent / 'fresh_encoder_seed82.json'
    if identity.exists():
        shutil.copyfile(identity, ASSET / identity.name)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False, padding_side='left')
    model = AutoModel.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False,
                                     torch_dtype=torch.bfloat16, attn_implementation='sdpa', low_cpu_mem_usage=True).cuda()
    model.eval().requires_grad_(False)
    model.config.use_cache = False
    torch.set_num_threads(4)
    roles = {}
    import hashlib
    for role, expected in [('train', 11092), ('validation', 278)]:
        with np.load(parent / role / 'metadata.npz', allow_pickle=False) as metadata:
            texts = metadata['sentence'].astype(str).tolist()
            groups = metadata['group'].astype(str).tolist()
        if len(texts) != expected:
            raise ValueError('Wrong cohort size')
        vector_path = ASSET / role / 'embeddings_ada.npy'
        vectors = np.lib.format.open_memmap(vector_path, mode='w+', dtype=np.float32, shape=(expected, 1536))
        for start in range(0, expected, 32):
            part = texts[start:start + 32]
            batch = tokenizer(part, padding=True, truncation=False, return_tensors='pt')
            if batch['input_ids'].shape[1] > model.config.max_position_embeddings:
                raise ValueError('Sentence exceeds released model context')
            batch = batch.to('cuda')
            with torch.inference_mode():
                hidden = model(**batch, use_cache=False).last_hidden_state
                if not bool(batch['attention_mask'][:, -1].all()) or hidden.shape[-1] != 4096:
                    raise ValueError('Last-token pooling or native width mismatch')
                # Released Matryoshka representation, fixed1536 before normalization.
                values = torch.nn.functional.normalize(hidden[:, -1, :1536].float(), p=2, dim=1)
            values = values.cpu().numpy()
            if not np.isfinite(values).all() or not np.allclose(np.linalg.norm(values, axis=1), 1., atol=1e-5):
                raise ValueError('Invalid normalized Qwen targets')
            vectors[start:start + len(part)] = values
            vectors.flush()
            from brainncm.equal12_resident_execution_20261129 import save
            save(OUT / 'embedding_progress.json', {'role': role, 'rows_completed': start + len(part), 'total': expected})
        roles[role] = {'rows': expected, 'path': str(vector_path), 'sha256': sha(vector_path),
                       'ordered_group_text_sha256': hashlib.sha256(json.dumps(list(zip(groups, texts)), ensure_ascii=False).encode()).hexdigest()}
        del vectors
    del model
    gc.collect()
    torch.cuda.empty_cache()
    audit = read(parent / 'audit.json')
    audit.update(semantic_target='Qwen3-Embedding-8B released text-only target producer;1536 MRL normalized',
                 inherited_clean_normalization_source=str(parent), new_normalizer_fit=False,
                 semantic_target_release_manifest_sha256=sha(OUT / 'qwen_release.json'))
    (ASSET / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    receipt = {'status': 'PASSED_QWEN_TARGET_PREPARATION', 'repo': REPO, 'revision': REVISION,
               'release_manifest_sha256': sha(OUT / 'qwen_release.json'), 'parent_ready_sha256': sha(parent / 'READY.json'),
               'roles': roles, 'pooling': 'Last nonpadding token, raw symmetric sentence text, no task instruction',
               'dimensions': 1536, 'normalization': 'truncate native4096 to first1536 then float32 L2',
               'legacy_storage_filename': 'embeddings_ada.npy stores Qwen targets here for Rows compatibility',
               'torch': torch.__version__, 'transformers': transformers.__version__, 'dtype': 'bfloat16 model,float32 cached targets',
               'inherited_files_before_semantic_audit_annotation': copied, 'fitted_optimizer_updates': 0, 'MEG_arrays_read': False,
               'generation_inputs': 'Qwen targets are supervised labels only; NCM generation uses MEG predictions or registered controls',
               'protected_opened': False, 'public_pretraining_text_exposure': release['public_pretraining_text_exposure']}
    write_new(ASSET / 'semantic_target_receipt.json', receipt)
    files = {str(p.relative_to(ASSET)): sha(p) for p in ASSET.rglob('*') if p.is_file() and p.name not in ['READY.json', 'fresh_encoder_seed82.json']}
    write_new(ASSET / 'READY.json', {'status': 'PASSED', 'files': files, 'parent_ready_sha256': sha(parent / 'READY.json'),
                                  'target_receipt_sha256': sha(ASSET / 'semantic_target_receipt.json')})
    write_new(OUT / 'targets_complete.json', {'status': 'PASSED_QWEN_TARGET_PREPARATION', 'asset_ready_sha256': sha(ASSET / 'READY.json'),
                                           'target_receipt_sha256': sha(ASSET / 'semantic_target_receipt.json')})
    print('QWEN1536_TARGETS_READY', flush=True)


if __name__ == '__main__':
    {'download': download, 'embed': embed}[sys.argv[1]]()
