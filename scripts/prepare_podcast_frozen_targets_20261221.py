"""Prepare local frozen Podcast labels and measure exact ADA cache coverage."""

import hashlib
import json
import os
from pathlib import Path
import tempfile

from prepare_podcast_normalization_20261221 import DIRECTORY, PLAN_SHA, ROOT
from register_code_corruption import read, sha, write_new

MOTH = ROOT.parent / 'elf-cache/clean_sherlock_moth_meg2sem_20261007'


def main():
    import numpy as np
    import torch
    from transformers import AutoTokenizer, T5EncoderModel
    from brainncm.ada8_t5seq12_temp16_20261205 import token_sequence_targets
    from prepare_ada_t5_sequence36_targets_20261204 import MODEL, verify_release

    job = os.environ.get('SLURM_JOB_ID', '')
    if not job.isdecimal():
        raise ValueError('Run on allocated ARC CPU')
    os.umask(0o077)
    plan_path = ROOT / 'experiment-plans/podcast_t5_ncm_first_run_20261219.json'
    physical_path = DIRECTORY / 'verified/aggregate.json'
    span_path = DIRECTORY / 'verified/spans.private.json'
    plan, physical = read(plan_path), read(physical_path)
    norm = read(DIRECTORY / 'training_normalization.json')
    spans = read(span_path)
    if (sha(plan_path) != PLAN_SHA or physical['plan_sha256'] != PLAN_SHA
            or physical['held_episode_contents_opened'] or norm['physical_receipt_sha256'] != sha(physical_path)
            or norm['span_ledger_sha256'] != physical['span_ledger_sha256']
            or sha(span_path) != physical['span_ledger_sha256']):
        raise ValueError('The registered split, span ledger or training-only normalizer changed')
    role_episodes = {'training': set(plan['training_episodes']), 'development': set(plan['development_episodes'])}
    for row in spans:
        if int(row['recording_group'].split(':')[1]) not in role_episodes[row['split']]:
            raise ValueError('Unexpected episode scope')
    texts = [row['exact_text'] for row in spans]
    legacy_meta = MOTH / 'moth_train_metadata.npz'
    if sha(legacy_meta) != plan['legacy_training_metadata_sha256']:
        raise ValueError('The registered legacy Podcast cache changed')
    legacy_audit = read(MOTH / 'audit.json')
    if legacy_audit['moth_train_rows'] != 2652 or legacy_audit['moth_test26_opened']:
        raise ValueError('Unexpected legacy Podcast label scope')
    with np.load(legacy_meta, allow_pickle=True) as metadata:
        legacy_texts = metadata['sentence'].astype(str).tolist()
    ada = np.load(MOTH / 'moth_train_targets_ada_fp32.npy', allow_pickle=False)
    if ada.shape != (2652, 1536) or not np.allclose(np.linalg.norm(ada, axis=1), 1, atol=2e-4):
        raise ValueError('Invalid legacy ADA payload')
    lookup = {}
    for text, vector in zip(legacy_texts, ada, strict=True):
        if text in lookup and not np.array_equal(vector, lookup[text]):
            raise ValueError('Legacy duplicate transcript vectors disagree')
        lookup[text] = vector
    available = [i for i, text in enumerate(texts) if text in lookup]
    counts = {role: {'rows': sum(row['split'] == role for row in spans),
                     'exact_ada_rows': sum(spans[i]['split'] == role for i in available)}
              for role in role_episodes}
    audit = {'job_id': job, 'roles': counts, 'unique_missing_ada_texts': len(set(texts) - set(lookup)),
             'span_ledger_sha256': sha(span_path), 'legacy_ada_sha256': sha(MOTH / 'moth_train_targets_ada_fp32.npy'),
             'external_requests': 0, 'model_ready': False}
    write_new(DIRECTORY / 'legacy_ada_coverage.json', audit)
    print(json.dumps(audit), flush=True)

    gpt_path = ROOT / 'artifacts/xsum/gpt2'
    verify_release()
    gpt = AutoTokenizer.from_pretrained(gpt_path, local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    model = T5EncoderModel.from_pretrained(MODEL, local_files_only=True).float().eval().requires_grad_(False)
    dest = DIRECTORY / 'frozen_local_targets'
    with tempfile.TemporaryDirectory(dir=DIRECTORY, prefix='.targets-') as temporary:
        folder = Path(temporary)
        text_ids = gpt(texts, add_special_tokens=False, truncation=False)['input_ids']
        overlength = sum(len(row) + 1 > 48 for row in text_ids)
        if overlength:
            write_new(DIRECTORY / 'overlength_target_audit.json', {'gpt2_rows_over_48_with_eos': overlength,
                                                                   'rows': len(text_ids)})
            raise ValueError('Some registered Podcast spans exceed the decoder target budget')
        targets = np.lib.format.open_memmap(folder / 'contextual_sequence.npy', mode='w+', dtype=np.float32,
                                            shape=(len(texts), 12, 512))
        with torch.inference_mode():
            for start in range(0, len(texts), 16):
                encoded = tokenizer(texts[start:start + 16], padding=True, truncation=False,
                                    return_special_tokens_mask=True, return_tensors='pt')
                if encoded['input_ids'].shape[1] > 512:
                    raise ValueError('A registered span exceeds the T5 input budget')
                special = encoded.pop('special_tokens_mask')
                hidden = model(**encoded).last_hidden_state
                result = token_sequence_targets(hidden, encoded['attention_mask'], special).numpy()
                targets[start:start + len(result)] = result
        targets.flush()
        del targets
        write_new(folder / 'decoder_input_ids.private.json', [row + [gpt.eos_token_id] for row in text_ids])
        np.save(folder / 'legacy_ada_indices.npy', np.asarray(available, dtype=np.int64))
        np.save(folder / 'legacy_ada_values.npy',
                np.asarray([lookup[texts[i]] for i in available], dtype=np.float32).reshape(-1, 1536))
        files = {path.name: sha(path) for path in folder.iterdir()}
        write_new(folder / 'READY.json', {**audit, 'files': files, 'status': 'LOCAL_TEACHER_AND_TOKENIZER_VERIFIED'})
        if dest.exists():
            raise FileExistsError(dest)
        folder.rename(dest)
    print(json.dumps({**audit, 'local_targets_ready': True}), flush=True)


if __name__ == '__main__':
    main()
