"""Seal the 66k BrainMOSAIC training vocabulary and prove the concept path."""

import json
import os
from pathlib import Path

import numpy as np
import torch

from admit_glance_sherlock_proof_20261217 import ROOT, STATUS, read, sha, write
from brainncm.checkpoint_io import atomic_checkpoint
from prepare_brainmosaic_sherlock11k_20261218 import concepts, prompt_preflight, stats
from train_brainmosaic_sherlock11k_20261218 import ConceptModel, SignalRows, embed_units, set_loss

OUT = STATUS / 'brainmosaic_sherlock66k_20261223'
MANIFEST = ROOT / 'experiment-manifests/NCM-539.json'
MANIFEST_SHA = 'cdccf26fffbde6247733555aebaae821cebd6e2dfebff6ece09a80c00ba00400'
TRAIN_ROWS = 66842
DEV_ROWS = 1026
SEED = 84
SLOTS = 10
ENCODER = 'experiment-plans/brainmosaic_sherlock11k_fit_20261218.json'
ENCODER_PLAN_SHA = 'aa5e3ebc186f0b9136588151d622a0aea40f35d8c36870c8d3d3fc3f036f4f74'
HELD_GROUPS = {'0:11:Sherlock1:2', '0:3:Sherlock9:1', '0:12:Sherlock1:2',
               '0:6:Sherlock8:1', '0:11:Sherlock9:1'}


def checked_asset():
    assert sha(MANIFEST) == MANIFEST_SHA
    source = read(MANIFEST)
    assert (source['training_rows'], source['validation_rows'], source['seed']) == (TRAIN_ROWS, DEV_ROWS, SEED)
    assert source['confirmation_path'] is None and not source['final_test_opened']
    encoder = source['parents']['fresh_conformer_source']
    assert sha(Path(encoder['path'])) == encoder['sha256']
    asset = Path(source['data_root'])
    assert sha(asset / 'READY.json') == source['asset_ready_sha256']
    return asset, read(asset / 'READY.json')['files']


def frozen_file(asset, files, name):
    path = asset / name
    assert sha(path) == files[name], name
    return path


def training_split(asset, files):
    indices_path = frozen_file(asset, files, 'train_indices.npy')
    indices = np.load(indices_path, allow_pickle=False)
    assert indices.shape == (TRAIN_ROWS,) and sorted(indices.tolist()) == list(range(TRAIN_ROWS))
    metadata_path = frozen_file(asset, files, 'train/metadata.npz')
    with np.load(metadata_path, allow_pickle=False) as metadata:
        texts = metadata['sentence'][indices].tolist()
        groups = metadata['group'][indices].tolist()
        assert set(metadata['domain'][indices].tolist()) == {'sherlock'}
    frozen_file(asset, files, 'train/signals.json')
    train = SignalRows(asset / 'train', indices)
    assert len(train.reader.rows) == TRAIN_ROWS
    assert groups == [train.reader.rows[i]['group'] for i in indices]
    assert not HELD_GROUPS.intersection(groups)
    return train, texts


def main():
    from collections import Counter

    assert ROOT.cwd() == ROOT and os.environ['SLURM_JOB_ID'].isdecimal()
    assert not torch.cuda.is_available()
    os.umask(0o077)
    torch.set_num_threads(int(os.environ['SLURM_CPUS_PER_TASK']))
    prompt_preflight()
    asset, files = checked_asset()
    train, texts = training_split(asset, files)
    unit_rows = [concepts(text) for text in texts]
    counts = Counter(unit for units in unit_rows for unit in units)
    dictionary = sorted(counts)
    unit_ids = {unit: i for i, unit in enumerate(dictionary)}
    target_ids = [[unit_ids[unit] for unit in units] for units in unit_rows]
    lengths = [len(units) for units in unit_rows]
    path = OUT / 'training_units.unembedded.json'
    write(path, {'source_manifest_sha256': MANIFEST_SHA,
                 'selected_indices_sha256': files['train_indices.npy'],
                 'ordered_units': dictionary, 'training_row_unit_ids': target_ids,
                 'unit_document_counts': [counts[unit] for unit in dictionary]})
    inventory_sha = sha(path)

    assert sha(ROOT / ENCODER) == ENCODER_PLAN_SHA
    bank = embed_units(dictionary, read(ROOT / ENCODER), torch.device('cpu'))
    torch.manual_seed(SEED)
    model = ConceptModel(SEED, SLOTS)
    indices = [i for i, row in enumerate(target_ids) if row][:4]
    rows = [train[i] for i in indices]
    signal = torch.as_tensor(np.stack([row[0] for row in rows]), dtype=torch.float32)
    vectors, presence = model(signal, [row[2] for row in rows])
    assert vectors.shape == (4, SLOTS, 384)
    loss = set_loss(vectors, presence, [target_ids[i] for i in indices], bank)
    assert torch.isfinite(loss)
    loss.backward()
    for module in (model.encoder, model.semantic, model.presence):
        assert any(p.grad is not None and bool(torch.count_nonzero(p.grad)) for p in module.parameters())
    bank_path = OUT / 'minilm_concept_bank.pt'
    atomic_checkpoint({'vectors': bank, 'inventory_sha256': inventory_sha}, bank_path)
    result = {
        'status': 'PASSED_CONCEPT_GRADIENT_PROOF',
        'job_id': os.environ['SLURM_JOB_ID'], 'baseline_manifest_sha256': MANIFEST_SHA,
        'training_rows': len(train), 'distinct_units': len(dictionary), 'slots': SLOTS,
        'unit_count_percentiles': stats(lengths), 'rows_within_slot_cap': sum(n <= SLOTS for n in lengths),
        'inventory_sha256': inventory_sha, 'bank_sha256': sha(bank_path),
        'selected_indices_sha256': files['train_indices.npy'],
        'development_opened': False, 'held_out_opened': False, 'optimizer_updates': 0,
    }
    write(OUT / 'fit_preflight.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
