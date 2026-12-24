"""Train the Sherlock BrainMOSAIC adaptation on the frozen 66k cohort."""

import fcntl
import math
import os
from pathlib import Path
import random
import shutil

import numpy as np
import torch
from torch.utils.data import DataLoader

from admit_glance_sherlock_proof_20261217 import ROOT, STATUS, read, sha, write
from brainncm.checkpoint_io import atomic_checkpoint
from brainncm.deterministic_execution_20261210 import configure
from brainncm.grouped_signal_cache import warm_grouped_rows
from prepare_brainmosaic_sherlock11k_20261218 import concepts, reconstruction_prompt
from prepare_brainmosaic_sherlock66k_20261223 import (
    DEV_ROWS, ENCODER, ENCODER_PLAN_SHA, HELD_GROUPS, MANIFEST, MANIFEST_SHA,
    OUT, SEED, SLOTS, TRAIN_ROWS, checked_asset, frozen_file, training_split,
)
import train_brainmosaic_sherlock11k_20261218 as original
import train_brainmosaic_renderer_20261218 as renderer

CONCEPT_EPOCHS = 4
RENDERER_PLAN = ROOT / 'experiment-plans/brainmosaic_sherlock11k_renderer_20261218.json'
RENDERER_PLAN_SHA = '5c5bf5c12faa02cf36720bb61541732758d922500fb4de6cff1aa2cb14b25964'
BATCH = 16
FLOOR = 34 * 2**30
RESERVE = 512 * 2**20


def validation(asset, files, train):
    frozen_file(asset, files, 'validation/signals.json')
    metadata = frozen_file(asset, files, 'validation/metadata.npz')
    control_path = frozen_file(asset, files, 'validation_controls.json')
    assert Path(read(MANIFEST)['validation_controls_path']) == control_path
    dev = original.SignalRows(asset / 'validation', np.arange(DEV_ROWS))
    assert len(dev.reader.rows) == DEV_ROWS
    for field in ('channel_means', 'channel_stds', 'sample_frequency', 'padded_samples'):
        assert train.reader.manifest[field] == dev.reader.manifest[field]
    train_groups = {row['group'] for row in train.reader.rows}
    dev_groups = [row['group'] for row in dev.reader.rows]
    expected_dev_groups = {'0:11:Sherlock1:2', '0:3:Sherlock9:1'}
    held_test_groups = HELD_GROUPS - expected_dev_groups
    assert set(dev_groups) == expected_dev_groups
    assert not train_groups.intersection(expected_dev_groups | held_test_groups)

    def recording_identities(dataset):
        paths = {row['h5'] for row in dataset.reader.rows}
        return {(item.st_dev, item.st_ino) for item in (Path(path).stat() for path in paths)}

    assert recording_identities(train).isdisjoint(recording_identities(dev))
    controls = read(control_path)
    for control in ('duration_matched', 'shuffled'):
        assert sorted(controls[control]) == list(range(DEV_ROWS))
        assert all(i != j and dev_groups[i] == dev_groups[j] for i, j in enumerate(controls[control]))
    with np.load(metadata, allow_pickle=False) as archive:
        assert archive['group'].tolist() == dev_groups
        truth = [concepts(text) for text in archive['sentence'].tolist()]
    return dev, controls, truth


def checkpoint(path, data):
    # Coordinate allocation-space checks with the existing experiment controllers.
    with (STATUS / 'no_ada_20261111/dispatcher.lock').open('r+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert shutil.disk_usage(OUT).free >= FLOOR + RESERVE
        atomic_checkpoint(data, path)
    return sha(path)


def fit_concepts(train, dev, controls, truth, labels, dictionary, device, binding):
    dest = OUT / 'fit'
    dest.mkdir(mode=0o700)
    targets = labels['training_row_unit_ids']
    units = labels['ordered_units']
    frequency = sorted(range(len(units)), key=lambda i: (-labels['unit_document_counts'][i], i))
    train.indices = train.positions
    budget = read(MANIFEST)['cache_budget_bytes']
    cache = warm_grouped_rows(train, budget_bytes=budget)
    assert cache['rows'] == TRAIN_ROWS
    write(dest / 'signal_cache.json', cache)
    torch.manual_seed(SEED)
    model = original.ConceptModel(SEED, SLOTS).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.01)
    write(dest / 'start.json', binding)
    updates = 0
    scores = []
    for epoch in range(1, CONCEPT_EPOCHS + 1):
        model.train()
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(SEED + epoch))
        running_loss = 0.
        for signals, positions, lengths in DataLoader(train, batch_size=BATCH, sampler=order.tolist()):
            opt.zero_grad(set_to_none=True)
            vectors, presence = model(signals.to(device, dtype=torch.float32), lengths.tolist())
            loss = original.set_loss(vectors, presence, [targets[i] for i in positions.tolist()], dictionary)
            loss.backward()
            if updates == 0:
                for layer in (model.encoder, model.semantic, model.presence):
                    assert any(p.grad is not None and bool(torch.count_nonzero(p.grad))
                               for p in layer.parameters())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            updates += 1
            running_loss += loss.detach().item() * len(positions)
            if updates == 1 or updates % 100 == 0:
                print(f'concept optimizer_update={updates} epoch={epoch} loss={loss.item():.6f}', flush=True)
        outputs = original.evaluate(model, dev, dictionary, controls, frequency, device)
        scores_by_control = {
            name: original.score_units([[units[i] for i in row] for row in rows], truth)
            for name, rows in outputs.items()
        }
        capture = {**binding, 'epoch': epoch, 'updates': updates, 'development_rows': len(truth),
                   'training_loss': running_loss / len(train), 'concept_metrics': scores_by_control}
        state = {name: tensor.cpu() for name, tensor in model.state_dict().items()}
        digest = checkpoint(dest / f'epoch_{epoch:03d}.pt', {'models': state, **capture})
        write(dest / f'epoch_{epoch:03d}.units.json', outputs)
        write(dest / f'epoch_{epoch:03d}.json', {**capture, 'checkpoint_sha256': digest})
        matched = scores_by_control['matched']['concept_f1']
        scores.append((matched - scores_by_control['duration']['concept_f1'], matched, -epoch))
        print(capture, flush=True)
    assert updates == CONCEPT_EPOCHS * math.ceil(TRAIN_ROWS / BATCH)
    best = -max(scores)[-1]
    write(dest / 'complete.json', {**binding, 'status': 'COMPLETED_CONCEPT_TRAINING', 'updates': updates,
                                    'epochs': CONCEPT_EPOCHS, 'selected_epoch': best})


def renderer_examples(texts, labels):
    from transformers import AutoTokenizer

    assert sha(RENDERER_PLAN) == RENDERER_PLAN_SHA
    plan = read(RENDERER_PLAN)
    assert sha(Path(renderer.__file__)) == plan['worker_sha256']
    assert plan['concept_slot_cap'] == SLOTS and plan['seed'] == SEED
    units = labels['ordered_units']
    recovered = [[units[i] for i in row] for row in labels['training_row_unit_ids']]
    assert all(concepts(reference) == row for reference, row in zip(texts, recovered, strict=True))
    prompts = [reconstruction_prompt(row[:SLOTS]) for row in recovered]
    tokenizer = AutoTokenizer.from_pretrained(renderer.PUBLIC_MODEL, local_files_only=True)
    # Preserve full training targets and fail before the long concept fit on an incompatible asset.
    examples = renderer.tokenized_examples(tokenizer, prompts, texts)
    return plan, examples


def fit_renderer(plan, examples, device, binding):
    torch.manual_seed(SEED)
    tokenizer, model = renderer.load_renderer(plan, device)
    parameters = renderer.adapter_parameters(model)
    opt = torch.optim.AdamW(parameters.values(), lr=plan['learning_rate'], weight_decay=.01)

    def collate(batch):
        inputs, targets = zip(*batch)
        inputs = tokenizer.pad([{'input_ids': ids} for ids in inputs], return_tensors='pt')
        targets = tokenizer.pad([{'input_ids': ids} for ids in targets], return_tensors='pt')
        inputs['labels'] = targets.input_ids.masked_fill(targets.attention_mask == 0, -100)
        return inputs

    dest = OUT / 'renderer_t5_small'
    dest.mkdir(mode=0o700)
    binding = {**binding, 'renderer_recipe_sha256': RENDERER_PLAN_SHA,
               'trainable_parameters': sum(p.numel() for p in parameters.values())}
    write(dest / 'start.json', binding)
    updates = 0
    for epoch in range(1, plan['epochs'] + 1):
        model.train()
        order = torch.randperm(len(examples), generator=torch.Generator().manual_seed(SEED + epoch))
        running_loss = 0.
        for batch in DataLoader(examples, batch_size=plan['batch_size'], sampler=order.tolist(), collate_fn=collate):
            opt.zero_grad(set_to_none=True)
            loss = model(**batch.to(device), use_cache=False).loss
            loss.backward()
            if updates == 0:
                assert any(p.grad is not None and bool(torch.count_nonzero(p.grad)) for p in parameters.values())
            torch.nn.utils.clip_grad_norm_(parameters.values(), 1., error_if_nonfinite=True)
            opt.step()
            updates += 1
            running_loss += loss.detach().item() * len(batch['labels'])
            if updates == 1 or updates % 100 == 0:
                print(f'renderer optimizer_update={updates} epoch={epoch} loss={loss.item():.6f}', flush=True)
        record = {**binding, 'epoch': epoch, 'updates': updates, 'training_loss': running_loss / len(examples)}
        adapter = {name: p.detach().cpu() for name, p in parameters.items()}
        digest = checkpoint(dest / f'adapter_epoch_{epoch:03d}.pt', {'adapter': adapter, **record})
        write(dest / f'epoch_{epoch:03d}.json', {**record, 'adapter_sha256': digest})
    assert updates == plan['epochs'] * math.ceil(TRAIN_ROWS / plan['batch_size'])
    write(dest / 'complete.json', {**binding, 'status': 'COMPLETED_TRAIN_ONLY_SENTENCE_RENDERER',
                                    'epochs': plan['epochs'], 'updates': updates, 'validation_opened': False})


def main():
    assert ROOT.cwd() == ROOT and os.environ['SLURM_JOB_ID'].isdecimal()
    os.umask(0o077)
    torch.set_num_threads(int(os.environ['SLURM_CPUS_PER_TASK']))
    assert torch.cuda.is_available()
    runtime = configure()
    random.seed(SEED)
    np.random.seed(SEED)
    asset, files = checked_asset()
    proof = read(OUT / 'fit_preflight.json')
    assert (proof['status'], proof['baseline_manifest_sha256'], proof['training_rows'], proof['slots']) == (
        'PASSED_CONCEPT_GRADIENT_PROOF', MANIFEST_SHA, TRAIN_ROWS, SLOTS)
    assert proof['selected_indices_sha256'] == files['train_indices.npy']
    assert sha(ROOT / ENCODER) == ENCODER_PLAN_SHA
    assert sha(Path(original.__file__)) == read(ROOT / ENCODER)['worker_sha256']
    label_path, bank_path = OUT / 'training_units.unembedded.json', OUT / 'minilm_concept_bank.pt'
    assert sha(label_path) == proof['inventory_sha256'] and sha(bank_path) == proof['bank_sha256']
    labels = read(label_path)
    train, texts = training_split(asset, files)
    dev, controls, truth = validation(asset, files, train)
    renderer_plan, examples = renderer_examples(texts, labels)
    del texts
    device = torch.device('cuda')
    bank = torch.load(bank_path, map_location='cpu', weights_only=True)
    assert bank['inventory_sha256'] == proof['inventory_sha256']
    binding = {'job_id': os.environ['SLURM_JOB_ID'], 'baseline_manifest_sha256': MANIFEST_SHA,
               'worker_sha256': sha(Path(__file__)), 'inventory_sha256': proof['inventory_sha256'],
               'concept_bank_sha256': proof['bank_sha256'], 'training_rows': TRAIN_ROWS, 'seed': SEED,
               'gpu': torch.cuda.get_device_name(), 'runtime': runtime, 'held_out_opened': False}
    print(binding, flush=True)
    fit_concepts(train, dev, controls, truth, labels, bank['vectors'].to(device), device, binding)
    train.reader.cache.clear()
    del train, dev, bank
    torch.cuda.empty_cache()
    fit_renderer(renderer_plan, examples, device, binding)
    write(OUT / 'complete.json', {**binding, 'status': 'COMPLETED_66K_CONCEPTS_AND_RENDERER'})


if __name__ == '__main__':
    main()
