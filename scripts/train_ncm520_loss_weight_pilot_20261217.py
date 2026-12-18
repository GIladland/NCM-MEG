"""A paired development-only loss-weight pilot from the retained 11k seed-84 model."""
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

import evaluate_t5_held_recordings_20261215 as frozen
from brainncm.ada8_t5seq12_temp16_20261205 import Models, prepare_training, targets_for_rows
from brainncm.principled_runtime import LEVELS, evaluation, tensor_hash
from train_principled import Rows, collate

ROOT = frozen.ROOT
OUT = ROOT / 'campaign-status/ncm520_loss_weight_pilot_20261217'
PARENT = ROOT / 'experiment-plans/t5_held_recordings_20261215.json'
PARENT_SHA = '863031b4d409e9437c5fc60987e854c7f91473b96ae36948262b8a32dda88a25'
CALIBRATION_SHA = '6b212c2c8ef48e31860176baadf19cdecb389ccb8f2eb5fa889308d4ab0013c3'
ORIGINAL_EPOCH = 31
ROWS, DEV_ROWS, BATCH = 11092, 278, 8
STEPS = math.ceil(ROWS / BATCH)


def make_optimizer(model, manifest, parent_update):
    cfg = manifest['optimizer']
    keys = {'conformer': 'encoder_lr', 'bridge': 'bridge_lr', 'decoder': 'decoder_lr'}
    groups = [{'params': parameters, 'lr': cfg[keys[name]]} for name, parameters in model.groups.items()]
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg['weight_decay'])
    floor, horizon = cfg['floor_ratio'], cfg['cosine_horizon']
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: floor + (1 - floor) * .5 *
        (1 + math.cos(math.pi * min(parent_update + step, horizon) / horizon)))
    return optimizer, scheduler


def development(model, train, val, maps, frequency):
    with evaluation(model.modules):
        def predict(rows):
            return torch.cat([
                model.predict(signals, lengths).cpu()
                for signals, _, _, lengths in DataLoader(rows, batch_size=BATCH, collate_fn=collate)
            ])

        def generate(values, **kwargs):
            return [text for batch in values.split(BATCH) for text in model.generate(batch, **kwargs)]

        train_predictions = predict(train)
        values = predict(val)
        matched = generate(values)
        mean = generate(train_predictions.mean(0, keepdim=True))
        absent = generate(values[:1], force_null=True)
    outputs = {'matched': matched,
               **{c: [matched[i] for i in maps[c]] for c in ('circular', 'shuffled', 'duration_matched')},
               'absent': absent * len(val), 'mean_prediction': mean * len(val),
               'frequency_prior': [frequency] * len(val)}
    panel = frozen.score_outputs(outputs, val.sentences, val.groups)
    return {**frozen.summarize(panel), 'content_margin': panel['margin'],
            'strongest_control': panel['worst_control'],
            'content_hit_rows': {c: v['content_hit_rows'] for c, v in panel['vocabulary'].items()},
            'recordings': {group: frozen.summarize(part) for group, part in panel['per_group'].items()}}


def run_arm(arm, model, data, plan, manifest, cell, weights, labels, maps, frequency):
    train, val = data
    frozen.load_model_state_exact(model, weights)
    frozen.set_seed(plan['training_rng_seed'])
    assert not any(parameter.requires_grad for parameter in model.vq.parameters())
    vq_digest = tensor_hash(model.vq)
    optimizer, scheduler = make_optimizer(model, manifest, cell['update'])
    normalized = torch.tensor(LEVELS, dtype=torch.float32, device=model.device)
    normalized *= normalized.new_tensor(arm['code_position_multipliers'])
    normalized /= normalized.sum()
    coefs = model.semantic_coefficients
    lexical = coefs['secondary'] * arm['lexical_contrastive_multiplier']
    epochs = []
    for epoch in range(1, plan['epochs_per_arm'] + 1):
        for module in model.modules:
            module.train()
        model.vq.eval()
        order = torch.randperm(ROWS, generator=torch.Generator().manual_seed(cell['seed'] + ORIGINAL_EPOCH + epoch))
        loader = DataLoader(train, batch_size=BATCH, sampler=order.tolist(), collate_fn=collate)
        totals = torch.zeros(4, device=model.device)
        exposed = 0
        for update, (signals, ada, positions, lengths) in enumerate(loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            prediction = model.predict(signals, lengths)
            teacher = labels[positions]
            dropout = torch.rand(len(positions), device=model.device) < .1
            logits, _ = model.logits(prediction, teacher, dropout_mask=dropout)
            level_nll, counts = model.nll(logits, teacher)
            code = (model.aggregate_nll(level_nll, counts) if arm['code_position_multipliers'] == [1.] * 9
                    else (level_nll * normalized).sum(1).mean())
            contextual, secondary = model.semantic_losses(prediction, ada, targets_for_rows(model, train, positions))
            loss = code + coefs['primary'] * contextual + lexical * secondary
            loss.backward()
            if update == 1:
                for name, params in model.groups.items():
                    if not any(p.grad is not None and torch.any(p.grad != 0).item() for p in params):
                        raise ValueError(f'No gradient in {name}')
            torch.nn.utils.clip_grad_norm_(
                [p for group in model.groups.values() for p in group], 1., error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            exposed += len(positions)
            totals += len(positions) * torch.stack((code.detach(), contextual.detach(), secondary.detach(), loss.detach()))
            if update % 250 == 0:
                frozen.write(OUT / 'progress.json', {'arm': arm['name'], 'epoch': epoch,
                             'epoch_updates': update, 'updates_per_epoch': STEPS,
                             'job_id': os.environ['SLURM_JOB_ID']})
        assert update == STEPS and exposed == ROWS
        assert tensor_hash(model.vq) == vq_digest
        report = development(model, train, val, maps, frequency)
        report.update(epoch=epoch, updates=epoch * STEPS, training_rows=exposed,
                      loss_components=dict(zip(('weighted_code_ce','contextual_raw','lexical_raw','objective'),
                                               (totals / exposed).tolist())),
                      model_state_sha256=':'.join(tensor_hash(module) for module in model.modules))
        epochs.append(report)
        frozen.write(OUT / f'{arm["name"]}_epoch{epoch}.json', report)
        print(arm['name'], epoch, report['content_f1']['matched'], report['content_margin'], flush=True)
    return {'arm': arm, 'level_weights': normalized.tolist(),
            'contextual_coefficient': coefs['primary'], 'lexical_coefficient': lexical, 'epochs': epochs}


def main():
    assert os.environ['SLURM_JOB_ID'] and torch.cuda.is_available() and 'L40S' in torch.cuda.get_device_name()
    os.umask(0o077)
    torch.set_num_threads(4)
    runtime = frozen.configure()
    plan_path = Path(sys.argv[1])
    plan = frozen.read(plan_path, sys.argv[2])
    assert plan['worker_sha256'] == frozen.sha(__file__) and plan['epochs_per_arm'] == 2
    cell = next(c for c in frozen.read(PARENT, PARENT_SHA)['checkpoints'] if c['experiment'] == 'NCM-520')
    assert (cell['epoch'], cell['update'], cell['seed']) == (31, 42997, 84)
    manifest, checkpoint, archived = frozen.bind(cell)
    assert (manifest['training_rows'], manifest['validation_rows'], manifest['batch_size']) == (ROWS, DEV_ROWS, BATCH)
    assert manifest['conditioning_code_corruption']['probability'] == .05 and manifest['confirmation_path'] is None
    assert not manifest['final_test_opened'] and not manifest['confirmation_opened']
    asset = Path(manifest['data_root'])
    ready = frozen.read(asset / 'READY.json', manifest['asset_ready_sha256'])
    verified = ('train_indices.npy', 'vocabulary.json', 'frequency_prior.json',
                'train/signals.json', 'train/metadata.npz', 'train/embeddings_ada.npy',
                'validation/signals.json', 'validation/metadata.npz', 'validation/embeddings_ada.npy')
    for p in verified:
        assert frozen.sha(asset / p) == ready['files'][p], p
    train = Rows(asset / 'train', np.load(asset / 'train_indices.npy', allow_pickle=False))
    val = Rows(asset / 'validation')
    assert len(train) == ROWS and len(set(train.indices)) == ROWS and len(val) == DEV_ROWS
    assert val.sentences == archived['targets'] and val.groups == archived['groups']
    assert set(train.groups).isdisjoint(val.groups)
    maps = frozen.read(Path(manifest['validation_controls_path']))
    assert maps == archived['control_maps']
    assert all(sorted(maps[c]) == list(range(DEV_ROWS)) for c in ('circular', 'shuffled', 'duration_matched'))
    frequency = frozen.read(asset / 'frequency_prior.json')['text']
    assert archived['outputs']['frequency_prior'] == [frequency] * DEV_ROWS

    calibration_path = Path(manifest['semantic_calibration']['path'])
    calibration = frozen.read(calibration_path, CALIBRATION_SHA)
    assert calibration['manifest_sha256'] == cell['manifest_sha256'] and calibration['seed'] == cell['seed']
    manifest['semantic_calibration'] = {'path': str(calibration_path), 'sha256': CALIBRATION_SHA}
    manifest['semantic_coefficients'] = calibration['coefficients']
    frozen.set_seed(cell['seed'])
    model = Models(manifest['family'], cell['seed'], ROOT, frozen.read(asset / 'vocabulary.json')['words'],
                   torch.device('cuda'))
    weights = torch.load(checkpoint, map_location='cpu', weights_only=False)['models']
    assert frozen.model_hash(weights) == cell['model_state_sha256']
    frozen.load_model_state_exact(model, weights)
    with evaluation(model.modules):
        for start in (0, 128):
            signals, _, _, lengths = collate([val[i] for i in range(start, start + BATCH)])
            assert model.generate(model.predict(signals, lengths)) == archived['outputs']['matched'][start:start+BATCH]
        labels = model.labels(train.sentences).cpu()
    assert labels.shape == (ROWS, sum(LEVELS))
    OUT.mkdir(mode=0o700)
    frozen.write(OUT / 'start.json', {'job_id': os.environ['SLURM_JOB_ID'], 'checkpoint': cell,
                 'device': torch.cuda.get_device_name(), 'development_replay_rows': 16, 'runtime': runtime,
                 'plan_sha256': sys.argv[2]})
    prepare_training(model, train, manifest, OUT, cell['manifest_sha256'])
    results = [run_arm(arm, model, (train, val), plan, manifest, cell, weights, labels, maps, frequency)
               for arm in plan['arms']]
    frozen.write(OUT / 'aggregate.json', {'status': 'COMPLETED_MATCHED_11K_NCM_WEIGHT_PILOT',
        'job_id': os.environ['SLURM_JOB_ID'], 'plan_sha256': sys.argv[2], 'checkpoint': cell,
        'original_development': frozen.summarize(archived), 'training_rows': ROWS, 'validation_rows': DEV_ROWS,
        'held_out_scores_used': False, 'protected_data_opened': False, 'pilot_weights_persisted': False,
        'results': results})


if __name__ == '__main__':
    main()
