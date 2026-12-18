"""Fresh seed-84 NCM objective runs on the original 11k and dev278 split."""
import fcntl
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile

import torch
from torch.utils.data import DataLoader

import train_ncm520_meg_objective_pilot_20261217 as objectives
import train_principled as original
from brainncm.checkpoint_io import atomic_checkpoint
from brainncm.qwen8b_11k_metrics_20261130 import telemetry_row
from publish_scaling_validation1026_wandb_20261212 import settings

prior, frozen = objectives.prior, objectives.frozen
ROOT = prior.ROOT
OUT = ROOT / 'campaign-status/ncm520_objectives_full40_20261218'
PARENT = ROOT / 'experiment-manifests/NCM-520.json'
PARENT_SHA = 'd18c90501c1115cf53a5dc9579ddb90690baa144587d81cef5d0e26a519ab8da'
ENTITY, PROJECT = 'giladland-university-of-oxford', 'Principled_BrainNCM'


def score(model, train, dev, maps, frequency):
    with prior.evaluation(model.modules):
        def predict(data):
            loader = DataLoader(data, batch_size=prior.BATCH, collate_fn=prior.collate)
            return torch.cat([model.predict(signals, lengths).cpu()
                              for signals, _, _, lengths in loader])

        predictions = predict(dev)
        matched = [text for chunk in predictions.split(prior.BATCH) for text in model.generate(chunk)]
        mean = model.generate(predict(train).mean(0, keepdim=True))[0]
        absent = model.generate(predictions[:1], force_null=True)[0]
    outputs = {'matched': matched, 'absent': [absent] * len(dev),
               'mean_prediction': [mean] * len(dev), 'frequency_prior': [frequency] * len(dev)}
    outputs.update({name: [matched[i] for i in maps[name]]
                    for name in ('circular', 'shuffled', 'duration_matched')})
    return frozen.score_outputs(outputs, dev.sentences, dev.groups)


def main():
    import wandb

    plan_path, digest, arm = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    plan = frozen.read(plan_path, digest)
    assert plan['worker_sha256'] == frozen.sha(__file__)
    assert frozen.sha(objectives.__file__) == plan['objective_source_sha256']
    assert frozen.sha(prior.__file__) == objectives.OLD_WORKER_SHA
    assert arm in objectives.ARMS and list(plan['arms']) == list(objectives.ARMS)
    assert plan['epochs'] == 40 and plan['baseline_sha256'] == frozen.sha(PARENT) == PARENT_SHA
    assert os.environ['SLURM_JOB_ID'].isdecimal() and 'L40S' in torch.cuda.get_device_name()
    os.umask(0o077)
    torch.set_num_threads(4)
    runtime = frozen.configure()
    manifest = original.verify(PARENT)
    assert (manifest['seed'], manifest['training_rows'], manifest['validation_rows'],
            manifest['updates'], manifest['batch_size']) == (84, prior.ROWS, 278, 55480, 8)
    assert not manifest['confirmation_path'] and not manifest['final_test_opened']
    asset = Path(manifest['data_root'])
    ready = frozen.read(asset / 'READY.json', manifest['asset_ready_sha256'])
    assert ready['files']['capacity32_indices.npy'] == frozen.sha(asset / 'capacity32_indices.npy')
    dest = OUT / arm
    dest.mkdir(mode=0o700)
    train = prior.Rows(asset / 'train', prior.np.load(asset / 'train_indices.npy', allow_pickle=False))
    dev = prior.Rows(asset / 'validation')
    assert (len(train), len(dev)) == (prior.ROWS, 278) and set(train.groups).isdisjoint(dev.groups)
    maps = frozen.read(Path(manifest['validation_controls_path']))
    archive = ROOT / 'artifacts/NCM-520'
    baseline_panels = [frozen.read(archive / f'validation278_native_epoch_{epoch:03d}.json')
                       for epoch in range(1, 41)]
    assert all(p['epoch'] == epoch and p['update'] == prior.STEPS * epoch and
               p['rows'] == 278 and p['manifest_sha256'] == PARENT_SHA and p['control_maps'] == maps and
               p['targets'] == dev.sentences and p['groups'] == dev.groups
               for epoch, p in enumerate(baseline_panels, 1))
    frequency = frozen.read(asset / 'frequency_prior.json')['text']
    calibration_path = Path(manifest['semantic_calibration']['path'])
    calibration = frozen.read(calibration_path, prior.CALIBRATION_SHA)
    assert (calibration['manifest_sha256'], calibration['seed']) == (PARENT_SHA, 84)
    manifest['semantic_calibration'] = {'path': str(calibration_path), 'sha256': prior.CALIBRATION_SHA}
    manifest['semantic_coefficients'] = calibration['coefficients']

    original.set_seed(84)
    model = prior.Models(manifest['family'], 84, ROOT, frozen.read(asset/'vocabulary.json')['words'],
                         torch.device('cuda'))
    initial = {key: prior.tensor_hash(getattr(model, key)) for key in ('encoder', 'bridge', 'decoder')}
    proof_file = calibration_path.with_name('proof.json')
    proof = frozen.read(proof_file)
    assert initial == proof['initial_core']
    vq = prior.tensor_hash(model.vq)
    with prior.evaluation(model.modules):
        labels = model.labels(train.sentences).cpu()
    assert labels.shape == (prior.ROWS, sum(prior.LEVELS))
    prior.prepare_training(model, train, manifest, dest, digest)
    text_ids = objectives.identities(train)
    donor, donor_receipt = objectives.duration_donors(train, text_ids)
    coefficients = model.semantic_coefficients
    modified = None
    if arm == 'lower_lexical':
        modified = objectives.calibrate_lower_ratio(model, train, .75, asset)
        assert initial == {key: prior.tensor_hash(getattr(model, key)) for key in initial}
        coefficients = modified['coefficients']
    original.set_seed(20084)
    optimizer, scheduler = prior.make_optimizer(model, manifest, 0)
    frozen.write(dest/'start.json', {'job_id': os.environ['SLURM_JOB_ID'], 'runtime': runtime,
                 'initial_state': initial, 'training_rows': len(train), 'validation_rows': len(dev),
                 'coefficients': coefficients, 'calibration': modified, 'donors': donor_receipt,
                 'plan_sha256': digest, 'parent_weights_loaded': False})
    best_rank = (-math.inf,) * 4
    best_epoch = 0
    with tempfile.TemporaryDirectory(prefix='ncm520-full40-', dir='/tmp') as scratch:
        assert shutil.disk_usage(scratch).free >= 2**30
        # Keep intermediate weight snapshots local to the allocation.
        metric_path = Path(scratch) / 'selected.pt'
        for epoch in range(1, 41):
            total = torch.zeros(6, device=model.device)
            exposed = 0
            for module in model.modules:
                module.train()
            model.vq.eval()
            order = torch.randperm(len(train), generator=torch.Generator().manual_seed(84 + epoch))
            loader = DataLoader(train, batch_size=8, sampler=order.tolist(), collate_fn=prior.collate)
            for step, (signals, ada, pos, lengths) in enumerate(loader, 1):
                optimizer.zero_grad(set_to_none=True)
                prediction = model.predict(signals, lengths)
                teacher = labels[pos]
                drop = torch.rand(len(pos), device=model.device) < .1
                logits, _ = model.logits(prediction, teacher, dropout_mask=drop)
                nll, counts = model.nll(logits, teacher)
                ce = model.aggregate_nll(nll, counts)
                targets = prior.targets_for_rows(model, train, pos)
                if arm == 'duration_negatives':
                    context, lexical = objectives.hard_negative_losses(
                        model, prediction, ada, targets, prior.targets_for_rows(model, train, donor[pos]),
                        [text_ids[i] for i in pos.tolist()])
                else:
                    context, lexical = model.semantic_losses(prediction, ada, targets)
                penalty = ce.detach().new_zeros(())
                update = (epoch - 1) * prior.STEPS + step
                if arm == 'late_code_margin' and (update - 1) % 4 == 0:
                    auxiliary = objectives.late_margin(model, train, pos, donor, signals, lengths, teacher, drop)
                    if auxiliary is not None:
                        penalty, gap = auxiliary
                        total[5] += gap
                loss = ce + coefficients['primary'] * context + coefficients['secondary'] * lexical + .15 * penalty
                loss.backward()
                if update == 1:
                    assert all(any(p.grad is not None and torch.any(p.grad != 0).item() for p in group)
                               for group in model.groups.values())
                torch.nn.utils.clip_grad_norm_([p for group in model.groups.values() for p in group],
                                               1., error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                exposed += len(pos)
                total[:5] += len(pos) * torch.stack([x.detach() for x in (ce, context, lexical, penalty, loss)])
                if step % 250 == 0:
                    frozen.write(dest/'progress.json', {'epoch': epoch, 'optimizer_update': update})
            assert exposed == prior.ROWS and step == prior.STEPS and prior.tensor_hash(model.vq) == vq
            panel = score(model, train, dev, maps, frequency)
            summary = frozen.summarize(panel)
            baseline = frozen.summarize(baseline_panels[epoch - 1])
            metrics = telemetry_row(panel, epoch, update)
            metrics.update({'validation278/f1_content_uplift_vs_duration_matched':
                            summary['content_f1']['matched'] - summary['content_f1']['duration_matched'],
                            'train_epoch/objective': float(total[4]) / exposed})
            row = {'epoch': epoch, 'update': update, 'plan_sha256': digest, 'panel': summary,
                   'baseline_same_epoch': baseline, 'content_margin': panel['margin'],
                   'baseline_content_margin': baseline_panels[epoch - 1]['margin'],
                   'recordings': {group: frozen.summarize(report) for group, report in panel['per_group'].items()},
                   'metrics': metrics, 'mean_loss': (total[:5]/exposed).tolist(),
                   'late_gap_sum': float(total[5])}
            rank = (panel['margin'], summary['content_f1']['matched'],
                    summary['all_word_f1']['matched'], -epoch)
            if rank > best_rank:
                best_rank, best_epoch = rank, epoch
                atomic_checkpoint({'plan_sha256': digest, 'epoch': epoch, 'update': update,
                                   'models': {key: getattr(model, key).state_dict() for key in initial}}, metric_path)
            frozen.write(dest/f'epoch_{epoch:03d}.json', row)
            print(arm, epoch, summary['content_f1']['matched'], panel['margin'], flush=True)
        # Copy the one selected snapshot under the same admission lock as other jobs.
        floor = plan['minimum_free_bytes']
        with (ROOT/'campaign-status/no_ada_20261111/dispatcher.lock').open('rb') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            best = dest/'selected.pt'
            if shutil.disk_usage(dest).free >= floor + metric_path.stat().st_size + 32*2**20:
                temporary = dest/'selected.partial'
                with temporary.open('xb') as stream, metric_path.open('rb') as source:
                    shutil.copyfileobj(source, stream, 8*2**20)
                    stream.flush()
                    os.fsync(stream.fileno())
                assert frozen.sha(temporary) == frozen.sha(metric_path)
                temporary.replace(best)
            frozen.write(dest/'completion.json', {'status': 'COMPLETED_FIXED40', 'epochs': 40,
                         'updates': 55480, 'selected_epoch': best_epoch, 'plan_sha256': digest,
                         'selected_weights_sha256': frozen.sha(best) if best.exists() else None})
        # Upload only committed scalar rows. A publication failure preserves completed training.
        with wandb.init(entity=ENTITY, project=PROJECT, id=f'ncm520-full40-{arm.replace("_", "-")}-s84-v1',
                        group='11k NCM full 40 from scratch | seed84', name=f'11k NCM | {arm} | fresh seed84',
                        dir=scratch, resume='never', settings=settings(wandb),
                        config={'plan_sha256': digest, 'seed': 84, 'epochs': 40, 'training_rows': 11092,
                                'validation_rows': 278, 'baseline': 'NCM-520'}) as run:
            run.define_metric('epoch')
            run.define_metric('validation278/*', step_metric='epoch')
            for epoch in range(1, 41):
                run.log(frozen.read(dest/f'epoch_{epoch:03d}.json')['metrics'])


if __name__ == '__main__':
    main()
