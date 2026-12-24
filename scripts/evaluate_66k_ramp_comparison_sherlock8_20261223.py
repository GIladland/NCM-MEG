"""Compare 66k CFG training and inference on the existing Sherlock 8 panel."""

import argparse
import hashlib
import json
import os

import evaluate_66k_late_guidance_sh8_sharded_20261217 as reference
from evaluate_final_varsity_01_test_route_levels import bind_test


prior, torch, ROOT = reference.prior, reference.torch, reference.ROOT
OUT = ROOT / 'campaign-status/sh8_training_vs_inference_ramp_20261223'
EPOCHS = (18, 28)
PROFILES = ('native', 'late_ramp')
CHECKPOINTS = {
    18: (
        'd19a8473a5884715d6baa223b5af67e7c98a54542ccb9931041d56f9f4175ff4',
        'fa90d5ae6a9e37612e47973761eb13f53f611a327a07ae57a4ed7cee2ba89e61',
    ),
    28: (
        'e2d656af96fbd25d693c172547fee4007693e1069a0b566121d33237b2810c0d',
        'd2c970c0c4a2af6af436c348f65aa35949d66169778b48d004b27239d837b39b',
    ),
}
DEVELOPMENT_REPLAY = {
    18: {
        'native': ('de96a44f3845a9b1ac90738dac9fcdf030f8cf9b76500eda96002997633f6f74',
                   'ec0649a564836c3a7248bcc8ea49b12a55d28c249afb7fe2a1326b9b9702f72e'),
        'late_ramp': ('ce9715854e6505c82d68e5285033e5659c175d791441e1f9d702a8df52cbfdab',
                      'e76a385c35b2483413492ebf55827e810b168a38d2ecae5d2a1b1a01273340e4'),
    },
    28: {
        'native': ('74b0ec47aa0e5a0e9534691b334ee96838fa80a0e88c1084340627481337be3d',
                   '5e9321b306054121455ba51b45f55f5035cf55f2bb4e922105d8b46ee70e1aff'),
        'late_ramp': ('e68ccb1e24b6c1f20160435da84a1b1c0d6ef0f6047e8b40a5ea725564023c89',
                      'b628467ed96de6b16ee0a10fa3573ef9dbf689d2d561239bf37755c8b63c44f5'),
    },
}


@torch.inference_mode()
def worker(task):
    epoch_index, shard = divmod(task, len(reference.SHARD_RANGES))
    epoch = EPOCHS[epoch_index]
    lo, hi = reference.SHARD_RANGES[shard]
    _, cell, test_signals, spec, ids, refs, maps, _, _ = bind_test()
    manifest, _, _ = prior.bind(cell)
    asset = ROOT / manifest['data_root']
    ready = prior.read(asset / 'READY.json', manifest['asset_ready_sha256'])
    train = prior.read(asset / 'train/signals.json', ready['files']['train/signals.json'])
    prior.require(all(spec[key] == train[key] for key in (
        'channel_means', 'channel_stds', 'sample_frequency', 'padded_samples',
    )), 'Frozen holdout normalization changed')
    checkpoint = OUT / f'model_epoch_{epoch:03d}.pt'
    file_hash, state_hash = CHECKPOINTS[epoch]
    prior.require(prior.sha(checkpoint) == file_hash, 'Transferred checkpoint bytes differ')
    prior.configure()
    torch.set_num_threads(int(os.environ['SLURM_CPUS_PER_TASK']))
    prior.set_seed(cell['seed'])
    vocab = prior.read(asset / 'vocabulary.json', ready['files']['vocabulary.json'])['words']
    model = reference.held.Models(manifest['family'], cell['seed'], ROOT, vocab, torch.device('cpu'))
    weights = torch.load(checkpoint, map_location='cpu', weights_only=False)['models']
    prior.require(prior.model_hash(weights) == state_hash, 'Transferred model tensors differ')
    prior.load_model_state_exact(model, weights)
    del weights
    for module in model.modules + [model.vq]:
        module.eval().requires_grad_(False)
    guided = reference.dev.scheduled_decoder(reference.dev.SCHEDULES['late_ramp'])

    def predict(reader, batch):
        signals = torch.stack([torch.as_tensor(reader[i], dtype=torch.float32) for i in batch])
        lengths = [reader.rows[i]['end_sample'] - reader.rows[i]['start_sample'] for i in batch]
        values = model.predict(signals, lengths)
        native = model.generate(values, profile='native')
        prefix, mask = model.bridge(values)
        null, null_mask = model.bridge(values, force_null=True)
        codes = guided(model.decoder, prefix, mask, null, null_mask, guidance_scale=1.)
        return {'native': native, 'late_ramp': reference.dev.decode_codes(model.tk, codes)}

    dev_signals = asset / 'validation/signals.json'
    prior.require(prior.sha(dev_signals) == ready['files']['validation/signals.json'],
                  'Frozen development data changed')
    reader = reference.dev.LazySignals(dev_signals, max_cache_gb=0)
    for number, first in enumerate((0, 512)):
        for profile, texts in predict(reader, range(first, first + 8)).items():
            digest = hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()
            prior.require(digest == DEVELOPMENT_REPLAY[epoch][profile][number],
                          f'Development replay failed at epoch {epoch}, {profile}, rows {first}:{first+8}')
    for handle in reader.files.values():
        handle.close()
    print(f'Development replay passed, epoch {epoch}, both inference profiles', flush=True)

    reader = reference.dev.LazySignals(test_signals, max_cache_gb=0)
    decoded = {profile: [] for profile in PROFILES}
    for first in range(lo, hi, 8):
        for profile, texts in predict(reader, ids[first:min(first + 8, hi)]).items():
            decoded[profile].extend(texts)
        if (first - lo) % 64 == 56:
            print(f'{first + 8 - lo}/{hi-lo}', flush=True)
    for handle in reader.files.values():
        handle.close()
    prior.require(all(len(texts) == hi - lo for texts in decoded.values()), 'Partial Sherlock 8 shard')
    array = os.environ['SLURM_ARRAY_JOB_ID']
    prior.write(OUT / f'array_{array}_task_{task}.private.json', {
        'epoch': epoch, 'shard': shard, 'range': [lo, hi], 'array': array,
        'model_state_sha256': state_hash, 'panel_signature': reference.panel_signature(refs, maps),
        'decoded': decoded,
    })


def collect(array):
    _, cell, _, _, _, refs, maps, native, guided = bind_test()
    panel = reference.panel_signature(refs, maps)

    def score(texts):
        outputs = {'matched': texts}
        outputs.update({control: [texts[index] for index in donors] for control, donors in maps.items()})
        return reference.held.summarize(outputs, refs)

    trained = {}
    for epoch_index, epoch in enumerate(EPOCHS):
        decoded = {profile: [] for profile in PROFILES}
        for shard, bounds in enumerate(reference.SHARD_RANGES):
            task = epoch_index * len(reference.SHARD_RANGES) + shard
            result = prior.read(OUT / f'array_{array}_task_{task}.private.json')
            prior.require((result['epoch'], result['shard'], result['range'], result['array'],
                           result['model_state_sha256'], result['panel_signature']) ==
                          (epoch, shard, list(bounds), array, CHECKPOINTS[epoch][1], panel),
                          'Inconsistent Sherlock 8 shard')
            for profile in PROFILES:
                texts = result['decoded'][profile]
                prior.require(len(texts) == bounds[1] - bounds[0], 'Incomplete Sherlock 8 shard')
                decoded[profile].extend(texts)
        trained[epoch] = {profile: score(texts) for profile, texts in decoded.items()}

    prior.write(OUT / 'aggregate.json', {
        'status': 'COMPLETED_FIXED_SHERLOCK8_RAMP_COMPARISON', 'rows': len(refs),
        'optimizer_updates': 0, 'array': array, 'panel_signature': panel,
        'original_training_epoch_28': {'checkpoint': cell, 'native': score(native), 'late_ramp': score(guided)},
        'late_ramp_training': trained,
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_mutually_exclusive_group(required=True)
    commands.add_argument('--task', type=int)
    commands.add_argument('--collect')
    args = parser.parse_args()
    os.umask(0o077)
    prior.require(os.environ.get('SLURM_JOB_ID'), 'Expected Slurm CPU allocation')
    if args.collect:
        collect(args.collect)
    else:
        worker(args.task)
