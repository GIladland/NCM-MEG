"""Compare fixed guidance schedules on the original 1,026 Sherlock dev spans."""
import os
from pathlib import Path
from types import FunctionType

import evaluate_t5_held_recordings_20261215 as frozen
import torch

from brainmosaic_sherlock_chunks import LazySignals
from brainncm.content_words_relational_v2 import content_overlap_metrics
from brainncm.generation_diagnostics import secondary_metrics
from brainncm.refinement_trace import LEVELS, decode_refinements
from brainncm import soft_prefix_cfg
from brainncm.soft_prefix import generate_with_soft_prefix
from brainncm.t5_scaling_runtime_20261207 import namespace
from train_capacity import decode_codes

ROOT = frozen.ROOT
OUT = ROOT / 'campaign-status/66k_guidance_schedules_20261216'
SCHEDULES = {
    'native': (0.0,) * 9,
    'late_ramp': tuple(i / 8 for i in range(9)),
    'flat': (0.5,) * 9,
    'early_ramp': tuple((8 - i) / 8 for i in range(9)),
}


def scheduled_decoder(schedule):
    original = soft_prefix_cfg.generate_with_soft_prefix_cfg.__wrapped__

    def guide(conditional, unconditional, *, guidance_scale, level_index, number_of_levels):
        assert guidance_scale == 1 and number_of_levels == len(schedule)
        strength = schedule[level_index]
        return (1 + strength) * conditional - strength * unconditional

    # Bind only the guidance rule in a private namespace for this inference run.
    scope = dict(original.__globals__, classifier_free_logits=guide)
    return torch.no_grad()(FunctionType(original.__code__, scope))


def metrics(texts, targets):
    content = content_overlap_metrics(texts, targets)
    words = secondary_metrics({'predictions': texts}, targets)['predictions']
    return {
        'content_f1': content['f1'],
        'all_word_f1': words['all_word_macro_f1'],
        'wer': words['wer'],
        'content_hit_rows': sum(bool(row['overlap_counts']) for row in content['per_sample']),
    }


def score(level_outputs, references, donor):
    results = []
    for level, matched in enumerate(level_outputs, start=1):
        assert len(matched) == len(references)
        actual = metrics(matched, references)
        control = metrics([matched[i] for i in donor], references)
        delta = {key: actual[key] - control[key] for key in actual}
        results.append({'level': level, 'matched': actual, 'duration_matched': control,
                        'matched_minus_duration_matched': delta})
    return results


@torch.inference_mode()
def main():
    job = os.environ['SLURM_JOB_ID']
    os.umask(0o077)
    assert not OUT.exists()
    assert frozen.sha(soft_prefix_cfg.__file__) == 'f7c6d0346c8ee016e65e6aff35135074b16f8d184c56f4b90c4edd2c480a90e5'
    torch.set_num_threads(int(os.environ['SLURM_CPUS_PER_TASK']))
    frozen.configure()
    protocol = frozen.read(ROOT / 'experiment-plans/t5_held_recordings_20261215.json')
    cell = next(c for c in protocol['checkpoints'] if c['experiment'] == 'NCM-539')
    assert (cell['epoch'], cell['seed'], cell['update']) == (28, 84, 233968)
    manifest, checkpoint, archived = frozen.bind(cell)
    assert (manifest['training_rows'], manifest['validation_rows']) == (66842, 1026)
    asset = Path(manifest['data_root'])
    ready = frozen.read(asset / 'READY.json', manifest['asset_ready_sha256'])
    dev_path = asset / 'validation/signals.json'
    frozen.read(dev_path, ready['files']['validation/signals.json'])
    vocab = frozen.read(asset / 'vocabulary.json', ready['files']['vocabulary.json'])['words']
    references = archived['targets']
    donor = archived['control_maps']['duration_matched']
    native = archived['outputs']['matched']
    assert len(references) == len(native) == len(donor) == 1026
    assert sorted(donor) == list(range(1026)) and all(i != d for i, d in enumerate(donor))
    assert [native[i] for i in donor] == archived['outputs']['duration_matched']

    assert torch.cuda.is_available() and 'L40S' in torch.cuda.get_device_name()
    device = torch.device('cuda')
    frozen.set_seed(cell['seed'])
    model = namespace(1027)['Models'](manifest['family'], cell['seed'], ROOT, vocab, device)
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)['models']
    assert frozen.model_hash(state) == cell['model_state_sha256']
    frozen.load_model_state_exact(model, state)
    del state
    for module in model.modules + [model.vq]:
        module.eval().requires_grad_(False)

    reader = LazySignals(dev_path, max_cache_gb=0)
    prefixes = []
    try:
        for start in range(0, len(reader), 8):
            stop = min(start + 8, len(reader))
            signals = torch.stack([torch.as_tensor(reader[i], dtype=torch.float32) for i in range(start, stop)])
            lengths = [row['end_sample'] - row['start_sample'] for row in reader.rows[start:stop]]
            prediction = model.predict(signals, lengths).to(device)
            prefixes.append(tuple(value.cpu() for value in (
                *model.bridge(prediction), *model.bridge(prediction, force_null=True))))
    finally:
        for handle in reader.files.values():
            handle.close()
    print(f'Encoded {len(reader)} frozen development windows', flush=True)

    results = {}
    for name, schedule in SCHEDULES.items():
        outputs = [[] for _ in LEVELS]
        decode = scheduled_decoder(schedule)
        for index, batch in enumerate(prefixes):
            prefix, mask, null, null_mask = (value.to(device) for value in batch)
            codes = (generate_with_soft_prefix(model.decoder, prefix, mask) if name == 'native'
                     else decode(model.decoder, prefix, mask, null, null_mask, guidance_scale=1.0))
            if index in (0, len(prefixes) // 2) and name == 'late_ramp':
                original = soft_prefix_cfg.generate_with_soft_prefix_cfg(
                    model.decoder, prefix, mask, null, null_mask, guidance_scale=1.0)
                assert torch.equal(codes, original), 'Late ramp disagrees with the existing CFG path'
            decoded = decode_refinements(model.tk, codes)
            assert decoded[-1] == decode_codes(model.tk, codes), 'Final refinement differs from native tokenizer decode'
            for all_texts, texts in zip(outputs, decoded, strict=True):
                all_texts.extend(texts)
        if name == 'native':
            assert outputs[-1] == native, 'Full native development text replay failed'
        results[name] = {'guidance': schedule, 'levels': score(outputs, references, donor)}
        print(f'{name} scored across all nine levels and all {len(references)} rows', flush=True)

    OUT.mkdir(exist_ok=False)
    frozen.write(OUT / 'aggregate.json', {
        'status': 'COMPLETED_FIXED_DEVELOPMENT_GUIDANCE_SWEEP', 'job_id': job,
        'rows': len(references), 'panel': 'validation1026', 'device': str(device),
        'checkpoint': cell, 'optimizer_updates': 0, 'native_archived_replay_rows': 1026,
        'guidance_source_sha256': frozen.sha(soft_prefix_cfg.__file__),
        'script_sha256': frozen.sha(__file__), 'schedules': results,
    })


if __name__ == '__main__':
    main()
