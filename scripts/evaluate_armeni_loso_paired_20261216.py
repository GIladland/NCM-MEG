"""Evaluate both frozen 001+002 models on the same 312 subject-003 rows."""
from collections import Counter
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

import resume_armeni_loso_storage_20261216 as resume
from load_ahead_queue_20261130 import now, run, save
from monitor_epoch30_code_corruption import account
from register_code_corruption import read, sha, write_new

ROOT = resume.ROOT
OUT = ROOT / 'campaign-status/armeni_loso_held003_paired_20261216'
BATCH = ROOT / 'submit-jobs/armeni_loso_held003_paired_20261216.sbatch'
T5_OUT = ROOT / 'campaign-status/armeni_loso_t5_ar_train003_20261216'
FOLDS = (resume.OUT, T5_OUT)
TRAINING_REG = (resume.binding.RECOVERY_TRAIN, T5_OUT)
NAMES = ('ncm', 't5_ar')
DEADLINE = 8 * 24 * 60 * 60


def files():
    return {str(path): sha(path) for path in
            (Path(__file__).resolve(), BATCH, Path(resume.__file__).resolve(),
             ROOT / 'scripts/train_armeni_loso_t5_ar_20261216.py')}


def submit(mode, after=None):
    cmd = ['sbatch', '-M', 'htc', '--parsable', f'--job-name=PNT_armeni_paired_{mode}']
    if after:
        cmd.append(f'--dependency=afterany:{after}')
    if mode == 'eval':
        cmd.extend(['--time=08:00:00', '--cpus-per-task=4', '--mem=40G'])
    return int(run([*cmd, str(BATCH), mode]).split(';')[0])


def activate():
    with resume.full.LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        OUT.mkdir(exist_ok=False, mode=0o700)
        write_new(OUT / 'registration.json', {'files': files(), 'deadline': time.time() + DEADLINE,
                  'train': ['001', '002'], 'held': '003', 'held_session': '009', 'rows': 312})
        jid = submit('watch')
        save(OUT / 'state.json', {'job': jid, 'eval_job': None, 'status': 'WAITING_SOURCE_SELECTIONS'})
        print(jid, flush=True)


def watch():
    registration = read(OUT / 'registration.json')
    assert registration['files'] == files()
    lock_path = resume.full.LOCK
    job = int(os.environ['SLURM_JOB_ID'])
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = read(OUT / 'state.json')
        if state['eval_job'] or time.time() >= registration['deadline']:
            return
        assert job == state['job']
        state['job'] = submit('watch', job)
        save(OUT / 'state.json', state)
    until = time.monotonic() + 24 * 60
    while time.monotonic() < until:
        with lock_path.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = read(OUT / 'state.json')
            statuses = [read(folder / 'state.json')['status'] for folder in FOLDS]
            state['source_status'] = dict(zip(NAMES, statuses))
            if statuses == ['COMPLETED_FIXED40'] * 2 and not state['eval_job']:
                for folder in FOLDS:
                    assert read(folder / 'frozen_source_selection.json')['held_opened'] is False
                state.update(eval_job=submit('eval'), status='SUBMITTED_PAIRED_EVALUATION')
            state['utc'] = now()
            save(OUT / 'state.json', state)
            if state['eval_job']:
                return
        time.sleep(60)


def frozen_cells():
    cells = []
    for folder, inputs in zip(FOLDS, TRAINING_REG):
        manifest_path = inputs / 'manifest.json'
        registration = read(inputs / 'registration.json')
        manifest = read(manifest_path)
        manifest_hash = sha(manifest_path)
        selection = read(folder / 'frozen_source_selection.json')
        final = read(Path(manifest['artifact_root']) / 'result.json')
        assert final['manifest_sha256'] == selection['manifest_sha256'] == registration['manifest_sha256'] == manifest_hash
        assert final['status'] == 'COMPLETED_FIXED40' and final['update'] == 28520
        assert tuple(registration['source_subjects']) == ('001', '002') and registration['held_subject'] == '003'
        assert selection['held_opened'] is False and 1 <= selection['epoch'] <= 40
        epoch = selection['epoch']
        artifact = Path(manifest['artifact_root'])
        dev = artifact / f'validation_armeni_native_epoch_{epoch:03d}.json'
        checkpoint = artifact / f'model_epoch_{epoch:03d}.pt'
        selected = read(dev)
        identity = read(checkpoint.with_suffix('.identity.json'))
        assert sha(dev) == selection['source_panel_sha256'] and selected['rows'] == 946
        assert selected['model_state_sha256'] == identity['model_state_sha256']
        assert identity['epoch'] == epoch and identity['manifest_sha256'] == manifest_hash
        assert sha(checkpoint) == identity['checkpoint_sha256']
        for parent in manifest['parents'].values():
            assert sha(Path(parent['path'])) == parent['sha256']
        cells.append((manifest, checkpoint, identity))
    return cells


def predictions(model, rows, device):
    import numpy as np
    import torch

    outputs = []
    for start in range(0, len(rows), 8):
        batch = rows[start:start + 8]
        lengths = torch.tensor([signal.shape[-1] for signal, _ in batch])
        data = np.zeros((len(batch), 269, 2500), dtype=np.float32)
        for index, (signal, _) in enumerate(batch):
            data[index, :, :signal.shape[-1]] = signal
        role = 'held_evaluation' if batch[0][1] == '003' else 'selection'
        outputs.append(model.encoder(torch.from_numpy(data).to(device), lengths,
                                     [subject for _, subject in batch], role=role).float().cpu())
    return torch.cat(outputs)


class SourceRows:
    """Crop lazily from the source-only compact signal bank."""

    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        return [(self.rows.signals[self.rows.offsets[index]:self.rows.offsets[index + 1]].T,
                 self.rows.subjects[index]) for index in range(*key.indices(len(self)))]


def evaluate():
    import numpy as np
    import torch
    import prepare_armeni_loso_source_cache_20261213_v3 as loader
    import train_armeni_loso_t5_ar_20261216 as baseline
    from brainncm.content_words_relational_v2 import content_tokens
    from brainncm.deterministic_execution_20261210 import configure
    from brainncm.principled_runtime import evaluation, tensor_hash
    from brainncm.qwen8b_11k_metrics_20261130 import score_outputs
    from evaluate_t5_held_recordings_20261215 import summarize
    from train_principled import maps_for
    from types import SimpleNamespace

    registration = read(OUT / 'registration.json')
    jid = int(os.environ['SLURM_JOB_ID'])
    assert jid == read(OUT / 'state.json')['eval_job'] and registration['files'] == files()
    assert not torch.cuda.is_available()
    cells = frozen_cells()
    binding = resume.binding
    original_runtime = binding.proof.runtime
    baseline.original_runtime = original_runtime
    binding.bind()
    configure()
    torch.set_num_threads(4)
    device = torch.device('cpu')
    start = OUT / 'start.json'
    write_new(start, {'job_id': jid, 'checkpoints': [cell[2] for cell in cells],
                      'held_session': '009', 'optimizer_updates': 0})
    folds = loader.read(loader.FOLDS, binding.proof.FOLD_SHA)
    fold, = [entry for entry in folds['folds'] if entry['held_subject'] == '003']
    ledger = loader.read(loader.LEDGER, folds['row_ledger_sha256'])
    normalizer = loader.read(loader.MOMENTS / 'held_003_normalizer.json', binding.proof.NORM_SHA)
    assert tuple(normalizer['source_subjects']) == ('001', '002') and normalizer['fitting_role'] == 'training'
    assert fold['held_subject_evaluation_session'] == '009' and fold['evaluation_rows'] == 312
    held_subject = ledger['subjects']['003']
    by_id = {row['row_uid']: row for row in held_subject['development']}
    ids = fold['evaluation_row_uids']
    held = [by_id[key] for key in ids]
    assert len(held) == len(set(ids)) == 312
    assert not set(ids) & (set(fold['training_row_uids']) | set(fold['selection_row_uids']))
    assert all(row['subject'] == '003' and row['session'] == '009' and row['clock_verified']
               and row['sfreq'] == 250 and 0 < row['end_sample'] - row['start_sample'] <= 2500
               and all(row['channel_names'] == cell[0]['channel_names'] for cell in cells) for row in held)
    recording, = [row for row in held_subject['recordings'] if row['session'] == '009']
    size = [row['end_sample'] - row['start_sample'] for row in held]
    groups = [row['group'] for row in held]
    refs = [row['text'] for row in held]
    maps = maps_for(SimpleNamespace(groups=groups, durations=[n / 250 for n in size]))
    scratch = Path(os.environ.get('SLURM_TMPDIR') or tempfile.gettempdir()).resolve()
    assert scratch.stat().st_dev != ROOT.stat().st_dev and shutil.disk_usage(scratch).free >= 9 * 2**30
    report = {}
    with tempfile.TemporaryDirectory(dir=scratch, prefix='armeni-paired-') as work:
        directory = Path(work)
        Rows, _ = resume.full.source_data(directory)
        source = Rows(directory / 'train')
        assert len(source) == 5702
        tokens = [content_tokens(text) for text in source.sentences]
        counts = Counter(word for row in tokens for word in row)
        docs = Counter(word for row in tokens for word in set(row))
        vocabulary = sorted(word for word, count in docs.items() if count >= 2)
        budget = max(1, int(np.median([len(row) for row in tokens])))
        prior = ' '.join(word for word, _ in counts.most_common(budget))
        path, offsets = loader.build_compact('held_evaluation', held, {('003', '009'): recording},
                                             {}, directory, normalizer)
        samples = np.load(path, mmap_mode='r', allow_pickle=False)
        target = [(samples[offsets[i]:offsets[i + 1]].T, '003') for i in range(len(held))]
        for name, (manifest, checkpoint, identity), runtime in zip(
            NAMES, cells, (original_runtime, baseline.t5_runtime)
        ):
            namespace, family = runtime(manifest, None, None, None, None)
            model = namespace['Models'](family, 84, ROOT, vocabulary, device)
            payload = torch.load(checkpoint, map_location=device, weights_only=False)
            for module in ('encoder', 'bridge', 'decoder'):
                getattr(model, module).load_state_dict(payload['models'][module], strict=True)
            del payload
            digest = sha256(':'.join(tensor_hash(module) for module in model.modules).encode()).hexdigest()
            assert digest == identity['model_state_sha256']
            with evaluation(model.modules):
                mean = predictions(model, SourceRows(source), device).mean(0, keepdim=True)
                prediction = predictions(model, target, device)
                matched = [text for batch in prediction.split(8) for text in model.generate(batch, profile='native')]
                absent, = model.generate(prediction[:1], force_null=True, profile='native')
                mean_text, = model.generate(mean, profile='native')
            outputs = {'matched': matched,
                       **{key: [matched[index] for index in maps[key]]
                          for key in ('circular', 'shuffled', 'duration_matched')},
                       'absent': [absent] * len(held), 'mean_prediction': [mean_text] * len(held),
                       'frequency_prior': [prior] * len(held)}
            panel = score_outputs(outputs, refs, groups)
            write_new(OUT / f'{name}_private_panel.json', {'panel': panel, 'row_uids': ids, 'maps': maps})
            report[name] = {**summarize(panel), 'epoch': identity['epoch'],
                            'content_hit_rows': {k: v['content_hit_rows'] for k, v in panel['vocabulary'].items()}}
            print(name, identity['epoch'], report[name]['content_f1']['matched'], flush=True)
    write_new(OUT / 'aggregate.json', {'status': 'COMPLETED_ARMENI_HELD003_PAIRED', 'job_id': jid,
              'rows': len(held), 'subject': '003', 'session': '009', 'same_rows_and_control_maps': True,
              'row_order_sha256': sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest(),
              'text_overlap': fold['exact_normalized_text_overlap_counts'], 'optimizer_updates': 0,
              'session010_opened': False, 'results': report})


if __name__ == '__main__':
    os.umask(0o077)
    {'activate': activate, 'watch': watch, 'eval': evaluate}[sys.argv[1]]()
