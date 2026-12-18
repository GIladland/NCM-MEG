"""Full native NCM training for the first Armeni leave-one-subject-out fold."""
import argparse
from collections import Counter
import datetime as dt
import fcntl
import gc
import inspect
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

import prove_armeni_loso_ncm_20261216 as gate
from load_ahead_queue_20261130 import now, run, save
from monitor_epoch30_code_corruption import TERMINAL, account
from register_code_corruption import read, sha, write_new

ROOT = gate.ROOT
OUT = ROOT / 'campaign-status/armeni_loso_ncm_train003_20261216'
REG, STATE, MAN = (OUT / f'{key}.json' for key in ('registration', 'state', 'manifest'))
DEST = ROOT / 'artifacts/armeni-loso-ncm-held003-s84'
BATCH = ROOT / 'submit-jobs/armeni_loso_ncm_train003_20261216.sbatch'
LOCK = ROOT / 'campaign-status/no_ada_20261111/dispatcher.lock'
TRAIN, DEV, STEPS, EPOCHS = 5702, 946, 713, 40
END = STEPS * EPOCHS
ENDS = [*range(2500, END, 2500), END]
FLOOR = 34 * 2**30
NAME = 'PNT_armeni_loso_ncm_003'
PROOF_DIR = gate.OUT


def files():
    return {str(p): sha(p) for p in [Path(__file__).resolve(), BATCH, Path(gate.__file__).resolve(), gate.PILOT]}


def proof_receipt():
    job = read(PROOF_DIR / 'admission.json')['job_id']
    if account(job) != ('COMPLETED', '0:0'):
        raise ValueError('Actual successful source-only GPU proof required')
    folder = PROOF_DIR / str(job)
    proof = read(folder / 'proof.json')
    registration = read(folder / 'registration.json')
    assert proof['status'] == 'PASSED_NCM_ARMENI_LOSO_003_SOURCE_ONLY_GPU_PROOF'
    assert int(proof['job_id']) == job and not proof['held_signal_or_labels_opened']
    assert registration['runner_sha256'] == sha(Path(gate.__file__))
    from hashlib import sha256
    assert sha256(gate.source_for(proof=False).encode()).hexdigest() == registration['production_sha256']
    return folder / 'proof.json'


def submit_cpu(state, after=None):
    args = ['sbatch', '-M', 'htc', '--parsable', f'--job-name={NAME}_ctl']
    if after:
        args.append(f'--dependency=afterany:{after}')
    job = int(run([*args, str(BATCH), 'watch']).split(';')[0])
    state['controllers'].append(job)
    save(STATE, state)


def arm():
    proof_job = read(PROOF_DIR / 'admission.json')['job_id']
    with LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        OUT.mkdir(exist_ok=False)
        pilot = read(gate.PILOT)
        pilot.update(experiment_id='ARMENI-LOSO-HELD003-NCM-S84', artifact_root=str(DEST),
                     training_rows=TRAIN, validation_rows=DEV, updates=END, full_epochs=EPOCHS,
                     segment_ends=ENDS, seed=84, phase='full')
        pilot['wandb'] = {**pilot['wandb'], 'run_id': 'armeni-loso-held003-ada12-temp12-s84',
                          'run_name': 'Armeni NCM | source 001+002 | held 003 | seed84'}
        write_new(MAN, pilot)
        write_new(REG, {'files': files(), 'manifest_sha256': sha(MAN), 'proof_job': proof_job,
                        'source_subjects': gate.SOURCE, 'held_subject': gate.HELD,
                        'source_fold_sha256': gate.FOLD_SHA, 'normalizer_sha256': gate.NORM_SHA,
                        'selection_rule': 'Maximize source-selection matched content-F1 margin over the strongest capability-matched control; tie goes to earlier epoch.',
                        'expires_utc': (dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=8)).isoformat()})
        state = {'status': 'WAITING_SOURCE_PROOF', 'update': 0, 'gpu': None, 'jobs': [], 'controllers': [], 'utc': now()}
        save(STATE, state)
        submit_cpu(state, proof_job)
    print(state, flush=True)


def checked():
    r = read(REG)
    assert files() == r['files'] and sha(MAN) == r['manifest_sha256']
    return r


def source_data(directory):
    import numpy as np
    import torch
    import prepare_armeni_loso_source_cache_20261213_v3 as loader

    folds = loader.read(loader.FOLDS, gate.FOLD_SHA)
    fold, = [entry for entry in folds['folds'] if entry['held_subject'] == gate.HELD]
    ledger = loader.read(loader.LEDGER, folds['row_ledger_sha256'])
    normalizer = loader.read(loader.MOMENTS / 'held_003_normalizer.json', gate.NORM_SHA)
    assert tuple(fold['training_subjects']) == tuple(normalizer['source_subjects']) == gate.SOURCE
    assert normalizer['fitting_role'] == 'training'
    assert set(normalizer['fitting_groups']) == {f'sub-{subject}/ses-{session}'
                                                for subject in gate.SOURCE for session in fold['training_sessions']}
    roles = loader.indexed_rows(fold, ledger)
    cache = ROOT / 'artifacts/armeni_ncm_crop_20261210/sub-001'
    audit = loader.read(ROOT / 'campaign-status/armeni_loso_cached_labels_20261211/audit.json', gate.ADA_SHA)
    labels = loader.labels_for(roles, cache, audit)
    native = read(cache / 'signals_prepared.json')
    assert native['row_audit_sha256'] == folds['row_ledger_sha256']
    sessions = {*fold['training_sessions'], fold['selection_session']}
    assert sessions == {f'{i:03d}' for i in range(1, 9)}
    archived = {(row['subject'], row['session']): row for row in native['recordings']
                if row['subject'] == '001' and row['session'] in sessions}
    recordings = {(subject, row['session']): row for subject in gate.SOURCE
                  for row in ledger['subjects'][subject]['recordings'] if row['session'] in sessions}
    arrays = {}
    for role, rows in roles.items():
        path, offsets = loader.build_compact(role, rows, recordings, archived, directory, normalizer)
        arrays[role] = (np.load(path, mmap_mode='r', allow_pickle=False), offsets)

    class Rows:
        def __init__(self, folder, indices=None):
            role = {'train': 'training', 'validation': 'selection'}[Path(folder).name]
            meta = roles[role]
            self.signals, self.offsets = arrays[role]
            self.ada = labels[role]
            self.indices = np.arange(len(meta)) if indices is None else np.asarray(indices)
            self.sentences = [meta[i]['text'] for i in self.indices]
            self.groups = [meta[i]['group'] for i in self.indices]
            self.subjects = [meta[i]['subject'] for i in self.indices]
            self.durations = [(self.offsets[i + 1] - self.offsets[i]) / 250 for i in self.indices]

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, index):
            i = int(self.indices[index])
            a, b = self.offsets[i:i + 2]
            crop = np.zeros((269, 2500), dtype=np.float32)
            crop[:, :b - a] = self.signals[a:b].T
            return torch.from_numpy(crop), torch.from_numpy(self.ada[i].copy()), index, int(b - a)

    return Rows, roles


def train(previous):
    import numpy as np
    import torch
    from brainncm.checkpoint_metadata_20261128 import read_metadata
    from brainncm.deterministic_execution_20261210 import configure
    from brainncm.equal12_resident_execution_20261129 import ResidentObjects, enough_time
    from brainncm.equal12_validation_objective_20261125 import calculate
    from brainncm.content_words_relational_v2 import content_tokens
    from brainncm.principled_runtime import telemetry_row as legacy
    from brainncm.qwen8b_11k_metrics_20261130 import CONTROLS, telemetry_row as telemetry
    from brainncm.t5_scaling_runtime_20261207 import compile_function, composed_function
    from train_principled import maps_for

    r = checked()
    proof_receipt()
    assert 'L40S' in torch.cuda.get_device_name()
    configure()
    torch.set_num_threads(4)
    if previous:
        resume, _ = read_metadata(DEST / 'resume.pt')
        assert (resume['state']['update'], resume['manifest_sha256']) == (previous, r['manifest_sha256'])
    else:
        assert not DEST.exists()
    scratch_root = Path(os.environ.get('SLURM_TMPDIR') or tempfile.gettempdir()).resolve()
    assert scratch_root.stat().st_dev != ROOT.stat().st_dev
    assert shutil.disk_usage(scratch_root).free >= 9 * 2**30
    job = os.environ['SLURM_JOB_ID']
    m = read(MAN)
    for parent in m['parents'].values():
        assert sha(parent['path']) == parent['sha256']
    with tempfile.TemporaryDirectory(dir=scratch_root, prefix='armeni-ncm-source003-') as work:
        asset = Path(work)
        Rows, roles = source_data(asset)
        assert (len(roles['training']), len(roles['selection'])) == (TRAIN, DEV)
        assert all(row['channel_names'] == m['channel_names'] for rows in roles.values() for row in rows)
        train_rows = Rows(asset / 'train')
        val_rows = Rows(asset / 'validation')
        assert gate.HELD not in {*train_rows.subjects, *val_rows.subjects}
        np.save(asset / 'train_indices.npy', np.arange(TRAIN))
        np.save(asset / 'capacity32_indices.npy', np.linspace(0, TRAIN - 1, 32, dtype=int))
        tokens = [content_tokens(text) for text in train_rows.sentences]
        counts = Counter(word for row in tokens for word in row)
        docs = Counter(word for row in tokens for word in set(row))
        write_new(asset / 'vocabulary.json', {'words': sorted(word for word, count in docs.items() if count >= 2)})
        budget = max(1, int(np.median([len(row) for row in tokens])))
        write_new(asset / 'frequency_prior.json', {'text': ' '.join(word for word, _ in counts.most_common(budget))})
        controls = asset / 'controls.json'
        write_new(controls, maps_for(val_rows))
        m.update(data_root=str(asset), validation_controls_path=str(controls))
        n, family = gate.runtime(m, None, None, None, None)
        assert m['family'] == family
        objects = ResidentObjects(Rows, n['Models'])
        legacy_full = composed_function(legacy, [('278', str(DEV))], 'armeni-loso-source-legacy')
        telem = compile_function(inspect.getsource(telemetry).replace('278', str(DEV)),
                                 {**telemetry.__globals__, 'legacy_telemetry': legacy_full}, 'armeni-loso-source-telem')
        base_score = n['score_outputs']

        def score(*args):
            result = base_score(*args)
            for panel in (result, *result['per_group'].values()):
                f1 = panel['strict_f1']
                strongest = max(CONTROLS, key=f1.__getitem__)
                panel.update(worst_control=strongest, worst_control_f1=f1[strongest],
                             margin=f1['matched'] - f1[strongest])
            return result

        def verify(path):
            assert Path(path).resolve() == MAN
            return m

        def atomic(record, path):
            if shutil.disk_usage(ROOT).free < required_space():
                raise ValueError('Armeni atomic checkpoint storage floor reached')
            from brainncm.checkpoint_io import atomic_checkpoint
            return atomic_checkpoint(record, path)

        n.update(Rows=objects.rows, Models=objects.model, verify=verify, score_outputs=score,
                 atomic_checkpoint=atomic,
                 telemetry_row=lambda *args: {k.replace(str(DEV), '_armeni'): v for k, v in telem(*args).items()},
                 calculate_dev_objective=composed_function(calculate, [('278', str(DEV))], 'armeni-loso-source-objective'))
        source = gate.source_for(proof=False)
        detail = run(['scontrol', '-M', 'htc', 'show', 'job', job, '-o'])
        stamp = next(token.split('=', 1)[1] for token in detail.split() if token.startswith('EndTime='))
        end_time = dt.datetime.fromisoformat(stamp).replace(tzinfo=dt.timezone.utc).timestamp()
        if end_time - time.time() < 90 * 60:
            raise ValueError('Allocation is too short after source preparation')
        all_ends = [0, *ENDS]
        for end in all_ends[all_ends.index(previous) + 1:]:
            sys.argv = [__file__, '--manifest', str(MAN), '--end-update', str(end)]
            ns = dict(n)
            exec(compile(source, '<armeni-loso-source-training>', 'exec'), ns)
            ns['main']()
            del ns
            gc.collect()
            result = read(DEST / ('result.json' if end == END else f'SEGMENT_{end:06d}.json'))
            assert result['update'] == end and result['manifest_sha256'] == r['manifest_sha256']
            save(OUT / f'allocation_{job}.json', {'update': end, 'utc': now()})
            if end == END:
                break
            nxt = all_ends[all_ends.index(end) + 1]
            duration = result['runtime_seconds'] * (nxt - end) / result['updates_this_allocation']
            if shutil.disk_usage(ROOT).free < required_space() or not enough_time(end_time - time.time(), duration):
                break


def required_space():
    from run_t5_ar_scaling66_20261216 import obligations
    # At most four epoch snapshots per 2,500-update segment, plus the
    # atomic full optimizer-state write and active AR writer overhead.
    return FLOOR + obligations() + 6 * 2**30


def tick(r, state):
    from brainncm.slurm_inventory_20261201 import gpu_inventory
    if deadline(r) <= time.time():
        state['status'] = 'STOPPED_REGISTRATION_WINDOW'
        return
    proof_receipt()
    jid = state['gpu']
    if jid:
        acct = account(jid)
        if acct[0] not in TERMINAL:
            return
        if acct != ('COMPLETED', '0:0'):
            raise ValueError(f'Own full GPU worker {jid} reached {acct}')
        last = read(OUT / f'allocation_{jid}.json')['update']
        assert last > state['update'] and last in ENDS
        state.update(gpu=None, update=last)
    if state['update'] == END:
        final = read(DEST / 'result.json')
        assert final['status'] == 'COMPLETED_FIXED40'
        paths = [DEST / f'validation_armeni_native_epoch_{epoch:03d}.json' for epoch in range(1, EPOCHS + 1)]
        ranked = []
        for epoch, path in enumerate(paths, 1):
            panel = read(path)
            assert panel['rows'] == DEV and panel['epoch'] == epoch
            ranked.append((panel['margin'], -epoch, path))
        margin, negative_epoch, path = max(ranked)
        write_new(OUT / 'frozen_source_selection.json', {'epoch': -negative_epoch, 'margin': margin,
                   'source_panel_sha256': sha(path), 'held_opened': False, 'manifest_sha256': sha(MAN)})
        state['status'] = 'COMPLETED_FIXED40'
        return
    state['status'] = 'WAITING_STORAGE'
    if shutil.disk_usage(ROOT).free < required_space():
        return
    state['status'] = 'WAITING_GPU_SLOT'
    if len(gpu_inventory(ROOT, runner=run)) >= 4:
        return
    assert len(state['jobs']) < 20
    cmd = ['sbatch', '-M', 'htc', '--hold', '--parsable', '--partition=short',
           f'--job-name={NAME}', '--gres=gpu:l40s:1', '--cpus-per-task=4', '--mem=64G',
           '--constraint=gpu_sku:L40S&os:redhat9&os_version:9.4&os_flavour:AlmaLinux',
           '--time=12:00:00', '--time-min=04:00:00', str(BATCH), 'train', str(state['update'])]
    job = int(run(cmd).split(';')[0])
    state.update(gpu=job, status='HELD_VERIFICATION')
    state['jobs'].append(job)
    save(STATE, state)
    detail = run(['scontrol', '-M', 'htc', 'show', 'job', str(job), '-o'])
    fields = dict(part.split('=', 1) for part in detail.split() if '=' in part)
    expected = {'JobName': NAME, 'Reason': 'JobHeldUser', 'QOS': 'standard', 'NumCPUs': '4',
                'TresPerNode': 'gpu:l40s:1', 'MinMemoryNode': '64G', 'WorkDir': str(ROOT), 'Requeue': '0'}
    assert all(fields.get(k) == v for k, v in expected.items())
    assert len(gpu_inventory(ROOT, runner=run)) <= 4
    run(['scontrol', '-M', 'htc', 'release', str(job)])
    state['status'] = 'SUBMITTED_TRAIN'


def deadline(r):
    return dt.datetime.fromisoformat(r['expires_utc']).timestamp()


def watch():
    r = checked()
    with LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = read(STATE)
        if state['status'].startswith(('COMPLETED', 'STOPPED')):
            return
        job = int(os.environ['SLURM_JOB_ID'])
        assert state['controllers'][-1] == job and len(state['controllers']) < 480
        submit_cpu(state, job)
    until = time.monotonic() + 25 * 60
    while time.monotonic() < until:
        with LOCK.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = read(STATE)
            try:
                tick(r, state)
            except Exception as exc:
                state.update(status='STOPPED_EXECUTION_FAILURE', error=str(exc))
                raise
            finally:
                state['utc'] = now()
                save(STATE, state)
            if state['status'].startswith(('COMPLETED', 'STOPPED')):
                return
        time.sleep(60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['arm', 'watch', 'train'])
    parser.add_argument('previous', type=int, nargs='?')
    args = parser.parse_args()
    if args.action == 'train':
        train(args.previous)
    else:
        globals()[args.action]()
