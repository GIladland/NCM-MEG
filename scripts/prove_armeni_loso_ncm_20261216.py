"""Source-only actual NCM training/reload proof for Armeni fold 001+002 -> 003."""
import datetime as dt
import fcntl
import gc
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import types

ROOT = Path(__file__).resolve().parents[1]
IB2T = ROOT.parent / 'IB2T'
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'vendor/ncm'),
                str(IB2T / 'src'), str(IB2T / 'scripts')]

from brainncm.balanced16_40_training_source_20261203 import replace_once
from register_code_corruption import read, sha, write_new

OUT = ROOT / 'campaign-status/armeni_loso_ncm_proof_20261216'
PILOT = ROOT / 'campaign-status/armeni_ncm_deterministic_20261210/pilot_manifest.json'
SOURCE = ('001', '002')
HELD = '003'
FOLD_SHA = 'e3797284ad5aedf89642606c57c9054f9e0937a0466befde2c167371366c419f'
NORM_SHA = '6c711e499f448d14146dbfd0be2074888c2fd1ad0b40ddc21ec35f1804b70d23'
ADA_SHA = 'a1456000f03ec58d0b30e6379608b5259e76513d337f2dde9fa77257977a02c9'
BATCH = ROOT / 'submit-jobs/armeni_loso_ncm_proof_20261216.sbatch'
NAME = 'PNT_armeni_loso_ncm_proof'


def bindings():
    paths = [Path(__file__).resolve(), BATCH, PILOT, IB2T / 'src/ib2t/armeni_loso.py',
             IB2T / 'src/ib2t/ncm_frontend.py', IB2T / 'scripts/audit_armeni_loso_source_panel_20261213.py',
             IB2T / 'scripts/prepare_armeni_loso_source_cache_20261213_v3.py']
    return {str(path): sha(path) for path in paths}


def submit():
    import shutil
    from brainncm.slurm_inventory_20261201 import gpu_inventory
    from load_ahead_queue_20261130 import run
    from run_t5_ar_scaling66_20261216 import FLOOR, obligations, PROOF_BYTES
    for proof in (False, True):
        source_for(proof=proof)
    with (ROOT / 'campaign-status/no_ada_20261111/dispatcher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert not OUT.exists()
        assert len(gpu_inventory(ROOT, runner=run)) < 4
        # Proof weights and source windows are written to node scratch. Protect
        # the active AR segment and existing shared-filesystem reservations.
        assert shutil.disk_usage(ROOT).free >= FLOOR + obligations() + PROOF_BYTES
        binding = bindings()
        job = int(run(['sbatch', '-M', 'htc', '--hold', '--parsable', str(BATCH)]).split(';')[0])
        OUT.mkdir()
        write_new(OUT / 'admission.json', {'job_id': job, 'files': binding, 'recipe': 'NCM native 12ADA+12temporal',
                                          'source_subjects': SOURCE, 'held_subject': HELD})
        detail = run(['scontrol', '-M', 'htc', 'show', 'job', str(job), '-o'])
        fields = dict(part.split('=', 1) for part in detail.split() if '=' in part)
        expected = {'JobName': NAME, 'JobState': 'PENDING', 'Reason': 'JobHeldUser',
                    'WorkDir': str(ROOT), 'QOS': 'standard', 'NumCPUs': '4',
                    'TresPerNode': 'gpu:l40s:1', 'MinMemoryNode': '48G', 'Requeue': '0'}
        assert all(fields.get(key) == value for key, value in expected.items())
        assert len(gpu_inventory(ROOT, runner=run)) <= 4
        run(['scontrol', '-M', 'htc', 'release', str(job)])
    print(job, flush=True)


def source_for(*, proof):
    from armeni_ncm_pilot_20261210 import source_for as native_source
    source = native_source(technical=proof)
    source = replace_once(source, 'models.predict(signals,lengths).cpu()',
                          'models.predict(signals,lengths,[data.subjects[i] for i in _ix.tolist()]).cpu()')
    source = replace_once(source, 'models.predict(signals[start:stop],lengths[start:stop])',
                          'models.predict(signals[start:stop],lengths[start:stop],'
                          '[train.subjects[i] for i in positions[start:stop].tolist()])')
    if proof:
        source = replace_once(source, '    import wandb',
                              '    wandb=types.SimpleNamespace(init=lambda **kwargs:NullRun())')
    compile(source, '<armeni-loso-ncm>', 'exec')
    return source


def load_proof_rows():
    import numpy as np
    import torch
    import audit_armeni_loso_source_panel_20261213 as audit
    from prepare_armeni_loso_source_cache_20261213_v3 import labels_for

    folds = audit.read(audit.FOLDS, FOLD_SHA)
    fold, = [entry for entry in folds['folds'] if entry['held_subject'] == HELD]
    ledger = audit.read(audit.LEDGER, folds['row_ledger_sha256'])
    normalizer = audit.read(audit.MOMENTS / 'held_003_normalizer.json', NORM_SHA)
    assert tuple(fold['training_subjects']) == tuple(normalizer['source_subjects']) == SOURCE
    assert normalizer['fitting_role'] == 'training'
    assert set(normalizer['fitting_groups']) == {f'sub-{subject}/ses-{session}'
                                                for subject in SOURCE for session in fold['training_sessions']}
    rows, signals, lengths = [], [], []
    allowed = set(fold['training_row_uids'])
    for subject in SOURCE:
        entry = ledger['subjects'][subject]
        session_rows = [row for row in entry['training'] if row['session'] == '001']
        recording, = [record for record in entry['recordings'] if record['session'] == '001']
        assert all(r['subject'] == subject and r['row_uid'] in allowed for r in session_rows)
        rng = torch.Generator().manual_seed(84)
        picks = sorted(torch.randperm(len(session_rows), generator=rng)[:16].tolist())
        proof_rows = [session_rows[i] for i in picks]
        crops = audit.source_panel(subject, recording, session_rows,
                                   torch.Generator().manual_seed(84), normalizer)
        assert len(crops) == len(proof_rows)
        for (window, length), row in zip(crops, proof_rows):
            assert window.shape == (269, 2500) and length == row['end_sample'] - row['start_sample']
            signals.append(window)
            lengths.append(length)
        rows.extend(proof_rows)
    ada_audit = audit.read(ROOT / 'campaign-status/armeni_loso_cached_labels_20261211/audit.json', ADA_SHA)
    assert ada_audit['folds_sha256'] == FOLD_SHA
    labels = labels_for({'training': rows}, ROOT / 'artifacts/armeni_ncm_crop_20261210/sub-001',
                        ada_audit)['training']
    return rows, np.stack(signals), labels, lengths


def runtime(manifest, data_rows, signals, labels, lengths):
    import inspect
    import numpy as np
    import torch
    from armeni_ncm_pilot_20261210 import FAMILY, RECIPE
    from brainncm.armeni_equal12_runtime_20261204 import Models as NativeNCM
    from brainncm.equal12_validation_objective_20261125 import calculate
    from brainncm.principled_runtime import tensor_hash, telemetry_row as legacy
    from brainncm.qwen8b_11k_metrics_20261130 import telemetry_row as telemetry
    from brainncm.resume_loader_rng_20261210 import loader_factory
    from brainncm.t5_scaling_runtime_20261207 import compile_function, composed_function
    from ib2t.armeni_loso import ArmeniFoldEncoder
    from proof_ada8_t5seq12_temp16_20261205 import NullRun
    from varsity_worker_20261205 import namespace

    class FoldNCM(NativeNCM):
        def __init__(self, family, seed, root, vocabulary, device):
            super().__init__(family, seed, root, vocabulary, device, native_channels=269,
                             channel_names=manifest['channel_names'])
            self.encoder = ArmeniFoldEncoder(SOURCE, HELD, seed).to(device)
            self.initial_encoder_sha256 = tensor_hash(self.encoder)
            self.groups['conformer'] = list(self.encoder.parameters())
            self.modules = [self.encoder, self.bridge, self.decoder]

        def predict(self, signals, lengths, subjects):
            role = 'training' if self.encoder.training else 'selection'
            return self.encoder(signals.to(self.device), lengths, subjects, role=role).float()

    class Rows:
        def __init__(self, folder, indices=None):
            if Path(folder).name not in ('train', 'validation'):
                raise ValueError('Foreign proof input role')
            self.indices = np.arange(32) if indices is None else np.asarray(indices)
            self.sentences = [data_rows[i]['text'] for i in self.indices]
            self.groups = [data_rows[i]['group'] for i in self.indices]
            self.subjects = [data_rows[i]['subject'] for i in self.indices]
            self.durations = [lengths[i] / 250 for i in self.indices]
            self.ada = labels

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, index):
            i = int(self.indices[index])
            return torch.from_numpy(signals[i].copy()), torch.from_numpy(labels[i].copy()), index, lengths[i]

    n = namespace(RECIPE)
    legacy32 = composed_function(legacy, [('278', '32')], 'armeni-loso-proof-legacy')
    telem = compile_function(inspect.getsource(telemetry).replace('278', '32'),
                             {**telemetry.__globals__, 'legacy_telemetry': legacy32}, 'armeni-loso-proof-telemetry')
    n.update(Models=FoldNCM, Rows=Rows, types=types, NullRun=NullRun,
             DataLoader=loader_factory(n['DataLoader'], False),
             prepare_training=lambda *args: None,
             telemetry_row=telem,
             calculate_dev_objective=composed_function(calculate, [('278', '32')], 'armeni-loso-proof-objective'))
    return n, FAMILY


def adapter_gate(checkpoint):
    import torch
    from torch import nn
    from ib2t.armeni_loso import SourceSubjectLayers

    keys = [key for key in checkpoint['models']['encoder'] if key.endswith('subject_layer.weights')]
    key, = keys
    matrix = checkpoint['models']['encoder'][key]
    assert matrix.shape[0] == 2 and not torch.equal(matrix[0], matrix[1])
    native = nn.Module()
    native.weights = nn.Parameter(matrix.clone())
    route = SourceSubjectLayers(native)
    x = torch.ones((1, matrix.shape[1], 3))
    held = torch.tensor([2], dtype=torch.long)
    try:
        route(x, held)
    except ValueError:
        pass
    else:
        raise ValueError('Held participant was accepted by the training route')
    route.eval()
    actual = route(x, held)
    expected = torch.einsum('bct,bcd->bdt', x, matrix.mean(dim=0, keepdim=True))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def main():
    import numpy as np
    import torch
    from brainncm.deterministic_execution_20261210 import configure
    from scaling_armeni_gpu_20261210 import equal
    from train_principled import maps_for

    assert os.environ.get('SLURM_JOB_ID') and 'L40S' in torch.cuda.get_device_name()
    admission = read(OUT / 'admission.json')
    assert int(os.environ['SLURM_JOB_ID']) == admission['job_id'] and admission['files'] == bindings()
    configure()
    torch.set_num_threads(4)
    # Both restored Sherlock runs completed before Armeni execution was requested.
    for identity, terminal in [('NCM-538', 278760), ('NCM-539', 334240)]:
        result = read(ROOT / 'artifacts' / identity / 'result.json')
        assert (result['status'], result['update']) == ('COMPLETED_FIXED40', terminal)
    pilot = read(PILOT)
    for item in pilot['parents'].values():
        assert sha(Path(item['path'])) == item['sha256']
    rows, signals, labels, lengths = load_proof_rows()
    channel_names = rows[0]['channel_names']
    assert all(row['channel_names'] == channel_names for row in rows) and len(channel_names) == 269
    n, family = runtime({'channel_names': channel_names}, rows, signals, labels, lengths)
    source = source_for(proof=True)
    out = OUT / os.environ['SLURM_JOB_ID']
    out.mkdir(parents=True, exist_ok=False)
    write_new(out / 'registration.json', {
        'held': HELD, 'source_subjects': SOURCE, 'training_fixture_rows': 32,
        'fold_sha256': FOLD_SHA, 'normalizer_sha256': NORM_SHA, 'ada_audit_sha256': ADA_SHA,
        'source_sha256': hashlib.sha256(source.encode()).hexdigest(),
        'production_sha256': hashlib.sha256(source_for(proof=False).encode()).hexdigest(),
        'runner_sha256': sha(Path(__file__)), 'pilot_sha256': sha(PILOT)})
    with tempfile.TemporaryDirectory(prefix='armeni-ncm-fold003-') as work:
        scratch = Path(work)
        asset = scratch / 'data'
        asset.mkdir()
        np.save(asset / 'train_indices.npy', np.arange(32))
        np.save(asset / 'capacity32_indices.npy', np.arange(32))
        from collections import Counter
        from brainncm.content_words_relational_v2 import content_tokens
        tokens = Counter(w for row in rows for w in content_tokens(row['text']))
        write_new(asset / 'vocabulary.json', {'words': sorted(tokens)})
        write_new(asset / 'frequency_prior.json', {'text': ' '.join(w for w, _ in tokens.most_common(3))})
        control = asset / 'controls.json'
        write_new(control, maps_for(n['Rows'](asset / 'train')))
        binding_path = scratch / 'manifest.json'
        write_new(binding_path, {'parent_sha256': sha(PILOT), 'fold': FOLD_SHA, 'held': HELD,
                                 'registration_sha256': sha(out / 'registration.json')})
        payloads = []
        for tag, ends in [('direct', [4]), ('reload', [2, 4])]:
            dest = scratch / tag
            fixture = {**pilot, 'family': family, 'experiment_id': 'ARMENI-LOSO-003-TECHNICAL32',
                       'phase': 'technical_training32', 'artifact_root': str(dest),
                       'data_root': str(asset), 'validation_controls_path': str(control),
                       'updates': 4, 'segment_ends': ends, 'validation_rows': 32}
            for end in ends:
                sys.argv = [__file__, '--manifest', str(binding_path), '--end-update', str(end)]
                run = {**n, 'verify': lambda path: fixture}
                exec(compile(source, '<actual-armeni-loso-training32>', 'exec'), run)
                run['main']()
                del run
                gc.collect()
                torch.cuda.empty_cache()
            checkpoint = torch.load(dest / 'resume.pt', map_location='cpu', weights_only=False)
            assert checkpoint['state']['update'] == checkpoint['scheduler']['last_epoch'] == 4
            assert all(checkpoint['state']['grad_seen'].values())
            adapter_gate(checkpoint)
            panel = read(dest / 'validation_armeni_native_epoch_001.json')
            assert panel['rows'] == 32 and len(panel['outputs']) == 7
            payloads.append((checkpoint, panel['outputs']))
        assert equal(payloads[0][0], payloads[1][0]) and payloads[0][1] == payloads[1][1]
    write_new(out / 'proof.json', {
        'status': 'PASSED_NCM_ARMENI_LOSO_003_SOURCE_ONLY_GPU_PROOF',
        'job_id': os.environ['SLURM_JOB_ID'], 'utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'independent_trajectories': [[4], [2, 4]], 'exact_optimizer_scheduler_RNG_and_generations': True,
        'held_route_arithmetic_mean_verified': True, 'held_route_rejected_in_training': True,
        'held_signal_or_labels_opened': False, 'session010_opened': False, 'proof_weights_promoted': False})


if __name__ == '__main__':
    if sys.argv[1:] == ['--check']:
        for proof in (False, True):
            print(hashlib.sha256(source_for(proof=proof).encode()).hexdigest())
    elif sys.argv[1:] == ['--submit']:
        submit()
    else:
        main()
