"""Recover only the stopped 66k autoregressive proof and segmented admissions."""
import fcntl
import inspect
import os
from pathlib import Path
import shutil
import sys
import tempfile

import run_t5_ar_scaling66_20261216 as original
from brainncm.balanced16_40_training_source_20261203 import replace_once

RECOVERY = original.OUT / 'resume_proof_recovery_9691445'
RECEIPT = RECOVERY / 'registration.json'
BATCH = original.ROOT / 'submit-jobs/recover_t5_ar_scaling66_20261216.sbatch'
FAILED = 9691445


def proof_source():
    source = inspect.getsource(original.proof)
    source = replace_once(source, "'segment_ends': [2, 4]", "'segment_ends': ends")
    source = replace_once(source, "dir=OUT, prefix='technical-training32-'",
                          "dir=proof_scratch(), prefix='technical-training32-'")
    return source


def proof_scratch():
    path = Path(os.environ.get('SLURM_TMPDIR') or tempfile.gettempdir())
    if shutil.disk_usage(path).free < original.PROOF_BYTES:
        raise ValueError('Insufficient node-local space for two isolated proof trajectories')
    return path


def admission_space(proof_only, previous):
    if proof_only:
        reserve = original.PROOF_BYTES
    else:
        proof = original.read(original.PROOF)
        boundaries = [0, *original.ENDS]
        following = boundaries[boundaries.index(previous) + 1]
        checkpoints = following // original.EPOCH_UPDATES - previous // original.EPOCH_UPDATES
        resume_slots = 1 if (original.DEST / 'resume.pt').exists() else 2
        reserve = (checkpoints * proof['model_snapshot_bytes']
                   + resume_slots * proof['resume_bytes'] + 512 * 2**20)
    return shutil.disk_usage(original.ROOT).free, original.FLOOR + original.obligations() + reserve


def train_source():
    source = inspect.getsource(original.train)
    return replace_once(source, '        next_end = bounds[bounds.index(end) + 1]\n',
                        '        next_end = bounds[bounds.index(end) + 1]\n'
                        '        free, need = admission_space(False, end)\n'
                        '        if free < need:\n'
                        '            break\n')


def tick_source():
    return replace_once(inspect.getsource(original.tick), 'space(proof_only)',
                        "admission_space(proof_only, state['update'])")


def payload():
    r = original.read(original.REG)
    return {
        'parent_registration_sha256': original.sha(original.REG),
        'manifest_sha256': original.sha(original.MAN),
        'production_sha256': r['production_sha256'],
        'proof_scientific_source_sha256': r['proof_source_sha256'],
        'failed_job': FAILED,
        'proof_wrapper_sha256': original.digest(proof_source()),
        'train_wrapper_sha256': original.digest(train_source()),
        'controller_tick_sha256': original.digest(tick_source()),
        'recovery_files': {str(p.relative_to(original.ROOT)): original.sha(p)
                           for p in [Path(__file__).resolve(), BATCH]},
        'storage_policy': 'Check next segment and atomic checkpoints above the shared floor and outstanding obligations. Retain all epoch snapshots.',
        'wandb': r['wandb'],
    }


def install():
    original.BATCH = BATCH
    original.admission_space = admission_space
    original.proof_scratch = proof_scratch
    sources = [proof_source(), train_source(), tick_source()]
    for source in sources:
        exec(compile(source, '<AR66-proof-recovery>', 'exec'), vars(original))


def activate():
    r = original.read(original.REG)
    original.check_source(r)
    binding = payload()
    install()
    with original.LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = original.read(original.STATE)
        assert state['status'] == 'STOPPED_EXECUTION_FAILURE' and state['update'] == 0
        assert state['gpu'] == FAILED and state['jobs'][-1] == {'job_id': FAILED, 'action': 'proof'}
        assert original.account(FAILED) == ('FAILED', '1:0')
        assert all(original.account(jid)[0] in original.TERMINAL for jid in state['controllers'][-2:])
        assert not original.DEST.exists() and not original.PROOF.exists()
        error = (original.ROOT / 'submit-jobs' / f'{original.NAME}-{FAILED}.err').read_text()
        assert 'direct/SEGMENT_000002.json' in error
        assert not any(name == original.NAME for _, name in original.gpu_inventory(original.ROOT, runner=original.run))
        RECOVERY.mkdir(exist_ok=False)
        original.write_new(RECEIPT, binding)
        original.write_new(RECOVERY / 'failed_state.json', state)
        state.update(status='WAITING_PROOF', gpu=None, gpu_accounting=None, utc=original.now())
        state.pop('error', None)
        original.save(original.STATE, state)
        original.submit_controller(state)
    print(state, flush=True)


def worker(action, cursor):
    r = original.read(original.REG)
    if original.deadline(r) <= original.time.time():
        raise ValueError('Registered execution window expired')
    original.check_source(r)
    manifest = original.read(original.MAN)
    free, need = admission_space(action == 'proof', cursor)
    if free < need:
        raise ValueError(f'Storage changed while queued: {free} < {need}')
    data = original.audit_inputs(manifest)
    if action == 'proof':
        original.proof(r, manifest, data)
    else:
        original.train(r, manifest, cursor)


if __name__ == '__main__':
    action = sys.argv[1]
    if action == 'check':
        for source in [proof_source(), train_source(), tick_source()]:
            compile(source, '<AR66-proof-recovery>', 'exec')
            print(original.digest(source))
    elif action == 'activate':
        activate()
    else:
        if original.read(RECEIPT) != payload():
            raise ValueError('Recovery binding changed')
        install()
        if action == 'watch':
            original.watch()
        elif action in ('proof', 'train'):
            worker(action, int(sys.argv[2]))
        else:
            raise ValueError('Unregistered action')
