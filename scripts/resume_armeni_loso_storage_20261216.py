"""Resume the original Armeni fold from its verified mid-segment optimizer state."""
import fcntl
import inspect
import os
from pathlib import Path
import shutil
import sys
import textwrap

import recover_armeni_loso_hash_20261216 as binding
from brainncm.checkpoint_metadata_20261128 import read_metadata
from monitor_epoch30_code_corruption import TERMINAL, account
from register_code_corruption import read, sha, write_new

full = binding.full
ROOT = binding.ROOT
OUT = ROOT / 'campaign-status/armeni_loso_storage_resume_20261216'
BATCH = ROOT / 'submit-jobs/armeni_loso_storage_resume_20261216.sbatch'
FAILED, COMMITTED, RESUME = 9695378, 7500, 8500


def recovery_hashes():
    return {str(path): sha(path) for path in (Path(__file__).resolve(), BATCH)}


def original_registration():
    original = full.BATCH
    full.BATCH = binding.TRAIN_BATCH
    try:
        return original_check()
    finally:
        full.BATCH = original


def validate_initial_resume(registration):
    resume_path = full.DEST / 'resume.pt'
    resume, _ = read_metadata(resume_path)
    assert resume['state']['update'] == RESUME
    assert resume['manifest_sha256'] == registration['manifest_sha256']
    ancestor = read(full.DEST / f'SEGMENT_{COMMITTED:06d}.json')
    assert (ancestor['manifest_sha256'], ancestor['update']) == (resume['manifest_sha256'], COMMITTED)
    assert read(binding.RECOVERY_TRAIN / f'allocation_{FAILED}.json')['update'] == COMMITTED
    epoch_path = full.DEST / 'model_epoch_012.pt'
    snapshot = read(epoch_path.with_suffix('.identity.json'))
    assert (snapshot['epoch'], snapshot['update']) == (12, 12 * full.STEPS)
    assert snapshot['manifest_sha256'] == resume['manifest_sha256']
    assert RESUME < snapshot['update'] < full.ENDS[full.ENDS.index(COMMITTED) + 1]
    assert sha(epoch_path) == snapshot['checkpoint_sha256']
    return snapshot


def activation():
    with full.LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        original = read(binding.RECOVERY_TRAIN / 'state.json')
        assert original['status'] == 'STOPPED_EXECUTION_FAILURE' and original['gpu'] == FAILED
        assert account(FAILED) == ('FAILED', '1:0')
        assert all(account(job)[0] in TERMINAL for job in original['controllers'])
        error = ROOT / 'submit-jobs' / f'{full.NAME}-{FAILED}.err'
        assert 'ValueError: Armeni atomic checkpoint storage floor reached' in error.read_text()
        registration = original_registration()
        assert full.deadline(registration) > full.time.time()
        full.proof_receipt()
        snapshot = validate_initial_resume(registration)
        OUT.mkdir(exist_ok=False)
        write_new(OUT / 'activation.json', {
            'files': recovery_hashes(), 'failed_job': FAILED, 'resume_update': RESUME,
            'parent_manifest_sha256': registration['manifest_sha256'], 'epoch12': snapshot,
            'shared_free_bytes': shutil.disk_usage(ROOT).free,
            'required_bytes': full.required_space(),
        })
        state = {'status': 'WAITING_STORAGE', 'update': RESUME, 'gpu': None,
                 'jobs': original['jobs'], 'controllers': [], 'utc': full.now()}
        full.save(full.STATE, state)
        full.submit_cpu(state)
        print(state, flush=True)


def checked():
    registration = original_registration()
    receipt = read(OUT / 'activation.json')
    assert receipt['files'] == recovery_hashes()
    assert registration['manifest_sha256'] == receipt['parent_manifest_sha256']
    assert receipt['resume_update'] == RESUME
    return registration


def bind_recovery():
    global original_check
    binding.bind()
    original_check = full.checked
    full.OUT, full.STATE, full.BATCH, full.checked = OUT, OUT / 'state.json', BATCH, checked
    source = textwrap.dedent(inspect.getsource(full.train))
    before = 'for end in all_ends[all_ends.index(previous) + 1:]:'
    assert source.count(before) == 1
    source = source.replace(before, 'for end in (target for target in ENDS if target > previous):')
    exec(compile(source, '<armeni-storage-resume-worker>', 'exec'), vars(full))


def train(previous):
    if previous == RESUME:
        snapshot = validate_initial_resume(checked())
        original_runtime = full.gate.runtime

        def replay_runtime(*args):
            namespace, family = original_runtime(*args)
            retain = namespace['retain_model_checkpoint']

            def retain_or_verify(record, path):
                if path == full.DEST / 'model_epoch_012.pt':
                    keys = ('epoch', 'update', 'manifest_sha256', 'model_state_sha256')
                    assert all(record[key] == snapshot[key] for key in keys)
                    assert sha(path) == snapshot['checkpoint_sha256']
                    return
                retain(record, path)

            namespace['retain_model_checkpoint'] = retain_or_verify
            save = namespace['save']

            def preserve_replay(path, record):
                if path.parent == full.DEST and path.name in (
                    'loss_epoch_012.json', 'validation_armeni_native_epoch_012.json'
                ):
                    assert read(path) == record, f'Epoch 12 failed exact replay: {path}'
                    return
                return save(path, record)

            namespace['save'] = preserve_replay
            return namespace, family

        full.gate.runtime = replay_runtime
    full.train(previous)


if __name__ == '__main__':
    action, *args = sys.argv[1:]
    bind_recovery()
    if action == 'activate':
        activation()
    elif action == 'watch':
        full.watch()
    elif action == 'train':
        assert os.environ.get('SLURM_JOB_ID')
        train(int(args[0]))
    else:
        raise ValueError('Unknown action')
