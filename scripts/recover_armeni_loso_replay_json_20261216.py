"""Compare persisted and replayed Armeni panels in their shared JSON representation."""
import fcntl
import inspect
import json
import os
from pathlib import Path
import sys
import textwrap

import resume_armeni_loso_storage_20261216 as prior
from monitor_epoch30_code_corruption import TERMINAL, account
from register_code_corruption import read, sha, write_new

full = prior.full
FAILED = 9697052
BATCH = prior.ROOT / 'submit-jobs/armeni_loso_replay_json_20261216.sbatch'
RECEIPT = prior.OUT / 'json_replay_recovery_9697052.json'


def files():
    return {str(path): sha(path) for path in (Path(__file__).resolve(), BATCH)}


def checked():
    registration = prior.checked()
    receipt = read(RECEIPT)
    assert receipt['files'] == files()
    assert receipt['manifest_sha256'] == registration['manifest_sha256']
    assert receipt['failed_job'] == FAILED and receipt['resume_update'] == prior.RESUME
    return registration


def activation():
    with full.LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = read(full.STATE)
        if RECEIPT.exists():
            checked()
            if state['gpu'] != FAILED:
                print(json.dumps(state), flush=True)
                return
        registration = prior.checked()
        assert full.deadline(registration) > full.time.time()
        assert state['status'] == 'STOPPED_EXECUTION_FAILURE' and state['gpu'] == FAILED
        assert state['update'] == prior.RESUME and state['jobs'][-1] == FAILED
        assert account(FAILED) == ('FAILED', '1:0')
        assert all(account(job)[0] in TERMINAL for job in state['controllers'])
        error = prior.ROOT / 'submit-jobs' / f'{full.NAME}-{FAILED}.err'
        assert 'AssertionError: Epoch 12 failed exact replay:' in error.read_text()
        full.proof_receipt()
        snapshot = prior.validate_initial_resume(registration)
        archived_panel = full.DEST / 'validation_armeni_native_epoch_012.json'
        panel = read(archived_panel)
        assert panel['model_state_sha256'] == snapshot['model_state_sha256']
        assert panel['manifest_sha256'] == snapshot['manifest_sha256'] and panel['rows'] == full.DEV
        example = panel['whole_sentence_concentration']['matched']['raw']['most_repeated']
        assert example and all(isinstance(item, list) and len(item) == 2 for item in example)
        if not RECEIPT.exists():
            write_new(RECEIPT, {'files': files(), 'failed_job': FAILED, 'resume_update': prior.RESUME,
                      'manifest_sha256': registration['manifest_sha256'],
                      'epoch12_panel_sha256': sha(archived_panel),
                      'epoch12_checkpoint_sha256': snapshot['checkpoint_sha256'],
                      'comparison': 'Exact equality after canonical JSON serialization of the replay record'})
        state.update(status='WAITING_STORAGE', gpu=None, utc=full.now())
        state.pop('error', None)
        full.save(full.STATE, state)
        full.submit_cpu(state)
        print(json.dumps(state), flush=True)


def bind():
    prior.bind_recovery()
    full.BATCH = BATCH
    full.checked = checked
    source = textwrap.dedent(inspect.getsource(prior.train))
    before = 'assert read(path) == record,'
    assert source.count(before) == 1
    source = source.replace(before, 'assert read(path) == json.loads(json.dumps(record)),')
    scope = {**vars(prior), 'checked': checked, 'json': json}
    exec(compile(source, '<armeni-canonical-json-replay>', 'exec'), scope)
    return scope['train']


if __name__ == '__main__':
    action, *args = sys.argv[1:]
    train = bind()
    if action == 'activate':
        activation()
    elif action == 'watch':
        full.watch()
    elif action == 'train':
        assert os.environ.get('SLURM_JOB_ID')
        train(int(args[0]))
    else:
        raise ValueError('Unknown action')
