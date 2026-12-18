"""Source-only autoregressive T5 comparator for the Armeni held-003 fold."""
import datetime as dt
import fcntl
import hashlib
import inspect
import os
from pathlib import Path
import sys
import textwrap

import recover_armeni_loso_hash_20261216 as binding
from brainncm.balanced16_40_training_source_20261203 import replace_once
from brainncm.t5_equal12_training_source_20261202 import training_main
from monitor_epoch30_code_corruption import TERMINAL, account
from register_code_corruption import read, sha, write_new

ROOT, full, gate = binding.ROOT, binding.full, binding.proof
OUT = ROOT / 'campaign-status/armeni_loso_t5_ar_train003_20261216'
PROOF_OUT = ROOT / 'campaign-status/armeni_loso_t5_ar_proof003_20261216'
PILOT = OUT / 'pilot.json'
BATCH = ROOT / 'submit-jobs/armeni_loso_t5_ar_train_20261216.sbatch'
PROOF_BATCH = ROOT / 'submit-jobs/armeni_loso_t5_ar_proof_20261216.sbatch'
FAMILY = 'T5_EQUAL12_ORDERED_ADA38'
PROOF_STATUS = 'PASSED_T5_AR_ARMENI_LOSO_003_SOURCE_ONLY_GPU_PROOF'


def source_for(*, proof):
    from proof_ada8_t5seq12_temp16_20261205 import technical_source
    source = training_main().replace('COMPLETED_FIXED38', 'COMPLETED_FIXED40')
    source = replace_once(source, 'models.predict(signals,lengths).cpu()',
                          'models.predict(signals,lengths,[data.subjects[i] for i in _ix.tolist()]).cpu()')
    source = replace_once(source, 'models.predict(signals[start:stop],lengths[start:stop])',
                          'models.predict(signals[start:stop],lengths[start:stop],'
                          '[train.subjects[i] for i in positions[start:stop].tolist()])')
    if proof:
        source = technical_source(source)
        source = replace_once(source, '    import wandb',
                              '    wandb=types.SimpleNamespace(init=lambda **kwargs:NullRun())')
    else:
        source = replace_once(source, 'len(val)!=278', "len(val)!=m['validation_rows']")
        source = replace_once(source, "'validation_rows':278 if full else 0",
                              "'validation_rows':m['validation_rows'] if full else 0")
    return source.replace('validation278', 'validation_armeni').replace('loss278', 'loss_armeni')


def t5_runtime(manifest, rows, signals, labels, lengths):
    from brainncm.principled_runtime import tensor_hash
    from brainncm.t5_equal12_runtime_20261202 import Models
    from brainncm.t5_equal12_training_source_20261202 import calculate_dev_objective
    from brainncm.t5_scaling_runtime_20261207 import composed_function
    from ib2t.armeni_loso import ArmeniFoldEncoder

    class FoldT5(Models):
        def __init__(self, family, seed, root, vocabulary, device):
            super().__init__(family, seed, root, vocabulary, device)
            self.encoder = ArmeniFoldEncoder(gate.SOURCE, gate.HELD, seed).to(device)
            self.initial_encoder_sha256 = tensor_hash(self.encoder)
            self.groups['conformer'] = list(self.encoder.parameters())
            self.modules = [self.encoder, self.bridge, self.decoder]

        def predict(self, signals, lengths, subjects):
            role = 'training' if self.encoder.training else 'selection'
            return self.encoder(signals.to(self.device), lengths, subjects, role=role).float()

    namespace, _ = original_runtime(manifest, rows, signals, labels, lengths)
    namespace['Models'] = FoldT5
    namespace['calculate_dev_objective'] = composed_function(
        calculate_dev_objective, [('278', '32')], 'armeni-t5-ar-proof-objective')
    return namespace, FAMILY


def proof_receipt():
    job = read(PROOF_OUT / 'admission.json')['job_id']
    assert account(job) == ('COMPLETED', '0:0')
    folder = PROOF_OUT / str(job)
    receipt = read(folder / 'proof.json')
    registration = read(folder / 'registration.json')
    assert receipt['status'] == PROOF_STATUS and int(receipt['job_id']) == job
    assert not receipt['held_signal_or_labels_opened'] and receipt['exact_optimizer_scheduler_RNG_and_generations']
    assert registration['runner_sha256'] == sha(Path(gate.__file__))
    assert registration['production_sha256'] == hashlib.sha256(source_for(proof=False).encode()).hexdigest()
    assert registration['pilot_sha256'] == sha(PILOT)
    return folder / 'proof.json'


def bind_t5():
    global original_runtime, original_pilot
    binding.bind()
    original_runtime, original_pilot = gate.runtime, gate.PILOT
    gate.OUT, gate.BATCH, gate.PILOT = PROOF_OUT, PROOF_BATCH, PILOT
    gate.NAME = 'PNT_armeni_loso_t5_ar_proof'
    gate.source_for, gate.runtime = source_for, t5_runtime
    submit = textwrap.dedent(inspect.getsource(gate.submit))
    submit = replace_once(submit, 'NCM native 12ADA+12temporal', 'T5 AR native 12ADA+12temporal')
    exec(compile(submit, '<armeni-t5-ar-proof-admission>', 'exec'), vars(gate))
    full.OUT, full.PROOF_DIR, full.BATCH = OUT, PROOF_OUT, BATCH
    full.REG, full.STATE, full.MAN = (OUT / f'{name}.json' for name in ('registration', 'state', 'manifest'))
    full.DEST = ROOT / 'artifacts/armeni-loso-t5-ar-held003-s84'
    full.NAME = 'PNT_armeni_loso_t5_ar_003'
    full.proof_receipt = proof_receipt
    original_bindings, original_files = gate.bindings, full.files

    def extra():
        paths = [Path(__file__).resolve(), PROOF_BATCH, BATCH, PILOT,
                 ROOT / 'brainncm/t5_equal12_runtime_20261202.py',
                 ROOT / 'brainncm/t5_equal12_training_source_20261202.py']
        return {str(path): sha(path) for path in paths}

    gate.bindings = lambda: {**original_bindings(), **extra()}
    full.files = lambda: {**original_files(), **extra()}
    source = textwrap.dedent(inspect.getsource(full.train))
    source = replace_once(source, 'from brainncm.equal12_validation_objective_20261125 import calculate',
                          'from brainncm.t5_equal12_training_source_20261202 import calculate_dev_objective as calculate')
    exec(compile(source, '<armeni-t5-ar-full-worker>', 'exec'), vars(full))


def setup():
    from run_t5_ar_scaling66_20261216 import BASELINE
    for proof in (False, True):
        compile(source_for(proof=proof), '<armeni-t5-ar>', 'exec')
    pilot = read(original_pilot)
    parents = {key: item for key, item in read(BASELINE)['parents'].items()
               if key.startswith('released_t5_')}
    assert parents and all(Path(item['path']).parent == ROOT / 'artifacts/t5-small'
                           and sha(Path(item['path'])) == item['sha256'] for item in parents.values())
    pilot.update(family=FAMILY, parents=parents, conditioning_code_corruption=None)
    pilot['wandb'] = {**pilot['wandb'], 'run_id': 'armeni-loso-held003-t5-ar-ada12-temp12-s84',
                      'run_name': 'Armeni T5 AR | source 001+002 | held 003 | seed84'}
    OUT.mkdir(exist_ok=False)
    write_new(PILOT, pilot)
    with full.LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = {**pilot, 'experiment_id': 'ARMENI-LOSO-HELD003-T5-AR-S84',
                    'artifact_root': str(full.DEST), 'training_rows': full.TRAIN,
                    'validation_rows': full.DEV, 'updates': full.END, 'full_epochs': full.EPOCHS,
                    'segment_ends': full.ENDS, 'seed': 84, 'phase': 'full'}
        write_new(full.MAN, manifest)
        write_new(full.REG, {'files': full.files(), 'manifest_sha256': sha(full.MAN),
                  'source_subjects': gate.SOURCE, 'held_subject': gate.HELD,
                  'source_fold_sha256': gate.FOLD_SHA, 'normalizer_sha256': gate.NORM_SHA,
                  'selection_rule': read(binding.RECOVERY_TRAIN / 'registration.json')['selection_rule'],
                  'expires_utc': (dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=8)).isoformat()})
        state = {'status': 'WAITING_SOURCE_PROOF', 'update': 0, 'gpu': None,
                 'jobs': [], 'controllers': [], 'utc': full.now()}
        full.save(full.STATE, state)
        full.submit_cpu(state)
        print(state, flush=True)


def watch():
    import shutil
    from brainncm.slurm_inventory_20261201 import gpu_inventory
    from run_t5_ar_scaling66_20261216 import FLOOR, obligations, PROOF_BYTES
    original_tick = full.tick

    def tick(registration, state):
        if full.deadline(registration) <= full.time.time():
            state['status'] = 'STOPPED_REGISTRATION_WINDOW'
            return
        if not (PROOF_OUT / 'admission.json').exists():
            state['status'] = 'WAITING_SOURCE_PROOF_GPU'
            # The proof submitter takes the same lock. Defer launch to the
            # controller entry before it starts the locked polling loop.
            return
        job = read(PROOF_OUT / 'admission.json')['job_id']
        result = account(job)
        if result[0] not in TERMINAL:
            return
        if result != ('COMPLETED', '0:0'):
            raise ValueError(f'T5 AR source-only proof failed: {job}, {result}')
        original_tick(registration, state)

    registration = full.checked()
    state = read(full.STATE)
    if (not state['status'].startswith(('STOPPED', 'COMPLETED'))
            and full.deadline(registration) > full.time.time()
            and not (PROOF_OUT / 'admission.json').exists()
            and shutil.disk_usage(ROOT).free >= FLOOR + obligations() + PROOF_BYTES
            and len(gpu_inventory(ROOT, runner=full.run)) < 4):
        try:
            gate.submit()
        except AssertionError:
            if PROOF_OUT.exists():
                raise
    full.tick = tick
    full.watch()


def proof():
    source = textwrap.dedent(inspect.getsource(gate.main))
    source = replace_once(source, 'PASSED_NCM_ARMENI_LOSO_003_SOURCE_ONLY_GPU_PROOF', PROOF_STATUS)
    scope = dict(vars(gate))
    exec(compile(source, '<armeni-t5-ar-source-proof>', 'exec'), scope)
    scope['main']()


if __name__ == '__main__':
    action, *args = sys.argv[1:]
    bind_t5()
    if action == 'setup':
        setup()
    elif action == 'watch':
        watch()
    elif action == 'proof':
        proof()
    elif action == 'train':
        assert os.environ.get('SLURM_JOB_ID')
        full.train(int(args[0]))
    else:
        raise ValueError('Unknown T5 AR action')
