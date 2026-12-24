"""Bind the established NCM LOSO worker to the source 002+003, held 001 fold."""
import inspect
import math
import os
from pathlib import Path
import sys

import prepare_armeni_loso_held001_20261221 as inputs
import prove_armeni_loso_ncm_20261216 as proof
import train_armeni_loso_first_fold_20261216 as full
from brainncm.balanced16_40_training_source_20261203 import replace_once
from brainncm.checkpoint_metadata_20261128 import read_metadata
from register_code_corruption import read, sha

ROOT = proof.ROOT
STATUS = ROOT / 'campaign-status'
PROOF_DIR = STATUS / 'armeni_loso_held001_proof_20261221'
TRAIN_DIR = STATUS / 'armeni_loso_held001_training_20261221'
PROOF_BATCH = ROOT / 'submit-jobs/armeni_loso_held001_proof_20261221.sbatch'
TRAIN_BATCH = ROOT / 'submit-jobs/armeni_loso_held001_train_20261221.sbatch'
EVAL_DIR = STATUS / 'armeni_loso_held001_evaluation_20261221'
DEST = ROOT / 'artifacts/armeni-loso-ncm-held001-s84'
HISTORY = DEST / 'retired_epoch_weights'
POLICY = 'Retain the source-selected best checkpoint and latest epoch plus the complete optimizer resume and all epoch panels.'
HELD_PROOF = 'PASSED_NCM_ARMENI_LOSO_001_SOURCE_ONLY_GPU_PROOF'


def rebind(module, name, *edits):
    source = inspect.getsource(getattr(module, name))
    for before, after in edits:
        source = replace_once(source, before, after)
    exec(compile(source, f'<Armeni held001 {name}>', 'exec'), vars(module))


def preflight_job():
    receipt = read(inputs.OUT / 'submission.json')
    assert receipt['held_subject'] == inputs.HELD and tuple(receipt['source_subjects']) == inputs.SOURCES
    assert receipt['stage'] == 'CPU_SOURCE_ONLY_PREFLIGHT'
    return receipt['job_id']


def verify_preflight():
    job = preflight_job()
    assert full.account(job) == ('COMPLETED', '0:0')
    log = ROOT / 'submit-jobs' / f'PNT_Armeni_held001_source_preflight-{job}.out'
    import json
    summary = json.loads(log.read_text().splitlines()[-1])
    assert summary['status'] == 'PASSED_ARMENI_LOSO_FULL_SOURCE_LOADER_SCRATCH'
    assert summary['fold_sha256'] == inputs.FOLD_SHA and summary['normalizer_sha256'] == inputs.NORMALIZER_SHA
    assert not summary['held_signals_opened'] and not summary['session010_opened']
    assert summary['persistent_signal_bytes_written'] == 0
    assert {k: v['rows'] for k, v in summary['roles'].items()} == {'training': 5700, 'selection': 558}


def panel_for(epoch):
    path = DEST / f'validation_armeni_native_epoch_{epoch:03d}.json'
    panel = read(path)
    assert (panel['epoch'], panel['update'], panel['manifest_sha256'], panel['rows']) == (
        epoch, epoch * full.STEPS, sha(full.MAN), full.DEV)
    assert math.isfinite(panel['margin'])
    return path, panel


def snapshot_identity(path, epoch, panel):
    side = path.with_suffix('.identity.json')
    info = read(side)
    assert (info['epoch'], info['update'], info['manifest_sha256'], info['model_state_sha256']) == (
        epoch, epoch * full.STEPS, panel['manifest_sha256'], panel['model_state_sha256'])
    assert info['checkpoint'] == str(path)
    return side, info


def read_history(path):
    if path.is_file():
        assert not path.is_symlink()
        return read_metadata(path)
    assert path.parent == DEST and path.name.startswith('model_epoch_') and path.suffix == '.pt'
    assert not path.is_symlink()
    epoch = int(path.stem.rsplit('_', 1)[1])
    panel_path, panel = panel_for(epoch)
    side, info = snapshot_identity(path, epoch, panel)
    retirement = read(HISTORY / f'epoch_{epoch:03d}.json')
    assert retirement['panel_sha256'] == sha(panel_path)
    assert retirement['identity_sha256'] == sha(side)
    assert retirement['checkpoint_sha256'] == info['checkpoint_sha256']
    assert retirement['manifest_sha256'] == panel['manifest_sha256']
    return info, None


def retain_source_selection(update):
    latest = update // full.STEPS
    panels = {epoch: panel_for(epoch) for epoch in range(1, latest + 1)}
    best = max(panels, key=lambda epoch: (panels[epoch][1]['margin'], -epoch))
    protected = {best, latest}
    for epoch in protected:
        path = DEST / f'model_epoch_{epoch:03d}.pt'
        record, _ = read_metadata(path)
        _, identity = snapshot_identity(path, epoch, panels[epoch][1])
        assert record['model_state_sha256'] == identity['model_state_sha256']
        assert path.stat().st_size == identity['bytes'] and not path.is_symlink()
    HISTORY.mkdir(exist_ok=True)
    for epoch, (panel_path, panel) in panels.items():
        if epoch in protected:
            continue
        path = DEST / f'model_epoch_{epoch:03d}.pt'
        if not path.exists():
            read_history(path)
            continue
        side, info = snapshot_identity(path, epoch, panel)
        record, inode = read_metadata(path)
        stat = path.lstat()
        assert not path.is_symlink() and stat.st_nlink == 1 and stat.st_uid == os.getuid()
        assert (stat.st_ino, stat.st_size, record['model_state_sha256']) == (
            inode, info['bytes'], info['model_state_sha256'])
        receipt = {'manifest_sha256': panel['manifest_sha256'], 'panel_sha256': sha(panel_path),
                   'identity_sha256': sha(side), 'checkpoint_sha256': info['checkpoint_sha256']}
        marker = HISTORY / f'epoch_{epoch:03d}.json'
        if marker.exists():
            assert read(marker) == receipt
        else:
            full.save(marker, receipt)
        assert path.lstat() == stat
        path.unlink()
    full.save(HISTORY / 'retained.json', {'best_source_epoch': best, 'latest_epoch': latest,
                                        'committed_update': update})


def bind_loader():
    import prepare_armeni_loso_source_cache_20261213_v3 as loader

    loader.SOURCE, loader.HELD, loader.NORMALIZER_SHA = inputs.SOURCES, inputs.HELD, inputs.NORMALIZER_SHA
    rebind(loader, 'indexed_rows', ('5702)', '5700)'), ('946)', '558)'))


def bind():
    proof.SOURCE, proof.HELD, proof.NORM_SHA = inputs.SOURCES, inputs.HELD, inputs.NORMALIZER_SHA
    proof.OUT, proof.BATCH, proof.NAME = PROOF_DIR, PROOF_BATCH, 'PNT_armeni_loso_ncm_proof001'
    proof.PRE_FLIGHT_JOB = preflight_job
    rebind(proof, 'submit', ("'--parsable', str(BATCH)", "'--parsable', '--dependency=afterok:' + PRE_FLIGHT_JOB(), str(BATCH)"),
           ('    from brainncm.slurm_inventory_20261201 import gpu_inventory\n',
            '    gpu_inventory = shared_gpu_inventory\n'))
    rebind(proof, 'load_proof_rows', ('held_003_normalizer.json', 'held_001_normalizer.json'))
    rebind(proof, 'main', ('fold003-', 'fold001-'), ('ARMENI-LOSO-003-TECHNICAL32', 'ARMENI-LOSO-001-TECHNICAL32'),
           ('PASSED_NCM_ARMENI_LOSO_003_SOURCE_ONLY_GPU_PROOF', HELD_PROOF))
    base_source = proof.source_for

    def compact_source(*, proof):
        source = base_source(proof=proof)
        if not proof:
            source = replace_once(source, 'read_checkpoint_metadata(path)[0]', 'read_held001_history(path)[0]')
        compile(source, '<held001 bound NCM source>', 'exec')
        return source

    proof.source_for = compact_source
    full.OUT, full.BATCH, full.PROOF_DIR, full.DEST = TRAIN_DIR, TRAIN_BATCH, PROOF_DIR, DEST
    full.REG, full.STATE, full.MAN = (TRAIN_DIR / f'{key}.json' for key in ('registration', 'state', 'manifest'))
    full.TRAIN, full.DEV, full.NAME = 5700, 558, 'PNT_armeni_loso_ncm_001'
    assert (full.TRAIN + 7) // 8 == full.STEPS
    full.read_held001_history = read_history
    full.retain_source_selection = retain_source_selection
    full.retention_policy = POLICY
    rebind(full, 'proof_receipt', ('PASSED_NCM_ARMENI_LOSO_003_SOURCE_ONLY_GPU_PROOF', HELD_PROOF))
    rebind(full, 'arm',
           ('ARMENI-LOSO-HELD003-NCM-S84', 'ARMENI-LOSO-HELD001-NCM-S84'),
           ('armeni-loso-held003-ada12-temp12-s84', 'armeni-loso-held001-ada12-temp12-s84'),
           ('source 001+002 | held 003', 'source 002+003 | held 001'),
           ("segment_ends=ENDS, seed=84, phase='full')",
            "segment_ends=ENDS, seed=84, phase='full', checkpoint_storage_policy=retention_policy)"))
    rebind(full, 'source_data', ('held_003_normalizer.json', 'held_001_normalizer.json'))
    rebind(full, 'train',
           ('armeni-ncm-source003-', 'armeni-ncm-source001-'),
           ('        source = gate.source_for(proof=False)',
            "        n['read_held001_history'] = read_held001_history\n        source = gate.source_for(proof=False)"),
           ("            save(OUT / f'allocation_{job}.json', {'update': end, 'utc': now()})",
            "            retain_source_selection(end)\n            save(OUT / f'allocation_{job}.json', {'update': end, 'utc': now()})"))

    from resume_armeni_loso_held002_20261221 import shared_gpu_inventory
    full.shared_gpu_inventory = shared_gpu_inventory
    proof.shared_gpu_inventory = shared_gpu_inventory
    rebind(full, 'tick', ('    from brainncm.slurm_inventory_20261201 import gpu_inventory\n',
                          '    gpu_inventory = shared_gpu_inventory\n'))

    base_proof, base_full = proof.bindings, full.files

    def extra_sources():
        paths = (Path(__file__).resolve(), Path(inputs.__file__).resolve(),
                 ROOT.parent / 'IB2T/scripts/prepare_armeni_loso_source_cache_20261213_v3.py',
                 ROOT / 'scripts/evaluate_armeni_loso_paired_20261216.py',
                 ROOT / 'scripts/resume_armeni_loso_held002_20261221.py',
                 inputs.OUT / 'submission.json', PROOF_BATCH, TRAIN_BATCH)
        return {str(path): sha(path) for path in paths}

    proof.bindings = lambda: {**base_proof(), **extra_sources()}
    full.files = lambda: {**base_full(), **extra_sources()}


def submit_evaluation():
    import fcntl
    from register_code_corruption import write_new

    with full.LOCK.open('r+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if read(full.STATE)['status'] != 'COMPLETED_FIXED40' or EVAL_DIR.exists():
            return
        selection = read(TRAIN_DIR / 'frozen_source_selection.json')
        assert selection['held_opened'] is False
        EVAL_DIR.mkdir(mode=0o700)
        write_new(EVAL_DIR / 'registration.json', {'files': full.files(), 'train': list(inputs.SOURCES),
                  'held': inputs.HELD, 'held_session': '009', 'rows': 312})
        job = int(full.run(['sbatch', '-M', 'htc', '--hold', '--parsable', '--partition=short',
                            '--cpus-per-task=4', '--mem=40G', '--time=08:00:00',
                            '--job-name=PNT_armeni_ncm_held001_eval', str(TRAIN_BATCH), 'eval']).split(';')[0])
        write_new(EVAL_DIR / 'state.json', {'eval_job': job, 'status': 'SUBMITTED_NCM_HELD_EVALUATION'})
        full.run(['scontrol', '-M', 'htc', 'release', str(job)])


def evaluation_functions():
    from types import SimpleNamespace
    import evaluate_armeni_loso_paired_20261216 as shared

    scope = dict(vars(shared), OUT=EVAL_DIR, FOLDS=(TRAIN_DIR,), TRAINING_REG=(TRAIN_DIR,),
                 NAMES=('ncm',), files=full.files, proof=proof, resume=SimpleNamespace(full=full))
    edits = {
        'frozen_cells': [("== ('001', '002')", "== ('002', '003')"), ("== '003'", "== '001'"),
                         ('== 946', '== 558')],
        'predictions': [("== '003'", "== '001'")],
        'evaluate': [
            ('    import train_armeni_loso_t5_ar_20261216 as baseline\n', ''),
            ('    binding = resume.binding\n    original_runtime = binding.proof.runtime\n'
             '    baseline.original_runtime = original_runtime\n    binding.bind()',
             '    original_runtime = proof.runtime'),
            ('binding.proof.FOLD_SHA', 'proof.FOLD_SHA'),
            ("'held_003_normalizer.json', binding.proof.NORM_SHA", "'held_001_normalizer.json', proof.NORM_SHA"),
            ("('001', '002')", "('002', '003')"),
            ("entry['held_subject'] == '003'", "entry['held_subject'] == '001'"),
            ("ledger['subjects']['003']", "ledger['subjects']['001']"),
            ("row['subject'] == '003'", "row['subject'] == '001'"),
            ("{('003', '009'): recording}", "{('001', '009'): recording}"),
            ("].T, '003')", "].T, '001')"),
            ("'subject': '003'", "'subject': '001'"),
            ('len(source) == 5702', 'len(source) == 5700'),
            ('(original_runtime, baseline.t5_runtime)', '(original_runtime,)'),
            ('COMPLETED_ARMENI_HELD003_PAIRED', 'COMPLETED_ARMENI_NCM_HELD001'),
            ('same_rows_and_control_maps', 'fixed_held_rows_and_control_maps'),
        ]
    }
    for name, replacements in edits.items():
        source = inspect.getsource(getattr(shared, name))
        for before, after in replacements:
            source = replace_once(source, before, after)
        exec(compile(source, f'<Armeni held001 {name}>', 'exec'), scope)
    return scope


def main():
    action = sys.argv[1]
    bind()
    if action == 'check':
        for technical in (True, False):
            print(f'Compiled held001 NCM source: technical={technical}, bytes={len(proof.source_for(proof=technical))}')
        evaluation_functions()
    elif action == 'admit':
        verify_preflight()
        if TRAIN_DIR.exists():
            print(read(full.STATE), flush=True)
            return
        if not PROOF_DIR.exists():
            if len(proof.shared_gpu_inventory(ROOT, runner=full.run)) >= 4:
                print('WAITING_GPU_SLOT', flush=True)
                return
            proof.submit()
        if not TRAIN_DIR.exists():
            full.arm()
    elif action == 'proof':
        verify_preflight()
        bind_loader()
        proof.main()
    elif action == 'train':
        bind_loader()
        full.train(int(sys.argv[2]))
    elif action == 'watch':
        full.watch()
        submit_evaluation()
    elif action == 'eval':
        bind_loader()
        evaluation_functions()['evaluate']()
    else:
        raise ValueError(action)


if __name__ == '__main__':
    main()
