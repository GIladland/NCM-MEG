"""Recover the exact 66k continuation on the verified H100 PCIe node class."""

import fcntl
import hashlib
import json
from pathlib import Path

import control_final_varsity_66k_late_ramp as base
import archive_66k_late_ramp_epoch_weights_20261222 as archive

PROOF = 9730670
PREVIOUS = 9730722
FAILED = 9732279
UPDATE = 25000
DEFERRED = {'9687951', '9729331'}
FEATURE = 'gpu_sku:H100&cpu_sku:Gold_6342'
MARKER = base.WORK / 'h100_pcie_recovery_9732279.json'


def inventory():
    rows = base.run('squeue', '-M', 'htc', '-A', 'engs-asr,engs-pnpl', '-h', '-o', '%u|%i|%j|%b|%Q')
    return sum(
        user in {'glandau', 'jesu4761'} and 'gpu' in resources
        and name.startswith(('PNT_', 'NAD_', 'final-varsity-', 'brainncm-ib2t-setup'))
        and (job not in DEFERRED or priority != '0')
        for user, job, name, resources, priority in (line.split('|') for line in rows.splitlines())
    )


def submit(action, start=0, device=None):
    if action != 'train' or device != 'NVIDIA H100 PCIe':
        raise ValueError('Expected the registered H100 PCIe training profile')
    batch = base.BATCH
    if archive.PLAN.exists():
        archive.bind_plan()
        if base.read(archive.RECEIPT)['status'] != 'COMPLETED':
            raise ValueError('Checkpoint cleanup must commit before the next writer')
        batch = archive.BATCH
    reply = base.run(
        'sbatch', '-M', 'htc', '--parsable', '-A', base.ACCOUNT,
        '--gres=gpu:h100:1', f'--constraint={FEATURE}', '--time-min=03:00:00',
        str(batch), 'train', '--start', str(start),
    )
    return int(reply.split(';')[0])


def restart(state):
    if state['training_jobs'] != [PREVIOUS, FAILED] or state['status'] != 'FAILED':
        raise ValueError('The exact stopped continuation is required')
    if base.account(FAILED) != ('FAILED', '1:0') or base.account(PREVIOUS) != base.SUCCESS:
        raise ValueError('The earlier workers must be terminal')
    if state['prove_job'] != PROOF or base.account(PROOF) != base.SUCCESS:
        raise ValueError('The H100 PCIe proof must be complete')
    manifest = base.WORK / 'manifest.json'
    identity = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if base.read(base.WORK / 'writer_owner.json') != {'allocation': 'engs-asr', 'run_id': base.RUN_ID}:
        raise ValueError('The established engs-asr writer must remain the sole writer')
    proof = base.read(base.WORK / 'proof_pass.json')
    if (proof['job_id'], proof['gpu'], proof['manifest_sha256'], proof['status']) != (
        str(PROOF), 'NVIDIA H100 PCIe', identity, 'PASSED'
    ):
        raise ValueError('Unexpected training-only proof')
    segment = base.read(base.WORK / 'last_segment.json')
    dest = Path(base.read(manifest)['artifact_root'])
    boundary = base.read(dest / f'SEGMENT_{UPDATE:06d}.json')
    if (segment['job_id'], segment['update'], segment['manifest_sha256'],
        boundary['update'], boundary['manifest_sha256']) != (str(PREVIOUS), UPDATE, identity, UPDATE, identity):
        raise ValueError('The exact committed segment is required')
    if base.read(base.WORK / 'wandb_epoch01.json')['metrics_verified'] != 204:
        raise ValueError('The original W&B writer verification is required')
    failed_log = (base.ROOT / f'logs/final-varsity-66k-cfg-{FAILED}.err').read_text()
    if 'The allocation does not match the GPU model used for the training32 proof' not in failed_log:
        raise ValueError('The previous failure has a different cause')
    if not base.training_gpu_slot(state) or not base.readiness()['ready']:
        state['status'] = 'WAITING_FOR_PCIE_RECOVERY_SLOT'
        return
    resume = dest / 'resume.pt'
    command = (
        'from pathlib import Path; from brainncm.checkpoint_metadata_20261128 import read_metadata; '
        'import sys; p=Path(sys.argv[1]); m,i=read_metadata(p); '
        'assert i==p.stat().st_ino; print(m["state"]["update"],m["manifest_sha256"])'
    )
    import os
    from subprocess import check_output
    env = dict(os.environ, PYTHONNOUSERSITE='1', PYTHONPATH=str(base.RUNTIME))
    observed = check_output([str(base.PYTHON), '-c', command, str(resume)], text=True, env=env, timeout=40).strip()
    if observed != f'{UPDATE} {identity}':
        raise ValueError('Optimizer resume update or lineage differs')
    job = submit('train', UPDATE, proof['gpu'])
    state['training_jobs'].append(job)
    state.update(status='SUBMITTED_TRAIN', resumed_from=UPDATE)
    base.save(state)
    with MARKER.open('x') as stream:
        json.dump({'job': job, 'failed_job': FAILED, 'constraint': FEATURE, 'update': UPDATE,
                   'manifest_sha256': identity, 'previous_job': PREVIOUS}, stream)


def main():
    if base.ACCOUNT != 'engs-asr':
        raise ValueError('Recovery must use the elected allocation')
    base.gpu_count = inventory
    base.submit_gpu = submit
    with (base.WORK / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = base.read(base.WORK / 'state.json')
        if MARKER.exists():
            if base.read(MARKER)['job'] not in state['training_jobs']:
                raise ValueError('Unexpected recovery writer')
            if (archive.PLAN.exists() and
                    (not archive.RECEIPT.exists() or base.read(archive.RECEIPT)['status'] != 'COMPLETED')
                    and base.account(state['training_jobs'][-1]) == base.SUCCESS):
                archive.cleanup(state)
            base.advance(state)
        elif state['status'] == 'WAITING_FOR_PCIE_RECOVERY_SLOT':
            state['status'] = 'FAILED'
            restart(state)
        else:
            restart(state)
        base.save(state)
        print(json.dumps(state, sort_keys=True))


if __name__ == '__main__':
    main()
