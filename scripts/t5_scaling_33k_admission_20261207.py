"""User-authorized early 33k admission; unchanged registered science and 11k GPU.

Replace only own CPU routing callbacks, retaining the original campaign ledger.
33k uses its own exact L40S implementation proof, same frozen common32 semantic
calibration, independent fresh full initialization, and complete own resumes.
"""
import argparse
import fcntl
import os
from pathlib import Path

import t5_scaling_22k_admission_20261207 as previous

native = previous.native

c = native.c
KEY = 'scaling_33276_s84'
OUT = c.OUT / 'early_33k_20261207'
REG = OUT / 'registration.json'
CPU = 'submit-jobs/t5_scaling_33k_watch_20261207.sbatch'
GPU = 'submit-jobs/t5_scaling_33k_gpu_20261207.sbatch'
FILES = ['scripts/t5_scaling_33k_admission_20261207.py', CPU, GPU,
         'tests/test_t5_scaling_33k_admission_20261207.py']


def validate_cell(cell):
    expected = {'key': KEY, 'kind': 'scaling', 'training_rows': 33276,
                'validation_rows': 1027, 'seed': 84, 'host_GiB': 96,
                'updates': 166400, 'experiment_id': 'NCM-529'}
    if any(cell.get(k) != v for k, v in expected.items()):
        raise ValueError('Only the exact registered fresh33k seed84 cell is authorized')


def verify(review=True):
    r = c.read(REG)
    if r['original_registration_sha256'] != c.sha(c.MAN):
        raise ValueError('Original campaign drift')
    if r['original_22k_routing_registration_sha256'] != c.sha(previous.REG):
        raise ValueError('Registered22k routing chain changed')
    previous.verify()
    for name, digest in r['sources'].items():
        if c.sha(c.ROOT / name) != digest:
            raise ValueError('33k routing source drift: ' + name)
    validate_cell(next(x for x in c.read(c.MAN)['cells'] if x['key'] == KEY))
    if review:
        q = c.read(OUT / 'root_review.json')
        if q['registration_sha256'] != c.sha(REG) or q['sources_match'] is not True:
            raise ValueError('33k root review required')


def register():
    OUT.mkdir(exist_ok=True)
    previous.verify()
    cell = next(x for x in c.read(c.MAN)['cells'] if x['key'] == KEY)
    validate_cell(cell)
    c.verify(c.ROOT / cell['manifest'], require_proof=False)
    c.write_new(REG, {
        'utc': c.now(), 'status': 'REGISTERED_USER_AUTHORIZED_EARLY33K',
        'authorization': 'User Dec7 explicitly authorizes33k overnight;11k completed and22k active.',
        'original_registration_sha256': c.sha(c.MAN),
        'original_11k_L40S_registration_sha256': c.sha(native.REG),
        'original_22k_routing_registration_sha256': c.sha(previous.REG),
        'manifest_sha256': cell['manifest_sha256'],
        'sources': {p: c.sha(c.ROOT / p) for p in FILES + ['scripts/t5_scaling_gpu_fallback_20261207.py']},
        'GPU': 'NVIDIA L40S', 'FP32': True, 'TF32': False, 'AMP': False,
        'CPU': 4, 'host_GiB': 96, 'proof_minutes': 60, 'full_allocation_minutes': 240,
        'project_GPU_request_cap': 4, 'larger_33k_authorized': True,
        'extra_concurrent_noise_output_reserve_GiB': 2,
        'scientific_sources_manifests_optimizer_calibration_rule_and_proofs_unchanged': True,
        'no_scientific_retry': True,
    })


def submit(s, cell, action):
    verify()
    validate_cell(cell)
    c.verify(c.ROOT / cell['manifest'], require_proof=action == 'train')
    if len(s['jobs']) >= 128:
        raise ValueError('Original allocation budget exhausted')
    if len(c.gpu_inventory(c.ROOT, runner=c.run)) >= 4:
        return False
    if action == 'train':
        p = c.read(c.OUT / KEY / 'GPU_PROFILE_PROOF.json')
        if (p['status'] != 'PASSED' or p['execution_profile_sha256'] != c.sha(REG)
                or p['proof_sha256'] != c.sha(c.OUT / KEY / 'proof.json')):
            raise ValueError('Own exact33k L40S production proof required')
    spec = s['cells'][KEY]
    minutes = 60 if action == 'proof' else 240
    cmd = ['sbatch', '-M', 'htc', '--hold', '--parsable', '--no-requeue',
           '--job-name=PNT_t5_' + KEY, '--nice=0', '--mem=96G',
           '--time=' + str(minutes),
           '--export=ALL,T5_CELL=' + KEY + ',T5_ACTION=' + action
           + ',VARSITY_END=' + str(spec['end']) + ',T5_EXECUTION_PROFILE_SHA=' + c.sha(REG), GPU]
    job = int(c.run(cmd).split(';')[0])
    entry = {'job_id': job, 'cell': KEY, 'action': action, 'end': spec['end'],
             'processed': False, 'command': cmd, 'execution_profile_sha256': c.sha(REG)}
    s['jobs'].append(entry)
    spec.update(status='SUBMITTED_' + action.upper(), job_id=job)
    c.save(c.STATE, s)
    detail = c.run(['scontrol', '-M', 'htc', 'show', 'job', str(job), '-o'])
    fields = native.fields(detail)
    expected = {'JobState': 'PENDING', 'Reason': 'JobHeldUser', 'QOS': 'standard',
                'NumCPUs': '4', 'MinMemoryNode': '96G', 'WorkDir': str(c.ROOT),
                'Requeue': '0', 'TresPerNode': 'gpu:l40s:1', 'ReqNodeList': '(null)',
                'TimeLimit': '01:00:00' if action == 'proof' else '04:00:00'}
    inventory = c.gpu_inventory(c.ROOT, runner=c.run)
    if any(fields.get(k) != v for k, v in expected.items()) or len(inventory) > 4:
        raise ValueError('Own held33k resources/cap differ; keep job held')
    entry.update(held_detail=detail, admission_inventory=inventory)
    c.save(c.STATE, s)
    c.run(['scontrol', '-M', 'htc', 'release', str(job)])
    return True


def install():
    verify()
    previous.install()
    previous_submit = c.submit_gpu
    c.submit_gpu = lambda s, cell, action: submit(s, cell, action) if cell['key'] == KEY else previous_submit(s, cell, action)
    c.CPU = CPU
    # Keep the newly authorized noise output reserve outside all scaling/full
    # history obligations as well as the original32GiB floor.
    c.FLOOR = max(c.FLOOR, 34 * 2**30)


def activate():
    verify()
    with c.LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        s = c.read(c.STATE)
        if s['cells'][KEY]['status'] != 'USER_REVIEW_DEFERRED':
            raise ValueError('Inspect previous33k admission; never duplicate it')
        if (OUT / 'activation_intent.json').exists() or (c.OUT / KEY).exists():
            raise ValueError('Earlier activation/scientific work exists')
        live = []
        for job in s['watch_jobs']:
            if c.account(job)[0] in c.TERMINAL:
                continue
            f = native.fields(c.run(['scontrol', '-M', 'htc', 'show', 'job', str(job), '-o']))
            if (f.get('WorkDir') != str(c.ROOT) or f.get('JobName') != 'PNT_t5_scale_watch'
                    or f.get('TresPerNode', '(null)') != '(null)'):
                raise ValueError('Foreign CPU callback; stop')
            live.append(job)
        c.write_new(OUT / 'activation_intent.json', {'utc': c.now(), 'state_before': s,
                    'own_CPU_callbacks': live, 'registration_sha256': c.sha(REG)})
        if live:
            c.run(['scancel', '-M', 'htc', *map(str, live)])
        s['cells'][KEY]['status'] = 'WAITING_STORAGE'
        s['status'] = 'ACTIVE'
        s['events'].append({'utc': c.now(), 'event': 'USER_AUTHORIZED_EARLY33K',
                            'registration_sha256': c.sha(REG), 'running_GPU_jobs_unchanged': True})
        c.save(c.STATE, s)
        install()
        controller = c.submit_watch(s)
        c.write_new(OUT / 'activation_receipt.json', {'utc': c.now(), 'CPU_controller': controller,
                    'running_GPU_jobs_modified': False, '33k': 'USER_AUTHORIZED_WAITING_STORAGE_OR_PROOF'})
        print(controller, flush=True)


def worker():
    verify()
    # The reviewed fallback worker already implements exact profile proof,
    # FP32/thread flags, fresh initialization and own-resume profile binding.
    native.KEY = KEY
    native.OUT = OUT
    native.REG = REG
    native.worker()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['register', 'activate', 'watch', 'worker'])
    action = p.parse_args().action
    if action == 'register': register()
    elif action == 'activate': activate()
    elif action == 'worker': worker()
    else:
        install()
        c.watch()
