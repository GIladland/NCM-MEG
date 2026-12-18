"""Additive schema-view recovery and ADA_QWEN-first execution of existing arms.

Original scientific manifests, source bytes, proof, calibration and all numeric
gates remain unchanged. Only a validator's copied metadata list is reordered.
The separate registered execution ordering changes which READY arm is submitted
first; it does not change ARMS, experiment IDs or scientific stage ordering.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import fcntl
import hashlib
import inspect
import json
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
OUT = ROOT / 'campaign-status/dual_semantic36_schema_priority_20261203'
PARENT = ROOT / 'campaign-status/dual_semantic36_20261203'
CPU_BATCH = 'submit-jobs/dual_semantic36_schema_priority_20261203_cpu.sbatch'
GPU_BATCH = 'submit-jobs/dual_semantic36_schema_priority_20261203_gpu.sbatch'
PRIORITY = ('ada_qwen', 'ada_ada')
IDS = tuple('NCM-' + str(number) for number in range(484, 492))
BLOCK_REASON = "ValueError('NCM-484: incomplete raw/weighted components')"
STATUS = 'REGISTERED_SCHEMA_VIEW_AND_QWEN_FIRST_EXECUTION'
FILES = ('scripts/dual_semantic36_schema_priority_20261203.py',
         'scripts/run_dual_semantic36_schema_priority_20261203.py',
         'brainncm/dual_semantic36_schema_view_20261203.py', CPU_BATCH, GPU_BATCH,
         'tests/test_dual_semantic36_schema_view_20261203.py',
         'tests/test_dual_semantic36_schema_priority_20261203.py',
         'tests/test_dual_semantic36_schema_worker_20261203.py')
ROUTE_BEFORE = "            for arm in ARMS:\n                lane = s['arms'][arm]"
ROUTE_AFTER = "            for arm in EXECUTION_PRIORITY:\n                lane = s['arms'][arm]"


def campaign_module():
    import dual_semantic36_campaign_20261203
    return dual_semantic36_campaign_20261203


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_new(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def priority_source(source):
    if source.count(ROUTE_BEFORE) != 1:
        raise ValueError('Original READY-arm submission loop is absent or ambiguous')
    changed = source.replace(ROUTE_BEFORE, ROUTE_AFTER)
    if changed.replace(ROUTE_AFTER, ROUTE_BEFORE) != source:
        raise ValueError('Priority changed more than one execution submission loop')
    compile(changed, '<registered-dual-semantic36-qwen-first-route>', 'exec')
    return changed


def verify_manifest_identity(manifest):
    eid = manifest.get('experiment_id')
    if eid not in IDS:
        raise ValueError('Schema view is limited to the eight registered semantic36 stages')
    spec = read(PARENT / 'scientific_registration.json')
    path = ROOT / 'experiment-manifests' / (eid + '.json')
    if (set(spec['manifests']) != set(IDS) or sha(path) != spec['manifests'][eid]
            or canonical(manifest) != canonical(read(path))
            or eid not in spec['arms'].get(manifest.get('dual_semantic_arm'), [])):
        raise ValueError('Foreign, changed or mutated scientific manifest')
    return True


def validator_boundary(manifest, root=None):
    from brainncm.dual_semantic36_schema_view_20261203 import validate_manifest_view
    return validate_manifest_view(manifest, root, identity_check=verify_manifest_identity)


def audit_stage(manifest, campaign=None):
    """Run every old stage guard with only its final schema-validator view bound."""
    campaign = campaign or campaign_module()
    before = canonical(manifest)
    namespace = dict(campaign.verify_stage.__globals__)
    namespace['validate_future_manifest'] = validator_boundary
    function = types.FunctionType(campaign.verify_stage.__code__, namespace,
                                  'verify_original_stage_with_schema_view',
                                  campaign.verify_stage.__defaults__, campaign.verify_stage.__closure__)
    function(manifest)
    if canonical(manifest) != before:
        raise ValueError('Schema validation mutated scientific manifest/objective data')
    return True


def require_known_block(state):
    if (state.get('status') != 'BLOCKED' or state.get('reason') != BLOCK_REASON
            or any(item.get('kind') == 'train' for item in state.get('jobs', []))
            or set(state.get('arms', {})) != set(PRIORITY)):
        raise ValueError('Only the identified prelaunch schema declaration block can be adopted')
    for arm, eid in [('ada_ada', 'NCM-484'), ('ada_qwen', 'NCM-488')]:
        lane = state['arms'][arm]
        if lane != {'status': 'READY', 'next_request': {'arm': arm, 'experiment_id': eid, 'end': 2, 'attempt': 1}}:
            raise ValueError('Original fresh scientific requests changed')


def old_controllers_terminal(campaign, state):
    statuses = {}
    for job in state['watch_jobs']:
        status = campaign.account(job)
        if status[0] not in campaign.TERMINAL:
            raise ValueError('An original semantic36 CPU controller remains active')
        statuses[str(job)] = list(status)
    active = campaign.gpu_inventory(ROOT, runner=campaign.run)
    if any(name.startswith('PNT_dual_semantic36_') for _job, name in active):
        raise ValueError('An original semantic36 GPU request remains active')
    return statuses


def verify_execution():
    registration = read(OUT / 'execution_registration.json')
    if (registration.get('status') != STATUS or registration.get('priority') != list(PRIORITY)
            or registration.get('original_ARMS') != ['ada_ada', 'ada_qwen']
            or registration.get('scientific_manifests_modified') is not False
            or registration.get('scientific_math_or_gates_modified') is not False):
        raise ValueError('Invalid schema-view/priority execution registration')
    if datetime.datetime.now(datetime.timezone.utc) >= datetime.datetime.fromisoformat(registration['expires_utc']):
        raise ValueError('Original bounded execution expiry reached')
    for relative, digest in registration['sources'].items():
        if sha(ROOT / relative) != digest:
            raise ValueError('Execution adapter source drift: ' + relative)
    for path, digest in registration['original_files'].items():
        if sha(path) != digest:
            raise ValueError('Original immutable scientific input drift: ' + path)
    return registration


def guard_submissions(campaign):
    """Recheck new sources at each real admission, including resident watchers."""
    original_submit, original_watch_submit = campaign.submit, campaign.submit_watch
    def checked_submit(*args, **kwargs):
        verify_execution()
        return original_submit(*args, **kwargs)
    def checked_watch_submit(*args, **kwargs):
        verify_execution()
        return original_watch_submit(*args, **kwargs)
    campaign.submit, campaign.submit_watch = checked_submit, checked_watch_submit


def install(campaign=None):
    """Bind controller and worker globals; never edit a registered source file."""
    registration = verify_execution()
    campaign = campaign or campaign_module()
    digest = sha(OUT / 'execution_registration.json')
    previous = getattr(campaign, '_schema_priority_execution_sha256', None)
    if previous is not None:
        if previous != digest:
            raise ValueError('Conflicting process-local execution adapter')
        return campaign
    if campaign.ARMS != ('ada_ada', 'ada_qwen'):
        raise ValueError('Original arm identities/order changed')
    source = inspect.getsource(campaign.route)
    changed = priority_source(source)
    if (hashlib.sha256(source.encode()).hexdigest() != registration['original_route_sha256']
            or hashlib.sha256(changed.encode()).hexdigest() != registration['priority_route_sha256']):
        raise ValueError('Original or registered priority route source drift')
    def installed_validator(manifest, root=None):
        verify_execution()
        return validator_boundary(manifest, root)
    campaign.validate_future_manifest = installed_validator
    campaign.CPU_BATCH, campaign.GPU_BATCH = CPU_BATCH, GPU_BATCH
    guard_submissions(campaign)
    namespace = dict(vars(campaign))
    namespace['EXECUTION_PRIORITY'] = PRIORITY
    exec(compile(changed, '<registered-dual-semantic36-qwen-first-route>', 'exec'), namespace)
    campaign.route = namespace['route']
    campaign._schema_priority_execution_sha256 = digest
    return campaign


def register():
    from brainncm.dual_semantic36_schema_view_20261203 import canonical_validation_view
    from brainncm.loss_dynamics_v2 import validate_future_manifest
    campaign = campaign_module()
    registration = campaign.verify_registration(check_targets=True)
    proof = campaign.verify_proof(registration)
    spec = read(PARENT / 'scientific_registration.json')
    state = read(PARENT / 'state.json')
    require_known_block(state)
    callbacks = old_controllers_terminal(campaign, state)
    if campaign.account(int(proof['job_id'])) != ('COMPLETED', '0:0') or set(spec['manifests']) != set(IDS):
        raise ValueError('Complete original strict proof and eight stages required')
    observed = {}
    for eid in IDS:
        path = ROOT / 'experiment-manifests' / (eid + '.json')
        manifest = read(path)
        verify_manifest_identity(manifest)
        artifact = Path(manifest['artifact_root'])
        if artifact.exists() and any(artifact.iterdir()):
            raise ValueError('Unknown scientific-stage artifacts block prelaunch adoption: ' + eid)
        before = canonical(manifest)
        try:
            validate_future_manifest(manifest, ROOT)
        except ValueError as error:
            if str(error) != eid + ': incomplete raw/weighted components':
                raise
        else:
            raise ValueError('The registered declaration-order defect was not reproduced')
        view = canonical_validation_view(manifest)
        audit_stage(manifest, campaign)
        if canonical(manifest) != before:
            raise ValueError('Read-only audit changed a manifest')
        observed[eid] = {'manifest_sha256': sha(path), 'phase': manifest['phase'],
                         'arm': manifest['dual_semantic_arm'],
                         'serialized_weight_key_order': list(manifest['loss_telemetry']['component_weights']),
                         'original_raw_component_list': manifest['loss_telemetry']['raw_and_weighted_components'],
                         'validator_view_component_list': view['loss_telemetry']['raw_and_weighted_components'],
                         'weights': manifest['loss_telemetry']['component_weights'],
                         'all_original_stage_guards_passed': True, 'original_manifest_unchanged': True}
    for eid in ['NCM-484', 'NCM-488']:
        campaign.provenance_verify(ROOT / 'experiment-manifests' / (eid + '.json'))
    source = inspect.getsource(campaign.route)
    immutable = [PARENT / name for name in ['registration.json', 'proof.json', 'calibration.json', 'scientific_registration.json']]
    immutable += [ROOT / 'experiment-manifests' / (eid + '.json') for eid in IDS]
    value = {'status': STATUS, 'utc': campaign.now(),
             'authorization': '2026-12-03 user explicitly requests ADA+QWEN next; registered execution-only metadata repair and queue priority, retaining matched ADA+ADA.',
             'diagnosis': 'Sorted JSON dictionary keys changed component_weights iteration order; all five named raw/weighted components and unchanged finite calibrated coefficients are present.',
             'sources': {name: sha(ROOT / name) for name in FILES},
             'original_files': {str(path): sha(path) for path in immutable},
             'manifest_audits': observed, 'known_block_reason': BLOCK_REASON,
             'original_ARMS': list(campaign.ARMS), 'priority': list(PRIORITY),
             'original_route_sha256': hashlib.sha256(source.encode()).hexdigest(),
             'priority_route_sha256': hashlib.sha256(priority_source(source).encode()).hexdigest(),
             'old_controller_accounting': callbacks, 'proof_job_id': int(proof['job_id']),
             'scientific_manifests_modified': False, 'scientific_math_or_gates_modified': False,
             'calibration_recomputed': False, 'optimizer_updates_at_registration': 0,
             'development_or_protected_opened': False, 'expires_utc': registration['expires_utc'],
             'hard_project_GPU_cap_including_pending_held': 4,
             'execution_resources': {'CPU_watch': {'CPUs': 1, 'GiB': 12, 'hours': 1},
                                     'GPU_worker': {'GPUs': 1, 'CPUs': 4, 'GiB': 48,
                                                    'wallclock': 'Original smoke45minutes/capacity-and-full8hours unchanged'},
                                     'QoS': 'standard'},
             'original_full_epochs': 40, 'original_full_updates': 55480}
    with campaign.LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if canonical(read(PARENT / 'state.json')) != canonical(state):
            raise ValueError('Original stopped ledger changed during preparation')
        OUT.mkdir(exist_ok=False)
        write_new(OUT / 'before.json', state)
        write_new(OUT / 'execution_registration.json', value)
    print(json.dumps({'status': STATUS, 'execution_sha256': sha(OUT / 'execution_registration.json')}), flush=True)


def activate():
    registration = verify_execution()
    campaign = install()
    for eid in IDS:
        audit_stage(read(ROOT / 'experiment-manifests' / (eid + '.json')), campaign)
    with campaign.LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = read(PARENT / 'state.json')
        require_known_block(state)
        callbacks = old_controllers_terminal(campaign, state)
        digest = sha(OUT / 'execution_registration.json')
        updated = copy.deepcopy(state)
        updated['events'].append({'utc': campaign.now(), 'event': 'REGISTERED_COMPONENT_ORDER_VIEW_AND_QWEN_FIRST',
                                  'prior_status': state['status'], 'prior_reason': state['reason'],
                                  'execution_extension_sha256': digest, 'priority': list(PRIORITY)})
        updated['status'] = 'READY_AFTER_SCHEMA_ORDER_VIEW_REPAIR'
        updated.pop('reason', None)
        job = __import__('os').environ.get('SLURM_JOB_ID')
        if job and int(job) not in updated['watch_jobs']:
            if len(updated['watch_jobs']) >= campaign.read(PARENT / 'registration.json')['max_watch_allocations']:
                raise ValueError('Original bounded CPU watch budget exhausted')
            updated['watch_jobs'].append(int(job))
        write_new(OUT / 'activation_intent.json', {'utc': campaign.now(), 'before_sha256': sha(PARENT / 'state.json'),
                  'execution_sha256': digest, 'after_state': updated, 'old_controller_accounting': callbacks})
        campaign.save(PARENT / 'state.json', updated)
        write_new(OUT / 'activation.json', {'status': 'ADOPTED_SCHEMA_VIEW_AND_QWEN_FIRST',
                  'execution_sha256': digest, 'state_sha256': sha(PARENT / 'state.json'),
                  'next_priority_request': updated['arms']['ada_qwen']['next_request'],
                  'matched_control_request_preserved': updated['arms']['ada_ada']['next_request'],
                  'existing_jobs_cancelled': 0, 'scientific_optimizer_updates': 0})


def watch():
    if not (OUT / 'activation.json').exists():
        activate()
    install().watch()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['register', 'activate', 'watch', 'route', 'verify'])
    action = parser.parse_args().action
    if action == 'route':
        install().route()
    elif action == 'verify':
        verify_execution()
    else:
        {'register': register, 'activate': activate, 'watch': watch}[action]()
