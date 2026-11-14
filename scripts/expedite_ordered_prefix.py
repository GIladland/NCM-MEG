#!/usr/bin/env python3
"""User-authorized resource-only handoffs; preserve all scientific contracts."""
import datetime
import json
from pathlib import Path
import re
import shutil
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from submit_joint_lexical import run, live, save
from validate_clean_direct import sha
from validate_ordered_prefix import audit, registration, OUT as STUDY
from start_ncm204_early_transition import graph
OUT = STUDY / 'expedite_20261108'
TARGETS = [9291403, 9291429, 9297547, 9297549]


def dependency_without_status(value):
    return '' if value == '(null)' else re.sub(r'\([^)]*\)', '', value)


def add_after(value, job):
    value = dependency_without_status(value)
    return (value + ',' if value else '') + 'afterany:' + str(job)


def pending(state):
    return state['JobState'] == 'PENDING' and state['RunTime'] == '00:00:00'


def main():
    if str(ROOT) != '/data/engs-pnpl/glandau/BrainNCM':
        raise ValueError('ARC only')
    if (OUT / 'registration.json').exists() or (OUT / 'execution.json').exists():
        raise FileExistsError('Inspect prior amendment; never replay mutations blindly')
    registration()
    proofs = {eid: audit(ROOT / f'experiment-manifests/{eid}.json', pending=False)
              for eid in ['NCM-231', 'NCM-235', 'NCM-239']}
    free = shutil.disk_usage(ROOT / 'artifacts').free
    if free < 10 * 1024**3:
        raise ValueError('Insufficient headroom for three capacity resumes plus concurrent atomic writes')
    before_states = {j: live(j) for j in TARGETS}
    if not all(pending(s) for s in before_states.values()):
        raise ValueError('A proposed handoff has started; preserve active writer and replan')
    expected = {9291403: 'NCM196_clean_25000_retry', 9291429: 'NCM200_clean_25000_primary',
                9297547: 'NCM235_ordered_5000_a1', 9297549: 'NCM239_ordered_5000_a1'}
    for job, name in expected.items():
        state = before_states[job]
        if state['JobName'] != name or state['QOS'] != 'standard' or 'gres/gpu=1' not in state['TRES']:
            raise ValueError('Unexpected job identity/resources')
    segment = json.loads((ROOT / 'artifacts/NCM-196/SEGMENT_025000.json').read_text())
    if (segment['status'] != 'SEGMENT_COMPLETE' or segment['updates_completed'] != 25000
            or segment['manifest_sha256'] != sha(ROOT / 'experiment-manifests/NCM-196.json')):
        raise ValueError('NCM196 handoff requires its completed25k segment')
    if dependency_without_status(before_states[9291403]['Dependency']):
        raise ValueError('NCM196 retry has an unexpected outstanding dependency')
    if dependency_without_status(before_states[9291429]['Dependency']) != 'afterany:9291428':
        raise ValueError('NCM200 segment predecessor changed')
    if dependency_without_status(before_states[9297547]['Dependency']) != 'afterany:9297546':
        raise ValueError('Temporal arm original resource edge changed')
    if dependency_without_status(before_states[9297549]['Dependency']) != 'afterany:9297548':
        raise ValueError('Wide arm original resource edge changed')
    baseline_states = {j: live(j) for j in [9297545, 9297546, 9297548, 9297550, 9291428]}
    if any(not pending(s) for s in baseline_states.values()):
        raise ValueError('A preserved pending stage advanced; inspect first')
    changes = {9291403: 'afterany:9297548',
               9291429: add_after(before_states[9291429]['Dependency'], 9297550),
               9297547: '0', 9297549: 'afterany:9291428'}
    manifest_paths = [ROOT / f'experiment-manifests/NCM-{n}.json' for n in [192, 196, 200, 231, 235, 239]]
    reg = {'registered_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'authorization': 'User2026-11-08: name206/205e43/192e23 varsity and expedite the new ideas.',
        'scope': 'Existing pending resource dependencies only; zero new allocations or scientific changes.',
        'source_sha256': sha(Path(__file__)), 'study_registration_sha256': sha(STUDY / 'registration.json'),
        'varsity_sha256': sha(ROOT / 'experiment-manifests/varsity_development_benchmarks_v1.json'),
        'manifest_sha256': {str(p.relative_to(ROOT)): sha(p) for p in manifest_paths},
        'lineage_audits': proofs, 'storage_free_bytes': free,
        'resource_plan': 'Ordered768 takes the completed19625k lane before its pending retry/continuation. Ordered3072 takes200 lane after20k primary/retry and before25k continuation. Pooled768 stays after227/228 repair. Coarse capacity215 stays running.',
        'changes': {str(j): {'before': s['Dependency'], 'after': changes[j]} for j, s in before_states.items()},
        'scientific_gate_waivers': 0, 'budgets_changed': False, 'active_writers_changed': False,
        'larger_gates_submitted': False, 'max_campaign_gpus': 4, 'qos': 'standard', 'final_test_opened': False}
    save(OUT / 'registration.json', reg)
    receipt = {'registration_sha256': sha(OUT / 'registration.json'), 'before_states': before_states,
        'preserved_states_before': baseline_states, 'held': [], 'rewired': [], 'released': False,
        'scientific_contracts_unchanged': True, 'final_test_opened': False}
    path = OUT / 'execution.json'
    def persist():
        save(path, receipt)
    persist()
    try:
        # Hold only zero-runtime jobs. The196/200 successors are held first so
        # their existing serial resource lanes cannot advance during the edit.
        for job in TARGETS:
            if not pending(live(job)):
                raise ValueError('Handoff advanced before hold')
            run(['scontrol', '--clusters=htc', 'hold', str(job)])
            receipt['held'].append(job); persist()
            if not pending(live(job)):
                raise ValueError('Handoff started while holding')
        receipt['graph_before'] = graph(); persist()
        if receipt['graph_before']['maximum_gpu_antichain'] > 4:
            raise ValueError('Existing global GPU limit exceeded')
        for job in TARGETS:
            if not pending(live(job)):
                raise ValueError('Only unstarted jobs can be changed')
            run(['scontrol', '--clusters=htc', 'update', f'JobId={job}', 'Dependency=' + changes[job]])
            receipt['rewired'].append(job); persist()
        for relative, digest in reg['manifest_sha256'].items():
            if sha(ROOT / relative) != digest:
                raise ValueError('Scientific manifest drift')
        registration()
        receipt['graph_after'] = graph(); persist()
        if receipt['graph_after']['maximum_gpu_antichain'] > 4:
            raise ValueError('Proposed resource graph exceeds four GPUs')
        receipt['after_states'] = {j: live(j) for j in TARGETS}
        receipt['rollback_required'] = False; persist()
        for job in TARGETS:
            run(['scontrol', '--clusters=htc', 'release', str(job)])
            receipt['held'].remove(job); persist()
        receipt['released'] = True
        receipt['completed_at_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        persist()
        print(json.dumps({'status': 'EXPEDITED', 'ordered768_job': 9297547,
            'ordered3072_job': 9297549, 'pooled768_job': 9297545,
            'maximum_gpu_antichain': receipt['graph_after']['maximum_gpu_antichain'],
            'new_allocations': 0, 'scientific_changes': 0}))
    except Exception as exc:
        receipt['error'] = repr(exc); persist()
        # Before release, restore the recorded original graph on any failure.
        if 'rollback_required' not in receipt:
            for job in reversed(receipt['rewired']):
                old = dependency_without_status(before_states[job]['Dependency']) or '0'
                run(['scontrol', '--clusters=htc', 'update', f'JobId={job}', 'Dependency=' + old])
            receipt['rolled_back'] = True; persist()
            for job in list(receipt['held']):
                run(['scontrol', '--clusters=htc', 'release', str(job)])
                receipt['held'].remove(job); persist()
        raise


if __name__ == '__main__':
    main()
