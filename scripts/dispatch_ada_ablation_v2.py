#!/usr/bin/env python3
"""Extend the immutable no-ADA dispatcher with a separately registered arm.

Retain the four-total/one-ablation-GPU limit and exact old/new stage transitions.
The only changes are the additional registration, a trainer path for that arm,
and CPU callbacks into this version. No registered scientific source is edited.
"""
import hashlib
import inspect
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import dispatch_no_ada as original

CONTRASTIVE = ROOT / 'campaign-status/contrastive_only_20261111'


def verify_extra():
    reg = original.read(CONTRASTIVE / 'model_registration.json')
    protocol_path = ROOT / 'experiment-manifests/contrastive_only_execution_v1.json'
    if original.sha(protocol_path) != reg['execution_protocol_sha256']:
        raise ValueError('Additional execution protocol changed')
    protocol = original.read(protocol_path)
    for rel, expected in protocol['sources'].items():
        if original.sha(ROOT / rel) != expected:
            raise ValueError('Additional source drift: ' + rel)
    for eid, expected in reg['manifest_sha256'].items():
        if original.sha(ROOT / f'experiment-manifests/{eid}.json') != expected:
            raise ValueError('Additional stage drift: ' + eid)
    if not (CONTRASTIVE / 'routing_adoption.json').exists():
        raise ValueError('Second routing adoption not registered')
    return reg


def read(path):
    value = original.read(path)
    if Path(path) == original.OUT / 'model_registration.json':
        extra = original.read(CONTRASTIVE / 'model_registration.json')
        value['arms'] = {**value['arms'], **extra['arms']}
        value['manifest_sha256'] = {**value['manifest_sha256'], **extra['manifest_sha256']}
    return value


def callback(job):
    cmd = ['sbatch', '--clusters=htc', '--hold', '--parsable',
           f'--dependency=afterany:{job}', '--job-name=NAD_dispatch_v2',
           'submit-jobs/ada_ablation_dispatch_v2.sbatch']
    cid = int(original.run(cmd).split(';')[0])
    original.run(['scontrol', '--clusters=htc', 'release', str(cid)])
    return cid


def transformed_dispatch():
    source = inspect.getsource(original.main)
    before = "'submit-jobs/no_ada_model.sbatch' if no_ada else 'submit-jobs/principled_model.sbatch'"
    after = "'submit-jobs/contrastive_only_model.sbatch' if m['family']=='NAD_CONTRASTIVE' else 'submit-jobs/no_ada_model.sbatch' if no_ada else 'submit-jobs/principled_model.sbatch'"
    if source.count(before) != 1:
        raise ValueError('Frozen dispatcher trainer site changed')
    return source.replace(before, after)


def main():
    verify_extra()
    namespace = dict(vars(original))
    namespace.update(read=read, callback=callback)
    exec(compile(transformed_dispatch(), __file__, 'exec'), namespace)
    namespace['main']()
    # The old report correctly covers the three original no-ADA arms only.
    import select_contrastive_epochs
    select_contrastive_epochs.main()


if __name__ == '__main__':
    main()
