"""Copy the completed NCM-539 validation history to the paper ablation workspace."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

from publish_scaling_validation1026_wandb_20261212 import ENTITY, NAMESPACES, PROJECT, equal, scalar, scan, settings

SOURCE = f'{ENTITY}/{PROJECT}/t5-scaling-66842-boilerplate-cleandev1026-s84-v2'
DEST_PROJECT = 'BrainNCM_66k_Ablations'
MIRROR_ID = 'ncm539-66842-s84-full-recipe-reference'
DEST = f'{ENTITY}/{DEST_PROJECT}/{MIRROR_ID}'
OUT = Path(__file__).resolve().parents[1] / 'campaign-status/66k_paper_ablations_20261222/baseline_mirror.json'


def project(api, name):
    from wandb_gql import gql

    query = gql('''
        query CompareProject($entity: String!, $project: String!) {
            project(name: $project, entityName: $entity) { name entityName access }
        }
    ''')
    return api.client.execute(query, {'entity': ENTITY, 'project': name})['project']


def ensure_workspace(api):
    current = project(api, DEST_PROJECT)
    if current is None:
        source = project(api, PROJECT)
        approved = {'private', 'restricted', 'team', 'org', 'organization'}
        source_access = source['access']
        access = source_access if source_access.lower() in approved else 'private'
        reply = api.client.execute(api.CREATE_PROJECT, {
            'name': DEST_PROJECT, 'entityName': ENTITY, 'access': access,
            'description': 'Matched 66k BrainNCM paper ablations and their full-recipe references.',
        })
        if not reply['upsertModel']['inserted']:
            raise ValueError('Project appeared during creation, review its access before logging')
        current = project(api, DEST_PROJECT)
    if (current is None or current['name'] != DEST_PROJECT or current['entityName'] != ENTITY
            or current['access'].lower() not in {'private', 'restricted', 'team', 'org', 'organization'}):
        raise ValueError('Expected a verified team-private destination before writing metrics')
    return current['access']


def history(run, keys):
    values = scan(run, keys=['epoch', 'optimizer_update', *keys])
    rows = {}
    for row in values:
        epoch = row['epoch']
        if (type(epoch) is not int or epoch in rows or epoch not in range(1, 41)
                or row['optimizer_update'] != 8356 * epoch or any(not scalar(row[key]) for key in keys)):
            raise ValueError('Malformed or duplicate canonical epoch telemetry')
        rows[epoch] = {key: row[key] for key in ('epoch', 'optimizer_update', *keys)}
    return rows


def verify_equal(expected, actual):
    return expected.keys() == actual.keys() and all(
        expected[epoch].keys() == actual[epoch].keys()
        and all(equal(value, actual[epoch][key]) for key, value in expected[epoch].items())
        for epoch in expected
    )


def main():
    import wandb

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    job = os.environ['SLURM_JOB_ID']
    os.umask(0o077)
    if OUT.exists():
        raise FileExistsError(OUT)
    api = wandb.Api(timeout=45)
    source = api.run(SOURCE)
    if '/'.join(source.path) != SOURCE or source.state != 'finished':
        raise ValueError('The complete original baseline run is required')
    if any(source.config.get(key) != value for key, value in (
            ('seed', 84), ('training_rows', 66842), ('validation_rows', 1026))):
        raise ValueError('Unexpected original baseline config')
    keys = sorted(key for key in source.summary.keys() if key.startswith(NAMESPACES))
    if len(keys) != 102 or 'validation1026/f1_content' not in keys:
        raise ValueError('The existing canonical and legacy 1026 metric schema changed')
    rows = history(source, keys)
    if set(rows) != set(range(1, 41)):
        raise ValueError('The original run is missing canonical epoch rows')
    print('Read all 40 original epochs and 102 metrics', flush=True)

    if args.verify_only and project(api, DEST_PROJECT) is None:
        raise ValueError('The existing mirror project was not found')
    access = ensure_workspace(api)
    if not args.verify_only:
        if any(run.id == MIRROR_ID for run in api.runs(f'{ENTITY}/{DEST_PROJECT}', filters={'name': MIRROR_ID})):
            raise FileExistsError('Use --verify-only for the existing mirror')
        with tempfile.TemporaryDirectory(prefix='brainncm-paper-ablations-') as directory:
            with wandb.init(entity=ENTITY, project=DEST_PROJECT, id=MIRROR_ID, resume='never',
                            name='66k | seed84 | full recipe · reference mirror',
                            group='ncm539-full-recipe', job_type='reference-mirror',
                            tags=('baseline', 'reference', 'seed84', 'paper-ablation'),
                            notes=f'Numeric validation reference mirrored from {source.url}.',
                            dir=directory, settings=settings(wandb), save_code=False,
                            config={'source_run': SOURCE, 'source_run_url': source.url,
                                    'experiment': 'NCM-539', 'seed': 84, 'training_rows': 66842,
                                    'validation_rows': 1026, 'role': 'reference_mirror'}) as mirror:
                if (mirror.entity, mirror.project, mirror.id) != (ENTITY, DEST_PROJECT, MIRROR_ID):
                    raise ValueError('Unexpected W&B logging destination')
                mirror.define_metric('epoch')
                for prefix in NAMESPACES:
                    mirror.define_metric(prefix + '*', step_metric='epoch')
                for epoch in sorted(rows):
                    mirror.log(rows[epoch])
        print('Published the numeric reference mirror', flush=True)

    for attempt in range(12):
        current = wandb.Api(timeout=45).run(DEST)
        observed = history(current, keys)
        if verify_equal(rows, observed):
            break
        if attempt < 11:
            time.sleep(6)
    else:
        raise ValueError('The copied history did not pass W&B readback')
    if current.config.get('source_run') != SOURCE:
        raise ValueError('Source lineage missing on W&B')
    payload = {'status': 'VERIFIED_WANDB_REFERENCE_MIRROR', 'job': job, 'source_url': source.url,
               'mirror_url': current.url, 'project': f'{ENTITY}/{DEST_PROJECT}', 'project_access': access,
               'epochs': len(rows), 'metrics_per_epoch': len(keys), 'numeric_values_verified': len(rows) * len(keys),
               'optimizer_updates_verified': len(rows), 'history_sha256': hashlib.sha256(
                   json.dumps(rows, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()}
    temporary = OUT.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2) + '\n')
    temporary.replace(OUT)
    print(json.dumps(payload), flush=True)


if __name__ == '__main__':
    main()
