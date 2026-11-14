#!/usr/bin/env python3
"""Register the explicitly requested ADA-contrastive-only O768 control."""
import copy
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'campaign-status/contrastive_only_20261111'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def main():
    from brainncm.contrastive_only_source import transformed_main
    OUT.mkdir(exist_ok=True)
    destination = OUT / 'model_registration.json'
    protocol_path = ROOT / 'experiment-manifests/contrastive_only_execution_v1.json'
    if destination.exists() or protocol_path.exists():
        raise FileExistsError('Keep prior registration immutable')
    if shutil.disk_usage(ROOT / 'artifacts').free < 256*1024**3:
        raise ValueError('Insufficient headroom')
    baseline = json.loads((ROOT / 'experiment-manifests/NCM-262.json').read_text())
    for rel, expected in baseline['sources'].items():
        if sha(ROOT / rel) != expected:
            raise ValueError('Baseline source drift: ' + rel)
    for name, record in baseline['parents'].items():
        if sha(record['path']) != record['sha256']:
            raise ValueError('Ancestor drift: ' + name)
    old_dispatch = json.loads((ROOT / 'experiment-manifests/no_ada_execution_v1.json').read_text())
    for rel, expected in old_dispatch['sources'].items():
        if sha(ROOT / rel) != expected:
            raise ValueError('No-ADA source drift: ' + rel)
    additions = ['brainncm/contrastive_only_source.py', 'scripts/train_contrastive_only.py',
        'scripts/register_contrastive_only.py', 'scripts/dispatch_ada_ablation_v2.py',
        'scripts/select_contrastive_epochs.py', 'scripts/preflight_contrastive_only.py',
        'scripts/adopt_ada_ablation_v2.py', 'tests/test_contrastive_only.py',
        'submit-jobs/contrastive_only_model.sbatch', 'submit-jobs/ada_ablation_dispatch_v2.sbatch',
        'experiment-plans/contrastive_only_v1.json']
    sources = {**old_dispatch['sources'],
        'experiment-manifests/no_ada_execution_v1.json': sha(ROOT/'experiment-manifests/no_ada_execution_v1.json'),
        **{rel: sha(ROOT/rel) for rel in additions}}
    protocol = {'campaign': 'principled_contrastive_only_v1',
        'registered_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'user_authorization': '2026-11-11 explicit clarification: ADA contrastive only; cosine off. Prioritize alongside fully no-ADA runs; cosine-only later.',
        'sources': sources, 'maximum_total_GPU_jobs': 4, 'maximum_ablation_GPU_jobs': 1,
        'seeds': [82,83], 'full_epochs': 60, 'full_updates': 83220,
        'no_cosine_only_arm': True, 'confirmation_automation': False,
        'operational_change': 'Additional registry and trainer mapping in isolated dispatcher version2; replace unused CPU callbacks only. Preserve all scientific stage/gate/segment/retry logic and exact original requests.'}
    arms = {'NAD_CONTRASTIVE': {}}
    pending = []
    eid = 319
    for seed in [82,83]:
        previous = None
        arms['NAD_CONTRASTIVE'][str(seed)] = []
        for base in [262,263,264,265]:
            m = copy.deepcopy(json.loads((ROOT/f'experiment-manifests/NCM-{base}.json').read_text()))
            identity = f'NCM-{eid}'
            eid += 1
            m.update(experiment_id=identity, family='NAD_CONTRASTIVE', seed=seed,
                arm_set='principled_contrastive_only_v1',
                principal_change='Same O768 pooled16+ordered8 system, retain ADA contrastive2 and strict.2; remove only ADA cosine3.',
                user_authorization=protocol['user_authorization'],
                artifact_root=str(ROOT/'artifacts'/identity),
                ADA_supervision={'cosine_weight':0,'contrastive_weight':2,
                    'load_target_ADA':True,'fitted_ADA_encoder_ancestor':False},
                transformed_main_sha256=hashlib.sha256(transformed_main().encode()).hexdigest(),
                comparison_base_full_manifest='NCM-265',
                comparison_no_ADA_full_manifests=['NCM-298','NCM-302'],
                sources={**sources,'experiment-manifests/contrastive_only_execution_v1.json':''})
            for profile, key in [('native','wandb'),('coarse12','coarse_wandb')]:
                m[key] = {**m[key], 'run_id':f'pnt-contrastive-only-v1-o768-{profile}-s{seed}',
                    'run_name':f'PrincipledNCM | O768 ADA contrastive only | {profile} | seed{seed}'}
            m['prerequisite'] = {'manifest':f'experiment-manifests/{previous}.json',
                'marker':str(ROOT/'artifacts'/previous/'gate_pass.json')} if previous else None
            path = ROOT/f'experiment-manifests/{identity}.json'
            if path.exists():
                raise FileExistsError(path)
            pending.append((path,m))
            arms['NAD_CONTRASTIVE'][str(seed)].append(identity)
            previous = identity
    protocol_path.write_text(json.dumps(protocol,indent=2,sort_keys=True)+'\n')
    for path,m in pending:
        m['sources']['experiment-manifests/contrastive_only_execution_v1.json'] = sha(protocol_path)
        path.write_text(json.dumps(m,indent=2,sort_keys=True)+'\n')
    receipt = {'status':'REGISTERED_BEFORE_FITTING','arms':arms,
        'manifest_sha256':{m['experiment_id']:sha(p) for p,m in pending},
        'execution_protocol_sha256':sha(protocol_path),'confirmation_opened':False}
    destination.write_text(json.dumps(receipt,indent=2)+'\n')
    print(destination.read_text())


if __name__ == '__main__':
    main()
