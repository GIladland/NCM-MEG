#!/usr/bin/env python3
"""Archive a prelaunch test-only correction for Python3.10 AST formatting."""
import argparse
import datetime
import json
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from clean_contender_support import OUT,registration
from submit_joint_lexical import save
from validate_clean_direct import sha
TEST='tests/test_clean_contenders.py'
OLD="    assert source.index('assert_native(native, archived)')<source.index('route, maps = routes(prediction')"
NEW="""    native_checks=[n.lineno for n in ast.walk(main) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)
        and n.func.id=='assert_native' and isinstance(n.args[0],ast.Name) and n.args[0].id=='native']
    development_pools=[n.lineno for n in ast.walk(main) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)
        and n.func.id=='routes' and isinstance(n.args[0],ast.Name) and n.args[0].id=='prediction']
    assert min(native_checks)<min(development_pools)"""


def main():
    p=argparse.ArgumentParser();p.add_argument('--snapshot',action='store_true');p.add_argument('--apply',action='store_true');a=p.parse_args()
    dest=OUT/'prelaunch_test_portability_v2'
    if (OUT/'execution.json').exists():raise ValueError('Never amend after scientific execution begins')
    if a.snapshot:
        r=registration()
        if dest.exists():raise FileExistsError('Test snapshot exists')
        dest.mkdir();shutil.copy2(OUT/'registration.json',dest/'registration.json');shutil.copy2(ROOT/TEST,dest/'test_clean_contenders.py')
        for n in [206,207,208]:shutil.copy2(ROOT/f'experiment-manifests/NCM-{n}.json',dest/f'NCM-{n}.json')
        print('SNAPSHOTTED test portability correction; zero scientific work');return
    if not a.apply:raise ValueError('Choose snapshot or apply')
    if (dest/'amendment.json').exists():raise FileExistsError('Test amendment exists')
    r=json.loads((dest/'registration.json').read_text());before=(dest/'test_clean_contenders.py').read_text()
    if before.count(OLD)!=1 or (ROOT/TEST).read_text()!=before.replace(OLD,NEW):raise ValueError('Anything beyond AST portability changed')
    if sha(OUT/'registration.json')!=sha(dest/'registration.json'):raise ValueError('Concurrent registration change')
    for rel,digest in r['sources'].items():
        if rel!=TEST and sha(ROOT/rel)!=digest:raise ValueError('Scientific source changed: '+rel)
    helper=str(Path(__file__).relative_to(ROOT));updates={TEST:sha(ROOT/TEST),helper:sha(__file__)}
    for n in [206,207,208]:
        path=ROOT/f'experiment-manifests/NCM-{n}.json'
        if sha(path)!=r['manifest_sha256'][f'NCM-{n}']:raise ValueError('Manifest changed')
        m=json.loads(path.read_text());m['sources'].update(updates);save(path,m);r['manifest_sha256'][f'NCM-{n}']=sha(path)
    r['sources'].update(updates)
    amendment={'amended_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'reason':'Python3.10 ast.unparse adds tuple parentheses. Replace one formatting-dependent test assertion with structural AST line-order checks.',
        'old_registration_sha256':sha(dest/'registration.json'),'old_test_sha256':sha(dest/'test_clean_contenders.py'),
        'new_test_sha256':updates[TEST],'scientific_runtime_sources_changed':False,'scientific_parameters_changed':False,
        'updates_or_development_generations_before_amendment':0,'final_test_opened':False}
    r['prelaunch_test_portability_amendment']=amendment;save(OUT/'registration.json',r);save(dest/'amendment.json',amendment)
    registration();print('APPLIED test-only portability correction; all runtime sources and science unchanged')


if __name__=='__main__':main()
