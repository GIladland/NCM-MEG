#!/usr/bin/env python3
"""Reuse the registered read-only tracker for the exact NCM204 duration extension."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'scripts')]
from supervise_registered_overnight import checkpoint_cursor


def original_artifact(path):
    update=json.loads(path.read_text())['update']
    for eid in ['NCM-069','NCM-055']:
        candidate=ROOT/'artifacts'/eid/path.name
        if candidate.exists() and json.loads(candidate.read_text())['update']==update:return candidate
    return ROOT/'artifacts/NCM-069/__no_equal_update_comparator__'


def extension_cursor(path,manifest_hash):
    try:return checkpoint_cursor(path,manifest_hash,84900,'updates')
    except ValueError:
        m=json.loads((ROOT/'experiment-manifests/NCM-205.json').read_text())
        d=checkpoint_cursor(path,m['lineage_parent']['manifest_sha256'],60000,'updates')
        if d['update']!=60000:raise ValueError('Unregistered observer parent cursor')
        d['exact_parent_handoff']=True;return d


def build_source():
    source=(ROOT/'scripts/watch_ncm204_tracking.py').read_text()
    replacements=[
        ('campaign-status/ncm204_tracking_20261106','campaign-status/clean_direct_extension60_20261106/tracking'),
        ('NCM-204','NCM-205'),
        ('campaign-status/clean_direct_overnight_20261106/execution.json','campaign-status/clean_direct_extension60_20261106/jobs.json'),
        ("old_path = ROOT / 'artifacts/NCM-055' / p.name","old_path = original_artifact(p)"),
        ("'NCM-055_archived_dropout'","'original_equal_update'"),
        ("'original_sha256': old_digest","'original_sha256': old_digest, 'original_source': str(old_path)"),
        ("checkpoint_cursor(checkpoint, manifest_hash, 60000, 'updates')","extension_cursor(checkpoint, manifest_hash)"),
        ("result.get('updates_completed') == 60000","result.get('updates_completed') == 84900"),
    ]
    for old,new in replacements:
        expected=4 if old=='NCM-204' else 1
        if source.count(old)!=expected:raise ValueError('Observer source site changed: '+old)
        source=source.replace(old,new)
    compile(source,'extension_observer','exec');return source


if __name__=='__main__':
    exec(compile(build_source(),'extension_observer','exec'),
        {'__name__':'__main__','__file__':__file__,'original_artifact':original_artifact,'extension_cursor':extension_cursor})
