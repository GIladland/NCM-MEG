#!/usr/bin/env python3
"""Operational JSON export repair; the registered statistics/source stay intact."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))


def numpy_scalar_default(original,self,value):
    if isinstance(value,np.generic):return value.item()
    return original(self,value)


def main():
    receipt_path=ROOT/'campaign-status/cross_run_row_persistence_v1/serialization_recovery.json'
    receipt=json.loads(receipt_path.read_text())
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    if (sha(Path(__file__))!=receipt['wrapper_sha256'] or
            sha(ROOT/'experiment-manifests/NCM-140.json')!=receipt['manifest_sha256']):
        raise ValueError('operational repair registration changed')
    import compare_cross_run_persistence as study
    original=json.JSONEncoder.default
    def scalar_default(self,value):return numpy_scalar_default(original,self,value)
    json.JSONEncoder.default=scalar_default
    try:study.main()
    finally:json.JSONEncoder.default=original
    result_path=ROOT/'artifacts/NCM-140/result.json'
    if json.loads(result_path.read_text())['status']!='COMPLETED_HISTORICAL_DIAGNOSTIC':
        raise ValueError('diagnostic did not complete')
    (result_path.parent/'serialization_recovery_completed.json').write_text(json.dumps({
        'status':'COMPLETED','manifest_sha256':receipt['manifest_sha256'],
        'scientific_source_modified':False,'inputs_modified':False,'statistics_modified':False,
        'repair':'Convert NumPy scalar values to the identical native JSON scalar',
        'final_test_opened':False},indent=2)+'\n')


if __name__=='__main__':main()
