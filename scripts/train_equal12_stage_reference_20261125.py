#!/usr/bin/env python3
"""Use the matching original stage contract with the unchanged 12/12 trainer."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import train_future_equal12_o768_20261125 as trainer
from brainncm.future_equal12_o768_guard_20261125 import verify_manifest as original_guard


def stage_guard(manifest,root,_full_reference,source):
    phase=manifest.get('phase');stage={'smoke':'NCM-381','capacity4':'NCM-382','capacity32':'NCM-383','full':'NCM-384'}.get(phase)
    if stage is None:raise ValueError('Unknown original stage')
    path=root/'experiment-manifests'/f'{stage}.json'
    if trainer.original.sha(path)!=manifest.get('stage_reference_manifest_sha256'):raise ValueError('Original stage reference changed')
    return original_guard(manifest,root,trainer.json.loads(path.read_text()),source)

if __name__=='__main__':
    trainer.verify_manifest=stage_guard
    trainer.main()
