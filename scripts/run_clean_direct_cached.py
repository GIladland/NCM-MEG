#!/usr/bin/env python3
"""NCM203 execution-only cache warming; preserve all scientific source bytes."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'vendor/ncm')]


def main():
    from validate_clean_direct import sha
    r = json.loads((ROOT / 'campaign-status/clean_direct_overnight_20261106/relay_registration.json').read_text())
    for rel, digest in r['sources'].items():
        if sha(ROOT / rel) != digest: raise ValueError('Cache execution source drift: ' + rel)
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--end-update', type=int, required=True)
    a, _ = p.parse_known_args()
    m = json.loads(a.manifest.read_text())
    if (m['experiment_id'] != 'NCM-203' or a.end_update != 10000
            or m['optimizer']['num_workers'] != 4):
        raise ValueError('Cache warmup is registered for NCM203 only')
    # This is imported in the same private child process as the original kernel.
    # Only construction warms an existing cache; __getitem__, loader, ordering,
    # worker count, losses, model and checkpoint/RNG code stay unchanged.
    from train_dataset_indicator import RawRows
    from brainncm.capacity_cache import warm_capacity_cache
    import numpy as np
    original = RawRows.__init__
    def initialize(self, assets, indices):
        original(self, assets, indices)
        expected = np.load(Path(m['data']['selection_root']) / 'capacity32_indices.npy')
        proof = warm_capacity_cache(self, expected)
        setup = ROOT / 'campaign-status/clean_direct_overnight_20261106/workers' / os.environ.get('SLURM_JOB_ID', str(os.getpid()))
        setup.mkdir(parents=True, exist_ok=True)
        (setup / 'NCM203_cache_warmup.json').write_text(json.dumps(proof, indent=2) + '\n')
    RawRows.__init__ = initialize
    try:
        from run_clean_direct_guarded import main as guarded_main
        guarded_main()
    finally:
        RawRows.__init__ = original


if __name__ == '__main__': main()
