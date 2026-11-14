#!/usr/bin/env python3
"""CPU-only tests and complete provenance recheck before routing adoption."""
import datetime
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]


def main():
    subprocess.run([sys.executable, '-m', 'unittest',
        'tests.test_principled_runtime', 'tests.test_principled_controls',
        'tests.test_principled_identity', 'tests.test_principled_selection',
        'tests.test_no_ada_runtime', 'tests.test_no_ada_dispatch'], cwd=ROOT, check=True)
    from train_no_ada import verify
    reg = json.loads((ROOT / 'campaign-status/no_ada_20261111/model_registration.json').read_text())
    verified = []
    for family, seeds in reg['arms'].items():
        for seed, ids in seeds.items():
            # Later stages must remain gated; the worker repeats this complete
            # audit with each stage's prerequisite, before any scientific update.
            verify(ROOT / f'experiment-manifests/{ids[0]}.json')
            verified.append(ids[0])
    receipt = {'status': 'PASSED', 'at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
               'fresh_smoke_manifests_verified': verified, 'new_model_updates': 0,
               'confirmation_opened': False, 'tests': 'Original PNT runtime/control/identity/selection plus noADA runtime/routing'}
    (ROOT / 'campaign-status/no_ada_20261111/preflight.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
