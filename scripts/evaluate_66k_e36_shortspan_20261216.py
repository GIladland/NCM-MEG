"""Re-evaluate epoch 36 on the existing resegmented holdout, including Sherlock 8."""
import os
from pathlib import Path
import sys

import evaluate_scaling_shortspan_holdout_20261215 as short
from evaluate_66k_e36_held_20261216 import EPOCH, ROOT, UPDATE

ORIGINAL = short.OUT
OUT = ROOT / 'campaign-status/66k_e36_shortspan_20261216'
WORKER_SHA = '3ff1155d9294730781c70670353c471504eb79431d592417bc69afccee14d60d'
PREP_SHA = '37af73c35ec8242f2b0368b139f1bb535697ddba89c81b00d5b2bba7414fb6ca'
SIGNALS_SHA = '01c9ab08dd7c12a90de065257685b6b7e326bf06882a31ab966c871b147b196e'


def main():
    os.umask(0o077)
    prior = short.prior
    prior.require(prior.sha(Path(short.__file__)) == WORKER_SHA, 'Original resegmented worker changed')
    report = prior.read(ORIGINAL / 'aggregate.json')
    old = report['checkpoint']
    prior.require(old['experiment'] == 'NCM-539' and old['epoch'] == 28 and report['rows'] == 1648,
                  'Original resegmented panel differs')
    identity = prior.read(ROOT / f'artifacts/NCM-539/model_epoch_{EPOCH:03d}.identity.json')
    prior.require((identity['epoch'], identity['update'], identity['manifest_sha256']) ==
                  (EPOCH, UPDATE, old['manifest_sha256']), 'Epoch-36 checkpoint differs')
    cell = {**old, **{key: identity[key] for key in ('epoch', 'update', 'model_state_sha256', 'checkpoint_sha256')}}
    lock = {'checkpoint': cell, 'worker_sha256': WORKER_SHA,
            'preparation_receipt_sha256': PREP_SHA, 'legacy_signals_sha256': SIGNALS_SHA}
    plan = OUT.with_name(OUT.name + '_registration.json')
    prior.require(not plan.exists() and not OUT.exists(), 'Evaluation is already registered')
    prior.write(plan, lock)
    short.OUT = OUT
    sys.argv = [str(short.__file__), str(plan), prior.sha(plan)]
    short.main()


if __name__ == '__main__':
    main()
