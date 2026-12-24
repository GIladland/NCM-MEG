"""Build local T5 teacher and decoder targets for the pinned Gwilliams pilot."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from prepare_libribrain_timit_inputs_20261222 import local_targets


IB2T = Path('/data/engs-pnpl/glandau/IB2T')
LEDGER = IB2T / 'artifacts/gwilliams_pilot_metadata_20261212/ada_ledger.json'
DIGEST = 'a4120d84047bf3c82c35c047d4be8a8e43c25649fcc80bbd2bd7054cb8f467e6'
OUTPUT = IB2T / 'artifacts/gwilliams_lamina_lexical_20261224'


def main():
    os.umask(0o077)
    job = os.environ['SLURM_JOB_ID']
    raw = LEDGER.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST or OUTPUT.exists():
        raise ValueError('Expected the pinned Gwilliams ledger and a fresh destination')
    rows = json.loads(raw)['rows']
    ids = [row['row_id'] for row in rows]
    if len(rows) != 744 or len(set(ids)) != 744 or len({row['text'] for row in rows}) != 360:
        raise ValueError('Unexpected Gwilliams acquisition or text coverage')
    with TemporaryDirectory(dir=OUTPUT.parent, prefix='.gwilliams_lexical_') as temporary:
        stage = Path(temporary) / 'targets'
        stage.mkdir()
        local_targets([{'exact_text': row['text']} for row in rows], stage)
        (stage / 'row_ids.json').write_text(json.dumps(ids))
        hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(stage.iterdir())}
        receipt = {
            'status': 'PASSED_GWILLIAMS_LAMINA_LEXICAL_TARGETS', 'job': job,
            'rows': len(rows), 'ledger_sha256': DIGEST, 'held_story_opened': False, 'files': hashes,
        }
        (stage / 'READY.json').write_text(json.dumps(receipt, indent=2) + '\n')
        if OUTPUT.exists():
            raise FileExistsError(OUTPUT)
        stage.rename(OUTPUT)
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
