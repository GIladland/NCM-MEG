"""Read history metadata for the eight explicitly pruned 66k snapshots."""
import json
from pathlib import Path

from .checkpoint_metadata_20261128 import read_metadata


def reader_for_66k_history(root, manifest_sha256):
    root = Path(root).resolve()
    run = root / 'artifacts/NCM-539'
    receipt = json.loads((root / 'campaign-status/checkpoint_cleanup_66k_pre_epoch9_20261212/receipt.json').read_text())
    if (receipt['status'] != 'COMPLETED_EXACT_66K_EPOCHS_1_TO_8'
            or receipt['experiment'] != 'NCM-539' or receipt['manifest_sha256'] != manifest_sha256):
        raise ValueError('Missing bound 66k cleanup receipt')
    entries = receipt['removed']
    if sorted((item['epoch'], item['name']) for item in entries) != [
            (epoch, f'model_epoch_{epoch:03d}.pt') for epoch in range(1, 9)]:
        raise ValueError('Unexpected pruned checkpoint list')
    removed = {run / item['name']: item for item in entries}

    def read_history(path):
        path = Path(path)
        try:
            return read_metadata(path)
        except FileNotFoundError:
            item = removed.get(path)
            if item is None or path.is_symlink():
                raise
        identity = json.loads(path.with_suffix('.identity.json').read_text())
        epoch = item['epoch']
        panel = json.loads((run / f'validation1026_native_epoch_{epoch:03d}.json').read_text())
        expected = (manifest_sha256, epoch, epoch * 8356, identity['model_state_sha256'])
        for record in (identity, panel):
            if tuple(record[key] for key in ('manifest_sha256', 'epoch', 'update', 'model_state_sha256')) != expected:
                raise ValueError(f'Historical checkpoint identity mismatch at epoch {epoch}')
        if (identity['checkpoint'] != str(path) or identity['checkpoint_sha256'] != item['sha256']
                or identity['bytes'] != item['bytes'] or panel['rows'] != 1026):
            raise ValueError(f'Historical checkpoint receipt mismatch at epoch {epoch}')
        return identity, None

    return read_history
