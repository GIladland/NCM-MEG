#!/usr/bin/env python3
"""Snapshot existing training telemetry; no models, inference, or protected data."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    result = {'observed_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'new_inference': False, 'confirmation_opened': False, 'families': {}}
    for name, eid in [('O768', 265), ('O3072', 273), ('DIRECT', 281), ('T5', 289)]:
        folder = root / f'artifacts/NCM-{eid}'
        path = folder / 'training_epoch_means.jsonl'
        data = path.read_bytes()
        records = []
        for line in data.splitlines():
            try:
                records.append(json.loads(line))
            except (ValueError, UnicodeDecodeError):
                pass  # Never mistake an in-flight last line for a complete epoch.
        losses = sorted(folder.glob('loss_epoch_*.json'))
        latest = json.loads(losses[-1].read_text()) if losses else None
        panel_path = folder / f'validation278_native_epoch_{latest["epoch"]:03d}.json' if latest else None
        panel = json.loads(panel_path.read_text()) if panel_path else None
        keys = ['epoch', 'update', 'rows', 'manifest_sha256', 'model_state_sha256',
                'strict_f1', 'secondary_metrics', 'collapse_diagnostics',
                'whole_sentence_concentration', 'vocabulary', 'per_group']
        result['families'][name] = {
            'experiment': f'NCM-{eid}', 'training_epoch_means': records,
            'training_source': str(path), 'training_source_sha256': sha(data),
            'latest_validation_panel': {k: panel[k] for k in keys} if panel else None,
            'latest_validation_loss': latest,
            'validation_ADA_cosine_contrastive_logged': False,
            'manifest_sha256': sha((root / f'experiment-manifests/NCM-{eid}.json').read_bytes()),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'output': str(args.output), 'observed_at_utc': result['observed_at_utc'],
                     'epochs': {k: r['training_epoch_means'][-1]['epoch'] for k, r in result['families'].items()}}))


if __name__ == '__main__':
    main()
