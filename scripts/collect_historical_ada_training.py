#!/usr/bin/env python3
"""Read only logged numeric training losses from the fixed varsity lineages."""
import argparse
import datetime
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import wandb
    api = wandb.Api(timeout=45)
    root = Path(__file__).resolve().parents[1]
    result = {'observed_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'scope': 'W&B training telemetry only; no generation panels, model inference, or protected data',
              'runs': {}}
    keys = ['optimizer_update', 'train/epoch', 'train/total', 'train/code',
            'train/cosine', 'train/contrastive']
    for eid in [237, 241, 204, 192]:
        manifest = json.loads((root/f'experiment-manifests/NCM-{eid}.json').read_text())
        w = manifest['wandb']
        remote = api.run('/'.join(w[k] for k in ['entity', 'project', 'run_id']))
        rows = list(remote.scan_history(keys=keys, page_size=1000))
        result['runs'][str(eid)] = {'wandb_training': {'url': remote.url,
            'state': remote.state, 'training_minibatch_samples': rows}}
        print(json.dumps({'experiment': eid, 'numeric_samples': len(rows)}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
