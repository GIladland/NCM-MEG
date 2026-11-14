#!/usr/bin/env python3
"""Validate the standing one-entry-per-experiment W&B contract."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brainncm.wandb_validation_contract import (  # noqa: E402
    FIRST_ENFORCED_EXPERIMENT_NUMBER,
    load_manifests,
    validate_manifest_set,
)


def experiment_number(path: Path) -> int:
    return int(path.stem.split("-")[1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs="*", type=Path)
    parser.add_argument(
        "--minimum-id",
        type=int,
        default=FIRST_ENFORCED_EXPERIMENT_NUMBER,
    )
    args = parser.parse_args()
    paths = args.manifests or sorted((ROOT / "experiment-manifests").glob("NCM-*.json"))
    paths = [path for path in paths if experiment_number(path) >= args.minimum_id]
    manifests = load_manifests(paths)
    ordinary = [m for m in manifests if m['wandb'].get('phase') not in
                {'decoding_sensitivity','frozen_decoding_snapshots'}]
    validate_manifest_set(ordinary)
    from brainncm.wandb_decoding_sensitivity_contract import validate_decoding_manifest
    from validate_meg_lexical_rerank import validate as validate_frozen_ranking
    for path, manifest in zip(paths, manifests):
        if manifest['wandb'].get('phase') == 'decoding_sensitivity':
            validate_decoding_manifest(manifest)
        elif manifest['wandb'].get('phase') == 'frozen_decoding_snapshots':
            validate_frozen_ranking(path, local_sources_only=True)
    print(
        json.dumps(
            {
                "status": "PASSED",
                "minimum_experiment_id": f"NCM-{args.minimum_id:03d}",
                "manifests_checked": [str(path) for path in paths],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

