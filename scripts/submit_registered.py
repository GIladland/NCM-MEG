#!/usr/bin/env python3
"""Run pre-submission validation, then submit one registered SLURM launcher."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from validate_experiment import validate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--launcher", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.manifest, args.launcher)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    subprocess.run(["sbatch", str(args.launcher)], check=True)


if __name__ == "__main__":
    main()
