#!/usr/bin/env python3
"""Correct the formal blocker wording after the 30-epoch bridge continuation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    result_path = args.run_dir / "result.json"
    result = json.loads(result_path.read_text())
    if result.get("epochs_completed") != 30 or result.get("status") != "INCOMPLETE":
        raise RuntimeError("unexpected bridge-continuation result")
    result["formal_stage3_blocker"] = "recording-out-of-fold training predictions unavailable"
    result["continuation_parent"] = "NCM-005 exact optimizer/RNG state after epoch 10"
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    result_path.write_text(text)
    (args.run_dir / "COMPLETED.json").write_text(json.dumps(result, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
