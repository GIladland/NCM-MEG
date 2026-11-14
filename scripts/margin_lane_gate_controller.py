#!/usr/bin/env python3
"""Release the margin lane when an optional MOTH fitted gate fails."""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str]) -> str:
    return subprocess.run(command, check=True, text=True, capture_output=True).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("capacity4", "capacity32"), required=True)
    args = parser.parse_args()
    if args.phase == "capacity4":
        marker = ROOT / "artifacts/NCM-118/PASSED_FITTED.json"
        margin_job = 9209411
        fallback_dependency = "afterany:9217356"
        also_update = 9209412
    else:
        marker = ROOT / "artifacts/NCM-119/PASSED_FITTED.json"
        margin_job = 9209412
        fallback_dependency = "afterok:9209411"
        also_update = None
    passed = marker.is_file() and json.loads(marker.read_text()).get("status") == "PASSED_FITTED"
    actions = []
    if not passed:
        run(["scontrol", "--clusters=htc", "update", f"JobId={margin_job}",
             f"Dependency={fallback_dependency}"])
        actions.append({"job": margin_job, "dependency": fallback_dependency})
        if also_update is not None:
            run(["scontrol", "--clusters=htc", "update", f"JobId={also_update}",
                 "Dependency=afterok:9209411"])
            actions.append({"job": also_update, "dependency": "afterok:9209411"})
    receipt = ROOT / "campaign-status/margin_epoch30_extension_v1" / f"{args.phase}_controller.json"
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps({
        "phase": args.phase,
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "gate_marker": str(marker),
        "gate_passed": passed,
        "actions": actions,
        "scientific_change": False,
    }, indent=2, sort_keys=True) + "\n")
    print(receipt.read_text())


if __name__ == "__main__":
    main()

