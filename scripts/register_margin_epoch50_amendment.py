#!/usr/bin/env python3
"""Register the epoch-50 amendment before the pending NCM-126 handoff."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from margin_epoch30_extension_support import sha256


ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "campaign-status/margin_epoch50_extension_v3/registration.json"
REGISTRAR_JOB = 9218422


def run(command: list[str]) -> str:
    return subprocess.run(command, check=True, text=True, capture_output=True).stdout.strip()


def main() -> None:
    if RECEIPT.exists():
        raise FileExistsError("epoch-50 amendment already registered")
    if (ROOT / "experiment-manifests/NCM-126.json").exists():
        raise FileExistsError("NCM-126 was finalized before the epoch-50 amendment")
    registrar = run([
        "scontrol", "--clusters=htc", "show", "job", str(REGISTRAR_JOB), "-o"
    ])
    if "JobState=PENDING" not in registrar or "Dependency=afterany:9209412" not in registrar:
        raise ValueError("epoch-20 registrar is not safely pending")
    sources = [
        "experiment-manifests/margin_epoch50_extension_v3.contract.md",
        "scripts/margin_epoch30_extension_support.py",
        "scripts/train_margin_epoch30_extension.py",
        "scripts/register_margin_epoch30_extension.py",
        "submit-jobs/margin_epoch30_extension.sbatch",
        "submit-jobs/register_margin_epoch30_extension.sbatch",
    ]
    record = {
        "registered_utc": datetime.now(timezone.utc).isoformat(),
        "classification": "user-authorized outcome-aware fixed-budget extension",
        "supersedes_pending_extension_endpoint": 44,
        "fixed_endpoint_epoch": 50,
        "fixed_endpoint_update": 70750,
        "parent_epoch": 20,
        "parent_update": 28300,
        "additional_updates": 42450,
        "one_principal_change": "fixed total budget 20 -> 50 epochs",
        "selection_rule": (
            "strongest-control strict-content margin, then matched strict-content F1, "
            "then earliest epoch; WER secondary; diversity reported but non-selecting"
        ),
        "same_wandb_identity": True,
        "protected_panels_opened": False,
        "pending_registrar_job": REGISTRAR_JOB,
        "pending_registrar_state": registrar,
        "source_hashes": {name: sha256(ROOT / name) for name in sources},
    }
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(RECEIPT.read_text())


if __name__ == "__main__":
    main()
