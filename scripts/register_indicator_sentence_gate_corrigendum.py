#!/usr/bin/env python3
"""Register the user-directed indicator gate correction and release capacity32."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from promote_indicator_sentence_gate import assess, atomic_json, update_wandb, write_promotion
from validate_sherlock_moth_ncm import sha256


ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "campaign-status/indicator_sentence_gate_corrigendum_v1"
RECEIPT = CAMPAIGN / "registration.json"
CAPACITY32_JOB = 9211657
FULL_FIRST_JOB = 9211658
WATCHER_JOB = 9218454


def run(command: list[str]) -> str:
    return subprocess.run(command, check=True, text=True, capture_output=True).stdout.strip()


def show(job: int) -> str:
    return run(["scontrol", "--clusters=htc", "show", "job", str(job), "-o"])


def main() -> None:
    if RECEIPT.exists():
        raise FileExistsError("indicator sentence-gate corrigendum already registered")
    before = {str(job): show(job) for job in (CAPACITY32_JOB, FULL_FIRST_JOB, WATCHER_JOB)}
    if any("JobState=PENDING" not in state for state in before.values()):
        raise ValueError("an indicator downstream job is no longer pending")
    if any("Reason=JobHeldUser" not in state for state in before.values()):
        raise ValueError("indicator downstream jobs must remain held during registration")
    receipt, manifest = assess(
        "NCM-118", matched_minimum=0.8, permutation_margin_minimum=0.5
    )
    if not receipt["corrected_gate_passed"]:
        raise ValueError("capacity4 does not pass the user-corrected sentence gate")
    marker = write_promotion(receipt, manifest)
    wandb_result = update_wandb(receipt, manifest)
    exported = ",".join([
        "ALL",
        "NCM_SENTENCE_GATE_ID=NCM-119",
        f"NCM_SENTENCE_GATE_DOWNSTREAM={FULL_FIRST_JOB}",
        "NCM_SENTENCE_GATE_MATCHED_MIN=0.5",
        "NCM_SENTENCE_GATE_MARGIN_MIN=0.25",
    ])
    controller_output = run([
        "sbatch", "--clusters=htc", "--hold", "--parsable",
        f"--dependency=afterany:{WATCHER_JOB}",
        "--job-name=NCM119_sentence_gate",
        f"--export={exported}",
        "submit-jobs/promote_indicator_sentence_gate.sbatch",
    ])
    controller_job = int(controller_output.split(";", 1)[0])
    record = {
        "registered_utc": datetime.now(timezone.utc).isoformat(),
        "classification": "user-directed outcome-aware scientific gate corrigendum",
        "scientific_change": (
            "for dataset-indicator fitted gates only, absent-MEG with indicator is a "
            "reported dataset-prior diagnostic; promotion uses matched versus the "
            "strongest within-recording circular/shuffled MEG control"
        ),
        "unchanged": [
            "data", "initialization", "models", "optimizer", "seeds", "budgets",
            "full-run endpoint", "all generated controls", "W&B identity",
        ],
        "capacity4_assessment": receipt,
        "capacity4_marker": str(marker),
        "capacity4_wandb_update": wandb_result,
        "capacity32_job": CAPACITY32_JOB,
        "capacity32_gate": {
            "matched_strict_f1_min": 0.5,
            "matched_vs_within_recording_permutation_margin_min": 0.25,
        },
        "capacity32_watcher_job": WATCHER_JOB,
        "capacity32_controller_job": controller_job,
        "full_first_job": FULL_FIRST_JOB,
        "states_before": before,
        "contract_sha256": sha256(
            ROOT / "experiment-manifests/sherlock_moth_indicator_sentence_gate_corrigendum.contract.md"
        ),
        "controller_source_sha256": sha256(ROOT / "scripts/promote_indicator_sentence_gate.py"),
        "released": False,
    }
    atomic_json(RECEIPT, record)
    run(["scontrol", "--clusters=htc", "release", str(WATCHER_JOB)])
    run(["scontrol", "--clusters=htc", "release", str(CAPACITY32_JOB)])
    run(["scontrol", "--clusters=htc", "release", str(controller_job)])
    record["released"] = True
    record["released_utc"] = datetime.now(timezone.utc).isoformat()
    record["states_after"] = {
        str(job): show(job)
        for job in (CAPACITY32_JOB, FULL_FIRST_JOB, WATCHER_JOB, controller_job)
    }
    atomic_json(RECEIPT, record)
    print(json.dumps(record, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
