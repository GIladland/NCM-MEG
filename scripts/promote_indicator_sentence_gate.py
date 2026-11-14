#!/usr/bin/env python3
"""Assess the user-corrected indicator gate and promote only on sentence identity."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from validate_sherlock_moth_ncm import sha256


ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "campaign-status/indicator_sentence_gate_corrigendum_v1"


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def run(command: list[str]) -> str:
    return subprocess.run(command, check=True, text=True, capture_output=True).stdout.strip()


def assess(
    experiment_id: str,
    *,
    matched_minimum: float,
    permutation_margin_minimum: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest_path = ROOT / "experiment-manifests" / f"{experiment_id}.json"
    artifact_root = ROOT / "artifacts" / experiment_id
    manifest = json.loads(manifest_path.read_text())
    result = json.loads((artifact_root / "result.json").read_text())
    endpoint = int(manifest["completion_gate"]["optimizer_updates"])
    if int(result.get("updates_completed", -1)) != endpoint:
        raise ValueError("capacity result is not at its registered endpoint")
    manifest_digest = sha256(manifest_path)
    if result.get("manifest_sha256") != manifest_digest:
        raise ValueError("capacity result has the wrong manifest lineage")
    evaluation = json.loads((artifact_root / f"eval_{endpoint:06d}.json").read_text())
    if evaluation.get("permutation_mode") != "within_recording":
        raise ValueError("sentence-identity gate requires within-recording permutations")
    scores = {name: float(value) for name, value in evaluation["strict_f1"].items()}
    permutation_control = max(scores["circular"], scores["shuffled"])
    permutation_margin = scores["matched"] - permutation_control
    passed = (
        scores["matched"] >= matched_minimum
        and permutation_margin >= permutation_margin_minimum
    )
    receipt = {
        "assessed_utc": datetime.now(timezone.utc).isoformat(),
        "classification": "user-corrected fitted sentence-identification gate",
        "experiment_id": experiment_id,
        "manifest_sha256": manifest_digest,
        "updates_completed": endpoint,
        "original_registered_status": result.get("status"),
        "permutation_mode": evaluation["permutation_mode"],
        "scores": scores,
        "diagnostic_absent_f1": scores["absent"],
        "matched_f1": scores["matched"],
        "strongest_sentence_permutation_f1": permutation_control,
        "matched_vs_sentence_permutation_margin": permutation_margin,
        "corrected_thresholds": {
            "matched_strict_f1_min": matched_minimum,
            "matched_vs_within_recording_permutation_margin_min": permutation_margin_minimum,
        },
        "corrected_gate_passed": passed,
        "absent_route_role": "dataset-prior diagnostic; non-blocking for fitted promotion",
        "user_authorization": (
            "2026-10-31: indicator learned the intended dataset identity; check fast "
            "capacity32 and run the full Sherlock+MOTH experiment"
        ),
    }
    return receipt, manifest


def write_promotion(receipt: dict[str, Any], manifest: dict[str, Any]) -> Path:
    if not receipt["corrected_gate_passed"]:
        failure = ROOT / "artifacts" / receipt["experiment_id"] / "SENTENCE_GATE_FAILED.json"
        atomic_json(failure, receipt)
        return failure
    marker = ROOT / "artifacts" / receipt["experiment_id"] / "PASSED_FITTED.json"
    promotion = {
        **receipt,
        "status": "PASSED_FITTED",
        "promotion_basis": "user-authorized indicator sentence-identification gate corrigendum",
        "wandb_url": (
            f"https://wandb.ai/{manifest['wandb']['entity']}/"
            f"{manifest['wandb']['project']}/runs/{manifest['wandb']['run_id']}"
        ),
    }
    atomic_json(marker, promotion)
    atomic_json(
        ROOT / "artifacts" / receipt["experiment_id"] / "sentence_gate.json",
        promotion,
    )
    return marker


def update_wandb(receipt: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    phase = manifest["wandb"]["phase"]
    values = {
        f"gate/{phase}_sentence_gate_status": (
            "PASSED_FITTED" if receipt["corrected_gate_passed"] else "COMPLETED_FAILED_GATE"
        ),
        f"gate/{phase}_sentence_gate_f1_content": receipt["matched_f1"],
        f"gate/{phase}_margin_vs_within_recording_permutation": receipt[
            "matched_vs_sentence_permutation_margin"
        ],
        f"gate/{phase}_absent_dataset_prior_f1": receipt["diagnostic_absent_f1"],
        f"gate/{phase}_shuffled_f1": receipt["scores"]["shuffled"],
        f"gate/{phase}_circular_f1": receipt["scores"]["circular"],
    }
    try:
        import wandb

        wandb_run = wandb.init(
            entity=manifest["wandb"]["entity"],
            project=manifest["wandb"]["project"],
            id=manifest["wandb"]["run_id"],
            resume="must",
        )
        wandb_run.summary.update(values)
        wandb_run.finish()
        return {"updated": True, "values": values}
    except Exception as error:  # W&B availability must not rewrite scientific status.
        return {"updated": False, "values": values, "error": repr(error)}


def submit_followup_controller(
    *, experiment_id: str, downstream_job: int, recovery_job: int,
    matched_minimum: float, permutation_margin_minimum: float,
) -> int:
    exported = ",".join([
        "ALL",
        f"NCM_SENTENCE_GATE_ID={experiment_id}",
        f"NCM_SENTENCE_GATE_DOWNSTREAM={downstream_job}",
        f"NCM_SENTENCE_GATE_MATCHED_MIN={matched_minimum}",
        f"NCM_SENTENCE_GATE_MARGIN_MIN={permutation_margin_minimum}",
    ])
    output = run([
        "sbatch", "--clusters=htc", "--parsable",
        f"--dependency=afterany:{recovery_job}",
        f"--job-name={experiment_id.replace('-', '')}_sentence_gate_resume",
        f"--export={exported}",
        "submit-jobs/promote_indicator_sentence_gate.sbatch",
    ])
    return int(output.split(";", 1)[0])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-id", choices=("NCM-118", "NCM-119"), required=True)
    parser.add_argument("--matched-minimum", type=float, required=True)
    parser.add_argument("--permutation-margin-minimum", type=float, required=True)
    parser.add_argument("--downstream-job", type=int)
    args = parser.parse_args()
    artifact_root = ROOT / "artifacts" / args.experiment_id
    result_path = artifact_root / "result.json"
    if not result_path.is_file():
        recovery = (
            ROOT / "campaign-status/four_lane_acceleration_20261031" /
            f"{args.experiment_id}_capacity32_recovery.json"
        )
        if not recovery.is_file():
            raise FileNotFoundError("no completed result or registered recovery")
        record = json.loads(recovery.read_text())
        recovery_job = record.get("recovery_job")
        if not recovery_job or args.downstream_job is None:
            raise ValueError("incomplete capacity gate has no recoverable continuation")
        controller_job = submit_followup_controller(
            experiment_id=args.experiment_id,
            downstream_job=args.downstream_job,
            recovery_job=int(recovery_job),
            matched_minimum=args.matched_minimum,
            permutation_margin_minimum=args.permutation_margin_minimum,
        )
        atomic_json(CAMPAIGN / f"{args.experiment_id}_controller_handoff.json", {
            "registered_utc": datetime.now(timezone.utc).isoformat(),
            "experiment_id": args.experiment_id,
            "recovery_job": int(recovery_job),
            "followup_controller_job": controller_job,
            "downstream_job": args.downstream_job,
        })
        print(json.dumps({"deferred_to_controller": controller_job}, indent=2))
        return
    receipt, manifest = assess(
        args.experiment_id,
        matched_minimum=args.matched_minimum,
        permutation_margin_minimum=args.permutation_margin_minimum,
    )
    marker = write_promotion(receipt, manifest)
    receipt["marker"] = str(marker)
    receipt["wandb"] = update_wandb(receipt, manifest)
    if receipt["corrected_gate_passed"] and args.downstream_job is not None:
        receipt["downstream_state_before"] = run([
            "scontrol", "--clusters=htc", "show", "job", str(args.downstream_job), "-o"
        ])
        run(["scontrol", "--clusters=htc", "release", str(args.downstream_job)])
        receipt["downstream_released_utc"] = datetime.now(timezone.utc).isoformat()
        receipt["downstream_state_after"] = run([
            "scontrol", "--clusters=htc", "show", "job", str(args.downstream_job), "-o"
        ])
    atomic_json(CAMPAIGN / f"{args.experiment_id}_sentence_gate.json", receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
