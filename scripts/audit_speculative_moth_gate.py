#!/usr/bin/env python3
"""Finalize or invalidate a user-authorized speculative MOTH full chain."""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from promote_indicator_sentence_gate import assess as assess_indicator
from promote_indicator_sentence_gate import atomic_json, write_promotion
from validate_sherlock_moth_ncm import sha256


ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "campaign-status/moth_speculative_full_start_v1"


def run(command: list[str]) -> str:
    return subprocess.run(command, check=True, text=True, capture_output=True).stdout.strip()


def parse_chain(value: str) -> list[int]:
    start, end = (int(part) for part in value.split("-", 1))
    if start > end:
        raise ValueError("invalid chain range")
    return list(range(start, end + 1))


def submit_followup(args: argparse.Namespace, recovery_job: int) -> int:
    exported = ",".join([
        "ALL",
        f"NCM_SPEC_GATE_ID={args.experiment_id}",
        f"NCM_SPEC_GATE_KIND={args.gate_kind}",
        f"NCM_SPEC_FULL_CHAIN={args.full_chain}",
    ])
    output = run([
        "sbatch", "--clusters=htc", "--parsable",
        f"--dependency=afterany:{recovery_job}",
        f"--job-name={args.experiment_id.replace('-', '')}_spec_gate_resume",
        f"--export={exported}",
        "submit-jobs/audit_speculative_moth_gate.sbatch",
    ])
    return int(output.split(";", 1)[0])


def assess_plain(experiment_id: str) -> tuple[dict, dict]:
    manifest_path = ROOT / "experiment-manifests" / f"{experiment_id}.json"
    manifest = json.loads(manifest_path.read_text())
    result = json.loads((ROOT / "artifacts" / experiment_id / "result.json").read_text())
    endpoint = int(manifest["completion_gate"]["optimizer_updates"])
    if int(result.get("updates_completed", -1)) != endpoint:
        raise ValueError("plain capacity result is incomplete")
    manifest_digest = sha256(manifest_path)
    if result.get("manifest_sha256") != manifest_digest:
        raise ValueError("plain capacity lineage mismatch")
    evaluation = json.loads(
        (ROOT / "artifacts" / experiment_id / f"eval_{endpoint:06d}.json").read_text()
    )
    gate = manifest["success_gate"]
    matched = float(evaluation["strict_f1"]["matched"])
    margin = float(evaluation["margin"])
    passed = matched >= float(gate["matched_strict_f1_min"]) and margin >= float(
        gate["worst_control_margin_min"]
    )
    receipt = {
        "assessed_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": experiment_id,
        "gate_kind": "registered_strongest_control",
        "manifest_sha256": manifest_digest,
        "updates_completed": endpoint,
        "matched_f1": matched,
        "margin": margin,
        "worst_control": evaluation["worst_control"],
        "thresholds": gate,
        "final_gate_passed": passed,
        "original_result_status": result.get("status"),
    }
    return receipt, manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-id", choices=("NCM-115", "NCM-119"), required=True)
    parser.add_argument("--gate-kind", choices=("plain", "indicator"), required=True)
    parser.add_argument("--full-chain", required=True)
    args = parser.parse_args()
    chain = parse_chain(args.full_chain)
    result = ROOT / "artifacts" / args.experiment_id / "result.json"
    if not result.is_file():
        recovery = (
            ROOT / "campaign-status/four_lane_acceleration_20261031" /
            f"{args.experiment_id}_capacity32_recovery.json"
        )
        if not recovery.is_file():
            raise FileNotFoundError("no final capacity result or registered recovery")
        recovery_record = json.loads(recovery.read_text())
        recovery_job = recovery_record.get("recovery_job")
        if not recovery_job:
            raise ValueError("incomplete capacity gate has no recovery job")
        followup = submit_followup(args, int(recovery_job))
        atomic_json(CAMPAIGN / f"{args.experiment_id}_audit_handoff.json", {
            "registered_utc": datetime.now(timezone.utc).isoformat(),
            "recovery_job": int(recovery_job),
            "followup_audit_job": followup,
            "full_chain": chain,
        })
        print(json.dumps({"deferred_to_audit_job": followup}, indent=2))
        return
    if args.gate_kind == "indicator":
        receipt, manifest = assess_indicator(
            args.experiment_id, matched_minimum=0.5, permutation_margin_minimum=0.25
        )
        receipt["final_gate_passed"] = receipt.pop("corrected_gate_passed")
    else:
        receipt, manifest = assess_plain(args.experiment_id)
    receipt["full_chain"] = chain
    receipt["speculative_execution"] = True
    if receipt["final_gate_passed"]:
        if args.gate_kind == "indicator":
            marker = write_promotion({**receipt, "corrected_gate_passed": True}, manifest)
        else:
            marker = ROOT / "artifacts" / args.experiment_id / "PASSED_FITTED.json"
            final = {**receipt, "status": "PASSED_FITTED", "provisional": False}
            atomic_json(marker, final)
        receipt["final_marker"] = str(marker)
        receipt["action"] = "full chain retained"
    else:
        states = {}
        for job in chain:
            try:
                states[str(job)] = run([
                    "scontrol", "--clusters=htc", "show", "job", str(job), "-o"
                ])
            except subprocess.CalledProcessError:
                states[str(job)] = "already absent from live scheduler"
        run(["scancel", "--clusters=htc", *map(str, chain)])
        receipt["states_before_cancel"] = states
        receipt["action"] = "speculative full chain canceled and invalidated"
        atomic_json(
            ROOT / "artifacts" / args.experiment_id / "SPECULATIVE_FULL_INVALID.json",
            receipt,
        )
    atomic_json(CAMPAIGN / f"{args.experiment_id}_final_audit.json", receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
