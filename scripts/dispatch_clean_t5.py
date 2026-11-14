#!/usr/bin/env python3
"""Run one registered clean-T5 allocation with bounded infrastructure retry."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def main() -> None:
    from validate_clean_t5 import sha, validate

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--end-update", type=int, required=True)
    parser.add_argument("--previous-attempt", type=int)
    args = parser.parse_args()
    manifest_path = ROOT / "experiment-manifests" / f"{args.experiment}.json"
    manifest = validate(manifest_path, pending=True)
    if args.previous_attempt:
        raw = subprocess.check_output([
            "sacct", "--clusters=htc", "-n", "-X", "-P", "-j", str(args.previous_attempt),
            "--format=JobIDRaw,State",
        ], text=True)
        states = [line.split("|")[1].split()[0].rstrip("+") for line in raw.splitlines()
                  if line.startswith(str(args.previous_attempt) + "|")]
        if len(states) != 1:
            raise ValueError("previous allocation state ambiguous")
        if states[0] not in {"TIMEOUT", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL"}:
            print(json.dumps({"status": "RETRY_SKIPPED", "previous_state": states[0]})); return
    output = Path(manifest["artifact_root"])
    marker = Path(manifest["runtime_prerequisite"]["marker"])
    if not marker.is_file():
        print(json.dumps({"status": "SKIPPED_UNPASSED_PREREQUISITE", "required": str(marker)})); return
    if (output / "result.json").is_file():
        result = json.loads((output / "result.json").read_text())
        if result["manifest_sha256"] != sha(manifest_path):
            raise ValueError("different completed lineage")
        print(json.dumps({"status": "ALREADY_COMPLETED", "result_status": result["status"]})); return
    total = int(manifest["completion_gate"]["optimizer_updates"])
    if args.end_update != total and (not manifest["stage"].startswith("3-") or args.end_update not in range(5000, 60001, 5000)):
        raise ValueError("unregistered segment endpoint")
    if manifest["stage"].startswith("3-") and args.end_update > 5000 and not (output / f"SEGMENT_{args.end_update-5000:06d}.json").is_file():
        print(json.dumps({"status": "SKIPPED_INCOMPLETE_PREVIOUS_SEGMENT", "end_update": args.end_update})); return
    validate(manifest_path)
    command = [
        sys.executable, str(ROOT / "scripts/train_clean_t5.py"),
        "--manifest", str(manifest_path), "--assets-dir", manifest["data"]["assets"],
        "--stage0-dir", manifest["data"]["selection_root"],
        "--t5-dir", str(ROOT / "artifacts/t5-small"),
        "--meg2sem-root", "/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM",
        "--elf-scripts", "/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts",
        "--output-dir", str(output), "--segment-end-update", str(args.end_update),
    ]
    if (output / "resume.pt").is_file():
        command.append("--resume")
    os.execv(sys.executable, command)


if __name__ == "__main__":
    main()
