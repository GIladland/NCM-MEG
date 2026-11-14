#!/usr/bin/env python3
"""Run one bounded allocation of the registered clean-direct lineage."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def main() -> None:
    from validate_clean_direct import sha, validate

    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--end-update", type=int, required=True)
    parser.add_argument("--previous-attempt", type=int)
    args = parser.parse_args()
    path = ROOT / f"experiment-manifests/{args.experiment}.json"
    manifest = validate(path, pending=True)
    if args.previous_attempt:
        raw = subprocess.check_output(
            [
                "sacct",
                "--clusters=htc",
                "-n",
                "-X",
                "-P",
                "-j",
                str(args.previous_attempt),
                "--format=JobIDRaw,State",
            ],
            text=True,
        )
        states = [
            line.split("|")[1].split()[0].rstrip("+")
            for line in raw.splitlines()
            if line.startswith(str(args.previous_attempt) + "|")
        ]
        if len(states) != 1:
            raise ValueError("Previous allocation state ambiguous")
        if states[0] not in {"TIMEOUT", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL"}:
            print(json.dumps({"status": "RETRY_SKIPPED", "previous_state": states[0]}))
            return
    output = Path(manifest["artifact_root"])
    marker = Path(manifest["runtime_prerequisite"]["marker"])
    if not marker.is_file():
        print(
            json.dumps(
                {
                    "status": "SKIPPED_UNPASSED_PREREQUISITE",
                    "experiment_id": args.experiment,
                    "required": str(marker),
                }
            )
        )
        return
    if (output / "result.json").exists():
        result = json.loads((output / "result.json").read_text())
        if result["manifest_sha256"] != sha(path):
            raise ValueError("Different completed lineage")
        print(json.dumps({"status": "ALREADY_COMPLETED", "result_status": result["status"]}))
        return
    total = manifest["completion_gate"]["optimizer_updates"]
    if args.end_update != total and (
        not manifest["stage"].startswith("3-")
        or args.end_update not in range(5000, 60001, 5000)
    ):
        raise ValueError("Unregistered segment")
    if manifest["stage"].startswith("3-") and args.end_update > 5000:
        previous = output / f"SEGMENT_{args.end_update - 5000:06d}.json"
        if not previous.is_file():
            print(json.dumps({"status": "SKIPPED_INCOMPLETE_PREVIOUS_SEGMENT"}))
            return
    validate(path)
    command = [
        sys.executable,
        str(ROOT / "scripts/run_clean_direct.py"),
        "--manifest",
        str(path),
        "--assets-dir",
        manifest["data"]["assets"],
        "--stage0-dir",
        manifest["data"]["selection_root"],
        "--xsum-dir",
        str(ROOT / "artifacts/xsum"),
        "--meg2sem-root",
        "/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM",
        "--elf-scripts",
        "/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts",
        "--output-dir",
        str(output),
        "--segment-end-update",
        str(args.end_update),
    ]
    if (output / "resume.pt").exists():
        command.append("--resume")
    os.execv(sys.executable, command)


if __name__ == "__main__":
    main()
