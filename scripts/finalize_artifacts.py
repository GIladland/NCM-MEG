#!/usr/bin/env python3
"""Write immutable hashes for a completed BrainNCM run directory."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    output = args.run_dir / "artifact_hashes.json"
    if output.exists():
        raise FileExistsError(f"refusing to replace {output}")
    result = json.loads((args.run_dir / "result.json").read_text())
    completed_statuses = {"SMOKE_PASSED", "PASSED_FITTED", "COMPLETED_FAILED_GATE"}
    completed_diagnostic = (
        result.get("status") == "INCOMPLETE"
        and result.get("pilot_outcome") in {"STAGE3_POINT_SIGNAL", "NO_STAGE3_POINT_SIGNAL"}
        and result.get("checkpoint_reload_identical") is True
        and int(result.get("epochs_completed", 0)) > 0
    )
    if result.get("status") not in completed_statuses and not completed_diagnostic:
        raise RuntimeError("run does not have a completed scientific or pilot-diagnostic status")
    files = {}
    for path in sorted(args.run_dir.iterdir()):
        if path.is_file() and path != output:
            files[path.name] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
    payload = {
        "schema": "brainncm_artifact_hashes_v1",
        "run_status": result["status"],
        "manifest": {"path": str(args.manifest), "sha256": sha256(args.manifest)},
        "files": files,
    }
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
