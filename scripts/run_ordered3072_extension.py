#!/usr/bin/env python3
"""Resume NCM-241 exactly through 92 completed epochs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "vendor/ncm")]


def build_source() -> str:
    from run_ordered_prefix import build_source as parent_source

    source = parent_source()

    def replace(old: str, new: str) -> None:
        nonlocal source
        if source.count(old) != 1:
            raise ValueError("ordered3072 extension kernel site changed: " + old[:120])
        source = source.replace(old, new)

    replace(
        "from validate_ordered_prefix import validate",
        "from ordered3072_extension_support import validate, validate_resume_payload, previous_endpoint, original_schedule_ratio",
    )
    replace('"3-content-word-fixed60k"', '"3-ordered3072-extension92epochs"')
    replace(
        "lambda step: min_ratio + (1-min_ratio)*.5*(1+math.cos(math.pi*min(step,total_updates)/total_updates))",
        "lambda step: original_schedule_ratio(step,min_ratio)",
    )
    replace(
        '        if state["manifest_sha256"] != manifest_hash: raise ValueError("resume lineage mismatch")',
        "        validate_resume_payload(state,manifest_hash,m)",
    )
    replace("        previous = segment_end_update - 5000", "        previous = previous_endpoint(segment_end_update)")
    replace(
        '"objective":m["objective"], "schema":m["wandb"]["schema"]',
        '"objective":m["objective"], "extension":m["extension"], "manifest_sha256":manifest_hash, "schema":m["wandb"]["schema"]',
    )
    compile(source, "ordered3072_extension_runtime", "exec")
    return source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--end-update", type=int, required=True)
    parser.add_argument("--previous-attempt", type=int)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    from ordered3072_extension_support import ENDS, seal_parent_checkpoint, validate
    from validate_clean_direct import sha
    if args.previous_attempt:
        from supervise_registered_overnight import job_states
        state = job_states([args.previous_attempt]).get(args.previous_attempt, {}).get("state")
        if state not in {"TIMEOUT", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL"}:
            print(json.dumps({"status": "RETRY_SKIPPED", "previous_state": state}))
            return
    manifest = validate(args.manifest, pending=True)
    if args.end_update not in ENDS[1:]:
        raise ValueError("unregistered extension endpoint")
    source = build_source()
    if args.preflight_only:
        print(json.dumps({"status": "PENDING_PREFLIGHT_PASSED", "parent_endpoint": 60000,
                          "target_complete_epochs": 92, "target_update": 130180}))
        return
    if not Path(manifest["lineage_parent"]["result"]).is_file():
        print(json.dumps({"status": "SKIPPED_INCOMPLETE_PARENT"}))
        return
    manifest = validate(args.manifest, pending=False)
    output = Path(manifest["artifact_root"])
    if (output / "result.json").exists():
        result = json.loads((output / "result.json").read_text())
        if result["manifest_sha256"] != sha(args.manifest):
            raise ValueError("other completed continuation lineage")
        print(json.dumps({"status": "ALREADY_COMPLETED"}))
        return
    seal_parent_checkpoint(
        manifest["lineage_parent"]["resume"], output,
        manifest["lineage_parent"]["manifest_sha256"], sha(args.manifest),
    )
    namespace = {"__name__": "ordered3072_extension_runtime", "__file__": str(Path(__file__).resolve())}
    exec(compile(source, "ordered3072_extension_runtime", "exec"), namespace)
    sys.argv = [
        "ordered3072_extension", "--manifest", str(args.manifest),
        "--assets-dir", manifest["data"]["assets"],
        "--stage0-dir", manifest["data"]["selection_root"],
        "--xsum-dir", str(ROOT / "artifacts/xsum"),
        "--meg2sem-root", "/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM",
        "--elf-scripts", "/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts",
        "--output-dir", str(output), "--segment-end-update", str(args.end_update), "--resume",
    ]
    namespace["main"]()
    if (output / "result.json").exists():
        result = json.loads((output / "result.json").read_text())
        if result.get("updates_completed") != 130180 or result.get("epochs_traversed") != 92:
            raise ValueError("registered complete-epoch endpoint not reached")


if __name__ == "__main__":
    main()
