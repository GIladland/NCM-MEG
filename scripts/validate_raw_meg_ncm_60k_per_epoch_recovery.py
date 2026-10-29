#!/usr/bin/env python3
"""Fail-closed preflight for NCM-054's NCM-051 infrastructure recovery."""

import argparse, hashlib, json
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    m = json.loads(args.manifest.read_text())
    require((m.get("experiment_id"), m.get("campaign"), m.get("stage")) ==
            ("NCM-054", "raw_meg_conformer_ncm_60k_per_epoch_v1",
             "3-raw-meg-fixed60k-per-epoch-diagnostic"), "wrong lineage")
    require(m.get("no_exact_generation") is True, "exact generation not prohibited")
    require(m["data"].get("excluded_sherlock1_sessions") == [11, 12], "held sessions changed")
    require(m["completion_gate"] == {"optimizer_updates": 60000, "evaluation_updates": [],
            "early_stopping": False}, "optimization budget changed")
    held = m.get("held_diagnostic", {})
    require(held.get("schedule") == "after_every_complete_epoch_and_update_60000",
            "held diagnostic schedule changed")
    require(held.get("rows") == 94 and held.get("session_rows") == {"11": 55, "12": 39},
            "held population changed")
    require(held.get("selection_role") == "diagnostic_only_never_selects_or_stops",
            "held diagnostic can influence training")
    require(m.get("selection_rule") ==
            "Fixed update-60000 endpoint; per-epoch sessions11/12 diagnostics never select, stop, or alter training.",
            "selection rule changed")
    require(m.get("scheduler_segments", {}).get("segment_end_updates") == [20000, 40000, 60000],
            "scheduler segmentation changed")
    for name, record in m["parents"].items():
        path = Path(record["path"])
        require(path.is_file(), f"missing parent: {name}")
        require(digest(path) == record["sha256"], f"parent changed: {name}")
    marker = Path(m["runtime_prerequisite"]["marker"])
    require(marker.is_file() and json.loads(marker.read_text()).get("status") == "PASSED_FITTED",
            "NCM-048 gate is not passed")
    require(m.get("operational_recovery", {}).get("failed_experiment_id") == "NCM-051",
            "missing failed-lineage record")
    require(m["operational_recovery"].get("updates_completed") == 0,
            "recovery may only restart because no update completed")
    print(json.dumps({"status": "VALID", "experiment_id": "NCM-054",
                      "manifest_sha256": digest(args.manifest)}))


if __name__ == "__main__":
    main()
