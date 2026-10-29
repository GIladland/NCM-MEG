#!/usr/bin/env python3
"""Fail-closed preflight for NCM-055's dual held-development diagnostics."""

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
            ("NCM-055", "raw_meg_conformer_ncm_60k_dual_held_v1",
             "3-raw-meg-fixed60k-per-epoch-diagnostic"), "wrong lineage")
    require(m.get("no_exact_generation") is True, "exact generation not prohibited")
    require(m["data"].get("excluded_sherlock1_sessions") == [11, 12], "held sessions changed")
    require(m["completion_gate"] == {"optimizer_updates": 60000, "evaluation_updates": [],
            "early_stopping": False}, "optimization budget changed")
    held = m.get("held_diagnostic", {})
    require(held.get("schedule") == "after_every_complete_epoch_and_update_60000",
            "held diagnostic schedule changed")
    require(held.get("full_rows") == 400 and held.get("full_group_rows") == {
            "0:11:Sherlock1:2": 55, "0:12:Sherlock1:2": 39, "0:6:Sherlock8:1": 306},
            "full held population changed")
    require(held.get("subset_rows") == 94 and held.get("subset_session_rows") == {"11": 55, "12": 39},
            "sessions11/12 subset changed")
    overlap = m["data"].get("text_overlap_audit", {})
    require(overlap.get("normalized_exact_train_text_overlap_rows") == 0,
            "exact-text overlap audit changed")
    require(overlap.get("strong_fivegram_train_text_overlap_rows") == 24,
            "five-gram overlap audit changed")
    require(held.get("selection_role") == "diagnostic_only_never_selects_or_stops",
            "held diagnostic can influence training")
    require(m.get("selection_rule") ==
            "Fixed update-60000 endpoint; per-epoch full-400 and sessions11/12-94 diagnostics never select, stop, or alter training.",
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
    require(m.get("scope_replacement", {}).get("replaced_experiment_id") == "NCM-054",
            "missing replaced-lineage record")
    require(m["scope_replacement"].get("updates_completed") == 0,
            "replacement may only restart because no update completed")
    require(m["scope_replacement"].get("held_panel_opened") is False,
            "replaced lineage opened held panel")
    print(json.dumps({"status": "VALID", "experiment_id": "NCM-055",
                      "manifest_sha256": digest(args.manifest)}))


if __name__ == "__main__":
    main()
