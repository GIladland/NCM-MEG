"""Fit the fixed Podcast signal normalizer and development donor maps on ARC."""

from collections import Counter
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from prepare_principled_assets import controls, identity, moments


ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "campaign-status/podcast_t5_ncm_physical_20261221"
PLAN_SHA = "597d3d89ed73ae10170658931814b5b75341a0c61a657f0edd93eec59a336f34"
TRAIN_EPISODES = {1, 2, 3, 5, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 20, 23, 26, 28, 29}
DEV_EPISODES = {25, 27, 30}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    if not os.environ.get("SLURM_JOB_ID", "").isdecimal():
        raise ValueError("Run Podcast normalization on allocated ARC CPU")
    os.umask(0o077)
    audited = DIRECTORY / "verified"
    receipt_bytes = (audited / "aggregate.json").read_bytes()
    receipt = json.loads(receipt_bytes)
    ledger_bytes = (audited / "spans.private.json").read_bytes()
    if (receipt["status"] != "PHYSICAL_HEADER_SEGMENTATION_PASSED"
            or receipt["plan_sha256"] != PLAN_SHA or receipt["held_episode_contents_opened"]
            or digest(ledger_bytes) != receipt["span_ledger_sha256"]):
        raise ValueError("Missing, changed or ineligible Podcast source receipt")
    ledger = json.loads(ledger_bytes)
    if Counter(row["split"] for row in ledger) != receipt["rows"]:
        raise ValueError("Podcast span ledger changed")
    expected_groups = {f"0:{episode}:TheMoth:1": role for role, episodes in
                       (("training", TRAIN_EPISODES), ("development", DEV_EPISODES))
                       for episode in episodes}
    if any(expected_groups.get(row["recording_group"]) != row["split"] for row in ledger):
        raise ValueError("Unexpected Podcast split membership")
    registered = {}
    for row in receipt["recordings"]:
        group = f"0:{row['episode']}:TheMoth:1"
        if expected_groups.get(group) != row["split"] or group in registered:
            raise ValueError("Invalid Podcast recording scope")
        source = row["recording"]
        # NFS device numbers are assigned per node. Preserve the other
        # identities and use local device numbers for same-node alias checks.
        stable_keys = ("path", "inode", "bytes", "mtime_ns")
        binding = identity(source["path"])
        if any(binding[key] != source[key] for key in stable_keys):
            raise ValueError("Podcast recording changed after physical audit")
        registered[group] = binding
    if (set(registered) != set(expected_groups)
            or len({(r["device"], r["inode"]) for r in registered.values()}) != len(registered)):
        raise ValueError("Incomplete or aliased episode registry")

    sums, squares, count = np.zeros(306), np.zeros(306), 0
    for episode in sorted(TRAIN_EPISODES):
        source = registered[f"0:{episode}:TheMoth:1"]
        samples, part_sum, part_squares, observed = moments(source["path"])
        if observed != source:
            raise ValueError("Training recording changed during normalization")
        sums += part_sum
        squares += part_squares
        count += samples
    means = sums / count
    variance = squares / count - np.square(means)
    if not np.isfinite(variance).all() or (variance <= 0).any():
        raise ValueError("Invalid Podcast training-only channel variance")
    development = [{"group": row["recording_group"], "start_sample": row["meg_start_sample"],
                    "end_sample": row["meg_end_sample"]} for row in ledger if row["split"] == "development"]
    donor_maps = controls(development)
    if donor_maps["mode"] != "within_recording":
        raise ValueError("Development donor maps must be episode-local")
    metadata = {
        "status": "VERIFIED_PODCAST_TRAINING_MOMENTS_AND_DEVELOPMENT_CONTROLS",
        "job_id": os.environ["SLURM_JOB_ID"], "plan_sha256": PLAN_SHA,
        "physical_receipt_sha256": digest(receipt_bytes), "span_ledger_sha256": digest(ledger_bytes),
        "training_episodes": sorted(TRAIN_EPISODES), "training_samples": count,
        "development_rows": len(development), "model_ready": False,
    }
    result = {**metadata, "channel_means": means.tolist(), "channel_stds": np.sqrt(variance).tolist(),
              "development_controls": donor_maps}
    with (DIRECTORY / "training_normalization.json").open("x") as stream:
        json.dump(result, stream, allow_nan=False, sort_keys=True)
    print(json.dumps(metadata, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
