"""Continue Armeni held002 from its exact mid-allocation optimizer resume."""

import fcntl
import os
from pathlib import Path
import shutil
import sys
import time

import run_armeni_loso_held002_20261219 as fold
from brainncm.checkpoint_metadata_20261128 import read_metadata
from register_code_corruption import read, sha, write_new


FULL = fold.full
ROOT = fold.ROOT
BATCH = ROOT / "submit-jobs/armeni_loso_held002_resume_20261221.sbatch"
FAILED = 9727075
RESUME = 19964
LAST_SEGMENT = 17500
CLEANUPS = (9732333, 9732347)
ACTIVATION = fold.TRAIN_DIR / "resume_from_19964_20261221.json"


def shared_gpu_inventory(root, *, runner):
    rows = runner(["squeue", "-M", "htc", "-A", "engs-asr,engs-pnpl", "-h", "-o", "%u|%i|%j|%b|%Q"])
    return [(job, name) for owner, job, name, resources, priority in (line.split("|") for line in rows.splitlines())
            if owner in {"glandau", "jesu4761"} and "gpu" in resources
            and (job not in {"9687951", "9729331"} or priority != "0")
            and name.startswith(("PNT_", "NAD_", "final-varsity-", "brainncm-ib2t-setup"))]


def original_registration():
    job_batch = FULL.BATCH
    FULL.BATCH = fold.TRAIN_BATCH
    try:
        return ORIGINAL_CHECK()
    finally:
        FULL.BATCH = job_batch


def file_bindings():
    return {str(path): sha(path) for path in (Path(__file__).resolve(), BATCH)}


def checked():
    registration = original_registration()
    receipt = read(ACTIVATION)
    if receipt["files"] != file_bindings() or receipt["manifest_sha256"] != registration["manifest_sha256"]:
        raise ValueError("Armeni continuation no longer matches its original registration")
    return registration


def validate_resume(registration):
    path = fold.DEST / "resume.pt"
    state, inode = read_metadata(path)
    if (state["state"]["update"], state["manifest_sha256"], inode) != (
            RESUME, registration["manifest_sha256"], path.stat().st_ino):
        raise ValueError("Expected exact held002 mid-allocation optimizer resume")
    panel_path, panel = fold.panel_for(28)
    snapshot = fold.DEST / "model_epoch_028.pt"
    _, metadata = fold.snapshot_identity(snapshot, 28, panel)
    stored, _ = read_metadata(snapshot)
    if (panel["update"] != RESUME or sha(snapshot) != metadata["checkpoint_sha256"]
            or stored["model_state_sha256"] != metadata["model_state_sha256"]):
        raise ValueError("The resume boundary differs from the recorded epoch-28 result")
    segment_path = fold.DEST / f"SEGMENT_{LAST_SEGMENT:06d}.json"
    segment = read(segment_path)
    if (segment["update"], segment["manifest_sha256"]) != (LAST_SEGMENT, registration["manifest_sha256"]):
        raise ValueError("Missing verified predecessor segment")
    return {"resume_sha256": sha(path), "epoch28_panel_sha256": sha(panel_path),
            "epoch28_checkpoint_sha256": metadata["checkpoint_sha256"], "predecessor_sha256": sha(segment_path)}


def activate():
    with FULL.LOCK.open("r+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = read(FULL.STATE)
        if ACTIVATION.exists():
            print(state, flush=True)
            return
        if (state["status"] != "STOPPED_EXECUTION_FAILURE" or state["gpu"] != FAILED
                or FULL.account(FAILED) != ("FAILED", "1:0")
                or any(FULL.account(job)[0] not in FULL.TERMINAL for job in state["controllers"])):
            raise ValueError("Previous Armeni writer is not the registered stopped job")
        if any(FULL.account(job) != ("COMPLETED", "0:0") for job in CLEANUPS):
            raise ValueError("The two storage cleanups have not completed")
        registration = original_registration()
        if FULL.deadline(registration) <= time.time():
            raise ValueError("Original held002 registration expired")
        FULL.proof_receipt()
        hashes = validate_resume(registration)
        write_new(ACTIVATION, {"files": file_bindings(), "manifest_sha256": registration["manifest_sha256"],
                              "failed_job": FAILED, "resume_update": RESUME, "cleanups": list(CLEANUPS),
                              "previous_state": state, "free_bytes": shutil.disk_usage(ROOT).free,
                              "required_bytes": FULL.required_space(), **hashes})
        state.update(status="WAITING_STORAGE", update=RESUME, gpu=None, utc=FULL.now())
        state.pop("error", None)
        FULL.submit_cpu(state)
        print(state, flush=True)


def bind():
    global ORIGINAL_CHECK
    original_rebind = fold.rebind

    def rebind(module, name, *edits):
        if module is FULL and name == "train":
            edits = (*edits, ("for end in all_ends[all_ends.index(previous) + 1:]:",
                            "for end in (target for target in ENDS if target > previous):"))
        original_rebind(module, name, *edits)

    fold.rebind = rebind
    try:
        fold.bind()
    finally:
        fold.rebind = original_rebind
    ORIGINAL_CHECK = FULL.checked
    FULL.BATCH = BATCH
    FULL.checked = checked
    FULL.shared_gpu_inventory = shared_gpu_inventory
    fold.rebind(FULL, "tick", ("    from brainncm.slurm_inventory_20261201 import gpu_inventory\n",
                              "    gpu_inventory = shared_gpu_inventory\n"))


def main():
    bind()
    action = sys.argv[1]
    if action == "check":
        FULL.proof_receipt()
        print("Verified original proof and compiled the exact-resume worker", flush=True)
    elif action == "activate":
        activate()
    elif action == "watch":
        FULL.watch()
        FULL.BATCH = fold.TRAIN_BATCH
        fold.submit_evaluation()
    elif action == "train":
        fold.bind_loader()
        start = int(sys.argv[2])
        if start == RESUME:
            receipt = read(ACTIVATION)
            if validate_resume(checked())["resume_sha256"] != receipt["resume_sha256"]:
                raise ValueError("Optimizer resume changed since re-admission")
        FULL.train(start)
    else:
        raise ValueError("Expected check, activate, watch or train")


if __name__ == "__main__":
    if not os.environ.get("SLURM_JOB_ID", "").isdecimal():
        raise ValueError("Use allocated ARC compute")
    main()
