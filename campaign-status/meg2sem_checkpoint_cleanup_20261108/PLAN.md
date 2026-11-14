# MEG2SEM checkpoint cleanup plan — 2026-11-08

Status: **cleanup completed at 2026-11-08T20:05:50Z**.

The user authorized the exact 7,587-path review ledger. All paths were
revalidated against inode, byte size and nanosecond mtime; active jobs and
downstream references were rechecked; then only those exact paths were
unlinked. The 684 protected checkpoints were verified unchanged afterward.
See `deletion_receipt.json` and `deletion_journal.jsonl`.

## Inventory

- Root: `/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM`
- 8,271 physical checkpoint files in 351 groups
- 1,529.355 GiB total
- 684 files / 128.602 GiB conservatively protected
- 7,587 files / 1,400.752 GiB marked `REVIEW_DELETE_CANDIDATE`
- Full immutable-input inventory: `inventory.json` (SHA-256 `d2c8ac1192a00f3e07d6df5f5079fd78fd00378ccfd7f45457b418452c433fcb`)

The large accumulation is in `wandb/<run>/checkpoints`: many runs retained every epoch, including two 200-checkpoint runs of 49.60 GiB each. The separate top-level `checkpoints/` directory is only 15.87 GiB.

## Protected set

For every run, retain:

1. every exact checkpoint path cited by BrainNCM or the adjacent ELF records;
2. the best filename-encoded value for every recognized monitored metric;
3. the latest epoch/update checkpoint;
4. `last.ckpt` when present, until the run is confirmed terminal;
5. configs, W&B history, logs, result tables, split/provenance records, and negative-result records (these are outside the checkpoint-delete set).

Three exact downstream references inside the MEG2SEM tree are locked:

- `wandb/56xy56zr/checkpoints/ctrl_nohard_seed49-epoch=152-val_loss=15.24.ckpt`
- `wandb/xze94h9t/checkpoints/tang_themoth_apples_exact384_textmid_seg10s_brainmagick_avg_residual_queue_seed63_v3-epoch=13-val_nDCG_epoch=0.2326.ckpt`
- `wandb/qc4wyals/checkpoints/tang_cosine0831_ada_clip_drop03init_cos2_aux80_bank512_s82-epoch=48-val_nDCG_epoch=0.4828.ckpt`

The scan also found 34 existing externally referenced checkpoints under `elf-runs`; they are outside the cleanup root and are explicitly excluded. This includes PBD-038 epoch 24 and the retained PBD-001/PBD-026 alternatives.

NCM-055 `resume.pt`, the direct raw-MEG fixed-60k Sherlock control, was restored from the pre-cleanup ARC snapshot and verified against its original SHA-256. See `ncm055_restore_receipt.json`.

## Before any deletion

1. Freeze the protected-set path, size, mtime, inode, and SHA-256 ledger.
2. Recheck Slurm for active jobs and reject any candidate referenced by a job, resume command, or current manifest.
3. Resolve every unrecognized metric direction manually.
4. For each terminal run, replay-load the retained metric-best and latest checkpoint before removing intermediates.
5. Delete in small run-level batches, verify freed physical bytes, and write a receipt listing every removed path. Never delete results, logs, configs, manifests, generations, controls, or failed-run evidence.

Completed result: 7,587 files / 1,400.752 logical GiB removed. Immediate
physical free-space gain was 283.184 GiB (79.020 to 362.204 GiB); filesystem
snapshots retain some deleted blocks until snapshot expiry.
