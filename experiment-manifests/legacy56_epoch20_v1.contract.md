# NCM-034: user-authorized continuation to 20 total epochs

Request: "ok, shall we see where are after 20 epochs? expedite if needed?"

Continue the completed NCM-033 epoch-one transformer arm from its immutable
`resume.pt`, including all models, AdamW, Python/NumPy/CPU/CUDA RNG, sampler,
and cursor. Start at epoch 1/update 4,076 and finish at epoch 20/update 81,520:
19 additional epochs, not 20 additional epochs. No fresh bridge, optimizer
reset, capacity-fitted initialization, or checkpoint chosen using these new
development outcomes. Preserve NCM-033 and its negative endpoint unchanged.

The sole scientific change is extending optimization to a fixed epoch-20
endpoint. The user-requested exploratory exception to the pending 32-row gate
continues for NCM-034 only. This is still shorter than the main optimization
gate and remains LEGACY_EXPOSURE_AFFECTED_DIAGNOSTIC evidence. Every protected
panel remains closed. This run cannot advance a formal stage or authorize test
access, regardless of its scores.

Use the identical NCM-020 predicted-MEG pack: all 32,602 training rows and all
3,403 development rows. Preserve split fingerprints, eligibility, normalization,
recording groups, text exclusions, seeds, parameter groups, optimizer values,
greedy decoding, and the pinned strict metric. Bridge and NCM transformer are
trainable; VQ text model/codebooks, tokenizer, and MEG encoder remain frozen.

Evaluate all rows under matched, within-recording circular, seeded within-
recording shuffled, absent, training-mean, and frequency-prior conditions at
total epochs 5, 10, 15, and 20. Save every condition, output, control map, and
secondary/per-recording score. Epoch 20 is the fixed primary endpoint; earlier
scores are descriptive and cannot select a replacement endpoint or alter the
remaining training. The primary margin is matched strict macro F1 minus the
maximum of all registered controls. Final greedy checkpoint replay is required.

Operational acceleration: complete resume checkpoints every 500 updates and
every completed epoch, with model snapshots at all four scoring epochs. Use a
compatible GPU with at least 40 GB, unchanged precision and microbatch 8. Model
and parent-checkpoint staging may use node-local scratch after hash checks.
Record allocation hardware; full-state continuation does not imply bitwise
equivalence across GPU architectures. Never change AMP, batch, LR, controls,
selection, or total updates to accelerate.

Use at most four 12-hour scientific allocations (48 allocated hours), all
sharing manifest and W&B identity. A lightweight after-any recovery job may
submit the next allocation only for TIMEOUT, NODE_FAIL, or PREEMPTED and only
when an atomic full-state checkpoint exists and the scientific endpoint is
absent. It must not retry model/science failures or extend epoch 20. Original
jobs, logs, records, and failed controls are preserved. Exhaustion is INCOMPLETE.

Before launch, verify NCM-033's completion marker, registered budget completion,
identical greedy replay, parent-manifest hash, and finalized checkpoint hash.
Repeat preflight at each job start. The new experiment has its own manifest,
artifact root, and W&B run; subsequent operational resumes retain that identity.

Artifact root: /data/engs-pnpl/glandau/BrainNCM/artifacts/NCM-034.
W&B project Principled_BrainNCM; group legacy56_epoch20_v1;
run ID ncm034-legacy56-epoch20-s82.
