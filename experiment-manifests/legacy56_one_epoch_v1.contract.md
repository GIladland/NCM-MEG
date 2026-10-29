# User-requested one-epoch legacy56 pilot — 2026-10-26

Authorization: "ok, can you please expedite even one epoch of training on 32k
and testing on holdout? (predicted meg)"

NCM-033 is a separate exploratory branch. This explicit request authorizes a
single full-data epoch before the pending 32-row gate and replaces the usual
30–60 epoch completion budget for this run only. It does not alter NCM-020–032,
their prerequisites, fitted checkpoints, or thresholds. No later gate is passed
by this pilot, irrespective of the observed score.

Train the fresh ADA bridge and released XSum NCM transformer; freeze the entire
VQ text model, codebooks, pre-tokenizer, and retained epoch-152 MEG encoder.
Initialize from the released XSum pair and a fresh seed-82 bridge, with no
capacity-fitted weights. Preserve the existing transformer-arm optimizer,
microbatch 8, greedy decoding, and all nine code levels.

Use the NCM-020 audited predicted-only pack: all 32,602 eligible training rows
for exactly one epoch (4,076 optimizer updates), then all 3,403 development
rows. "Holdout" in the request is implemented as this existing NCM development
split: eight complete recordings omitted from NCM training but fitted by the
legacy MEG encoder. This is LEGACY_EXPOSURE_AFFECTED_DIAGNOSTIC evidence, not a
final test or independent held-MEG result. Sherlock1 sessions11/12, Sherlock9,
and every protected panel stay closed. No new raw-MEG export is needed.

Generation receives MEG-predicted ADA or a registered control only. Training
text supplies teacher-forced labels; development targets are scorer-only.
Never condition generation on target codes, target text, exact ADA, retrieved
sentences, or target length.

Require the completed export, NCM-025 smoke, and NCM-026 fitted four-row pass,
all with immutable hashes. Register and validate before submission and at job
start, including the explicit user exception, fixed budget, complete split,
excluded recordings, controls, frozen/trainable groups, and source hashes.

Score matched, within-recording circular, seeded within-recording shuffled,
absent, training-mean prediction, and training-frequency prior. Primary endpoint
is epoch-one row-macro core_lexical_v1 strict content-word F1 minus the maximum
of every control. Preserve every condition, output, per-recording score, and
secondary metric. There is one fixed endpoint and no checkpoint selection.
Any point-signal label is descriptive; there is no formal Stage 3 pass, seed
selection, automatic continuation, or test access.

Save complete model, optimizer, RNG, order, batch cursor, and completed-epoch
state every 100 updates and at evaluation. Resume interruptions with the same
manifest and W&B ID. Retain selected, last, and resume states and verify greedy
checkpoint replay. A completed one-epoch run remains INCOMPLETE relative to the
main optimization gate; separately report registered_budget_complete=true.

W&B project: Principled_BrainNCM; group: legacy56_one_epoch_v1;
run ID: ncm033-legacy56-one-epoch-s82.
Artifact root: /data/engs-pnpl/glandau/BrainNCM/artifacts/NCM-033.
