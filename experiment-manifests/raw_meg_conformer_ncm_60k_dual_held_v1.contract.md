# Raw-MEG Conformer → bridge → NCM, dual held-development trajectories

## Fixed scientific lineage

NCM-055 preserves the NCM-054/NCM-051 raw-MEG scientific recipe: 11,315
training-only rows, fresh seed-82 PBD-038 conformer architecture, the fixed
NCM-034 epoch-20 bridge and complete next-concept transformer initialization,
and a frozen VQ text autoencoder, codebooks, and tokenizer. The conformer,
bridge, and complete NCM transformer are trainable for exactly 60,000 optimizer
updates. Optimizer, loss, controls, seeds, decoding, and 20k/40k/60k exact-state
scheduler segmentation are unchanged.

Generation receives only conformer predictions from raw MEG or a registered
control route. Target ADA and target VQ codes are auxiliary and teacher-forced
training labels and scorer inputs; they never enter free generation.

## Prespecified historical development panels

The source asset's full training-excluded historical development split has 400
rows in exactly three complete recording groups:

- Sherlock1 session 11: 55 rows.
- Sherlock1 session 12: 39 rows.
- Sherlock8 session 6: 306 rows.

The first two groups form the fixed 94-row legacy-comparison subset. All 94
`(session, target text)` keys map uniquely into the 425-row legacy sessions11/12
panel. Cross-model comparisons restrict legacy outputs to those identical 94
keys. The 400-row and 94-row scores are always labeled separately and are never
compared as if they used the same population.

All 400 rows are historically development-exposed through prior architecture,
preprocessing, or model-selection work. They are diagnostic validation data,
not a prospective or untouched final test. No protected panel is opened.
The preregistration audit finds zero normalized exact sentence overlaps with
training and 24 rows sharing at least one normalized five-gram with training
(2/1/21 in Sherlock1 session11/session12/Sherlock8 session6). Preserve all 400
rows and the overlap audit; never filter rows after generation outcomes.

## Evaluation schedule and controls

After every complete training epoch and at update 60,000, generate the full
400-row panel once with matched, within-recording circular, fixed seed-82
within-recording shuffled, absent, training-mean prediction, and training-text
frequency-prior conditions. Preserve complete outputs and report:

1. Full-400 pooled and per-recording strict content-word precision, recall, F1,
   strongest-control margin, paired bootstrap uncertainty, secondary metrics,
   and collapse diagnostics.
2. The same metrics and complete outputs on the prespecified 94-row
   Sherlock1 sessions11/12 subset, sliced from that identical generation pass.

The subset inherits the unchanged within-recording control maps from the full
generation. Evaluation snapshots and restores Python, NumPy, CPU Torch, and
CUDA RNG state. Neither trajectory may select or stop training, change a loss,
hyperparameter, normalization, or calibration, or promote a checkpoint. The
fixed update-60,000 state is the only endpoint.

## Scope replacement

NCM-054 was canceled after preflight and before output-directory creation,
optimizer updates, or held-panel generation when the user requested the full
400-row trajectory in addition to the 94-row subset. NCM-055 restarts from the
same fresh registered initialization. NCM-054 and the earlier NCM-051
infrastructure failure remain preserved in the ledger.
