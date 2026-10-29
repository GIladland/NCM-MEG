# Temporal MEG soft-prefix arm through epoch 50

Registration date: 2026-10-29. Evidence class:
`HISTORICALLY_EXPOSED_WARM_START_ARCHITECTURE_DIAGNOSTIC`.

## Question and single model change

Does feeding mask-aware temporal MEG tokens through NCM's existing soft-prefix
interface improve literal content generation relative to the registered
temporal cross-attention arm?

The arm uses the same source sequence, true-length mask, 32 learned resampler
queries, two 256-dimensional resampler layers, seed, sealed model-weight warm
start, data, losses, optimizer rates, 60,000-update cosine horizon, controls,
and deterministic decoder as NCM-064/NCM-075. The principal change is the
conditioning interface: the resampled temporal tokens are projected to 384-D
NCM latent-prefix tokens and occupy the first 32 positions of the existing
512-position prefix. They are visible to every NCM self-attention block. No
cross-attention adapter is installed. This projection replaces the 768-D
cross-attention memory projection because the native NCM prefix space is 384-D.

The remaining 480 prefix positions are zero-padded and masked. The absent
route uses a dedicated learned 32-token null prefix. Ten-percent condition
dropout substitutes that null prefix during training only. Padding is excluded
from resampling by the inherited true-length mask. Relative sinusoidal position
within the MEG window is permitted; acquisition time, sentence identity and
target length are not.

## Inputs and evidence boundary

The generator receives only the temporal representation produced from raw MEG,
or one of the registered negative controls. Exact text-derived ADA, retrieved
ADA, target text, target VQ codes, target length, sentence identifiers and
retrieved sentences are prohibited generation inputs. Target codes and semantic
ADA are teacher-forced training labels only. The VQ text model, codebooks and
tokenizer stay frozen. All conformer, base NCM and new temporal-prefix
parameters train.

The 11,315 training rows and the already development-exposed 400-row historical
panel are reused through the NCM-060 eligibility and lineage audit. The exact
94-row Sherlock1 sessions11/12 slice is reported from the same generation pass.
No prospective test or old confirmation panel is opened. The 400 rows are
observation-only and cannot alter the fixed 50-epoch duration or recipe.

## Stage gates and initialization

NCM-091 is a two-update technical smoke. NCM-092 is an independent four-row,
5,000-update fitted gate requiring matched strict F1 at least .80 and a margin
of at least .50 over every registered control. NCM-093 is an independent
32-row, 10,000-update fitted gate requiring matched strict F1 at least .50 and
a margin of at least .25. Failure stops the dependent chain.

NCM-094 starts independently from the same sealed NCM-055 epoch14/update19810
model weights with a fresh optimizer and freshly initialized prefix resampler.
No fitted capacity weight is promoted. It runs exactly 50 complete epochs
(70,750 optimizer updates), without early stopping or outcome-dependent recipe
changes. The schedule is split at epochs 5,10,15,20,25,30,35,40,45,50; each
segment resumes complete atomic model, optimizer, scheduler, RNG, row-order and
cursor state. Updates beyond 60,000 use the preregistered 0.1 learning-rate
floor. Infrastructure interruption is incomplete work, not a result.

## Controls, metrics and reporting

All stages preserve matched, within-recording circular, seed-82 within-recording
shuffled, absent, training-mean-prefix and deterministic training-frequency
conditions. Selection endpoint remains row-macro `core_lexical_v1` strict
content-word F1 relative to the strongest registered control. Report exact
nonzero-content row count/rate, strict precision/recall, all-word F1, WER,
teacher-forced validation code loss, per-recording operands, uncertainty,
diversity, repetition and complete strings after every full epoch.

The fixed epoch-50 endpoint and the full trajectory are reported. Descriptive
best epochs do not become formal selections. The standard 400-row deterministic
good/median/bad presentation rule applies. Results may be compared descriptively
with NCM-064/NCM-075, but this warm-start exposed-development campaign is not a
formal Stage-3 pass and cannot authorize final-test access.

All jobs use standard QoS. Priority QoS is prohibited by the user's standing
instruction.
