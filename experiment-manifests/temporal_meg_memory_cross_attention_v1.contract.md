# Temporal MEG memory versus pooled-memory cross-attention pilot

The user requests a couple of epochs testing temporal MEG memory on the current
raw-MEG 60k lineage. NCM-055 and its saturation continuation remain unchanged.
These new arms are warm-start architecture pilots, not exact continuations:
they initialize encoder and NCM model weights from one latest atomic training
checkpoint, chosen without using diagnostic outcomes, and use fresh optimizers.
All fitted gates and the two-epoch pilots independently restart from this same
sealed snapshot; fitted-capacity weights are never promoted.

The sealed NCM-055 snapshot is update19810, completed epoch14, SHA-256
`7b778f6eca7e16c4cde7f19779238241538aa2c4370e1b9e634bf5e5359febac`.
Its source manifest is
`f95208ba1f6991f5b8d85adb18881308ea36b65205bdd3cce0433bd0f2fbc06d`.
The original checkpoint remains untouched. Metadata is inspected without
executing pickle instructions on the login node; full tensor/state loading and
identity checks occur in the allocated GPU process before any optimizer update.

The conditioning route replaces the row-specific semantic MLP prefix with
cross-attention to MEG memory. A shared, learned null prefix preserves the
original 512-position NCM layout (16 active positions) for all conditions.
The VQ text decoder, codebooks, tokenizer and nine-level schedule remain frozen.
The auxiliary original semantic output is used for training losses only.

The temporal arm observes the existing three-layer conformer's 192-dimensional
sequence immediately before attention pooling, carrying the original true-length
mask. A two-layer, 256-wide learned-query resampler produces32 memory tokens
and projects them to768 dimensions. Fixed within-window positional encoding
uses no acquisition timestamp, recording identity, target text or target length.
New eight-head gated cross-attention follows NCM blocks3/6/9/12, with shared
weights across all nine code levels and scalar gates initialized to.01.
All new attention dropout is zero. The pooled comparator uses the same exact
architecture, initialization and parameter count but feeds the conformer's
single192-dimensional attention-pooled state into the resampler. Thus the
principal paired change is temporal sequence versus pooled input memory.

All conformer and NCM parameters remain trainable. New resampler, memory/null
parameters and cross-attention adapters train at3e-4; conformer/NCM rates are
1e-4/1e-6. Both arms use the same fresh AdamW, weight decay.01, clipping1,
batch8, no AMP, seed82 and a fresh shared cosine schedule with horizon60000
and minimum ratio.1. Retain the original code CE +3*cosine +2*semantic
contrastive auxiliary losses. Exact ADA and VQ codes are labels only; they
never enter free generation. Greedy decoding, CFG off, no reranking.

NCM-060 audits source hashes, the11,315/400 recording separation and deterministic
train-only narrative capacity panels. Capacity sampling requires at least10
words,3 strict content words, a fixed finite/modal verb inventory and exclusion
of registered chapter/title prefixes. Seed82 hashing selects16 recordings with
two unique eligible sentences per recording; the first two pairs form the four
rows. Preserve actual selected IDs/hashes and source order. No validation
generation occurs at this audit or the smoke/capacity stages.

NCM-061 performs two train-only updates for each arm, checking finite nonzero
gradients in conformer/NCM/conditioning and all four cross-attention adapters,
all nine query/label levels, registered control routes, and identical free
generation after checkpoint reload. NCM-062/063/064 are temporal four-row5000
updates,32-row10000 updates, and two-epoch pilot. NCM-065/066/067 are the same
pooled arm stages. Fixed fitted endpoints must meet the unchanged .80/+.50 and
.50/+.25 matched-F1/strongest-control-margin gates. Failed gates stop their arm.

Each full pilot runs exactly two additional complete epochs (2830 updates) on
the11,315 training rows from its warm start. Generate all400 historical rows
after each epoch, preserving the94 Sherlock1 sessions11/12 subset from the same
pass. Preserve matched, within-recording circular, seed82 shuffled, absent,
training-mean memory, and training-frequency lexical controls. The null memory
is trained through10% condition dropout. The mean memory is computed only from
the current training predictions, streaming over the training set. All outputs,
strict precision/recall/F1, strongest-control margin, recording scores, WER,
all-word F1, bootstrap intervals and collapse metrics remain available. Restore
Python/NumPy/CPU/CUDA RNG after diagnostics. Checkpoint model/optimizer/scheduler,
all RNG, epoch/order/cursor and history for exact interruption recovery.

NCM-068 compares both prespecified epochs on identical rows, conditions, maps
and initial adapter weights. Primary comparison is temporal minus pooled strict
matched F1 and strongest-control margin, with paired2000-draw row-bootstrap
descriptive intervals and per-recording operands. No best-epoch or seed choice.
These are historically exposed exploratory pilots with a user-requested short
budget, not saturated training or a formal Stage3/generalization pass. No
prospective final test opens and no currently running experiment is replaced.
