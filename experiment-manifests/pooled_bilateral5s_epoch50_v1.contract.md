# Pooled cross-attention with bilateral five-second MEG context

The user requests a pooled-MEG run with five additional seconds before and
after the registered short-sentence crop, a 60,000-update cosine horizon, and
a hard maximum of 50 complete epochs. All work uses standard QoS; priority QoS
is prohibited. This is a historically exposed exploratory diagnostic and does
not open a prospective final test.

The adjacent ELF record is evidence only. PBD-017 defined the requested crop:
5.5 total pre-sentence seconds and 6.0 total extra tail seconds, which adds
exactly five seconds to each side of the existing crop and pads to 23 seconds
at 250 Hz (5,750 samples). Its audit reports no boundary clipping and unchanged
row order, targets, normalization, or split. Historical results do not establish
a robust gain: PBD-017 remained incomplete, and later five-second prefix/suffix
arms did not improve PBD-026. Reuse only the immutable audited raw crop metadata
and canonical H5 signal paths, explicitly hash-bound below. Do not reuse an ELF
checkpoint, fitted prediction, target-derived representation, or selection.

The model recipe is the registered NCM-067 pooled comparator: the conformer's
single attention-pooled 192-dimensional state passes through the same 32-token,
two-layer resampler and gated NCM cross-attention adapters after blocks3/6/9/12.
Generation receives only that pooled MEG condition or a registered control.
The VQ text autoencoder, codebooks, and tokenizer stay frozen. Exact ADA, target
codes/text/length, retrieval, recording identity, and acquisition timestamps
never enter free generation. Diagnostic generation explicitly places every
component in eval mode, so NCM dropout is disabled.

The only model/data principal change relative to the fixed two-epoch NCM-067
comparison is the MEG crop. NCM-077 audits and materializes a BrainNCM-owned
view of the immutable raw bilateral asset. NCM-078 repeats the two-update smoke;
NCM-079 and NCM-080 independently repeat the 4-row/5,000-update and
32-row/10,000-update fitted gates from the same sealed NCM-055 epoch14 weights.
Capacity-fitted weights are never promoted. NCM-081 independently restarts from
the same sealed weights with a fresh optimizer and runs exactly two complete
epochs, permitting a fixed-budget comparison with NCM-067.

Only after NCM-081 completes does NCM-082 register its exact resume/model/
optimizer/scheduler/RNG/order/cursor hashes and continue that same state through
epoch50. This second run's sole principal change is duration. Its cosine
schedule retains the originally registered 60,000-update horizon and 0.1 floor;
epoch50 is update70,750, so updates60,001-70,750 remain at the schedule floor.
There is no outcome-dependent early stop or extension beyond epoch50.

Evaluate all400 development-exposed rows after every complete epoch and derive
the exact94-row Sherlock1 sessions11/12 subset from the same generation pass.
Preserve matched, within-recording circular, fixed seed82 shuffled, absent,
training-mean, and frequency-prior controls; strict content metrics, WER,
all-word F1, hit counts, collapse diagnostics, per-recording operands, complete
generations, and fixed good/median/bad examples are mandatory.

Model selection must satisfy the user's permutation-sensitivity requirement
without weakening the binding strongest-control rule. A checkpoint is eligible
only if matched strict F1 exceeds both circular and shuffled strict F1. Among
eligible checkpoints, select the greatest matched-minus-strongest-registered-
control margin; break ties by matched strict F1 and then earliest epoch. Report
matched-minus-circular and matched-minus-shuffled separately. Frequency, absent,
and mean controls remain in the strongest-control margin and cannot be ignored.
If no checkpoint has positive uplift over both permutation controls, report no
eligible checkpoint. This exposed pilot cannot establish a formal Stage3 pass.

The fixed fitted gates remain matched strict F1/margin .80/+.50 and .50/+.25.
Every optimizer-bearing stage uses seed82, batch8, AdamW, weight decay.01,
gradient clipping1, no AMP, conformer/NCM/conditioning learning rates
1e-4/1e-6/3e-4, code CE +3 cosine +2 semantic contrastive loss, and 10%
training-only condition dropout. Greedy decoding, CFG off, one output per row,
and no reranker remain fixed. Scheduler segmentation is infrastructure only;
failures stop the chain and require exact resume.
