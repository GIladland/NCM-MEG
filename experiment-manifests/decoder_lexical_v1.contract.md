# Decoder-connected lexical supervision, November 2, 2026

The user authorizes deciding and executing the next experiments toward strict
content matches and non-collapse. Across saved runs, escaping shared modes often
does not recover words. Frozen lexical candidate ranking at content30k improves
strict F1 over its own greedy parent but recovers no content on the fixed71
direct-error rows. These are development observations, not a scientific pass.

NCM-141 audits actual training generation from the frozen direct50 and content30k
states on512 outcome-independent original training rows, at least2 per recording.
It constructs no development/test loader, uses all six controls, requires exact
32-row checkpoint replay and reports code-label NLL separately from free text.
This localizes fitting versus generalization; it never promotes fitted evidence.

NCM-142--145 repeat smoke,4-row5000,32-row10000 and fixed full60000 training with
strict-word supervision moved from pre-NCM prefix features to the mean of the4
first-level NCM query hidden states at its final layer norm (width768). The
principal change versus content-only NCM-124 is the supervision site and its
necessary head width: lexical gradients now reach the NCM transformer as well
as the MEG conformer and bridge. The classifier head remains training-only.

NCM-146--149 repeat exactly the same recipe while freezing every NCM weight and
removing it from the optimizer. Both arms keep the same NCM train-mode dropout
during optimization and deterministic eval-mode generation, isolating trainable
weights rather than also changing dropout. The paired question is whether
decoder adaptation harms content/generalization. The conformer, bridge and word
head train in both arms; VQ encoder/decoder, codebooks and tokenizer stay frozen.

Use the original11315 Sherlock training rows, frozen training-only4454-word
vocabulary, .20 balanced presence loss, semantic losses, AdamW rates, seed82,
condition dropout, all9 code levels and original deterministic controls. Every
stage independently restarts with a fresh conformer, fixed NCM-034 epoch20
bridge/NCM/VQ state and private seed10082 word-head initialization. No fitted
capacity checkpoint, validation row ID or mined validation output is promoted.
No MOTH expansion or discretionary weight/scale sweep is added.

The first-level features are target-free even in a teacher-forced training pass:
their inputs must exactly equal learned queries, prefix positions cannot attend
to target positions, and level0 cannot attend to higher-level inputs. Every
stage verifies the masks and perturbs all later teacher inputs, requiring the
word features to remain equal within1e-6. Verify lexical-only gradients reach
each intended trainable group before the first update. Missing/forbidden paths
stop the implementation. Hooks are temporary and never run in generation.
Teacher-forced code/word/ADA targets remain training labels only. Free generation
uses MEG predictions or the registered controls, with ordinary greedy decoding.

Technical smoke is2 updates, finite nonzero group gradients and identical
all-condition checkpoint replay. Independent fitted gates remain5000 updates
with F1>=.80 and strongest-control margin>=.50, then10000 updates with F1>=.50
and margin>=.25. A failed gate stops its arm. Full work restarts independently
and runs60000 updates in5000-update exact-resume segments. Preserve all400
development rows, exact94 slice, all conditions and complete-epoch trajectories.
The60000 strongest-control strict F1 endpoint remains primary; the direct44
content/count/collapse challenge and persistent-row rescue remain diagnostics.
More unique wrong text, WER or fitted scores alone cannot qualify as success.

One W&B entry per arm across gates/resumes: ncm145-decoder-word-supervision-s82
and ncm149-frozen-decoder-word-supervision-s82. Compact gate summaries precede
canonical complete-epoch validation400/validation94 metrics. Current content,
margin and margin/content writers retain their recipes and exact state.

Scheduling preserves four campaign GPUs and standard QoS, excluding htc-g010.
The training probe and two smokes use the idle fourth lane before pending CFG;
CFG retains its H100 replay prerequisite and then the existing suffix chain.
New fitted stages alternate with already registered content35k--60k segments
in that one lane; new full arms then share the released content lane. Scientific
prerequisites stay afterok with runtime marker checks. Optional pacing also uses
afterok for infrastructure safety; only a recorded scientific/implementation
stop cancels that arm's pending successors and changes its outgoing pacing
edges to afterany, preserving unrelated experiments. Exact infrastructure
recovery rewires both scientific and pacing successors before release.

No protected MOTH validation/test, old confirmation or prospective final test
is accessed. All observations are development-exposed exploratory evidence.
