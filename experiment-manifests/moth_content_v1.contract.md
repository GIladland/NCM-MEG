# Natural MOTH interleaving with content supervision, November 2, 2026

The user recognizes NCM-137 at30k as one of the strongest development candidates
and explicitly asks for further training and MOTH interleaving. Preserve the
existing NCM-124 fixed60k continuation and NCM-136/137 fixed60k decoding; do not
extend or tune their budgets from the intermediate result. Mark30k as a promising
development candidate, without claiming a joint direct or formal scientific win.

NCM-151--154 repeat independent smoke/capacity4/capacity32/full training with the
NCM-124 .20 balanced strict-word auxiliary loss. The sole principal change from
that parent is natural interleaving of all audited11315 Sherlock training rows
with2652 clean MOTH training rows. Use the original NCM-108 mixed selections,
existing training-only domain normalization, seed82+epoch permutation without
replacement and no50/50 weighting. No indicator is added. Keep the same frozen
4454-word Sherlock training vocabulary and private seed10082 head, optimizer,
semantic losses, batch8 and model trainable/frozen groups. MOTH words outside
that vocabulary receive no lexical label/reward. Frequency and prediction-mean
controls derive from this declared mixed training population; the fixed direct
reference remains unchanged. Dataset size changes Sherlock exposure per update,
so this is a natural-union pilot rather than an equal-Sherlock-dose causal test.

Each stage independently initializes a fresh conformer and fixed NCM-034epoch20
bridge/NCM/VQ state. No fitted capacity weights or30k validation-selected state
initializes the new full run. Gates retain2-update finite-gradient/all-condition
exact replay, capacity4 full5000 F1>=.80 and strongest-control margin>=.50, then
capacity32 full10000 F1>=.50 and margin>=.25. Negative scientific gates stop
the arm and retain every failed condition. Full training is fixed60000 updates,
5000-update exact-resume segments, every complete epoch on the same400 exposed
development rows plus exact94. Code/word/ADA targets are training labels only.
Free generation receives MEG predictions or registered controls, never labels,
target codes, exact ADA, retrieved text, target lengths or validation prompts.

NCM-155/156 apply the exact NCM-136/137 paired code/repetition and lexical
ranking rules at fixed mixed-parent updates30000 and60000. Freeze all parameters,
four CFG candidates0/.5/1/2, coefficients and tie rule. Both evaluations remain
required irrespective of30k results. The only change to that decoding recipe is
the newly registered parent and its mixed training prediction mean/frequency
prior. Training-only32-row all-condition candidate/code/decision reload replay
must pass before constructing any development loader. Mean prediction includes
all mixed training MEG; no target embedding array is loaded by the ranker.

Strict content F1 relative to strongest control remains the principal endpoint;
preserve hit rows/tokens/types, WER, all collapse operands,400/94 controls and
deterministic good/medium/bad examples. BERTScore is secondary and cannot alter
training, weights, scales, gates, budget or endpoint. All intermediate evidence
is exposed-development and outcome-aware exploratory work. MOTH validation110,
test26, old confirmation and prospective final tests stay closed.

One W&B identity per scientific arm across stages/resumes: ncm154-moth-content-word-s82,
ncm155-moth-content-code-rank-s82 and ncm156-moth-content-lexical-rank-s82.
Training logs complete-epoch canonical validation400/94 metrics; decoding uses
checkpoint_update30000/60000. Gates publish compact summaries only. No separate
smoke entries or new semantic-scoring run is created.

Preserve four campaign GPUs, standard QoS and htc-g010 exclusion. The mixed arm
replaces the idle context lane; pending CFG/suffix wait for that lane's complete
registered jobs. Existing margin lanes are untouched. To prioritize the user's
further-training request, after any currently running decoder capacity4 completes,
pending content50k/55k/60k and its fixed ranking run proceed consecutively; pending
decoder gates follow the completed content/ranking boundary. This changes only
pacing, not any scientific afterok prerequisite or live writer. Register all jobs
held, install the graph and bounded monitoring/exact recovery, then release.
On scientific/implementation failure cancel only unstarted successors of this
mixed arm; CFG's afterany barrier includes every mixed allocation, so it cannot
start while a failed gate still owns a GPU. Exact infrastructure retry keeps
afterok edges and full optimizer/RNG/sampler/cursor state, with a bounded ledger.
