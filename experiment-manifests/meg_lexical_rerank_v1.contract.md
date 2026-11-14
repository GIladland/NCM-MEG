# Frozen MEG lexical candidate ranking, November 2, 2026

The user authorizes new experiments to improve literal matches and collapse.
Existing MOTH60k endpoints did not improve the joint direct challenge. The
temporal margin50 endpoint improved collapse while losing literal matches.
These observations do not isolate a universal effect of MOTH or margin: model
interfaces and Sherlock exposure differ. Preserve the current independent
direct soft-prefix margin/content comparison and content-only60k trajectory.

NCM-136 is a reference-free code-likelihood/repetition candidate-ranking control.
NCM-137 adds frozen MEG-predicted strict-word evidence to the identical pool.
The principal paired change is solely the lexical ranking term. Candidate
generation/ranking is also compared descriptively with ordinary greedy from
the identical frozen content-only parent. No model parameter is trained.

Freeze content-only NCM-124 at fixed optimizer updates30000 and60000, chosen
before their ranking outcomes. Both checkpoints are required, independent of
the first result. Do not select a parent epoch, scale, weight or budget from
validation outcomes. Each immutable copy has a runtime seal binding the source
manifest, exact scalar cursor, complete segment/result marker, byte hash and
stopped-writer identity. Original parent optimization and W&B remain unchanged.

Each condition generates exactly four candidates, greedy NCM CFG scales
0,.5,1,2, using the existing level-annealed implementation. Scale0 calls the
original greedy helper. Text decoding remains the original frozen VQ decoder.
Every code sequence is generated from predicted MEG or a registered negative
condition; no target codes/text/ADA, retrieval, reference lengths or labels
enter the candidate builder or ranker. Teacher forcing on generated codes may
score their conditional model likelihood; reference codes are never loaded.

Common score = .25 * mean conditional generated-code log probability minus
adjacent whitespace-token repeat fraction. Lexical score adds the mean of
predicted word logits minus word logits under the training-mean MEG prediction,
over unique strict words in the candidate. Training-vocabulary OOV words earn
zero; duplicates earn no extra lexical reward. All coefficients are fixed1
except the stated .25 code weight. Ties select the earliest scale. No output
is constructed by concatenating the classifier's word list. The original
training-only head becomes an explicitly frozen inference component only in
this new registered arm; original NCM-124 generation is unchanged.

Inherit the completed parent smoke/5000/10000 capacity gates. There is no new
optimization or capacity-weight promotion. Before development generation at
each checkpoint, perform a training-only technical gate on the original32-row
selection: all conditions, finite scores, no trainable parameters, scale0 code
identity with original greedy, and exact candidates/decisions after reloading
the sealed state. A failed implementation gate keeps development closed and
stops the job. It is not a new fitted pass or a formal Stage3 promotion.

Score all400 exposed rows and the exact94 projection under all six conditions.
Circular/shuffled use the registered seed82 within-recording maps, and move
both generated candidate pools and lexical evidence with the assigned MEG.
Absent uses the dedicated null prefix/head prediction. Mean uses only the
training prediction mean. The fixed frequency prior uses training text only.
Keep all candidates, scores, selected indices, complete generations, per-row
strict scores and per-recording operands. Also score the ordinary greedy
candidate as a paired within-checkpoint reference. No oracle candidate choice.

Primary endpoint at60000 is generated strict content F1 minus the strongest
registered control. The30000 result is a fixed intermediate diagnostic. The
direct challenge additionally needs F1>.015223861442396916, rows>=25,
tokens>=29, types>=17, unique outputs>=250, effective modes>=168.187197432887,
top-output fraction<=.0725, repetitive-row fraction<=.4125 and no more empty
outputs. WER is secondary. Report both checkpoints and every negative result.

One W&B entry per arm: ncm136-code-repeat-rank-s82 and
ncm137-meg-lexical-rank-s82. Full canonical validation400/validation94 metrics
are logged only after the entire checkpoint panel finishes, using the explicit
checkpoint_update axis30000/60000. These are frozen decoding snapshots, not
completed training epochs. Gate summaries stay compact. Parent training keeps
its original every-complete-epoch trajectory and stable identity. No duplicate
smoke entries and no metric/weight/scale sweep.

One shared GPU job computes the paired arms at each checkpoint. The30k job
uses the content lane between its completed30k snapshot and35k continuation.
The35k job retains afterok the original30k training endpoint and its snapshot,
and waits afterany the new diagnostic, so a negative diagnostic cannot strand
the unrelated content training. The60k job replaces the content lane after
its complete endpoint and snapshot. Preserve at most
four campaign GPU allocations, standard QoS and exclusion of htc-g010.
Snapshot CPU jobs briefly gate the next writer only until the immutable copy
is sealed. No protected MOTH validation/test, old confirmation or final test
is opened. This is development evidence only.
