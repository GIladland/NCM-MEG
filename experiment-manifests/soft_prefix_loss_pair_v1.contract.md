# Prepared direct soft-prefix loss comparisons

Prepared November 1, 2026 at the user's request to prepare the next runs.
Preparation is local; no submission, transfer, additional GPU lane, or test
evaluation is performed by the preparation command.

NCM-128--131 repeat independent smoke/capacity4/capacity32/full stages for
Sherlock soft-prefix likelihood margin. NCM-132--135 repeat those stages for
the same margin plus the existing strict-content-word presence auxiliary loss.
The paired question is the incremental effect of content supervision given
the identical margin recipe. Compare also to NCM-124 content-only and the
direct baseline. The older temporal-margin NCM-099/126 has different
architecture/initialization and is descriptive context, not a paired control.

Both arms use the same original 11,315 Sherlock training rows and NCM-046
audited capacity selections. Each stage independently initializes a fresh
seed82 conformer, NCM-034 epoch20 bridge and next-concept transformer, and
frozen VQ/tokenizer. Never promote capacity weights. Every common scientific
setting is inherited from NCM-121--124: optimizer, rate schedule, batches,
10% condition dropout, semantic cosine/contrastive terms, data and masks.

Margin weight is .20 and the target NLL gap is .20. On each training batch,
select non-dropped rows; if at least two remain, roll their MEG prefixes by
one position and keep teacher-forced inputs and labels at the original rows.
Decode positive and negative training branches with NCM dropout disabled in
both, retaining autograd, so dropout noise does not supply the margin. The
ordinary code CE keeps the original train-mode forward. Margin is mean
relu(.20 + correct-condition row-mean NLL - shifted-condition row-mean NLL).
Both branches receive gradients; zero/one active row gives differentiable zero.
This train-batch derangement is a training loss only. Evaluation retains the
fixed within-recording circular/shuffled controls with the original maps.

The combined arm adds .20 balanced strict-word presence supervision through
the existing training-only 384-to-4454 head. Vocabulary and binary labels come
only from original training text; minimum document frequency2, head seed10082.
The margin-only arm freezes the unused head and omits it from the optimizer.
The head initialization uses a private generator, preserving common model and
sampler initialization. Extra loss forwards can diverge training RNG from old
recipes; the paired new arms use the same margin forwards. No causal claim is
made against the older temporal-margin trajectory.

Gates: two train-only smoke updates with finite nonzero gradients and identical
all-condition checkpoint replay; independent 4-row5000 updates with F1>=.80
and strongest-control margin>=.50; independent32-row10000 updates with F1>=.50
and margin>=.25. Smoke and both fitted gates must complete before full work.
Full training is exactly60000 updates, segments of5000, every complete epoch
on the exposed400 and exact94 subset. This is exploratory development, not
formal Stage3. Fixed endpoint, no outcome-driven stopping or budget changes.

Select fitted gates at their fixed endpoints. Full primary comparison is
generated core_lexical_v1 strict F1 minus strongest of circular, shuffled,
absent, mean-prediction and fixed frequency prior at60000. Preserve complete
trajectories and all controls. Also report the direct epoch44 challenge:
F1>.015223861442396916, >=25 hit rows, >=29 overlap tokens, >=17 distinct hit
words, unique fraction>=.625, effective modes>=168.187197432887,
top-output fraction<=.0725 and adjacent repetition<=.4125. A partial win on
one operand is not an overall win. WER stays secondary. Preserve all negative
results and deterministic generation examples under the standing convention.

One W&B identity per arm across smoke/gates/full/resumes:
ncm131-soft-prefix-margin-s82 and ncm135-soft-prefix-margin-content-s82,
project Principled_BrainNCM, group ncm095-unified-validation-trajectories.
Only gate summaries precede full validation400/validation94 epoch trajectories.

All conformer/bridge/NCM parameters train; the combined auxiliary head trains;
VQ/tokenizer/codebooks remain frozen. Generation receives MEG predictions or
registered controls only. Target words, ADA and VQ codes remain labels/scorer
inputs. No MOTH validation/test, old confirmation, or prospective test opens.

Future scheduling must remain standard QoS, exclude htc-g010 and preserve
the four-lane cap and every existing active writer. Suggested allocations:
smoke30min, capacity4/32 up to12h with exact recovery after infrastructure
interruption, full5k segments6h. A capacity scientific failure stops the arm.
The future submission workflow must register and validate all actual job IDs
and dependencies before release. The read-only planning helper prints the
proposed graph and cannot submit jobs.
