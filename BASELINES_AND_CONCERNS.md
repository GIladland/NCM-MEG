# Baselines, concerns, and next hypotheses

## Current baseline roles — 14 November 2026

Use **T5 NCM-289/native/seed82/epoch34/update47158** as the frozen comparator
on the current 278 development rows. No NCM replacement has established the
registered joint lexical/control/collapse win on that cohort. Use
**NCM-206/update60000** as the balanced historical NCM “varsity” reference
on the older 400 rows; NCM-237 epoch 16 is the lexical-uplift specialist with
worse sentence collapse. Keep the cohorts and roles separate.

[CURRENT_BASELINE.md](CURRENT_BASELINE.md) is the current baseline index and
links the exact frozen identities and policies. The October decisions below
remain historical records; NCM-069/epoch44 is superseded and has contaminated
fitted ancestry. The ongoing contrastive-only and dual-encoder candidates are
not promoted baselines; their fixed 60-epoch budgets and fitted gates remain.

Mandatory: `NO_MEG_LEAK_POLICY.md`. Historical400 results from NCM-034
descendants are inherited training-contaminated development diagnostics.
NCM-034 training included306/400 reference sentences. A disjoint current split
or a fresh conformer does not erase exposure in inherited bridge/NCM weights.

Snapshot date: 2026-10-29.

## Baseline decision

The working direct raw-MEG baseline is **NCM-069 epoch44**. This follows the
user's explicit development decision after inspecting the deterministic
trajectory. It is not relabeled as a preregistered selection.

| Metric | NCM-069 epoch44 |
| --- | ---: |
| Panel | Exposed historical full400 |
| Matched strict content F1 | .0152239 |
| Rows with nonzero strict overlap | 24/400 = 6.00% |
| Circular / shuffled strict F1 | .0020101 / .0065407 |
| Absent / mean strict F1 | .0033712 / .0115041 |
| Frequency-prior strict F1 | .0413496 |
| Strongest-control margin | -.0261257 |
| Unique-output fraction | .6250 |
| Effective modes | 168.19 |
| Top-1 output fraction | .0725 |
| Adjacent-repeat row fraction | .4125 |
| All-word macro F1 / WER | .08975 / 1.08932 |

Epoch46 has a slightly higher macro strict F1 (.0157148) but only21 hit rows,
unique fraction .5875, effective modes129.78, and top-1 fraction .1325. Epoch44
is therefore the more balanced working baseline for the next registered arm.

The legacy NCM-050 epoch43 result remains a separate incumbent on a different
425-row panel: matched strict F1 .0129322, 32 hit rows, and .9576 unique fraction.
It cannot be compared as if the panels and training budgets were identical.

## User-designated promising lexical-reranking candidate, 2026-11-02

After inspecting all matched/circular/shuffled hit generations, the user marks
NCM-137 at the fixed NCM-124 update30000 snapshot as one of the best current
development candidates. Keep this on the shortlist alongside the working
direct44 reference. It is partway through content-training epoch22, not a new
training run at epoch0. Preserve the immutable30k full-state snapshot and all
candidate/generation/scoring artifacts; do not delete it as an obsolete checkpoint.

On the same400 development rows: strict F1 .0152254551,19 hit rows,25 matched
tokens/14 types,199 unique outputs,107.86 effective modes, top fraction .12 and
repetitive-row fraction .37. Circular F1 is .0099086053 and shuffled .0037619048.
This is a user-designated promising result, not a demonstrated joint direct win,
a replacement of the strongest-control endpoint, or formal Stage3 evidence.
The existing fixed60k continuation/reranking remains required.

Frozen NCM-150 scoring uses the unchanged RoBERTa-large layer17/no-IDF recipe on
saved strings only. Raw BERTScore F1 is .82866925 versus .82644221 circular and
.82523150 shuffled. WER is1.06758548 versus1.17227670/1.20673204. Semantic uplift
and all-word overlap are useful secondary evidence; they do not change gates.

## Deterministic direct-60k trajectory

The old NCM-055 saved generations used active NCM dropout during inference and
are quarantined as invalid for deterministic-greedy claims. NCM-069 continues
the exact model, optimizer, scheduler, RNG, row order, and cursor while switching
only diagnostic generation to evaluation mode.

| Epoch | Strict F1 | Hit rows | Unique fraction | Effective modes | Top-1 | Adjacent repetition |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 43 | .0098006 | 14 | .5900 | 137.68 | .0975 | .4700 |
| 44 | .0152239 | 24 | .6250 | 168.19 | .0725 | .4125 |
| 45 | .0155693 | 21 | .6625 | 182.22 | .0825 | .4500 |
| 46 | .0157148 | 21 | .5875 | 129.78 | .1325 | .4025 |

Content and collapse do not move monotonically together. Continued optimization
is necessary, but duration alone is not evidence that duplicate collapse will
resolve.

## Main concerns

### 1. Duplicate and generic-output collapse

The model can improve row-macro F1 while concentrating probability on fewer
sentences. A diversity-only objective is also unsafe: random or incoherent text
can be unique. Future selection should require both literal-content improvement
and non-collapse diagnostics.

For a new arm using epoch44 as its frozen comparator, preregister at minimum:

- matched strict F1 above .0152239;
- more than24/400 content-hit rows;
- matched above circular and shuffled;
- strongest-control margin reported without dropping the frequency prior;
- unique fraction at least .6250, effective modes at least168.19, and top-1
  fraction no greater than .0725;
- readability and repetition reported separately.

These development thresholds are a challenge target, not a formal test gate.

### 2. Losses do not directly optimize free-decoding diversity

Teacher-forced code cross-entropy can fall while greedy generations collapse.
Candidate one-change arms, in recommended order, are:

1. **Matched-versus-deranged conditional NLL margin.** Require each target code
   sequence to be more likely under its own MEG than under a within-recording
   shuffled MEG condition. This directly rewards input dependence and has an
   existing contrastive-branch precedent.
2. **Batch conditional-discriminability loss.** Contrast decoder hidden summaries
   or target-code likelihoods across MEG rows, with recording-aware negatives.
   This should discourage identical conditioning states without rewarding
   arbitrary lexical noise.
3. **Conditioning variance/covariance floor.** Apply a small VICReg-style term to
   prefix or memory tokens so the conditioning module cannot collapse to one
   vector. Treat this as an interface diagnostic, not sufficient evidence.
4. **Training-frequency-aware token or n-gram unlikelihood.** Penalize overused
   generic continuations using training-only frequency statistics. This risks
   trading generic repetition for rare nonsense and therefore needs a fixed
   readability guard.

Do not silently add any of these to the running NCM-069 lineage. Each is a new
principal change with fresh registration, repeated affected gates, the same
controls, and a fixed selection rule.

### 3. Strongest controls still win

Matched generation beats permutation controls at useful checkpoints, and frozen
BERTScore/SBERT diagnostics show a permutation-specific semantic advantage.
The deterministic training-frequency baseline remains stronger in strict F1.
Model promotion therefore cannot be based on matched-versus-shuffled alone.

### 4. Development exposure

2026-11-05 correction:306/400 normalized reference sentences (all from
0:6:Sherlock8:1) occur in the training inventory of the inherited NCM-034
decoder. This affects its descendants, including direct/content and IDF lexical
arms. The later11315/400 split is disjoint, but the complete fitted lineage is
not. These results are inherited training-contaminated development diagnostics,
not evidence of unseen-sentence generalization. See
campaign-status/idf_leakage_audit_20261105/parent_overlap.json and the harness
correction. The other94 rows remain development-exposed.

The historical 400-row panel and Sherlock1 sessions11/12 have been repeatedly
inspected. They are development diagnostics. Repartitioning cannot make them
untouched. Formal claims require a prospective recording panel and frozen
seed-82/83 pipelines after all earlier gates pass.

### 5. Warm-start interpretation

Temporal cross-attention and temporal-prefix arms warm-start model weights from
the sealed NCM-055 epoch14 snapshot but use fresh optimizers and fresh
conditioning modules. They are architecture pilots, not exact continuations of
NCM-055. Capacity-fitted weights are never promoted.

### 6. Semantic metrics are secondary

At direct epoch44, BERTScore and SBERT favor matched over shuffled, but SBERT is
essentially tied with the frequency prior. These scores support input sensitivity
but do not replace literal content hits or the strongest-control margin.

### 7. Checkpoint availability

The best observed legacy epoch43 has saved generations and metrics but no saved
model checkpoint. Epoch40 is the best reusable snapshot. Always distinguish a
best observed string artifact, a reusable checkpoint, and a fixed endpoint.

The 2026-10-30 storage inventory also found no separate NCM-069 epoch44 model
checkpoint. Its saved generations and metrics remain the working direct
comparison baseline; the available NCM-069 resume file is a later lineage state,
not epoch44 weights. User-authorized cleanup preserves that available state,
legacy epoch40/epoch50/full-state checkpoints, required initialization weights
and ongoing-job resumes. Obsolete checkpoint tombstones and retained-file
hashes are recorded in `campaign-status/checkpoint_cleanup_20261030/`.

## Immediate plan

1. Complete NCM-069 through at least epoch50 under its unchanged saturation rule.
2. Complete the temporal cross-attention and temporal-prefix trajectories through
   their registered endpoints.
3. Compare content, hit rate, strongest-control margin, unique fraction,
   effective modes, top-1 concentration, repetition, and readability together.
4. If collapse remains, register one duplicate-aware loss arm—preferably the
   matched-versus-deranged conditional NLL margin—against frozen epoch44.

## November 3 development shortlist and next comparison

Lexical ranking at content update60000 is the preferred balanced development
candidate: strictF1 .01828336,23/400 hits (5.75%),27 matched tokens/15 types,
247 unique outputs and repetition .3425. Direct44 remains the joint challenge
reference at .01522386,24/400 hits (6%),28/16,250 unique and repetition .4125.
The lexical candidate improves F1/repetition but still misses coverage and some
diversity operands; the strongest-control margin remains negative. Preserve the
fixed30k/60k snapshots and every negative result.

Raw BERTScore .82857966 exceeds circular by+.00261848 and shuffle by+.00316420;
paired-row intervals exclude zero. Versus direct44 it is essentially tied:
+.00013989 with95% interval[-.00165352,.00197408]. These are exposed-development
diagnostics, not independent recording replication. Report artifacts/NCM-159/.

The user's current request authorizes a bounded exact continuation to80000,
with unchanged learning-rate horizon/floor and fixed70k/80k frozen ranking.
The next architecture test is masked temporal BatchNorm under the same content
recipe, through fresh independent gates and full60000. Actual encoder checks
confirm initialization/RNG/all-valid numerical equivalence, while the earlier
padding probe establishes a plausible mechanism rather than a content benefit.
These new comparisons share an existing GPU lane; current MOTH, decoder and
margin budgets remain, with four-GPU cap and bounded exact recovery.


## Persistent71 follow-up, 2026-11-03

These are shared-output-mode failures, not71 adjacent-repetition cases:41 never
repeat adjacent tokens over direct43--50. NCM-169 finds no strict-content hit
in any of the four matched candidates on any of the71 at lexical60k;55 rows
have distinct candidates but all are content-wrong. Across400, the pool offers
25 hit rows and lexical ranking selects23. Seventy references are strict-scoreable;
row52 has none and remains in the denominator. This narrows the next useful
interventions to upstream representation/normalization and word supervision;
changing ranking weights alone cannot recover missing candidate content.
Masked-BN smoke/capacity4 now precede pending65k continuation. Registered decoder,
MOTH, margin/combined and continuation budgets remain intact. NCM-170 observes
saved complete panels, tracking content recovery and329 regressions separately
from diversity, with no fitting use of71 and no new W&B entry.
