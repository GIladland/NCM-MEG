# Baselines, concerns, and next hypotheses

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

## Immediate plan

1. Complete NCM-069 through at least epoch50 under its unchanged saturation rule.
2. Complete the temporal cross-attention and temporal-prefix trajectories through
   their registered endpoints.
3. Compare content, hit rate, strongest-control margin, unique fraction,
   effective modes, top-1 concentration, repetition, and readability together.
4. If collapse remains, register one duplicate-aware loss arm—preferably the
   matched-versus-deranged conditional NLL margin—against frozen epoch44.

