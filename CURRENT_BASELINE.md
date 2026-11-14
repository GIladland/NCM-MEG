# Current development baseline — 14 November 2026

The current 278-row comparison baseline is **T5, NCM-289, native greedy,
seed 82, epoch 34/update 47158**. It was frozen before inspecting the new no-ADA
full-run results. It is the comparator to beat, not a claim that this is the
highest T5 content-F1 checkpoint or a completed scientific success.

There is **no promoted NCM replacement on this 278-row cohort**. NCM must improve
both matched lexical scores and the registered capability-matched control
uplifts while meeting the sentence-collapse screen. A raw-score peak, falling
loss or better diversity alone does not qualify. Seed 83 replication is deferred;
the registered two-seed selection and later scientific gates remain incomplete.

## Frozen current-cohort comparator

| Metric | Matched | Shuffled | Matched minus shuffled |
| --- | ---: | ---: | ---: |
| Strict content-word F1 | .01378689 | .00787941 | +.00590748 |
| All-word F1 | .09195077 | .07364957 | +.01830121 |

The most repeated sentence is “I have no doubt to be a good man”, 16/278.
Raw and case/whitespace-normalized top1/top5/top10 shares agree:
5.76%/12.95%/18.35%; 124/278 rows (44.60%) share their output with another input.
There are 196 unique outputs, 159.31 effective modes, 25/278 adjacent-repeat rows
and no empty outputs. Generated vocabulary is 150 word types/101 content types;
correctly recovered content is 16 tokens/9 distinct types across 14 hit rows.
These are different measures of vocabulary breadth.

The complete seven-control metrics, recording slices and training/development
loss operands are retained in the
[saved comparison snapshot](campaign-status/decoder_comparison_20261112/snapshot.json).
T5 reports nonpadding token CE, not nine NCM code levels. The archived matched
development token CE at epoch 34 is 4.026094; its common-grid plateau diagnostic
is true. Loss does not select this comparator. Frequency prior remains in the
archive as a privileged corpus-statistics reference and is excluded from current
success/selection under the user-directed v2 policy.

Exact manifest, model-state and panel hashes and all comparison thresholds are
in [the frozen T5 contract](experiment-plans/ncm_vs_t5_capability_matched_v1.json).
Native-to-native is primary; NCM coarse12 is a separate profile with additional
inference computation. See also the
[capability-matched selection policy](experiment-plans/capability_matched_epoch_selection_v2.json).

## Historical NCM reference

**NCM-206/update 60000 remains the balanced historical “varsity” reference.**
Its exact checkpoint is retained outside Git. NCM-237 epoch 16/update 22640 is
the historical lexical-uplift specialist, with substantially worse sentence
concentration and no retained exact checkpoint at that epoch. Preserve both
roles as registered in
[varsity v2](experiment-manifests/varsity_development_benchmarks_v2.json).

Those points use the older 400 development rows. They cannot be compared as
though they were evaluated on the current 278-row cohort. NCM-069/epoch 44 is
an older, superseded, inherited training-contaminated diagnostic; it is not
the current clean NCM baseline. Its original records remain preserved.

## Active candidates

The shared O768 ADA contrastive-only arm is NCM-322: ADA contrastive weight 2,
cosine weight 0, code CE weight 1 and strict auxiliary weight .2. It retains its
fixed 60-epoch budget, with at least 30 completed epochs before duration review.
The independent semantic/temporal follow-up is registered as NCM-335–338; its full arm
can start only after its own smoke and capacity gates pass. Neither is yet a
baseline promotion. Guided O768 NCM-265 also continues; paused/stopped arms
and negative results stay recorded.

All these comparisons are development evidence. Confirmation and final test
remain closed. This note changes no scientific manifest, model or selection gate.
