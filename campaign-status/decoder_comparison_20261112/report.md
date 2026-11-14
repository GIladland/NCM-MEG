# NCM versus T5: current validation278 comparison

Observed 2026-11-12T10:52:39.436519+00:00. Seed82 only. Existing saved validation278 generations, no new inference, no final/confirmation access. Native greedy is the primary comparison; all rows and optimizer updates match within the common-epoch table. Both seeds/full60 and the registered selection/primary gates remain incomplete.

## Same training budget: native decoding

| Model | Epoch / update | Content matched | Shuffled | Uplift | All-word matched | Shuffled | Uplift |
|---|---|---:|---:|---:|---:|---:|---:|
| O768 | 28 / 38836 | 0.014439 | 0.005992 | +0.008446 | 0.087013 | 0.060024 | +0.026989 |
| O3072 | 28 / 38836 | 0.010339 | 0.005624 | +0.004715 | 0.081779 | 0.063613 | +0.018166 |
| DIRECT | 28 / 38836 | 0.012846 | 0.008993 | +0.003853 | 0.086534 | 0.061747 | +0.024787 |
| T5 | 28 / 38836 | 0.011488 | 0.006381 | +0.005108 | 0.087111 | 0.065842 | +0.021269 |

O768 has the largest content shuffle uplift at this shared checkpoint. Read absolute matched scores and all-word operands alongside the uplift; the metrics can rank runs differently. These descriptive comparisons do not establish statistical significance or select a final winner.

## Whole-sentence collapse comes first

| Model | Most repeated raw output | Count /278 | Raw top1 /5 /10 | Normalized top1 /5 /10 | Raw / normalized shared-output rows | Raw / normalized unique | Effective modes raw / normalized |
|---|---|---:|---|---|---|---|---|
| O768 | It is very clear | 69/278 | 24.82% / 44.96% / 51.08% | 24.82% / 44.96% / 51.08% | 61.15% / 61.15% | 132 / 132 | 48.81 / 48.81 |
| O3072 | It is very clear | 62/278 | 22.30% / 43.88% / 52.16% | 22.30% / 43.88% / 52.16% | 67.63% / 67.63% | 119 / 119 | 45.85 / 45.85 |
| DIRECT | It is very clear | 73/278 | 26.26% / 42.45% / 51.08% | 26.26% / 42.45% / 51.08% | 70.86% / 70.86% | 114 / 114 | 43.26 / 43.26 |
| T5 | I have no doubt to be a good man | 16/278 | 5.76% / 14.75% / 22.66% | 5.76% / 14.75% / 22.66% | 59.71% / 59.71% | 164 / 164 | 126.68 / 126.68 |

T5 has much less concentration in its leading sentences than each NCM. Its repeated-output-row fraction is still substantial. Concentration counts normalize case and whitespace while preserving punctuation; raw string statistics remain above.

| Model | Adjacent-repeat rows | Empty rows | Generated word/content types | Correct content tokens/types/hit rows |
|---|---:|---:|---|---|
| O768 | 26.62% | 0.00% | 239 / 187 | 15 / 6 / 13 |
| O3072 | 28.06% | 0.00% | 268 / 209 | 10 / 3 / 9 |
| DIRECT | 33.45% | 0.00% | 216 / 171 | 14 / 6 / 12 |
| T5 | 6.83% | 0.00% | 145 / 97 | 14 / 6 / 12 |

Correct overlap counts measure the breadth of recovered vocabulary, while macro F1 also depends on precision/recall within each row. Different metrics answer different questions. Generated vocabulary is not correctly recovered vocabulary.

## Latest native checkpoints: unequal budgets

| Model | Epoch / update | Content matched | Shuffled | Uplift | All-word matched | Shuffled | Uplift |
|---|---|---:|---:|---:|---:|---:|---:|
| O768 | 30 / 41610 | 0.007985 | 0.003252 | +0.004733 | 0.079747 | 0.058189 | +0.021558 |
| O3072 | 28 / 38836 | 0.010339 | 0.005624 | +0.004715 | 0.081779 | 0.063613 | +0.018166 |
| DIRECT | 28 / 38836 | 0.012846 | 0.008993 | +0.003853 | 0.086534 | 0.061747 | +0.024787 |
| T5 | 34 / 47158 | 0.013787 | 0.007879 | +0.005907 | 0.091951 | 0.073650 | +0.018301 |

Latest epochs have unequal optimization budgets and cannot replace the shared-epoch comparison. Existing O768 epochs22–23 already showed a pronounced collapse oscillation. Individual lexical peaks do not authorize early selection, stopping, or changes to the fixed60 budget.

Latest native collapse and recovery:

| Model | Most repeated raw output (count/278) | Normalized top1 /5 /10 | Shared outputs | Unique/effective modes | Generated word/content types | Correct tokens/types/hit rows | Adjacent-repeat / empty rows |
|---|---|---|---:|---|---|---|---|
| O768 | That is very clear (59/278) | 21.22% / 37.05% / 43.88% | 58.27% | 145 / 64.21 | 258 / 203 | 9 / 7 / 8 | 24.82% / 0.00% |
| O3072 | It is very clear (62/278) | 22.30% / 43.88% / 52.16% | 67.63% | 119 / 45.85 | 268 / 209 | 10 / 3 / 9 | 28.06% / 0.00% |
| DIRECT | It is very clear (73/278) | 26.26% / 42.45% / 51.08% | 70.86% | 114 / 43.26 | 216 / 171 | 14 / 6 / 12 | 33.45% / 0.00% |
| T5 | I have no doubt to be a good man (16/278) | 5.76% / 12.95% / 18.35% | 44.60% | 196 / 159.31 | 150 / 101 | 16 / 9 / 14 | 8.99% / 0.00% |
## O768 — epoch28

Manifest SHA256 bf7967e169b8d9a448623da754a6693cf5e0891d1256e2878c7bd13717afdbe3; model-state SHA256 9d6cced6efdca563c5c57e09ebf1445c1d0a4c2ce2fe720e326a75fd6c2455d5.
Panel SHA256 2db04ec5e27481a791d406f31a2698701b642fb79ed12fda1c16dfef6f4f5eeb.

| Control | Strict-content F1 | All-word F1 | Generated words/content types | Correct content tokens/types/hit rows |
|---|---:|---:|---|---|
| absent | 0.00378009 | 0.07706272 | 8 / 1 | 4 / 1 / 4 |
| circular | 0.00246660 | 0.06971013 | 239 / 187 | 2 / 2 / 2 |
| duration_matched | 0.00787067 | 0.07809688 | 239 / 187 | 9 / 6 / 8 |
| frequency_prior | 0.04328148 | 0.02766418 | 4 / 4 | 50 / 4 / 46 |
| matched | 0.01443856 | 0.08701286 | 239 / 187 | 15 / 6 / 13 |
| mean_prediction | 0.02941076 | 0.06486125 | 5 / 2 | 25 / 1 / 25 |
| shuffled | 0.00599235 | 0.06002389 | 239 / 187 | 6 / 2 / 6 |

Strongest control: frequency_prior 0.04328148; primary margin -0.02884292.

Most repeated raw sentences (all matched outputs, count/278):

- 'It is very clear': 69/278
- 'It is clear said Holmes': 19/278
- 'It is very clear Holmes': 17/278
- 'That is a very very simple message and I is my.': 13/278
- 'It is very clear.': 7/278
- 'It was a very strong strong door eventually open to the.': 4/278
- 'It was a very strong door to open it to the.': 4/278
- 'It was very Mr Holmes Holmes': 3/278
- "You can only tell me and you'll do in my mind": 3/278
- 'It is very very clear and very very clear to my mind': 3/278

Per-recording controls:

| Recording | Content matched/shuffled/uplift | All-word matched/shuffled/uplift |
|---|---|---|
| 0:11:Sherlock1:2 | 0.011655 / 0.005195 / +0.006460 | 0.084877 / 0.054750 / +0.030128 |
| 0:3:Sherlock9:1 | 0.015125 / 0.006189 / +0.008936 | 0.087540 / 0.061325 / +0.026215 |

## O3072 — epoch28

Manifest SHA256 18cf2e4be94db1592348b80286c9a7df3485d9cb602def1c0d87e652f106c27b; model-state SHA256 121663315b0205f35121d3901ffe4e74447431f9d2551c430854961e8f6c5a73.
Panel SHA256 3e8e075076132aeda8f8e9e581cdecbd6232deb0c3f45e50a5b44ff68e8fba03.

| Control | Strict-content F1 | All-word F1 | Generated words/content types | Correct content tokens/types/hit rows |
|---|---:|---:|---|---|
| absent | 0.00143885 | 0.13222855 | 11 / 3 | 2 / 1 / 2 |
| circular | 0.00522439 | 0.06794154 | 268 / 209 | 3 / 3 / 3 |
| duration_matched | 0.01198262 | 0.07622469 | 268 / 209 | 11 / 6 / 10 |
| frequency_prior | 0.04328148 | 0.02766418 | 4 / 4 | 50 / 4 / 46 |
| matched | 0.01033942 | 0.08177905 | 268 / 209 | 10 / 3 / 9 |
| mean_prediction | 0.00000000 | 0.07420060 | 9 / 2 | 0 / 0 / 0 |
| shuffled | 0.00562407 | 0.06361283 | 268 / 209 | 5 / 2 / 5 |

Strongest control: frequency_prior 0.04328148; primary margin -0.03294206.

Most repeated raw sentences (all matched outputs, count/278):

- 'It is very clear': 62/278
- 'It is very clear Holmes': 29/278
- 'That is a very very simple message to I is my.': 18/278
- 'There was no word word': 7/278
- "I'll see now": 6/278
- 'It was a very dangerous weapon and you will open the.': 5/278
- 'It was very busy': 5/278
- "It is a very simple step so very well I'll tell you": 5/278
- 'That is very clear': 4/278
- 'There was no word Mr Holmes Holmes': 4/278

Per-recording controls:

| Recording | Content matched/shuffled/uplift | All-word matched/shuffled/uplift |
|---|---|---|
| 0:11:Sherlock1:2 | 0.004545 / 0.000000 / +0.004545 | 0.084945 / 0.050847 / +0.034098 |
| 0:3:Sherlock9:1 | 0.011768 / 0.007011 / +0.004757 | 0.080998 / 0.066761 / +0.014237 |

## DIRECT — epoch28

Manifest SHA256 7459c9b052120dc702895a718e49933d4c73e8d2a63f88abea6b1a53ab1855b6; model-state SHA256 16eb85baac72cb21c39eca94d82b337bf3549513069822dec912d6d912c06362.
Panel SHA256 001d680caa61d66d88604e079ad779e050a259c24985342efda0ebbc4ccb7d7c.

| Control | Strict-content F1 | All-word F1 | Generated words/content types | Correct content tokens/types/hit rows |
|---|---:|---:|---|---|
| absent | 0.00378009 | 0.07706272 | 8 / 1 | 4 / 1 / 4 |
| circular | 0.00733128 | 0.07207573 | 216 / 171 | 6 / 3 / 6 |
| duration_matched | 0.00759250 | 0.07948402 | 216 / 171 | 8 / 5 / 7 |
| frequency_prior | 0.04328148 | 0.02766418 | 4 / 4 | 50 / 4 / 46 |
| matched | 0.01284552 | 0.08653443 | 216 / 171 | 14 / 6 / 12 |
| mean_prediction | 0.00242663 | 0.05608980 | 7 / 2 | 3 / 1 / 3 |
| shuffled | 0.00899281 | 0.06174726 | 216 / 171 | 9 / 3 / 7 |

Strongest control: frequency_prior 0.04328148; primary margin -0.03043596.

Most repeated raw sentences (all matched outputs, count/278):

- 'It is very clear': 73/278
- 'It is clear said Holmes': 23/278
- 'It is very clear Holmes': 10/278
- 'That is a very very simple message and it is my.': 6/278
- 'It is very very clear and very very clear to my mind': 6/278
- 'There was no word word': 6/278
- 'That is a very very strong and it is to my mind': 5/278
- "I'll see now": 5/278
- 'It is very very clear and is very common to my mind': 4/278
- 'That is a very well very well and I is my.': 4/278

Per-recording controls:

| Recording | Content matched/shuffled/uplift | All-word matched/shuffled/uplift |
|---|---|---|
| 0:11:Sherlock1:2 | 0.014561 / 0.004040 / +0.010521 | 0.095074 / 0.058713 / +0.036360 |
| 0:3:Sherlock9:1 | 0.012422 / 0.010214 / +0.002208 | 0.084428 / 0.062496 / +0.021933 |

## T5 — epoch28

Manifest SHA256 98e45275d27af68f8ffc3ebbfcd93f0a1464e3d347caa997e4babe1ed3a20eb8; model-state SHA256 c26320a43b369912d13e7ac428081c7b489b6afdcbf33a658ed0805a04f2f8d4.
Panel SHA256 ecdd9aa43670440130b3d57035ea7f163e0d7768fa5bf5ef2fa25efcfd68705f.

| Control | Strict-content F1 | All-word F1 | Generated words/content types | Correct content tokens/types/hit rows |
|---|---:|---:|---|---|
| absent | 0.00632663 | 0.07709851 | 9 / 3 | 7 / 2 / 7 |
| circular | 0.01316669 | 0.07848865 | 145 / 97 | 15 / 7 / 14 |
| duration_matched | 0.00347579 | 0.07033501 | 145 / 97 | 5 / 3 / 5 |
| frequency_prior | 0.04328148 | 0.02766418 | 4 / 4 | 50 / 4 / 46 |
| matched | 0.01148847 | 0.08711100 | 145 / 97 | 14 / 6 / 12 |
| mean_prediction | 0.03347919 | 0.06908592 | 8 / 3 | 34 / 3 / 34 |
| shuffled | 0.00638061 | 0.06584237 | 145 / 97 | 7 / 4 / 7 |

Strongest control: frequency_prior 0.04328148; primary margin -0.03179301.

Most repeated raw sentences (all matched outputs, count/278):

- 'I have no doubt to be a good man': 16/278
- 'Then he sat down with his hand': 7/278
- 'I have no doubt to see him': 6/278
- 'Then he sat down and sat down in the chair': 6/278
- 'Holmes sat down and sat down with his hand in his hand': 6/278
- "I'll be glad to hear you said Holmes": 5/278
- 'Then he sat down and sat down in the chair of the house': 5/278
- 'Holmes sat down with a sigh of relief': 4/278
- 'I have been a little savaged by the savage': 4/278
- 'I have a very good a very good a very good a very good a very good a very good a good a good a good a good a good a good a good a good a good a good a good a good a good a good a good a good a good a good a good a good a good a good a good a good a good a good a good a good a good': 4/278

Per-recording controls:

| Recording | Content matched/shuffled/uplift | All-word matched/shuffled/uplift |
|---|---|---|
| 0:11:Sherlock1:2 | 0.009235 / 0.005195 / +0.004040 | 0.103524 / 0.066149 / +0.037375 |
| 0:3:Sherlock9:1 | 0.012044 / 0.006673 / +0.005371 | 0.083063 / 0.065767 / +0.017296 |

## O768 latest — epoch30

Manifest SHA256 bf7967e169b8d9a448623da754a6693cf5e0891d1256e2878c7bd13717afdbe3; model-state SHA256 3cbef7b69e80dfe76df7d9126c72515f9c6bd1aa8d9d2b8cb9b6119e5d519701.
Panel SHA256 f075d4618139f71e41262ab3d129f964ddc04787775fa1c16986a1cdbdb66d41.

| Control | Strict-content F1 | All-word F1 | Generated words/content types | Correct content tokens/types/hit rows |
|---|---:|---:|---|---|
| absent | 0.00378009 | 0.07706272 | 8 / 1 | 4 / 1 / 4 |
| circular | 0.00065402 | 0.06656412 | 258 / 203 | 1 / 1 / 1 |
| duration_matched | 0.00407326 | 0.06582761 | 258 / 203 | 5 / 5 / 4 |
| frequency_prior | 0.04328148 | 0.02766418 | 4 / 4 | 50 / 4 / 46 |
| matched | 0.00798512 | 0.07974722 | 258 / 203 | 9 / 7 / 8 |
| mean_prediction | 0.00386548 | 0.08014807 | 10 / 3 | 4 / 2 / 4 |
| shuffled | 0.00325194 | 0.05818925 | 258 / 203 | 3 / 1 / 3 |

Strongest control: frequency_prior 0.04328148; primary margin -0.03529636.

Most repeated raw sentences (all matched outputs, count/278):

- 'That is very clear': 59/278
- 'It is very clear Holmes': 19/278
- 'It is very clear': 13/278
- "You can only tell me and you'll do mind my.": 7/278
- 'That is a very very and very common place to my.': 5/278
- 'It was very busy': 5/278
- 'It is very clear Watson Watson.': 4/278
- 'It is very clear and well': 4/278
- 'It was a very strong weapon door to him open the.': 3/278
- 'It was a trick ofú pile pile of pile pile upon the carpet': 3/278

Per-recording controls:

| Recording | Content matched/shuffled/uplift | All-word matched/shuffled/uplift |
|---|---|---|
| 0:11:Sherlock1:2 | 0.009366 / 0.000000 / +0.009366 | 0.085883 / 0.059270 / +0.026613 |
| 0:3:Sherlock9:1 | 0.007644 / 0.004054 / +0.003590 | 0.078234 / 0.057923 / +0.020311 |

## T5 latest — epoch34

Manifest SHA256 98e45275d27af68f8ffc3ebbfcd93f0a1464e3d347caa997e4babe1ed3a20eb8; model-state SHA256 904d20a75e62b35e8e7e2cdc41f6288d638aa821c6e837f33e4a7eb178be0017.
Panel SHA256 72e64fac1fd908cf7c1206895910ed50ddd6ae07179180f8548890773ed66279.

| Control | Strict-content F1 | All-word F1 | Generated words/content types | Correct content tokens/types/hit rows |
|---|---:|---:|---|---|
| absent | 0.00391687 | 0.06682693 | 7 / 2 | 5 / 1 / 5 |
| circular | 0.00955547 | 0.08519586 | 150 / 101 | 12 / 7 / 11 |
| duration_matched | 0.00309609 | 0.07108482 | 150 / 101 | 4 / 4 / 4 |
| frequency_prior | 0.04328148 | 0.02766418 | 4 / 4 | 50 / 4 / 46 |
| matched | 0.01378689 | 0.09195077 | 150 / 101 | 16 / 9 / 14 |
| mean_prediction | 0.00161871 | 0.09866126 | 9 / 3 | 2 / 1 / 2 |
| shuffled | 0.00787941 | 0.07364957 | 150 / 101 | 8 / 5 / 7 |

Strongest control: frequency_prior 0.04328148; primary margin -0.02949459.

Most repeated raw sentences (all matched outputs, count/278):

- 'I have no doubt to be a good man': 16/278
- 'I have no doubt to see him': 6/278
- 'Then he sat down with his hand': 5/278
- 'Then he sat down and sat down in the chair': 5/278
- 'Then he sat down and sat down': 4/278
- "I'll be glad to hear from you Watson": 3/278
- 'Then he sat down and sat down with his ear in his pocket': 3/278
- 'I have heard of him': 3/278
- 'It is a solitary solitary solitary': 3/278
- 'It is a very solitary place': 3/278

Per-recording controls:

| Recording | Content matched/shuffled/uplift | All-word matched/shuffled/uplift |
|---|---|---|
| 0:11:Sherlock1:2 | 0.009235 / 0.005195 / +0.004040 | 0.105980 / 0.083446 / +0.022534 |
| 0:3:Sherlock9:1 | 0.014910 / 0.008542 / +0.006368 | 0.088491 / 0.071234 / +0.017257 |

## Coarse12: additional inference budget

Coarse12 NCM uses twelve candidates, unlike native greedy T5. Preserve those outcomes separately; do not treat a coarse12 gain as an equal-compute native decoder win.

| Model | Epoch / update | Content matched | Shuffled | Uplift | All-word matched | Shuffled | Uplift |
|---|---|---:|---:|---:|---:|---:|---:|
| O768 coarse12 | 28 / 38836 | 0.009775 | 0.005124 | +0.004651 | 0.091045 | 0.060910 | +0.030135 |
| O3072 coarse12 | 28 / 38836 | 0.011688 | 0.010224 | +0.001465 | 0.078516 | 0.063055 | +0.015461 |
| DIRECT coarse12 | 28 / 38836 | 0.012563 | 0.008453 | +0.004110 | 0.084091 | 0.062889 | +0.021203 |

## Operational state and new ablations

Snapshot queue:

```
9177673|pbd056_textelf|PENDING|DependencyNeverSatisfied|0:00|/data/engs-pnpl/glandau/BrainDiffusion/ELF
9177581|pbd055_report|PENDING|Dependency|0:00|/data/engs-pnpl/glandau/BrainDiffusion/ELF
9177580_[0-2]|pbd055_eval|PENDING|DependencyNeverSatisfied|0:00|/data/engs-pnpl/glandau/BrainDiffusion/ELF
9345580|NAD_NAD_POOLED_s82_capacity32_10000_a1|RUNNING|None|1:42:36|/data/engs-pnpl/glandau/BrainNCM
9345534|PNT_O768_s82_full_45000_a1|RUNNING|None|2:06:43|/data/engs-pnpl/glandau/BrainNCM
9345410|PNT_DIRECT_s82_full_40000_a1|RUNNING|None|4:32:34|/data/engs-pnpl/glandau/BrainNCM
9345531|PNT_T5O768_s82_full_50000_a1|RUNNING|None|2:07:43|/data/engs-pnpl/glandau/BrainNCM
9345581|NAD_dispatch_v2|PENDING|Dependency|0:00|/data/engs-pnpl/glandau/BrainNCM
9345535|NAD_dispatch_v2|PENDING|Dependency|0:00|/data/engs-pnpl/glandau/BrainNCM
9345532|NAD_dispatch_v2|PENDING|Dependency|0:00|/data/engs-pnpl/glandau/BrainNCM
9345411|NAD_dispatch_v2|PENDING|Dependency|0:00|/data/engs-pnpl/glandau/BrainNCM
```

NAD_COMBINED: NCM-295 PASSED; NCM-296 PASSED; NCM-297 PASSED; NCM-298 not completed.
NAD_POOLED: NCM-303 PASSED; NCM-304 PASSED; NCM-305 not completed; NCM-306 not completed.
NAD_TEMPORAL: NCM-311 PASSED; NCM-312 PASSED; NCM-313 not completed; NCM-314 not completed.
NAD_CONTRASTIVE: NCM-319 PASSED; NCM-320 PASSED; NCM-321 not completed; NCM-322 not completed.

A fitted capacity pass is not held-validation evidence; every full arm restarts independently. Scientific gates, both seeds,60-epoch budgets and source/manifest constraints remain unchanged. Scheduling rotates registered families, so a ready run may temporarily wait for its next slot without being crashed.

## Provenance

Source campaign-status/decoder_comparison_20261112/snapshot.json; SHA256 15aff385e3756138478a4d0d8eb5e85b58ca7cb612d64e483cc3e56f938ae788.
The complete same-row/control panels, per-recording operands, native/coarse profiles, losses and training telemetry are retained in the snapshot. Final and retrospective confirmation signals/targets/results remain closed.
