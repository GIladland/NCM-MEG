# NCM versus T5: current validation278 comparison

Observed 2026-11-11T23:56:47.311939+00:00. Seed82 only. Existing saved validation278 generations, no new inference, no final/confirmation access. Native greedy is the primary comparison; all rows and optimizer updates match within the common-epoch table. Both seeds/full60 and the registered selection/primary gates remain incomplete.

## Same training budget: native decoding

| Model | Epoch / update | Content matched | Shuffled | Uplift | All-word matched | Shuffled | Uplift |
|---|---|---:|---:|---:|---:|---:|---:|
| O768 | 22 / 30514 | 0.013575 | 0.004679 | +0.008895 | 0.092119 | 0.060458 | +0.031661 |
| O3072 | 22 / 30514 | 0.012881 | 0.010609 | +0.002273 | 0.085545 | 0.068442 | +0.017103 |
| DIRECT | 22 / 30514 | 0.008316 | 0.010209 | -0.001893 | 0.080723 | 0.070562 | +0.010161 |
| T5 | 22 / 30514 | 0.013437 | 0.008750 | +0.004687 | 0.081251 | 0.067834 | +0.013417 |

At this checkpoint O768 has the strongest content/all-word shuffle uplift. Its absolute matched content F1 is almost tied with T5. O3072 has less content shuffle uplift than T5; DIRECT has negative content shuffle uplift. None beats the strongest registered content control. These descriptive comparisons do not establish statistical significance or select a final winner.

## Whole-sentence collapse comes first

| Model | Most repeated raw output | Count /278 | Raw top1 /5 /10 | Normalized top1 /5 /10 | Raw / normalized shared-output rows | Raw / normalized unique | Effective modes raw / normalized |
|---|---|---:|---|---|---|---|---|
| O768 | It is very clear | 63/278 | 22.66% / 33.81% / 44.24% | 22.66% / 33.81% / 44.24% | 67.63% / 67.63% | 126 / 126 | 57.67 / 57.67 |
| O3072 | It is very clear | 55/278 | 19.78% / 45.32% / 55.76% | 19.78% / 45.32% / 55.76% | 74.82% / 74.82% | 104 / 104 | 42.16 / 42.16 |
| DIRECT | It is very clear | 93/278 | 33.45% / 47.84% / 60.07% | 33.45% / 47.84% / 60.07% | 80.94% / 80.94% | 84 / 84 | 27.50 / 27.50 |
| T5 | I have a very good savage and a very good savage savage | 12/278 | 4.32% / 17.27% / 25.90% | 4.32% / 17.27% / 25.90% | 66.91% / 66.91% | 148 / 148 | 111.04 / 111.04 |

T5 has much less concentration in its leading sentences than each NCM. Its repeated-output-row fraction is still substantial. Concentration counts normalize case and whitespace while preserving punctuation; raw string statistics remain above.

| Model | Adjacent-repeat rows | Empty rows | Generated word/content types | Correct content tokens/types/hit rows |
|---|---:|---:|---|---|
| O768 | 32.37% | 0.00% | 229 / 183 | 13 / 6 / 11 |
| O3072 | 33.09% | 0.00% | 226 / 172 | 13 / 6 / 13 |
| DIRECT | 28.78% | 0.00% | 175 / 135 | 8 / 4 / 8 |
| T5 | 13.31% | 0.00% | 113 / 69 | 17 / 8 / 17 |

At the common checkpoint T5 has more correctly overlapping content types/tokens/hit rows than O768, despite O768 having the larger macro-F1 shuffle uplift. Different metrics answer different questions. Generated vocabulary is not correctly recovered vocabulary.

## Latest native checkpoints: unequal budgets

| Model | Epoch / update | Content matched | Shuffled | Uplift | All-word matched | Shuffled | Uplift |
|---|---|---:|---:|---:|---:|---:|---:|
| O768 | 23 / 31901 | 0.002367 | 0.003197 | -0.000831 | 0.077061 | 0.060347 | +0.016713 |
| O3072 | 22 / 30514 | 0.012881 | 0.010609 | +0.002273 | 0.085545 | 0.068442 | +0.017103 |
| DIRECT | 22 / 30514 | 0.008316 | 0.010209 | -0.001893 | 0.080723 | 0.070562 | +0.010161 |
| T5 | 28 / 38836 | 0.011488 | 0.006381 | +0.005108 | 0.087111 | 0.065842 | +0.021269 |

O768 epoch23 regresses from its epoch22 result: the leading sentence "It is very clear" rises to104/278 and content shuffle uplift becomes negative. This is a real observed checkpoint oscillation; it does not justify an automatic stop or alteration of the fixed60 budget. T5 has progressed further and its latest epoch is not a matched-budget comparison.

## O768 — epoch22

Manifest SHA256 bf7967e169b8d9a448623da754a6693cf5e0891d1256e2878c7bd13717afdbe3; model-state SHA256 25d6f6e61205c67d45f5179e4850cf62e0611a7d6b76cec4e5fb8e68db886ad7.
Panel SHA256 b7dfb9e15ea344f7cdb66c5586bcab68ecf522caacb8b89406c776bfb9820946.

| Control | Strict-content F1 | All-word F1 | Generated words/content types | Correct content tokens/types/hit rows |
|---|---:|---:|---|---|
| absent | 0.00332591 | 0.09393266 | 10 / 2 | 4 / 1 / 4 |
| circular | 0.00209832 | 0.06932608 | 229 / 183 | 2 / 1 / 2 |
| duration_matched | 0.00326596 | 0.07732278 | 229 / 183 | 3 / 2 / 3 |
| frequency_prior | 0.04328148 | 0.02766418 | 4 / 4 | 50 / 4 / 46 |
| matched | 0.01357467 | 0.09211890 | 229 / 183 | 13 / 6 / 11 |
| mean_prediction | 0.00242663 | 0.09096933 | 10 / 3 | 3 / 1 / 3 |
| shuffled | 0.00467937 | 0.06045814 | 229 / 183 | 5 / 2 / 5 |

Strongest control: frequency_prior 0.04328148; primary margin -0.02970680.

Most repeated raw sentences (all matched outputs, count/278):

- 'It is very clear': 63/278
- 'It is a very very simple message and I is my.': 9/278
- 'It is a very very simple message and I is my mind': 8/278
- 'It is very well Holmes': 7/278
- 'It was a very violent weapon will open it to the.': 7/278
- 'That is very said Holmes': 6/278
- 'That is very well Holmes': 6/278
- 'It was a very violent weapon to open it to the.': 6/278
- 'That is a very very simple message and I is my.': 6/278
- 'It is very clear Holmes': 5/278

Per-recording controls:

| Recording | Content matched/shuffled/uplift | All-word matched/shuffled/uplift |
|---|---|---|
| 0:11:Sherlock1:2 | 0.003636 / 0.003306 / +0.000331 | 0.093202 / 0.059026 / +0.034177 |
| 0:3:Sherlock9:1 | 0.016026 / 0.005018 / +0.011008 | 0.091852 / 0.060811 / +0.031040 |

## O3072 — epoch22

Manifest SHA256 18cf2e4be94db1592348b80286c9a7df3485d9cb602def1c0d87e652f106c27b; model-state SHA256 04b49e0a103d993f726c2b855889ff5012406e990f136eaa62ef1eebf1594808.
Panel SHA256 01aab40bbb5da31764f133d88e08844c14703b7f78e8df8a2e0e6a6ecc551fef.

| Control | Strict-content F1 | All-word F1 | Generated words/content types | Correct content tokens/types/hit rows |
|---|---:|---:|---|---|
| absent | 0.00246660 | 0.11606024 | 9 / 3 | 3 / 2 / 3 |
| circular | 0.00906132 | 0.07361227 | 226 / 172 | 7 / 4 / 6 |
| duration_matched | 0.00614366 | 0.08343513 | 226 / 172 | 6 / 3 / 6 |
| frequency_prior | 0.04328148 | 0.02766418 | 4 / 4 | 50 / 4 / 46 |
| matched | 0.01288138 | 0.08554512 | 226 / 172 | 13 / 6 / 13 |
| mean_prediction | 0.01034367 | 0.07458013 | 10 / 4 | 11 / 1 / 11 |
| shuffled | 0.01060866 | 0.06844244 | 226 / 172 | 9 / 4 / 9 |

Strongest control: frequency_prior 0.04328148; primary margin -0.03040010.

Most repeated raw sentences (all matched outputs, count/278):

- 'It is very clear': 55/278
- 'It is very clear Holmes': 28/278
- 'It is a very very simple message and I is my.': 17/278
- 'It is very clear and well': 14/278
- 'There was no trace of the between us and it will open': 12/278
- 'I will do nothing nothing': 8/278
- "It is a very powerful weapon well very well I'll tell you": 8/278
- 'That is a very very simple message to I is my.': 6/278
- 'It was a very strong door to open it to the.': 4/278
- 'That is very clear': 3/278

Per-recording controls:

| Recording | Content matched/shuffled/uplift | All-word matched/shuffled/uplift |
|---|---|---|
| 0:11:Sherlock1:2 | 0.007143 / 0.000000 / +0.007143 | 0.090924 / 0.057111 / +0.033814 |
| 0:3:Sherlock9:1 | 0.014297 / 0.013225 / +0.001072 | 0.084218 / 0.071237 / +0.012981 |

## DIRECT — epoch22

Manifest SHA256 7459c9b052120dc702895a718e49933d4c73e8d2a63f88abea6b1a53ab1855b6; model-state SHA256 62b6d549e73d2a2bf1b95cb90e8f12f1b8c76bdf86edb20d4b1e1573b924ec62.
Panel SHA256 a3a725ade9082eb5341d58c9e6839860fc717a17f885fe30635fd3d489622fac.

| Control | Strict-content F1 | All-word F1 | Generated words/content types | Correct content tokens/types/hit rows |
|---|---:|---:|---|---|
| absent | 0.01051730 | 0.09702920 | 10 / 2 | 11 / 2 / 11 |
| circular | 0.00691758 | 0.07196523 | 175 / 135 | 6 / 3 / 6 |
| duration_matched | 0.00838044 | 0.07697052 | 175 / 135 | 8 / 5 / 8 |
| frequency_prior | 0.04328148 | 0.02766418 | 4 / 4 | 50 / 4 / 46 |
| matched | 0.00831620 | 0.08072320 | 175 / 135 | 8 / 4 / 8 |
| mean_prediction | 0.00242663 | 0.07302769 | 8 / 2 | 3 / 1 / 3 |
| shuffled | 0.01020898 | 0.07056175 | 175 / 135 | 10 / 2 / 8 |

Strongest control: frequency_prior 0.04328148; primary margin -0.03496527.

Most repeated raw sentences (all matched outputs, count/278):

- 'It is very clear': 93/278
- 'That is a very very simple message and it is my mind': 15/278
- 'It is clear said Holmes': 9/278
- 'It was a very strong weapon to open it to the.': 8/278
- 'It is very clear.': 8/278
- 'It is very clear clear': 8/278
- 'It was a very deep weapon and I said it to my mind': 8/278
- 'That is very said Holmes': 7/278
- 'It is very clear Holmes': 6/278
- 'It is a very and simple of it clearly is my mind': 5/278

Per-recording controls:

| Recording | Content matched/shuffled/uplift | All-word matched/shuffled/uplift |
|---|---|---|
| 0:11:Sherlock1:2 | 0.013333 / 0.007273 / +0.006061 | 0.089253 / 0.062371 / +0.026882 |
| 0:3:Sherlock9:1 | 0.007079 / 0.010933 / -0.003854 | 0.078620 / 0.072582 / +0.006038 |

## T5 — epoch22

Manifest SHA256 98e45275d27af68f8ffc3ebbfcd93f0a1464e3d347caa997e4babe1ed3a20eb8; model-state SHA256 294d5474e8b146531a2850c75b4329f371025b3a0e422578b2d2dbc8e231f26b.
Panel SHA256 bf932cbe0818f511e674104f94f8de210e28037960801e281ec5b5ada9409592.

| Control | Strict-content F1 | All-word F1 | Generated words/content types | Correct content tokens/types/hit rows |
|---|---:|---:|---|---|
| absent | 0.00632663 | 0.07709851 | 9 / 3 | 7 / 2 / 7 |
| circular | 0.01215563 | 0.07415276 | 113 / 69 | 15 / 8 / 14 |
| duration_matched | 0.00537570 | 0.06923925 | 113 / 69 | 6 / 4 / 6 |
| frequency_prior | 0.04328148 | 0.02766418 | 4 / 4 | 50 / 4 / 46 |
| matched | 0.01343699 | 0.08125061 | 113 / 69 | 17 / 8 / 17 |
| mean_prediction | 0.03347919 | 0.06908592 | 8 / 3 | 34 / 3 / 34 |
| shuffled | 0.00875014 | 0.06783370 | 113 / 69 | 10 / 7 / 9 |

Strongest control: frequency_prior 0.04328148; primary margin -0.02984449.

Most repeated raw sentences (all matched outputs, count/278):

- 'I have a very good savage and a very good savage savage': 12/278
- 'I have no doubt to be a good man': 11/278
- 'Then he sat down and sat down with his savage savages': 9/278
- 'Then he sat down and sat down in the chair': 8/278
- 'Then he sat down and sat down': 8/278
- 'Holmes sat down and sat down with his hand': 5/278
- 'Then he sat down with his hand': 5/278
- 'I have been a little snorting in my mind': 5/278
- 'Then he sat down and sat down with a sigh of relief': 5/278
- 'I have no doubt to see him': 4/278

Per-recording controls:

| Recording | Content matched/shuffled/uplift | All-word matched/shuffled/uplift |
|---|---|---|
| 0:11:Sherlock1:2 | 0.013046 / 0.000000 / +0.013046 | 0.104133 / 0.058210 / +0.045922 |
| 0:3:Sherlock9:1 | 0.013533 / 0.010908 / +0.002625 | 0.075607 / 0.070207 / +0.005400 |

## Coarse12: additional inference budget

Coarse12 NCM uses twelve candidates, unlike native greedy T5. Preserve those outcomes separately; do not treat a coarse12 gain as an equal-compute native decoder win.

| Model | Epoch / update | Content matched | Shuffled | Uplift | All-word matched | Shuffled | Uplift |
|---|---|---:|---:|---:|---:|---:|---:|
| O768 coarse12 | 22 / 30514 | 0.011177 | 0.004971 | +0.006206 | 0.091024 | 0.067069 | +0.023955 |
| O3072 coarse12 | 22 / 30514 | 0.012916 | 0.007962 | +0.004954 | 0.088240 | 0.067572 | +0.020668 |
| DIRECT coarse12 | 22 / 30514 | 0.011602 | 0.009769 | +0.001832 | 0.083072 | 0.068100 | +0.014972 |

## Operational state and new ablations

Snapshot queue:

```
9177673|pbd056_textelf|PENDING|DependencyNeverSatisfied|0:00|/data/engs-pnpl/glandau/BrainDiffusion/ELF
9177580_[0-2]|pbd055_eval|PENDING|DependencyNeverSatisfied|0:00|/data/engs-pnpl/glandau/BrainDiffusion/ELF
9177581|pbd055_report|PENDING|Dependency|0:00|/data/engs-pnpl/glandau/BrainDiffusion/ELF
9343631|PNT_O768_s82_full_35000_a1|RUNNING|None|2:34:53|/data/engs-pnpl/glandau/BrainNCM
9344426|PNT_DIRECT_s82_full_35000_a1|RUNNING|None|1:30:46|/data/engs-pnpl/glandau/BrainNCM
9344500|PNT_O3072_s82_full_35000_a1|RUNNING|None|1:25:46|/data/engs-pnpl/glandau/BrainNCM
9340202|NCMRI_controller|RUNNING|None|13:37:04|/data/engs-pnpl/glandau/fMRI-decoding/MRI2NCM
9344552|NAD_NAD_POOLED_s82_capacity4_5000_a1|PENDING|Priority|0:00|/data/engs-pnpl/glandau/BrainNCM
9344553|NAD_dispatch_v2|PENDING|Dependency|0:00|/data/engs-pnpl/glandau/BrainNCM
9344502|NAD_dispatch_v2|PENDING|Dependency|0:00|/data/engs-pnpl/glandau/BrainNCM
9344427|NAD_dispatch_v2|PENDING|Dependency|0:00|/data/engs-pnpl/glandau/BrainNCM
9343633|NAD_dispatch_v2|PENDING|Dependency|0:00|/data/engs-pnpl/glandau/BrainNCM
9344537|NCMRI_full|PENDING|Priority|0:00|/data/engs-pnpl/glandau/fMRI-decoding/MRI2NCM
```

NAD_COMBINED: NCM-295 PASSED; NCM-296 PASSED; NCM-297 not completed; NCM-298 not completed.
NAD_POOLED: NCM-303 PASSED; NCM-304 not completed; NCM-305 not completed; NCM-306 not completed.
NAD_TEMPORAL: NCM-311 PASSED; NCM-312 not completed; NCM-313 not completed; NCM-314 not completed.
NAD_CONTRASTIVE: NCM-319 PASSED; NCM-320 not completed; NCM-321 not completed; NCM-322 not completed.

All four new ablation seed82 smokes passed. No-ADA combined capacity4 also passed. Capacity32 and full held-validation evidence are not available for these arms; do not compare their fitted results against T5 validation. Existing T5 completed its40000-update segment cleanly and is ready for45000; original three NCM full-training workers are running. All60-epoch budgets and source/manifest constraints remain unchanged.

## Provenance

Source campaign-status/decoder_comparison_20261111/snapshot.json; SHA256 3e92953a69d32d9591d513618276476610c62507850f904d20cb01e0356ea8a4.
The complete same-row/control panels, per-recording operands, native/coarse profiles, losses and training telemetry are retained in the snapshot. Final and retrospective confirmation signals/targets/results remain closed.
