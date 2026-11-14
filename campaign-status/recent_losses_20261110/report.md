# Recent NCM loss review

Existing seed-82 historical400 development artifacts and W&B training samples only. No new inference or fitting. All400 are development-exposed; this is not the new validation278 campaign.

| Model (epoch / update) | Content matched / shuffled / uplift | All-word matched / shuffled / uplift |
| --- | --- | --- |
| Ordered768 (41 / 58015) | 0.012728 / 0.001056 / +0.011672 | 0.079309 / 0.055220 / +0.024089 |
| Ordered3072 (38 / 53770) | 0.013014 / 0.004957 / +0.008058 | 0.088349 / 0.062366 / +0.025983 |
| Pooled768 (31 / 43865) | 0.012575 / 0.003887 / +0.008688 | 0.076708 / 0.064282 / +0.012426 |
| Direct NCM (80 / 113200) | 0.016236 / 0.003185 / +0.013051 | 0.069610 / 0.066157 / +0.003453 |
| Strict-word NCM (42 / 59430) | 0.009157 / 0.004099 / +0.005057 | 0.071942 / 0.060584 / +0.011358 |

## Loss trajectories

| Model | First validation CE | Epoch16 CE | Latest epoch / update / CE | Minimum recorded CE (epoch) |
| --- | ---: | ---: | --- | --- |
| Ordered768 | 1.753537 | 1.356578 | 41 / 58015 / 1.334176 | 1.333598 (38) |
| Ordered3072 | 1.780703 | 1.362442 | 38 / 53770 / 1.331546 | 1.330781 (31) |
| Pooled768 | 1.779827 | 1.368386 | 31 / 43865 / 1.329619 | 1.329122 (28) |
| Direct NCM | 1.786534 | 1.366626 | 80 / 113200 / 1.335557 | 1.328109 (36) |
| Strict-word NCM | 1.793637 | 1.362440 | 42 / 59430 / 1.330955 | 1.329044 (31) |

Validation code CE is matched teacher-forced cross-entropy over all200 code positions, with the shipped level-position weighting. It is not free-generation accuracy. Most later curves plateau near1.33; the minimum-loss epoch is descriptive and does not choose the model. Training samples have dropout and condition dropout and cannot establish a comparable eval-mode generalization gap.

Historic per-level training curves and validation shuffled CE were not logged. The registered NCM260 frozen diagnostic is separate; retained later checkpoints cannot recreate missing original varsity peaks. T5 is still a fitted capacity experiment, so there is no held400 T5 loss curve yet. Absolute T5 and NCM CE are not comparable.

![Loss curves](loss_curves.png)

## Ordered768 latest saved complete epoch

Epoch 41, update 58015. All400 rows, same checkpoint and rows for each control.

| Condition | Strict-content F1 | All-word F1 |
| --- | ---: | ---: |
| absent | 0.00000000 | 0.06839895 |
| circular | 0.00676407 | 0.06622908 |
| frequency_prior | 0.04134955 | 0.02803197 |
| matched | 0.01272787 | 0.07930928 |
| mean_prediction | 0.00337121 | 0.07171928 |
| shuffled | 0.00105556 | 0.05522033 |

Matched-minus-shuffled: content +0.01167231; all-word +0.02408895.

Most repeated normalized sentences: 'it is very clear': 48/400; 'that is very clear': 44/400; 'there was no word word': 13/400.

Normalized top1/top5/top10: 12.00%/30.50%/36.00%; shared-output rows 45.00%; unique 245. Raw top1/top5/top10: 12.00%/30.50%/36.00%; unique 245; effective modes 118.21; adjacent-repeat rows 29.50%; empties 0.00%.

| Condition | Generated word types | Generated content types | Correct content tokens | Correct content types | Rows with content hit |
| --- | ---: | ---: | ---: | ---: | ---: |
| absent | 10 | 2 | 0 | 0 | 0 |
| circular | 457 | 376 | 8 | 5 | 8 |
| frequency_prior | 4 | 4 | 71 | 4 | 64 |
| matched | 457 | 376 | 21 | 12 | 17 |
| mean_prediction | 9 | 2 | 4 | 2 | 4 |
| shuffled | 457 | 376 | 2 | 2 | 2 |

Latest logged training epoch 42: train/code=0.797203, train/contrastive=1.369970, train/cosine=0.225087, train/lexical_auxiliary=0.072262, train/total=4.284666 (28 sampled minibatches; not a full-epoch mean).

## Ordered3072 latest saved complete epoch

Epoch 38, update 53770. All400 rows, same checkpoint and rows for each control.

| Condition | Strict-content F1 | All-word F1 |
| --- | ---: | ---: |
| absent | 0.00400595 | 0.07109807 |
| circular | 0.00678162 | 0.07287980 |
| frequency_prior | 0.04134955 | 0.02803197 |
| matched | 0.01301436 | 0.08834860 |
| mean_prediction | 0.00000000 | 0.05368883 |
| shuffled | 0.00495671 | 0.06236590 |

Matched-minus-shuffled: content +0.00805765; all-word +0.02598270.

Most repeated normalized sentences: 'it is very clear': 68/400; 'that is very clear': 21/400; 'there was no word word': 10/400.

Normalized top1/top5/top10: 17.00%/29.00%/35.50%; shared-output rows 50.00%; unique 233. Raw top1/top5/top10: 17.00%/29.00%/35.50%; unique 233; effective modes 112.04; adjacent-repeat rows 29.75%; empties 0.00%.

| Condition | Generated word types | Generated content types | Correct content tokens | Correct content types | Rows with content hit |
| --- | ---: | ---: | ---: | ---: | ---: |
| absent | 8 | 2 | 5 | 2 | 5 |
| circular | 438 | 353 | 8 | 7 | 8 |
| frequency_prior | 4 | 4 | 71 | 4 | 64 |
| matched | 438 | 353 | 16 | 10 | 15 |
| mean_prediction | 4 | 0 | 0 | 0 | 0 |
| shuffled | 438 | 353 | 6 | 5 | 6 |

Latest logged training epoch 39: train/code=0.812111, train/contrastive=1.498496, train/cosine=0.215353, train/lexical_auxiliary=0.069072, train/total=4.524233 (8 sampled minibatches; not a full-epoch mean).

## Pooled768 latest saved complete epoch

Epoch 31, update 43865. All400 rows, same checkpoint and rows for each control.

| Condition | Strict-content F1 | All-word F1 |
| --- | ---: | ---: |
| absent | 0.00284524 | 0.08754498 |
| circular | 0.00448413 | 0.06571481 |
| frequency_prior | 0.04134955 | 0.02803197 |
| matched | 0.01257523 | 0.07670771 |
| mean_prediction | 0.00213095 | 0.07483484 |
| shuffled | 0.00388690 | 0.06428195 |

Matched-minus-shuffled: content +0.00868833; all-word +0.01242575.

Most repeated normalized sentences: 'it is very clear': 79/400; 'there was no word word': 13/400; 'it is clear said holmes': 12/400.

Normalized top1/top5/top10: 19.75%/31.75%/39.25%; shared-output rows 60.75%; unique 200. Raw top1/top5/top10: 19.75%/31.75%/39.25%; unique 200; effective modes 87.90; adjacent-repeat rows 40.25%; empties 0.00%.

| Condition | Generated word types | Generated content types | Correct content tokens | Correct content types | Rows with content hit |
| --- | ---: | ---: | ---: | ---: | ---: |
| absent | 10 | 3 | 4 | 2 | 4 |
| circular | 344 | 278 | 5 | 4 | 4 |
| frequency_prior | 4 | 4 | 71 | 4 | 64 |
| matched | 344 | 278 | 19 | 12 | 18 |
| mean_prediction | 10 | 3 | 3 | 1 | 3 |
| shuffled | 344 | 278 | 5 | 4 | 5 |

Latest logged training epoch 32: train/code=0.858522, train/contrastive=1.517128, train/cosine=0.214949, train/lexical_auxiliary=0.072086, train/total=4.609711 (23 sampled minibatches; not a full-epoch mean).

## Direct NCM latest saved complete epoch

Epoch 80, update 113200. All400 rows, same checkpoint and rows for each control.

| Condition | Strict-content F1 | All-word F1 |
| --- | ---: | ---: |
| absent | 0.00351984 | 0.08677993 |
| circular | 0.00513131 | 0.06470769 |
| frequency_prior | 0.04134955 | 0.02803197 |
| matched | 0.01623566 | 0.06961047 |
| mean_prediction | 0.00000000 | 0.07175066 |
| shuffled | 0.00318452 | 0.06615725 |

Matched-minus-shuffled: content +0.01305114; all-word +0.00345321.

Most repeated normalized sentences: 'that is very clear': 49/400; 'it is very clear holmes': 13/400; 'i will do nothing nothing': 12/400.

Normalized top1/top5/top10: 12.25%/23.25%/30.50%; shared-output rows 50.25%; unique 243. Raw top1/top5/top10: 12.25%/23.25%/30.50%; unique 243; effective modes 140.90; adjacent-repeat rows 29.75%; empties 0.00%.

| Condition | Generated word types | Generated content types | Correct content tokens | Correct content types | Rows with content hit |
| --- | ---: | ---: | ---: | ---: | ---: |
| absent | 11 | 4 | 5 | 2 | 5 |
| circular | 384 | 303 | 6 | 6 | 6 |
| frequency_prior | 4 | 4 | 71 | 4 | 64 |
| matched | 384 | 303 | 22 | 13 | 19 |
| mean_prediction | 9 | 1 | 0 | 0 | 0 |
| shuffled | 384 | 303 | 5 | 5 | 5 |

Latest logged training epoch 80: train/code=0.707156, train/contrastive=1.273346, train/cosine=0.237959, train/direct_auxiliary=0.000000, train/total=3.967726 (29 sampled minibatches; not a full-epoch mean).

## Strict-word NCM latest saved complete epoch

Epoch 42, update 59430. All400 rows, same checkpoint and rows for each control.

| Condition | Strict-content F1 | All-word F1 |
| --- | ---: | ---: |
| absent | 0.00258929 | 0.06852950 |
| circular | 0.00596050 | 0.06206319 |
| frequency_prior | 0.04134955 | 0.02803197 |
| matched | 0.00915675 | 0.07194205 |
| mean_prediction | 0.00083333 | 0.08578787 |
| shuffled | 0.00409939 | 0.06058444 |

Matched-minus-shuffled: content +0.00505736; all-word +0.01135761.

Most repeated normalized sentences: 'it is very clear': 60/400; 'that is very clear': 40/400; 'it is clear said holmes': 10/400.

Normalized top1/top5/top10: 15.00%/32.25%/40.75%; shared-output rows 56.00%; unique 210. Raw top1/top5/top10: 15.00%/32.25%/40.75%; unique 210; effective modes 92.83; adjacent-repeat rows 30.25%; empties 0.00%.

| Condition | Generated word types | Generated content types | Correct content tokens | Correct content types | Rows with content hit |
| --- | ---: | ---: | ---: | ---: | ---: |
| absent | 9 | 3 | 3 | 2 | 3 |
| circular | 352 | 286 | 6 | 5 | 6 |
| frequency_prior | 4 | 4 | 71 | 4 | 64 |
| matched | 352 | 286 | 10 | 6 | 10 |
| mean_prediction | 11 | 4 | 1 | 1 | 1 |
| shuffled | 352 | 286 | 7 | 6 | 6 |

Latest logged training epoch 43: train/code=0.818104, train/contrastive=1.470032, train/cosine=0.221181, train/lexical_auxiliary=0.075963, train/total=4.497675 (12 sampled minibatches; not a full-epoch mean).
