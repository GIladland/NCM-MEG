# ADA cosine and contrastive loss review

Ordered768 is included in the registered no-ADA COMBINED arm (NCM298/302 full runs). This review reads existing telemetry only; it launches no fitting, model inference, or protected-panel evaluation.

These are TRAINING losses. Historical curves average available logged minibatches per epoch; they are not full-epoch means. Current-trial curves are exact complete training-pass means with train-mode dropout. Neither group has logged held-validation cosine/contrastive trajectories. Validation278 records currently contain code/token CE and controls only.

Generated lexical endpoints and complete collapse/control reports remain in the [fixed varsity report](../varsity_level_loss_20261110/report.md) and [current loss review](../principled_loss_review_20261111/report.md). This plot does not select an epoch or rank decoder systems from training loss.

## Historical varsity training lineages

W&B observation: 2026-11-11T16:49:45.242588+00:00. Direct is one stable training trajectory shared by204/205/226, not three independent runs. NCM206 uses204 weights with a different frozen decoding procedure and therefore shares its training-loss history. Dots mark the epochs containing fixed lexical benchmarks; the loss at a dot is an average of sampled minibatches during that epoch, not a loss measured on the exact frozen checkpoint. Terminal historical epochs may be partial; the table shows logged-batch counts, and a one-sample tail should not be interpreted as an epoch trend.

| Run | Epoch (logged batches if sampled) | Cosine raw / ×3 | Contrastive raw / ×2 | Decoder CE | Total | ADA share |
|---|---:|---:|---:|---:|---:|---:|
| Ordered768 | 43 (12) | 0.22942 / 0.68825 | 1.44585 / 2.89170 | 0.78509 | 4.44502 | 80.5% |
| Ordered3072 | 43 (12) | 0.21954 / 0.65862 | 1.50937 / 3.01874 | 0.80836 | 4.56508 | 80.6% |
| Direct (204→205→226) | 80 (29) | 0.23796 / 0.71388 | 1.27335 / 2.54669 | 0.70716 | 3.96773 | 82.2% |
| Strict-word NCM | 43 (12) | 0.22118 / 0.66354 | 1.47003 / 2.94006 | 0.81810 | 4.49767 | 80.1% |

## Current PrincipledNCM trials

Observed 2026-11-11T16:45:02.837150+00:00. Complete training-pass means; the epoch evaluation may still be in progress at the newest pass. Different runs are at different budgets. T5 token CE and NCM code CE have different target spaces.

| Run | Epoch (logged batches if sampled) | Cosine raw / ×3 | Contrastive raw / ×2 | Decoder CE | Total | ADA share |
|---|---:|---:|---:|---:|---:|---:|
| O768 | 20 | 0.18892 / 0.56675 | 1.73150 / 3.46299 | 0.99548 | 5.10848 | 78.9% |
| O3072 | 18 | 0.17524 / 0.52572 | 1.81952 / 3.63904 | 1.01102 | 5.26446 | 79.1% |
| DIRECT | 20 | 0.18860 / 0.56579 | 1.73853 / 3.47706 | 0.99657 | 5.03942 | 80.2% |
| T5 | 25 | 0.20314 / 0.60941 | 1.62336 / 3.24673 | 3.87216 | 7.80825 | 49.4% |

## Cosine/contrastive tradeoff

| Series | Minimum cosine loss (epoch) | Latest cosine loss | Latest contrastive loss |
|---|---:|---:|---:|
| historical: Ordered768 | 0.15275 (4) | 0.22942 | 1.44585 |
| historical: Ordered3072 | 0.15227 (4) | 0.21954 | 1.50937 |
| historical: Direct (204→205→226) | 0.15256 (4) | 0.23796 | 1.27335 |
| historical: Strict-word NCM | 0.15241 (4) | 0.22118 | 1.47003 |
| current: O768 | 0.15509 (4) | 0.18892 | 1.73150 |
| current: O3072 | 0.15373 (6) | 0.17524 | 1.81952 |
| current: DIRECT | 0.15484 (5) | 0.18860 | 1.73853 |
| current: T5 | 0.15477 (4) | 0.20314 | 1.62336 |

Every displayed run reaches its minimum training cosine loss around epochs4–6 and then drifts upward, while contrastive loss generally continues downward. For historical ordered768, implied sampled-training cosine similarity changes from approximately.847 at epoch4 to.775 at epoch42; current O768 goes from.845 at epoch4 to.811 at epoch20. These are training quantities, not held-MEG cosine scores.

This is consistent with competing multi-task objectives. Contrastive learning can improve discrimination while decreasing absolute cosine alignment, particularly with correlated/anisotropic target embeddings; the generator objective can also reshape the shared encoder. The trajectories do not identify which objective causes the drift. Per-term gradients and fixed validation candidate sets are required to distinguish these explanations. The current3/2 weights have not been established as optimal by a registered weight ablation.

## Interpretation

The weighted ADA share is (3×cosine + 2×contrastive)/total. It is a share of the objective VALUE, not a measurement of gradient magnitude, conflicting gradients, causal information, or importance. Compare component gradients before claiming that a term dominates optimization.

T5 has a smaller ADA objective-value fraction partly because its text-token CE is numerically larger than NCM code CE. This does not establish weaker ADA gradients or more neural information in either system.

For orientation, a uniform8-candidate prediction has contrastive CE ln(8)=2.079442. The objective uses symmetric in-batch CE at temperature.07, generally eight candidates per microbatch; the last smaller batch has a different baseline. This is not a shuffled-MEG empirical null or a statistical significance threshold. ADA targets can be mutually similar and negatives can be intrinsically difficult.

Cosine loss is1−cosine similarity per training row; its complement in these averages is implied training similarity, not held-MEG performance. Improving this objective can coexist with weak literal generation. Contrastive loss has a nonzero floor determined by target geometry, batch composition and temperature, so its failure to reach zero alone does not prove insufficient optimization.

The next causal comparison is the registered fresh no-ADA ablation. Any weight sweep would need separate registrations and fresh training. The most useful additional diagnostics would be validation-only matched/shuffled ADA cosine and retrieval losses under fixed candidate sets, plus per-loss gradient norms/alignment on a fixed training probe. Neither diagnostic is fabricated from the existing logs or launched by this plot request. Existing model sources, weights and budgets are unchanged.

A prospective next experiment could complete a2x2 ablation: current cosine+contrastive, noADA, cosine-only, and contrastive-only. The first two are already registered; the last two are recommendations only, not registered or launched here. Use the generated lexical/control endpoint to choose loss weights rather than minimizing ADA loss alone.

## Provenance

{
  "campaign-status/ada_loss_components_20261111/historical_fresh_snapshot.json": "ad9809c652e88caedefc0c0107b4abd6da9594d6417838e7b06b1ce863110437",
  "campaign-status/ada_loss_components_20261111/current_snapshot.json": "9c1c0c5bdae2f0dca1f20c6477b5b342d8f240c05a6972febf89b7b65dfa07b8"
}
