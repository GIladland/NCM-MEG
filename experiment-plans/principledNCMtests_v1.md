# PrincipledNCM Trials clean retraining plan

Prepared 10 November 2026 for a planned start on 11 November, Europe/London. Campaign identifier: principledNCMtests v1. This prepares the study; training launches only after the registered audits and prerequisites pass.

The question is which MEG-conditioned architecture preserves lexical matching while reducing repeated whole sentences, and which validation-selected checkpoint transfers to the locked recordings. Use fresh model initialization and the new split below. Keep varsity-holdout as the historical benchmark.

## Recording split

| Role | Complete book-specific recordings | Expected rows |
| --- | --- | ---: |
| Training | Original training population excluding Sherlock9 session3 run1 | 11,092 before the new overlap purge |
| Validation | Sherlock1 session11 run2 and Sherlock9 session3 run1 | 55 + 223 = 278 |
| Locked confirmation | Sherlock1 session12 run2 and Sherlock8 session6 run1 | 39 + 306 = 345 |
| Excluded historical confirmation | Sherlock9 session11 run1 | 188 |

Identify recordings by subject, book/task, session, run and canonical raw file. Equal session numbers across books do not establish a common acquisition.

Use the 278 validation rows for selection. Keep the 345 confirmation rows unavailable to the new training and selection pipeline until the applicable gates pass and checkpoints, decoding and analysis are locked. Report the two confirmation recordings separately before pooling them. They are project-exposed retrospective confirmation data; this study cannot make an untouched final-test claim.

Audit upstream eligibility and frequency filters as well as row membership. Counts remain expectations until the new audit passes. Preserve the prespecified held rows, including OOV words and zero-content references, and register any population change before fitting.

## Architectures and comparisons

Train every family independently with seeds 82 and 83.

| Family | MEG conditioning | Strict-word loss | Evaluated decoding |
| --- | --- | ---: | --- |
| Ordered768 NCM | 16 predicted-semantic tokens plus 8 ordered temporal tokens; side width 768 | .20 | Native greedy and coarse12 |
| Ordered3072 NCM | Identical to Ordered768 except side width 3072 | .20 | Native greedy and coarse12 |
| Clean direct NCM | 16 predicted-semantic tokens | 0 | Native greedy and coarse12 |
| Ordered768 T5 control | Same semantic vector and eight temporal summaries as Ordered768; 24 memory tokens in T5 space | .20 | Greedy autoregressive |

This is eight independent full trainings and seven evaluated profiles per seed. The two NCM widths are the principal architectural pair. Direct NCM supplies a fresh reference for the NCM-206 recipe; its comparison with the hybrids changes both conditioning and auxiliary supervision.

Compare native greedy NCM with native greedy T5 first. Both receive the same kinds of MEG features and matching semantic/strict-word supervision. They start with identical fresh conformer parameters for each seed but train independently, so this is an end-to-end decoder-system comparison. Report parameter counts and compute differences.

Coarse12 reuses the fixed NCM-206 proposal and selection recipe: four CFG anchors and eight one-position coarse alternatives, ranked by generated-code likelihood and adjacent-repeat penalty. It receives no reference-based score. Its larger inference budget is a separate setup comparison. The hybrid/coarse and ordered-T5 interfaces require their own checks.

## Exclusions before fitting

Initialize NCM only from the pinned original released XSum generator and matching frozen VQ/tokenizer. Initialize T5 from the pinned released T5-small. Every conformer, bridge, side bridge, null token and auxiliary head starts fresh at each independent stage. Existing varsity weights, fitted MEG2SEM/ELF states and all NCM-034 descendants are prohibited initializers.

Rebuild normalization, vocabularies, word frequencies, priors, training means and every fitted cache or derivative from the new training split. Audit canonical aliases, complete recordings/windows and every fitted ancestor. Do not reuse the existing 105-recording normalizer for the proposed 104-recording training population. Unknown provenance blocks launch. Public-pretraining exposure to Sherlock remains unknown.

Materialize separate training and validation artifacts; omit confirmation paths from training and selection configuration. Training text, exact ADA and target codes serve only as supervised labels. Generation and candidate ranking receive MEG-derived conditions or registered controls, without target text, codes, length, retrieved sentences or reference-based choices. Historical failure-row IDs never become training weights or prompts.

Freeze the eligibility, overlap and control-map rules before fitting. Recheck the full audit and hashes on every worker. Inference uses eval mode, and validation restores training modes, RNG and buffers afterward.

## Training budget and stage gates

Keep the tested recipe: batch size 8, AdamW, conformer learning rate 1e-4, bridge/head rate 3e-4, NCM or T5 decoder rate 1e-5, weight decay .01, clipping at 1, condition dropout .10, semantic cosine weight 3 and contrastive weight 2. Ordered families retain strict-word weight .20. Keep the original sentence window, NCM per-position code loss and released model dropout settings.

Use a 60,000-update cosine horizon and a .10 minimum learning-rate ratio, then hold the floor through 60 complete epochs. Recalculate the epoch budget after the new purge; 11,092 rows would give 1,387 updates per epoch and 83,220 updates through epoch 60. No automatic extension to 80 is planned.

For each family and seed, independently restart through:

1. Asset and complete-lineage audit.
2. Two-update training-only smoke with gradient, input-route and reload checks.
3. Four-row capacity: all 5,000 updates, generated strict F1 at least .80 and strongest-control margin at least .50.
4. Thirty-two-row capacity: all 10,000 updates, generated strict F1 at least .50 and margin at least .25.
5. Fresh full training only after its required gates pass. Capacity weights never initialize it.

Retain failed gates and negative outcomes. Historical waivers do not transfer. Starting preparation on 11 November does not imply eight full trainings will finish that day.

## Validation and epoch selection

Generate all 278 validation rows after every completed epoch. Evaluate coarse12 and the common selection grid at every even epoch from 10 through 60. Preserve every control: matched, circular, shuffled, absent, training mean, frequency prior and duration-near reassignment. Rebuild maps for the new population and move both hybrid branches together.

Select one common epoch across seeds 82/83. Use the three scheduled evaluations ending at that epoch: t-4, t-2 and t. The first selectable endpoint is 14. Keep both seeds and both recordings visible.

Report the formal primary choice using generated strict-content F1 minus the strongest registered control. For a practical lexical/collapse candidate, require:

- At least 90% of each positive best smoothed value for matched content F1, content shuffle uplift, matched all-word F1 and all-word shuffle uplift.
- Positive content and all-word shuffle uplift in each validation recording; positive pooled endpoint uplifts for each seed.
- Normalized top-sentence share at most 15%, top-10 share at most 40%, and no empties, for each seed's window and actual endpoint.

Among qualifying windows, maximize the same primary margin; exact ties favor lower top-10 concentration, then lower top-sentence concentration, then the earlier epoch. If none qualifies, report NO_JOINT_CANDIDATE and preserve the primary lexical leader and fixed epoch-60 endpoint. These practical limits do not replace the scientific gates or mean all sentence repetition has ended.

Log every NCM refinement level's training/validation loss and matched-versus-control gap, with identical teacher codes. Log the analogous token losses for T5. Loss gaps explain MEG use; minimum teacher-forced loss alone does not select the checkpoint.

Loss monitoring is mandatory. Save total loss and each raw and weighted component every 50 updates, plus row/token-weighted complete-epoch means and all nine NCM code-level means. For T5, use non-padding token CE with its denominator recorded. After every complete epoch, score the entire validation set in eval mode under matched and every applicable registered MEG control, preserving absolute CE and control-minus-matched gaps at each level and by recording. Frequency-prior strings have no teacher-forced conditioning route; keep their generated lexical scores and mark loss inapplicable. Also score a fixed, training-only 32-row probe in the same eval mode to separate generalization from dropout/condition-dropout effects. Never treat this probe as a full training mean.

Record objective weights, level/token counts, masks, train/eval mode, epoch, update and checkpoint identity. Reconstruct aggregate NCM CE using the original level-position weights. Plot training and validation loss, their comparable eval-mode probe gap, and per-level alignment gaps beside lexical uplift and sentence concentration. Flag nonfinite values, missing epochs, train/validation divergence and plateau; flags do not automatically change the budget or stop training. Existing live runs keep their hash-bound sources; missing historical components remain unavailable rather than being reconstructed from nonexistent checkpoints. Implement and validate this telemetry before the new campaign launches.

Always report absolute matched and control values alongside uplift. Lead collapse reporting with repeated sentences/counts and raw plus case/whitespace-normalized concentration. Separate generated vocabulary from correctly recovered words.

## Execution and retained evidence

Preserve all current runs. New jobs use standard QoS within the global four-GPU cap, with held submission, verified dependency/resource graphs and exact-state resumes. One bounded retry may address a registered infrastructure interruption; scientific failures do not trigger automatic reruns.

Retain every still-eligible selection endpoint's model snapshot across both seeds, the primary leader and fixed epoch-60 endpoint, plus full optimization resume state. Budget the worst case of 26 endpoint snapshots per seed before launch or prove safe pruning. Keeping only the current winner could lose the eventual selected checkpoint. This plan authorizes no cleanup.

Create a validated validation278 logging contract with one stable entry per scientific profile across resumes. Preserve existing validation400 histories. Gate phases publish compact summaries rather than fitted learning curves.

The first execution steps are the new split audit, isolated artifacts, interface checks, per-stage registrations and storage review. Full runs and confirmation remain behind their prerequisites. The [machine-readable specification](principledNCMtests_v1.json) and [detailed epoch rule](epoch_selection_validation278_v1.json) define the reviewable launch requirements.
