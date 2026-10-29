# Full legacy56 corpus campaign — 2026-10-26

The user authorized restoring the retained 56xy56zr model, inferring the original Sherlock1–8 training corpus with Sherlock1 sessions11/12 excluded, and comparing NCM bridge-only, transformer, and full VQ text adaptation.

## Verified source and split

The retained checkpoint is epoch152, SHA-256 `1709db9d807dfb522da5a8b40e4a0f61229ee3cc85431a80a6cc6b4f29fbf74e`. The existing model-evaluation report labels it the nDCG-oriented Pareto checkpoint with validation cosine at least .81. No new checkpoint selection was performed.

The read-only inventory found **36,671 sentence rows in 92 recordings** (35,549 distinct exact sentence strings):

| Book | Sentence rows |
| --- | ---: |
| Sherlock1 | 2,101 |
| Sherlock2 | 2,938 |
| Sherlock3 | 6,714 |
| Sherlock4 | 4,904 |
| Sherlock5 | 4,218 |
| Sherlock6 | 6,302 |
| Sherlock7 | 4,480 |
| Sherlock8 | 5,014 |

Before inference, a seed-82 SHA rule reserved one complete original training recording per book for NCM development. After length eligibility and training-text overlap purging, the NCM pack has **32,602 train / 3,403 development rows**. There are zero shared recording groups and zero normalized exact target-text overlaps. All 92 source groups are in acquisition order. The full export retains 597 exact-overlap rows, one near-overlap row, and 68 overlength rows with explicit eligibility flags; the downstream NCM pack excludes them.

The inventory preserves 460 windows adjusted by the legacy boundary/one-sample fallback and records 321 windows affected by the original 2,500-sample cap. The original per-book pooled training-recording channel statistics and clipping rule are reused, without reading entire recordings during normalization or modifying canonical data.

Sherlock1 sessions11/12 have no signals, targets, exact vectors or predictions in this campaign. They were historically exposed: session11 supplied NCM-017/019, and older ELF records describe both sessions as development-exposed. They are excluded and closed here, and are not described as an untouched final test. The eight new NCM development recordings were fitted by 56x, so this entire branch is a legacy in-sample-encoder diagnostic rather than formal held-MEG evidence.

## Registered execution

NCM-020 registration SHA-256: `db647ef0567f3fea997cb61a92247ffa3ddfda40bacd7cca4d3c3dacbd4eb458`. Pre-submission validation passed. ARC/HTC export job **9190492** is running on `htc-g011`; strict checkpoint loading and the direct ADA interface check passed, and [W&B is initialized](https://wandb.ai/giladland-university-of-oxford/Principled_BrainNCM/runs/ncm020-legacy56-s82). Startup was slow on shared-filesystem reads, without a model error. The registration binds the checkpoint, corpus inventory, normalization metadata, code and immutable scientific-contract snapshot.

The exporter writes manifest-bound recording chunks, `all_training_corpus_predictions.npz` for all 36,671 rows, and `predicted_ada_matched.npz` for the NCM train/development split. These packs contain MEG-predicted ADA only; target-derived ADA is never loaded by the exporter. The artifact root is `/data/engs-pnpl/glandau/BrainNCM/artifacts/NCM-020`.

After a successful complete export, the launcher registers and submits three independent arms:

| Arm | Smoke | Four-row fit | 32-row fit | Full-data pilot |
| --- | --- | --- | --- | --- |
| Fresh bridge; NCM/VQ frozen | NCM-021 | NCM-022 | NCM-023 | NCM-024 |
| Fresh bridge + NCM transformer | NCM-025 | NCM-026 | NCM-027 | NCM-028 |
| Fresh bridge + NCM + VQ/EMA | NCM-029 | NCM-030 | NCM-031 | NCM-032 |

Every stage restarts with the released XSum pair and a fresh bridge. Every arm must pass its own 2-update smoke and fixed 5,000-/10,000-update capacity gates before full training. A failed gate stops that arm. Full pilots have a 30-epoch minimum, five-epoch joint saturation rule and 60-epoch maximum; all controls, full generated tables and strict primary margins are preserved. Primary seed is 82; replication and final evaluation are separate gates, with no automatic access to excluded sessions.

Training checkpoints preserve model and codebook buffers, optimizer, Python/NumPy/CPU/CUDA RNG, sampled epoch order, batch cursor and completed epoch. Interrupted training requires the exact registered `--resume` route and the same W&B identity, not a fresh bridge or warm start. Scheduler limits do not establish a scientific negative result.

The eight new boundary/preflight/metric tests passed, the new Python files compiled, the launcher passed shell syntax checks, and local/ARC sources were checked for matching hashes. Local row-inventory checks independently verified the counts, recording exclusion, acquisition order and normalized exact-text separation. Five recording chunks were saved at startup verification. The first contains 199 finite, unit-normalized 1,536-D predictions (maximum norm error 1.19e-7). The loaded parent is the expected 10-layer, 320-channel BrainMagick model, attention aggregation, projection head enabled, dropout .6, and attention-mask flag enabled. No new NCM generation scores exist yet.

## Evidence

- [Inventory audit](artifacts/NCM-020-inventory-v2/audit.json)
- [Full source row inventory](artifacts/NCM-020-inventory-v2/rows.json)
- [Recording inventory](artifacts/NCM-020-inventory-v2/recordings.json)
- [Export registration](experiment-manifests/NCM-020.json)
- [Frozen scientific contract](experiment-manifests/legacy56_full_corpus_v1.contract.md)
- [Submitted job record](campaign-status/legacy56_full_corpus_v1/NCM-020.json)

## Live follow-up and expedited scheduling — 2026-10-26

ARC result files confirm NCM-020 completed successfully: all 36,671 predictions
were saved, with 32,602 eligible training and 3,403 development rows. NCM-021
(bridge) and NCM-025 (transformer) completed their two-update technical smokes,
with finite nonzero gradients, all nine levels, and identical checkpoint replay.
These smoke passes do not establish lexical performance.

Following the user's request to expedite full-corpus NCM training, the three
still-pending submissions were replaced with the same validated scientific
manifests, launchers, and W&B identities. The L40S-only request was broadened to
one GPU with 40, 48, 80, or 94 GB of memory, and the initial jobs may use either
the short or interactive partition. The known problematic `htc-g010` remains
excluded. Scientific budgets, parameter groups, splits, gates, and decoding
were not changed.

| Experiment | Previous unstarted job | Replacement | Verified scheduler state |
| --- | --- | --- | --- |
| NCM-029 full-stack smoke | 9190745 | 9192703 | RUNNING on htc-g011; preflight passed |
| NCM-026 transformer four-row capacity | 9192100 | 9192721 | PENDING, resources |
| NCM-022 bridge four-row capacity | 9192101 | 9192744 | PENDING, priority |

The generic GPU eligibility is exported to the existing automatic successor
submissions; later stages retain their registered partition and time budgets.
The full-data pilots NCM-024/028/032 still require their respective fitted gates
to pass. Each qualifying arm automatically proceeds to training on all 32,602
eligible training rows and evaluation on the 3,403 development rows. The
development rows and excluded overlap/overlength rows are not training inputs.

Original submission records and replacements are preserved on ARC under
`campaign-status/legacy56_full_corpus_v1/expedite_20261026T173044Z/`.
The operational helper is `scripts/expedite_legacy56_pending.py`; its Python
syntax compiled locally, every remote replacement passed the existing full
manifest/launcher validator, and scheduler inspection confirmed generic GPU
requests and unchanged launcher hashes.

## User-requested one-epoch full-data pilot

NCM-033 is registered and submitted as ARC/HTC job **9193022**. It trains the
fresh bridge and NCM transformer on all **32,602** eligible training rows for
exactly one epoch (**4,076** updates), then evaluates every registered control
on all **3,403** reserved development rows. The VQ text model is frozen. The
explicit user request is recorded as an exception to the pending 32-row gate
and the 30–60 epoch budget for this pilot only. No original run was changed.

The dedicated preflight passed before submission, including the completed
NCM-020 export, NCM-025 smoke, and NCM-026 four-row gate. Eleven legacy boundary
and preflight tests passed locally; the new Python files compiled and the
launcher passed shell syntax validation. Registration SHA-256:
`fec337aee7cf1aa0bd9cb7ca8480bc6354c97606eb1013105e7d430bb2d9a7e4`.

This run uses predicted MEG representations and the existing NCM development
split. It provides no final-test or independent held-MEG result. Its registered
budget can complete at one epoch while the main optimization gate remains
incomplete. A single epoch cannot promote a model to a later scientific gate.

- [Registered one-epoch manifest](experiment-manifests/NCM-033.json)
- [One-epoch scientific contract](experiment-manifests/legacy56_one_epoch_v1.contract.md)
- [Submission record](campaign-status/legacy56_one_epoch_v1/NCM-033.json)

Startup verification: job 9193022 is RUNNING on `htc-g011`; the job-start
preflight passed and W&B initialized. Runtime trainable counts are 11,813,376
bridge parameters, 88,015,881 NCM parameters, and zero VQ parameters.
[W&B run](https://wandb.ai/giladland-university-of-oxford/Principled_BrainNCM/runs/ncm033-legacy56-one-epoch-s82).
Startup was delayed by shared-filesystem library reads; observed read counters
advanced and both released models initialized without a reported error. No
epoch-one generation score is available in this startup snapshot.

The first atomic `artifacts/NCM-033/resume.pt` was subsequently observed
(approximately 1.4 GB), confirming that the full-data optimizer loop reached
its checkpoint interval. The run remained RUNNING; no development endpoint
was available at this check. Full-state checkpoints retain exact continuation.

## NCM-033 epoch-one development endpoint — negative

The fixed one-epoch training budget completed all 4,076 optimizer updates on
32,602 training rows. `eval_000001.json` contains all 3,403 development rows
under every registered condition, with within-recording control maps:

| Condition | Strict content-word macro F1 |
| --- | ---: |
| Matched MEG prediction | 0.0101799434 |
| Circular | 0.0079049446 |
| Shuffled | 0.0063097212 |
| Absent | 0.0047463182 |
| Training-mean prediction | 0.0029676000 |
| Training-frequency lexical prior | 0.0436931545 |

The primary matched-minus-strongest-control margin is **−0.0335132112**.
Positive primary-margin recording groups: **0/8**. Matched outputs have zero
exact matches, adjacent repetition in 66.97% of rows, and 20.92% unique output
strings. Matched strict precision/recall are 0.0127345187 / 0.0090874549.

Matched scores exceed circular, shuffled, null, and mean conditions at this
point estimate, but fail the required comparison with the stronger lexical
prior. This is a negative exploratory epoch-one endpoint; it does not resolve
the longer-budget optimization question or establish absence of lexical
information in MEG. The legacy-encoder exposure qualification still applies.

At this inspection job 9193022 remained RUNNING, with best, last, and full
resume checkpoints saved. The final result/completion markers were absent;
checkpoint replay verification was still pending. Do not label the entire
run finalized until that verification and final artifact hashing complete.
No additional training, tuning, rerun, or protected-panel access was performed.

- [Full epoch-one evaluation](artifacts/NCM-033/eval_000001.json)
- [W&B](https://wandb.ai/giladland-university-of-oxford/Principled_BrainNCM/runs/ncm033-legacy56-one-epoch-s82)

## Finalized epoch-one result and registered epoch-20 extension

NCM-033 subsequently completed with scheduler exit 0 after 1:50:44. Its
checkpoint replay was identical, all 4,076 updates and 3,403 development rows
were complete, and immutable artifact hashes were written. The registered
one-epoch budget completed; the main optimization gate remains INCOMPLETE.
The negative scores above are unchanged. The sealed full-resume SHA-256 is
`4db40aab253f8d2f20e83d1b19d27ba22f5518e3358c975c4281d0454ebc7501`.

The user requested continuation to 20 total epochs. NCM-034 preserves the
NCM-033 model, optimizer, RNG, sampler, and completed cursor, and adds exactly
19 epochs on the same 32,602 training rows. All controls are evaluated on all
3,403 development rows at total epochs 5, 10, 15, and 20. Epoch 20 is the fixed
primary endpoint; intermediate scores cannot select a substitute endpoint.
VQ text model/codebooks and MEG encoder remain frozen.

The registered workflow permits at most four 12-hour allocations, automatic
full-state continuation only after verified scheduler/infrastructure failures,
and no test access. Checkpoint spacing is 500 updates plus epoch boundaries,
reducing shared-filesystem writes while retaining complete resume state.
Sixteen local boundary/continuation/recovery tests and ten corresponding ARC
tests passed; new sources compiled and the launcher passed shell validation.
Parent completion, replay, hash lineage, and scientific-recipe comparisons
passed registration preflight. Registration SHA-256:
`c356e8eee099dcc318f2dd750b12be5cd79efb96a3104898896da8dec1486a1f`.

- [Epoch-20 manifest](experiment-manifests/NCM-034.json)
- [Epoch-20 contract](experiment-manifests/legacy56_epoch20_v1.contract.md)

NCM-034 was submitted as scientific allocation **9193370**, with dependent
recovery check **9193371**. Both identities are recorded in
`campaign-status/legacy56_epoch20_v1/segment_01.json`. The recovery workflow
shares the same manifest and W&B run across operational resumes and stops
after the fixed endpoint or the registered allocation limit.

Live restore verification: allocation 9193370 is RUNNING on `htc-g011`
(Quadro RTX 8000). W&B initialized and `continuation_restore.json` confirms
epoch 1/update 4,076, all 198 AdamW states with step min/max 4,076, and restored
RNG. Trainable groups remain 11,813,376 bridge and 88,015,881 NCM parameters,
with zero trainable VQ parameters. No epoch-5 or epoch-20 score is available
at this startup check.
[W&B continuation](https://wandb.ai/giladland-university-of-oxford/Principled_BrainNCM/runs/ncm034-legacy56-epoch20-s82).

## 2026-10-27 progress: epoch 10 scored, epoch 11 running

NCM-034 has not reached its fixed epoch-20 endpoint. Allocation 9193370 is
RUNNING after approximately 6:40, with epoch 11 in progress and the latest
logged global update 42,500/81,520. Its registered recovery check remains
pending on the scientific allocation; no retry has been needed.

Both new evaluations contain all 3,403 development rows under all six
registered conditions, with 0/8 recording groups having positive primary
margins:

| Condition | Epoch 5 strict F1 | Epoch 10 strict F1 |
| --- | ---: | ---: |
| Matched | 0.0135673211 | 0.0144636449 |
| Circular | 0.0084719118 | 0.0070194064 |
| Shuffled | 0.0059827709 | 0.0052581878 |
| Absent | 0.0067362707 | 0.0243953314 |
| Training-mean prediction | 0.0066033391 | 0.0226351810 |
| Training-frequency prior | 0.0436931545 | 0.0436931545 |
| Primary margin | −0.0301258334 | −0.0292295097 |

Matched strict F1 has increased from the epoch-one 0.0101799434, but epoch
10 still loses to the null, mean-prediction, and frequency controls. Matched
adjacent repetition is 49.75% of rows (66.62% at epoch 5; 66.97% at epoch 1),
with zero exact matches and 52.04% unique output strings at epoch 10.
These are negative intermediate development results, not the epoch-20 outcome
or a completed negative optimization result. The registered recipe, endpoint,
controls, and protected-data boundaries remain unchanged.

- [Epoch 5 evaluation](artifacts/NCM-034/eval_000005.json)
- [Epoch 10 evaluation](artifacts/NCM-034/eval_000010.json)

## 2026-10-27 Sherlock1 sessions 11/12 fixed diagnostic

The preserved 425-row `56xy56zr` cache was verified against the canonical
event archives. It is exactly 217 Sherlock1 session-11 sentences plus 208
session-12 sentences, with all 425 strings unique and zero strings shared
between sessions. Earlier NCM-017/019 records incorrectly called the complete
cache session 11. NCM-019 therefore used both sessions, but it is not an
ancestor of NCM-033/034. The current NCM lineage excluded both sessions from
its 32,602-row training pack and 3,403-row development panel.

NCM-043 prepared the corrected prediction-only panel (job 9194259). NCM-044
evaluated immutable checkpoints at epochs 1, 5, 10, and 15 together (job
9194280, scheduler exit 0, 17:59). These are encoder-unseen but historically
exposed diagnostics, not untouched-test or formal held-MEG evidence.

| Epoch | Matched F1 | Circular | Shuffled | Absent | Mean | Frequency | Primary margin |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | .003848 | .001500 | .001751 | .003056 | .007646 | .026791 | −.022943 |
| 5 | .004096 | .003548 | .000556 | .003899 | .000784 | .026791 | −.022695 |
| 10 | .005937 | .004700 | .002377 | .013593 | .011160 | .026791 | −.020855 |
| 15 | .005259 | .002339 | .001700 | .006390 | .001377 | .026791 | −.021532 |

Every primary margin is negative; each paired-bootstrap 95% interval excludes
zero. Epoch 10 has the highest matched content F1, followed by a decline at
epoch 15. Session-11 matched F1 is .003916/.006766/.008346/.006801 and
session-12 is .003777/.001311/.003423/.003651 at epochs 1/5/10/15. Only three
panel targets exactly overlap the NCM training text; removing them leaves the
conclusion unchanged.

Collapse improves strongly through training even though the primary endpoint
does not pass. Matched unique-output fraction is .388/.760/.838/.901 and
effective modes are 90/255/311/352. Top-5 concentration falls
.247/.122/.089/.068. Adjacent-token repetition falls .689/.595/.468/.475,
with a small reversal at epoch 15; top-1 concentration similarly reaches its
minimum at epoch 10 (.0235) before .0259 at epoch 15. Thus broad output
diversity continues to improve through epoch 15, while some repetition and
content measures peak at epoch 10.

- [NCM-044 W&B](https://wandb.ai/giladland-university-of-oxford/Principled_BrainNCM/runs/ncm044-sherlock12-e1-e15-s82)
- NCM-044 result SHA-256: `24370f96015263a43ac96a2191afec42726a97c8c0a387cf7703d8850ed60de2`

### Epoch 20

NCM-045 completed the fixed post-hoc epoch-20 evaluation in job 9196536.

| Epoch | Matched F1 | Circular | Shuffled | Absent | Mean | Frequency | Primary margin |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | .007701 | .002963 | .002738 | .004664 | .000784 | .026791 | −.019091 |

Matched F1 is the best of the five measured checkpoints, and both sessions
improve: session 11 reaches .009633 and session 12 .005684. The registered
margin against the frequency prior remains negative, with paired-bootstrap 95%
CI [−.025963, −.011981] and probability of a positive margin 0. A post-hoc
paired diagnostic does show matched above circular (difference .00474; 95% CI
[.00048, .00924]) and shuffled (difference .00496; 95% CI [.00074, .00952]),
which is evidence of sentence-specific conditioning relative to permutation,
but not enough to beat the strongest registered control.

Collapse is mixed relative to epoch 15. Unique-output fraction slips from .901
to .887 and effective modes from 351.58 to 348.09, while top-1 concentration
improves from .0259 to .0188 and adjacent repetition from .4753 to .4447. The
model has not shown a clean monotonic disappearance of collapse through epoch
20, although content and two concentration/repetition measures improve.

- NCM-045 result SHA-256: `a79861bc5a75443a0afb94f485e748978d0b90c0fa2907aaafecf5c8fc5d10c9`
