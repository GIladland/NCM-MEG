# BrainNCM experiment harness

Contract date: 2026-10-25. Status: defined; assets and runtime checks pending.

## Objective and governing decisions

Generate readable short Sherlock sentences whose literal content depends on the
input MEG. The initial route is:

```text
MEG -> frozen MEG2SEM -> normalized predicted ADA -> learned continuous prefix
    -> NCM code generation -> frozen NCM text decoder -> generated sentence
```

The following decisions supersede the earlier proposal's exact-ADA generation
capacity stage and the handoff note's suggestion of exact-ADA generation controls.

1. Every positive-condition generation, including training capacity checks,
   uses a representation predicted from MEG. Exact text-derived ADA must never
   enter a generation evaluation, even under an oracle label.
2. Final-test data remain unused throughout development. Their only scientific
   use is the preregistered final evaluation after all earlier gates pass.
3. The verified historical development population is 400 rows. Use it for
   validation. Do not split it into validation and an allegedly untouched test.
4. Use a new, audited recording panel for final testing. If the retained encoder
   has seen those recordings or their derivatives, train a replacement with the
   same registered recipe and proper exclusions before proceeding.
5. Advance through the stages below in order. This contract authorizes neither
   an experiment launch nor opening existing protected datasets by itself.

Here, "holdout" means the final-test panel. Validation is deliberately inspected
for selection and is never described as independent confirmation. Raw MEG is
read by MEG2SEM to obtain predictions; the text generator receives predicted ADA.

## Data boundary and exposure

| Population | Known size | Permitted use |
| --- | ---: | --- |
| Original PBD training rows | 11,315 | Training and explicitly fitted capacity checks |
| Historical PBD development panel | 400 | Validation, debugging, model and decoding selection |
| Old Sherlock9 confirmation panel | 188 | Previously opened historical evidence; excluded from the initial NCM campaign |
| Prospective final test | Not yet assigned | One locked final evaluation only |

The user's approximate 440-row recollection is not an asset manifest. Verify
actual row IDs and counts in the asset audit; stop on disagreement rather than
manufacturing rows, silently dropping rows, or assuming a new split. If a true
440-row asset is found, audit every row's history and version this contract
before using it. Prior exposure cannot be erased by repartitioning.

The 400 validation rows already influenced PBD-038 checkpoint selection. The
ELF campaign also evaluated them extensively and fitted them in some downstream
experiments. Freeze PBD-038 epoch 24 for the initial NCM route; do not initialize
from PBD-060 or other models jointly fitted on the validation MEG.

Keep complete subject/session/task/run recording groups together. Exclude final
test recordings, overlapping raw windows, fitted derivatives, negative banks,
normalization statistics, and calibration artifacts from every fitted component.
Audit repeated sentences and substantial text overlap across recordings as well.
Splits must follow recording identity and provenance, not random sentence rows.

Default text policy: validation and test target text may be used only by the
scorer and prespecified eligibility audit, never to fit the bridge or NCM, build
a retrieval bank, choose examples, augment training, or provide a prompt. Cached
training text supplies supervised targets. Known-text decoding requires a
separate registered experiment and cannot be reported as unseen-text generation.
Public NCM pretraining exposure to Sherlock is unknown; distinguish exclusion
from our adaptation corpus from verified exclusion from all pretraining.

Do not open session10, MOTH test26, or any other protected legacy panel as a
convenient replacement. Select a prospective panel with an explicit provenance
audit; collect new recordings if no eligible existing panel remains. Aim for at
least five independent recording groups, with enough narrative rows to evaluate
the registered effect. Final inference needs recording-level replication.

Before lock, an asset custodian may produce a test inventory containing opaque
row IDs, group membership, eligibility decisions and hashes. Keep test signals,
targets, embeddings, distribution statistics and predictions unavailable to the
training/selection path. Eligibility rules must be fixed from training and
validation before the test inventory is made; never filter by test performance.

## Initial lineage and model interface

- MEG2SEM: PBD-038 epoch 24, with full path in
  `MEG2SEM_CHECKPOINTS_FOR_NEXT_PROJECT.md`.
- Required SHA-256:
  `6aac365a1b20825efff61760c58a853826578cbc87e1732f303b7c062d242c82`.
- Source assets:
  `/data/engs-pnpl/glandau/elf-cache/pbd001_simple_sentence_meg2sem_20261018/`.
  Reuse the audited row order, original sentence strings, MEG preprocessing,
  true-length masks and training-derived normalization.
- NCM source revision reviewed:
  `c70274273f489abc73832b2b98584a8483b6b203` in `HazyResearch/ncm`.
- Initial checkpoint: XSum tokenizer and generator as a matching pair. Record
  downloaded revision, file hashes and complete configuration before running.
- Preserve the shipped nine-level schedule
  `[4, 6, 10, 14, 20, 26, 32, 40, 48]`, 48 GPT-2 output positions and frozen
  codebooks. Measure length coverage before adaptation. Reserve space for EOS;
  never silently truncate targets or supply the target length at inference.
- Initial bridge: normalized 1,536-D predicted ADA -> MLP -> 16 continuous
  384-D prefix tokens -> existing NCM projection. Preserve the 512-position
  prefix layout initially and mask unused positions consistently.
- Include every predicted code level, including first-level queries and labels.
  `get_ncm_inputs()` currently drops first-level labels and requires adjustment.
- Keep the tokenizer and MEG encoder frozen and in evaluation mode initially.
  Train the bridge only; preserve gradients through the frozen NCM transformer.
  Fine-tuning NCM, changing prefix length, or changing the MEG encoder is a
  separate registered principal change with a new baseline comparison.

Free generation starts from NCM's learned queries and the predicted prefix.
Never initialize it with target codes at any level. No target words, target EOS
position, exact ADA, retrieved exact embeddings, sentence identifiers, chapter
identifiers, or timestamps may reach the generation interface. Subject metadata
required by the frozen MEG encoder stays inside that encoder.

## Allowed supervision and prohibited substitutions

Training uses training MEG predictions and training sentence VQ-code labels.
Exact training ADA may remain a supervised target inside a separately registered
MEG2SEM loss or numerical diagnostic; it is not an NCM conditioning input in the
initial campaign. There is no exact-ADA replay or exact-input generation stage.

Teacher forcing is allowed for the training loss. It is never a generation
result. Code reconstruction accuracy and decoder logits may be checked as
numerical plumbing diagnostics on training rows, but do not render or score a
target-code-conditioned sentence as evaluated generation.

Generation evaluation covers predicted matched inputs and registered negative
controls only. A retrieval system that replaces predicted ADA with exact ADA or
a stored sentence is outside this direct-generation experiment. Reranking may
not consult references, exact reference embeddings, or test-derived statistics.

## Sequential stage gates

Thresholds below are prospective campaign decisions, not previously established
NCM performance. Freeze the stage manifest before its first scientific update.
All capacity examples come from the training split and remain labeled fitted.

| Stage | Work | Required completion and gate |
| --- | --- | --- |
| 0 Assets and provenance | Verify row IDs, counts, recording splits, parent hashes, normalization, length coverage, code schedule and input provenance. Pin strict metric implementation. | Written audit with no unresolved overlap or exposure ambiguity. No validation/test generations. |
| 1 Technical smoke | Two train-only updates and a checkpoint save/reload using predicted ADA. Exercise matched, circular, shuffled and null routes. | Finite loss and outputs, nonzero finite gradients in each intended trainable group, identical greedy output after reload, correct masks and all nine output levels, no forbidden inputs. No lexical claim. |
| 2a Four-row capacity | Fit four deterministic, distinct narrative training sentences from predicted ADA. | Complete 5,000 optimizer updates. Selected fitted strict F1 >= .80 and margin >= .50 against every registered control. |
| 2b Thirty-two-row capacity | Restart from the same pretrained NCM initialization on 32 deterministic narrative training rows, spanning recordings. | Complete 10,000 optimizer updates. Fitted strict F1 >= .50 and margin >= .25 against every control. A four-row pass alone is insufficient. |
| 3 Full training and validation | Restart from the registered pretrained initialization. Train on training-only predicted conditions; select on the 400-row validation panel. | At least 30 completed epochs and five consecutive completed epochs of joint saturation, maximum 60 epochs. Validation strict F1 >= .05, worst-control margin >= .02, nondegenerate sentences, and positive margin in a majority of validation recordings. |
| 4 Development replication and lock | Repeat the selected scientific recipe with seed 83 after primary seed 82, without choosing the better seed. | Both seeds pass Stage 3. Freeze both checkpoints, preprocessing, metric, control maps, decoding, row eligibility, aggregation and final report protocol before test access. |
| 5 Final test | Run the frozen pipelines once on the prospective test panel with all controls. | Complete all registered rows/conditions/seeds. Apply the locked decision below. No test-driven tuning or selective rerun. |

Narrative capacity selection must exclude titles/chapter announcements and be
fixed using training text before any generations are inspected. Use a stable
sampling seed and store row IDs. If the subset cannot support a within-recording
derangement, use a declared global derangement for capacity only; full validation
and final tests require within-recording controls. Do not reuse capacity-fitted
bridge weights as the unreported initialization of full training.

Stage 3 saturation means no validation-margin improvement of at least .002 and
no new relative validation code-loss improvement of at least .1% over the last
five completed epochs. At epoch 60, absence of saturation is `INCOMPLETE`, not a
negative scientific conclusion; any extension requires registration before test
access. Select the greatest validation worst-control margin, break ties by
matched strict F1, then the earliest completed epoch. Preserve every operand.

A capacity failure first triggers inspection of gradients, masks, EOS, query
levels, labels and checkpoint compatibility. A scientifically completed failure
may motivate a separately registered bridge-plus-LoRA arm; it does not permit
silently unfreezing parameters or lowering the gate. A change to the model or
interface must repeat affected gates before proceeding.

## Realistic predicted conditions for full training

Capacity stages may use PBD-038 predictions on its own training rows: this tests
fit capacity only. The main full-training campaign uses recording-out-of-fold
predictions to reduce the gap between fitted and new-recording MEG predictions.

Create three fixed folds inside the 11,315 training rows, grouped by recording.
For each fold, train a MEG2SEM encoder from scratch with the registered PBD-038
recipe on the other folds. Exclude the scored fold from normalization,
calibration, negative banks and checkpoint selection. Do not warm-start these
encoders from PBD-038, which already saw those rows. Select fold checkpoints
using a fixed budget or an inner training-only validation split. The main 400
rows must not select fold encoders. Store which encoder produced every vector.

If these out-of-fold artifacts are unavailable, a separately labeled in-sample
predicted-condition pilot may run through capacity and exploratory validation.
It cannot satisfy the main Stage 3 gate or silently replace out-of-fold training.
Validation inference uses the frozen retained PBD-038; final inference requires
proof that its scored recordings were excluded from that encoder's lineage.

## Controls and paired evaluation

Use identical target rows, preprocessing, decoder, decoding settings and random
seeds for every condition. Change only the registered input assignment.

| Condition | Input |
| --- | --- |
| Matched | Each row's MEG-predicted ADA |
| Circular | Fixed one-row circular reassignment of predicted ADA within recording |
| Shuffled | Fixed seeded within-recording derangement, with no fixed points |
| Absent | Dedicated null prefix, trained through 10% condition dropout |
| Mean prediction | The mean predicted ADA computed from training conditions only |

Compute circular and shuffle maps in stable acquisition order and save them.
Never let shuffling change the references or reorder the scored targets. Do not
choose a favorable shuffle seed. At validation/test each recording needs at
least two eligible rows; fix eligibility before decoding. Audit overlapping
windows so adjacent circular inputs cannot be mistaken for independent evidence.

Also score a deterministic training-frequency lexical baseline with output
budget fixed from training data. It receives no row-specific reference or exact
ADA. This is a lexical-prior diagnostic, not a generated sentence. Include its
strict F1 in the worst-control comparison to prevent generic vocabulary from
passing the content gate.

Initial decoding is greedy, CFG off, one output per row and no reranker. Freeze
EOS/PAD handling and any repetition penalties from training/validation only.
Use independent parameter seeds 82 and 83; greedy sampling does not create
additional independent evidence through arbitrary sampling seeds. Stochastic
sampling, CFG, candidate count or reranking is a new registered decoding arm.

## Metrics and final decision

Primary metric: row-macro strict content-word F1 using the pinned
`core_lexical_v1` implementation from ELF's `scripts/strict_content_words.py`.
Record its file hash before Stage 0 passes; never substitute broad content F1.
Freeze normalization, empty-reference handling and the denominator in the audit.
Report rows with no eligible strict reference words separately, with their
prespecified scoring treatment; never drop rows based on output or condition.

```text
matched = strict_macro_F1(matched predicted ADA)
worst_control = max(circular, shuffled, absent, mean_prediction, frequency_prior)
primary_margin = matched - worst_control
```

Also report strict precision/recall, all-word F1, WER with insertion/deletion/
substitution counts, empty-output rate, repetition, nonzero-content row counts,
per-recording metrics and full generation tables. Show deterministic good,
middle and failed examples; examples cannot establish success. Cosine,
retrieval and teacher-forced code loss are diagnostics only.

Final aggregate: compute each seed's macro scores on the same rows, then average
the two seed scores for each condition before computing the worst-control
margin. Also publish each seed separately; neither seed may have a nonpositive
matched-minus-circular or matched-minus-absent margin.

A final pass requires aggregate matched strict F1 >= .05, primary margin >= .02,
readable nondegenerate outputs, positive per-recording primary margins in a
majority of recordings, and a positive paired 95% lower confidence bound for
matched minus the maximum registered control. Preregister 20,000 paired
recording-cluster bootstrap draws; preserve every condition and both seeds in
each draw and recompute the maximum control inside that draw. Report intervals
for individual comparisons too. Do not treat correlated sentence rows or two
training seeds as independent recording replications. With fewer than five
independent test recordings, report the test descriptively and label the
replication criterion unmet even when point estimates pass.

Lock readability assessment before test access: two raters, blinded to condition,
rate the same deterministically sampled 50 outputs per condition (or all if
fewer). A readable output is a coherent sentence without repeated-token collapse
or an empty string. Require at least 80% of matched outputs to pass both raters;
publish disagreements and the sample seed. This criterion is separate from
literal-content accuracy.

Passing supports direct MEG-predicted-representation-to-text generation on the
audited population, subject to the declared pretraining/text exposure. Failing
supports a negative conclusion for this registered pipeline only. Strong fitted
capacity with failed validation localizes a generalization/interface problem;
poor capacity leaves the decoder adaptation unresolved. Never infer absence of
lexical information in MEG from a failed model.

## Experiment records and execution discipline

Before each scientific run, create a machine-readable manifest under
`experiment-manifests/` containing all of the following. Its version and hash
must be saved with the checkpoint and run artifacts.

- Experiment ID `NCM-NNN`, stage, question, baseline and one principal change.
- Representation source; no-exact-generation policy; text-exposure policy.
- Parent paths, hashes, NCM revision/configuration, complete trainable/frozen
  parameter groups, preprocessing and normalization lineage.
- Train/validation/final-test roles and opaque split fingerprints, recording
  grouping, out-of-fold provenance, eligibility and leakage-audit reference.
- Controls, permutation maps, strict metric hash, aggregation, selection rule,
  thresholds, independent seeds, optimizer, schedule, batch/accumulation and
  completion budget or saturation rule.
- W&B project `Principled_BrainNCM`, group and explanatory run name; scheduler
  job ID when assigned; artifact root, checkpoint policy and source revision.
- Stage prerequisite artifacts and their pass/fail status; test lock state;
  input-route audit, checkpoint reload and gradient-smoke evidence.

Before any scientific launcher is usable, implement a preflight validator and
make the launcher call it both before submission and at job start. It must
reject missing manifest fields, changed hashes, forbidden conditioning sources,
split overlap, an unlocked test route, missing prerequisite gates and missing
out-of-fold provenance for the main Stage 3 run. A prose checkbox is not a
runtime safeguard. Until that validator exists and passes, no scientific launch.

Keep train, validation and test loaders separate. The training process must not
receive test paths or mount test contents. The generator accepts predicted
prefixes and control inputs; reference text/code labels belong to training or
the scorer, never the free-generation call. Keep test predictions embargoed
until checkpoints and the analysis contract are immutable.

Use unique run directories. Save resumable model, optimizer, scheduler, AMP,
RNG, sampler and completed-epoch cursor state; save selected and last checkpoints
with hashes. Resume interrupted runs with the same scientific settings and W&B
identity. A missing optimizer state is a warm start, not exact continuation.
Preserve the last valid checkpoint before storage cleanup. Re-run broader tests
only when code changes or new failures justify them.

Status vocabulary: `PLANNED`, `SMOKE_PASSED`, `RUNNING`, `INCOMPLETE`,
`INFRASTRUCTURE_FAILED`, `INVALID`, `COMPLETED_FAILED_GATE`, `PASSED_FITTED`,
`PASSED_VALIDATION`, `LOCKED_FOR_TEST`, `PASSED_FINAL`. A timeout, crash, missing
condition, unverified lineage or unsaturated endpoint is not a scientific pass.
Never replace a failed control with a more favorable one.

The final report records stage completion, selected checkpoint/update, every
condition/seed operand, primary margin and intervals, readability, evidence
label, data/source hashes, job and W&B links, artifact paths and the decision.
Report the direct W&B run link as soon as a run initializes. Final-test access
is a one-time logged event; after results are viewed, the panel is exposed.
Later methodological changes require a new prospective test. Operational
retries are allowed only to repair verified execution failure with identical
frozen scientific inputs and a documented result-access history.

## Initial ledger

| ID | Stage | Status | Principal work | Result |
| --- | --- | --- | --- | --- |
| NCM-001 | 0 | PASSED | Materialize original assets, exposure audit, pinned checkpoints, strict metric and prospective split inventory | 11,315 train and 400 development rows verified; 188 opened confirmation rows excluded; zero overlap; all source/model hashes passed; all 11,715 eligible sentences fit 48 target tokens; XSum revision `d342ce8aaea58830eef3b8ad473664673e41f692` |
| NCM-002 | 1 | SMOKE_PASSED | Two predicted-ADA bridge updates plus all registered free-generation controls and checkpoint replay | Job 9183607; finite loss 3.13745 to 3.11164; first gradient norm 13.97394; all nine levels; reload identical; no lexical claim; [W&B](https://wandb.ai/giladland-university-of-oxford/Principled_BrainNCM/runs/ncm002-s82) |
| NCM-003 | 2a | PASSED_FITTED | Four-row predicted-ADA soft-prefix capacity test, fixed 5,000-update budget | Job 9183612; selected update 100; matched strict F1 1.00, worst control 0.00, margin +1.00; checkpoint replay identical; fitted train sanity only; [W&B](https://wandb.ai/giladland-university-of-oxford/Principled_BrainNCM/runs/ncm003-s82) |
| NCM-004 | 2b | PASSED_FITTED | Thirty-two-row predicted-ADA soft-prefix capacity test, fixed 10,000-update budget | Job 9183631 completed all 10,000 updates; manifest SHA-256 `8fbccb59d2152dac7d399494693097b64aec1ae2fcd2583e63b13dc4b37c71a3`; selected update 4,000 matched strict F1 .97059, worst control .06513 (frequency prior), margin +.90546; all nine levels; first gradient norm 5.89832; reload identical; fitted train sanity only; [W&B](https://wandb.ai/giladland-university-of-oxford/Principled_BrainNCM/runs/ncm004-s82) |
| NCM-005 | 3-pilot | INCOMPLETE (negative pilot) | Fresh bridge on all 11,315 in-sample training predictions; generate and score all 400 development rows at four fixed epochs | Job 9184830 completed 10 epochs/3,540 updates; selected epoch 1 matched strict F1 .00615, frequency-prior F1 .04135, margin -.03520, 0/3 positive recording groups, zero exact matches, and identical checkpoint replay; no Stage 3 point signal. Manifest SHA-256 `f6417db18d9d1bf87face6a8dac8728e470c42d7f175b761e9e279a0f72ddb72`; exploratory development evidence only because recording-out-of-fold training predictions are unavailable; [W&B](https://wandb.ai/giladland-university-of-oxford/Principled_BrainNCM/runs/ncm005-s82) |
| NCM-006 | 3-pilot diagnostic | INFRASTRUCTURE_FAILED | Freeze the NCM-005 selected bridge; measure fitted-train generation, matched-versus-control teacher-forced losses, and post-generation ADA geometry | Job 9185402 was canceled after a verified `htc-g010` NFS stall with an empty artifact directory; identical retry 9185412 stopped before model loading because W&B rejected the already-created run ID under `resume="never"`; no scientific output |
| NCM-007 | 3-pilot | INFRASTRUCTURE_FAILED | Exact bridge-only continuation from the NCM-005 epoch-10 optimizer/RNG state through epoch 30 | Job 9185428 stopped before training on invalid CUDA RNG restore placement; no scientific output |
| NCM-008 | 3-pilot adaptation | INFRASTRUCTURE_FAILED | Fresh bridge plus rank-8 LoRA on all 48 NCM transformer attention/MLP projections for 10 epochs | Job 9185432 stopped on CPU/CUDA LoRA placement before its first update; no scientific output |
| NCM-009 | 3-pilot adaptation | INFRASTRUCTURE_FAILED | Fresh bridge plus full next-concept transformer fine-tuning for five epochs; VQ-VAE and MEG2SEM frozen | Job 9185433 stopped during trainable-group configuration before its first update; no scientific output |
| NCM-010 | 1 full-pipeline smoke | INFRASTRUCTURE_FAILED | Two train-only updates with bridge, full NCM transformer, VQ-VAE encoder/decoder, residual quantizer, and EMA codebooks adapted jointly | Job 9185441 stopped on an empty VQ-VAE optimizer group before its first update; no scientific output |
| NCM-011 | 3-pilot full pipeline | INFRASTRUCTURE_FAILED | Joint three-epoch training of the entire NCM stack on all 11,315 predicted-ADA training rows | Job 9185442 never started because the NCM-010 after-ok dependency was unsatisfied |
| NCM-012 | 3-pilot | INCOMPLETE (negative pilot) | Operational retry of NCM-007 with CPU-byte CUDA RNG restoration | Job 9187254 completed 30 epochs/10,620 total updates; epoch 30 matched strict F1 .00336, margin -.03799, 0/3 positive groups; registered selection remained epoch 1 at .00615 and -.03520; replay identical; [W&B](https://wandb.ai/giladland-university-of-oxford/Principled_BrainNCM/runs/ncm012-s82) |
| NCM-013 | 3-pilot adaptation | INCOMPLETE (negative pilot) | Operational retry of NCM-008 with device/dtype-preserving LoRA allocation | Job 9187255 completed 10 epochs/7,080 updates; selected epoch 10 matched strict F1 .00155, margin -.03980, 0/3 positive groups; replay identical; [W&B](https://wandb.ai/giladland-university-of-oxford/Principled_BrainNCM/runs/ncm013-s82) |
| NCM-014 | 3-pilot adaptation | INCOMPLETE (negative pilot) | Operational retry of NCM-009 with the external VQ-VAE correctly kept frozen | Job 9187256 completed five epochs/7,075 updates; selected epoch 5 matched strict F1 .00308, margin -.03827, 0/3 positive groups; replay identical; [W&B](https://wandb.ai/giladland-university-of-oxford/Principled_BrainNCM/runs/ncm014-s82) |
| NCM-015 | 1 full-pipeline smoke | SMOKE_PASSED | Operational retry of NCM-010 with all registered parameter groups enabled and full-state replay | Job 9187249 completed both updates with finite nonzero gradients in all three groups and identical full-state replay; [W&B](https://wandb.ai/giladland-university-of-oxford/Principled_BrainNCM/runs/ncm015-s82) |
| NCM-016 | 3-pilot full pipeline | INCOMPLETE (negative pilot) | Operational retry of NCM-011 gated on the corrected smoke marker | Job 9187253 completed three epochs/4,245 updates; selected epoch 3 matched strict F1 .00093, margin -.04042, 0/3 positive groups; full-state replay identical; [W&B](https://wandb.ai/giladland-university-of-oxford/Principled_BrainNCM/runs/ncm016-s82) |
| NCM-017 | 0 legacy diagnostic | PASSED | Build a sentence-disjoint NCM pack from all cached 56xy56zr epoch-152 session11 predictions | Job 9188124; all 425 unique sentences fit the 48-token schedule; fixed seed-82 split is 340 train/85 development with zero exact-text overlap; predicted-to-target ADA cosine mean .81923 overall and .82230 on development; target-derived ADA excluded from the conditioning pack |
| NCM-018 | 1 full-pipeline smoke | SMOKE_PASSED | Two full-stack updates on NCM-017 predicted ADA and complete-state replay | Job 9188133; finite nonzero first gradient norms: bridge 9.63112, NCM 10.48619, VQ-VAE 5.07490; greedy replay identical; [W&B](https://wandb.ai/giladland-university-of-oxford/Principled_BrainNCM/runs/ncm018-legacy-smoke) |
| NCM-019 | 3-pilot full pipeline | INCOMPLETE (negative diagnostic) | Fresh 30-epoch full-stack adaptation on 340 cached high-cosine predicted-ADA rows; score 85 sentence-disjoint rows at eight fixed epochs | Job 9188138 completed all 30 epochs/1,290 updates. Best epoch5 strict F1 .0120184 versus .0413027 frequency prior, margin -.0292843; absent F1 .0125703; replay identical. Legacy exposure-affected diagnostic only; no new session12 access. [W&B](https://wandb.ai/giladland-university-of-oxford/Principled_BrainNCM/runs/ncm019-legacy-full) |

## Evidence and implementation references

- Local parent record: `MEG2SEM_CHECKPOINTS_FOR_NEXT_PROJECT.md`.
- ELF scientific contract and completed evidence:
  `../BrainDiffusion/ELF/PROJECT_STAGE2_EXPERIMENT_HARNESS.md`.
- ELF Stage 1 lessons:
  `../BrainDiffusion/ELF/PROJECT_STAGE1_MASTER_REGISTRY_2026-10-18.md`.
- NCM paper: <https://arxiv.org/abs/2610.14162>.
- Reviewed generator:
  <https://github.com/HazyResearch/ncm/blob/c70274273f489abc73832b2b98584a8483b6b203/models/next_concept.py>.
- Reviewed checkpoint configuration:
  <https://github.com/HazyResearch/ncm/blob/c70274273f489abc73832b2b98584a8483b6b203/config/eval/xsum.yaml>.
- Reviewed training helper:
  <https://github.com/HazyResearch/ncm/blob/c70274273f489abc73832b2b98584a8483b6b203/models/vqvae.py>.

This project contract carries the user's stricter predicted-only generation
policy. Historical ELF oracle results remain historical evidence; they do not
authorize an exact-condition generation exception here.

## 2026-10-26 user-authorized full legacy56 corpus campaign

The user requested restoration of the retained `56xy56zr` model and prediction
export over the original Sherlock1-8 training corpus, explicitly excluding
Sherlock1 sessions 11 and 12, followed by bridge, transformer and VQ adaptation
comparisons. This is a new legacy diagnostic branch, not a change to the main
PBD-038 lineage or its formal out-of-fold requirements.

- Parent: epoch 152, SHA-256
  `1709db9d807dfb522da5a8b40e4a0f61229ee3cc85431a80a6cc6b4f29fbf74e`.
  The existing `wandb_run_eval_report.txt` labels this the retained
  nDCG-oriented checkpoint, selected by Pareto plus validation cosine >= .81.
  Do not select a different checkpoint using new generation outcomes.
- NCM-020 inventories and exports exactly the 92 original run-1 recordings
  listed by `brainncm/legacy56_policy.py`. Only book1 sessions1-10 are allowed;
  book1 sessions11/12 are forbidden for every run number. Sherlock9 is excluded.
  The approximate 30k sentence recollection is not a verified count.
- Preserve the original per-book standardization using pooled saved H5 channel
  statistics of those training recordings, clipping at 10, variable sentence
  windows capped at 2500 samples, the original one-sample fallback for zero
  duration, and the checkpoint's saved attention-mask flag. Record every
  adjusted/capped window. Read canonical source files only; no normalization
  fitting on excluded recordings and no source-file writes or downloads.
- Before inference, reserve one complete original training recording per book
  by the seed-82 SHA rule in the policy file. These eight recordings are NCM
  development only and were fitted by the legacy encoder: all full-corpus
  results remain `LEGACY_EXPOSURE_AFFECTED_DIAGNOSTIC`. Purge normalized exact
  and strong five-gram text overlaps from the NCM training subset. Preserve
  purged and overlength rows in the full predicted-ADA export; NCM eligibility
  is at most 48 GPT-2 tokens including EOS, without truncating target text.
- NCM-021/022/023/024: bridge-only smoke, four-row capacity, thirty-two-row
  capacity, full-data pilot. NCM-025/026/027/028: the same stages with the NCM
  transformer adapted. NCM-029/030/031/032: the same stages with the VQ text
  encoder/decoder, residual sampling modules and EMA codebooks also adapted.
  Every stage restarts with the released XSum pair and a fresh bridge; neither
  the 11k pilot nor NCM-019 supplies fitted initialization.
- Repeat smoke and both fitted gates for each arm, with the unchanged
  2/5,000/10,000-update budgets and .80/+.50 then .50/+.25 capacity thresholds.
  A failed gate stops that arm. Register and validate each stage before
  submission and again at job start. Full pilots run at least 30 epochs and
  seek five consecutive epochs of joint saturation, with a 60-epoch maximum.
  All controls and strict primary-metric rules above remain in force.
- Frozen encoder inference batch is 45. NCM microbatches are 8; fitted
  capacity uses gradient accumulation over the entire registered panel per
  optimizer update. Bridge/NCM/VQ learning rates are 3e-4/1e-5/1e-6,
  AdamW weight decay .01, gradient clipping 1, dropout .1, AMP off. Greedy
  decoding, CFG off, seed82. Seed83 replication is a subsequent registered
  gate if a development recipe qualifies; there is no automatic test access.
- Export checkpoints are manifest-bound recording chunks. Training checkpoints
  contain all model/buffer, optimizer, Python/NumPy/CPU/CUDA RNG, sampler/order
  and completed-cursor states. Interrupted lineages require exact continuation;
  never overwrite a manifest or substitute a warm start.

Exposure correction: the current NCM campaign has not newly read session12,
but older ELF records describe both Sherlock sessions11/12 as development
exposed (`MEG_CONTENT_DECODING_CLEAN_REGISTRY.md`, SLOT-018 paragraph, and
`MEG_T5_ELF_GENERATION_PLAN_2026-10-17.md`, selection section). Session11 also
supplied the 425 cached rows used by NCM-017/019. Excluding these recordings
now does not restore untouched status. Both stay unavailable to this training
campaign, and no corresponding signals, targets, embeddings, predictions or
summary statistics are opened as part of this export. No final-test or
held-recording-generalization claim is authorized by this branch.

## 2026-10-26 explicit one-epoch pilot exception

The user subsequently requested: "ok, can you please expedite even one epoch
of training on 32k and testing on holdout? (predicted meg)"

NCM-033 records this as a separately registered exploratory exception: one
fresh bridge-plus-NCM-transformer epoch on all 32,602 eligible NCM training
rows, then all controls on the 3,403 reserved development rows. The VQ text
model and MEG encoder remain frozen. Its export, transformer smoke, and
four-row fitted prerequisites passed; its pending 32-row gate is explicitly
waived for this pilot only. The one-epoch budget does not satisfy the normal
optimization or later evidence gates. NCM-020–032 retain their original
immutable budgets and prerequisites.

The requested "holdout" is implemented as the existing NCM development split;
it is not an independent MEG holdout or a final test. Protected recordings
remain closed. See `experiment-manifests/legacy56_one_epoch_v1.contract.md`,
`experiment-manifests/NCM-033.json`, and the dedicated fail-closed preflight in
`scripts/validate_legacy56_one_epoch.py`. Registration SHA-256:
`fec337aee7cf1aa0bd9cb7ca8480bc6354c97606eb1013105e7d430bb2d9a7e4`.
Submitted ARC/HTC job: 9193022. W&B run ID:
`ncm033-legacy56-one-epoch-s82`.

## User-authorized continuation to 20 total epochs

The user then requested: "ok, shall we see where are after 20 epochs? expedite
if needed?" NCM-033 completed its one-epoch budget and identical greedy replay;
its negative endpoint and artifacts remain immutable.

NCM-034 is a separately registered extension from that full model/AdamW/RNG/
sampler/cursor checkpoint: epoch 1/update 4,076 to epoch 20/update 81,520,
19 additional epochs. Its scientific recipe, predicted-MEG pack, controls,
metric, and protected-data boundaries remain unchanged. The exploratory
exception to the pending 32-row gate is extended for this run only. Epoch 20
is the fixed endpoint; complete development/control evaluations at 5, 10, 15,
and 20 are preserved without outcome-dependent changes to training.

Operational changes are registered up front: full-state checkpoints every 500
updates and at epoch boundaries, broad compatible-GPU eligibility, and at most
four 12-hour allocations. A bounded after-any workflow may resume identical
state only following TIMEOUT, NODE_FAIL, or PREEMPTED, with no scientific
endpoint already present. No automatic retry follows a model/scientific failure.

This remains a legacy exposure-affected development diagnostic, does not
satisfy the main 30–60 epoch gate, and cannot authorize final-test access.
See `experiment-manifests/legacy56_epoch20_v1.contract.md` and
`experiment-manifests/NCM-034.json`. Registration SHA-256:
`c356e8eee099dcc318f2dd750b12be5cd79efb96a3104898896da8dec1486a1f`.

Initial scientific allocation: 9193370; dependent recovery check: 9193371.

## 2026-10-27 user-authorized T5 and contrastive branches

After inspecting the epoch-1/5/10 collapse trajectory, the user directed: “do
the t5 control, and we can also try the contrastive loss on ncm and see how far
we can take it.” The same instruction emphasized that aggregate control F1 can
hide qualitatively different collapse, so every evaluation in these new branches
must preserve and report unique-output fraction, effective mode count, top-mode
concentration, empty outputs, and adjacent-token repetition. These are required
secondary diagnostics; strict content-word F1 relative to the strongest control
remains the registered selection endpoint.

NCM-035--038 are a staged direct-T5 branch. A fresh 16-token ADA prefix and all
T5-small parameters train only from the registered MEG-predicted ADA and
training-text teacher-forced labels. Historical exact-ADA-fitted T5 projectors
and checkpoints are prohibited. NCM-039--042 are a staged contrastive NCM
branch. Relative to the existing bridge-plus-transformer recipe, the sole
scientific change is a fixed weight-.20 hinge term requiring matched target-code
NLL to beat a seed-82 shuffled-condition NLL by .20 on non-dropped rows.

Both branches repeat smoke, four-row capacity, and thirty-two-row capacity from
their registered pretrained initialization before full 30--60 epoch saturation
training. A failed gate stops its branch. They use the existing 32,602/3,403
legacy split and all six controls. They remain exposure-affected development
diagnostics, open no protected test data, and cannot promote a formal Stage 3
claim. See `experiment-manifests/legacy56_t5_v1.contract.md` and
`experiment-manifests/legacy56_contrastive_v1.contract.md`.

## 2026-10-27 user-authorized Sherlock1 sessions 11/12 diagnostic

The user requested: “ok, so let's see the results on sherlock1 sessions 11/12
from epoch 1 to 15 please”. This explicitly authorizes opening these two
historical recordings for one fixed retrospective diagnostic of the current
NCM-033/034 lineage. It does not authorize training, normalization,
calibration, checkpoint selection, or debugging from their outcomes.

The preserved 56xy56zr epoch-152 cache contains exactly the union of the 217
Sherlock1 session-11 sentence events and the 208 session-12 sentence events.
All 425 sentence strings are unique, the cache and source-event multisets match
exactly, and there is no sentence shared between sessions. This corrects the
NCM-017/019 metadata, which mislabeled all 425 cached rows as session 11.
NCM-019 therefore used both sessions, but it is not an ancestor of the current
NCM-033/034 lineage. NCM-033/034 excluded both sessions from training,
normalization, development evaluation, and fitted initialization.

NCM-043 prepares a corrected scorer panel from the already frozen
MEG-predicted ADA cache. It never parses or exports cached target ADA. NCM-044
then evaluates the fixed epoch 1, 5, 10, and 15 checkpoints together, with no
outcome-dependent checkpoint choice. All six registered routes, per-session
strict content F1, strongest-control margin, complete generations, secondary
word metrics, and collapse diagnostics are mandatory. Results must be labeled
`ENCODER_UNSEEN_HISTORICALLY_EXPOSED_DIAGNOSTIC`; they are neither untouched
test evidence nor formal held-MEG evidence. See
`experiment-manifests/legacy56_sherlock12_fixed_eval_v1.contract.md`.

NCM-043 completed job 9194259 and sealed the 217/208-row corrected panel.
NCM-044 completed job 9194280 with all four fixed checkpoints and all six
conditions. Matched strict F1 at epochs 1/5/10/15 was
.003848/.004096/.005937/.005259; the frequency prior was .026791 throughout,
so every primary margin was negative with a paired-bootstrap 95% interval
below zero. Matched unique-output fraction improved
.388/.760/.838/.901 and effective modes 90/255/311/352. Content peaked at
epoch 10 and declined at epoch 15; broad collapse continued to improve, while
adjacent repetition and top-1 concentration showed small epoch-15 reversals.
NCM-044 result SHA-256:
`24370f96015263a43ac96a2191afec42726a97c8c0a387cf7703d8850ed60de2`.

## 2026-10-27 user-authorized Sherlock1 sessions 11/12 epoch-20 diagnostic

The user explicitly requested: “please give me sessions 11/12 to for epoch-20.”
This authorizes one additional evaluation of the already trained, immutable
NCM-034 epoch-20 checkpoint on the corrected NCM-043 panel. Because the panel
was already opened for NCM-044 epochs 1/5/10/15, NCM-045 is a post-hoc
diagnostic and cannot be described as preregistered, untouched-test, or formal
held-MEG evidence. No training, calibration, normalization, checkpoint
selection, or debugging from these outcomes is allowed.

The user also set a standing reporting preference: for legacy work, including
56x runs, foreground Sherlock1 sessions 11/12 as the held-out diagnostic and
provide pooled, per-session, control, uncertainty, and collapse details.
Development-panel metrics must not be substituted when answering questions
about legacy held-out performance.

NCM-045 infrastructure attempt 9196413 used the 10-minute development queue
and timed out during generation after writing only `runtime.json`; it produced
no generations, metrics, or panel outcome. Its artifact directory is preserved
as `artifacts/NCM-045_attempt_9196413`. Recovery attempt 1 keeps the same
manifested checkpoint, panel, controls, seeds, decoder, and evaluator, skips
the avoidable node-local XSUM copy, and records W&B offline for later sync.

Recovery attempt 1, job 9196480, also timed out during generation and wrote
only `runtime.json`; no generations, metrics, or panel outcome were produced.
Recovery attempt 2 may seal a successful full parent-hash preflight outside
the GPU allocation and have the evaluator verify the exact sealed manifest
SHA-256 at runtime. This removes repeated infrastructure work only. All
scientific inputs, decoding, controls, and metrics remain unchanged.

Recovery attempt 2, job 9196506, timed out after writing only `runtime.json`;
it produced no generations or scientific metrics. Recovery attempt 3 is job
9196536 in a 20-minute short allocation with the same sealed manifest and
scientific lineage.

Recovery attempt 3 completed in 10m36s. On all 425 Sherlock1 sessions11/12
rows, epoch-20 matched strict F1 is .0077005 versus .0029628 circular,
.0027380 shuffled, .0046639 absent, .0007843 mean-prediction, and .0267914
frequency prior. The registered strongest-control margin is therefore
-.0190909 (paired-bootstrap 95% CI [-.0259631, -.0119808], probability positive
0). Session-11 matched F1 is .0096331 on 217 rows; session-12 is .0056843 on
208 rows. Matched diversity is 377/425 unique outputs, effective modes 348.09,
top-mode fraction .01882, and adjacent-repeat row fraction .44471. Relative to
epoch 15, content improved while unique fraction and effective modes slipped
slightly; top-mode concentration and adjacent repetition improved. This is a
completed historically exposed post-hoc diagnostic, not formal held-MEG or
final-test evidence.

## 2026-10-27 raw-MEG conformer → bridge → NCM 60k campaign

The user requested a full MEG2SEM conformer, the best existing bridge, and NCM
on short Sherlock sentences with a 60k schedule. Here `60k` is registered as
60,000 optimizer updates: the audited raw short-sentence training population is
11,315 rows, not 60,000 distinct sentences.

The campaign uses the PBD-038 conformer architecture with a fresh seed-82
initialization. It does not load PBD-038 fitted weights because that checkpoint
was selected using the historical sessions11/12 development rows. The bridge
and complete next-concept transformer initialize from the fixed NCM-034
epoch-20 checkpoint; both remain trainable, together with every conformer
parameter. The VQ text autoencoder and codebooks remain frozen. Exact text ADA
and VQ codes are training labels only and can never enter free generation.

NCM-046 completed the stage-0 audit in recovery job 9196599. All 11,315 source
training rows satisfy the 48-token rule, none exactly overlaps the sessions11/12
endpoint text, and the short historical endpoint contains 94 rows: 55 from
session 11 and 39 from session 12. Its inherited per-recording preprocessing
and earlier architecture development mean this endpoint remains historically
development-exposed, not prospective final-test evidence.

NCM-047, NCM-048, and NCM-049 are respectively the four-row/5,000-update gate,
32-row/10,000-update gate, and all-row/fixed-60,000-update run. Each restarts
independently from the same registered initialization; capacity-fitted weights
are never promoted. Failed gates stop dependent stages. Sessions11/12 stay
closed during optimization and are generated only once at NCM-049 update
60,000. See `experiment-manifests/raw_meg_conformer_ncm_60k_v1.contract.md`.

NCM-047 job 9196651 completed and passed its fitted four-row gate. At update
500, matched strict F1 was .95; at the fixed update-5,000 endpoint it was 1.0
with margin +.75. This is fitted plumbing/capacity evidence only.

Before NCM-048 or NCM-049 launched, a preflight found that their original
registration serialization omitted the explicit top-level text-exposure policy
and prerequisite mirror. Both manifests were corrected before launch; their
data, models, initializations, budgets, controls, metrics, and gates did not
change. The same omission remains recorded in the already-running NCM-047
manifest rather than being rewritten mid-run; its immutable campaign contract
and runtime generation prohibition already contain the corresponding rules.
NCM-048 job 9199145 started after successful completion of NCM-047. The
original pending NCM-049 job 9199147 was cancelled before launch and produced
no updates or artifacts. NCM-049 now uses three exact-resume 12-hour scheduler
segments: jobs 9199791, 9199792, and 9199793 end at updates 20,000, 40,000, and
60,000. The first depends on NCM-048; each later segment depends on its prior
segment. Full conformer/bridge/NCM state, optimizer, learning-rate scheduler,
all RNG states, epoch, row order, and cursor persist across boundaries. Only
update 60,000 opens sessions11/12 and constitutes a scientific endpoint. The
runtime marker checks remain mandatory in addition to scheduler dependencies.

NCM-048 job 9199145 completed all 10,000 updates in 5h40m13s and passed its
fixed 32-row capacity gate. Matched strict F1 is .90251 versus .06535 for the
strongest control (frequency prior), for margin +.83715. This is fitted
capacity evidence only.

## 2026-10-28 user-authorized raw-MEG per-epoch historical diagnostic

After NCM-049 reached update 3,750 in epoch 3 without opening sessions11/12,
the user requested validation on the held recordings after every epoch.
NCM-049 jobs 9199791/9199792/9199793 were cancelled; only the first had run
(1h02m03s), and none opened or generated the held panel. Its incomplete
artifacts and exact registered manifest are preserved.

NCM-051 restarts independently from the same registered fresh conformer and
NCM-034 bridge/NCM initialization; it does not resume NCM-049 weights. It keeps
the fixed 60,000-update budget and 20k/40k/60k exact-resume infrastructure
segments. After every complete training epoch, it evaluates all 94 eligible
historical sessions11/12 rows (55/39), preserving all controls, pooled and
per-session strict F1, bootstrap uncertainty, full generations, secondary
metrics, and collapse diagnostics. It also evaluates the fixed update-60,000
endpoint. These outcomes are historically exposed post-hoc diagnostics and
cannot select, stop, or alter training. All Python/NumPy/Torch/CUDA RNG states
are restored after each diagnostic. The registered manifest SHA-256 is
`b4168461f933e9251c722a6d9c3356366fcb62eaeac5b62c1074b1297bfadaac`.
Jobs 9200012, 9200013, and 9200014 are queued for the three scheduler segments.

NCM-051 job 9200012 passed its manifest preflight but failed before creating
its output directory or completing any optimizer update: the trainer compared
the registered `raw_meg_conformer_ncm_60k_per_epoch_v1` campaign against the
older non-per-epoch campaign literal and raised `ValueError("wrong campaign")`.
No held-panel generation occurred. The failed manifest, job, and logs remain
preserved as an infrastructure failure.

NCM-054 is the operational recovery with unchanged data, initialization,
optimizer, 60,000-update budget, per-epoch diagnostic schedule, controls, and
seeds. Its only code correction is the campaign guard literal. It restarts from
the registered fresh initialization because NCM-051 completed zero updates.
Manifest SHA-256: `f121c03291f8767bb10e460fbff64bd19fd7d8dc736712c4b8e33c27b0250296`.
The corrected 20k/40k/60k dependency chain is jobs 9200131, 9200132, and
9200133. The unusable NCM-051 dependent jobs 9200013/9200014 were cancelled.
NCM-054 job 9200131 passed the sealed preflight and started on `htc-g079`, but
the user then requested the full historical development panel in addition to
the 94-row sessions11/12 subset. Jobs 9200131/9200132/9200133 were cancelled;
the first had run 5m06s but had not created its output directory, completed an
optimizer update, or opened a held panel. NCM-054 remains a canceled scope
replacement, not an optimization result.

NCM-055 restarts from the same fresh initialization with unchanged training
science and a dual observation-only diagnostic. The complete fresh conformer,
inherited NCM-034 bridge, and inherited complete next-concept transformer are
trainable; the VQ text autoencoder, codebooks, and tokenizer remain frozen.
Free generation receives only conformer predictions from raw MEG or a
registered control route. Target ADA and VQ codes remain auxiliary or
teacher-forced training labels and scorer inputs.

After each complete epoch, NCM-055 generates the complete training-excluded
historical development split once: 400 rows comprising Sherlock1 session11
(55), Sherlock1 session12 (39), and Sherlock8 session6 (306). It reports both
the full 400 and the prespecified 94-row sessions11/12 subset from the identical
generation pass. An exact `(session, target text)` multiset audit maps all 94
rows one-to-one into the 425-row legacy sessions11/12 panel, with zero missing
or duplicate keys. Cross-model comparisons restrict legacy outputs to these
identical 94 rows; the raw 94-row score is never compared directly with pooled
425-row legacy metrics.

The expanded panel has zero normalized exact training-text matches. Twenty-four
rows share at least one normalized five-gram with training (2 session11, 1
session12, 21 Sherlock8 session6); all 400 remain prespecified and are preserved
with this audit rather than filtered after outcomes. NCM-055 manifest SHA-256:
`f95208ba1f6991f5b8d85adb18881308ea36b65205bdd3cce0433bd0f2fbc06d`.
The manifest passed its full remote parent-hash preflight. Its exact-resume
20k/40k/60k scheduler chain is jobs 9200219, 9200220, and 9200221.

## 2026-10-28 user-authorized legacy epoch-20 to epoch-50 continuation

The user requested that the previous legacy run continue from epoch 20 to
epoch 50 overnight. NCM-050 is a full-state continuation of NCM-034 from its
epoch-20 `resume.pt`: bridge and complete NCM parameters, optimizer, RNG state,
sampler order, and update cursor continue exactly from update 81,520. The fixed
endpoint is epoch 50/update 203,800, for 122,280 additional optimizer updates.
Epochs 30 and 40 are descriptive training-development snapshots only and do
not select or stop the run.

NCM-050 is post-hoc because the epoch-20 sessions11/12 diagnostic has already
been viewed. It can describe whether the already observed legacy trend
continues, but it is not prospective final-test evidence. Its manifest passed
the full parent-hash and exact-resume preflight. Job 9199163 was cancelled
during that preflight, after 1m11s and before any artifact or optimizer update,
when the user added the requirement to retain sessions11/12 metrics after
every epoch.

The revised NCM-050 registers diagnostics on the already exposed 425-row
sessions11/12 panel after every completed epoch 21 through 50. Each epoch
preserves all six conditions, pooled and per-session strict content-word F1,
paired-bootstrap uncertainty, full generations, secondary metrics, and
collapse diagnostics. These measurements are observation-only: they cannot
select a checkpoint, stop training, change a loss or hyperparameter, or enter
normalization or calibration. The runner snapshots and restores Python,
NumPy, CPU Torch, and CUDA RNG state around each diagnostic so the continuation
optimization path remains identical. The panel trajectory is explicitly
historically exposed and post-hoc. Its added evaluation cost is covered by a
three-segment scheduler plan ending at epochs 30, 40, and 50. The revised manifest passed the complete
parent-hash and exact-resume preflight (SHA-256
`4432d65e2db2d09fab31851b38c5757372c91c6776f945b1985067d884f0ce47`).
The original pending 24-hour job 9199786 was cancelled before start and
produced no artifacts. Exact-resume 12-hour jobs 9199795, 9199796, and 9199797
are queued for epochs 20→30, 30→40, and 40→50. The sessions11/12 trajectory
remains continuous across segments and cannot select or stop the run.

NCM-050 segment job 9199795 completed epochs 21–30, and exact-resume segment
9199796 is running epochs 31–40 on `htc-g063`; job 9199797 remains chained for
epochs 40–50. Complete sessions11/12 diagnostics currently exist through epoch
34. Epoch 29 first exceeded the epoch-25 peak (.010038 versus .008882), and
epoch 34 established a new matched strict-F1 peak of .012033: 19.9% above
epoch 29 and 35.5% above epoch 25. The epoch-34 session operands are .011325
for session11 and .012772 for session12. Diversity remains noncollapsed at
.9529 unique outputs, 388.84 effective modes, and .0141 top-mode fraction.

The trajectory remains fluctuating rather than monotonic: epochs 31–34 score
.010274/.007121/.009018/.012033. At epoch 34 matched beats circular (.001737)
and shuffled (.004591), but absent (.024004) and the fixed frequency prior
(.026791) remain stronger, so the registered strongest-control margin is still
negative (-.014758). Preserve every epoch through 50 to determine saturation;
do not select or stop from the observed trajectory.
Epoch 35 subsequently dipped to .006197 (session11 .008038, session12 .004277)
while diversity remained high (.9506 unique, 387.98 effective modes), further
confirming that the content trajectory is noisy rather than monotonic.

## 2026-10-28 post-hoc epoch-25 BERTScore diagnostic

At the user's request, NCM-052 compares the already generated NCM-050 epoch-25
matched and within-session circular outputs against the same 425 Sherlock1
sessions11/12 references. It performs no training, generation, calibration, or
checkpoint selection. The registered diagnostic uses RoBERTa-large layer 17,
no IDF, English baseline rescaling, and a 20,000-draw paired row bootstrap.

Matched rescaled BERTScore F1 is -.078766 versus -.105588 circular, a paired
difference of +.026822 (95% bootstrap interval [.015764, .037930]); all 20,000
bootstrap differences are positive. In the equivalent raw BERTScore scale,
the scores are .817932 versus .813405, difference +.004527 (interval
[.002661, .006402]). Matched exceeds circular on 254/425 rows. The raw paired
advantage is positive in session11 (+.005237) and session12 (+.003786).
This is a small but stable contextual-similarity advantage on a historically
exposed post-hoc diagnostic; it does not replace the strict content endpoint.
The sealed result is `artifacts/NCM-052/result.json`.

NCM-053 applies the identical scorer to the fixed shuffled control. Matched raw
BERTScore F1 is .817932 versus .813774 shuffled, difference +.004158 (paired
95% interval [.002358, .005979]); 236/425 rows favor matched. The corresponding
rescaled difference is +.024638 [.013972, .035425], with all 20,000 bootstrap
differences positive. This advantage is slightly smaller than matched versus
circular because shuffled itself scores slightly above circular. Both sessions
retain positive matched-minus-shuffled differences.

## 2026-10-28 post-hoc NCM-055 epoch-9 full-400 metric diagnostic

At the user's request, NCM-056 scores all six already generated conditions on
the immutable NCM-055 epoch-9/update-12,735 full historical 400-row panel.
It performs no training, generation, calibration, or checkpoint selection.
The manifest SHA-256 is
`ec8a83cc7d1e59d0b88104ccf629d97599789e1a4e4b37f86a499eb72e7f61ae`.
The runtime parent/source-hash preflight passed. Scoring uses the same cached
RoBERTa-large revision `722cf37b1afa9454edce342e7895e588b6ff1d59`, layer 17,
no IDF, English baseline rescaling, and a 20,000-draw seed-82 paired row
bootstrap. All scorer parameters are frozen; the prospective final test stays
closed. Manifest, input hash, per-row scores, all controls, per-recording
results, package/model provenance, and baseline hash are preserved locally.

Matched all-word macro F1 is .0758511 and pooled WER is 1.070766 (3,126
substitutions, 497 deletions, 417 insertions over 3,773 reference words).
Matched BERTScore F1 is .8279096 raw and -.0196483 baseline-rescaled.
Raw BERTScore F1 for circular/shuffled/absent/mean/frequency is respectively
.8261889/.8262056/.8227758/.8213750/.8051117. Matched-minus-circular is
+.0017208, paired row-bootstrap 95% interval [-.0003103, .0037504];
matched-minus-shuffled is +.0017041 [-.0002945, .0037057]. Both intervals
include zero. Matched-minus-absent is +.0051338 [.0031366, .0071367].
These are historically exposed descriptive metric diagnostics; BERTScore
does not replace strict content F1 (.0094104) or its negative strongest-control
margin. The sealed result is `artifacts/NCM-056/result.json`.

## 2026-10-28 post-hoc epoch-9 versus epoch-40 aligned comparison

At the user's request, NCM-057 compares NCM-055 epoch9/update12,735 with
NCM-050 epoch40/update163,040 on exactly 94 common Sherlock1 sessions11/12
references, mapped uniquely by `(session, target text)`. It preserves all six
original conditions, reuses the immutable NCM-056 per-row BERTScores for the
raw-MEG run, and applies the identical frozen scorer to the legacy outputs.
Both parent/source hash checks and the exact 94-row mapping preflight passed.
Manifest SHA-256:
`d86971c6551ae215692e381d3beeca20a3e9368dfd712be452909af65897d096`.
No training, generation, checkpoint selection, or prospective test access occurs.

On these identical 94 rows, raw-MEG epoch9 versus legacy epoch40 matched
metrics are respectively: WER 1.0683845/1.0426165; all-word macro F1
.0796871/.0843151; strict content F1 .0131206/.0229922; raw BERTScore F1
.8208698/.8260105 (rescaled -.0613597/-.0309010). The raw paired BERTScore
difference, epoch9 minus epoch40, is -.0051406, with descriptive 20,000-draw
paired-row bootstrap interval [-.0089381, -.0013806]. Legacy epoch40's
absent and mean controls both score .8308510 raw BERTScore, above matched.
Each lineage retains its original registered control assignments; only matched
inputs and references are directly aligned across models. Neither matched
strict F1 exceeds its own training-frequency control on these rows. These are
historically exposed cross-pipeline diagnostics with different training budgets,
not a within-model learning curve. Result: `artifacts/NCM-057/result.json`.

## 2026-10-28 user-authorized minimum-50-epoch saturation continuations

The user requests both current lineages continue until saturation after at
least 50 completed epochs, with pending work expedited. Original NCM-050 and
NCM-055 registrations and endpoints remain immutable. NCM-058 continues the
exact NCM-050 epoch50/update203800 state. NCM-059 continues the exact NCM-055
update60000 state, including its partial epoch43 cursor and scheduler. The
60k schedule covers approximately 42.4 epochs; it does not itself meet the
new minimum. NCM-059 retains the original cosine horizon60000 and its0.1
learning-rate floor beyond that horizon; it neither restarts nor stretches it.

The new contract is `experiment-manifests/saturation_extensions_v1.contract.md`.
Historical stopping uses the original 425 sessions11/12 rows for legacy and
the full400 for raw-MEG, with the94-row subset retained descriptively. Under
this explicit user override, these exposed development panels may determine
the newly registered stopping point, but never enter training or conditioning.
Stop after at least50 epochs and five consecutive completed epochs without a
new margin gain >=.002, a new matched strict-F1 gain >=.002, or a relative
validation-code-loss improvement >=.1%, relative to the best preceding values.
All operands and conditions remain preserved. Saturation is a plateau label,
not a scientific pass. The initial extension authorization is registered through
epoch100; lack of saturation there is INCOMPLETE and needs another duration
registration. No prospective final-test access is authorized.

Both complete parent/source/data-hash preflights passed before submission.
The runtime additionally requires each parent endpoint result, verifies the
full-state cursor, and seals the future endpoint checkpoint hash before any
extension update. Source parent checkpoints remain unchanged. Eight local
tests passed, covering premature-stop prevention and preservation of optimizer,
RNG, partial-epoch cursor, and learning-rate-scheduler state on lineage binding.
A prelaunch control-alias validator mismatch was corrected before submission;
it produced no updates. Initial registrations are preserved under
`campaign-status/saturation_extensions_v1/prelaunch/` remotely.

NCM-058 manifest SHA-256:
`4c971db7c3320d944081638685d4f1f9562f268f767ee4d1de64b72c1924b701`;
initial job9202672 depends on original NCM-050 job9199797. NCM-059 manifest
SHA-256:
`b5ab95ad903c7fc60203dcc739a89a0d563cff98fd5471d034e57f0de0d36d85`;
initial job9202673 depends on the preserved NCM-055 endpoint job9202668.
Successful four-hour scheduler chunks chain automatically, five legacy epochs
or four raw-MEG epochs per chunk. Failures preserve exact resume state and
stop chaining. W&B identities are `ncm058-legacy-saturation-s82` and
`ncm059-raw-saturation-s82` in `Principled_BrainNCM`; publish live links when
the training processes initialize.

Scheduler-only acceleration shortened pending legacy job9199797 from12h to4h
(its preceding ten-epoch segment took2h35m47s). NCM-055's active job9200219
was not interrupted. Its original pending jobs9200220/9200221 were canceled
before launch and replaced with six-hour jobs9202665/9202666/9202667/9202668,
ending at updates30000/40000/50000/60000. They preserve the same original
manifest, model, optimizer, scheduler, RNG, sampler and cursor; only allocation
boundaries change. The full registration, actual dependencies and IDs are in
`campaign-status/saturation_extensions_v1/`.

## 2026-10-28 user-authorized temporal-memory cross-attention pilot

The user requests temporal MEG memory on the current raw-MEG60k lineage for a
couple of epochs, measuring literal-content improvement. The current NCM-055
optimization and legacy continuation remain unchanged. New architecture arms
warm-start encoder/NCM weights from a sealed latest atomic NCM-055 checkpoint,
chosen independently of diagnostic outcomes: update19810, completed epoch14,
SHA-256 `7b778f6eca7e16c4cde7f19779238241538aa2c4370e1b9e634bf5e5359febac`.
They have fresh optimizers and are not described as exact training continuations.
Every fitted gate and full pilot restarts independently from that same snapshot;
no capacity-fitted parameters are promoted. Original source checkpoint remains
untouched. A login-node CUDA-library import failed during scalar metadata
inspection without any update; nonexecuting pickle-opcode inspection supplied
metadata, and GPU startup verifies full state identity before optimization.

The shared interface replaces row-specific ADA soft prefixes with32 learned
memory tokens and gated cross-attention after NCM blocks3/6/9/12. Both arms
retain the same learned null prefix, codebooks, frozen VQ text decoder, nine
code levels, model/parameter initialization, losses, seeds, batch and schedules.
Temporal memory comes from the conformer's192-dimensional sequence before
attention pooling, with its existing true-length mask. The paired comparator
uses its single pooled192-dimensional state through the exact same resampler
and cross-attention architecture. Thus the paired principal change is temporal
versus pooled memory. Semantic ADA targets remain training labels only. No
target code/text/ADA or target length enters free generation. Relative positions
within the MEG window are not acquisition timestamps or sentence identifiers.

The immutable protocol is
`experiment-manifests/temporal_meg_memory_cross_attention_v1.contract.md`.
All nine pre-submission full source/data/parent hash checks passed. Seven local
tests passed, covering padding invariance, empty-memory rejection, temporal
versus pooled distinction, cross-attention dependence/gradients, null-route
independence, encoder capture masks and adapter checkpoint replay.

NCM-060's train-only eligibility/source audit passed. Its pending CPU job9202845
was canceled before start to expedite the same lightweight hash/metadata audit
directly. It performed no model computation or generation. It verified11315
training/400 historical development rows with no row/recording overlap, and
pinned new narrative four-/32-row capacity selections and all hashes. After
its READY marker passed, the GPU smoke dependency was released. Operational
details are in `campaign-status/temporal_memory_pilot_v1/audit_execution.json`.

NCM-061 job9202846 is the paired two-update train-only technical smoke. The
temporal chain is NCM-062 job9202847 (four-row5000 updates), NCM-063 job9202848
(32-row10000 updates), and NCM-064 job9202849 (two additional full epochs,
2830 updates). The pooled chain is NCM-065 job9202850, NCM-066 job9202851,
and NCM-067 job9202852 with identical respective budgets. Fixed fitted gates
retain .80/+.50 and .50/+.25 thresholds; failed gates stop dependent work.
No validation generation occurs before these gates pass. Both pilots score all
400 rows after each epoch, preserving the94-row sessions11/12 subset, all six
conditions, strict metrics, margin, uncertainty, per-recording scores, WER,
all-word F1, collapse metrics and full outputs. NCM-068 job9202853 compares
both fixed epochs on identical references/maps and checks initial adapter hashes.
All job IDs and dependencies are in the campaign status directory. These are
historically exposed exploratory short-budget pilots, never a formal Stage3
or final-test pass. No prospective final test opens.

NCM-061 job9202846 subsequently completed both two-update arms successfully
on an L40S. Both have identical conditioning initialization SHA-256
`8b7c535c9fa09690973e34e61d0775b6f66d6d891f4479dbc1f1b5e80f4cb77f`.
All three intended trainable groups and all four individual cross-attention
adapters have finite nonzero first gradients; greedy free-generation checkpoint
replay is identical in both arms. Trainable counts per arm are conformer6882362,
base NCM88015881 and conditioning11322756. This is technical smoke evidence
only, not a content improvement. Live smoke runs:
<https://wandb.ai/giladland-university-of-oxford/Principled_BrainNCM/runs/ncm061-temporal-smoke-s82>
and
<https://wandb.ai/giladland-university-of-oxford/Principled_BrainNCM/runs/ncm061-pooled-smoke-s82>.

## 2026-10-28 diagnostic inference-mode correction

Source inspection while implementing temporal memory found that NCM-055 sets
NCM to train mode during optimization and does not switch it to eval before
diagnostic generation; its actual XSum configuration has dropout.3. The shared
generation/evaluation helpers use no_grad, which does not disable dropout.
Its archived generations therefore contain active-dropout argmax draws. Their
computed WER/F1/BERTScores remain scores of those stored strings, but they are
INVALID as evidence for the registered deterministic greedy protocol and cannot
establish content saturation. Preserve all old conditions, scores and outputs;
do not replace or selectively rerun them. This was an implementation finding,
independent of new temporal-pilot outcomes. Original training optimization and
full resume state remain usable: diagnostic RNG is restored, and encoder
prediction already uses eval so diagnostic inference does not fit BN statistics.

The temporal/pooled pilot already explicitly puts every generation component in
eval mode and requires identical free-generation checkpoint replay. Its paired
comparison does not substitute old dropout-active scores for the new pooled arm.

NCM-059 was pending with zero updates and inherited the same diagnostic issue.
It is replaced prospectively by NCM-069, manifest SHA-256
`9314708827660e3e9329e179c46498c84516913bc66de06a0f77a89b4a56d40b`.
The original NCM-059 source/manifest remain preserved; job9202673 was canceled
before start. NCM-069 job9202943 depends on the unchanged NCM-055 endpoint
job9202668. It preserves exact model/optimizer/scheduler/RNG/order/cursor,
all data/controls/seeds and the original minimum50/maximum100 saturation rule.
Its only scientific correction is eval mode during diagnostics. Training steps
still restore train mode, and diagnostic RNG restoration is unchanged. Old
dropout-active saturation operands are quarantined; corrected history starts
empty and accumulates from completed epoch43. Two additional tests passed for
deterministic nested-dropout inference without RNG consumption and preserving
optimizer/scheduler/RNG/cursor while quarantining old descriptive history.
Full source preflight passed before submission. The correction contract is
`experiment-manifests/raw_saturation_evalmode_recovery_v1.contract.md`.


## 2026-10-28 NCM-070 saved epoch14 diagnostics

User requested NCM-055 continuation status and epoch14 good/medium/bad
generations with circular/shuffled statistics. Exact NCM-055 continuation
is already registered and queued: segment9200219 completed20000 updates;
9202665/9202666/9202667/9202668 continue unchanged to60000. No duplicate
training job is submitted. NCM-069 remains the corrected diagnostic-mode
saturation continuation after that endpoint.

NCM-070 registers local offline CPU metric-only scoring of the immutable
epoch14/update19810 full400 artifact. All six original conditions are kept.
The NCM-056 BERTScore recipe is unchanged. Added strict paired row-bootstrap
intervals use20000 draws/seed82 and are descriptive historical diagnostics,
not independent recording-level confidence or a selection criterion. Six
examples are selected reproducibly: top two strict F1, middle two ranks, and
two zero-F1 rows with most adjacent repetitions, with row-index tie breaks.
All400 rows are development-exposed; no prospective test, training, model
loading for generation, or new generation occurs. Archived dropout-active
outputs remain preserved and invalid for deterministic-greedy evidence.
The manifest binds source, original artifact and strict-definition hashes.

NCM-070 completed all six conditions, each400 rows, with source/input hashes
unchanged. Strict F1 was independently recomputed and matched archived values.
Epoch14 full400 matched/circular/shuffled strict F1: .0107214105/.0048846154/
.0084523810; frequency-prior .0413495532, strongest-control margin-.0306281427.
Raw BERTScore F1: .8299709851/.8282883677/.8257372974, respectively. Matched
content overlap occurs in18/400 rows; median strict F1 zero. Descriptive paired
row intervals are in result.json; they are not recording-level uncertainty.
All condition results, six examples, metric provenance, validation receipt and
a rendered full400/94 trajectory SVG are preserved under artifacts/NCM-070.
Epoch14 is best observed full400; epoch9 is best on the94-row subset.
All claims retain the historical-exposure and dropout-active caveats above.


## 2026-10-29 campaign status audit

NCM-050 job9199797 completed epoch50/update203800 with identical checkpoint
replay and complete historical425-row sessions11/12 diagnostics. On this
panel (not its separate3403-row development panel), epoch50 strict F1 is
.0097527661 matched, .0051253256 circular, .0044993607 shuffled,0 absent,
.0006757164 mean, and .0267913773 frequency prior. Primary margin is
-.0170386113; saved descriptive95% interval[-.0245698893,-.0091243278].
Session11 matched is .0119262477 on217 rows; session12 .0074852395 on208.
Matched all-word F1 .1063522005; WER1.0329811536; unique fraction .9717647059;
adjacent-repeat row fraction .4682352941. Best observed content/margin among
epochs21–50 was epoch43 (.0129322218/-.0138591555); this is descriptive only,
not a newly selected checkpoint. Validation code loss rose1.86378→2.26950.

Applying the already registered NCM-058 saturation function to every saved
epoch21–50 operand returns true at50. This is an audit of the registered
stopping rule, not a fresh generation run or a formal scientific pass.
NCM-058 job9202672 remains queued; its endpoint checkpoint binding and formal
completion receipt have not yet executed. No new training is needed if that
registered verification agrees. Original NCM-050 result remains immutable.

NCM-055 remains at20000/60000 updates, partial epoch15, with full400 and94
outputs through14. Next exact-resume job9202665 is pending Priority.
NCM-069 corrected diagnostic saturation continuation waits on60000.
NCM-061 paired temporal/pooled smoke passed; capacity4 jobs9202847/9202850
remain pending Priority, so no new content comparison is available.
Older bridge/transformer/full-stack/T5/contrastive branches passed both fitted
gates; their full-data jobs remain pending. No current requested-chain job
failed in this audit, and the scheduler supplies no start estimate.
Saved metric/source hashes and the full queue snapshot are recorded in
campaign-status/status_20261029.json. No new generation, optimizer update,
or prospective test access occurred.


## 2026-10-29 NCM-071 epoch43 metric diagnostic registration

User requests epoch43 statistics. NCM-071 applies the existing offline
RoBERTa-large/layer17/no-IDF/English-baseline BERTScore recipe to the saved
NCM-050 epoch43/update175268425-row Sherlock1 sessions11/12 outputs. All six
conditions and all rows are mandatory. It independently recomputes strict
metrics, adds descriptive paired-row intervals (20000 draws/seed82), and
preserves per-session and collapse statistics. No new generation, training,
normalization, calibration, checkpoint selection, or prospective test access
occurs. This legacy generation explicitly used eval mode; the NCM-055 dropout
bug does not apply. Historical exposure remains unchanged, and neither paired
row intervals nor BERTScore constitute independent recording replication.
Manifest/source/input/data/strict-definition hashes are bound before scoring.

NCM-071 completed all425 rows for all six conditions. Parent and source
hashes remained unchanged; strict metrics exactly match independent
recomputation. Matched raw/rescaled BERTScore F1 is .8186260193/-.0746543609;
circular .8138164540/-.1031513938; shuffled .8141367939/-.1012533560; absent
.8226181884/-.0510004608; mean .8158115837/-.0913301014; frequency prior
.8101106593/-.1251085037. Matched beats both permutations in descriptive paired
BERTScore intervals but trails absent MEG. Strict content F1 remains .0129322218
versus .0267913773 strongest frequency control; no positive primary margin.
Matched strict precision/recall .0154736538/.0127774317;32/425 rows have any
strict overlap, median zero, zero exact sentence matches. Five references have
no eligible strict content words; all are retained with zero F1 as prescribed.
Archived circular/shuffled outputs exactly equal their prescribed permutations
of matched outputs, a saved-output check rather than a new model replay.

Metadata erratum: NCM-071's inherited descriptive seeds.generation_seed string
incorrectly names NCM-055. The bound parent artifact and generation manifest
correctly identify NCM-050 throughout, with seed82; no generation occurred.
Bootstrap seed82, data/source hashes and every computation are unaffected.
The original manifest is preserved; this correction is also in completion.json.
Artifacts, all row scores, per-session metrics and hash validation receipt
are under artifacts/NCM-071. No model/checkpoint selection or final test opens.


## 2026-10-29 authorized scheduler acceleration

User asks to expedite NCM-055 and asks about the non-pooled temporal arm.
All eligible GPUs are occupied. Register a scheduler-only20000→22000 prefix
with a two-hour modern-GPU allocation, then retain original job9202665 to30000
and the existing30000→60000 chain. The initial20k full checkpoint is sealed
in campaign-status/expedite_20261029/registration.json. Hold the original next
job during dependency insertion, submit the new prefix held, verify source and
initial checkpoint hashes, bind afterok, then release. Original scientific
manifest, training code, complete optimizer/scheduler/RNG/order/cursor and W&B
identity remain unchanged; no fork, warm start, or endpoint change occurs.

Lower only the five named older own pending NCM full-data branches to nice100
to favor the currently requested raw/temporal work without canceling them.
Shorten pending temporal/pooled four-row allocations from4h to2h30 while
retaining the same5000-update budgets and fitted gates. The previous raw
four-row5000-update fit completed in1h39 on V100; paired new smoke took7m24
on L40S, and new capacity rows are cached. Any timeout remains infrastructure
incomplete with full checkpoint preserved; it never bypasses a scientific gate.
Capacity32/pilot budgets and prerequisite markers remain unchanged.
This action opens no protected test and does not alter the old dropout-active
diagnostic implementation; the already registered correction remains NCM-069.

The short-prefix source/checkpoint preflight and unchanged full NCM-055
scientific preflight both passed before submission. New job9203388 is released
for exact20000→22000 continuation with a two-hour allocation. Original pending
job9202665 now depends afterok9203388, then resumes to30000; jobs9202666/
9202667/9202668 retain their existing chain to60000 and NCM-069 remains after
that endpoint. No duplicate writer is runnable. Both capacity4 jobs9202847/
9202850 now request2h30; all5000-update scientific budgets and downstream
capacity32/pilot dependencies remain unchanged. Five named older own pending
NCM branches now have nice100; controller priorities verify the currently
requested jobs rank above those branches. All jobs remain preserved.
At the immediate post-change check, the prefix and both capacity jobs are
still pending; no content improvement or actual-start claim is made. Full
before/after scheduler states and the dependency/source validation records
are in campaign-status/expedite_20261029/.


## 2026-10-29 NCM-072 epoch43 SBERT diagnostic registration

User asks for bad epoch43 generations and SBERT versus shuffled. Register
a frozen offline public sentence-transformers/all-mpnet-base-v2 scorer,
revision e8c3b32edf5434bc2275fc9bab85f82640a19130, with checkpoint-defined
mean pooling and L2 normalization. Every model/tokenizer/module file and the
scoring source,425-row parent artifact and strict definition are hash-bound.
Compute each original generated condition against the same original reference
row; shuffled means the saved registered within-session MEG derangement,
not a newly selected reference permutation. Preserve all six conditions.
Deduplicate text encoding only, then restore all425 row assignments.

Use CPU float32 inference in eval mode with all parameters frozen, no AMP,
32-row batches, four threads, and normalized cosine scored in float64.
Reject any scorer truncation. Report pooled/per-session means, paired
20000-draw seed82 descriptive row-bootstrap intervals, win counts, and the
strongest semantic control without replacing primary strict content F1.
There are only two historical recording groups; these row intervals are not
independent recording replication or final-test evidence. No model generation,
training, calibration, or checkpoint selection occurs. Reference embeddings
are scorer intermediates only and are not saved as generation inputs.

Bad examples are fixed before SBERT results: six zero-content-F1 matched rows
with most adjacent whitespace-word repetitions, ties by original panel index.
All historical conditions and negative results remain preserved. No fitted
ELF artifact is reused; only its read-only reporting code supplied context.

NCM-072 completed all425 rows in all six conditions, encoding835 unique
strings once and restoring original row maps. Maximum scorer token length41
is below384; no truncation. Mean SBERT cosine matched .1789052238, shuffled
.1538723592: difference+.0250328646 with descriptive paired-row95% interval
[.0122318716,.0376335257];249/425 rows favor matched. Session11 matched/shuffled
.1890356332/.1510916952 (difference+.0379439380); session12
.1683364793/.1567733404 (difference+.0115631389). Other condition means:
circular .1547874480, frequency prior .1489740011, absent .0837873648,
mean prediction .0412150928. Strongest semantic-control margin is+.0241177758
against circular; bootstrap maximum-over-controls interval[.0101122244,.0334665692].
This is a positive secondary semantic-similarity diagnostic on exposed rows,
not a primary strict-content pass or independent recording confirmation.
Six predetermined bad examples and every per-row/per-session score are
preserved in artifacts/NCM-072, with immutable parent/source/model hashes
and completion validation. No new generation, training or prospective test
access occurred. Original strict-content outcomes remain unchanged.


## 2026-10-29 standard-QoS direct-MEG overnight scheduling registration

The user requests several direct-MEG runs by2026-10-30 and explicitly rejects
priority QoS. Keep all work on standard QoS. Queue inspection shows two
unallocated H100 GPUs on htc-g059 but only about47GB unreserved host RAM;
the three pending direct-MEG jobs each reserve64GB and therefore cannot
backfill there. Completed reference jobs show batch MaxRSS3961820K for the
paired temporal/pooled direct-MEG smoke and13323992K for the raw NCM-055
continuation. Register scheduler-only memory reservations of12GB for each
four-row capacity job9202847/9202850 and24GB for raw continuation job9203388.

This changes no model, data, initialization, optimizer, scheduler, RNG,
training/update budget, controls, gate, W&B identity, checkpoint lineage, or
scientific interpretation. NCM-062 and NCM-065 retain their paired5000-update
capacity gates and NCM-055 remains the exact20000-to22000 continuation with
no duplicate writer. No test panel is opened. Any allocation or OOM failure is
infrastructure-incomplete and must resume the same lineage; it is not a
scientific result. Registration details are in
campaign-status/direct_meg_overnight_20261029/registration.json.

The reduced reservations alone did not expose a2-2.5h standard-QoS backfill
window. A proposed clean-endpoint trainer change was rejected by the registered
source-hash preflight and was not launched. Preserve the scientific trainer
byte-for-byte. Instead register35-minute self-requeue scheduler windows:
NCM-062 and NCM-065 request8GB, while the existing NCM-05520000→22000 prefix
requests24GB. Ninety seconds before a window ends, the wrapper terminates the
child and requeues the same job; the next allocation resumes the trainer's
existing atomic checkpoint. Requeues are infrastructure events only. No
capacity gate is evaluated before the original5000-update endpoint, and the
raw endpoint remains22000. Downstream jobs will be rebound to these job IDs
before superseded long pending allocations are canceled.

Remote restored-source preflights passed for NCM-062 and NCM-065; the sealed
NCM-055 update20000 resume and manifest hashes also passed. Held standard-QoS
replacement jobs are9203453 temporal,9203454 pooled, and9203455 raw. Stored
job records verify35-minute limits, requeue enabled, and8GB/8GB/24GB host-RAM
reservations respectively. They remain held until their job IDs and intended
downstream dependency replacements are synced in
campaign-status/direct_meg_overnight_20261029/jobs.json.

The released35-minute jobs remained standard-QoS pending by ordinary priority.
The HTC interactive partition is also standard QoS and currently exposes four
unallocated48GB RTX8000 GPUs on allowed node htc-g011, with sufficient RAM and
15unallocated CPUs; htc-g010 remains excluded. Register a scheduler-only move
of jobs9203453/9203454/9203455 to interactive with their evidence-based limits
restored to2h30/2h30/2h. NCM-055's original registered trainer accepts generic
GPUs; its modern-GPU filter was added only to the superseded short scheduler
prefix, so RTX8000 eligibility changes no scientific input, lineage, or budget.
All three remain standard QoS. The wrappers retain requeue protection if an
allocation reaches its limit before the registered endpoint.

Jobs9203453/9203454/9203455 all started together on allowed node htc-g011 at
2026-10-28T23:00:21Z under standard QoS. On-node preflights passed, and runtime
records bind the expected manifests, W&B identities, temporal/pooled modes,
and Quadro RTX8000 hardware. Fresh atomic resume checkpoints for NCM-062 and
NCM-065 were observed at23:07:15Z; NCM-055 passed exact update20000 checkpoint
and original-manifest validation and entered the registered trainer. Downstream
jobs9202848/9202851/9202665 remain afterok the corresponding replacements.


## 2026-10-29 standard-QoS temporal-MEG pilot acceleration

The paired four-row jobs completed their fixed5000-update gates. Temporal
NCM-062 job9203453 and pooled NCM-065 job9203454 both passed with matched
strict F1 .9642857143 and strongest-control margin+.7142857143; checkpoint
reloads were identical. Their endpoint generations and aggregate metrics are
identical, although temporal reached .9643 matched F1 at update1000 while
pooled first reached it at update3500. This is fitted four-row capacity only,
not held-content evidence.

The user requests a few iterations of real temporal MEG and continued
acceleration without priority QoS. Register a scheduler-only move to the
standard-QoS interactive partition for the already registered paired chains:
NCM-063 job9202848 and NCM-066 job9202851 retain their independent32-row,
10000-update fitted gates; NCM-064 job9202849 and NCM-067 job9202852 retain
their fixed two complete all-row epochs and historical400-row diagnostics;
NCM-068 job9202853 retains the fixed paired comparison after both pilots.
Healthy allowed node htc-g011 is idle with four48GB RTX8000 GPUs; htc-g010
remains excluded. All original dependencies remain fail-closed. No scientific
source, initialization, data, optimizer, metric, control, threshold, endpoint,
W&B identity, or test boundary changes. Registration is in
campaign-status/temporal_real_meg_expedite_20261029/registration.json.

The scheduler-only move completed. NCM-063 job9202848 and NCM-066 job9202851
both started on htc-g011 at2026-10-29T06:02:16Z under standard QoS. Their
on-node preflights passed and their registered W&B runs initialized. NCM-064/
NCM-067 remain afterok their respective32-row gates, and NCM-068 remains
afterok both pilots. Actual job/runtime identities are recorded in
campaign-status/temporal_real_meg_expedite_20261029/jobs.json.


## Standing 400-row generation reporting format

Per the user's explicit reporting preference, every future report of a400-row
generation panel must state the exact number and percentage of matched rows
with nonzero `core_lexical_v1` strict content-word F1. It must also show
reference/generation pairs labeled good, medium, and bad with the deterministic
selection rule stated. Unless a run already preregisters another rule, use the
existing NCM-070 convention: two highest strict-F1 rows, two median-ranked
rows, and two zero-F1 rows with the most adjacent whitespace-word repetitions,
ties by original row index. Report overlap words and per-row strict F1. This is
a presentation requirement only; it does not alter metrics, gates, selection,
training, or protected-data access.


## 2026-10-29 shorter remaining NCM-055 scheduler allocations

The user requests a shorter path through the remaining NCM-055 schedule because
the queue wait is too long. The current exact30000→40000 job9202666 already
started at2026-10-29T06:01:31Z on htc-g071 under standard QoS; do not interrupt
or alter it. Register scheduler-only changes for pending jobs9202667 and9202668:
move the unchanged40000→50000 and50000→60000 segments from short to interactive
and shorten each allocation from6h to4h. The preceding20000→30000 segment
completed in2h32m21s on an RTX8000, leaving over one hour of margin. Move the
dependent corrected NCM-069 job9202943 to interactive with its4h allocation
unchanged. All afterok dependencies remain fail-closed.

This changes no scientific endpoint, model, data, optimizer, scheduler, RNG,
sampler, cursor, W&B identity, control, metric, saturation rule, or generation
protocol. NCM-055 remains an exact continuation to60000 updates, and NCM-069
retains the minimum50/maximum100-epoch corrected deterministic diagnostic.
Timeouts remain infrastructure-incomplete and require exact resume. Details are
in campaign-status/ncm055_remaining_expedite_20261029/registration.json.

The scheduler update completed and was verified. Active job9202666 remains
unchanged and running on htc-g071. Jobs9202667/9202668 now request4h on the
interactive partition under standard QoS with dependencies afterok9202666 and
afterok9202667. Corrected NCM-069 job9202943 requests the same standard
interactive lane afterok9202668. The verified state is in
campaign-status/ncm055_remaining_expedite_20261029/jobs.json.


## 2026-10-29 incumbent NCM setup registry note

The current best observed valid deterministic NCM setup is the legacy56
predicted-ADA lineage NCM-033 -> NCM-034 -> NCM-050: frozen 56xy56zr epoch152
MEG encoder and frozen VQ text autoencoder/codebooks, with ADASoftPrefix and
the NCM next-concept transformer trainable from the released XSum generator
initialization. Training used32602 eligible rows, AdamW, bridge learning rate
3e-4, NCM learning rate1e-5, batch size8, and condition dropout. The condition
dropout was training-only; the reported generations used eval mode, so the
NCM-055 dropout-active inference defect does not apply.

On the historically exposed425-row Sherlock1 sessions11/12 panel, the best
observed point is NCM-050 epoch43/update175268: matched strict content F1
.0129322218 versus .0073279913 circular and .0066246428 shuffled. Strict
overlap is nonzero in32/425 rows. The frequency prior remains strongest at
.0267913773, giving primary margin-.0138591555. This is therefore the current
development-diagnostic incumbent, not a scientific pass, held-MEG promotion,
or final-test result. Epoch43 was found post hoc in the saved epoch trajectory
and has saved generations/metrics but no saved model checkpoint.

The best preserved reusable snapshot from this lineage is epoch40/update163040
at artifacts/NCM-050/epoch_040.pt. On the same425 rows it has matched strict
F1 .0122682830 and primary margin-.0145230943. The registered fixed saturated
endpoint is epoch50/update203800, with matched strict F1 .0097527661 and margin
-.0170386113. Thus "best observed result," "best available checkpoint," and
"fixed saturated endpoint" must remain distinct.

The machine-readable incumbent record is
campaign-status/ncm_incumbent_registry.json. It grants no authorization to
initialize or launch another run. A completed deterministic held-panel result
with the registered strict-content endpoint and strongest-control margin may
supersede it; fitted capacity results or semantic-only diagnostics may not.

Per the user's baseline decision, the initial challenge is to exceed both the
epoch43 matched strict content F1 of .0129322218 and its nonzero-hit rate of
32/425=.0752941. On the same425-row panel this requires at least33 hits; on a
400-row panel, the smallest count exceeding the same rate is31/400. Report the
rate whenever panel sizes differ. These are useful first targets, not sufficient
promotion criteria: deterministic eval-mode generation, all registered controls,
the strongest-control margin, and the applicable stage gate remain binding.


## 2026-10-29 NCM-073 epoch24 versus epoch26 diagnostic registration

At the user's request, NCM-073 compares the immutable NCM-055 epoch24/update
33960 and epoch26/update36790 saved outputs on the identical historical full400
panel and its exact held94 subset. It preserves all six conditions and applies
the frozen NCM-070 RoBERTa-large/layer17/no-IDF BERTScore recipe. It also
recomputes strict row scores, hit transitions, word metrics, repetition and
diversity, paired descriptive row-bootstrap intervals, and deterministic
good/median/bad examples under the standing400-row reporting convention.

This is offline scorer-only analysis: no training, generation, calibration,
checkpoint selection, stopping decision or prospective-test access occurs.
References remain scorer-only. Both archived epochs were produced by the
original NCM-055 dropout-active diagnostic path; scores describe their saved
strings but cannot establish deterministic-greedy superiority, saturation or
incumbent promotion. All four source artifacts, scorer snapshot, scoring source
and strict metric are hash-bound in experiment-manifests/NCM-073.json.

NCM-073 completed all six conditions for both epochs on all400 rows; the94-row
scores were recovered by the sealed exact subset mapping from the same generation
passes. Full400 matched strict F1 rose .0114459984->.0119869783 (+.0005409799),
with nonzero hits15/400->18/400 and primary margin-.0299035548->-.0293625749.
Held94 matched strict F1 rose .0076241135->.0123952289 (+.0047711154), hits
3/94->4/94 and margin-.0219113629->-.0171402475. Frequency prior remains the
strongest strict control on both panels. Paired row-bootstrap intervals for the
epoch-to-epoch strict changes include zero.

Full400 raw matched BERTScore F1 rose .8279381862->.8286635475 (+.0007253613;
paired95% interval[-.0010976404,.0025372487]). Held94 was essentially unchanged,
.8245659084->.8246170320 (+.0000511236; interval[-.0035313909,.0036391639]).
Full400 all-word F1 rose .0792902125->.0821471976 and WER fell1.0816326531->
1.0511529287; held94 all-word F1 fell .1024643250->.0949680028 while WER fell
1.0614469772->1.0465807730.

Full400 adjacent-repeat fraction changed only .415->.410, but unique outputs
fell361/400->346/400, effective modes317.03->294.54 and top10 concentration
rose.1225->.1400. Held94 repetition worsened .3404->.4255, unique outputs fell
93->91 and effective modes92.62->88.62. Hit identity is unstable: full400 has
6 persistent hits,9 epoch24-only and12 epoch26-only; held94 has2 persistent,
1 epoch24-only and2 epoch26-only. Preserve this as dropout-active saved-string
diagnostics, not deterministic improvement or incumbent promotion. Complete
metrics, row scores, fixed examples and the comparison SVG are in artifacts/
NCM-073.


## 2026-10-29 NCM-074 NCM-055 epoch29 metric registration

At the user's request, NCM-074 applies the frozen NCM-070 offline metric and
reporting recipe to the immutable NCM-055 epoch29/update41035 full400 outputs
and their exact held94 subset. All six conditions, raw and rescaled BERTScore,
strict/word/control metrics, hit counts, collapse diagnostics, paired descriptive
row intervals, and standing deterministic good/median/bad examples are required.

No training, generation, calibration, checkpoint selection, stopping action or
prospective-test access occurs; references remain scorer-only. The original
NCM-055 diagnostic kept NCM dropout active, so results describe archived strings
only and cannot establish deterministic-greedy improvement, saturation or
incumbent promotion. Both source artifacts, scoring code, scorer snapshot and
strict metric are hash-bound in experiment-manifests/NCM-074.json.

NCM-074 completed every condition on both panels with source hashes unchanged.
Full400 matched strict precision/recall/F1 is .0159027778/.0138462302/
.0144279401, with15/400 nonzero rows. Circular/shuffled/absent/mean/frequency
strict F1 is .0023571429/.0063335137/.0049466089/.0069027778/.0413495532;
primary margin remains-.0269216131. Matched all-word F1 is.0872160287, WER
1.0532732574, raw BERTScore F1.8291475322, adjacent-repeat fraction.3775,
unique outputs352/400 and effective modes308.64. Matched BERTScore beats every
control in descriptive paired intervals; strict matched beats circular and
absent, but not the frequency prior.

Held94 matched strict F1 is.0123480243 with4/94 hits; frequency prior.0295354763
and mean prediction.0142434988 remain stronger. Matched all-word F1 is
.1141996269, WER1.0495540139, raw BERTScore F1.8246306162, repetition.37234,
and93/94 unique outputs. Session11 matched is.0188311688; session12.0032051282.
Epoch29 exceeds the legacy incumbent's pooled matched-F1 value descriptively,
but has only3.75% nonzero full400 rows versus the incumbent7.53% hit rate and
comes from dropout-active generation. It does not replace the deterministic
incumbent. Complete metrics and fixed examples are in artifacts/NCM-074.


## 2026-10-29 NCM-075 temporal-MEG continuation to epoch 50

The user explicitly requests that the completed NCM-064 temporal-MEG arm run
through epoch 50, using scheduler stages if needed. Register NCM-075 as an
exact full-state continuation of NCM-064 epoch2/update2830. Its only principal
change is duration: target epoch50/update70750. Preserve conformer, NCM,
temporal resampler/cross-attention weights, AdamW state, cosine scheduler,
Python/NumPy/CPU/CUDA RNG, deterministic row order, cursor and the existing
epoch1-2 validation history. Do not restart or promote capacity-fitted weights.

The architecture, losses, learning rates, condition dropout, data, controls,
seeds and decoding remain unchanged. Generation remains deterministic eval
mode and receives only temporal MEG memory or the registered controls. Exact
text-derived ADA, target codes/text/length and retrieval remain prohibited.
The prospective final test stays closed. Score the complete exposed400-row
panel and its exact94-row subset after every epoch3-50, preserving all six
conditions, strict content metrics, nonzero-hit counts, word metrics, recording
operands, collapse diagnostics and generations. There is no outcome-dependent
stopping or recipe change; epoch50 is the fixed endpoint.

Split the work at exact complete epochs7/12/17/22/27/32/37/42/47/50 using ten
four-hour standard-QoS interactive allocations chained `afterok`. Each segment
must atomically preserve the complete resume state; infrastructure failure
stops the chain and requires exact resume. No priority QoS is authorized.
Measured NCM-064 runtime was1h09m10s for two epochs, so five-epoch segments
leave scheduler margin. NCM-075 manifest SHA-256 is
`fb183fc0d098ce818287004295c1b7d2cc46c849f656f0c3e59c56633a5ae65a`.

This is a historically exposed exploratory temporal trajectory, not a formal
Stage3 or final-test pass. The pooled NCM-067 arm is not extended under this
authorization, so epoch3-50 cannot support a new clean temporal-versus-pooled
claim. Preserve the completed two-epoch paired result as the only paired
architecture comparison unless a separate pooled continuation is registered.

The complete immutable parent/source preflight passed before submission.
Held standard-QoS jobs9205349/9205350/9205351/9205352/9205353/9205354/
9205355/9205356/9205357/9205358 map respectively to complete epochs7/12/17/
22/27/32/37/42/47/50. Their verified `afterok` chain, four-hour limits,
24GB host-memory reservations and interactive partition are recorded in
`campaign-status/temporal_epoch50_v1/jobs.json`. Release occurs only after
that job mapping and manifest are synchronized remotely.

All ten jobs were then released. First segment job9205349 started on allowed
node htc-g011 at2026-10-29T09:56:07Z under standard QoS. On-node parent/source
preflight and full checkpoint loading passed; the new atomic resume is bound to
the exact NCM-064 epoch2 state. The W&B run is
<https://wandb.ai/giladland-university-of-oxford/Principled_BrainNCM/runs/ncm075-temporal-epoch50-s82>.
The first post-parent checkpoint reached update3000, confirming optimization
continued beyond update2830 rather than restarting. No protected test opened.


## 2026-10-29 live NCM-055 to epoch-50 path verification

The user reports that the NCM-055 raw-MEG60k full400-plus-held94 view appears
to have died and reiterates that this lineage must reach epoch50. Scheduler and
artifact inspection shows no failure: exact-resume job9202666 completed40000
updates, and job9202667 is currently running40000→50000 on htc-g011 under
standard QoS. Complete full400/held94 artifacts exist through epoch32/update
45280; the atomic resume advanced again after that artifact. Job9202668 remains
`afterok:9202667` for50000→60000, and corrected continuation NCM-069 job9202943
remains `afterok:9202668`. Do not submit a duplicate writer.

The static SVG is not a live job-status surface and currently lags the artifact
trajectory. NCM-055 reaches update60000 partway through epoch43. NCM-069 then
binds that exact full state, quarantines the dropout-active historical stopping
operands, and uses deterministic eval-mode generation for the corrected epoch
trajectory. Its registered launcher advances four complete epochs per successful
four-hour allocation and automatically submits the next `afterok` chunk when
unsaturated. The first corrected allocation targets epoch46 and the second
targets epoch50. At epoch50 it applies the fixed joint five-epoch saturation
rule; if unsaturated, it continues unchanged up to the registered epoch100 cap.
Thus the minimum-epoch50 path is already complete and live; no new scientific
registration or optimization fork is required. Current evidence and job mapping
are preserved in `campaign-status/ncm055_epoch50_live_20261029.json`. No
priority QoS or prospective-test access is used.


## 2026-10-29 NCM-076 W&B temporal-versus-direct comparison view

The user asks why temporal held metrics are not visible beside the normal
raw-MEG60k trajectory in W&B and requests a comparison plot. The source runs
used incompatible logging namespaces and groups: NCM-075 logs `held/matched`
and `held/margin`, while NCM-055/NCM-069 log
`held400/matched_strict_f1` and `held400/margin`; both use optimizer update as
their default step. This prevents an automatic same-panel epoch comparison and
is a presentation defect, not missing validation artifacts.

Register NCM-076 as visualization-only, with no training, generation,
selection, stopping, calibration or prospective-test access. Mirror immutable
per-epoch full400 and held94 JSONs into separate W&B runs in one comparison
group, using identical metric names and completed epoch as the custom step.
Publish strict matched/control F1, primary margin, exact nonzero-hit count/rate,
all-word F1, WER, diversity and repetition for both panels. Preserve every
source artifact hash and reject mutation of previously mirrored inputs.

Keep three explicit series: temporal NCM-064→075; archived direct NCM-055; and
corrected direct NCM-055→069 when those artifacts appear. The archived direct
series must be visibly named dropout-active and carry a zero
`deterministic_eval_valid` flag; never splice it silently into corrected
eval-mode history. The common W&B group is
`ncm076-memory-vs-direct60k`. Sync immediately and after every registered
NCM-075 scheduler segment, with each sync also collecting newly available
direct epochs. NCM-076 manifest SHA-256 is
`134a384d5ec50cfe583d516b56afebc47dd3f09e1eb7ff06db157aa995957047`.

The first uploader invocation initialized the temporal W&B run shell but
stopped before logging any metric row or writing sync state: its validator
incorrectly required redundant epoch lineage fields from the derived temporal
held94 slice. Preserve that failed prelaunch attempt. Repair only the binding
check: require held94 to be an exact `(group, target)` projection of full400,
including exact generated strings for every registered condition, and require
any optional lineage metadata that is present to agree. This does not change a
source artifact, score, series, metric, training run, generation, selection or
test state. The revised manifest records both original hashes.
The revised NCM-076 manifest SHA-256 is
`f17357c84e1358824a04a0423419be149e0736caad6d1e14c689530f556f2136`.

The repaired preflight and exact held94/full400 projection checks passed.
Initial append-only publication created the common comparison group with
temporal epochs3-5 and archived direct60k epochs1-35. Ten held standard-QoS
CPU sync jobs9205515-9205524 are registered after successful NCM-075 segment
jobs9205349-9205358, respectively, so the same W&B views refresh through
temporal epoch50 and also collect any newly available direct/corrected epochs.
Their exact dependency and epoch mapping is recorded in
`campaign-status/ncm076_wandb_sync_jobs_20261029.json` before release.


## 2026-10-29 pooled bilateral-five-second MEG campaign

The user requests a pooled cross-attention run with five additional seconds of
MEG before and after the existing sentence crop, a 60,000-update cosine horizon,
and a hard maximum of50 complete epochs, expedited if useful without priority
QoS. Historical ELF evidence does not establish the remembered improvement:
PBD-017 defined the exact bilateral crop but remained incomplete, while later
PBD-030/PBD-031 five-second prefix/suffix arms did not improve PBD-026. Treat
the crop as a new hypothesis, not a confirmed prior.

Register `pooled_bilateral5s_epoch50_v1`. Explicitly reuse only PBD-017's
immutable audited raw crop metadata and canonical H5 paths—never its fitted ELF
model, predictions, selection, exact ADA, or text-conditioned artifact. The
crop adds exactly5.0 seconds on both sides, for5.5 total pre-sentence seconds,
6.0 total extra tail seconds and23-second/5750-sample padding at250Hz. Its
recorded row order, targets, training-derived normalization and split remain
unchanged, with no boundary clipping. Prospective test and old confirmation
signals remain closed.

Use the NCM-067 pooled-memory architecture and sealed NCM-055 epoch14 model
weights: pooled192-dimensional conformer state,32-token/two-layer resampler,
and gated cross-attention after NCM blocks3/6/9/12. All conformer/NCM/
conditioning parameters train; the VQ text model, codebooks and tokenizer stay
frozen. Generation is deterministic eval mode and receives only pooled MEG
memory or a registered control. Keep the fresh60k cosine horizon,0.1 floor,
batch8, seed82,10% training-only condition dropout and all original losses.

NCM-077 audits the raw asset. NCM-078 repeats smoke; NCM-079 and NCM-080 repeat
the independent4-row/5000-update and32-row/10000-update gates; capacity weights
are never promoted. NCM-081 independently restarts from the same sealed weights
and runs the first two complete epochs, giving a fixed-budget comparison with
NCM-067. Only after that exact endpoint exists may a dependent controller
register NCM-082 by hashing its complete model/optimizer/scheduler/RNG/order/
cursor state. NCM-082's sole change is duration, continuing epochs3-50. Epoch50
is update70750; updates beyond60000 remain at the registered LR floor. There is
no early stop, extension beyond50 or outcome-dependent recipe change.

Implement the user's permutation criterion without weakening the binding
scientific endpoint: an epoch is checkpoint-eligible only when matched strict
F1 exceeds both circular and shuffled. Among eligible epochs, select greatest
matched-minus-strongest-registered-control margin, then matched F1, then the
earliest epoch. Absent, mean and frequency controls remain in that strongest
control; if no epoch beats both permutations, report no eligible checkpoint.
Preserve all400 rows, exact94 subset, controls, hits, metrics, collapse operands
and full generations after every epoch. This remains a historically exposed
warm-start diagnostic, not formal Stage3 or final-test evidence.

The immutable contract SHA-256 is
`3f234f4ef2c96b6fff836768ec8e14195ceed1dea000bf4af974b0e2fc54fd61`.
NCM-077/078/079/080/081 manifest SHA-256 values are respectively
`40009b2153c53f9c1f74d9cea0a8758247f8eb92ec60cff5ee01796589813b8d`,
`9df42e268214bb70059dd8f3ffa894c9b18d375bbc9c245d269a7922f62baf1d`,
`aa8a7194b28bee271f6eed5655e01d1c7bc45b70130174be8e6691895402c453`,
`b2368b257bd3b25651973ee59cc56bc661ceff1f3e8006a564aeaeec0cb70196`,
and `b140fe9c749483aec8ff44162eb6ca19d8418ae8b4c632bdbd388eaa8bb90436`.

Held standard-QoS jobs9206696/9206697/9206698/9206699/9206700 implement
NCM-077/078/079/080/081 in an `afterok` chain. Held job9206701 follows NCM-081
and may only hash-register and submit NCM-082 if the exact two-epoch endpoint
exists and every prerequisite passed. This mapping is preserved in
`campaign-status/pooled_bilateral5s_epoch50_v1/registration.json` before any
job is released. Fitted-gate failure stops the chain; no bypass is authorized.

The NCM-077 source/row/normalization/split preflight and full audit passed.
It verified11903 unchanged rows,11315 training rows,400 disjoint historical
development rows,5.0 added seconds on each side,5750 padded samples, and zero
boundary-clipped rows; no confirmation or prospective-test row was read for
model computation or scoring. The lightweight hash/metadata audit ran directly
after its standard CPU job remained pending; held job9206696 was then canceled
at zero runtime. NCM-078 job9206697 now has no scheduler dependency but remains
fail-closed on the immutable NCM-077 READY receipt at runtime. Downstream
afterok dependencies are unchanged.

To use an otherwise idle standard-QoS interactive GPU despite only three idle
host CPUs, register a scheduler-only override for the two-update NCM-078 smoke:
interactive partition,30 minutes,3 CPUs and24GB host RAM. Its loader uses zero
workers and the scientific model/data/update budget, gates, seeds and lineage
are unchanged. Longer dependent stages retain their original robust requests.


## 2026-10-29 pooled bilateral-five-second operational recovery

NCM-078 failed after33 seconds, before model loading, W&B initialization,
generation or any optimizer update. The NCM-077 BrainNCM-owned long-context
view omitted the unchanged `embedding_positions.npy` and `embeddings_ada.npy`
training-label lookup arrays required by the common loader. This is an
infrastructure/packaging failure, not a completed scientific result. Preserve
NCM-077/078 unchanged. NCM-079/080/081 and the NCM-082 controller were canceled
at zero runtime after the failed dependency; never relabel them as results.

Register the exact operational recovery as NCM-083--088. NCM-083 repeats the
asset audit and adds only the two unchanged label arrays, whose fixed hashes are
`b5f1b246babbb7401218610db9e596a90627f32c7cf5185fe546a565172c83cd`
and `233a2ef316b480b1fef040aea72051a6af3d1faa88fa59c1ae3c666b92ab1a94`.
ADA remains a teacher label and is never a generation input. No raw MEG, row,
split, normalization, crop, target, model, initialization, optimizer, loss,
budget, control, metric, seed, decoding, selection or test boundary changes.

NCM-084/085/086/087 repeat smoke, independent4-row fitted gate, independent
32-row fitted gate and the fixed two-epoch pilot. A dependent controller may
register NCM-088 only after NCM-087 completes at epoch2/update2830 and may then
continue its exact full state through epoch50/update70750. The60k cosine
horizon, deterministic evaluation, permutation eligibility and binding
strongest-control margin remain unchanged. All jobs use standard QoS; no
prospective test or old confirmation panel is opened.

The recovery contract SHA-256 is
`d085fd8ee33b979a13e201d90fca507372daef51b70d315c49f17aaf82837a25`.
NCM-083/084/085/086/087 manifest SHA-256 values are respectively
`4fe3618f31837304ff60754939aa8084facbd087f426ef9330bcdf75396e431a`,
`1f3b6bd4bb49b34be2c860046c756235c682e1428396117659e7dbe2823ded57`,
`4503eb0e138dcfd5b82561f725376d77b108891a218fefe892aa6e0183d76dc5`,
`bea27c93b34d6088faa0932ce94d8707936712fa985ee2ff32d1f6909c825439`
and `e7e12b384e140d4d30f6177593d9c92505143c30fbe42ced09b70b61a597980d`.

The recovered NCM-083 preflight and full audit passed. It reverified11903 rows,
11315 training rows,400 disjoint exposed-development rows, unchanged
normalization and row order,5750 samples, zero clipping and no protected-panel
use, then wrote the complete immutable receipt. NCM-084 parent/runtime
preflight also passed. Held standard-QoS jobs9206721/9206722/9206723/9206724/
9206725 map to NCM-084/085/086/087 and the NCM-088 registration controller in
an exact `afterok` chain. Job9206721 alone has a scheduler-only acceleration to
interactive,30 minutes,3 CPUs and24GB host RAM; its two-update scientific budget
is unchanged. Record this map before release.

After the remote record was synchronized, all five jobs were released. Every
job remains standard QoS and every downstream stage remains fail-closed on its
registered predecessor.


## 2026-10-29 deterministic direct epoch-44 semantic diagnostics

The user requests SBERT and BERTScore for the best currently observed corrected
direct-60k result versus shuffled. Freeze the target before scoring as NCM-069
epoch44/update62260, selected from the already inspected strict-content
trajectory: matched strict F1 .0152238614,24/400 nonzero rows, and strongest-
control margin-.0261256918. Do not switch to a later epoch after observing its
outcome.

Register NCM-089 for the frozen NCM-056/NCM-070 RoBERTa-large layer17, no-IDF,
English-baseline BERTScore recipe and NCM-090 for the frozen NCM-072 public
all-mpnet-base-v2 SBERT recipe. Score all400 rows and all six original saved
conditions, although matched-minus-shuffled is the foreground comparison.
Use the same references for every condition,20,000 paired row-bootstrap draws
with seed82, and preserve per-recording operands, win counts, scorer provenance
and per-row scores. These row intervals are descriptive and are not independent
recording replication.

This is frozen offline scorer-only analysis of immutable deterministic strings:
no training, generation, calibration, stopping action, checkpoint promotion or
prospective-test access. References are scorer inputs only and never generation
inputs. Strict content-word F1 relative to the strongest registered control
remains primary; neither semantic metric can promote the checkpoint. The source
artifact SHA-256 is
`1c002b55f8dcba9d2e759fcaaaf40c22d59b427a275c5db6c58f59fff70c68c2`.
NCM-089 and NCM-090 manifest SHA-256 values are respectively
`6aebd1d7e21da1a0840d5336a051efacb879c94c458e64e1da99557aa4c7375b`
and `f2ca1cd2019866e308ac71155ab6888c77253707f77687261cee11e1ffa00066`.
Both complete parent/scorer/source preflights passed before scoring.

NCM-089 and NCM-090 completed all400 rows and all six conditions with source,
model and input hashes unchanged. Epoch44 raw BERTScore F1 is .8284397687
matched versus .8254088740 shuffled, difference+.0030308947 with descriptive
paired-row95% interval[.0011511306,.0048872861];214/400 rows favor matched.
Matched also exceeds circular by+.0022680460[.0004180454,.0041598778] and all
other BERTScore controls. Baseline-rescaled matched-minus-shuffled is
+.0179582772[.0068205345,.0289575344].

SBERT cosine is .1635226716 matched versus .1410653417 shuffled,
difference+.0224573298 with descriptive paired-row95% interval
[.0098898655,.0350562677];240/400 rows favor matched. The difference is
positive within each of the three recording groups. The frequency-prior SBERT
score is .1639797571, essentially tied and slightly above matched; the
matched-minus-strongest-control interval[-.0152712827,.0141187735] includes
zero. Thus both scorers support a permutation-specific semantic advantage, but
SBERT does not show a strongest-control win and neither metric replaces the
negative strict-content primary margin. Result SHA-256 values are
`357fa7c1752ec9bbf8cebc67d7ff2ed9851b394f81b04ed70a686f96dc51a988`
for NCM-089 and
`5787e32bd2592c842284e47991aa454cc9444e73157eb973054a7a779849d455`
for NCM-090. No generation, training, checkpoint selection or test access
occurred.


## 2026-10-29 temporal-MEG soft-prefix arm through epoch 50

The user requests a temporal-prefix arm in addition to the existing temporal
cross-attention NCM-064/NCM-075 arm, with a fixed 50-epoch trajectory. Register
`temporal_meg_soft_prefix_epoch50_v1`. It reuses the same sealed NCM-055
epoch14/update19810 model-weight snapshot, NCM-060 train-only selections,
11,315/400 split, conformer temporal sequence and true-length mask, seed82,
32-query/two-layer/256-dimensional resampler, losses, optimizer rates,
60,000-update cosine horizon, controls and deterministic decoder.

The sole architecture change is the conditioning interface. Project the 32
resampled temporal tokens into NCM's native384-dimensional latent-prefix space,
place them in the first32 positions of the existing512-position soft prefix,
zero-pad and mask the other480 positions, and remove all separate cross-attention
adapters. A learned32-token null prefix supplies absent and10% training-only
condition-dropout routes. Thus temporal information is available through every
ordinary NCM self-attention block. Exact target text/ADA/codes/length, retrieval,
sentence identity and acquisition time remain prohibited generation inputs.

Because this is a new interface, repeat every affected gate. NCM-091 is a
two-update technical smoke; NCM-092 and NCM-093 are independent4-row/5000-
update and32-row/10000-update fitted gates with the unchanged .80/+.50 and
.50/+.25 thresholds. NCM-094 restarts independently from the same sealed model
weights with a fresh optimizer and fresh temporal-prefix module; fitted weights
are never promoted. It runs exactly50 complete epochs/70,750 updates with no
early stop or outcome-dependent recipe change, split at epochs5/10/15/20/25/
30/35/40/45/50. Every epoch preserves the full400 and exact94-row slice, all
six controls, strict content F1, strongest-control margin, exact content-hit
count/rate, word metrics, WER, per-recording operands, collapse metrics and
complete generations. The prospective final test remains closed.

Local implementation tests passed13/13 across the new prefix and inherited
temporal-memory modules, covering padding invariance, temporal-order dependence,
null-route independence, masks, gradients and empty-memory rejection. Complete
remote parent/source/data preflights passed before submission. Manifest SHA-256
values for NCM-091/092/093/094 are respectively
`f4869a715ffc0ff1cc1b92cd767c86d01f996a707cd925ae200e3e602990aaf2`,
`22e660959c197487cc0ae21d91b9137c5e859fba4a95779043661def6657c819`,
`34a0936eb361a74b462cc650c53aaabe22175c8fa64ed271a21ed45478126b9d`
and `12fd7b5d205098a29a4bab77ee4e7e837999443ab91579ef21de53f5bbe6e407`.

Standard-QoS jobs9207268/9207269/9207270 implement smoke/capacity4/capacity32.
Afterok jobs9207271--9207280 implement NCM-094 epoch endpoints5--50. The exact
mapping was synchronized under `campaign-status/temporal_prefix_epoch50_v1/`
before release. A failed gate or scheduler segment stops the chain; no priority
QoS, duplicate writer, gate bypass or test access is authorized.

NCM-091 started on allowed node htc-g011 under standard QoS. Its on-node
preflight passed, the expected Quadro RTX8000 runtime initialized, and trainable
counts are6,882,362 conformer,88,015,881 base-NCM and1,750,016 temporal-prefix
parameters. Live smoke run:
<https://wandb.ai/giladland-university-of-oxford/Principled_BrainNCM/runs/ncm091-temporal-prefix-smoke-s82>.


## 2026-10-29 public NCM-MEG code and registry snapshot

At the user's request, initialize and publish the public repository
<https://github.com/GIladland/NCM-MEG>. The initial audited main-branch snapshot
is commit `677a85ba4140ee4417a47cacf01d0227c1047cb6`, containing355 files and
approximately3.5MiB. All45 local tests passed before publication; no tracked
file exceeds1MiB and the staged credential-pattern scan found no match.

The public boundary contains BrainNCM code/tests, immutable experiment manifests
and campaign contracts, the complete scientific harness, compact status receipts,
negative results, reproducibility guidance, and a consolidated baseline/concern
registry. It excludes all raw/normalized MEG, checkpoints, predicted ADA or
temporal arrays, target panels, full generation tables, downloaded weights,
the vendored upstream NCM checkout, W&B caches, scheduler logs and prospective
final-test material. External assets remain represented by registered hashes and
lineage paths only.

The snapshot records NCM-069 deterministic epoch44 as the user-designated
working direct-60k development baseline: strict content F1 .0152238614,
24/400 nonzero-hit rows and .625 unique-output fraction. Later epochs remain
preserved rather than selectively deleted; epoch46 has slightly greater macro F1
but fewer hit rows and worse collapse. This is an explicit post-inspection
development baseline, not a preregistered selection or scientific pass. The
machine-readable publication receipt is
`campaign-status/git_publication_20261029.json`.
