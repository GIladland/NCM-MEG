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
