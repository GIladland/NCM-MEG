# NCM-MEG experiment registry

## 2026-11-14 independent semantic/temporal encoders in parallel

The user explicitly activates the planned dual-encoder arm alongside current
ADA contrastive-only. Registered before fitting as NCM335 smoke2,
336 capacity4/5000,337 capacity32/10000 and338 full60/83220, seed82 only.
Each stage restarts from independent fresh seed-matched encoders/bridges/head
and the permitted released XSum pair; no capacity warm start. The principal
change separates semantic and temporal encoder weights/buffers. Preserve
ADA contrastive2/cosine0, codeCE1, strict.2,16+8 tokens, native/coarse12 gates,
the NCM261 split and capability-matched validation-only selection. Additional
capacity/compute prevents attributing a gain solely to gradient interference.

CPU bootstrap9363926 completed0:0 with13 tests and full original provenance
checks. Smoke9363973/controller9363974 were submitted under the shared global
four-GPU lock, initially pending priority. Worker-start route audits require
zero ADA gradients in temporal parameters and positive CE gradients in both
encoders. New manifests bind loss_dynamics_v2. Preserve preflight failures,
all independent gates and exact resume state. No seed83, old stopped arm,
CC10 prerequisite waiver or confirmation/final access is authorized here.
See `experiment-plans/dual_encoder_parallel_v1.json` and
`campaign-status/dual_encoder_parallel_20261114/registration.json`.

At09:48GMT smoke9363973 is RUNNING on L40S/htc-g076 after both updates with
finite components and nonzero gradients in all groups. The worker confirmed
zero ADA temporal gradient and positive ADA semantic/CE both-encoder gradients;
end-of-stage fitted generation/reload replay remains in progress. Three project
GPU jobs are running, including the preserved guided O768 and contrastive-only.

## 2026-11-12 NCM-versus-T5 capability-matched endpoint

Freeze T5 native seed82 epoch34/update47158 before no-ADA validation. A
provisional NCM native win requires greater absolute matched content/all-word F1
and greater matched-minus-shuffled, circular, duration-matched and absent uplift
for both metrics. Exact values and immutable T5 panel/model hashes:
`experiment-plans/ncm_vs_t5_capability_matched_v1.json`. Keep coarse12 separate
as additional inference compute and retain collapse/per-recording screens.
Frequency prior is reference-only. No training, budget, replication or
protected-data state changes.

## 2026-11-12 frequency prior reclassified as privileged reference

Per user direction, the fixed training-frequency output is no longer a success
control or epoch-selection operand. It receives an explicit training-corpus
content vocabulary/frequency table and median content-length budget unavailable
to the MEG-conditioned generator at inference. Keep its absolute score in every
complete report as a privileged lexical reference, but select and interpret
conditioning against shuffled, circular, duration-matched, absent and
mean-prediction controls. Matched/shuffled absolute content/all-word F1 and
uplift remain the leading endpoint.

Preserve original manifests, panels and the old frequency-inclusive calculation
for audit only. New policy:
`experiment-plans/capability_matched_epoch_selection_v2.json`. No fitted model,
control artifact, seed requirement or confirmation/test boundary changed.

## 2026-11-12 guided DIRECT continuation deferred for no-ADA signal

To meet the user's no-ADA information deadline, zero-runtime guided DIRECT job
9347320 and unused controller9347321 are administratively deferred. Preserve
exact NCM281/end45000/attempt1 from committed update40000; no running job or
retry is affected. The active/pending model queue now contains only fully
no-ADA POOLED/9345580, COMBINED/9346493 and TEMPORAL/9346863. Capacity jobs do
not create W&B entries; COMBINED's full-run entry appears when its worker starts.
Receipt: `campaign-status/noada_priority_20261112/direct_deferral_for_noada_signal.json`.

## 2026-11-12 three fully no-ADA arms prioritized

At the user's direction, zero-runtime pending O3072 job9345844 is deferred with
its exact NCM273/end45000/attempt1 request preserved. It is not a failed run and
consumes no retry. T5 remains paused and all seed83 work remains deferred.

The submitted GPU graph is now O768 plus three fully no-ADA arms: COMBINED
full60 NCM298/9346493, POOLED capacity32 NCM305/9345580, and TEMPORAL capacity32
NCM313/9346863. Contrastive-only retains ADA contrastive supervision and waits.
`experiment-manifests/noada_priority_execution_v3.json` preserves the global
four-GPU cap. Nine routing tests passed; scientific manifests, gates, budgets,
controls, initializations and data boundaries are unchanged. Receipt:
`campaign-status/noada_priority_20261112/routing_adoption.json`.

## 2026-11-12 T5 paused; reduced-ADA full validation prioritized

At the user's direction, seed82 T5 job9345531 was stopped after3:19:34 in its
update50000 allocation. NCM289 remains resumable from the committed update45000
checkpoint with the exact end50000/attempt1 request; partial epoch35/update48545
telemetry is retained but is not a committed segment or failure. Seed83 remains
deferred and no protected panel was opened.

The freed allocation is assigned to fresh no-ADA COMBINED full60 NCM298,
job9346493/end5000, after its passed capacity32 gate. Pooled no-ADA capacity32
NCM305/9345580 continues. The global width remains4; at most2 slots now serve
the already-registered reduced-ADA arms. Original NCM scientific manifests,
sources, budgets, controls and gates are unchanged.

The first wrapper call stopped before new model submission on an operational
namespace error after the T5 pause. Preserve v1 and its failure. Corrected
`experiment-manifests/ada_priority_execution_v2.json` was registered before
job9346493; all7 routing tests passed. Both correction and final adoption are
`APPLIED_VERIFIED` in `campaign-status/ada_priority_20261112/`.

## 2026-11-12 replication deferred by user

Current focus is seed82 development to improve NCM against T5. Seed83 is the
planned independent initialization/replication, not a new architecture. No
seed83 job or fitted artifact exists across the registered original/no-ADA/
contrastive-only arms. The user explicitly defers these replicas for now.

The hash-bound `seed82_focus_execution_v1.json` operational amendment disables
automatic82→83 progression and rejects any non82 model submission. Five routing
tests passed; replacement CPU callbacks9345937–9345940 are active. No scientific
model job was interrupted, no seed82 budget/gate changed, and all old manifests
remain immutable. Seed83 registrations remain deferred for later explicit
authorization; two-seed selection/confirmation prerequisites are not waived.
Receipts: `campaign-status/seed82_focus_20261112/`.

## 2026-11-11 priority clarification: ADA contrastive only, cosine off

The user explicitly chooses retaining ADA contrastive supervision while setting
cosine to zero, alongside priority for the fully no-ADA arms; cosine-only work
is deferred. NCM319–326 register fresh ordered768 combined smoke/capacity4/
capacity32/full60 stages at seeds82/83. Full runs are NCM322/326. Relative to
current guided O768, remove only cosine3; retain NCM codeCE1, ADA contrastive2,
strict auxiliary.2 and identical architecture, initialization, optimizer,
controls, data, independent gates and60-epoch budget. This is ADA-guided training
through the contrastive target; it is distinct from the fully no-ADA arms.

`experiment-plans/contrastive_only_v1.json` and
`experiment-manifests/contrastive_only_execution_v1.json` bind implementation
and provenance. Fresh encoders/bridges/head and released XSum only; repeat the
audited NCM261 split/normalization/canonical identity checks on workers. Keep
confirmation345 and every final test closed. No NCM-likelihood contrast term
was added; that was an alternative interpretation rejected by the user.

Operational priority deferral moved only zero-runtime pending T5 job9342930
behind the first fully no-ADA smoke. Exact NCM289/end40000/attempt1 request and
its committed35000 parent remain in the ledger, without a consumed retry or
scientific failure. Unused CPU callback9342947 was cancelled. No running model
was interrupted; all original full budgets remain. NoADA combined smoke9343069
is now RUNNING, with CPU callback9343072. Contrastive-only will share the one
ablation slot, under the global four-GPU bound, after its CPU/source/lineage
preflight. New isolated dispatcher version2 adds its registration/trainer
without editing pinned scientific sources. Preserve all routing receipts.

## 2026-11-11 complete ADA-supervision removal: NCM-295–318

User-authorized additional PrincipledNCM arms, campaign
`principled_no_ada_v1`. All24 stage manifests were registered before fitting.
COMBINED uses the current O76816-pooled+8-ordered route with only the two ADA
losses removed; POOLED uses current DIRECT16-pooled with those losses removed.
TEMPORAL uses the O768 eight ordered bins alone, with unused pooling/output
modules frozen. It is a new route ablation, not a rerun of the older32-token
resampler/cross-attention architecture. All operative MEG paths train end to end.

Each architecture has independently restarted smoke/capacity4/capacity32/full60
stages at seeds82/83. Full IDs: COMBINED298/302, POOLED306/310,
TEMPORAL314/318. Exact ADA arrays are absent from the loader, cosine and
contrastive weights are zero, and every MEG encoder/bridge is freshly
initialized; released XSum is the only fitted model initializer. Retain .2
strict-content auxiliary only in COMBINED, matching its current guided arm;
DIRECT/POOLED and TEMPORAL have no lexical auxiliary. Cross-route comparisons
therefore do not isolate temporal conditioning alone.

Reuse audited NCM261 training/validation data and normalization,11092/278 rows,
104 training recordings. Repeat complete ancestry, canonical recording/window,
derivative and normalization checks on workers. Confirmation345 stays closed.
Full training is83220 updates/60 epochs, with unchanged independent gates,
controls, native/coarse12 profiles, lexical/collapse metrics, all9-level loss
monitoring and frozen validation-only two-seed epoch selection.

The registered operational amendment reserves at most one of four total
BrainNCM GPU jobs for noADA; the other slots rotate the existing trials at
exact segment boundaries. Existing scientific sources and budgets remain
immutable. Replace only validated zero-runtime CPU routing jobs after preflight.
Initial CPU-only preflight job9342915; GPU fitting remains gated on its pass.
See `experiment-plans/no_ada_v1.json`,
`experiment-manifests/no_ada_execution_v1.json`, and
`campaign-status/no_ada_20261111/model_registration.json`.

Mandatory launch/resume policy: `NO_MEG_LEAK_POLICY.md`. Complete fitted ancestry,
canonical recording/window identity, cached derivatives and normalization must
be audited before launch and at worker start. Unknown local provenance blocks
launch. NCM-034 descendants cannot initialize clean historical400 experiments.

Snapshot date: 2026-10-30.

This is a compact index. The binding definitions, hashes, stage gates, failures,
and exact status vocabulary are in
[PROJECT_NCM_EXPERIMENT_HARNESS.md](PROJECT_NCM_EXPERIMENT_HARNESS.md).
Machine-readable registrations are under [`experiment-manifests/`](experiment-manifests/).

## Campaign map

| IDs | Campaign | What was tested | Evidence state |
| --- | --- | --- | --- |
| NCM-001–004 | Initial predicted-ADA route | Asset audit, smoke, 4-row and 32-row soft-prefix capacity | Audit and fitted gates passed |
| NCM-005–016 | Initial full-data adaptation | Bridge-only, LoRA, full NCM, and full-stack pilots plus operational recoveries | Negative/incomplete validation pilots; failures preserved |
| NCM-017–019 | Cached legacy high-cosine diagnostic | Sentence-disjoint legacy cache and full-stack adaptation | Exposure-affected negative diagnostic |
| NCM-020–034 | Full legacy56 corpus | Original-corpus export, staged bridge/NCM/VQ arms, one-epoch pilot, continuation to epoch 20 | Development-exposed diagnostic lineage |
| NCM-035–042 | Generator/loss alternatives | Direct T5 and matched-versus-shuffled contrastive NCM branches | Fitted gates passed; full branches remain separate |
| NCM-043–045 | Sherlock1 sessions 11/12 | Corrected panel construction and fixed-checkpoint diagnostics | Historically exposed, observation-only |
| NCM-046–055 | Direct raw-MEG 60k | Fresh conformer + inherited bridge/NCM, fitted gates, full400 plus held94 trajectory | NCM-055 reached 60k; archived generations had active inference dropout |
| NCM-056–057 | Semantic and aligned comparisons | BERTScore and raw-MEG epoch9 versus legacy epoch40 | Offline post-hoc diagnostics |
| NCM-058–059 | Saturation extensions | Minimum epoch50, maximum epoch100 duration registrations | NCM-059 superseded before launch by deterministic correction |
| NCM-060–068 | Temporal versus pooled cross-attention | Source audit, paired smoke/capacity gates, two-epoch pilots, comparison | Paired architecture pilot completed |
| NCM-069 | Corrected direct-60k continuation | Exact NCM-055 state with deterministic eval-mode generation | Epochs43–46 complete; continuation to >=50 queued |
| NCM-070–074 | Saved-generation diagnostics | Epoch14, epoch43, epoch24/26, and epoch29 metrics/examples | Offline post-hoc diagnostics |
| NCM-075 | Temporal cross-attention to epoch50 | Exact NCM-064 continuation with deterministic evaluation every epoch | Epoch17 complete; trajectory active |
| NCM-076 | W&B comparison view | Common epoch-indexed temporal/direct metric namespace | Visualization only |
| NCM-077–088 | Bilateral-five-second pooled MEG | Asset audit, operational recovery, fitted gates, pilot, epoch50 controller | User-closed negative at NCM-088 epoch26; all completed epochs collapsed to one output |
| NCM-089–090 | Direct epoch44 semantic diagnostics | Frozen BERTScore and SBERT scorers on all six conditions | Completed; semantic metrics remain secondary |
| NCM-091–094 | Temporal MEG soft prefix | New prefix interface, repeated gates, fixed epoch50 trajectory | Smoke passed; capacity4 active; later stages fail-closed |
| NCM-095 | Unified W&B validation view | Common content-word, token-count, diversity, and repetition schema for all active trajectories | Visualization only; initial publication complete and refresh jobs queued |
| NCM-096–099 | Twenty-epoch MEG margin objective | Reward matched MEG target-code likelihood relative to shifted memory | Registered; repeat gates before full20 |
| NCM-100–103 | Ten-second prefix MEG only | Exclude original sentence crop; use preceding10 seconds | Asset audit passed; repeat gates before full20 |
| NCM-104–107 | Ten-second suffix MEG only | Exclude original sentence crop; use following10 seconds | Asset audit and gate chain precede full20 |
| NCM-108–112 | Sherlock + clean MOTH raw-MEG | Natural union of11,315 Sherlock and2,652 MOTH training-only rows | Audit passed; smoke, fitted4/32 gates and fixed60k endpoint queued; MOTH val110/test26 excluded |
| NCM-113–116 | Natural-mixture operational recovery | Identical interleaved recipe; corrected gate markers and shared W&B entry | Registered; replaces unstarted NCM-109–112 GPU chain |
| NCM-117–120 | Sherlock/MOTH dataset indicator | Identical natural mixture plus learned two-domain prefix bias | Registered; independent gates then fixed60k; same validation400/94 |
| NCM-121–125 | Content-word auxiliary and comparison view | Training-only lexical-presence loss plus unified report | Smoke passed; fitted/full chain queued |
| NCM-126 | Margin continuation | Exact NCM-099 continuation through fixed epoch50 | Registered scheduler chain |
| NCM-127 | Soft-prefix classifier-free guidance | Frozen NCM-069 epoch50, fixed scale0/.5/1/2 decoding grid | Registered decoding-only development diagnostic |
| NCM-247–250 | Clean autoregressive T5 decoder control | Same MEG-predicted semantic input and lexical objective; replace NCM/VQ generation with bridged released T5-small | Job9304440 eligible/pending resources; full60k chain ahead of prefix2 and pooled768 remainder for matched validation400 comparison |
| NCM-251–256 | Best-recipe causal 2-second MEG prefix | Exact window audit; clean direct smoke/capacity4/capacity32/full60k; fixed NCM-206 coarse decoder and persistent71 scorer-only report | Registered prelaunch; canonical end and training-only normalization preserved |
| NCM-257 | Ordered3072 exact-state duration extension | Continue NCM-241 fixed60k through 50 additional complete epochs, ending epoch92/update130180 | Registered continuation; same W&B arm, original LR floor, final test closed |
| NCM-258 | Ordered768 exact-state duration extension | Continue NCM-237 fixed60k through 18 additional complete epochs, ending epoch60/update84900 | Active parent55k; jobs9313073--9313082 queued; CPU retry relays9317291--9317299 remove successful-primary no-op delays; final test closed |

Some IDs are operational replacements or dependent controllers and therefore do
not have a standalone local JSON until their prerequisite endpoint exists. The
chronological harness preserves those decisions and explains every gap.

## Current baselines

1. **Working direct raw-MEG baseline:** NCM-069 epoch44 on the exposed full400
   panel. Matched strict F1 .0152239, 24/400 rows with hits, unique fraction
   .6250, effective modes 168.19, top-1 fraction .0725.
2. **Legacy development incumbent:** NCM-050 epoch43 on the exposed 425-row
   Sherlock1 sessions11/12 panel. Matched strict F1 .0129322 and 32/425 hit rows.
   Epoch43 has saved strings/metrics but no saved checkpoint; epoch40 is the best
   preserved reusable checkpoint.
3. **Binding scientific status:** neither baseline beats its strongest registered
   control. Neither is a formal Stage-3 or final-test pass.

These panels differ in population and training lineage. Raw scores across them
are descriptive; compare rates and controls, not only the headline F1.

## Active snapshot

- NCM-069 deterministic direct continuation: saturated and complete at epoch50;
  epoch44 remains the user-designated working baseline by hit-row coverage.
- NCM-075 temporal cross-attention: epochs through41 complete; job9205356
  advancing toward epoch42 with its chain through epoch50 intact.
- NCM-094 temporal prefix: epochs through23 complete; job9207275 advancing
  toward epoch25 with its chain through epoch50 intact.
- NCM-087/NCM-088 bilateral-5s pooled pilot: user-closed negative at the last
  complete boundary, epoch26/update36790. Every completed full400 epoch3--26
  had one unique output and no matched/control separation. Training jobs
  9209386--9209393 and bilateral-only sync jobs9209742--9209749 were canceled;
  all metrics, generations, W&B history and resumable state remain preserved.
- NCM-103 prefix10-only: smoke and both fitted gates passed; job9209416
  advancing through its first epoch, with full20 queued.
- NCM-098 margin capacity32: exact timeout recovery9210779 is pending for a
  standard GPU at update9750/10000. NCM-099 full20 remains gated on its pass.
- NCM-104–107 suffix10-only: complete gate/full20 chain queued after the
  prefix10-only endpoint, retaining the two-GPU cap for the new campaign.
- Sherlock+MOTH: NCM-108 audit passed. Original unstarted NCM-109–112 has
  prerequisite-marker defects; NCM-113–116 operationally replaces it with the
  identical scientific recipe. Jobs9211640–9211654 follow the context lane.
- NCM-117–120 adds only dataset identity to the same natural81/19 mixture;
  jobs9211655–9211669 follow the margin lane. Both complete independent gates
  before fixed60000-update full runs. Mapping is in
  `campaign-status/sherlock_moth_indicator_v1/jobs.json`.
- NCM-103 timed out at update7000 toward the7075-update epoch5 endpoint;
  bounded exact recovery9211639 restores its existing continuation path.
- Both new dataset chains are released under standard QoS. Original unstarted
  MOTH jobs9211132–9211146 were replaced; no MOTH training result exists yet.
  A zero-update prelaunch reporting-metadata correction and its original/revised
  hashes are preserved in the same campaign directory.
- User-authorized active management replaces whole-campaign MOTH waits with
  alternating context/interleaved and margin/indicator segments, retaining two
  campaign GPU lanes and every scientific gate. Latest scheduler overrides are
  in `campaign-status/sherlock_moth_indicator_v1/progress_management_20261030.json`.
- NCM-095 publishes all of these under identical `validation400/*` and
  `validation94/*` W&B keys and refreshes after each remaining segment.

2026-10-30 scheduler check confirmed progress in all four running arms. The
existing NCM-098 recovery and14 pending overnight campaign jobs now accept
`interactive,short`, all standard QoS. Dependencies, resource limits, source,
scientific manifests and budgets were preserved; no duplicate jobs were
created. Verified receipts are in `campaign-status/overnight_content20_v1/`.

This snapshot will age. Scheduler state is operational metadata; scientific
results only change when a registered endpoint writes a complete receipt.

## Standing W&B contract for new experiments

Beginning with NCM-113, one experimental arm has exactly one stable W&B run
identity across audit, smoke, fitted gates, scheduler segments, retries, and
full training. Gate stages add compact `gate/*` status fields to that run; they
do not publish fitted learning curves into the validation workspace. Only a
complete validation epoch adds a trajectory point.

The exposed development panels remain named `validation400` and `validation94`,
never holdout or test. The primary 400-row view uses epoch as its axis and the
short fixed names `f1_content`, `rows_hit`, `words_hit`,
`different_words_hit`, `wer`, `f1_all_words`,
`margin_vs_strongest_control`, and the `collapse_*` measures. All registered
controls are logged under the same namespace. Scheduler resumes reuse the same
run ID, so an experiment cannot appear as one W&B entry per allocation.

The fail-closed implementation is
[`brainncm/wandb_validation_contract.py`](brainncm/wandb_validation_contract.py),
and every NCM-113+ manifest is checked by
[`scripts/validate_wandb_contract.py`](scripts/validate_wandb_contract.py).
Existing immutable NCM-001–112 manifests and W&B history are grandfathered and
are not rewritten or silently merged.

## 2026-10-30 recovered MOTH and content-word auxiliary campaign

Both MOTH smoke retries completed with identical all-condition checkpoint replay:
NCM-113 job9216452 and NCM-117 job9216453. Original failed attempts are archived,
all eight original scientific manifest hashes are unchanged, and capacity4 jobs
9211641/9211656 now depend on their successful own-arm retries. Both capacity4
jobs are running. The original margin/context exact-resume paths remain queued
through their unchanged scientific prerequisites; completed negative runs are
not restarted. No final-test panel is opened.

NCM-121–124 add one Sherlock-only strict-content-word auxiliary-loss arm, with
the complete fixed protocol in `experiment-manifests/content_word_auxiliary_v1.contract.md`.
The real-model smoke NCM-121 job9216599 passed, including positive auxiliary-head
gradients and identical checkpoint replay. Independent5000-/10000-update fitted
gates and all twelve5000-update full segments are released in a standard-QoS
dependency chain, sharing the existing two campaign GPU lanes. No fitted weights
initialize full training. The new arm's single W&B identity is
`ncm124-content-word-auxiliary-s82`. All three arms use the simple canonical
validation400 metrics and complete-epoch axis; gate curves are not published.

NCM-125 is presentation-only: ten live comparison panels query the two native
MOTH entries, the content-word entry, and the existing direct comparison entry.
Fixed epoch44 reference curves use a separate baseline400 namespace, preserving
the original direct trajectory. No extra experiment run is created. Source hashes,
job/dependency receipts and failed reporting attempts are retained. The working
browser link is the project report route under `/wandb/`; the report SDK's
returned root-level Forge link omits this required prefix.

Verified report:
<https://forge.coreweave.com/wandb/giladland-university-of-oxford/Principled_BrainNCM/reports/MOTH-and-content-word-loss-vs-direct-epoch44-Sherlock400--VmlldzoxODIxMDQyNg>.

## 2026-11-01 prepared direct soft-prefix loss pair

NCM-128/129/130/131 prepare the independent smoke, capacity4, capacity32 and
full60000-update stages for direct soft-prefix likelihood-margin training.
NCM-132/133/134/135 prepare the same sequence with the existing weight.20
strict-word presence loss added. All eight are `REGISTERED_PREPARED_NOT_SUBMITTED`.
Their paired comparison isolates content supervision while holding the margin,
soft-prefix architecture, fresh conformer/NCM-034 initialization, training
population and optimizer fixed. Existing content-only NCM-124 is retained;
the temporal NCM-099/126 trajectory is contextual rather than a paired baseline.

Each arm has one W&B identity: `ncm131-soft-prefix-margin-s82` or
`ncm135-soft-prefix-margin-content-s82`. Independent fitted gates retain the
original budgets and thresholds. Full trajectories retain all400 development
rows, exact94 subset, all six controls, generated strict F1/strongest-control
margin, hit rows/words/types, WER and collapse operands after every complete
epoch. The immutable scientific recipe is
`experiment-manifests/soft_prefix_loss_pair_v1.contract.md`.

No new job or transfer occurred during preparation. Thirty allocations are
planned on one future replacement lane, preserving the existing four-lane
cap. Full remote preflight and registration of actual held job IDs remain
mandatory before release. Preparation evidence and the read-only plan are
under `campaign-status/soft_prefix_loss_pair_v1/`.

## 2026-11-01 authorized execution of the prepared loss pair

Following "monitor and continue", all eight NCM-128--135 full remote preflights
passed. Jobs9224117--9224146 implement the registered one-lane plan after plain
MOTH endpoint9211654. The held mapping was saved before release. These are
queued allocations, not completed scientific results. One source W&B entry per
arm and every original fitted gate remain in force. The submission receipt is
`campaign-status/soft_prefix_loss_pair_v1/submission_20261101.json`.

Existing content capacity32 resumes exactly from9648/10000 in job9224116;
the full NCM-124 chain is reconnected after it. CFG remains behind its exact
replay gate and has an instrumented implementation audit queued after indicator
MOTH completes. The CPU-only monitor and recovery receipts preserve all failure
and result history. Protected tests remain closed.

## 2026-11-02 overnight execution and joint target

NCM-128--135 remain the paired direct soft-prefix margin and margin/content
experiments. At the user's overnight request their two registered arms now
have independent scientific dependency lanes, alongside content-only NCM-124
and context, within the four-campaign-GPU cap. No new loss sweep or test panel
was opened. A bounded CPU supervisor can recover verified infrastructure
interruptions from exact state and preserves failed scientific gates.

The monitor compares all completed validation400 epochs against the fixed
direct epoch44 content and collapse operands together. WER alone, diversity
alone or a collapsed F1 peak cannot count as a joint development win.
H100/94GB CFG replay job9226395 tests the newly verified parent/replay hardware
difference while preserving the exact scale0 gate. Full execution and scheduler
receipts are under `campaign-status/overnight_20261102/`.

## 2026-11-02 frozen MEG lexical candidate-ranking pair

NCM-136 is the fixed CFG-pool code-likelihood/repetition ranking control.
NCM-137 adds frozen MEG-predicted word evidence to the identical candidates.
Both evaluate the prespecified NCM-124 updates30000 and60000, with no optimizer
updates and a train-only32-row replay prerequisite before all400/94 development
rows/controls. This directly tests whether the existing auxiliary head supplies
useful content that ordinary greedy generation does not use. It does not change
the ongoing parent, margin-only or combined training recipes.

One W&B entry per arm uses checkpoint_update for these frozen snapshots and
the same simple validation400 metrics. The primary endpoint stays strict F1
minus strongest control at60000; no collapsed F1-only peak counts as a joint
win. Fixed coefficients/scales, immutable parent snapshots, candidate tables,
ordinary greedy references and every negative result are preserved. Protocol:
`experiment-manifests/meg_lexical_rerank_v1.contract.md`. Actual snapshot,
paired-GPU and bounded daytime supervision jobs are registered before release
in `campaign-status/meg_lexical_rerank_v1/jobs.json`. All protected tests remain
closed and the four-campaign-GPU cap remains in force.

## 2026-11-02 direct persistence and error-slice rescue

NCM-138 completed a source/input-bound CPU-only analysis of saved deterministic
direct NCM-069 epochs43--50. Exact-output mode multiplicity>=5 persisted for
>=6/8 epochs on71 of400 rows; all71 had zero lexical hits across the window.
Thirty-nine rows were in such modes at all8 epochs, and31 input rows kept one
exact wrong output throughout. Within-recording row permutations showed this
concentration exceeds what independent redistribution of the epoch-specific
rates produces. These are descriptive observations on correlated checkpoints,
not causal MEG or independent-recording evidence. Full400 hit counts/rates,
all controls, every row and fixed examples remain in artifacts/NCM-138.

NCM-139 is a scorer-only follow-up on the already registered NCM-136/137
30000/60000 decoding outputs. Freeze the NCM-138 audit hash and71-row error
slice before viewing new outcomes. Measure content rescue separately from
mere escape into another wrong output, and retain all other329 rows plus
canonical whole400 metrics. No row ID/reference enters training or ranking.
CPU reports create no optimizer update, generation or additional W&B entry.

The next direct-training hypothesis is training-only hard-case mining and
suppression of confidently generated wrong modes, with a full-model training
generation audit first to distinguish incomplete fitting from generalization.
This is a proposed follow-up, not a launched training recipe or a change to
current writers. Any such arm must independently register its loss/budget,
derive mining decisions only from training data and repeat affected gates.

## 2026-11-02 cross-run persistence comparison

NCM-140 completed a frozen-inventory CPU-only comparison across nine valid
400-row series, plus a separate exact94 legacy comparison. Latest8 complete
epochs at the registered cutoff are used, preserving different-budget caveats,
every original control and all development-exposure labels. Fixed definitions,
input/source hashes and deterministic examples are retained in artifacts/NCM-140.

Of direct's71 persistent-mode rows, overlap is68 plain MOTH,70 indicator MOTH,
61 content-only,38 temporal prefix,42 temporal cross-attention and20 temporal
margin. Only temporal cross-attention recovers a non-repetitive/non-shared-mode
strict hit on at least2 epochs for one of those71; the other six methods do not.
The older temporal-margin arm is distinct from the currently gated direct
soft-prefix margin/content pair. Bilateral5s and prefix-only10s are globally
mode-collapsed in these windows, so their overlaps carry no row-specific evidence.

Six rows are persistently mode-collapsed in every one of the seven non-global
400-row methods. Separately,320/400 have no strict hit in any of their respective
windows. These are different error definitions; neither identifies a causal
MEG defect. On the separate94-row projection, legacy has no persistent repeated
output modes under the common94 threshold. Strongest-control selection and the
whole400 direct challenge remain unchanged; there is no scientific promotion.

The registered core source/manifest were not modified after a scalar-export
failure. A separately sealed JSON conversion wrapper repaired only output
serialization. Four overlap/alignment tests and one scalar-conversion test pass;
the prior persistence/rescue guards also remain passing. Receipts are in
`campaign-status/cross_run_row_persistence_v1/`. No model or active writer changes.

## 2026-11-02 decoder word supervision and frozen-decoder control

NCM-141 audits512 frozen training generations from direct50 and content30k,
without fitting or opening a development/test loader. It distinguishes fitting
failure from generalization and cannot serve as held-MEG evidence.

NCM-142--145 supervise strict words from target-free first-level decoder query
features, allowing lexical gradients through the NCM, bridge and conformer.
NCM-146--149 repeat the recipe with NCM weights frozen/excluded from optimization,
keeping identical train-mode dropout. This tests whether decoder adaptation
contributes to content loss. The word head stays training-only; ordinary MEG-
conditioned greedy generation and all controls remain unchanged.

Each arm repeats independent2-update smoke, capacity4/5000 and capacity32/10000
gates, then independent fixed60000 full training if passed. Initial lineage,
data/vocabulary, seeds, optimizer, .20 lexical weight and thresholds are fixed;
query invariance and lexical gradient checks run before the first update.
No development error row becomes a training weight or generation input.

One W&B entry per arm spans gates/resumes, with canonical complete-epoch400/94
metrics. Strict content F1 against strongest control remains primary; a joint
direct win also requires content hit counts and collapse improvement. Current
margin/content writers and the content60k endpoint remain required. The new
pair alternates in the content lane; the audit precedes existing CFG in the
context lane, preserving the four-GPU cap. The actual pending insertion boundary
is content50k after already completed45k. CPU supervision is extended12 bounded
hourly windows. Protocol: experiment-manifests/decoder_lexical_v1.contract.md;
registered held jobs and release receipts: campaign-status/decoder_lexical_v1/.
Protected tests stay closed. Training-only hard-case mining remains a proposal,
not an authorized recipe automatically substituted after an unsuccessful gate.

## 2026-11-02 further content training and natural MOTH interleaving

The user designates NCM-137fixed30k a promising leading development candidate,
requests further training and MOTH interleaving, and asks for semantic/word-error
uplifts over circular/shuffle. Preserve the30k full-state seal and all artifacts;
the original content60k and fixed136/137reranking remain required. Direct44 stays
the working joint content/count/collapse reference; no scientific pass is claimed.

NCM-150 completed CPU-only offline BERTScore scoring of temporal-prefix094epoch50
and lexical-reranking137update30000 on all400 rows and six conditions. Frozen
RoBERTa-large/layer17/no-IDF matches the earlier089 recipe. Preserve raw/rescaled
scores, descriptive paired-row intervals, per-recording scores, WER and word
overlap. No generator/optimizer/test route or additional W&B identity is used.

NCM-151--154 add natural MOTH interleaving to the unchanged content-word loss
recipe, with independent fresh stages and unchanged2/5000/10000 fitted gates.
All11315Sherlock+2652MOTH rows are shuffled without replacement; retain the
Sherlock-only4454-word vocabulary, no50/50 sampler and no indicator. Full budget
is60000, in5000-update segments with complete-epoch400/94 metrics. Equal update
counts do not equalize Sherlock exposure, which remains an explicit caveat.

NCM-155/156 repeat the original fixed code/repetition versus lexical ranking
comparison at the new mixed parent's30000/60000 snapshots. No optimizer updates,
coefficients/scales/selection changes or target inputs are introduced. Each new
snapshot requires exact training-only candidate/decision replay before development
generation. One W&B entry per scientific arm spans stages/resumes; no smoke-only
entries. Protocol and immutable registrations: experiment-manifests/moth_content_v1.contract.md
and NCM-151--156.json. Actual queue/pacing/recovery receipts are under
campaign-status/moth_content_v1/. Preserve four GPU lanes and protected test locks.

## 2026-11-03 capacity checkpoint throughput repair

Register a separate I/O-only execution amendment for capacity NCM143/144/147/148
and NCM152/153. Retain original scientific manifests/source and full5000/10000
budgets; suppress only redundant per-tiny-epoch checkpoint disk writes. Preserve
the registered250-update interval, all evaluation/post-evaluation saves and final
endpoint, full state construction/RNG queries, losses, sampling, optimizer,
decoding, gates and W&B identities. Full-training cadence remains unchanged.

Five controlled tests pass, including identical stochastic model/optimizer/LR/
RNG results. The production wrapper checks serializer RNG neutrality on its GPU
before original seed/reset/resume. Register hashes before a controller-locked
exact continuation of the two running capacity writers; preserve stopped
archives, repair all scientific/pacing successors and recovery identities before
release, and retain independent initialization of future gates. No new scientific
arm, capacity promotion, test access or W&B run is added. Four GPU lanes and
active full-training writers remain intact. Records:
campaign-status/capacity_checkpoint_cadence_v1/.

Queue-only amendment at2026-11-02T22:52:47UTC: NCM124 update50000 now follows
the running NCM131 update15000 segment; NCM131 update20000 retains its own
previous segment and gains optional decoder-capacity4 pacing. This prioritizes
the fixed60000 content/ranking comparison without stopping an active full run
or changing any scientific gate. Preserve four GPU slots, all budgets, original
manifests and W&B identities. Two exact capacity continuations are pending GPU
priority;12 bounded CPU-only backfill watch windows are registered. Read-back
receipts are under campaign-status/capacity_checkpoint_cadence_v1/.

NCM-157 is a completed metadata-only follow-up of frozen persistence/rescue and
training audits. The exact71 persistent direct failures have median MEG window
duration2.032s versus3.312s for the other329; the pattern remains within each
recording. Six rows persist across seven non-global methods. The30k reranker
recovers0/71 content hits despite22/71 mode escapes. Training also collapses.
True-length attention/pooling masks exist; unmasked temporal BatchNorm motivates
a padding-sensitivity hypothesis, not a proven bug or bad-signal label. No new
generation, model change, optimization, W&B entry or test access. Reports and
provenance: artifacts/NCM-157/ and campaign-status/persistent_meg_followup_20261103/.

November3 monitoring: fixed NCM-137 update60000 completes at strictF1 .01828336,
23/400 hits (5.75%),27 words/15 types,247 unique outputs and repetition .3425.
F1 is20.1% above direct44, but it still misses the joint coverage/diversity
challenge. Preserve30k and60k snapshots and all negative controls. Frozen71
rescue remains0 hits despite31 mode escapes. NCM-147 completed its5000-update
fitted gate at .983333/+ .733333; capacity evidence only.

Restore original interactive,short eligibility for pending NCM-143/152 after
finding the obsolete short-only watcher excluded the RTX8000 node. Retire only
that CPU housekeeping chain, preserve normal exact recovery, and remove obsolete
margin pacing after content/ranking completion. Four independent lanes remain.

NCM-158 is a registered/released CPU-only training padding diagnostic, job9243280.
Two fixed full-data encoders/eight training windows; same signals and true lengths,
different trailing zero padding; eval and isolated temporal-BatchNorm modes,
exact state restoration. No optimizer, generation, fitted checkpoint, W&B run or
test access. Gate/budget changes and a new full normalization arm are not implied.
Live receipts and decisions: campaign-status/status_decisions_20261103/;
quantitative report/examples: artifacts/status_20261103/report.html.

NCM-158 completed on CPU with both encoders/all eight training examples and
exact state restoration/replay. Padding2500 versus992 changed normalized
predictions by maximum L2 .73015 direct/.69814 content with temporal BatchNorm
statistics enabled, versus .00035/.00321 in eval. Next hypothesis: masked
temporal BatchNorm under an unchanged decoder/loss recipe and fresh normal
stage gates. Plan only, not a registered/launched full arm:
experiment-plans/masked_temporal_normalization_v1.json. Existing GPU work and
all protected tests remain unchanged.

NCM-159 completes fixed60k BERTScore/WER/overlap diagnostics on the same400 rows.
Lexical matched raw BERTScore .82857966 has uplift+.00261848 circular and
+.00316420 shuffled, with descriptive paired-row95% intervals above zero;
versus direct44 it is+.00013989 with an interval spanning zero. Semantic60k
summaries were verified in the existing136/137 entries; no new run/history point.

NCM-160 registers exact60000-to80000 content continuation, unchanged60000 cosine
horizon/.1 floor and complete optimizer/head/RNG/order/cursor state. NCM-161/162
extend the existing136/137 frozen ranking series at fixed70000/80000. NCM-163--166
repeat independent2/5000/10000 fitted stages then freshfull60000 for masked
temporal BatchNorm under the unchanged content-loss recipe. NCM-167/168 freeze
the same ranking comparison at masked30000/60000. Original sources, baselines,
all controls, gates and protected-test locks remain unchanged.

All nine full source/data/parent preflights passed; actual encoder equivalence
passed on allocated CPU9243339 and a local source mirror;14 focused tests pass.
Register/release19 training segments, four paired-ranking GPU jobs and four CPU
snapshot jobs on one shared existing lane, preserving the active combined writer
and its remaining budget. Prefix barriers preserve four-GPU concurrency even on
negative-gate cancellation. Eight additional bounded supervisor and eight metric
windows continue exact recovery/observability. Receipts:
campaign-status/lexical_bn_day_20261103/; protocol:
experiment-manifests/lexical_bn_day_20261103.contract.json.

NCM-169 completes a scorer-only audit of the original four60k candidates: zero
matched candidate content hits on the frozen71, versus25 available/23 selected
hit rows across400. Forty-one of71 never have adjacent repeats;70 have eligible
strict references and the one empty reference remains in the denominator.
NCM-170 registers bounded CPU-only all-run saved-panel tracking of71 recovery,
controls and329 regressions; two focused tests pass. Masked smoke/capacity4 are
moved before the pending65k continuation without changing gates, budgets or
active writers. Receipts: campaign-status/persistent_failure_followup_v2/.

NCM-170 operational observer continuation,2026-11-03: after its original eight
windows completed normally, register/release eight additional serial CPU-only
windows9245902--9245909. Preserve original manifest/source/frozen inputs, all
scientific budgets/gates, complete400/all-control endpoints,71/329 diagnostics
and test locks. No model updates, generations, GPU jobs or new W&B identity.
Registration/resource audit: campaign-status/persistent_failure_followup_v2/observer_extension_registration.json
and observer_extension_jobs.json. Fixed lexical70k completes below60k
(F1 .0094573 versus .0182834,9 versus23 hit rows); retain60k shortlist and the
registered80k endpoint. Both decoder32 fitted gates passed; maskedBN32 and
independent full decoder145 are now running. These capacity passes establish
fit capability, not development rescue.

2026-11-04 observation renewal: all prior CPU windows completed normally;
register eight serial bounded CPU bundles of unchanged recovery/whole400/collapse
observers. No new scientific experiment or W&B entry; all endpoints/gates and
test locks retained. Registration and execution receipts:
campaign-status/monitor_continue_20261104/.

NCM-171 completes a scorer-only content-opportunity audit: frozen71 median2
strict reference words versus4 elsewhere. Recording-only duration rank-.38438
weakens to-.25059 within recording/word-count/prior-hit strata; all400 remain,
342 in mixed strata. Descriptive/coarse conditioning does not establish a MEG
cause. Report and invariant checks: artifacts/NCM-171/. A duration-matched MEG
shuffle diagnostic is planned, unregistered and unlaunched:
experiment-plans/duration_matched_control_v1.json.

2026-11-04 storage housekeeping removes50 completed fitted-stage weight files,
41.037GiB, under the existing user cleanup instruction. Baseline/init/parent
hashes agree before/after; current states and all nonweight artifacts retained.
Tombstones: campaign-status/checkpoint_cleanup_20261104/. Eight renewed CPU
observation bundles are released and the first is running without alerts.

2026-11-04 overnight follow-up registers NCM-172--177. NCM-172 completes a
cached, within-recording duration-near control (mean absolute duration difference
34.48ms). NCM-173 completes the fixed16-contender semantic/overlap comparison,
including400/71/329, all seven conditions, fixed examples and descriptive row
intervals. Lexical60k remains the development shortlist: strictF1 .0182834,
23 hit rows,27 matched words,34.25% adjacent-repeat rows. Direct44 leads BLEU1
(.101961), ROUGE1 (.090265), wordF1 (.089747),24 hit rows and28 words; lexical30k
has the largest minimum BERTScore uplift over circular/shuffle/duration controls
(.00180581). No method jointly beats direct on all registered content/count/
collapse operands. The fixed examples do not establish broad qualitative rescue.

NCM-174/175 queue paired frozen coarse-code branching on the exact60k parent:
four original CFG proposals plus eight fixed first-level rank2/3 alternatives,
unchanged code/repetition versus MEG-lexical selectors. A32-training-row replay,
rank0 equivalence and original-four ranking check precede development generation.
Job9250230 follows the active combined25k boundary;9250231 is one bounded serial
infrastructure-only retry/skip. All future shared-lane jobs wait directly on it;
active writers and the four-GPU cap are preserved. NCM-176 fixed20-panel scoring
job9250428 and NCM-177 candidate-availability audit9250429 require the complete
paired marker, including final parent checksum. Future comparison publisher
9250368 follows successful176 scoring. Sources, prelaunch corrections, held
resource audits and release receipts: campaign-status/collapse_night_20261104/.

The71 remain diagnostic identities, never training/prompt/sampling inputs.
Existing four-candidate60k pools have zero content hits on them. Prefix50 leads
their softer overlap metrics, but its duration-controlled BERT uplift .0029803
has a descriptive interval crossing zero. All16 lack clean content recovery.
Raw BERTScore alone is misleading: maskedBN's71 shuffle uplift .01703 becomes
.000693 versus duration matching, also uncertain. No protected panel is opened.

Completed comparison summaries are read back on eight existing W&B entries;
four active native writers are explicitly deferred to avoid summary races.
No scorer/smoke entry or history point is added. The original failed publisher
receipt is retained; corrected publisher9250515 completes. Full comparison:
artifacts/NCM-173/report.html. A bounded eight-hour report-only local mirror
updates artifacts/collapse_night_20261104/index.html after overnight scoring.

2026-11-04 morning review: NCM-174/175 complete the required training replay and
full400/all-condition decoding; NCM-176 completes the fixed20-panel comparison
and NCM-177 the coverage audit. All four-only anchor selections reproduce their
historical outputs. Expanded lexical175 leads matched strictF1 (.0232206), hit
rows26, matched words30 and minimum circular/shuffle/duration BERT uplift
(.00272055). Original lexical60k remains the conservative nondominated shortlist:
175 has fewer distinct matched content words (11 versus15; direct16), and more
adjacent repetition (38.75% versus34.25%; direct41.25%). Expanded175 has267
unique outputs versus247/250, but shared-mode rows90 versus93/83. No contender
jointly wins every registered operand or exceeds frequency-prior F1 .0413496.

Expanded matched candidate coverage rises25->42/400 and0->2/71. Availability
is not actual performance: lexical selects26/400 and1/71; the71 hit is row254,
"I do not know it after all", matching know in an otherwise off-target generic
shared output. No clean71 hit is established. Expanded code/repetition174 reaches
1% adjacent-repeat rows but selects "It is very clear"53 times and has worse
effective output diversity than its four-only anchor. Adjacent repetition and
shared-sentence collapse must remain distinct outcomes.

MOTH+content154 finishes60000 updates/epoch35 with strictF1 .00687836. Its
already registered paired lexical60k evaluation156 is running. Latest margin131
epoch39/update55185 hasF1 .00998489; combined135 epoch20 .01005772; decoder145
epoch20 .01017082; frozen-decoder149 epoch17 .00803981; maskedBN166 epoch7
.01009127. These incomplete arms retain their registered budgets. All bounded
overnight observation windows ended; the sole historical alert was the deliberately
retired unstarted scorer9250232, whose replacement completed. No scientific
failure follows from that operational alert. Hashed current evidence:
campaign-status/day_review_20261104/evidence.json.

Propose, without registration or launch, conditional generated-code likelihood
reranking on the frozen expanded pool. The lexical term already subtracts
training-mean word logits; the proposed sole change concerns code likelihood.
Detailed pre-registration requirements and the2/71 availability ceiling:
experiment-plans/conditional_code_evidence_reranking_v1.json. Final tests remain
closed; no new model, budget, gate or scientific source changes in this review.

2026-11-04 coarse-code follow-ups: user authorizes pursuing the coarse-code line
while preventing collapse. Register178 conditional-code selection on the exact
existing12 candidates, and179 first-level guidance .5/1.0 adding two proposals
to those12 with the original selector. Keep exact content60k weights frozen;
no optimizer update. Code evidence changes separately from candidate generation.
Fresh32 training-only all-condition replay, zero-guidance identity, complete
original12 anchor equality,1e-4 cached/current score agreement and final parent
checksums gate the evaluation. Full400,94 and all original controls remain;
duration-matched F1/WER and strongest-all7 margin are additionally visible in
the same single real W&B entry per arm. No smoke/scorer entry or test access.

NCM-180 freezes the20 complete176 points plus178/179, with WER now displayed
in HTML alongside the unchanged semantic/overlap recipe. NCM-181 audits12/14
availability and actual selections on400/71/329, never an oracle score. Match
types, global sentence modes and adjacent repetition remain separate criteria.
One3h GPU allocation and one serial infrastructure-only retry/skip inherit the
terminal margin60k lane, preserving four campaign GPUs and all other budgets.
Renew eight bounded serial CPU observer windows after the old windows ended;
original scientific and observer sources remain untouched. Source/hash/resource/
release receipts: campaign-status/coarse_followup_20261104/. Protocol:
experiment-manifests/coarse_followup_v1.contract.json. Before submission, preserve
the initial180 publisher registration and correct its summary to use existing
validation400/f1_all_words, avoiding an unnecessary alias. No metric change.

Release receipt: GPU9256217 waits afterok on terminal margin job9224145;
serial9256218 skips unless the first ends in a registered
infrastructure state; guarded CPU9256219 runs coverage/comparison/publication.
Eight CPU observer windows9256220--9256227 are released, first running. Parent/
source preflights and four focused checks pass; new32-row model replay remains
pending GPU allocation. Release audit preserves all other writers and verifies
at most four live campaign GPUs. No new development outcome is claimed yet.

2026-11-04 operational amendment replaces178/179's unrelated terminal-margin
pacing with the vacated MOTH lane. MOTH lexical60k9238294 completed successfully;
pending H100 replay127 and every suffix104--107 allocation retain their existing
scientific dependencies and add a direct wait on9256218. Scientific parents,
sources, manifests, budgets, gates, controls and identities remain unchanged.
Pause only CPU observation for the locked ledger handoff; resume its remaining
registered windows. No active model is stopped, no extra job or optimizer update,
and at most four campaign GPUs. Before/after evidence and explicit resource-only
override: campaign-status/coarse_followup_20261104/lane_reassignment*.json.

2026-11-04 health/results check:9256217 completes178/179 on first attempt;
9256218 correctly skips retry and9256219 completes181 coverage,180 fixed22-panel
comparison and W&B readback. Original32 training-only all-condition replay,
zero-coarse-guidance identity, original12 anchors, cached-score agreement,
complete400/94/all controls and final parent checksum pass. Core summary values
and exactly one native60000 result point are independently verified on each
real arm; no scorer/smoke entry. Semantic cache probe max error1.2516e-6 passes.

NCM-178: strictF1 .0202206,24 hit rows/28 matched words/10 types,268 unique
outputs,39% adjacent repetition,78 global shared-mode rows. NCM-179: .0216531,
23/27/12,271 unique,40% repetition,92 shared-mode rows. NCM-175 reference remains
.0232206,26/30/11,267 unique,38.75% repetition,90 shared-mode rows. Conditional
scoring improves shared-mode concentration at a content/type cost; early
guidance adds one matched type but loses content and increases repetition.
Neither is a joint winner against direct's16 matched types. Retain every arm.

Candidate availability42->45/400 and2->3/71 is diagnostic, not achieved
performance. Both new selectors retain only row254 among71, matching know in
"I do not know it after all", repeated8/10 times across400. No clean71 recovery.
No formal scientific promotion. Margin131 completes its60000-update budget;
other registered training continues. Observers have no errors/alerts; H100
replay127 waits on scheduler priority. Health/readback/failure-slice receipts:
campaign-status/coarse_followup_20261104/health_check.json and frozen71_status.json.
Full comparison: artifacts/NCM-180/report.html. Protected tests remain closed.

2026-11-04 afternoon update: no joint content/count/collapse winner. Margin131
finishes60000 updates (epoch43), finalF1 .0129760; its best registered-margin
point is epoch22 .0155943,21 hit rows/23 words/11 types and52% token repetition.
Decoder145 reaches epoch28 .0121290/11 types/44.25% repetition; decoder149 latest
epoch25 .0109705/14 types/58.75%. Combined135 epoch25 .0074560/8 types/55.5%;
masked166 epoch14 .00709351/7 types/36%. Earlier registered best-margin points
were also checked; none supplies the missing joint win. Preserve full remaining
budgets and every negative. Latest evidence:
campaign-status/coarse_followup_20261104/latest_training_status.json.

Current observation window9256227 has no alerts and is the last original window.
Register/release eight serial CPU-only extensions9259007--9259014 afterany that
window, keeping original observer sources/arguments, two exact recovery retries,
all science/data/W&B identities, four-GPU cap and protected locks. No new science
or GPU allocation. Held resource/graph and release receipts:
campaign-status/monitor_continue_20261104_afternoon/.

2026-11-04 lexical-variety implementation: user explicitly authorizes more ideas
and implementation, plus all instantiations of175's11 matched words. Register182
and complete its scorer-only audit:30 credited tokens/26 rows/11 types, with every
credited instance,453 generated uses of those words including false positives,
and all reference uses/controls. Counts: adventure1, chapter1, clear1, door2,
end2, holmes6, know2, said9, sherlock1, tell1, watson4. Names plus said account
for20/30 credited tokens; end/chapter/adventure another4. Preserve the complete
HTML/JSON: artifacts/NCM-182/. This audit is never an input to fitting or ranking.

Register183 IDF-weighted lexical evidence on original12,184 original selector on
20 candidates (old12 plus eight rank4/5 one-position coarse branches),185 IDF on
the identical20, forming a2x2 study against175. IDF derives from strict-word
document frequencies across all11315 original training sentences and the entire
unchanged minimumDF2 vocabulary, normalized to vocabulary mean1. Code.25,
repetition1, lexical1 and original denominator/ties remain; no name list from
development or changed strict metric. Same frozen60k parent, zero optimizer
updates, original fitted prerequisites and fresh32 all-condition replay required.
Rank0/old-rank/uniform-score/mean-zero/original12-anchor/checksum checks precede
completion. Five focused checks pass; source/data/parent preflight passes.

186 registers all22 completed180 points plus183--185 before their outcomes;
187 compares12/20 available rows and word types with all actual selections and
the explicit clean71 proxy. All400,94 and original controls plus172 duration
remain. One native60000 W&B result per real arm; no smoke/scorer entry.

Release9259504 (shared3h frozen factorial),9259505 (one serial3h infrastructure-
only retry/skip) and9259506 (guarded coverage,25-panel semantics/WER and verified
existing-entry publication) on the completed margin lane, max4 campaign GPUs.
The completed resource predecessor was purged from live Slurm; preserve the
failed prelaunch lookup and correct only operational verification to sacct
COMPLETED0:0 plus registered60000 endpoint/manifest. No science source/gate
change or failed scientific run. Current first allocation is scheduler-priority
pending, with no unfulfilled scientific dependency. Pause only CPU observation
for locked ledger handoff; all remaining original windows resume. Bounded local
report-only mirror is active. Exact registrations, source/resource/graph/release
receipts: campaign-status/lexical_variety_20261104/; scientific contract:
experiment-manifests/lexical_variety_v1.contract.json. No new result or final-test
access is claimed.

2026-11-05 word-variety results:183/184/185 all complete original32 training-only
replay, full400/94/all conditions and final parent checks on first attempt;
infra retry correctly skips.186 completes25 fixed panels;187 completes coverage;
semantic summary publication reads back on all3 real entries. IDF12 (183) has
F1 .0213099,23 hits/27 words/13 types,27% adjacent-repeat rows,90 shared-mode
rows. Original175 reference remains .0232206,26/30/11,38.75%,90 shared-mode rows.
IDF12 adds room and sir without losing an old matched type. IDF20 (185) has
.0209696,23/27/13,26.5% repeats but97 shared-mode rows; its new types are room
and arthur. Ordinary20 (184) has .0211224,25/28/11,39% repeats,81 shared-mode
rows. These are Pareto tradeoffs, not a new primary or joint-direct winner:
direct44 retains16 matched types. Keep175 as strictF1 leader and183 as a useful
variety/repetition companion; no formal scientific promotion.

Availability rises42->49 hit rows and22->28 word types across12->20 proposals,
but these are diagnostic upper bounds, never oracle model performance. Among71,
available hits rise2->3; every selector still credits only one shared-mode row
and has zero clean hits. Results: artifacts/NCM-186/ and NCM-187/.

Masked lexical30k168 completes atF1 .0174457,19 rows/25 words/8 types and41.25%
repeats; code comparator167 .0137105/8 types/28.25%. Other training continues:
combined135 latest epoch31 .0100088; decoder145/149 latest epoch35 .00575/.00304383,
with earlier best points preserved. No new joint winner. Direct plan remains
unregistered/unlaunched behind existing127 exact-parent replay, still waiting
on standard-priority H100/94GB hardware; eligible hardware appears only in short,
so adding another partition does not resolve that wait. No gate waiver.

All previous observer windows completed normally. Renew eight serial bounded
CPU-only windows9264731--9264738 after verified completion of9259014, same original
worker/source/arguments/recovery policy and max4 GPUs. No science or optimizer
change. Registration and held-resource/release receipts:
campaign-status/monitor_continue_20261105/. Protected tests remain closed.

## Publication boundary

The repository tracks code, contracts, manifests, compact receipts, and summary
reports. It intentionally excludes checkpoints, raw MEG, cached predicted ADA,
temporal tensors, target panels, full generation tables, W&B directories, and
cluster logs. Their immutable hashes and registered paths remain in manifests.

## 2026-11-05 historical400 parent-leakage audit correction

Read-only comparison of registered NCM-020 inventory with the already-exposed
historical400 panel confirms306 exact normalized target-text overlaps with
NCM-034 training, all in recording0:6:Sherlock8:1. This affects all descendant
initializations used on that panel, including NCM-124 -> NCM-183/185. Their
training-only IDF computation is not an additional reference-fed generation
path, but cannot remove parent exposure. Report scores as inherited
training-contaminated development diagnostics. No unseen-sentence or clean
held-MEG claim; no new untouched94-row test or promotion from permutation uplift.
All existing artifacts/results preserved. Audit evidence and unchanged-score
summary: campaign-status/idf_leakage_audit_20261105/. No new scientific run,
generation, model update, W&B entry, or protected/final-test access.

2026-11-05 reporting instruction: inspect both pinned all-word row-macro F1 and
strict content-word row-macro F1 for every contender, with matched and each
available control plus paired differences. First full25-point view reuses
NCM-186 outputs/scores unchanged; see
campaign-status/paired_f1_comparison_20261105/. No new scientific run, scoring,
model evaluation, W&B history mutation, primary metric or gate change. Historical
snapshots retain inherited-training-contaminated development status.

## 2026-11-05 user-authorized joint all-word/content/collapse experiments

NCM-188: registered CPU-only purged-training/provenance audit, no generation.
NCM-189--192: fresh released-XSum content reference (smoke,4-row,32-row,full).
NCM-193--196: add all-word auxiliary supervision to that same fresh reference.
NCM-197--200: add existing MEG-versus-shifted-MEG margin to the dual-word arm.
Each gate restarts independently; full trajectories require both fitted passes.
No inherited local fitted initialization, no gate budget/threshold waiver,
no new test panel, no smoke/capacity W&B entry. One full entry per arm. Both F1
scores and every control/uplift, lexical counts and collapse are inspected at
the same epoch. A joint historical-frontier flag is descriptive only; formal
strict-content/strongest-control endpoint unchanged. Public pretraining exposure
unknown;400 remain development exposed. One serial new lane, global GPU graph
width<=4, exact-state infrastructure retries only, existing jobs untouched.
Contract: experiment-manifests/joint_lexical_v1.contract.json. Registration and
execution evidence: campaign-status/joint_lexical_20261105/.

2026-11-05 morning:189/193/197 technical smokes passed with exact generated
checkpoint replay.190 is running the5000-update four-row fitted gate; its500
update checkpoint has strict F1=1.00 and strongest-control margin+.75, fitted
training evidence only, not a completed gate or400-row performance result.
Legacy145/149 completed60000 normally. Reuse their now-free campaign lane to
separate reference from interleaved balanced/balanced+margin scheduling, with
all sources/optimizer budgets/gates unchanged and graphwidth<=4 checked before
release. See campaign-status/joint_lexical_20261105/parallel_lanes/.
Renew bounded original CPU observation/recovery and new-study read-only
observation after the previous windows completed; no new scientific runs or
test access. See campaign-status/report_20261105_morning/.

## 2026-11-05 clean direct restart

NCM-201--204 register the missing direct raw-MEG clean lineage: released XSum
NCM/VQ only, fresh seed82 conformer/bridge, no NCM-034 or other locally fitted
ancestor. They reuse the passed NCM-188 adaptation-disjoint11315/400 audit and
keep final tests closed. Stages are smoke2, capacity4/5000,
capacity32/10000 and an independently restarted fixed60000-update full run;
original fitted thresholds and all controls apply with no waiver. The objective
is direct code+semantic training only, without lexical or margin auxiliary loss.

The rejected prelaunch scheduler attempt allocated no job or model work; its
feature-syntax correction and old/new hashes are preserved. Released serial
jobs9269562--9269591 follow the existing NCM-192 lane tail9265421 and therefore
do not increase resource-graph width. Contract/manifests:
experiment-manifests/clean_direct_retrain_v1.contract.json and NCM-201--204.
Registration, correction and job receipts:
campaign-status/clean_direct_retrain_20261105/. Results are pending gates;
public-pretraining exposure is unknown and the400 remain development-exposed.

At the user's 2026-11-05 request to expedite, a registered scheduler-only
amendment moved the first NCM-201 smoke allocation off the distant NCM-192
full60k tail and onto the fourth available campaign GPU lane. All clean-direct
scientific gates and downstream serial dependencies remain unchanged. Job
9269562 became eligible at13:51:14 UTC and was pending scheduler priority at the
13:52:32 UTC verification. See expedite_registration.json and
expedite_execution.json in the campaign directory; no final test was opened.

2026-11-06 overnight amendment: add the complete-lineage policy and an independent
leakage validator to guarded execution of201--204. Migrate the existing202 full
state onto fast standard-QoS GPUs, suppress only proven redundant capacity
checkpoint I/O, and keep every original update budget/threshold and independent
stage initialization. Replacement serial allocations use12h wall limits;
scientific failure never triggers a retry. Global GPU graph width<=4 and ten
bounded CPU-only observation windows are required. Registration/execution and
saved observations: campaign-status/clean_direct_overnight_20261106/.

Overnight execution refinements preserve those same scientific contracts:
NCM-202 continuation9274874 is running on htc-g011 (Quadro RTX8000), restored
exactly at2311 and observed advancing to2725. The compatible GPU pool includes
the original supported40/48/80/94GB cards when newer cards cannot backfill.
Pending relay9275086/9275087 runs independently initialized203 then204 in one
allocation, requiring the original203 pass before204 can start. The203-only
existing-cache warmup retains four workers and proves unchanged values/RNG;
capacity_cache_registration.json pins it. All25 focused checks pass. Full204
first5000 updates cover three complete epochs plus a partial fourth; none are
claimed completed at this registration. Final test remains closed.

2026-11-06 explicit user amendment: start full NCM-204 immediately and preserve
NCM-203 as incomplete. The original capacity32 manifest/budget and saved results
remain intact; there is no completed capacity32 pass. NCM-204's archived-v1
manifest is superseded before its first update only for the prerequisite and
explicit protocol metadata. Immediate prerequisite: passed NCM-202 plus the
registered user amendment. All scientific training parameters, released-only
initialization, fresh conformer/bridge, split/leakage rules, controls, fixed60k
endpoint and W&B identity remain unchanged. Preserve the stopped capacity's
full checkpoint without promoting its weights. Registration and scheduler/
checkpoint/graph evidence: campaign-status/clean_direct_overnight_20261106/
early_transition_20261106/. Final/protected tests stay closed.

2026-11-06 NCM-205: user-requested exact NCM-204 duration continuation to60
completed epochs (84900 absolute updates,24900 extra), after preserving the
original60000 endpoint. This is the same arm/seed and W&B entry; it is not an
independent replication. Seal the known clean completed parent's complete state
before the first continuation update. Preserve its partially completed epoch,
original60000 cosine horizon and minimum LR floor, all data/control/model/loss
settings, every prior result, the capacity32-incomplete caveat and final seal.
Five serial GPU segments plus at most one infrastructure-only retry each follow
the existing204 tail; held resources and the complete four-GPU graph must pass
before release. CPU-only continuation tracking has a48h deadline. Sources,
registration, parent fingerprint policy, tests and execution receipts:
experiment-manifests/NCM-205.json and campaign-status/clean_direct_extension60_20261106/.

2026-11-07 user-requested clean repeats: recover original loss capacity arms191,
195 and199 with complete ancestry/recording/normalization exclusion checks.
One explicitly registered extra6h recovery for twice-TIMEOUT191;195 migrates
using only its current attempt's remaining wall time. All original optimizer
budgets, fitted thresholds, objective weights and independent full192/196/200
initializations remain unchanged. No capacity gate is waived. Suppress redundant
capacity I/O and warm only the exact32 training-row existing cache with bitwise
and RNG proofs. Preserve failed/zero-work scheduler history and interrupted
states. The unlaunched home-storage plan is archived after quota failure;
corrected execution uses original project paths after redundant clean gate
exports are removed under existing cleanup authority, retaining every complete
resume and result. Current direct204/205 jobs and science remain unchanged.

NCM-206: frozen12-candidate coarse-code code/repetition decoding of clean
NCM20460000. NCM-207/208: same-pool code/repetition versus trained strict-head
lexical ranking of clean NCM19260000. Zero optimization, mandatory clean parent
seal, full32-row training-only candidate reload replay, and exact native greedy
400/all-condition identity before coarse development generation. All new pools
are generated from clean MEG predictions; no historical fitted artifacts/pools,
exact ADA or target codes/text enter generation/ranking. Separate stable frozen
W&B entries use checkpoint_update60000 under the established decoding contract.
All400/94 remain development exposed; public text pretraining exposure UNKNOWN;
no final test opened. Fixed source/manifests and bounded four-GPU/CPU-observation
execution: campaign-status/clean_contenders_20261107/.

2026-11-07 execution: recovery jobs9291364/9291365 resume original clean capacity
states191/update8247 and195/update6425; initial status is queued for compatible
GPUs. All80 segmented/retry GPU jobs and48 CPU observer windows are released,
with full graph width4. Complete resumes/results are retained after removing
eight redundant gate exports (5.50784GiB). All27 focused checks are verified;
the separately archived AST-test portability amendment changes no runtime.
Pending-only resource priorities put clean capacity/206/200 ahead of remaining
unstarted legacy166/168 work while retaining all scientific prerequisites and
budgets; active writers and direct204/205 remain unchanged. See execution.json,
verification.json, bounded_storage_wait/, pending_legacy_pacing/ and
clean_first_resource_lane/ in the campaign. Automatic tracking is active;
no new full-loss or coarse-decoding result is claimed yet.

2026-11-07 priority clarification: deliver NCM-204 direct60000 first. It is
already full-training (saved52250 at00:31UTC); no row gate blocks the remaining
55000/60000 continuation. Pending auxiliary capacity jobs9291364/9291365 now
wait for direct tail9274900. All direct scientific parameters, full budget,
retry protection, stable W&B identity and original60000 preservation remain
unchanged. Capacity statuses are not rewritten. The resource graph again
passes width4. Receipts: campaign-status/ncm204_endpoint_priority_20261107/.



## 2026-11-07 clean coarse-loss collapse study

User authorizes today's collapse experiments while maintaining all/content-word
F1. NCM209--212: equal-per-level code CE on balanced-word196 recipe.213--216:
first-four-code correct-versus-shifted-MEG margin, weight.10/gap.20, on196.
217--220: equal-level CE added to216, completing2x2 with196/212/216. Every stage
fresh released-XSum/fresh conformer/bridge/heads; smoke2, fitted4/5000 and
fitted32/10000 at original gates, then independently restarted fixed60000.
No new gate waiver. Stable full runs ncm212-level-balanced-s82,
ncm216-coarse-margin-s82, ncm220-level-balanced-coarse-margin-s82.
221/222/223: identical206 frozen code/repetition decoder on respective clean
60000 parents, all-condition training-only replay/native400 anchors required.
Both F1s and all controls/collapse tracked jointly at equal updates; preserve
all failures and negatives. Development-exposed400, public pretraining UNKNOWN,
final test closed. Four-GPU resource cap, existing active writers preserved.
Prelaunch cleanup uses only standing-authorized obsolete completed capacity
weights, retaining all current clean resumes/baselines/results. Fixed sources,
manifest/ancestry audits, held/released jobs and observation receipts:
campaign-status/collapse_day_20261107/; contract collapse_day_v1.contract.json.


2026-11-07 prelaunch resource correction: an ARC SSH interruption outlasted
205's terminal9288737, now accountingCOMPLETED0:0 with completed84900/60-epoch
result. Preserve the stopped original zero-job preflight operator and its log.
Register submit_collapse_day_serial.py as an execution-only source-preserving
amendment: all new stages are serial on the freed205 lane, retaining every
scientific gate/budget/manifest/source and the verified four-GPU graph. A purged
completed resource wait is fulfilled through accounting; no old200 job is held,
rewired or released. No active model writer changes. See serial_resource_amendment
and prelaunch_resource_correction receipts in collapse_day_20261107.

Also preregister224/225 as identical206 frozen coarse decoders on completed
clean balanced-word196 and full-code-margin20060000 parents. This supplies
the same decoder for existing comparators and new212/216/220; zero optimizer
updates, all-condition training32 replay/native400 equality, complete ancestry
audit and parent byte seal remain mandatory. Parent full/gate prerequisites
remain binding, with all controls and pairedF1/collapse preserved. No lexical
ranking, contaminated pools or protected-test access. Separate source/manifest
registration: balanced_coarse_registration.json and balanced_loss_coarse.py.


## 2026-11-07 requested clean direct continuation to80 epochs

The user explicitly requests continuing beyond60 epochs, perhaps80 or more,
to inspect collapse. Register NCM226 as a fixed80-complete-epoch continuation:
NCM205 update84900/epoch60/cursor0 -> update113200/epoch80,28300 extra updates.
Preserve20460000 and20584900 endpoints and all optimizer/model/scheduler/RNG/
order/cursor state. Hard-link and seal exact parent bytes; atomic child writes
preserve parents. No restart, additional fitted initializer, data/normalization
change, loss change, dropout change, LR restart or stretching of original60000
cosine horizon. Retain original minimum ratio.1 beyond60000. All205 ->204 ->
released XSum ancestry, canonical recordings, normalization and source hashes
are revalidated before submission and on workers. Public pretraining text
exposure remains UNKNOWN; inherited203 capacity32-incomplete status remains
explicit. No protected or final test is opened.

One same actual W&B arm ncm204-clean-direct-s82 continues its full400 native
trajectory through epochs61--80, with both F1s, every control/uplift including
duration matching and all collapse operands. Report joint deltas from preserved
epoch60, including when greater diversity accompanies lower F1. Strict content
relative to strongest control remains primary. Fixed80 endpoint; beyond80
requires a later defined extension, not an unbounded automatic loop.

Use six6h one-GPU primary/infrastructure-retry pairs ending at90000/95000/
100000/105000/110000/113200, standard QoS and the unchanged compatible GPU pool.
Add their terminal as an afterany resource barrier on unstarted200 root9291418,
retaining its original prerequisites and own199 scientific pass. Preserve all
active writers and all new collapse-loss jobs; prove global GPU graph width<=4
while held before release.24 bounded serial CPU observation windows, six
600-second observations each,48h expiry, no scientific mutation. Source/gate/
optimizer-cursor/LR tests pass17 checks before launch. Registration and receipts:
experiment-manifests/NCM-226.json; campaign-status/clean_direct80_20261107/.

The19GiB observed shared headroom is tight for all queued state growth. Apply
the standing2026-10-30 user cleanup policy only to inventoried obsolete completed
nonbaseline116/120/145/149/154 model files. Exclude active/queued experiments,
every explicit immutable weight path and its inode, all multi-link files, all
current clean runs, every baseline, all datasets and all nonweight results.
Recheck file identities and retained baseline hashes and preserve tombstones.
Cleanup source and plan/receipt live in this continuation's storage_cleanup/.

### 2026-11-08 — ordered_prefix_v1 (NCM-230--241)

User-authorized overnight MEG-only hybrid prefix study: pooled768
(230--233), ordered temporal768 (234--237), ordered temporal3072 (238--241).
Each quartet is independent smoke/capacity4/capacity32/full; fresh released-XSum
lineage, clean192 strict-word objective, normal16 semantic plus8 side tokens.
The pooled/ordered comparison holds parameter shapes and24 tokens fixed; the
width comparison changes only the side bridge768→3072. Complete lineage,
normalization/raw-recording audits and unchanged fitted gates are mandatory.
See `experiment-manifests/ordered_prefix_v1.contract.json` and
`campaign-status/ordered_prefix_20261108/`. Tonight submits smoke/capacity4
only due checkpoint storage; larger gates are registered and not yet submitted.

Execution: CPU preflight9297532 completed successfully in1m28s; numerical
checks and complete raw/fitted-lineage audit passed. Automatic submitter9297534
released the bounded chain after proving maximum GPU antichain4. Smoke primary/
retry pairs:230=9297539/9297540,234=9297541/9297542,238=9297543/9297544.
Capacity4 pairs:231=9297545/9297546,235=9297547/9297548,239=9297549/9297550.
The original pending repair9297395 keeps its original resource prerequisite
and additionally follows9297544; new capacity4 follows repair retry9297396.
At release,9297539 was pending(Resources); no new scientific result is claimed.
All three32-row gates and full60k arms remain registered but unsubmitted.

### 2026-11-08 — user names varsity and prioritizes new representations

Varsity: NCM-206/u60000 (balanced), NCM-205/e43/u60845 (recovered vocabulary),
NCM-192/e23/u32545 (all-word F1/uplift). Fixed profiles in
`experiment-manifests/varsity_development_benchmarks_v1.json`; existing gates
remain binding. User-authorized pending-job resource amendment expedites
ordered768 and ordered3072 capacity4 on the196 and200 lanes respectively,
allowing independent progress alongside pooled768 after the decoder repair.
See `scripts/expedite_ordered_prefix.py` and
`campaign-status/ordered_prefix_20261108/expedite_20261108/` for registration,
proofs and execution. No running writer, scientific budget or lineage changes.

### NCM-242 — frozen NCM206 permutation diagnostic (2026-11-08)

User-requested WER/BERTScore/ROUGE1 significance on the fixed206/u60000 varsity
panel. Exact chronological within-recording circular randomization656370 cases;
100000 within-recording shuffles and100000 recording/duration-stratified shuffles
as sensitivity analyses. Holm9; inclusive one-sided tails; post-selection,
development-exposed inference only. No new generation, fitting, GPU or test
access. Inputs, lineage, sources and offline scorer pinned in NCM-242.json;
outputs under artifacts/NCM-242. Existing scientific endpoints remain unchanged.

Execution: CPU job9299538 on htc completed0:0 in4m13s. Complete-lineage worker
audit, synthetic numerical checks and archived-score replay passed. All656370
chronological circular transformations were enumerated, plus100000 draws for
each shuffle sensitivity. Across-all-nine Holm-adjusted circular p=0.0000137118
for each of WER/BERTScore/ROUGE1; duration-stratified p=0.00182998/0.0294397/
0.0294397 respectively. Circular-null beneficial effects=0.1140121/0.00271269/
0.0177202; duration-null effects=0.0131884/0.000701911/0.00777314. All three
recordings have beneficial circular-null effects for all three metrics.
Duration matching substantially attenuates effects. These conditional,
post-selection development p-values do not establish independent generalization
or fix sentence collapse. Mean-prediction control still exceeds matched raw
BERTScore and ROUGE1. No gate promotion. Full controls, nulls, scorer/replay
seals and result hashes: artifacts/NCM-242; execution/completion receipts:
campaign-status/ncm206_permutation_20261108/.

### NCM-243 — unrestricted all400 corpus permutation (2026-11-08)

User clarifies the target as corpus-level pairing uplift with unrestricted
permutation across all400 rows. Score the missing cross-recording pairs to form
complete400x400 WER/raw-BERTScoreF1/ROUGE1F1 matrices, then run100000 uniform
all400 permutations, seed84, plus-one one-sided p and Holm3. Verify MonteCarlo
null means against exact matrix expectations. Report alongsideNCM242 because
this null intentionally does not preserve recording/story, time or duration.
Frozen outputs/scorer, CPU-only, no generation/fitting/GPU/test access. Register
NCM243 before execution; artifacts under artifacts/NCM-243.

Execution: CPU job9299699 completed0:0 in4m59s. All160000 pair scores are
complete; observed-score replay againstNCM242 is exact and MonteCarlo null means
agree with exact uniform-permutation expectations. Across100000 unrestricted
all400 permutations, no draw was as beneficial as matched for any metric.
Observed/global-null means and beneficial effects: WER1.071031/1.190350/
0.119319 lower; raw-BERTScoreF1 .8283473/.8254771/+.0028701; ROUGE1F1
.0791495/.0604623/+.0186871. Each plus-one one-sided p=.0000099999 and
Holm3 p=.0000299997. The global null expects38.63625% cross-recording
assignments, so this is corpus-level pairing evidence and not a recording-
controlled result. Full matrix/null/replay/scorer seals: artifacts/NCM-243;
receipts: campaign-status/ncm206_global_permutation_20261108/. No promotion.

### NCM-244 — all-MiniLM sentence-cosine recreation (2026-11-08)

User requests the prior Sentence-BERT table recipe: all-MiniLM-L6-v2,10000
permutations, observed cosine, null mean/SD/95%range and absolute/relative
uplift. Apply to frozen206/u60000, all400 unrestricted pairings, seed82,
plus-one p. Pin current cached revision1110a243 and every asset; normalized
float32 embeddings/float64 cosine, no truncation. Preserve seven controls,
per-recording/row scores and full pair matrix/null. Scorer-only local CPU,
strict content unchanged, no generation/fitting/test access or promotion.

Execution completed locally with the fully pinned offline scorer. Complete
lineage audit, all asset/input/source hashes, eval/frozen state, normalization,
no-truncation and exact-null-mean checks passed. On400 rows and10000 seed82
unrestricted permutations: observed cosine .1441956644; null mean .1279629927;
null populationSD .0043075957; null95%range[.1197376514,.1364620933]; absolute
uplift+.0162326717; relative uplift+12.68544%. One draw was at least observed;
plus-one p=.00019998. Archived shuffled cosine=.1258647054 and duration-matched
cosine=.1419721199; all seven controls and three recording operands retained.
Full result/row scores/pair matrix/null under artifacts/NCM-244; audit and
completion receipts under campaign-status/ncm206_minilm_20261108/. No promotion.
### NCM-259 — ordered768 all400 semantic uplift (2026-11-09)

Registered before scoring. Frozen NCM-237 epochs16/update22640,
32/update45280 and37/update52355 are scored on all400 rows/all six controls with
the unchanged raw BERTScore and all-MiniLM normalized-cosine recipes. Report
matched, shuffled and matched-minus-shuffled with paired-row95 intervals.
Scorer-only, development-exposed, secondary analysis; no new generations or
final-test access. Manifest: `experiment-manifests/NCM-259.json`.

Completed all400/all six controls. Epoch16 BERTScore/SBERT uplift versus shuffle
is +.00391594/+.02786702; epoch32 +.00364162/+.00586664; epoch37
+.00388395/+.00811053. BERTScore paired95 intervals are positive at every point;
SBERT is clearly positive only at epoch16. Results and complete row scores are
in `artifacts/NCM-259/` (result SHA256
`19d67254661a550a6cd182afda4c8e368daecd043c7c6f99ba90e57f375ec99c`).

The user adds NCM-237 epoch16/update22640 to the varsity comparison set. The
immutable v2 manifest records it as the lexical-uplift specialist while retaining
NCM-206 as balanced reference and preserving the original v1 manifest. Its
lexical wins and severe whole-sentence collapse are both mandatory in future
comparisons: `experiment-manifests/varsity_development_benchmarks_v2.json`.

### Varsity-holdout and proposed next-day clean retraining (2026-11-09)

The user's current name is varsity-holdout. Alias and unchanged fixed points:
`experiment-manifests/varsity_holdout_v1.json`. Historical400 remain exposed
development with clean adaptation lineage. New split proposal:278 validation,
345 locked retrospective confirmation,11092 expected training before new purge.
Both ordered widths remain candidates:3072 has the stronger recent collapse
profile,768 the stronger historical lexical peak. Proposed60-epoch independent
restarts, native/coarse decoder comparisons, fresh direct reference, matched-
feature T5 control and validation-only checkpoint selection are documented in
`experiment-plans/session_validation_retrain_recipe_v1.json`. This is a concrete
planning artifact, not an experiment registration, new gate or launch; no jobs,
new generations, protected test access or active-run changes occurred.

### NCM-260 — frozen per-level MEG loss alignment (2026-11-10)

User requests the actual matched/shuffled MEG effect at each refinement level.
Registered before inference: exact NCM206 parent204/u60000, retained192/u60000,
205/e60/u84900 and prospectively frozen ordered768/u60000. The last3 are later
lineage diagnostics; original192/e23,205/e43 and237/e16 weights are unavailable.
Frozen CPU-only teacher-forced code scoring on400 development rows/all9 levels,
matched/shuffled/circular/duration/absent prefixes, fixed teacher codes. No new
generation/fitting or final test. All original generation controls preserved.
Full lineage/worker audits, training32 reload and archived total-loss replay
required. Manifest `experiment-manifests/NCM-260.json`, output `artifacts/NCM-260`.
Next-run validation epoch rule is separately specified in
`experiment-plans/epoch_selection_validation278_v1.json`; no existing training
recipe, scientific gate or endpoint changes.

### PrincipledNCM Trials plan prepared (2026-11-10)

Campaign name `principledNCMtests_v1`; readable plan and machine specification
under `experiment-plans/principledNCMtests_v1.md` and `.json`. Intended start
11November2026 Europe/London. Planning only, with no scientific IDs allocated
and no training launch. Four independent families times seeds82/83;278 validation
rows,345 project-exposed retrospective confirmation rows,11092 expected training
rows before new purge. Release requires fresh split/ancestor/cache/normalization
audits and fingerprints, interface/logging checks, independent fitted gates,
storage and the global four-GPU proof. Existing jobs and NCM260 remain unchanged.

### Mandatory loss monitoring and recent-run review (2026-11-10)

User requests loss monitoring from now on and retrospective recent-run curves.
Add the requirement to AGENTS, the harness and the prepared PrincipledNCM plan:
sampled total/components every50 updates, complete-epoch component/level means,
all-development matched/control CE, recording slices and a comparable training-
only eval probe. Bind new telemetry before new launches; preserve live sources.

Read-only collection under `campaign-status/recent_losses_20261110/` retains
saved historical400 epoch/row identities, hashes, original generation controls,
sampled W&B training components, raw/normalized sentence concentration and
correctly recovered vocabulary. Rendered report and PNG/SVG loss curves compare
ordered768 through41/u58015, ordered3072 through38/u53770, pooled768 through31/
u43865, direct through80/u113200 and strict-word192 through42/u59430. The total
matched validation code losses flatten near1.33 after roughly25--30 epochs;
falling sampled training CE is not evidence of continued generated lexical gain.
Per-level historical trajectories were not logged. NCM260 remains separate:
CPU preflight9320963 passed3 tests; four registered diagnostics are still pending
in the observed scheduler state. No new job, fitting, generation, live-source
change, confirmation or final-test access occurred in this review.

### PrincipledNCM Trials activated / NCM-261 (2026-11-10 morning)

User says stop current work and start PrincipledNCM Trials now. Preserve the
prepared plan and record the explicit execution authorization in
`experiment-manifests/principled_execution_v1.json`. Shutdown receipt records
147 pending cancellations, one still-active cancellation, zero remaining
BrainNCM jobs and preserved checkpoints/results. Another old running job
completed before cancellation; these stops are user-superseded work, not failed
scientific gates.

NCM261 registers rebuilt eligibility from unfiltered inventory, complete held-
recording exclusion, streamed training-only normalization and isolated new
assets. CPU audit9328741 started09:05:54 London after a recorded pending-only
partition-placement adjustment; scientific inputs/budget and4CPU/16GiB/4h/0GPU
remain unchanged. Bootstrap9329069 depends afterok on this audit, checks the new
runtime and registers exact-data model manifests before fitting. Reserve
NCM262--293 for eight independently restarted four-stage arm/seed chains, not
already-running model updates. Four bounded GPU lanes, exact-state resumes,
native/coarse fitted gates, full60 epochs, mandatory loss telemetry and frozen
validation278 selection are bound in the execution protocol. Confirmation stays
locked; there is no automatic confirmation evaluator. See
`campaign-status/principled_start_20261110/` for stop/submission/placement receipts.

Before model registration/fitting, archive implementation revisions1/2 and seal
revision3. Fix confirmed host-local NFS device-number comparisons while keeping
canonical path/inode/size/mtime and fresh worker-local alias checks. Derive
validation controls in actual group/start/end acquisition order, preserving the
provisional corpus-tier-order map in the original asset audit. Bind the new map
and audit into model manifests before any generation. Bootstrap9329288 replaces
zero-runtime9329069/9329208 so Slurm's spooled script matches revision3 and its
identity/control regression tests. No population, fitted normalization,
optimization budget, fitted model state or scientific gate changed. Preserve
both prelaunch correction receipts and all original source/protocol hashes.

The final bootstrap completed runtime/selection/identity/control checks and
registered all32 model stages against actual NCM261 data fingerprints before
first fitting. First-wave four smokes completed; the CPU routers began releasing
the independent5000-update capacity4 gates (including9329490/DIRECT and
9329491/O768). These technical completions do not satisfy fitted capacity or
held-validation evidence. Local `latest_status.json` retains all four smoke
statuses/reload/gradient proofs and the common fresh seed82 encoder fingerprint.

### NCM-294 — MEG properties → refinement levels (2026-11-10)

User authorizes carrying out the refinement-property analysis using the earlier
MEG2SEM work and supplies its Figure7. Protocol is
`experiment-plans/meg_properties_to_refinement_v1.md`; monitoring is
`MEG_PROPERTIES_REFINEMENT_MONITOR.md`. Register and recheck exact frozen
NCM206/update60000 parent and ordered768/update60000 endpoint lineages before
inference. The latter is not the epoch16 peak. Trainable groups are empty.

Use only55 Sherlock1/session11/run2 development rows and32 training-only replay
probes in an isolated signal manifest. The345 historical rows now assigned to
trials confirmation stay closed, as does the old188 panel. Keep the frozen
models' original audited training-only normalization. All9 levels/all5 MEG
routes/all25 condition/seed settings are required; generated strict-content F1
remains the scientific primary endpoint and this loss diagnostic cannot promote
a model. Two CPU-only workers and a dependent report job leave the trials'
scientific sources, weights, GPU jobs and budgets unchanged.

Before any submission or model inference, preserve initial metadata-only
registration/source revision1 under
`campaign-status/meg_properties_20261110/prelaunch_revision1` and correct it to
the exact original MEG2SEM Figure7 operator definitions (per-row sensor shuffle,
extreme circular time shift, inclusive FFT-bin removal) rather than the later
ELF global-shuffle/SOS version. Revision2 adds common-phase, energy-matched and
window controls. Retain every negative/null effect, absolute losses, paired
row intervals and seed-specific scores; one recording supplies no across-session
claim. No new free generation, optimization or confirmation evaluation occurs.


NCM294 completion verified20:20 UTC: all25 condition/seed settings on each
frozen model, all55 rows/all9 levels/all5 routes; preflight and both workers
and report COMPLETED0:0. Training32 and intact55 replay passed. Full verified
results at artifacts/NCM-294/report.md and summary.json. The middle-window
contrast is strongest for ordered768 against shuffle and survives its energy
control, but weakens against duration matching. Aggregate frequency-band
intervals include zero; no clean spectral-to-level assignment is established.
No optimization, free generation or confirmation access occurred.

### NCM-327–334 — noADA COMBINED + conditioning-code corruption p10 (2026-11-13)

User-authorized separate experiment, registered before fitting. The sole model
training change relative to NCM-298 is **conditioning-code corruption**: replace
each level0–7 conditioning ID independently with probability .10 by a uniformly
chosen different ID from that level's frozen codebook. Code targets remain clean;
level8 is unmodified. This is not ADA contrastive learning, an additional loss,
residual re-quantization, or a generation-time perturbation.

Seed82 stages327/328/329/330 are independently initialized smoke2,
capacity4/5000, capacity32/10000 and full60epochs/83220updates. Registered seed83
stages331–334 remain deferred under the user's seed82 focus. Each stage uses
fresh conformer/bridges/head and the released XSum NCM/VQ, never NCM298 weights
or a fitted capacity state. ADA arrays and both ADA losses remain absent.

The stable full-run display name is
`PrincipledNCM | noADA COMBINED + conditioning-code corruption p10 | native | seed82`;
run ID `pnt-noada-cc10-v1-native-s82`. Coarse12 is a separate additional-compute
profile of the same trained model. Preserve all validation278 lexical, vocabulary,
raw/normalized sentence-collapse and nine-level loss/control trajectories, plus
realized corruption rates. Full-development interpretation uses the existing
capability-matched v2 policy and frozen T5 epoch34 comparator. Original fitted
thresholds and both profile gates remain binding.

CPU-only monitor9358864 tracks O768/NCM265, noADA COMBINED/NCM298 and
contrastive-only/NCM322 toward epoch30. CC10's first GPU stage waits for complete
NCM298 epoch30/update41610 native/coarse12/loss artifacts and the matching retained
checkpoint. Existing full60 lineages keep running. Shared-lock admission enforces
four total project GPU jobs and three NAD jobs, one CC10 writer, standard QoS,
own-arm gates, and one exact infrastructure retry. Confirmation/final panels stay
closed. Registration, execution and observations:
`campaign-status/epoch30_code_corruption_20261113/`;
scientific plan: `experiment-plans/noada_conditioning_code_corruption_v1.json`.
Initial CPU monitor9358738 was relocated after its test child entered
uninterruptible I/O sleep on htc-g010. Replacement9358788 passed all21 runtime/
protocol tests and the complete provenance audit. Scheduler read-back found
its successor9358790 did not inherit SBATCH_EXCLUDE. An isolated, hash-bound
execution wrapper now explicitly excludes htc-g010 in both sbatch source and
every CPU successor command; its two routing tests passed. Preserve all earlier
CPU logs/receipts. Scientific sources, model jobs and budgets remain unchanged.
