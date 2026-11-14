# PrincipledNCM Trials — tests and monitoring register

## 14 November — contrastive-only gets at least30 epochs before duration review

User-directed minimum30 review is recorded in
[the operational note](experiment-plans/contrastive_minimum30_review_v1.json).
Preserve the existing fixed60-epoch budget and exact continuation, including the
parallel dual arm once its fitted gates pass. No loss-only early stop or new
scientific registration is needed. At10:14GMT NCM322 job9361765 is RUNNING with
controller9361766 pending afterany; manifest/all110 scientific sources match.
Training epoch10/update13870 is complete with finite components; generated
validation/loss epochs are complete through9 and epoch10 evaluation is underway.
The dual arm has passed smoke and is running capacity4 job9364093. See
[verification](campaign-status/contrastive_minimum30_20261114/verification.json).
At/after30 inspect loss components and all9 levels beside both lexical uplifts,
whole-sentence collapse and recovered vocabulary; keep every control and the
existing selection policy. Epoch30 is a review point, not an automatic stop.

## 14 November — dual encoders added in parallel; raw F1 tradeoff checked

The live queue contains guided O7689360955 and contrastive-only9361765. The
user selects the planned dual-encoder experiment for a third lane now,
superseding its earlier sequential placement. New stages are NCM335 smoke,
336 capacity4,337 capacity32 and338 full60, seed82. Same contrastive2/cosine0,
strict.2,16+8 tokens and NCM261 split; two independent encoders and normalization
states are the only architecture intervention. Native CFG0 remains primary.

CPU preflight/bootstrap9363926 completed0:0:13 tests and full provenance audit
passed. Smoke9363973/controller9363974 are submitted, initially pending
priority. Independent fitted gates, worker gradient isolation, exact replay,
loss_dynamics_v2 and the four-GPU global cap are enforced before progression.
No prior paused/stopped arm is resumed and CC10 stays deferred. See
[parallel plan](experiment-plans/dual_encoder_parallel_v1.json) and
[registration](campaign-status/dual_encoder_parallel_20261114/registration.json).

09:48GMT update: the third GPU job, dual smoke9363973, is RUNNING on
htc-g076/L40S. Both optimizer updates have finite components and positive
semantic/temporal/bridge/decoder/head gradients. Worker route audit PASSED:
ADA reaches semantic but has exactly zero temporal gradient; codeCE reaches
both encoders, and parameters/normalization buffers are independent. Final
smoke generation/reload replay is in progress before capacity4 can start.
[Execution receipt](campaign-status/dual_encoder_parallel_20261114/execution.json).

Raw-score review of181 native checkpoints on the same278 rows finds no fixed
sum or ratio. Content/all-word correlation is+.2366;59 consecutive transitions
increase both. From epoch10 onward their sum ranges.07462--.10731. The observed
frontier remains weak, with maximum content.02041 and all-word.09966 at different
points; a hard ceiling is unproven. [Scatter](campaign-status/lexical_tradeoff_20261114/content_vs_allword.svg)
and [complete analysis](campaign-status/lexical_tradeoff_20261114/analysis.json)
are descriptive only; collapse/uplift were omitted from the scatter at user
request and remain mandatory for actual model selection. Confirmation stays closed.

## 13 November22:04GMT — collapsed no-ADA COMBINED stopped

User stop supersedes NCM-298's prior epoch30 minimum. Model9357994 and
controller9357995 are confirmed CANCELLED, all checkpoints/results preserved,
with17 complete validation epochs through update23579. Its lane has the latest
job marked processed and no next request. Scientific status is
USER_STOPPED_COLLAPSED_DEVELOPMENT_INCOMPLETE, not completed fixed60 evidence.

ADA contrastive-only NCM-322/model9359258 remains RUNNING; controller9359259
is queued for exact continuation. It has two complete training epochs and one
complete validation epoch at this review, contrastive2/cosine0, with finite
sampled components and positive gradients in every intended parameter group.
The obsolete epoch30 CC10 monitors9359525/9359794 are cancelled; CC10 is deferred
with its baseline prerequisite unmet. The dual-encoder experiment remains the
planned later architecture follow-up. [Verified stop receipt](campaign-status/noada_combined_stop_20261113/receipt.json).
No new model, source/budget change or confirmation/final access occurred.

## 13 November — next architecture follow-up after ADA contrastive-only

After the current shared-encoder ADA contrastive-only comparison (NCM-322,
seed82), pursue the planned two-encoder architecture: a semantic encoder with
ADA contrastive supervision and a separate temporal encoder receiving only
generation/strict-word auxiliary gradients. Keep cosine off, contrastive2,
codeCE1, strict.2, the16+8 prefix layout and native CFG0 comparison fixed.
The encoders must have independent parameters and normalization buffers.

The [dual-encoder plan](experiment-plans/dual_encoder_after_contrastive_v1.json)
records the comparison, gradient checks, complete loss telemetry, collapse and
vocabulary endpoints, and the extra-capacity caveat. Status:
PLANNED_NOT_REGISTERED_NOT_LAUNCHED. This is planning order, not an automatic
launch or a change to current jobs/budgets. Existing code-corruption scheduling
and seed83 deferral are preserved; confirmation/final panels stay closed.

## 12 November — T5 comparator frozen before no-ADA validation

T5 native seed82 epoch34/update47158 is the provisional development comparator.
For NCM native to win it must exceed T5 in absolute matched content and all-word
F1 and in matched-minus-shuffled/circular/duration-matched/absent uplift for both
metrics, using all278 identical rows. Preserve per-recording operands and the
existing collapse screen. Coarse12 is additional-compute secondary evidence;
frequency prior is a separate privileged reference. Exact thresholds and hashes
are in `experiment-plans/ncm_vs_t5_capability_matched_v1.json`.

## 12 November — frequency prior is not a decoder-success baseline

The user correctly notes that the fixed frequency output has explicit access to
training-corpus word-frequency/vocabulary statistics and a median content-length
budget that are not provided as inference inputs to the MEG decoder. It remains
in complete reports as a privileged lexical reference, but is excluded from
epoch selection, success claims and the primary conditioning margin. Going
forward the decision comparison is matched versus shuffled and the strongest
capability-matched assignment/null control: circular, duration-matched, absent
or mean prediction. Preserve the original frequency-inclusive calculation as a
non-decisional legacy audit only. See
`experiment-plans/capability_matched_epoch_selection_v2.json`.

## 12 November14:33GMT — only no-ADA jobs remain in model queue

The user requires a no-ADA signal by13 November. Capacity stages intentionally
have no W&B entries. POOLED capacity32 NCM305/9345580 is running at
update8671/10000. COMBINED full NCM298/9346493 is the highest-priority pending
GPU job; its stable W&B entry will appear only when the worker starts. TEMPORAL
capacity32 NCM313/9346863 is the next pending no-ADA job.

The automatically queued guided DIRECT continuation9347320 and unused
controller9347321 were deferred at zero runtime, preserving exact
NCM281/end45000/attempt1 from committed update40000. No running job was stopped
and no retry was consumed. The first real held-validation signal will be
COMBINED epoch1; based on observed throughput, it is expected later12 November,
subject to cluster scheduling. Scientific gates/data remain unchanged and
confirmation/final stay closed.

## 12 November13:06GMT — all three fully no-ADA seed82 arms submitted

The user gives immediate priority to fully no-ADA training. Pending zero-runtime
O3072 job9345844 is administratively deferred; exact NCM273/end45000/attempt1
is preserved without a retry or failure. T5 remains paused and seed83 disabled.

Current no-ADA graph: POOLED capacity32 NCM305/9345580 is RUNNING; COMBINED
full60 NCM298/9346493 is pending resources; TEMPORAL capacity32
NCM313/9346863 is submitted. O768/9345534 remains running. Contrastive-only
NCM321 is ready but does not take a fully no-ADA slot. The global width remains4
and at most3 are fully no-ADA. Nine routing tests passed; no scientific source,
gate, budget, control, initialization or data boundary changed. Confirmation
and final remain closed. Receipts:
`campaign-status/noada_priority_20261112/`.

DIRECT/coarse12 is a target-free twelve-candidate inference profile on the same
DIRECT weights, not a separate training architecture. Its best observed point
is epoch26/update36062: content matched/shuffled/uplift
.02006351/.01014046/+.00992305 and all-word
.08335391/.06678062/+.01657329. Collapse remains severe: top sentence72/278,
top5/top10 shares43.88/52.88percent, shared-output rows66.19percent,119 unique
outputs and43.81 effective modes. It is promising relative decoding behavior,
not a passed Stage3 result; frequency-prior content F1 remains.04328148.

## 12 November12:07GMT — T5 paused; no-ADA combined full submitted

The user pauses T5 to prioritize reduced-ADA evidence. T5 seed82 job9345531 is
cancelled by user after3:19:34; the last committed NCM289 point is update45000.
Its exact update50000/attempt1 request is preserved for an explicit future
resume. Partial epoch35/update48545 telemetry remains diagnostic only. This is
not an infrastructure/scientific failure and consumes no retry. T5 seed83 and
all other seed83 arms remain deferred.

No-ADA COMBINED NCM298 seed82 full60 was freshly submitted as job9346493,
starting with the registered update5000 segment after passed capacity32. Pooled
no-ADA NCM305/9345580 continues capacity32. O768/9345534 is running and
O3072/9345844 remains submitted; DIRECT waits. Total submitted GPU width is4,
with2 reduced-ADA slots. Temporal no-ADA NCM313 and contrastive-only NCM321
capacity32 remain ready.

The initial routing wrapper paused T5 and safely adopted callbacks but stopped
before new model submission with a namespace error. The v1 policy/failure is
preserved. Corrected v2 was registered before NCM298 submission, all7 tests
passed, and correction/adoption receipts are `APPLIED_VERIFIED` under
`campaign-status/ada_priority_20261112/`. Scientific sources, gates,60-epoch
budgets, controls and data boundaries are unchanged; confirmation/final remain
closed.

## 12 November11:32GMT — seed83 deferred; seed82 development only

The user directs that replication wait until the NCM recipe is stronger
against T5. Seed83 is only the planned independent random initialization.
No seed83 training has started or been queued; all registered seed83 stages
have no fitted artifacts. Automatic seed83 progression is now disabled by the
[seed82 focus policy](experiment-manifests/seed82_focus_execution_v1.json), with
a second guard rejecting non82 model submissions. Five routing regression
tests passed. All current seed82 jobs/budgets/gates remain intact; only4 unused
CPU callbacks were replaced (new9345937–9345940). Original scientific sources
and manifests remain unchanged. Replicas require later explicit user direction.

We are evaluating architecture/loss improvements using seed82 development
results; missing seed83 is not a completed negative and does not waive the
registered replication/selection/test prerequisites. Confirmation and final
panels remain closed. Original earlier two-seed dates below are historical
targets, not current scheduling commitments.

## 12 November10:52GMT morning review

[Read-only snapshot](campaign-status/decoder_comparison_20261112/snapshot.json)
and [complete metrics/controls/collapse report](campaign-status/decoder_comparison_20261112/report.md).
Original seed82 latest native evaluations: O768 epoch30/update41610 (its
coarse/loss30 evaluation still finishing; last saved loss29), O3072/DIRECT
epoch28/update38836, T5 epoch34/update47158. Model workers are RUNNING for
O768/9345534 toward45000, DIRECT/9345410 toward40000, T5/9345531 toward50000.
O3072 completed40000 and its exact45000 request is ready for a global slot.
No overnight trial/ablation jobs failed or retried; completed allocation
accounting is0:0. Pending CPU callbacks are attached to all4 current model jobs.

All new seed82 smokes and capacity4 gates passed. Fully no-ADA COMBINED/O768
NCM297 capacity32 passed at10000 updates for both native/coarse12; full60
NCM298 is ready but not started. Pooled noADA NCM305/9345580 is RUNNING in
capacity32 (approximately1h42m at the check). Temporal noADA NCM313 and ADA
contrastive-only/cosine0 NCM321 capacity32 remain ready. The single shared
ablation slot currently prioritizes unfinished capacity stages before full
stages. Thus no new ablation held-validation result exists yet. All fitted
gates remain training-only; no model is promoted on capacity evidence alone.

Latest common native comparison is epoch28/update38836, all278 validation rows.
O768 content matched/shuffled/uplift.01443856/.00599235/+.00844621 and all-word
.08701286/.06002389/+.02698897. T5 content.01148847/.00638061/+.00510786,
all-word.08711100/.06584237/+.02126863. O3072 content uplift+.00471535 and
DIRECT+.00385271; all absolute operands/controls are retained in the report.
None beats the frequency-prior content baseline.04328148.

At common28, normalized/raw top1 sentence counts are O76869/278,
O307262/278,DIRECT73/278 (“It is very clear”), T516/278 (“I have no doubt
to be a good man”). Top10 shares51.08/52.16/51.08/22.66percent; shared-output
rows61.15/67.63/70.86/59.71percent; unique132/119/114/164; effective modes
48.81/45.85/43.26/126.68. Complete top1/5/10, raw and normalized counts,
adjacent repetition/empties, generated vocabulary and correct-recovery counts
remain in the report. Latest unequal-budget O76830 has content uplift+.00473318
and top sentence59/278; T534 has+.00590748 and top sentence16/278. This still
does not establish an overall NCM advantage over T5.

All families remain under their full60 budgets; seed83 full fits have not
started. Complete two-seed60-epoch results byFriday are not supported by the
remaining workload/current allocation pace. Existing budgets, source hashes,
controls and closed confirmation/final panels remain unchanged. This status
review launches no scientific work and changes no scheduling policy.

## 11 November23:56GMT NCM versus T5 review

[Complete comparison](campaign-status/decoder_comparison_20261111/report.md)
and [read-only snapshot](campaign-status/decoder_comparison_20261111/snapshot.json).
Latest common native checkpoint: epoch22/update30514, all278 validation rows,
seed82. Ordered768 content matched/shuffled/uplift.01357467/.00467937/+.00889530;
all-word.09211890/.06045814/+.03166076. T5 content.01343699/.00875014/+.00468685;
all-word.08125061/.06783370/+.01341691. O3072 content uplift+.00227273;
DIRECT−.00189277; their complete absolute operands and every control are in
the linked report. No model beats frequency-prior contentF1.04328148.

At common epoch22 the top raw/normalized sentence is “It is very clear” for
O76863/278, O307255/278 and DIRECT93/278; T5's leading “I have a very good
savage and a very good savage savage” occurs12/278. Top10 shares are respectively
44.24/55.76/60.07/25.90percent. Full top1/5/10, shared-output rows, raw/normalized
uniques/effective modes, adjacent repetition/empties and generated/recovered
vocabulary are preserved. T5 has17 correctly overlapping content tokens/8types/
17hitrows versus O76813/6/11. O768 has better macro-F1 shuffle uplift but not
better breadth of correct recovery or concentration at this checkpoint.

Latest native O768 epoch23/update31901 regresses: content matched/shuffled
.00236694/.00319744 (−.00083050), all-word.07706051/.06034738 (+.01671313),
and “It is very clear”104/278. Its epoch24 training pass is complete and
evaluation is still in progress. Other latest native evaluations: O3072/DIRECT22,
T528/update38836. The unequal latest epochs must not replace the equal22 table.

Three guided NCM35000 workers are RUNNING (O7689343631, DIRECT9344426,
O30729344500). T5 resumed and completed40000 cleanly as9343360; exact45000
request is ready for the next global slot, not crashed. All4 new ablation smokes
passed; noADA combined capacity4 passed, pooled capacity4/9344552 is pending
priority, and remaining capacity stages precede all new full fits. No new
ablation validation result exists. Seed83/full60 selection remains incomplete;
no budget, scientific source or confirmation/test state was changed.

## 11 November17:09GMT verified activation

User-confirmed priorities are fully no-ADA and **ADA contrastive-only with
cosine0**, with cosine-only deferred. No-ADA ordered768 smoke9343069/NCM295
completedPASSED/0:0: nonzero gradients in encoder/bridge/NCM/head and identical
native/coarse12 reload generations. This is a technical smoke, not a fitted
capacity or validation pass. Next shared ablation GPU job9343120 is the pooled
noADA smoke/NCM303, currently pending priority; combined capacity4/NCM296 and
temporal smoke/NCM311 remain ready in the bounded dispatcher.

The separate contrastive-only arm/NCM319–326 passed16 CPU tests and full
fresh-smoke lineage checks before routing adoption. Its first smoke/NCM319
is READY_FOR_GLOBAL_SLOT, with no optimizer update yet. Full runs322/326 retain
60epochs83220updates after independent gates, seeds82/83. Updated CPU
callbacks9343125–9343128 execute the registered version2 dispatcher. The old
unused CPU callbacks were cancelled with preserved receipts; no running model
was interrupted and no scientific source/budget changed. Existing O768/Direct
workers are running, O3072 queued, and T5's exact40000 request remains ready
from committed35000. Global GPU width4, shared ablation width1, confirmation
closed. [Contrastive-only activation receipt](campaign-status/contrastive_only_20261111/routing_adoption.json).

## 11 November17:06GMT priority update

Fully no-ADA ordered768 combined smoke9343069/NCM295 is RUNNING. To give it
an actual queue slot, only unused pending T5 GPU9342930 and CPU callback9342947
were cancelled. The exact NCM289 end40000/attempt1 request and committed35000
parent remain ready in the global ledger. This is an administrative zero-runtime
deferral, not a scientific failure or consumed infrastructure retry. Running
workers were not stopped and all original budgets remain.

The user clarified the additional requested objective: **ADA contrastive only,
cosine off**. NCM319–326 are registered before fitting; full runs322/326,
seeds82/83, exact O768 architecture, NCMCE1 + ADAcontrastive2 + strict.2.
Both remain fresh, independently gated, full60-epoch83220-update runs on the
same audited11092/278 split. This arm is distinct from fully no-ADA combined
298/302. Cosine-only work is deferred. CPU/source/lineage preflight is in
progress before integrating its separate registration into priority dispatch.
See [plan](experiment-plans/contrastive_only_v1.json).

## 11 November addition: no-ADA training

The user authorizes three additional NCM arms with all ADA supervision removed,
under [no-ADA protocol](experiment-plans/no_ada_v1.json). The earlier/current
guided trial histories and budgets remain intact. NoADA is registered before
fitting as NCM295–318. Full60 runs, seed82/83: combined298/302,
pooled306/310, temporal314/318. Each repeats independent2/5000/10000-update
smoke/capacity gates before83220-update full training on the same11092/278 split.

Combined is the exact current O768 input architecture with cosine/contrastive
ADA losses removed; pooled is current DIRECT with those losses removed.
Temporal keeps only the eight ordered Conformer bins from the O768 side route;
it is a new ablation, not the old32-token cross-attention/resampling model.
Every operative encoder is fresh and trained through generation; ADA arrays
are absent from the loader. Strict auxiliary remains.2 only for combined,
matching its guided recipe; pooled/temporal have none. Frozen released VQ and
codebooks remain unchanged. No fitted ADA-trained model initializes a new arm.

CPU preflight passed14 tests and complete provenance checks at16:33:11GMT
on allocation9341594 step2, before any noADA optimizer update. Dedicated CPU
preflight9342915 subsequently started; activation9342917 waits for its success.
New GPU fitting is not yet observed in this entry. The registered dispatcher
will reserve at most1 of4 total BrainNCM GPU jobs for noADA and rotate the
existing trials through the other slots at exact segment boundaries. Timing
estimates need to reflect this added work. Confirmation stays closed.

Receipts: [registration](campaign-status/no_ada_20261111/model_registration.json)
and [preflight](campaign-status/no_ada_20261111/preflight.json).

At16:37GMT the dedicated CPU preflight also completed0:0 (14 tests), and
the scheduling adoption was applied and verified. CPU-only replacement
controllers9342944/45/46/47 now track O768/O3072/DIRECT/T5's exact current
model jobs. Their original unused CPU callbacks were cancelled, with all old
details preserved. The unused duplicate activation job9342917 was also
cancelled at zero runtime after direct scheduler-only activation succeeded.
No model job was cancelled or interrupted and no checkpoint was modified.
The [dispatch snapshot](campaign-status/no_ada_20261111/dispatcher_latest.json)
shows4 existing model jobs (2 running/2 queued), so new noADA fitting has not
started. The waiting priority order begins NAD_COMBINED, with NAD_POOLED and
NAD_TEMPORAL registered behind it; automatic callbacks give the next boundary
slot to this study. [Routing receipt](campaign-status/no_ada_20261111/routing_adoption.json).

Campaign: `principledNCMtests_v1`, execution revision 3. Started Tuesday, **10 November 2026**. Target comparison review: **Friday, 13 November 2026**, Europe/London. Friday is a target; gate failures, incomplete optimization and queue delays must be reported explicitly.

Use this file as the shared checklist and dated monitoring log. Update it when a gate completes, a run resumes or fails, the first full epoch completes, and during each subsequent progress review. Reading this file does not authorize new experiments, budget changes or confirmation access. The [execution protocol](experiment-manifests/principled_execution_v1.json), scientific manifests and [epoch-selection policy](experiment-plans/epoch_selection_validation278_v1.json) remain authoritative.

## Latest observation — 10 November, 16:31 London

Source: [read-only monitoring snapshot](campaign-status/principled_start_20261110/monitor_snapshot_latest.json), collected at 16:31:51 GMT. These statuses are a dated observation, not a live display. Missing telemetry means unavailable, not zero. The [read-only observer](scripts/observe_principled_trials.py) collects existing artifacts/scheduler state without fitting, generating or changing jobs.

| Family, seed 82 | Capacity32 | Full-training status / job | Last sampled full-stage update / 83,220 |
| --- | --- | --- | --- |
| Ordered768 | Passed | Running, 9335372 / NCM-265 | 500; epoch1 in progress |
| Ordered3072 | Passed | Pending priority, 9335543 / NCM-273 | Not started |
| Direct NCM | Passed | Pending GPU resources, 9335373 / NCM-281 | Not started |
| Ordered-feature T5 | Passed | Running, 9331547 / NCM-289 | 800; epoch1 in progress |

All four seed-82 capacity4 and capacity32 gates passed, including both native/coarse12 profiles for NCM. Fresh full training has begun for ordered768 and T5; direct and ordered3072 are queued. Two model GPU jobs are running and two are pending, within the four-lane limit. No retries, failed jobs or manifest mismatches are recorded in the current lane histories. Seed83 stages have not started. Neither active run has completed epoch1, so there is no full-training held-validation result or confirmation result yet.

The three NCM capacity32 jobs completed and passed close to the earlier same-stage timing projection; controllers advanced ordered768/direct at16:01 and ordered3072 at16:13. T5 received a GPU earlier than the old queue estimate. Friday remains the target, but a reliable full-campaign ETA needs completed full-stage timings that include initialization, validation, checkpointing and subsequent queue delays.

At16:32, Slurm returned24November start forecasts for the two pending full jobs. Its forecasts have already shifted substantially during this campaign, so do not treat that as a firm start date. The present queue delay is real, and Friday completion is not confirmed. No scheduling or scientific settings were changed during this read-only review.

Latest sampled full-training losses (not validation or complete-epoch averages):

| Family | Update | Decoder CE | Weighted total objective |
| --- | ---: | ---: | ---: |
| Ordered768 | 500 | 2.139584 | 6.673127 |
| Ordered3072 | Not started | Unavailable | Unavailable |
| Direct NCM | Not started | Unavailable | Unavailable |
| T5 | 800 | 4.655711 | 9.383544 |

These are fresh full fits on11,092 examples; capacity-fitted weights were not reused. Capacity32 and full-stage losses therefore describe different fitted populations and model states. NCM code CE and T5 token CE also use different targets and denominators; these values do not rank decoder quality. Nine-level NCM components, semantic/auxiliary terms and scheduler accounting are retained in the snapshot. Confirmation stays locked.

### T5 capacity32 endpoint — fitted evidence only

All 32 training rows, NCM-288, update 10,000 (capacity epoch counter 10,000). [Complete saved metric summary](campaign-status/principled_start_20261110/t5_capacity32_summary.json). No new generation was performed for this status review.

| Metric | Matched | Shuffled | Matched − shuffled |
| --- | ---: | ---: | ---: |
| Strict-content F1 | 1.000000 | .008929 | +.991071 |
| All-word F1 | 1.000000 | .062632 | +.937368 |

Strongest content control is the frequency prior, .065352; matched-minus-strongest-control margin is +.934648. Other content controls: absent .031250, mean .025000, circular .000000, duration .000000. Their all-word scores are .092730, .068900, .075326 and .075638 respectively; frequency-prior all-word F1 is .039962. All registered controls are retained.

No whole sentence repeats across inputs: every output occurs once. For example, “Yes he came straight back to me” occurs 1/32. Raw and case/whitespace-normalized top1/top5/top10 shares are 1/32, 5/32 and 10/32; shared-output rows 0/32. Unique outputs and effective modes are both 32; adjacent-repeat rows and empties are both zero. Generated vocabulary is 188 word types / 124 content types; correctly recovered content is 133 tokens / 124 distinct types, with content hits on all 32 rows.

This passes the fitted gate and shows that the T5 interface can learn these training examples with MEG-derived conditioning. Held-recording generalization is still unmeasured.

## Trial matrix and fixed budget

| Family | Conditioning | Strict-word auxiliary | Decoding profiles |
| --- | --- | ---: | --- |
| Ordered768 | 16 predicted-semantic tokens + 8 ordered MEG tokens; side hidden width 768 | .20 | Native greedy, coarse12 |
| Ordered3072 | Same features/tokens; side hidden width 3072 | .20 | Native greedy, coarse12 |
| Direct NCM | 16 predicted-semantic tokens | 0 | Native greedy, coarse12 |
| Ordered-feature T5 | Same semantic vector and eight temporal summaries as ordered768; 24 memory tokens | .20 | Native greedy |

Two seeds, **82 and 83**, give eight planned full trainings and fourteen evaluated decoding profiles. Full training uses **60 complete epochs**, **1,387 updates/epoch**, **83,220 updates**. Keep the original 60,000-update cosine horizon and .10 learning-rate floor thereafter. There is no automatic extension to 80 epochs.

The width pair isolates the side hidden width. Direct versus ordered changes both conditioning and auxiliary supervision. Native NCM versus native T5 compares complete decoder systems with independently trained encoders. Coarse12 uses additional inference computation and is reported separately.

| Family | Seed | Smoke | Capacity4 | Capacity32 | Full60 |
| --- | ---: | --- | --- | --- | --- |
| Ordered768 | 82 | NCM-262 | NCM-263 | NCM-264 | [NCM-265](experiment-manifests/NCM-265.json) |
| Ordered768 | 83 | NCM-266 | NCM-267 | NCM-268 | [NCM-269](experiment-manifests/NCM-269.json) |
| Ordered3072 | 82 | NCM-270 | NCM-271 | NCM-272 | [NCM-273](experiment-manifests/NCM-273.json) |
| Ordered3072 | 83 | NCM-274 | NCM-275 | NCM-276 | [NCM-277](experiment-manifests/NCM-277.json) |
| Direct NCM | 82 | NCM-278 | NCM-279 | NCM-280 | [NCM-281](experiment-manifests/NCM-281.json) |
| Direct NCM | 83 | NCM-282 | NCM-283 | NCM-284 | [NCM-285](experiment-manifests/NCM-285.json) |
| Ordered-feature T5 | 82 | NCM-286 | NCM-287 | NCM-288 | [NCM-289](experiment-manifests/NCM-289.json) |
| Ordered-feature T5 | 83 | NCM-290 | NCM-291 | NCM-292 | [NCM-293](experiment-manifests/NCM-293.json) |

## Data and leakage checks

| Role | Canonical book-specific recordings | Rows |
| --- | --- | ---: |
| Training | 104 recordings, excluding every held recording below | 11,092 |
| Validation and selection | Sherlock1/session11/run2 + Sherlock9/session3/run1 | 55 + 223 = 278 |
| Locked retrospective confirmation | Sherlock1/session12/run2 + Sherlock8/session6/run1 | 39 + 306 = 345 |
| Excluded historical confirmation | Sherlock9/session11/run1 | 188 |

- [x] [NCM-261 asset audit](artifacts/NCM-261/audit.json) passed; [READY fingerprints](artifacts/NCM-261/READY.json) are bound into every model-stage manifest.
- [x] Rebuilt eligibility from the unfiltered inventory and normalization from training recordings only; old fitted normalizers and cached channel statistics were ignored.
- [x] Separate training/validation artifacts; source/canonical-recording/window/overlap checks precede fitting and repeat on workers.
- [x] Released NCM/VQ or T5 initialization, fresh encoders/bridges/heads; no varsity, NCM-034 descendant or capacity-fitted model initializes a new stage.
- [x] Corrected cross-host NFS identity checks and canonical acquisition-order control maps before model fitting. Original sources/maps and amendment receipts were preserved.
- [ ] Continue checking source, manifest, data and exact-resume identities on each worker; unknown or changed provenance blocks progress.
- [ ] Keep confirmation signals, targets and generation results outside training and model selection. Generation accepts MEG predictions or registered controls; exact ADA, target codes/text/length and retrieved targets never provide generation context.

New fitting excludes these held MEG recordings and their fitted derivatives. Earlier results informed architecture and recipe choices, so report later evaluation as **retrospective held-recording confirmation**. Public-pretraining text exposure remains unknown. The historical varsity400 results provide context; do not claim a direct numerical improvement by comparing their 400-row scores against new 278-row scores.

## Stage tests — apply independently to every family and seed

| Stage | Completion test | Evidence to check |
| --- | --- | --- |
| Assets | Complete provenance/exclusion/normalization audit | NCM-261 READY and matching hashes |
| Smoke | Two updates, finite losses, intended gradients, correct routes/masks and identical save/reload generation | `result.json`, runtime fingerprint and gradient/reload evidence |
| Capacity4 | Complete 5,000 updates; generated strict-content F1 ≥ .80 and margin ≥ .50 over the strongest registered control | Fitted native/coarse panels and `gate_pass.json` |
| Capacity32 | Fresh restart; complete 10,000 updates, accumulating all 32 rows per update; F1 ≥ .50 and margin ≥ .25 | Fitted panels, all-condition proposal/reload checks, `gate_pass.json` |
| Full training | Fresh restart after required passes; 60 complete epochs with complete validation/loss histories | Exact resume, segment markers, epoch panels, loss records and snapshots |
| Selection and lock | Both seeds complete; frozen validation-only rule and all applicable scientific prerequisites satisfied | Selected endpoint panels/weights, fixed60 comparison and locked analysis |

Both native and coarse12 NCM profiles must meet their registered fitted endpoints. T5 has native only. A completed failed gate is retained and blocks downstream promotion for that seed. The other planned seed is still assessed. Technical smoke and fitted capacity passes are not held-MEG evidence. Completing 60 epochs alone does not waive the scientific gates.

For an interruption, distinguish infrastructure failure, implementation failure, incomplete optimization and a completed negative result. The registered policy permits one infrastructure retry per segment for TIMEOUT/NODE_FAIL/PREEMPTED/BOOT_FAIL, using the same complete state. There is no generic retry for an implementation or scientific failure. Preserve failed conditions and checkpoints; do not quietly change the recipe.

## What to inspect during each review

- [ ] **Progress:** current family/seed/stage/job, scheduler state and reason, last committed update, completed full epochs, latest log timestamp, controller state and retry count. A stale loss sample is not the exact checkpoint cursor.
- [ ] **Timing:** use actual allocation and full-stage runtimes, including validation and checkpoint overhead. Do not extrapolate a capacity minibatch directly into an end-to-end full-training ETA. Record remaining work and the uncertainty around Friday.
- [ ] **Resources:** at most four model GPU jobs, one per family lane; standard QoS, correct dependencies, storage headroom and no overlapping writers. Retain all required selection endpoints and complete exact-resume state.
- [ ] **Controls:** matched, circular, deranged shuffle, absent, training mean, duration-near and training-frequency prior. Preserve every condition. Reassign both ordered MEG branches together; validation reassignments remain within recording with no fixed points.
- [ ] **Loss:** sampled raw/weighted components every 50 updates, separate complete-epoch means, all nine NCM levels or non-padding T5 token CE, masks/denominators, train/eval mode, and matched/control absolute losses plus control-minus-matched gaps. Include the fixed training32 eval probe and generalization gap.
- [ ] **Loss interpretation:** annotate nonfinite values, missing epochs, train/validation divergence and plateaus. NCM and T5 CE have different units/targets; compare each within its own system. Positive per-level control gaps show MEG benefit conditional on identical earlier teacher codes; they do not establish free-generation word attribution.
- [ ] **Lexical results:** lead with matched/shuffled strict-content F1 and all-word F1, including both absolute values and uplifts, at the same epoch/update/rows. Also report the strongest-control margin, both seeds and each recording. Frequency prior remains in the primary comparison.
- [ ] **Whole-sentence collapse:** most repeated sentences with counts/278; raw and case/whitespace-normalized top1/top5/top10 shares; fraction of rows sharing an output with another input. Then uniques/effective modes, adjacent repeated-word rows and empties. Judge these jointly with lexical recovery.
- [ ] **Recovered vocabulary:** distinguish distinct generated word/content types from correct overlapping content-token counts, distinct correctly recovered content types and rows with a content hit. More different outputs alone is not better decoding.

Full native evaluation covers all 278 rows after every complete epoch. Coarse12 and the common selection grid cover every even epoch 10–60. Preserve `validation278/*`; leave historical `validation400/*` histories intact.

## Epoch choice and Friday review

Use one common endpoint epoch across seeds, with the three scheduled evaluations at `t−4`, `t−2`, `t`; first eligible endpoint is 14. Formal selection maximizes strict-content F1 minus the strongest control after the registered window/seed aggregation. A negative best margin remains negative.

The separate practical candidate must retain at least 90% of the positive best-window values for matched content F1, content shuffle uplift, matched all-word F1 and all-word shuffle uplift. Require positive recording-specific and seed-endpoint uplifts as specified in the [frozen rule](experiment-plans/epoch_selection_validation278_v1.json). Each seed must have normalized top1 ≤ .15, top10 ≤ .40 and no empties on both its window and actual endpoint. If nothing qualifies, report `NO_JOINT_CANDIDATE`; retain the formal leader and fixed60 endpoint. Loss minima do not select checkpoints.

- [ ] Summarize every architecture/seed/profile, including failed or incomplete stages and their reasons.
- [ ] Compare native NCM versus native T5 first; report coarse12 separately with its larger inference budget.
- [ ] Show formal selection, practical joint candidate or absence thereof, and fixed epoch60. Label smoothed scores and actual endpoint scores separately.
- [ ] Include absolute matched/control lexical and loss values, whole-sentence collapse and correctly recovered vocabulary; provide deterministic example links from validation only.
- [ ] Verify selected snapshots exist, both seed trajectories are complete, and the locked rule was applied without changing thresholds or budgets.
- [ ] **Confirmation remains closed** until all applicable gates pass and checkpoints, decoding, controls, metrics and analysis are locked. There is no automatic confirmation job. If that stage becomes eligible, evaluate all registered systems/seeds together and report the 39-row and 306-row recordings separately and pooled. Do not tune on their outcomes.

## Where the evidence lives

- [Campaign record and receipts](campaign-status/principled_start_20261110/README.md)
- [All 32 registered stages and hashes](campaign-status/principled_start_20261110/model_registration.json)
- [Latest read-only observation](campaign-status/principled_start_20261110/monitor_snapshot_latest.json)
- [Fresh acquisition-order controls audit](artifacts/principled_acquisition_controls_v1/audit.json)
- [W&B project](https://wandb.ai/giladland-university-of-oxford/Principled_BrainNCM) — full-run IDs follow `pnt-v1-{family}-{native|coarse12}-s{82|83}`; fitted curves remain in local artifacts.

On ARC, the project root is `/data/engs-pnpl/glandau/BrainNCM`. Each stage writes under `artifacts/NCM-NNN/`: `runtime.json`, `training_samples.jsonl`, `training_epoch_means.jsonl`, fitted panels, `result.json` and any `gate_pass.json`. Full stages additionally write `validation278_{profile}_epoch_XXX.json`, `loss_epoch_XXX.json`, `model_epoch_XXX.pt`, `resume.pt` and segment markers. Scheduler ledgers are `campaign-status/principled_start_20261110/lane_{family}.json`. The generated live report updates as lanes finish; the ledgers and logs show intermediate progress. Local evidence copies can lag ARC.

## Dated monitoring log

| Observation, Europe/London | Evidence and decision | Next check |
| --- | --- | --- |
| 10 Nov, 10:10 | Asset audit and all seed82 smokes passed. Ordered768/direct/T5 capacity4 passed and capacity32 jobs are running; ordered3072 capacity4 last sampled update 4,400. Full training and seed83 stages not started. No confirmation opened. | Capacity4 outcome for ordered3072, first capacity32 telemetry for the other families, controller/accounting states and measured runtime. |
| 10 Nov, 11:35 | All capacity4 gates passed. T5 capacity32 passed at 10,000 updates and its fresh full-stage job is pending GPU resources. Ordered768/direct capacity32 at 2,400; ordered3072 at 2,050. No retries/failures or source mismatches; no held-validation results or confirmation access. | T5 full-stage allocation and first complete validation epoch; completion/gate outcomes for the three NCM capacity32 fits. |
| 10 Nov, 13:32 | NCM capacity32: ordered768 5,800, ordered3072 5,500, direct 5,850 / 10,000. Sampled code CE declined to .454752/.457182/.443964. T5 full stage still pending GPU resources. No failures/retries or held-validation results; seed83 not started. | NCM optimizer endpoints project to roughly16:00 at the recent same-stage rate; endpoint/reload gates still required. Check T5 GPU allocation. |
| 10 Nov, 16:31 | All seed82 capacity32 gates passed. Fresh full training: ordered768 at last sampled update500, T5 at800. Direct and ordered3072 full stages queued. No completed full epoch, held-validation result, failure or retry yet; confirmation closed. | First complete validation278 epoch and loss/control gaps; queued full-stage allocations; measured full-stage throughput before revising the Friday ETA. |

Append the next observation with its timestamp and evidence paths. Keep earlier observations so stage failures, interruptions and changes in ETA remain visible.

### 10 November2026,20:20–20:22 UTC — health and diagnostic review

All32 registered stage manifests still match their registration hashes. The
recorded trial/model/controller jobs show no failures, OOM, timeouts or
infrastructure retries. O768 seed82 completed its first5000-update full segment
with exact SEGMENT_COMPLETE/0:0; continuation9337768 waits for resources and
controller9337769 is attached. T5 full continuation9337612, DIRECT9335373 and
O30729335543 are running. Controllers remain afterany dependents. No job or
scientific source was changed.

The latest checked full-training samples are O768/update5000 (queued handoff),
DIRECT/update2200 with a37-second sample age, T5 complete-epoch4/update5548
with validation4 pending, and O3072 complete-epoch1/update1387 with validation1
pending. Evaluation boundaries pause batch logging; do not label these as
crashes from sample age alone. Complete validation panels currently reach
epoch3 for O768/T5 and epoch1 for DIRECT. Seed83 has not started. Queue delays
and the measured full-stage speed put complete two-seed Friday results at risk.

Read-only evidence: campaign-status/principled_start_20261110/health_review_latest.json
and liveness_check_latest.json. Separate NCM294 diagnostic completed all25
settings for both models and the dependent report, all0:0; see
MEG_PROPERTIES_REFINEMENT_MONITOR.md. Confirmation remained closed.

### 11 November2026,10:13–10:14 GMT — all four lanes active

SSH initially refused connections on all login routes despite connected VPN.
Read-only W&B fallback showed fresh progress but a T5 crashed flag; recover
cluster access using IPv4 without changing VPN or model jobs. Scheduler now
confirms all four seed82 full runs RUNNING, with controllers attached and all
32 stage-manifest hashes matching. No failed/timed-out/OOM/preempted jobs or
retries are recorded. A5-second read-only process check shows CPU and data-read
counts advancing for all four workers.

O768: completed training15, evaluated native/coarse12 through14, sample20800.
O3072/DIRECT: training15, evaluated native/coarse12 through14, samples19550.
T5: training21, evaluated through20, sample27950. T5 epoch20 validation, losses,
checkpoint and full resume exist; the cloud crashed flag does not indicate a
stopped training process. Preserve and track that reporting discrepancy; no
manual W&B-state change or model restart was performed. Seed83 has not started
in any family. Every full-stage budget remains60epochs/83220updates and
confirmation remains closed. Both seeds by Friday remain unlikely at current
throughput. Source evidence: status_review_20261111.json, status_summary_20261111.json,
process_activity_20261111.json, t5_local_review_20261111.json and the W&B fallback
under campaign-status/principled_start_20261110/.
