# Pre paper plan

Updated 2026-12-06. Living record of the paper experiments, decisions and evidence discussed with the user. Finish the current recipe comparison, freeze the shortlist, then measure stability and scaling before making final claims.

This file records the research plan. It does not register or launch jobs, change active campaigns or open protected evaluations. Detailed immutable run manifests and the [experiment harness](PROJECT_NCM_EXPERIMENT_HARNESS.md) remain authoritative. Progress below is based on saved evidence, not a fresh scheduler check.

## Current experiment evidence — 2026-12-18

[December 18 experiment update](RESULTS_20261218.md) records the full-budget
11k objective results, GLANCE retrieval, BrainMOSAIC preparation, the
recording-transfer and scaling comparisons, and the Armeni held-subject run.
It records the last verified statuses separately from completed scores.

On the fixed 276-query, 50-candidate duration-matched dev bank, GLANCE's epoch 13
leads the T5 NCM three-seed mean on Recall@1 (5.07% versus 3.02%). The T5 NCM
BERTScore ranker leads that checkpoint on Recall@10 (25.24% versus 23.55%).
The matched-minus-duration MEG-swap uplifts at Recall@1 and Recall@10 are
+2.90 and +3.26 percentage points for GLANCE epoch 13, +1.21 and +5.07 for
T5 NCM with BERTScore, and +1.69 and +3.62 with SBERT. GLANCE epoch 16 reaches
26.45% Recall@10 with +7.61 points of uplift. A proposed NCM retrieval head
would learn to rank candidate sentences directly from MEG while preserving
the original generator for free decoding. The BrainMOSAIC Sherlock concept
pilot uses the registered 11k training cohort, a frozen MiniLM concept bank,
and ten Hungarian-matched slots. CPU preflight 9716203 and conditional GPU
admission 9716204 were queued for the four-epoch pilot. Full sentence
reconstruction is a separate downstream stage. GLANCE recovery job 9716264
was queued from its committed epoch 16 after an ARC checkpoint storage error.
[Shared retrieval results](campaign-status/ncm520_sbert_glance_banks_20261218/aggregate.json) ·
[BrainMOSAIC fit plan](experiment-plans/brainmosaic_sherlock11k_fit_20261218.json)

**Sherlock 8 evaluation.** Freeze GLANCE at the earliest committed epoch with
the lowest mean training loss after the registered stop decision. Use the
resegmented 1,220-row Sherlock 8 recording for generation. The same-recording
50-candidate retrieval banks have 1,145 common queries after applying the
fixed-window eligibility rule. This is a retrospective recording-held-out
comparison. Selector 9716413 follows the GLANCE training controller and the
archived 66k NCM and T5 AR generations are queued for SBERT scoring. BrainMOSAIC
concept preflight 9716391 retries the corrected reader path, and its independent
T5-small concept-to-sentence renderer is queued as CPU job 9716363.
[Test selection and comparison plan](experiment-plans/glance_sherlock8_test_20261218.json) ·
[Renderer plan](experiment-plans/brainmosaic_sherlock11k_renderer_20261218.json)

## Completed varsity review — 2026-12-07

All nine fresh runs NCM518–526 completed 40 epochs / update55,480; final
NCM526 completion and terminal campaign state verified at10:17–10:18UTC.
The user requested evaluation immediately. The sleeping local watcher was
paused before checking that no final report attempt had begun, retired, and
replaced with the unchanged registered evaluator in once mode. No GPU job,
scientific source, selection rule, deadline or one-attempt guard changed.
The full original target/order identity and all seven saved control lexical
replays passed for all40panels/seed. Input verification and decision published
at10:20UTC under `campaign-status/varsity_auto_selection_20261206/`.

**Registered outcome: NO_STABLE_DEVELOPMENT_CANDIDATE.** No recipe has a
common three-checkpoint window passing every gate. All fail the requirement
to retain90%of each fresh seed's best across all four lexical measures; some
windows also fail collapse or both-recording checks. Do not silently relax
this rule or record T5 as an eligible/confirmed winner.

**Recommendation, explicitly provisional: ADA8 + ordered contextual T5seq12
+ temporal16 for the planned fresh11k replication.** It leads both descriptive
fresh lexical peaks and common-window lexical means. Fresh best-epoch content
F1 mean ± sampleSD: T5 .022269 ± .000216 (epochs31/32/28 for84/85/86),
Qwen .020359 ± .002464 (29/9/7), ADA .017439 ± .000587 (16/23/40).
These individually selected peaks are descriptive, not the registered selector.
On the common34/36/38window, adding exploratory82 gives means T5 .014694,
Qwen .011997, ADA .011735, after exact recipe/common-epoch audits.
T5 common28/30/32 gives fresh mean .017589 ± .000387 and strongest generative
control margin +.007242; its collapse, both-recording and endpoint checks pass,
but the90%retention check fails. This supports a provisional recipe preference,
not a passed stability screen, sentence-quality claim or untouched-test result.

[Reviewed report](campaign-status/varsity_auto_selection_20261206/reviewed.html),
[immutable decision](campaign-status/varsity_auto_selection_20261206/decision.json)
and input verification retain all windows, seeds, controls and lexical hits.
No new inference, retuning, protected access or scaling training launched.
The original fresh nested11k/22k/33k design,0.5s tail and assigned66k development
panel remain the planned next stage, with fresh11k first; recipe acceptance and
actual dataset/teacher/normalizer/proof/storage readiness still precede launch.

## Additional below20 cleanup — user correction2026-12-06

User declines local checkpoint archiving because local disk is limited and
requests any remaining checkpoints before epoch20be deleted. The proposed
509epochs20–27archive is NOT authorised and will not be performed. Search
extended from immediate artifacts/NCM folders to old campaign fixture folders;
all varsity snapshots/resumes and diagnostic/contender paths remain protected.
Nested epoch-one32-row fixture snapshots require exact saved fixture SHA,
artifact-root, epoch1/update4identity before deletion. Old capacity snapshots
labelled update100–4000are actually epoch100–4000and remain untouched.
First19exact-bound epoch-one fixtures deleted (7.8685GiB); filesystem
reclamation observed,~81.1GiBfree afterward. Eight differently named but
SHA-bound epoch-one fixtures also deleted (3.4839GiB):27snapshots,
11.3525GiBtotal in this follow-up. All were epoch1/update4old training32
fixtures; exact manifests, proof records and resumes remain. No new varsity
weights, contenders or epoch20+ snapshots removed. Filesystem reclamation verified:~84.6GiBfree; at22:22:39UTC the
last T5seed86was granted its entire original reserve plus32GiBfloor and
current Qwen obligations. At22:23:25UTC existing dispatcher submitted T5GPUproof9609640,
observed PENDING with reasonNone; inference not yet claimed. Qwen525full training9609528RUNNING;
seven other seeds completed40. Both cleanup selectors passed
three boundary tests including incorrect update/epoch rejection. No further
duration inference or local weight download.

## Varsity completion priority — 2026-12-06 late

User asks for a bounded duration sanity check and prioritises completing all
nine varsity seeds by December7. At22:00UTC seven runs have verified
COMPLETED_FIXED40 receipts; only Qwen525 and contextualT5526, both seed86,
remain storage-waiting. Defer the additional frozen-noise diagnostic: own GPU
9609403 was still PENDING when inspected; it and own CPU callbacks9609364/
9609367 were cancelled after setting its controller BLOCKED with explicit
USER_PRIORITY_DEFERRED_FOR_VARSITY. Preserve all registration/preflight
artifacts; no automatic scientific retry or additional duration controls.

Existing guarded cleanup applied the already-authorised policy to38old
513/517 snapshots at epochs1–19 (15.632GiB of named files). Contenders,
resumes, epochs20+ and all new varsity snapshots preserved. Receipt:
`campaign-status/user_below20_cleanup_20261205/varsity_priority_20261206/receipt.json`.
Filesystem space rose to about75GiB and Qwen525proof9609427 started on the
GPU. The remaining T5526reservation needs a further~3.3GiB after Qwen
completion even when obsolete stopped-ancestor allowances are removed.
Approval is pending for locally archiving NCM509epochs20–27before removing
remote copies; no epoch20+file has been moved or deleted. Tested additive
CPU-only `scripts/varsity_final_seed_storage_handoff_20261206.py` recognises
verified stopped ancestors have no future writes while preserving the original
full per-cell reserve,32GiBfloor, inflight obligations and existing GPU admission
controller. Three boundary tests pass locally/onARC; CPU-only bounded12h handoff9609469
submitted. It never deletes files or submits GPUs. Existing automatic
all-nine comparison remains active; no partial-lineup winner, shorter training,
loss reweighting or scaling launch. Tomorrow is the operational target, subject
to actual storage reclamation, scheduler allocation and unchanged scientific checks.

## Frozen e40 exact-length Gaussian evaluation — authorized 2026-12-06

User now explicitly asks to test current retained e40on exact-length noise.
This authorizes one frozen NCM513e40/u55480/seed82diagnostic, not a trained-noise
baseline, new recipe/seed fitting or changes to varsity/scaling selection.
Plan `experiment-plans/ncm513_e40_exact_noise_20261206.json`; campaign same stem
under `campaign-status/`. Thirteen local boundary checks passed. CPU9609009
failed1:0after13tests/lineage/header/cache/weight checks at missing local-only
semantic helper during source binding, before any registered manifest/GPU.
Original attempt preserved in remote prelaunch_9609009 and local log receipt.
Manual deployment-only repair copies unchanged helper, no source math/gate/data
change; all28explicit source hashes now match. NewCPU9609268COMPLETED0:0/415seconds with13tests and full original audits.
ManifestSHAfc184dae0555206d37572fe8136b293ab2ed1523fd5f27f8e31dae5c376a5eb0; root review matched225project
sources plus1previously reviewed loader. CPUstartup9609301submitted; last actual
observation RUNNING in startup audit, no GPUjob/phase yet. Local read-only
collectorPID49378active72h/poll60s. Original root-review handoffPID48952waited
for exactCOMPLETED0:0before comparing actual source closure/composed worker and
admitting oneGPU under the shared4requestcap. No GPU inference claimed yet.

All278old native development rows and original7controls retained. Three fixed
Gaussian draws17/29/43, each as standardN(0,1) and scalar-stat-matched companion
with real valid-crop mean/std as distribution parameters. Same underlying epsilon
across paired types, separate source-row/draw/training-proof/development RNG
streams. Every valid MEG sample, including response tail, replaced; exact valid
length,306channels,2500sample shape and zero padding preserved. Original[-10,10]
clip and float16→float32 convention. Companion retains2real-signal moments and
is not a purely timing-only control; realized/clipped statistics explicitly saved.
All ADA/T5/temporal predictions recomputed from noise; no text/ADA/code seeds.

Original provenance/waiver/header/cache/model identity, training32forward-only
native/all7/all9loss/reload proof, new exact-input/noise-repeat/label-perturbation
checks, all278/all7archived outputs and exact prior frozen-eval loss/objective
replay precede new conditions. Historical e40training loss remains unavailable;
never fabricate it. NativeRTX8000/eval+no_grad/original constructor flags/
intraop4/interop48; oneGPUmax4h/4CPU48GiB, standardQoS,3dayexpiry. Own2GiBoutput
reserve beyond current varsity obligations/32GiBfloor; no checkpoint deletion,
other worker interruption, scientific retry or backward/optimizer step.

All6noiseconditions/rows/9reconstructions/losses/gains/losses retained, no best
noise seed. Offline frozen MiniLM/RoBERTa17/noIDF/rawF1 companion only after
verified delivery and original scorer replays; no external textAPI. Local desktop
notice after report/semantic stage, visible delivery subject to OS permissions.
Plot visualQA pending actual results. A frozen noise drop remains an OOD-sensitive
model diagnostic, not proof of semantic neural attribution or a trained-noise
benchmark. [Live preparation/status](campaign-status/ncm513_e40_exact_noise_20261206/index.html).

## Timing-shortcut interpretation — 2026-12-06

Read the [temporal-shortcut preprint](https://arxiv.org/html/2611.37568v1).
Current architecture avoids a concatenated sequence of word-onset MEG windows
and explicit variable word-embedding counts. It does not remove annotation-
derived segment timing: valid lengths enter the encoder as segments_length,
and fixed2500sample padding/fixed prefix slots do not hide that information.
The0.5s tail preserves total-duration information. Matching duration histograms
across scales addresses cohort composition, not per-example timing cues.

Existing control is duration-NEAR within-recording generation reassignment,
not an exactly mask-matched noise-trained baseline. Verified original e40map:
median gap12ms, mean30.6ms, max700ms;59/278rows have exact sample durations.
On that post-hoc59row subset, matched content-v2F1=.0390637611 versus duration
control=.0056497175;6correct tokens/5hit rows versus1token/1hit row. Preserve
all7conditions and row indices in saved review. This is small, correlated and
development-selected; no independent hypothesis test or new selection gate.
It supports investigating information beyond total duration, not a blanket
semantic-neural or annotation-independent decoding claim.

The completed e40order study is complementary: the3fixed permutations reduce
contentF1 from.0242512 to.0104429/.0096558/.0110925 while preserving recipient
length and other branches. Small adjacent pair edit is weak (.0233060), retained.
Reordering contextual features can be OOD; these are conditional route effects,
not proof of information destruction, word ownership or removed timing cues.
Delivery/replay proofs checked; actual plot visualQA remains pending.

Proposals only, no new inference/fitting or changed varsity/scaling selection:
after the varsity winner, consider an exact-duration timing/noise control trained
under comparable optimization, preserving crop/mask structure, before expensive
scaling. Frozen noise evaluation is only an OOD screening test. A fixed-clock
segmentation benchmark would address reliance on annotation-defined boundaries
and is a separate future design. Do not stop current seeds, silently change
cohorts or impose a new fitted capacity prerequisite from this discussion.
[Saved arithmetic and scoped interpretation](campaign-status/temporal_shortcut_review_20261206/review.json).

## Automatic varsity report — 2026-12-06

User requests automatic comparison/notification after all9fresh varsity runs
finish. Additive local168h completion watcher reads saved outputs only and
retains registered3seed common-window/control/collapse/retention selection.
No new GPU inference or training, protected opening, checkpoint deletion or
scaling autolaunch. Missing/failed runs prevent a winner; no stable eligible
recipe is a legitimate result. Local macOS desktop notification is configured;
no later chat push API exists, and the local process/OS must remain available.

Include seed82with84/85/86for descriptive mean/spread after exact recipe and
common-epoch audit, alongside fresh-three-seed results. OriginalADA467seed82
ended38, so four-seed cross-recipe summaries must use a common actual window
(typically34/36/38), not substitute38for40. Report individual lexical peaks
separately from stability-based selection. Preserve all outcomes and inputs.

Even if fresh segmentation/scaling fails, varsity results retain their role as
original-data recipe/seed replication evidence, with checkpoints for frozen
analysis/fallback. A future warm-start transfer experiment would need a separate
protocol; it cannot be presented as the planned fresh-initialization scaling.
[Automatic report/status](campaign-status/varsity_auto_selection_20261206/index.html),
[registration](experiment-plans/varsity_auto_selection_20261206.json).

## Fresh short-span baseline before scaling — latest user decision, 2026-12-06

User now chooses a fresh training series from the existing66k pool, with its
assigned short-span development segmentation. This supersedes the earlier
retain-native11k/278 recommendation below. Work remains local; after varsity
recipe selection, train a fresh11k baseline and review it before any22k/33k
training. Weak reproduction means rethink the segmentation/data change rather
than automatically scale. No larger-data model has launched.

Local manifests prepared for11,092/22,184/33,276training rows. Each is an exact
prefix of the next; all104training recordings represented. Append0.5s/125samples
to original spoken boundaries for every training/development row. Exact common
0.25second histogram proportions across allthree scales; mean~3.083s, compared
with old3.370s,8.934%TV from the old duration-bin distribution. This is a new
baseline, not identical native11k. Unique MEG coverage~9.45/18.80/28.06hours;
within-training response-tail overlaps explicitly counted, not independent data.

Use all1,027existing development spans (402+625), preserving assigned recording
roles, membership/order/text and spoken boundaries, plus0.5s tail. The old278
panel becomes historical reference for this series; its scores are not directly
paired with1027scores. Rebuild controls/maps/denominators/loss telemetry for1027.
Two protected holdout recordings remain assigned/closed. Full66k matching holdout
segmentation is NOT released: original manifest says contents closed and not
segmented, count unknown. Do not substitute29k's old duration-filtered holdout.

Independent source joins/tails/nesting/exact histograms/all104groups/recording
separation/public+native development text-policy replay passed; seven boundary
tests passed. Corpus sources untouched. These are cohort row manifests, not
model-ready tensor/label assets. Tokenizer compatibility, complete trusted
protected-text clearance, normalization/target-label lineage, fresh-init/proof
and compute/seed/storage registration remain gates before11k fitting. Keep
winning recipe/weights fixed and report matched updates as well as final budget.

[Local cohort report](campaign-status/scaling_cohorts_20261206/index.html),
[effective manifest](campaign-status/scaling_cohorts_20261206/effective_cohort_manifest.json),
[pilot plan](experiment-plans/fresh_shortspans_scaling_20261206.json).

## Duration-matched scaling feasibility — 2026-12-06

Metadata-only feasibility is complete; scaling training has not launched. The
native 11,092 training windows have median 3.084s, mean 3.370s and range
1.084–9.596s. There are 544 windows above 6s (4.90%). The sealed short-span
parent has 66,813 training spans capped at 6s, with zero response tail; the
native preparation uses a 0.5s tail convention. After carrying two known prior
held-text exclusions through public, hash-verified training membership,
66,811 candidates remain. These are resegmented spans from the same 104
training recordings, not a literal superset of native windows.

The current parent cannot match the full original duration support. Keeping all
native windows and exact duration-bin proportions cannot grow beyond 11,092.
Even changing the target to native durations <=6s admits only 6,125 candidates
with 1s histogram bins, or 3,249 with 0.25s bins, before remaining readiness
checks. A hypothetical added 0.5s tail still lacks native durations above 6.5s
and creates within-training overlaps. Shorter-target sensitivities are different
benchmarks, not pure scaling of the existing baseline.

Canonical physical recording/alias checks passed for the 104 training and five
excluded/nontraining identities; zero physical training/held overlap. All 24
unassigned recordings remain excluded. No protected contents or MEG values were
opened; the original 278 development rows remain fixed. Full protected/native
text near-duplicate clearance for the expanded population remains pending, so
these are recording-clean candidate upper bounds, not a model-ready release.

For approximate current-pool matching using 1s bins, the minimum histogram
probability mass redistributed (total variation) is 8.49% at 11,092 rows,
11.00% at 22,184 and 16.79% at 33,276. A 5% tolerance admits 6,508 rows;
10% admits 15,936, and 15% admits 28,821. These are unique replacement draws,
not nested additions, and retain the response-tail mismatch. No sample selected.

Recommended next preparation, after recipe selection: preserve native11k and the
fixed development panel; construct a separately registered training-only pool
with the original response-tail/window rules and duration support through the
native range, then measure nested, overlap-aware capacities. No new pool,
normalizer, labels, model fitting or scaling job was activated here.
[Histogram, capacities and audit](campaign-status/duration_scaling_feasibility_20261206/index.html).

## Decisions and next actions

Completed509e29first-level pilot: GPU9598964 COMPLETED0:0,2693seconds,
2026-12-05 14:05:12UTC. All original278/7control generations and9level losses
replayed exactly; actualtrain32/reload proof passed. All1112first-level positions
have six probability conditions;256one-code runner-up edits on64outcome-
independent balanced rows complete. Frozen-finer changes82/256sentences,
regenerated-finer190/256; mean46.71code positions change after regeneration,
including the forced edit. Across correlated edits, lexical gains/losses0/1
versus3/1; no claim of improved decoding. First-level argmax flips: ADA48/1112,
orderedT547/1112,temporal963/1112,absent964/1112,joint970/1112. These are
conditional shared-encoder prefix effects at level1, not global route utility
or neural ownership. Choice margins can change without an argmax flip.

The user's fuzzy Lucy example is actualrow185: reference You had best wake
Lucy, baseline She opened her eyes. Position3 code3189→2246 leaves that text
unchanged with finer codes frozen, but regenerated text is She opened her door
with her, losing the plausible waking-event relation. This is context-dependent
propagation, not proof code3189means eyes. Row267alternative gains a door-
opening event/hit despite not being selected natively; row276gains lexical hand
but mismatches the reference idiom On the other hand, an explicit semantic
counterexample. Four post-hoc qualitative cards preserve limitations.
[Reviewed findings](campaign-status/ncm509_first_level_20261205/reviewed.html),
complete inventory/CSV/PNG/SVG/originalZIP adjacent. Independent numeric joins,
multiset arithmetic, summaries and1112x6probabilities checked; actualPNG visually
inspected/readable; HTML source/links checked, browser layout not inspected.
Original delivered artifacts/checksums remain immutable; interpretation addendum
is separate. No fitting, protected access, extra inference or training changes.

2026-12-05 user authorizes trying the individual first-level alternative-code
analysis on exact NCM509e29/u40223. Registered plan:
`experiment-plans/ncm509_first_level_20261205.json`; campaign
`campaign-status/ncm509_first_level_20261205/`. Measure matched-versus-absent
and ADA12/orderedT5-12/temporal12/joint36 donor-route choice probabilities on
all278rows. Use64outcome-independent rows (32per recording) for256one-code
runner-up replacements, each decoded with finer codes frozen and regenerated
greedily; keep all outcomes and exact restoration checks. Candidates come only
from model logits, never reference/target codes. Explain differences in full
sentences and exact gained/lost hits; qualitative fuzzy-event observations need
actual review, not automatic lexical credit or fixed code meanings. Preserve
original278all7controls, all9losses and exact training32/reload/native replay
before interventions. No training, protected access or change to513/517. Local
11boundary tests passed; actualCPUpreflight9598944 submitted. Completion and
visualQA must be established from real receipts/results, not plan/submission.

Launch verified: CPU9598944 COMPLETED0:0; registered manifest
`bcecc831f587ee5b6b6a65e56e873a53ae0b0c602d44a698397d8dc57cdbeecc`,
17sources root-reviewed. GPU9598964 RUNNING; actual phase loading exacte29
weights at13:23:38UTC, not completed edit inference. Three projectGPU requests
at admission, other training unchanged. Read-only localcollectorPID84413
publishes actual status and retrieves a checksum/identity/count/replay-verified
reportZIP only. [Live status](campaign-status/ncm509_first_level_20261205/index.html).
Actual visual inspection and qualitative fuzzy annotations remain pending.

2026-12-05 user clarified the requested permutation endpoint is **NCM509e29**,
not e20. Exact e29/u40223 saved-output comparison with T5479e34 completed using
the same registered7metrics,4nulls,278rows and two recording slices; no new
generation or training. Main recording-local exact circular alignment effects:
content-v2+.01143432 versus T5+.01201830; allword+.02637191 versus+.01643606;
WER reduction .12888718 versus .10780808; ROUGE-1+.02668230 versus+.01674838;
corpusBLEU-1+.02584097 versus+.01742079; SBERT+.02080051 versus+.02280262.
All7e29 main exact tests survive jointHolm84: content-v2 .015084,
legacy-v1 .017611,allword/ROUGE .007827,WER/BLEU .005040,SBERT .028536.
All7T5 tests also survive. PrimaryHolm6 content/allword/SBERT all below.001.
Effects compare with the full null mean, not the single archived shuffle;
p-values test each model's conditional alignment, not superiority between models.
Retain the earlier literal-e20 analysis separately; it is not the user's
nominated endpoint. Main report and all84tests/null evidence:
`campaign-status/ncm509_e29_vs_t5_permutation_20261205/index.html`.
These remain post-selection development diagnostics, unadjusted for historical
recipe/epoch search; temporal shift/exchangeability assumptions and only two
recordings limit generalization. No gate/protected/scheduler/W&B changes.

2026-12-05 fixed-output permutation comparison completed for literal requested
NCM509e20/u27740 and current T5 reference479e34/u47158. The user wrote e20;
checkpoint clarification was offered (e29 was discussed immediately before).
The analysis proceeded explicitly with literal509e20 after observing newer513/
517only had4completed epochs. Do not describe these as e29 results. Four nulls:
all12265 independent recording-local chronological circular shifts (main), plus
100000 within-recording, measured-duration-stratified and corpus permutations
each; same278rows,7metrics, both recordings, jointHolm84 and primaryHolm6.
509e20content-v2 alignment surplus .00013998,p=.44395; SBERT .00834458,
p=.04664 but jointHolm=.88610; allword .01341750,p=.001223,
jointHolm=.06726; WER reduction .10372534,jointHolm=.005789.
T5479main exact tests survive jointHolm84 on all7metrics. These are conditional
post-selection development alignment tests, not a model-superiority test or
confirmation adjusted for prior experiment/epoch search. Earlier full T5
permutation work was289e32;479previously had an exact expected-pairing score
without a full null/p-value enumeration. New evidence/report:
`campaign-status/ncm509_e20_vs_t5_permutation_20261205/index.html`;
individual registered inputs/null arrays under adjacent model-specific folders.
No fitting, regeneration, scheduler/W&B changes or protected access.

User stopped NCM509 (12ADA+12ordered T5+12temporal,seed82) on2026-12-05 to
free an experiment slot. Preserve all generations/checkpoints and nominated
e28/e29; disable its original40epoch continuation. NCM5138/12/16 and
NCM51712/12/16 continue unchanged. No new recipe is selected by this stop.
Actual scheduler/checkpoint stop receipt:
`campaign-status/ncm509_user_stop_20261205/receipt.json`.

User nominated NCM509 epoch29/update40223 (seed82,12ADA+12ordered contextual
T5+12temporal) as a development contender on2026-12-05. Content-v2 shuffle
uplift+1.0997pp, all-word+3.6605pp, ROUGE-1+3.6456pp, corpusBLEU-1+3.7495pp;
WER102.3625%, shuffled117.4284%. It has lower WER than the six other nominated
checkpoints in the saved current comparison, but509e28 is lower still at
102.0914%; no exhaustive historical record claim. Preserve e28 separately
for stronger content recovery/uplift. Nomination receipt:
`campaign-status/ncm509_e29_lexical_review_20261205/epoch29_contender_nomination.json`.
No gate, formal selection rule, training or protected access changes.

User reporting preference, 2026-12-05: highlight **fuzzy matches** alongside exact
lexical recovery. Anchor example: “You had best wake Lucy” → “She opened her
eyes”: waking-event association despite no exact content-word recovery; the
instruction/action distinction and unresolved Lucy/she identity remain explicit.
Use distinct span highlighting and a short qualitative explanation, including
for zero-hit rows. These are post-hoc semantic/event observations, not added
lexical credit or evidence of equivalent propositions. Preserve every row and
negative example. A future aggregate fuzzy metric requires a defined rubric,
matched/control comparison and checks for negation, roles and generic outputs;
no scientific selection rule changes from this reporting preference.

| Work | Agreed direction | Status and dependency |
|---|---|---|
| Finish recipe search | Review the already authorized remaining comparisons; avoid another open-ended CTC or architecture search. | Pending final common-budget review; verify current completion from campaign receipts. |
| Freeze NCM contenders | Core candidates are 12 ADA + 12 temporal, and 12 ADA + 12 Qwen + 12 temporal with calibrated joint semantic budget, p05 and no auxiliary loss. | Provisional shortlist; final sources, budgets and selection rules must be frozen. |
| Replicate recipes | Three initialization seeds, 82/83/84, for each frozen recipe on common data. | Planned. Choose by recipe-level mean and spread, not the most favorable seed. |
| Increase training data | Compare the 11k pool with the audited intermediate pool and eventually the larger approximately 66k pool. | Agreed direction. Exact intermediate identity/count and all population audits remain unresolved; 66k execution was deferred for later. |
| Full generation baselines | Include T5, ELF, AURORA-LM and BrainMosaic alongside NCM. | Planned matched protocol; model-specific implementation and readiness gates remain. |
| Armeni | Prepare another-dataset replication, preferably covering all three participants, starting with 12 ADA + 12 temporal. | Prepare data now; begin Armeni training after completing the LibriBrain phase, recipe freeze and data readiness. |
| Final evaluation | Lock the full protocol and selected systems before opening a separately authorized protected panel. | Closed. Existing historical 400/188 panels are development-exposed. |

## Recipe replication and scaling

Recommendation refreshed2026-12-04 after the user asked for the best recipes and
next steps: retain the four original slots (12ADA+12temporal,12ADA+12Qwen+
12temporal,16ADA+8temporal,and the T5 decoder comparator). Treat the first two
as the central recent NCM comparison, while preserving16+8as a strong older
lexical alternative. ADA+Qwen has a practical repetition advantage, not an
established lexical or seed-robust win. The newly authorized contextual-T5
teacher arm is a pending challenger, distinct from the existing T5 decoder.
At20:12UTC both32-slot full arms501/505 reached26completed epochs; contextual-T5
was queued for capacity32/NCM508 after its prior stage. Do not rank partial or
capacity results against completed full contenders.

After these bounded experiments, freeze the shortlist and run three fresh seeds
per retained recipe on **one common audited larger training pool first**, as the
user already requested; do not insert an extra new11k seed batch. Four retained
slots imply12full runs. Additional geometry/T5-teacher candidates may replace a
slot only through an explicit pre-training shortlist decision, rather than
silently expanding the grid. Audit the expanded pool and prepare full-generation
baseline ports in parallel; defer an entire three-scale × all-model grid until
the first common benchmark and its cost are reviewed. Protected panels stay
closed until the final lock.

Keep the two core NCM recipes above. Preserve the older 16 ADA + 8 temporal candidate and the T5 ordered-feature comparator as explicit shortlist decisions; do not silently expand the grid. The exploratory 8 ADA + 8 ADA + 16 temporal versus 8 ADA + 8 Qwen + 16 temporal comparison is not a prerequisite for delaying the core decision indefinitely. Its final inclusion requires its own completed-budget review.

Use the same audited training population, scored development references, controls, decoding policy and selection window across comparable cells. Reuse historical seeds only if exact source, data and budget equivalence qualify; new seeds start from permitted fresh initialization, never fitted contender weights. Preserve every seed, failed gate and negative result.

The user identified a larger source pool behind the length-matched approximately 29k subset. “26k,” “29k” and “66k” are discussion labels until row identities, exclusions and segmentation are audited. More overlapping chunks do not establish more independent recordings or subjects. Keep training/dev recording separation, canonical-window and fitted-ancestor audits under the [MEG exclusion policy](NO_MEG_LEAK_POLICY.md).

Freeze the learning-rate horizon and training endpoint at each scale. Report examples, updates and compute: equal epochs on more rows also means more optimization. Where feasible, use nested training populations and preserve a common development panel. Existing 29k results on a different 452-row panel cannot be presented as a direct comparison with the 278-row panel.

Detailed plans: [replication and scaling](experiment-plans/replication_and_data_scaling_20261204.json), [three-seed comparison](experiment-plans/full_parent_three_seed_comparison_20261204.json).

## Full generation baselines

| System | Intended role | Required comparison |
|---|---|---|
| NCM | Main semantic/temporal recipe comparison | Both frozen contenders across seeds and audited scales. |
| T5 | Autoregressive architecture comparator | Same data/controls and native token-CE telemetry. Current descriptive contender is NCM479 e34/u47158. |
| ELF | Flow/diffusion generation baseline | Audit permitted released initialization; implement and verify target-free MEG conditioning and native sampling. |
| AURORA-LM | Additional diffusion language baseline | XSum CFG release and source interface verified; model/AE revisions and published hashes recorded. GPT-2 pin, actual weight verification, MEG adapter and production proofs remain. |
| BrainMosaic | Concept-slot retrieval followed by LLM sentence reconstruction | Public-code Sherlock adaptation, with both concept and full-sentence evaluation. |

### Related work on perceived speech

**NEURAL-VOX.** Jin, Z., Li, D., Zhou, Q., and Wang, Z. (2026). NEURAL-VOX: NEURal auditory language decoding for voice and text reconstruction. *Neural Networks*, 204, 109221. [Published article](https://doi.org/10.1016/j.neunet.2026.109221)

NEURAL-VOX jointly decodes text, phoneme sequences, and mel spectrograms from non-invasive recordings of listeners. Its evaluation on Brennan EEG and Gwilliams MEG makes it directly relevant to perceived-speech decoding and to our discussion of how phonetic and acoustic supervision can support text generation. [Methods and datasets](https://www.sciencedirect.com/science/article/pii/S0893608026006829)

### Matched evaluation protocol

Match information available to each system, training rows, split boundaries, controls, scoring references and selection policy. Declare native adapters, trainable/frozen groups, objectives, samplers and stopping rules. Report capacity and compute differences rather than treating equal epochs as equal compute. Existing ELF/Aurora planning proposes three seeds per system for one frozen conditioning protocol; a full backbone × recipe × scale grid has not been budgeted or frozen.

Detailed plan: [ELF and Aurora matched benchmark](experiment-plans/elf_aurora_matched_benchmark_20261204.json).

2026-12-04 AURORA source/release investigation: **a pretrained XSum CFG model is publicly released**, `fyv587/aurora-gpt2-xsum` (12-layer768-wide, approximately130M denoiser), with separate `fyv587/aurora-text-autoencoder`. Native conditional sampling is32-step Euler ODE, CFG2.0 active at sigma0.9–1.0, repaint enabled,64-token maximum and first-EOS truncation; training CFG dropout is0.1. This is a pretrained text-prefix generator, requiring a learned MEG bridge. Proposed main port: fresh MEG encoder →12predicted semantic+12temporal slots →24×768 normalized latent prefix → pretrained denoiser → frozen text decoder → sentences. The flow objective replaces code CE; NCM p05 corruption is not automatically a diffusion setting. Pin all trainable/frozen groups before fitting.

Source revision `cfa6cfe87fb612880cd9158e43f31e0d7b91d178`, XSum revision `e24522e8de12253aed06fc1380e083dcf497ff72`, AE revision `c3def2093c99cf5cdcfafa0fd45c1c50c925b05a` and published LFS hashes are recorded in the [AURORA source audit and port plan](campaign-status/aurora_readiness_20261204/audit.json). Only metadata/configs/source snapshots were fetched; no weights or training jobs. The actual upstream prefix-layout function passed3valid cases and1expected rejection locally, which is not a model-generation proof. With16-slot blocks, native repaint places8of24condition slots inside the first generated block, also visible to its unconditional path. Candidate fix is24valid slots with32storage positions, masked padding and repaint disabled; prove attention/decoder padding and CFG isolation before adopting it. The native unconditional path also drops generated clean history, so preserve and report its exact guidance definition. Next: pin GPT-2, isolated CUDA compatibility and actual released-weight verification, then a separately registered MEG-only adapter/gradient/reload proof and independent gates. Public text pretraining exposure remains unknown; protected evaluations stay closed.

### BrainMosaic on Sherlock

The user agrees that BrainMosaic should be a full-generation reference baseline and that we can study it on the 11k, intermediate approximately 26–29k, and eventual approximately 66k Sherlock pools. Plan three seeds per finalized cell, with one frozen adaptation across scales; exact cells and cost remain to be registered.

Pipeline: **MEG → predicted semantic-unit slots → retrieved concepts → fixed LLM reconstruction → complete sentences.** Reference sentences, exact target embeddings/codes and reference-derived lengths/counts must not enter generation prompts or candidate selection. Supervised text labels are training/scoring inputs only.

Specify semantic-unit extraction, definition construction, embedding revision/pooling/dimensions, clustering, slot count, missing/OOV handling, objectives and selection rule before fitting. Fit data-dependent vocabularies, priors and normalizers on training only. The exact authors’ ZuCo artifacts are unavailable, so call this a Sherlock public-code adaptation, not an exact reproduction of their results.

Freeze the reconstruction model/revision, prompt, temperature, candidate count and output handling. Generate sentences for every registered condition using paired randomness where possible. If multiple candidates are generated, evaluate them under a predeclared aggregation; never pick a candidate using its reference or semantic scorer. Include reconstruction API cost and latency.

Weak concept recovery is a baseline outcome to report, not a reason to omit final generations after a valid run. Implementation/provenance failures or failed mandatory gates still block progression; no gate is waived by baseline status. Evaluate concept recovery and final sentence lexical/SBERT uplifts separately, with whole-sentence collapse and all constant-input controls.

Historical context: corrected mixed MOTH+Sherlock SLOT-002/003 showed weak literal recovery and were not promoted to sentence generation. The approximate ZuCo reproduction likewise showed small semantic uplifts and poor discrete recovery. Those concept-only results do not complete this baseline. Preserve adjacent ELF historical records read-only. [Historical registry](../BrainDiffusion/ELF/archive/stage1_2026-10-18/SEMANTIC_SLOT_EXPERIMENT_REGISTRY.md).

## Armeni and participant replication

**2026-12-16 live status.** The first NCM leave-one-subject-out fold uses subjects 001 and 002 for fitting (sessions 001–007) and checkpoint selection (session 008). ARC job 9697052 is queued at GPU priority with an exact resume at update 8,500. The evaluation controller will score the selected checkpoint on 312 utterances from unseen subject 003, session 009, with the registered controls and source-only normalization. No held-subject scores yet. [Live fold status](campaign-status/armeni_loso_ncm_held003_evaluation_20261216/latest.json)

**Proposed baseline order after this fold.** Start with the registered Sherlock GLANCE training32 GPU replay. Its real signal audit and EmbeddingGemma cache are complete. This is a sentence-retrieval comparison on fixed candidate banks. For free generation, the separate BrainMosaic MEG adaptation still needs a train-only concept inventory, learned concept predictions, and the frozen reconstruction runner. A same-fold Armeni baseline would need to use the registered source split and 312 held rows. [GLANCE preparation receipt](../IB2T/reports/glance_sherlock_license_and_scratch_20261212.json) · [BrainMosaic generation plan](../IB2T/docs/IB2T_PAPER_RUN_PLAN.md#end-to-end-brainmosaic-on-sherlock)

User sequencing decision, 2026-12-04: **finish the LibriBrain phase, then try Armeni**, starting with **12 ADA + 12 temporal**. Armeni data preparation may continue in parallel now; this does not move Armeni training ahead of LibriBrain or launch any new training.

Prepare all three participants if provenance and annotation coverage permit. Register a within-participant port pilot after the main recipe is frozen, followed by the selected recipe across participants and seeds. Three subjects × three initialization seeds is nine runs for one recipe, not nine independent participants.

Resolve native channel layout, annotation clocks, preprocessing ancestors, train-only normalization, repeated snippets, story overlap and historical split exposure first. Armeni also uses Sherlock literature: different acquisition/participants alone do not establish novel-story or genre generalization. Within-participant retraining, cross-subject generalization and zero-shot transfer are distinct studies.

Detailed preparation and boundaries: [paper replication and Armeni plan](experiment-plans/paper_replication_armeni_and_ctc_20261204.json).

2026-12-04 user activated Armeni preparation with shared **12 ADA + 12 temporal**, p05, no auxiliary head. Initial within-participant pilot is subject001; annotation/native-clock coverage is audited for001/002/003. Prospective roles are sessions001–008 training,009 development and010 closed, with the same story roles across participants; historical010 exposure remains unknown. Data preparation does not authorize a model-training launch or protected evaluation.

Header audit9596382 and annotation audit9596414 completed0:0. All27 eligible recordings contain269MEG channels at250Hz; do not pad to the Sherlock306-channel layout. Candidate full-sentence alignment recovers4115rows each for001/002 and3998for003 before clock, main-audio, duration/token and overlap filtering. These are candidate counts, not model-ready sample counts. The strict native loader and12+12 adapter are implemented;14 local readiness/alignment/normalization/label-validation tests passed.

Preparation campaign: [Armeni readiness](campaign-status/armeni_ncm_ready_20261204/status.json). Native-clock row audit9596577 is running; CPU fresh signal preparation9596579 waits afterok, and genuine ADA/release9596587 waits for successful signals. Fresh signals require publisher checksums, fixed filters/resampling, native sensors and training-only nonoverlapping union-span normalization. Exclude token-exact/strong fivegram development overlaps before fitting. User explicitly approved stimulus-text embedding; no MEG or participant metadata leaves ARC. READY is issued only after actual target identity and native loader checks. No historical fitted Armeni encoder, ambiguous ADA cache or per-development normalization is adopted; no NCM model training is queued. Source/path failure9596519 and one-based event-convention failure9596551, their cancelled dependents9596536/9596557 and original source archives remain preserved. The manual v3 convention is sample=1200*onset+1 (verified all27eligible TSVs within1.12e-8); onset seconds/crop coordinates and strict tolerance stay unchanged. Check live receipts before claiming ready.

## Evaluation and evidence

Lead selection with version-bound generated relational-v2 content F1 relative to the strongest registered capability-matched control. Preserve legacy-v1 and all-word F1, matched/shuffled scores and uplifts, strongest-control margins, recovered tokens/types/hit rows, generated versus recovered vocabulary, WER/ROUGE/BLEU, and recording/subject slices.

Lead collapse reporting with repeated sentences/counts, top1/top5/top10 shares and shared-output rows, using both raw and case/whitespace-normalized strings. Include unique/effective modes, empty outputs and word/phrase repetition. Keep complete ranked generation inventories, including zero-hit and failed-control rows.

Use SBERT pairing uplift and exact within-recording same-output random-reassignment surplus as semantic companions. Raw similarity is corpus/topic context, not sufficient evidence of sentence-specific recovery. Report descriptive uncertainty without treating correlated sentences or initialization seeds as independent participants. Keep training-frequency text as a separate privileged corpus-statistics reference, excluded from primary selection; retain all original registered controls and unchanged active gates.

Explore text-derived semantic-unit matching inspired by BrainMosaic UMA/MUS, with one-to-one matching, missing/extra-unit penalties and an independently frozen threshold. Label it an adaptation: NCM slots are not BrainMosaic concept slots. SRS is sentence-embedding similarity and is already represented in general form by our SBERT analysis. Validate any new semantic metric on paraphrases, unrelated pairs, negation/role reversals, repetitions and fixed sentences before interpreting model aggregates. This remains a proposal, not a completed evaluation.

Preserve BERTScore as metric-limitation evidence rather than the lead semantic score. Exact T5 failure case: **“I am a savage man and a savage man”**, repeated on 278/278 rows, raw BERTScore F1 **0.846201** versus matched generation **0.837470**, winning on 206/278 rows. This establishes a raw-score input-specificity failure case, not superiority on every pair or a universal implementation defect. [Evidence and hashes](campaign-status/t5479_e34_semantics_20261204/bertscore_constant_failure_case.json); [T5 versus ADA/Qwen semantic report](campaign-status/t5479_e34_semantics_20261204/index.html); [ADA/Qwen semantic evidence](campaign-status/ada_qwen491_e39_semantics_20261204/index.html).

Keep CTC negative/auxiliary results in the paper or appendix. Broad6 NCM492 and phone39 NCM493 completed their registered ten-epoch diagnostic, with weak pairing evidence; they do not establish a generation benefit. No extra sparse/phoneme-prefix search is automatically added. Preserve phoneme435 and other historical contenders with their own controls and collapse caveats.

For contribution reports, use exact nominated retained weights, actual registered routes and generated reconstructions. NCM requires nine cumulative levels and semantic/temporal donor swaps with word-level lost/gained hits; T5 requires architecture-appropriate diagnostics. Interpret swaps as conditional route sensitivity under a shared encoder, not independent neural attribution. Retain training/development raw and weighted objectives and native per-level/token losses beside generation outcomes.

## Timing preserving representation proposal

Discussed 2026-12-04. The user subsequently **authorized one12ADA +12T5
+12temporal training arm replacing Qwen**. This is an additional bounded
experiment; it does not automatically expand the eventual three-seed shortlist.
Plan: [ADA and contextual T5 sequence36](experiment-plans/ada_t5_sequence36_20261204.json).
Local model, ordered target producer, source-defined production worker, proof
and bounded controller pass ten local tests. At **2026-12-04 19:53 UTC**,
CPU target producer9595604 and preflight9595624 completed0:0; target/release
lineage passed. GPU9595749 passed the actual four-update training32 proof,
including2+2exact-state continuation, seven-control generation and nine-level
loss reload equality, target-free routes and checkpoint retention. Fresh smoke
NCM506 passed. **NCM507 capacity4 is genuinely optimizing: update3581/5000**,
with finite losses and recent checkpoints. These are repeated four-example
capacity updates, not completed full-data epochs. NCM508 capacity32 and NCM509
full40 remain behind their original gates. Controller9595721 was active with
successor9595740 queued; three project GPU workers were active under the cap.
[Verified progress receipt](campaign-status/ada_t5_sequence36_20261204/local_progress_verification.json).
Planned run is seed82, original11k,40epochs; the
teacher is frozen released T5-small contextual encoder states, not a T5 sentence
decoder. Alignment uses12relative token-progress bins, not physical word timing.
Replace or supplement a single sentence vector with a sequence of contextual
text-token targets (for example frozen T5 encoder states), or with time-indexed
speech encoder targets (Whisper, wav2vec2, HuBERT or WavLM). Text order alone is
not physical timing; contextual token/word targets would need audited training
word timestamps to supervise MEG frames. Speech features carry audio time but
mix acoustic, phonetic and linguistic information; they are not pure semantic
embeddings. Audited exact stimulus audio/MEG clock alignment is a prerequisite
for an audio-target study, not an established available asset.

A bounded future comparison could retain the frozen ADA baseline and add one
training-only sequence-distillation head with a fixed gradient budget and
predeclared lag/masking/alignment. Text/audio targets and true word timing never
enter generation; final decoding remains MEG-only. Use temporal permutation,
shift and shuffled-MEG controls, and require generated lexical/control uplift
as well as target alignment. No new protected access, pretrained weight reuse
or unfrozen data-dependent transforms are implied.

Historical SLOT-017 already compared word-timed isolated-word ADA against
T5-small input-embedding sequences; its familiar-word effects did not establish
unseen-word recovery. That is distinct from predicting contextual T5 encoder
states or speech encoder frames, but it prevents calling timed soft-T5 entirely
untried. [Archived result](../BrainDiffusion/ELF/archive/stage1_2026-10-18/SEMANTIC_SLOT_EXPERIMENT_REGISTRY.md).
References: [T5 sequence outputs](https://huggingface.co/docs/transformers/model_doc/t5),
[wav2vec2 MEG/EEG alignment study](https://www.nature.com/articles/s42256-023-00714-5),
[Whisper neural representation study](https://www.nature.com/articles/s41562-025-02105-9).
Keep this outside the frozen recipe shortlist until its result is reviewed.

## Interpreting NCM codes beyond prefix routing

2026-12-04 user requests investigation of individual code meanings and coarse-to-fine contributions. This is a prospective interpretation plan, not authorization to launch new training, model inference or protected evaluation. Existing route interventions measure conditional prefix-route sensitivity in a shared encoder. Code interventions address a different question: how generated discrete choices and residual refinements affect reconstruction. Neither gives independent neural attribution or percentages of word ownership.

The local VQ implementation has per-level embedding tables and sums upsampled, projected residual contributions. Interpret `(codec identity, level, position/context, code ID)`, not a bare integer; the same ID at different levels is a different entry. Coarse semantic versus fine lexical specialization is a hypothesis to measure, not a predefined meaning. Code position is a latent text-grid position, not a neural time stamp. A fine code can correct an earlier error or change sentence meaning.

1. **Descriptive code dictionary:** using training text only, index frozen-tokenizer target codes against lexical, semantic and structural annotations, with target codes strictly labels/statistical observations and never inputs to generation. Show independent contexts, support, base-rate-adjusted associations, ambiguity, counterexamples and recording/context validation. Control for level/position, sentence length, topic and earlier-code context; repeated sentence occurrences do not count as independent meanings. Keep this codec dictionary distinct from MEG-predicted code usage and generated-output associations, which can reflect the language prior or collapse. Do not force all codes into a human-readable label or fit labels/thresholds on scored development rows.
2. **Code effects on actual MEG generations:** at exact retained contender weights, hold the MEG prediction fixed and replace one generated code using same-level, same-position plausible alternatives from MEG-generated contexts or conditional model top alternatives. No exact text/ADA/VQ target code supplies a replacement. Compare (a) edited code with all later codes frozen, a synthetic controlled decoder/readout sensitivity that may make the residual sequence atypical, and (b) regenerate later levels from the edit with paired sampler randomness, the propagated generation effect. Keep these two estimands separate. Report all attempted edits, naturalness/model likelihood where available, no-op controls, reciprocal edits and donor/context variability.
3. **Refinement and interactions:** show words/concepts gained, lost and retained at each cumulative level, including lost/recovered final reference hits and generated code changes. Test a bounded set of individual and paired edits to expose redundancy or joint effects, without presenting nonlinear output-score differences as unique causal ownership. Attention/gradients and embedding-nearest words are exploratory supporting diagnostics, not substitutes for generated interventions.
4. **Meaning versus surface form:** define a small training-only contrast set (paraphrase, agent/patient reversal, negation, named entity/number changes), including length/position controls. Frozen text encoding and code statistics may characterize the codec; no exact text-derived code decoding/free generation. Freeze hypotheses, annotations and candidate code interpretations before checking development MEG generations. Evaluate lexical recovery separately from meaning, fluency and whole-sentence collapse; SBERT alone cannot establish role/negation preservation.

2026-12-04 execution authorized: user stopped **NCM505shared8ADA+8Qwen+16temporal** and activated AppendixH analysis. GPU9596063 is verifiedCANCELLED; continuation disabled,32completed epochs/e32u44384 and all checkpoints/results retained. Paired NCM501 and contextual-T5 are unchanged. Primary code-analysis checkpoints are exact **NCM471e36/u49932** and **NCM491e39/u54093**, with their actual12+12 and12+12+12 routes. Registered adaptation will hold first3of9MEG-generated levels, resample finer levels with seeds17/29, mix coarse code positions with a within-recording donor, and replace two early codes with paired unedited comparators. Recipient-MEG and learned-absent prefix variants distinguish continuing conditioning; frozen-finer and regenerated-finer responses are separate. No target-code generation, training or protected access. [Execution plan](experiment-plans/appendix_h_contenders_20261204.json); [stop verification](campaign-status/dual_semantic32_qwen_user_stop_20261204/verification.json). CPU9597059 completed0:0 after reusing491original registered schema-view adapter; failed prelaunch9597020 is preserved. Root review passed for diagnostic manifest5ddecf0f9efa25ee3afe5a05d1c640a8d3948d066d6135059a441b61a490c6b9. GPU9597120(471)/9597121(491) are submitted and last observed pending allocation on the originalRTX8000host; no inference/completed plots claimed. Exact parent/control/loss replay and actual training32inference proof precede interventions. A bounded read-only local collector(PID32516) retrieves verified completed reportZIPs; visualQA still requires actual image inspection. [Live execution status](campaign-status/appendix_h_contenders_20261204/status.json).

Priority is a small supported dictionary and code-edit analysis on the strongest retained contenders, layered onto the existing nine-level generation reports. Start with saved codes/generations where available; register a separate bounded diagnostic only if additional model inference is needed. Preserve all rows/controls, weak associations and failed edits. The output should let a reader inspect a code's contexts, uncertainty, before/after sentences and direct versus propagated effects.

The original [NCM Appendix H](https://arxiv.org/html/2610.14162v1) already fixes/mixes/perturbs coarse codes in TinyStories; adapt the idea to **MEG-predicted codes**, without claiming the intervention idea is new. [Codebook Features](https://proceedings.mlr.press/v235/tamkin24a.html) provides related evidence that discrete codes can support behavior-specific analysis, but its trained bottlenecks do not establish interpretability of our codec. These are proposed analyses, not completed findings.

## Before final results are written up

- [ ] Confirm completion and exact checkpoint identities for the remaining authorized recipe comparisons.
- [ ] Freeze recipe shortlist, common selection window, ties/practical-collapse policy and seed/scale matrix.
- [ ] Audit and name the exact intermediate and larger training pools; register compute and storage budgets.
- [ ] Register baseline implementations, including BrainMosaic reconstruction, before fitting.
- [ ] Complete Armeni provenance, exposure, timing and sensor readiness; freeze participant protocol.
- [ ] Assemble all-seed lexical, semantic, collapse, loss and compute tables without combining different metric peaks into a fictional checkpoint.
- [ ] Deliver exact-model full generation/contribution reports and preserve every row/control/negative result.
- [ ] Lock final systems, weights, preprocessing, decoding, metrics and panel roles before separately authorized protected evaluation.

Keep immutable manifests/results intact. Update this file with dated decisions and links to completed receipts; label live progress with the actual observation time. Future jobs retain the hard four-project-GPU-request cap, standard QoS and every-epoch checkpoint retention.


### Appendix H execution-profile correction, 2026-12-04

NCM471 diagnostic9597120 stopped before any intervention after2167GPU seconds. All278rows/all7generation strings replayed exactly;208archived loss fields differed by at most9.5367431640625e-7. The new launcher had used inference_mode, disabled parameter-gradient flags and interop1, whereas the earlier successful frozen471 replay preserved original constructor flags, eval/no_grad and intraop4/interop48. This is an execution setup failure, not a model-performance negative. Strict numeric equality is retained. Manual profile-repair CPU9597221 passed0:0 with7tests and complete original parent/header/cache checks. Root review passed for separate manifest7f33aaffb844e8c0cd9c68120845535f5777eab60e951d506a78c08703fb8619. Original failed artifacts and registered sources stay unchanged. Repair is limited to471;491continues its original baseline replay until its actual outcome is known. The original8h/model budget is cumulative:2167seconds consumed plus at most443minutes reserved=28747seconds. New interventions/results remain unclaimed until the exact replay passes.

### Single ADA16 versus dual ADA8+8, 2026-12-05

Saved-output comparison: [full metrics and source hashes](campaign-status/balanced16_user_stop_20261203/comparison_501_20261205.json). Same seed82, original11092/278 population and32active slots, but different semantic heads, bridges and supervision/calibration: NCM483 has one16-slot ADA branch; NCM501 has two separately supervised8-slot ADA branches. Both have16 temporal output slots derived from8input bins. This is not an isolated token-count experiment or evidence that splitting a vector inherently helps.

Over their common first38completed epochs, best content-v2 shuffle uplift is .012958813 at483e34/u47158 versus .013120932 at501e30/u41610: effectively tied descriptive peaks, not evidence483wins. The corresponding allword uplifts are .028120308 versus .029215341. Best strongest-capability-control margins occur at different checkpoints:483e38/u52706=.009722222;501e27/u37449=.011108176, with top1sentence58/278 at501e27. Do not combine these peaks into a fictional checkpoint or overlook collapse.

NCM501 has now completed40epochs/u55480. Its e39/u54093 wins both its content shuffle uplift(.013499929) and strongest-control margin(.011376433); content matched/shuffled .019033165/.005533236, allword .073174367/.052571654(uplift .020602713). It recovers18content tokens/9types/16hitrows, versus17/11/15 at483e34. Normalized shared-output rows67/278 versus122/278, top5share16.55% versus19.42%, uniqueoutputs226 versus189; however top1sentence is29/278 versus23/278. Raw and case/whitespace-normalized concentrations coincide at these checkpoints. Fewer shared sentences does not imply universally lower concentration or superior lexical recovery. Neither single-seed result establishes a clear recipe winner.483remains stopped after38, not completed40. Its old epoch weights were explicitly pruned; saved outputs remain, and its partial39resume cannot substitute for34/38.

00:13UTC execution check:501full completed0:0;505remains user-stopped with no next request. The now idle shared CPU watchers9597189/9597259 were retired under a guarded receipt without editing scientific state/sources/artifacts. Contextual-T5/NCM508 remains capacity32 optimization (sampledu6250), not full training. Repaired471analysis9597232 is RUNNING in original278/all7control loss replay. Original491analysis9597121FAILED1:0 after2017GPU seconds: all generation strings exact;218loss fields differ by at most4.76837158203125e-7; zero interventions. The existing execution-only profile repair was manually submitted for491as CPU9597266; strict equality and original cumulative8h/model remain binding. No completed AppendixH intervention findings or plots are yet claimed.

00:18:33UTC update: repaired471 passed exact original278/all7generation and all9archived-loss replay; actual AppendixH interventions reached condition2/18. Findings/report/visualQA remain incomplete.491repairCPU9597266 is still auditing provenance; bounded local handoffPID38902 waits CPU0:0, checks its actual manifest against the same22reviewed sources/execution composition and exact491parent/budget, then submits one capped admission and separate read-only collector. It halts on unexpected differences or any failed preflight; it never retries scientific failures. Receipt: `campaign-status/appendix_h_contenders_20261204/execution_profile_repair_491_v1/review_handoff.json`.

### Completed Appendix H diagnostics, 2026-12-05

Both exact contenders completed278rows x18conditions, with exact all7original-generation/all9loss replay. Verified report archives delivered locally under `campaign-status/appendix_h_contenders_20261204/execution_profile_repair_v1/NCM-471/` and `execution_profile_repair_491_v1/NCM-491/`. Both exported PNGs/model inspected and readable; HTML source inspected but browser rendering not reviewed. Immutable report files/hashes remain unchanged; visual-review sidecars adjacent.

The useful mechanistic finding is propagation of early-code edits: editing nominal second-level positions0/3 while freezing finer codes changes38/278 sentences for471 and36/278 for491; regenerating finer levels greedily changes171/278 and225/278. Actual forced-code edits occur in186/278 and229/278 respectively; all no-op rows retained. Frozen readout gains/losses of reference content hits are1/0 and0/0; regenerated readout6/9 and4/7. This is sensitivity evidence, not improved decoding or a dictionary of unique semantic code meanings. Hand-picked471row267 illustrates ran-to-threw correction with finer codes frozen, but regenerated text loses door and gains open. Preserve these mixed outcomes rather than describing edits as uniformly helpful. No new semantic similarity metric was run; fixed-coarse sampling does not establish semantic preservation. Analysis receipt: `campaign-status/appendix_h_contenders_20261204/interpretation_review_20261205.json`.

### Conditioning routes versus code changes, 2026-12-05

Separate exact471e36 route-swap evidence shows both routes strongly affect the first/coarsest code level. Semantic donor swap at level1 changes49.64% of that level’s code choices and drops final content-v2F1by1.0486percentage points; temporal swap changes66.37% and drops0.7485points. At level9, code-choice changes are0.8468%/0.8543% and contentF1drops zero. These are conditional prefix-route sensitivities with matched earlier history frozen and later levels regenerated, not independent neural contributions or percentages of word ownership. Temporal conditioning clearly also affects coarse codes; the clean semantic-coarse/temporal-fine partition is unsupported.

New AppendixH diagnostics only cross code policies with joint recipientMEG versus learned-absent prefix, not semantic-only/temporal-only/ADA-only/Qwen-only route changes. Both models have higher contentF1with MEG prefix present in the two-seed forced-first2level unedited-comparator conditions, but fixed-first3levels gives mixed model-specific results (471absent slightly higher;491present higher). Coarse codes remain MEG-derived even with learned-absent prefix. No causalQwen comparison across seed83/82; no measured semantic-preservation claim. Missing factorial route-by-code intervention should be distinguished from these completed complementary diagnostics. Receipt: `campaign-status/appendix_h_contenders_20261204/conditioning_relation_review_20261205.json`.

### Contextual T5 recipe review, 2026-12-05 10:00UTC

NCM509 is genuinely full training,27completed epochs observed. T5-small frozen encoder contextual token states512dim are compressed into12consecutive relative-token-progress bins (within-bin averaging/L2; overlapping intervals for short sequences), predicted from12chronological sharedMEG frame bins with shared slot-local predictor/adapter. Mean of12position-specific batch contrastive objectives; ADA12 and original temporal12 (from8bins) retained. This is ordered contextual supervision, not exact token retention, word-onset alignment or generation from text-derived teacher embeddings. Contextual slots can encode whole-sentence context.

Over common first27epochs,509e25/u34675 wins its content-v2 shuffle uplift and strongest-capability-control margin: matched/shuffled .019304197/.006688935, uplift .012615262, margin .010254294; allword .078086228/.055253956, uplift .022832272. Correct content21tokens/9types/18hitrows; generated content271types/allword349types. Normalized top1sentence It is very clear10/278,top5share11.151%,top10share15.468%,shared-outputrows71/278,unique231. Qwen491best content shuffle uplift through27 is e27/u37449: .014298172/.004988217, uplift .009309955, strongest margin .007537347; allword .081372626/.053261705 uplift .028110922; correct16tokens/10types/14hitrows; top1 That is very clear28/278,top5share17.626%,top10share21.942%,shared103,unique206. Thus T5 improves content recovery/collapse descriptively at these shuffle-uplift peaks, while allword uplift favorsQwen; do not combine metric peaks or attribute causally to contrastive loss alone. Qwen best primary margin through27 remains distinct e11=.008798156. No completed40comparison yet.

Recommendation (not a new launch): finish existing509through40, select actual checkpoints jointly with collapse/recovered vocabulary and strongest-control endpoint, then proceed to agreed multi-seed recipe comparison. Keep12ADA+12contextualT5+12temporal as candidate; do not launch another slot-count sweep while it is unfinished. If one mechanistic T5control is later authorized, compare current ordered slot targets with pooled T5sentence supervision repeated across the same12slots/head/interface under the same static calibration procedure. That separates ordered-target supervision from teacher choice more directly than another allocation change, but is not a timing-aligned representation or a parameter-free proof of cause. No additional job launched by this review.

### Final allocation comparison authorized and launched, 2026-12-05

User selects8ADA+12orderedcontextualT5+16temporal as the one remaining allocation candidate against50912/12/12. It preserves existing12slot text-target pooling/T5prediction/adapter and8chronologicalMEGinputbins, shifting4outputslots fromADA to mixed temporal; both36total. Parameter counts change with projection widths, so a practical recipe comparison, not a parameter-matched causal ablation. Same original11092/278,seed82,p05,noaux,LRhorizon60000/.1floor,40epochs/u55480, original independently fresh proof/smoke2/capacity4=5000/capacity32=10000/full stages; no deadline-driven gate waiver. Reuse only original frozen text-label cache with full original producer/release/row-order/fileSHA lineage, never fitted NCM509weights. Actual production proof covers new offsets8/20/36, unchanged12slotT5 and target-free generation. All controls, v2/legacy, all9losses, collapse/recovery and everyepoch checkpoint retention remain.

Plan: `experiment-plans/ada8_t5seq12_temp16_execution_20261205.json`; campaign: `campaign-status/ada8_t5seq12_temp16_20261205`. CPUpreflight9598462COMPLETED0:0 with10tests and fulloriginalprovenance;203registered source hashes verified locally. Controller9598468RUNNING. Science IDs/full training await actual GPUproductionproof and original fresh gates. Original509continues (samplee28/u38600). End-of-day is an aspiration; at currentRTX8000throughput, gates plus40full epochs may extend overnight. No additional recipe/seed/control sweep launched.

Launch observation: new GPUproductionproof9598470 is RUNNING onhtc-g011; controller9598468 and successor9598469 verified. No full-training or scientific optimization sample claimed yet.203registered sources match local review. Same-device predecessor capacity gates took1806.52s and21468.80s; full40estimate~10.43h from3383sec/5000updates. End-of-day completion is therefore unlikely absent substantially faster new throughput; user explicitly informed overnight/tomorrow is realistic. Original gates/budgets remain unchanged.

### Coarse versus fine MEG sensitivity, Dec5 saved-output review

User asks how selected code changes at coarse/fine levels relate toMEG. Codebooks remain frozen; selected IDs/conditioning were intervened on. Exact471e36/u49932 all278row evidence grouped descriptively intoL1-3/L4-6/L7-9, weighted by4/6/10,14/20/26,32/40/48code positions. Across separate single-level donor-route swaps, direct code-choice disagreement is semantic16.7806%/3.0156%/1.2410%,temporal19.2266%/1.8345%/1.3249%. These are not simultaneous grouped swaps or additive contributions. Matched earlier generated histories remain fixed, later levels regenerate; shared-encoder conditional prefix-route sensitivity, not anatomical attribution.

Cumulative partial reconstruction correctly recovers content tokens1,5,4,7,10,10,16,16,22 acrossL1..9. Thus strong direct sensitivity is coarse while much lexical realization appears finer; consistent with earlierMEGinfluence propagated through generated history. Partial decodes are outside full-code decoder training conditions and do not date neural information arrival. Fine argmax stability does not exclude logit sensitivity. One selected checkpoint/seed and2exposed recordings; no formal confirmatory test or semantic-coarse/temporal-fine dichotomy. No new inference/fitting/protected access. FigurePNG/SVG, full grouping/cumulativeCSVs, sourceSHA/identity/limits and numericJSON under `campaign-status/coarse_fine_meg_review_20261205/`; renderer `scripts/summarize_coarse_fine_meg_20261205.py`. PNG visually inspected.

### Individual MEG-guided code profiles — explicitly deferred, 2026-12-05

User: yes, we will do it later. Defer the proposed individual-code interpretability diagnostic; no new inference or training is authorized by this agreement. Future plan: identify alternatives whose relative probabilities change under matched versus shuffled/null and separate semantic/temporal conditioning, holding earlier MEG-generated levels fixed; edit one generated code at a time, comparing frozen versus regenerated finer levels; inspect repeated contexts, no-ops, failures and reference hits. Training-text codec associations may support descriptions, but never provide generation inputs or establish unique code meanings. The existing two-code ran-to-threw example does not isolate either code or prove recipient-MEG support. Use exact retained contender weights and register any needed bounded inference later. Current approved training continues unchanged.

### Independent initialization and leakage audit for NCM509 — user Dec5

User explicitly requests assurance that12ADA+12orderedT5+12temporal starts from releasedXSum with freshMEG/task parameters. [Audit report](campaign-status/ncm509_leakage_audit_20261205/index.html), finalJSON underimport_path_repair_v2/result.json. Exact509manifestSHA4862955695c95d31d749f26a62477516bf23e51052d4b1959a146890dc72ea49. Independent read-only CPU9598576COMPLETED0:0 in211seconds;6scoped checks PASSED. FirstCPU9598541 stopped after4data/source checks on missingbrainmagick import path before model construction; its result/logs/source preserved. Additive wrapper restores pinned fresh_conformer_source parent import path, all originalchecks unchanged, explicitly hidesCUDA. No scientific sources, active jobs, optimizer or generation changed; no realMEGsample arrays or protected data read by audit.

Actual509source/parents/originalstage/labelguards passed. Recomputed train11092/dev278 metadata joins:104training versus2development physicalrecordings, zero source-row/canonical-physicalrecording overlap, zero normalizedexact/registeredsubstantialtextoverlap. Current training normalizer provenance/source/hash and exacttrainingrecording identities verified; same means/std fordevelopment. Raw moments were not restreamed in this audit. ActualADAoriginalsentence-vector rows match; oldword-anchor targetarray notused. Upstream pinned exporter sends sentences totext-embedding-ada-002 separately fromwordvectors. T5targets are per-row frozen released512dim encoder contextual states with12ordered bins, supervised labels only; originalproducer/release/currentfilehash/rowlineage passed.

Fresh CPUproduction construction exactly reproduces archived actualGPUproof/calibration initial hashes: encoder393b06d7555a0b6935294e42918ba9879787c98ab0e1625eacb53e91869aae3e,bridge0a4acf0deb74b59eca1c17152d9a15470cf550f464ab2efbe3e089599eaa3e22,decoder3ecf147b2729646628ddca7009dfb7fb2078016aa9756a52d556dbd00e749cea. FreshConformerhash181b8e3aa04573db6facdab229f02b5fd4c834aaf501a6cdcc9acefe345ea05d; frozenVQhash50fc5680ce0fb3c82764d865243a2e509d8f16dd8c051113b16080b5d763d680. SyntheticCPUevaluation leaves all modelparameters/BatchNormbuffers unchanged and restoresRNG/modes. Production development scorefunction contains nooptimizer/backward and is ineval/no_grad; optimizerloader istrainonly. Ownresume requires509manifestSHA; capacity508is onlyagate-marker prerequisite, notweightinitializer. Retained509epoch1/u1387checkpoint scalaridentity matches. Existing actualGPUtargetperturbation generation-invariance proof passed.

Independent public HEADmetadata atimmutable hazyresearch/ncm-checkpoints commitd342ce8aaea58830eef3b8ad473664673e41f692 confirms XSumgeneratorSHAf152f390253de886e46303654f01b9e7a2586e609ba3d6b5e86d5969903b1fd4 andtokenizerSHA1f806ddaf8e023d1933e95efeabcaaf99f795576c0a05045f1a0f9389ab34fa7 matchactualpinnedlocalfiles. This is freshMEG/tasktraining with releasedtextpretraining, notall-randominitialization.278developmentrows are repeatedly exposed forreporting/recipe/checkpointselection, notuntouchedtest. Publictextpretraining exposure toSherlock remainsUNKNOWN forXSum/GPT2/T5/ADA. No blanketguarantee aboutpublishercorpora or independentfinaltestgeneralization. No localtrain/developmentleakage found withincompletedchecks.

### Allocation scope narrowed by user — 2026-12-05

After proposing allADA/T5/temporal token combinations, user explicitly narrows scope: lets just try with the8/12/16, and maybe a12/12/16as well, that is it for now. Interpret in establishedADA/orderedT5/temporal order. Keep existing50912/12/12and5138/12/16through40; add only12/12/16. No seven-recipe permutation sweep, no other total-budget/teacher-target variants, no pooledT5control and no additionalseeds launched. New plan `experiment-plans/ada12_t5seq12_temp16_execution_20261205.json`; campaign `campaign-status/ada12_t5seq12_temp16_20261205`. Same12x512 frozen orderedT5labelcache and8trueMEGtemporal input bins. New40activeprefixslots with boundaries12/24/40, versus36for509/513. Relative509 only temporaloutputallocation12->16; relative513 onlyADAoutputallocation8->12. Outputslotcount and bridgeparameters co-vary, not a parameter-matched ratio experiment or proof of distinct neural signal levels. Actual fresh prefix test preserves509ADA/T5tokens exactly and513temporal16tokens exactly; all10tests passed locally. Original proof/smoke2/capacity4=5000/capacity32=10000/freshfull40 gates and complete original leak guards/controls/loss/retention remain. Existing8/12/16passedcapacity4and moved to512capacity32; original509has30complete development epochs.

Epoch28/u38836review: content-v2matched .022060124/shuffled .009529340/uplift .012530785; strongestcapabilitycontrol circular .010808496, margin .011251628. Allword .082159365/.051936103/uplift .030223262. Correct24tokens/8types/23hitrows; generated304contenttypes/390allwordtypes. Normalizedtop1 That is very clear7/278,top5share7.554%,top10share11.151%,shared51/278,unique247,effectivemodes230.28. Promising recovery/collapse balance, not recordshuffleuplift (old408e25 .015997874 and471e36 .015476710 higher); e25content shuffleuplift .012615262 also slightlyhigher. Do not call absolute lexical recovery excellent or infer neural granularity labels from architecture alone. Saved review `campaign-status/ada_t5_sequence36_20261204/epoch28_review_20261205.json`. No scientific gate/selection change.

Architecture naming clarification:509/513and the new12/12/16arm are NCM generators supervised by a frozen contextualT5teacher; they retain all9NCM VQlevels. They are not the autoregressiveT5decoder models such as479, which have tokenCE and noNCMVQhierarchy. Interpretive reports must use each actualregistered ADA/T5/temporal route layout.

Dec5new12/12/16arm preflight9598649COMPLETED0:0 in105seconds;10tests and original complete provenance passed. All204registered sources verified locally. Controller9598657RUNNING with prequeued successor9598659; proofGPU9598660submitted/released underglobal4cap. Check actualSlurmstate/workerphase before claiming fulltraining. New science IDs awaitactualproof. Current permittedADA/T5allocationlineup only50912/12/12,5138/12/16,and this12/12/16arm.

### User capacity-gate waiver and direct full training — 2026-12-05

User explicitly requests stopping long capacity tests and letting the two newT5recipes run. This supersedes prior mandatory fitted capacity checks for8/12/16and12/12/16only. Stop receipt under `campaign-status/t5_user_skip_capacity_20261205`: running512capacity32GPU9598640and old ownCPUwatchers9598468/9598469/9598657/9598659 stopped; all capacity artifacts preserved asuser-stopped/waived, notPASSED.509full untouched; existing implementationproof retained, no more fittedsmoke/capacity runs. Newadditive controller/worker `scripts/t5_user_skip_capacity_20261205.py` uses original exactfullstage manifests/stableWandB and all original data/model/optimizer/seed/40epoch/retention/controls/loss math. Effective prerequisite waiver is separatelyregistered, no fake gate markers and no capacity-weight promotion. Fresh full initialization from publishedXSum+freshMEG/components retained. Sourceguard removes exactlyone capacity-marker block after fullmanifest/override binding; all other original provenance guards preserved. Full checkpoints/outputs carryexecution-amendmentSHA. Hard4projectGPUrequests inclpending/held, standardQoS and original bounded callback/8hallocation/expiry budgets remain.

Future allocation-run preference from this correction: do not automatically add long5000/10000update capacity training to straightforward recipe variants. Register direct fresh full training after brief implementation/leakage checks. This does not authorize new experiments, revive failed/stopped arms, weaken leakage/protected-data boundaries, or relabel a waived/uncompleted capacity stage asPASSED. Current amendment applies exactly to the two newADA/T5arms; original509continues.

Directfull activationverified: amendmentSHA765cf150ff3535367ec02723a33938579e60936b4aee0e7ee637b9cf6fa6eaf7, CPUregister9598690passed3boundarychecks. Newcontrollers9598693/9598694withprequeued9598696/9598695. Capacity512GPU9598640CANCELLED byuser after8m12s; neverPASSED. Actualfreshfull513manifestbccd5a43295e255157fb56b7ebdbd21d1537c86227b56524a0e5c39e85ee977c/GPU9598707and517manifest65e5b8f6690e0b1d74a40532a0ad014cce90327e2d35ea2e41deb76f01ffde48/GPU9598706RUNNING, bothruntime.start_update0.517optimizeru50/e1verifiedwithnonzeroconformer/bridge/decodergradients;513WandBactiveandstartupcomplete,firstsamplepending. Effectiveexecution sidecars and fullruntime/output/checkpoint annotationbindamendmentSHA; no capacitystatepromoted. Original509unchanged. Usewaiver verify_full for513/517full provenance, do not requirefabricatedcapacitypass. Actualoptimizerverification/verifiedprogress underwaivercampaign.

11:12:52UTC finalverification: both directfull runs actually optimizing fromfreshstart0, notjustallocated.513u150/e1, gradientsconformer9.5492/bridge.2118/decoder2.2445;517u200/e1, gradients6.5165/.1521/2.2023. Bothruntime/checkpointexecution-amendmentSHA765cf150ff3535367ec02723a33938579e60936b4aee0e7ee637b9cf6fa6eaf7. Earlier firstsamplepending labels superseded. Actualreceipt and verified_progress retained undercapacitywaivercampaign. No furthercapacitystages queued; original509fullcontinues.

### Varsity freeze and fresh seed comparison — user5December2026

The user closes exploratory recipe trials and authorizes a new W&B project with three seeds per varsity recipe before choosing the final recipe. [Saved-output report](campaign-status/varsity_freeze_20261205/index.html), [evidence](campaign-status/varsity_freeze_20261205/report.json), [prospective execution/selection plan](experiment-plans/varsity_20261205.json). Proposed frozen lineup: ADA12+temporal12 (471/408/467), ADA12+Qwen12+temporal12 (491), and ADA8+ordered contextualT5seq12+temporal16 (513). Fresh paired seeds84/85/86 distinguish new replication from exposed exploratory82/83 histories. Every new full run starts independently from releasedXSum/VQ and freshMEG/task components, after brief actual train32four-update/reload proof; no repeated long fitted capacity trials or fitted-weight promotion. Original stopped509 remains stopped;513/517 continue unchanged.

513e26/u36062:23 correct content tokens/13types/19hitrows; v2M/S .021132418/.009175597, shuffleuplift+.011956821, strongestcontrol mean_prediction .014340216, margin+.006792202. AllwordM/S .080450209/.050823813, uplift+.029626396. Most repeated normalized sentence13/278;top10share14.388%,shared64/278. e29 has stronger margin+.012960181 with19tokens/13types/15rows; e36 ties23tokens with12types/20rows and margin+.011633191. These are distinct descriptive checkpoints, not one combined winner. Report retains every saved epoch/control, matched complete1..36budget comparison, zero-hit/fuzzy notes and counterexamples. 517 is preserved as the alternate allocation, not silently dropped or stopped.

New project BrainNCM_Varsity_20261205; planned9cells ×40epochs/u55480, original60000cosinehorizon/.1floor. Freeze v2 strongest-capability-control/common-three-evaluation-window recipe selection using all3seed means and spread; retain practical lexical/collapse screen and NO_STABLE_DEVELOPMENT_CANDIDATE outcome. Fixed36/38/40endpoint companion and all descriptive peaks remain separate. No protected evaluation authorized. All epochs retained, bounded controllers, global4projectGPUrequest cap includingpending/held, standardQoS. Storage admission reserves complete per-cell histories and32GiBfloor;9cells exceed current~153GiBfree shared quota. Home also lacks quota despite large filesystem free space. Excess cells explicitly WAITING_STORAGE; no deletions authorized. Actual registration/admission/proof/optimizer status must come from campaign receipts, not this plan.

After seed-level recipe selection, freeze finalists and register the larger-data scaling design, including segmentation/schedule/compute companions and actual audited row counts. Do not infer a scaling law from two confounded data points. Retain479autoregressiveT5as existing descriptive reference; defer a fresh matched3seed T5decoder benchmark until the winning conditioning interface is fixed. ContextualT5 supervision in513 is an NCM generator and does not replace that decoder reference. No new scaling/Armeni/T5decoder fitting is launched by this varsity registration.

User confirms the exact3recipe/3freshseed lineup and authorizes a fully reserved first wave. Explicit cleanup clarification: delete only old snapshots belowepoch20; preserve contenders/resumes/newvarsity. CPU registration9601757COMPLETED0:0 after128seconds, with original full provenance and6boundarytests;236actualregisteredsourcehashes and9manifestidentities verified locally. FailedCPU9601726/source/logs preserved; only known491validation-viewcomponentorderadapter changed. New science IDs:518/519/520seed84,521/522/523seed85,524/525/526seed86 inADA12+temporal12 /ADA12+Qwen12+temporal12 /ADA8+T5seq12+temporal16 order. Source-reviewed originalregistration, rootreview andW&Bcreationreceipt undercampaign-status/varsity_20261205. Results commit00ee990.

Bounded cleanup removed134old1..19epochmodels (49.133855GiBfilebytes; actualfree195.089GiBatcompletion). Allmetadata/outputs/contenders/resumes/newvarsity and38earlyepochfiles of stillactive513/517 preserved. Deferredcleanup is allowed only after originalfull40result/manifest/controllerterminal checks pass. Execution-onlyreservationaccounting stopsreserving unspentfuturehistoryonceacelliscomplete/stopped; existingbytes remainchargedbyactualfilesystemfree.32GiBfloor/global4GPUcap unchanged. Latercells mayWAIT_STORAGE; neitherstatementsaboutregisteredcells nor aGPUallocationproveoptimization. Exactreceipts andboundedread-onlymetadata livecollector authoritative.

Manual first-wave proof preparation repair: ownproofjobs9601899/9601900 cancelled at98/99seconds with empty proof workdirs/no actual-production or optimizer samples; ownCPU9601862/9601863 stopped. Zero-update initialprepare usedfullrole and couldloadunuseddevelopmentteacherlabels. Newadditive exact-sitecopy uses technical_training32, preserving actualproduction4updates/reload/math/manifest/seed/budgets. Original sources and stopped attempts retained; no passing proof borrowed. Repairamendmenta10c768232376d8f121e3454221d4bdab23cef4012c3d6ed96dfe509b3a1f724,5sourcesrootreviewed,2boundarytestslocal+remote. NewCPU9601916; use actual phase/proof/full sample for progress. All5nominated retainedweightsverified against original fullfileSHAs aftercleanup; no modelarraysdownloaded.

Firsttwofreshseed84productionproofs passed:9601961(ADA12+temporal12,281sec),9601962(ADA12+Qwen12+temporal12,310sec),4actualupdates/2+2resume/all7generation/all9lossreloadexact; no helddevelopmentMEG/protectedload. Full518GPU9601971RUNNINGstartup;519GPU9602042PENDING. Snapshot/source-phase and actualfullsample required before optimizerprogressclaims. Staticcalibrationexecutionamendmenteca7b1705da2765e160cb0f0f1245269a1d6e9d487fffd0f684d148a34cb49b5 binds successfulproof/calSHA/coefficients beforedualfull; eachownresume/epochmodel carriesstaticbindingSHA; unchangednumericalproductionbody/calibrationrule. OwnCPUadmissionhandoffonly; noGPUworkerinterrupted. CurrentCPU9602038. Sixcellsreserved,3seed86WAIT_STORAGE; everyadmittedhistoryretained and32GiBfloor preserved. Boundedlivecollector/verified_launch.json authoritative. Full248-pathsourceclosure archived andrequirednonvendor dependencies committed for reproducibility.

### Original T5 trial runs stopped — user5December2026

User authorizes stopping the current original exploratory runs after starting varsity replication. Original513/517GPU9600357/9600356 and ownCPU9601635/9601636/9602172/9602173 verifiedCANCELLED; continuationdisabled in bothstates (BLOCKED/USER_REQUESTED_STOP, STOPPED_BY_USER,next_requestNone). [Verified stop receipt](campaign-status/exploratory_t5_user_stop_20261205/receipt.json). Shared scheduling lock wasbusy; owncontroller/GPUcancellation receipts precede guarded stateclosure. No varsity worker interrupted; newT5seed84proof9602192 andADA12+temporal12seed85proof9602193 tookfreedslots within4requestcap. Allsavedweights/results/resumespreserved;no deletionsfromthisstop. Original509remainsstopped.

513savedgenerationpanels through40/u55480;517through39/u54093, with epoch40modelweights present forboth. Neitherhas finalresult.json/epoch40lossreceipt; bothfullresumes u55000/e40/cursor7256withfulloptimizer/scheduler/RNG. Recorduser-stoppedterminalreportingwithoutcallingCOMPLETED_FIXED40orfailedscience. Earlierreport’sfrozen1..36comparison andnominations remainvalid; later savedoutputs are preserved separately. No originalcontinuation/restart authorization. Existingdeferredcleanup/accountingthatrequiresoldfull40completionmustnotbe satisfiedbyrevivingthem.

### NCM513 epoch40 corroborated — 5December2026

[Fast saved-text report](campaign-status/ncm513_e40_fast_review_20261205/index.html), [SVG](campaign-status/ncm513_e40_fast_review_20261205/comparison.svg), [nomination](experiment-manifests/varsity_development_20261205_ncm513_e40_addendum.json). All40epochs nowavailable for513: e40/u55480 winsitsmatchedcontent-v2F1(.024251228),shuffleuplift/strongest-controlmargin(+.015320890),24correcttokens/14types;21hitrowstiee32. AllwordM/S .081450803/.059631478,uplift+.021819325,notitsallwordpeak. Mostrepeatedsentence9/278,top10share10.072%,shared38/278,255uniqueoutputs. StrongestmatchedcontentF1/controlmarginamong12reviewedruns’availableepochs<=40;408e25stillhighercontentshuffleuplift(.015997874),471e36also(.015476710),479e34moretokens26and384e38has25;509e28ties24and23hitrows. Preserveunequalbudgets/seeds/exposeddevelopmentcaveats;notaglobalseed-meanrecipeverdict. Adopt40asthisrecipe’sdescriptivelexicalrepresentative,retaining26/29/36. Newvarsityrecipe/seeds/selectionpolicyunchanged.

79savedpanels rescored(51340+51739),all278row/reference/orderidentityandall7controlschecked;v2/legacyreplay1e-12andindependente40allwordreplay1e-12. PNGvisuallyinspected;HTMLsource/allrowschecked,notbrowserlayout. All278pairs retained;2weakzero-hitconceptlinkcardspluswakingandlexical-negationcounterexamplesarequalitativeposthoc,neversemanticratesorlexicalcredit. No inference/training/protectedaccess/restart. Originale40weights/generationspresent;terminalresult/e40lossremainedunfinishedatuserstop,so noreplayedlossorcompletedterminalgateclaim.

### NCM513 e40 semantic/structure follow-up — 5December2026

[Exact saved-text report](campaign-status/ncm513_e40_semantics_20261205/index.html), [semantic results](campaign-status/ncm513_e40_semantics_20261205/result.json), [structure definitions/all checkpoints](campaign-status/ncm513_e40_semantics_20261205/structure.json). All278x7pairs, offlineCPU, same hash-pinned MiniLM/RoBERTa17/noIDF/rawF1; archived4-row replays passed2e-6. InitialdefaultPythonNumPy2 ABI failure retained; manualreturn to prior semantic environmentNumPy1.26.4, unchanged sources/assets/method. No model generation/training/MEG/protected/externalAPI.

WER102.5949% vs shuffled117.1572% (14.5624percentagepoints lower). SBERT matched/shuffled .142964417/.127409389, uplift+.015555028, descriptivepaired95CI[-.001458047,+.032842933]; strongest duration margin+.013227084,CIcrosses0. BERTScore .829618761/.825190042, uplift+.004428719,CI[+.001918195,+.006999007]; strongest duration margin+.003112289,CI[+.000886662,+.005439883]. SBERT exact within-recording same-output random-pairing surplus+.018984013. On257zero-content-v2-hitrows,SBERTshuffleuplift-.001114694 andBERT+.003430925. Lexical representative does not establish robust semantic superiority; retained exposed-development/selection/correlated-row caveats, freshvarsityselectionunchanged.

Easy structural diagnostics: adjacentwordrepeatrows513119/278(42.8%),471e3692(33.1%),491e39115(41.4%); repeatedtrigramrows1/5/9. Different failure dimensions give mixed results. These are degeneration proxies, not grammarerrorrates; some repetition is grammatical. Matched/shuffled share outputmultiset and therefore grammar/repetition distributions. Keep these alongside semantic alignment; propose separate frozen blinded wellformed/fragment/malformed rubric for directgrammaticality, notcomputed. Autoregressive479e34differentgenerator,33adjacent/50trigramrows. Preserve all1112structurecomparisonrows, all1946semanticpairs and allcontrols. Existing qualitative fuzzy spans/counterexamples linked, never counted as lexical hits or semantic rate. HTMLsourcechecked; browserlayoutnotinspected.

### Frozen NCM513 e40 route sensitivity authorized — 6December2026

User requests contribution plots for exact513e40/u55480 after reviewing lexical/semantic results. [Execution plan](experiment-plans/ncm513_e40_contributions_20261206.json), [status/report destination](campaign-status/ncm513_e40_contributions_20261206/index.html). One frozen inference attempt, all278rows/all9 cumulative reconstructions; true8ADA/12ordered-contextualT5/16temporal routes, three whole-route swaps plus four routes x nine level swaps,39conditions/row. Same-recording original shuffled donors, original MEG-generated earlier codes retained, later levels greedy; all code changes/no-ops/lost/gained hits and controls retained. Conditional shared-encoder route sensitivity, not independent neural attribution or percentages of word ownership. T5 remains supervised contextual guidance, NCM remains generator. Varsity unaffected; original513 training stays stopped.

Seven boundary tests passed locally and on ARC. CPU9602634 COMPLETED0:0/415seconds, original effective user-waiver lineage/header/cache/exact retained weights passed. Root review matched219local project files plus one previously reviewed external loader; manifestSHAa6a7c933c3ac98d2f0d26fda35483adc1bec54221f6b2a8cd482ed3012467df1. CPUstart9602655 submitted, read-only collectorPID11225active48h/poll60; no diagnostic GPU admission/inference or plots yet claimed.219root sources archived. Bounded2h local handoff awaits exact CPU COMPLETED0:0 and checks every registered local source plus prior-reviewed external loader before root review and allocated CPU start. One8h RTX8000/4CPU48GiB standardQoS attempt under hard4projectGPUrequest cap inclheld/pending; controller waits for a free slot, max48one-hour watchers/3dayexpiry. No preemption, extra fitting or automatic scientific retry. Original eval+no_grad/constructor flags/intraop4/interop48; actualtrain32 native/scheduled/all7/all9loss/reload proof before all278 archived7generation replay and new interventions. Historical e40 eval loss absent: newly measured nine-level losses/objective must reload exactly and remain labelled new. Original complete epoch40 training means found, separate from newly measured evaluation and unavailable final terminal receipt.

Renderer prepares sentence/word generation contribution PNG/SVG first, all-row ranked HTML, complete intervention/code tables and ZIP. Read-only48h collector starts after actual source review, checks completed manifest-bound ZIP/all278x36level interventions/file hashes, no model/MEG arrays or scheduler writes. Qualitative fuzzy examples/counterexamples remain posthoc, never metrics/lexical credit. Current state must come from actual handoff/root-review/CPU/GPU/phase/delivery receipts; visual QA is pending until actual PNG inspection.

### NCM513 e40 route sensitivity completed — 6December2026

[Reviewed generation plots/report](campaign-status/ncm513_e40_contributions_20261206/index.html), [independent interpretation and QA](campaign-status/ncm513_e40_contributions_20261206/interpretation_review.json). GPU9603697 COMPLETED0:0/4796seconds; actual train32/native/scheduled/all7/all9loss/reload and all278/all7 archived generation replay passed. All278x39 conditions complete;10008level interventions independently checked for gained/lost hit arithmetic, code changes/earlier history and text-change flags. Newly measured all9 losses/objective exactreload passed; no historical e40 loss/replay or completed original terminal gate claim.

Whole-route donor swaps changed91/278ADA,97/278contextualT5,278/278temporal and278/278joint sentences; lost/gained reference hits3/1,2/1,23/11,23/10. At L1only, changed27/42/274/275 and lost1/1/18/18. Temporal sensitivity dominates this intervention protocol; donor prefix relativeL2 also larger (.938 vs .264ADA/.341T5), active slot counts differ and encoder shared. No independent attribution, semantic word ownership or global ADA/T5 irrelevance conclusion. All rows/controls/zero hits/no-ops/code choices retained, including qualitative weak fuzzy examples and counterexample, not fuzzy metrics.

OriginalZIP preserved; presentation-only footer/L9 overlap repair rerendered25 reconstruction figures from unchanged results in reviewed_report. Actual summary/row130word and rows130/193nine-level PNGs inspected/readable; HTMLsource checked, browserlayout not inspected. Original and reviewed ZIP SHA identities in interpretation_review.json. No additional inference or training, no protected access; do not rerun completed diagnostics.

### Finish varsity before optional weighting study — user6December2026

User proposes recipe selection first, then optional loss-weight tuning. Keep current nine runs/coefficients and frozen three-seed common-window/control/collapse selection unchanged; no new weight arms launched or authorized here. [Saved-scalar review and plots](campaign-status/varsity_review_20261206/index.html), [snapshot](campaign-status/varsity_review_20261206/snapshot.json), observed11:50:37UTC. Four completed40 (allseed84recipes plusADAseed85);Qwenseed85at17,T5seed85at9,ADAseed86at3,remainingtwo86WAITING_STORAGE. Fixed40seed84 strongest-control margins ADA−.004062724,Qwen−.007092638,T5+.002043407;ADAseed85+.005351370. These endpoints are descriptive, not registered recipe ranking or seed-mean evidence.

Clean development code CE flattens late while clean training32 probe CE keeps falling. Contrastive training losses fall while development improves early then worsens: T5seed84 secondarydev1.7145e10→1.8324e40 while training1.4343→.9674. Batch composition/train-eval modes differ for contrastive, so track within-development trends and clean code eval separately. Raw loss magnitude does not identify gradient influence; original unfitted gradient calibration does not guarantee late balance. Proposed later development study: small prespecified global semantic multiplier while teacher balance fixed; separate ADA/secondary balance if a dual recipe wins. Reconfirm generation/control/collapse and seed consistency, retaining no-stable-candidate outcome. Treat weighting as additional exposed-development selection, keep protected evaluation closed, and freeze before subsequent data scaling. No launch authorization from this planning discussion. Scientific PNG visually inspected/readable; HTMLsource checked, browserlayoutnotinspected.

### Frozen e40 temporal-order test authorized — user6December2026

User explicitly says yes do this to the working-model temporal-order diagnostic. [Plan](experiment-plans/ncm513_e40_temporal_order_20261206.json), [status/report destination](campaign-status/ncm513_e40_temporal_order_20261206/index.html). Exact NCM513e40/u55480/seed82, no training or weighting changes, original513 stays stopped and varsity untouched. Reorder8chronological contextual MEG bins (8x192) before their dense bridge;16output temporal slots mix all8 and are not individual timestamps. ADA/T5 predictions and first20prefix slots/masks/padding fixed exactly.

Ten conditions/all278rows: original, identity, permutation+inverse restoration, reversal, three fixed permutations, middle adjacent-pair swap, all adjacent-pair swaps, original within-recording duration-near temporal donor. Within-row permutations preserve bin-vector multiset and actual input duration; donor condition retains exact row/donor durations and preserves recipient semantic branches. Identity/restoration must reproduce codes/all9texts/CE exactly. All rows/controls/no-ops/gains/losses retained. Primary recovery/content-v2 and clean nine-level code CE; changed output/code choices alone is not information-loss evidence. Offline localCPU pinned SBERT/RoBERTa BERTScore companion follows verified GPU delivery, with original seven controls fixed and scorer replays/noops. Three permutations fixed before outcomes, no best-permutation selection; paired-row20k/seed82 intervals descriptive for correlated exposed278rows/two recordings.

Ten local andtenARC boundary tests passed; CPUpreflight9605004 COMPLETED0:0/424seconds, original effective-waiver/source/header/cache/exact weights and previous frozen-evaluation reference audits passed. Root review matched221project sources plus one external loader and exact composed worker; manifestSHA636e7ca7c4c3aa3c3da80c9aa1a6e6b477ea4a65d2d251892f67db6199e2b2d9. CPUstart9605026 submitted, collectorPID23511 active72h/poll60; no GPU admission/inference or completed order result yet claimed. Actual startup/phase/proof/delivery receipts remain authoritative. Original training32/native/scheduled/all7/all9loss/reload proof plus new transform-isolation proof before all278/all7 archived generation replay and new conditions. All9 losses/objective must exactly reload and match prior frozen e40 diagnostic reference, whose hash is pinned; never mislabel it original historical training loss. Same nativeRTX8000/eval+no_grad/constructor flags/intraop4/interop48; one8h/4CPU48GiB standardQoS attempt, hard4projectGPUrequests includingheld/pending,48boundedone-hour CPUwatchers/3dayexpiry, no automatic failed-science retry. Bounded local2h handoff waits for actual completedCPU then verifies all source hashes and composed worker before starting. Read-only72h collector downloads verified metadata/reportZIP only, then one separately registered offlineCPU semantic stage, no model/MEG arrays or external APIs. Visual QA pending actual plots. No GPU inference or completed temporal-order result yet claimed.

Interpretation: conditional dependence of a fixed model on organized contextual temporal features. Permutations are invertible and can produce unfamiliar combinations; degradation does not establish formal information destruction, independent neural attribution, word ownership, or local brain-time alignment. Conversely, weak effects may reflect pooled/global/contextual redundancy and do not prove absence of temporal neural information. Existing fuzzy baseline cards/counterexample remain qualitative/posthoc, never an aggregate metric or lexical credit. Protected evaluation and varsity recipe selection remain unchanged.

### Preferred T5 report and fresh scaling preparation — 7 December 2026

The user adopts **ADA8 + ordered contextual T5seq12 + temporal16, p05, noaux** for scaling. The frozen varsity decision remains `NO_STABLE_DEVELOPMENT_CANDIDATE`; adoption does not turn the failed common-window retention screen into a pass. All nine fresh varsity runs completed 40 epochs. [Full T5 report](campaign-status/t5_varsity_full_report_20261207/index.html) retains all four selected checkpoints, 278 rows and seven controls, exact hit words/generations, WER, frozen SBERT/BERTScore, losses, fuzzy examples and semantic counterexamples. Three fresh lexical peaks: seed84/e31 .022106357; seed85/e32 .022514406; seed86/e28 .022187525. SBERT shuffle uplifts +.027180/+.021265/+.025523; BERTScore +.003631/+.004382/+.004148; WER ~103%. Seed82/e40 remains exploratory. All saved lexical/secondary metrics and scorer probes replayed; prior e40 semantic scores replay across all 278×7. Three PNGs visually inspected; HTML links checked, browser layout not inspected. No new generation/protected evaluation. Exact-length Gaussian evaluation remains deferred, without results.

[Scaling execution plan](experiment-plans/t5_scaling_execution_20261207.json): fresh nested 11,092/22,184/33,276 training spans from the same 104 recordings, shared duration profile and 0.5s tail; assigned 1,027 development spans remain identical across scales. Trusted text-only custodian clearance excluded 48 candidate training-span IDs and versioned/rebuilt the full cohorts before fitting; selected old cohorts had 9/16/25 affected spans. No protected signal/model access or new protected segmentation. Exact common 0.25s-bin histogram, ~8.94% total-variation drift from the original 11k. The first pass uses paired seed84; **fresh 11k review precedes any 22k/33k GPU training**. All 40 epochs and exact own resumes are retained. Epoch-scaled cosine horizons 60k/120k/180k and full updates 55,480/110,920/166,400 are explicit; the common 55,480-update ceiling uses nearby actual complete checkpoints, not exact matched compute.

New W&B project: [BrainNCM_T5_Scaling_20261207](https://wandb.ai/giladland-university-of-oxford/BrainNCM_T5_Scaling_20261207). Lower-priority seed84 comparison retains the original 11,092/278 segmentation and exact 8+12+16 architecture, replacing primary ADA labels with whole-sentence contextual T5 mean states (exclude padding/specials, then L2). A fixed isometric `concat(v,v,v)/sqrt(3)` lift from intrinsic 512 to model width 1536 preserves norms/inner products and parameter count; no fitted projection. Hold paired NCM520 semantic coefficients fixed, without claiming a newly equalized gradient budget. Ordered T5 labels remain; labels never condition generation. No fitted/proof weights initialize either new full run.

User explicitly approved deleting the proposed 165 completed-varsity epoch1–19 snapshots (~69.23 GiB); cleanup completed with all selected lexical/control checkpoints, epochs20+, and resumes preserved. New runs retain all40. ARC free space subsequently ~116 GiB. CPU-only label/data preparation **9612982 is RUNNING**, source-bound registration `24177eb143ba785903477b2f196fc736ba981e5ea44776699ecd6569d63c39ac`; canonical/clock/tokenizer audit passed (34,303 selected train/dev rows, no truncation). T5 label production is ongoing. No new GPU training/proof has yet been admitted. Training entry boundary tests are queued as CPU9613051; local partial checks passed, two full imports require ARC's production dependencies absent from the local semantic environment. Actual data READY, tests, source/root review and production four-update/all7/all9loss/reload proof precede independent fresh full training. No repeated long capacity trial or fabricated capacity-pass marker. Current receipts, rather than this dated observation, determine later progress.

Preparation update, 7 December 11:39 UTC: CPU9612982 completed0:0 in21m55s. All three datasets and pooled native labels are genuinely READY (data/labels only). ADA producer reused12,851 trusted cached texts and embedded21,402 eligible new texts; no MEG/participant metadata or protected text transmitted. CPU9613072 subsequently started and all six final entry tests passed, including exact original278 scorer equality; full registration/provenance audit was still running at this observation. A bounded local handoff waits for its exact COMPLETED0:0, checks every registered source and both production/proof compositions against local files, then submits only this campaign's CPU controller. A48h metadata-only collector records progress; no scientific retry or larger-scale training is delegated to these monitors. Initial11k/lower-arm training remains subject to actual production proof and full-history reservation. Epoch-aligned data scaling also increases compute; the near-matched-update comparison is supplementary and has a different relative cosine phase, so it is not an isolated data-only causal estimate.

Launch registration update, 7 December 11:47 UTC: CPU9613072 COMPLETED0:0/4m12s, all6tests and all dataset/normalization/source guards passed. Actual registered IDs: **NCM527 fresh11k**, NCM52822k and NCM52933k (both USER_REVIEW_DEFERRED), **NCM530 original11k global-T5 replacement**; paired seed84. Root review matched all245local sources and exact278/1027 production/proof compositions for registrationSHA `6a0021bb536ee18335ba015cecc586b029f60382eff6afe0a1b0295644eeef25`. Local handoff v1 missed the repository import path before remote review or admission; original error retained. A single manual import-path wrapper in `local_import_path_repair_v2` completed the unchanged full source review and submitted CPUcontroller9613147. No scientific source, manifest, data, equality guard, threshold or proof changed, and no scientific attempt was retried. Actual GPU admission/full optimizer progress remains to be observed in training_state/runtime receipts; do not infer it from the queued controller. Two initial cells each require24.83GiB full-history reserve plus32GiB shared floor; current free~113GiB. Every new epoch remains protected from cleanup.

Actual GPU admission update, 7 December 11:51 UTC: controller9613147 RUNNING, with bounded successor9613164. **GPU9613165(NCM527 proof)** and **9613166(NCM530 proof, nice10000)** admitted/released after verified held-resource guards, with two project GPU requests and ~49.66GiB combined full-history reservation. Actual node inventory confirms htc-g011 has four RTX8000 GPUs. Both were last observed PENDING(Priority); no implementation proof pass or full optimizer progress claimed yet. Controller will submit independently fresh full40 only after each original actual4update/all7/all9loss/exactreload proof passes. [Live local status](campaign-status/t5_scaling_20261207/index.html) refreshes from the48h read-only metadata collector (PID68913); scientific manifests/worker unchanged. Complete admission receipt `verified_initial_admission.json`. No22k/33k training admitted and no protected model evaluation.

### Clear ADA / contextual T5 / temporal contribution figures — 7 December 2026

User asks for better visible contribution plots from recent models. [New comparison report](campaign-status/t5_route_comparison_20261207/index.html), also embedded directly in the [full T5 report](campaign-status/t5_varsity_full_report_20261207/index.html). Saved-output-only replot of the completed verified **NCM513 seed82/e40/u55480** diagnostic; no new inference, fitting, scheduler mutation or protected access. This does **not** imply fresh varsity84–86 contribution analyses have run. Original scientific result/ZIP preserved; source result SHA rechecked against independent interpretation review.

Four PNG/SVG figure pairs: all278 lexical/output-change/lost-gained overview; all21 exact-hit rows' word survival; signed all278 F1 effects at each of9single-intervention code levels, including improving/weak cells; posthoc sentence examples130/257/193/7. Every278×4whole-route pair retained in CSV/HTML, including zero-hit/no-op/gained-hit cases and both recording slices. Baseline content-v2F1 .024251228; swapped ADA .022948424 (91outputs changed,3hits lost/1gained), contextualT5 .023691237 (97,2/1), temporal .009794402 (278,23/11), joint/shuffled .008930338 (278,23/10). Exact hit arithmetic matches reviewed original. Row130 bothADA/T5lose “cried”; row257ADA loses “man” whileT5retains it; row193temporal loses “end/chapter”. Row7gains “woman” but old→young and incoherence counterexample retained. Weak money/wealth association at zero-hit119 and waking failure185 remain qualitative/posthoc, no fuzzy aggregate/added lexical hits.

Interpret as conditional prefix-route sensitivity. Shared encoder means ADA/T5 teaching also changes temporal features; these swaps do not measure independent teacher-training benefit or word ownership. Prefix perturbation sizes differ (~.264/.341/.938relativeL2), as do8/12/16slot allocations. No causal/additive percentage decomposition. All4PNGs inspected; overlap in overview legend/labels repaired, word-cell contrast improved, gained hits labelled neutrally; HTML links checked, browser layout not inspected. Original full-report numeric summary and7,784-rowCSV remain byte-identical. Verification and plot hashes adjacent; renderer `scripts/plot_t5_route_comparison_20261207.py`.

Queue observation, 7 December 13:48 UTC: user sees an empty scaling W&B project. Live SDK confirms project exists with0runs. Both initial GPUproofs9613165/9613166 remain PENDING(Priority), with no optimizer progress or GPU worker execution. All four RTX8000 GPUs on the pinned native nodehtc-g011 are allocated to other work; current allocations have scheduled EndTime15:40:31UTC, not a guaranteed start for our jobs. CPU prep/registration and source review have passed, controller/collector remain healthy, storage is reserved. Technical proof intentionally uses NullRun; a real W&B run initializes only in independently fresh full training after proof. Read-only diagnosis in `campaign-status/t5_scaling_20261207/queue_diagnosis_20261207_1348.json`; no scheduler/source/scientific changes.

### MEG spectral properties and ADA / contextual T5 / temporal routes — 7 December 2026

User requests spectral correlations and how to intervene on MEG to distinguish the three prefix groups. [First actual CPU-only association report](campaign-status/t5_meg_spectral_associations_20261207/index.html), [fixed exploratory analysis and proposed intervention design](experiment-plans/t5_meg_spectral_associations_20261207.json). Reused the original verified278 model-independent input-property rows from completed471 analysis, joined to completed513seed82/e40 route interventions. Both parents bind exact NCM261 READY/role signals+metadata hashes; identical loader and complete headers except host-local st_dev; canonical paths/inodes/sizes/mtimes and all row/group identities agree. Original sources/results remain immutable. No new raw MEG/model arrays, fitting, inference, scheduler/W&B changes or protected access.

Fixed before computing the new cross-association: 4relative Welch band powers(4–8,8–13,13–30,30–45Hz) ×3routes =12primary tests. Outcome is whole-route-swap generated-code flip fraction, a continuous conditional sensitivity proxy, **not semantic accuracy or individual token activation**. Within-recording partial rank coefficients adjusted for valid duration, standardized RMS, whitespace reference word count and acquisition position; separate post-model donor-L2 adjustment is descriptive only. Exact55×223shift orbit excluding joint identity(12,264nullpairs), nominal BH across12;2,000paired moving-block bootstraps per pair. Other14input properties×3and sparse lexical-drop companions have coefficients only. No selection of bands/conditions from outcomes; both existing input/outcome datasets had already been collected, so no confirmatory preregistration claim.

Result: small primary coefficients, maxabsolute r~.119; **0/12 nominal BH q<.05, minimum q~.420**.13–30Hz temporal r+.1185, interval[-.0136,+.2536], nominalp.0444/q.4197;30–45Hz ADA+.0934/T5+.1068/temporal+.0912. Temporal30–45Hz pooled bootstrap interval excludes0but the smaller recording reverses direction and shiftp~.142; retain all disagreement/weak outcomes. No clear spectral/route separation established. Ratios compositional, model inputs standardized/clipped, only2recordings/1selected exposed checkpoint; nuisance adjustment and approximate shift null do not establish physiological specificity or formal FDR/generalization. All54property-route coefficients/278derived row pairs retained. Two PNG/SVG pairs visually inspected; fixed±.5correlation color scale avoids stretching weak effects. Numeric results/rows/CSV byte-identical after presentation-only review. Four meaningful method/boundary tests passed; all12tests have all278rows/fullnullgrid/2,000valid bootstrap draws. HTML links checked, browser layout not inspected.

Proposed stronger intervention, **not launched**: fixed band notches versus per-channel mean/AC-RMS matched gain shams, exact valid lengths/padding/tail, FFT roundtrip no-op and sensor-shared phase randomization. Re-encode altered input, measure per-slot direction/prefix changes, then inject only alteredADA, only alteredT5, only alteredtemporal prefix while retaining the other native routes; compare hybrids and fully altered input on codes/free-generation lexical recovery. This tests which model route transmits a frequency intervention effect, without assuming frequency bands identify semantic systems. Semantic predictions are unit normalized, so their norms are unsuitable semantic-strength readouts. Shared Fourier phase preserves full-crop magnitudes/cross-spectra before rounding; local Welch power can change. Any later GPU phase requires its own original native baseline/reload/input/sham/provenance guards and stays lower priority than scaling. No training or new decoder baseline inferred from this request.

### User requests active GPU-shortage handling for scaling — 7 December 2026

User explicitly asks to ensure scaling starts and be creative about GPU shortage. Inspected actual GRES allocations, partition policies and scheduler estimates. Idle native development-node GPUs have a10-minute limit; previous successful implementation proofs took up to13m21s, so did not risk that queue. L40S48GiB alternative was implemented and CPUregistered9614002COMPLETED0:0 with4boundary tests, but **not activated/no GPUsubmitted/no primarycancelled**: scheduler dry-run forecasts next-day~11:40 despite apparent unused cards. Scientific source/manifests remain immutable. Prepared alternative ledger `gpu_fallback_v1/activation_status.json`; this is not a L40S scientific result or proof pass.

Activated **pending-only native backfill amendment** instead: `scripts/route_t5_pending_jobs_20261207.py`, registration/root-review/receipts under `campaign-status/t5_scaling_20261207/pending_backfill_v1/`. Three tests passed locally/onARC. Same existing primary GPUjob9613165/SubmitTime11:50:52 preserved, temporary hold/recheck only while PENDING/zeroelapsed/norestarts, then changed proof request8h→1h, removed the single-node pin and required same RTX8000+sameOS across original short/interactive partitions, keeping originalg010exclusion. No new GPU requests, other cells/running jobs/scientific values changed; original4requestcap and all proof/retention/storage guards remain. Original eligible-age clock reset on temporary release; no claim exact priority position preserved. Live request verifiedTimeLimit01:00:00/ReqNodeListnull/GPUskuRTX8000/4CPU48GiB/nice0, lastPENDING(Priority).

Later **queued** primary full requests are shortened8h→4h by the same exact pending-only guard; already-running allocations remain untouched. Original5000-step checkpoint grid/full55480updates/40epochs and exact optimizer/RNG resumes unchanged. Existing resident driver reads actual allocation deadline and checks remaining time before further segments. Prior native first5000 took3333.51s; even scaling its entire cost by1027/278 gives~205.3min, below4h (conservative heuristic, not a timing guarantee). Full-history reserve remains49.66GiBcombined+32GiBfloor; no new deletion/seed or22k/33kadmission.

Bounded local start monitor `scripts/watch_t5_scaling_start_20261207.py` PID77420,48h/poll60s, runs only the registered pending router and saves scalar technical/full progress. It records `ACTUAL_FULL_TRAINING_STARTED.json` only after proofPASS, matchingmanifest runtime, and actual full training_samples optimizer_update≥50. Attempts a localmacOS notification then; command acceptance is not guaranteed visible delivery or a later chat push. Ambiguous scheduler/SSH errors stop the routing monitor for inspection; no scientific retry. Existing training controller/read-only collector remain active. Backfill ledger/start_watch_status.json is authoritative; do not call queued proof full optimization.


### Scaling urgency: actual L40S handoff — 7 December 16:06 UTC

User says start ASAP and a December12 start is unacceptable. Live native inventory showed all four htc-g011 GPUs occupied by other work, with scheduled ends around19:42–19:52UTC; these are not guaranteed slots for us. Native interactive/broad-partition scheduling dry-runs predicted later starts than L40S. A100/H100 alternatives also forecast later; reducing the L40S proof request60→30minutes did not materially improve the estimate, so the registered60minute budget is retained. Scheduler estimates are provisional: the tiny CPU controller actually started16:04 despite pessimistic dry-run forecasts.

Activated the previously registered/CPU-verified L40S fallback, with additive future-pending-StartTime interpretation guard. Original ownership/PENDING/zero-runtime/no-restarts/unallocated/no-output/shared-lock/source guards remain. Three activation tests plus four original fallback tests passed locally/onARC, all local/remote source hashes matched. Cancelled only never-started native primary proof9613165 and its own CPUcallbacks; no scientific execution or failed-science retry. Original scientific manifests/sources, fresh initialization, optimizer/epoch/update budgets, actual production proof and retention/storage/project4cap guards unchanged. Lower-priority native globalT5 request9613166 remains untouched, and22k/33k still await review of fresh11k.

**Actual replacement:** CPUcontroller9614809 RUNNING, L40S proofGPU9614936 SUBMITTED/PENDING(Priority), controller stderr empty at16:06UTC. No proofPASS/full optimizer progress claimed. [Handoff and source evidence](campaign-status/t5_scaling_20261207/gpu_fallback_v1/activation_v2/actual_admission_observation.json). Original native resource-router observer stopped explicitly before migration to prevent rewriting L40S requests. Read-only L40S observer PID81737 verified successful status; original expiryDec9 14:44UTC retained. Existing metadata collector remains active. Local desktop notifications are attempted only on verified actual optimizer progress, without guaranteed visibility or later chat push.


### Early22k authorization, e40Gaussian resumption and automatic11k report — 7December2026

User explicitly permits22k before11k finishes and asks for the deferred exact-length Gaussian evaluation now;33k remains review-deferred. Additive22k admission uses existing NCM528/seed84/22,184 training and1,027 development assets, original110,920update/40epoch budget, same frozen common32 calibration rule and original optimizer/corruption/model. L40S own actual4update/all7/all9/exactreload proof precedes independent fresh full;4CPU64GiB, hard4projectGPUrequests inclpending/held, fullhistory reservations and32GiBfloor plus concurrent2GiBnoise reserve. Existing11k runningGPU is not changed. Native frozen e40Gaussian worker, exact lengths, six fixed noise conditions and original all278/all7/all9 replays remain unchanged; only the old zero-runtime priority-cancelled request is explicitly renewed, with oldstate/admission preserved and original48CPUcallback budget/expiry retained.

Allocated CPUpreflights9620415/9620419 are queued after deployment-only correction of omitted WorkDir in first CPUjobs9620304/9620305 (failed before registration/science). Local boundary tests2+1 passed. A bounded source-review handoff PID99935 waits for actualCOMPLETED0:0 and exact local/ARC source hashes before ownCPU activation; do not duplicate admissions. [Handoff receipts](campaign-status/scaling22k_noise_handoff_20261207/).

[Automatic11k completion report](campaign-status/t5_scaling_11k_completion_report_20261207/index.html) is registered and watcherPID99677 verified a read of active11k. It requires actualfixed40 completion, every1027-row/all7 panel and loss, original ordered references and checkpoint/loss identities; exports savedJSON only. Produces all40trajectories, final ranked exactlexical examples and allcontrols/perword/errors/collapse, all9losses and objective, and fixed36/38/40 offlineCPU SBERT/BERTScore with archived probes and complete prior e40all7 replay. No semantic epoch selection, model inference or protected access. One report/scoring attempt; failures preserved, future actualplotvisualQA marked pending. New checkpoint donor interventions/cumulative generated reconstructions are explicitly unavailable in this saved-output report, with no old attribution substituted. Localdesktopnotice is not guaranteed visible delivery or laterchatpush.


### Actual11k report and early22k full allocation — 7December23:45UTC

NCM527 has actually completed40epochs/55,480updates. [Fresh11k saved-output report](campaign-status/t5_scaling_11k_completion_report_20261207/index.html) passed all40panels/losses/all1027ordered references/all7controls/checkpoint-loss identity replay. Three actual PNGs inspected/readable; HTML browser layout not inspected. Fixed36/38/40 offlineCPU semantic stage is running and not claimed complete. Final content-v2 matched.01093760724 vs shuffled.00724629152,37tokens/16types/35hitrows of1027; fixed-window matched.01047838526 vs shuffled.00623700743. Frequencyprior.02884611872 is a separate fixed lexical benchmark and is not used in the strongest capability-control margin. This new1027 panel is not paired with historical278. Exact lexical matches can change polarity/event, illustrated by the two-word danger/life example; no semantic/fluency accuracy inferred from those hits. No independent-test/scaling-law claim from this single-seed baseline.

NCM528 actual own L40S production proof9620707 passed original4update/all7/all9/exactreload gates. Independent fresh fullGPU9620967 RUNNING onhtc-g075, still startup at lastcheck (no fullruntime/sample yet). CPUcontroller/continuation active;33k remains deferred. Same coefficients/common32 nesting/normalization/source/target-free/retention/storage guards unchanged.

Frozen e40Gaussian resumption required a metadata-only portability repair: actual native diagnosis9620730 completed0:0 and proved every106header difference was device67→77 only, with exact paths/inodes/sizes/mtimes/roles/HDF5metadata/loader and full cached-input lineage. Adapter accepts only bijective device renaming, preserving physical alias partition, archives actual headers before returning the registered comparison witness, and rejects any other change. Original scientific worker/math/data/model/numerical gates are unchanged. Additive source-reviewed CPUpreflight9620854 completed0:0; resumptionSHA550e43fb1454b848079ee46bc563f91c3258668722dacc89580da2637bdbe879. CPUwatch9621247 running, noGaussianGPU/inference yet claimed. Collector2476 verifies future ZIP/allrows before original pinned offline semantic stage; original rendererZIP and all scientific result/plot bytes preserved, provenance added with updated ZIP ledger. Prior failed CPU attempts retained; no failed scientific retry or protected access.


### User authorizes33k overnight — 7/8December2026

User now explicitly permits33k overnight, superseding its review prerequisite. Existing NCM529/33,276train/1,027dev/seed84/166,400updates/40epochs and original recipe/calibration/proof/retention guards remain. Additive33k admission,96GiBhost/L40S4CPU, three local boundary tests passed; CPUpreflight9622556 queued, no GPU/full progress claim. Bounded source-review handoffPID3921 will route only after actualCPU0:0/hash agreement and reserved storage.

Storage is about16GiBshort once existing obligations/newfullhistory reserve and34GiBfloor are accounted. A concrete read-only proposal names48 completed-varsity epochs20–25 snapshots totalling20.2375GiB, excluding current best/nominated/input checkpoints, all resumes, all26+ and all new scaling snapshots. Earlier below20approval explicitly preserved20+, so a new exact-list approval is pending; no deletion performed. [Proposal](campaign-status/t5_scaling_20261207/early_33k_20261207/completed_varsity_20to27_cleanup_proposal.json) · [Readiness receipt](campaign-status/t5_scaling_20261207/early_33k_20261207/overnight_readiness.json). Current22k/globalT5/noise runs and report scoring continue unchanged; do not claim33k started while storage approval/preflight is pending.


### Global-T5 e38 semantic comparison and retrieval scope — 8 December 2026

User confirms the latest T5 baseline means **NCM530 global-T5 e38**, and asks to retain it for a future prospective varsity comparison; this note does not launch another training arm. The same278-row/all7 frozen scalar comparison is complete: [report](campaign-status/global_t5_e38_semantics_20261208/index.html). SBERT matched/shuffled .153085/.126465 (uplift+.026620); BERTScoreF1 .831468/.826089 (uplift+.005379). Duration-control uplifts are+.013130 and+.003318 respectively; the SBERT row interval crosses zero. Both four-row probes and complete prior513/all278/all7 replay pass the unchanged2e-6 tolerance. Paired seed84 differences against contextual-T5 NCM520e31 are small/uncertain: SBERT shuffle-uplift difference−.000559, BERT+.001749, both descriptive row intervals cross zero. Same exposed development, selected checkpoints and correlated recordings; no new recipe-winner or protected-test claim. No new generation/training.

Full-bank BERTScore retrieval is a separate ongoing study: first9fixed varsity lexical peaks, followed by an additive13case extension for **all22same-panel contenders**, reusing measured pairs. [Progress](campaign-status/all_contenders_bertscore_retrieval_20261208/index.html). Relevance is originalpair identity, not scorer similarity; full55/223same-recording candidate banks, all7controls and tie-averaged nDCG/Recall retained. No SBERT shortlist. Fresh1027 development stays separate.

The proposed44k step remains at metadata readiness: [review](campaign-status/scaling_44k_readiness_20261208/index.html). Existing exact duration proportions cannot reach44368 with the cleared pool; minimum shift2.603% requires a user choice versus inventorying more eligible long spans. Additional storage estimate12.31GiB; no new deletion, floor reduction or44k launch authorized/performed. Common-epoch size trends are encouraging, while near-equal50k-update results are nonmonotonic; no confirmed scaling-law claim.


### Global-T5 retrieval clarification and scaling continuation — 8 December, ~16:20 UTC

The requested comparison is retrieval nDCG, not scalar semantic similarity. Global-T5 NCM530e38 now has the identical full-bank SBERT retrieval evaluation as varsity: [report](campaign-status/global_t5_e38_sbert_retrieval_20261208/index.html). Matched nDCG@10 .052016, versus contextual-T5 seed84 e31 .048223 and contextual-T5 three-seed mean .053786. The same-seed paired difference+.003793 has a descriptive row interval crossing zero; no clear improvement established. Global Recall@1 1.079% versus contextual seed84 2.518%, while Recall@10 10.072% versus8.273%. BERTScore nDCG forglobal remains pending the existing all22 full-bank job; completed scalar BERTScore is not a substitute. Both SBERT probes/fullprior audit and independent sklearn ranking checks passed.

11k and22k are actually completed40.33k is checkpointed at90000/epoch22, pending its next L40S request9633642. Its CPU continuation chain had stopped after Slurm command failures; restored only the source-verified CPU callback under sharedlock, with9634268 running and9634269 queued. No GPU/science retry or training modification. A bounded read-only health watch records continuation/completion status and attempts localdesktop alerts without guaranteed visible delivery.44k remains unlaunched pending the duration-design choice and storage readiness.
