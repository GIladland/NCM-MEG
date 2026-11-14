# PrincipledNCM Trials started 10 November 2026

Use the [tests and monitoring register](../../PRINCIPLED_NCM_TRIALS_MONITOR.md)
for the current dated snapshot, stage checklist and reviews through Friday.
The historical start-up observations below are not a live status display.

The user's start-now instruction supersedes the prepared plan's provisional
11 November start and its instruction to preserve running legacy jobs.

The old BrainNCM workload is stopped: 147 pending jobs cancelled, one still-active
job cancelled, and no remaining BrainNCM jobs at the stop verification. Another
previously running job finished before cancellation. No checkpoints or results
were deleted. See [the stop receipt](stop_receipt.json).

The new campaign is active. NCM-261, CPU job **9328741**, began at **09:05:54
Europe/London**. Its three worker tests passed. It rebuilds eligibility from the
unfiltered inventory, checks recording aliases and overlap, recomputes training
normalization from H5 values, and writes separate training/validation assets.
It ignores old cached normalization and fitted models. Its zero-runtime partition
placement was broadened to short,interactive while retaining 4 CPUs, 16 GiB,
four hours and zero GPUs. The scientific sources and inputs are unchanged.

The asset audit has now **PASSED**: 11,092 training rows, 278 validation rows,
104 training recordings, and a full budget of 83,220 updates for 60 epochs.
All four seed-82 technical smoke jobs **passed**: ordered768 **9329368**,
ordered3072 **9329370**, direct **9329374**, and ordered T5 **9329376**.
Reload checks and intended gradients passed, and all four used the same fresh
seed-82 encoder initialization. Independent capacity4 fitting is now running
for ordered768 (**9329491**) and direct (**9329490**); the other two stage
controllers are waiting for CPU priority. Full training has not started yet.

Bootstrap **9329288** is released with an afterok dependency on the asset job.
It verifies the runtime, binds actual audited counts and data fingerprints into
immutable NCM-262–293 manifests, and launches four independent family lanes:
ordered768, ordered3072, direct NCM and ordered-feature T5. Both seeds 82/83 run
independent smoke, capacity4, capacity32 and fresh full-training stages. No
capacity-fitted state initializes a later stage.

Full training targets 60 complete epochs. Native and coarse12 NCM profiles have
their own fitted endpoint checks; T5 uses native greedy decoding. Stage routing
advances only after exact matching completion/gate evidence. It permits one
bounded infrastructure retry per segment, keeps completed failed gates, and
does not promote a failed arm. The other planned seed is still assessed. At most
four model GPUs can be scheduled concurrently, one lane per family.

Loss monitoring includes raw/weighted objective terms, complete-epoch means,
all nine NCM code levels or non-padding T5 token CE, matched/control absolute
losses and gaps, and a training-only 32-row eval probe. Validation278 generations
include every registered control, lexical metrics, recovered vocabulary and raw
plus normalized whole-sentence concentration. All selection-grid snapshots are
retained. The frozen common-epoch rule runs after complete seed pairs.

The 345-row retrospective confirmation panel stays locked. There is no automatic
confirmation job. Public-pretraining text exposure remains unknown.

The target is a comparison report by **Friday, 13 November**. Queue delays,
scientific gates and measured runtime can affect that target; they do not change
the scientific thresholds or optimization budget. CPU queue estimates shifted
substantially before the placement adjustment, so they are not a guarantee.

- [Prepared readable plan](../../experiment-plans/principledNCMtests_v1.md)
- [Frozen execution protocol](../../experiment-manifests/principled_execution_v1.json)
- [Asset registration](../../experiment-manifests/NCM-261.json)
- [Asset submission](asset_submission.json)
- [Placement amendment](asset_placement_amendment.json)
- [Automatic bootstrap](boot_submission.json)

On ARC, each lane writes its scheduler ledger in this folder. The generated
`live_report.md`/`live_report.json` summarize stage outcomes and validation-selected
epochs as lanes finish; scheduler ledgers show intermediate progress. Model
artifacts live under their NCM IDs.

Before any model registration/fitting, implementation revisions 2/3 corrected
cross-host NFS identity checking and canonical acquisition-order control maps.
The original sources and protocols remain archived with hash-bound amendment
receipts. Bootstraps 9329069 and 9329208 were replaced at zero runtime so the
Slurm-spooled batch script matches revision 3. Populations, normalization,
optimization budgets and scientific gates were unchanged. Provisional tier-order
maps remain in NCM-261; a separately audited acquisition-order map is bound into
every model manifest before use.
