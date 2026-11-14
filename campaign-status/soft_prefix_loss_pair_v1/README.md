# Prepared next runs — November 1, 2026

Local preparation only. No new jobs submitted and no runtime files transferred.

Update after the user's subsequent "monitor and continue": remote preflight
passed and the thirty allocations9224117--9224146 are queued on one replacement
lane after existing plain-MOTH60k job9211654. See `submission_20261101.json`
for actual job IDs and dependency edges. The preparation receipt below remains
the historical pre-submission snapshot.

| Arm | Smoke | Capacity4 | Capacity32 | Full60k | W&B identity |
| --- | --- | --- | --- | --- | --- |
| Soft-prefix likelihood margin | NCM-128 | NCM-129 | NCM-130 | NCM-131 | ncm131-soft-prefix-margin-s82 |
| Same margin + content-word supervision | NCM-132 | NCM-133 | NCM-134 | NCM-135 | ncm135-soft-prefix-margin-content-s82 |

Existing content-only NCM-124 stays the queued single-loss comparator. No
duplicate full-content run is prepared. NCM-099/126 uses temporal cross-attention
and a different initialization; it is contextual evidence, not the paired
margin-only control for this experiment.

The loss pair shares the direct soft-prefix architecture and initialization.
Full stages restart independently after their own fitted gates pass. The
existing validation400 development panel, exact94 subset, controls, counts,
strict endpoint and collapse metrics remain the comparison surface.

Run `python3 scripts/plan_soft_prefix_loss_pair.py` to inspect the thirty planned
allocations (six gates, twenty-four full segments). It performs only local
source/manifest checks and prints the proposed one-lane dependency graph.
Each arm costs75002 optimizer updates including gates; total150004. The plan
alternates arms on one future replacement lane and never expands the four-lane
campaign cap. The current margin/MOTH/content writers and CFG queue are intact.

Before submission, verify the released campaign lane, sync the isolated new
files, complete full remote data/source preflights, and register actual held
job IDs before release. No GPU smoke, fitted gate, full training or prospective
test evaluation has run for these new arms. Local tests do not replace those
scientific prerequisites.

Existing CFG NCM-127 already has its fixed-scale run queued. Defer any additional
checkpoint-specific CFG registration until that replay gate passes and the new
arms produce stable eligible model artifacts; no live checkpoint is selected
or silently overwritten during this preparation.
