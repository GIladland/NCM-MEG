# Overnight execution — November 2, 2026

User authorization: ensure the experiments run correctly tonight, combine
margin and content where sensible, and beat direct on both content and collapse.

The combined loss is already registered as NCM-132--135. No additional
scientific hypothesis or loss weight sweep is launched tonight. The paired
margin-only NCM-128--131 and existing content-only NCM-124 give interpretable
comparisons. All stages retain independent initialization, complete original
gates, fixed budgets, all six controls and one W&B identity per arm.

## Four campaign GPU lanes

1. Content-word auxiliary NCM-124 through its existing60000-update endpoint.
2. Ten-second prefix to epoch20, then H100 CFG replay, then the existing suffix
   smoke/gates/full20 chain.
3. Soft-prefix margin gates and NCM-131 full60000 updates.
4. Soft-prefix margin plus content gates and NCM-135 full60000 updates.

The previous cross-arm pacing in the new loss pair was removed. Every own-arm
afterok prerequisite remains. No running scientific allocation was interrupted.
The combined capacity4 stage is independently eligible, subject to ordinary
standard-QoS priority. Scheduler receipt:
`../soft_prefix_loss_pair_v1/two_lane_overnight_20261102.json`.

## Success comparison

Use the exact same400 development-exposed rows. The immutable direct epoch44
reference has content F1 .015223861442396916,24 hit rows,28 matched tokens,
16 distinct matched words,250 unique outputs and168.187197432887 effective
modes. Top-output fraction is .0725 and adjacent-repeat fraction .4125.

The monitor records whether content F1 and all three content-hit counts beat
direct, whether all monitored collapse operands are non-worsening, and whether
at least one collapse operand strictly improves. A joint development challenge
requires all of these. WER alone or a high F1 with collapsed generations does
not qualify. The strongest-control primary metric remains visible and this
challenge flag cannot promote a formal scientific or final-test pass.

## Bounded supervision and metric monitoring

`cpu_chunk_jobs.json` registers twelve one-hour CPU supervisor windows and
twelve one-hour metric windows. Each makes six observations ten minutes apart,
subject to queue availability. Short windows replace two unstarted twelve-hour
CPU reservations that the scheduler deferred beyond tonight. The existing
read-only monitor continues until its original endpoint; the metric continuation
follows it. Observation filenames are timestamped so windows preserve history.

The source-bound supervisor permits at most two exact recovery allocations per
registered segment, only after TIMEOUT, NODE_FAIL, PREEMPTED or BOOT_FAIL. It
checks the manifest and full-state cursor, repeats source/data/gate preflight,
seals the stopped checkpoint, registers a held replacement, reconnects pending
successors, persists the new identity, then releases it. Model/optimizer/RNG,
seed, budget, controls, initialization and W&B identity remain unchanged.
It uses a single-controller lock and defers recovery near CPU allocation expiry.
Scientific failed gates, generic implementation failures, OOM, exhausted retry
limits and endpoint-boundary ambiguities remain recorded alerts for review.
It never lowers thresholds, changes losses, uses a warm start as exact resume,
or opens a test panel.

Local focused checks:19 tests passed; Python compilation and whitespace checks
passed. The non-mutating supervisor pass found no failure among the current
registered lanes. The metric preflight recomputed all direct comparisons and
correctly found no joint winner yet. Full logs and recovery receipts remain
under `supervision/`; metric snapshots remain under `observations/` on ARC.

## Hardware-matched CFG diagnostic

The parent NCM-069 runtime reports NVIDIA H100 NVL; failed replay attempts used
Quadro RTX8000. Job9226395 requests the observed H100/94GB hardware class on
standard QoS after prefix20. This tests a numerical reproducibility hypothesis;
the cause is not yet confirmed. The exact scale0 replay gate stays intact.
The failed attempt is preserved as `artifacts/NCM-127-failed-job9224151`.
Suffix smoke retains afterok prefix20 and gains afterany9226395 pacing, so a
CFG replay failure cannot strand an unrelated scientific context arm.

All protected tests remain closed. Completed MOTH and temporal-margin results
remain preserved; no selective extension or replacement is performed tonight.
