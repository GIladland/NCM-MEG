# MEG properties → refinement levels

Study: NCM-294. Current status: **COMPLETED**, implementation revision2.
Verified 2026-11-10 20:20:10.329220+00:00. All25 settings completed for each model;
preflight, both workers and report exited0:0. Training32 reload and intact55
per-level replay checks passed. Maximum replay error was3.82e−6.

Protocol: [meg_properties_to_refinement_v1.md](experiment-plans/meg_properties_to_refinement_v1.md).
The machine-readable registration is `experiment-manifests/NCM-294.json`.
Remote results root: `/data/engs-pnpl/glandau/BrainNCM/artifacts/NCM-294`.

## Fixed scope

- Frozen exact NCM-206 parent/update60000 and retained ordered768/update60000.
- All55 Sherlock1/session11/run2 development rows. The345 rows now assigned
  to trials confirmation and the older188-row panel stay excluded.
- All9 code levels, matched/shuffled/circular/duration-matched/absent routes,
  and25 registered condition/seed settings per model.
- Original MEG2SEM Figure7 channel, extreme circular time-shift, independent
  phase and alpha/beta/gamma removal definitions. Additional common-phase,
  energy-matched and early/middle/late-window controls.
- Training-only32-row intact/perturbed reload checks, then intact55 replay
  against saved NCM-260 level losses before scoring perturbations.
- Two CPU-only workers, each8CPU/24GiB/3h; no GPU requests or changes to the
  running PrincipledNCM trainers. Dependent report job creates complete
  JSON/Markdown and frequency/property×level PNG/SVG heatmaps.

These are conditional teacher-forced loss diagnostics, not generated-word
attribution or final-test evidence. One recording limits precision and cannot
establish consistency across sessions. No free generations or training updates.

## Implementation checks and preserved revisions

Nine perturbation/aggregation tests passed locally for revision2. The compatible
ARC environment also passed the initial nine tests; the corrected version is
retested before registration and in the allocated preflight. The preflight also
runs the three existing all-level label/loss reconstruction tests.

The exact source behind the user's figure was found after an initial
metadata-only registration used the later ELF implementation. Before any job or
model inference, preserve that registration, derived data and exact sources at
`campaign-status/meg_properties_20261110/prelaunch_revision1`. Revision2 uses the
original MEG2SEM per-row sensor permutations, extreme circular shifts and
inclusive Fourier-bin masking. The correction changes no scientific outcome:
there were no model inferences, generations, updates or submitted jobs in
revision1. The original local SOS-filter test attempt also encountered the
existing NumPy/SciPy binary mismatch; revision2's original Fourier operators
need no SciPy and all nine local tests pass.

The complete, hash-verified [report](artifacts/NCM-294/report.md),
[summary](artifacts/NCM-294/summary.json), and
[shuffle heatmap](artifacts/NCM-294/property_level_shuffled.png) are available locally.
All recorded conditions, controls, signs and pointwise uncertainty intervals are retained.

## Submitted jobs

| Job | Role | Observed state |
|---|---|---|
| 9336820 | Allocated synthetic preflight | Completed0:0;12 tests passed |
| 9336821 | NCM206 exact frozen parent | Completed0:0;33m31s |
| 9336822 | ordered768 retained endpoint | Completed0:0;32m33s |
| 9336823 | Complete report and heatmaps | Completed0:0;44s |

Machine-readable registration/submission snapshot: campaign-status/meg_properties_20261110/registration_and_submission.json.
All held resource audits passed; zero GPU requests. No automatic retries.
After the workers finish, the report job writes report.md, summary.json and
property_level_shuffled/duration_matched.png/.svg under artifacts/NCM-294.
Queue delay is unknown; each worker has a registered three-hour cap.

## Completed result review

Ordered768/update60000 intact aggregate matched/shuffled NLL1.549311/1.591106,
benefit+.041795. Middle-third masking gives1.625330/1.635037, benefit+.009706;
loss of benefit+.032088 (pointwise95% interval+.017666 to+.046145). Its
energy-adjusted effect is+.030093 (+.016011 to+.043599). The L0 effect is
+.796177, versus+.360298 for the exact NCM206 parent. Later levels are mixed.

Ordered768 aggregate band-removal effects: alpha+.005087, beta+.001956,
gamma+.000542; all three pointwise aggregate intervals include zero. After
energy matching, effects are+.004216/+.000546/−.000229. No clear spectral
hierarchy or word-level assignment is established. Independent phase
randomization has aggregate+.010738 relative to shuffle.

Duration-matched controls materially weaken the middle-mask result to+.005834
(interval−.003383 to+.015040). Treat this as a control-sensitive, single-recording
model diagnostic conditional on teacher-provided earlier codes, not a new
generated lexical result or proof of a semantic brain mechanism.
