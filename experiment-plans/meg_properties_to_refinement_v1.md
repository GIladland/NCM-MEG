# MEG properties → refinement levels (NCM-294)

User-authorized on 10 November 2026. Adapt the previous MEG2SEM/ELF property
perturbations to the frozen NCM-260 refinement-loss assay. Registration and
runtime checks are mandatory before model inference. No optimization occurs.

The two checkpoints are NCM-206's exact NCM-204/update60000 parent and the
ordered768 NCM-237/update60000 retained endpoint. The latter is explicitly not
the epoch16 lexical peak. Both load their complete audited frozen encoder,
bridge and decoder state and their original training-only normalizer. No
fitted model from the MEG2SEM/ELF property study is reused.

## Population and split boundary

Use all55 Sherlock1/session11/run2 development rows, unchanged. The other345
historical development rows now belong to the running trials' closed
retrospective confirmation panel and are excluded. The old188-row panel is
excluded too. Build a physically isolated model-readable signal manifest with
only these55 rows and32 original training-only replay probes. Obtain the55
targets from the existing isolated NCM-261 validation metadata. Keep all
eligibility, canonical recording/window, fitted-ancestor and normalization
guards and recheck on workers. This is a one-recording development diagnostic,
not independent final-test evidence or a test of across-session consistency.

## Fixed perturbation grid

Exactly25 condition/seed settings per model:

- Intact, seed49.
- Per-row whole-sensor permutation, common circular time shift, independent
  channel Fourier-phase randomization and common phase offsets preserving
  cross-spectra, each at seeds101/102/103.
- Original MEG2SEM inclusive Fourier-bin removal: alpha8–12Hz,
  beta13–30Hz and gamma30–80Hz, each once at49.
- Broadband controls matching each bandstop's per-channel mean and centered
  RMS, once at49.
- Mask early/middle/late thirds of the true crop, each once at49, and the
  corresponding mean/RMS-matched broadband controls, once at49.

All transforms operate on the original standardized/clipped model input and
only its true-length samples. Zero padding remains unchanged. Sensor shuffling
uses a separate stable permutation per row, as in MEG2SEM; it can mix sensor
types and is not a selective anatomical intervention. Time shifts are circular
nonzero shifts drawn uniformly from plus/minus95% of true length, matching the
figure's time_shift_extreme control, so they change timing and boundary placement.
Independent-channel phase randomization changes intersensor phase too; the
common-phase comparison helps separate that dependence. Inspect stored
sampling/filter metadata before accepting the frequency bands.

The exact source behind the user's Figure7 is MEG2SEM/evaluation.py and
utils/plots/plot_noise_ablation_triptych.py. The later ELF reimplementation had
global sensor shuffling and SOS bandstops; an initial metadata-only NCM294
registration using that implementation was preserved under
campaign-status/meg_properties_20261110/prelaunch_revision1 before any job or
model inference. Implementation revision2 binds the original MEG2SEM operator
definitions. The adaptation uses NumPy and stable per-row RNG rather than
Torch's sequential RNG, so it is not bitwise reproduction of old outputs.

## Measurement and reporting

For every setting, score all55 rows, all200 target code positions and all9
levels under matched, within-recording shuffled, acquisition-order circular,
original duration-near and absent MEG routes. Target teacher codes are labels
and remain identical across every route. They are never generation inputs.

Alignment benefit is controlNLL−matchedNLL. Property effect is the intact
alignment benefit minus the perturbed alignment benefit. A positive effect
means removal reduced alignment-specific prediction benefit. Also report the
band/window effect minus its broadband energy-control effect. Effects are
conditional model dependencies, can be negative, overlap, and do not sum to
percentages of neural information. Report absolute NLLs and all controls.

Average stochastic interventions across the three fixed perturbation seeds.
Use2000 paired-row bootstrap draws, seed820294, for pointwise95% intervals.
Intervals condition on this one recording and these fixed seeds; they are not
session-population intervals or multiplicity-adjusted significance tests.
Preserve seed-specific rows, every negative/null contrast and complete results.
Produce complete JSON/Markdown plus zero-centered level×property heatmaps for
both shuffled and duration-matched contrasts. Keep source/checkpoint identities.

Training-only32 intact and perturbed prediction/per-level-loss reload replay
must be identical. Intact55 losses must reproduce existing NCM-260 matched row
scores at every level within1e−4 before perturbation inference. Every source,
data and raw-recording fingerprint and frozen checkpoint is checked before and
after. No automatic implementation-failure retry or selective rerun.

Two CPU-only workers, each8CPU/24GiB/3h, plus a small synthetic-test preflight
and dependent report job. Zero GPUs; no PrincipledNCM trainer, source, selection
criterion or budget changes. New W&B training entries and epoch trajectories
are inapplicable to this frozen diagnostic, as in NCM-260.

This phase performs no free generation. Generated strict-content F1 against the
strongest registered control remains the scientific primary endpoint. The loss
diagnostic cannot promote a checkpoint. Any later free-generation property
study needs a separately registered MEG-only decoding profile and completion
gate; the existing saved varsity lexical/collapse report supplies context only.
