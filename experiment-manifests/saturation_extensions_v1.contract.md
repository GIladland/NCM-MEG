# User-authorized historical saturation continuations

The user explicitly requests both existing lineages reach at least 50 complete
epochs and continue to saturation, with queue delays expedited. NCM-050 and
NCM-055 retain their immutable registrations and endpoints. NCM-058 continues
the exact NCM-050 epoch50/update203800 full state; NCM-059 continues the exact
NCM-055 update60000 full state, including the partial epoch, cosine scheduler,
all RNG states and row cursor. No fitted initialization, data, optimizer group,
batch, losses, controls, generation, normalization or training seed changes.

NCM-059 preserves the original cosine horizon of 60000 updates; subsequent
updates remain at the original 0.1 learning-rate floor. It does not restart or
stretch the schedule. The only principal change is the optimization duration
and its explicitly authorized historical-development stopping rule.

The historical stopping panel is the original 425 Sherlock1 sessions11/12
rows for NCM-058 and the complete original 400-row panel for NCM-059. The 94-row
subset remains separately reported for NCM-059. These historical panels may
now determine stopping under this registered user override; they remain
post-hoc, exposure-affected development evidence. They never enter training,
normalization, calibration or generation inputs. No prospective test opens.

Stop only after at least 50 completed epochs and five consecutive completed
epochs without either a new strict-F1 strongest-control-margin gain of .002,
a new matched strict-F1 gain of .002, or a new relative teacher-forced
validation-code-loss improvement of .1%. Compare each five-epoch window with
the best preceding values. Require six consecutive epoch records to assess a
window. Preserve the complete operand history, every condition, per-recording
scores, bootstrap uncertainty, WER/all-word F1, collapse metrics and outputs.
This adds matched F1 to the contract's joint margin/code-loss rule, making the
plateau declaration more conservative. Saturation does not imply scientific
success or a passed content-control gate.

This registration covers up to 100 completed epochs. A run reaching 100 without
saturation is INCOMPLETE, never called saturated or negative for MEG content;
another duration registration is required before further optimization. Exact
state is retained. Scheduler chunks are five legacy epochs or four raw-MEG
epochs, requested as four-hour backfill jobs with successful segments chaining
the next segment. Execution/model failures stop chaining and retain artifacts.
No outcome-dependent restart, reinitialization or hyperparameter change occurs.

Future endpoint checkpoint hashes cannot exist at registration. Runtime
preflight requires each immutable parent manifest, completed endpoint result,
exact endpoint cursor and full optimizer/RNG/sampler state. It hashes and seals
the endpoint checkpoint before any extension update. Copying the state into a
new artifact root rebinds only the manifest identity and adds descriptive
saturation history; the sealed mapping preserves the original parent hash.

Operational backfill for NCM-055 can split its remaining unchanged 20000-update
allocations into 10000-update, six-hour exact-resume jobs ending at 30000,
40000,50000,60000. NCM-055's scientific endpoint and original files remain
immutable. This scheduler-only override is separate from NCM-059's extension.
