# Direct persistent-error audit, November 2, 2026

The user's clue is supported on the eight available valid deterministic direct
checkpoints43--50. NCM-138 registered its exact sources/input hashes and
definitions before CPU scoring. Earlier dropout-active NCM-055 outputs were
excluded. This is an exposed-development error analysis, not new test evidence.

Mode membership means an exact output shared by at least5/400 inputs in one
epoch. Persistent membership means at least6/8 epochs. Seventy-one rows (17.75%)
meet this rule, with zero strict-content hits over all8 epochs. Thirty-nine
(9.75%) belong to large modes at every epoch. Thirty-one rows (7.75%) keep one
exact wrong output through the entire window. These are different summaries;
do not call every no-hit row collapsed.

The most repeated strings are “It is very clear” (295/3200 row-epoch outputs)
and “That is very clear” (164/3200). Eight checkpoints of the same400 inputs
are correlated;3200 is an output-count denominator, not3200 independent cases.
The71 persistent-mode rows include6/55 session11 rows,2/39 session12 rows and
63/306 Sherlock8 rows. A5000-draw within-recording permutation diagnostic has
mean2.13 rows persistent in>=6 epochs (95% descriptive range0--5), compared
with71 observed. This establishes concentration relative to that row-shuffling
null; it does not identify its causal mechanism or demonstrate recording-level
replication.

Only43/400 rows (10.75%) ever have a strict hit in the window;357/400 (89.25%)
never do. Four rows hit at all8 epochs. Per-epoch hit counts/rates, canonical
metrics, every control, all400 row trajectories, null comparisons and the
standing deterministic good/medium/bad reference-generation examples are in
`artifacts/NCM-138/report.html` and `result.json`.

## Action tied to existing experiments

NCM-139 freezes the71-row error set before reading new NCM-136/137 outcomes.
CPU reports9234855 and9234856 follow the already registered30k/60k paired
decoding jobs. They compare same-parent greedy, candidate code/repetition
control and MEG lexical ranking. Report content-hit recovery separately from
escape into another wrong output, and check all other329 rows for new failures.
Canonical whole400 metrics and full-panel examples remain visible. No row
identity or reference enters training/ranking, no extra GPU is allocated and
no additional W&B run is created. Source receipts are in `jobs.json`.

## Next direct-training hypothesis

Audit free generation on a fixed training-only sample from the full direct
checkpoint before implementing adaptive training. If training also has these
wrong-mode collisions, compare one new penalty against the direct recipe:
mine confidently generated, zero-content-overlap wrong modes on training data
and lower their likelihood relative to the correct teacher-forced training
labels. Correct uses of a common sentence must not be penalized just because
it is frequent. Repeat the registered independent smoke/capacity gates.

If full-model training generations already fit while these development inputs
collapse, a hard-example loss may merely reinforce memorization. The next arm
should instead test generalization of MEG conditioning. This audit is a proposed
next experiment, not a completed result or a new training job. Current writers
and budgets remain unchanged. The71 validation row IDs must never become a
training list or sampler weights. No protected test is opened.

Four focused CPU tests passed. The initial system-Python invocation lacked
NumPy; rerunning with the existing NumPy-enabled interpreter completed. Source
compilation, the full one-entry W&B registry audit and whitespace checks passed.
