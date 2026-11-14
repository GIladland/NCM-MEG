# Daytime follow-up, November 2, 2026

The user requests learning from completed MOTH/content/margin work, creative
experiments that improve matches and collapse together, and execution before
the next review today. Existing margin-only, margin/content and content-only
scientific recipes continue unchanged.

## What the evidence supports

- Natural-mix MOTH and dataset-indicator MOTH did not beat the joint direct
  challenge at their registered60k endpoints. This does not prove that MOTH
  cannot help. Their training domains and Sherlock exposure differ from direct.
- Temporal margin50 improved collapse operands while losing literal content.
  Its architecture differs from the new direct soft-prefix pair; the running
  paired margin-only/margin-content comparison is the appropriate next loss test.
- The auxiliary word head supplies training gradients but is unused by original
  free generation. A frozen ranking test can ask whether it learned useful MEG
  evidence that the ordinary code argmax does not express.

Full older panel metrics and fixed good/medium/bad examples are preserved in
`artifacts/progress_reports/20261102/report.html` and
`artifacts/progress_reports/20261102/content_epoch19.html`. No new scientific
result is implied by registration or a local test.

## New paired experiment

NCM-136 and137 share exactly four model-generated CFG candidates at fixed
scales0/.5/1/2. The control ranks by generated-code likelihood and repetition;
the lexical arm adds frozen MEG word-logit evidence, centered on the training
mean condition. Ranking never reads references, target codes, exact ADA or a
retrieval bank. No output word list is constructed by the classifier.

Both fixed NCM-124 checkpoint updates30000 and60000 are mandatory. There is no
new parameter fitting. Original completed parent gates are inherited; each
checkpoint must additionally pass a training-only32-row all-condition
candidate/code/decision reload before any development generation.

All400 development rows, exact94 projection, all six controls, every candidate,
greedy reference, per-row/per-group strict metrics and deterministic generation
examples are retained. The strongest-control strict-F1 endpoint remains primary.
Joint content/count/collapse improvement over direct is reported separately.

Stable W&B IDs: `ncm136-code-repeat-rank-s82` and
`ncm137-meg-lexical-rank-s82`. The canonical simple validation metrics use an
explicit `checkpoint_update` axis for these two frozen snapshots; gates have
compact summaries only. Parent training retains complete-epoch logging.

## Actual execution

The full remote source/data/parent preflight passed for both arms before held
submission. `jobs.json` registers21 jobs, all released:

- CPU snapshots9234591 and9234592 follow the original content30k and60k segments.
- Shared paired GPU jobs9234593 and9234594 evaluate30k and60k respectively.
  The30k diagnostic runs between content30k and35k. The35k writer retains its
  original scientific prerequisite, waits for the immutable snapshot and
  continues after the diagnostic even if that diagnostic fails.
- CPU handoff9234595 follows the current supervisor window, acquires its lock,
  registers the new dependency jobs and corrected prefix-completion identity,
  then releases the following supervision chain via its recorded dependency.
- Eight extra supervisor windows9234596--9234603 and eight metric windows
  9234604--9234611 extend today's bounded monitoring, six observations at ten
  minute intervals per one-hour allocation. The original recovery source and
  policy stay unchanged; failed scientific gates are never retried or bypassed.

Four campaign GPU lanes remain the limit; every new job uses standard QoS and
excludes htc-g010. The first new GPU evaluation is queued after the exact30k
state, not reported as already running. All protected tests remain closed.

## Verification

Twenty-four focused local tests passed, including candidate-selection controls,
reference-free ranking, repetition/duplicate handling, fixed checkpoint/weight
guards, frozen/test boundaries and W&B contract coverage. Python compilation,
the complete NCM-113+ W&B registry audit and whitespace checks passed.
An initial local test invocation lacked PYTHONPATH and failed collection; the
corrected invocation passed. The local PyTorch build emits its existing NumPy
ABI warning; the new pure ranking/registration tests pass, and the real GPU
integration remains a mandatory worker gate. No GPU smoke pass is claimed here.
