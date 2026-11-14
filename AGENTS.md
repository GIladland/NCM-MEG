# BrainNCM experiment instructions

Before planning, implementing, launching, monitoring, or interpreting an NCM
experiment, read `PROJECT_NCM_EXPERIMENT_HARNESS.md` in full. It is the binding
scientific contract for this project. User instructions take precedence.

- Mandatory: read `NO_MEG_LEAK_POLICY.md`. Audit every fitted ancestor, canonical
  recording/window, cached/pooled MEG derivative and normalization source, not
  just the current split. Unknown local provenance blocks launch. NCM-034
  descendants cannot initialize clean historical400 runs. Recheck on workers.

- Generation inputs are MEG-predicted representations or registered negative
  controls. Never generate from exact text-derived ADA, target VQ codes, target
  text, retrieved exact ADA, or retrieved target sentences, including in capacity
  evaluations. Teacher-forced training labels are not generation inputs.
- Never use final-test data for training, normalization, calibration, model
  selection, debugging, demonstrations, or intermediate generation. Open a test
  panel only at the registered final stage, after its prerequisites pass.
- The historical panel is documented as 400 rows, not an established 440.
  All 400 are development-exposed. Do not carve a purported untouched test out
  of them. The old 188-row Sherlock9 confirmation panel has also been opened.
- Work through the stage gates in order. A fitted capacity pass never promotes
  a model to held-MEG evidence. Do not bypass a failed gate or silently change
  its budget, threshold, data, model, or initialization.
- Register each scientific run before launch. Record lineage, data fingerprints,
  one principal change, controls, primary metric, completion gate, W&B identity,
  artifact root, and the trainable parameter groups.
- For NCM-113 and later, enforce `brainncm/wandb_validation_contract.py`: one
  stable W&B entry per experimental arm across gates/resumes, and one complete
  epoch-indexed `validation400/*` trajectory using the fixed simple metric names.
- Keep the test closed while fixing implementation failures. Resume the exact
  lineage after interruption; distinguish infrastructure failure, incomplete
  optimization, invalid science, and a completed negative result.
- Select using generated strict content-word F1 relative to the strongest
  registered control. Cosine, code accuracy, retrieval, fluency, and falling
  training loss cannot replace that endpoint.
- Loss monitoring is mandatory from 2026-11-10. Report total and unweighted/
  weighted objective components, training and development CE, and all nine NCM
  levels with absolute matched/control losses and control-minus-matched gaps.
  T5 reports token CE instead. Include epoch/update, exact checkpoint, masks,
  reduction and train/eval mode; distinguish sampled minibatches from epoch
  means. Report unavailable historical telemetry explicitly. Keep losses beside
  generated lexical uplift and whole-sentence collapse; never select on loss
  alone. Bind new telemetry before new runs; preserve active registered sources.
- Preserve all conditions, seeds, failed controls, and negative results. Never
  tune or rerun selectively after viewing final-test outcomes.
- Epoch metric reports must lead with matched and shuffled strict-content F1
  and all-word F1, plus matched-minus-shuffled uplift for both. Include collapse
  (unique sentences, effective modes, top-sentence share, repeated-word rows,
  empties), distinct generated words/content words, correctly overlapping
  content-token counts and distinct overlapping content-word types, and rows
  with a content hit. Distinguish generated diversity from correctly recovered
  vocabulary. Use the same rows/checkpoint and state epoch and update explicitly.
  Preserve every other registered control in the complete report; this user
  reporting preference does not change a scientific gate or primary endpoint.
- Whole-sentence repetition across different MEG inputs is the user's highest
  priority collapse failure. Lead the collapse portion with the most repeated
  sentences and counts/400, top1/top5/top10 sentence shares, and the fraction of
  rows whose output occurs for multiple inputs. Show case/whitespace-normalized
  counts alongside preserved raw-string metrics so formatting does not hide
  collapse. Unique sentences/effective modes follow; adjacent repeated words
  are secondary. Judge improvement jointly with lexical uplift, not diversity
  alone. This reporting priority does not silently alter registered gates.
- Work in BrainNCM. Read the adjacent ELF project for evidence; do not modify
  its historical records or silently reuse its fitted artifacts.
- The user calls NCM-206/update60000, NCM-205/epoch43/update60845 and
  NCM-192/epoch23/update32545 the "varsity" development benchmarks. Compare
  new candidates against these fixed points in content/all-word uplift and
  whole-sentence collapse, with recovered vocabulary reported separately.
  See `experiment-manifests/varsity_development_benchmarks_v1.json`; this
  comparison set does not replace registered scientific gates.

No scientific jobs, remote transfers, or test evaluations are authorized merely
by the presence of this harness. Follow the user's current task scope.
