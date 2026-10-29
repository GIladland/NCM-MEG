# BrainNCM experiment instructions

Before planning, implementing, launching, monitoring, or interpreting an NCM
experiment, read `PROJECT_NCM_EXPERIMENT_HARNESS.md` in full. It is the binding
scientific contract for this project. User instructions take precedence.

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
- Keep the test closed while fixing implementation failures. Resume the exact
  lineage after interruption; distinguish infrastructure failure, incomplete
  optimization, invalid science, and a completed negative result.
- Select using generated strict content-word F1 relative to the strongest
  registered control. Cosine, code accuracy, retrieval, fluency, and falling
  training loss cannot replace that endpoint.
- Preserve all conditions, seeds, failed controls, and negative results. Never
  tune or rerun selectively after viewing final-test outcomes.
- Work in BrainNCM. Read the adjacent ELF project for evidence; do not modify
  its historical records or silently reuse its fitted artifacts.

No scientific jobs, remote transfers, or test evaluations are authorized merely
by the presence of this harness. Follow the user's current task scope.
