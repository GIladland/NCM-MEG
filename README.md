# NCM-MEG

Experimental code and scientific records for direct generation of short text
from magnetoencephalography (MEG) using a next-concept model (NCM).

This repository is a research work in progress. It publishes the training and
evaluation code, immutable experiment manifests, stage-gate contracts, compact
status records, and negative results. It does **not** publish raw MEG, target
panels, predicted embeddings, generated reference tables, checkpoints, W&B
caches, or protected test data.

## Goal

Mandatory: [NO_MEG_LEAK_POLICY.md](NO_MEG_LEAK_POLICY.md). Audit every fitted
ancestor, canonical recording/window, cached derivative and normalization source
before launch and at worker start. Current-split exclusion alone is insufficient.

Correction to historical results below: NCM-034 training included306/400
development sentences. Descendant results on that400-row panel, including
NCM-069, are inherited training-contaminated development diagnostics, not clean
generalization evidence.
Original scores and records remain preserved.

The current route is:

```text
raw MEG -> conformer -> MEG-conditioned representation
        -> NCM coarse-to-fine code generator -> frozen text decoder -> sentence
```

The scientific endpoint is generated `core_lexical_v1` strict content-word F1
relative to the strongest registered negative control. Training loss, cosine,
code accuracy, BERTScore, SBERT, fluency, and diversity are useful diagnostics,
but none substitutes for that endpoint.

Generation never receives target text, target VQ codes, exact text-derived ADA,
target length, sentence identity, or retrieved target sentences. Teacher-forced
labels are training labels only. The prospective final test remains closed.

## Conditioning arms

- **ADA soft prefix:** MEG-predicted semantic vectors are mapped to continuous
  NCM prefix tokens.
- **Temporal cross-attention:** a mask-aware resampler compresses the conformer
  sequence to 32 memory tokens, injected after NCM blocks 3/6/9/12.
- **Temporal soft prefix:** the same temporal sequence is resampled to 32 tokens
  and projected into NCM's native 384-dimensional prefix space, without separate
  cross-attention adapters.
- **Pooled cross-attention:** the conformer's pooled state uses the same memory
  interface as the temporal cross-attention comparator.

Every new interface repeats smoke, four-row capacity, and 32-row capacity gates.
Capacity-fitted weights are never promoted into full training.

## Current working baselines

Snapshot: **2026-11-14**. The current 278-row comparator is **T5 NCM-289,
native, seed 82, epoch 34/update 47158**, frozen before the no-ADA full-run review.
No NCM candidate has been promoted as a joint lexical/control/collapse winner
on that cohort. **NCM-206/update 60000** remains the balanced historical NCM
“varsity” reference on the older 400 development rows. These panels have
different populations and must be reported separately.

[CURRENT_BASELINE.md](CURRENT_BASELINE.md) records the exact baseline roles,
metrics, checkpoint identities, caveats and active candidates. The current
shared contrastive-only and independent semantic/temporal encoder experiments
retain 60-epoch full budgets, with at least 30 completed epochs before duration
review and all independent fitted gates preserved.

## Historical October baseline record

Snapshot: 2026-10-29. All panels below are historically development-exposed;
none is prospective test evidence. These historical working points are preserved
for provenance and are superseded by the current baseline note above.

| Working point | Panel | Matched strict F1 | Rows with hits | Circular | Shuffled | Frequency prior | Unique outputs | Interpretation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| NCM-050 epoch 43, legacy predicted-ADA | 425 | .01293 | 32 (7.53%) | .00733 | .00662 | .02679 | 95.76% | Best observed legacy point; no saved epoch-43 checkpoint |
| **NCM-069 epoch 44, direct raw-MEG** | 400 | **.01522** | **24 (6.00%)** | .00201 | .00654 | .04135 | 62.50% | Historical direct-60k working point; contaminated ancestry |
| NCM-069 epoch 46, direct raw-MEG | 400 | .01571 | 21 (5.25%) | .00664 | .00401 | .04135 | 58.75% | Slightly higher macro F1, but fewer hit rows and worse collapse |
| NCM-075 epoch 17, temporal cross-attention | 400 | .00445 | 7 (1.75%) | .00662 | .00321 | .04135 | 30.50% | Incomplete trajectory; not a baseline promotion |

At that date epoch44 was retained as the working direct baseline: it has more
content-hit rows and a substantially healthier diversity profile than the later
epoch-46 observation. This is a practical development decision after inspecting
the trajectory, not a preregistered scientific selection. The binding margin is
still negative because the frequency prior is stronger.

Semantic diagnostics at NCM-069 epoch 44 show a permutation-specific advantage:
raw BERTScore F1 is .82844 matched versus .82541 shuffled, and SBERT cosine is
.16352 versus .14107. SBERT remains essentially tied with the frequency prior,
so these diagnostics do not promote the model.

See [BASELINES_AND_CONCERNS.md](BASELINES_AND_CONCERNS.md) for the full baseline
definition, collapse trajectory, unresolved concerns, and registered next-step
hypotheses.

## Experiment registry

- [PROJECT_NCM_EXPERIMENT_HARNESS.md](PROJECT_NCM_EXPERIMENT_HARNESS.md) is the
  binding scientific contract and chronological ledger.
- [EXPERIMENT_REGISTRY.md](EXPERIMENT_REGISTRY.md) is the compact map of the
  campaign families through NCM-338, including failed and deferred branches.
- [`experiment-manifests/`](experiment-manifests/) contains the immutable
  machine-readable registrations and campaign contracts available locally.
- [`campaign-status/`](campaign-status/) contains small operational receipts and
  incumbent records. Large scientific artifacts are intentionally excluded.

## Repository layout

```text
brainncm/              conditioning modules and frozen metric definitions
scripts/               audit, registration, training, evaluation, and reporting
submit-jobs/           ARC/HTC Slurm launchers
tests/                 unit tests for masks, replay, controls, and stage logic
experiment-manifests/  immutable experiment and campaign registrations
experiment-plans/      versioned proposals and development comparison policies
campaign-status/       compact job, lineage, and incumbent receipts
```

The generator implementation comes from
[HazyResearch/ncm](https://github.com/HazyResearch/ncm) at revision
`c70274273f489abc73832b2b98584a8483b6b203`. It is intentionally not vendored
into this repository. The broader MEG code lineage is related to
[GIladland/ELF-MEG](https://github.com/GIladland/ELF-MEG).

## Setup

Python 3.10 and a CUDA-capable PyTorch environment are expected for training.
The small local requirements file contains only project-specific additions;
NCM and MEG2SEM have their own dependency stacks.

```bash
git clone https://github.com/GIladland/NCM-MEG.git
cd NCM-MEG
python -m pip install -r requirements-runtime.txt
git clone https://github.com/HazyResearch/ncm.git vendor/ncm
git -C vendor/ncm checkout c70274273f489abc73832b2b98584a8483b6b203
python -m pytest -q
```

The public repository is not a turnkey data release. ARC paths in manifests are
lineage records, not portable defaults. Before launching anything, configure
eligible MEG assets and external MEG2SEM code, then run the manifest preflight.
Detailed constraints are in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Scientific safeguards

- Never use exact text-derived representations as generation inputs.
- Never use final-test data for training, normalization, calibration, debugging,
  model selection, or demonstrations.
- Keep every registered control, seed, failed gate, and negative result.
- Use deterministic evaluation mode; `no_grad()` alone does not disable dropout.
- Distinguish infrastructure failure, incomplete optimization, invalid science,
  and a completed negative result.
- Do not change a registered run's budget, loss, controls, or stopping rule after
  inspecting its outcomes.

## License

Code authored for NCM-MEG is released under the [MIT License](LICENSE). External
models, datasets, and upstream repositories retain their own licenses and access
conditions.

