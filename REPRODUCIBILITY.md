# Reproducibility and data boundary

## What this repository contains

- model-interface and metric code authored for NCM-MEG;
- immutable experiment manifests and campaign contracts;
- Slurm launchers and runtime preflight validators;
- unit tests and compact lineage/status receipts;
- summary reports, including failures and negative results.

## What it intentionally excludes

- raw or normalized MEG;
- target panels and complete generation tables;
- predicted ADA or temporal MEG arrays;
- model, optimizer, scheduler, RNG, and sampler checkpoints;
- downloaded NCM/VQ/tokenizer weights;
- W&B caches and scheduler logs;
- protected prospective-test material.

The excluded assets are not reconstructed by the public code. Their hashes and
lineage paths in manifests document the original campaign.

## External code

The reviewed generator source is HazyResearch NCM revision:

```text
c70274273f489abc73832b2b98584a8483b6b203
```

Clone it under `vendor/ncm` or put the same revision on `PYTHONPATH`. MEG encoder
training and loading also require the separate MEG2SEM codebase used by the
original ARC campaign. External repositories retain their licenses.

## Environment

The experiment launchers record the original ARC paths for auditability. They
are not portable configuration defaults. A new site should replace paths only in
a newly registered manifest; do not rewrite completed manifests.

At minimum, provide:

- Python 3.10;
- a compatible CUDA PyTorch environment;
- Hydra and OmegaConf from `requirements-runtime.txt`;
- the pinned NCM source and XSum generator/tokenizer pair;
- an eligible MEG2SEM implementation and audited MEG assets.

Run the local tests with:

```bash
python -m pytest -q
```

The 14 November 2026 snapshot was checked in a temporary local environment:
282 tests passed and one global manifest-contract test failed at archived
scorer-only NCM-150 (`wandb.entry_role=no_new_run_scorer_only`). That global
test stops at its first incompatible manifest; it is not an exhaustive pass
over the remaining historical schemas. The historical manifest, validator and
test are preserved. Python/JSON/Slurm syntax and credential-pattern checks
passed. See the exact scope and limitations in
[the snapshot receipt](campaign-status/git_publication_20261114.json).

## Scientific launch sequence

Enforce [NO_MEG_LEAK_POLICY.md](NO_MEG_LEAK_POLICY.md): all fitted ancestors,
canonical recording identities, raw-window overlap, cached derivatives and
training-only normalization. Unknown local provenance blocks launch. Bind audit
receipts to hashes and recheck on workers. Clean direct execution additionally
calls `scripts/validate_no_meg_leak.py`. Capacity stages restart independently.

1. Read `PROJECT_NCM_EXPERIMENT_HARNESS.md` in full.
2. Register the scientific run before launch.
3. Bind source, parent, data, metric, and control hashes.
4. Run the preflight locally and again at job start.
5. Complete smoke, four-row capacity, and 32-row capacity gates in order.
6. Start full training independently from the registered initialization; never
   promote fitted capacity weights.
7. Preserve every control, seed, checkpoint receipt, failed gate, and negative
   result.

## Evaluation requirements

Free generation accepts only MEG-derived conditions or registered controls.
Use greedy decoding with CFG off unless a new decoding arm is registered. Put
every generation component in evaluation mode; `torch.no_grad()` does not turn
off dropout.

The primary score is row-macro `core_lexical_v1` strict content-word F1. For a
400-row panel, also report the exact number and percentage of matched rows with
nonzero strict overlap, all registered controls, strongest-control margin, WER,
all-word F1, per-recording operands, diversity, repetition, and deterministic
good/median/bad examples.

## Test boundary

Historical panels in this repository are development-exposed. No result here is
an untouched final-test result. A prospective final panel may be opened only
after the full registered prerequisites and lock procedure pass. Its signals,
targets, predictions, normalization, calibration, and generations must remain
unavailable before that one-time evaluation.

