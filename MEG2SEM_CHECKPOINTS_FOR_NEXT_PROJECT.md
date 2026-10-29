# MEG2SEM Checkpoints for the Next Project

Snapshot: 2026-10-25

Use **PBD-038 epoch 24** as the default MEG2SEM parent. The alternatives below are useful for specific comparisons, but none of the current checkpoints has established held-MEG content-word generation. Confirmed held-MEG literal-vocabulary recovery remains zero.

## Recommended default

### PBD-038, epoch 24 — current downstream/generation parent

- Role: default checkpoint for bridge training and generation experiments.
- Why: this is the retained parent used by the downstream PBD-051+ work and PBD-060.
- Evidence status: trained without MEG leakage, but selected using the 400-row development panel; treat it as development-exposed.
- Limitation: it is not evidence that literal content words can be reconstructed.
- W&B: <https://wandb.ai/pnpl/Principled_BrainDiffusion/runs/pbd038_9155498>

```text
/data/engs-pnpl/glandau/elf-runs/pbd038_pbd033_cosine3_20261023/run_9155498/checkpoints/content/PBD-038 | PBD033 cosine weight 3 | short Sherlock-epoch=24-epoch_content_set_ndcg_margin_worst_control=-0.0628.ckpt
```

SHA-256:

```text
6aac365a1b20825efff61760c58a853826578cbc87e1732f303b7c062d242c82
```

## Objective-specific alternatives

| Use | Checkpoint | Best observed result | Important limitation |
|---|---|---:|---|
| Strict lexical-ranking comparison | PBD-026 epoch 20 | content nDCG: matched 0.195847 vs circular 0.181156; margin +0.014691 over 350 eligible sentences | Did not beat the frequency prior; diagnostic rather than a reliable literal decoder |
| Sentence-semantic/retrieval baseline | PBD-001 epoch 22 | sentence nDCG 0.1869 | Failed the literal-word gate |
| Pure cosine/geometry baseline | PBD-026 epoch 28 | median validation cosine 0.7823 | Prefer this only when optimizing geometry, not generation |

### PBD-026, epoch 20 — lexical-ranking checkpoint

```text
/data/engs-pnpl/glandau/elf-runs/pbd026_legacy_siglip_vicreg_20261022/run_9148258/checkpoints/content/PBD-026 | legacy SigLIP VICReg objective | short Sherlock-epoch=20-epoch_content_set_ndcg_margin_circular=0.0143.ckpt
```

SHA-256:

```text
b0f9aa1d90ff1a7ea6d2603633f4859ec7f1178c2afdec37ceb7db9564a96964
```

W&B: <https://wandb.ai/pnpl/Principled_BrainDiffusion/runs/pbd026_9148258>

### PBD-001, epoch 22 — sentence-semantic checkpoint

```text
/data/engs-pnpl/glandau/elf-runs/pbd001_simple_sentence_meg2sem_20261018/continuation_9134604/checkpoints/PBD-001 | simple sentences + one-word probe | Sherlock1-9-epoch=22-val_nDCG_epoch=0.1869.ckpt
```

SHA-256:

```text
f71225f7b17753f62e0a6080b84f7b562df05f7cf3c0b16c66be39e7dd80e238
```

### PBD-026, epoch 28 — cosine checkpoint

```text
/data/engs-pnpl/glandau/elf-runs/pbd026_legacy_siglip_vicreg_20261022/run_9148258/checkpoints/cosine/PBD-026 | legacy SigLIP VICReg objective | short Sherlock-epoch=28-val_cosine_median_epoch=0.7823.ckpt
```

## Reuse rules

1. Start bridge/generation experiments from PBD-038 epoch 24 unless the experiment explicitly targets lexical ranking or embedding geometry.
2. Report matched predictions against within-recording circular or shuffled controls and an absent-input control. Exact ADA is an oracle comparison only.
3. Preserve the split and evidence labels. Do not present results fitted or selected on the 400-row development panel as held-out evidence.
4. Do not promote historical MOTH checkpoints as clean parents; they are contaminated for this purpose.
5. Do not claim content-word reconstruction until decoded generations beat the controls on genuinely held MEG.

## Pending candidate

PBD-060 jointly fine-tunes PBD-038, the bridge, and ELF-M on the same 400 development rows. It is a train-sanity experiment and is **not yet a promoted replacement** for PBD-038. Promote it only after the control evaluation is complete and the evidence remains clearly labeled as same-row fitted unless evaluated on untouched MEG.
