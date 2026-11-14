# Current seed82 loss trajectories

Observed 2026-11-12T11:42:18.360193+00:00. Existing telemetry only; no inference, model selection, or protected-panel access.

## Full-corpus runs

| Family | Latest / target | Train code/token CE first→latest | Total objective first→latest | Validation matched first→minimum(epoch)→latest | Latest shuffled | Latest shuffle−matched | Recent matched slope/epoch |
|---|---:|---:|---:|---:|---:|---:|---:|
| O768 | 30/60 | 2.169766→0.867164 (-60.0%) | 7.027821→4.705759 (-33.0%) | 1.888114→1.437930(e27)→1.439450 | 1.474969 | +0.035519 | 0.0001895 |
| O3072 | 28/60 | 2.128616→0.864228 (-59.4%) | 7.007546→4.845204 (-30.9%) | 1.862659→1.437197(e27)→1.441768 | 1.472778 | +0.031010 | 0.0006187 |
| DIRECT | 28/60 | 2.168577→0.887215 (-59.1%) | 6.898707→4.693490 (-32.0%) | 1.887844→1.435877(e27)→1.441032 | 1.466220 | +0.025187 | -0.0000342 |
| T5O768 | 35/60 | 4.559759→3.800913 (-16.6%) | 9.434503→7.492608 (-20.6%) | 4.237033→3.995140(e17)→4.018080 | 4.499299 | +0.481219 | 0.0022373 |

Recent slope is ordinary least squares over the last five completed validation epochs. Negative means the matched validation loss is still falling.

## Latest complete-epoch training decomposition

| Family | Code/token | 3× cosine | 2× contrastive | .2× strict | Total | ADA share of total |
|---|---:|---:|---:|---:|---:|---:|
| O768 | 0.867164 | 0.628973 | 3.133958 | 0.075665 | 4.705759 | 80.0% |
| O3072 | 0.864228 | 0.592898 | 3.305360 | 0.082718 | 4.845204 | 80.5% |
| DIRECT | 0.887215 | 0.619196 | 3.187079 | 0.000000 | 4.693490 | 81.1% |
| T5O768 | 3.800913 | 0.659456 | 2.959555 | 0.072684 | 7.492608 | 48.3% |

The ADA share is a scalar-objective share, not a gradient-norm or causal contribution estimate.

## New ablations

These are fitted smoke/capacity stages unless a full60 row exists. Their loss trajectories do not establish held-MEG performance.

| Family | Furthest started stage | Progress | Code CE first→latest | Total first→latest | Status |
|---|---|---:|---:|---:|---|
| NAD_COMBINED | capacity32 (NCM-297) | 10000 updates/epochs logged | 3.036470→0.438349 | 3.174906→0.438349 | PASSED |
| NAD_POOLED | capacity32 (NCM-305) | 4155 updates/epochs logged | 3.007197→0.480939 | 3.007197→0.480939 | running |
| NAD_TEMPORAL | capacity4 (NCM-312) | 5000 updates/epochs logged | 3.031618→0.503990 | 3.031618→0.503990 | PASSED |
| NAD_CONTRASTIVE | capacity4 (NCM-320) | 5000 updates/epochs logged | 3.167689→0.502072 | 6.033217→0.505532 | PASSED |

Seed83 is deferred. All full60 targets remain 60 epochs for seed82; missing seed83 does not convert development comparisons into replicated evidence.
