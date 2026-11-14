# PrincipledNCM validation-loss review

Observed 2026-11-11 10:22:12.532226+00:00. Saved development278 evaluations only; no new inference, training, selection or confirmation access. All reported native lexical and loss values within a row share epoch/update and all278 rows. Seed82 only; seed83 has not begun.

## Generated lexical endpoints alongside loss

| Family | Epoch / update | Content matched | Shuffled | Uplift | All-word matched | Shuffled | Uplift |
|---|---|---:|---:|---:|---:|---:|---:|
| O768 | 14 / 19418 | 0.010463 | 0.007043 | +0.003420 | 0.081055 | 0.067139 | +0.013917 |
| O3072 | 14 / 19418 | 0.008590 | 0.005199 | +0.003391 | 0.083260 | 0.066186 | +0.017074 |
| DIRECT | 14 / 19418 | 0.003537 | 0.004425 | -0.000888 | 0.084698 | 0.067181 | +0.017517 |
| T5O768 | 20 / 27740 | 0.002872 | 0.005124 | -0.002253 | 0.071751 | 0.061970 | +0.009781 |

All latest content-F1 margins against the strongest registered control remain negative. No model is promoted by the loss review. Epoch14 and20 are unequal budgets, and both remain far short of the fixed60-epoch endpoint.

## Whole-sentence collapse

| Family | Most repeated output (count/278) | Top1 / top5 / top10 | Shared-output rows | Unique / effective modes | Generated words / content types | Correct tokens / types / hit rows |
|---|---|---|---:|---|---|---|
| O768 | That is very interesting (54/278) | 19.42% / 60.79% / 74.10% | 89.93% | 56 / 20.44 | 112 / 85 | 9 / 4 / 8 |
| O3072 | It is very clear (84/278) | 30.22% / 62.95% / 78.78% | 90.65% | 49 / 16.12 | 123 / 92 | 7 / 2 / 7 |
| DIRECT | It is very clear (78/278) | 28.06% / 68.35% / 77.34% | 92.09% | 48 / 15.03 | 123 / 99 | 3 / 3 / 3 |
| T5O768 | I have a very good savage of a savage savage (43/278) | 15.47% / 43.17% / 56.83% | 84.53% | 77 / 36.10 | 72 / 41 | 4 / 4 / 4 |

Raw and case/whitespace-normalized concentration statistics agree at these checkpoints. Full raw strings and normalized counts are retained in the source snapshot. Diversity and correctly recovered vocabulary are separate quantities.

## Validation cross entropy

NCM: position-weighted CE over all200 codes, with all9 levels retained. T5: nonpadding token CE. Values are in eval mode; they are not the total multi-term training objective. NCM/T5 target spaces differ, so their CE magnitudes cannot rank the decoders.

| Family | Epoch1 matched | Latest matched | Latest shuffled | Shuffle−matched | Duration-matched | Duration−matched | Training32 eval probe |
|---|---:|---:|---:|---:|---:|---:|---:|
| O768 | 1.888114 | 1.476915 | 1.508338 | +0.031423 | 1.479079 | +0.002164 | 0.951366 |
| O3072 | 1.862659 | 1.468272 | 1.495826 | +0.027554 | 1.469006 | +0.000734 | 0.927791 |
| DIRECT | 1.887844 | 1.473866 | 1.499416 | +0.025550 | 1.474937 | +0.001071 | 0.950685 |
| T5O768 | 4.237033 | 4.022572 | 4.369841 | +0.347269 | 4.056072 | +0.033500 | 3.773765 |

All three NCM validation matched CEs reach their lowest observed value at epoch14 and have continued falling over the last several epochs. T5 reached its lowest observed value3.995140 at epoch17, then varied around4.00; epoch20 is4.022572. This is a plateau/small uptick, not an automatic stopping rule. Full60 budgets remain unchanged.

The NCM shuffle advantages are positive but much smaller against duration-matched MEG. Falling code CE has not yet resolved weak content recovery or repeated-sentence collapse. Keep generated strict-content F1 relative to the strongest registered control as the selection endpoint.

## O768

Epoch14, update19418; manifest SHA256 bf7967e169b8d9a448623da754a6693cf5e0891d1256e2878c7bd13717afdbe3; model-state SHA256 2c28258a3c9cd1fb634f4e5487d98eb147b6ff2831ee7e6b74f328f680f2aebc.

### Every generated control

| Condition | Content F1 | All-word F1 |
|---|---:|---:|
| absent | 0.00275234 | 0.07381161 |
| circular | 0.00690305 | 0.06988419 |
| duration_matched | 0.01114537 | 0.08121059 |
| frequency_prior | 0.04328148 | 0.02766418 |
| matched | 0.01046332 | 0.08105535 |
| mean_prediction | 0.04359941 | 0.07097501 |
| shuffled | 0.00704294 | 0.06713875 |

Most repeated sentences:

- 'That is very interesting': 54/278
- 'It is very clear': 45/278
- 'It is very said Holmes': 31/278

Adjacent repeated-word rows: 19.42%; empty rows: 0.00%.

### Complete-epoch training objective

These are full training-epoch means with train-mode dropout, not eval-mode probe losses or sampled minibatches. The held-validation objective currently reports CE, rather than a full held sum of all auxiliary training terms.

| Component | Raw | Weighted |
|---|---:|---:|
| code_CE | 1.129897 | 1.129897 |
| cosine | 0.173404 | 0.520211 |
| contrastive | 1.841549 | 3.683097 |
| strict_presence | 0.446901 | 0.089380 |

Total training objective: 5.422585.

### Every CE-conditioning control

| Condition | Absolute validation CE | Control−matched |
|---|---:|---:|
| absent | 1.501538 | +0.024622 |
| circular | 1.502992 | +0.026077 |
| duration_matched | 1.479079 | +0.002164 |
| matched | 1.476915 | +0.000000 |
| mean_prediction | 1.490727 | +0.013811 |
| shuffled | 1.508338 | +0.031423 |

Frequency-prior output strings have no CE-conditioning route; their generated lexical score remains above. Every recording-specific loss/control trajectory is preserved in the source JSON.

### All nine refinement levels

| Level | Matched | Shuffled | Shuffle−matched | Duration-matched | Circular | Absent | Training mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| L0 | 6.172766 | 6.826433 | +0.653667 | 6.195262 | 6.661774 | 6.415221 | 6.513433 |
| L1 | 2.097772 | 2.261828 | +0.164056 | 2.114075 | 2.293612 | 2.166861 | 2.170264 |
| L2 | 1.961311 | 2.018499 | +0.057188 | 1.968628 | 1.998282 | 1.983784 | 1.990944 |
| L3 | 1.592275 | 1.605416 | +0.013141 | 1.593370 | 1.612555 | 1.602071 | 1.601560 |
| L4 | 1.457659 | 1.468115 | +0.010456 | 1.460581 | 1.467177 | 1.469659 | 1.460970 |
| L5 | 2.253433 | 2.266063 | +0.012630 | 2.253107 | 2.261069 | 2.274459 | 2.257641 |
| L6 | 1.327461 | 1.336217 | +0.008756 | 1.327806 | 1.336606 | 1.343998 | 1.331962 |
| L7 | 1.145687 | 1.169629 | +0.023942 | 1.146846 | 1.163422 | 1.176005 | 1.150310 |
| L8 | 0.836494 | 0.839709 | +0.003215 | 0.837516 | 0.837322 | 0.850029 | 0.837199 |
## O3072

Epoch14, update19418; manifest SHA256 18cf2e4be94db1592348b80286c9a7df3485d9cb602def1c0d87e652f106c27b; model-state SHA256 946a76333f2e9a9827565a2aaf746668b212e0687365cb24fc6e84edbcfe0873.

### Every generated control

| Condition | Content F1 | All-word F1 |
|---|---:|---:|
| absent | 0.00220733 | 0.11580330 |
| circular | 0.00469339 | 0.06685761 |
| duration_matched | 0.00678626 | 0.08118791 |
| frequency_prior | 0.04328148 | 0.02766418 |
| matched | 0.00859027 | 0.08326016 |
| mean_prediction | 0.00242663 | 0.07356354 |
| shuffled | 0.00519896 | 0.06618618 |

Most repeated sentences:

- 'It is very clear': 84/278
- 'It is very clear Holmes': 34/278
- 'That is a very very strong message and I is my mind': 26/278

Adjacent repeated-word rows: 28.42%; empty rows: 0.00%.

### Complete-epoch training objective

These are full training-epoch means with train-mode dropout, not eval-mode probe losses or sampled minibatches. The held-validation objective currently reports CE, rather than a full held sum of all auxiliary training terms.

| Component | Raw | Weighted |
|---|---:|---:|
| code_CE | 1.106724 | 1.106724 |
| cosine | 0.167212 | 0.501635 |
| contrastive | 1.877964 | 3.755927 |
| strict_presence | 0.457848 | 0.091570 |

Total training objective: 5.455855.

### Every CE-conditioning control

| Condition | Absolute validation CE | Control−matched |
|---|---:|---:|
| absent | 1.485599 | +0.017326 |
| circular | 1.492615 | +0.024342 |
| duration_matched | 1.469006 | +0.000734 |
| matched | 1.468272 | +0.000000 |
| mean_prediction | 1.479813 | +0.011541 |
| shuffled | 1.495826 | +0.027554 |

Frequency-prior output strings have no CE-conditioning route; their generated lexical score remains above. Every recording-specific loss/control trajectory is preserved in the source JSON.

### All nine refinement levels

| Level | Matched | Shuffled | Shuffle−matched | Duration-matched | Circular | Absent | Training mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| L0 | 6.128568 | 6.767382 | +0.638814 | 6.137671 | 6.616307 | 6.372644 | 6.433769 |
| L1 | 2.094362 | 2.260510 | +0.166149 | 2.103278 | 2.272664 | 2.142265 | 2.173526 |
| L2 | 1.949289 | 2.001357 | +0.052068 | 1.951220 | 1.983014 | 1.961271 | 1.973460 |
| L3 | 1.586010 | 1.598405 | +0.012394 | 1.584177 | 1.604978 | 1.596418 | 1.593721 |
| L4 | 1.455047 | 1.462987 | +0.007940 | 1.456309 | 1.465060 | 1.463899 | 1.458200 |
| L5 | 2.241330 | 2.249907 | +0.008577 | 2.242130 | 2.248933 | 2.250097 | 2.243046 |
| L6 | 1.328028 | 1.331355 | +0.003327 | 1.328490 | 1.334305 | 1.341118 | 1.328863 |
| L7 | 1.143822 | 1.160077 | +0.016255 | 1.143932 | 1.156885 | 1.161932 | 1.146935 |
| L8 | 0.817744 | 0.820368 | +0.002624 | 0.817701 | 0.820318 | 0.825821 | 0.817823 |
## DIRECT

Epoch14, update19418; manifest SHA256 7459c9b052120dc702895a718e49933d4c73e8d2a63f88abea6b1a53ab1855b6; model-state SHA256 001a05250c49a0480bba2c37c9cd17e64b215e2c69bd227e772e81bb922b548a.

### Every generated control

| Condition | Content F1 | All-word F1 |
|---|---:|---:|
| absent | 0.00242663 | 0.07381161 |
| circular | 0.00302615 | 0.06971269 |
| duration_matched | 0.00127283 | 0.07872269 |
| frequency_prior | 0.04328148 | 0.02766418 |
| matched | 0.00353717 | 0.08469832 |
| mean_prediction | 0.00242663 | 0.09096933 |
| shuffled | 0.00442503 | 0.06718100 |

Most repeated sentences:

- 'It is very clear': 78/278
- 'That is very interesting': 53/278
- 'It is a very and simple message to it is my mind': 25/278

Adjacent repeated-word rows: 16.55%; empty rows: 0.00%.

### Complete-epoch training objective

These are full training-epoch means with train-mode dropout, not eval-mode probe losses or sampled minibatches. The held-validation objective currently reports CE, rather than a full held sum of all auxiliary training terms.

| Component | Raw | Weighted |
|---|---:|---:|
| code_CE | 1.129911 | 1.129911 |
| cosine | 0.171380 | 0.514140 |
| contrastive | 1.850276 | 3.700551 |
| strict_presence | 0.000000 | 0.000000 |

Total training objective: 5.344602.

### Every CE-conditioning control

| Condition | Absolute validation CE | Control−matched |
|---|---:|---:|
| absent | 1.497628 | +0.023762 |
| circular | 1.496089 | +0.022223 |
| duration_matched | 1.474937 | +0.001071 |
| matched | 1.473866 | +0.000000 |
| mean_prediction | 1.484780 | +0.010913 |
| shuffled | 1.499416 | +0.025550 |

Frequency-prior output strings have no CE-conditioning route; their generated lexical score remains above. Every recording-specific loss/control trajectory is preserved in the source JSON.

### All nine refinement levels

| Level | Matched | Shuffled | Shuffle−matched | Duration-matched | Circular | Absent | Training mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| L0 | 6.134687 | 6.801726 | +0.667039 | 6.157631 | 6.636547 | 6.422050 | 6.420949 |
| L1 | 2.115018 | 2.242679 | +0.127661 | 2.111520 | 2.265857 | 2.165112 | 2.162160 |
| L2 | 1.955500 | 1.999039 | +0.043538 | 1.958679 | 1.982235 | 1.974764 | 1.976425 |
| L3 | 1.590329 | 1.598523 | +0.008194 | 1.589734 | 1.605384 | 1.599803 | 1.595397 |
| L4 | 1.463208 | 1.469442 | +0.006234 | 1.463565 | 1.470252 | 1.469153 | 1.463090 |
| L5 | 2.248520 | 2.257938 | +0.009417 | 2.249883 | 2.257278 | 2.268598 | 2.254201 |
| L6 | 1.323732 | 1.329778 | +0.006045 | 1.325054 | 1.329806 | 1.336219 | 1.326936 |
| L7 | 1.142031 | 1.154414 | +0.012383 | 1.142371 | 1.153923 | 1.175950 | 1.147375 |
| L8 | 0.832466 | 0.833872 | +0.001406 | 0.832915 | 0.832788 | 0.844548 | 0.832737 |
## T5O768

Epoch20, update27740; manifest SHA256 98e45275d27af68f8ffc3ebbfcd93f0a1464e3d347caa997e4babe1ed3a20eb8; model-state SHA256 2f92a79a1a405d21198078c5820e4516bab88d43ced5d3f55a72bbdbe9c3e8f8.

### Every generated control

| Condition | Content F1 | All-word F1 |
|---|---:|---:|
| absent | 0.00970367 | 0.06297828 |
| circular | 0.00449095 | 0.06824239 |
| duration_matched | 0.00239808 | 0.06949594 |
| frequency_prior | 0.04328148 | 0.02766418 |
| matched | 0.00287155 | 0.07175139 |
| mean_prediction | 0.00391687 | 0.06682693 |
| shuffled | 0.00512447 | 0.06197026 |

Most repeated sentences:

- 'I have a very good savage of a savage savage': 43/278
- 'I have a snort of a snort': 26/278
- 'I have a very good savage and a very good savage savage': 25/278

Adjacent repeated-word rows: 35.25%; empty rows: 0.00%.

### Complete-epoch training objective

These are full training-epoch means with train-mode dropout, not eval-mode probe losses or sampled minibatches. The held-validation objective currently reports CE, rather than a full held sum of all auxiliary training terms.

| Component | Raw | Weighted |
|---|---:|---:|
| code_CE | 3.925660 | 3.925660 |
| cosine | 0.191994 | 0.575982 |
| contrastive | 1.713091 | 3.426182 |
| strict_presence | 0.421885 | 0.084377 |

Total training objective: 8.012200.

### Every CE-conditioning control

| Condition | Absolute validation CE | Control−matched |
|---|---:|---:|
| absent | 4.093733 | +0.071161 |
| circular | 4.313961 | +0.291389 |
| duration_matched | 4.056072 | +0.033500 |
| matched | 4.022572 | +0.000000 |
| mean_prediction | 4.220001 | +0.197429 |
| shuffled | 4.369841 | +0.347269 |

Frequency-prior output strings have no CE-conditioning route; their generated lexical score remains above. Every recording-specific loss/control trajectory is preserved in the source JSON.


## Provenance

Source: campaign-status/principled_start_20261110/loss_and_scheduling_review_20261111.json. SHA256 e95f3334a1bd4e06f3511bf6349c080445dc72fc5ba026f58b5b1c51b580ccac. No protected confirmation data were read. This report does not alter models, controls, thresholds, epoch selection, seeds or60-epoch budgets.
