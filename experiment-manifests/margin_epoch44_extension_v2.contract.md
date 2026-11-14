# Margin objective epoch-44 extension

The user explicitly requests continuing the existing NCM-099 likelihood-margin
arm through at least epoch 44 after inspecting its development trajectory. This
is an outcome-aware extension on the historically exposed Sherlock400 panel,
not prospective confirmation and not authorization to open protected data.

The sole scientific change is the fixed completion budget: 20 total epochs
(28,300 optimizer updates) becomes 44 total epochs (62,260 updates). Resume the
exact NCM-099 model, optimizer, scheduler, RNG, sampler order and cursor. Keep
the original 60,000-update cosine horizon, all losses and weights, data and row
order, controls, decoding, seed82, metrics, trainable groups and one W&B run
identity. Evaluate all400 development rows after every completed epoch21--44.

The already registered epochs11--20 and exact epoch20 handoff remain unchanged.
Only after the complete epoch20 endpoint may NCM-126 be finalized. Submit fixed
segments ending at epochs25,30,35,40 and44, each dependent on the preceding
segment. Every allocation must fail closed on incomplete state or lineage and
may resume only the exact checkpoint; no optimizer update may be added beyond
epoch44.

Selection remains greatest strict content-word F1 margin versus the strongest
registered control, then matched strict content F1, then earliest epoch, across
all complete epochs1--44. Also report the fixed epoch44 endpoint. WER is a
secondary diagnostic: lower WER may support fluency/sequence similarity but
cannot replace content-word uplift, hit counts, diversity, or collapse checks.

The current W&B `Crashed` badge traces to the epoch10 allocation timing out
after its complete endpoint was written. Preserve that infrastructure history
and continue the same run ID; do not create a replacement W&B entry.
