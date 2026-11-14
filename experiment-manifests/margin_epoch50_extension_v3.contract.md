# Margin objective epoch-50 extension

The user explicitly requests continuing the existing NCM-099 likelihood-margin
arm through epoch50 after inspecting the development diversity trajectory. This
supersedes the still-pending epoch44 endpoint before NCM-126 is finalized. It is
an outcome-aware Sherlock400 diagnostic, not prospective confirmation.

The sole scientific change is the fixed completion budget: 20 total epochs
(28,300 optimizer updates) becomes 50 total epochs (70,750 updates). Resume the
exact model, optimizer, scheduler, RNG, sampler order and cursor. Preserve the
original60,000-update cosine horizon, all loss terms and weights, data, order,
controls, decoding, seed82, metrics, trainable groups and one W&B identity.

After the complete epoch20 handoff, submit sequential segments ending at
epochs25,30,35,40,45 and50. Evaluate the complete historically exposed
Sherlock400 panel after every epoch21--50. No allocation may add optimizer
updates beyond epoch50 or bypass exact-state/lineage validation.

Select by greatest strict content-word F1 margin versus the strongest control,
then matched strict content F1, then earliest epoch, across complete epochs1--50.
Report the fixed epoch50 endpoint as well. WER remains secondary. Diversity is
reported at every epoch; the observed rise to184/400 unique outputs at epoch18
is noisy rather than monotonic and does not itself select an epoch.

Preserve the epoch10 infrastructure-timeout record and continue the same W&B
run. Do not create a replacement entry or relabel the exposed400 rows as test.
