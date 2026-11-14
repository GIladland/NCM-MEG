# Speculative MOTH full-run start

On 2026-10-31 the user explicitly requests starting plain interleaved MOTH full
training first and the indicator arm soon afterward rather than waiting for the
registered capacity32 endpoints. This is an outcome-aware execution override,
not a claim that either 10000-update gate has completed.

Both capacity32 arms have complete update4000 fitted evaluations. Plain has
matched strict F1 `0.9470543` and registered strongest-control margin
`0.8778083`. Indicator has matched strict F1 `0.9470543` and within-recording
sentence-permutation margin `0.9408043`. These exceed the capacity32 numerical
thresholds at this intermediate checkpoint.

Create explicit provisional prerequisite markers and start NCM-116 first on
the fourth authorized GPU lane. Release NCM-120 immediately after NCM-116 is
running; it may wait for the next GPU. Continue NCM-115 and NCM-119 through all
10000 registered updates. Full outputs and W&B trajectories remain provisional
until final capacity32 audits pass.

Attach CPU final-audit controllers after the existing infrastructure recovery
and corrected indicator-gate controllers. On final pass, replace the provisional
marker with a final receipt and retain the full chain. On final failure, cancel
the corresponding speculative full chain and mark every produced artifact
invalid for scientific comparison. Preserve all original gate results,
budgets, data, initialization, optimizer, seeds, controls, full endpoints and
single W&B identities. No protected data are opened.
