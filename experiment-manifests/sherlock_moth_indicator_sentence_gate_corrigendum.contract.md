# Sherlock + MOTH indicator fitted-gate corrigendum

## Status and authorization

This is an explicitly user-authorized, outcome-aware correction registered on
2026-10-31 after inspecting NCM-118. It is not prospective confirmation and
does not rewrite the original result. The user clarifies that learning dataset
identity is the intended function of the indicator and instructs us to check
capacity32 quickly and then run the full Sherlock + MOTH experiment.

## Semantic correction

For fitted dataset-indicator gates only, the absent-MEG route retains the
dataset ID by design and therefore measures the learned dataset prior. It is a
mandatory reported diagnostic, but it does not test sentence identification
given the dataset and is not a blocking fitted-gate control.

The blocking sentence-identification control is the stronger of circular and
shuffled MEG. Both routes reassign MEG within recording while preserving the
scored row's dataset indicator. Keep the original numeric thresholds:

- capacity4: matched strict content F1 at least 0.8 and matched minus the
  strongest within-recording permutation at least 0.5;
- capacity32: matched strict content F1 at least 0.5 and matched minus the
  strongest within-recording permutation at least 0.25.

NCM-118 passes the corrected capacity4 gate: matched `0.9642857143`, circular
`0`, shuffled `0`, and corrected margin `0.9642857143`. Its absent-MEG score
`0.5` remains reported as the dataset-prior diagnostic.

## Unchanged science and execution

Preserve the registered NCM-119 and NCM-120 data, natural sampling, model,
initialization, trainable groups, optimizer, seeds, update budgets, all control
generations, full-run fixed endpoint, and one shared W&B identity. No fitted
weights promote into the next stage. MOTH validation/test and any protected
panel remain closed. Sherlock400 remains historically development-exposed and
is diagnostic only during the fixed full run.

Run NCM-119 through all10000 updates. A CPU controller may create its
`PASSED_FITTED.json` only after verifying the exact manifest lineage, endpoint,
within-recording permutation mode, and corrected thresholds. Only then release
the held NCM-120 60000-update chain. Infrastructure interruption may use the
already-registered exact-resume path without changing the optimizer budget.

W&B must retain one run, `ncm120-sherlock-moth-indicator-s82`. Add explicit
gate summary names for sentence-permutation margin and absent dataset-prior F1;
do not replace or hide the originally logged strongest-control result.
