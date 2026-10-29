# Contrastive-condition NCM on legacy56 MEG predictions

This branch asks whether explicit condition dependence reduces the partial mode
collapse seen during ordinary bridge-plus-NCM training. It retains the released
XSum NCM/VQ initialization, the 16-token ADA bridge, the registered data split,
optimizer, condition dropout, greedy decoding, and all generation controls.

The sole model-training change is a fixed ranking term against one seeded
within-recording shuffled MEG-predicted ADA input. For every non-dropped row,
the target-code negative log likelihood under matched ADA is required to beat
the shuffled-condition loss by `0.20`. The hinge term has weight `0.20` and
stops contributing after the margin is reached. The ordinary teacher-forced
matched loss remains the principal optimization term. Capacity panels use the
registered global derangement only when within-recording derangement is
impossible. No target-derived representation enters either route.

The bridge and entire NCM next-concept transformer are trainable. The VQ text
encoder, decoder, residual quantizer, codebooks, tokenizer, and MEG encoder are
frozen. The branch repeats smoke, four-row capacity, and thirty-two-row capacity
from the released initialization before any 30--60 epoch full-corpus run.

Every evaluation preserves all generations and reports strict content metrics
plus uniqueness, effective modes, top-mode concentration, empty outputs, and
adjacent repetition. Collapse diagnostics are descriptive; the registered
selection endpoint remains strict content-word F1 relative to the strongest
control.

All evidence remains `LEGACY_EXPOSURE_AFFECTED_DIAGNOSTIC`. Protected test data
and Sherlock1 sessions 11/12 remain closed.
