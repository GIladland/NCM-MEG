# Direct T5 control on legacy56 MEG predictions

This branch tests whether an autoregressive T5-small decoder converts the same
registered MEG-predicted ADA vectors into more diverse and literal text than the
NCM route. It never conditions generation on exact text-derived ADA, target
tokens, retrieved text, sentence identity, or protected-test data.

Each stage starts from the pinned pretrained T5-small revision
`df1b051c49625cf57a3d0d8d3863ed4d13564fe4` and a fresh 16-token continuous
ADA prefix. The full T5-small model and bridge are trainable. The 56xy56zr MEG
encoder is frozen. Training text supplies teacher-forced labels only.

The branch proceeds through two-update smoke, 5,000-update four-row capacity,
10,000-update thirty-two-row capacity, and only then full-corpus training. The
capacity gates and full 30--60 epoch saturation rule are unchanged from the
project harness. Every stage restarts from the same pretrained T5 initialization;
capacity-fitted weights are never carried into later stages.

Generation is greedy with at most 128 T5 tokens and no reference-aware decoding.
Targets are encoded without truncation and must fit the registered 128-token
limit. Matched, circular, shuffled, absent, mean-prediction, and frequency-prior
conditions use the same rows and scorer. Every evaluation records output
uniqueness, effective mode count, top-mode concentration, empty outputs, and
adjacent repetition alongside the registered strict content endpoint.

All results remain `LEGACY_EXPOSURE_AFFECTED_DIAGNOSTIC`. Sherlock1 sessions
11/12 and every protected final-test asset remain closed.
