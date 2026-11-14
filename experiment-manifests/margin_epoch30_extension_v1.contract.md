# Margin objective epoch-30 extension

The user explicitly requests continuing the existing NCM-099 margin arm through
at least epoch 30. This is an outcome-aware development extension on the already
exposed Sherlock-400 validation panel. It is not a prospective confirmation and
does not authorize any protected-panel access.

The only scientific change is the fixed completion budget: 20 total epochs
(28,300 optimizer updates) becomes 30 total epochs (42,450 updates). Preserve
the exact NCM-099 model, optimizer, scheduler, RNG and sampler state; the
60,000-update cosine horizon; all losses and weights; data and row order;
controls, decoding, metrics, seed 82, and trainable parameter groups. Evaluate
all 400 validation rows after every completed epoch 21--30.

NCM-099 epochs 11--20 retain their existing registered jobs after the
epoch-10 timeout dependency is repaired. Only after epoch 20 completes may a
CPU handoff hash its exact full-state checkpoint, finalize NCM-126, and submit
the epoch-25 and epoch-30 segments. The handoff must fail closed if epoch 20 or
checkpoint replay is incomplete. NCM-126 uses a separate artifact root but
resumes the exact full state and the same W&B run ID, so the arm remains one
entry with one continuous epoch-axis trajectory.

The extension is diagnostic. Selection remains greatest strongest-control
margin, then matched strict-content F1, then earliest epoch, across all complete
epochs 1--30. Report the fixed epoch-30 endpoint as well. No result can waive
the frequency-prior control, diversity diagnostics, fitted MOTH gates, the
out-of-fold requirement for formal Stage 3, or the prospective-test lock.

