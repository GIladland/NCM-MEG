# Legacy56 Sherlock1 sessions 11/12 fixed diagnostic

The user explicitly opened Sherlock1 sessions 11 and 12 for a retrospective
diagnostic of the current NCM lineage at fixed epochs 1, 5, 10, and 15. The
panel is encoder-unseen for `56xy56zr` but historically exposed to researchers,
so it cannot support an untouched-test or final-test claim.

NCM-043 corrects the cached 425-row provenance: the cache contains exactly 217
session-11 sentence events and 208 session-12 sentence events. It writes only
frozen MEG-predicted ADA and scorer text. Target ADA in the historical CSV is
never parsed or exported.

NCM-044 evaluates all four preregistered checkpoints together. It does not
train, calibrate, select, or tune from this panel. Generation receives only
matched MEG-predicted ADA or the six registered routes: matched, within-session
circular, within-session shuffled, absent, training-mean prediction, and the
training-text frequency prior. Report strict content-word F1, the margin from
the strongest control, per-session results, all generations, secondary word
metrics, and collapse diagnostics at every epoch. The order and budget cannot
change after any panel result is viewed.
