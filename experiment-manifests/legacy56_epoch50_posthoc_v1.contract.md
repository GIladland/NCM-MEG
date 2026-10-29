# Legacy56 fixed post-hoc epoch-50 continuation

The user authorized continuing the existing NCM-034 lineage from epoch 20 to
epoch 50 after the Sherlock1 sessions11/12 epoch-20 diagnostic was opened.
This makes the extension post-hoc. It is an optimization/collapse diagnostic
and cannot support an untouched-test or formal held-MEG claim.

NCM-050 restores the exact NCM-034 epoch-20 full model, AdamW state, RNG state,
sampler order/cursor, and global update 81,520. It trains the unchanged 32,602
legacy training rows to exactly epoch 50/update 203,800. The principal change
is the additional 30 epochs. Bridge and NCM transformer remain trainable; the
56xy56zr encoder, VQ text autoencoder, codebooks, tokenizer, data, controls,
loss, learning rates, dropout, decoding, and seed remain unchanged.

Development evaluations at epochs 30, 40, and 50 are descriptive and cannot
select a checkpoint. Epoch 50 is the fixed endpoint. At the user's subsequent
request, the already exposed Sherlock1 sessions11/12 panel is evaluated after
every completed epoch from 21 through 50. Each epoch records strict F1 for all
registered controls, pooled and per-session results, paired-bootstrap
uncertainty, full generations, secondary metrics, and collapse diagnostics.
These post-hoc diagnostics never select a checkpoint, stop training, change an
optimizer setting, or enter any loss, normalization, calibration, or model
input. Their target text and VQ codes are scorer and teacher-forced evaluation
labels only; free generation receives predicted MEG representations or the
registered negative controls.

For scheduler reliability, the identical continuation is divided at epochs
30, 40, and 50. Each segment writes the full model, optimizer, RNG, sampler
order, cursor, metric history, and sessions11/12 history before exiting. The
next segment must resume that exact state and manifest. Segment boundaries do
not reset optimization, select a model, or change the fixed epoch-50 endpoint.

All generations use MEG-predicted ADA or registered controls. Exact ADA,
target text, and target VQ codes never enter free generation. Training text is
used only for teacher-forced labels.
