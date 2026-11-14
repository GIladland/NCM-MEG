# Bounded overnight content experiments, 2026-10-30

User authorization: design and queue creative experiments now, at least20 epochs
each, emphasizing strict content F1, uniqueness and fewer duplicate outputs;
consider10-second prefix/suffix-only MEG and keep compute bounded. Standard QoS
only. Existing scientific trajectories continue unchanged.

Three arms, one principal change each relative to NCM-064/NCM-075:

- `meg_margin`: original sentence MEG and temporal cross-attention, with the
  added objective `.2 * mean(relu(.2 + NLL_matched - NLL_shifted))`. Compute
  both likelihoods in deterministic NCM eval mode with gradients enabled, on
  non-dropped training rows. Negatives roll the remaining in-batch MEG memory
  by one position; exclude batches with fewer than two retained rows. The
  ordinary code CE and semantic losses retain their original training modes.
  This requires conditioning to distinguish target-code likelihoods. Teacher
  labels never enter free generation. It is a hypothesis about content and
  collapse, not a direct text-repetition penalty.
- `prefix10_only`: only the2500 samples immediately before the original raw
  sentence crop; that entire crop is excluded. Original losses are unchanged.
- `suffix10_only`: only the2500 samples immediately after the original raw
  sentence crop; that entire crop is excluded. This is an offline future-context
  diagnostic, not causal online decoding. Original losses are unchanged.

Each context arm keeps the same250Hz rate,306 channels, training-only
normalization,2500-sample padding, rows, split and true-length mask. Preserve
and report boundary clipping; keep every row, right-pad available signals and
fail on any empty crop. View creation reads H5 dimensions only for the11315
training and400 exposed validation rows. Never access protected confirmation
signals or a prospective test. No text or exact ADA enters generation. Context
may contain neighboring narrative activity; any result is context-based MEG
generation and cannot establish decoding of sentence-local neural activity.

All stages independently restart from the sealed NCM-055 epoch14/update19810
model weights, SHA2567b778f6eca7e16c4cde7f19779238241538aa2c4370e1b9e634bf5e5359febac,
with fresh seed82 optimizer and conditioning modules. Fit no final-test asset.
Use the existing temporal32-token/two-layer resampler and gated cross-attention
after NCM blocks3/6/9/12. Train the conformer, full NCM and conditioning groups;
freeze the VQ text model, codebooks and tokenizer. Preserve AdamW rates
1e-4/1e-6/3e-4, batch8, condition dropout.1 and60k cosine horizon with.1 floor.

Repeat two-update smoke with finite nonzero gradients and identical greedy
reload, independent4-row5000-update (.80/+.50) and32-row10000-update
(.50/+.25) fitted gates on the frozen NCM-060 training selections. Capacity
weights never initialize full training. Failed gates stop full training.
After passed gates, each full arm runs exactly20 complete additional epochs,
28300 updates, with no early stop or extension. These are explicit short-budget
historically exposed warm-start pilots and cannot satisfy formal Stage3.

IDs096–099 cover margin smoke/capacity4/capacity32/full20;100–103 prefix10;
104–107 suffix10. Exact full-state scheduler segments end at5/10/15/20.
Save model/optimizer/scheduler/RNG/order/cursor every250 updates and at every
epoch. Segments require the previous endpoint receipt. No optimizer reset on
resume. No automatic scientific or hyperparameter retry after failure.

Resource cap: at most two new GPU jobs concurrently, one GPU each,24GB host RAM,
four CPUs, maximum4h per segment. Margin occupies one lane; prefix10 then
suffix10 share the other. The complete authorized budget is129906 updates:
3*(2+5000+10000+28300). No broad sweep or additional seed is authorized here.
This is a total compute cap, not a promise of completion overnight.

Every full epoch saves all six registered control generations on the complete
400-row exposed validation panel and its exact94-row subset. Preserve strict
F1/precision/recall, primary strongest-control margin, exact row hits, multiset
overlap tokens, distinct overlap types, target/generated token totals, micro
precision/recall, word metrics/WER, per-recording operands, bootstrap, unique
outputs, effective modes, concentration, and adjacent-token repetition. Use the
NCM-095 `validation400/*` and `validation94/*` names and epoch axis directly in
all new training runs, in its common comparison group. Keep capacity scores in
separate fitted runs. Good/medium/bad examples follow the standing reporting
rule. No checkpoint can be promoted by diversity or fitted capacity alone.
Among observed epochs report the largest strict matched-minus-strongest-control
margin, then matched F1, then earliest epoch, and also preserve the fixed20
endpoint. Every condition and failed/negative result remains recorded.
