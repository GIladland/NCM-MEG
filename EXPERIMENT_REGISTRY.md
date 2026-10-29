# NCM-MEG experiment registry

Snapshot date: 2026-10-29.

This is a compact index. The binding definitions, hashes, stage gates, failures,
and exact status vocabulary are in
[PROJECT_NCM_EXPERIMENT_HARNESS.md](PROJECT_NCM_EXPERIMENT_HARNESS.md).
Machine-readable registrations are under [`experiment-manifests/`](experiment-manifests/).

## Campaign map

| IDs | Campaign | What was tested | Evidence state |
| --- | --- | --- | --- |
| NCM-001–004 | Initial predicted-ADA route | Asset audit, smoke, 4-row and 32-row soft-prefix capacity | Audit and fitted gates passed |
| NCM-005–016 | Initial full-data adaptation | Bridge-only, LoRA, full NCM, and full-stack pilots plus operational recoveries | Negative/incomplete validation pilots; failures preserved |
| NCM-017–019 | Cached legacy high-cosine diagnostic | Sentence-disjoint legacy cache and full-stack adaptation | Exposure-affected negative diagnostic |
| NCM-020–034 | Full legacy56 corpus | Original-corpus export, staged bridge/NCM/VQ arms, one-epoch pilot, continuation to epoch 20 | Development-exposed diagnostic lineage |
| NCM-035–042 | Generator/loss alternatives | Direct T5 and matched-versus-shuffled contrastive NCM branches | Fitted gates passed; full branches remain separate |
| NCM-043–045 | Sherlock1 sessions 11/12 | Corrected panel construction and fixed-checkpoint diagnostics | Historically exposed, observation-only |
| NCM-046–055 | Direct raw-MEG 60k | Fresh conformer + inherited bridge/NCM, fitted gates, full400 plus held94 trajectory | NCM-055 reached 60k; archived generations had active inference dropout |
| NCM-056–057 | Semantic and aligned comparisons | BERTScore and raw-MEG epoch9 versus legacy epoch40 | Offline post-hoc diagnostics |
| NCM-058–059 | Saturation extensions | Minimum epoch50, maximum epoch100 duration registrations | NCM-059 superseded before launch by deterministic correction |
| NCM-060–068 | Temporal versus pooled cross-attention | Source audit, paired smoke/capacity gates, two-epoch pilots, comparison | Paired architecture pilot completed |
| NCM-069 | Corrected direct-60k continuation | Exact NCM-055 state with deterministic eval-mode generation | Epochs43–46 complete; continuation to >=50 queued |
| NCM-070–074 | Saved-generation diagnostics | Epoch14, epoch43, epoch24/26, and epoch29 metrics/examples | Offline post-hoc diagnostics |
| NCM-075 | Temporal cross-attention to epoch50 | Exact NCM-064 continuation with deterministic evaluation every epoch | Epoch17 complete; trajectory active |
| NCM-076 | W&B comparison view | Common epoch-indexed temporal/direct metric namespace | Visualization only |
| NCM-077–088 | Bilateral-five-second pooled MEG | Asset audit, operational recovery, fitted gates, pilot, epoch50 controller | Corrected smoke passed; fitted chain active |
| NCM-089–090 | Direct epoch44 semantic diagnostics | Frozen BERTScore and SBERT scorers on all six conditions | Completed; semantic metrics remain secondary |
| NCM-091–094 | Temporal MEG soft prefix | New prefix interface, repeated gates, fixed epoch50 trajectory | Smoke passed; capacity4 active; later stages fail-closed |

Some IDs are operational replacements or dependent controllers and therefore do
not have a standalone local JSON until their prerequisite endpoint exists. The
chronological harness preserves those decisions and explains every gap.

## Current baselines

1. **Working direct raw-MEG baseline:** NCM-069 epoch44 on the exposed full400
   panel. Matched strict F1 .0152239, 24/400 rows with hits, unique fraction
   .6250, effective modes 168.19, top-1 fraction .0725.
2. **Legacy development incumbent:** NCM-050 epoch43 on the exposed 425-row
   Sherlock1 sessions11/12 panel. Matched strict F1 .0129322 and 32/425 hit rows.
   Epoch43 has saved strings/metrics but no saved checkpoint; epoch40 is the best
   preserved reusable checkpoint.
3. **Binding scientific status:** neither baseline beats its strongest registered
   control. Neither is a formal Stage-3 or final-test pass.

These panels differ in population and training lineage. Raw scores across them
are descriptive; compare rates and controls, not only the headline F1.

## Active snapshot

- NCM-069 deterministic direct continuation: epochs43–46 complete; next standard-
  QoS segment targets epoch50 and may continue to epoch100 if unsaturated.
- NCM-075 temporal cross-attention: epochs through17 complete; epoch22 pending.
- NCM-091 temporal-prefix smoke: passed with finite gradients and identical
  checkpoint replay; NCM-092 capacity4 is running.
- NCM-084 bilateral-5s pooled smoke: passed; NCM-085 capacity4 is pending.

This snapshot will age. Scheduler state is operational metadata; scientific
results only change when a registered endpoint writes a complete receipt.

## Publication boundary

The repository tracks code, contracts, manifests, compact receipts, and summary
reports. It intentionally excludes checkpoints, raw MEG, cached predicted ADA,
temporal tensors, target panels, full generation tables, W&B directories, and
cluster logs. Their immutable hashes and registered paths remain in manifests.

