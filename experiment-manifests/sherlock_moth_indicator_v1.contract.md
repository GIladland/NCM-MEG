# Sherlock/MOTH dataset-indicator comparison

Registered 2026-10-30 after the user's explicit instruction to run the indicator
experiment. Historical Sherlock400 remains exposed development data. MOTH
val110, MOTH test26, old confirmation signals and prospective final test remain
unavailable. The user rejects 50/50 sampling. Similarity-based weighting is a
separate idea and is not implemented in this comparison.

## Experimental pair

NCM-113/114/115/116 operationally replace unstarted NCM-109/110/111/112.
Source inspection found the old trainer requires PASSED_FITTED even after smoke
and the old manifests name PASSED.json whereas the trainer emits
PASSED_FITTED.json. Preserve the original manifests and cancel only their
verified unstarted pending GPU jobs after recording the replacement mapping.
The replacement fixes these prerequisite interfaces and W&B presentation;
training science, rows, shuffled order, initialization, losses and budget match
the registered natural-mixture recipe exactly.

NCM-117/118/119/120 repeat the same four stages with a dataset indicator. The
sole scientific change relative to NCM-113–116 is a zero-initialized learned
2x16x384 bias added to the 16 active predicted-MEG bridge prefix tokens.
Sherlock=0 and MOTH=1 come only from audited source membership. There are no
extra prefix positions. The other 496 positions remain padded and masked.
No chapter, sentence ID, acquisition timestamp, target text, target length,
target ADA, target codes or retrieved sentence enters free generation.

The ID is deliberately present on every generated route, including absent MEG
and training condition dropout. Thus absent measures the learned dataset-only
language prior. Circular and shuffled controls reassign predicted MEG only;
the scored row's correct dataset ID stays fixed even under global capacity
derangements. Mean prediction uses the same training-union mean as the paired
comparator and retains each target row's dataset ID. Frequency prior remains
the identical mixed-training lexical baseline. All six controls remain in the
strongest-control margin. An apparent benefit from the dataset prior alone
cannot establish MEG-dependent content.

## Data, initialization and fitting

Use the exact NCM-108 train-only audit/READY receipt and saved selections:
11,315 Sherlock plus 2,652 MOTH training rows, natural union13967, one seed82
randperm without replacement per epoch. Existing domain-specific training-only
normalization and true-length masks remain unchanged. No balancing,
oversampling, similarity weighting, row filtering or additional datasets.

Both arms use fresh seed82 conformers and the identical fixed NCM-034 epoch20
bridge/NCM/VQ state. The indicator uses zeros and consumes no RNG, preserving
the paired base-model initialization. Each gate and full run starts
independently; no fitted gate weights are promoted. Fresh AdamW, same rates
conformer1e-4/bridge3e-5/NCM1e-6, weight decay.01, batch8, clipping1,
condition dropout.1, code loss plus3*cosine plus2*contrastive, temperature.07,
cosine60000/minimum ratio.1, greedy eval-mode generation, CFG off, seed82.
All conformer, bridge, NCM parameters train; the indicator belongs to the
bridge optimizer group at its existing learning rate. VQ and tokenizer remain
frozen. Check finite nonzero gradients in all groups and the indicator tensor.

Smoke requires2 updates and identical all-condition checkpoint replay.
Four-row capacity completes5000 updates and requires endpoint matched F1>=.80
and strongest-control margin>=.50. Thirty-two-row capacity completes10000
updates and requires endpoint F1>=.50 and margin>=.25. Failed gates stop only
their arm. All selected training rows and controls are identical between arms.

Each full run completes60000 optimizer updates, segmented every5000 for
infrastructure. No outcome-dependent stopping or model changes. Score every
complete epoch on the identical Sherlock400 and exact94 subset, preserving
all strings, conditions, row/recording scores, strict metrics, WER, overlap
tokens/types, hit rows/rates and collapse diagnostics. Strict core_lexical_v1
matched-minus-strongest-control remains primary. Compare matched absolute F1,
coverage and controls at identical update/epoch budgets; never infer a formal
Stage3 pass from this historically exposed diagnostic.

## Observability, scheduling and recovery

One W&B run per arm across smoke/gates/full/resumes under
Principled_BrainNCM/ncm095-unified-validation-trajectories:
`ncm116-sherlock-moth-interleaved-s82` and
`ncm120-sherlock-moth-indicator-s82`. Gate summaries only; every completed
validation epoch uses the fixed validation400_simple_v1 names and epoch axis.
Manifest hashes stay in phase-specific summaries and atomic checkpoint state.

Use only standard QoS, one GPU,4 CPUs,24GB per job, exclude htc-g010. Two new
dataset arms share the already authorized two campaign lanes: the plain arm
follows context endpoint9209426; the indicator arm follows margin endpoint
9209412. These predecessor outcomes pace resources, so use afterany for the
initial pacing edge and afterok for each arm's own gates/segments. Future
unstarted allocation failures can block pacing and require documented repair.

The current NCM-103 TIMEOUT is infrastructure-incomplete. Register one bounded
one-hour continuation from its sealed update7000/epoch5/cursor10720 full state,
same source/manifest/W&B identity and epoch5 endpoint7075. Rebind existing next
job9209417 to that recovery before release. This preserves the two original
lanes and restores the suffix/interleaved path; no scientific rerun or fork.

Run the new full source/data/parent/W&B preflight before submission and again
at job start. Preserve exact complete optimizer/scheduler/RNG/order/cursor
states and manifests across every interruption. No concurrent writer per
artifact root. Record all new held job IDs before release and retain both
negative results and infrastructure failures. No priority QoS or test access.
