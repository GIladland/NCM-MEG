# NCM-069: inference-mode correction before saturation continuation starts

Implementation inspection during the temporal-memory pilot found that the
NCM-055 trainer calls net.train() for optimization and never switches NCM to
eval before its diagnostic free generation. Its XSum configuration has dropout.3.
The shared generate/evaluate helpers use no_grad but do not disable dropout.
The existing raw-MEG trajectory therefore consists of dropout-active argmax
draws, not the registered deterministic greedy outputs. Preserve every old
condition, epoch, score and generation; do not rewrite those records or treat
their variability as established content saturation. Optimization, teacher-forced
training labels, source data and exact resume state remain usable: diagnostic
RNG is restored and the encoder already runs in eval for diagnostic prediction.
This issue was identified from source code, independently of new pilot outcomes.

NCM-059 has completed zero updates and remains pending. Replace that prospective
continuation with NCM-069, exact-state initialization from the same NCM-055
update60000 checkpoint, unchanged data, groups, optimizer, learning-rate horizon,
seeds, controls, generation inputs and minimum50/maximum100 saturation policy.
Its only scientific correction is explicitly placing NCM, bridge and frozen
VQ modules in eval mode during diagnostics. Each training update still restores
train mode exactly as before, and diagnostic RNG restoration remains unchanged.
Preserve the original NCM-059 manifest, source and pending job cancellation.

Do not seed corrected saturation history with old dropout-active metrics.
The parent checkpoint's full optimizer/scheduler/RNG/order/cursor is retained;
only the descriptive saturation history starts empty. The first corrected
completed epoch is43, giving enough consecutive corrected epochs to assess
the existing five-epoch rule after the minimum epoch50. No final-test data open.
The temporal and pooled pilot trainer already uses eval for every generation
module and is unaffected. Their comparison is between the two newly registered
arms, rather than directly against the old dropout-active scores.
