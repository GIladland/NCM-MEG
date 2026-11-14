# Capacity checkpoint I/O amendment, November 3, 2026

The user asks us to consider further useful action while the authorized campaign
continues. The immediate priority is throughput and completing the promising
content/reranking endpoint, rather than adding an unmotivated loss experiment.

Original capacity trainers save at every epoch boundary. Four-example capacity
uses one update per epoch, and32-example capacity uses four; the extra full-state
archives are redundant with the registered250-update interval, evaluation saves
and endpoint. Register a separate execution wrapper for NCM143/144/147/148 and
NCM152/153 only. Keep all original scientific trainers, manifests and sources
byte-identical. Every original save site still constructs the entire state and
queries every RNG as before. Only disk serialization/fsync is skipped away from
250-update multiples, the unchanged evaluation updates, and the full endpoint.
Both pre- and post-evaluation saves at the same update remain permitted.

Five local tests pass, including identical final model tensors, optimizer,
scheduler and Python/NumPy/Torch RNG after stochastic training with original
versus reduced writes. On the actual GPU, verify the unchanged serializer is
RNG-neutral before the original main resets its seed/restores the checkpoint.
The wrapper retains no state or tensor references. Data-loader configuration,
model forwards/backwards, loss, optimizer, scheduler, train order, initialization,
controls, all evaluations, fixed5000/10000 budgets, numeric gates and W&B identities
remain unchanged. Full-training epoch saves are unchanged. No new scientific
arm, fitted-weight promotion, development generation or test access is introduced.

Register wrapper/helper/launcher hashes and all original manifest identities
before intervention. Briefly stop the bounded CPU controller only after an
error-free poll, hold its pending successors, and acquire its single-writer lock.
Hold pending registered science/pacing jobs to prevent transient afterany release.
Register replacements held, stop only the two capacity writers, preserve the last
atomic complete model/optimizer/RNG/sampler/cursor archive under a hard link, and
resume exactly from those cursors. Preserve any interrupted temporary archive.
Future capacity gates retain independent fresh initialization and scientific
prerequisites. Keep original completed/negative results and all prior logs.

Rewire all scientific, diagnostic and pacing successors and the existing exact-
recovery ledger before releasing replacement writers. Planned relaunches are
labelled operational transitions, not infrastructure or scientific failures;
conservatively count the retired job identity toward the existing bounded retry
cap. Resume the unchanged CPU supervisor after releasing the controller lock.
Preserve four campaign GPUs, standard QoS, original hardware eligibility and
same-node GPU class for the two interrupted capacities. Do not interrupt the
margin/full or combined/full writers. All gates and final-test locks stay intact.

Prelaunch correction: before any replacement ran, preserve wrapper/registration version1 and verify all six jobs are held PENDING at RunTime0, with no wrapper runtime artifact. Keep proof files in a sibling setup directory so fresh original trainers create their own absent output roots; a sixth test verifies this boundary. Remove only the two extra node pins because the original htc-g011 allocation is fully occupied (MIXED, four GPUs allocated); restore the original40/48/80/94GB pool, standard QoS and htc-g010 exclusion. Register version2 hashes before release and recheck both original scientific families. Same job IDs, starting checkpoints, optimization budgets, gates, seeds, scientific sources and successor graph. No optimization or scientific outcome occurred under the superseded wrapper.

Queue-only follow-up, registered at2026-11-02T22:52:47UTC: transfer the next
completed margin/full segment's logical slot to the shortlisted content parent.
NCM124 update50000 job9216612 now waits for running NCM131 update15000
job9224127; its55000/60000 and paired ranking successors remain unchanged.
NCM131 update20000 job9224129 keeps its own15000 prerequisite and additionally
waits for NCM143 capacity4 job9241046. Register the corresponding optional
decoder pacing edge using original source identity9237789 so a completed
negative decoder gate releases unrelated margin work without bypassing its
scientific prerequisites. Both dependency changes were verified after mutation;
no active full-training writer was interrupted. This supersedes only the prior
optional content-after-decoder pacing edge and preserves the four-GPU cap.

The two exact capacity continuations remain eligible for the original GPU pool
on short, with maximum allocations4h/6h and minimum backfill allocation1h.
Their scientific5000-update targets are unchanged; timeout recovery remains
bounded by the existing retry policy. A separately hash-registered CPU-only
watcher has12 bounded windows and can restore only these resource preferences
for pending, unheld continuations. It cannot launch GPU jobs, alter gates or
change running jobs. The normal registered supervisor continues exact recovery.
Receipts: content_priority_slot_swap.json, allocation_watch_registration.json,
allocation_watch_latest.json. At22:57UTC both capacity continuations are pending
Priority; no production-GPU serializer proof or throughput gain is claimed yet.
