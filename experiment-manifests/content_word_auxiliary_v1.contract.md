# Strict content-word auxiliary experiment

User-authorized on2026-10-30: recover MOTH and start one content/anti-collapse
experiment, judged against the fixed deterministic direct epoch44 baseline.
NCM-121/122/123/124 are independent smoke/capacity4/capacity32/full stages.

The sole scientific objective change to the direct raw-MEG recipe is a.20-weight
training-only strict-word presence loss from the existing16 active MEG-predicted
prefix tokens. A linear384-to-vocabulary head reads their mean. Vocabulary is
the sorted core_lexical_v1 words occurring in at least two distinct sentences
of the original11315-row training split, never validation text. For each
non-dropped row containing eligible positive and negative labels, average the
mean positive softplus(-logit) and mean negative softplus(logit), then average
eligible rows. Exclude condition-dropout rows and rows without eligible words;
zero eligible rows give differentiable zero. This prevents a trivial all-negative
classifier. Targets are binary presence, not counts. The auxiliary head consumes
no global RNG at initialization, uses independent CPU generator seed10082,
normal std.02 weights, zero bias and bridge learning rate3e-5.

Sherlock-only training, original NCM-046 audited training selections, fresh
seed82 conformer and fixed NCM-034 epoch20 bridge/NCM/VQ state. All conformer,
bridge and NCM parameters train; VQ/tokenizer stay frozen. The auxiliary head
trains and is saved in full resumable state but is absent from generation.
All original AdamW rates/losses/batch8/dropout.1/60000 cosine horizon remain.
Exact ADA and VQ codes are labels only. Free generation receives MEG predictions
or registered negative controls only. No dataset ID is added in this arm.

Repeat independent2-update smoke with identical all-condition save/reload,
four-row5000-update and32-row10000-update gates at.80/+.50 and.50/+.25.
Each stage restarts from the same initialization; gate weights never initialize
full training. Full training runs exactly60000 updates, twelve5000-update
segments, no outcome-dependent stopping. Every completed epoch scores the
same400 development-exposed rows and exact94 subset with all six controls,
strict metrics, word counts, WER, recording operands and collapse diagnostics.
The original60k recipe and corrected direct epoch44 are comparators; their
different training horizons must remain visible, not called a paired endpoint.

Development challenge: strict F1>.015223861442396916, at least25/400 hit rows,
at least29 overlap word tokens and17 distinct hit words; unique fraction>=.625,
effective modes>=168.187197432887, top-output fraction<=.0725, adjacent repetition<=.4125.
Also preserve every control and strongest-control margin. These are fixed
development targets, not a scientific pass or permission for final testing.
Readability and WER are retained. No metric is traded away to declare success.
Baseline values will be independently recomputed from the immutable epoch44
generation artifact and stored with provenance, rather than rounded for plots.

One W&B entry across all stages/resumes:
Principled_BrainNCM/ncm095-unified-validation-trajectories,
run ncm124-content-word-auxiliary-s82. Gate summaries only. Full trajectories
use validation400_simple_v1, epoch axis, every complete epoch. Registered
baseline comparison view shows fixed epoch44 reference curves and live arm
curves with matching keys. Historical validation stays development-exposed;
MOTH val/test, old confirmation and prospective final-test signals stay closed.

Use standard QoS, one GPU,4 CPUs,24GB, exclude htc-g010. This arm shares the
two existing campaign GPU lanes, with its smoke after the recovered indicator
smoke. Give both MOTH arms their fitted gates and first5000 full updates before
the auxiliary fitted gates consume lane time; then alternate existing indicator
5000-update segments with auxiliary phases/segments. Preserve exact full-state
continuation and every own-arm gate dependency. Existing healthy jobs continue.
