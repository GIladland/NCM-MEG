# NCM-127 soft-prefix classifier-free guidance

The user authorizes a decoding-only CFG experiment while the active MOTH,
margin and content-word trajectories continue unchanged. NCM-127 freezes the
complete deterministic NCM-069 epoch50/update70750 model and changes only
free-generation decoding.

Evaluate the exposed historical validation400 panel and its exact94-row subset
under fixed scales `0, .5, 1, 2`. Scale1 is the prospective primary setting;
scale0 must reproduce every saved NCM-069 epoch50 output exactly; scales.5 and2
are sensitivity checks and never select a winner. At NCM level `l`, combine
soft-prefix conditional and force-null logits as
`conditional + scale*l/(L-1)*(conditional-null)`, exactly matching the released
NCM level-annealing convention. Both branches follow the same guided codes.

Generate matched, circular, shuffled, absent, training-mean and frequency-prior
conditions for every scale. Report strict content F1, hit rows, hit tokens and
types, strongest-control margin, WER, all-word F1 and all collapse diagnostics.
The primary causal comparison is scale1 versus scale0 on the identical frozen
checkpoint. The designated direct epoch44 values remain a descriptive challenge
only because no epoch44 model checkpoint exists.

Use MEG-predicted representations or the registered negative controls only.
Target text and target codes are scorer inputs, never generation inputs. Open no
prospective final test. Train no parameters. Publish one W&B entry for NCM-127,
with `cfg_scale` as its sensitivity axis. Preserve all outputs, including a
negative result, and never tune another scale after viewing this fixed grid.
