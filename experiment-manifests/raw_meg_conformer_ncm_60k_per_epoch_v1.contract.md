# Raw-MEG Conformer → soft-prefix bridge → NCM, per-epoch historical diagnostic

## Question

Can the PBD-038 conformer architecture, trained jointly from raw MEG with the
best pre-registered NCM-034 bridge/NCM state, produce sentence-specific text
rather than a corpus-prior collapse?

## Fixed lineage and data

- Raw assets: `pbd001_simple_sentence_meg2sem_20261018`.
- Training uses eligible short-sentence rows from the asset's original training
  split only. Sherlock1 sessions 11 and 12 are absent from every optimizer,
  checkpoint choice, and intermediate generation. The inherited PBD asset used
  per-recording preprocessing statistics, including for its historical
  development recordings; this is another reason the endpoint is descriptive.
- The conformer uses the PBD-038 architecture (306 channels, width 192, three
  layers, downsample 8, four heads, attention pooling, batch-normalized
  projection head) with a fresh seed-82 initialization. PBD-038 fitted weights
  are not loaded because their checkpoint selection used sessions 11/12.
- The bridge and NCM transformer start from the fixed NCM-034 epoch-20
  checkpoint. The VQ text autoencoder and codebooks are frozen.
- The historical sessions 11/12 panel remains development-exposed at the
  project level. Its endpoint is therefore a descriptive historical diagnostic,
  not untouched final-test evidence.

## Generation and optimization

Generation receives only conformer predictions from raw MEG or a registered
negative control. Exact ADA and target VQ codes are training labels only and
never enter free generation. The conformer, ADASoftPrefix bridge, and complete
NCM next-concept transformer are trainable. The VQ text autoencoder is frozen.

The training loss is NCM all-level code cross-entropy plus a registered
training-only MEG-to-ADA auxiliary objective: cosine weight 3 and symmetric
in-batch contrastive weight 2 at temperature 0.07. AdamW uses learning rates
1e-4 (conformer), 3e-5 (bridge), and 1e-6 (NCM), weight decay .01, gradient norm
1, batch size 8, and condition dropout .10.

## Ordered gates

1. NCM-046 audits the assets, eligibility, excluded sessions, parent hashes,
   row selections, and text overlap. It creates no generations.
2. NCM-047 restarts from the registered initialization and fits four training
   rows for exactly 5,000 updates. It must reach matched strict F1 >= .80 and a
   worst-control margin >= .50.
3. NCM-048 independently restarts from the same initialization and fits 32
   training rows for exactly 10,000 updates. It must reach matched strict F1 >=
   .50 and a worst-control margin >= .25.
4. NCM-051 independently restarts from the same initialization and trains all
   eligible training rows for exactly 60,000 optimizer updates (about 42 epochs
   at the expected row count). After every complete training epoch, the historically exposed sessions11/12 panel is generated and scored as a diagnostic trajectory. The fixed update-60,000 checkpoint remains the sole optimization endpoint.

NCM-051 may use scheduler segments ending at updates 20,000, 40,000, and
60,000. Each segment preserves the exact conformer, bridge, NCM, optimizer,
learning-rate scheduler, RNG states, epoch, row order, and cursor. A later
segment must resume that state and the same manifest. Segment boundaries are infrastructure checkpoints and do not create optimization endpoints. Sessions11/12 diagnostics occur only after complete epochs, never merely because a scheduler segment ends.

Failed capacity gates stop dependent work. Capacity-fitted checkpoints are not
promoted into the full run.

## Controls and reporting

Registered controls are within-recording circular raw MEG, within-recording
seed-82 shuffled raw MEG, absent conditioning, training predicted-ADA mean, and
the training-text frequency prior. The primary endpoint is row-macro strict
content-word F1, reported as matched minus the strongest control. Report pooled
and per-session values, bootstrap uncertainty, generation-collapse diagnostics,
and representative matched/target/control generations for Sherlock1 sessions
11 and 12. Do not describe this historical diagnostic as final-test evidence.

## Per-epoch diagnostic override

The user requested a validation trajectory after NCM-049 had reached update 3,750 without opening sessions11/12. NCM-049 is preserved as an incomplete run and NCM-051 restarts from the same registered fresh initialization. NCM-051 evaluates all 94 eligible historical sessions11/12 rows after every complete epoch and once at update 60,000. Each evaluation records all registered controls, pooled and per-session strict F1, bootstrap uncertainty, full generations, secondary metrics, and collapse diagnostics.

These outcomes are historically exposed post-hoc diagnostics. They cannot select a checkpoint, stop training, change a hyperparameter, enter a loss, or alter normalization or calibration. Python, NumPy, CPU Torch, and CUDA RNG states are restored after each evaluation. No prospective final-test claim is permitted.
