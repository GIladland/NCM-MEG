# Lamina GWilliams held-story pilot

Use the existing pinned MEG-MASC sub-01 held-story split from the
IB2T GWilliams preparation. Across both sessions, stories 0 and 1 provide
308 training acquisitions and story 2 provides 436 development acquisitions.
Story 3 remains sealed. Report acquisition-weighted and equally
stimulus-weighted scores because stimuli repeat across the two sessions.
The split supports a within-subject held-story result.

Adapt the fresh seed-84 Lamina encoder to the native 208 channels. Retain
contextual ADA, lexical T5, and temporal conditioning, the nine-level NCM
generator, and 5% training code corruption. Use fixed late-ramp inference for
the official score. The existing two-family ADA and temporal worker is an
engineering reference. Bind the three-family Lamina path to the verified
GWilliams signal loader and verify the span ordering, training-only
normalization, lexical targets and same-recording donor maps.

Raw-file identity and in-memory 250 Hz crop checks passed under IB2T.
The complete release requires compact signal availability, provenance-bound
ADA labels for the existing 360 unique train/development annotation strings,
and local lexical targets. The user approved the transcript-only transfer
on December 24. The pinned request plan covers 148 training strings and
212 development strings. The single API request uses
`text-embedding-ada-002` at `https://api.openai.com/v1/embeddings`.

HTC preparation jobs under `engs-pnpl`:

- `9761907` materializes ADA and validates the provider response in ledger order.
- `9761908` prepares the compact signals with training-only normalization.
- `9761912` produces lexical T5 targets and decoder inputs offline.

After the three releases pass, bind the three-family model to their receipts
and run a four-update GPU replay with an exact checkpoint resume before
admitting the full fit.
