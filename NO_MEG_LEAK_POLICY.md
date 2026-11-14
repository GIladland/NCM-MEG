# Mandatory MEG and fitted-lineage exclusion policy

Effective 2026-11-06, at the user's explicit request. Applies to planning,
preparation, training, resumes, decoding and reporting.

1. Audit every fitted ancestor: MEG encoder, bridge, NCM transformer, VQ model,
   auxiliary head, preprocessor, normalizer, calibration, retrieval/negative bank
   and checkpoint selection. A disjoint current split cannot sanitize ancestry.
2. Exclude validation MEG recordings, aliased raw paths, overlapping raw windows,
   cached predictions, pooled/projected vectors and fitted derivatives from
   training and normalization at every ancestor. Check canonical file identity
   and recording groups alongside row IDs. Audit exact and registered substantial
   sentence overlap separately. Pooling, a fresh encoder or later fine-tuning
   does not erase earlier exposure.
3. Clean historical400 restarts use the pinned released XSum generator/VQ pair
   and fresh conformer/bridge. NCM-034 and all descendants are forbidden
   initializers. Unknown local ancestry fails preflight. Public pretraining
   text exposure remains UNKNOWN; do not claim verified absence.
4. Training text, exact ADA and target VQ codes are supervised labels only.
   Generation accepts MEG-derived conditions or registered controls. No reference
   text, exact ADA, target codes/length, sentence identity, retrieved target or
   scorer-derived choice may enter free generation or ranking.
5. Normalization, vocabularies, means and priors use training only. Development
   is scored at registered stages. All400 and the94-row slice remain exposed
   development. Final/protected signals, labels, predictions and statistics
   remain closed until the registered lock.
6. Before submission and at worker start, require hash-bound machine-readable
   evidence for manifest, scientific sources, model/data fingerprints, ancestry
   and overlap. Refuse absent, changed or ambiguous evidence. Exact resume loads
   only the same experiment's full manifest-bound state. Capacity-fitted weights
   never initialize later stages.
7. Preserve contaminated historical outcomes with explicit labels. Permutation
   uplift or a post-hoc non-overlap slice does not restore clean evidence. Keep
   every control, negative result and scientific gate.

Clean-direct overnight execution additionally calls
`scripts/validate_no_meg_leak.py`. Future launchers must provide equivalent
complete-lineage enforcement. Preserve immutable historical registrations and
scientific source hashes rather than rewriting them in place.
