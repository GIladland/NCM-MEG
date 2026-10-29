# Operational recovery for pooled bilateral-five-second MEG

NCM-078 failed before model loading, W&B initialization, generation, or any
optimizer update because the NCM-077 BrainNCM-owned asset view omitted
`embedding_positions.npy` and `embeddings_ada.npy`. The long-context raw signal
manifest, metadata, split indices and audit were present and passed. Preserve
NCM-077/078 and their immutable manifests as an audit-plus-infrastructure
failure. NCM-079/080/081 and the NCM-082 controller were canceled with zero
runtime because their dependency could never be satisfied.

Register NCM-083--087 as the exact operational recovery of NCM-077--081. The
only packaging correction copies the unchanged PBD-001 training-label lookup
arrays into the BrainNCM-owned long-context asset view. Their registered hashes
are `b5f1b246babbb7401218610db9e596a90627f32c7cf5185fe546a565172c83cd`
for embedding positions and
`233a2ef316b480b1fef040aea72051a6af3d1faa88fa59c1ae3c666b92ab1a94`
for ADA teacher labels. ADA remains an auxiliary training label and never
enters generation. No row, raw MEG crop, normalization, split, target, model,
initialization, optimizer, loss, budget, control, metric, seed, decoding,
selection, or test boundary changes.

NCM-083 repeats the audit and creates the complete view; NCM-084 repeats smoke;
NCM-085/086 repeat independent fitted gates; NCM-087 runs the fixed two-epoch
pilot. If it completes, a dependent controller registers NCM-088 against the
exact full state and continues unchanged through epoch50 under the original
contract. All work remains standard QoS, and the permutation-eligibility plus
strongest-control selection rule is unchanged.
