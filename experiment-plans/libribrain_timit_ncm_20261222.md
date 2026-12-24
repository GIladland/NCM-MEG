# LibriBrain100 TIMIT NCM preparation

Use the existing Subject 0 TIMIT MEG and aligned sentence windows on the PNPL allocation. The first comparison keeps the training recipe used for Podcast, with a fresh seed-84 initialization, contextual ADA and lexical T5 supervision, temporal conditioning, the frozen nine-level tokenizer and text decoder, and 5% training code corruption. Start with native inference and keep any late-ramp inference comparison on the same saved checkpoint. Select the first checkpoint using content-word F1 relative to the duration-matched control. Keep the TIMIT history separate from the Podcast run.

## Split and repetition

The initial physical audit verified all 6,300 utterances and 630 stimulus speakers across 14 aligned recordings. There are 4,410 utterances whose prompt was read more than once. Training contains 4,620 utterances from 462 stimulus speakers, including 924 reads of the two shared SA prompts. The official development and core-test sets exclude SA and contain 400 and 192 utterances. Training shares zero prompt IDs and zero normalized transcriptions with either evaluation split. The same MEG listener heard the different stimulus speakers.

The official development and core-test sets share 115 prompt IDs and 114 normalized transcriptions. Checkpoint selection uses the 150 SI utterances from all 50 development speakers that remain after excluding every core-test prompt ID and matching normalized transcript. Preserve all 192 official core-test utterances and report SX and SI separately, since the checkpoint-selection panel is SI-only. If reporting the supplementary 400-row development panel, report both utterance-weighted and equally prompt-weighted summaries for repeats. Keep any SA decoding analysis separate.

For development, use within-recording control permutations constrained to different prompt IDs and different normalized transcripts. Fit the signal normalizer on the exact training crops because multiple roles appear within the same MEG recording. Compute local contextual targets and decoder input IDs from training and checkpoint-selection text. Keep both the individual utterances and the stimulus prompt IDs available for grouped reporting.

## Readiness

ARC source audit 9741282 and clean checkpoint-selection audit 9741288 completed. ARC job 9741327 generated and verified all 1,887 approved exact ADA texts, corresponding to 4,770 training and checkpoint-selection utterances. Local preparation 9741289 completed the training-only normalization, controls, and contextual T5 targets. Input release 9741331 passed for 4,620 training and 150 checkpoint-selection utterances. These are preparation jobs with zero optimizer updates. The full training run requires a GPU replay check against the released inputs.

[LibriBrain100 split protocol](https://arxiv.org/html/2608.25204v1#A2.SS7) · [TIMIT corpus catalog](https://catalog.ldc.upenn.edu/products/LDC93S1)
