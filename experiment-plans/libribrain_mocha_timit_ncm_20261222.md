# LibriBrain100 MOCHA-TIMIT NCM

Use the Subject 0 MEG recordings paired with MOCHA-TIMIT speech. The first run uses the native PODCAST T5-NCM recipe with a fresh seed 84 and a fixed 40-epoch budget. Compare on the frozen development panel and keep this experiment separate from LibriBrain TIMIT and PODCAST in W&B.

The published split assigns sessions A and D to training, the first 115 prompts played in B to development, and the other 115 prompts as played in C to testing. The ARC audit recovered 460 training windows for 230 prompts, 115 development windows, and 115 test windows. Training, development, and test have disjoint prompt IDs and normalized transcripts. Training normalization uses only the A and D windows. Development controls match within the recording and use different prompts and normalized text. [LibriBrain100 split protocol](https://arxiv.org/html/2608.25204v1#A2.SS7)

The same sentences were read by different stimulus speakers in the A/D and B/C pairs. This supports a sentence-level repeatability analysis across acoustic realizations for the same MEG listener. Report repeatability by prompt and contrast it with duration-matched different prompts. Use A/D for the initial repeatability analysis. Keep the published test panel sealed until model and metric selection are final.

MOCHA-TIMIT has 345 uncached exact training/development texts. ARC job 9744361 stages local targets and verifies the split. The separate transcript-only ADA authorization is pending. Test MEG and test transcripts are outside the training input release.
