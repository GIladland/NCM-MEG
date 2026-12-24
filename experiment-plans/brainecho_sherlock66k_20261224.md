# BrainECHO on frozen Sherlock

Use a fresh seed-84 BrainECHO adaptation with the released three-stage method.
Verify training-only spectrogram targets and run the audio autoencoder first,
then align MEG to the audio latent space, then fine-tune Whisper for free
sentence decoding. The older MAS-314 reference is a historical 11k result and
does not initialize this run.

- NCM-539 supplies the 66,842 training spans and 1,026 checkpoint-selection
  spans. Use the existing ordered recording split, restored training
  boilerplate, train-only MEG continuous-recording normalization, and exact
  resegmented crops.
- Bind each acoustic target to its own source WAV version, native word
  events, and audio-clock interval. Audit every row and report any coverage
  difference explicitly. The chapter-header audit provides metadata evidence.
  Independently verify WAV identity and clock origin before fitting acoustic
  targets for the matched 66k baseline.
- Preserve valid MEG lengths through padding and downsampling. Use spectrogram
  masks during acoustic training. Free decoding uses MEG-derived lengths and
  a generation budget set on development. Reference words, transcript
  lengths, and waveform-derived masks stay out of inference.
- Verify the audio-only reconstruction ceiling and check collapse with
  duration-matched and shuffled training-split controls in the proof. Test
  finite gradients, valid-frame masking, checkpoint reload, and an exact
  optimizer restart before a full fit. Register one W&B run per seed and
  record the stage costs and all saved evaluation checkpoints.
- Select on the frozen 1,026 development rows. Report paired six-metric
  results on the retrospective 1,220 Sherlock 8 rows with the existing
  donor maps. If the paper compares against the earlier three Lamina
  seeds directly, run the same fixed 278-utterance paper panel. Keep the
  seven boilerplate rows in their separate analysis.

CPU metadata coverage audit 9757721 completed on HTC under engs-pnpl. It
aligned 66,828 training spans and all 1,026 selection spans. Fourteen
training spans exceeded the mapped WAV extent by more than the 20 ms
tolerance.

CPU WAV verification job 9761775 uses the same frozen population and
chapter audit. It rechecks the original WAV headers and hashes file and PCM
bytes on ARC. It saves the 14 boundary discrepancies and checks for audio
duplicates across train and selection. Only the aggregate report is needed
for status updates. The chapter anchors use annotation clocks. Independent
playback timing would require a separate reference such as a recorded
stimulus trigger.
