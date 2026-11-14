# Varsity generation and refinement results

Read-only synthesis of saved development400 generations and completed NCM-260 frozen diagnostics. All400 rows were development-exposed. No new generations, optimization, or final-test access.

## Generated lexical results at the original varsity points

F1 values are fractions. M=matched MEG; S=shuffled MEG. All rows/checkpoints remain fixed within each comparison.

| Checkpoint | Content M | S | M−S | All-word M | S | M−S |
|---|---:|---:|---:|---:|---:|---:|
| NCM-206, u60000 (42 complete epochs, partway 43) | 0.016033 | 0.005989 | +0.010044 | 0.078969 | 0.064644 | +0.014325 |
| NCM-205, e43/u60845 | 0.016108 | 0.004720 | +0.011387 | 0.071095 | 0.056981 | +0.014114 |
| NCM-192, e23/u32545 | 0.015233 | 0.006665 | +0.008569 | 0.089525 | 0.070030 | +0.019495 |
| ordered768 / NCM-237, e16/u22640 | 0.020696 | 0.002887 | +0.017809 | 0.090261 | 0.068100 | +0.022161 |

All four points remain below the frequency-prior strict-content F1 of 0.041350. Positive shuffle uplift does not pass the strongest-control endpoint.

## Whole-sentence collapse and recovered vocabulary

Raw and case/whitespace-normalized count distributions are identical at all four points. Punctuation remains preserved.

| Checkpoint | Most repeated sentence | Top1 / Top5 / Top10 | Shared-output rows | Unique / effective modes | Content hits: tokens / types / rows | Hits using repeated sentences |
|---|---|---|---:|---:|---:|---:|
| NCM-206, u60000 (42 complete epochs, partway 43) | It is very clear (47/400) | 11.75% / 27.75% / 32.00% | 46.00% | 254 / 137.39 | 23 / 11 / 23 | 14/23 |
| NCM-205, e43/u60845 | That is very clear (74/400) | 18.50% / 33.00% / 40.50% | 59.75% | 204 / 88.46 | 25 / 15 / 25 | 13/25 |
| NCM-192, e23/u32545 | It is very clear (127/400) | 31.75% / 44.00% / 50.00% | 75.00% | 152 / 45.43 | 20 / 7 / 18 | 15/18 |
| ordered768 / NCM-237, e16/u22640 | It is very clear (91/400) | 22.75% / 44.75% / 55.00% | 79.75% | 124 / 42.88 | 26 / 8 / 22 | 19/22 |

A content-hit row has at least one literal strict-content overlap; it does not imply successful sentence reconstruction. Many hits are familiar repeated templates landing on common words. Counts of generated words are separate from correctly recovered vocabulary.

## Refinement-level MEG contrast

Same target teacher codes and earlier-level inputs in every condition. Reported benefit = control NLL − matched NLL (nats per code); positive favors aligned MEG. This isolates conditioning dependence given correct previous codes. It does not attribute freely generated words to a level.

Only NCM206 uses the exact varsity weights. NCM192/u60000, NCM205/e60/u84900 and ordered768/u60000 are registered later-checkpoint diagnostics, not their old peak epochs. All four completed their frozen-weight/reload and archived-loss replay checks (maximum absolute discrepancy < 2e−7).

| Level (code positions) | NCM206 exact u60000 | NCM192 later u60000 | NCM205 later e60 | ordered768 later u60000 |
|---|---:|---:|---:|---:|
| L0 (4) | +0.669597 | +0.681393 | +0.670573 | +0.760291 |
| L1 (6) | +0.149523 | +0.145025 | +0.150190 | +0.254821 |
| L2 (10) | +0.057204 | +0.051605 | +0.051943 | +0.068967 |
| L3 (14) | +0.022959 | +0.027817 | +0.022132 | +0.038659 |
| L4 (20) | +0.004388 | +0.014885 | +0.002144 | +0.016964 |
| L5 (26) | +0.010796 | +0.007846 | +0.009190 | +0.014756 |
| L6 (32) | +0.005389 | +0.005090 | +0.004840 | +0.007793 |
| L7 (40) | +0.016079 | +0.010311 | +0.013954 | +0.010501 |
| L8 (48) | +0.004986 | +0.003286 | +0.005225 | +0.005212 |

All nine mean shuffle contrasts are positive at all four checkpoints. The strongest per-code effects are early: L0 accounts for 41–48% of the position-weighted shuffle benefit from only 2% of code positions. L0–L2 account for 70–73%. These percentages decompose the loss contrast; they are not percentages of neural information or generated meaning.

The control matters: the aggregate duration-matched advantage is much smaller (0.00236–0.00504 NLL). Some later-level duration/absent contrasts are negative. No statistical significance or per-level word/semantic assignment is established by these point means.

## Absolute aggregate diagnostic losses and all controls

| Checkpoint | Matched | Shuffled | Circular | Duration-matched | Absent | Shuffle−matched | Duration−matched |
|---|---:|---:|---:|---:|---:|---:|---:|
| NCM206_exact_parent60000 | 1.328887 | 1.358349 | 1.353077 | 1.333931 | 1.341782 | +0.029462 | +0.005044 |
| NCM192_retained60000 | 1.330787 | 1.359467 | 1.352634 | 1.333148 | 1.341753 | +0.028680 | +0.002361 |
| NCM205_retained_epoch60 | 1.331780 | 1.360072 | 1.354907 | 1.336025 | 1.339624 | +0.028292 | +0.004245 |
| ordered768_retained60000 | 1.335760 | 1.372977 | 1.366374 | 1.339433 | 1.344088 | +0.037218 | +0.003673 |

Total matched NLL is lower than shuffled and duration-matched in each of the three recording groups for all four models. Individual levels and other controls can be negative. Full per-recording, per-level absolute losses and control contrasts are in results_review.json.

## Interpretation and historical training losses

Later refinement is evaluated with correct earlier codes available. Its low loss can therefore reflect that context as well as MEG. Falling later-level training loss alone cannot distinguish decoder learning from MEG use. The completed conditioning contrast shows additional aligned-MEG benefit, strongest early and much weaker late. It cannot show which word was caused by which level. No claim that the finest level corresponds directly to words is supported.

The old varsity runs logged aggregate training CE, not historical per-level trajectories. The saved loss review found aggregate validation CE plateauing around epochs25–40 while training CE kept falling. For ordered768, validation CE fell from 1.356578 at epoch16 to 1.336097 at epoch32, while generated content F1 fell from 0.020696 to 0.015993 and shuffle uplift from 0.017809 to 0.011313. Lower code CE alone would have selected the weaker lexical point.

## Complete generation controls, diversity and examples

### NCM-206, u60000 (42 complete epochs, partway 43)

Source: artifacts/NCM-206/validation400.json

| Condition | Content F1 | All-word F1 |
|---|---:|---:|
| matched | 0.01603279 | 0.07896895 |
| circular | 0.00627567 | 0.06449474 |
| shuffled | 0.00598927 | 0.06464396 |
| absent | 0.00154762 | 0.07341643 |
| mean_prediction | 0.00620195 | 0.08049555 |
| frequency_prior | 0.04134955 | 0.02803197 |
| duration_matched | 0.00794483 | 0.07106515 |

Distinct generated words/content words: 400/322. Correct overlap vocabulary: {'said': 2, 'handed': 1, 'clear': 1, 'sherlock': 1, 'holmes': 10, 'know': 1, 'end': 2, 'thin': 1, 'see': 2, 'way': 1, 'doubt': 1}. Adjacent repeated-word rows: 1.75%; empty rows: 0.00%.

Most repeated sentences:
- 'It is very clear': 47/400
- 'That is very clear': 27/400
- 'It is very clear Holmes': 21/400

Selected literal-overlap examples (all hit rows retained in results_review.json):

- Row 1, overlap {'said': 1}, generated sentence occurs 3/400 times.
  - Reference: Nothing of interest in the paper Watson he said
  - Generated: That is very said Holmes

- Row 7, overlap {'handed': 1}, generated sentence occurs 1/400 times.
  - Reference: Holmes handed me his brother's telegram
  - Generated: The Conan handed his hand

- Row 27, overlap {'clear': 1}, generated sentence occurs 10/400 times.
  - Reference: So much is clear to me
  - Generated: It is clear said Holmes

### NCM-205, e43/u60845

Source: artifacts/NCM-205/held_full_400_epoch_043.json

| Condition | Content F1 | All-word F1 |
|---|---:|---:|
| absent | 0.00100000 | 0.08850681 |
| circular | 0.00376984 | 0.06131006 |
| frequency_prior | 0.04134955 | 0.02803197 |
| matched | 0.01610754 | 0.07109521 |
| mean_prediction | 0.00000000 | 0.04743462 |
| shuffled | 0.00472024 | 0.05698076 |
| duration_matched | 0.00869531 | 0.06041159 |

Distinct generated words/content words: 351/281. Correct overlap vocabulary: {'said': 3, 'handed': 1, 'sherlock': 1, 'holmes': 7, 'one': 1, 'door': 2, 'feet': 1, 'head': 1, 'end': 2, 'thin': 1, 'open': 1, 'coincidence': 1, 'way': 1, 'doubt': 1, 'see': 1}. Adjacent repeated-word rows: 31.25%; empty rows: 0.00%.

Most repeated sentences:
- 'That is very clear': 74/400
- 'It is very clear': 29/400
- 'It is very clear Holmes': 12/400

Selected literal-overlap examples (all hit rows retained in results_review.json):

- Row 1, overlap {'said': 1}, generated sentence occurs 7/400 times.
  - Reference: Nothing of interest in the paper Watson he said
  - Generated: That is very said Holmes

- Row 7, overlap {'handed': 1}, generated sentence occurs 1/400 times.
  - Reference: Holmes handed me his brother's telegram
  - Generated: Mr Gibson handed my hand

- Row 73, overlap {'sherlock': 1}, generated sentence occurs 1/400 times.
  - Reference: To act Sherlock to act cried Mycroft springing to his feet
  - Generated: That is very strong however but not very much said Sherlock Holmes

- Row 378, overlap {'door': 1}, generated sentence occurs 1/400 times.
  - Reference: Springing forward he drew the bolt and threw the door open
  - Generated: Then I ran his own eyes gave the door to the.

### NCM-192, e23/u32545

Source: artifacts/NCM-192/held_full_400_epoch_023.json

| Condition | Content F1 | All-word F1 |
|---|---:|---:|
| absent | 0.00071429 | 0.07455937 |
| circular | 0.00576209 | 0.07401080 |
| frequency_prior | 0.04134955 | 0.02803197 |
| matched | 0.01523350 | 0.08952528 |
| mean_prediction | 0.00100000 | 0.08578787 |
| shuffled | 0.00666486 | 0.07002999 |
| duration_matched | 0.01041399 | 0.08030536 |

Distinct generated words/content words: 280/230. Correct overlap vocabulary: {'said': 5, 'holmes': 8, 'clear': 2, 'open': 2, 'thin': 1, 'simple': 1, 'door': 1}. Adjacent repeated-word rows: 28.25%; empty rows: 0.00%.

Most repeated sentences:
- 'It is very clear': 127/400
- 'It is clear said Holmes': 20/400
- "It is a very dangerous weapon but very much powerful you'll you": 14/400

Selected literal-overlap examples (all hit rows retained in results_review.json):

- Row 66, overlap {'clear': 1, 'said': 1}, generated sentence occurs 20/400 times.
  - Reference: It seems to me perfectly clear said Lestrade
  - Generated: It is clear said Holmes

- Row 378, overlap {'door': 1, 'open': 1}, generated sentence occurs 3/400 times.
  - Reference: Springing forward he drew the bolt and threw the door open
  - Generated: There was no sighting between the us and leaving the door open

- Row 1, overlap {'said': 1}, generated sentence occurs 20/400 times.
  - Reference: Nothing of interest in the paper Watson he said
  - Generated: It is clear said Holmes

### ordered768 / NCM-237, e16/u22640

Source: campaign-status/ordered768_semantics_20261109/inputs/held_full_400_epoch_016.json

| Condition | Content F1 | All-word F1 |
|---|---:|---:|
| absent | 0.00000000 | 0.07155981 |
| circular | 0.00633333 | 0.07353593 |
| frequency_prior | 0.04134955 | 0.02803197 |
| matched | 0.02069600 | 0.09026078 |
| mean_prediction | 0.00253788 | 0.05324951 |
| shuffled | 0.00288690 | 0.06810006 |

Duration-matched generation scores are absent from this archived original panel; no substitute is invented. The NCM-260 duration-matched loss contrast is available separately.

Distinct generated words/content words: 231/195. Correct overlap vocabulary: {'said': 9, 'holmes': 11, 'clear': 1, 'cried': 1, 'feet': 1, 'thin': 1, 'open': 1, 'door': 1}. Adjacent repeated-word rows: 22.50%; empty rows: 0.00%.

Most repeated sentences:
- 'It is very clear': 91/400
- 'That is very interesting': 33/400
- 'That is very said Holmes': 28/400

Selected literal-overlap examples (all hit rows retained in results_review.json):

- Row 70, overlap {'said': 1, 'holmes': 1}, generated sentence occurs 28/400 times.
  - Reference: Good Lestrade very good said Holmes
  - Generated: That is very said Holmes

- Row 77, overlap {'said': 1, 'holmes': 1}, generated sentence occurs 28/400 times.
  - Reference: Well well said Holmes shrugging his shoulders
  - Generated: That is very said Holmes

- Row 126, overlap {'said': 1, 'holmes': 1}, generated sentence occurs 2/400 times.
  - Reference: Let us reconstruct Watson said Holmes after half an hour of silence
  - Generated: It is very however indeed said Mr Holmes and I shall depressed cried

- Row 378, overlap {'open': 1, 'door': 1}, generated sentence occurs 4/400 times.
  - Reference: Springing forward he drew the bolt and threw the door open
  - Generated: It was a very deep and very open door to the.

The sentence “Springing forward he drew the bolt and threw the door open” is the row378 reference. It is not generated verbatim at these four original varsity points. Its ordered768 prediction is “It was a very deep and very open door to the.” (4/400); NCM192 predicts “There was no sighting between the us and leaving the door open” (3/400).

Sources: experiment-manifests/NCM-260.json; experiment-manifests/varsity_development_benchmarks_v2.json; campaign-status/ncm_loss_review_20261109/review.json; archived source panels above. No trial or training source was modified.
