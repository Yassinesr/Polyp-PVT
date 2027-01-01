---
type: note
description: "The second mock review (1 Jan 2027), item by item: what was changed in the paper, what needs new runs, and what the author decided."
---

# Answers to the second mock review, 1 Jan 2027

The [letter](author_letter.md), the [decision package](synthesis.md) and the [number check](repo_crosscheck.md), kept as received. The PDF it read was the draft at c1062bc91, one commit before the one prepared for it (86e651a66), so items 7 (in part), 17 and 22 were already done.

| # | Point | Answer | State |
|---|---|---|---|
| 1 | "More orientations are not enough" is general; PraNet-V2 did gain from longer flips | Abstract says so; Fig. 3 names Polyp-PVT. Title kept by the author | Done |
| 2, 6 | PraNet-V2's lead rests on epochs picked on the test sets | The body says it. Needs **runs with epochs picked on the 162 validation images**: only best and last epochs were kept | Runs decided: [DEC-45](../../../decisions/DEC-45.md) |
| 3 | Rules not met | Listed in Setup, for the questions of the paper | Done |
| 4 | Section 3 without numbers | Values, intervals and method given | Done |
| 5 | Flips with rotation missing from Table 2 | Row added; not run on PraNet-V2 | Done |
| 7 | Lambda picked on the test sets | Picked on validation images among seven values: 8 ([EXP-40](../../../experiments/EXP-40.md)) | Done |
| 8 | Eq. 4 uses the label, so agreement is not isolated | Said in the text. Needs **an arm without Eq. 4** | Runs decided: [DEC-45](../../../decisions/DEC-45.md) |
| 9 | Test-time averaging | Author: described, not named. Reason given: averaging makes masks agree by construction and hides the conflict, so the paper addresses training; nnU-Net cited; not called "common" any more, for want of proof; published polyp results (Jha et al.) cited, up on some sets and down on others; our December result added: no Dice gain on the validation images ([note](../../../notes/2027-01-01_test_time_augmentation.md)). Index and time not measured | Done |
| 10 | Roll against mirrors | Mirrors named as the exact test and a first step toward any roll | Done |
| 11 | "Same Dice", "no cost" | "No difference shown", "no loss shown" | Done |
| 12 | Values per hospital | Range given (0.9 to 2.7); all six in [POLYPGEN_FLIPS_1288](../../../reports/POLYPGEN_FLIPS_1288.md) | In part, no room |
| 13, 14, 15, 20 | Fig. 1 caption; empty masks; reference arm; exploratory label | Reworded | Done |
| 16, 21 | Five sets and a rotation column in Table 1 | No room; ASGNet's rotation is in the text | Left |
| 18 | Cost | Images seen and hours given; steps not | In part |
| 19 | Intervals for the shares | One term used; intervals over images in `evidence/runs/final_bias.txt` | In part, no room |
| 23 | Self-distillation | Named as untested in the limitations | Done |
| 24 | Who uses the index | Developers, beside Dice | Done |
| 25 | Lambda per network | Rule given; no value above 32 was tried on either network | Done |

The number check: every printed number it tested matches. Its D4, D5 and the stray 6.08 of D3 are fixed in the [evidence map](../../evidence_map.md); 0.69 [0.07, 1.30] is now 0.68 [0.07, 1.30], recomputed from recorded values. D2's -0.29 against -0.30 is rounding. D7 is settled: DEC-43 is complete.
