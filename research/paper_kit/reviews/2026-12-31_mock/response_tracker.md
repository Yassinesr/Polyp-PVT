---
type: note
description: "The mock review of 31 Dec 2026, item by item: what our results say, what is proposed for the paper, and what waits."
---

# Answers to the mock review of 31 Dec 2026

AI-simulated review: the [letter](author_letter.md), the [decision package](synthesis.md) and a [cross-check against this repository](repo_crosscheck.md). It judged the draft at 77e83ac41. The files are kept as received.

**Revised on 1 Jan 2027.** Done in `main.tex`: 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13 (left out of the abstract), 14, 15 (availability sentence), 16, 18, 19, 20, 21, 25, 27, 28, 29; and D5, D6, D7, E10, E11 of the cross-check. Kept as it was: 1 (title; the abstract names both networks), 22. Declined: 26. 5 and 17: the rule and the choice on validation images are in, provisional until [DEC-43](../../../decisions/DEC-43.md) has 16 and 32. 23 and 24: ranges of the seed spread in the captions. 26, second half: equivariant networks named in related work. The reviewer's alternative, agreement between other views, is in the limitations as untested. Left out: E7.

In the tables, "Proposed" is what was suggested on 31 Dec.

## Required changes

| # | Point | What we have | Proposed | State |
|---|---|---|---|---|
| 1 | Title too general | Two networks, mirrors, still images | Title kept (author, 31 Dec); say "two networks" in the abstract | Ready to write |
| 2 | Flips on PolypGen | PraNet-V2 level in Dice; Polyp-PVT's equal-cost flips and all indices running | Report them, whatever they give; drop "We make no claim" | Agreed; waits for [DEC-42](../../../decisions/DEC-42.md) |
| 3 | PraNet-V2's missing Dice gain not in the abstract | +0.22 [-0.53, 0.97] | Say it in the abstract | Ready to write |
| 4 | The index is what the loss lowers | Worst-orientation Dice; epochs picked on Kvasir and ClinicDB: +1.54 [0.32, 2.77] on Polyp-PVT's unseen sets | Put these before the index's smaller details; mark the first as post hoc | Ready to write |
| 5 | Lambda on Polyp-PVT picked on the test sets | 162 validation images | Choose it there | Agreed; waits for [DEC-43](../../../decisions/DEC-43.md) |
| 6 | Dice only at the best epoch | Four epoch rules for every arm ([FINAL_SCORES_1288](../../../reports/FINAL_SCORES_1288.md)) | Report the last epoch and the in-domain pick beside the best epoch, the unfavourable ones too | Ready to write |
| 7 | Closest prior work not described | Full text read | One sentence on what it studied, one on what it left open | Ready to write |
| 8 | Supervised consistency is known (AugMix and others) | Not cited | Cite; call ours a controlled test of that idea for orientation | Ready; references to be checked first |
| 9 | Release the split and labels | Nothing was re-annotated, so the masks are the public ones | Release the lists of the 1,288 and 162 file names, anonymised, with the code | Agreed; one sentence to add |
| 10 | Who re-annotated, how, why; the test images | "Re-annotated" was wrong: the masks are the original ones (author, 31 Dec). Test images: Kvasir 100, ClinicDB 62, the usual ones | Setup now says 1,288 of the usual 1,450, the other 162 held out for validation | **Done in main.tex** |
| 11 | Bias and instability not defined | `cause_probe.py`; intervals over 798 images | One equation and one sentence | Ready to write |
| 12 | Endoscopes roll, mirrors do not; light turns with the camera | Half and quarter turns probed; no fixed-light test | Present mirrors as a probe, not as a roll; add the light to the limits | Ready to write |

## Suggested changes

| # | Point | Proposed | State |
|---|---|---|---|
| 13 | Worst orientation is post hoc | Say so in the abstract | Ready |
| 14 | Ligatures lost in the PDF text | `cmap` and `glyphtounicode` in the preamble | Ready |
| 15 | No supplement or availability statement | One availability sentence. MICCAI allows no results in a supplement | Ready, after 9 |
| 16 | Cost only as 3.3 times | Iterations and passes per arm in one sentence | Ready |
| 17 | PraNet-V2's lambda sweep; a rule | One sentence with the rule; index on the validation images at 8, 16, 32: 4.50, 3.73, 2.89 | After DEC-43 |
| 18 | Fig. 1's rule not given | State it ([figures note](../../../../evidence/figures/README.md)) | Ready |
| 19 | Which flips in the abstract | "Flips at the same cost" | Ready |
| 20 | Interval method; which are confirmatory | t intervals paired by seed; same seed, same start and data order. Fixed before: 1.63, 1.19, the DEC-41 scores | Ready |
| 21 | Empty masks; set weights | Smoothed Dice, so two empty masks count as no change; sets weighted equally | Ready |
| 22 | 6.24 against 6.3 | **Not an error:** the unrounded mean is 6.254 | One word in the caption, if room |
| 23, 24 | Seed spread in Tables 1 and 2 | Index: 0.2-0.4, PraNet-V2 1.1. Give the range in the captions; the author does not want plus-minus signs in tables | Ready |
| 25 | Reference [21] is about uncertainty | Cite it for that | Ready |
| 26 | Test-time averaging not compared | Not added (author, 31 Dec). Related work already says why it differs: it multiplies the cost of inference. One clause may name it as not compared | Declined |
| 27 | FCT with rotated views | Say it was not tested | Ready |
| 28 | Warning index against confidence | Paragraph cut (author, 31 Dec); one sentence in the discussion, as future work, without a claim | **Done in main.tex** |
| 29 | A quantity an endoscopist uses | Say it is out of scope | Ready |

## The cross-check against this repository

It read the copy of 27 Dec (14487a7c8), before EXP-36, EXP-37 and EXP-38. Checked again on 31 Dec:

- **"No record found" (C1-C10): all ten now have one.** C1, C2, C4, C5, C6: [EXP-37](../../../experiments/EXP-37.md). C3: computed from `ceiling.tsv`. C7: post hoc note in [CEILING_1288](../../../reports/CEILING_1288.md). C8, C9: [EXP-38](../../../experiments/EXP-38.md). C10: [EXP-36](../../../experiments/EXP-36.md).
- **D1, D2, D3:** the paper's values are lambda 32's; the check had lambda 8's. That 2.26 is also the earlier gain of random flips is a coincidence.
- **D4:** resolved. With lambda 32, PraNet-V2's drop is 43, 51 and 48%, inside the range printed.
- **D5:** right. Settled by DEC-42.
- **D6: right, to be fixed in the paper.** ASGNet's recipe has left-right flips, rotation and crops, not left-right flips only.
- **D7: right, to be fixed.** Runs are 99 epochs (Polyp-PVT) and 29 (PraNet-V2), not 100 and 30.
- **E1, E4, E5, E6:** claims updated: [CLM-06](../../../claims/CLM-06.md), [CLM-07](../../../claims/CLM-07.md), [CLM-10](../../../claims/CLM-10.md), [CLM-11](../../../claims/CLM-11.md).
- **E2, E12:** the framing is now a decision, [DEC-44](../../../decisions/DEC-44.md); DEC-38's limit on the bias claim stands.
- **E9:** PolypGen's go-ahead for lambda 32 is in [DEC-41](../../../decisions/DEC-41.md).
- **E7:** Section 3 is about the preference after training. One clause may say that networks also start asymmetric ([CLM-09](../../../claims/CLM-09.md)).
- **E10, E11: right, to be fixed.** The paper should name the interval method and say that not every rule fixed in advance was met.
