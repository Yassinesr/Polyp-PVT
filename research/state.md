---
type: state
description: Where the FCT research stands now - the one current status; update it whenever a result or decision lands.
updated: 2026-12-31
---

# Research state (31 Dec 2026)

**Question.** An ideal network gives the same mask whichever way an image is turned. Do flips in training get a polyp network there, or does it have to be told that its views must agree?

**Answer so far.**

1. No network reaches the ideal: a flip changes the masks of six polyp networks by 8.1-15.6% ([CLM-13](claims/CLM-13.md)).
2. Flips help, then stop. On Polyp-PVT the index falls from 12.5% to 8.0%, and three times the training leaves it at 7.9%. FCT reaches 6.3% at about that cost ([CLM-14](claims/CLM-14.md)).
3. Showing the views side by side without comparing them is not enough: 7.8% ([CLM-15](claims/CLM-15.md)).
4. PraNet-V2 supports this: 8.6% for FCT against 9.8% for equal-cost flips, with lambda 32 chosen on validation images.
5. In Dice, FCT is ahead of training without flips on both networks, unseen hospitals included ([CLM-01](claims/CLM-01.md)). Ahead of equal-cost flips: on Polyp-PVT only, and not under every way of picking the epoch ([CLM-06](claims/CLM-06.md)).

**What must not be claimed.** That FCT beats flips in Dice at unseen hospitals or on PraNet-V2 ([CLM-06](claims/CLM-06.md), [CLM-07](claims/CLM-07.md)); that the consistency adds upright Dice over the three views ([CLM-03](claims/CLM-03.md)); that FCT's lead always lies in the instability ([CLM-16](claims/CLM-16.md)); that it handles free rotation ([EXP-29](experiments/EXP-29.md)); that the consistency loss is new.

**"FCT" means** three supervised views with unweighted consistency: `S3FUP_L80` (Polyp-PVT, lambda 8) and `PRANETV2_S3FUP_L320` (PraNet-V2, lambda 32). Records before 20 Dec use an earlier version (`S3LMUP`); each claim says which one its numbers come from.

## The paper

[main.tex](paper_kit/main.tex), full draft, led by consistency ([DEC-44](decisions/DEC-44.md)). MICCAI 2027: register by 11 Feb, paper by 25 Feb. [Where every number comes from](paper_kit/evidence_map.md). [Answers to the mock review](paper_kit/reviews/2026-12-31_mock/response_tracker.md).

## Pending

- [DEC-42](decisions/DEC-42.md): flips against FCT on PolypGen, Dice and index, inference only. Reported in the paper whatever it gives.
- [DEC-43](decisions/DEC-43.md): Polyp-PVT's lambda chosen again on the 162 validation images, among 0.5 to 32; 16 and 32 to be trained, seeds 1-3. The paper uses what the rule picks.

## Open decisions (yours and the supervisor's)

1. **Supervisor's agreement** to the consistency-led framing and the title ([DEC-44](decisions/DEC-44.md)).
2. **"Re-annotated" looks wrong.** The records and the paper call the 1,288 training images re-annotated. Checked 31 Dec: all 1,288 images and masks are identical to those of the same name in `dataset/TrainDataset1450`, and the other 162 there are `ValidationDataset`, masks identical. So the set is that split minus 162 held-out images. Not checked: whether `TrainDataset1450` itself equals the official masks. The author allows the labels to be released (31 Dec) and is to confirm the wording.
3. **The standard 1,450-image split:** not run for the paper; a reviewer will ask.
4. **WDNet** ([DEC-28](decisions/DEC-28.md)): not in the paper. Its rule says it is reported whatever the outcome; only `WDNET_VANILLA_s1` finished, and its log is not pushed.

## Rules in force

- Checkpoint for the paper's tables: best five-set epoch ([DEC-15](decisions/DEC-15.md)), with the last epoch reported beside it.
- Six seeds, paired; 95% t interval, exact permutation p ([DEC-07](decisions/DEC-07.md)).
- PolypGen is scored only with your go-ahead ([DEC-24](decisions/DEC-24.md)); given for DEC-41 and DEC-42.
- The older paper draft in the BACFR repository is frozen.

## Where the history is

[STATE_2026-12-31.md](history/STATE_2026-12-31.md) (the status page and its run log up to this day), [HANDOVER.md](history/HANDOVER.md) (5 Dec synthesis), [STORY.md](history/STORY.md) (the November framing; superseded), [FCT_tracker.xlsx](artifacts/FCT_tracker.xlsx).
