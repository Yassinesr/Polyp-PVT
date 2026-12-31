---
type: state
description: Where the FCT research stands now - the one current status; update it whenever a result or decision lands.
updated: 2026-12-31
---

# Research state (31 Dec 2026)

**Question.** Does FCT (flip-consistency training: three supervised flipped views, label-directed consistency, lag-or-margin) improve polyp segmentation, and what in it does the work?

**Answer so far.** FCT beats vanilla on both networks ([CLM-01](claims/CLM-01.md)), but the gain comes from flipping the images: the consistency adds nothing measurable ([CLM-03](claims/CLM-03.md)), the three views do no better than random flips at the same compute ([CLM-04](claims/CLM-04.md)), and no pre-registered test shows FCT beating plain flip augmentation ([CLM-06](claims/CLM-06.md)). Plain flips give 76-86% of FCT's unseen-hospital gain ([CLM-07](claims/CLM-07.md)). A follow-up direction, a shading swap against a supposed brightness shortcut, was stopped by its pre-registered probe: the networks use polyp shading as a valid shape cue ([CLM-12](claims/CLM-12.md), [DEC-27](decisions/DEC-27.md)). The orientation bias is in the pretrained Polyp-PVT backbone, not in random weights; on PraNet-V2 it is already there in random weights ([EXP-20](experiments/EXP-20.md), [CLM-09](claims/CLM-09.md) narrowed).

**Sources disagree (recorded, not resolved).** [CLM-03](claims/CLM-03.md) reads the consistency's gain over the three views (+0.0016 five-set Dice, six seeds) as not measurable, because its interval includes 0. The MICCAI story the supervisor endorses reads the same six-seed mean as the label-aware weight's contribution and presents FCT as flipping first and label-aware weighted consistency second. Both read the same runs.

## Running now

Nothing running.

- Pending ([DEC-43](decisions/DEC-43.md)): Polyp-PVT's lambda chosen again on the 162 validation images, inference only; the paper uses what the rule picks.
- Pending ([DEC-42](decisions/DEC-42.md)): flips against FCT on PolypGen, Dice and index, inference only; reported in the paper whatever it gives.
- Done 31 Dec ([EXP-38](experiments/EXP-38.md)): final scores; FCT ahead of vanilla on PolypGen on both networks, ahead of equal-cost flips in Dice on Polyp-PVT only.
- Dropped 31 Dec, before any run: DEC-40 part 2 (flips at 6x). Framing: Polyp-PVT carries the story, PraNet-V2 supports it.
- Done 31 Dec ([EXP-37](experiments/EXP-37.md)): at equal training cost plain flips stop short of FCT's index on both networks (PraNet-V2 with lambda 32, chosen on validation images).
- Done 28 Dec ([EXP-36](experiments/EXP-36.md), [DEC-39](decisions/DEC-39.md)): the preference for upright follows the share of upside-down training images on both networks and is gone at 50%.
- Done 26 Dec ([EXP-35](experiments/EXP-35.md), [DEC-38](decisions/DEC-38.md)): plain flips remove about as much of the systematic bias as FCT (75-77% against 77-79%); FCT's lower index comes from less seed-to-seed instability.
- Done 25 Dec ([EXP-34](experiments/EXP-34.md), [DEC-37](decisions/DEC-37.md)): mirror training reverses the bias on PraNet-V2 too (r = -0.61); no single property of the polyp carries it (mostly outline in the PVTv2 networks, light and colour in PraNet-V2). Cue search closed.
- Done 24 Dec ([EXP-33](experiments/EXP-33.md), [DEC-36](decisions/DEC-36.md)): 74-84% of the upside-down preference sits in the polyp's own appearance; the direction of light on it is not the cause; the exact property is unknown.
- Done 23 Dec ([EXP-32](experiments/EXP-32.md), [DEC-35](decisions/DEC-35.md)): mirror training reverses the upside-down bias (r = -0.72), so the polyp data set its direction; 78-96% of the mask change is seed-specific instability; FCT removes about three quarters of the systematic part.
- Done 22 Dec ([EXP-31](experiments/EXP-31.md), [DEC-34](decisions/DEC-34.md)): the corrected index (an empty mask counts as 1) passes on PolypGen: AUROC 0.906, 0.943, 0.875; better than a 4-pixel shift, level with the network's own confidence.
- Done 22 Dec ([EXP-30](experiments/EXP-30.md), [DEC-33](decisions/DEC-33.md)): the same hard images are unstable in every network probed; the index measures orientation bias but fails the reliability rule on PraNet-V2, because it cannot see consistently empty masks.
- Done 21 Dec ([EXP-27](experiments/EXP-27.md)): PolypGen for the unweighted FCT: 6/6 over vanilla on both networks (Polyp-PVT +0.0062, PraNet-V2 +0.0250 pooled), level with the weighted FCT.
- Done 21 Dec ([EXP-29](experiments/EXP-29.md)): FCT halves the bias under the flips and the half turn, but removes only 13-24% under quarter turns and transposes.
- Done 21 Dec ([EXP-28](experiments/EXP-28.md)): every network is most stable under the left-right flip and about equally unstable under the other six orientations of the square, quarter turns included.

- Done 21 Dec ([EXP-26](experiments/EXP-26.md)): PraNet-V2 with the unweighted consistency at λ 8 beats vanilla on every seed (+0.0196 [+0.0124, +0.0268], 6/6, official) and is level with the weighted FCT (+0.0028, 3/6).
- Done 20 Dec ([EXP-25](experiments/EXP-25.md), DEC-30): unweighted consistency peaks at λ 8 (0.8713), above FCT (0.8708); the paper drops "the label-aware weight adds Dice".
- Done 18 Dec ([EXP-22](experiments/EXP-22.md), [EXP-23](experiments/EXP-23.md)): the pull between flipped views is not adopted.
- Done 15 Dec ([EXP-21](experiments/EXP-21.md)): FCT beats rotation + flips at its batch by +0.0060, 6/6.
- Finished, not pushed: `WDNET_VANILLA_s1` ([DEC-28](decisions/DEC-28.md)).

## Open decisions (yours and the supervisor's)

1. **Paper framing** ([DEC-25](decisions/DEC-25.md)). Being written as the MICCAI story: flipping is the main topic, label-aware weighted consistency the second component; Polyp-PVT is the only network dissected. "FCT beats flip augmentation" stays unsupported as a pre-registered claim ([CLM-06](claims/CLM-06.md)).
2. **Third network** ([DEC-28](decisions/DEC-28.md), to confirm): WDNet's vanilla baseline is 30 points under the other two networks. Keep it as a stated low-capacity case, or drop it before its FCT seeds.
3. **The label-aware weight's claim** after [EXP-22](experiments/EXP-22.md): against unweighted consistency at its best λ the weight adds +0.0002 on the mean (FCT ahead on 5/6). What it still shows: the same gain at λ = 0.5, flat over λ 0.25-2, where the unweighted pull needs λ = 2. The story's second contribution needs rewording.

## Next actions

- Push `WDNET_VANILLA_s1` and the `PVT_VANILLA_3X_FLIP16_s*` logs; give each a home in `../evidence/logs/` (see [maintenance](../_meta/MAINTENANCE.md)).
- The recipe audit (which official polyp recipes flip) is done: 14 of 20 repos flip by default; the PraNet family does not.

## Rules in force

- Checkpoint for the paper's tables: best five-set epoch ([DEC-15](decisions/DEC-15.md), supervisor). December tests: last 10 evaluations primary ([DEC-20](decisions/DEC-20.md)).
- Six seeds, paired; 95% t interval, exact permutation p ([DEC-07](decisions/DEC-07.md)).
- PolypGen is scored only with your go-ahead ([DEC-24](decisions/DEC-24.md)).
- The paper draft in the BACFR repository is frozen.

## Where the history is

[HANDOVER.md](history/HANDOVER.md) (5 Dec synthesis), [STORY.md](history/STORY.md) (the November framing; superseded), [FCT_tracker.xlsx](artifacts/FCT_tracker.xlsx) (spreadsheet mirror of these records).


## Current external generalization screen (11 Dec 2026)

The five frozen seed-1 checkpoints have been evaluated on the five locked standard benchmarks. A6 remains the strongest reference: official mDice equal-dataset mean on the three distinct-source sets is 72.525%, versus hard 71.281%, persistent 70.325%, global 69.728%, spatial 69.498%. Image-level paired three-view mean-fusion gains are modest: A6 +0.825 pp [−0.403,+2.213] on distinct-source sets; persistent +1.349 [+.147,+2.748], but persistent absolute performance remains lower than A6. The confidence intervals are image-level, not seed-level or group-aware. No method is promoted and no new training is launched. Full per-dataset effects, win fractions, estimands and caveats: [MULTIVIEW_FUSION_EXTERNAL_ANALYSIS_2026-12-11](reports/MULTIVIEW_FUSION_EXTERNAL_ANALYSIS_2026-12-11.md).

**Next:** verify image/video/patient grouping and inspect per-image delta distributions; complete the representation-versus-utilization diagnosis before specifying any new training-time objective. Do not continue inference threshold sweeps on the already inspected benchmarks.

Read-only next diagnostic: `analyze_fusion_deltas.py` reports per-image median, quantiles, 10% trimmed mean, win/loss fractions, and sensitivity to the five largest gains. Run it on the already-produced JSON; it does not load or modify the dataset.
