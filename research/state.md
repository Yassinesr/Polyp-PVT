---
type: state
description: Where the FCT research stands now - the one current status; update it whenever a result or decision lands.
updated: 2026-12-14
---

# Research state (14 Dec 2026)

## ELOC worktree

Run `python -I _tools/icm.py status CODP-S2` for the current gate.

See the [design draft](work/CODP-S2/01_design/output.md) and [diagnostic synthesis](reports/ELOC_DIAGNOSTICS_2026-12-14.md). The [frozen orientation diagnostic](../map/objects/eloc.md) completed on the original ERF base. Stage 2 is a candidate for a controlled comparison. No CODP training result exists. Next step is [design](../workflows/01_design/CONTEXT.md), with FLIP1, matched supervision and single-view selection controls. Use validation for new checkpoint selection. Historical rules below describe earlier comparisons. Patient grouping remains unverified.

**Question.** Does FCT (flip-consistency training: three supervised flipped views, label-directed consistency, lag-or-margin) improve polyp segmentation, and what in it does the work?

**Answer so far.** FCT beats vanilla on both networks ([CLM-01](claims/CLM-01.md)), but the gain comes from flipping the images: the consistency adds nothing measurable ([CLM-03](claims/CLM-03.md)), the three views do no better than random flips at the same compute ([CLM-04](claims/CLM-04.md)), and no pre-registered test shows FCT beating plain flip augmentation ([CLM-06](claims/CLM-06.md)). Plain flips give 76-86% of FCT's unseen-hospital gain ([CLM-07](claims/CLM-07.md)). A follow-up direction, a shading swap against a supposed brightness shortcut, was stopped by its pre-registered probe: the networks use polyp shading as a valid shape cue ([CLM-12](claims/CLM-12.md), [DEC-27](decisions/DEC-27.md)).

## Historical run inventory

Use the finished column in [runs.tsv](artifacts/runs.tsv). Distinguish explicit completion, all epochs without an end marker, unknown legacy status and incomplete runs. HGM is dropped ([DEC-26](decisions/DEC-26.md)); the study covers Polyp-PVT and PraNet-V2.

## Open decisions (yours and the supervisor's)

1. **Paper framing** ([DEC-25](decisions/DEC-25.md)). "FCT beats flip augmentation" is not supported. The option the evidence supports: an FCT paper on what makes flip-consistency training work (the flips), with the dissection, the orientation fragility ([CLM-08](claims/CLM-08.md), [CLM-09](claims/CLM-09.md)) and the epoch-picking lesson ([CLM-10](claims/CLM-10.md)). Options in [HANDOVER section 7](history/HANDOVER.md).
2. **Optional third network**, vanilla against plain flips: 6-15 GPU-hours per network. Depends on 1. (Not HGM: dropped, [DEC-26](decisions/DEC-26.md).)

## Historical paper tasks

- Correct the wins page (artifact of 2 Dec) once the framing is decided.
- Draft the outline and abstract for the chosen framing.
- Before submission: check which official polyp recipes flip.

## Historical comparison rules

- Checkpoint for the paper's tables: best five-set epoch ([DEC-15](decisions/DEC-15.md), supervisor). December tests: last 10 evaluations primary ([DEC-20](decisions/DEC-20.md)).
- Six seeds, paired; 95% t interval, exact permutation p ([DEC-07](decisions/DEC-07.md)).
- PolypGen is scored only with your go-ahead ([DEC-24](decisions/DEC-24.md)).
- The paper draft in the BACFR repository is frozen.

## Where the history is

[HANDOVER.md](history/HANDOVER.md) (5 Dec synthesis), [STORY.md](history/STORY.md) (the November framing; superseded), [FCT_tracker.xlsx](../FCT_tracker.xlsx) (spreadsheet mirror of these records).


## Current external generalization screen (11 Dec 2026)

The five frozen seed-1 checkpoints have been evaluated on the five locked standard benchmarks. A6 remains the strongest reference: official mDice equal-dataset mean on the three distinct-source sets is 72.525%, versus hard 71.281%, persistent 70.325%, global 69.728%, spatial 69.498%. Image-level paired three-view mean-fusion gains are modest: A6 +0.825 pp [−0.403,+2.213] on distinct-source sets; persistent +1.349 [+.147,+2.748], but persistent absolute performance remains lower than A6. The confidence intervals are image-level, not seed-level or group-aware. No method is promoted and no new training is launched. Full per-dataset effects, win fractions, estimands and caveats: [MULTIVIEW_FUSION_EXTERNAL_ANALYSIS_2026-12-11](reports/MULTIVIEW_FUSION_EXTERNAL_ANALYSIS_2026-12-11.md).

The distribution audit and [failure investigation](reports/FAILURE_MECHANISM_INVESTIGATION_2026-12-11.md) are exploratory. Retain the original report as published. The later distribution audit used an explicit tie tolerance and produced different win rates. Do not tune thresholds on these benchmarks.
