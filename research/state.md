---
type: state
description: Where the FCT research stands now - the one current status; update it whenever a result or decision lands.
updated: 2026-12-07
---

# Research state (7 Dec 2026)

**Question.** Does FCT (flip-consistency training: three supervised flipped views, label-directed consistency, lag-or-margin) improve polyp segmentation, and what in it does the work?

**Answer so far.** FCT beats vanilla on both networks ([CLM-01](claims/CLM-01.md)), but the gain comes from flipping the images: the consistency adds nothing measurable ([CLM-03](claims/CLM-03.md)), the three views do no better than random flips at the same compute ([CLM-04](claims/CLM-04.md)), and no pre-registered test shows FCT beating plain flip augmentation ([CLM-06](claims/CLM-06.md)). Plain flips give 76-86% of FCT's unseen-hospital gain ([CLM-07](claims/CLM-07.md)). A follow-up direction, a shading swap against a supposed brightness shortcut, was stopped by its pre-registered probe: the networks use polyp shading as a valid shape cue ([CLM-12](claims/CLM-12.md), [DEC-27](decisions/DEC-27.md)).

## Running now

Nothing. Every arm in [the raw evidence index](artifacts/_index.md) is complete except `S3_r2` (stopped after 2 evaluations, a pilot). HGM is dropped ([DEC-26](decisions/DEC-26.md)); the study covers Polyp-PVT and PraNet-V2.

## Open decisions (yours and the supervisor's)

1. **Paper framing** ([DEC-25](decisions/DEC-25.md)). "FCT beats flip augmentation" is not supported. The option the evidence supports: an FCT paper on what makes flip-consistency training work (the flips), with the dissection, the orientation fragility ([CLM-08](claims/CLM-08.md), [CLM-09](claims/CLM-09.md)) and the epoch-picking lesson ([CLM-10](claims/CLM-10.md)). Options in [HANDOVER section 7](history/HANDOVER.md).
2. **Optional third network**, vanilla against plain flips: 6-15 GPU-hours per network. Depends on 1. (Not HGM: dropped, [DEC-26](decisions/DEC-26.md).)

## Next actions

- Correct the wins page (artifact of 2 Dec) once the framing is decided.
- Draft the outline and abstract for the chosen framing.
- Before submission: check which official polyp recipes flip.

## Rules in force

- Checkpoint for the paper's tables: best five-set epoch ([DEC-15](decisions/DEC-15.md), supervisor). December tests: last 10 evaluations primary ([DEC-20](decisions/DEC-20.md)).
- Six seeds, paired; 95% t interval, exact permutation p ([DEC-07](decisions/DEC-07.md)).
- PolypGen is scored only with your go-ahead ([DEC-24](decisions/DEC-24.md)).
- The paper draft in the BACFR repository is frozen.

## Where the history is

[HANDOVER.md](history/HANDOVER.md) (5 Dec synthesis), [STORY.md](history/STORY.md) (the November framing; superseded), [FCT_tracker.xlsx](../FCT_tracker.xlsx) (spreadsheet mirror of these records).
