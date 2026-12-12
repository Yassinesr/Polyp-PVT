---
type: state
description: Where the FCT research stands now - the one current status; update it whenever a result or decision lands.
updated: 2026-12-12
---

# Research state (12 Dec 2026)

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


## Current external generalization screen (11 Dec 2026)

The five frozen seed-1 checkpoints have been evaluated on the five locked standard benchmarks. A6 remains the strongest reference: official mDice equal-dataset mean on the three distinct-source sets is 72.525%, versus hard 71.281%, persistent 70.325%, global 69.728%, spatial 69.498%. Image-level paired three-view mean-fusion gains are modest: A6 +0.825 pp [−0.403,+2.213] on distinct-source sets; persistent +1.349 [+.147,+2.748], but persistent absolute performance remains lower than A6. The confidence intervals are image-level, not seed-level or group-aware. No method is promoted and no new training is launched. Full per-dataset effects, win fractions, estimands and caveats: [MULTIVIEW_FUSION_EXTERNAL_ANALYSIS_2026-12-11](reports/MULTIVIEW_FUSION_EXTERNAL_ANALYSIS_2026-12-11.md).

**Next:** the A6 validation per-image record is now archived. Run the read-only failure-view exporter and inspect the worst/best cases; verify image/video/patient grouping before completing the representation-versus-utilization diagnosis. Do not continue inference threshold sweeps on the already inspected benchmarks.

Read-only next diagnostic: `analyze_fusion_deltas.py` reports per-image median, quantiles, 10% trimmed mean, win/loss fractions, and sensitivity to the five largest gains. Run it on the already-produced JSON; it does not load or modify the dataset.


## A6 validation per-image follow-up (12 Dec 2026)

The 162-image A6 seed-1 validation records are archived at [A6_validation_per_image_2026-12-12.json](measurements/A6_validation_per_image_2026-12-12.json), with the accompanying [failure-analysis report](reports/A6_VALIDATION_PER_IMAGE_FAILURE_ANALYSIS_2026-12-12.md). On this validation population, upright normalized hard Dice is 91.7408%, three-view mean-probability fusion is 91.4888% (−0.2520 pp), and the ground-truth pixel oracle is 94.0528% (+2.3120 pp versus upright). The oracle is an upper bound, not a deployable method. These are development-set image-level measurements, not independent confirmation or group-aware inference.

The read-only [export_a6_failure_views.py](../export_a6_failure_views.py) was run successfully on the user's machine. It reproduced all ten selected cases against the archived per-image JSON and exported upright/H-flip/V-flip predictions, masks, fused/oracle masks, and provenance. The generated PNG/NPZ outputs remain local and are not committed.

The [A6 failure-view case study](reports/A6_FAILURE_VIEW_CASE_STUDY_2026-12-12.md) identifies both transformed-view under-segmentation and over-segmentation. High H/V agreement is not a reliability signal: e.g. 208.png (H/V IoU 0.924) and cju7ey10f2rvf0871bwbi9x82.png (0.955) have jointly harmful transformed predictions. In the five selected worst cases, H/V repair 1,152/1,949 upright-error pixels but damage 61,491/67,686 upright-correct pixels. The five selected best cases show the opposite pattern. The per-view min-max normalization is numerically a no-op on these ten maps (maximum raw/normalized difference about 7.5e-9); equal-weight fusion behaves nearly like majority voting.

**Next:** do not fit a reliability gate or fusion weights on these ten selected extremes. Run a matched, all-162-image orientation diagnostic across existing vanilla, plain-flip, and FCT checkpoints under the pre-specified seed/checkpoint rules. This remains diagnostic of training-time flip robustness; the current handover does not authorize test-time augmentation as the paper method. No dataset changes or new training are implied.


## A6 exported case study (12 Dec 2026)

The user ran `python export_a6_failure_views.py` successfully. All ten exported cases reproduced the archived A6 measurements. The text report is [A6_FAILURE_VIEW_CASE_STUDY_2026-12-12.md](reports/A6_FAILURE_VIEW_CASE_STUDY_2026-12-12.md). A visual contact sheet was generated locally and is not committed because it contains derived image/mask outputs.

The ten cases are selected extremes from 162 and must not be treated as a representative sample. The findings support two descriptive failure modes (transformed-view under-segmentation and over-segmentation), show that high H/V agreement can be jointly wrong, and show that one view can occasionally contain substantial complementary information. Oracle/repair/damage values are ground-truth-dependent and are not inference-time reliability signals.

## Matched PraNet-V2 validation orientation diagnostic (12 Dec 2026)

A fixed, read-only three-arm protocol is now committed in [VALIDATION_ORIENTATION_DIAGNOSTIC_PROTOCOL_2026-12-12.md](reports/VALIDATION_ORIENTATION_DIAGNOSTIC_PROTOCOL_2026-12-12.md), with implementation in [validation_orientation_diagnostic.py](../validation_orientation_diagnostic.py) and a two-GPU runner in [run_validation_orientation_diagnostic.sh](../run_validation_orientation_diagnostic.sh).

- Arms: `PRANETV2_VANILLA`, `PRANETV2_FLIP1`, `PRANETV2_S3LMUP`; seeds 1–6 paired.
- Checkpoint: raw `model_pth/<ARM>_s<SEED>/PolypPVT.pth`, the existing best-five-benchmark-set checkpoint used for the paper tables. FLIP1's EMA checkpoint is deliberately not used.
- Dataset: exact locked 162-image `ValidationDataset`, verified against `runs/external_generalization_s1/manifest.json`.
- Primary endpoints: native-352 raw H/V flip gap, and H/V normalized hard-Dice delta against upright. Secondary endpoints include worst-view Dice and 5/10/20 pp large-loss rates.
- Statistics: seed is the inferential unit (n=6), paired 95% t intervals and the repository's exact 2n-split permutation test. Per-image distributions are descriptive; the manifest has no patient/video group key.
- No training, threshold tuning, benchmark inference, or test-time augmentation is part of this diagnostic.

**Execution:** on the research machine, run `bash run_validation_orientation_diagnostic.sh`. GPU 0 evaluates seeds 1–3 and GPU 1 evaluates seeds 4–6. The runner checks the existing checkpoints/logs, the locked dataset manifest, and the tested PraNet-V2 host commit before inference. Results are written locally to `runs/validation_orientation_3arm_2026-12-12/`; nothing is committed automatically. If a run is interrupted, inspect `gpu0.log` / `gpu1.log` and resume with `RESUME=1 bash run_validation_orientation_diagnostic.sh`.

**Current status:** protocol, CPU metric self-test, syntax checks, and a synthetic aggregation smoke test pass; actual GPU inference is pending because the 18 checkpoint files and ValidationDataset are available on the research machine, not in the uploaded A6 ZIP or GitHub repository.

