# ERF feasibility decision
Date: 2026-12-10. Status: exploratory, not a validated method.

A6 is the matched supervised I/H/V mean-flip control. Checkpoint SHA256 8ed8744972287cf7ad14fb89b7976380f8a7de215d774a7aea6684c6f7e70266. All numbers below supplied by researcher, on reused source validation, 162 images, image-level cross-fitting. Hard Dice after per-view minmax at .5; not benchmark threshold-sweep mDice. No independent replication.

## Results and decisions
A6 upright 91.7408%. Fixed and unconstrained linear prediction selection fails; pixel oracle 94.0528%, 247079 correctable pixels. Conservative margins do not improve Dice: spatial/RGB .80 edits 676 pixels, corrects 344, harms 332, captures .139% of oracle opportunity. Higher margins abstain completely.

Frozen-feature probe primary threshold .50:
| Arm | Dice % | Corrected | Damaged | Shared corrected |
|---|---:|---:|---:|---:|
| prob_rgb add | 91.962 | 56024 | 46519 | 19 |
| prob_rgb remove | 91.819 | 35753 | 29793 | 2838 |
| prob_rgb both | 92.040 | 91777 | 76312 | 2857 |
| features add | 91.806 | 63421 | 50736 | 2256 |
| features remove | 91.618 | 68733 | 78888 | 17224 |
| features both | 91.680 | 132154 | 129624 | 19480 |

Primary gate false. Feature arm recovers more shared errors but lower Dice and worse preservation; increased count does not establish useful independent signal because model capacity and coverage differ. Direction-specific probability/RGB is a positive descriptive result, not proof of superiority or passage of +.50pp gate. Do not tune thresholds on reused validation. Stop further sweeps there.

## Closest work constraints
- Correction of medical image segmentation errors through contrast learning with multi-branch (2025), https://www.sciencedirect.com/science/article/abs/pii/S0952197625005640 : positive, negative and anchor branches already exist.
- PrysmNet, https://www.nature.com/articles/s41746-026-02345-7 : boundary-centric refinement and image feature guidance already exist.
- RACE-Triage, https://arxiv.org/abs/2611.08962 : out-of-fold mask-independent error triage, leaves masks unchanged. Highlights nonalignment of independently trained feature channels.
Do not claim generic error heads, residual corrections, or out-of-fold error estimation as novel.

## Next decisive experiment: region-level counterfactual correction utility
Hypothesis: spatially coherent proposals and image-level benefit supervision outperform independent pixel error classification at matched edit budget. Not a novelty assertion.
Use a fixed base trained on a grouped source-fit partition; a disjoint source correction-training partition produces genuine unseen predictions from that same fixed base. Keep a third grouped source-development partition for selecting correction models and an untouched external confirmation cohort, after approval. Verify image content hashes, patient/video identity where available, and checkpoint provenance. If grouping metadata absent, report limitations. Do not use the already inspected 162-image set for further threshold tuning. Split sizes to be determined after metadata audit. Alternative: cross-fit probability/RGB models only, with explicitly acknowledged shift when refitting final base. Do not assume independently trained intermediate feature channels align.

1. Freeze base. Generate I/H/V predictions. Candidate additions/removals are connected components of disagreement with upright. A separate image-conditioned residual candidate generator can propose edits beyond disagreement, but must be trained only on correction-training samples. Include a no-op action.
2. Learn expected Dice change for candidate edits using local mask/probability/image context; direct target computed with source GT. For base counts T=TP, D=predicted area+GT area, added/removed region with changes dT,dP, target is 2(T+dT)/(D+dP)-2T/D. Empty-mask convention matches evaluator. Selection at inference does not access GT; predicted scores only. Recompute utilities or select one edit initially; do not assume additivity.
3. Compare unchanged base, fixed union/intersection, directional probability/RGB, a conventional image-conditioned residual refiner of matched capacity, and candidate utility routing. Separate shared/complementary errors and FN/FP, report matched edit coverage, per-image Dice, damaged pixels, number of harmed images, inference compute. Same candidate bank for utility vs fixed selection; assess candidate generator oracle separately.
4. Screening gate fixed before training: +.50 Dice pp over unchanged base and +.50 pp over the strongest matched simple refiner on source development, positive net recovery, no increase in false-negative burden; record all arms. Gate is exploratory, not significance. If useful, lock settings, paired seeds, second backbone, independent external confirmation. If candidate oracle poor or predictor cannot preserve correct regions, stop rather than add complexity.
5. Novelty review only for actual successful mechanism; broad architecture is not a contribution yet.

No new architecture or GPU runs executed in this commit. First audit grouping metadata and available source partitions before implementing the training split.

## Region utility screen outcome (2026-12-10)
User-reported fresh source-only run: best base validation Dice .9131; 29 epochs. Utility fit 1203 proposals on 129 region-fit images. Development hard Dice (%): upright 90.586, union 89.975, intersection 89.819, mean 90.812, pixel_add 90.575, pixel_remove 90.914, pixel_both 90.910, largest_region 89.413, confidence_region 90.537, utility_region 90.573, single_region_oracle 92.256. Utility recovers 6943 pixels, damages 11867, shared recovered 0, 69 harmed images. Pixel_both recovers 129389, damages 94528, shared recovered 690. Oracle recovers 201184, damages 43513 but no harmed images under the Dice objective; oracle is not deployable. Gate false. Stop this tested ridge region-utility mechanism rather than tune on development. Direction-specific probability/RGB correction has a modest positive descriptive gain in both studies (+.299 and +.324 pp), below the prespecified threshold; not independent external replication. No claim that all region-level or feature-based methods fail. Next decision: prioritize mechanisms that improve the backbone's own representations, using error recovery as a training-time objective rather than repeatedly selecting edits at inference. Requires literature review and fresh protocol before implementation. No further benchmark or GPU run executed here.
