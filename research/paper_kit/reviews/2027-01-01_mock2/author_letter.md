# Review Letter

## Decision

Major revision. The study is careful, the question is clear, and the Polyp-PVT result is well supported: FCT gives a lower orientation index than equal-cost flips on every seed, at the last epoch too, and for every consistency weight from 2 to 8. The revision is needed mainly because the claim that FCT carries over to PraNet-V2 rests on epochs chosen on the five test sets, and the one check free of that choice leaves the lead unresolved. Other reasons are that several results the text relies on are not in the paper, under a format that allows no results in a supplement, and that the ablation does not separate agreement from a label-guided term. The title and abstract also generalise from one network. Most of this can be answered from existing checkpoints or by rewriting; two short new runs may be needed.

## Strengths

- The paper asks one question and builds its controls around it. The equal-cost flip arm and the three-view arm without consistency separate longer training and more orientations per step from agreement between orientations.
- The related-work paragraph says what the closest polyp work found and which question it leaves open, so the gap can be judged.
- Selection-free checks are reported, including unfavourable ones, and the paper concludes candidly that the Dice gain over flips depends on the epoch.
- The interval method, the pairing by seed and the comparisons fixed in advance are stated, and the one analysis chosen after seeing the results is labelled where it is reported.
- The index conventions are stated, including how empty masks count.
- The six-network audit spans the main design families in current polyp segmentation, from a Res2Net CNN to a SAM2 encoder, all retrained on one split.
- The external set is kept out of every decision: “PolypGen is used for no choice.”
- The probes cover the whole symmetry group of the square, not only the two mirrors, and the paper says where FCT helps and where it does not.
- There is no cost at inference: “Inference is unchanged and uses the upright image only.”
- Fig. 1 states how its image was chosen, and the limitations name the weak points, including epoch selection on the test sets and the untested clinical conditions.

## Required Changes

Claims in the title and abstract

1. [Title; Abstract, last sentence; Fig. 3 caption] The title and the abstract's closing sentence, “More orientations are not enough; they have to agree.”, state a general result. But on PraNet-V2, “On PraNet-V2, flips reach 11.4% and, at FCT’s cost, 9.8%.”, a larger step than FCT's further 1.19 points. Say in the abstract that longer flip training helped PraNet-V2 but stopped above FCT, and limit the claim that longer training does not help to Polyp-PVT. Consider a title that names mirror consistency.
2. [Abstract, PraNet-V2 sentence] The abstract reports that FCT lowers PraNet-V2's index below equal-cost flips without the body's note that the lead is uncertain at the last epoch. Add that qualifier, or replace the sentence with the result of item 6.

Results that must be in the paper

3. [§5, as a compact table or paragraph] The paper says “Not every rule we fixed was met; all will be listed with the code”, and the three comparisons marked as fixed in advance are all met. List every rule fixed in advance in the paper, with its outcome, and say which reported results each failed rule qualifies.
4. [§3] The experiments with 25, 50 and 75% of images turned, the polyp-only turns and the grid shifts are stated as findings without values, intervals or method. Give each with an interval and describe how a polyp alone is turned in a test image, or remove the claim.
5. [Table 2] The flips-with-rotation arm, the recipe most polyp networks use, comes within 0.69 points of FCT on the index, but it appears in one sentence only, without its Dice and without a Table 2 row. Add it to Table 2 with index and Dice for Polyp-PVT, and say whether it was run for PraNet-V2.

Selection on the test sets

6. [§5; Table 2, PraNet-V2 columns] The PraNet-V2 index lead is measured at epochs chosen on the five test sets, and the last epoch gives “Its seeds vary more, and the lead is less certain at the last epoch (1.44 [−2.22, 5.10]).” The 162 validation images are used only to choose the consistency weight. Choose the epoch of every arm on those images, report the PraNet-V2 index and Dice comparisons at that epoch, and qualify the abstract and the contributions if the lead does not hold.
7. [§4; §5; Fig. 3, right] For Polyp-PVT the weight is “It is 8 for Polyp-PVT, chosen from {0.5, 1, 2, 4, 8} by Dice on the five test sets”, the same sets on which FCT's Dice is compared, and the check on three unseen sets inherits this choice. Re-choose it on the validation images, or fix it in advance and report Dice for every value in Fig. 3.

What the ablation shows

8. [Table 2; §5] The three-view arm and FCT differ in all three consistency terms, and the term in Eq. (4) uses the label. The text says “The three views and FCT see the same images; only the consistency differs” and credits the 1.54-point difference to agreement alone. Report an arm with only the terms of Eq. (3), at the same weight and cost, or narrow the attribution.

Comparisons and framing

9. [§1; §5; Table 2] The paper dismisses test-time averaging because “the common remedy averages several predictions at test time [7], which multiplies the cost of inference”, without giving that cost. Averaging over the upright image, its mirrors and the half turn gives mirror agreement by construction, and mirroring is the default in widely used medical segmentation pipelines such as nnU-Net. Report test-time averaging for the equal-cost flip arm (index, Dice, inference time), or explain in a sentence why it is out of scope, and cite the default practice.
10. [Title; §1; §2; §6, or a new result in §5] The paper argues from endoscope roll, which is a rotation, but FCT trains and is tested on mirrors, which no camera motion produces, and under quarter turns and transposes it lowers the change by only 13–24%. Either frame the paper as a study of mirror consistency with roll as background, or add an FCT arm whose views include quarter turns and report it under all eight orientations.

## Suggested Changes

11. [Abstract; §6] The abstract says FCT and equal-cost flips “reach the same Dice” at the six hospitals, and §6 says “at no cost in accuracy”. The intervals show no difference but allow a loss of about one point, and no equivalence margin is stated. Say instead that no Dice difference was shown, with the intervals, or test a margin stated in advance.
12. [§5, PolypGen paragraph; Table 3] The paper reports the pooled PolypGen comparison and says only that its direction holds at all six hospitals. Give the six per-hospital values, one row each in Table 3.
13. [Fig. 1 caption] The caption ends with “the middle network did not exist yet”, which a reader cannot interpret. Say that the image was chosen before the equal-cost flip arm was trained.
14. [§5, PolypGen paragraph] The PraNet-V2 check gives a second value for when an empty mask counts as a full change, which reads like the default convention of §2. State the alternative convention exactly, and say how many PolypGen images have an empty mask in any orientation for each arm.
15. [§5] The reductions of 40–53% and 13–24% do not say against which arm, or for which networks, they are measured. Name the reference arm and networks for each.
16. [Table 1] Table 1 gives per-set values for ColonDB and ETIS only. If space allows, give all five test sets.
17. [Tables 1 and 2] No table gives a seed dispersion. Add a seed standard deviation to each mean.
18. [§4] Equal cost is matched in images seen, but FCT takes a third as many optimiser steps with three views per step. Give the optimiser steps, views per step, wall-clock time and peak memory for each arm.
19. [§5] The shares from the split into systematic bias and instability have no intervals, and it is not said whether each share is a ratio of means or a mean of ratios; the text also moves between what flips remove and what they leave. Give each share with a seed-level interval, state the aggregation, and use one term.
20. [§5, setup] About twenty-five intervals are reported and three are marked as fixed in advance. Say that the unmarked comparisons are exploratory.
21. [Table 1] The audit records only whether each recipe flips images, although the text says ASGNet also rotates and crops. Add a rotation column, and crops if space allows.
22. [§1, Related work] Group-equivariant architectures build the symmetry into the layers and need no extra passes at inference, and they are not mentioned. Place FCT against them in one sentence.
23. [§5] A consistency term with a stop-gradient also acts as self-distillation, which lowers the variance between runs in general. That reading fits the finding that FCT mostly reduces instability and helps somewhat under rotations it never sees. Add a control with the same consistency between two non-orientation views, such as two scales of the upright image, or discuss this reading.
24. [§2 or §6] The index counts a polyp missed in every orientation as perfect agreement, and no link to a quantity an endoscopist uses is given. Say in one sentence who is meant to use the index and how.
25. [Fig. 3 or §5] The weight is 8 for Polyp-PVT and 32 for PraNet-V2, each the largest value in its grid, and no rule is given for a third network. Report the index and Dice for each value on PraNet-V2, and say whether larger values were tried for either network.

## Questions for the Authors

- Will the lists of training and validation images be shared with reviewers in an anonymous form?
- Does a seed fix the data order and the augmentation draws as well as the starting weights?
- Is the share of images on which FCT is steadier counted over images averaged across seeds or over image and seed pairs, and how are ties counted?
- How many weight values and arms were run for PraNet-V2 before the weight of 32 was fixed, and was its rule fixed in advance written before or after the result with a weight of 8 was known?
- Where does reference [28] state that full labels guarantee predictions consistent under the transformation?
- How many held-out Kvasir and ClinicDB test images are used, and are they the standard test images of the usual split?
- Were the six training recipes kept as published apart from the common image size and scales, or were other parts harmonised?

## Appendix

### How This Review Was Run

Five AI-simulated reviewer roles read the manuscript: a Journal-Fit Reviewer, three peer reviewers (methodology; polyp segmentation benchmarks and augmentation methods; geometric deep learning and colonoscopy deployment), and a Devil's Advocate. An editorial synthesis then combined their reports. Each role first fixed its scoring plan, then reviewed the paper. All five roles ran in one session of one model family from one provider, one after another, so later roles could see earlier reports. Separate roles do not make independent reviewers, and their errors may be correlated. The same session had earlier reviewed a previous draft of this manuscript and, separately, read the authors' code repository. Four of the five scoring plans were carried over from that earlier review, and the roles were told to judge only from this PDF. The target you confirmed, MICCAI 2027, was used only for the format rules you stated: 8 pages plus 2 of references, double-blind, and no results in a supplement. No review criteria of that venue were applied. This letter is for reading. A re-review or the revision coach works from the decision package, not from this letter.

### Limits of This Review

- The review is AI-simulated and is not calibrated against human reviewers.
- The whole manuscript was read, figures and tables included. The individual seed dots in Fig. 3 could not be read and were not used. No appendix, supplement or code was part of the submission.
- Earlier exposure to a previous draft and to the authors' repository may have shaped what the roles looked for, even though no finding relies on anything outside this PDF.

### Reviewer Summaries

- Journal-Fit Reviewer: a real contribution, well matched to a medical image computing audience. Some results the text relies on are outside the paper under a no-supplement rule, and the title and abstract generalise where the second network behaves differently.
- Reviewer 1 (methodology): the Polyp-PVT index result is well supported, but the PraNet-V2 claim rests on epoch selection on the test sets that the selection-free check does not confirm. The weight for Polyp-PVT is also chosen on the test sets, the ablation mixes agreement with a label-guided term, and the unmet rules are not reported.
- Reviewer 2 (domain): the six-network audit is new and well positioned against the closest polyp work. But test-time mirror averaging and the flips-with-rotation recipe, the field's usual routes, are compared only in passing, and several §3 claims lack numbers.
- Reviewer 3 (perspective): the roll motivation is not matched by mirror training and testing, where FCT helps least under rotations. Test-time group averaging and equivariant architectures, the standard routes to exact symmetry, are not considered.
- Devil's Advocate: no critical issue. The claim that more orientations are not enough is shown on Polyp-PVT only, the headline index is the quantity the loss lowers, and the ablation removes a label-guided term. On this reading, FCT makes Polyp-PVT's mirrored masks agree. Three alternatives are worth testing: generic self-distillation, label-guided supervision, and selection.

### Advisory Checks

- Suggested-reference check: all three works the reviewers suggested (nnU-Net, group-equivariant convolutional networks, and rotation-equivariant networks for pathology) were found in the bibliographic indexes. Check their authors and years against the source.
- Reviewer claim check: of 28 reviewer findings, the judge marked none as contradicted by the manuscript and none as impossible to check from it.
- Retraction check: did not run. It is opt-in, and no list of DOIs was given.
- Acronym check: the body uses about 28 acronyms that are not defined where they first appear, among them PVT, PVTv2, CNN, ETIS, CVC, BCE, HGM and SAM2 (many others are venue names in the references). The check could not match the expansion given for FCT to its initials.

### Item Map

| Item | Record ref |
|------|------------|
| 1 | R1 |
| 2 | R2 |
| 3 | R3 |
| 4 | R4 |
| 5 | R5 |
| 6 | R6 |
| 7 | R7 |
| 8 | R8 |
| 9 | R9 |
| 10 | R10 |
| 11 | S1 |
| 12 | S2 |
| 13 | S3 |
| 14 | S4 |
| 15 | S5 |
| 16 | S6 |
| 17 | S7 |
| 18 | S8 |
| 19 | S9 |
| 20 | S10 |
| 21 | S11 |
| 22 | S12 |
| 23 | S13 |
| 24 | S14 |
| 25 | S15 |
