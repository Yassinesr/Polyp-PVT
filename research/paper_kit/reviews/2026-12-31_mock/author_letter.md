# Review Letter

## Decision

Major revision. The study is careful and transparent, and its central index result is well supported, including at the last epoch. But for Polyp-PVT the consistency weight and every checkpoint were chosen by Dice on the same five test sets on which the Dice advantage over equal-cost flips is reported, and no selection-free Dice check is given. The title and abstract also claim more than two networks, digital mirrors and still images can show. The remaining major points are about positioning against prior work, describing and releasing the re-annotated split, defining the bias–instability estimator, and matching the endoscope-roll motivation to what was tested. All of them can be fixed with re-analysis of existing checkpoints and rewriting.

## Strengths

- The paper reduces its argument to one testable proposition and builds the experiments around it: “The missing piece is not another orientation but a comparison.”
- The controls isolate the comparison. An equal-cost flip arm and a three-view arm without the consistency term separate longer training and more orientations per step from agreement between orientations. The three-view arm differs from FCT only in the consistency weight.
- The main index comparison is repeated at the last epoch, which no test image selects, and the lead is unchanged.
- The limitations are candid, and the paper says which comparison was fixed before the runs and which analysis was chosen after seeing the results.
- The six-network audit spans the main design families in current polyp segmentation, all retrained on one split.
- PolypGen is used for no selection decision, which makes the external results cleaner.
- The probes cover the half turn, both quarter turns and both transposes, not only the two mirrors, and report where FCT helps and where it does not.
- Inference is unchanged, which matters for real-time colonoscopy, and untested deployment conditions such as polyp-free frames are named.
- Fig. 1 shows the failure and the remedy on one image at a glance.

## Required Changes

Claims in the title and abstract

1. [Title] The title states a general conclusion for polyp segmentation. The evidence covers two networks, one non-standard split, digital mirrors and still images. Narrow the title to what was tested.
2. [Abstract; §5, Steadier masks do not cost accuracy] The abstract reports that “at six unseen hospitals both networks gain Dice over training without flips”, but does not say that the body makes no comparison with flips there. Say so in the abstract. Report flips at PolypGen, or state that they were not evaluated.
3. [Abstract] The abstract does not say that no Dice gain over equal-cost flips is shown on PraNet-V2. Add this.
4. [§5, Table 2] The orientation index is the quantity the consistency loss lowers directly, as §5 itself concedes. Lead with the outcomes the loss does not target, and report them with checkpoints that were not selected on the test sets.

Selection on the test sets

5. [§4, λ selection] For Polyp-PVT, λ was “chosen from {0.5, 1, 2, 4, 8} by Dice on the five test sets”, the same sets on which FCT's Dice advantage is reported. Re-select λ on held-out validation images, as was done for PraNet-V2, or fix it in advance and report how sensitive the results are to it.
6. [§5, Tables 2 and 3] Every Dice claim uses the epoch with the best five-set mean. Report last-epoch Dice for every arm and every Dice claim, as is already done for the main index comparison.

Positioning against prior work

7. [§1 Related work; §4, last paragraph] The closest prior work is cited only as having compared consistency losses with augmentation for polyps [19]. Describe what [19] studied and found, and state in one sentence which question this paper answers that [19] did not.
8. [§1 Related work; §4] The finding that orientations help only when compared should be placed within supervised consistency regularisation, where a consistency loss across augmented views is known to add to augmentation alone (for example AugMix, Hendrycks et al., ICLR 2020; Sajjadi et al., NeurIPS 2016; Laine and Aila, ICLR 2017). Reword the contribution as a controlled test of that idea for orientation in polyp segmentation.

Data and methods needed to reproduce the results

9. [Split and label files] Release the re-annotated split and its labels, or state why they cannot be released. Without the labels, the index values cannot be reproduced, and re-annotation may change the boundary conventions the index counts.
10. [§5 Setup] The paper states only “We train on 1,288 re-annotated images from Kvasir-SEG [9]” and CVC-ClinicDB. Describe why and how the images were re-annotated, by whom, and how the held-out Kvasir and ClinicDB test images were chosen.
11. [§2, §3; §5, Which part does agreement fix?] The split into systematic bias and instability is described only as estimated by comparing the changes of different seeds. Give the estimator as an equation, with its unit of analysis (pixel, image or set), how the shares are normalised, and its uncertainty.

Motivation and what was tested

12. [§1, §2, §5] The motivation is endoscope roll, but the probe and the remedy are digital mirrors, and the paper notes that “an endoscope rolls and does not mirror”. A digital turn also turns the shading, while on a real endoscope the light turns with the camera. Either reframe the motivation around mirror symmetry as a probe of shape reasoning, or add an evaluation closer to roll, for example rotated frames with the illumination held fixed.

## Suggested Changes

13. [Abstract] The worst-orientation result appears as “raises Dice in the worst orientation by 0.95 points”, although §5 says this analysis was chosen after seeing the results. Label it as exploratory in the abstract.
14. [PDF text layer] The fi, fl and ff ligatures have no Unicode mapping, so extracted or searched text loses them, including in the word flips. Rebuild the PDF with a font encoding that maps ligatures, or disable them.
15. [Supplement; end matter] There is no supplement and no code or data availability statement. Add a short availability statement and a supplement with per-seed results.
16. [§5 Setup or supplement] The equal-cost comparison is central, but cost is given only as about 3.3 times the training time. Report iterations, forward and backward passes, and wall-clock time per arm on the same hardware.
17. [Fig. 3] The λ sweep is shown for Polyp-PVT only, and PraNet-V2 needs a four-times-larger λ. Add the PraNet-V2 sweep and a rule for choosing λ without test data.
18. [Fig. 1 caption] The caption says “The image was picked by a fixed rule” but does not give the rule. State it.
19. [Abstract] The abstract first reports plain flips (8.0%) and then says FCT is “on every seed below the flips”, where the comparator is the flips trained three times as long. Name the equal-cost flips there.
20. [§5 Setup] State the interval method, the pairing unit, and which intervals are confirmatory; treat the rest as exploratory.
21. [§2, after Eq. (1)] State how Eq. (1) scores two empty masks, or one empty and one non-empty mask, and that the five sets are weighted equally.
22. [Tables 2 and 3] The per-set FCT index values in Table 3 average 6.24, while Table 2 gives 6.3. Recompute both tables from the same per-seed values.
23. [Table 1; §2] Add seed standard deviations to Table 1, and state that the six-network audit is descriptive: the two networks trained with flips also differ in design.
24. [Table 2] Report per-arm seed standard deviations next to the Dice means.
25. [§1 Related work] Reference [21] uses test-time augmentation to estimate uncertainty. Cite it for that, and keep [7] for test-time averaging as a remedy.
26. [§5, Table 2] Compare with test-time averaging over the two-mirror group (identity, both mirrors and the half turn), reporting Dice, index and inference time for the flips and FCT arms. Discuss group-equivariant architectures as an alternative design route.
27. [§5] FCT reduces the change under quarter turns and transposes by only 13–24%. Report FCT with rotation views added, or say why it was not run.
28. [§5, The index as a warning] The index detects failed masks about as well as the network's own confidence. Report whether combining the two improves detection, and keep the tested population (still images that all contain a polyp, three networks) next to the result.
29. [§5, §6, supplement] Link a change in the index to a quantity an endoscopist uses, for example the polyp's largest diameter, or state that this is outside scope. Report PolypGen per centre in the supplement.

## Questions for the Authors

- Are seeds paired across arms by sharing initialisation and data order, or only by seed number?
- What are the last-epoch Dice values of each arm?
- How many λ values, epochs and arms were examined before the reported configuration was fixed?
- Where is the record of the comparison you fixed before the runs kept?
- Where does [26] state that full labels guarantee transformation-consistent predictions?
- How many held-out Kvasir and ClinicDB test images are there?
- Do the six networks' own recipes use the scales 0.75, 1 and 1.25, or were the recipes harmonised?
- Did you try turning only the anatomy while keeping the illumination fixed, as in the §3 polyp-only turn, when computing the index itself?
- What is the inference time of test-time averaging over the two-mirror group on your hardware?

## Appendix

### How This Review Was Run

Five AI-simulated reviewer roles read the manuscript: a Journal-Fit Reviewer, three peer reviewers (methodology, domain, and a cross-disciplinary perspective from geometric deep learning and colonoscopy deployment), and a Devil's Advocate. An editorial synthesis then combined their reports. Each role first fixed its scoring plan without the paper's text in its instructions, then reviewed the paper. All five roles ran in one session of one model family from one provider, one after another, so later roles could see earlier reports. Separate roles do not make independent reviewers, and their errors may be correlated. No target venue was confirmed, so the review judges readiness for peer-reviewed venues in this field in general. This letter is for reading. A re-review or the revision coach works from the decision package, not from this letter.

### Limits of This Review

- The review is AI-simulated and is not calibrated against human reviewers.
- The whole manuscript was read, figures included. The individual seed dots in Fig. 3 could be read only approximately.
- The PDF's text layer has no Unicode mapping for its ligatures, so the quotation checks and the advisory checks read a text extraction in which those characters were restored by hand.

### Reviewer Summaries

- Journal-Fit Reviewer: a real, modest contribution with excellent controls, whose title and abstract claim a broader result, and more at the accuracy level, than the evidence covers.
- Reviewer 1 (methodology): the index result is well supported, including at the last epoch, but every Dice claim rests on checkpoints chosen on the reporting test sets, and for Polyp-PVT so does the consistency weight.
- Reviewer 2 (domain): the six-network audit is new, but the contribution needs positioning against the closest polyp work and supervised consistency regularisation, and the re-annotated split needs description and release.
- Reviewer 3 (perspective): the roll motivation is not matched by digital mirrors, which also turn the illumination, and test-time group averaging and equivariant architectures are the obvious missing comparisons.
- Devil's Advocate: no critical issue. The index is what the loss lowers, so the thesis rests on small accuracy gains that are exposed to selection on the test sets, and on the untested premise that a digital mirror shows the same scene as a roll. Two alternatives are worth testing: the consistency term acting as generic self-distillation, and selection over five λ values.

### Advisory Checks

- Suggested-reference check: all five works the reviewers suggested were found in the bibliographic indexes. Check their authors and years against the source.
- Reviewer claim check: of 31 reviewer findings, the judge marked 5 as contradicted by the manuscript and 3 as not checkable from it. The five concern the PDF ligatures (the judge saw only the repaired text), the comparator named for the unseen hospitals, the size of the gains the loss does not target, seed variability, and set weighting. Read the decision package's attachment before acting on the related changes.
- Retraction check: did not run. It is opt-in, and no list of DOIs was given.
- Acronym check: the body uses about 30 acronyms that are not defined where they first appear, among them PVT, CNN, ETIS, CVC and AUROC (many others are venue names in the references), and the expansion given for FCT does not spell its initials.

### Item Map

| Item | Record ref |
|------|------------|
| 1 | R1 |
| 2 | R2 |
| 3 | R3 |
| 4 | R4 |
| 5 | R7 |
| 6 | R8 |
| 7 | R5 |
| 8 | R10 |
| 9 | R6 |
| 10 | R11 |
| 11 | R9 |
| 12 | R12 |
| 13 | S1 |
| 14 | S2 |
| 15 | S3 |
| 16 | S4 |
| 17 | S5 |
| 18 | S6 |
| 19 | S7 |
| 20 | S8 |
| 21 | S9 |
| 22 | S10 |
| 23 | S11 |
| 24 | S12 |
| 25 | S13 |
| 26 | S14 |
| 27 | S15 |
| 28 | S16 |
| 29 | S17 |
