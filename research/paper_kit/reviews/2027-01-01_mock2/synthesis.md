# Editorial Decision Package

## Calibration Resolution

`calibration_status: NOT_CALIBRATED`

This package is not upgraded from any candidate or prose-named profile. A measured profile remains unavailable until a closed profile artifact and replay validator bind it to this panel's `execution_topology_sha256` (45407ea5aef5ae363892a44458261e21aa99fc292b343bf18d78d8b4f7406896).

## Review Panel Provenance

Artifact `review-panel-provenance/1.0`, panel `polyps-have-no-up-draft2-round-1`, built and replay-validated with `scripts/review_panel_provenance.py` (PASS).

| Axis | Value | What was observed |
|---|---|---|
| role_separated | true | Five distinct role IDs: eic, methodology, domain, perspective, da |
| fresh_context | false | All five seats ran inline in one session context (`main-session-inline`) |
| blind_to_peer_outputs | false | Seats were written in sequence in one context; each could see earlier seats' Phase 1 plans, and later seats could see earlier Phase 2 reports |
| model_family_distinct | false | One model family (claude) for all seats |
| provider_distinct | false | One provider (anthropic) for all seats |
| human_distinct | false | No human reviewer took part |

Correlated-error disclosure (required, reason `same_model_family`): All model-executed review seats used one model family; role separation does not remove correlated-error risk.

Further execution notes:
- Earlier exposure. The same session had already reviewed an earlier draft of this manuscript with this skill and, separately, had read the authors' code repository to check that review's numbers. Every seat was told to judge only from the submitted PDF, and no seat cites anything outside it. That exposure can still have shaped what the seats looked for, and this cannot be ruled out.
- Phase 1 plans. The Journal-Fit Reviewer's plan was rewritten for this round, after the session had read this draft, to add the author's venue and format rules. The four other plans were carried over unchanged from the earlier review, where they were written before this draft existed. They are blind to this draft in substance, though not to the earlier one.
- Phase 0. The field analysis and the four cards were written after reading this draft; the user accepted them unchanged.
- Checks. Cross-model verification was not configured (`ARS_CROSS_MODEL` unset), so no cross-model decision check ran. All five Phase 1 plans passed `check_phase_conformance.py --phase1-only`; all five Phase 2 cards passed `check_phase_conformance.py` and the layer-1 panel check; usable cards: 5 of 5 (`panel_size` 5).
- Input. The PDF's text layer extracts cleanly with `pdftotext` (no lost ligatures or unmapped glyphs); a few words split across a line break are joined in the extraction (for example "equalcost"). Figures and table emphasis were read from page renderings. Per-seed dot values in Fig. 3 are not readable and were not used.
- Reviewer claim check. The judge was one subagent of the session model. It read `prompt.md` unchanged with a single file-read call and was told to use no other tool, so it was not strictly tool-less. Its reply was saved unchanged and rendered by the script.

## Part 1: Editorial Decision Letter

Dear Author(s),

Thank you for submitting your manuscript titled "Polyps Have No Up: Why Flip Augmentation Is Not Enough for Polyp Segmentation". The author-confirmed target is MICCAI 2027, with the format rules you stated: 8 pages plus 2 pages of references, double-blind, and no results in a supplement. No review criteria for this venue are bound to this review (`criteria_binding_unavailable`), so the panel checked only those stated format rules and makes no claim about the venue's own review criteria. Your manuscript has been reviewed through five role-separated review seats, including a Journal-Fit Reviewer role. Their execution provenance is reported above and is not reduced to a binary independence claim.

### Decision: Major Revision

Mechanical audit (sprint contract `reviewer/reviewer_full/v2`):

dimension_verdicts: [D1=block, D2=warn, D3=warn, D4=warn, D5=warn, D6=warn]
fired_conditions: [F2, F3, F5]
da_critical_adjudications: []
editorial_decision=major_revision

F2 (severity 90, "any mandatory dimension scores 'block'") is the highest-severity fired condition: Reviewer 1 scored D1 (methodology_rigor) `block`, class `repairable`. F3 also fires: four mandatory dimensions (D1, D2, D3, D6) score `warn` or worse, D3 with both eligible seats (methodology, DA) at `warn`. F5 fires. F1 (fatal block), F4 (high-priority block) and F0 do not fire. The Devil's Advocate filed no CRITICAL issue, so there is nothing to adjudicate under the DA-CRITICAL gate.

On the stated format rules, the Journal-Fit Reviewer found the body within 8 pages and the references within the next 2, and the front matter and running heads anonymized. The rule against results in a supplement bears on several items below (R3, R4, R5).

### Consensus Analysis

Counts are over the four non-DA seats (Journal-Fit Reviewer, R1, R2, R3). The Devil's Advocate's rows are shown beside a finding but never counted.

#### Points of Agreement (Consensus)
None. No sub-claim was raised by three or four of the non-DA seats.

#### Below the Consensus Bar (#1100)
- [CORROBORATED] EIC, R1 — The pre-set rules that were not met are not reported in the paper; the manuscript defers them to the code release — SC-4.
  - DA-corroborated: the DA reports the same sub-claim (MAJOR row M4). The DA is not an independent seat and does not change the count.
- [CORROBORATED] EIC, R2 — The flips-with-rotation arm is compared in one sentence, without its Dice, outside Table 2 and for Polyp-PVT only — SC-6.
- [CORROBORATED] EIC, R1 — The alternative empty-mask convention in the PolypGen check for PraNet-V2 is not stated — SC-9.
- [CORROBORATED] EIC, R1 — The 40–53% and 13–24% reductions do not name their reference arm or networks — SC-10.
- [CORROBORATED] R2, R3 — Test-time averaging over mirrors, which gives mirror agreement by construction, is dismissed by cost alone, with no index, Dice or inference time — SC-19.
- [SINGLE-REVIEWER] EIC — The title and the abstract's "More orientations are not enough" generalise from Polyp-PVT, while longer flip training lowered PraNet-V2's index from 11.4% to 9.8% — SC-1.
  - DA-corroborated: the DA reports the same sub-claim (MAJOR row M1). The DA is not an independent seat and does not change the count.
- [SINGLE-REVIEWER] EIC — The abstract reports the PraNet-V2 result without the body's note that the lead is uncertain at the last epoch — SC-3.
- [SINGLE-REVIEWER] EIC — The Fig. 1 caption's "the middle network did not exist yet" cannot be interpreted — SC-8.
- [SINGLE-REVIEWER] EIC — Table 1 gives per-set values for ColonDB and ETIS only — SC-11.
- [SINGLE-REVIEWER] EIC — Tables 1 and 2 give no seed dispersion — SC-12.
- [SINGLE-REVIEWER] R1 — For PraNet-V2, the index lead rests on epochs chosen on the five test sets, and the last-epoch check (1.44 [−2.22, 5.10]) does not confirm it; the 162 validation images are not used to pick the epoch — SC-13.
  - DA-corroborated: the DA reports the same sub-claim (MAJOR row M5). The DA is not an independent seat and does not change the count.
- [SINGLE-REVIEWER] R1 — λ for Polyp-PVT was chosen by Dice on the five test sets, which also touches the "three unseen sets" check — SC-14.
  - DA-corroborated: the DA reports the same sub-claim (MAJOR row M5). The DA is not an independent seat and does not change the count.
- [SINGLE-REVIEWER] R1 — The ablation that credits the effect to agreement also removes the label-guided term of Eq. (4) — SC-15.
  - DA-corroborated: the DA reports the same sub-claim (MAJOR row M3). The DA is not an independent seat and does not change the count.
- [SINGLE-REVIEWER] R1 — Equal cost is matched in images seen; optimiser steps, time and memory are not given — SC-16.
- [SINGLE-REVIEWER] R1 — The shares from the variance split have no uncertainty and no stated aggregation — SC-17.
- [SINGLE-REVIEWER] R1 — About twenty-five intervals are reported, three marked †, and the rest are not labelled exploratory — SC-18.
- [SINGLE-REVIEWER] R2 — The Table 1 audit records flips but not the rotation or crops of each recipe — SC-20.
- [SINGLE-REVIEWER] R3 — The motivation is endoscope roll, but training and the headline test use mirrors, and under quarter turns and transposes FCT lowers the change by only 13–24% — SC-21.
- [SINGLE-REVIEWER] R3 — Group-equivariant architectures are not discussed — SC-22.
- [SINGLE-REVIEWER] R3 — A stop-gradient consistency term is also a self-distillation regulariser, and no non-orientation consistency control separates the two readings — SC-23.
  - DA-corroborated: the DA reports the same sub-claim (MAJOR row M3). The DA is not an independent seat and does not change the count.
- [SINGLE-REVIEWER] R3 — Who is meant to benefit from a lower index is not stated, and no link to a clinically used quantity is given — SC-24.
  - DA-corroborated: the DA reports the same sub-claim (MAJOR row M6). The DA is not an independent seat and does not change the count.
- [SINGLE-REVIEWER] R3 — λ must be found again for each network, each chosen value sits at the top of its grid, and no rule is given — SC-25.

#### Points of Disagreement

**Disagreement 1: "the same Dice" and "at no cost in accuracy" (SC-2)**
- **Journal-Fit Reviewer view**: raised inside a Major finding on title and abstract scope (W1): the abstract's "reach the same Dice" is not established by the intervals.
- **R1 view**: raised as a Minor finding (W5): the intervals (−0.10 [−0.60, 0.40] and 0.00 [−1.01, 1.01]) show no difference but allow a loss of about one point, and no equivalence margin is stated.
- **Disagreement type**: Severity disagreement.
- **Editor's Resolution**: Minor, should fix.
- **Resolution Rationale**: On expertise, equivalence claims are R1's remit, and the remedy is a change of wording in two places. The Journal-Fit Reviewer's Major band is carried by the scope sub-claims SC-1 and SC-3, which stay Major and must be fixed.

**Disagreement 2: §3 claims without numbers or method (SC-5)**
- **Journal-Fit Reviewer view**: raised as Major (W2): under a format that allows no results in a supplement, the 25, 50 and 75% experiments, the polyp-only turns and the grid shifts cannot be checked.
- **R2 view**: raised as Minor (W3): the claims need values, intervals and a description of how a polyp alone is turned.
- **Disagreement type**: Severity disagreement.
- **Editor's Resolution**: Major, must fix.
- **Resolution Rationale**: On evidence, §3 states these as findings, including that the preference "sits in the polyp", and the stated format rule leaves no other place for their numbers. R2's own point, that the polyp-only manipulation is not described, means the claim cannot be assessed as written. The remedy is bounded: give the numbers and the method, or remove the claims.

**Disagreement 3: per-hospital results on PolypGen (SC-7)**
- **Journal-Fit Reviewer view**: raised inside a Major finding (W2) listing claims given without numbers, including the direction at each of the six hospitals.
- **R3 view**: raised as Minor (W4): pooled centres can hide one where the method does worse; give the six per-hospital values.
- **Disagreement type**: Severity disagreement.
- **Editor's Resolution**: Minor, should fix.
- **Resolution Rationale**: On evidence, the pooled PolypGen comparison is reported with its interval; the per-hospital statement is a robustness note, not a headline claim. The Journal-Fit Reviewer's Major band for W2 is carried by SC-4 and SC-5, which stay Major.

#### Devil's Advocate CRITICAL issues
None. The DA filed six MAJOR rows. M1, M3, M4, M5 and M6 are shown beside the sub-claims they corroborate above. M2 (the headline index measures the disagreement FCT's loss penalises, and the outcomes the loss does not target are weak) has no counterpart among the four scoring seats; a DA row never creates a sub-claim, so it is not a roadmap item, and it is shown in Part 3. The DA's alternative explanations are generic regularisation, label-guided supervision and selection. They are in its report and in Part 3.

### Decision Rationale

The panel finds a careful study with a real, focused contribution, whose framing in places runs ahead of its second network. Every seat credits the design: an equal-cost flip arm, a three-view arm that differs from FCT only in the consistency terms, six paired seeds with a stated interval method, comparisons fixed in advance and marked, a labelled post hoc analysis, and selection-free checks reported even where they are unfavourable. The Polyp-PVT index result is well supported: lower on every seed, the same at the last epoch, and stable across λ from 2 to 8.

The decision is Major Revision because Reviewer 1 blocks D1 (repairable). The claim that FCT carries over to a second network, stated in the abstract and the contributions, rests for PraNet-V2 on epochs chosen on the five test sets. The one check free of that choice leaves the lead unresolved, although 162 held-out images are available to choose the epoch (SC-13). The abstract states the PraNet-V2 result without that qualifier (SC-3).

The other Major items concern evidence that is incomplete or not in the paper:
- Unmet pre-set rules are deferred to the code release, and §3 states findings without numbers, under a format that allows no results in a supplement (SC-4, SC-5).
- λ for Polyp-PVT was chosen on the test sets (SC-14).
- The ablation leaves the label-guided term confounded with agreement (SC-15).
- The common flips-with-rotation recipe and test-time mirror averaging are compared only in passing (SC-6, SC-19).
- The roll motivation is not matched by mirror training and testing (SC-21).
- The title and abstract generalise from one network (SC-1).

None of these is rejection-level, and the DA filed no CRITICAL issue. Most can be answered from existing checkpoints or by rewriting. Two call for short new runs: the ablation without Eq. (4), and FCT with quarter-turn views if the authors keep the roll framing.

### Blocking Issues (0–3, immutable source order)

| Transport ref | Blocking issue | Source reviewer(s) | Evidence anchor | Resolving roadmap item |
|---------------|----------------|--------------------|-----------------|------------------------|
| R3 | Pre-set rules that were not met are reported only after publication, under a format that allows no results in a supplement | EIC, R1 (DA M4) | text: §5 "Not every rule we fixed was met; all will be listed with the code" | REV-R3 |
| R6 | PraNet-V2 result rests on epochs chosen on the test sets; the selection-free check does not confirm it | R1 (DA M5) | text: §5 "Its seeds vary more, and the lead is less certain at the last epoch (1.44 [−2.22, 5.10])." | REV-R6 |
| R8 | The ablation attributes the effect to agreement while also removing the label-guided term of Eq. (4) | R1 (DA M3) | equation: Eq. (4), the indicator 1[e*_i < e^I_i] with e^T_i = \|p^T_i − y_i\|, which uses the label y inside the consistency term | REV-R8 |

---

## Part 2: Revision Roadmap

> Rows follow immutable source order (first raising seat in panel order EIC, R1, R2, R3, then weakness number). `R<n>` and `S<n>` are transport references, not ranks.

### Required Revisions (Must Fix)

| Transport ref | Revision Item | Sub-Claim(s) | Severity | Evidence Anchor | Confidence | Source | Obligation class | Cost scope | Bounded consequence |
|---|---|---|---|---|---|---|---|---|---|
| R1 | Bring the title and the abstract's closing claim in line with both networks | SC-1 | major | text: §5 "On PraNet-V2, flips reach 11.4% and, at FCT’s cost, 9.8%." | 4 — editorial judgement of claim scope | EIC (DA M1) | must_fix | sentence: title; Abstract last sentence; Fig. 3 caption | claim_scope_unsupported: claim, title and Abstract closing sentence |
| R2 | Add the last-epoch qualifier to the abstract's PraNet-V2 sentence | SC-3 | major | text: §5 "On PraNet-V2, flips reach 11.4% and, at FCT’s cost, 9.8%." | 4 — editorial judgement of claim scope | EIC | must_fix | sentence: Abstract PraNet-V2 sentence | claim_scope_unsupported: claim, Abstract PraNet-V2 sentence |
| R3 | Report every pre-set rule and its outcome in the paper | SC-4 | major | text: §5 "Not every rule we fixed was met; all will be listed with the code" | 4 — reading of the format rule; pre-registered analyses | EIC, R1 (DA M4) | must_fix | section: §5 (compact table or paragraph) | reporting_requirement_unmet: section, §5 |
| R4 | Give numbers and method for §3's claims, or remove them | SC-5 | major (arbitrated; EIC transported major, R2 transported minor) | text: §3 "when only the polyp is turned in a test image, networks prefer the image in which the polyp, not the background, is upright" | 4 — core expertise: polyp data and test-time manipulations | EIC, R2 | must_fix | section: §3 | evidence_gap_remains: section, §3 |
| R5 | Report the flips-with-rotation arm in Table 2 with index and Dice, and say whether it was run for PraNet-V2 | SC-6 | major | text: §5 "Flips with rotation, at the same cost, come closer (6.9%) but stay 0.69 points higher [0.07, 1.30]." | 4 — core expertise: augmentation recipes | EIC, R2 | must_fix | re_analysis: Table 2 | evidence_gap_remains: table, Table 2 |
| R6 | Choose every arm's epoch on the 162 validation images and report the PraNet-V2 comparisons there | SC-13 | major | text: §5 "Its seeds vary more, and the lead is less certain at the last epoch (1.44 [−2.22, 5.10])." | 4 — core expertise: model-selection bias | R1 (DA M5) | must_fix | re_analysis: §5, Table 2 PraNet-V2 columns | acceptance_criterion_unmet: claim, contribution on the second network |
| R7 | Re-choose λ for Polyp-PVT on the validation images, or fix it in advance and report Dice for every λ | SC-14 | major | text: §4 "It is 8 for Polyp-PVT, chosen from {0.5, 1, 2, 4, 8} by Dice on the five test sets" | 4 — core expertise: hyperparameter selection | R1 (DA M5) | must_fix | re_analysis: §4, §5, Fig. 3 right | acceptance_criterion_unmet: section, §4 λ selection |
| R8 | Add an arm without Eq. (4), at the same λ and cost, or narrow the attribution to agreement | SC-15 | major | equation: Eq. (4), the indicator 1[e*_i < e^I_i] with e^T_i = \|p^T_i − y_i\|, which uses the label y inside the consistency term | 4 — core expertise: ablation design | R1 (DA M3) | must_fix | new_data: Table 2 | claim_scope_unsupported: claim, §5 "only the consistency differs" |
| R9 | Compare with test-time mirror averaging (index, Dice, inference time), or state why it is out of scope, and cite the default practice | SC-19 | major | text: §1 "the common remedy averages several predictions at test time [7], which multiplies the cost of inference" | 4 — core expertise: medical segmentation pipelines; group-equivariant learning | R2, R3 | must_fix | re_analysis: §1, §5, Table 2 | evidence_gap_remains: claim, §1 cost argument |
| R10 | Frame the paper around mirror consistency, or add FCT with quarter-turn views evaluated under all eight orientations | SC-21 | major | text: §5 "but under quarter turns and transposes, which it never sees, by only 13–24%" | 4 — core expertise: symmetry groups | R3 | must_fix | section: title, §1, §2, §6 (or new_data: §5) | claim_scope_unsupported: claim, §1 roll motivation |

### Required Item Details

> `R<n>` is a transport reference, never a work rank.

**R1: Title and abstract scope**
- **Problem**: The title and the abstract's "More orientations are not enough" state a general result, but on PraNet-V2 three times the flip training lowered the index from 11.4% to 9.8%, a larger step than FCT's further 1.19 points.
- **Source**: Journal-Fit Reviewer W1; the DA's MAJOR row M1 reports the same point.
- **Requirement**: State in the abstract that longer flip training helped PraNet-V2 but stopped above FCT, limit "training longer does not help" to Polyp-PVT, and consider a title that names mirror consistency.
- **Acceptance criteria**: No sentence in the title, abstract, Fig. 3 caption or conclusion states that longer flip training does not help without naming Polyp-PVT.

**R2: PraNet-V2 qualifier in the abstract**
- **Problem**: The abstract reports that FCT lowers PraNet-V2's index below equal-cost flips without the body's note that the lead is uncertain at the last epoch.
- **Source**: Journal-Fit Reviewer W1.
- **Requirement**: Add the qualifier, or replace the sentence with the result of R6.
- **Acceptance criteria**: The abstract's PraNet-V2 sentence matches the selection-free result reported in §5.

**R3: Unmet pre-set rules**
- **Problem**: The paper says some rules fixed in advance were not met and will be listed with the code; the three † comparisons reported are all met.
- **Source**: Journal-Fit Reviewer W2; Reviewer 1 W4; the DA's MAJOR row M4.
- **Requirement**: List every pre-set rule in the paper with its outcome, and say which reported results each failed rule qualifies.
- **Acceptance criteria**: Every rule fixed in advance appears in the paper with its outcome, and none is deferred to the code release.

**R4: §3 claims**
- **Problem**: The 25, 50 and 75% experiments, the polyp-only turns and the grid shifts are stated without values, intervals or method.
- **Source**: Journal-Fit Reviewer W2; Reviewer 2 W3; arbitrated Major (Disagreement 2).
- **Requirement**: Give each result with an interval and describe how a polyp alone is turned, or remove the claim.
- **Acceptance criteria**: Every finding stated in §3 has a number and a method in the paper, or is no longer stated.

**R5: Flips with rotation**
- **Problem**: The recipe most polyp networks use comes within 0.69 points of FCT on the index, but its Dice is not given, it is not in Table 2, and it is not reported for PraNet-V2.
- **Source**: Journal-Fit Reviewer W2 and W4; Reviewer 2 W2.
- **Requirement**: Add the arm to Table 2 with index and Dice for Polyp-PVT, and say whether it was run for PraNet-V2.
- **Acceptance criteria**: Table 2 contains a flips-with-rotation row with index and Dice, and the text states its status for PraNet-V2.

**R6: Epoch selection for PraNet-V2**
- **Problem**: The PraNet-V2 index lead (1.19 [0.39, 2.00], †) is measured at epochs chosen on the five test sets; the last epoch gives 1.44 [−2.22, 5.10].
- **Source**: Reviewer 1 W1 (D1 block, repairable); the DA's MAJOR row M5.
- **Requirement**: Choose the epoch of every arm on the 162 validation images, report the PraNet-V2 index and Dice comparisons at that epoch, and qualify the abstract and the contributions if the lead does not hold.
- **Acceptance criteria**: The PraNet-V2 comparison cited in the abstract and the contributions is reported at a validation-chosen or fixed epoch.

**R7: λ for Polyp-PVT**
- **Problem**: λ = 8 was chosen by Dice on the five test sets on which FCT's Dice is then compared, and it is the top of its grid; the "three unseen sets" check inherits this choice.
- **Source**: Reviewer 1 W2; the DA's MAJOR row M5.
- **Requirement**: Re-choose λ on the validation images, or fix it in advance and report Dice for every λ in Fig. 3 (right).
- **Acceptance criteria**: The Polyp-PVT Dice comparisons against flips use a λ not chosen on the reporting test sets, or every λ's Dice is shown.

**R8: Ablation of Eq. (4)**
- **Problem**: The three-view arm and FCT differ in all three consistency terms, and Eq. (4) uses the label; the 1.54-point difference is attributed to agreement alone.
- **Source**: Reviewer 1 W3; the DA's MAJOR row M3.
- **Requirement**: Report an arm with only the terms of Eq. (3) at the same λ and cost, or narrow the claim that only the consistency differs.
- **Acceptance criteria**: Either an Eq. (3)-only arm is reported, or the text no longer attributes the difference to agreement alone.

**R9: Test-time mirror averaging**
- **Problem**: Averaging over the upright image, its mirrors and the half turn gives mirror agreement by construction; the paper dismisses it by inference cost without reporting that cost or its index and Dice.
- **Source**: Reviewer 2 W1; Reviewer 3 W2.
- **Requirement**: Report test-time averaging for the equal-cost flip arm (index, Dice, inference time), or explain in a sentence why the comparison is out of scope, and cite mirroring as default practice in medical segmentation.
- **Acceptance criteria**: The paper either reports the comparison or states its scope limit, and the cost argument in §1 is backed by a number or a citation.

**R10: Roll motivation and mirror method**
- **Problem**: The title and first paragraph argue from endoscope roll, a rotation, while FCT trains and is tested on mirrors; under quarter turns and transposes it lowers the change by only 13–24%.
- **Source**: Reviewer 3 W1.
- **Requirement**: Frame the paper as a study of mirror consistency with roll as background, or add an FCT arm with quarter-turn views reported under all eight orientations.
- **Acceptance criteria**: The framing and the evaluated transformations match: either the claims are limited to mirrors, or a rotation-trained FCT arm is reported.

### Suggested Revisions (Should Fix)

| Transport ref | Revision Item | Sub-Claim(s) | Severity | Evidence Anchor | Confidence | Source | Obligation class | Cost scope | Bounded consequence |
|---|---|---|---|---|---|---|---|---|---|
| S1 | Replace "the same Dice" and "at no cost in accuracy" with a statement that no Dice difference was shown, with the intervals, or test a stated margin | SC-2 | minor (arbitrated; EIC transported major, R1 transported minor) | text: §6 "at no cost in accuracy" | 5 — reading of the intervals | EIC, R1 | should_fix | sentence: Abstract; §6 | claim_scope_unsupported: claim, Abstract hospital sentence |
| S2 | Give the six per-hospital PolypGen values | SC-7 | minor (arbitrated; EIC transported major, R3 transported minor) | text: §5 "Not every rule we fixed was met; all will be listed with the code" | 3 — adjacent field: clinical use | EIC, R3 | should_fix | sentence: §5 "in the same direction at all six hospitals"; Table 3 | reporting_requirement_unmet: table, Table 3 |
| S3 | Reword the Fig. 1 caption's last sentence | SC-8 | minor | text: Fig. 1 caption "the middle network did not exist yet" | 4 — reading of the text | EIC | should_fix | sentence: Fig. 1 caption | interpretive_ambiguity_remains: figure, Fig. 1 |
| S4 | State the alternative empty-mask convention and count the empty masks | SC-9 | minor | text: §5 "and 1.82 [−0.68, 4.31] if an empty mask counts as a full change" | 4 — reading of the two definitions | EIC, R1 | should_fix | sentence: §5 PolypGen paragraph | method_reproducibility_unresolved: section, §5 |
| S5 | Name the reference arm and networks for each reduction | SC-10 | minor | text: §5 "FCT lowers the change under the two flips and the half turn by 40–53%" | 4 — core expertise: variance decomposition | EIC, R1 | should_fix | sentence: §5 | interpretive_ambiguity_remains: section, §5 |
| S6 | Give per-set values for all five test sets in Table 1, space permitting | SC-11 | minor | table: Table 1, columns "ColonDB", "ETIS" and "Mean" | 4 — editorial reading of the tables | EIC | consider | section: Table 1 | reader_traceability_reduced: table, Table 1 |
| S7 | Add a seed standard deviation to each mean in Tables 1 and 2 | SC-12 | minor | table: Table 1, columns "ColonDB", "ETIS" and "Mean" | 4 — editorial reading of the tables | EIC | should_fix | section: Tables 1 and 2 | reporting_requirement_unmet: table, Tables 1 and 2 |
| S8 | Give optimiser steps, views per step, wall-clock time and peak memory per arm | SC-16 | minor | text: §4 "so that both see every image 297 times (Polyp-PVT) or 87 times (PraNet-V2)" | 4 — core expertise: compute-matched comparisons | R1 | should_fix | sentence: §4 | reporting_requirement_unmet: section, §4 |
| S9 | Give each variance-split share with a seed-level interval and its aggregation | SC-17 | minor | text: §5 "FCT lowers the change under the two flips and the half turn by 40–53%" | 4 — core expertise: variance decomposition | R1 | should_fix | sentence: §5 | reporting_requirement_unmet: section, §5 |
| S10 | State that unmarked comparisons are exploratory | SC-18 | minor | text: §5 "Comparisons marked † were fixed before their results were known." | 4 — core expertise: multiplicity | R1 | should_fix | sentence: §5 setup | interpretive_ambiguity_remains: section, §5 |
| S11 | Add a rotation column (and crops, if space allows) to Table 1 | SC-20 | minor | table: Table 1, column "Flips?", row "ASGNet" ("left-right") | 4 — core expertise: polyp training recipes | R2 | should_fix | section: Table 1 | interpretive_ambiguity_remains: table, Table 1 |
| S12 | Place FCT against group-equivariant architectures in one sentence | SC-22 | major | absence: §1 Related work, §4 and §5 Experiments — expected a discussion of group-equivariant architectures and a comparison with test-time group averaging on index, Dice and inference cost; checked §1, §4, §5, Tables 2 and 3, and §6 | 4 — core expertise: group-equivariant learning | R3 | should_fix | sentence: §1 Related work | interpretive_ambiguity_remains: section, §1 Related work |
| S13 | Add a non-orientation consistency control, or discuss the self-distillation reading | SC-23 | minor | text: §5 "flips leave 82% of the instability and FCT 65%" | 3 — adjacent field: distillation and self-ensembling | R3 (DA M3) | consider | new_data: §5 | interpretive_ambiguity_remains: claim, §5 "Which part does agreement fix?" |
| S14 | Say who is meant to use the index and how | SC-24 | minor | text: §2 "a network that misses a polyp in every orientation also scores 0" | 3 — adjacent field: clinical use | R3 (DA M6) | should_fix | sentence: §2 or §6 | interpretive_ambiguity_remains: section, §6 |
| S15 | Report index and Dice for each λ on PraNet-V2, and say whether larger values were tried for either network | SC-25 | minor | text: §5 "With λ = 8 it reaches 9.8%: this network needs a stronger pull." | 4 — practical experience tuning consistency weights | R3 | should_fix | re_analysis: Fig. 3 or §5 | reporting_requirement_unmet: section, §4 λ selection |

SC-22 is a Major finding held at `should_fix`. It asks for positioning against an architecture family, not for a change to any reported result. The comparison with test-time averaging that R3 raised in the same weakness is required under R9.

S2 transports the Journal-Fit Reviewer's W2 anchor; the cost-scope column gives the exact location in §5.

### Source-Traceability Checklist

- [ ] R1 — obligation `must_fix`: title and abstract scope
- [ ] R2 — obligation `must_fix`: PraNet-V2 qualifier in the abstract
- [ ] R3 — obligation `must_fix`: report every pre-set rule in the paper
- [ ] R4 — obligation `must_fix`: numbers and method for §3, or remove
- [ ] R5 — obligation `must_fix`: flips-with-rotation arm in Table 2
- [ ] R6 — obligation `must_fix`: validation-chosen epochs for PraNet-V2
- [ ] R7 — obligation `must_fix`: λ for Polyp-PVT off the test sets
- [ ] R8 — obligation `must_fix`: ablation without Eq. (4), or narrower attribution
- [ ] R9 — obligation `must_fix`: test-time mirror averaging, or scope statement
- [ ] R10 — obligation `must_fix`: mirror framing, or FCT with quarter turns
- [ ] S1 — obligation `should_fix`: equivalence wording
- [ ] S2 — obligation `should_fix`: per-hospital PolypGen values
- [ ] S3 — obligation `should_fix`: Fig. 1 caption
- [ ] S4 — obligation `should_fix`: empty-mask convention
- [ ] S5 — obligation `should_fix`: reference arm for reductions
- [ ] S6 — obligation `consider`: Table 1 per-set values
- [ ] S7 — obligation `should_fix`: seed dispersion in Tables 1 and 2
- [ ] S8 — obligation `should_fix`: steps, time, memory
- [ ] S9 — obligation `should_fix`: variance-split uncertainty
- [ ] S10 — obligation `should_fix`: exploratory label
- [ ] S11 — obligation `should_fix`: rotation column in Table 1
- [ ] S12 — obligation `should_fix`: equivariant architectures
- [ ] S13 — obligation `consider`: non-orientation consistency control
- [ ] S14 — obligation `should_fix`: who uses the index
- [ ] S15 — obligation `should_fix`: λ per network

### Response Letter Template

Please answer every item above in the R→A→C format of `templates/revision_response_template.md`: the reviewer's point, your action, and the changed text or result.

Machine roadmap note: the `revision-roadmap/1.1` JSON core was not emitted. It needs `proposed_targets[]` block ids from an anchorized draft, and this review had only the PDF.

---

## Part 3: Reviewer Report Summary (Appendix)

### Step 1b sub-claim inventory (non-DA seats; DA rows shown, never counted)

| SC | Parent weakness | Seats raising (transported severity) | DA row | Disposition |
|---|---|---|---|---|
| SC-1 | EIC W1 | EIC (major) | M1 | single, DA-corroborated |
| SC-2 | EIC W1; R1 W5 | EIC (major), R1 (minor) | — | SPLIT, arbitrated minor |
| SC-3 | EIC W1 | EIC (major) | — | single |
| SC-4 | EIC W2; R1 W4 | EIC (major), R1 (major) | M4 | corroborated, DA-corroborated |
| SC-5 | EIC W2; R2 W3 | EIC (major), R2 (minor) | — | SPLIT, arbitrated major |
| SC-6 | EIC W2, W4; R2 W2 | EIC (major; W4 minor), R2 (major) | — | corroborated |
| SC-7 | EIC W2; R3 W4 | EIC (major), R3 (minor) | — | SPLIT, arbitrated minor |
| SC-8 | EIC W3 | EIC (minor) | — | single |
| SC-9 | EIC W3; R1 W6 | EIC (minor), R1 (minor) | — | corroborated |
| SC-10 | EIC W3; R1 W8 | EIC (minor), R1 (minor) | — | corroborated |
| SC-11 | EIC W4 | EIC (minor) | — | single |
| SC-12 | EIC W4 | EIC (minor) | — | single |
| SC-13 | R1 W1 | R1 (major) | M5 | single, DA-corroborated |
| SC-14 | R1 W2 | R1 (major) | M5 | single, DA-corroborated |
| SC-15 | R1 W3 | R1 (major) | M3 | single, DA-corroborated |
| SC-16 | R1 W7 | R1 (minor) | — | single |
| SC-17 | R1 W8 | R1 (minor) | — | single |
| SC-18 | R1 W9 | R1 (minor) | — | single |
| SC-19 | R2 W1; R3 W2 | R2 (major), R3 (major) | — | corroborated |
| SC-20 | R2 W4 | R2 (minor) | — | single |
| SC-21 | R3 W1 | R3 (major) | — | single |
| SC-22 | R3 W2 | R3 (major) | — | single |
| SC-23 | R3 W3 | R3 (minor) | M3 | single, DA-corroborated |
| SC-24 | R3 W4 | R3 (minor) | M6 | single, DA-corroborated |
| SC-25 | R3 W5 | R3 (minor) | — | single |

DA row without a seat sub-claim: M2 (MAJOR, Core thesis challenge; confidence 4). The headline evidence is the orientation index, which measures the disagreement FCT's consistency terms penalise. The outcomes the loss does not target are weak: no Dice difference at the six hospitals, a worst-orientation gain chosen after seeing results and reported for one network, and an upright Dice gain over flips that depends on the epoch. Anchor: text: §5 "FCT is trained for agreement, so a lower index alone could be expected."

### Journal-Fit Review Report Summary
- Dimension scores: D5 warn, D6 warn | Confidence: 4 per finding
- Key Point: A real contribution, well matched to a medical image computing audience. Some results the text relies on are outside the paper under a no-supplement rule, and the title and abstract generalise where the second network behaves differently.

### Reviewer 1 (Methodology) Summary
- Dimension scores: D1 block (repairable), D3 warn | Confidence: 4–5 per finding
- Key Point: The Polyp-PVT index result is well supported, but the second-network claim rests on test-set epoch selection that the selection-free check does not confirm. λ for Polyp-PVT is also chosen on the test sets, the ablation confounds agreement with a label-guided term, and unmet pre-set rules are not reported.

### Reviewer 2 (Domain) Summary
- Dimension scores: D2 warn | Confidence: 4 per finding
- Key Point: The six-network audit is new and well positioned against [21]. But the field's default routes to agreement, test-time mirror averaging and the flips-with-rotation recipe, are compared only in passing, and several §3 claims lack numbers.

### Reviewer 3 (Perspective) Summary
- Dimension scores: D4 warn | Confidence: 3–4 per finding
- Key Point: The roll motivation is not matched by mirror training and testing, where FCT helps least under rotations. Group averaging and equivariant architectures, the standard routes to exact symmetry, are not considered.

### Devil's Advocate Summary
- Dimension score: D3 warn; no CRITICAL issue; six MAJOR rows
- Key Challenge: "More orientations are not enough" is shown on Polyp-PVT only, the headline index is what FCT's loss lowers, and the ablation removes a label-guided term. The supported reading is that FCT makes Polyp-PVT's mirrored masks agree. The alternative explanations to test are generic self-distillation (a non-orientation consistency control), label-guided supervision (an Eq. (3)-only arm) and selection (validation-chosen epochs and λ).

## Attachment: Suggested-Reference Check (advisory, #1001)

Suggested-reference check (script output, not a reviewer finding; #1001)
Seats read: R2, R3 (complete).

| Seat | # | Reference | Result |
|---|---|---|---|
| R2 | 1 | Isensee, F. et al. (2021) "nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation" doi:10.1038/s41592-020-01008-z | Verified |
| R3 | 1 | Cohen, T. S. et al. (2016) "Group Equivariant Convolutional Networks" arXiv:1602.07576 | Verified |
| R3 | 2 | Veeling, B. S. et al. (2018) "Rotation Equivariant CNNs for Digital Pathology" arXiv:1806.03962 | Verified |

The check can verify whether a reference identifies a work. DataCite and JaLC metadata can also corroborate the first author's family name. Verify the authors and year against the source and check whether it supports the recommendation.

## Attachment: Reviewer Claim Check (advisory, #1002)

The judge answered 28 of 28 findings from 5 reviewers: it marked 0 as contradicted, and 0 cannot be checked from the manuscript alone.

The author decides what to do with each row. This check does not change the decision, the consensus counts, or the Revision Roadmap. The judge is the session model; as this judge, the #1002 contrast test passed Claude Opus 5.5 and Claude Fable 5.1 (gpt-6-astra and Gemini 4 Argon passed it in part one, through other transports); other models are untested.

## Attachment: Retraction Check (advisory, #1108)

The retraction check did not run: it is opt-in, and no list of DOIs was given.

## Attachment: Acronym Check (advisory, #849)

### Acronym check (advisory; no reply needed)
Coverage: body (partial)
Not in this input: English abstract, Chinese abstract.
Not checked:
- Body, line 15: FCT (the initials before its parentheses do not spell it)

| Scope | Line | Rule | Acronym | Uses |
|---|---|---|---|---|
| Body | 12 | Not defined | PVT | 27 |
| Body | 143 | Not defined | ASGNet | 5 |
| Body | 143 | Not defined | HGM | 2 |
| Body | 144 | Not defined | SAM2 | 4 |
| Body | 144 | Not defined | UNet | 3 |
| Body | 188 | Not defined | PVTv2 | 3 |
| Body | 190 | Not defined | CNN | 2 |
| Body | 200 | Not defined | ETIS | 3 |
| Body | 325 | Not defined | BCE | 2 |
| Body | 348 | Not defined | LH | 1 |
| Body | 418 | Not defined | CVC | 3 |
| Body | 418 | Not defined | SEG | 2 |
| Body | 643 | Not defined | DOVA | 1 |
| Body | 643 | Not defined | WM | 1 |
| Body | 645 | Not defined | MICCAI | 4 |
| Body | 647 | Not defined | CAAI | 1 |
| Body | 658 | Not defined | ICLR | 2 |
| Body | 662 | Not defined | MMM | 1 |
| Body | 665 | Not defined | ACM | 1 |
| Body | 670 | Not defined | CVPR | 1 |
| Body | 672 | Not defined | MARIO | 1 |
| Body | 673 | Not defined | ISBI | 1 |
| Body | 676 | Not defined | IEEE | 4 |
| Body | 678 | Not defined | WACV | 1 |
| Body | 688 | Not defined | WCE | 1 |
| Body | 698 | Not defined | ISM | 1 |
| Body | 720 | Not defined | MLMI | 1 |
| Body | 724 | Not defined | ICCV | 1 |
