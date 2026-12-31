# Editorial Decision Package

## Calibration Resolution

`calibration_status: NOT_CALIBRATED`

This package is not upgraded from any candidate or prose-named profile. A measured profile remains unavailable until a closed profile artifact and replay validator bind it to this panel's `execution_topology_sha256` (45407ea5aef5ae363892a44458261e21aa99fc292b343bf18d78d8b4f7406896).

## Review Panel Provenance

Artifact `review-panel-provenance/1.0`, panel `polyps-have-no-up-round-1`, built and replay-validated with `scripts/review_panel_provenance.py` (PASS).

| Axis | Value | What was observed |
|---|---|---|
| role_separated | true | Five distinct role IDs: eic, methodology, domain, perspective, da |
| fresh_context | false | All five seats ran inline in one session context (`main-session-inline`) |
| blind_to_peer_outputs | false | Seats were written in sequence in one context; each could see earlier seats' Phase 1 plans, and later seats could see earlier Phase 2 reports |
| model_family_distinct | false | One model family (claude) for all seats |
| provider_distinct | false | One provider (anthropic) for all seats |
| human_distinct | false | No human reviewer took part |

Correlated-error disclosure (required, reason `same_model_family`): All model-executed review seats used one model family; role separation does not remove correlated-error risk.

Further execution notes: Phase 0 (field analysis) and every Phase 1 scoring plan were written by a session that had already read the manuscript, so Phase 1 was paper-blind only in the structural sense the checker tests (no 12-word manuscript shingle in any plan), not in substance. Cross-model verification was not configured (`ARS_CROSS_MODEL` unset), so no cross-model decision check ran. All five Phase 1 plans passed `check_phase_conformance.py --phase1-only`; all five Phase 2 cards passed `check_phase_conformance.py` and the layer-1 panel check; usable cards: 5 of 5 (`panel_size` 5).

Input note: the submitted PDF's text layer has no Unicode mapping for its fi, fl, ff and ffi ligatures. The seats, the quotation checks, the reviewer claim check and the acronym check therefore all read a text extraction in which those glyphs were mapped back by hand; the raw text layer reads, for example, "ips" for "flips". The reviewer claim check's judge was a subagent of the session model that read `prompt.md` unchanged with one file-read call and was told to use no other tool; it is not strictly tool-less.

## Part 1: Editorial Decision Letter

Dear Author(s),

Thank you for submitting your manuscript titled "Polyps Have No Up: Why Flip Augmentation Is Not Enough for Polyp Segmentation". No target venue was confirmed for this review (`criteria_binding_unavailable`), so it assesses readiness for peer-reviewed venues in the field in general and makes no claim about fit to any particular venue. Your manuscript has been reviewed through five role-separated review seats, including a Journal-Fit Reviewer role. Their execution provenance is reported above and is not reduced to a binary independence claim.

### Decision: Major Revision

Mechanical audit (sprint contract `reviewer/reviewer_full/v2`):

dimension_verdicts: [D1=block, D2=warn, D3=warn, D4=warn, D5=warn, D6=warn]
fired_conditions: [F2, F3, F5]
da_critical_adjudications: []
editorial_decision=major_revision

F2 (severity 90, "any mandatory dimension scores 'block'") is the highest-severity fired condition: Reviewer 1 scored D1 (methodology_rigor) `block`, class `repairable`. F3 also fires: four mandatory dimensions (D1, D2, D3, D6) score `warn` or worse, D3 with both eligible seats (methodology, DA) at `warn`. F5 fires. F1 (fatal block) and F4 (high-priority block) do not fire. The Devil's Advocate filed no CRITICAL issue, so there is nothing to adjudicate under the DA-CRITICAL gate.

### Consensus Analysis

Counts are over the four non-DA seats (Journal-Fit Reviewer, R1, R2, R3). The Devil's Advocate's rows are shown beside a finding but never counted.

#### Points of Agreement (Consensus)
- [CONSENSUS-3] The λ sweep for PraNet-V2, and a rule for choosing λ on a new network without test data, are not reported (EIC, R1, R3; R2 silent) — SC-10.

#### Below the Consensus Bar (#1100)
- [CORROBORATED] EIC, R2 — The contribution is not stated relative to the closest prior work [19], whose design and findings are not described — SC-6.
- [CORROBORATED] EIC, R1 — Training cost per arm is not reported in one unit (iterations, passes, wall-clock time), although the equal-cost comparison is central — SC-9.
- [CORROBORATED] R1, EIC — Every Dice claim uses checkpoints selected on the five reporting test sets, and no selection-free check is reported for Dice — SC-15.
  - DA-corroborated: the DA reports the same sub-claim (MAJOR row M4). The DA is not an independent seat and does not change the count.
- [SINGLE-REVIEWER] EIC — The title states a general conclusion for polyp segmentation from two networks, one non-standard split and test-set-selected checkpoints — SC-1.
  - DA-corroborated: the DA reports the same sub-claim (MAJOR row M5). The DA is not an independent seat and does not change the count.
- [SINGLE-REVIEWER] EIC — The abstract reports the unseen-hospital gain against training without flips, without saying that no comparison with flips is made there — SC-3.
  - DA-corroborated: the DA reports the same sub-claim (MAJOR row M3). The DA is not an independent seat and does not change the count.
- [SINGLE-REVIEWER] EIC — The abstract does not say that no Dice gain over equal-cost flips is shown on PraNet-V2 — SC-4.
  - DA-corroborated: the DA reports the same sub-claim (MAJOR row M5). The DA is not an independent seat and does not change the count.
- [SINGLE-REVIEWER] EIC — Significance rests on an index the FCT loss lowers directly; the non-targeted outcomes are below one Dice point and shown on one network — SC-5.
  - DA-corroborated: the DA reports the same sub-claim (MAJOR row M1). The DA is not an independent seat and does not change the count.
- [SINGLE-REVIEWER] EIC — PDF text layer loses the fi/fl/ff ligatures — SC-7.
- [SINGLE-REVIEWER] EIC — No supplementary per-seed results and no availability statement — SC-8.
- [SINGLE-REVIEWER] EIC — The Fig. 1 selection rule is not stated — SC-12.
- [SINGLE-REVIEWER] EIC — The abstract switches flip baselines without saying so — SC-13.
- [SINGLE-REVIEWER] R1 — For Polyp-PVT, λ was chosen from five values by Dice on the five reporting test sets — SC-14.
  - DA-corroborated: the DA reports the same sub-claim (MAJOR row M4). The DA is not an independent seat and does not change the count.
- [SINGLE-REVIEWER] R1 — The estimator splitting the index into systematic bias and instability is not defined — SC-16.
- [SINGLE-REVIEWER] R1 — The interval method, pairing unit and treatment of multiple comparisons are not stated — SC-17.
- [SINGLE-REVIEWER] R1 — Index conventions for empty masks and for weighting the five sets are not stated — SC-18.
- [SINGLE-REVIEWER] R1 — The FCT per-set index values in Table 3 average 6.24, while Table 2 gives 6.3 — SC-19.
- [SINGLE-REVIEWER] R2 — The finding that orientations must be compared is not positioned against supervised consistency regularisation (AugMix; Sajjadi et al.; Laine and Aila) — SC-20.
- [SINGLE-REVIEWER] R2 — The re-annotation of the training images and the choice of held-out test images are not described — SC-21.
- [SINGLE-REVIEWER] R2 — The six-network audit confounds design with flip use and reports no seed dispersion — SC-22.
- [SINGLE-REVIEWER] R2 — Dice differences are not set against seed standard deviations — SC-23.
- [SINGLE-REVIEWER] R2 — Reference [21] is cited as a remedy but shows uncertainty estimation — SC-24.
- [SINGLE-REVIEWER] R3 — The motivation is endoscope roll, while probe and remedy are digital mirrors, which also turn the illumination — SC-25.
  - DA-corroborated: the DA reports the same sub-claim (MAJOR row M2). The DA is not an independent seat and does not change the count.
- [SINGLE-REVIEWER] R3 — Test-time averaging over the two-mirror group and equivariant architectures are not compared — SC-26.
- [SINGLE-REVIEWER] R3 — FCT is not tried with rotation views — SC-27.
- [SINGLE-REVIEWER] R3 — The warning analysis does not show added value over the network's confidence — SC-28.
- [SINGLE-REVIEWER] R3 — A change in the index is not linked to any clinically used quantity, and PolypGen is reported pooled only — SC-29.

#### Points of Disagreement
- **SC-2, post hoc worst-orientation Dice cited in the abstract without its qualifier**: the Journal-Fit Reviewer raises it inside a Major finding (W1, title and abstract scope); R1 raises it as a Minor finding (W6). The two seats agree the problem exists and differ on severity.
  - **Editor's Resolution**: Minor, should fix. Rationale: R1's expertise covers reporting of exploratory analyses, and the remedy is a qualifier in one abstract sentence. The Journal-Fit Reviewer's Major band is driven by the title-scope sub-claim (SC-1), which stays Major and must be fixed.
- **SC-11, release of the re-annotated split and labels**: R2 raises it as Major (W3, reproducibility and comparability); the Journal-Fit Reviewer lists the split among missing supplementary material as Minor (W4).
  - **Editor's Resolution**: Major, must fix. Rationale: on evidence, R2 notes that re-annotation can change boundary conventions, which is exactly what the orientation index counts, so the index values cannot be reproduced without the labels; on expertise, benchmark reproducibility is R2's remit.

#### Devil's Advocate CRITICAL issues
None. The DA filed five MAJOR rows (M1 to M5); each is shown beside the sub-claim it corroborates above. The DA's alternative explanations (consistency as generic self-distillation; selection over five λ values) are in its report and in Part 3.

### Decision Rationale

The panel finds a careful, transparent study whose core index result is well supported and whose framing claims more than its evidence. Every seat credits the controls: an equal-cost flip arm, a three-view arm that differs from FCT only in the consistency weight, a flips-plus-rotation arm, six seeds with paired intervals, a last-epoch check for the main index comparison, and honest labels for the one pre-fixed comparison and the one post hoc analysis.

The decision is Major Revision because Reviewer 1 blocks D1 (repairable). For Polyp-PVT, λ was chosen by Dice on the same five test sets on which FCT's Dice advantage over equal-cost flips is reported, checkpoints for every arm were chosen there too, and no selection-free check is reported for any Dice claim (SC-14, SC-15). The Dice margins, with lower bounds near zero, are what turn a lower index into a practical result. That matters because the index is the quantity FCT's loss lowers directly, which the manuscript itself concedes (SC-5). The authors already have the remedy in hand: last-epoch Dice and held-out λ selection, as done for PraNet-V2.

The other Major items are about scope and positioning rather than correctness:
- The title and abstract generalise beyond two networks, digital mirrors and still images, and leave out comparators and qualifiers the body gives (SC-1, SC-3, SC-4).
- The contribution is not placed against [19] or against supervised consistency regularisation (SC-6, SC-20).
- The re-annotated split is undescribed and unreleased (SC-11, SC-21).
- The bias–instability estimator is undefined (SC-16).
- The roll motivation is not matched by mirror probes that also turn the illumination (SC-25).

None of these is rejection-level, and the DA filed no CRITICAL issue. All are fixable with re-analysis the authors can run on existing checkpoints, plus rewriting.

### Blocking Issues (0–3, immutable source order)

| Transport ref | Blocking issue | Source reviewer(s) | Evidence anchor | Resolving roadmap item |
|---------------|----------------|--------------------|-----------------|------------------------|
| R7 | λ for Polyp-PVT selected by Dice on the reporting test sets | R1 (DA M4) | text: §4 "chosen from {0.5, 1, 2, 4, 8} by Dice on the five test sets" | REV-R7 |
| R8 | Dice claims rest on test-set-selected checkpoints with no selection-free check | R1, EIC (DA M4) | text: §4 "chosen from {0.5, 1, 2, 4, 8} by Dice on the five test sets" | REV-R8 |
| R12 | Roll motivation not matched by digital-mirror probes that also turn the illumination | R3 (DA M2) | text: §2 "Mirroring keeps every pixel, which makes it an exact probe, but an endoscope rolls and does not mirror." | REV-R12 |

---

## Part 2: Revision Roadmap

> Rows follow immutable source order (first raising seat in panel order EIC, R1, R2, R3, then weakness number). `R<n>` and `S<n>` are transport references, not ranks.

### Required Revisions (Must Fix)

| Transport ref | Revision Item | Sub-Claim(s) | Severity | Evidence Anchor | Confidence | Source | Obligation class | Cost scope | Bounded consequence |
|---|---|---|---|---|---|---|---|---|---|
| R1 | Narrow the title to what was tested | SC-1 | major | text: Title "Why Flip Augmentation Is Not Enough for Polyp Segmentation" | 4 — editorial judgement of claim scope | EIC (DA M5) | must_fix | sentence: title | claim_scope_unsupported: claim, title |
| R2 | In the abstract, state that the unseen-hospital comparison is against training without flips, and report flips at PolypGen or say they were not evaluated | SC-3 | major | text: Abstract "raises Dice in the worst orientation by 0.95 points" | 4 — editorial judgement of claim scope | EIC (DA M3) | must_fix | sentence: Abstract; §5 "Steadier masks do not cost accuracy" | claim_scope_unsupported: claim, Abstract unseen-hospital sentence |
| R3 | In the abstract, state that no Dice gain over equal-cost flips is shown on PraNet-V2 | SC-4 | major | text: Abstract "raises Dice in the worst orientation by 0.95 points" | 4 — editorial judgement of claim scope | EIC (DA M5) | must_fix | sentence: Abstract | claim_scope_unsupported: claim, Abstract PraNet-V2 sentence |
| R4 | Lead with outcomes the loss does not target, reported with selection-free checkpoints | SC-5 | major | text: §5 "FCT is trained to make orientations agree, so a lower index alone could be expected." | 4 — editorial judgement of contribution | EIC (DA M1) | must_fix | re_analysis: §5, Table 2 | evidence_gap_remains: claim, contribution 3 |
| R5 | Describe what [19] studied and found, and state in one sentence what this paper answers that [19] did not | SC-6 | major | text: §4 "for polyps they have been compared with augmentation [19]" | 4 — core expertise: polyp segmentation literature | R2, EIC | must_fix | section: §1 Related work; §4 last paragraph | interpretive_ambiguity_remains: claim, novelty statement in §1 |
| R6 | Release the re-annotated split and labels, or state why they cannot be released | SC-11 | major | text: §5 "We train on 1,288 re-annotated images from Kvasir-SEG [9]" | 4 — core expertise: polyp benchmark conventions | R2, EIC | must_fix | other (data_release): split and label files | method_reproducibility_unresolved: dataset, 1,288-image training split |
| R7 | Re-select λ for Polyp-PVT on held-out validation images, or fix it in advance and report sensitivity | SC-14 | major | text: §4 "chosen from {0.5, 1, 2, 4, 8} by Dice on the five test sets" | 4 — core expertise: model-selection bias | R1 (DA M4) | must_fix | re_analysis: §4 λ selection | acceptance_criterion_unmet: section, §4 and §5 |
| R8 | Report last-epoch (selection-free) Dice for every arm and every Dice claim | SC-15 | major | text: §4 "chosen from {0.5, 1, 2, 4, 8} by Dice on the five test sets" | 4 — core expertise: model-selection bias | R1, EIC (DA M4) | must_fix | re_analysis: §5, Tables 2 and 3 | acceptance_criterion_unmet: table, Table 2 Dice columns |
| R9 | Define the systematic-bias versus instability estimator as an equation, with its unit of analysis and uncertainty | SC-16 | major | text: §2 "We call this part the systematic bias and estimate it by comparing the changes of different seeds." | 4 — core expertise: variance decomposition | R1 | must_fix | section: §2, §3, §5 "Which part does agreement fix?" | method_reproducibility_unresolved: section, §3 |
| R10 | Position the third contribution against supervised consistency regularisation | SC-20 | major | text: §4 "the finding that showing the orientations side by side does not help unless they are compared" | 4 — core expertise: augmentation and consistency methods | R2 | must_fix | section: §1 Related work; §4 | interpretive_ambiguity_remains: claim, contribution 2 |
| R11 | Describe the re-annotation protocol and how the held-out test images were chosen | SC-21 | major | text: §5 "We train on 1,288 re-annotated images from Kvasir-SEG [9]" | 4 — core expertise: polyp benchmark conventions | R2 | must_fix | section: §5 Setup | method_reproducibility_unresolved: dataset, training and held-out split |
| R12 | Reframe the motivation around mirror symmetry, or evaluate under roll-like transformations with illumination fixed | SC-25 | major | text: §2 "Mirroring keeps every pixel, which makes it an exact probe, but an endoscope rolls and does not mirror." | 3 — adjacent field: endoscope image formation | R3 (DA M2) | must_fix | re_analysis: §1, §2, §5 | claim_scope_unsupported: claim, §1 motivation |

### Suggested Revisions (Should Fix)

| Transport ref | Revision Item | Sub-Claim(s) | Severity | Evidence Anchor | Confidence | Source | Obligation class | Cost scope | Bounded consequence |
|---|---|---|---|---|---|---|---|---|---|
| S1 | Label the worst-orientation Dice result as exploratory in the abstract | SC-2 | minor (arbitrated; EIC transported major, R1 transported minor) | text: Abstract "raises Dice in the worst orientation by 0.95 points" | 4 — core expertise: reporting of exploratory analyses | EIC, R1 | should_fix | sentence: Abstract | reporting_requirement_unmet: claim, worst-orientation sentence |
| S2 | Fix ligature mapping in the PDF text layer | SC-7 | minor | dataset: submitted PDF text layer — fi, fl and ff ligature glyphs lack a Unicode mapping | 5 — direct inspection | EIC | should_fix | other (pdf_build): LaTeX font encoding | editorial_conformance_unmet: manuscript, PDF text layer |
| S3 | Add a supplement with per-seed results and an availability statement | SC-8 | minor | absence: whole manuscript — expected a code and data availability statement and supplementary per-seed results; checked title block, §5 Setup, §6 and the end matter before References | 4 — editorial practice | EIC | should_fix | section: supplement | reader_traceability_reduced: manuscript, supplement |
| S4 | Report iterations, passes and wall-clock time per arm | SC-9 | minor | text: §4 "FCT takes about 3.3 times the training time of plain flips." | 4 — core expertise: compute-matched comparisons | EIC, R1 | should_fix | section: §5 Setup or supplement | reporting_requirement_unmet: section, §5 Setup |
| S5 | Report the λ sweep for PraNet-V2 and a rule for choosing λ without test data | SC-10 | minor | figure: Fig. 3, right panel, index against λ for Polyp-PVT only | 4 — practical experience tuning consistency weights | EIC, R1, R3 | should_fix | re_analysis: Fig. 3 | reporting_requirement_unmet: figure, Fig. 3 |
| S6 | State the Fig. 1 selection rule | SC-12 | minor | text: Fig. 1 caption "The image was picked by a fixed rule from the first and last network, before the middle one was trained." | 5 — reading of the caption | EIC | should_fix | sentence: Fig. 1 caption | reader_traceability_reduced: figure, Fig. 1 |
| S7 | Name the equal-cost flip baseline in the abstract | SC-13 | minor | text: Abstract "on every seed below the flips" | 5 — reading of the abstract | EIC | should_fix | sentence: Abstract | interpretive_ambiguity_remains: claim, Abstract seed sentence |
| S8 | State the interval method, pairing and which intervals are confirmatory | SC-17 | minor | text: §5 "Every arm has six seeds, compared pairwise with 95% intervals." | 4 — core expertise: paired multi-seed comparison | R1 | should_fix | sentence: §5 Setup | reporting_requirement_unmet: section, §5 Setup |
| S9 | State the empty-mask and set-weighting conventions next to Eq. (1) | SC-18 | minor | equation: Eq. (1), the Dice term between m(x) and the flipped-back mask when either mask is empty | 5 — reading of the definition | R1 | should_fix | sentence: §2 after Eq. (1) | method_reproducibility_unresolved: section, §2 |
| S10 | Recompute Tables 2 and 3 from the same per-seed values | SC-19 | minor | table: Table 3, column "Orientation index FCT" against Table 2, row "FCT: three views that agree", column OI | 3 — arithmetic on rounded values | R1 | should_fix | sentence: Tables 2 and 3 | interpretive_ambiguity_remains: table, Table 2 and Table 3 |
| S11 | Add seed dispersion to Table 1 and state that the audit is descriptive | SC-22 | minor | table: Table 1, column "Flips?" and caption "Six seeds (HGM three)" | 4 — core expertise: polyp benchmark comparisons | R2 | should_fix | section: Table 1, §2 | interpretive_ambiguity_remains: table, Table 1 |
| S12 | Report per-arm seed standard deviations next to Dice means | SC-23 | minor | table: Table 2, Dice columns for both networks | 3 — field experience | R2 | should_fix | sentence: Table 2 | reporting_requirement_unmet: table, Table 2 |
| S13 | Cite [21] for what it shows | SC-24 | minor | text: §1 "the common remedy averages several predictions at test time [7, 21], which multiplies the cost of inference" | 3 — familiarity with [21] | R2 | should_fix | sentence: §1 Related work | interpretive_ambiguity_remains: section, §1 Related work |
| S14 | Compare with test-time averaging over the two-mirror group, and discuss equivariant architectures | SC-26 | major | absence: §1 Related work and §5 Experiments — expected a comparison with test-time group averaging or an equivariant architecture on index, Dice and inference cost; checked §1, §4, §5, Tables 2 and 3, and §6 | 4 — core expertise: group-equivariant learning | R3 | should_fix | re_analysis: §5, Table 2 | evidence_gap_remains: claim, practical recommendation in §6 |
| S15 | Report FCT with rotation views, or say why it was not run | SC-27 | minor | text: §5 "but under quarter turns and transposes by only 13–24%" | 4 — core expertise: symmetry groups | R3 | consider | new_data: §5 | evidence_gap_remains: section, §5 rotation results |
| S16 | Show whether the index adds detection value beyond confidence; keep the population beside the AUROC | SC-28 | minor | text: §5 "it finds PolypGen masks with Dice below 0.5 with an AUROC of 0.88 to 0.94 on three networks" | 4 — deployment experience | R3 | should_fix | re_analysis: §5 warning analysis | claim_scope_unsupported: claim, §5 warning analysis |
| S17 | Link index changes to a clinically used quantity, or state it is out of scope; report PolypGen per centre | SC-29 | minor | text: §6 "FCT needs about 3.3 times the training time of plain flips." | 3 — adjacent field: clinical use | R3 | consider | re_analysis: §5, supplement | interpretive_ambiguity_remains: section, §6 |

SC-26 is a Major finding held at `should_fix`: it bears on the practical recommendation, not on the paper's training-time question, so the decision does not depend on it.

### Source-Traceability Checklist

- [ ] R1 — obligation `must_fix`: narrow the title
- [ ] R2 — obligation `must_fix`: qualify the unseen-hospital sentence; report or disclose flips at PolypGen
- [ ] R3 — obligation `must_fix`: qualify the PraNet-V2 Dice claim in the abstract
- [ ] R4 — obligation `must_fix`: lead with non-targeted outcomes, selection-free
- [ ] R5 — obligation `must_fix`: describe [19] and the remaining gap
- [ ] R6 — obligation `must_fix`: release the split and labels, or explain
- [ ] R7 — obligation `must_fix`: held-out or pre-fixed λ for Polyp-PVT
- [ ] R8 — obligation `must_fix`: last-epoch Dice for every arm and claim
- [ ] R9 — obligation `must_fix`: define the bias–instability estimator
- [ ] R10 — obligation `must_fix`: position against supervised consistency regularisation
- [ ] R11 — obligation `must_fix`: describe re-annotation and test-image selection
- [ ] R12 — obligation `must_fix`: reframe the roll motivation or test roll-like transformations
- [ ] S1 — obligation `should_fix`: exploratory label in the abstract
- [ ] S2 — obligation `should_fix`: PDF ligatures
- [ ] S3 — obligation `should_fix`: supplement and availability statement
- [ ] S4 — obligation `should_fix`: training-cost accounting
- [ ] S5 — obligation `should_fix`: PraNet-V2 λ sweep and selection rule
- [ ] S6 — obligation `should_fix`: Fig. 1 rule
- [ ] S7 — obligation `should_fix`: name the flip baseline in the abstract
- [ ] S8 — obligation `should_fix`: interval method and confirmatory set
- [ ] S9 — obligation `should_fix`: index conventions
- [ ] S10 — obligation `should_fix`: Tables 2 and 3 consistency
- [ ] S11 — obligation `should_fix`: Table 1 dispersion
- [ ] S12 — obligation `should_fix`: Dice seed SDs
- [ ] S13 — obligation `should_fix`: [21] citation
- [ ] S14 — obligation `should_fix`: group-averaging comparison
- [ ] S15 — obligation `consider`: FCT with rotations
- [ ] S16 — obligation `should_fix`: warning analysis added value
- [ ] S17 — obligation `consider`: clinical link and per-centre PolypGen

### Response Letter Template

Please answer every item above in the R→A→C format of `templates/revision_response_template.md`: the reviewer's point, your action, and the changed text or result.

Machine roadmap note: the `revision-roadmap/1.1` JSON core was not emitted. It needs `proposed_targets[]` block ids from an anchorized draft, and this review had only the PDF.

---

## Part 3: Reviewer Report Summary (Appendix)

### Step 1b sub-claim inventory (non-DA seats; DA rows shown, never counted)

| SC | Parent weakness | Seats raising (transported severity) | DA row | Disposition |
|---|---|---|---|---|
| SC-1 | EIC W1 | EIC (major) | M5 | single, DA-corroborated |
| SC-2 | EIC W1; R1 W6 | EIC (major), R1 (minor) | — | SPLIT, arbitrated minor |
| SC-3 | EIC W1 | EIC (major) | M3 | single, DA-corroborated |
| SC-4 | EIC W1 | EIC (major) | M5 | single, DA-corroborated |
| SC-5 | EIC W2 | EIC (major) | M1 | single, DA-corroborated |
| SC-6 | EIC W2; R2 W1 | EIC (major), R2 (major) | — | corroborated |
| SC-7 | EIC W3 | EIC (minor) | — | single |
| SC-8 | EIC W4 | EIC (minor) | — | single |
| SC-9 | EIC W4; R1 W4 | EIC (minor), R1 (minor) | — | corroborated |
| SC-10 | EIC W4; R1 W8; R3 W6 | EIC, R1, R3 (minor) | — | CONSENSUS-3 (R2 silent) |
| SC-11 | EIC W4; R2 W3 | EIC (minor), R2 (major) | — | SPLIT, arbitrated major |
| SC-12 | EIC W5 | EIC (minor) | — | single |
| SC-13 | EIC W6 | EIC (minor) | — | single |
| SC-14 | R1 W1 | R1 (major) | M4 | single, DA-corroborated |
| SC-15 | R1 W1; EIC W2 | R1 (major), EIC (major) | M4 | corroborated, DA-corroborated |
| SC-16 | R1 W2 | R1 (major) | — | single |
| SC-17 | R1 W3 | R1 (minor) | — | single |
| SC-18 | R1 W5 | R1 (minor) | — | single |
| SC-19 | R1 W7 | R1 (minor) | — | single |
| SC-20 | R2 W2 | R2 (major) | — | single |
| SC-21 | R2 W3 | R2 (major) | — | single |
| SC-22 | R2 W4 | R2 (minor) | — | single |
| SC-23 | R2 W5 | R2 (minor) | — | single |
| SC-24 | R2 W6 | R2 (minor) | — | single |
| SC-25 | R3 W1 | R3 (major) | M2 | single, DA-corroborated |
| SC-26 | R3 W2 | R3 (major) | — | single |
| SC-27 | R3 W3 | R3 (minor) | — | single |
| SC-28 | R3 W4 | R3 (minor) | — | single |
| SC-29 | R3 W5 | R3 (minor) | — | single |

### Journal-Fit Review Report Summary
- Dimension scores: D5 warn, D6 warn | Confidence: 4–5 per finding
- Key Point: A real, modest contribution with excellent controls, whose title and abstract claim a broader and more accuracy-level result than the evidence covers.

### Reviewer 1 (Methodology) Summary
- Dimension scores: D1 block (repairable), D3 warn | Confidence: 3–5 per finding
- Key Point: The index result is well supported, including at the last epoch, but every Dice claim rests on checkpoints, and for Polyp-PVT on a λ, selected on the reporting test sets.

### Reviewer 2 (Domain) Summary
- Dimension scores: D2 warn | Confidence: 3–4 per finding
- Key Point: The six-network audit is new, but the contribution needs positioning against [19] and supervised consistency regularisation, and the re-annotated split needs description and release.

### Reviewer 3 (Perspective) Summary
- Dimension scores: D4 warn | Confidence: 3–4 per finding
- Key Point: The roll motivation is not matched by digital mirrors, which also turn the illumination, and test-time group averaging and equivariant architectures are the obvious missing comparisons.

### Devil's Advocate Summary
- Dimension score: D3 warn; no CRITICAL issue; five MAJOR rows
- Key Challenge: The index is what the FCT loss lowers, so "flips are not enough" stands or falls on small, selection-exposed accuracy gains, and on an untested premise that a digital mirror is the same scene as a roll. Alternative explanations to test: the consistency term as generic self-distillation (a non-orientation consistency control), and selection over five λ values.

---

## Attachment: Suggested-Reference Check (advisory, #1001)

Suggested-reference check (script output, not a reviewer finding; #1001)
Seats read: R2, R3 (complete).

| Seat | # | Reference | Result |
|---|---|---|---|
| R2 | 1 | Hendrycks, D. et al. (2020) "AugMix: A Simple Data Processing Method to Improve Robustness and Uncertainty" arXiv:1912.02781 | Verified |
| R2 | 2 | Sajjadi, M. et al. (2016) "Regularization With Stochastic Transformations and Perturbations for Deep Semi-Supervised Learning" arXiv:1606.04586 | Verified |
| R2 | 3 | Laine, S. et al. (2017) "Temporal Ensembling for Semi-Supervised Learning" arXiv:1610.02242 | Verified |
| R3 | 1 | Cohen, T. et al. (2016) "Group Equivariant Convolutional Networks" arXiv:1602.07576 | Verified |
| R3 | 2 | Bekkers, E. J. et al. (2018) "Roto-Translation Covariant Convolutional Networks for Medical Image Analysis" | Verified |

The check can verify whether a reference identifies a work. DataCite and JaLC metadata can also corroborate the first author's family name. Verify the authors and year against the source and check whether it supports the recommendation.

## Attachment: Reviewer Claim Check (advisory, #1002)

The judge answered 31 of 31 findings from 5 reviewers: it marked 5 as contradicted, and 3 cannot be checked from the manuscript alone.

The judge marked these findings as contradicted by the manuscript. The script checked only the words of each quote: that they occur in the manuscript, or, for words the finding quotes, that they do not. The judge gave the locations, and the script did not check them. Read each quote to decide:
- Journal-Fit Reviewer · W3: PDF text layer loses ligatures
  > “Anonymized Affiliations” (Title block)
- Reviewer 1 · W5: Index conventions for empty masks and set weighting are not stated
  > “We average it over each test set, then over five sets.” (§2, paragraph after Eq. (1))
- Journal-Fit Reviewer · W1: Title and abstract claim a broader scope than the evidence covers
  > “at six unseen hospitals both networks gain Dice over training without flips.” (Abstract)
- Reviewer 2 · W5: Dice differences are not set against seed variability
  > “Against flips at the same cost, FCT is ahead by 0.50 points on Polyp-PVT’s five sets \[0.02, 0.99\]; on PraNet-V2, 0.22 \[−0.53, 0.97\] is not a shown gain.” (§5, 'Steadier masks do not cost accuracy')
- Journal-Fit Reviewer · W2: Significance rests on an index the method optimises directly
  > “On PraNet-V2, FCT gains 1.91 points over the three views \[0.58, 3.23\]” (§5, 'Agreement pays off in accuracy')

The author decides what to do with each row. This check does not change the decision, the consensus counts, or the Revision Roadmap. The judge is the session model; as this judge, the #1002 contrast test passed Claude Opus 5.5 and Claude Fable 5.1 (gpt-6-astra and Gemini 4 Argon passed it in part one, through other transports); other models are untested.

## Attachment: Retraction Check (advisory, #1108)

The retraction check did not run: it is opt-in, and no list of DOIs was supplied.

## Attachment: Acronym Check (advisory, #849)

### Acronym check (advisory; no reply needed)
Coverage: body (partial)
Not in this input: English abstract, Chinese abstract.
Not checked:
- Body, line 18: FCT (the initials before its parentheses do not spell it)

| Scope | Line | Rule | Acronym | Uses |
|---|---|---|---|---|
| Body | 14 | Not defined | PVT | 27 |
| Body | 128 | Not defined | ASGNet | 5 |
| Body | 128 | Not defined | HGM | 2 |
| Body | 129 | Not defined | SAM2 | 4 |
| Body | 129 | Not defined | UNet | 3 |
| Body | 130 | Not defined | ETIS | 4 |
| Body | 172 | Not defined | PVTv2 | 3 |
| Body | 173 | Not defined | CNN | 2 |
| Body | 276 | Not defined | LT | 1 |
| Body | 287 | Not defined | BCEzT | 1 |
| Body | 312 | Not defined | BCEzI | 1 |
| Body | 332 | Not defined | LH | 1 |
| Body | 334 | Not defined | LV | 1 |
| Body | 370 | Not defined | CVC | 3 |
| Body | 370 | Not defined | SEG | 2 |
| Body | 548 | Not defined | AUROC | 1 |
| Body | 588 | Not defined | DOVA | 1 |
| Body | 588 | Not defined | WM | 1 |
| Body | 594 | Not defined | MICCAI | 4 |
| Body | 598 | Not defined | CAAI | 1 |
| Body | 618 | Not defined | MMM | 1 |
| Body | 622 | Not defined | ACM | 1 |
| Body | 626 | Not defined | CVPR | 1 |
| Body | 647 | Not defined | MARIO | 1 |
| Body | 649 | Not defined | ISBI | 1 |
| Body | 660 | Not defined | IEEE | 4 |
| Body | 669 | Not defined | WACV | 1 |
| Body | 695 | Not defined | WCE | 1 |
| Body | 713 | Not defined | ISM | 1 |
| Body | 747 | Not defined | MLMI | 1 |
| Body | 752 | Not defined | ICCV | 1 |
