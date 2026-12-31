# ARS plan: settings and outline

Phases 0 and 2 of [Academic Research Skills](https://github.com/Imbad0202/academic-research-skills) v3.24.7 (`academic-paper`, `full` mode), filled in from the paper handover on 28 Dec 2026. **Confirmed by the author on 28 Dec 2026.**

## Paper Configuration Record

| Parameter | Value |
|---|---|
| Paper type | Conference paper, empirical |
| Discipline | Medical image analysis |
| Venue | MICCAI 2027: register by 11 Feb, paper by 25 Feb 2027 |
| Working title | Polyps Have No Up: Orientation Bias in Polyp Segmentation Comes from the Training Data |
| Research question | Do polyp segmentation networks favour one way up, what causes it, and what removes it? |
| Length | 8 pages with tables and figures, about 2,900 words; references up to 2 pages |
| Language | English only; no second-language abstract |
| Citation style | LNCS numbered (`splncs04.bst`) in place of ARS's default APA 7 |
| Output | LaTeX, `main.tex` in this folder |
| Anonymity | Double-blind: no names, no repository link |
| Data | Existing results only; no new experiment except DEC-39 (pending) |
| Literature phase | Skipped, own references supplied; every reference is still verified in phase 5a, since MICCAI 2027 desk-rejects papers with unverifiable references |
| Other companies' AI models | Off |
| Statements ARS requires (data, ethics, conflicts, funding) | Drafted for the final version; the authors supply the facts |

## Outline

| Section | Words | Its one job | Evidence |
|---|---|---|---|
| Abstract | 190 | The whole argument in six sentences | As below |
| 1 Introduction | 600 | Raise the question: polyps have no up, networks have one | Fig. 1; related work |
| 2 Every network is orientation-sensitive | 300 | Show the size of the problem | Table 1; ORIENTATION_AUDIT, ORIENTATION_D4 |
| 3 The training data set the bias | 550 | Prove the cause | Table 2; BIAS_CAUSE, BIAS_CUE, BIAS_PARTS; DEC-39 graph if its rules are met |
| 4 Remedy: flip training and FCT | 350 | Say what flips do and what FCT adds | Fig. 2, Eqs. 2-5 |
| 5 Experiments | 650 | Show the remedy works, and where its lead stops | Tables 3-4; FLIPS_VS_FCT_BIAS, CONSISTENCY_FOLLOWUPS, INDEX_POLYPGEN |
| 6 Discussion and conclusion | 250 | The message for the field, then the limits | Limits listed in the reports |

**Order of writing:** 2, 4, 5, 3, 6, 1, abstract. Section 3 waits for DEC-39's rows.

## Rules for the text

- *Orientation sensitivity* is the whole mask change (the index). *Orientation bias* is the part that repeats across seeds, 4-22% of it. Never use one for the other.
- FCT and plain flips remove about as much of the bias. FCT's lead over plain flips is claimed on Polyp-PVT's five test sets only, and marked as an analysis made after seeing the data.
- PolypGen compares FCT with vanilla. Plain flips' PolypGen results are left out by the author's decision; the text must not say or imply that they were not run, or that FCT's lead extends there.
- "First" is limited to measuring orientation bias in polyp segmentation, with "to our knowledge".
- Every number carries a `% Source:` comment naming its report.

**Length, 28 Dec:** Section 2 is written (320 words). With it, each remaining section must come in about 12 words under its budget to keep 8 pages plus 2 of references (test build).

## Reframed by the author, 31 Dec 2026

This replaces the title, question and outline above.

- **Title:** Polyps Have No Up: Why Flip Augmentation Is Not Enough for Polyp Segmentation.
- **Argument:** an ideal network gives the same mask in every orientation; the index shows that networks do not; the training data set the systematic part; flips add diversity but never tell the network that its answers must agree, so they stop short; FCT adds that agreement and goes further.
- **Polyp-PVT carries the story; PraNet-V2 supports it.** Where PraNet-V2 does not support a claim, the paper says so.
- **Limits of the claim:** equal training cost ([DEC-40](../decisions/DEC-40.md)); the orientation index, not the systematic bias alone, where flips are level with FCT; no claim about flips on PolypGen.
- **Budgets left:** abstract 180 words, introduction 525, discussion 210.
- The values that were in red came from `run_final_scores.sh` ([DEC-41](../decisions/DEC-41.md)).

**Figures and tables, 31 Dec (author):** Table 2 and Fig. 2 on turned training images were dropped as self-evident; their result is one paragraph in Section 3. Now: Fig. 1 example (a row for equal-cost flips to be added), Fig. 2 method, Fig. 3 index against training cost and consistency strength, Table 1 audit, Table 2 the five trainings on both networks, Table 3 Polyp-PVT per test set. Budgets left: abstract 190, introduction 590, discussion 250, with about half a page spare.

**Novelty, 31 Dec (author):** claimed narrowly, at the end of Section 4 and to be repeated in the introduction: the index, the equal-cost comparison, and that side-by-side views do not help unless compared. The consistency loss itself is not claimed as new. The worst-orientation Dice answers the objection that the index measures what FCT is trained for; it is marked as computed afterwards.
