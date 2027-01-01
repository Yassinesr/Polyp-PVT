# ARS plan: settings and outline

Phases 0 and 2 of [Academic Research Skills](https://github.com/Imbad0202/academic-research-skills) v3.24.7 (`academic-paper`, `full` mode). Settings confirmed by the author on 28 Dec 2026; title, question and outline replaced by the author on 31 Dec ([DEC-44](../decisions/DEC-44.md)). The outline of 28 Dec is in this file's history (77e83ac41).

## Paper Configuration Record

| Parameter | Value |
|---|---|
| Paper type | Conference paper, empirical |
| Discipline | Medical image analysis |
| Venue | MICCAI 2027: register by 11 Feb, paper by 25 Feb 2027 |
| Working title | Polyps Have No Up: Why Flip Augmentation Is Not Enough for Polyp Segmentation |
| Research question | Do flips bring a polyp network to one mask per image, or must it be told that its views agree? |
| Length | 8 pages with tables and figures, about 2,900 words; references up to 2 pages |
| Language | English only; no second-language abstract |
| Citation style | LNCS numbered (`splncs04.bst`) in place of ARS's default APA 7 |
| Output | LaTeX, `main.tex` in this folder |
| Anonymity | Double-blind: no names, no repository link |
| Data | Existing results, plus DEC-42 and DEC-43 (pending) |
| Literature phase | Skipped, own references supplied; every reference is still verified in phase 5a, since MICCAI 2027 desk-rejects papers with unverifiable references |
| Other companies' AI models | Off |
| Statements ARS requires (data, ethics, conflicts, funding) | Drafted for the final version; the authors supply the facts |

## Argument

- **Argument:** an ideal network gives the same mask in every orientation; the index shows that networks do not; the training data set the systematic part; flips add diversity but never tell the network that its answers must agree, so they stop short; FCT adds that agreement and goes further.
- **Polyp-PVT carries the story; PraNet-V2 supports it.** Where PraNet-V2 does not support a claim, the paper says so.
- **Limits of the claim:** equal training cost ([DEC-40](../decisions/DEC-40.md)); the orientation index, not the systematic bias alone, where flips are level with FCT. Flips on PolypGen are reported whatever they give ([DEC-42](../decisions/DEC-42.md)).

**Kept on course, 1 Jan 2027 (author):** the discussion opens with agreement; prior consistency losses are named without disowning ours; PraNet-V2's limits take one sentence where each result is given, in neutral words, with the intervals; its post hoc worst-view and last-epoch Dice stay in the records.

## Outline

| Section | Its one job | Shown by |
|---|---|---|
| Abstract | The whole argument | |
| 1 Introduction | The ideal, how networks miss it, why flips are the usual answer, what they lack | Fig. 1 |
| 2 Every network is orientation-sensitive | The index and the audit | Table 1 |
| 3 Where the disagreement comes from | A small learned part, a large unstable part | Text |
| 4 From more orientations to agreeing orientations | Why flips stop short; FCT | Fig. 2, Eqs. 2-5 |
| 5 Experiments | Flips stop, agreement goes further, and what it buys | Fig. 3, Tables 2-3 |
| 6 Discussion and conclusion | The message, then the limits | |

The draft fills 8 pages plus references within 2: anything added must replace something.

**Figures and tables, 31 Dec (author):** Table 2 and Fig. 2 on turned training images were dropped as self-evident; their result is one paragraph in Section 3. Now: Fig. 1 example (no flips, equal-cost flips, FCT), Fig. 2 method, Fig. 3 index against training cost and consistency strength, Table 1 audit, Table 2 the five trainings on both networks, Table 3 Polyp-PVT per test set.

**Novelty, 31 Dec (author):** claimed narrowly, at the end of Section 4 and to be repeated in the introduction: the index, the equal-cost comparison, and that side-by-side views do not help unless compared. The consistency loss itself is not claimed as new. The worst-orientation Dice answers the objection that the index measures what FCT is trained for; it is marked as computed afterwards.

## Rules for the text

- *Orientation index* is the whole mask change. *Systematic bias* is the part that repeats across seeds, 4-22% of it; the rest is *instability*. Never use one for the other.
- FCT means the unweighted version, lambda 8 on Polyp-PVT and 32 on PraNet-V2, until [DEC-43](../decisions/DEC-43.md) is applied. The earlier version is not mentioned.
- Dice against flips: say which cost, which epoch rule and which network ([CLM-06](../claims/CLM-06.md)).
- "First" is limited to measuring orientation agreement across polyp networks, with "to our knowledge".
- Every number carries a `% Source:` comment and a line in the [evidence map](evidence_map.md).
