# Draft 2: the paper's numbers checked against the repository

This check is separate from the review. It is not part of the decision package, and the review panel did not see it. It compares the numbers in `paper_draft_2.pdf` with the repository, starting from `research/paper_kit/evidence_map.md`. Where two sources disagree, both are listed and neither is chosen (AGENTS.md).

## Commit used

- `git fetch origin main` gave `FETCH_HEAD` = **`86e651a66095e80151d6d99248e8adc2257f66b3`** (2027-01-01 06:40:23 UTC, "Paper ready for a second mock review: seed spreads, equivariant networks, lambda on validation images").
- Every file was read with `git show FETCH_HEAD:<path>`. Nothing in the repository was changed.
- Numbers were recomputed from the raw tables where possible: `ceiling.tsv`, `flip_gap.tsv`, the `orient_gap*.tsv` files, and the per-seed rows of the `final_five_*` and `final_polypgen_*` files. The interval is a paired t over six seeds, t = 2.571.

## Which version of the paper the PDF is

The PDF matches `research/paper_kit/main.tex` at **`c1062bc91`** (06:38, "six seeds named in the abstract"), not at main's head. Distinctive sentences agree word for word. Two minutes later, `86e651a` changed `main.tex`:

- **λ for Polyp-PVT.**
  - The PDF says λ 8 was "chosen from {0.5, 1, 2, 4, 8} by Dice on the five test sets".
  - The head says it was chosen "by the lowest index on 162 held-out validation images … For Polyp-PVT this confirms a first choice made by Dice on the five test sets."
  - The head marks this `% PROVISIONAL until DEC-43 is complete`. See D7.
- **Seed SDs** are added to the captions of Tables 1 and 2.
- **Equivariant networks** are cited (`cohen2016gcnn`), and the test-time averaging sentence (`wang2019tta`) is removed.
- The abstract's "does not help (7.8%)" becomes "does no better than flips".
- BCE is defined, and there are other wording edits.

Because of these changes, a reply to this review that starts from main's head is already partly revised.

## Numbers that match

**Sources.**

| Short name | File |
|---|---|
| fg | `evidence/tables/flip_gap.tsv` |
| ce | `evidence/tables/ceiling.tsv` |
| ca | `evidence/runs/ceiling_analysis.txt` |
| ff | `evidence/runs/final_five_*.txt` |
| fp | `evidence/runs/final_polypgen_*.txt` |
| pu | `research/reports/POLYPGEN_UNWEIGHTED_1288.md` |
| pf | `evidence/runs/polypgen_flips.txt` |
| fi | `evidence/runs/final_indomain_pick.txt` |
| fb | `evidence/runs/final_bias.txt` |
| wv | `evidence/runs/worst_view.txt` |

**Arms.**

| Label in the paper | Arm |
|---|---|
| FCT, Polyp-PVT | `S3FUP_L80` |
| FCT, PraNet-V2 | `PRANETV2_S3FUP_L320` |
| flips | `FLIP1` |
| equal-cost flips | `FLIP3X` / `FLIP3` |
| three views | `S3` |

| Where in the PDF | Number in the PDF | Repository value | Source |
|---|---|---|---|
| Abstract, §1, §2 | 8 to 16%; 8.1–15.6% (six networks) | 8.09, 9.10, 10.96, 11.86, 12.47, 15.59 | fg, `test_mean` |
| §2 | training images 2.1–8.5% | 2.07 … 8.50 | fg, `train` |
| Table 1 | all ColonDB, ETIS and mean cells; HGM three seeds | every cell agrees after rounding; HGM n = 3 | fg |
| §2 | 1.17×, 1.26×, 1.83× | same | `ORIENTATION_D4_1288.md` |
| §2 | flips lower the training-image index from 6.4% to 1.2%; test 8.0% | 6.35, 1.23, 8.03 | fg |
| §3 | 3.4 points; reversed 2.3 [1.5, 3.1] | +3.42; −2.29 [−3.14, −1.49] | `BIAS_CAUSE_1288.md`, `BIAS_PARTS_1288.md` |
| §3 | PraNet-V2: 3.3 before, 2.0 [1.1, 2.9] after | +3.28; −2.02 [−2.93, −1.05] (1.05 rounded up) | `BIAS_PARTS_1288.md` |
| §3 | 4–22% systematic; shifts of up to 31 px change masks about half as much | share 0.04–0.22; flip gap about twice the largest shift gap | `BIAS_CAUSE_1288.md` |
| §3 | at 50%, neither network shows a preference | −0.25 [−0.79, 0.29]; −0.30 [−0.88, 0.28] | `DOSE_RESPONSE_1288.md` |
| Table 2, index | 12.5 / 8.0 / 7.9 / 7.8 / 6.3 and 15.6 / 11.4 / 9.8 / 10.1 / 8.6 | 12.47, 8.03, 7.88, 7.79, 6.25 and 15.59, 11.42, 9.77, 10.08, 8.57 | ce (recomputed), fg |
| Table 2, Dice | 86.6 / 86.6 / 86.6 / 86.9 / 87.1 and 80.5 / 82.0 / 82.4 / 82.0 / 82.7 | 86.56, 86.59, 86.63, 86.92, 87.13 and 80.49, 82.05, 82.44, 81.99, 82.66 | ff (82.05 sits on a rounding boundary) |
| Table 3, index, five sets | every cell | agrees (ce for flips and FCT, fg for no flips) | ce, fg |
| Table 3, Dice, five sets | every cell | agrees (vanilla, `FLIP3X` and FCT per set) | ff |
| Table 3, PolypGen | index 12.2 / 8.9 / 7.5; Dice 82.1 / 82.9 / 82.8 | 12.16, 8.89, 7.52; 82.14, 82.86, 82.76 | pf, pu, fp |
| Table 3 caption | flips − FCT interval above 0 on every row | Kvasir +0.89 [0.42, 1.35]; ClinicDB +1.37 [0.60, 2.13]; CVC-300 +1.90 [0.99, 2.82]; ColonDB +1.98 [0.71, 3.24]; ETIS +2.02 [0.73, 3.31]; PolypGen +1.36 [0.75, 1.98] | ce (recomputed), pf |
| §5 | equal-cost flips stay 1.63 above FCT [0.96, 2.30], every seed | same, 6/6 | ca, `EXP-37` |
| §5 | last epoch 1.63 [0.84, 2.43] | same (the recomputed means are 7.90 and 6.27) | `CLM-14`, ce |
| §5 | 85% of the images | 680 of 798 = 85.2% | ce (recomputed) |
| §5 | flips with rotation 6.9%, 0.69 higher [0.07, 1.30] | 6.94; see D5 | `FLIP_BASELINE_B16_1288.md` |
| §5 | consistency accounts for 1.54 [0.79, 2.29] | same | ca |
| §5 | PraNet-V2: flips 11.4%, equal-cost 9.8%, FCT 8.6%, 1.19 lower [0.39, 2.00], every seed; with λ = 8 it reaches 9.8% | 11.42, 9.77, 8.57; +1.19 [0.39, 2.00], 6/6; `S3FUP_L80` 9.84 | ca, ce |
| §5 | PraNet-V2 last epoch 1.44 [−2.22, 5.10] | same | ca |
| §5 | PolypGen 8.9 / 8.8 / 8.9 / 7.5; 1.36 [0.75, 1.98]; same direction at all six hospitals | 8.89, 8.81, 8.93, 7.52; same; all six positive (C2 and C4 intervals cross 0) | pf, `polypgen_robust.txt` |
| §5 | PraNet-V2 PolypGen 2.06 [1.31, 2.81]; 1.82 [−0.68, 4.31] with empty = full change | same | pf |
| §5 | worst-case Dice 84.6 / 83.6, +0.95 [0.22, 1.68]; PolypGen 0.59 [−0.05, 1.23] | same | wv, pf |
| §5 | vs vanilla: 0.57 [0.20, 0.95], 0.62 [0.20, 1.04], 2.17 [0.90, 3.44], 2.26 [0.86, 3.65] | same | ff, pu, fp |
| §5 | vs equal-cost flips: 0.50 [0.02, 0.99], −0.10 [−0.60, 0.40], 0.22 [−0.53, 0.97], 0.00 [−1.01, 1.01] | same | ff, fp |
| §5 | last epoch: 0.98 [−0.29, 2.26]; 1.02 [0.35, 1.69] | same in fi | fi (see D2) |
| §5 | in-domain pick: 1.54 [0.32, 2.77] on the unseen sets; 0.61 [−0.14, 1.36] vs no flips | same | fi, `FINAL_SCORES_1288.md` |
| §5 | 79% / 77%, 82% / 65%, 68% / 68%, 39% / 20% | same | fb |
| §5 | 40–53% and 13–24% | matches under one reading only; see D4 | `orient_gap*.tsv` |
| §4 | λ 32 for PraNet-V2 chosen on 162 validation images from {8, 16, 32} | L320 best on validation | `ceiling_lambda.txt`, `DEC-40` |

## Where the sources disagree (recorded, not resolved)

**D1. Three sources for FCT's upright Dice against equal-cost flips on Polyp-PVT.**

| Source | What it scores | FCT vs `FLIP3X` | FCT vs vanilla |
|---|---|---|---|
| `final_five_*.txt` | official evaluator, best five-set epoch | +0.50 [+0.02, +0.99] (87.13 vs 86.63) | +0.57 [+0.20, +0.95] |
| `ceiling_analysis.txt` / `worst_view.txt` | 352 px probe | +0.57 [+0.08, +1.05] (87.42 vs 86.85) | not checked |
| `final_indomain_pick.txt`, block "picked on the five-set mean" | training-time scores | +0.48 [−0.02, +0.99] | +0.55 [+0.17, +0.93] |

- The PDF takes upright Dice from the first source and worst-case Dice (84.6 / 83.6) from the second.
- In the third source the interval against equal-cost flips includes 0.

**D2. Last-epoch Dice against equal-cost flips on Polyp-PVT.**

| Source | Value |
|---|---|
| PDF | 0.98 [−0.29, 2.26] |
| `final_indomain_pick.txt` | +0.98 [−0.29, +2.26] |
| `last_epoch_dice.txt` and `FINAL_SCORES_1288.md` | +0.98 [−0.30, +2.26] |
| `ceiling_analysis.txt` (last epoch, 86.66 vs 85.60) | +1.07 [−0.23, +2.36] |

**D3. Epoch rules the records say to report together.**

- `FINAL_SCORES_1288.md` says four epoch rules "are to be reported together": the best five-set epoch, the last epoch, the mean of the last ten, and the in-domain pick. The PDF reports three of them, for Polyp-PVT only.
- Not in the PDF:
  - Mean of the last ten evaluations: Polyp-PVT +1.16 [+0.01, +2.31]; PraNet-V2 +2.85 [+1.99, +3.70].
  - PraNet-V2's last epoch: +6.08 [+0.69, +11.47], 6/6.
  - PraNet-V2's in-domain pick: five sets +0.89 [−1.73, +3.51]; unseen +1.39 [−3.19, +5.98].
- The evidence map lists 6.08 as a paper number ("Last epoch and in-domain pick: 0.98, 1.02, 6.08, 1.54, 0.61"). Neither the PDF nor `main.tex` at head contains 6.08.
- The report adds that PraNet-V2's other arms fall 5 to 7 points from their best epoch to their last.

**D4. "FCT lowers the change under the two flips and the half turn by 40–53%, but under quarter turns and transposes … by only 13–24%."**

- These ranges are reproduced only by pooling both networks' paper arms (Polyp-PVT `S3FUP_L80`, PraNet-V2 `PRANETV2_S3FUP_L320`), with FCT seeds 1–3, against **vanilla without flips**, seeds 1–3.

  | Arm | Flips and half turn | Quarter turns and transposes |
  |---|---|---|
  | Polyp-PVT | 40–53% | 17–24% |
  | PraNet-V2 (λ 32) | 43–51% | 13–22% |
  | Pooled, FCT seeds 1–3 | 40–53% | 13–24% |
  | Pooled, all six FCT seeds | 41–53% | 16–24% |

- The PDF sentence names neither the reference arm nor the networks. It follows a sentence about PraNet-V2 alone.
- `ORIENTATION_D4_1288.md`'s verdict gives 33–37% for PraNet-V2, but that is the earlier λ 8 arm.
- The evidence map lists `orient_gap.tsv` and `orient_gap_final.tsv` as the sources. The Polyp-PVT FCT rows are in `orient_gap_fct.tsv`, which the map does not list.

**D5. Flips with rotation: 0.69 [0.07, 1.30].**

- The evidence map gives `ceiling_analysis.txt` as the source. That file has no rotation arm.
- The interval appears only in `research/notes/2026-12-29_consistency_framing.md`, a note ("flips + rotation 3x 6.94 +0.69 [0.07,1.30]"), not in `evidence/`.
- Recomputing from the six per-seed indices printed in `FLIP_BASELINE_B16_1288.md` (to 4 decimals) and FCT's per-seed values from `ceiling.tsv` gives 0.68 [0.06, 1.30], 5/6 seeds.
- The same report's verdict ("masks change less under a flip than FCT's (6.9% vs 7.5%)") compares with the earlier weighted FCT (`S3LMUP`, 7.47), not the paper's FCT (6.25).

**D6. Rules fixed before the runs.**

- The PDF says not every rule was met and that "all will be listed with the code".
- In the repository:
  - `ceiling_analysis.txt` gives part 1 (equal cost) "FLIPS STOP SHORT" on both networks, and part 2 (six times the cost) "not run" on both.
  - `CLM-06` is "partly supported": the Dice gain over flips is not shown on PraNet-V2 at the best epoch or on PolypGen.
  - `DEC-41` says each of its comparisons is "reported in the paper or the records".
- The Dice comparisons themselves are in the PDF. What is missing is a list that labels them as pre-set rules with their outcomes, and the PDF does not say that a part 2 was pre-set and not run.
- I did not go through every launcher header, so this list of unmet rules may be incomplete.

**D7. λ for Polyp-PVT at main's head.** This concerns the head, not the PDF; it matters if draft 3 is built from the head.

- The PDF's sentence (chosen on the test sets) agrees with the "Why" of `DEC-43`.
- The head's sentence states that the choice was made on validation images from {0.5, 1, 2, 4, 8}.
- `DEC-43`, however:
  - has status "Decided (you); run pending";
  - defines its rule over seven strengths, including 16 and 32;
  - says the rule "is applied once all seven are in".
- `lambda_pvt_partial.txt` says "NOT FINAL: strengths still missing: [16, 32]" and picks 8 from the partial set.
- The head's own comment marks it provisional, and the evidence map lists it as "being checked: DEC-43".

**D8. Minor.** `flip_gap.tsv` has seven `S3` rows (mean 7.85), while `ceiling.tsv` has the six seeds (7.79). The PDF's 7.8 matches `ceiling.tsv`; 7.85 could round either way.

## Not checked

- Figures 1–3 (plotted values, the λ sweep in Fig. 3 right).
- The cost figures (297 and 87 passes per image).
- The reference list.
- Every launcher header, beyond D6.

No PolypGen scores were computed here; only the existing output files were read.
