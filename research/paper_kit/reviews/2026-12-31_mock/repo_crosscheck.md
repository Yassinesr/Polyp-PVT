# Appendix: Repository cross-check of the manuscript's numbers (panel-blind)

**What this is.** Every number and checkable statement in the uploaded draft ("Polyps Have No Up: Why Flip Augmentation Is Not Enough for Polyp Segmentation", 10 pp.) was compared with the records of this repository: `research/state.md`, `research/claims/`, `research/decisions/`, `research/experiments/`, `research/reports/`, and the evidence files they cite (`evidence/tables/flip_gap.tsv`, `evidence/runs/*.txt`), plus `_shared/validation_overlap_manifest.json`, `map/objects/data.md` and `Train_noaug.py` defaults. Repository state: commit `14487a7c8` (27 Dec 2026).

**Panel-blind.** This appendix was written from the manuscript and the repository only. It uses no reviewer finding and is not an input to the editorial decision.

**How to read it.** Sources that disagree are listed, not resolved (AGENTS.md). "No record found" means no record in `research/` or `evidence/` at this commit. The runs may exist elsewhere (the BACFR repository, the server, unpushed logs), which this check could not see. It does not mean the number is wrong.

**Rounding.** A match means the recorded value rounds to the printed one.

---

## A. Which draft is this?

| Item | Uploaded PDF | `research/paper_kit/main.tex` (27 Dec, "fact-checked against the reports") |
|---|---|---|
| Title | "...Why Flip Augmentation Is Not Enough for Polyp Segmentation" | "...Orientation Bias in Polyp Segmentation Comes from the Training Data" |
| PraNet-V2 FCT index | 8.6% (λ = 32) | 9.8% (λ = 8) |
| PraNet-V2 PolypGen gain over no flips | 2.26 points | 2.5 points |
| Pre-registered FCT vs flips Dice tests | not mentioned | "No pre-registered test showed it beating plain flips on Dice." |
| Systematic bias, flips vs FCT | equal-cost flips remove 79%, FCT 77% (Polyp-PVT); FCT "closes the part that flips leave open" | "Plain flip augmentation removes about three quarters of the systematic bias, and ... FCT ... about as much." |

`research/state.md` says the paper draft in the BACFR repository is frozen. The uploaded PDF is not the repository's 27 Dec draft. This check cannot tell whether it is the frozen BACFR draft or a later one.

## B. Numbers that match the records

| Manuscript | Record |
|---|---|
| Six networks change masks by 8.1–15.6% (abstract: 8–16%); Table 1 ColonDB, ETIS and means for all six rows; training images 2.1–8.5%; no-flip recipes 11.0–15.6%, flip recipes 8.1 and 9.1%; HGM three seeds | ORIENTATION_AUDIT_1288 (e.g. Polyp-PVT 16.87 / 17.75 / 12.47; SAM2-UNet 12.05 / 14.10 / 8.09); HGM recipe without flips, 26 Dec update |
| Other six orientations 1.17×, 1.26×, 1.83×; ASGNet 6.4% vs 11.6–11.9% (three seeds) | ORIENTATION_D4_1288, EXP-28 |
| Upright preference 3.4 points (Polyp-PVT), reversed 2.3 [1.5, 3.1]; PraNet-V2 3.3, reversed 2.0 [1.1, 2.9] | BIAS_CAUSE_1288 (+3.41; −2.29 [−3.14, −1.49]), BIAS_PARTS_1288 (+3.28; −2.02 [−2.93, −1.05]) |
| Systematic part 4–22% of the change | EXP-32 (78–96% is seed-specific instability) |
| Most of the preference sits in the polyp | EXP-33 (74–84%) |
| Shifts of up to 31 px change masks about half as much | BIAS_CAUSE_1288 test 4 (flip gap about twice the largest shift gap) |
| Training images: index 6.4% → 1.2% with flips | flip_gap.tsv (PVT_VANILLA train 6.35, PVT_FLIP1 1.23); FLIPS_VS_FCT_BIAS_1288 |
| Table 2, Polyp-PVT: OI 12.5 / 8.0 / 7.8 / 6.3; Dice 86.6 / 86.6 / 86.9 / 87.1 (no flips, flips, three views, FCT) | flip_gap.tsv (12.47, 8.03, 7.85, 6.25); CONSISTENCY_FOLLOWUPS_1288 (S3 7.8%; S3FUP_L80 0.8713); pvt_flips_summary.txt (0.8656, 0.8659); S3 0.8692 |
| Table 2, PraNet-V2: OI 15.6 / 11.4 / 9.8 / 10.1; Dice 80.5 / 82.0 / 82.4 / 82.0 (no flips, flips, flips 3×, three views) | flip_gap.tsv (15.59, 11.42, 9.77, 10.08); pranetv2_orient / flipcontrol / views summaries (0.8049, 0.8205, 0.8244, 0.8199) |
| Table 3, no flips and FCT columns (OI and Dice, five sets) | flip_gap.tsv (S3FUP_L80: 2.99, 3.00, 3.92, 9.73, 11.63; mean 6.25); flip3x_summary.txt (vanilla per set); CONSISTENCY_FOLLOWUPS_1288 (S3FUP_L80 per set) |
| λ = 8 for Polyp-PVT, chosen from {0.5, 1, 2, 4, 8} by five-set Dice | EXP-25 / DEC-30 (best unweighted λ over 0.5–8 is 8, 0.8713) |
| λ rises over the first 300 iterations | `Train_noaug.py --fct_warmup_iters 300` |
| FCT about 3.3× the training time of plain flips | FLIPS_VS_FCT_BIAS_1288 (limits) |
| PraNet-V2 at Polyp-PVT's λ = 8 equals the longer flips (9.8%) | FLIPS_VS_FCT_BIAS_1288 ("index 9.8% both"); flip_gap.tsv (9.84 vs 9.77) |
| Flips with rotation at equal cost: 6.9%; difference 0.69 | FLIP_BASELINE_B16_1288 (6.94%); 6.94 − 6.25 = 0.69 (interval: see C) |
| Training longer does not lower the index without flips (Fig. 3 left) | flip_gap.tsv (PVT_VANILLA_3X 12.73 vs 12.47); CLM-02 |
| FCT lowers quarter-turn and transpose change by only 13–24% | EXP-29, ORIENTATION_D4_1288 |
| Polyp-PVT PolypGen +0.62 [0.20, 1.04]; five sets +0.57 [0.20, 0.95] over no flips | EXP-27 (+0.0062 [+0.0020, +0.0104]); CONSISTENCY_FOLLOWUPS_1288, 22 Dec (+0.0057 [+0.0020, +0.0095]) |
| Index as warning: AUROC 0.88–0.94, three networks, about as well as confidence | EXP-31 (0.906, 0.943, 0.875; "level with the network's own confidence") |
| 1,288 re-annotated images; test sets; PraNet-V2 Adam, batch 8, lr 10⁻⁴; best five-set epoch | map/objects/data.md; PRANETV2_VIEWS_1288; DEC-15 |
| 162 held-out validation images | `_shared/validation_overlap_manifest.json`, VALIDATION_OVERLAP_AUDIT (162 images, all pixel-independent of the test sets; 64 share file names with test images) |

## C. Numbers with no record found

| # | Manuscript | What the records hold instead |
|---|---|---|
| C1 | Polyp-PVT flips at 3× training: OI 7.9%, Dice 86.6 (Table 2); Table 3 flips column (OI 3.9, 4.4, 5.8, 11.7, 13.7; Dice 92.2, 92.8, 88.1, 80.4, 79.7) | Polyp-PVT flip arms on record: PVT_FLIP1 (stock cost) and PVT_VANILLA_3X_FLIP / _3X_FLIP16 (rotation and flips). No plain-flips arm at 3× for Polyp-PVT. |
| C2 | "flips stay 1.63 points above it [0.96, 2.30], on every seed, a comparison we fixed before the runs"; last epoch 1.63 [0.84, 2.43] | No decision record fixing this comparison and no result. Recorded index comparisons are FCT vs plain flips at stock cost, 1.97 [1.17, 2.78] and 1.40 [0.47, 2.33] over seeds (FLIPS_VS_FCT_BIAS_1288). |
| C3 | FCT steadier on 85% (Polyp-PVT) and 76% (PraNet-V2) of the images | Not found. |
| C4 | Consistency accounts for 1.54 points [0.79, 2.29] of the index | Recorded means give 7.85 (or 7.8) − 6.25 ≈ 1.55–1.60; the interval is not found. |
| C5 | Flips with rotation 0.69 points higher [0.07, 1.30] | Difference of means matches (B); the interval is not found. |
| C6 | PraNet-V2 FCT with λ = 32, chosen from {8, 16, 32} on the 162 validation images: OI 8.6%, Dice 82.7, 1.19 [0.39, 2.00] below the longer flips | No runs at λ 16 or 32 and no selection record. Recorded PraNet-V2 FCT arms: unweighted λ 8 (OI 9.84%, Dice 0.8245) and weighted FCT (OI 10.25%). |
| C7 | Worst-orientation Dice: 79.8 / 84.6 / 83.6 / 83.5; +0.95 [0.22, 1.68]; +1.06 [0.21, 1.91]; PraNet-V2 +1.91 [0.58, 3.23] and +0.88 [−0.11, 1.87] | Not found. |
| C8 | FCT vs equal-cost flips, upright Dice: Polyp-PVT +0.50 [0.02, 0.99]; PraNet-V2 +0.22 [−0.53, 0.97] | Recorded: Polyp-PVT FCT − plain flips (stock cost) +0.53 [+0.08, +0.98], 6/6, post hoc (FLIPS_VS_FCT_BIAS_1288, 26 Dec); PraNet-V2 FCT (λ 8) vs flips 3× +0.04 [−1.20, +1.28]. |
| C9 | Equal-cost flips remove 79% of the systematic bias and leave 82% of the instability (Polyp-PVT); on PraNet-V2 they leave 39% of the bias and 68% of the instability | DEC-38 probed plain flips at stock cost only ("No plain-flips arm at that cost was probed here"): removes 75% / 77%, leaves 0.80 / 0.79 of the seed-specific change. |
| C10 | "With 25, 50 and 75% of the images turned it shifts step by step, and at 50% neither network shows a preference." | DEC-39 (26 Dec): rules fixed, "runs pending"; state.md (26 Dec) lists them as pending. No experiment or report. |

## D. Numbers the records give differently, or attach to another arm

| # | Manuscript | Records |
|---|---|---|
| D1 | PraNet-V2 FCT gains 2.26 [0.86, 3.65] Dice at PolypGen over no flips | FCT (unweighted λ 8) +2.50; weighted FCT +2.36 (POLYPGEN_UNWEIGHTED_1288, CLM-07). The one recorded +2.26 [+0.83, +3.69] is **random flips at FCT's compute** (PRANETV2_FLIP3, FCT_VS_FLIPS_POLYPGEN_1288). |
| D2 | PraNet-V2 five-set gain over no flips 2.17 [0.90, 3.44] | FCT (λ 8) +1.96 [+1.24, +2.68] (EXP-26); flips 3× +1.95 [+0.94, +2.95]. |
| D3 | FCT leaves 20% of PraNet-V2's bias and 68% of its instability | DEC-38 / EXP-35: FCT leaves 0.21 and 0.70 (the FCT probed there, not the λ 32 arm). Polyp-PVT's 77% and 65% match. |
| D4 | FCT "lowers the change under the two flips and the half turn by 40–53%" | Polyp-PVT −45%, −53%, −40%; PraNet-V2 −33%, −37%, −36% (ORIENTATION_D4_1288, EXP-29). 40–53% is Polyp-PVT only, while the 13–24% in the same sentence spans both networks. The FCT probed was the 21 Dec arm. |
| D5 | "We make no claim about flips on PolypGen." | PolypGen results for flips exist on both networks: plain flips +0.74 (Polyp-PVT, above the paper FCT's +0.62, 119%) and +1.79 (PraNet-V2); flips at FCT's compute +2.26 (CLM-07, FCT_VS_FLIPS_POLYPGEN_1288, EXP-17). |
| D6 | ASGNet trains "on left-right but not upside-down flips"; Table 1 "left-right" | ASGNet's recipe: "yes: h-flip, rotation, crop" (ORIENTATION_AUDIT_1288, ORIENTATION_D4_1288). |
| D7 | Polyp-PVT 100 epochs; PraNet-V2 30 epochs | PVT_FLIPS_1288: "99 evaluations each"; PRANETV2_VIEWS_1288: `--epoch 30`, "Each run trained 29 epochs". This may be a counting convention. |

## E. Claims, decisions and pre-registered results

| # | Record | Manuscript |
|---|---|---|
| E1 | CLM-06, "FCT beats plain flip augmentation": not supported, three pre-registered tests, none met. Safe version: "No pre-registered test shows FCT beating plain flips." Tests: Polyp-PVT +0.40 [−0.22, +1.02]; PolypGen PraNet-V2 +0.57 [−0.18, +1.32], Polyp-PVT +0.11 [−0.50, +0.72]. | Title "Why Flip Augmentation Is Not Enough"; reports one pre-fixed comparison (C2, index) and does not report these three tests. The registered tests used the earlier, weighted FCT (FLIPS_VS_FCT_BIAS_1288). |
| E2 | DEC-38, fixed for the paper: "It must not say that FCT removes the bias better than plain flips. It may say that FCT lowers the index further ... by reducing the instability." | §5: on PraNet-V2 "flips leave 39% of the bias and FCT 20%"; "In both cases FCT closes the part that flips leave open." DEC-38's rule concerned plain flips at stock cost; the manuscript compares equal-cost flips (C9). |
| E3 | CLM-03: the consistency adds no measurable Dice beyond the three views. | Agrees for upright Dice ("no gain in upright Dice is shown on either network"). Reports post hoc worst-orientation gains over the three views (C7) that have no record. |
| E4 | CLM-07: plain flips give 76–86% of FCT's unseen-hospital gain (weighted FCT); 119% and 72% against the paper's FCT (CLM-07 caveat). | Not reported; see D5. |
| E5 | CLM-10 / EXP-12: on Polyp-PVT, FCT's unseen-set gains depend on picking epochs on the test sets. Safe version: Polyp-PVT gains on ColonDB, CVC-300 and ETIS should not be claimed from the oracle rule. | Table 3 shows per-set Dice under the best five-set epoch. The Limitations say epochs were picked on the test sets, but not that EXP-12 found the Polyp-PVT gains depend on it. |
| E6 | CLM-11: FCT needs no tuning of λ (weighted FCT, Dice). | PraNet-V2 "needs a stronger pull": λ 32, selected on validation images. |
| E7 | CLM-09 / EXP-20: the starting asymmetry is created by ImageNet pretraining in Polyp-PVT; PraNet-V2 has it with random weights. | §2–3 attribute the direction to the training data (supported by EXP-32 / EXP-34) and do not mention pretraining. |
| E8 | DEC-39: 25/50/75% runs pending. | Reports their outcome (C10). |
| E9 | DEC-24: PolypGen is scored only with the owner's go-ahead. EXP-27 records the go-ahead for the λ 8 FCT. | The PraNet-V2 PolypGen number (D1) has no matching record, so whether its scoring had the go-ahead cannot be checked here. |
| E10 | DEC-20: in December tests the last 10 evaluations are primary; DEC-07: paired 95% t interval and exact permutation p. | Uses the best five-set epoch with a single last-epoch check; names neither the interval method nor the permutation p. |
| E11 | Failed pre-registered rules that the repository's 27 Dec draft reports (paper_kit README): DEC-35 rules 1 and 5, DEC-33 (index fails its reliability rule on PraNet-V2, EXP-30), DEC-36 rule 3, the PraNet-V2 flips-only control (EXP-14), the planned PraNet-V2 views test (EXP-09). | None of these is mentioned. AGENTS.md: "Report every pre-registered result, met or not." |
| E12 | state.md open decision 1 / DEC-25: paper framing still "to confirm"; paper_kit README: "The framing follows DEC-38 and the claims' safe versions". | Framing differs from both (section A). |

## F. Records that disagree with each other (bearing on the manuscript)

- BIAS_MECHANISM_1288 lists "plain flips at the same cost 8.0%". PVT_FLIPS_1288 and DEC-38 give 8.0% for plain flips at stock cost (PVT_FLIP1, 81 batches per epoch, "vanilla's"). The manuscript uses 8.0% for plain flips and 7.9% for the 3× arm (C1).
- ORIENTATION_AUDIT_1288's verdict says "five families". Its 26 Dec update says "three kinds of encoder (Res2Net, PVT, SAM2), not five independent families". The manuscript says six networks and does not use either phrase.

## Limits of this check

- It read the PDF's text layer, so figure-only values (Fig. 3 points) were not checked.
- It searched for numbers by value and by arm name. A record stored under an unexpected name or unit could be missed.
- It did not open the BACFR repository, the server, or unpushed logs. state.md lists `WDNET_VANILLA_s1` and `PVT_VANILLA_3X_FLIP16_s*` logs as finished but not pushed.
