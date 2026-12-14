# Origin of the flip asymmetry: random-weight and vanilla controls (14 Dec 2026)

`feature_flip_gap.py --imagenet --random 3` (300b41cb0), run on the server on 14 Dec with the script fetched from main as `feature_flip_gap_ctrl.py`. Same 200 training images at 352 as EXP-11. Inference only. Raw output: `evidence/runs/feature_controls_pvt.txt`, `evidence/runs/feature_controls_pranetv2.txt`, `evidence/runs/feature_controls.tsv` (e59d80dcc).

**Why.** EXP-11 showed that the untouched ImageNet backbone already carries most of the trained networks' middle-stage flip asymmetry. Two questions were left open: is the asymmetry in the ImageNet *weights* or in the *architecture* (padding, patch embeddings), and is it present in the *vanilla* networks, not only the three-views ones?

**Rules, fixed in the script header before either control was measured** (stage 3, each flip, excess = map gap − map floor):

- Vanilla share = excess(ImageNet) / excess(vanilla): ≥ 0.8 inherited in vanilla; below, learned in polyp training.
- Pretraining ratio = excess(ImageNet) / excess(random weights, 3 initialisations): ≥ 2 created by pretraining; ≤ 0.8 reduced by pretraining; between, left as in random weights.
- Pretraining removed more left-right than upside-down asymmetry if ratio(h) ≤ 0.8 × ratio(v).

Random weights: every layer redrawn by its own default initialiser (none missing on either network), batch-norm statistics re-estimated on the same 200 images (12 layers on Polyp-PVT, 157 on PraNet-V2).

## Result

| Network | Flip | Random weights | ImageNet | Vanilla | Three views | Pretraining ratio | Vanilla share |
|---|---|---|---|---|---|---|---|
| Polyp-PVT (PVTv2-B2) | left-right | 0.0178 | 0.4168 | 0.5115 | 0.4755 | 23.39: created by pretraining | 0.81: inherited |
| Polyp-PVT (PVTv2-B2) | upside-down | 0.0205 | 0.4496 | 0.5098 | 0.4539 | 21.94: created by pretraining | 0.88: inherited |
| PraNet-V2 (Res2Net-50) | left-right | 0.2122 | 0.1871 | 0.3101 | 0.2249 | 0.88: left as in random weights | 0.60: learned in polyp training |
| PraNet-V2 (Res2Net-50) | upside-down | 0.2356 | 0.3183 | 0.3557 | 0.2795 | 1.35: left as in random weights | 0.89: inherited |

Control verdicts as printed: Polyp-PVT "no left-right / upside-down difference from pretraining"; PraNet-V2 "pretraining removed more of the left-right than the upside-down asymmetry" (0.88 ≤ 0.8 × 1.35).

## Reading

- **Both networks enter polyp training orientation-asymmetric, and vanilla training keeps it.** Vanilla keeps 81–89% of the starting upside-down asymmetry on both networks.
- **Polyp-PVT: the asymmetry is in the ImageNet weights.** With random weights the transformer is almost flip-symmetric (excess about 0.02); with ImageNet weights it is about 20 times larger. Random transformer features are smooth and low in contrast, so quote "about 20 times", not the exact ratio.
- **PraNet-V2: the asymmetry is the backbone's default, not an ImageNet effect.** Random CNN weights are as asymmetric as ImageNet ones. Relative to them, ImageNet training lowered the left-right excess and raised the upside-down one, which meets the pre-set rule: the mechanism for upside-down flips hurting more, on the CNN only. Vanilla polyp training adds left-right asymmetry (0.187 to 0.310).
- **These are backbone features, not output masks.** The mask-level flip gap (12.5% / 15.6%) is consistent with them but not measured from them.

**What the paper can say:** "The networks enter polyp training orientation-asymmetric: for the transformer the asymmetry comes from ImageNet pretraining; for the CNN it is the backbone's default, with ImageNet training removing part of the left-right but not the upside-down asymmetry. Training without flips does not correct it." Not "the bias comes from ImageNet" for both networks.

This narrows CLM-09.
