# Feature flip gap on the existing checkpoints (Step 1 of the feature-level check)

`feature_flip_gap.py` (c6dc104d7), run on your machine on 1 Dec 2026 (59901aed6): 200 training images (fixed draw), size 352, vanilla, views alone and FCT, seeds 1-6, Polyp-PVT and PraNet-V2. Inference only.

For each backbone stage and flip it compares the upright features with the flipped view's features flipped back, against two floors from a copy whose conv kernels are mirror-averaged (exactly flip-equivariant except for the strided sampling grids):

- **gap**: mean 1 − cosine per cell, each channel matched to itself (what a cosine pull would minimise);
- **map gap**: share of the upright features' variance that no affine channel map from the flipped-back features predicts (cross-validated over two halves of the images), on stages 2 and 3.

The reading was fixed in the script header before any trained checkpoint was measured. On the views-alone runs, stage 2 or 3 has room for a flip if gap ≥ 2 × floor **and** map gap ≥ 2 × map floor. NO-GO on a network if no candidate stage has room.

## Verdict: GO on both networks; clear on Polyp-PVT, marginal on PraNet-V2

| Network | Views-alone cells with room | Most room | Per seed |
|---|---|---|---|
| Polyp-PVT | stage 2 h, 2 v, 3 h, 3 v (all four) | stage 3, v: gap/floor 18.5, map 7.2 | every cell passes on 6/6 seeds (gap/floor 8.5–28, map 4.0–9.2) |
| PraNet-V2 | stage 2 v, 3 v; not h (map 1.84, 1.94) | stage 3, v: gap/floor 6.3, map 2.25 | stage 2 v 6/6 (map 2.00–2.17); stage 3 v 5/6 (1.62–2.61); h 0/6 and 1/6 |

GO means there is room for a feature pull. It does not show that a pull raises Dice; only a training test can.

## Reading

- **The views and the output consistency leave the intermediate features almost as asymmetric as vanilla.** Mean gap, views alone against vanilla, then FCT against views alone:
  - Polyp-PVT: stage 2: −4% (h) and −5% (v); stage 3: −2% and −3%. FCT then adds −1% to −6%.
  - PraNet-V2: stage 2: −7% and −4%; stage 3: −19% and −9%. FCT then adds −1% to +1%.
  - The outputs become flip-consistent (the output flip gap falls by about a third), but stages 2 and 3 barely move. The flip consistency is produced after these stages. This matches the argument that labels constrain outputs, not representations (Wang et al., NeurIPS 2022), here measured directly. It holds for the output-level consistency term too.
- **Polyp-PVT has large room.** Stage 2 has gap 0.51–0.54 against floors 0.045–0.060, and stage 3 has 0.30 against 0.016–0.021. About 53–57% of the variance at stage 2 and 3 is not predictable through any channel map, against 7–13% for the floor.
- **PraNet-V2's room is smaller and rests on the vertical flip.** The cosine ratios are 4–6, but a channel map already explains most of the horizontal mismatch. Its floors are also higher (map floor 0.22–0.33), so its ratios are more sensitive to how the floor is estimated.
- **Caveats:**
  - The floor comes from mirror-averaged trained kernels, which keep the trained BatchNorm and LayerNorm statistics. If those statistics no longer suit the averaged kernels, the floor is distorted. That matters for PraNet-V2's borderline ratios, not for Polyp-PVT's.
  - Part of the asymmetry may be absolute-position information, which zero padding gives these backbones. A pull would remove it at the pulled stage. That may suppress position shortcuts (the hypothesis in the novelty report) or lose useful information; the training test decides.

## What follows

The pre-specified configuration for a training test (Step 2 of the novelty report) is stage 3 on both networks: the most room, and the vertical flip leads on both. Its settings:
- alignment one cell over for Polyp-PVT and the same cell for PraNet-V2, as measured;
- a cosine distance toward the detached upright features of the same step;
- λ set from training signals only.

The primary comparison is the existing views-alone runs, six paired seeds per network, pooled over the twelve pairs. A manipulation check requires the stage-3 feature gap to fall.

## Official output: Polyp-PVT (`evidence/runs/feature_flip_gap_pvt.txt`)

```
FEATURE FLIP GAP, mean (sd) over seeds; ratio = gap / floor (null copy, same alignment)
arm               flip stage align  gap             floor            ratio  map gap         map floor        ratio
PVT_VANILLA       h    1        -1  0.5020 (0.0201) 0.1274 (0.0106)   3.94         -               -           nan
PVT_VANILLA       h    2        -1  0.5663 (0.0235) 0.0701 (0.0030)   8.08  0.5957 (0.0693) 0.1508 (0.0314)   3.95
PVT_VANILLA       h    3        -1  0.3022 (0.0609) 0.0223 (0.0042)  13.53  0.6108 (0.0442) 0.0993 (0.0241)   6.15
PVT_VANILLA       h    4        -1  0.2563 (0.0268) 0.0070 (0.0021)  36.59         -               -           nan
PVT_VANILLA       v    1        -1  0.4826 (0.0189) 0.1053 (0.0081)   4.58         -               -           nan
PVT_VANILLA       v    2        -1  0.5365 (0.0216) 0.0539 (0.0036)   9.95  0.5821 (0.0745) 0.1259 (0.0261)   4.62
PVT_VANILLA       v    3        -1  0.3086 (0.0555) 0.0161 (0.0020)  19.15  0.5848 (0.0460) 0.0751 (0.0154)   7.79
PVT_VANILLA       v    4        -1  0.2463 (0.0174) 0.0056 (0.0010)  44.32         -               -           nan
S3                h    1        -1  0.5003 (0.0163) 0.1231 (0.0061)   4.06         -               -           nan
S3                h    2        -1  0.5445 (0.0134) 0.0595 (0.0034)   9.15  0.5703 (0.0310) 0.1287 (0.0145)   4.43
S3                h    3        -1  0.2952 (0.0666) 0.0207 (0.0031)  14.28  0.5722 (0.0366) 0.0968 (0.0089)   5.91
S3                h    4        -1  0.2758 (0.0602) 0.0065 (0.0014)  42.76         -               -           nan
S3                v    1        -1  0.4750 (0.0161) 0.1002 (0.0056)   4.74         -               -           nan
S3                v    2        -1  0.5073 (0.0146) 0.0450 (0.0036)  11.26  0.5449 (0.0340) 0.1036 (0.0130)   5.26
S3                v    3        -1  0.3001 (0.0702) 0.0162 (0.0029)  18.47  0.5269 (0.0444) 0.0730 (0.0102)   7.22
S3                v    4        -1  0.2685 (0.0723) 0.0085 (0.0044)  31.54         -               -           nan
S3LMUP            h    1        -1  0.4965 (0.0153) 0.1219 (0.0069)   4.07         -               -           nan
S3LMUP            h    2        -1  0.5379 (0.0181) 0.0603 (0.0053)   8.92  0.5554 (0.0562) 0.1334 (0.0239)   4.16
S3LMUP            h    3        -1  0.2787 (0.0620) 0.0220 (0.0024)  12.67  0.5518 (0.0254) 0.0952 (0.0094)   5.79
S3LMUP            h    4        -1  0.2644 (0.0817) 0.0069 (0.0013)  38.46         -               -           nan
S3LMUP            v    1        -1  0.4704 (0.0174) 0.0995 (0.0082)   4.73         -               -           nan
S3LMUP            v    2        -1  0.5023 (0.0170) 0.0444 (0.0040)  11.30  0.5328 (0.0597) 0.1053 (0.0203)   5.06
S3LMUP            v    3        -1  0.2840 (0.0668) 0.0162 (0.0021)  17.54  0.4988 (0.0451) 0.0703 (0.0068)   7.09
S3LMUP            v    4        -1  0.2528 (0.0779) 0.0106 (0.0073)  23.95         -               -           nan

READING (pre-specified: views-alone arm S3, stages 2 and 3, room if gap/floor >= 2 and map gap/floor >= 2)
  stage 2 flip h: gap/floor 9.15, map gap/floor 4.43 (n = 6) -> ROOM   [gap of PVT_VANILLA 0.5663; S3LMUP 0.5379]
  stage 2 flip v: gap/floor 11.26, map gap/floor 5.26 (n = 6) -> ROOM   [gap of PVT_VANILLA 0.5365; S3LMUP 0.5023]
  stage 3 flip h: gap/floor 14.28, map gap/floor 5.91 (n = 6) -> ROOM   [gap of PVT_VANILLA 0.3022; S3LMUP 0.2787]
  stage 3 flip v: gap/floor 18.47, map gap/floor 7.22 (n = 6) -> ROOM   [gap of PVT_VANILLA 0.3086; S3LMUP 0.2840]
VERDICT polyppvt: GO. Most room at stage 3, flip v (gap/floor 18.47). There is room for a pull; whether a pull raises Dice is the training test's question.
```

## Official output: PraNet-V2 (`evidence/runs/feature_flip_gap_pranetv2.txt`)

```
FEATURE FLIP GAP, mean (sd) over seeds; ratio = gap / floor (null copy, same alignment)
arm               flip stage align  gap             floor            ratio  map gap         map floor        ratio
PRANETV2_VANILLA  h    1        -1  0.3356 (0.0033) 0.0859 (0.0036)   3.91         -               -           nan
PRANETV2_VANILLA  h    2        -1  0.3983 (0.0075) 0.0914 (0.0065)   4.36  0.6533 (0.0128) 0.3413 (0.0172)   1.91
PRANETV2_VANILLA  h    3        +0  0.3359 (0.0128) 0.0621 (0.0107)   5.41  0.5439 (0.0209) 0.2338 (0.0233)   2.33
PRANETV2_VANILLA  h    4        +0  0.1502 (0.0180) 0.0168 (0.0060)   8.94         -               -           nan
PRANETV2_VANILLA  v    1        -1  0.3261 (0.0037) 0.0869 (0.0024)   3.75         -               -           nan
PRANETV2_VANILLA  v    2        -1  0.4053 (0.0054) 0.0869 (0.0051)   4.66  0.6171 (0.0175) 0.2877 (0.0089)   2.15
PRANETV2_VANILLA  v    3        +0  0.4159 (0.0079) 0.0546 (0.0045)   7.61  0.5567 (0.0319) 0.2010 (0.0134)   2.77
PRANETV2_VANILLA  v    4        +0  0.1365 (0.0159) 0.0148 (0.0071)   9.21         -               -           nan
PRANETV2_S3       h    1        -1  0.3302 (0.0043) 0.0821 (0.0021)   4.02         -               -           nan
PRANETV2_S3       h    2        -1  0.3718 (0.0130) 0.0887 (0.0066)   4.19  0.6128 (0.0318) 0.3328 (0.0145)   1.84
PRANETV2_S3       h    3        +0  0.2719 (0.0248) 0.0599 (0.0089)   4.54  0.4654 (0.0472) 0.2405 (0.0251)   1.94
PRANETV2_S3       h    4        +0  0.1263 (0.0276) 0.0167 (0.0104)   7.56         -               -           nan
PRANETV2_S3       v    1        -1  0.3219 (0.0046) 0.0817 (0.0050)   3.94         -               -           nan
PRANETV2_S3       v    2        -1  0.3873 (0.0112) 0.0832 (0.0037)   4.66  0.5789 (0.0317) 0.2739 (0.0070)   2.11
PRANETV2_S3       v    3        +0  0.3802 (0.0135) 0.0599 (0.0047)   6.34  0.5026 (0.0356) 0.2231 (0.0416)   2.25
PRANETV2_S3       v    4        +0  0.1274 (0.0309) 0.0204 (0.0068)   6.23         -               -           nan
PRANETV2_S3LMUP   h    1        -1  0.3311 (0.0025) 0.0814 (0.0021)   4.07         -               -           nan
PRANETV2_S3LMUP   h    2        -1  0.3746 (0.0107) 0.0868 (0.0068)   4.32  0.6149 (0.0260) 0.3330 (0.0141)   1.85
PRANETV2_S3LMUP   h    3        +0  0.2700 (0.0163) 0.0557 (0.0078)   4.84  0.4612 (0.0309) 0.2347 (0.0360)   1.96
PRANETV2_S3LMUP   h    4        +0  0.1401 (0.0211) 0.0152 (0.0091)   9.22         -               -           nan
PRANETV2_S3LMUP   v    1        -1  0.3243 (0.0019) 0.0780 (0.0056)   4.16         -               -           nan
PRANETV2_S3LMUP   v    2        -1  0.3867 (0.0086) 0.0793 (0.0056)   4.88  0.5774 (0.0345) 0.2666 (0.0212)   2.17
PRANETV2_S3LMUP   v    3        +0  0.3815 (0.0117) 0.0519 (0.0086)   7.34  0.4987 (0.0381) 0.1953 (0.0399)   2.55
PRANETV2_S3LMUP   v    4        +0  0.1346 (0.0233) 0.0107 (0.0035)  12.52         -               -           nan

READING (pre-specified: views-alone arm PRANETV2_S3, stages 2 and 3, room if gap/floor >= 2 and map gap/floor >= 2)
  stage 2 flip h: gap/floor 4.19, map gap/floor 1.84 (n = 6) -> a channel map explains it   [gap of PRANETV2_VANILLA 0.3983; PRANETV2_S3LMUP 0.3746]
  stage 2 flip v: gap/floor 4.66, map gap/floor 2.11 (n = 6) -> ROOM   [gap of PRANETV2_VANILLA 0.4053; PRANETV2_S3LMUP 0.3867]
  stage 3 flip h: gap/floor 4.54, map gap/floor 1.94 (n = 6) -> a channel map explains it   [gap of PRANETV2_VANILLA 0.3359; PRANETV2_S3LMUP 0.2700]
  stage 3 flip v: gap/floor 6.34, map gap/floor 2.25 (n = 6) -> ROOM   [gap of PRANETV2_VANILLA 0.4159; PRANETV2_S3LMUP 0.3815]
VERDICT pranetv2: GO. Most room at stage 3, flip v (gap/floor 6.34). There is room for a pull; whether a pull raises Dice is the training test's question.
```
