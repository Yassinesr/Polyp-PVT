# Origin of the feature flip asymmetry, and the position probe (feature pull cancelled)

`feature_flip_gap.py --imagenet` (4bab094c7), run on your machine (25475cc3d) on the same 200 training images at 352. It measured the untouched ImageNet backbone of each network (no checkpoint loaded, arm IMAGENET) beside the six views-alone checkpoints (S3, PRANETV2_S3). Inference only.

The rules were fixed in the script header on 1 Dec 2026, 13:40 UTC, before anything was measured (tracker D17, A9):

- **Kill rule.** Non-remappable excess = map gap − map floor. On Polyp-PVT at stage 3, inherited share = excess of the ImageNet backbone / excess of the views-alone runs. The feature pull is cancelled if the share is ≥ 0.8 for both flips. PraNet-V2 uses the same rule, vertical flip only.
- **Position rule.** A position mechanism may be claimed only if, on the views-alone runs at stage 3, a linear probe predicts a cell's signed position from the flip residual with cross-validated R² ≥ 0.25 and ≥ 2 × the null copy's.

## Verdict: the feature pull is cancelled on both networks

| Network | Stage 3 inherited share (rule) | Verdict | Position (stage 3) |
|---|---|---|---|
| Polyp-PVT | h 0.88, v 0.99 | CANCEL | h: residual R² 0.705 vs null 0.448; v: 0.691 vs 0.507 → no claim |
| PraNet-V2 | v 1.14 (h 0.83, context) | CANCEL | v: 0.717 vs null 0.374 (2 × = 0.748) → no claim |

At stage 2 (context) the shares are 1.01 and 1.05 on Polyp-PVT and 0.77 and 0.71 on PraNet-V2.

## Reading

- **The middle-stage flip asymmetry is inherited from ImageNet pretraining.**
  - The untouched backbones already carry 83–114% of the views-alone runs' non-remappable mismatch at stage 3, and 71–105% at stage 2.
  - Training on the flipped views leaves it about as it was. On PraNet-V2 it even shrinks a little at stage 3, vertical flip: 0.318 to 0.280.
  - Together with the first check (research/reports/FEATURE_FLIP_GAP_1288.md): the views make the outputs flip-consistent (the output flip gap falls by about a third) while stages 2–3 keep the asymmetry the backbone came with. The flip consistency is formed after those stages.
- **Both flips are affected, not only the vertical one.** The hypothesis was that ImageNet's horizontal-flip augmentation would leave the horizontal mismatch channel-remappable. That holds only partly:
  - On the ImageNet Res2Net, the stage-3 horizontal excess (0.187) is smaller than the vertical one (0.318).
  - On PVT-v2 the two are close: 0.417 and 0.450.
- **Absolute position is already in the features, from pretraining on.** A linear probe reads a cell's signed position from the stage-3 features with R² 0.50–0.64 (views alone) and 0.63–0.79 (ImageNet). The flip residual is read even better (0.64–0.85), but so is the residual of the flip-symmetric null copy (0.37–0.53).
  - Signed position appears in a residual whenever a position code (for example distance to the border) meets the one-pixel grid offset that remains after alignment.
  - So the probe cannot separate a learned position shortcut from that artefact at the pre-set bar. The rule says: no position claim.
- **What this means.**
  - A feature-level flip pull would mostly rewrite pretrained ImageNet structure from 1288 polyp images. That was not its rationale, and fine-tuning in that way is known to cost out-of-distribution robustness.
  - Following D17, it is not built.
  - The finding itself is reportable: flip consistency forms after the middle stages, and the middle-stage asymmetry is inherited, not learned.

## Official output: Polyp-PVT (`evidence/runs/feature_origin_pvt.txt`)

```
FEATURE FLIP GAP, mean (sd) over seeds; ratio = gap / floor (null copy, same alignment)
arm               flip stage align  gap             floor            ratio  map gap         map floor        ratio
IMAGENET          h    1        -1  0.4005 (0.0000) 0.0889 (0.0000)   4.50         -               -           nan
IMAGENET          h    2        -1  0.3993 (0.0000) 0.0369 (0.0000)  10.83  0.6269 (0.0000) 0.1799 (0.0000)   3.48
IMAGENET          h    3        -1  0.1971 (0.0000) 0.0266 (0.0000)   7.41  0.5895 (0.0000) 0.1727 (0.0000)   3.41
IMAGENET          h    4        -1  0.3398 (0.0000) 0.0187 (0.0000)  18.19         -               -           nan
IMAGENET          v    1        -1  0.3723 (0.0000) 0.0731 (0.0000)   5.09         -               -           nan
IMAGENET          v    2        -1  0.3829 (0.0000) 0.0308 (0.0000)  12.45  0.6141 (0.0000) 0.1520 (0.0000)   4.04
IMAGENET          v    3        -1  0.2279 (0.0000) 0.0219 (0.0000)  10.41  0.5858 (0.0000) 0.1362 (0.0000)   4.30
IMAGENET          v    4        -1  0.4014 (0.0000) 0.0158 (0.0000)  25.33         -               -           nan
S3                h    1        -1  0.5003 (0.0163) 0.1231 (0.0061)   4.06         -               -           nan
S3                h    2        -1  0.5445 (0.0134) 0.0595 (0.0034)   9.15  0.5703 (0.0310) 0.1287 (0.0145)   4.43
S3                h    3        -1  0.2952 (0.0666) 0.0207 (0.0031)  14.28  0.5722 (0.0366) 0.0968 (0.0089)   5.91
S3                h    4        -1  0.2758 (0.0602) 0.0065 (0.0014)  42.76         -               -           nan
S3                v    1        -1  0.4750 (0.0161) 0.1002 (0.0056)   4.74         -               -           nan
S3                v    2        -1  0.5073 (0.0146) 0.0450 (0.0036)  11.26  0.5449 (0.0340) 0.1036 (0.0130)   5.26
S3                v    3        -1  0.3001 (0.0702) 0.0162 (0.0029)  18.47  0.5269 (0.0444) 0.0730 (0.0102)   7.22
S3                v    4        -1  0.2685 (0.0723) 0.0085 (0.0044)  31.54         -               -           nan

POSITION PROBE, cross-validated R^2 of a cell's signed position along the flipped axis, mean over seeds
arm               flip stage  features  residual  null res
IMAGENET          h    2         0.227     0.311     0.131
IMAGENET          h    3         0.650     0.746     0.373
IMAGENET          v    2         0.230     0.318     0.115
IMAGENET          v    3         0.691     0.768     0.427
S3                h    2         0.228     0.382     0.183
S3                h    3         0.560     0.705     0.448
S3                v    2         0.211     0.340     0.140
S3                v    3         0.574     0.691     0.507

READING (pre-specified: views-alone arm S3, stages 2 and 3, room if gap/floor >= 2 and map gap/floor >= 2)
  stage 2 flip h: gap/floor 9.15, map gap/floor 4.43 (n = 6) -> ROOM   [gap of IMAGENET 0.3993]
  stage 2 flip v: gap/floor 11.26, map gap/floor 5.26 (n = 6) -> ROOM   [gap of IMAGENET 0.3829]
  stage 3 flip h: gap/floor 14.28, map gap/floor 5.91 (n = 6) -> ROOM   [gap of IMAGENET 0.1971]
  stage 3 flip v: gap/floor 18.47, map gap/floor 7.22 (n = 6) -> ROOM   [gap of IMAGENET 0.2279]
VERDICT polyppvt: GO. Most room at stage 3, flip v (gap/floor 18.47). There is room for a pull; whether a pull raises Dice is the training test's question.

POSITION READING (pre-specified: views-alone arm, stage 3, signed position claimed only if residual R^2 >= 0.25 and >= 2 x the null copy's)
  flip h: residual R^2 0.705, null copy 0.448, features 0.560 -> no position claim
  flip v: residual R^2 0.691, null copy 0.507, features 0.574 -> no position claim

ORIGIN (pre-specified kill rule: stage 3, flips h and v; inherited share = excess of the ImageNet backbone / excess of S3, excess = map gap - map floor; cancel if >= 0.8)
  stage 2 flip h: excess ImageNet 0.4470, views alone 0.4416; inherited share 1.01 -> context
  stage 2 flip v: excess ImageNet 0.4621, views alone 0.4412; inherited share 1.05 -> context
  stage 3 flip h: excess ImageNet 0.4168, views alone 0.4755; inherited share 0.88 -> inherited
  stage 3 flip v: excess ImageNet 0.4496, views alone 0.4539; inherited share 0.99 -> inherited
ORIGIN VERDICT polyppvt: CANCEL the feature pull: the asymmetry it would remove is mostly inherited from ImageNet pretraining.
```

## Official output: PraNet-V2 (`evidence/runs/feature_origin_pranetv2.txt`)

```
FEATURE FLIP GAP, mean (sd) over seeds; ratio = gap / floor (null copy, same alignment)
arm               flip stage align  gap             floor            ratio  map gap         map floor        ratio
IMAGENET          h    1        -1  0.2632 (0.0000) 0.0563 (0.0000)   4.67         -               -           nan
IMAGENET          h    2        -1  0.2730 (0.0000) 0.0691 (0.0000)   3.95  0.5060 (0.0000) 0.2892 (0.0000)   1.75
IMAGENET          h    3        +0  0.1601 (0.0000) 0.0444 (0.0000)   3.60  0.3740 (0.0000) 0.1869 (0.0000)   2.00
IMAGENET          h    4        +0  0.1702 (0.0000) 0.0624 (0.0000)   2.73         -               -           nan
IMAGENET          v    1        -1  0.2557 (0.0000) 0.0525 (0.0000)   4.87         -               -           nan
IMAGENET          v    2        -1  0.3091 (0.0000) 0.0600 (0.0000)   5.15  0.4841 (0.0000) 0.2669 (0.0000)   1.81
IMAGENET          v    3        +0  0.3124 (0.0000) 0.0406 (0.0000)   7.70  0.5014 (0.0000) 0.1831 (0.0000)   2.74
IMAGENET          v    4        +0  0.3016 (0.0000) 0.0646 (0.0000)   4.67         -               -           nan
PRANETV2_S3       h    1        -1  0.3302 (0.0043) 0.0821 (0.0021)   4.02         -               -           nan
PRANETV2_S3       h    2        -1  0.3718 (0.0130) 0.0887 (0.0066)   4.19  0.6128 (0.0318) 0.3328 (0.0145)   1.84
PRANETV2_S3       h    3        +0  0.2719 (0.0248) 0.0599 (0.0089)   4.54  0.4654 (0.0472) 0.2405 (0.0251)   1.94
PRANETV2_S3       h    4        +0  0.1263 (0.0276) 0.0167 (0.0104)   7.56         -               -           nan
PRANETV2_S3       v    1        -1  0.3219 (0.0046) 0.0817 (0.0050)   3.94         -               -           nan
PRANETV2_S3       v    2        -1  0.3873 (0.0112) 0.0832 (0.0037)   4.66  0.5789 (0.0317) 0.2739 (0.0070)   2.11
PRANETV2_S3       v    3        +0  0.3802 (0.0135) 0.0599 (0.0047)   6.34  0.5026 (0.0356) 0.2231 (0.0416)   2.25
PRANETV2_S3       v    4        +0  0.1274 (0.0309) 0.0204 (0.0068)   6.23         -               -           nan

POSITION PROBE, cross-validated R^2 of a cell's signed position along the flipped axis, mean over seeds
arm               flip stage  features  residual  null res
IMAGENET          h    2         0.331     0.418     0.348
IMAGENET          h    3         0.627     0.702     0.530
IMAGENET          v    2         0.362     0.433     0.270
IMAGENET          v    3         0.793     0.849     0.475
PRANETV2_S3       h    2         0.276     0.388     0.275
PRANETV2_S3       h    3         0.500     0.639     0.470
PRANETV2_S3       v    2         0.282     0.346     0.217
PRANETV2_S3       v    3         0.639     0.717     0.374

READING (pre-specified: views-alone arm PRANETV2_S3, stages 2 and 3, room if gap/floor >= 2 and map gap/floor >= 2)
  stage 2 flip h: gap/floor 4.19, map gap/floor 1.84 (n = 6) -> a channel map explains it   [gap of IMAGENET 0.2730]
  stage 2 flip v: gap/floor 4.66, map gap/floor 2.11 (n = 6) -> ROOM   [gap of IMAGENET 0.3091]
  stage 3 flip h: gap/floor 4.54, map gap/floor 1.94 (n = 6) -> a channel map explains it   [gap of IMAGENET 0.1601]
  stage 3 flip v: gap/floor 6.34, map gap/floor 2.25 (n = 6) -> ROOM   [gap of IMAGENET 0.3124]
VERDICT pranetv2: GO. Most room at stage 3, flip v (gap/floor 6.34). There is room for a pull; whether a pull raises Dice is the training test's question.

POSITION READING (pre-specified: views-alone arm, stage 3, signed position claimed only if residual R^2 >= 0.25 and >= 2 x the null copy's)
  flip v: residual R^2 0.717, null copy 0.374, features 0.639 -> no position claim

ORIGIN (pre-specified kill rule: stage 3, flips v; inherited share = excess of the ImageNet backbone / excess of PRANETV2_S3, excess = map gap - map floor; cancel if >= 0.8)
  stage 2 flip h: excess ImageNet 0.2169, views alone 0.2800; inherited share 0.77 -> context
  stage 2 flip v: excess ImageNet 0.2172, views alone 0.3050; inherited share 0.71 -> context
  stage 3 flip h: excess ImageNet 0.1871, views alone 0.2249; inherited share 0.83 -> context
  stage 3 flip v: excess ImageNet 0.3183, views alone 0.2795; inherited share 1.14 -> inherited
ORIGIN VERDICT pranetv2: CANCEL the feature pull: the asymmetry it would remove is mostly inherited from ImageNet pretraining.
```
