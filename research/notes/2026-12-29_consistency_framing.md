---
type: note
description: "The author's new framing (augmentation shows orientations, consistency ties them): prior work in polyp segmentation, and what the existing runs support."
---

# Framing under discussion: augmentation is not enough, consistency is

**Author's idea (29 Dec 2026).** An ideal model gives the same mask for every orientation of an image. Flip augmentation adds diversity but never tells the model that two orientations must agree. FCT shows them in parallel and enforces the agreement. The orientation index measures how far a model is from the ideal.

## Prior work found

- Segmentation Consistency Training (IEEE ISM 2022, arXiv 2205.15428): fully supervised polyp segmentation; consistency instead of augmentation, reported better than augmentation. One augmented copy, no orientation index, compute not matched (its own limitation).
- ScribblePolyp (arXiv 2311.05122): says the opposite for full supervision: transformation consistency "is guaranteed by the same augmentation strategy of both images and labels". Our index contradicts this on unseen images.
- MEPVA (arXiv 2612.39286, 23 Dec 2026): polyps; "static augmentation ... treats each manual mask as an isolated supervision event"; ties shifted and degraded frames. No flips or rotations.
- MARIO (ISBI 2025): 90-degree rotation consistency for point labels. Consisaug (MLMI 2023): flip consistency for polyp detection.
- Ghyselinck et al. (arXiv 2412.09182): rotation-equivariant U-Nets, Kvasir-SEG among the data sets with arbitrary orientation.
- Not found: an index of orientation agreement for polyp networks, or a compute-matched test of flips against flips with consistency.

## What the existing runs say (index, five-set mean, six seeds; difference from FCT over seeds)

```
Polyp-PVT                                      PraNet-V2
vanilla               12.47                    vanilla            15.59
plain flips 1x         8.03  +1.78 [1.23,2.32]  plain flips 1x    11.42  +1.58 [0.82,2.35]
three views            7.79  +1.54 [0.80,2.28]  three views       10.08  +0.24 [-0.66,1.14]
flips + rotation 3x    6.94  +0.69 [0.07,1.30]  plain flips 3x     9.77  -0.07 [-1.14,1.01]
consistency, l 0.5     7.56  +1.30 [1.14,1.47]
               l 1     7.44  +1.19 [0.36,2.02]
               l 2     6.63  +0.38 [-0.15,0.90]
               l 4     6.73  +0.48 [-0.08,1.04]
               l 8     6.25  (FCT)              l 8 (FCT)          9.84
```

Supported on Polyp-PVT. Not on PraNet-V2, where three times the flips reach FCT's index. Index on training images: plain flips 1.2% (Polyp-PVT), against 8.0% on test images.

Missing: plain flips at 3x on Polyp-PVT, more than 3x on either network, and a stronger pull on PraNet-V2 (l = 8 was carried over from Polyp-PVT).
