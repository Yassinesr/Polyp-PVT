# Rotation-and-flip baseline at FCT's batch: PVT_VANILLA_3X_FLIP16, seeds 1-6

Vanilla Polyp-PVT with the stock orientation augmentation (`--orientation_aug 1`: random rotation within ±90°, then horizontal and vertical flips, each p = 0.5), trained with FCT's batch and precision. It removes the one recipe difference of [FLIP_BASELINE_1288](FLIP_BASELINE_1288.md), which ran at batch 8 without AMP.

Recipe, from the logs (`evidence/logs/logs_PVT_VANILLA_3X_FLIP16_s1..6.txt`): batch 16, AMP on, 352 px, multi-scale, drop path 0.1, AdamW lr 1e-4 constant, 298 epochs (297 run), scored every 3rd epoch (99 evaluations, as many as FCT), best five-set epoch kept. Launched by hand on GPU 0 (no launcher stage); every seed finished.

## Training-script five-set scores (best epoch)

These are `Train_noaug.py`'s own per-epoch five-set means at the kept epoch (the `best_five_set` column of [runs.tsv](../artifacts/runs.tsv)), not the official `eval_dice.py` numbers of the paper's tables. The official numbers come from `seed_summary.py` on the maps and are added here when scored.

```
arm                     s1     s2     s3     s4     s5     s6     mean   sd
PVT_VANILLA            0.8664 0.8689 0.8660 0.8700 0.8692 0.8696 0.8683 0.0017
PVT_VANILLA_3X_FLIP    0.8698 0.8695 0.8645 0.8665 0.8672 0.8660 0.8673 0.0021   (batch 8, 299 evaluations)
PVT_VANILLA_3X_FLIP16  0.8670 0.8643 0.8651 0.8690 0.8700 0.8692 0.8674 0.0024   (batch 16)
S3 (three views)       0.8719 0.8741 0.8733 0.8729 0.8664 0.8736 0.8720 0.0029
S3LMUP (FCT)           0.8681 0.8736 0.8778 0.8724 0.8751 0.8744 0.8736 0.0032

paired by seed (mean, sd, seeds won)
S3LMUP - PVT_VANILLA_3X_FLIP16   +0.0061  0.0042  6/6   (+0.0011 +0.0093 +0.0127 +0.0034 +0.0051 +0.0052)
S3LMUP - PVT_VANILLA_3X_FLIP     +0.0063  0.0050  5/6
PVT_VANILLA_3X_FLIP16 - PVT_VANILLA  -0.0009  0.0020  2/6
```

## Verdict

"At FCT's batch and precision, rotation-and-flip augmentation still does not beat vanilla (-0.0009, 2/6 seeds), and FCT beats it on every seed (+0.0061, 6/6), on the training script's five-set scores; the official numbers are pending."
