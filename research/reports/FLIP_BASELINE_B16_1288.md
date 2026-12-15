# Rotation-and-flip baseline at FCT's batch: PVT_VANILLA_3X_FLIP16, seeds 1-6

Vanilla Polyp-PVT with the stock orientation augmentation (`--orientation_aug 1`: random rotation within ±90°, then horizontal and vertical flips, each p = 0.5), trained with FCT's batch and precision. It removes the one recipe difference of [FLIP_BASELINE_1288](FLIP_BASELINE_1288.md), which ran at batch 8 without AMP.

Recipe, from the logs (`evidence/logs/logs_PVT_VANILLA_3X_FLIP16_s1..6.txt`): batch 16, AMP on, 352 px, multi-scale, drop path 0.1, AdamW lr 1e-4 constant, 298 epochs (297 run), scored every 3rd epoch (99 evaluations, as many as FCT), best five-set epoch kept. Launched by hand on GPU 0 (no launcher stage); every seed finished.

## Training-script five-set scores (best epoch)

These are `Train_noaug.py`'s own per-epoch five-set means at the kept epoch (the `best_five_set` column of [runs.tsv](../artifacts/runs.tsv)), not the official `eval_dice.py` numbers of the paper's tables. The official numbers are below.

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

## Official scores (eval_dice through seed_summary.py, pasted 15 Dec)

```
meanDic per run             Kvasir ClinicDB  ColonDB  CVC-300     ETIS     mean
PVT_VANILLA_3X_FLIP16_s1    0.9093   0.9330   0.7936   0.8855   0.7999   0.8643
PVT_VANILLA_3X_FLIP16_s2    0.9092   0.9279   0.7848   0.8723   0.8144   0.8617
PVT_VANILLA_3X_FLIP16_s3    0.9153   0.9389   0.7745   0.8807   0.8021   0.8623
PVT_VANILLA_3X_FLIP16_s4    0.9237   0.9371   0.8022   0.8767   0.7911   0.8662
PVT_VANILLA_3X_FLIP16_s5    0.9180   0.9257   0.7896   0.8927   0.8120   0.8676
PVT_VANILLA_3X_FLIP16_s6    0.9181   0.9356   0.7797   0.8815   0.8170   0.8664

difference = S3LMUP - PVT_VANILLA_3X_FLIP16 with the same seed
set       PVT_VANILLA_3X_FLIP16 mean+-SD   S3LMUP mean+-SD     diff              95% CI p paired  p perm   seeds won
Kvasir       0.9156+-0.0056    0.9250+-0.0041  +0.0094 [ +0.0018, +0.0169]    0.024   0.011        5/6
ClinicDB     0.9330+-0.0053    0.9336+-0.0023  +0.0006 [ -0.0055, +0.0066]    0.824   0.814        3/6
ColonDB      0.7874+-0.0099    0.8043+-0.0060  +0.0168 [ +0.0061, +0.0276]    0.010   0.009        6/6
CVC-300      0.8816+-0.0070    0.8885+-0.0110  +0.0069 [ -0.0057, +0.0195]    0.220   0.216        5/6
ETIS         0.8061+-0.0100    0.8026+-0.0065  -0.0035 [ -0.0096, +0.0026]    0.205   0.483        1/6
mean         0.8647+-0.0024    0.8708+-0.0032  +0.0060 [ +0.0017, +0.0104]    0.017   0.009        6/6

difference = PVT_VANILLA_3X_FLIP16 - PVT_VANILLA with the same seed
set       PVT_VANILLA mean+-SD PVT_VANILLA_3X_FLIP16 mean+-SD     diff              95% CI p paired  p perm   seeds won
Kvasir       0.9194+-0.0059    0.9156+-0.0056  -0.0037 [ -0.0090, +0.0015]    0.126   0.273        1/6
ClinicDB     0.9317+-0.0064    0.9330+-0.0053  +0.0013 [ -0.0101, +0.0127]    0.778   0.690        4/6
ColonDB      0.8028+-0.0068    0.7874+-0.0099  -0.0153 [ -0.0320, +0.0014]    0.065   0.015        1/6
CVC-300      0.8879+-0.0086    0.8816+-0.0070  -0.0063 [ -0.0158, +0.0033]    0.152   0.197        2/6
ETIS         0.7861+-0.0029    0.8061+-0.0100  +0.0200 [ +0.0088, +0.0311]    0.006   0.002        6/6
mean         0.8656+-0.0017    0.8647+-0.0024  -0.0008 [ -0.0029, +0.0012]    0.355   0.491        2/6
```

Flip gap (`flip_gap.py`, test-set mean of the left-right and upside-down mask change): 0.0663, 0.0658, 0.0685, 0.0740, 0.0725, 0.0692; mean 0.0694 (6.9%).

## Verdict

"At FCT's batch and precision, rotation-and-flip augmentation does not beat vanilla on the five-set mean (-0.0008 [-0.0029, +0.0012], 2/6 seeds): it gains on ETIS (+0.0200, 6/6) and loses on ColonDB, Kvasir and CVC-300. FCT beats it on the five-set mean by +0.0060 [+0.0017, +0.0104] (p 0.017, permutation 0.009, 6/6 seeds), on Kvasir and ColonDB; on ETIS the augmentation is ahead of FCT by 0.0035 (1/6, interval includes 0). Its masks change less under a flip than FCT's (6.9% vs 7.5%)."
