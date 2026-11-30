# PraNet-V2 with the flipped views alone on the 1288 split: PRANETV2_S3, seeds 1-6

PraNet-V2 trained on FCT's three views (upright, horizontal flip, vertical flip), each supervised at weight 1/3, with no consistency term (λ = 0). Everything else is the recipe of PraNet-V2's FCT runs, PRANETV2_S3LMUP (`run_pranetv2_views.sh`):

```
--multiscale 1 --drop_path 0.1 --amp 1 --train_path ./dataset/TrainDataset/ --seed N
--host pranetv2 --host_root ../PraNet-V2/binary_seg --optimizer Adam --batchsize 8 --epoch 30
--orientation_aug 0 --fct 1 --fct_sup 1 --fct_all_scales 1 --fct_loss bce --fct_sync_rng 1 --fct_weight 0 --val_path ""
```

**Planned test**, fixed on 30 Nov before the runs (header of `run_pranetv2_views.sh`, ede876b9f, and STORY.md): FCT minus views alone on PraNet-V2, seeds 1-6 paired, five-set mean. If its 95% interval is above 0, the paper claims that the consistency adds Dice on PraNet-V2. The result is reported either way.

## Checks

- **The six logs** (`logs_PRANETV2_S3_s1-6.txt`, 75f4f4727) all state the same setup:
  - PraNet-V2 at ca08522, 1288 training images;
  - orientation augmentation off, multi-scale on;
  - batch 8, Adam at a constant 1e-4;
  - "flipped views supervised True, consistency bce x 0.000" and "consistency OFF: this is the supervised-flips control".
- **Selection.** Each run trained 29 epochs and ends with "=== training finished". In every epoch the printed mean is the mean of the five test sets, and each "best" line is the running maximum of that mean. So the checkpoints are selected on the five-set test mean, as for every other arm. Final best five-set means: 0.8256, 0.8295, 0.8186, 0.8274, 0.8211, 0.8143.
- **Reference runs unchanged.** The summary's vanilla and FCT per-run scores are identical to those recorded from `seeds_pranetv2.out`.
- **Recomputation.** Recomputed from the per-run table, every interval agrees to within rounding.

## Results

meanDic from `eval_dice.py` through `seed_summary.py`, seeds 1-6, paired by seed. The full output is at the end of this file.

| Comparison | Five-set mean | p (t / perm) | Seeds won | ETIS |
|---|---|---|---|---|
| Views alone − vanilla | +0.0150 [+0.0086, +0.0214] | 0.002 / 0.006 | 6/6 | +0.0348 [+0.0104, +0.0592], 6/6 |
| **FCT − views alone (the planned test)** | **+0.0018 [−0.0032, +0.0067]** | 0.402 / 0.610 | 4/6 | +0.0013 [−0.0252, +0.0278], 2/6 |
| FCT − vanilla (`seeds_pranetv2.out`) | +0.0168 [+0.0069, +0.0267] | 0.007 / 0.004 | 6/6 | +0.0361 [+0.0023, +0.0699], 5/6 |

## Reading

- **The planned test is not met.** FCT minus views alone is +0.0018 [−0.0032, +0.0067] on the five-set mean (p 0.402, permutation p 0.610, 4/6 seeds). The interval includes 0, so the paper does not claim that the consistency adds Dice on PraNet-V2. No test set's interval excludes 0; on ETIS the difference is +0.0013, 2/6 seeds.
- **The flipped views carry most of FCT's gain.** Views alone gain +0.0150 over vanilla on all six seeds, about 90% of FCT's +0.0168. Like FCT, they gain on ETIS (+0.0348, 6/6) and ColonDB (+0.0297, 5/6).
- **Polyp-PVT shows the same.** There FCT minus views alone is +0.0016 [−0.0030, +0.0062], 3/6 (DISSECTION_1288.md), and the views carry about 70% of FCT's gain (+0.0037 of +0.0052). Pooling the two networks' twelve seed pairs, which was not planned, gives +0.0017 [−0.0011, +0.0044].
- **Nor does the consistency lower the flip gap beyond the views.** These figures are computed here from `flip_gap.tsv` (five-set mean, paired by seed).
  - Means: vanilla 15.59% ± 1.11, views alone 10.08% ± 0.56, FCT 10.25% ± 0.50.
  - Views alone minus vanilla: −5.51 points [−7.06, −3.95], lower on 6/6 seeds.
  - FCT minus views alone: +0.17 points [−0.54, +0.87], with FCT lower on only 1/6 seeds.
  - On Polyp-PVT, FCT minus views alone is −0.33 points, not significant (tracker, Analyses A4).
- **The gain is no steadier with the consistency.** On Polyp-PVT, adding the label-directed consistency to the views (S3RELUP, without lag-or-margin) narrowed the interval over vanilla from [−0.01, +0.74] to [+0.10, +0.57] points. On PraNet-V2, FCT's interval over vanilla, [+0.69, +2.67] points, is wider than the views alone's, [+0.86, +2.14]. PraNet-V2 has no S3RELUP run.
- **The flip-augmentation result belongs to the views.** On Polyp-PVT the views alone also beat the rotation-and-flip baseline: +0.0047 [+0.0010, +0.0085], 5/6 seeds (tracker, Results_5sets R33). That figure is recomputed from the per-run scores; no seed_summary output exists for it yet, and the baseline's logs are not checked yet (FLIP_BASELINE_1288.md). FCT beats the same baseline by +0.0063 [+0.0011, +0.0115] (FLIP_BASELINE_1288.md).
- **What is left for the consistency term.** On both networks it changes neither Dice nor the flip gap measurably beyond the views. Its evidence is the gradient agreement (tracker, Analyses A5).
- **PolypGen comes next, as a secondary read.** `run_polypgen.sh` scores these runs on the six PolypGen centres. That result is reported whatever it shows, and it cannot overturn the five-set result.

## Official output (`pranetv2_views_summary.txt`, 75f4f4727)

```
=== PRANETV2_S3 (views alone) vs PRANETV2_VANILLA

meanDic per run             Kvasir ClinicDB  ColonDB  CVC-300     ETIS     mean
PRANETV2_VANILLA_s1         0.8901   0.9162   0.7176   0.8909   0.6566   0.8143
PRANETV2_VANILLA_s2         0.8790   0.9000   0.7013   0.8881   0.6945   0.8126
PRANETV2_VANILLA_s3         0.8541   0.8856   0.7212   0.8221   0.6885   0.7943
PRANETV2_VANILLA_s4         0.8810   0.9043   0.6974   0.8883   0.6529   0.8048
PRANETV2_VANILLA_s5         0.8758   0.9017   0.7003   0.9043   0.6703   0.8105
PRANETV2_VANILLA_s6         0.8966   0.8804   0.6567   0.8700   0.6616   0.7931
PRANETV2_S3_s1              0.8867   0.8990   0.7086   0.8996   0.7155   0.8219
PRANETV2_S3_s2              0.8982   0.8964   0.7378   0.8862   0.7130   0.8263
PRANETV2_S3_s3              0.8778   0.8824   0.7349   0.8912   0.6976   0.8168
PRANETV2_S3_s4              0.9099   0.9114   0.7244   0.8687   0.7065   0.8242
PRANETV2_S3_s5              0.8726   0.8684   0.7549   0.8737   0.7251   0.8189
PRANETV2_S3_s6              0.9004   0.9015   0.7119   0.8674   0.6753   0.8113

seeds [1, 2, 3, 4, 5, 6] (n = 6); difference = PRANETV2_S3 - PRANETV2_VANILLA with the same seed
set       PRANETV2_VANILLA mean+-SD PRANETV2_S3 mean+-SD     diff              95% CI p paired  p perm   seeds won  improved?
Kvasir       0.8794+-0.0146    0.8909+-0.0143  +0.0115 [ -0.0034, +0.0264]    0.104   0.201        4/6  no
ClinicDB     0.8980+-0.0130    0.8932+-0.0153  -0.0048 [ -0.0246, +0.0150]    0.558   0.556        2/6  no
ColonDB      0.6991+-0.0230    0.7287+-0.0174  +0.0297 [ +0.0036, +0.0557]    0.033   0.022        5/6  yes
CVC-300      0.8773+-0.0292    0.8812+-0.0132  +0.0039 [ -0.0327, +0.0405]    0.796   0.846        2/6  no
ETIS         0.6707+-0.0172    0.7055+-0.0174  +0.0348 [ +0.0104, +0.0592]    0.015   0.011        6/6  yes
mean         0.8049+-0.0093    0.8199+-0.0054  +0.0150 [ +0.0086, +0.0214]    0.002   0.006        6/6  yes

your goal (all 5 sets won, one by >= 0.001):
  seed 1: won 2/5
  seed 2: won 3/5
  seed 3: won 4/5
  seed 4: won 4/5
  seed 5: won 2/5
  seed 6: won 4/5
  seed means: won 4/5
=== PRANETV2_S3LMUP (FCT) vs PRANETV2_S3 (views alone): the planned test

meanDic per run             Kvasir ClinicDB  ColonDB  CVC-300     ETIS     mean
PRANETV2_S3_s1              0.8867   0.8990   0.7086   0.8996   0.7155   0.8219
PRANETV2_S3_s2              0.8982   0.8964   0.7378   0.8862   0.7130   0.8263
PRANETV2_S3_s3              0.8778   0.8824   0.7349   0.8912   0.6976   0.8168
PRANETV2_S3_s4              0.9099   0.9114   0.7244   0.8687   0.7065   0.8242
PRANETV2_S3_s5              0.8726   0.8684   0.7549   0.8737   0.7251   0.8189
PRANETV2_S3_s6              0.9004   0.9015   0.7119   0.8674   0.6753   0.8113
PRANETV2_S3LMUP_s1          0.8967   0.9038   0.7205   0.8966   0.7137   0.8263
PRANETV2_S3LMUP_s2          0.8925   0.8914   0.7381   0.8946   0.6919   0.8217
PRANETV2_S3LMUP_s3          0.8939   0.9024   0.7438   0.8762   0.6976   0.8228
PRANETV2_S3LMUP_s4          0.9073   0.9109   0.7263   0.8702   0.7373   0.8304
PRANETV2_S3LMUP_s5          0.8939   0.8897   0.7367   0.8626   0.6951   0.8156
PRANETV2_S3LMUP_s6          0.8938   0.8917   0.7098   0.8656   0.7053   0.8132

seeds [1, 2, 3, 4, 5, 6] (n = 6); difference = PRANETV2_S3LMUP - PRANETV2_S3 with the same seed
set       PRANETV2_S3 mean+-SD PRANETV2_S3LMUP mean+-SD     diff              95% CI p paired  p perm   seeds won  improved?
Kvasir       0.8909+-0.0143    0.8963+-0.0055  +0.0054 [ -0.0072, +0.0180]    0.319   0.407        3/6  no
ClinicDB     0.8932+-0.0153    0.8983+-0.0086  +0.0051 [ -0.0084, +0.0187]    0.375   0.500        3/6  no
ColonDB      0.7287+-0.0174    0.7292+-0.0127  +0.0004 [ -0.0107, +0.0115]    0.922   0.952        4/6  no
CVC-300      0.8812+-0.0132    0.8776+-0.0147  -0.0035 [ -0.0124, +0.0054]    0.358   0.680        2/6  no
ETIS         0.7055+-0.0174    0.7068+-0.0169  +0.0013 [ -0.0252, +0.0278]    0.903   0.905        2/6  no
mean         0.8199+-0.0054    0.8217+-0.0064  +0.0018 [ -0.0032, +0.0067]    0.402   0.610        4/6  no

your goal (all 5 sets won, one by >= 0.001):
  seed 1: won 3/5
  seed 2: won 2/5
  seed 3: won 3/5
  seed 4: won 3/5
  seed 5: won 2/5
  seed 6: won 1/5
  seed means: won 4/5
```
