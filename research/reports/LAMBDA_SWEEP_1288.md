# Sweep of FCT's consistency weight λ on Polyp-PVT (1288 split), seeds 1-6

Runs from `run_lambda.sh`: `S3LMUP_L025` (λ = 0.25), `S3LMUP_L10` (λ = 1) and `S3LMUP_L20` (λ = 2). Each was trained like the reference runs `S3LMUP_s1-6` (λ = 0.5), with only `--fct_weight` changed and `--grad_diag 50` kept. Every arm selects its checkpoint on the five-set test mean (tracker D15).

The 18 logs come from 92a99ba86 (7 runs) and 648a0a32f (11 runs). Each one finished 99 epochs, shows its intended λ (lag-or-margin, a = 2), and selected on the five-set test mean in every epoch. In every epoch the printed `mean:` is the average of the five test sets, and the final best is their maximum.

meanDic is from `eval_dice.py` through `seed_summary.py` (`bash run_lambda.sh summary`), seeds 1-6, paired by seed. In the summary, the per-run scores of `PVT_VANILLA_s1-6` and `S3LMUP_s1-6` are identical to those recorded in DISSECTION_1288.md and COMPUTE_CONTROL_1288.md, and every block matches a recomputation from its per-run table to within rounding.

## Results

The λ = 0.5 row is the recorded FCT result (DISSECTION_1288.md).

| λ | Arm | Five-set mean | vs PVT_VANILLA, five-set | vs λ = 0.5, five-set | vs PVT_VANILLA, ETIS | vs λ = 0.5, ETIS |
|---|---|---|---|---|---|---|
| 0.25 | `S3LMUP_L025` | 0.8699 ± 0.0027 | +0.0043 [+0.0017, +0.0070], p 0.008, perm 0.011, 6/6 | -0.0009 [-0.0040, +0.0023], p 0.505, perm 0.617, 2/6 | +0.0188 [+0.0037, +0.0339], p 0.024, perm 0.002, 6/6 | +0.0023 [-0.0078, +0.0123], p 0.585, perm 0.697, 3/6 |
| 0.5 | `S3LMUP` | 0.8708 ± 0.0032 | +0.0052 [+0.0015, +0.0090], p 0.016, perm 0.011, 6/6 | – | +0.0165 [+0.0088, +0.0242], p 0.003, perm 0.002, 6/6 | – |
| 1 | `S3LMUP_L10` | 0.8715 ± 0.0043 | +0.0059 [+0.0013, +0.0105], p 0.022, perm 0.002, 6/6 | +0.0007 [-0.0064, +0.0078], p 0.815, perm 0.758, 3/6 | +0.0222 [+0.0123, +0.0322], p 0.002, perm 0.002, 6/6 | +0.0058 [-0.0078, +0.0193], p 0.324, perm 0.258, 4/6 |
| 2 | `S3LMUP_L20` | 0.8696 ± 0.0039 | +0.0040 [-0.0006, +0.0086], p 0.075, perm 0.052, 4/6 | -0.0012 [-0.0071, +0.0047], p 0.623, perm 0.561, 3/6 | +0.0197 [+0.0135, +0.0259], p 0.000, perm 0.002, 6/6 | +0.0032 [-0.0068, +0.0133], p 0.448, perm 0.448, 4/6 |

## Reading

- **FCT is not sensitive to λ over an eightfold range.** From λ = 0.25 to λ = 2, the five-set gain over vanilla stays between +0.0040 and +0.0059.
  - The interval is above 0 for λ = 0.25, 0.5 and 1, each on 6/6 seeds.
  - For λ = 2 it reaches 0 (p 0.075, permutation p 0.052, 4/6).
- **No λ differs from λ = 0.5:** p ≥ 0.5 on the five-set mean, ≥ 0.3 on ETIS.
- **ETIS improves for every λ:** +0.0165 to +0.0222, with the interval above 0 and 6/6 seeds each.
- **What the paper can say:** λ = 0.5 was set in a pilot and kept on every network. The sweep shows the gains hold from λ = 0.25 to 1 and fade only slightly at λ = 2.

## History

The first push of this sweep (92a99ba86) had 11 runs whose checkpoint was kept on the validation set. At that time, the server's `Train_noaug.py` defaulted to validation selection. Those 11 runs were rerun with `--val_path ""` (648a0a32f): L025_s3/s5/s6, L10_s2/s3/s5/s6 and L20_s2/s3/s5/s6.

The superseded logs and summary remain in 92a99ba86. Their `flip_gap.tsv` rows were dropped, so each λ run has one row, for its five-set checkpoint. The analysis of the superseded runs is in 6cf49d44a.

## Official output (`evidence/runs/lambda_summary.txt`, 648a0a32f)

```
=== S3LMUP_L025 (lambda 0.25) vs PVT_VANILLA

meanDic per run             Kvasir ClinicDB  ColonDB  CVC-300     ETIS     mean
PVT_VANILLA_s1              0.9204   0.9327   0.7941   0.8847   0.7860   0.8636
PVT_VANILLA_s2              0.9100   0.9397   0.8078   0.8900   0.7831   0.8661
PVT_VANILLA_s3              0.9238   0.9215   0.8103   0.8733   0.7871   0.8632
PVT_VANILLA_s4              0.9270   0.9347   0.7990   0.8886   0.7869   0.8672
PVT_VANILLA_s5              0.9185   0.9345   0.7974   0.8991   0.7829   0.8665
PVT_VANILLA_s6              0.9164   0.9271   0.8079   0.8915   0.7908   0.8667
S3LMUP_L025_s1              0.9293   0.9137   0.8011   0.8912   0.7936   0.8658
S3LMUP_L025_s2              0.9254   0.9325   0.8116   0.8838   0.8180   0.8743
S3LMUP_L025_s3              0.9220   0.9354   0.8049   0.8913   0.7955   0.8698
S3LMUP_L025_s4              0.9246   0.9365   0.8075   0.8862   0.7927   0.8695
S3LMUP_L025_s5              0.9232   0.9290   0.7932   0.8799   0.8209   0.8692
S3LMUP_L025_s6              0.9282   0.9300   0.8024   0.8850   0.8088   0.8709

seeds [1, 2, 3, 4, 5, 6] (n = 6); difference = S3LMUP_L025 - PVT_VANILLA with the same seed
set       PVT_VANILLA mean+-SD S3LMUP_L025 mean+-SD     diff              95% CI p paired  p perm   seeds won  improved?
Kvasir       0.9194+-0.0059    0.9254+-0.0028  +0.0061 [ -0.0016, +0.0137]    0.096   0.043        4/6  no
ClinicDB     0.9317+-0.0064    0.9295+-0.0083  -0.0022 [ -0.0139, +0.0095]    0.649   0.626        3/6  no
ColonDB      0.8028+-0.0068    0.8035+-0.0063  +0.0007 [ -0.0061, +0.0076]    0.801   0.851        3/6  no
CVC-300      0.8879+-0.0086    0.8862+-0.0044  -0.0016 [ -0.0150, +0.0117]    0.766   0.710        2/6  no
ETIS         0.7861+-0.0029    0.8049+-0.0127  +0.0188 [ +0.0037, +0.0339]    0.024   0.002        6/6  yes
mean         0.8656+-0.0017    0.8699+-0.0027  +0.0043 [ +0.0017, +0.0070]    0.008   0.011        6/6  yes

your goal (all 5 sets won, one by >= 0.001):
  seed 1: won 4/5
  seed 2: won 3/5
  seed 3: won 3/5
  seed 4: won 3/5
  seed 5: won 2/5
  seed 6: won 3/5
  seed means: won 3/5
=== S3LMUP_L025 (lambda 0.25) vs S3LMUP (lambda 0.5)

meanDic per run             Kvasir ClinicDB  ColonDB  CVC-300     ETIS     mean
S3LMUP_s1                   0.9202   0.9350   0.8043   0.8697   0.7976   0.8653
S3LMUP_s2                   0.9270   0.9325   0.7988   0.8827   0.8128   0.8708
S3LMUP_s3                   0.9279   0.9369   0.8101   0.8991   0.8011   0.8750
S3LMUP_s4                   0.9208   0.9309   0.8127   0.8884   0.7957   0.8697
S3LMUP_s5                   0.9302   0.9347   0.7985   0.8969   0.8008   0.8722
S3LMUP_s6                   0.9237   0.9314   0.8012   0.8940   0.8077   0.8716
S3LMUP_L025_s1              0.9293   0.9137   0.8011   0.8912   0.7936   0.8658
S3LMUP_L025_s2              0.9254   0.9325   0.8116   0.8838   0.8180   0.8743
S3LMUP_L025_s3              0.9220   0.9354   0.8049   0.8913   0.7955   0.8698
S3LMUP_L025_s4              0.9246   0.9365   0.8075   0.8862   0.7927   0.8695
S3LMUP_L025_s5              0.9232   0.9290   0.7932   0.8799   0.8209   0.8692
S3LMUP_L025_s6              0.9282   0.9300   0.8024   0.8850   0.8088   0.8709

seeds [1, 2, 3, 4, 5, 6] (n = 6); difference = S3LMUP_L025 - S3LMUP with the same seed
set         S3LMUP mean+-SD S3LMUP_L025 mean+-SD     diff              95% CI p paired  p perm   seeds won  improved?
Kvasir       0.9250+-0.0041    0.9254+-0.0028  +0.0005 [ -0.0063, +0.0072]    0.869   0.827        3/6  no
ClinicDB     0.9336+-0.0023    0.9295+-0.0083  -0.0041 [ -0.0137, +0.0056]    0.328   0.301        1/6  no
ColonDB      0.8043+-0.0060    0.8035+-0.0063  -0.0008 [ -0.0083, +0.0067]    0.793   0.823        2/6  no
CVC-300      0.8885+-0.0110    0.8862+-0.0044  -0.0022 [ -0.0161, +0.0116]    0.696   0.667        2/6  no
ETIS         0.8026+-0.0065    0.8049+-0.0127  +0.0023 [ -0.0078, +0.0123]    0.585   0.697        3/6  no
mean         0.8708+-0.0032    0.8699+-0.0027  -0.0009 [ -0.0040, +0.0023]    0.505   0.617        2/6  no

your goal (all 5 sets won, one by >= 0.001):
  seed 1: won 2/5
  seed 2: won 3/5
  seed 3: won 0/5
  seed 4: won 2/5
  seed 5: won 1/5
  seed 6: won 3/5
  seed means: won 2/5
=== S3LMUP_L10 (lambda 1.0) vs PVT_VANILLA

meanDic per run             Kvasir ClinicDB  ColonDB  CVC-300     ETIS     mean
PVT_VANILLA_s1              0.9204   0.9327   0.7941   0.8847   0.7860   0.8636
PVT_VANILLA_s2              0.9100   0.9397   0.8078   0.8900   0.7831   0.8661
PVT_VANILLA_s3              0.9238   0.9215   0.8103   0.8733   0.7871   0.8632
PVT_VANILLA_s4              0.9270   0.9347   0.7990   0.8886   0.7869   0.8672
PVT_VANILLA_s5              0.9185   0.9345   0.7974   0.8991   0.7829   0.8665
PVT_VANILLA_s6              0.9164   0.9271   0.8079   0.8915   0.7908   0.8667
S3LMUP_L10_s1               0.9297   0.9320   0.8089   0.8893   0.8159   0.8752
S3LMUP_L10_s2               0.9248   0.9298   0.8038   0.8772   0.8011   0.8673
S3LMUP_L10_s3               0.9262   0.9313   0.7977   0.8917   0.7920   0.8678
S3LMUP_L10_s4               0.9162   0.9348   0.8185   0.8928   0.8115   0.8748
S3LMUP_L10_s5               0.9242   0.9332   0.7910   0.8773   0.8115   0.8674
S3LMUP_L10_s6               0.9155   0.9378   0.8114   0.8985   0.8182   0.8763

seeds [1, 2, 3, 4, 5, 6] (n = 6); difference = S3LMUP_L10 - PVT_VANILLA with the same seed
set       PVT_VANILLA mean+-SD S3LMUP_L10 mean+-SD     diff              95% CI p paired  p perm   seeds won  improved?
Kvasir       0.9194+-0.0059    0.9228+-0.0057  +0.0034 [ -0.0059, +0.0127]    0.389   0.331        4/6  no
ClinicDB     0.9317+-0.0064    0.9331+-0.0028  +0.0014 [ -0.0067, +0.0095]    0.666   0.634        3/6  no
ColonDB      0.8028+-0.0068    0.8052+-0.0099  +0.0025 [ -0.0107, +0.0157]    0.651   0.619        3/6  no
CVC-300      0.8879+-0.0086    0.8878+-0.0087  -0.0001 [ -0.0154, +0.0153]    0.992   0.994        4/6  no
ETIS         0.7861+-0.0029    0.8084+-0.0099  +0.0222 [ +0.0123, +0.0322]    0.002   0.002        6/6  yes
mean         0.8656+-0.0017    0.8715+-0.0043  +0.0059 [ +0.0013, +0.0105]    0.022   0.002        6/6  yes

your goal (all 5 sets won, one by >= 0.001):
  seed 1: won 4/5
  seed 2: won 2/5
  seed 3: won 4/5
  seed 4: won 4/5
  seed 5: won 2/5
  seed 6: won 4/5
  seed means: won 4/5
=== S3LMUP_L10 (lambda 1.0) vs S3LMUP (lambda 0.5)

meanDic per run             Kvasir ClinicDB  ColonDB  CVC-300     ETIS     mean
S3LMUP_s1                   0.9202   0.9350   0.8043   0.8697   0.7976   0.8653
S3LMUP_s2                   0.9270   0.9325   0.7988   0.8827   0.8128   0.8708
S3LMUP_s3                   0.9279   0.9369   0.8101   0.8991   0.8011   0.8750
S3LMUP_s4                   0.9208   0.9309   0.8127   0.8884   0.7957   0.8697
S3LMUP_s5                   0.9302   0.9347   0.7985   0.8969   0.8008   0.8722
S3LMUP_s6                   0.9237   0.9314   0.8012   0.8940   0.8077   0.8716
S3LMUP_L10_s1               0.9297   0.9320   0.8089   0.8893   0.8159   0.8752
S3LMUP_L10_s2               0.9248   0.9298   0.8038   0.8772   0.8011   0.8673
S3LMUP_L10_s3               0.9262   0.9313   0.7977   0.8917   0.7920   0.8678
S3LMUP_L10_s4               0.9162   0.9348   0.8185   0.8928   0.8115   0.8748
S3LMUP_L10_s5               0.9242   0.9332   0.7910   0.8773   0.8115   0.8674
S3LMUP_L10_s6               0.9155   0.9378   0.8114   0.8985   0.8182   0.8763

seeds [1, 2, 3, 4, 5, 6] (n = 6); difference = S3LMUP_L10 - S3LMUP with the same seed
set         S3LMUP mean+-SD S3LMUP_L10 mean+-SD     diff              95% CI p paired  p perm   seeds won  improved?
Kvasir       0.9250+-0.0041    0.9228+-0.0057  -0.0022 [ -0.0088, +0.0043]    0.421   0.442        1/6  no
ClinicDB     0.9336+-0.0023    0.9331+-0.0028  -0.0004 [ -0.0052, +0.0044]    0.829   0.788        2/6  no
ColonDB      0.8043+-0.0060    0.8052+-0.0099  +0.0010 [ -0.0083, +0.0102]    0.800   0.844        4/6  no
CVC-300      0.8885+-0.0110    0.8878+-0.0087  -0.0007 [ -0.0147, +0.0133]    0.908   0.909        3/6  no
ETIS         0.8026+-0.0065    0.8084+-0.0099  +0.0058 [ -0.0078, +0.0193]    0.324   0.258        4/6  no
mean         0.8708+-0.0032    0.8715+-0.0043  +0.0007 [ -0.0064, +0.0078]    0.815   0.758        3/6  no

your goal (all 5 sets won, one by >= 0.001):
  seed 1: won 4/5
  seed 2: won 1/5
  seed 3: won 0/5
  seed 4: won 4/5
  seed 5: won 1/5
  seed 6: won 4/5
  seed means: won 2/5
=== S3LMUP_L20 (lambda 2.0) vs PVT_VANILLA

meanDic per run             Kvasir ClinicDB  ColonDB  CVC-300     ETIS     mean
PVT_VANILLA_s1              0.9204   0.9327   0.7941   0.8847   0.7860   0.8636
PVT_VANILLA_s2              0.9100   0.9397   0.8078   0.8900   0.7831   0.8661
PVT_VANILLA_s3              0.9238   0.9215   0.8103   0.8733   0.7871   0.8632
PVT_VANILLA_s4              0.9270   0.9347   0.7990   0.8886   0.7869   0.8672
PVT_VANILLA_s5              0.9185   0.9345   0.7974   0.8991   0.7829   0.8665
PVT_VANILLA_s6              0.9164   0.9271   0.8079   0.8915   0.7908   0.8667
S3LMUP_L20_s1               0.9311   0.9292   0.8051   0.8788   0.8125   0.8713
S3LMUP_L20_s2               0.9265   0.9359   0.8090   0.8905   0.8047   0.8733
S3LMUP_L20_s3               0.9207   0.9262   0.7952   0.8919   0.8075   0.8683
S3LMUP_L20_s4               0.9209   0.9283   0.8005   0.8773   0.8046   0.8663
S3LMUP_L20_s5               0.9234   0.9296   0.8001   0.8769   0.7920   0.8644
S3LMUP_L20_s6               0.9253   0.9297   0.8086   0.8918   0.8137   0.8738

seeds [1, 2, 3, 4, 5, 6] (n = 6); difference = S3LMUP_L20 - PVT_VANILLA with the same seed
set       PVT_VANILLA mean+-SD S3LMUP_L20 mean+-SD     diff              95% CI p paired  p perm   seeds won  improved?
Kvasir       0.9194+-0.0059    0.9247+-0.0039  +0.0053 [ -0.0037, +0.0143]    0.191   0.095        4/6  no
ClinicDB     0.9317+-0.0064    0.9298+-0.0033  -0.0019 [ -0.0066, +0.0028]    0.347   0.530        2/6  no
ColonDB      0.8028+-0.0068    0.8031+-0.0054  +0.0003 [ -0.0086, +0.0092]    0.929   0.924        5/6  no
CVC-300      0.8879+-0.0086    0.8845+-0.0076  -0.0033 [ -0.0178, +0.0111]    0.576   0.468        3/6  no
ETIS         0.7861+-0.0029    0.8058+-0.0078  +0.0197 [ +0.0135, +0.0259]    0.000   0.002        6/6  yes
mean         0.8656+-0.0017    0.8696+-0.0039  +0.0040 [ -0.0006, +0.0086]    0.075   0.052        4/6  no

your goal (all 5 sets won, one by >= 0.001):
  seed 1: won 3/5
  seed 2: won 4/5
  seed 3: won 3/5
  seed 4: won 2/5
  seed 5: won 3/5
  seed 6: won 5/5   GOAL MET
  seed means: won 3/5
=== S3LMUP_L20 (lambda 2.0) vs S3LMUP (lambda 0.5)

meanDic per run             Kvasir ClinicDB  ColonDB  CVC-300     ETIS     mean
S3LMUP_s1                   0.9202   0.9350   0.8043   0.8697   0.7976   0.8653
S3LMUP_s2                   0.9270   0.9325   0.7988   0.8827   0.8128   0.8708
S3LMUP_s3                   0.9279   0.9369   0.8101   0.8991   0.8011   0.8750
S3LMUP_s4                   0.9208   0.9309   0.8127   0.8884   0.7957   0.8697
S3LMUP_s5                   0.9302   0.9347   0.7985   0.8969   0.8008   0.8722
S3LMUP_s6                   0.9237   0.9314   0.8012   0.8940   0.8077   0.8716
S3LMUP_L20_s1               0.9311   0.9292   0.8051   0.8788   0.8125   0.8713
S3LMUP_L20_s2               0.9265   0.9359   0.8090   0.8905   0.8047   0.8733
S3LMUP_L20_s3               0.9207   0.9262   0.7952   0.8919   0.8075   0.8683
S3LMUP_L20_s4               0.9209   0.9283   0.8005   0.8773   0.8046   0.8663
S3LMUP_L20_s5               0.9234   0.9296   0.8001   0.8769   0.7920   0.8644
S3LMUP_L20_s6               0.9253   0.9297   0.8086   0.8918   0.8137   0.8738

seeds [1, 2, 3, 4, 5, 6] (n = 6); difference = S3LMUP_L20 - S3LMUP with the same seed
set         S3LMUP mean+-SD S3LMUP_L20 mean+-SD     diff              95% CI p paired  p perm   seeds won  improved?
Kvasir       0.9250+-0.0041    0.9247+-0.0039  -0.0003 [ -0.0073, +0.0067]    0.912   0.900        3/6  no
ClinicDB     0.9336+-0.0023    0.9298+-0.0033  -0.0038 [ -0.0087, +0.0012]    0.108   0.043        1/6  no
ColonDB      0.8043+-0.0060    0.8031+-0.0054  -0.0012 [ -0.0119, +0.0095]    0.787   0.729        4/6  no
CVC-300      0.8885+-0.0110    0.8845+-0.0076  -0.0039 [ -0.0157, +0.0078]    0.429   0.478        2/6  no
ETIS         0.8026+-0.0065    0.8058+-0.0078  +0.0032 [ -0.0068, +0.0133]    0.448   0.448        4/6  no
mean         0.8708+-0.0032    0.8696+-0.0039  -0.0012 [ -0.0071, +0.0047]    0.623   0.561        3/6  no

your goal (all 5 sets won, one by >= 0.001):
  seed 1: won 4/5
  seed 2: won 3/5
  seed 3: won 1/5
  seed 4: won 2/5
  seed 5: won 1/5
  seed 6: won 3/5
  seed means: won 1/5
```
