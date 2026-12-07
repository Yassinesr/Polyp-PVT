# Lag-or-margin factor sweep: a = 0.5, 1.0, 1.5 (s3lmup itself is a = 2.0), seeds 1-6

Trained on the re-annotated TrainDataset (1288); best epoch selected on the five-set test mean. meanDic from eval_dice.py. Published rows are not comparable.

## Five standard test sets

### S3LMUP_A05 − PVT_VANILLA
```
set       PVT_VANILLA mean+-SD S3LMUP_A05 mean+-SD     diff              95% CI p paired  p perm   seeds won  improved?
Kvasir       0.9194+-0.0059    0.9240+-0.0050  +0.0046 [ -0.0055, +0.0147]    0.294   0.180        3/6  no
ClinicDB     0.9317+-0.0064    0.9287+-0.0031  -0.0030 [ -0.0081, +0.0021]    0.192   0.320        1/6  no
ColonDB      0.8028+-0.0068    0.8061+-0.0062  +0.0033 [ -0.0026, +0.0093]    0.211   0.387        5/6  no
CVC-300      0.8879+-0.0086    0.8872+-0.0061  -0.0007 [ -0.0121, +0.0108]    0.886   0.887        2/6  no
ETIS         0.7861+-0.0029    0.8076+-0.0081  +0.0215 [ +0.0137, +0.0292]    0.001   0.002        6/6  yes
mean         0.8656+-0.0017    0.8707+-0.0023  +0.0051 [ +0.0030, +0.0073]    0.002   0.002        6/6  yes
```

### S3LMUP_A05 − S3LMUP
```
