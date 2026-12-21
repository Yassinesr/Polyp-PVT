# PolypGen for the unweighted FCT (DEC-31)

PolypGen's six centres, scored with your go-ahead (21 Dec), for the unweighted consistency at λ 8: Polyp-PVT `S3FUP_L80` and PraNet-V2 `PRANETV2_S3FUP_L80`. Checkpoints: best five-set epoch (PolypGen never used to pick). `run_polypgen.sh` then `seed_summary.py --pooled`, output pasted 21 Dec (`polypgen_unw.txt` on the server).

```
difference = S3FUP_L80 - PVT_VANILLA
set       PVT_VANILLA mean+-SD S3FUP_L80 mean+-SD     diff              95% CI p paired  p perm   seeds won
PG-C1        0.8665+-0.0042    0.8811+-0.0077  +0.0146 [ +0.0058, +0.0234]    0.008   0.002        6/6
PG-C2        0.8460+-0.0047    0.8385+-0.0059  -0.0075 [ -0.0150, -0.0000]    0.050   0.048        1/6
PG-C3        0.8993+-0.0024    0.9054+-0.0031  +0.0061 [ +0.0009, +0.0113]    0.029   0.011        5/6
PG-C4        0.6833+-0.0099    0.6836+-0.0114  +0.0003 [ -0.0183, +0.0190]    0.965   0.935        3/6
PG-C5        0.6571+-0.0165    0.6730+-0.0082  +0.0159 [ -0.0038, +0.0357]    0.093   0.052        5/6
PG-C6        0.8288+-0.0029    0.8409+-0.0043  +0.0121 [ +0.0054, +0.0187]    0.005   0.002        6/6
pooled       0.8214+-0.0018    0.8276+-0.0041  +0.0062 [ +0.0020, +0.0104]    0.013   0.011        6/6

difference = PRANETV2_S3FUP_L80 - PRANETV2_VANILLA
PG-C1        0.7902+-0.0112    0.8292+-0.0141  +0.0390 [ +0.0243, +0.0537]    0.001   0.002        6/6
PG-C2        0.7807+-0.0236    0.8010+-0.0218  +0.0203 [ -0.0082, +0.0487]    0.127   0.156        5/6
PG-C3        0.8678+-0.0084    0.8845+-0.0055  +0.0168 [ +0.0044, +0.0291]    0.018   0.004        5/6
PG-C4        0.5775+-0.0393    0.6281+-0.0304  +0.0505 [ -0.0011, +0.1021]    0.053   0.030        5/6
PG-C5        0.5896+-0.0190    0.5999+-0.0272  +0.0103 [ -0.0212, +0.0418]    0.439   0.470        3/6
PG-C6        0.7814+-0.0144    0.8159+-0.0167  +0.0345 [ +0.0100, +0.0589]    0.015   0.004        6/6
pooled       0.7616+-0.0137    0.7866+-0.0112  +0.0250 [ +0.0052, +0.0447]    0.023   0.006        6/6

difference = S3FUP_L80 - S3LMUP (unweighted minus weighted), pooled
pooled       0.8300+-0.0035    0.8276+-0.0041  -0.0024 [ -0.0059, +0.0011]    0.141   0.301        1/6
difference = PRANETV2_S3FUP_L80 - PRANETV2_S3LMUP, pooled
pooled       0.7851+-0.0044    0.7866+-0.0112  +0.0014 [ -0.0126, +0.0154]    0.807   0.803        5/6
```

## Verdict

"At PolypGen's six unseen centres the unweighted FCT beats vanilla on every seed of both networks: Polyp-PVT +0.0062 [+0.0020, +0.0104] pooled (6/6), PraNet-V2 +0.0250 [+0.0052, +0.0447] (6/6). It is level with the weighted FCT (Polyp-PVT -0.0024, 1/6; PraNet-V2 +0.0014, 5/6). Polyp-PVT loses centre C2 (-0.0075, 1/6)."
