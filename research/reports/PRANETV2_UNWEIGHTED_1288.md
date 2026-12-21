# PraNet-V2 with the unweighted consistency (DEC-31)

`PRANETV2_S3FUP_L80_s1-6`: PraNet-V2 (Res2Net-50) with its own loss and recipe (Adam 1e-4, batch 8, 30 epochs), the three supervised views and the unweighted flip-back consistency (`--fct_weit 0 --fct_up 1`) at λ = 8, the λ that [DEC-30](../decisions/DEC-30.md) gave on Polyp-PVT (not tuned here). Best five-set epoch. Logs: `evidence/logs/logs_PRANETV2_S3FUP_L80_s*.txt`; launcher `run_1288.sh pranetv2_s3fup`.

## Training-script five-set scores (best epoch)

`Train_noaug.py`'s own five-set means at the kept epoch ([runs.tsv](../artifacts/runs.tsv)), not the official `eval_dice.py` numbers, which follow.

```
arm                   s1     s2     s3     s4     s5     s6     mean
PRANETV2_VANILLA      0.8172 0.8157 0.7948 0.8081 0.8127 0.7960 0.8074
PRANETV2_S3LMUP       0.8294 0.8240 0.8247 0.8335 0.8185 0.8162 0.8244   (weighted FCT)
PRANETV2_S3FUP_L80    0.8367 0.8176 0.8223 0.8294 0.8325 0.8199 0.8264   (unweighted, λ 8)

paired by seed (mean, 95% t interval, seeds won)
PRANETV2_S3FUP_L80 - PRANETV2_VANILLA  +0.0190 [+0.0097, +0.0283]  6/6
PRANETV2_S3FUP_L80 - PRANETV2_S3LMUP   +0.0020 [-0.0061, +0.0102]  3/6
PRANETV2_S3LMUP    - PRANETV2_VANILLA  +0.0170 [+0.0068, +0.0272]  6/6
```

Mask change under a flip (`flip_gap.py`, test mean, six seeds): vanilla 15.6%, weighted FCT 10.2%, unweighted λ 8 9.8%.

## Official scores (eval_dice through seed_summary.py, pasted 21 Dec; five-set mean rows)

```
difference = PRANETV2_S3FUP_L80 - PRANETV2_VANILLA with the same seed
mean         0.8049+-0.0093    0.8245+-0.0063  +0.0196 [ +0.0124, +0.0268]    0.001   0.002        6/6  yes
difference = PRANETV2_S3FUP_L80 - PRANETV2_S3LMUP with the same seed
mean         0.8217+-0.0064    0.8245+-0.0063  +0.0028 [ -0.0045, +0.0101]    0.370   0.463        3/6  no
```

Per set, PRANETV2_S3FUP_L80 - PRANETV2_VANILLA (pasted 21 Dec):

```
set       VANILLA mean+-SD   S3FUP_L80 mean+-SD  diff              95% CI p paired  p perm   seeds won
Kvasir       0.8794+-0.0146    0.8924+-0.0113  +0.0130 [ +0.0020, +0.0240]    0.029   0.121        5/6
ClinicDB     0.8980+-0.0130    0.9072+-0.0107  +0.0092 [ -0.0021, +0.0205]    0.091   0.216        4/6
ColonDB      0.6991+-0.0230    0.7323+-0.0193  +0.0332 [ +0.0017, +0.0647]    0.042   0.013        5/6
CVC-300      0.8773+-0.0292    0.8766+-0.0135  -0.0007 [ -0.0283, +0.0269]    0.950   0.983        1/6
ETIS         0.6707+-0.0172    0.7139+-0.0297  +0.0432 [ +0.0094, +0.0770]    0.022   0.006        5/6
mean         0.8049+-0.0093    0.8245+-0.0063  +0.0196 [ +0.0124, +0.0268]    0.001   0.002        6/6
```

## Verdict

"The unweighted consistency at λ 8, transferred from Polyp-PVT, beats PraNet-V2 vanilla on every seed: 0.8245 against 0.8049, +0.0196 [+0.0124, +0.0268] (p 0.001, permutation 0.002, 6/6). It is level with the weighted FCT (+0.0028 [-0.0045, +0.0101], 3/6). Its masks change 9.8% under a flip, against 15.6% for vanilla."
