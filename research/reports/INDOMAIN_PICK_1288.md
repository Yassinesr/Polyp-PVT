# In-domain re-pick: epochs chosen without the unseen test sets (2 Dec 2026)

`indomain_pick.py` reads the Dice that the training script logged at every epoch for the six-seed arms (vanilla, views alone, FCT) on both networks. It needs no GPU.

## Rule (fixed before the script was first run)

- **Selection:** each run keeps the epoch with the highest mean Dice on **Kvasir (100 images) and ClinicDB (62 images)**, the two test sets whose images come from the same datasets as the training images.
- **Scored:** **ColonDB, CVC-300 and ETIS**, which no training image comes from, and their unweighted mean ("unseen mean"). These three sets play no part in the pick.
- **Reference rules on the same sets:**
  - "oracle", the current rule: the epoch with the best five-set mean, which includes the three unseen sets;
  - the mean of the last 10 epochs, with no pick at all.
- **Statistics:** comparisons paired by seed: 95% t interval, exact permutation p, seeds won.
- **Status:** a reporting check, not a new test. The logged scores come from `Train_noaug.test`. Under the oracle rule they reproduce the official `eval_dice.py` gains to within 0.02 points (e.g. ETIS +1.65 vs +1.65 on Polyp-PVT, +3.63 vs +3.61 on PraNet-V2).
- **PolypGen cannot be re-picked:** only each run's best and last checkpoints were saved.

## Results (unseen mean; full tables below)

| Comparison | Network | Picked on Kvasir + ClinicDB | Oracle (current rule) | Last 10 epochs, no pick |
|---|---|---|---|---|
| FCT − vanilla | Polyp-PVT | +0.04 [−0.57, +0.64], 3/6 | +0.62 [+0.22, +1.02], 6/6 | +0.26 [−0.44, +0.96], 3/6 |
| FCT − vanilla | PraNet-V2 | +2.69 [−1.35, +6.73], 4/6 | +2.24 [+1.17, +3.31], 6/6 | +3.29 [+1.83, +4.75], 6/6 |
| Views alone − vanilla | Polyp-PVT | −0.51 [−1.69, +0.68], 2/6 | +0.66 [+0.20, +1.12], 6/6 | +0.89 [−0.07, +1.84], 5/6 |
| Views alone − vanilla | PraNet-V2 | +2.65 [−1.89, +7.19], 4/6 | +2.32 [+1.75, +2.89], 6/6 | +1.66 [+0.55, +2.78], 6/6 |
| FCT − views alone | Polyp-PVT | +0.54 [−0.67, +1.76], 4/6 | −0.04 [−0.49, +0.42], 3/6 | −0.63 [−1.74, +0.48], 2/6 |
| FCT − views alone | PraNet-V2 | +0.04 [−2.73, +2.82], 4/6 | −0.08 [−1.23, +1.07], 3/6 | +1.63 [+0.65, +2.60], 6/6 |

## Reading

- **PraNet-V2: FCT's unseen-set gain does not need test-set picking.**
  - Last 10 epochs: +3.29 [+1.83, +4.75], 6/6.
  - Picked on Kvasir + ClinicDB: about the same size, +2.69, but much less precise [−1.35, +6.73], 4/6. These 162 images pick noisily; the picked epochs scatter from 8 to 26 of 29.
- **Polyp-PVT: FCT's unseen-set gain depends on picking epochs on the test sets.**
  - Oracle: +0.62 [+0.22, +1.02], 6/6.
  - Picked on Kvasir + ClinicDB: +0.04 [−0.57, +0.64], 3/6.
  - Last 10 epochs: +0.26 [−0.44, +0.96], 3/6.
  - Only ETIS keeps a gain without a pick: last 10 epochs +1.52 [+0.11, +2.93], 4/6. Picked on Kvasir + ClinicDB, ETIS is +0.36 [−1.12, +1.83].
- **The consistency term (FCT − views alone) changes sign with the rule and the network.**
  - PraNet-V2, last 10 epochs: +1.63 [+0.65, +2.60], 6/6, p 0.008.
  - Polyp-PVT, last 10 epochs: −0.63 [−1.74, +0.48], 2/6.
  - Both are near zero under the other two rules.
  - Not planned, and in opposite directions on the two networks, so this is exploratory only and no claim is made. One possible reading: PraNet-V2's views-alone runs lose more in their late epochs (their oracle epochs fall at 3–15 of 29), and the consistency keeps the late epochs better. Picking the peak would hide that.
- **PolypGen was never used for picking, but it is not entirely free of it.** It was scored on the oracle checkpoints, which were picked on a five-set mean that includes ColonDB, CVC-300 and ETIS, three unseen-centre sets; such a pick can carry over to other unseen centres. On those checkpoints FCT gains +0.86 [+0.37, +1.34] on Polyp-PVT and +2.36 [+1.00, +3.71] on PraNet-V2. Checkpoints picked on Kvasir + ClinicDB (`--save_indomain 1`, from 2 Dec) are the clean ones.
- **For the paper:** on Polyp-PVT, the unseen-set gains on ColonDB, CVC-300 and ETIS do not survive an in-domain pick, so they should not be claimed from the oracle rule. PolypGen gives the stronger evidence, with the caveat above. On PraNet-V2 the unseen-set gain holds without any pick (last 10 epochs); with the in-domain pick it is similar in size but not significant.

## Full output (`evidence/tables/indomain_pick.txt`)

```
In-domain re-pick: epoch chosen on Kvasir + ClinicDB only; ColonDB, CVC-300, ETIS reported.
Dice points, paired by seed (seeds 1-6); 95% t interval; exact permutation p; seeds won.

== Polyp-PVT (99 epochs per run)
  PVT_VANILLA        epoch picked in-domain [72, 27, 26, 28, 14, 69]   on the five-set mean [70, 79, 52, 32, 14, 37]
  S3                 epoch picked in-domain [52, 92, 97, 24, 61, 82]   on the five-set mean [24, 41, 67, 88, 70, 25]
  S3LMUP             epoch picked in-domain [99, 78, 69, 81, 94, 77]   on the five-set mean [86, 34, 19, 21, 95, 33]
  -- picked on Kvasir + ClinicDB
     comparison                     set             diff             95% CI      p t  p perm    won
     FCT - vanilla                  ColonDB        +0.27 [ -0.61,  +1.15]    0.465   0.496    4/6
     FCT - vanilla                  CVC-300        -0.52 [ -1.91,  +0.88]    0.383   0.474    2/6
     FCT - vanilla                  ETIS           +0.36 [ -1.12,  +1.83]    0.564   0.574    4/6
     FCT - vanilla                  unseen mean    +0.04 [ -0.57,  +0.64]    0.885   0.924    3/6
     views alone - vanilla          ColonDB        -0.43 [ -2.14,  +1.27]    0.544   0.429    2/6
     views alone - vanilla          CVC-300        -0.95 [ -1.94,  +0.03]    0.055   0.071    1/6
     views alone - vanilla          ETIS           -0.14 [ -2.03,  +1.75]    0.856   0.861    4/6
     views alone - vanilla          unseen mean    -0.51 [ -1.69,  +0.68]    0.320   0.234    2/6
     FCT - views alone              ColonDB        +0.70 [ -1.08,  +2.49]    0.357   0.245    4/6
     FCT - views alone              CVC-300        +0.43 [ -0.97,  +1.84]    0.463   0.470    5/6
     FCT - views alone              ETIS           +0.50 [ -1.41,  +2.41]    0.534   0.509    3/6
     FCT - views alone              unseen mean    +0.54 [ -0.67,  +1.76]    0.300   0.245    4/6
  -- picked on the five-set mean (current rule, "oracle")
     comparison                     set             diff             95% CI      p t  p perm    won
     FCT - vanilla                  ColonDB        +0.15 [ -0.80,  +1.09]    0.705   0.693    3/6
     FCT - vanilla                  CVC-300        +0.06 [ -1.40,  +1.52]    0.924   0.920    2/6
     FCT - vanilla                  ETIS           +1.65 [ +0.87,  +2.43]    0.003   0.002    6/6
     FCT - vanilla                  unseen mean    +0.62 [ +0.22,  +1.02]    0.011   0.024    6/6
     views alone - vanilla          ColonDB        +0.52 [ -0.11,  +1.15]    0.088   0.132    4/6
     views alone - vanilla          CVC-300        -0.04 [ -0.94,  +0.85]    0.909   0.916    2/6
     views alone - vanilla          ETIS           +1.49 [ +0.34,  +2.64]    0.021   0.019    5/6
     views alone - vanilla          unseen mean    +0.66 [ +0.20,  +1.12]    0.014   0.004    6/6
     FCT - views alone              ColonDB        -0.37 [ -1.24,  +0.49]    0.317   0.212    3/6
     FCT - views alone              CVC-300        +0.10 [ -1.26,  +1.45]    0.859   0.855    4/6
     FCT - views alone              ETIS           +0.16 [ -1.39,  +1.71]    0.803   0.851    3/6
     FCT - views alone              unseen mean    -0.04 [ -0.49,  +0.42]    0.837   0.866    3/6
  -- mean of the last 10 epochs (no pick)
     comparison                     set             diff             95% CI      p t  p perm    won
     FCT - vanilla                  ColonDB        -0.16 [ -0.84,  +0.52]    0.567   0.632    3/6
     FCT - vanilla                  CVC-300        -0.57 [ -2.27,  +1.13]    0.425   0.258    3/6
     FCT - vanilla                  ETIS           +1.52 [ +0.11,  +2.93]    0.040   0.017    4/6
     FCT - vanilla                  unseen mean    +0.26 [ -0.44,  +0.96]    0.384   0.405    3/6
     views alone - vanilla          ColonDB        +0.23 [ -1.25,  +1.70]    0.707   0.626    4/6
     views alone - vanilla          CVC-300        -0.30 [ -1.16,  +0.57]    0.416   0.446    2/6
     views alone - vanilla          ETIS           +2.73 [ +0.59,  +4.86]    0.022   0.002    6/6
     views alone - vanilla          unseen mean    +0.89 [ -0.07,  +1.84]    0.063   0.030    5/6
     FCT - views alone              ColonDB        -0.39 [ -1.75,  +0.97]    0.494   0.437    3/6
     FCT - views alone              CVC-300        -0.28 [ -1.38,  +0.83]    0.550   0.500    3/6
     FCT - views alone              ETIS           -1.21 [ -2.88,  +0.46]    0.121   0.123    1/6
     FCT - views alone              unseen mean    -0.63 [ -1.74,  +0.48]    0.207   0.171    2/6

== PraNet-V2 (29 epochs per run)
  PRANETV2_VANILLA   epoch picked in-domain [10, 18, 21, 11, 11, 18]   on the five-set mean [10, 7, 6, 9, 7, 10]
  PRANETV2_S3        epoch picked in-domain [11, 12, 14, 15, 8, 24]   on the five-set mean [10, 12, 3, 15, 7, 10]
  PRANETV2_S3LMUP    epoch picked in-domain [26, 15, 8, 19, 20, 10]   on the five-set mean [12, 4, 6, 19, 10, 7]
  -- picked on Kvasir + ClinicDB
     comparison                     set             diff             95% CI      p t  p perm    won
     FCT - vanilla                  ColonDB        +4.09 [ -2.03, +10.22]    0.147   0.037    5/6
     FCT - vanilla                  CVC-300        -0.09 [ -3.76,  +3.59]    0.953   0.955    3/6
     FCT - vanilla                  ETIS           +4.07 [ -2.91, +11.04]    0.194   0.130    5/6
     FCT - vanilla                  unseen mean    +2.69 [ -1.35,  +6.73]    0.147   0.071    4/6
     views alone - vanilla          ColonDB        +3.90 [ -1.25,  +9.06]    0.109   0.039    4/6
     views alone - vanilla          CVC-300        -0.77 [ -4.01,  +2.46]    0.565   0.584    2/6
     views alone - vanilla          ETIS           +4.82 [ -2.13, +11.78]    0.135   0.043    4/6
     views alone - vanilla          unseen mean    +2.65 [ -1.89,  +7.19]    0.194   0.108    4/6
     FCT - views alone              ColonDB        +0.19 [ -2.92,  +3.30]    0.882   0.900    3/6
     FCT - views alone              CVC-300        +0.69 [ -2.50,  +3.87]    0.603   0.465    4/6
     FCT - views alone              ETIS           -0.75 [ -6.19,  +4.69]    0.737   0.751    4/6
     FCT - views alone              unseen mean    +0.04 [ -2.73,  +2.82]    0.971   0.978    4/6
  -- picked on the five-set mean (current rule, "oracle")
     comparison                     set             diff             95% CI      p t  p perm    won
     FCT - vanilla                  ColonDB        +3.02 [ +1.28,  +4.77]    0.007   0.009    6/6
     FCT - vanilla                  CVC-300        +0.07 [ -3.30,  +3.45]    0.958   0.974    3/6
     FCT - vanilla                  ETIS           +3.63 [ +0.21,  +7.05]    0.041   0.009    5/6
     FCT - vanilla                  unseen mean    +2.24 [ +1.17,  +3.31]    0.003   0.004    6/6
     views alone - vanilla          ColonDB        +2.96 [ +0.50,  +5.42]    0.027   0.015    5/6
     views alone - vanilla          CVC-300        +0.43 [ -3.29,  +4.14]    0.780   0.848    2/6
     views alone - vanilla          ETIS           +3.58 [ +1.07,  +6.09]    0.015   0.011    6/6
     views alone - vanilla          unseen mean    +2.32 [ +1.75,  +2.89]    0.000   0.011    6/6
     FCT - views alone              ColonDB        +0.07 [ -0.85,  +0.98]    0.859   0.918    4/6
     FCT - views alone              CVC-300        -0.35 [ -1.19,  +0.49]    0.330   0.667    2/6
     FCT - views alone              ETIS           +0.06 [ -2.75,  +2.86]    0.962   0.968    2/6
     FCT - views alone              unseen mean    -0.08 [ -1.23,  +1.07]    0.870   0.887    3/6
  -- mean of the last 10 epochs (no pick)
     comparison                     set             diff             95% CI      p t  p perm    won
     FCT - vanilla                  ColonDB        +4.63 [ +3.26,  +6.00]    0.000   0.002    6/6
     FCT - vanilla                  CVC-300        +1.53 [ -1.04,  +4.09]    0.187   0.074    4/6
     FCT - vanilla                  ETIS           +3.71 [ +0.75,  +6.68]    0.024   0.009    5/6
     FCT - vanilla                  unseen mean    +3.29 [ +1.83,  +4.75]    0.002   0.002    6/6
     views alone - vanilla          ColonDB        +3.13 [ +1.09,  +5.17]    0.011   0.004    6/6
     views alone - vanilla          CVC-300        -0.51 [ -1.66,  +0.65]    0.312   0.483    2/6
     views alone - vanilla          ETIS           +2.37 [ -0.11,  +4.85]    0.057   0.037    5/6
     views alone - vanilla          unseen mean    +1.66 [ +0.55,  +2.78]    0.012   0.009    6/6
     FCT - views alone              ColonDB        +1.50 [ -0.62,  +3.63]    0.129   0.061    4/6
     FCT - views alone              CVC-300        +2.03 [ -0.08,  +4.14]    0.056   0.026    5/6
     FCT - views alone              ETIS           +1.34 [ +0.21,  +2.47]    0.028   0.152    5/6
     FCT - views alone              unseen mean    +1.63 [ +0.65,  +2.60]    0.008   0.002    6/6
```
