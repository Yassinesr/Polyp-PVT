# Polyp-PVT's consistency strength, chosen on validation images

[DEC-43](../decisions/DEC-43.md): candidates, rule and analysis fixed before any validation row (16 and 32 added at 165619ac8). 162 held-out validation images, seeds 1-3 of seven strengths. Rows: `evidence/tables/lambda_pvt_val.tsv`, `lambda_pvt_val_16.tsv`, `lambda_pvt_val_32.tsv`; output `evidence/runs/lambda_pvt.txt` (`_tools/lambda_pvt.py`).

## Verdict

"The rule picks lambda 8 for Polyp-PVT: at the last epoch it has the lowest index (2.02%), level with 16 (2.05%), and its Dice is within 0.5 points of the best. At the best epoch, which the rule does not use, it would pick 32."

## Validation images

```
            last epoch (the rule)     best epoch (for information)
lambda      Dice     index            Dice     index
0.5         92.08    2.81             92.18    2.95
1           92.00    2.95             92.04    2.65
2           90.76    3.70             92.16    2.81
4           91.74    2.83             92.11    2.49
8           92.08    2.02   <-        92.02    2.26
16          92.13    2.05             92.05    2.27
32          91.46    2.82             92.40    2.03   <-
```

At the last epoch 32 is out on Dice too: 0.67 points below the best, with a limit of 0.5.

## Five test sets, seeds 1-3 (no part in the choice)

```
                    best epoch                       last epoch
                    index  Dice   worst view         index  Dice   worst view
flips 3x            7.73   86.96  83.70              7.91   85.58  83.05
FCT, lambda 8       6.41   87.26  84.46              6.13   86.59  84.36
FCT, lambda 16      5.74   87.23  84.73              6.24   85.96  83.80
FCT, lambda 32      5.44   86.86  84.74              6.81   85.59  82.56
```

## Reading

- Lambda 8 stays, so no FCT number of the paper changes.
- At the best epoch a stronger pull gives a lower index up to 32; at the last epoch it does not go below 8, and Dice falls. A strong pull seems to need an early stop.
- PraNet-V2's 32 was chosen with the best epoch ([DEC-40](../decisions/DEC-40.md)). The two networks' choices therefore used different epochs; the paper says so.
- 8 and 16 are level on the validation images. The choice between them is not a finding.
