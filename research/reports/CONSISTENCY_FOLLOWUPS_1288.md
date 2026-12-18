# Consistency follow-ups on Polyp-PVT (DEC-29): unweighted λ sweep, pull between flipped views

Pre-registered in [DEC-29](../decisions/DEC-29.md) before any run: the unweighted arm (S3FUP, `--fct_weit 0 --fct_up 1`) at λ = 1 and 2 (λ = 0.5 is S3FUP itself), and FCT plus a pull of each flipped view toward the other (S3LMUP_PAIR, `--fct_pair_weight 0.5`). Polyp-PVT, FCT's recipe, six seeds, best five-set epoch, launcher `run_consistency.sh`. Logs: `evidence/logs/logs_S3FUP_L10_s*.txt`, `logs_S3FUP_L20_s*.txt`, `logs_S3LMUP_PAIR_s*.txt`.

meanDic from `eval_dice.py` through `seed_summary.py` (`bash run_consistency.sh summary unweighted|pair`), pasted on 2026-12-18. References: S3 (three views, no consistency), S3FUP (unweighted, λ 0.5), S3LMUP (FCT, λ 0.5).

## Five-set means and paired differences

```
arm            five-set mean+-SD   mask change
S3             0.8692+-0.0029      7.8%
S3FUP          0.8688+-0.0028      7.6%
S3FUP_L10      0.8696+-0.0035      7.4%
S3FUP_L20      0.8706+-0.0017      6.6%
S3LMUP         0.8708+-0.0032      7.5%
S3LMUP_PAIR    0.8688+-0.0020      7.7%

difference (row - column), five-set mean, 95% t interval, seeds won
S3FUP_L10   - S3       +0.0004 [-0.0040, +0.0048]  3/6
S3FUP_L10   - S3FUP    +0.0008 [-0.0035, +0.0051]  4/6
S3FUP_L10   - S3LMUP   -0.0012 [-0.0076, +0.0052]  2/6
S3FUP_L20   - S3       +0.0014 [-0.0018, +0.0046]  4/6
S3FUP_L20   - S3FUP    +0.0018 [-0.0023, +0.0059]  5/6
S3FUP_L20   - S3LMUP   -0.0002 [-0.0036, +0.0033]  1/6
S3LMUP_PAIR - S3       -0.0004 [-0.0032, +0.0024]  2/6
S3LMUP_PAIR - S3FUP    -0.0000 [-0.0024, +0.0024]  3/6
S3LMUP_PAIR - S3LMUP   -0.0020 [-0.0045, +0.0006]  2/6
```

Per set, S3FUP_L20 (seed means): Kvasir 0.9246, ClinicDB 0.9312, ColonDB 0.8027, CVC-300 0.8909, ETIS 0.8037. S3LMUP_PAIR against S3LMUP loses ColonDB on every seed (-0.0117 [-0.0203, -0.0032], 0/6). Mask change is `flip_gap.py`'s test-set mean (`evidence/tables/flip_gap.tsv`), averaged over the six seeds.

## Verdict (DEC-29's rules applied)

"The pull between flipped views does not join FCT: its six-seed five-set mean is below FCT's (-0.0020 [-0.0045, +0.0006], 2/6), and it loses ColonDB on every seed. Unweighted consistency improves with λ: at λ = 2 it reaches 0.8706, +0.0014 over the three views (4/6) and -0.0002 against FCT (FCT ahead on 5/6 seeds); Table 3's unweighted row reports λ = 2. Because the best unweighted λ is above the three views, the focal-consistency step is not run. FCT reaches its mean at λ = 0.5 and is flat from λ 0.25 to 2 (EXP-04); unweighted consistency needs λ = 2."
