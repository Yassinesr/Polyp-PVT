# PolypGen: FCT against plain flips, both networks (5 Dec 2026)

- **Source:** `run_fct_vs_flips_polypgen.sh`, run on the server on 5 Dec with your go-ahead for PolypGen. Output in `evidence/runs/fct_vs_flips_polypgen.txt`, merged from branch `fct-polypgen` (3b4e251db).
- **Scope:** every run's oracle checkpoint (best five-set epoch; PolypGen never used to pick), scored on PolypGen's six centres. The pooled number counts every image once.
- **Checks:**
  - All six seeds entered every comparison.
  - FCT's scores are the ones recorded before: pooled 0.7851 on PraNet-V2 and 0.8300 on Polyp-PVT.

## Pre-registered tests (fixed on 4 and 5 Dec, before any PolypGen score of the flip runs)

| Network | Test | PolypGen pooled | Verdict |
|---|---|---|---|
| PraNet-V2 | FCT − plain flips (stock cost) | +0.57 [−0.18, +1.32], p 0.109, 4/6 | No difference shown |
| Polyp-PVT | FCT − plain flips | +0.11 [−0.50, +0.72], 4/6 | No difference shown |

**Secondary results** (reported whatever they show):
- **PraNet-V2, FCT − random flips at matched compute:** +0.10 [−0.73, +0.92].
- **Per centre:** only PraNet-V2's C6 separates (FCT − plain flips +2.93 [+0.03, +5.82]).
- **The flip arms against vanilla, PolypGen pooled:**
  - PraNet-V2 plain flips: +1.79 [+0.17, +3.41], 5/6.
  - PraNet-V2 random flips at matched compute: +2.26 [+0.83, +3.69], 5/6.
  - Polyp-PVT plain flips: +0.74 [+0.20, +1.29], 6/6.

## Reading

- **FCT's gains on unseen centres over vanilla are mostly reproduced by plain flip augmentation on both networks:**
  - PraNet-V2: FCT +2.36 against plain flips +1.79 (random flips at matched compute: +2.26);
  - Polyp-PVT: FCT +0.86 against plain flips +0.74.
- **All three pre-registered FCT tests against flips are now in, and none is met:**
  - Polyp-PVT, five sets: +0.40 [−0.22, +1.02];
  - PraNet-V2, PolypGen: +0.57 [−0.18, +1.32];
  - Polyp-PVT, PolypGen: +0.11 [−0.50, +0.72].
- **One unplanned comparison agrees:** PraNet-V2, five sets, FCT − random flips at matched compute, −0.03 [−1.04, +0.99] (FLIP_CONTROL_1288.md).
- **The intervals cap any FCT advantage over flips at about one Dice point,** at 3.3–3.6 times the training cost.
- **On Polyp-PVT, plain flips help on PolypGen (+0.74, 6/6) though not on the five test sets (+0.03).**
