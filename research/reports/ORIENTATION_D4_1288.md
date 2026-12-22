# Orientation bias beyond the two flips: all eight orientations of the square

`orient_gap.py` ([DEC-31](../decisions/DEC-31.md)): mask change, 1 - Dice between the upright mask and the mask predicted for a transformed image mapped back, for all seven non-trivial orientations of the square (left-right flip h, upside-down flip v, half turn r180, quarter turns r90 and r270, transposes t and at). Vanilla checkpoints, seeds 1-3, five test sets, test mean. Pasted 21 Dec; rows in `evidence/tables/orient_gap.tsv`.

## Test-mean mask change (%), mean of seeds 1-3

```
network      recipe flips?                h     v     r180  r90   r270  t     at    | non-LR mean  ratio to h
Polyp-PVT    no                           11.6  13.6  13.4  13.6  13.8  13.0  13.7  | 13.5         1.17
PraNet-V2    no                           14.9  17.1  19.0  20.0  19.8  18.8  18.0  | 18.8         1.26
ASGNet       yes: h-flip (+ rotation, crop)  6.4  11.6  11.8  11.9  11.6  11.6  11.8  | 11.7         1.83
```

Every network changes least under the left-right flip, the one orientation that ImageNet pretraining (and ASGNet's own loader) shows it. The six other orientations, including the quarter turns an endoscope produces when it rolls, cost about the same as each other and more than the left-right flip: 1.17x (Polyp-PVT), 1.26x (PraNet-V2), 1.83x (ASGNet, whose recipe trains on left-right flips). The upside-down flip is not special; it is one of the six.

## Verdict

"Orientation bias is not about flips: every network is most stable under the left-right flip it saw in pretraining or training, and about equally unstable under the six other orientations of the square, quarter turns included (Polyp-PVT 13.0-13.8%, PraNet-V2 17.1-20.0%, ASGNet 11.6-11.9%, against 11.6%, 14.9% and 6.4% for the left-right flip). Training on left-right flips (ASGNet) removes that one only."

## Update, 21 Dec 2026: the same probe on FCT

Unweighted FCT checkpoints (`S3FUP_L80`, `PRANETV2_S3FUP_L80`), seeds 1-3, pasted 21 Dec; rows in `evidence/tables/orient_gap_fct.tsv`. Test-mean mask change (%), mean of seeds 1-3, and the change from vanilla:

```
network                h      v      r180   r90    r270   t      at     | quarter turns + transposes
Polyp-PVT vanilla      11.6   13.6   13.4   13.6   13.8   13.0   13.7   | 13.5
Polyp-PVT FCT           6.4    6.4    8.1   10.5   10.5   10.8   10.6   | 10.6
  change               -45%   -53%   -40%   -23%   -24%   -17%   -22%   |
PraNet-V2 vanilla      14.9   17.1   19.0   20.0   19.8   18.8   18.0   | 19.1
PraNet-V2 FCT          10.0   10.8   12.1   16.3   15.9   15.7   15.6   | 15.9
  change               -33%   -37%   -36%   -19%   -20%   -16%   -13%   |
```

Verdict: "FCT removes about half of the bias under the two flips it trains on (Polyp-PVT -45% and -53%, PraNet-V2 -33% and -37%) and under their composition, the half turn (-40%, -36%), which it never sees directly. Under the quarter turns and transposes it removes only 13-24%, leaving them the largest remaining bias (10.6% and 15.9%). Flip training transfers only partly to orientations outside the flip group."

## Update, 22 Dec 2026: FCT on seeds 4-6

Rows added to `evidence/tables/orient_gap_fct.tsv`. FCT over six seeds, test-mean mask change (%); the mean of h and v equals `flip_gap.py`'s independent value for every checkpoint (6.25 and 9.84 over six seeds).

```
network     h     v     r180   r90    r270   t      at     | v - h
Polyp-PVT   6.14  6.37  7.96   10.62  10.61  10.89  10.93  | 0.22 (v larger on 4/6 seeds; vanilla 1.65)
PraNet-V2   9.45  10.22 11.56  16.11  15.59  15.72  15.49  | 0.77 (6/6; vanilla 1.88)
```

Against six-seed vanilla (11.64 and 13.29; 14.65 and 16.53), FCT lowers the left-right change by 47% and 35% and the upside-down change by 52% and 38%. Seeds 4-6 agree with the verdict above; the vanilla eight-orientation rows remain seeds 1-3, so the comparison table above stays on seeds 1-3.
