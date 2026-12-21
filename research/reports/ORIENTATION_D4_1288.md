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
