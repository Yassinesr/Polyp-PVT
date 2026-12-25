# The end of the cause search: a second mirror proof, and no single cue

[DEC-37](../decisions/DEC-37.md): rules and analysis committed (f93100352) before any row. Five test sets, 798 images, seeds 1-6 (mirror-trained networks 1-3). Rows: `evidence/tables/part.tsv`, `evidence/tables/cause_pn2.tsv`, `evidence/tables/cause_pairs_pn2.tsv`. Outputs: `evidence/runs/part_analysis.txt` (`_tools/part_analysis.py`), `evidence/runs/cause_analysis_pn2.txt` (`_tools/cause_analysis.py` on vanilla and mirror-trained PraNet-V2). Probe Dice at 352 px, averages over images, 95% intervals over images.

## Verdict

"The polyp training data set the direction of the upside-down bias in PraNet-V2 too: mirror training reverses it (r = -0.61 [-0.77, -0.46]; preference +3.3 points upright before, -2.0 after). No single property of the polyp carries the bias across networks: light and colour, fine detail and rim each fail the contributor rule. Which property matters most differs by network: in the two PVTv2 networks 63-74% of the polyp's part is left after all three are turned, which points to the outline and how the parts fit together; in the Res2Net network light and colour make about half and the outline nothing measurable."

## Rule 4: second mirror experiment (passed)

```
                                        Polyp-PVT (EXP-32)       PraNet-V2
r, upside-down, vanilla against mirror  -0.72 [-0.79, -0.65]     -0.61 [-0.77, -0.46]
r, left-right (control, should be > 0)  +0.36 [+0.27, +0.45]     +0.53 [+0.40, +0.65]
preference for upright, vanilla         +3.42 [+2.70, +4.16]     +3.28 [+2.32, +4.23]
preference for upright, mirror-trained  -2.29 [-3.14, -1.49]     -2.02 [-2.93, -1.05]
data's share if the sources add         86%                      81%
```

The rule asks for r of at most -0.5; PraNet-V2's estimate passes, its interval reaches -0.46.

## Rules 1-3: which property of the polyp (Dice points; pure damage scores 0)

```
                      whole polyp           light and colour      detail                rim                   outline*
Polyp-PVT             +2.03 [+1.54,+2.54]   +0.52 [+0.17,+0.89]   +0.64 [+0.37,+0.94]   +0.23 [-0.04,+0.50]   +1.50 [+0.99,+2.06]
ASGNet                +2.52 [+2.05,+2.98]   +0.26 [-0.01,+0.51]   +0.45 [+0.21,+0.69]   +0.62 [+0.34,+0.89]   +1.58 [+1.12,+2.01]
PraNet-V2             +2.25 [+1.65,+2.90]   +1.10 [+0.68,+1.51]   +0.53 [+0.11,+0.98]   +0.15 [-0.33,+0.65]   +0.12 [-0.61,+0.82]
Polyp-PVT mirror      -2.41 [-3.00,-1.84]   -0.89 [-1.31,-0.49]   -0.16 [-0.51,+0.20]   -0.31 [-0.66,+0.06]   -1.59 [-2.20,-1.02]
PraNet-V2 mirror      -1.69 [-2.31,-1.04]   -0.91 [-1.35,-0.45]   -0.23 [-0.61,+0.13]   +0.28 [-0.12,+0.69]   -0.19 [-0.94,+0.60]
Polyp-PVT FCT         +0.36 [+0.12,+0.60]   -0.03 [-0.22,+0.18]   +0.13 [-0.04,+0.32]   +0.01 [-0.16,+0.19]   +0.22 [-0.07,+0.51]
```
*outline = whole polyp minus the three turned together; a remainder, so it includes interactions.

- **Contributors by the rule: none.** Light fails narrowly on ASGNet, detail on the mirror-trained network, rim on Polyp-PVT and PraNet-V2, outline on PraNet-V2.
- **The whole polyp passes everywhere with the stricter control** (above 0 on all vanilla networks, below 0 on both mirror-trained ones).
- **Each network's mirror twin repeats its pattern with the sign reversed** (outline in Polyp-PVT, light and colour in PraNet-V2). This reading was not registered.
- **FCT** leaves 0.36 of 2.03 points of the polyp's part.

## The cause, as far as it is proven

1. Training shows polyps in one orientation. Turning the data turns the bias (two networks).
2. Networks learn the polyp's appearance that way up: the bias sits in the polyp (three networks), in a mix of properties that depends on the network.
3. Showing a flip in training removes the preference for that flip (ASGNet, left-right); FCT, which also ties the views, removes most of it (Polyp-PVT).

## Limits

- Polyp-PVT and ASGNet share the PVTv2 family, so "outline" rests on one backbone family.
- Light and detail are separated by a blur; another blur width would move the line between them.
- Each arm's checkpoint was picked on test sets in its own orientation.

The cue search ends here (DEC-37's stop rule).
