# Gate A: the polyp's brightness is a valid cue, not a shortcut (7 Dec 2026)

- **Question:** do the networks rely on the polyp's brightness bump as a shortcut that a training-time "shading swap" could remove?
- **Source:** `gate_a_shading_probe.py` (rule revised and committed in 5995de76b before any run), run on the server on 7 Dec. Output `evidence/runs/gate_a.csv` and `evidence/runs/gate_a_summary.txt`, merged from branch `gate-a` (bb32035dc).
- **Scope:** inference only, on the vanilla best-epoch checkpoints, seeds 1-6, both networks. All 576 images of ETIS (196) and ColonDB (380), strengths 1 and 2.
- **Checks:** every arm, seed and strength scored all 576 images. A background site for the decoys was found in 70% of images. The edits change brightness by at most 17% (strength 1) and 37% (strength 2) at the 95th percentile.

## Pre-registered result (strength 1, primary)

| Network | D1: exaggerate - flatten the polyp's bump, bright polyps | D2: new hits, round bright bump vs the same bump darker | Verdict |
|---|---|---|---|
| PraNet-V2 | +10.60 [+8.79, +12.40] Dice points | 0.2% vs 0.1%, difference +0.08 [-0.27, +0.44] | D1 only: brightness is a valid cue here, not a shortcut. STOP |
| Polyp-PVT | +4.38 [+3.02, +5.73] Dice points | 0.2% vs 0.0%, difference +0.16 [-0.19, +0.52] | D1 only: brightness is a valid cue here, not a shortcut. STOP |

**GATE A: STOP.** Gate B (training with a shading swap) is not built.

## Secondary results (reported whatever they show)

- **Strength 2:** D1 +21.85 [+18.54, +25.16] (PraNet-V2) and +11.65 [+8.82, +14.49] (Polyp-PVT). A round bright bump is picked up in 0.9% and 1.6% of images; on Polyp-PVT the bright-minus-dark difference is +1.35 [+0.65, +2.06], far below the 10% rule.
- **The polyp-shaped bump** (the first version's decoy) is picked up more often than the round one: 0.7% and 1.5% at strength 1, 5.8% and 7.2% at strength 2. The networks respond to a polyp-shaped outline of shading, not to brightness alone.
- **Natural bright bumps** in unedited images are predicted as polyp 1.2% (PraNet-V2) and 2.0% (Polyp-PVT) of the time, against 0.5% for random spots.
- **By polyp contrast** (strength 1, D1): bright polyps +15.60 (PraNet-V2) and +5.18 (Polyp-PVT); low-contrast or dark +6.54 and +3.72. All intervals above 0.
- **PraNet-V2 depends more on the polyp's shading than Polyp-PVT:** D1 is 2.4 times larger (+10.60 vs +4.38), and flattening the bump of a bright polyp (contrast >= 0.07) costs it 14.1 Dice points at strength 1, against 4.5 for Polyp-PVT.
- Plain flips and FCT were not scored here; they cannot change the verdict, which is decided on vanilla.

## Reading

- The networks use the polyp's shading: removing it costs Dice, and exaggerating it does not.
- A bright bump without a polyp's shape almost never fools them (at most 2.5% of images, even at strength 2). So the shading is used as a shape cue, which fits the physics (a raised polyp is nearer the light), not as a "bright = polyp" shortcut.
- Combined with the 7 Dec measurement that polyps are as often brighter than their surround at unseen hospitals (86-97%) as in training (92%), there is nothing for a shading swap to correct. The shading-swap direction stops here, at the cost of one GPU run of inference.
