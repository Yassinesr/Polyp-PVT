# Orientation-bias audit across six polyp networks

How much does a polyp segmentation network's mask change when its input is flipped? Measured on the vanilla (no FCT) checkpoints of six networks from five families, every one retrained by us on the same 1,288-image split with its paper's own loss and recipe, and kept at its best five-set epoch. Used only to measure orientation bias; no Dice comparison is drawn from the four extra networks.

Measure: `flip_gap.py`, 1 - Dice between the upright prediction and the prediction for the flipped image flipped back, binary masks, the mean of the left-right and upside-down flips, per image then per set. Rows: `evidence/tables/flip_gap.tsv` (each written right after its run trained), averaged over seeds.

## Mask change under a flip (vanilla checkpoints)

```
network       family                      its recipe flips?            seeds  train   CVC-300  ClinicDB  Kvasir  ColonDB  ETIS    test mean  sd
PraNet-V2     Res2Net-50 CNN              no                           6      0.0850  0.0980   0.1306    0.0883  0.2039   0.2585  0.1559     0.0111
Polyp-PVT     PVTv2-B2 transformer        no                           6      0.0635  0.0905   0.1238    0.0628  0.1687   0.1775  0.1247     0.0033
PVT-CASCADE   PVTv2 + cascaded decoder    no (recipe audit)            6      0.0619  0.0797   0.1223    0.0559  0.1547   0.1800  0.1186     0.0039
HGM           Mamba                       not checked                  3      0.0564  0.0808   0.1031    0.0594  0.1546   0.1498  0.1096     0.0021
ASGNet        PVTv2-B3 + frequency blocks yes: h-flip, rotation, crop  6      0.0416  0.0608   0.0844    0.0475  0.1275   0.1348  0.0910     0.0032
SAM2-UNet     SAM2 Hiera-L, frozen        yes: h- and v-flips          6      0.0207  0.0474   0.0559    0.0396  0.1205   0.1410  0.0809     0.0037
```

Recipes: ASGNet's and SAM2-UNet's own loaders, as `hosts.py` describes them (`loader_note`); PraNet-V2 and Polyp-PVT train without flips (this repo's runs); PVT-CASCADE from the recipe audit of official repositories; HGM's loader was not checked. The PVT-CASCADE and HGM runs were trained on the server (their host classes live only in its local `hosts.py`, DEC-26); their flip-gap rows came with commit 0769a076e.

## Verdict

"Every network is orientation-biased: flipping a test image changes the mask by 8.1% to 15.6% on average, across five families (CNN, transformer, Mamba, frequency, foundation model). The bias is largest at the unseen hospitals (ColonDB 12-20%, ETIS 13-26%) and smallest on the training images (2-9%). The four networks whose recipes do not flip (or were not checked) sit at 11.0-15.6%; the two whose recipes flip sit at 8.1-9.1%."

## Update, 26 Dec 2026: HGM's recipe

HGM's public repository (YueyueZhu/HGM, `utils/dataloader.py`, `MyTrain.py`) resizes, normalizes and trains at several scales, with no flips or rotations, so its recipe does not flip. The MICCAI 2025 paper names a pyramid vision transformer as its encoder. The six networks therefore cover three kinds of encoder (Res2Net, PVT, SAM2), not five independent families.
