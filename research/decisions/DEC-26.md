---
type: decision
id: DEC-26
tracker_id: D26
date: 2026-12-07
description: "HGM dropped as a host; the paper covers Polyp-PVT and PraNet-V2."
status: "Decided (you)"
---

# DEC-26 (tracker D26) HGM dropped as a host

- **Date:** 2026-12-07
- **Decision:** HGM (Hybrid Graph Mamba) is dropped. The paper covers Polyp-PVT and PraNet-V2. This replaces the HGM part of [DEC-03](DEC-03.md) and makes [DEC-09](DEC-09.md) and tracker O6 moot.
- **Why:** your decision. The runs were not a valid test of HGM: seeds 1-3 only, 30 epochs instead of HGM's 200-epoch recipe, an HGM clone that was not the tested commit, and starting weights never confirmed (O6).
- **What ran, recorded so it is not lost:** HGM_VANILLA and HGM_S3LMUP, seeds 1-3, all finished. Best five-set mean as logged by the training script (not official eval_dice): FCT minus vanilla -0.26, -0.37, -0.13 pp; mean -0.25 pp [-0.55, +0.05]. No claim is made from it. The logs stay on the server and are not in the repository.
- **Status:** Decided (you)
- **Source:** your message of 7 Dec 2026
