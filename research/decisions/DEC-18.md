---
type: decision
id: DEC-18
tracker_id: D18
date: 2026-12-02
description: "Flips-only control on PraNet-V2 (PRANETV2_FLIP3): views alone minus random flips at the same compute, primary on the five-set mean averaged over the l"
status: "Decided"
---

# DEC-18 (tracker D18) Flips-only control on PraNet-V2 (PRANETV2_FLIP3): views alone minus random flips at the same compute, primary on the five-set mean averaged over the last 10 evaluations; secondary rules reported whatever they show.

- **Date:** 2026-12-02
- **Why:** Tests whether the three views beat ordinary flip augmentation at matched compute. Rule fixed before any run.
- **Status:** Decided
- **Source:** run_pranetv2_flipcontrol.sh header; research/reports/FLIP_CONTROL_1288.md
