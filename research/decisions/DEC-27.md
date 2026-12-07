---
type: decision
id: DEC-27
tracker_id: D27
date: 2026-12-07
description: "Shading-swap direction stopped by Gate A; Gate B is not built."
status: "Decided (pre-registered rule)"
---

# DEC-27 (tracker D27) Shading-swap direction stopped by Gate A

- **Date:** 2026-12-07
- **Decision:** the "flips plus shading swap" direction stops. Gate B (training) is not built.
- **Why:** the rule fixed before the run ([EXP-19](../experiments/EXP-19.md)) returned "D1 only" on both networks: the networks use the polyp's shading (D1 met), but a bare round bright bump does not fool them (D2: 0.2% new hits). The shading is a valid shape cue, not a shortcut, and polyps are as often brighter than their surround at unseen hospitals as in training.
- **Status:** Decided (pre-registered rule)
- **Source:** research/reports/GATE_A_SHADING_1288.md
