---
type: decision
id: DEC-10
tracker_id: D10
date: 2026-11-10
description: "Compute control: vanilla for 297 epochs, constant learning rate, scored every 3rd epoch."
status: "Decided"
---

# DEC-10 (tracker D10) Compute control: vanilla for 297 epochs, constant learning rate, scored every 3rd epoch.

- **Date:** 2026-11-10
- **Why:** The stock decay at epoch 200 would stop training; scoring every 3rd epoch gives 99 scored epochs, as for every other arm.
- **Status:** Decided
- **Source:** run_1288.sh stage vanilla_3x
