---
type: decision
id: DEC-19
tracker_id: D19
date: 2026-12-02
description: "Views alone retrained afresh (PRANETV2_S3E) as the views arm of the control, decided before any result was seen; old minus fresh reported as a drift c"
status: "Decided"
---

# DEC-19 (tracker D19) Views alone retrained afresh (PRANETV2_S3E) as the views arm of the control, decided before any result was seen; old minus fresh reported as a drift check.

- **Date:** 2026-12-02
- **Why:** Both arms then come from the same code, with averaged weights and in-domain checkpoints.
- **Status:** Decided
- **Source:** run_pranetv2_flipcontrol.sh header; research/reports/FLIP_CONTROL_1288.md
