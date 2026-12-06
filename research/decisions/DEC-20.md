---
type: decision
id: DEC-20
tracker_id: D20
date: 2026-12-02
description: "December tests use the mean of the last 10 evaluations as their primary rule (no epoch picked); the oracle, the Kvasir + ClinicDB pick and the last ev"
status: "Decided"
---

# DEC-20 (tracker D20) December tests use the mean of the last 10 evaluations as their primary rule (no epoch picked); the oracle, the Kvasir + ClinicDB pick and the last evaluation are secondary. The paper's checkpoint rule (D15) is unchanged.

- **Date:** 2026-12-02
- **Why:** The in-domain re-pick showed that Polyp-PVT's unseen-set gains depend on picking epochs on the test sets.
- **Status:** Decided
- **Source:** research/reports/INDOMAIN_PICK_1288.md; launcher headers of 2-5 Dec
