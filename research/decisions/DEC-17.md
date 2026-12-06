---
type: decision
id: DEC-17
tracker_id: D17
date: 2026-12-01
description: "The feature-level pull is built only if the origin check (A9, Q12) does not cancel it; the label-gated variant is dropped. Rules fixed in feature_flip"
status: "Decided (you)"
---

# DEC-17 (tracker D17) The feature-level pull is built only if the origin check (A9, Q12) does not cancel it; the label-gated variant is dropped. Rules fixed in feature_flip_gap.py before measuring.

- **Date:** 2026-12-01
- **Why:** Council of 1 Dec: the measured room may be inherited from ImageNet pretraining (horizontal flips only), which would remove the reason for the pull.
- **Status:** Decided (you)
- **Source:** feature_flip_gap.py header
