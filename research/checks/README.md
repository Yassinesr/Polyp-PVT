# Novelty reports

Literature reviews written for the FCT paper. Links to this repository are relative; links to the BACFR repository point to commit e13e8c483b.

- `FCT_novelty_multiview_consistency.md` (12 Nov 2026): prior work on multi-view supervision and consistency, and how the label-directed consistency differs.
- `FCT_novelty_feature_level_consistency.md` (1 Dec 2026): prior work on feature-level flip consistency, design choices for it, and a planned test. Its Step 1 became `feature_flip_gap.py`. The feature pull was cancelled by the origin check (research/reports/FEATURE_FLIP_GAP_1288.md, research/reports/FEATURE_ORIGIN_1288.md; tracker D17).

`checks/` holds the CPU scripts behind the second report's grid analysis and power table:

- `grid_check.py`, `grid_check2.py`: toy PVT-v2 patch-embedding chain; the flip-back offset of stride − 1 pixels. `grid_check2.py IMAGE`.
- `real_backbone_check.py`: PVT-v2-b2 and Res2Net-50 v1b with symmetric kernels; flip-back error per stage at 352 and 353. `python3 real_backbone_check.py lib/ <BACFR>/lib/backbones IMAGE`.
- `power2.py`: paired-test power for 6, 12 and 18 seeds.
