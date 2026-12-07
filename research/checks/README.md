# CPU checks behind the feature-level novelty report

The scripts behind the grid analysis and power table of [FCT_novelty_feature_level_consistency.md](../notes/FCT_novelty_feature_level_consistency.md). Moved unchanged from `reports/checks/` on 6 Dec 2026.

- `grid_check.py`, `grid_check2.py`: toy PVT-v2 patch-embedding chain; the flip-back offset of stride − 1 pixels. `grid_check2.py IMAGE`.
- `real_backbone_check.py`: PVT-v2-b2 and Res2Net-50 v1b with symmetric kernels; flip-back error per stage at 352 and 353. `python3 real_backbone_check.py lib/ <BACFR>/lib/backbones IMAGE` (run from the repo root).
- `power2.py`: paired-test power for 6, 12 and 18 seeds.
