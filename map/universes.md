---
type: index
description: Which files are live, leftover, ghost or deleted - so nobody builds on a dead path.
---

# Live, leftover and ghost

Each file is also linked by role in [map/code](code/CONTEXT.md).

- **Live** (the December work runs on these): `Train_noaug.py`, `hosts.py` (Polyp-PVT, PraNet-V2; WDNet pending [DEC-28](../research/decisions/DEC-28.md)), `run_consistency.sh` ([DEC-29](../research/decisions/DEC-29.md)), `feature_flip_gap.py` ([EXP-20](../research/experiments/EXP-20.md)), `dataset_guard.py`, `Test_maps.py`, `eval_dice.py`, `seed_summary.py`, `indomain_pick.py`, `flip_gap.py`, `per_image_compare.py`, `prep_polypgen.py`, `make_edges.py`, `setup_hosts.sh`, `check_progress.sh`, `eta.py`, the four `test_*.py`, the launchers mapped in [execution](objects/execution.md) to EXP-01..17.
- **Leftover** (kept because old reports cite them; do not extend): `run_fct_v2.sh`, `run_final_1450.sh` (the 1,450 split), `run_aug_arms.sh`, `queue_sam2_tune.sh`, `sweep_summary.py`, `gate_share.py`, `grad_cos_check.py` (closed), the ASGNet and SAM2-UNet hosts, the single-seed pilot arms (EXP-18), Gate A (`gate_a_shading_probe.py`, `test_gate_a.py`, [EXP-19](../research/experiments/EXP-19.md)).
- **Diagnostics** (the A6 / measurement work, 7-11 Dec; closed, no method promoted): 50 scripts, sorted by line of enquiry in [diagnostics](objects/diagnostics.md).
- **Upstream** (provenance, Bo Dong et al., Polyp-PVT): `Train.py`, `Test.py`, `eval_util.py`, `train.sh`, `test.sh`, `lib/`, `Figs/`, `README.md`.
- **Dropped** (do not extend): the HGM host ([DEC-26](../research/decisions/DEC-26.md)). `run_1288.sh` still has `hgm_vanilla` / `hgm_s3lmup` stages; the HGM host class lives only in the server's local `hosts.py`, and its logs only on the server.
- **Deleted on 6 Dec 2026** (commit 5736f9efd): `.idea/`, `utils/dataloader.py.bak` (older loader with `RandomRotation` and a debug print), tracked `.pyc` files.
- **Dangerous:** `clean_old_checkpoints.sh` deletes checkpoints. No workflow calls it.
