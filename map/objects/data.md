---
type: object
cluster: data
universe: live
status: verified 2026-12-06
entity: utils/dataloader.py
description: Training split (1,288 of the usual 1,450 images), five test sets, PolypGen, and the loader.
---

# Data

`dataset/TrainDataset/` holds 1,288 of the 1,450 images of the usual training split, with their original masks (corrected 31 Dec 2026: earlier records call them re-annotated); the other 162 are `dataset/ValidationDataset/`. Trained on fewer images than usual, so no result is comparable with published numbers. `dataset/TestDataset/` holds Kvasir (100), CVC-ClinicDB (62), CVC-ColonDB (380), CVC-300 (60), ETIS-LaribPolypDB (196). PolypGen (six centres, 1,411 single frames) is prepared by `prep_polypgen.py` outside the repo (`/PolypGen/` is ignored).

## Why this shape

Kvasir and ClinicDB share sources with the training images (in-domain); ColonDB, CVC-300 and ETIS do not (unseen). PolypGen is a separate unseen-hospital check never used to pick a checkpoint.

## Shape

- `PolypDataset`, `get_loader` (`utils/dataloader.py:10`, `:115`): multi-scale; orientation augmentation only with `--orientation_aug 1`.
- `test_dataset` (`:126`): resize and normalise only.
- Launchers refuse to start unless `TrainDataset/images` has exactly 1,288 files.

## Connected to

- **owns:** nothing generated.
- **owned-by:** none (input).
- **joins:** [training](training.md), [evaluation](evaluation.md).
- **looks-like-but-is-not:** `utils/format_conversion.py` (needs libtiff; a one-off converter, not part of training).

## If you change this

- **Hits:** every result. The split is fixed: a change is a new study, not an edit.
- **Does not hit:** nothing.

## Surfaces

| Surface | Role |
|---|---|
| `Train_noaug.py`, `Test_maps.py`, `flip_gap.py` | read |
| `make_edges.py` | writes edge maps some hosts need |
