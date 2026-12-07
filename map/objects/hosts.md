---
type: object
cluster: architectures
universe: live
status: verified 2026-12-06
entity: hosts.py
description: Network adapters - build, heads, supervised loss - so one training script drives four networks.
---

# Hosts (networks)

`hosts.py` wraps each network in a host class: how to build it, which heads to supervise, its own supervised loss, its recipe defaults. The network code itself stays in sibling clones pinned to a commit.

## Why this shape

FCT and the controls must run on other people's networks without editing their code. A host adapter keeps their architectures, losses and recipes intact (`COMMITS` pins the tested commit).

## Shape

- `PolypPVTHost` (this repo, `lib/pvt.py`), `PraNetV2Host` (`../PraNet-V2/binary_seg`, ca08522), `ASGNetHost`, `SAM2UNetHost`. `HOSTS` registry at `hosts.py:437`; `get_host` at 440.
- Live: Polyp-PVT and PraNet-V2. Dropped: ASGNet, SAM2-UNet (code kept). Dropped: HGM (DEC-26, 7 Dec); its stages remain in `run_1288.sh`, its host class only on the server.
- `setup_hosts.sh` clones and pins the sibling repos.

Citations: `hosts.py:161`, `hosts.py:232`, `hosts.py:437`.

## Connected to

- **owns:** the supervised loss each network trains with.
- **owned-by:** [training](training.md).
- **joins:** `lib/pvt.py`, `lib/pvtv2.py` (Polyp-PVT, upstream code by Bo Dong et al.).
- **looks-like-but-is-not:** the upstream networks' own training scripts; they are not used.

## If you change this

- **Hits:** every arm of that network; `test_hosts.py`; `Test_maps.py`, `flip_gap.py`, `feature_flip_gap.py`, `gate_share.py` (they build models through it).
- **Does not hit:** other hosts.

## Surfaces

| Surface | Role |
|---|---|
| `Train_noaug.py`, `Test_maps.py`, `flip_gap.py` | build models |
| `test_hosts.py` | checks the plumbing (`--stand_in_only` without clones) |
