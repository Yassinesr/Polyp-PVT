#!/usr/bin/env python3
"""Matched, read-only orientation diagnostic for existing PraNet-V2 checkpoints.

Arms: PRANETV2_VANILLA, PRANETV2_FLIP1, PRANETV2_S3LMUP.
Seeds: 1--6, paired by seed. Dataset: the locked 162-image ValidationDataset.

Checkpoint rule: model_pth/<ARM>_s<SEED>/PolypPVT.pth (the existing best
five-benchmark-set checkpoint used for the paper tables). FLIP1 also saved EMA
weights; this protocol deliberately uses its raw PolypPVT.pth, not EMA, so all
three arms are evaluated with the raw model weights. No checkpoint is selected
using ValidationDataset.

Per-view accuracy uses the same per-image min-max normalization and 0.5 hard
threshold as probe_flip_robustness.py. Flip gap reproduces flip_gap.py's raw
sigmoid > 0.5 masks at native 352x352 output resolution and its +1 Dice smoothing. These are separate quantities:
lower flip gap means more self-consistency, not necessarily more accuracy.

Primary diagnostic endpoints (fixed before inference):
  1. mean_flip_gap_raw_352: average H/V flip gap (lower is more equivariant);
  2. mean_flip_delta_pp: mean H/V Dice minus upright Dice (higher is better).

Secondary endpoints: upright/H/V Dice, worst-view Dice, worst-view delta, and
the fraction of images with >=5/10/20 pp loss in at least one flipped view.
The 5/10/20 pp thresholds are fixed here, not selected from results.

Inference is one image at a time at 352 px, exactly as the repository's
test_dataset path. No training, threshold sweep, benchmark inference, or TTA
method is introduced. Outputs are local under --out and are not committed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import subprocess
from pathlib import Path

import numpy as np

ARMS = ("PRANETV2_VANILLA", "PRANETV2_FLIP1", "PRANETV2_S3LMUP")
SEEDS = (1, 2, 3, 4, 5, 6)
VIEWS = (None, (-1,), (-2,))  # upright, horizontal flip, vertical flip

IMAGE_FIELDS = (
    "upright_dice_norm",
    "hflip_dice_norm",
    "vflip_dice_norm",
    "upright_dice_raw",
    "hflip_dice_raw",
    "vflip_dice_raw",
    "h_delta_pp",
    "v_delta_pp",
    "mean_flip_delta_pp",
    "worst_flip_delta_pp",
    "h_flip_gap_raw_352",
    "v_flip_gap_raw_352",
)
SEED_METRICS = (
    "upright_dice_norm",
    "hflip_dice_norm",
    "vflip_dice_norm",
    "mean_flip_dice_norm",
    "worst_flip_dice_norm",
    "h_delta_pp",
    "v_delta_pp",
    "mean_flip_delta_pp",
    "worst_flip_delta_pp",
    "h_flip_gap_raw_352",
    "v_flip_gap_raw_352",
    "mean_flip_gap_raw_352",
    "large_loss_5pp_rate",
    "large_loss_10pp_rate",
    "large_loss_20pp_rate",
)
PRIMARY_METRICS = ("mean_flip_gap_raw_352", "mean_flip_delta_pp")
COMPARISONS = (
    ("PRANETV2_FLIP1", "PRANETV2_VANILLA"),
    ("PRANETV2_S3LMUP", "PRANETV2_FLIP1"),
    ("PRANETV2_S3LMUP", "PRANETV2_VANILLA"),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_sha256(obj) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def dice(mask, gt) -> float:
    mask = np.asarray(mask, dtype=bool)
    gt = np.asarray(gt, dtype=bool)
    return float((2 * np.count_nonzero(mask & gt) + 1e-8) /
                 (np.count_nonzero(mask) + np.count_nonzero(gt) + 1e-8))


def flip_gap(mask_a, mask_b) -> float:
    """Exact flip_gap.py convention: raw masks, +1 smoothing, both empty -> 0."""
    inter = int(np.count_nonzero(mask_a & mask_b))
    size = int(np.count_nonzero(mask_a) + np.count_nonzero(mask_b))
    return float(1.0 - (2.0 * inter + 1.0) / (size + 1.0))


def minmax(p):
    p = np.asarray(p, dtype=np.float32)
    return (p - float(p.min())) / max(float(p.max() - p.min()), 1e-8)


def summarize_image_values(values):
    x = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "q10": float(np.quantile(x, 0.10)),
        "q90": float(np.quantile(x, 0.90)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
    }


def self_test():
    gt = np.array([[1, 1, 0], [1, 0, 0]], dtype=bool)
    upright = np.array([[1, 0, 0], [1, 0, 0]], dtype=bool)
    hflip = np.array([[1, 1, 0], [1, 0, 0]], dtype=bool)
    assert 0.0 <= dice(upright, gt) <= 1.0
    assert dice(hflip, gt) > dice(upright, gt)
    assert flip_gap(upright, upright) == 0.0
    assert flip_gap(upright, hflip) > 0.0
    p = np.array([0.1, 0.2, 0.9], dtype=np.float32)
    assert np.allclose(minmax(p), np.array([0.0, 0.125, 1.0]), atol=1e-6)
    assert len(SEEDS) == 6 and len(ARMS) == 3
    print("validation_orientation_diagnostic self-test PASS")


def validate_inputs(a):
    from eloc_results import pairs
    from hosts import COMMITS, clone_commit

    val_root = Path(a.val_root)
    if not val_root.is_dir():
        raise FileNotFoundError(val_root)
    audit_manifest_path = Path(a.audit_manifest)
    if not audit_manifest_path.is_file():
        raise FileNotFoundError(
            f"Locked audit manifest missing: {audit_manifest_path}. "
            "Run the existing external-generalization manifest workflow first."
        )
    locked = json.loads(audit_manifest_path.read_text())
    if "ValidationDataset" not in locked:
        raise ValueError("Audit manifest has no ValidationDataset entry")

    actual = pairs(val_root)
    expected = locked["ValidationDataset"]
    if [list(x) for x in actual] != expected:
        raise ValueError("ValidationDataset differs from the locked audit manifest")
    if len(actual) != 162:
        raise ValueError(f"Expected 162 locked validation images, found {len(actual)}")

    host_commit = clone_commit(a.host_root)
    expected_host_commit = COMMITS["pranetv2"]
    if host_commit != expected_host_commit:
        raise ValueError(
            f"PraNet-V2 host commit mismatch: found {host_commit}, "
            f"expected {expected_host_commit}"
        )

    repo_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()
    return {
        "actual_pairs": actual,
        "manifest_sha256": canonical_sha256([list(x) for x in actual]),
        "audit_manifest_sha256": sha256_file(audit_manifest_path),
        "host_commit": host_commit,
        "repo_commit": repo_commit,
        "script_sha256": sha256_file(Path(__file__).resolve()),
    }


def validate_checkpoints(a, seeds):
    """Preflight every requested checkpoint before starting any GPU inference."""
    root = Path(a.checkpoint_root)
    found = {}
    for seed in seeds:
        for arm in a.arms:
            run_name = f"{arm}_s{seed}"
            checkpoint = root / run_name / "PolypPVT.pth"
            log = Path(a.log_root) / f"logs_{run_name}.txt"
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Missing best-five-set checkpoint: {checkpoint}")
            if not log.is_file():
                raise FileNotFoundError(f"Missing completed training log: {log}")
            log_text = log.read_text(errors="replace")
            if "training finished: 29 epochs" not in log_text or "best five-set mean" not in log_text:
                raise ValueError(f"Training completion / checkpoint-selection evidence missing: {log}")
            if arm == "PRANETV2_FLIP1":
                if "weight EMA: 0.999" not in log_text:
                    raise ValueError(f"Unexpected FLIP1 recipe in {log}")
            else:
                if "weight EMA: off" not in log_text:
                    raise ValueError(f"Expected raw-only weights in {log}")
            found[(arm, seed)] = {
                "checkpoint": str(checkpoint.resolve()),
                "checkpoint_sha256": sha256_file(checkpoint),
                "log": str(log.resolve()),
                "log_sha256": sha256_file(log),
                "checkpoint_selection": "PolypPVT.pth: best five-set benchmark mean",
                "weights_used": "raw model state_dict (not EMA)",
            }
    return found


def run_one(a, arm, seed, host, locked, provenance, ck_info, torch, F, loader_cls, read_gt):
    checkpoint = Path(ck_info["checkpoint"])
    model = host.build()
    state = torch.load(str(checkpoint), map_location="cpu")
    model.load_state_dict(state, strict=True)
    model.cuda().eval().requires_grad_(False)

    val_root = Path(a.val_root)
    mask_dir = val_root / ("masks" if (val_root / "masks").is_dir() else "gt")
    loader = loader_cls(str(val_root / "images") + "/", str(mask_dir) + "/", a.testsize)
    if loader.size != len(locked):
        raise ValueError(f"Loader size mismatch: {loader.size} != {len(locked)}")

    per_image = []
    with torch.inference_mode():
        for i, pair in enumerate(locked):
            expected_image, expected_mask = pair[0], pair[1]
            if Path(loader.images[i]).name != expected_image:
                raise ValueError(f"Image order mismatch at {i}: {loader.images[i]} != {expected_image}")
            if Path(loader.gts[i]).name != expected_mask:
                raise ValueError(f"Mask order mismatch at {i}: {loader.gts[i]} != {expected_mask}")
            x, _, filename = loader.load_data()
            if Path(filename).stem != Path(expected_image).stem:
                raise ValueError(f"Loader filename mismatch: {filename} != {expected_image}")
            gt = read_gt(loader.gts[i])
            if not gt.any():
                raise ValueError(f"Empty validation mask: {expected_mask}")

            x = x.cuda()
            probabilities = []
            raw_masks_gt = []
            raw_masks_352 = []
            for dims in VIEWS:
                view = x.flip(dims) if dims else x
                logits = host.logit(host.heads(model(view)))
                if dims:
                    logits = logits.flip(dims)
                prob_352 = logits.sigmoid()[0, 0].float().cpu().numpy()
                if not np.isfinite(prob_352).all():
                    raise ValueError(f"Nonfinite native prediction: {expected_image} / {arm} / seed {seed}")
                raw_masks_352.append(prob_352 > 0.5)
                prob_gt = F.interpolate(
                    logits, size=gt.shape, mode="bilinear", align_corners=False
                ).sigmoid()[0, 0].float().cpu().numpy()
                if not np.isfinite(prob_gt).all():
                    raise ValueError(f"Nonfinite resized prediction: {expected_image} / {arm} / seed {seed}")
                probabilities.append(prob_gt)
                raw_masks_gt.append(prob_gt >= 0.5)

            probabilities = np.stack(probabilities)
            raw_masks_gt = np.stack(raw_masks_gt)
            raw_masks_352 = np.stack(raw_masks_352)
            norm_masks = np.stack([minmax(p) >= 0.5 for p in probabilities])
            d_norm = [dice(m, gt) for m in norm_masks]
            d_raw = [dice(m, gt) for m in raw_masks_gt]
            h_delta = 100.0 * (d_norm[1] - d_norm[0])
            v_delta = 100.0 * (d_norm[2] - d_norm[0])
            worst_delta = min(h_delta, v_delta)
            row = {
                "image": expected_image,
                "gt_area_fraction": float(np.mean(gt)),
                "upright_dice_norm": d_norm[0],
                "hflip_dice_norm": d_norm[1],
                "vflip_dice_norm": d_norm[2],
                "upright_dice_raw": d_raw[0],
                "hflip_dice_raw": d_raw[1],
                "vflip_dice_raw": d_raw[2],
                "h_delta_pp": h_delta,
                "v_delta_pp": v_delta,
                "mean_flip_delta_pp": 0.5 * (h_delta + v_delta),
                "worst_flip_delta_pp": worst_delta,
                "h_flip_gap_raw_352": flip_gap(raw_masks_352[0], raw_masks_352[1]),
                "v_flip_gap_raw_352": flip_gap(raw_masks_352[0], raw_masks_352[2]),
            }
            per_image.append(row)

    if len(per_image) != 162:
        raise ValueError(f"Expected 162 per-image rows, got {len(per_image)}")

    def mean(key):
        return float(np.mean([r[key] for r in per_image]))

    seed_metrics = {
        "upright_dice_norm": mean("upright_dice_norm"),
        "hflip_dice_norm": mean("hflip_dice_norm"),
        "vflip_dice_norm": mean("vflip_dice_norm"),
        "mean_flip_dice_norm": 0.5 * (mean("hflip_dice_norm") + mean("vflip_dice_norm")),
        "worst_flip_dice_norm": float(np.mean([
            min(r["hflip_dice_norm"], r["vflip_dice_norm"]) for r in per_image
        ])),
        "h_delta_pp": mean("h_delta_pp"),
        "v_delta_pp": mean("v_delta_pp"),
        "mean_flip_delta_pp": mean("mean_flip_delta_pp"),
        "worst_flip_delta_pp": mean("worst_flip_delta_pp"),
        "h_flip_gap_raw_352": mean("h_flip_gap_raw_352"),
        "v_flip_gap_raw_352": mean("v_flip_gap_raw_352"),
        "mean_flip_gap_raw_352": 0.5 * (mean("h_flip_gap_raw_352") + mean("v_flip_gap_raw_352")),
        "large_loss_5pp_rate": float(np.mean([r["worst_flip_delta_pp"] <= -5.0 for r in per_image])),
        "large_loss_10pp_rate": float(np.mean([r["worst_flip_delta_pp"] <= -10.0 for r in per_image])),
        "large_loss_20pp_rate": float(np.mean([r["worst_flip_delta_pp"] <= -20.0 for r in per_image])),
    }
    image_distributions = {
        key: summarize_image_values([r[key] for r in per_image])
        for key in ("h_delta_pp", "v_delta_pp", "mean_flip_delta_pp",
                    "worst_flip_delta_pp", "h_flip_gap_raw_352", "v_flip_gap_raw_352")
    }
    return {
        "arm": arm,
        "seed": seed,
        "checkpoint": ck_info,
        "checkpoint_sha256": ck_info["checkpoint_sha256"],
        "checkpoint_selection": "best five-set benchmark mean; raw PolypPVT.pth",
        "n_images": len(per_image),
        "manifest_sha256": provenance["manifest_sha256"],
        "audit_manifest_sha256": provenance["audit_manifest_sha256"],
        "repo_commit": provenance["repo_commit"],
        "host_commit": provenance["host_commit"],
        "script_sha256": provenance["script_sha256"],
        "device": torch.cuda.get_device_name(0),
        "metric_definitions": {
            "accuracy": "per-view min-max normalized sigmoid map, threshold 0.5, hard Dice",
            "flip_gap": "raw sigmoid > 0.5 at native 352x352 output; 1 - smoothed Dice(upright, flipped-back)",
            "delta": "flipped-view normalized hard Dice minus upright normalized hard Dice, pp",
            "large_loss": "at least one of H/V has <= -5/-10/-20 pp relative to upright",
        },
        "seed_metrics": seed_metrics,
        "per_image_distributions": image_distributions,
        "per_image": per_image,
    }


def run_mode(a):
    import torch
    import torch.nn.functional as F
    from hosts import get_host
    from utils.dataloader import test_dataset
    from eval_dice import read_gt

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; use the two-GPU launcher on the research machine.")
    torch.set_num_threads(1)
    torch.cuda.set_device(0)

    provenance = validate_inputs(a)
    ckpts = validate_checkpoints(a, a.seeds)
    host = get_host("pranetv2", a.host_root)
    host.preflight()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    locked = provenance.pop("actual_pairs")

    for seed in a.seeds:
        for arm in a.arms:
            target = out / arm / f"seed_{seed}.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if not a.resume:
                    raise FileExistsError(f"Refusing to overwrite {target}; use --resume to verify/skip.")
                old = json.loads(target.read_text())
                info = ckpts[(arm, seed)]
                old_script_sha = old.get("script_sha256")
                if (old.get("checkpoint_sha256") != info["checkpoint_sha256"]
                        or old.get("manifest_sha256") != provenance["manifest_sha256"]
                        or old.get("repo_commit") != provenance["repo_commit"]
                        or old.get("host_commit") != provenance["host_commit"]
                        or (old_script_sha is not None
                            and old_script_sha != provenance["script_sha256"])
                        or old.get("arm") != arm or old.get("seed") != seed):
                    raise ValueError(f"Existing result provenance mismatch: {target}")
                print(f"SKIP verified existing {arm} seed {seed}", flush=True)
                continue
            print(f"RUN {arm} seed {seed}: {ckpts[(arm, seed)]['checkpoint']}", flush=True)
            result = run_one(
                a, arm, seed, host, locked, provenance, ckpts[(arm, seed)],
                torch, F, test_dataset, read_gt
            )
            target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            print(
                f"PASS {arm} seed {seed}: "
                f"upright={result['seed_metrics']['upright_dice_norm']:.4f}, "
                f"mean H/V delta={result['seed_metrics']['mean_flip_delta_pp']:+.3f} pp, "
                f"mean raw flip gap={result['seed_metrics']['mean_flip_gap_raw_352']:.4f}",
                flush=True,
            )
            del result
            torch.cuda.empty_cache()
    print("All requested seed/arm runs completed.")


def paired_comparison(new_values, ref_values):
    from seed_summary import t_crit, t_pvalue, perm_pvalue

    new_values = np.asarray(new_values, dtype=np.float64)
    ref_values = np.asarray(ref_values, dtype=np.float64)
    d = new_values - ref_values
    n = len(d)
    se = float(d.std(ddof=1) / math.sqrt(n))
    t_stat = float(d.mean() / se) if se > 0 else (float("inf") if d.mean() != 0 else 0.0)
    margin = float(t_crit(n - 1) * se)
    return {
        "n_seeds": n,
        "new_minus_reference_by_seed": [float(x) for x in d],
        "mean_delta": float(d.mean()),
        "sd_delta": float(d.std(ddof=1)),
        "ci95": [float(d.mean() - margin), float(d.mean() + margin)],
        "paired_t_p": float(t_pvalue(t_stat, n - 1)) if se > 0 else (0.0 if d.mean() != 0 else 1.0),
        "exact_permutation_p": float(perm_pvalue(new_values, ref_values)),
    }


def aggregate_mode(a):
    out = Path(a.out)
    results = {}
    for arm in ARMS:
        results[arm] = {}
        for seed in SEEDS:
            path = out / arm / f"seed_{seed}.json"
            if not path.is_file():
                raise FileNotFoundError(f"Missing result {path}")
            data = json.loads(path.read_text())
            if data["arm"] != arm or data["seed"] != seed or data["n_images"] != 162:
                raise ValueError(f"Invalid result identity/coverage: {path}")
            results[arm][seed] = data

    manifests = {d["manifest_sha256"] for arm in ARMS for d in results[arm].values()}
    hosts = {d["host_commit"] for arm in ARMS for d in results[arm].values()}
    repos = {d["repo_commit"] for arm in ARMS for d in results[arm].values()}
    # Early diagnostic runs omitted script_sha256 from each per-seed JSON even
    # though validate_inputs() computed it. Accept that legacy format without
    # rerunning inference, but never combine two different recorded script hashes.
    recorded_scripts = {
        d.get("script_sha256")
        for arm in ARMS for d in results[arm].values()
        if d.get("script_sha256") is not None
    }
    if len(manifests) != 1 or len(hosts) != 1 or len(repos) != 1 or len(recorded_scripts) > 1:
        raise ValueError("Mixed validation manifests, host commits, research code commits, or script hashes")
    script_sha256 = next(iter(recorded_scripts), None)
    script_sha256_coverage = sum(
        d.get("script_sha256") is not None
        for arm in ARMS for d in results[arm].values()
    )
    script_sha256_complete = script_sha256_coverage == len(ARMS) * len(SEEDS)

    arm_summary = {}
    for arm in ARMS:
        arm_summary[arm] = {}
        for metric in SEED_METRICS:
            vals = np.array([results[arm][s]["seed_metrics"][metric] for s in SEEDS], dtype=np.float64)
            arm_summary[arm][metric] = {
                "mean_across_seeds": float(vals.mean()),
                "sd_across_seeds": float(vals.std(ddof=1)),
                "by_seed": [float(x) for x in vals],
            }

    comparisons = {}
    for new_arm, ref_arm in COMPARISONS:
        key = f"{new_arm}_minus_{ref_arm}"
        comparisons[key] = {
            metric: paired_comparison(
                [results[new_arm][s]["seed_metrics"][metric] for s in SEEDS],
                [results[ref_arm][s]["seed_metrics"][metric] for s in SEEDS],
            )
            for metric in SEED_METRICS
        }

    payload = {
        "title": "Matched PraNet-V2 validation orientation diagnostic",
        "arms": list(ARMS),
        "seeds": list(SEEDS),
        "n_images": 162,
        "checkpoint_rule": "PolypPVT.pth: best five-benchmark-set checkpoint; raw weights, not EMA",
        "manifest_sha256": next(iter(manifests)),
        "host_commit": next(iter(hosts)),
        "repo_commit": next(iter(repos)),
        "script_sha256": script_sha256,
        "script_sha256_coverage": script_sha256_coverage,
        "script_sha256_complete": script_sha256_complete,
        "primary_metrics": list(PRIMARY_METRICS),
        "secondary_metrics": [m for m in SEED_METRICS if m not in PRIMARY_METRICS],
        "statistics": (
            "Seed is the unit of inference (n=6), paired by seed. 95% paired-t CI and "
            "the exact 2n-split permutation p-value used by seed_summary.py. "
            "Per-image distributions are descriptive; no image-level independent CI."
        ),
        "grouping_caveat": (
            "No patient/video grouping key is supplied in the locked image manifest. "
            "Do not treat the 162 image rows as independent subjects."
        ),
        "arm_summary": arm_summary,
        "paired_comparisons": comparisons,
        "per_seed_result_paths": {
            arm: {str(seed): str(out / arm / f"seed_{seed}.json") for seed in SEEDS}
            for arm in ARMS
        },
    }
    (out / "summary.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")

    # Flat per-image CSV for further inspection; rows are descriptive, not independent replicates.
    csv_path = out / "per_image_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        fields = ["arm", "seed"] + list(IMAGE_FIELDS) + ["image", "gt_area_fraction"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for arm in ARMS:
            for seed in SEEDS:
                for row in results[arm][seed]["per_image"]:
                    writer.writerow({
                        "arm": arm,
                        "seed": seed,
                        **{k: row[k] for k in IMAGE_FIELDS},
                        "image": row["image"],
                        "gt_area_fraction": row["gt_area_fraction"],
                    })

    def fmt(mean, sd, scale=1.0, digits=3):
        return f"{mean*scale:.{digits}f} ± {sd*scale:.{digits}f}"

    lines = [
        "# Matched PraNet-V2 validation orientation diagnostic",
        "",
        "## Protocol and scope",
        "",
        "- 162 locked validation images; six paired seeds; three existing arms.",
        "- Checkpoint: raw `PolypPVT.pth` (best five-benchmark-set checkpoint) for every arm/seed.",
        "- No validation-set checkpoint selection, training, threshold tuning, or test-time augmentation.",
        "- Per-view accuracy: per-image min-max normalized sigmoid map, threshold 0.5, hard Dice.",
        "- Flip gap: raw sigmoid threshold > 0.5; `1 - Dice(upright, flipped-back)` with the repository's +1 smoothing.",
        "- Lower flip gap means more self-consistency; it does not by itself mean more accurate segmentation.",
        "- Seed is the inferential unit (`n=6`); image distributions are descriptive only.",
        "- No patient/video grouping key is present in the locked manifest; no image-level independent CI is reported.",
        "",
        "## Arm summaries",
        "",
        "| Arm | Upright Dice | Mean H/V Dice | Worst H/V Dice | Mean H/V flip gap | Mean H/V Dice delta | Images with any view loss ≥10 pp |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        s = arm_summary[arm]
        lines.append(
            f"| {arm} | {fmt(s['upright_dice_norm']['mean_across_seeds'], s['upright_dice_norm']['sd_across_seeds'], 100)}% "
            f"| {fmt(s['mean_flip_dice_norm']['mean_across_seeds'], s['mean_flip_dice_norm']['sd_across_seeds'], 100)}% "
            f"| {fmt(s['worst_flip_dice_norm']['mean_across_seeds'], s['worst_flip_dice_norm']['sd_across_seeds'], 100)}% "
            f"| {fmt(s['mean_flip_gap_raw_352']['mean_across_seeds'], s['mean_flip_gap_raw_352']['sd_across_seeds'], 100)}% "
            f"| {fmt(s['mean_flip_delta_pp']['mean_across_seeds'], s['mean_flip_delta_pp']['sd_across_seeds'])} pp "
            f"| {fmt(s['large_loss_10pp_rate']['mean_across_seeds'], s['large_loss_10pp_rate']['sd_across_seeds'], 100)}% |"
        )
    lines += [
        "",
        "## Paired comparisons",
        "",
        "Each row is `new arm − reference arm`; positive is better for Dice/delta, but worse for flip gap and loss rates. "
        "Intervals and p-values are computed across six paired seed-level values, not 972 image rows.",
        "",
        "| Comparison | Metric | Mean difference | 95% paired-t CI | Exact permutation p |",
        "|---|---|---:|---:|---:|",
    ]
    for comp, metrics in comparisons.items():
        for metric in PRIMARY_METRICS + ("worst_flip_dice_norm", "worst_flip_delta_pp", "large_loss_10pp_rate"):
            r = metrics[metric]
            scale = 100.0 if metric in ("upright_dice_norm", "mean_flip_gap_raw_352",
                                       "worst_flip_dice_norm", "large_loss_10pp_rate") else 1.0
            unit = "%" if scale == 100.0 else " pp"
            mean = r["mean_delta"] * scale
            lo, hi = [x * scale for x in r["ci95"]]
            lines.append(
                f"| {comp} | {metric} | {mean:+.3f}{unit} | [{lo:+.3f}, {hi:+.3f}] | "
                f"{r['exact_permutation_p']:.4f} |"
            )
    lines += [
        "",
        "## Interpretation constraints",
        "",
        "- A reduction in flip gap without preserved/improved H/V Dice is increased consistency without demonstrated accuracy improvement.",
        "- A smaller negative `mean_flip_delta_pp`, higher `worst_flip_dice_norm`, and lower `large_loss_10pp_rate` together support improved orientation robustness.",
        "- The six seeds are the statistical replicates. Per-image quantiles and severe-loss rates describe this fixed validation set.",
        "- The existing best-five-set checkpoint rule is retained for comparability with the paper tables; these results do not repair the benchmark-based checkpoint-selection limitation.",
        "- No multiplicity correction is applied across secondary metrics; treat them as diagnostic.",
        "",
        "## Provenance",
        "",
        f"- Validation manifest SHA-256: `{payload['manifest_sha256']}`",
        f"- PraNet-V2 host commit: `{payload['host_commit']}`",
        f"- Research repository commit: `{payload['repo_commit']}`",
        f"- Diagnostic script SHA-256: `{payload['script_sha256'] or 'not recorded in legacy per-seed outputs'}`",
        f"- Script-hash coverage: {payload['script_sha256_coverage']}/{len(ARMS) * len(SEEDS)} seed outputs",
        f"- Raw per-image metrics: `per_image_metrics.csv`",
        f"- Full per-seed outputs: `ARM/seed_N.json`",
        "",
    ]
    (out / "report.md").write_text("\n".join(lines))
    print(f"PASS: wrote {out / 'summary.json'}, {out / 'report.md'}, and {csv_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true", help="run requested arm/seed inference")
    mode.add_argument("--aggregate", action="store_true", help="aggregate all 18 completed arm/seed results")
    mode.add_argument("--self-test", action="store_true", help="run CPU metric self-tests")
    p.add_argument("--out", default="runs/validation_orientation_3arm_2026-12-12")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    p.add_argument("--checkpoint-root", default="./model_pth")
    p.add_argument("--log-root", default=".")
    p.add_argument("--val-root", default="./dataset/ValidationDataset")
    p.add_argument("--audit-manifest", default="runs/external_generalization_s1/manifest.json")
    p.add_argument("--host-root", default="../PraNet-V2/binary_seg")
    p.add_argument("--testsize", type=int, default=352)
    p.add_argument("--resume", action="store_true", help="verify and skip existing matching seed/arm outputs")
    a = p.parse_args()

    if a.self_test:
        self_test()
    elif a.run:
        run_mode(a)
    else:
        aggregate_mode(a)


if __name__ == "__main__":
    main()