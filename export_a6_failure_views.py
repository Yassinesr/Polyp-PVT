#!/usr/bin/env python3
"""Read-only export of A6 per-view predictions for the five worst and five best
ValidationDataset fusion cases.

Run from the Polyp-PVT research repository root:
    python export_a6_failure_views.py

Reads the existing A6 checkpoint, manifests, ValidationDataset and committed per-image JSON.
Does not train, edit, move, or overwrite the dataset/checkpoint/research outputs.
Writes a new directory under runs/ only; refuses to overwrite it.
"""
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import eval_dice as ev
from audit_external_generalization import manifest, verify
from eloc_results import digest
from lib.binary_attention import install
from probe_flip_robustness import VIEWS, measure
from utils.dataloader import test_dataset


def hard_dice(pred, gt):
    pred = np.asarray(pred, dtype=bool)
    gt = np.asarray(gt, dtype=bool)
    return float((2 * np.count_nonzero(pred & gt) + 1e-8) /
                 (np.count_nonzero(pred) + np.count_nonzero(gt) + 1e-8))


def write_png(path, array):
    array = np.asarray(array)
    if array.dtype == bool:
        array = array.astype(np.uint8) * 255
    elif array.max(initial=0) <= 1.0:
        array = np.clip(array * 255.0, 0, 255).astype(np.uint8)
    else:
        array = np.clip(array, 0, 255).astype(np.uint8)
    if not cv2.imwrite(str(path), array):
        raise IOError("Could not write " + str(path))


def main():
    source_json = Path("research/measurements/A6_validation_per_image_2026-12-12.json")
    test_root = Path(os.environ.get("ELOC_TEST", "dataset/TestDataset"))
    val_root = Path("dataset/ValidationDataset")
    host_root = os.environ.get("PRANETV2_ROOT", "../PraNet-V2/binary_seg")
    output = Path("runs/failure_views_A6_8ed874")

    if not source_json.is_file():
        raise FileNotFoundError(source_json)
    if output.exists():
        raise FileExistsError("Refusing to overwrite " + str(output))

    rows = json.loads(source_json.read_text())
    if len(rows) != 162:
        raise ValueError(f"Expected 162 validation rows, found {len(rows)}")
    if len({Path(r["image"]).stem for r in rows}) != len(rows):
        raise ValueError("Duplicate image stems in ValidationDataset.json")

    # Select cases for retrospective visualization only; no model/threshold selection.
    ranked = sorted(rows, key=lambda r: r["mean_fusion"] - r["upright"])
    selected = {}
    for rank, row in enumerate(ranked[:5], 1):
        selected[Path(row["image"]).stem] = ("worst", rank, row)
    for rank, row in enumerate(reversed(ranked[-5:]), 1):
        selected[Path(row["image"]).stem] = ("best", rank, row)

    # Reuse the audit's strict provenance checks before loading the checkpoint.
    audit_root = Path("runs/external_generalization_s1")
    protocol_path = audit_root / "protocol.json"
    audit_result_path = audit_root / "A6" / "result.json"
    complete_path = audit_root / "A6" / "COMPLETE"
    for required in (protocol_path, audit_result_path, complete_path,
                     audit_root / "manifest.json"):
        if not required.is_file():
            raise FileNotFoundError(required)
    protocol = json.loads(protocol_path.read_text())
    audit_result = json.loads(audit_result_path.read_text())
    if protocol.get("evaluator_sha256") != digest(Path("eval_dice.py")):
        raise ValueError("Current eval_dice.py differs from the recorded audit evaluator")
    _, original_manifest = manifest(test_root)
    host, checkpoint, checkpoint_sha, mode, prior = verify(
        "A6", original_manifest, host_root
    )
    if audit_result.get("checkpoint_sha256") != checkpoint_sha:
        raise ValueError("A6 result.json checkpoint provenance mismatch")
    if audit_result.get("manifest_sha256") != digest(audit_root / "manifest.json"):
        raise ValueError("A6 result.json manifest provenance mismatch")
    if audit_result.get("protocol_sha256") != digest(protocol_path):
        raise ValueError("A6 result.json protocol provenance mismatch")
    if audit_result.get("attention_mode") != mode:
        raise ValueError("A6 result.json attention-mode mismatch")
    # Check that the uploaded per-image JSON aggregates to the companion result.
    aggregate = audit_result["sets"]["ValidationDataset"]
    for key in ("upright", "mean_fusion", "pixel_oracle", "mDice", "mIoU"):
        observed = float(np.mean([r[key] for r in rows]))
        if abs(observed - aggregate[key]) > 2e-6:
            raise ValueError(f"ValidationDataset.json aggregate mismatch: {key}")
    if not checkpoint_sha.startswith("8ed874497228"):
        raise ValueError("Unexpected A6 checkpoint SHA: " + checkpoint_sha)
    if mode != "legacy":
        raise ValueError("A6 should use legacy attention, found " + mode)

    model = host.build()
    install(model, mode)
    state = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(state, strict=True)
    model.cuda().eval().requires_grad_(False)

    mask_dir = val_root / ("masks" if (val_root / "masks").is_dir() else "gt")
    loader = test_dataset(str(val_root / "images") + "/",
                          str(mask_dir) + "/", 352)
    if loader.size != len(rows):
        raise ValueError(f"Loader has {loader.size} images; JSON has {len(rows)}")

    row_by_stem = {Path(r["image"]).stem: r for r in rows}
    manifest_stems = {Path(item[0]).stem for item in original_manifest["validation"]}
    if set(row_by_stem) != manifest_stems:
        raise ValueError("Per-image JSON names differ from the locked validation manifest")
    output.mkdir(parents=True, exist_ok=False)
    ev.set_thresholds("matlab")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)

    exported = []
    with torch.inference_mode():
        for i in range(loader.size):
            x, _, filename = loader.load_data()
            stem = Path(filename).stem
            if stem not in selected:
                continue
            if stem not in row_by_stem:
                raise ValueError("Loader/JSON mismatch: " + filename)

            role, rank, expected = selected[stem]
            gt_path = Path(loader.gts[i])
            if gt_path.stem != stem:
                raise ValueError("Loader image/mask order mismatch: " + filename)
            gt = ev.read_gt(str(gt_path))
            if not gt.any():
                raise ValueError("Empty mask: " + filename)

            x = x.cuda()
            probabilities = []
            for dims in VIEWS:  # (), (-1,) horizontal, (-2,) vertical
                view = x.flip(dims) if dims else x
                logits = host.logit(host.heads(model(view)))
                if dims:
                    logits = logits.flip(dims)
                prob = F.interpolate(
                    logits, size=gt.shape, mode="bilinear", align_corners=False
                ).sigmoid()[0, 0].cpu().numpy()
                if not np.isfinite(prob).all():
                    raise ValueError("Nonfinite prediction: " + filename)
                probabilities.append(prob)

            probabilities = np.stack(probabilities).astype(np.float32)
            reproduced = measure(probabilities, gt)
            for key in ("upright", "mean_fusion", "pixel_oracle"):
                if abs(reproduced[key] - expected[key]) > 2e-4:
                    raise ValueError(
                        f"Reproduction mismatch {filename} {key}: "
                        f"{reproduced[key]} vs {expected[key]}"
                    )

            normalized = []
            for p in probabilities:
                span = float(p.max() - p.min())
                normalized.append((p - p.min()) / max(span, 1e-8))
            normalized = np.stack(normalized).astype(np.float32)
            hard = normalized >= 0.5
            fused = normalized.mean(axis=0) >= 0.5
            oracle = (hard == gt[None, ...]).any(axis=0)
            oracle_mask = np.where(oracle, gt, ~gt)

            labels = ("upright", "hflip", "vflip")
            for label, p, mask in zip(labels, normalized, hard):
                write_png(output / f"{stem}_{label}_prob.png", p)
                write_png(output / f"{stem}_{label}_mask.png", mask)
            write_png(output / f"{stem}_gt.png", gt)
            write_png(output / f"{stem}_mean_fusion_mask.png", fused)
            write_png(output / f"{stem}_pixel_oracle_mask.png", oracle_mask)

            # Preserve float predictions for exact downstream analysis.
            np.savez_compressed(
                output / f"{stem}_views.npz",
                raw_probabilities=probabilities,
                normalized_probabilities=normalized,
                hard_masks=hard.astype(np.uint8),
                mean_fusion_mask=fused.astype(np.uint8),
                pixel_oracle_mask=oracle_mask.astype(np.uint8),
                ground_truth=gt.astype(np.uint8),
            )

            # Save the original RGB image separately; masks remain at GT resolution.
            from PIL import Image
            Image.open(loader.images[i]).convert("RGB").save(
                output / f"{stem}_image.png"
            )

            item = {
                "image": expected["image"],
                "role": role,
                "rank": rank,
                "checkpoint_sha256": checkpoint_sha,
                "per_view_hard_dice": {
                    label: hard_dice(mask, gt)
                    for label, mask in zip(labels, hard)
                },
                "reproduced": reproduced,
                "expected_fusion_delta_pp": 100.0 * (
                    expected["mean_fusion"] - expected["upright"]
                ),
                "exported_fusion_delta_pp": 100.0 * (
                    reproduced["mean_fusion"] - reproduced["upright"]
                ),
            }
            exported.append(item)
            print(
                f"{role:5s} #{rank} {filename}: "
                f"U/H/V={item['per_view_hard_dice']['upright']:.4f}/"
                f"{item['per_view_hard_dice']['hflip']:.4f}/"
                f"{item['per_view_hard_dice']['vflip']:.4f}; "
                f"fusion delta={item['exported_fusion_delta_pp']:+.3f} pp",
                flush=True,
            )

    if len(exported) != 10:
        raise ValueError(f"Expected 10 exported cases, got {len(exported)}")

    manifest_out = {
        "checkpoint_sha256": checkpoint_sha,
        "attention_mode": mode,
        "source_json_sha256": hashlib.sha256(source_json.read_bytes()).hexdigest(),
        "source_manifest_sha256": digest(Path("runs/external_generalization_s1/manifest.json")),
        "protocol_sha256": digest(Path("runs/external_generalization_s1/protocol.json")),
        "validation_count": loader.size,
        "exported_count": len(exported),
        "selection": "five worst and five best mean_fusion-minus-upright cases",
        "scope": "read-only retrospective visualization; no training or dataset changes",
        "cases": exported,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest_out, indent=2, allow_nan=False) + "\n"
    )
    print("\nPASS: exported 10 cases to", output)
    print("No dataset, checkpoint, or existing audit artifact was modified.")


if __name__ == "__main__":
    main()