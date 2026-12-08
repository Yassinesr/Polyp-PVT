#!/usr/bin/env python
"""Evaluate checkpoints on ValidationDataset - standalone version.

Does not import Train_noaug to avoid dependency issues.
"""
import os
import argparse
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
from tqdm import tqdm

from hosts import get_host


def compute_dice(pred_mask, gt_mask, smooth=1.0):
    """Compute Dice coefficient between binary masks.

    Args:
        pred_mask: (H, W) numpy array, binary
        gt_mask: (H, W) numpy array, binary
        smooth: smoothing factor

    Returns:
        dice: float
    """
    pred_flat = pred_mask.flatten()
    gt_flat = gt_mask.flatten()

    intersection = (pred_flat * gt_flat).sum()
    union = pred_flat.sum() + gt_flat.sum()

    dice = (2.0 * intersection + smooth) / (union + smooth)
    return dice


def load_image(image_path):
    """Load and preprocess image for model input.

    Returns:
        image_tensor: (1, 3, 352, 352) tensor
    """
    img = Image.open(image_path).convert('RGB')
    img = img.resize((352, 352), Image.BILINEAR)
    img = np.array(img).astype(np.float32) / 255.0

    # ImageNet normalization
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = (img - mean) / std

    # HWC -> CHW
    img = img.transpose(2, 0, 1)

    # Add batch dimension
    img_tensor = torch.from_numpy(img).unsqueeze(0)

    return img_tensor


def load_mask(mask_path):
    """Load ground truth mask.

    Returns:
        mask: (H, W) numpy array, binary
    """
    mask = Image.open(mask_path).convert('L')
    mask = mask.resize((352, 352), Image.NEAREST)
    mask = np.array(mask).astype(np.float32) / 255.0
    mask_binary = (mask > 0.5).astype(np.float32)

    return mask_binary


def evaluate_checkpoint(checkpoint_path, host, val_image_root, val_gt_root, device):
    """Evaluate one checkpoint on validation set.

    Returns:
        mean_dice: float
    """
    # Load model
    model = host.build().to(device)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    # Get image list
    image_files = sorted([f for f in os.listdir(val_image_root)
                         if f.endswith('.png') or f.endswith('.jpg')])

    dice_scores = []

    with torch.no_grad():
        for img_file in image_files:
            # Load image and mask
            img_path = os.path.join(val_image_root, img_file)
            mask_path = os.path.join(val_gt_root, img_file)

            if not os.path.exists(mask_path):
                continue

            image = load_image(img_path).to(device)
            gt_mask = load_mask(mask_path)

            # Forward pass
            heads = host.heads(model(image))
            logit = host.logit(heads)
            prob = torch.sigmoid(logit).squeeze().cpu().numpy()
            pred_mask = (prob > 0.5).astype(np.float32)

            # Compute Dice
            dice = compute_dice(pred_mask, gt_mask)
            dice_scores.append(dice)

    mean_dice = np.mean(dice_scores)
    return mean_dice


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arms', type=str, nargs='+', required=True)
    parser.add_argument('--seeds', type=str, default='1,2,3,4,5,6')
    parser.add_argument('--val_path', type=str, default='./dataset/ValidationDataset')
    parser.add_argument('--device', type=str, default=None)

    args = parser.parse_args()

    # Setup device
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    print(f"Using device: {device}")

    val_image_root = os.path.join(args.val_path, 'images') + '/'
    val_gt_root = os.path.join(args.val_path, 'masks') + '/'

    if not os.path.isdir(val_image_root):
        # Try 'gt' instead of 'masks'
        val_gt_root = os.path.join(args.val_path, 'gt') + '/'
        if not os.path.isdir(val_gt_root):
            print(f"ERROR: Validation dataset not found")
            return 1

    n_val = len([f for f in os.listdir(val_image_root) if f.endswith(('.png', '.jpg'))])
    print(f"Validation dataset: {args.val_path} ({n_val} images)")

    seeds = [int(s.strip()) for s in args.seeds.split(',')]
    summary = []

    for arm_prefix in args.arms:
        print(f"\n{'='*60}")
        print(f"{arm_prefix}")
        print('='*60)

        # Determine host
        if 'PVT' in arm_prefix.upper() and 'PRANET' not in arm_prefix.upper():
            host = get_host('polyppvt')
        elif 'PRANET' in arm_prefix.upper():
            host = get_host('pranetv2')
        else:
            print(f"ERROR: Cannot determine host")
            continue

        for seed in seeds:
            arm_name = f"{arm_prefix}_s{seed}"
            checkpoint_dir = f'./model_pth/{arm_name}'

            if not os.path.isdir(checkpoint_dir):
                print(f"WARNING: {checkpoint_dir} not found")
                continue

            print(f"\n{arm_name}:")

            # Find available checkpoints
            available = []
            for fname in ['last.pth', 'PolypPVT.pth', 'PolypPVT_indomain.pth']:
                fpath = os.path.join(checkpoint_dir, fname)
                if os.path.exists(fpath):
                    available.append((fname, fpath))

            if not available:
                print(f"  ERROR: No checkpoints found")
                continue

            # Evaluate each
            results = {}
            best_name = None
            best_dice = -1.0

            for fname, fpath in available:
                print(f"  Evaluating {fname}...", end=' ', flush=True)
                dice = evaluate_checkpoint(fpath, host, val_image_root, val_gt_root, device)
                results[fname] = dice
                print(f"ValidationDice: {dice:.4f}")

                if dice > best_dice:
                    best_dice = dice
                    best_name = fname

            print(f"  -> SELECTED: {best_name} (ValidationDice: {best_dice:.4f})")

            # Create symlink
            symlink = os.path.join(checkpoint_dir, 'PolypPVT_val.pth')

            if os.path.islink(symlink):
                os.remove(symlink)
            elif os.path.exists(symlink):
                print(f"  WARNING: {symlink} exists (not a symlink), skipping")
                continue

            os.symlink(best_name, symlink)
            print(f"  Created: PolypPVT_val.pth -> {best_name}")

            summary.append({
                'arm': arm_name,
                'selected': best_name,
                'val_dice': best_dice,
                'all': results
            })

    # Print summary
    print(f"\n{'='*60}")
    print("SUMMARY - Validation-Selected Checkpoints")
    print('='*60)
    print(f"{'Arm':<25} {'Selected':<30} {'ValDice':>8}")
    print('-'*60)
    for e in summary:
        print(f"{e['arm']:<25} {e['selected']:<30} {e['val_dice']:>8.4f}")

    # Save to file
    with open('validation_checkpoint_selection.txt', 'w') as f:
        f.write("Validation-Based Checkpoint Selection\n")
        f.write(f"Validation dataset: {args.val_path} ({n_val} images)\n\n")
        f.write(f"{'Arm':<25} {'Selected':<30} {'ValDice':>8}\n")
        f.write('-'*60 + '\n')
        for e in summary:
            f.write(f"{e['arm']:<25} {e['selected']:<30} {e['val_dice']:>8.4f}\n")
        f.write("\n\nDetailed Results:\n")
        for e in summary:
            f.write(f"\n{e['arm']}:\n")
            for ckpt, dice in e['all'].items():
                mark = " <- SELECTED" if ckpt == e['selected'] else ""
                f.write(f"  {ckpt:30s} {dice:.4f}{mark}\n")

    print(f"\nSaved to: validation_checkpoint_selection.txt")
    print("\nComplete!")
    return 0


if __name__ == '__main__':
    exit(main())
