#!/usr/bin/env python
"""Select best checkpoint based on ValidationDataset performance.

Creates PolypPVT_val.pth symlink for each seed pointing to the best epoch
checkpoint selected on ValidationDataset Dice.

Usage:
  python select_val_checkpoints.py --arms PVT_FLIP1 PRANETV2_FLIP1
  python select_val_checkpoints.py --arms PVT_FLIP1 --seeds 1,2,3
"""
import os
import argparse
import torch
import numpy as np
from tqdm import tqdm

from hosts import get_host
from utils.dataloader import test_dataset
from Train_noaug import test as compute_dice


def evaluate_checkpoint(checkpoint_path, host, val_image_root, val_gt_root, device):
    """Evaluate one checkpoint on validation set.

    Returns:
        mean_dice: float, mean Dice over validation images
    """
    # Load model
    model = host.build().to(device)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    # Evaluate
    dice = compute_dice(model, val_image_root, val_gt_root, host)

    return dice


def select_best_checkpoint(checkpoint_dir, host, val_image_root, val_gt_root, device):
    """Find best epoch checkpoint on validation set.

    Args:
        checkpoint_dir: Directory with per-epoch checkpoints
        host: Host object
        val_image_root, val_gt_root: Validation dataset paths
        device: torch device

    Returns:
        best_epoch: int, best epoch number
        best_dice: float, validation Dice at best epoch
    """
    # Find all epoch checkpoints
    epoch_checkpoints = []
    for fname in os.listdir(checkpoint_dir):
        if fname.startswith('PolypPVT-') and fname.endswith('.pth'):
            # Extract epoch number from PolypPVT-{epoch}.pth
            try:
                epoch = int(fname.split('-')[1].split('.')[0])
                epoch_checkpoints.append((epoch, os.path.join(checkpoint_dir, fname)))
            except (ValueError, IndexError):
                continue

    if not epoch_checkpoints:
        print(f"    WARNING: No epoch checkpoints found in {checkpoint_dir}")
        print(f"    Looking for PolypPVT-*.pth files")
        return None, None

    epoch_checkpoints.sort()  # Sort by epoch
    print(f"    Found {len(epoch_checkpoints)} epoch checkpoints")

    # Evaluate each
    best_epoch = None
    best_dice = -1.0

    for epoch, checkpoint_path in tqdm(epoch_checkpoints, desc="    Evaluating epochs"):
        dice = evaluate_checkpoint(checkpoint_path, host, val_image_root, val_gt_root, device)

        if dice > best_dice:
            best_dice = dice
            best_epoch = epoch

    return best_epoch, best_dice


def main():
    parser = argparse.ArgumentParser(description='Select checkpoints on ValidationDataset')
    parser.add_argument('--arms', type=str, nargs='+', required=True,
                       help='Checkpoint prefixes (e.g., PVT_FLIP1 PRANETV2_FLIP1)')
    parser.add_argument('--seeds', type=str, default='1,2,3,4,5,6',
                       help='Seeds to process (comma-separated)')
    parser.add_argument('--val_path', type=str, default='./dataset/ValidationDataset',
                       help='Validation dataset path')
    parser.add_argument('--device', type=str, default=None,
                       help='Device (cuda:0, cuda:1, cpu)')
    parser.add_argument('--dry_run', action='store_true',
                       help='Show what would be selected without creating symlinks')

    args = parser.parse_args()

    # Setup device
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    print(f"Using device: {device}")

    # Validation dataset
    val_image_root = os.path.join(args.val_path, 'images') + '/'
    val_gt_root = os.path.join(args.val_path, 'masks') + '/'

    if not os.path.isdir(val_image_root):
        print(f"ERROR: Validation images not found: {val_image_root}")
        return 1

    seeds = [int(s.strip()) for s in args.seeds.split(',')]

    # Process each arm
    for arm_prefix in args.arms:
        print(f"\nProcessing {arm_prefix}...")

        # Determine host
        if 'PVT' in arm_prefix.upper() and 'PRANET' not in arm_prefix.upper():
            host = get_host('polyppvt')
        elif 'PRANET' in arm_prefix.upper():
            host = get_host('pranetv2')
        else:
            print(f"  ERROR: Cannot determine host from arm prefix: {arm_prefix}")
            continue

        for seed in seeds:
            arm_name = f"{arm_prefix}_s{seed}"
            checkpoint_dir = f'./model_pth/{arm_name}'

            if not os.path.isdir(checkpoint_dir):
                print(f"  WARNING: Checkpoint directory not found: {checkpoint_dir}")
                continue

            print(f"  Seed {seed} ({arm_name})...")

            # Select best checkpoint
            best_epoch, best_dice = select_best_checkpoint(
                checkpoint_dir, host, val_image_root, val_gt_root, device
            )

            if best_epoch is None:
                print(f"    ERROR: Could not select checkpoint")
                continue

            print(f"    Best epoch: {best_epoch}, Validation Dice: {best_dice:.4f}")

            # Create symlink
            best_checkpoint = os.path.join(checkpoint_dir, f'PolypPVT-{best_epoch}.pth')
            symlink_path = os.path.join(checkpoint_dir, 'PolypPVT_val.pth')

            if args.dry_run:
                print(f"    [DRY RUN] Would create: {symlink_path} -> PolypPVT-{best_epoch}.pth")
            else:
                # Remove existing symlink if present
                if os.path.islink(symlink_path) or os.path.exists(symlink_path):
                    os.remove(symlink_path)

                # Create relative symlink
                os.symlink(f'PolypPVT-{best_epoch}.pth', symlink_path)
                print(f"    Created: {symlink_path} -> PolypPVT-{best_epoch}.pth")

    print("\nComplete!")

    if args.dry_run:
        print("\nThis was a dry run. Use without --dry_run to create symlinks.")

    return 0


if __name__ == '__main__':
    exit(main())
