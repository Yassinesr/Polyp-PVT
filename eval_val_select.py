#!/usr/bin/env python
"""Evaluate available checkpoints on ValidationDataset and select best.

Since per-epoch checkpoints don't exist, we evaluate:
- last.pth (final epoch)
- PolypPVT.pth (test-oracle selected, ignore this criterion)
- PolypPVT_indomain.pth (Kvasir+ClinicDB selected, if exists)

Select the checkpoint with highest ValidationDataset Dice.

Usage:
  python eval_val_select.py --arms PVT_FLIP1 PRANETV2_FLIP1
"""
import os
import argparse
import torch
import numpy as np

from hosts import get_host
from Train_noaug import test as compute_dice


def evaluate_available_checkpoints(checkpoint_dir, host, val_image_root, val_gt_root, device):
    """Evaluate all available checkpoints in directory on validation set.

    Returns:
        best_name: str, name of best checkpoint file
        best_dice: float, validation Dice
        all_results: dict of {checkpoint_name: dice}
    """
    # Find available checkpoints
    available = []
    for fname in ['last.pth', 'PolypPVT.pth', 'PolypPVT_indomain.pth']:
        path = os.path.join(checkpoint_dir, fname)
        if os.path.exists(path):
            available.append((fname, path))

    if not available:
        return None, None, {}

    print(f"    Found {len(available)} checkpoints to evaluate")

    # Evaluate each
    results = {}
    best_name = None
    best_dice = -1.0

    for fname, fpath in available:
        # Load model
        model = host.build().to(device)
        state = torch.load(fpath, map_location=device)
        model.load_state_dict(state)
        model.eval()

        # Evaluate on validation set
        dice = compute_dice(model, val_image_root, val_gt_root, host)
        results[fname] = dice

        print(f"      {fname:30s} ValidationDice: {dice:.4f}")

        if dice > best_dice:
            best_dice = dice
            best_name = fname

    return best_name, best_dice, results


def main():
    parser = argparse.ArgumentParser(description='Select best checkpoint on ValidationDataset')
    parser.add_argument('--arms', type=str, nargs='+', required=True,
                       help='Checkpoint prefixes (e.g., PVT_FLIP1 PRANETV2_FLIP1)')
    parser.add_argument('--seeds', type=str, default='1,2,3,4,5,6',
                       help='Seeds to process (comma-separated)')
    parser.add_argument('--val_path', type=str, default='./dataset/ValidationDataset',
                       help='Validation dataset path')
    parser.add_argument('--device', type=str, default=None,
                       help='Device (cuda:0, cuda:1, cpu)')

    args = parser.parse_args()

    # Setup device
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    print(f"Using device: {device}")

    # Validation dataset paths
    val_image_root = os.path.join(args.val_path, 'images') + '/'
    val_gt_root = os.path.join(args.val_path, 'masks') + '/'

    if not os.path.isdir(val_image_root):
        print(f"ERROR: Validation images not found: {val_image_root}")
        return 1

    print(f"Validation dataset: {args.val_path}")
    n_val = len([f for f in os.listdir(val_image_root) if f.endswith('.png') or f.endswith('.jpg')])
    print(f"Validation images: {n_val}")

    seeds = [int(s.strip()) for s in args.seeds.split(',')]

    # Results summary
    summary = []

    # Process each arm
    for arm_prefix in args.arms:
        print(f"\n{'='*60}")
        print(f"Processing {arm_prefix}")
        print('='*60)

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
                print(f"\n  WARNING: Checkpoint directory not found: {checkpoint_dir}")
                continue

            print(f"\n  Seed {seed} ({arm_name}):")

            # Evaluate all available checkpoints
            best_name, best_dice, all_results = evaluate_available_checkpoints(
                checkpoint_dir, host, val_image_root, val_gt_root, device
            )

            if best_name is None:
                print(f"    ERROR: No checkpoints found")
                continue

            print(f"    -> SELECTED: {best_name} (ValidationDice: {best_dice:.4f})")

            # Create symlink for selected checkpoint
            source = os.path.join(checkpoint_dir, best_name)
            symlink = os.path.join(checkpoint_dir, 'PolypPVT_val.pth')

            # Remove existing symlink if present
            if os.path.islink(symlink):
                os.remove(symlink)
            elif os.path.exists(symlink):
                print(f"    WARNING: {symlink} exists and is not a symlink, skipping")
                continue

            # Create symlink
            os.symlink(best_name, symlink)
            print(f"    Created symlink: PolypPVT_val.pth -> {best_name}")

            # Record
            summary.append({
                'arm': arm_name,
                'selected': best_name,
                'val_dice': best_dice,
                'all_results': all_results
            })

    # Print summary
    print(f"\n{'='*60}")
    print("SUMMARY - Validation-Selected Checkpoints")
    print('='*60)
    print(f"{'Arm':<25} {'Selected':<30} {'ValDice':>8}")
    print('-'*60)
    for entry in summary:
        print(f"{entry['arm']:<25} {entry['selected']:<30} {entry['val_dice']:>8.4f}")

    # Save summary to file
    summary_file = 'validation_checkpoint_selection.txt'
    with open(summary_file, 'w') as f:
        f.write("Validation-Based Checkpoint Selection\n")
        f.write(f"Date: {__import__('time').strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Validation dataset: {args.val_path} ({n_val} images)\n")
        f.write("\n")
        f.write(f"{'Arm':<25} {'Selected':<30} {'ValDice':>8}\n")
        f.write('-'*60 + '\n')
        for entry in summary:
            f.write(f"{entry['arm']:<25} {entry['selected']:<30} {entry['val_dice']:>8.4f}\n")
        f.write("\n\nDetailed Results:\n")
        f.write('='*60 + '\n')
        for entry in summary:
            f.write(f"\n{entry['arm']}:\n")
            for ckpt, dice in entry['all_results'].items():
                marker = " <- SELECTED" if ckpt == entry['selected'] else ""
                f.write(f"  {ckpt:30s} {dice:.4f}{marker}\n")

    print(f"\nSummary saved to: {summary_file}")
    print("\nComplete! All checkpoints selected based on ValidationDataset.")

    return 0


if __name__ == '__main__':
    exit(main())
