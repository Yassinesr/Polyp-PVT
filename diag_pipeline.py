#!/usr/bin/env python
"""Shared inference pipeline for FCT mechanistic diagnostics.

Runs inference on original, horizontal flip, and vertical flip orientations.
Saves predictions in reusable format for all measurements A-H.

Usage:
  # Parallel execution (recommended):
  CUDA_VISIBLE_DEVICES=0 python diag_pipeline.py --network pvt --checkpoints PVT_FLIP1 &
  CUDA_VISIBLE_DEVICES=1 python diag_pipeline.py --network pranetv2 --checkpoints PRANETV2_FLIP1 &

  # Sequential:
  python diag_pipeline.py --network pvt --checkpoints PVT_FLIP1
  python diag_pipeline.py --network pranetv2 --checkpoints PRANETV2_FLIP1

  # Smoke test (100 images):
  python diag_pipeline.py --network pvt --checkpoints PVT_FLIP1 --seeds 1 --max_images 100 --output smoke_test.h5
"""
import os
import sys
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import h5py
from tqdm import tqdm
from PIL import Image

from hosts import HOSTS, get_host
from utils.dataloader import test_dataset
from Test_maps import resolve_checkpoint
from dataset_guard import check_dataset_allowed, DatasetPolicyViolation


TESTSETS = ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB']


def _hflip(x):
    """Horizontal flip (left-right)."""
    return torch.flip(x, [3])


def _vflip(x):
    """Vertical flip (upside-down)."""
    return torch.flip(x, [2])


def run_inference(model, host, image, device):
    """Run inference on original, h-flip, v-flip orientations.

    Args:
        model: Neural network in eval mode
        host: Host object (polyppvt, pranetv2, etc)
        image: (1, 3, H, W) tensor on device
        device: torch device

    Returns:
        dict with keys: logit_I, logit_H, logit_V, prob_I, prob_H, prob_V
        Each is (H, W) numpy array, float32
    """
    with torch.no_grad():
        # Original
        heads_I = host.heads(model(image))
        logit_I = host.logit(heads_I)  # (1, 1, H, W)

        # Horizontal flip
        heads_H = host.heads(model(_hflip(image)))
        logit_H = _hflip(host.logit(heads_H))

        # Vertical flip
        heads_V = host.heads(model(_vflip(image)))
        logit_V = _vflip(host.logit(heads_V))

    # Convert to numpy, squeeze batch and channel dims
    logit_I = logit_I.squeeze().cpu().numpy()
    logit_H = logit_H.squeeze().cpu().numpy()
    logit_V = logit_V.squeeze().cpu().numpy()

    # Sigmoid probabilities
    prob_I = 1.0 / (1.0 + np.exp(-logit_I))
    prob_H = 1.0 / (1.0 + np.exp(-logit_H))
    prob_V = 1.0 / (1.0 + np.exp(-logit_V))

    return {
        'logit_I': logit_I.astype(np.float32),
        'logit_H': logit_H.astype(np.float32),
        'logit_V': logit_V.astype(np.float32),
        'prob_I': prob_I.astype(np.float32),
        'prob_H': prob_H.astype(np.float32),
        'prob_V': prob_V.astype(np.float32),
    }


def process_checkpoint(checkpoint_path, host, device, datasets, output_group, max_images=None):
    """Process one checkpoint across all datasets.

    Args:
        checkpoint_path: Path to .pth file
        host: Host object
        device: torch device
        datasets: dict of {split_name: (image_root, gt_root)}
        output_group: h5py group to write results
        max_images: Optional limit for smoke test
    """
    # Load model
    model = host.build().to(device)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    print(f"  Loaded {checkpoint_path}")

    # Process each dataset
    for split_name, (image_root, gt_root) in datasets.items():
        print(f"    Processing {split_name}...")

        loader = test_dataset(image_root, gt_root, 352)

        # Create dataset group
        split_group = output_group.create_group(split_name)

        n_processed = 0
        n_total = loader.size if max_images is None else min(loader.size, max_images)

        pbar = tqdm(total=n_total, desc=f"      {split_name}")

        for i in range(n_total):
            # Load data using test_dataset's method
            image, gt, name = loader.load_data()

            # image is already (1, 3, H, W) tensor
            image = image.to(device)

            # gt is PIL Image, convert to numpy
            gt_np = np.array(gt.resize((352, 352), Image.NEAREST)).astype(np.float32) / 255.0

            # Run inference
            preds = run_inference(model, host, image, device)

            # Create image group
            img_group = split_group.create_group(name)

            # Save predictions
            for key, value in preds.items():
                img_group.create_dataset(key, data=value, compression='gzip', compression_opts=4)

            # Save ground truth
            img_group.create_dataset('gt_mask', data=(gt_np > 0.5).astype(np.bool_),
                                    compression='gzip', compression_opts=4)

            # Save min-max normalized probabilities
            for ori in ['I', 'H', 'V']:
                p = preds[f'prob_{ori}']
                p_min, p_max = p.min(), p.max()
                if p_max > p_min:
                    p_norm = (p - p_min) / (p_max - p_min)
                else:
                    p_norm = np.zeros_like(p)
                img_group.create_dataset(f'prob_{ori}_norm', data=p_norm.astype(np.float32),
                                        compression='gzip', compression_opts=4)

            n_processed += 1
            pbar.update(1)

        pbar.close()
        print(f"      Processed {n_processed} images")


def main():
    parser = argparse.ArgumentParser(description='Shared inference pipeline for diagnostics')
    parser.add_argument('--network', type=str, required=True, choices=['pvt', 'pranetv2'],
                       help='Network to process')
    parser.add_argument('--checkpoints', type=str, required=True,
                       help='Checkpoint prefix (e.g., PVT_FLIP1, PRANETV2_FLIP1)')
    parser.add_argument('--seeds', type=str, default='1,2,3,4,5,6',
                       help='Seeds to process (comma-separated)')
    parser.add_argument('--checkpoint_type', type=str, default='val',
                       choices=['val', 'last', 'oracle'],
                       help='Which checkpoint: val (validation-selected), last, oracle (test-selected)')
    parser.add_argument('--splits', type=str, default='train',
                       help='Splits to process: train, val, test (comma-separated)')
    parser.add_argument('--max_images', type=int, default=None,
                       help='Max images per split (for smoke test)')
    parser.add_argument('--output', type=str, default=None,
                       help='Output HDF5 file (default: diag_predictions_{network}_{checkpoints}.h5)')
    parser.add_argument('--device', type=str, default=None,
                       help='Device (cuda:0, cuda:1, cpu; default: auto from CUDA_VISIBLE_DEVICES)')
    parser.add_argument('--allow-test-data', action='store_true',
                       help='Allow access to TestDataset (only for pre-registered experiments)')

    args = parser.parse_args()

    # Enforce dataset policy
    if 'test' in args.splits and not args.allow_test_data:
        print("\n" + "="*70)
        print("ERROR: Test data access blocked")
        print("="*70)
        print("Test splits should only be used for pre-registered experiments.")
        print("For development and debugging, use: --splits train,val")
        print("")
        print("If this is a pre-registered experiment, use: --allow-test-data")
        print("="*70 + "\n")
        sys.exit(1)

    if args.allow_test_data:
        print("\n⚠️  WARNING: Test data access enabled")
        print("   Ensure this is a pre-registered experiment.\n")

    # Setup device
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    print(f"Using device: {device}")

    # Setup host
    host_name = 'polyppvt' if args.network == 'pvt' else 'pranetv2'
    host = get_host(host_name)

    # Setup datasets
    datasets = {}
    splits = args.splits.split(',')

    if 'train' in splits:
        datasets['train'] = (
            './dataset/TrainDataset/images/',
            './dataset/TrainDataset/masks/'
        )

    if 'val' in splits:
        datasets['validation'] = (
            './dataset/ValidationDataset/images/',
            './dataset/ValidationDataset/masks/'
        )

    if 'test' in splits:
        # Policy check already done above, this path only reached with --allow-test-data
        for testset in TESTSETS:
            test_path = f'./dataset/TestDataset/{testset}/images/'
            try:
                check_dataset_allowed(test_path, purpose='inference', allow_test_data=args.allow_test_data)
            except DatasetPolicyViolation as e:
                print(f"ERROR: {e}")
                sys.exit(1)

            datasets[testset] = (
                test_path,
                f'./dataset/TestDataset/{testset}/masks/'
            )

    # Output file
    if args.output is None:
        output_path = f'diag_predictions_{args.network}_{args.checkpoints}.h5'
    else:
        output_path = args.output

    print(f"Output: {output_path}")

    # Process checkpoints
    seeds = [int(s.strip()) for s in args.seeds.split(',')]

    with h5py.File(output_path, 'w') as f:
        # Metadata
        f.attrs['network'] = args.network
        f.attrs['checkpoint_prefix'] = args.checkpoints
        f.attrs['checkpoint_type'] = args.checkpoint_type
        f.attrs['date'] = time.strftime('%Y-%m-%d %H:%M:%S')

        for seed in seeds:
            print(f"\nProcessing seed {seed}...")

            # Find checkpoint
            arm_name = f"{args.checkpoints}_s{seed}"
            checkpoint_dir = f'./model_pth/{arm_name}'

            if args.checkpoint_type == 'val':
                # Use validation-selected checkpoint (need to implement selection script)
                checkpoint_path = f'{checkpoint_dir}/PolypPVT_val.pth'
                if not os.path.exists(checkpoint_path):
                    print(f"  WARNING: Validation checkpoint not found, falling back to oracle")
                    checkpoint_path = f'{checkpoint_dir}/PolypPVT.pth'
            elif args.checkpoint_type == 'last':
                checkpoint_path = f'{checkpoint_dir}/last.pth'
            else:  # oracle
                checkpoint_path = f'{checkpoint_dir}/PolypPVT.pth'

            if not os.path.exists(checkpoint_path):
                print(f"  ERROR: Checkpoint not found: {checkpoint_path}")
                continue

            # Create seed group
            seed_group = f.create_group(f's{seed}')
            seed_group.attrs['arm'] = arm_name
            seed_group.attrs['checkpoint'] = checkpoint_path

            # Process
            process_checkpoint(checkpoint_path, host, device, datasets, seed_group, args.max_images)

    print(f"\nComplete! Saved to {output_path}")

    # Print file stats
    file_size = os.path.getsize(output_path) / (1024**2)
    print(f"File size: {file_size:.1f} MB")


if __name__ == '__main__':
    main()
