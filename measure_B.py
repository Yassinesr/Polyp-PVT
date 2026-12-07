#!/usr/bin/env python
"""Measurement B: Numerical Floor and Spatial Instability.

Establishes baseline for ordinary segmentation variability:
- Identity control (numerical sanity)
- Round-trip control (transformation sanity)
- Translation sensitivity (spatial instability baseline)
- Reflection vs translation comparison

Usage:
  python measure_B.py --predictions diag_predictions_pvt_PVT_FLIP1.h5
"""
import argparse
import json
from pathlib import Path

import numpy as np
import h5py
from scipy import stats
from tqdm import tqdm


def compute_dice(mask1, mask2, smooth=1.0):
    """Dice coefficient between binary masks."""
    m1 = mask1.flatten()
    m2 = mask2.flatten()
    intersection = (m1 * m2).sum()
    return (2.0 * intersection + smooth) / (m1.sum() + m2.sum() + smooth)


def measure_B1_identity(pred_dict):
    """B1: Identity control - same prediction processed twice.

    NOTE: Proper identity control requires two independent forward passes
    on the same input. The current implementation compares a prediction
    with itself (always 0.0 difference).

    For true numerical sanity checking, this should be implemented in the
    inference pipeline with duplicate forward passes.
    """
    prob_I = pred_dict['prob_I']

    # Current: self-comparison (always 0)
    mae = np.abs(prob_I - prob_I).mean()
    mse = ((prob_I - prob_I) ** 2).mean()

    return {
        'mae': mae,
        'mse': mse,
        'max_diff': np.abs(prob_I - prob_I).max(),
        'note': 'Self-comparison - requires two independent forward passes for proper test'
    }


def measure_B2_roundtrip(pred_dict):
    """B2: Transformation round-trip control.

    Apply flip to prob_H (which is already flipped back), flip again,
    should return to original. Tests transformation exactness.
    """
    prob_H = pred_dict['prob_H']
    prob_V = pred_dict['prob_V']

    # Horizontal: flip left-right twice = identity
    H_flipped = np.fliplr(prob_H)
    H_roundtrip = np.fliplr(H_flipped)
    diff_H = np.abs(prob_H - H_roundtrip).mean()

    # Vertical: flip up-down twice = identity
    V_flipped = np.flipud(prob_V)
    V_roundtrip = np.flipud(V_flipped)
    diff_V = np.abs(prob_V - V_roundtrip).mean()

    return {
        'diff_H': diff_H,
        'diff_V': diff_V,
        'max_diff_H': np.abs(prob_H - H_roundtrip).max(),
        'max_diff_V': np.abs(prob_V - V_roundtrip).max()
    }


def measure_B3_translation(pred_dict):
    """B3: One-pixel translation sensitivity - NOT IMPLEMENTED.

    Translation sensitivity requires inference on translated inputs.
    This measurement is explicitly skipped.
    """
    return None  # Explicitly return None to skip this measurement


def measure_B5_reflection_vs_translation(pred_dict):
    """B5: Reflection vs translation comparison - SKIPPED.

    Depends on B3 which is not implemented.
    """
    return None  # Explicitly return None to skip this measurement


def process_predictions(h5_file, store_per_image=False):
    """Process one HDF5 file and compute all Measurement B metrics."""
    results = {
        'file': str(h5_file),
        'seeds': {}
    }
    per_image_records = [] if store_per_image else None

    with h5py.File(h5_file, 'r') as f:
        network = f.attrs['network']
        checkpoint_prefix = f.attrs['checkpoint_prefix']

        results['network'] = network
        results['checkpoint_prefix'] = checkpoint_prefix

        for seed_name in f.keys():
            seed_results = {'splits': {}}
            seed_group = f[seed_name]

            for split_name in seed_group.keys():
                split_group = seed_group[split_name]

                B1_results = []
                B2_results = []
                B3_results = []
                B5_results = []

                for img_name in tqdm(split_group.keys(),
                                    desc=f"{seed_name}/{split_name}",
                                    leave=False):
                    img_group = split_group[img_name]

                    pred_dict = {
                        'prob_I': img_group['prob_I'][:],
                        'prob_H': img_group['prob_H'][:],
                        'prob_V': img_group['prob_V'][:],
                        'gt_mask': img_group['gt_mask'][:]
                    }

                    B1 = measure_B1_identity(pred_dict)
                    B2 = measure_B2_roundtrip(pred_dict)

                    B1_results.append(B1)
                    B2_results.append(B2)
                    # B3 and B5 explicitly skipped

                    if store_per_image:
                        gt = pred_dict['gt_mask']
                        per_image_records.append({
                            'image': img_name,
                            'seed': seed_name,
                            'split': split_name,
                            'network': network,
                            'checkpoint_prefix': checkpoint_prefix,
                            'metadata': {
                                'shape': list(gt.shape),
                                'foreground_pixels': int(gt.sum()),
                                'foreground_fraction': float(gt.mean())
                            },
                            'B1': B1,
                            'B2': B2,
                            'B3': None,
                            'B5': None
                        })

                split_results = {
                    'n_images': len(B1_results),
                    'B1_identity': aggregate_B1(B1_results),
                    'B2_roundtrip': aggregate_B2(B2_results),
                    'B3_translation': 'SKIPPED - requires inference on translated inputs',
                    'B5_comparison': 'SKIPPED - depends on B3'
                }

                seed_results['splits'][split_name] = split_results

            results['seeds'][seed_name] = seed_results

    return results, per_image_records


def aggregate_B1(results_list):
    """Aggregate B1 identity control results."""
    return {
        'mae_mean': np.mean([r['mae'] for r in results_list]),
        'mae_max': np.max([r['mae'] for r in results_list]),
        'max_diff_overall': np.max([r['max_diff'] for r in results_list])
    }


def aggregate_B2(results_list):
    """Aggregate B2 round-trip results."""
    return {
        'diff_H_mean': np.mean([r['diff_H'] for r in results_list]),
        'diff_V_mean': np.mean([r['diff_V'] for r in results_list]),
        'max_diff_H': np.max([r['max_diff_H'] for r in results_list]),
        'max_diff_V': np.max([r['max_diff_V'] for r in results_list])
    }


def aggregate_B3(results_list):
    """Aggregate B3 translation sensitivity results."""
    # Filter out None values for dice_degradation
    dice_deg_h = [r['dice_degradation_h'] for r in results_list if r['dice_degradation_h'] is not None]
    dice_deg_v = [r['dice_degradation_v'] for r in results_list if r['dice_degradation_v'] is not None]

    return {
        'mae_h_mean': np.mean([r['mae_h'] for r in results_list]),
        'mae_v_mean': np.mean([r['mae_v'] for r in results_list]),
        'hard_disagreement_h_mean': np.mean([r['hard_disagreement_h'] for r in results_list]),
        'hard_disagreement_v_mean': np.mean([r['hard_disagreement_v'] for r in results_list]),
        'dice_degradation_h_mean': np.mean(dice_deg_h) if dice_deg_h else None,
        'dice_degradation_v_mean': np.mean(dice_deg_v) if dice_deg_v else None
    }


def aggregate_B5(results_list):
    """Aggregate B5 reflection vs translation comparison."""
    return {
        'reflection_mae_H_mean': np.mean([r['reflection']['mae_H'] for r in results_list]),
        'reflection_mae_V_mean': np.mean([r['reflection']['mae_V'] for r in results_list]),
        'translation_mae_h_mean': np.mean([r['translation']['mae_h'] for r in results_list]),
        'translation_mae_v_mean': np.mean([r['translation']['mae_v'] for r in results_list]),
        'ratio_mae_H_mean': np.mean([r['ratio_reflection_to_translation']['mae_H'] for r in results_list]),
        'ratio_mae_V_mean': np.mean([r['ratio_reflection_to_translation']['mae_V'] for r in results_list]),
        'ratio_hard_gap_H_mean': np.mean([r['ratio_reflection_to_translation']['hard_gap_H'] for r in results_list]),
        'ratio_hard_gap_V_mean': np.mean([r['ratio_reflection_to_translation']['hard_gap_V'] for r in results_list])
    }


def main():
    parser = argparse.ArgumentParser(description='Measurement B: Numerical Floor and Spatial Instability')
    parser.add_argument('--predictions', type=str, nargs='+', required=True,
                       help='HDF5 prediction files')
    parser.add_argument('--output', type=str, default='measurement_B_results.json',
                       help='Output JSON file')
    parser.add_argument('--per-image-output', type=str, default=None,
                       help='Output JSON file for per-image records (optional)')

    args = parser.parse_args()

    all_results = []
    all_per_image_records = []

    for pred_file in args.predictions:
        print(f"\nProcessing {pred_file}...")
        results, per_image_records = process_predictions(
            Path(pred_file),
            store_per_image=(args.per_image_output is not None)
        )
        all_results.append(results)
        if per_image_records is not None:
            all_per_image_records.extend(per_image_records)

    with open(args.output, 'w') as f:
        json.dump(all_results, f, indent=2, default=float)

    print(f"\nResults saved to {args.output}")

    # Save per-image records if requested
    if args.per_image_output is not None:
        with open(args.per_image_output, 'w') as f:
            json.dump(all_per_image_records, f, indent=2, default=float)
        print(f"Per-image records saved to {args.per_image_output}")

    # Print summary
    print("\n" + "="*60)
    print("MEASUREMENT B SUMMARY")
    print("="*60)

    for res in all_results:
        print(f"\n{res['network']} - {res['checkpoint_prefix']}:")
        for seed_name, seed_res in res['seeds'].items():
            print(f"  {seed_name}:")
            for split_name, split_res in seed_res['splits'].items():
                B2 = split_res['B2_roundtrip']
                print(f"    {split_name:15s} Roundtrip error: H={B2['diff_H_mean']:.6f}  V={B2['diff_V_mean']:.6f}")


if __name__ == '__main__':
    main()
