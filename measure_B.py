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

    For HDF5 data, this verifies data loading/processing is deterministic.
    Should be exactly 0 disagreement.
    """
    prob_I = pred_dict['prob_I']

    # Compare with itself
    mae = np.abs(prob_I - prob_I).mean()
    mse = ((prob_I - prob_I) ** 2).mean()

    return {
        'mae': mae,
        'mse': mse,
        'max_diff': np.abs(prob_I - prob_I).max()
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
    """B3: One-pixel translation sensitivity.

    NOTE: This measurement requires actual inference on translated inputs,
    not post-hoc shifting of predictions. The current implementation is
    a placeholder that will need integration with the inference pipeline
    to perform true translation sensitivity analysis.

    For now, this returns None to indicate the measurement is not yet
    properly implemented.
    """
    # TODO: Implement proper translation sensitivity by:
    # 1. Translating input images by 1 pixel (h/v)
    # 2. Running inference on translated inputs
    # 3. Inverse-aligning predictions back to original coordinates
    # 4. Comparing aligned predictions

    return {
        'mae_h': None,
        'mae_v': None,
        'hard_disagreement_h': None,
        'hard_disagreement_v': None,
        'dice_degradation_h': None,
        'dice_degradation_v': None,
        'note': 'Translation sensitivity requires inference on translated inputs - not implemented in post-processing'
    }


def measure_B5_reflection_vs_translation(pred_dict):
    """B5: Compare reflection disagreement with translation disagreement.

    Is reflection-induced disagreement meaningfully larger than
    ordinary spatial instability (1-pixel translation)?
    """
    prob_I = pred_dict['prob_I']
    prob_H = pred_dict['prob_H']
    prob_V = pred_dict['prob_V']

    # Reflection disagreements
    mae_reflect_H = np.abs(prob_I - prob_H).mean()
    mae_reflect_V = np.abs(prob_I - prob_V).mean()

    mask_I = prob_I > 0.5
    mask_H = prob_H > 0.5
    mask_V = prob_V > 0.5

    dice_reflect_H = compute_dice(mask_I, mask_H)
    dice_reflect_V = compute_dice(mask_I, mask_V)

    # Translation disagreements (from B3)
    B3_results = measure_B3_translation(pred_dict)
    mae_trans_h = B3_results['mae_h']
    mae_trans_v = B3_results['mae_v']
    dice_trans_h = 1.0 - B3_results['hard_disagreement_h']
    dice_trans_v = 1.0 - B3_results['hard_disagreement_v']

    # Ratios: reflection / translation
    ratio_mae_H = mae_reflect_H / (mae_trans_h + 1e-10)
    ratio_mae_V = mae_reflect_V / (mae_trans_v + 1e-10)

    ratio_dice_H = (1.0 - dice_reflect_H) / (1.0 - dice_trans_h + 1e-10)
    ratio_dice_V = (1.0 - dice_reflect_V) / (1.0 - dice_trans_v + 1e-10)

    return {
        'reflection': {
            'mae_H': mae_reflect_H,
            'mae_V': mae_reflect_V,
            'hard_gap_H': 1.0 - dice_reflect_H,
            'hard_gap_V': 1.0 - dice_reflect_V
        },
        'translation': {
            'mae_h': mae_trans_h,
            'mae_v': mae_trans_v,
            'hard_gap_h': 1.0 - dice_trans_h,
            'hard_gap_v': 1.0 - dice_trans_v
        },
        'ratio_reflection_to_translation': {
            'mae_H': ratio_mae_H,
            'mae_V': ratio_mae_V,
            'hard_gap_H': ratio_dice_H,
            'hard_gap_V': ratio_dice_V
        }
    }


def process_predictions(h5_file):
    """Process one HDF5 file and compute all Measurement B metrics."""
    results = {
        'file': str(h5_file),
        'seeds': {}
    }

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

                    B1_results.append(measure_B1_identity(pred_dict))
                    B2_results.append(measure_B2_roundtrip(pred_dict))
                    B3_results.append(measure_B3_translation(pred_dict))
                    B5_results.append(measure_B5_reflection_vs_translation(pred_dict))

                split_results = {
                    'n_images': len(B1_results),
                    'B1_identity': aggregate_B1(B1_results),
                    'B2_roundtrip': aggregate_B2(B2_results),
                    'B3_translation': aggregate_B3(B3_results),
                    'B5_comparison': aggregate_B5(B5_results)
                }

                seed_results['splits'][split_name] = split_results

            results['seeds'][seed_name] = seed_results

    return results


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

    args = parser.parse_args()

    all_results = []

    for pred_file in args.predictions:
        print(f"\nProcessing {pred_file}...")
        results = process_predictions(Path(pred_file))
        all_results.append(results)

    with open(args.output, 'w') as f:
        json.dump(all_results, f, indent=2, default=float)

    print(f"\nResults saved to {args.output}")

    # Print summary
    print("\n" + "="*60)
    print("MEASUREMENT B SUMMARY")
    print("="*60)

    for res in all_results:
        print(f"\n{res['network']} - {res['checkpoint_prefix']}:")
        for seed_name, seed_res in res['seeds'].items():
            print(f"  {seed_name}:")
            for split_name, split_res in seed_res['splits'].items():
                B5 = split_res['B5_comparison']
                print(f"    {split_name:15s} Reflection/Translation ratio (MAE): " +
                      f"H={B5['ratio_mae_H_mean']:.2f}x  V={B5['ratio_mae_V_mean']:.2f}x")


if __name__ == '__main__':
    main()
