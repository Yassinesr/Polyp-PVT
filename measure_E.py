#!/usr/bin/env python
"""Measurement E: Relationship between disagreement and accuracy.

Analyzes whether high disagreement predicts low accuracy through:
- Binning by disagreement level (flip gap quartiles)
- Accuracy (Dice) in each bin
- Correlation analysis (disagreement vs Dice)
- Calibration: disagreement magnitude predicting error magnitude
- Stratification by GT characteristics (polyp size, boundary complexity)

Usage:
  python measure_E.py --predictions diag_predictions_pvt_PVT_FLIP1.h5
"""
import argparse
import json
from pathlib import Path

import numpy as np
import h5py
from scipy import stats
from scipy.ndimage import distance_transform_edt
from tqdm import tqdm


def compute_dice(mask1, mask2, smooth=1.0):
    """Dice coefficient between binary masks."""
    m1 = mask1.flatten()
    m2 = mask2.flatten()
    intersection = (m1 * m2).sum()
    return (2.0 * intersection + smooth) / (m1.sum() + m2.sum() + smooth)


def compute_boundary_complexity(gt_mask):
    """Measure boundary complexity as perimeter-to-area ratio."""
    if gt_mask.sum() == 0:
        return 0.0
    # Boundary: pixels on edge of foreground using morphological gradient
    from scipy.ndimage import binary_dilation, binary_erosion
    dilated = binary_dilation(gt_mask)
    eroded = binary_erosion(gt_mask)
    boundary = dilated ^ eroded
    perimeter = boundary.sum()
    area = gt_mask.sum()
    return perimeter / area if area > 0 else 0.0


def measure_E1_binned_accuracy(pred_dict, n_bins=4):
    """E1: Bin images by disagreement level, measure Dice in each bin.

    Returns per-image metrics for aggregation across dataset.
    """
    mask_I = pred_dict['mask_I']
    mask_H = pred_dict['mask_H']
    mask_V = pred_dict['mask_V']
    gt = pred_dict['gt_mask']

    # Disagreement: flip gap
    flip_gap_H = 1.0 - compute_dice(mask_I, mask_H)
    flip_gap_V = 1.0 - compute_dice(mask_I, mask_V)
    flip_gap_avg = (flip_gap_H + flip_gap_V) / 2.0

    # Accuracy
    dice_I = compute_dice(mask_I, gt)

    return {
        'flip_gap_H': flip_gap_H,
        'flip_gap_V': flip_gap_V,
        'flip_gap_avg': flip_gap_avg,
        'dice_I': dice_I
    }


def measure_E2_correlation(pred_dict):
    """E2: Correlation analysis - disagreement vs accuracy.

    Per-pixel and per-image levels.
    """
    prob_I = pred_dict['prob_I']
    prob_H = pred_dict['prob_H']
    prob_V = pred_dict['prob_V']
    mask_I = pred_dict['mask_I']
    gt = pred_dict['gt_mask']

    # Per-pixel disagreement and correctness
    pixel_disagreement_H = np.abs(prob_I - prob_H).flatten()
    pixel_disagreement_V = np.abs(prob_I - prob_V).flatten()
    pixel_correct = (mask_I == gt).flatten().astype(float)

    # Correlations (Pearson and Spearman)
    corr_H_pearson, _ = stats.pearsonr(pixel_disagreement_H, pixel_correct)
    corr_V_pearson, _ = stats.pearsonr(pixel_disagreement_V, pixel_correct)
    corr_H_spearman, _ = stats.spearmanr(pixel_disagreement_H, pixel_correct)
    corr_V_spearman, _ = stats.spearmanr(pixel_disagreement_V, pixel_correct)

    # Image-level: flip gap vs Dice
    flip_gap_H = 1.0 - compute_dice(mask_I, pred_dict['mask_H'])
    flip_gap_V = 1.0 - compute_dice(mask_I, pred_dict['mask_V'])
    dice_I = compute_dice(mask_I, gt)

    return {
        'per_pixel': {
            'H': {
                'pearson': corr_H_pearson,
                'spearman': corr_H_spearman
            },
            'V': {
                'pearson': corr_V_pearson,
                'spearman': corr_V_spearman
            }
        },
        'per_image': {
            'flip_gap_H': flip_gap_H,
            'flip_gap_V': flip_gap_V,
            'dice_I': dice_I
        }
    }


def measure_E3_calibration(pred_dict):
    """E3: Calibration - can disagreement magnitude predict error magnitude?

    Stratify pixels by disagreement quantiles, measure error rate in each.
    """
    prob_I = pred_dict['prob_I']
    prob_H = pred_dict['prob_H']
    prob_V = pred_dict['prob_V']
    mask_I = pred_dict['mask_I']
    gt = pred_dict['gt_mask']

    # Per-pixel disagreement and error
    disagreement_H = np.abs(prob_I - prob_H)
    disagreement_V = np.abs(prob_I - prob_V)
    disagreement_avg = (disagreement_H + disagreement_V) / 2.0

    pixel_error = (mask_I != gt)

    # Bin pixels by disagreement quantiles
    quantiles = [0, 0.25, 0.5, 0.75, 1.0]
    bins_H = np.quantile(disagreement_H.flatten(), quantiles)
    bins_V = np.quantile(disagreement_V.flatten(), quantiles)
    bins_avg = np.quantile(disagreement_avg.flatten(), quantiles)

    # Error rate in each bin
    error_rates_H = []
    error_rates_V = []
    error_rates_avg = []

    for i in range(len(quantiles) - 1):
        # H
        mask_bin_H = (disagreement_H >= bins_H[i]) & (disagreement_H < bins_H[i + 1])
        if i == len(quantiles) - 2:  # Last bin includes upper bound
            mask_bin_H = (disagreement_H >= bins_H[i]) & (disagreement_H <= bins_H[i + 1])
        if mask_bin_H.sum() > 0:
            error_rates_H.append(pixel_error[mask_bin_H].mean())
        else:
            error_rates_H.append(None)

        # V
        mask_bin_V = (disagreement_V >= bins_V[i]) & (disagreement_V < bins_V[i + 1])
        if i == len(quantiles) - 2:
            mask_bin_V = (disagreement_V >= bins_V[i]) & (disagreement_V <= bins_V[i + 1])
        if mask_bin_V.sum() > 0:
            error_rates_V.append(pixel_error[mask_bin_V].mean())
        else:
            error_rates_V.append(None)

        # Average
        mask_bin_avg = (disagreement_avg >= bins_avg[i]) & (disagreement_avg < bins_avg[i + 1])
        if i == len(quantiles) - 2:
            mask_bin_avg = (disagreement_avg >= bins_avg[i]) & (disagreement_avg <= bins_avg[i + 1])
        if mask_bin_avg.sum() > 0:
            error_rates_avg.append(pixel_error[mask_bin_avg].mean())
        else:
            error_rates_avg.append(None)

    return {
        'bins': quantiles,
        'error_rates_H': error_rates_H,
        'error_rates_V': error_rates_V,
        'error_rates_avg': error_rates_avg,
        'mean_disagreement': disagreement_avg.mean(),
        'mean_error_rate': pixel_error.mean()
    }


def measure_E4_stratified_analysis(pred_dict):
    """E4: Stratify by GT characteristics - polyp size and boundary complexity."""
    mask_I = pred_dict['mask_I']
    mask_H = pred_dict['mask_H']
    mask_V = pred_dict['mask_V']
    gt = pred_dict['gt_mask']

    # GT characteristics
    polyp_size = gt.sum()
    total_pixels = gt.size
    polyp_fraction = polyp_size / total_pixels
    boundary_complexity = compute_boundary_complexity(gt)

    # Disagreement and accuracy
    flip_gap_H = 1.0 - compute_dice(mask_I, mask_H)
    flip_gap_V = 1.0 - compute_dice(mask_I, mask_V)
    dice_I = compute_dice(mask_I, gt)

    return {
        'characteristics': {
            'polyp_size_pixels': int(polyp_size),
            'polyp_fraction': float(polyp_fraction),
            'boundary_complexity': float(boundary_complexity)
        },
        'metrics': {
            'flip_gap_H': flip_gap_H,
            'flip_gap_V': flip_gap_V,
            'dice_I': dice_I
        }
    }


def process_predictions(h5_file, store_per_image=False):
    """Process one HDF5 file and compute all Measurement E metrics."""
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

                E1_results = []
                E2_results = []
                E3_results = []
                E4_results = []

                for img_name in tqdm(split_group.keys(),
                                    desc=f"{seed_name}/{split_name}",
                                    leave=False):
                    img_group = split_group[img_name]

                    pred_dict = {
                        'prob_I': img_group['prob_I'][:],
                        'prob_H': img_group['prob_H'][:],
                        'prob_V': img_group['prob_V'][:],
                        'mask_I': img_group['prob_I'][:] > 0.5,
                        'mask_H': img_group['prob_H'][:] > 0.5,
                        'mask_V': img_group['prob_V'][:] > 0.5,
                        'gt_mask': img_group['gt_mask'][:]
                    }

                    E1 = measure_E1_binned_accuracy(pred_dict)
                    E2 = measure_E2_correlation(pred_dict)
                    E3 = measure_E3_calibration(pred_dict)
                    E4 = measure_E4_stratified_analysis(pred_dict)

                    E1_results.append(E1)
                    E2_results.append(E2)
                    E3_results.append(E3)
                    E4_results.append(E4)

                    if store_per_image:
                        per_image_records.append({
                            'image': img_name,
                            'seed': seed_name,
                            'split': split_name,
                            'network': network,
                            'checkpoint_prefix': checkpoint_prefix,
                            'E1': E1,
                            'E2': E2,
                            'E3': E3,
                            'E4': E4
                        })

                split_results = {
                    'n_images': len(E1_results),
                    'E1_binned_accuracy': aggregate_E1(E1_results),
                    'E2_correlation': aggregate_E2(E2_results),
                    'E3_calibration': aggregate_E3(E3_results),
                    'E4_stratified': aggregate_E4(E4_results)
                }

                seed_results['splits'][split_name] = split_results

            results['seeds'][seed_name] = seed_results

    return results, per_image_records


def aggregate_E1(results_list):
    """Aggregate E1: bin by disagreement quartiles, report Dice in each."""
    # Collect all flip gaps and Dice scores
    flip_gaps = [r['flip_gap_avg'] for r in results_list]
    dice_scores = [r['dice_I'] for r in results_list]

    # Compute quartile boundaries
    quartiles = np.quantile(flip_gaps, [0, 0.25, 0.5, 0.75, 1.0])

    # Bin images and compute mean Dice per bin
    bins_dice = [[] for _ in range(4)]
    bins_flip_gap = [[] for _ in range(4)]

    for fg, dice in zip(flip_gaps, dice_scores):
        for i in range(4):
            if i == 3:  # Last bin includes upper bound
                if fg >= quartiles[i] and fg <= quartiles[i + 1]:
                    bins_dice[i].append(dice)
                    bins_flip_gap[i].append(fg)
                    break
            else:
                if fg >= quartiles[i] and fg < quartiles[i + 1]:
                    bins_dice[i].append(dice)
                    bins_flip_gap[i].append(fg)
                    break

    return {
        'quartile_boundaries': quartiles.tolist(),
        'bins': [
            {
                'quartile': f'Q{i+1}',
                'n_images': len(bins_dice[i]),
                'mean_dice': float(np.mean(bins_dice[i])) if bins_dice[i] else None,
                'std_dice': float(np.std(bins_dice[i])) if bins_dice[i] else None,
                'mean_flip_gap': float(np.mean(bins_flip_gap[i])) if bins_flip_gap[i] else None
            }
            for i in range(4)
        ]
    }


def aggregate_E2(results_list):
    """Aggregate E2: correlation analysis."""
    # Per-pixel correlations (average across images)
    pixel_H_pearson = [r['per_pixel']['H']['pearson'] for r in results_list]
    pixel_H_spearman = [r['per_pixel']['H']['spearman'] for r in results_list]
    pixel_V_pearson = [r['per_pixel']['V']['pearson'] for r in results_list]
    pixel_V_spearman = [r['per_pixel']['V']['spearman'] for r in results_list]

    # Per-image correlation (across dataset)
    flip_gaps_H = [r['per_image']['flip_gap_H'] for r in results_list]
    flip_gaps_V = [r['per_image']['flip_gap_V'] for r in results_list]
    dice_scores = [r['per_image']['dice_I'] for r in results_list]

    image_corr_H_pearson, _ = stats.pearsonr(flip_gaps_H, dice_scores)
    image_corr_H_spearman, _ = stats.spearmanr(flip_gaps_H, dice_scores)
    image_corr_V_pearson, _ = stats.pearsonr(flip_gaps_V, dice_scores)
    image_corr_V_spearman, _ = stats.spearmanr(flip_gaps_V, dice_scores)

    return {
        'per_pixel_avg': {
            'H': {
                'pearson_mean': float(np.mean(pixel_H_pearson)),
                'spearman_mean': float(np.mean(pixel_H_spearman))
            },
            'V': {
                'pearson_mean': float(np.mean(pixel_V_pearson)),
                'spearman_mean': float(np.mean(pixel_V_spearman))
            }
        },
        'per_image_across_dataset': {
            'H': {
                'pearson': float(image_corr_H_pearson),
                'spearman': float(image_corr_H_spearman)
            },
            'V': {
                'pearson': float(image_corr_V_pearson),
                'spearman': float(image_corr_V_spearman)
            }
        }
    }


def aggregate_E3(results_list):
    """Aggregate E3: calibration curves."""
    # Average error rates across images for each bin
    n_bins = len(results_list[0]['error_rates_H'])

    error_rates_H_per_bin = [[] for _ in range(n_bins)]
    error_rates_V_per_bin = [[] for _ in range(n_bins)]
    error_rates_avg_per_bin = [[] for _ in range(n_bins)]

    for r in results_list:
        for i, (eh, ev, ea) in enumerate(zip(r['error_rates_H'],
                                              r['error_rates_V'],
                                              r['error_rates_avg'])):
            if eh is not None:
                error_rates_H_per_bin[i].append(eh)
            if ev is not None:
                error_rates_V_per_bin[i].append(ev)
            if ea is not None:
                error_rates_avg_per_bin[i].append(ea)

    return {
        'bins': results_list[0]['bins'],
        'calibration_curves': {
            'H': {
                'mean_error_rates': [float(np.mean(er)) if er else None
                                     for er in error_rates_H_per_bin],
                'std_error_rates': [float(np.std(er)) if er else None
                                    for er in error_rates_H_per_bin]
            },
            'V': {
                'mean_error_rates': [float(np.mean(er)) if er else None
                                     for er in error_rates_V_per_bin],
                'std_error_rates': [float(np.std(er)) if er else None
                                    for er in error_rates_V_per_bin]
            },
            'avg': {
                'mean_error_rates': [float(np.mean(er)) if er else None
                                     for er in error_rates_avg_per_bin],
                'std_error_rates': [float(np.std(er)) if er else None
                                    for er in error_rates_avg_per_bin]
            }
        }
    }


def aggregate_E4(results_list):
    """Aggregate E4: stratified analysis by GT characteristics."""
    # Bin by polyp size (quartiles)
    sizes = [r['characteristics']['polyp_size_pixels'] for r in results_list]
    size_quartiles = np.quantile(sizes, [0, 0.25, 0.5, 0.75, 1.0])

    # Bin by boundary complexity (quartiles)
    complexities = [r['characteristics']['boundary_complexity'] for r in results_list]
    complexity_quartiles = np.quantile(complexities, [0, 0.25, 0.5, 0.75, 1.0])

    # Stratify by size
    size_bins = [[] for _ in range(4)]
    for r in results_list:
        size = r['characteristics']['polyp_size_pixels']
        for i in range(4):
            if i == 3:
                if size >= size_quartiles[i] and size <= size_quartiles[i + 1]:
                    size_bins[i].append(r)
                    break
            else:
                if size >= size_quartiles[i] and size < size_quartiles[i + 1]:
                    size_bins[i].append(r)
                    break

    # Stratify by complexity
    complexity_bins = [[] for _ in range(4)]
    for r in results_list:
        comp = r['characteristics']['boundary_complexity']
        for i in range(4):
            if i == 3:
                if comp >= complexity_quartiles[i] and comp <= complexity_quartiles[i + 1]:
                    complexity_bins[i].append(r)
                    break
            else:
                if comp >= complexity_quartiles[i] and comp < complexity_quartiles[i + 1]:
                    complexity_bins[i].append(r)
                    break

    # Compute correlations within each bin
    size_bin_stats = []
    for i, bin_items in enumerate(size_bins):
        if len(bin_items) > 1:
            flip_gaps = [(r['metrics']['flip_gap_H'] + r['metrics']['flip_gap_V']) / 2.0
                         for r in bin_items]
            dice_scores = [r['metrics']['dice_I'] for r in bin_items]
            corr, _ = stats.spearmanr(flip_gaps, dice_scores)
        else:
            corr = None

        size_bin_stats.append({
            'quartile': f'Q{i+1}',
            'n_images': len(bin_items),
            'mean_flip_gap': float(np.mean([(r['metrics']['flip_gap_H'] + r['metrics']['flip_gap_V']) / 2.0
                                             for r in bin_items])) if bin_items else None,
            'mean_dice': float(np.mean([r['metrics']['dice_I'] for r in bin_items])) if bin_items else None,
            'correlation_spearman': float(corr) if corr is not None else None
        })

    complexity_bin_stats = []
    for i, bin_items in enumerate(complexity_bins):
        if len(bin_items) > 1:
            flip_gaps = [(r['metrics']['flip_gap_H'] + r['metrics']['flip_gap_V']) / 2.0
                         for r in bin_items]
            dice_scores = [r['metrics']['dice_I'] for r in bin_items]
            corr, _ = stats.spearmanr(flip_gaps, dice_scores)
        else:
            corr = None

        complexity_bin_stats.append({
            'quartile': f'Q{i+1}',
            'n_images': len(bin_items),
            'mean_flip_gap': float(np.mean([(r['metrics']['flip_gap_H'] + r['metrics']['flip_gap_V']) / 2.0
                                             for r in bin_items])) if bin_items else None,
            'mean_dice': float(np.mean([r['metrics']['dice_I'] for r in bin_items])) if bin_items else None,
            'correlation_spearman': float(corr) if corr is not None else None
        })

    return {
        'by_polyp_size': {
            'quartile_boundaries_pixels': size_quartiles.tolist(),
            'bins': size_bin_stats
        },
        'by_boundary_complexity': {
            'quartile_boundaries': complexity_quartiles.tolist(),
            'bins': complexity_bin_stats
        }
    }


def main():
    parser = argparse.ArgumentParser(description='Measurement E: Disagreement vs Accuracy')
    parser.add_argument('--predictions', type=str, nargs='+', required=True,
                       help='HDF5 prediction files')
    parser.add_argument('--output', type=str, default='measurement_E_results.json',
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

    if args.per_image_output is not None:
        with open(args.per_image_output, 'w') as f:
            json.dump(all_per_image_records, f, indent=2, default=float)
        print(f"Per-image records saved to {args.per_image_output}")

    # Print summary
    print("\n" + "="*60)
    print("MEASUREMENT E SUMMARY")
    print("="*60)

    for res in all_results:
        print(f"\n{res['network']} - {res['checkpoint_prefix']}:")
        for seed_name, seed_res in res['seeds'].items():
            print(f"  {seed_name}:")
            for split_name, split_res in seed_res['splits'].items():
                E2 = split_res['E2_correlation']
                corr = E2['per_image_across_dataset']['H']['spearman']
                print(f"    {split_name:15s} Disagreement-Accuracy correlation: {corr:.3f}")


if __name__ == '__main__':
    main()

