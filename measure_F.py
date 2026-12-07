#!/usr/bin/env python
"""Measurement F: Incremental information beyond supervised loss.

Measures whether cross-view disagreement provides information NOT already
captured by supervised loss (BCE + structure_loss).

Usage:
  python measure_F.py --predictions diag_predictions_pvt_PVT_FLIP1.h5
"""
import argparse
import json
from pathlib import Path

import numpy as np
import h5py
from scipy import stats
from tqdm import tqdm


def compute_bce(prob, gt, eps=1e-7):
    """Binary cross-entropy loss."""
    prob_clipped = np.clip(prob, eps, 1 - eps)
    return -(gt * np.log(prob_clipped) + (1 - gt) * np.log(1 - prob_clipped)).mean()


def compute_soft_dice_loss(prob, gt, smooth=1.0):
    """Soft Dice loss (1 - Dice coefficient)."""
    intersection = (prob * gt).sum()
    union = prob.sum() + gt.sum()
    return 1.0 - (2.0 * intersection + smooth) / (union + smooth)


def compute_boundary_weight(mask):
    """Structure loss boundary weight using numpy."""
    from scipy.ndimage import uniform_filter
    # Approximate avg_pool2d with uniform_filter
    kernel_size = 31
    smoothed = uniform_filter(mask.astype(np.float32), size=kernel_size, mode='constant')
    return 1 + 5 * np.abs(smoothed - mask)


def measure_F1_supervised_loss_per_image(pred_dict):
    """F1: Compute supervised loss components per image.

    Returns BCE, Dice loss, and structure loss approximation.
    """
    prob_I = pred_dict['prob_I']
    gt = pred_dict['gt_mask'].astype(np.float32)

    # BCE
    bce = compute_bce(prob_I, gt)

    # Soft Dice loss
    dice_loss = compute_soft_dice_loss(prob_I, gt)

    # Structure loss approximation (BCE + weighted Dice)
    weit = compute_boundary_weight(gt)

    # Weighted BCE
    eps = 1e-7
    prob_clipped = np.clip(prob_I, eps, 1 - eps)
    wbce_map = -(gt * np.log(prob_clipped) + (1 - gt) * np.log(1 - prob_clipped))
    wbce = (weit * wbce_map).sum() / weit.sum()

    # Weighted IoU
    inter = ((prob_I * gt) * weit).sum()
    union = ((prob_I + gt) * weit).sum()
    wiou = 1 - (inter + 1) / (union - inter + 1)

    structure_loss_approx = wbce + wiou

    return {
        'bce': bce,
        'dice_loss': dice_loss,
        'structure_loss': structure_loss_approx,
        'wbce': wbce,
        'wiou': wiou
    }


def measure_F2_disagreement_metrics(pred_dict):
    """F2: Cross-view disagreement metrics."""
    prob_I = pred_dict['prob_I']
    prob_H = pred_dict['prob_H']
    prob_V = pred_dict['prob_V']

    mask_I = pred_dict['mask_I']
    mask_H = pred_dict['mask_H']
    mask_V = pred_dict['mask_V']

    # Soft disagreement
    mae_H = np.abs(prob_I - prob_H).mean()
    mae_V = np.abs(prob_I - prob_V).mean()

    # Hard disagreement (flip gap)
    def dice(m1, m2):
        m1_flat = m1.flatten()
        m2_flat = m2.flatten()
        intersection = (m1_flat * m2_flat).sum()
        return (2.0 * intersection + 1.0) / (m1_flat.sum() + m2_flat.sum() + 1.0)

    gap_H = 1.0 - dice(mask_I, mask_H)
    gap_V = 1.0 - dice(mask_I, mask_V)

    return {
        'mae_H': mae_H,
        'mae_V': mae_V,
        'gap_H': gap_H,
        'gap_V': gap_V,
        'mae_mean': (mae_H + mae_V) / 2.0,
        'gap_mean': (gap_H + gap_V) / 2.0
    }


def measure_F3_segmentation_errors(pred_dict):
    """F3: Segmentation error counts."""
    mask_I = pred_dict['mask_I']
    gt = pred_dict['gt_mask'].astype(bool)

    # False negatives and false positives
    fn = (gt & (~mask_I)).sum()
    fp = ((~gt) & mask_I).sum()
    total_error = fn + fp

    total_pixels = gt.size
    fg_pixels = gt.sum()
    bg_pixels = total_pixels - fg_pixels

    return {
        'fn': fn,
        'fp': fp,
        'total_error': total_error,
        'fn_rate': fn / fg_pixels if fg_pixels > 0 else 0.0,
        'fp_rate': fp / bg_pixels if bg_pixels > 0 else 0.0
    }


def measure_F4_correlation_analysis(pred_dict):
    """F4: Correlation between disagreement, loss, and error.

    Key question: Is disagreement redundant with supervised loss?
    """
    # Get all measurements
    loss_metrics = measure_F1_supervised_loss_per_image(pred_dict)
    disagreement_metrics = measure_F2_disagreement_metrics(pred_dict)
    error_metrics = measure_F3_segmentation_errors(pred_dict)

    return {
        'loss': loss_metrics,
        'disagreement': disagreement_metrics,
        'error': error_metrics
    }


def process_predictions(h5_file, store_per_image=False):
    """Process HDF5 file and compute all Measurement F metrics."""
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

                # Store per-image data for correlation
                image_data = []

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

                    F4 = measure_F4_correlation_analysis(pred_dict)

                    image_data.append({
                        'image': img_name,
                        'bce': F4['loss']['bce'],
                        'dice_loss': F4['loss']['dice_loss'],
                        'structure_loss': F4['loss']['structure_loss'],
                        'mae_mean': F4['disagreement']['mae_mean'],
                        'gap_mean': F4['disagreement']['gap_mean'],
                        'total_error': F4['error']['total_error'],
                        'fn': F4['error']['fn'],
                        'fp': F4['error']['fp']
                    })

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
                            'F1_supervised_loss': F4['loss'],
                            'F2_disagreement': F4['disagreement'],
                            'F3_error': F4['error']
                        })

                # Compute correlations across images
                split_results = compute_correlations(image_data)
                split_results['n_images'] = len(image_data)

                seed_results['splits'][split_name] = split_results

            results['seeds'][seed_name] = seed_results

    return results, per_image_records


def compute_correlations(image_data):
    """Compute correlation analysis across images."""
    # Extract arrays
    bce = np.array([d['bce'] for d in image_data])
    dice_loss = np.array([d['dice_loss'] for d in image_data])
    structure_loss = np.array([d['structure_loss'] for d in image_data])
    mae_mean = np.array([d['mae_mean'] for d in image_data])
    gap_mean = np.array([d['gap_mean'] for d in image_data])
    total_error = np.array([d['total_error'] for d in image_data])
    fn = np.array([d['fn'] for d in image_data])
    fp = np.array([d['fp'] for d in image_data])

    def safe_corr(x, y):
        """Compute correlation, return None if invalid."""
        if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
            return None, None
        return stats.pearsonr(x, y)

    def safe_spearman(x, y):
        """Compute Spearman correlation, return None if invalid."""
        if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
            return None, None
        return stats.spearmanr(x, y)

    # Disagreement vs loss
    corr_mae_bce, p_mae_bce = safe_corr(mae_mean, bce)
    corr_mae_structure, p_mae_structure = safe_corr(mae_mean, structure_loss)
    corr_gap_bce, p_gap_bce = safe_corr(gap_mean, bce)
    corr_gap_structure, p_gap_structure = safe_corr(gap_mean, structure_loss)

    # Disagreement vs error
    corr_mae_error, p_mae_error = safe_corr(mae_mean, total_error)
    corr_gap_error, p_gap_error = safe_corr(gap_mean, total_error)

    # Loss vs error
    corr_bce_error, p_bce_error = safe_corr(bce, total_error)
    corr_structure_error, p_structure_error = safe_corr(structure_loss, total_error)

    # Spearman rank correlations (more robust)
    spear_mae_structure, sp_mae_structure = safe_spearman(mae_mean, structure_loss)
    spear_gap_structure, sp_gap_structure = safe_spearman(gap_mean, structure_loss)

    # Redundancy: how much disagreement variance is explained by loss?
    # R² from linear regression
    def compute_r_squared(x, y):
        """Compute R² (variance explained)."""
        if len(x) < 2 or np.std(y) == 0:
            return None
        from scipy.stats import linregress
        slope, intercept, r_value, p_value, std_err = linregress(x, y)
        return r_value ** 2

    r2_mae_by_structure = compute_r_squared(structure_loss, mae_mean)
    r2_gap_by_structure = compute_r_squared(structure_loss, gap_mean)

    # Partial correlation: disagreement vs error, controlling for loss
    def partial_correlation(x, y, z):
        """Partial correlation of x and y controlling for z."""
        if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0 or np.std(z) == 0:
            return None
        # Use residuals method
        from scipy.stats import linregress
        # Residuals of x ~ z
        slope_xz, intercept_xz = linregress(z, x)[:2]
        x_res = x - (slope_xz * z + intercept_xz)
        # Residuals of y ~ z
        slope_yz, intercept_yz = linregress(z, y)[:2]
        y_res = y - (slope_yz * z + intercept_yz)
        # Correlation of residuals
        if np.std(x_res) == 0 or np.std(y_res) == 0:
            return None
        return np.corrcoef(x_res, y_res)[0, 1]

    partial_mae_error_control_structure = partial_correlation(mae_mean, total_error, structure_loss)
    partial_gap_error_control_structure = partial_correlation(gap_mean, total_error, structure_loss)

    return {
        'correlation_disagreement_vs_loss': {
            'mae_vs_bce': {'r': corr_mae_bce, 'p': p_mae_bce},
            'mae_vs_structure_loss': {'r': corr_mae_structure, 'p': p_mae_structure},
            'gap_vs_bce': {'r': corr_gap_bce, 'p': p_gap_bce},
            'gap_vs_structure_loss': {'r': corr_gap_structure, 'p': p_gap_structure},
            'mae_vs_structure_spearman': {'r': spear_mae_structure, 'p': sp_mae_structure},
            'gap_vs_structure_spearman': {'r': spear_gap_structure, 'p': sp_gap_structure}
        },
        'correlation_disagreement_vs_error': {
            'mae_vs_total_error': {'r': corr_mae_error, 'p': p_mae_error},
            'gap_vs_total_error': {'r': corr_gap_error, 'p': p_gap_error}
        },
        'correlation_loss_vs_error': {
            'bce_vs_total_error': {'r': corr_bce_error, 'p': p_bce_error},
            'structure_vs_total_error': {'r': corr_structure_error, 'p': p_structure_error}
        },
        'redundancy_analysis': {
            'r2_mae_explained_by_structure': r2_mae_by_structure,
            'r2_gap_explained_by_structure': r2_gap_by_structure,
            'redundancy_fraction_mae': r2_mae_by_structure,
            'redundancy_fraction_gap': r2_gap_by_structure,
            'incremental_signal_mae': 1 - r2_mae_by_structure if r2_mae_by_structure is not None else None,
            'incremental_signal_gap': 1 - r2_gap_by_structure if r2_gap_by_structure is not None else None
        },
        'partial_correlation': {
            'mae_vs_error_controlling_structure': partial_mae_error_control_structure,
            'gap_vs_error_controlling_structure': partial_gap_error_control_structure
        },
        'summary_stats': {
            'mean_bce': float(np.mean(bce)),
            'mean_structure_loss': float(np.mean(structure_loss)),
            'mean_mae': float(np.mean(mae_mean)),
            'mean_gap': float(np.mean(gap_mean)),
            'mean_total_error': float(np.mean(total_error))
        }
    }


def main():
    parser = argparse.ArgumentParser(description='Measurement F: Incremental Information Beyond Supervised Loss')
    parser.add_argument('--predictions', type=str, nargs='+', required=True,
                       help='HDF5 prediction files')
    parser.add_argument('--output', type=str, default='measurement_F_results.json',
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
    print("MEASUREMENT F SUMMARY")
    print("="*60)

    for res in all_results:
        print(f"\n{res['network']} - {res['checkpoint_prefix']}:")
        for seed_name, seed_res in res['seeds'].items():
            print(f"  {seed_name}:")
            for split_name, split_res in seed_res['splits'].items():
                redundancy = split_res['redundancy_analysis']
                r2_mae = redundancy['r2_mae_explained_by_structure']
                r2_gap = redundancy['r2_gap_explained_by_structure']

                if r2_mae is not None and r2_gap is not None:
                    print(f"    {split_name:15s} Redundancy: MAE={r2_mae:.2%}  Gap={r2_gap:.2%}  " +
                          f"Incremental: MAE={1-r2_mae:.2%}  Gap={1-r2_gap:.2%}")
                else:
                    print(f"    {split_name:15s} Insufficient variance for correlation")


if __name__ == '__main__':
    main()

