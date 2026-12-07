#!/usr/bin/env python
"""Measurement A: Reflection Inconsistency and Calibration Analysis.

Analyzes whether flip gap represents spatial geometry differences, confidence
differences, or a mixture of both.

Usage:
  python measure_A.py --predictions diag_predictions_pvt_PVT_FLIP1.h5
  python measure_A.py --predictions diag_predictions_*.h5 --output results_A.json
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


def compute_soft_dice(prob1, prob2, smooth=1.0):
    """Soft Dice similarity between probability maps.

    NOTE: This is a similarity metric (1.0 for identical probs), not the
    conventional soft Dice loss used in segmentation training (which compares
    prob with binary GT). For segmentation evaluation, use compute_dice on
    thresholded masks.

    This measures agreement between two probability maps without requiring
    a threshold or ground truth.
    """
    p1 = prob1.flatten()
    p2 = prob2.flatten()
    intersection = (p1 * p2).sum()
    return (2.0 * intersection + smooth) / (p1.sum() + p2.sum() + smooth)


def prob_mae(prob1, prob2):
    """Mean absolute error between probability maps."""
    return np.abs(prob1 - prob2).mean()


def prob_cosine_similarity(prob1, prob2):
    """Cosine similarity between probability maps (flattened as vectors)."""
    p1 = prob1.flatten()
    p2 = prob2.flatten()

    norm1 = np.linalg.norm(p1)
    norm2 = np.linalg.norm(p2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return np.dot(p1, p2) / (norm1 * norm2)


def js_divergence(p, q, eps=1e-10):
    """Jensen-Shannon divergence between two probability distributions.

    Implements numerically stable Bernoulli JS divergence in float64.

    Args:
        p, q: Probability maps (H, W), each pixel is Bernoulli parameter
        eps: Small constant for numerical stability

    Returns:
        js: Mean JS divergence, or None if inputs invalid or numerical issues
    """
    # Input validation
    if not isinstance(p, np.ndarray) or not isinstance(q, np.ndarray):
        return None

    if p.shape != q.shape:
        return None

    # Check for NaN or inf
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(q))):
        return None

    # Check bounds [0, 1]
    if not (np.all((p >= 0) & (p <= 1)) and np.all((q >= 0) & (q <= 1))):
        return None

    # Convert to float64 for stability
    p = p.astype(np.float64)
    q = q.astype(np.float64)

    # Clip to valid probability range with epsilon margin
    p = np.clip(p, eps, 1.0 - eps)
    q = np.clip(q, eps, 1.0 - eps)

    # Bernoulli distributions: [1-p, p] and [1-q, q]
    p_dist = np.stack([1.0 - p, p], axis=-1)
    q_dist = np.stack([1.0 - q, q], axis=-1)

    m = 0.5 * (p_dist + q_dist)

    # Ensure m has valid probabilities
    m = np.clip(m, eps, 1.0)

    # KL divergence: sum(p * log(p/m))
    # Use np.where to handle any remaining numerical issues
    with np.errstate(divide='ignore', invalid='ignore'):
        log_pm = np.log(p_dist / m)
        log_qm = np.log(q_dist / m)

        # Replace inf/nan with 0
        log_pm = np.where(np.isfinite(log_pm), log_pm, 0.0)
        log_qm = np.where(np.isfinite(log_qm), log_qm, 0.0)

        kl_pm = (p_dist * log_pm).sum(axis=-1)
        kl_qm = (q_dist * log_qm).sum(axis=-1)

    js = 0.5 * (kl_pm + kl_qm)

    # Final validation
    if not np.all(np.isfinite(js)):
        return None  # Return None if still have issues

    # JS divergence is bounded [0, ln(2)] ≈ [0, 0.693]
    js_mean = js.mean()
    if js_mean < 0 or js_mean > 1.0:  # Sanity check (ln(2) = 0.693)
        return None

    return float(js_mean)


def measure_A1_hard_flip_gap(pred_dict):
    """A1: Reproduce existing hard-mask flip gap measurement."""
    mask_I = pred_dict['mask_I']
    mask_H = pred_dict['mask_H']
    mask_V = pred_dict['mask_V']

    # Horizontal flip gap
    gap_H = 1.0 - compute_dice(mask_I, mask_H)

    # Vertical flip gap
    gap_V = 1.0 - compute_dice(mask_I, mask_V)

    return {'gap_H': gap_H, 'gap_V': gap_V}


def measure_A2_threshold_dependent(pred_dict, thresholds=[0.3, 0.4, 0.5, 0.6, 0.7]):
    """A2: Disagreement vs threshold curve."""
    prob_I = pred_dict['prob_I']
    prob_H = pred_dict['prob_H']
    prob_V = pred_dict['prob_V']

    gaps_H = []
    gaps_V = []

    for thresh in thresholds:
        mask_I_t = prob_I > thresh
        mask_H_t = prob_H > thresh
        mask_V_t = prob_V > thresh

        gap_H = 1.0 - compute_dice(mask_I_t, mask_H_t)
        gap_V = 1.0 - compute_dice(mask_I_t, mask_V_t)

        gaps_H.append(gap_H)
        gaps_V.append(gap_V)

    return {
        'thresholds': thresholds,
        'gaps_H': gaps_H,
        'gaps_V': gaps_V
    }


def measure_A3_threshold_averaged(pred_dict, n_thresholds=50):
    """A3: Threshold-averaged disagreement.

    Average disagreement across a dense set of thresholds to avoid
    dependence on a single threshold choice.
    """
    prob_I = pred_dict['prob_I']
    prob_H = pred_dict['prob_H']
    prob_V = pred_dict['prob_V']

    thresholds = np.linspace(0.1, 0.9, n_thresholds)
    gaps_H = []
    gaps_V = []

    for thresh in thresholds:
        mask_I_t = prob_I > thresh
        mask_H_t = prob_H > thresh
        mask_V_t = prob_V > thresh

        gap_H = 1.0 - compute_dice(mask_I_t, mask_H_t)
        gap_V = 1.0 - compute_dice(mask_I_t, mask_V_t)

        gaps_H.append(gap_H)
        gaps_V.append(gap_V)

    return {
        'gap_H_mean': np.mean(gaps_H),
        'gap_V_mean': np.mean(gaps_V),
        'gap_H_std': np.std(gaps_H),
        'gap_V_std': np.std(gaps_V),
        'n_thresholds': n_thresholds
    }


def measure_A4_soft_disagreement(pred_dict):
    """A4: Soft prediction disagreements in multiple metrics."""
    prob_I = pred_dict['prob_I']
    prob_H = pred_dict['prob_H']
    prob_V = pred_dict['prob_V']

    logit_I = pred_dict['logit_I']
    logit_H = pred_dict['logit_H']
    logit_V = pred_dict['logit_V']

    # Horizontal disagreements
    mae_H = np.abs(prob_I - prob_H).mean()
    mse_H = ((prob_I - prob_H) ** 2).mean()
    soft_dice_H = 1.0 - compute_soft_dice(prob_I, prob_H)
    logit_l2_H = np.sqrt(((logit_I - logit_H) ** 2).mean())
    js_H = js_divergence(prob_I, prob_H)

    # Vertical disagreements
    mae_V = np.abs(prob_I - prob_V).mean()
    mse_V = ((prob_I - prob_V) ** 2).mean()
    soft_dice_V = 1.0 - compute_soft_dice(prob_I, prob_V)
    logit_l2_V = np.sqrt(((logit_I - logit_V) ** 2).mean())
    js_V = js_divergence(prob_I, prob_V)

    return {
        'H': {
            'mae': mae_H,
            'mse': mse_H,
            'soft_dice_gap': soft_dice_H,
            'logit_l2': logit_l2_H,
            'js_divergence': js_H
        },
        'V': {
            'mae': mae_V,
            'mse': mse_V,
            'soft_dice_gap': soft_dice_V,
            'logit_l2': logit_l2_V,
            'js_divergence': js_V
        }
    }


def measure_A5_calibration(pred_dict):
    """A5: Calibration vs spatial disagreement - normalization effect."""
    prob_I = pred_dict['prob_I']
    prob_H = pred_dict['prob_H']
    prob_V = pred_dict['prob_V']

    prob_I_norm = pred_dict['prob_I_norm']
    prob_H_norm = pred_dict['prob_H_norm']
    prob_V_norm = pred_dict['prob_V_norm']

    gt = pred_dict['gt_mask']

    # Disagreement before normalization
    mae_H_raw = np.abs(prob_I - prob_H).mean()
    mae_V_raw = np.abs(prob_I - prob_V).mean()

    # Disagreement after normalization
    mae_H_norm = np.abs(prob_I_norm - prob_H_norm).mean()
    mae_V_norm = np.abs(prob_I_norm - prob_V_norm).mean()

    # Reduction percentage
    reduction_H = 100.0 * (mae_H_raw - mae_H_norm) / (mae_H_raw + 1e-10)
    reduction_V = 100.0 * (mae_V_raw - mae_V_norm) / (mae_V_raw + 1e-10)

    # Foreground/background ranking (AUROC)
    # Flatten and compute AUROC for foreground prediction
    gt_flat = gt.flatten()

    if gt_flat.sum() > 0 and gt_flat.sum() < gt_flat.size:  # Has both FG and BG
        try:
            from sklearn.metrics import roc_auc_score, average_precision_score

            auroc_I = roc_auc_score(gt_flat, prob_I.flatten())
            auroc_H = roc_auc_score(gt_flat, prob_H.flatten())
            auroc_V = roc_auc_score(gt_flat, prob_V.flatten())

            ap_I = average_precision_score(gt_flat, prob_I.flatten())
            ap_H = average_precision_score(gt_flat, prob_H.flatten())
            ap_V = average_precision_score(gt_flat, prob_V.flatten())
        except:
            auroc_I = auroc_H = auroc_V = None
            ap_I = ap_H = ap_V = None
    else:
        auroc_I = auroc_H = auroc_V = None
        ap_I = ap_H = ap_V = None

    # Cross-view rank correlation
    corr_H, _ = stats.spearmanr(prob_I.flatten(), prob_H.flatten())
    corr_V, _ = stats.spearmanr(prob_I.flatten(), prob_V.flatten())

    return {
        'disagreement_reduction_H': reduction_H,
        'disagreement_reduction_V': reduction_V,
        'mae_H_raw': mae_H_raw,
        'mae_H_norm': mae_H_norm,
        'mae_V_raw': mae_V_raw,
        'mae_V_norm': mae_V_norm,
        'auroc': {'I': auroc_I, 'H': auroc_H, 'V': auroc_V},
        'average_precision': {'I': ap_I, 'H': ap_H, 'V': ap_V},
        'spearman_corr_H': corr_H,
        'spearman_corr_V': corr_V
    }


def process_predictions(h5_file, store_per_image=False):
    """Process one HDF5 file and compute all Measurement A metrics."""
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

        # Process each seed
        for seed_name in f.keys():
            seed_results = {
                'splits': {}
            }

            seed_group = f[seed_name]

            # Process each split (train, test sets)
            for split_name in seed_group.keys():
                split_group = seed_group[split_name]

                # Aggregate metrics across images
                A1_results = []
                A2_results = []
                A3_results = []
                A4_results = []
                A5_results = []

                for img_name in tqdm(split_group.keys(),
                                    desc=f"{seed_name}/{split_name}",
                                    leave=False):
                    img_group = split_group[img_name]

                    # Load predictions
                    pred_dict = {
                        'prob_I': img_group['prob_I'][:],
                        'prob_H': img_group['prob_H'][:],
                        'prob_V': img_group['prob_V'][:],
                        'logit_I': img_group['logit_I'][:],
                        'logit_H': img_group['logit_H'][:],
                        'logit_V': img_group['logit_V'][:],
                        'prob_I_norm': img_group['prob_I_norm'][:],
                        'prob_H_norm': img_group['prob_H_norm'][:],
                        'prob_V_norm': img_group['prob_V_norm'][:],
                        'gt_mask': img_group['gt_mask'][:],
                        'mask_I': img_group['prob_I'][:] > 0.5,
                        'mask_H': img_group['prob_H'][:] > 0.5,
                        'mask_V': img_group['prob_V'][:] > 0.5,
                    }

                    # Compute measurements
                    A1 = measure_A1_hard_flip_gap(pred_dict)
                    A2 = measure_A2_threshold_dependent(pred_dict)
                    A3 = measure_A3_threshold_averaged(pred_dict)
                    A4 = measure_A4_soft_disagreement(pred_dict)
                    A5 = measure_A5_calibration(pred_dict)

                    A1_results.append(A1)
                    A2_results.append(A2)
                    A3_results.append(A3)
                    A4_results.append(A4)
                    A5_results.append(A5)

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
                            'A1': A1,
                            'A2': A2,
                            'A3': A3,
                            'A4': A4,
                            'A5': A5
                        })

                # Aggregate
                split_results = {
                    'n_images': len(A1_results),
                    'A1_hard_flip_gap': aggregate_A1(A1_results),
                    'A2_threshold_curve': aggregate_A2(A2_results),
                    'A3_threshold_averaged': aggregate_A3(A3_results),
                    'A4_soft_disagreement': aggregate_A4(A4_results),
                    'A5_calibration': aggregate_A5(A5_results)
                }

                seed_results['splits'][split_name] = split_results

            results['seeds'][seed_name] = seed_results

    return results, per_image_records


def aggregate_A1(results_list):
    """Aggregate A1 results across images."""
    gaps_H = [r['gap_H'] for r in results_list]
    gaps_V = [r['gap_V'] for r in results_list]

    return {
        'gap_H_mean': np.mean(gaps_H),
        'gap_H_std': np.std(gaps_H),
        'gap_V_mean': np.mean(gaps_V),
        'gap_V_std': np.std(gaps_V)
    }


def aggregate_A2(results_list):
    """Aggregate A2 threshold curves."""
    thresholds = results_list[0]['thresholds']

    gaps_H_per_thresh = [[] for _ in thresholds]
    gaps_V_per_thresh = [[] for _ in thresholds]

    for r in results_list:
        for i, (gH, gV) in enumerate(zip(r['gaps_H'], r['gaps_V'])):
            gaps_H_per_thresh[i].append(gH)
            gaps_V_per_thresh[i].append(gV)

    return {
        'thresholds': thresholds,
        'gaps_H_mean': [np.mean(g) for g in gaps_H_per_thresh],
        'gaps_H_std': [np.std(g) for g in gaps_H_per_thresh],
        'gaps_V_mean': [np.mean(g) for g in gaps_V_per_thresh],
        'gaps_V_std': [np.std(g) for g in gaps_V_per_thresh]
    }


def aggregate_A3(results_list):
    """Aggregate A3 threshold-averaged disagreement."""
    return {
        'gap_H_mean': np.mean([r['gap_H_mean'] for r in results_list]),
        'gap_H_std_across_images': np.std([r['gap_H_mean'] for r in results_list]),
        'gap_V_mean': np.mean([r['gap_V_mean'] for r in results_list]),
        'gap_V_std_across_images': np.std([r['gap_V_mean'] for r in results_list]),
        'within_image_std_H_mean': np.mean([r['gap_H_std'] for r in results_list]),
        'within_image_std_V_mean': np.mean([r['gap_V_std'] for r in results_list])
    }


def aggregate_A4(results_list):
    """Aggregate A4 soft disagreements."""
    metrics = ['mae', 'mse', 'soft_dice_gap', 'logit_l2', 'js_divergence']

    agg = {'H': {}, 'V': {}}

    for ori in ['H', 'V']:
        for metric in metrics:
            values = [r[ori][metric] for r in results_list]
            agg[ori][f'{metric}_mean'] = np.mean(values)
            agg[ori][f'{metric}_std'] = np.std(values)

    return agg


def aggregate_A5(results_list):
    """Aggregate A5 calibration metrics."""
    # Disagreement reduction
    red_H = [r['disagreement_reduction_H'] for r in results_list]
    red_V = [r['disagreement_reduction_V'] for r in results_list]

    # Rank correlations
    corr_H = [r['spearman_corr_H'] for r in results_list if not np.isnan(r['spearman_corr_H'])]
    corr_V = [r['spearman_corr_V'] for r in results_list if not np.isnan(r['spearman_corr_V'])]

    # AUROC (only images with both FG and BG)
    auroc_valid = [r for r in results_list if r['auroc']['I'] is not None]

    if auroc_valid:
        auroc_I = [r['auroc']['I'] for r in auroc_valid]
        auroc_H = [r['auroc']['H'] for r in auroc_valid]
        auroc_V = [r['auroc']['V'] for r in auroc_valid]

        ap_I = [r['average_precision']['I'] for r in auroc_valid]
        ap_H = [r['average_precision']['H'] for r in auroc_valid]
        ap_V = [r['average_precision']['V'] for r in auroc_valid]
    else:
        auroc_I = auroc_H = auroc_V = []
        ap_I = ap_H = ap_V = []

    return {
        'disagreement_reduction_H_mean': np.mean(red_H),
        'disagreement_reduction_H_std': np.std(red_H),
        'disagreement_reduction_V_mean': np.mean(red_V),
        'disagreement_reduction_V_std': np.std(red_V),
        'spearman_corr_H_mean': np.mean(corr_H) if corr_H else None,
        'spearman_corr_V_mean': np.mean(corr_V) if corr_V else None,
        'auroc_I_mean': np.mean(auroc_I) if auroc_I else None,
        'auroc_H_mean': np.mean(auroc_H) if auroc_H else None,
        'auroc_V_mean': np.mean(auroc_V) if auroc_V else None,
        'ap_I_mean': np.mean(ap_I) if ap_I else None,
        'ap_H_mean': np.mean(ap_H) if ap_H else None,
        'ap_V_mean': np.mean(ap_V) if ap_V else None,
        'n_images_with_auroc': len(auroc_valid)
    }


def main():
    parser = argparse.ArgumentParser(description='Measurement A: Reflection Inconsistency and Calibration')
    parser.add_argument('--predictions', type=str, nargs='+', required=True,
                       help='HDF5 prediction files')
    parser.add_argument('--output', type=str, default='measurement_A_results.json',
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

    # Save results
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
    print("MEASUREMENT A SUMMARY")
    print("="*60)

    for res in all_results:
        print(f"\n{res['network']} - {res['checkpoint_prefix']}:")
        for seed_name, seed_res in res['seeds'].items():
            print(f"  {seed_name}:")
            for split_name, split_res in seed_res['splits'].items():
                A1 = split_res['A1_hard_flip_gap']
                print(f"    {split_name:15s} Flip Gap H: {A1['gap_H_mean']:.3f}±{A1['gap_H_std']:.3f}  " +
                      f"V: {A1['gap_V_mean']:.3f}±{A1['gap_V_std']:.3f}")


if __name__ == '__main__':
    main()
