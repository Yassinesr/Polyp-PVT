#!/usr/bin/env python
"""Measurement C: Cross-View Error Complementarity.

Determines if transformed views contain complementary segmentation information
or if they predominantly repeat the same errors.

Usage:
  python measure_C.py --predictions diag_predictions_pvt_PVT_FLIP1.h5
"""
import argparse
import json
from pathlib import Path

import numpy as np
import h5py
from tqdm import tqdm
from scipy.ndimage import distance_transform_edt


def compute_dice(mask1, mask2, smooth=1.0):
    """Dice coefficient between binary masks."""
    m1 = mask1.flatten()
    m2 = mask2.flatten()
    intersection = (m1 * m2).sum()
    return (2.0 * intersection + smooth) / (m1.sum() + m2.sum() + smooth)


def compute_boundary_mask(gt_mask, distance=3):
    """Compute boundary mask: pixels within distance from GT edge.

    Args:
        gt_mask: Boolean array, ground truth mask
        distance: Max distance from edge to be considered boundary (default 3)

    Returns:
        Boolean array: True for boundary pixels
    """
    gt_bool = gt_mask.astype(bool)

    # Distance to nearest FG pixel (from any location)
    dist_from_fg = distance_transform_edt(~gt_bool)
    # Distance to nearest BG pixel (from any location)
    dist_from_bg = distance_transform_edt(gt_bool)

    # Boundary: within distance of BOTH FG and BG edges
    boundary = (dist_from_fg <= distance) & (dist_from_bg <= distance)
    return boundary


def measure_C1_correctness_patterns(pred_dict):
    """C1: Pixelwise correctness patterns across orientations.

    For each pixel, classify into patterns:
    - Both correct (I and H both match GT)
    - I correct, H wrong
    - I wrong, H correct
    - Both wrong
    """
    mask_I = pred_dict['mask_I']
    mask_H = pred_dict['mask_H']
    mask_V = pred_dict['mask_V']
    gt = pred_dict['gt_mask']

    # Correctness masks
    correct_I = (mask_I == gt)
    correct_H = (mask_H == gt)
    correct_V = (mask_V == gt)

    # Pairwise patterns (I vs H)
    both_correct_IH = correct_I & correct_H
    I_correct_H_wrong = correct_I & (~correct_H)
    I_wrong_H_correct = (~correct_I) & correct_H
    both_wrong_IH = (~correct_I) & (~correct_H)

    # Pairwise patterns (I vs V)
    both_correct_IV = correct_I & correct_V
    I_correct_V_wrong = correct_I & (~correct_V)
    I_wrong_V_correct = (~correct_I) & correct_V
    both_wrong_IV = (~correct_I) & (~correct_V)

    # Three-view patterns
    all_correct = correct_I & correct_H & correct_V
    all_wrong = (~correct_I) & (~correct_H) & (~correct_V)
    at_least_one_correct = correct_I | correct_H | correct_V

    # Count pixels
    total = gt.size
    fg = gt.sum()
    bg = total - fg

    def safe_divide(num, denom):
        return num / denom if denom > 0 else 0.0

    # Overall proportions
    results = {
        'pairwise_IH': {
            'both_correct': both_correct_IH.sum() / total,
            'I_correct_H_wrong': I_correct_H_wrong.sum() / total,
            'I_wrong_H_correct': I_wrong_H_correct.sum() / total,
            'both_wrong': both_wrong_IH.sum() / total
        },
        'pairwise_IV': {
            'both_correct': both_correct_IV.sum() / total,
            'I_correct_V_wrong': I_correct_V_wrong.sum() / total,
            'I_wrong_V_correct': I_wrong_V_correct.sum() / total,
            'both_wrong': both_wrong_IV.sum() / total
        },
        'three_view': {
            'all_correct': all_correct.sum() / total,
            'all_wrong': all_wrong.sum() / total,
            'at_least_one_correct': at_least_one_correct.sum() / total
        }
    }

    # Foreground analysis
    if fg > 0:
        results['foreground'] = {
            'both_correct_IH': (both_correct_IH & gt).sum() / fg,
            'complementary_IH': ((I_correct_H_wrong | I_wrong_H_correct) & gt).sum() / fg,
            'both_wrong_IH': (both_wrong_IH & gt).sum() / fg,
            'all_correct': (all_correct & gt).sum() / fg,
            'all_wrong': (all_wrong & gt).sum() / fg
        }

    # Background analysis
    if bg > 0:
        results['background'] = {
            'both_correct_IH': (both_correct_IH & (~gt)).sum() / bg,
            'complementary_IH': ((I_correct_H_wrong | I_wrong_H_correct) & (~gt)).sum() / bg,
            'both_wrong_IH': (both_wrong_IH & (~gt)).sum() / bg
        }

    return results


def measure_C2_shared_vs_specific_errors(pred_dict):
    """C2: Shared vs orientation-specific errors.

    Calculate areas of shared and specific false negatives and false positives.
    Stratified by FG/BG and boundary/interior.
    """
    mask_I = pred_dict['mask_I']
    mask_H = pred_dict['mask_H']
    mask_V = pred_dict['mask_V']
    gt = pred_dict['gt_mask']

    # False negatives (GT=1, pred=0)
    fn_I = gt & (~mask_I)
    fn_H = gt & (~mask_H)
    fn_V = gt & (~mask_V)

    # False positives (GT=0, pred=1)
    fp_I = (~gt) & mask_I
    fp_H = (~gt) & mask_H
    fp_V = (~gt) & mask_V

    # Shared errors (all views wrong in same way)
    shared_fn = fn_I & fn_H & fn_V
    shared_fp = fp_I & fp_H & fp_V

    # Orientation-specific errors
    specific_fn_I = fn_I & (~fn_H) & (~fn_V)
    specific_fn_H = fn_H & (~fn_I) & (~fn_V)
    specific_fn_V = fn_V & (~fn_I) & (~fn_H)

    specific_fp_I = fp_I & (~fp_H) & (~fp_V)
    specific_fp_H = fp_H & (~fp_I) & (~fp_V)
    specific_fp_V = fp_V & (~fp_I) & (~fp_H)

    # Total errors
    total_fn_I = fn_I.sum()
    total_fp_I = fp_I.sum()
    total_errors_I = total_fn_I + total_fp_I

    # Correctable: errors in I that at least one other view gets right
    correctable_fn = fn_I & (mask_H | mask_V)  # I misses but H or V gets it
    correctable_fp = fp_I & ((~mask_H) | (~mask_V))  # I false alarm but H or V doesn't

    # Boundary detection: pixels within 3 pixels of GT edge
    boundary_mask = compute_boundary_mask(gt, distance=3)
    interior_mask = ~boundary_mask

    def safe_divide(num, denom):
        return num / denom if denom > 0 else 0.0

    # Stratify correctable errors by FG/BG
    correctable_fn_fg = correctable_fn.sum()  # FN already restricted to GT=1
    correctable_fp_bg = correctable_fp.sum()  # FP already restricted to GT=0

    fn_original_fg = total_fn_I
    fp_original_bg = total_fp_I

    # Stratify by boundary/interior
    correctable_fn_boundary = (correctable_fn & boundary_mask).sum()
    correctable_fn_interior = (correctable_fn & interior_mask).sum()
    fn_original_boundary = (fn_I & boundary_mask).sum()
    fn_original_interior = (fn_I & interior_mask).sum()

    correctable_fp_boundary = (correctable_fp & boundary_mask).sum()
    correctable_fp_interior = (correctable_fp & interior_mask).sum()
    fp_original_boundary = (fp_I & boundary_mask).sum()
    fp_original_interior = (fp_I & interior_mask).sum()

    return {
        'shared_fn_area': shared_fn.sum(),
        'shared_fp_area': shared_fp.sum(),
        'shared_fn_fraction_of_I_fn': safe_divide(shared_fn.sum(), total_fn_I),
        'shared_fp_fraction_of_I_fp': safe_divide(shared_fp.sum(), total_fp_I),
        'specific_fn': {
            'I': specific_fn_I.sum(),
            'H': specific_fn_H.sum(),
            'V': specific_fn_V.sum()
        },
        'specific_fp': {
            'I': specific_fp_I.sum(),
            'H': specific_fp_H.sum(),
            'V': specific_fp_V.sum()
        },
        'correctable_errors': {
            'fn': correctable_fn.sum(),
            'fp': correctable_fp.sum(),
            'fn_fraction': safe_divide(correctable_fn.sum(), total_fn_I),
            'fp_fraction': safe_divide(correctable_fp.sum(), total_fp_I),
            'total_fraction': safe_divide(correctable_fn.sum() + correctable_fp.sum(), total_errors_I),
            'fn_correctable': correctable_fn.sum(),
            'fp_correctable': correctable_fp.sum(),
            'fn_original': total_fn_I,
            'fp_original': total_fp_I,
            'original_error_count': total_errors_I
        },
        'fg_bg_stratification': {
            'fg': {
                'fn_correctable': correctable_fn_fg,
                'fn_original': fn_original_fg,
                'fn_fraction': safe_divide(correctable_fn_fg, fn_original_fg)
            },
            'bg': {
                'fp_correctable': correctable_fp_bg,
                'fp_original': fp_original_bg,
                'fp_fraction': safe_divide(correctable_fp_bg, fp_original_bg)
            }
        },
        'boundary_interior_stratification': {
            'boundary': {
                'fn_correctable': correctable_fn_boundary,
                'fn_original': fn_original_boundary,
                'fn_fraction': safe_divide(correctable_fn_boundary, fn_original_boundary),
                'fp_correctable': correctable_fp_boundary,
                'fp_original': fp_original_boundary,
                'fp_fraction': safe_divide(correctable_fp_boundary, fp_original_boundary),
                'total_correctable': correctable_fn_boundary + correctable_fp_boundary,
                'total_original': fn_original_boundary + fp_original_boundary,
                'total_fraction': safe_divide(correctable_fn_boundary + correctable_fp_boundary,
                                              fn_original_boundary + fp_original_boundary)
            },
            'interior': {
                'fn_correctable': correctable_fn_interior,
                'fn_original': fn_original_interior,
                'fn_fraction': safe_divide(correctable_fn_interior, fn_original_interior),
                'fp_correctable': correctable_fp_interior,
                'fp_original': fp_original_interior,
                'fp_fraction': safe_divide(correctable_fp_interior, fp_original_interior),
                'total_correctable': correctable_fn_interior + correctable_fp_interior,
                'total_original': fn_original_interior + fp_original_interior,
                'total_fraction': safe_divide(correctable_fn_interior + correctable_fp_interior,
                                              fn_original_interior + fp_original_interior)
            }
        }
    }


def measure_C3_best_view_oracle(pred_dict):
    """C3: Best whole-view oracle.

    For each image, what's the Dice of the best-performing individual orientation?
    """
    mask_I = pred_dict['mask_I']
    mask_H = pred_dict['mask_H']
    mask_V = pred_dict['mask_V']
    gt = pred_dict['gt_mask']

    dice_I = compute_dice(mask_I, gt)
    dice_H = compute_dice(mask_H, gt)
    dice_V = compute_dice(mask_V, gt)

    best_dice = max(dice_I, dice_H, dice_V)
    best_view = ['I', 'H', 'V'][np.argmax([dice_I, dice_H, dice_V])]

    oracle_improvement = best_dice - dice_I

    return {
        'dice_I': dice_I,
        'dice_H': dice_H,
        'dice_V': dice_V,
        'best_dice': best_dice,
        'best_view': best_view,
        'oracle_improvement': oracle_improvement
    }


def measure_C4_pixelwise_hard_oracle(pred_dict):
    """C4: Pixelwise hard oracle.

    Construct oracle segmentation: for each pixel, use GT class (1 or 0)
    if at least one view is correct, otherwise use opposite of GT.
    """
    # Enforce boolean masks
    mask_I = (pred_dict['mask_I']).astype(bool)
    mask_H = (pred_dict['mask_H']).astype(bool)
    mask_V = (pred_dict['mask_V']).astype(bool)
    gt = (pred_dict['gt_mask']).astype(bool)

    # For each pixel, is at least one view correct?
    correct_I = (mask_I == gt)
    correct_H = (mask_H == gt)
    correct_V = (mask_V == gt)

    at_least_one_correct = correct_I | correct_H | correct_V

    # Oracle prediction: GT class where any view correct, opposite otherwise
    oracle_mask = np.where(at_least_one_correct, gt, ~gt).astype(bool)

    # Compute Dice
    oracle_dice = compute_dice(oracle_mask, gt)
    dice_I = compute_dice(mask_I, gt)
    dice_H = compute_dice(mask_H, gt)
    dice_V = compute_dice(mask_V, gt)

    improvement = oracle_dice - dice_I

    # Assertions: oracle cannot be worse than any individual view
    assert oracle_dice >= dice_I - 1e-6, f"Oracle ({oracle_dice:.4f}) worse than I ({dice_I:.4f})"
    assert oracle_dice >= dice_H - 1e-6, f"Oracle ({oracle_dice:.4f}) worse than H ({dice_H:.4f})"
    assert oracle_dice >= dice_V - 1e-6, f"Oracle ({oracle_dice:.4f}) worse than V ({dice_V:.4f})"

    return {
        'oracle_dice': oracle_dice,
        'oracle_mask': oracle_mask,  # Store for per-image C4/C5 comparison
        'original_dice': dice_I,
        'oracle_improvement': improvement,
        'dice_H': dice_H,
        'dice_V': dice_V
    }


def measure_C5_pixelwise_soft_oracle(pred_dict):
    """C5: Pixelwise soft oracle.

    For each pixel, select probability closest to ground truth.
    Evaluate using multiple metrics.

    Cross-check: Hard Dice at 0.5 threshold should match C4 when using
    identical thresholding and Dice conventions.
    """
    prob_I = pred_dict['prob_I']
    prob_H = pred_dict['prob_H']
    prob_V = pred_dict['prob_V']
    gt = pred_dict['gt_mask'].astype(np.float32)

    # Enforce boolean ground truth for binary operations
    gt_bool = (gt > 0.5).astype(bool)

    # For each pixel, pick prob closest to GT
    errors_I = np.abs(prob_I - gt)
    errors_H = np.abs(prob_H - gt)
    errors_V = np.abs(prob_V - gt)

    # Stack and find minimum error
    error_stack = np.stack([errors_I, errors_H, errors_V], axis=0)
    best_idx = np.argmin(error_stack, axis=0)

    # Select best probability per pixel
    prob_stack = np.stack([prob_I, prob_H, prob_V], axis=0)
    oracle_prob = np.take_along_axis(prob_stack, best_idx[None, :, :], axis=0).squeeze(0)

    # Evaluate oracle
    # BCE
    eps = 1e-7
    oracle_prob_clipped = np.clip(oracle_prob, eps, 1 - eps)
    bce_oracle = -(gt * np.log(oracle_prob_clipped) + (1 - gt) * np.log(1 - oracle_prob_clipped)).mean()
    bce_I = -(gt * np.log(np.clip(prob_I, eps, 1 - eps)) + (1 - gt) * np.log(1 - np.clip(prob_I, eps, 1 - eps))).mean()

    # Soft Dice
    intersection_oracle = (oracle_prob * gt).sum()
    union_oracle = oracle_prob.sum() + gt.sum()
    soft_dice_oracle = (2.0 * intersection_oracle + 1.0) / (union_oracle + 1.0)

    intersection_I = (prob_I * gt).sum()
    union_I = prob_I.sum() + gt.sum()
    soft_dice_I = (2.0 * intersection_I + 1.0) / (union_I + 1.0)

    # Hard Dice at 0.5 (for C4 comparison)
    oracle_mask_c5 = (oracle_prob > 0.5).astype(bool)
    hard_dice_oracle = compute_dice(oracle_mask_c5, gt_bool)
    hard_dice_I = compute_dice((prob_I > 0.5).astype(bool), gt_bool)

    return {
        'bce_oracle': bce_oracle,
        'bce_I': bce_I,
        'bce_improvement': bce_I - bce_oracle,
        'soft_dice_oracle': soft_dice_oracle,
        'soft_dice_I': soft_dice_I,
        'soft_dice_improvement': soft_dice_oracle - soft_dice_I,
        'hard_dice_oracle': hard_dice_oracle,
        'hard_dice_I': hard_dice_I,
        'hard_dice_improvement': hard_dice_oracle - hard_dice_I,
        'oracle_mask_c5': oracle_mask_c5  # Store for per-image C4/C5 comparison
    }


def measure_C6_fusion_baselines(pred_dict):
    """C6: Simple label-free fusion baselines.

    Mean prob, median prob, majority vote.
    These are inference-only diagnostics, not TTA proposals.
    """
    prob_I = pred_dict['prob_I']
    prob_H = pred_dict['prob_H']
    prob_V = pred_dict['prob_V']
    gt = pred_dict['gt_mask']

    mask_I = pred_dict['mask_I']
    mask_H = pred_dict['mask_H']
    mask_V = pred_dict['mask_V']

    # Mean probability
    prob_mean = (prob_I + prob_H + prob_V) / 3.0
    dice_mean = compute_dice(prob_mean > 0.5, gt)

    # Median probability
    prob_stack = np.stack([prob_I, prob_H, prob_V], axis=0)
    prob_median = np.median(prob_stack, axis=0)
    dice_median = compute_dice(prob_median > 0.5, gt)

    # Majority vote
    vote_stack = np.stack([mask_I, mask_H, mask_V], axis=0).astype(int)
    majority = vote_stack.sum(axis=0) >= 2
    dice_majority = compute_dice(majority, gt)

    # Original
    dice_I = compute_dice(mask_I, gt)

    return {
        'dice_I': dice_I,
        'dice_mean': dice_mean,
        'dice_median': dice_median,
        'dice_majority': dice_majority,
        'improvement_mean': dice_mean - dice_I,
        'improvement_median': dice_median - dice_I,
        'improvement_majority': dice_majority - dice_I
    }


def process_predictions(h5_file, store_per_image=False):
    """Process one HDF5 file and compute all Measurement C metrics."""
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

                C1_results = []
                C2_results = []
                C3_results = []
                C4_results = []
                C5_results = []
                C6_results = []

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

                    C1 = measure_C1_correctness_patterns(pred_dict)
                    C2 = measure_C2_shared_vs_specific_errors(pred_dict)
                    C3 = measure_C3_best_view_oracle(pred_dict)
                    C4 = measure_C4_pixelwise_hard_oracle(pred_dict)
                    C5 = measure_C5_pixelwise_soft_oracle(pred_dict)
                    C6 = measure_C6_fusion_baselines(pred_dict)

                    C1_results.append(C1)
                    C2_results.append(C2)
                    C3_results.append(C3)

                    # Per-image C4/C5 exact mask comparison
                    c4_mask = C4['oracle_mask']
                    c5_mask = C5['oracle_mask_c5']
                    masks_match = np.array_equal(c4_mask, c5_mask)

                    if not masks_match:
                        mismatch_pixels = np.sum(c4_mask != c5_mask)
                        total_pixels = c4_mask.size
                        print(f"WARNING: C4/C5 mask mismatch in {img_name}: {mismatch_pixels}/{total_pixels} pixels differ")

                    C4_results.append(C4)
                    C5_results.append(C5)
                    C6_results.append(C6)

                    if store_per_image:
                        gt = pred_dict['gt_mask']
                        mask_I = pred_dict['mask_I']
                        per_image_records.append({
                            'image': img_name,
                            'seed': seed_name,
                            'split': split_name,
                            'network': network,
                            'checkpoint_prefix': checkpoint_prefix,
                            'metadata': {
                                'shape': list(gt.shape),
                                'foreground_pixels': int(gt.sum()),
                                'foreground_fraction': float(gt.mean()),
                                'fn_I': int((gt & (~mask_I)).sum()),
                                'fp_I': int(((~gt) & mask_I).sum()),
                                'total_errors_I': int((gt != mask_I).sum())
                            },
                            'C1': C1,
                            'C2': C2,
                            'C3': C3,
                            'C4': {k: v for k, v in C4.items() if k != 'oracle_mask'},
                            'C5': {k: v for k, v in C5.items() if k != 'oracle_mask_c5'},
                            'C6': C6
                        })

                split_results = {
                    'n_images': len(C1_results),
                    'C1_correctness_patterns': aggregate_C1(C1_results),
                    'C2_shared_vs_specific': aggregate_C2(C2_results),
                    'C3_best_view_oracle': aggregate_C3(C3_results),
                    'C4_pixelwise_hard_oracle': aggregate_C4(C4_results),
                    'C5_pixelwise_soft_oracle': aggregate_C5(C5_results),
                    'C6_fusion_baselines': aggregate_C6(C6_results)
                }

                # Cross-check: C4 and C5 hard Dice should be similar
                c4_oracle = split_results['C4_pixelwise_hard_oracle']['oracle_dice_mean']
                c5_hard_oracle = split_results['C5_pixelwise_soft_oracle']['hard_dice_oracle_mean']
                if abs(c4_oracle - c5_hard_oracle) > 0.01:
                    print(f"WARNING: C4/C5 cross-check: C4 oracle={c4_oracle:.4f}, C5 hard oracle={c5_hard_oracle:.4f} (diff > 0.01)")

                seed_results['splits'][split_name] = split_results

            results['seeds'][seed_name] = seed_results

    return results, per_image_records


def aggregate_C1(results_list):
    """Aggregate C1 correctness patterns."""
    # Average across images
    return {
        'both_correct_IH_mean': np.mean([r['pairwise_IH']['both_correct'] for r in results_list]),
        'complementary_IH_mean': np.mean([r['pairwise_IH']['I_correct_H_wrong'] + r['pairwise_IH']['I_wrong_H_correct'] for r in results_list]),
        'both_wrong_IH_mean': np.mean([r['pairwise_IH']['both_wrong'] for r in results_list]),
        'all_correct_mean': np.mean([r['three_view']['all_correct'] for r in results_list]),
        'all_wrong_mean': np.mean([r['three_view']['all_wrong'] for r in results_list])
    }


def aggregate_C2(results_list):
    """Aggregate C2 shared vs specific errors.

    Report:
    1. Pooled error-weighted complementarity (sum correctable / sum original errors)
    2. Per-image complementarity conditional on nonzero original errors
    3. Number of zero-error images
    4. FG/BG and boundary/interior stratification
    """
    # Filter images with nonzero errors
    nonzero_error_images = [
        r for r in results_list
        if r['correctable_errors']['original_error_count'] > 0
    ]

    n_zero_error = len(results_list) - len(nonzero_error_images)

    # Pooled: sum across all images
    total_correctable_fn = sum(r['correctable_errors']['fn_correctable'] for r in results_list)
    total_correctable_fp = sum(r['correctable_errors']['fp_correctable'] for r in results_list)
    total_original_fn = sum(r['correctable_errors']['fn_original'] for r in results_list)
    total_original_fp = sum(r['correctable_errors']['fp_original'] for r in results_list)

    pooled_fn_fraction = total_correctable_fn / total_original_fn if total_original_fn > 0 else 0
    pooled_fp_fraction = total_correctable_fp / total_original_fp if total_original_fp > 0 else 0
    pooled_total_fraction = (total_correctable_fn + total_correctable_fp) / (total_original_fn + total_original_fp) if (total_original_fn + total_original_fp) > 0 else 0

    # Per-image: mean across images with nonzero errors
    if len(nonzero_error_images) > 0:
        per_image_fn_mean = np.mean([r['correctable_errors']['fn_fraction'] for r in nonzero_error_images])
        per_image_fp_mean = np.mean([r['correctable_errors']['fp_fraction'] for r in nonzero_error_images])
        per_image_total_mean = np.mean([r['correctable_errors']['total_fraction'] for r in nonzero_error_images])
    else:
        per_image_fn_mean = per_image_fp_mean = per_image_total_mean = None

    # FG/BG stratification
    total_fg_fn_correctable = sum(r['fg_bg_stratification']['fg']['fn_correctable'] for r in results_list)
    total_fg_fn_original = sum(r['fg_bg_stratification']['fg']['fn_original'] for r in results_list)
    total_bg_fp_correctable = sum(r['fg_bg_stratification']['bg']['fp_correctable'] for r in results_list)
    total_bg_fp_original = sum(r['fg_bg_stratification']['bg']['fp_original'] for r in results_list)

    fg_fn_fraction = total_fg_fn_correctable / total_fg_fn_original if total_fg_fn_original > 0 else 0
    bg_fp_fraction = total_bg_fp_correctable / total_bg_fp_original if total_bg_fp_original > 0 else 0

    # Boundary/interior stratification
    total_boundary_fn_correctable = sum(r['boundary_interior_stratification']['boundary']['fn_correctable'] for r in results_list)
    total_boundary_fn_original = sum(r['boundary_interior_stratification']['boundary']['fn_original'] for r in results_list)
    total_boundary_fp_correctable = sum(r['boundary_interior_stratification']['boundary']['fp_correctable'] for r in results_list)
    total_boundary_fp_original = sum(r['boundary_interior_stratification']['boundary']['fp_original'] for r in results_list)

    total_interior_fn_correctable = sum(r['boundary_interior_stratification']['interior']['fn_correctable'] for r in results_list)
    total_interior_fn_original = sum(r['boundary_interior_stratification']['interior']['fn_original'] for r in results_list)
    total_interior_fp_correctable = sum(r['boundary_interior_stratification']['interior']['fp_correctable'] for r in results_list)
    total_interior_fp_original = sum(r['boundary_interior_stratification']['interior']['fp_original'] for r in results_list)

    boundary_fn_fraction = total_boundary_fn_correctable / total_boundary_fn_original if total_boundary_fn_original > 0 else 0
    boundary_fp_fraction = total_boundary_fp_correctable / total_boundary_fp_original if total_boundary_fp_original > 0 else 0
    boundary_total_fraction = (total_boundary_fn_correctable + total_boundary_fp_correctable) / (total_boundary_fn_original + total_boundary_fp_original) if (total_boundary_fn_original + total_boundary_fp_original) > 0 else 0

    interior_fn_fraction = total_interior_fn_correctable / total_interior_fn_original if total_interior_fn_original > 0 else 0
    interior_fp_fraction = total_interior_fp_correctable / total_interior_fp_original if total_interior_fp_original > 0 else 0
    interior_total_fraction = (total_interior_fn_correctable + total_interior_fp_correctable) / (total_interior_fn_original + total_interior_fp_original) if (total_interior_fn_original + total_interior_fp_original) > 0 else 0

    return {
        'n_images': len(results_list),
        'n_zero_error_images': n_zero_error,
        'pooled_complementarity': {
            'fn_fraction': pooled_fn_fraction,
            'fp_fraction': pooled_fp_fraction,
            'total_fraction': pooled_total_fraction,
            'total_correctable': total_correctable_fn + total_correctable_fp,
            'total_original': total_original_fn + total_original_fp
        },
        'per_image_complementarity_given_nonzero_errors': {
            'fn_fraction_mean': per_image_fn_mean,
            'fp_fraction_mean': per_image_fp_mean,
            'total_fraction_mean': per_image_total_mean,
            'n_images': len(nonzero_error_images)
        },
        'shared_errors': {
            'fn_fraction_mean': np.mean([r['shared_fn_fraction_of_I_fn'] for r in results_list]),
            'fp_fraction_mean': np.mean([r['shared_fp_fraction_of_I_fp'] for r in results_list])
        },
        'fg_bg_stratification': {
            'fg': {
                'fn_correctable': total_fg_fn_correctable,
                'fn_original': total_fg_fn_original,
                'fn_fraction': fg_fn_fraction
            },
            'bg': {
                'fp_correctable': total_bg_fp_correctable,
                'fp_original': total_bg_fp_original,
                'fp_fraction': bg_fp_fraction
            }
        },
        'boundary_interior_stratification': {
            'boundary': {
                'fn_correctable': total_boundary_fn_correctable,
                'fn_original': total_boundary_fn_original,
                'fn_fraction': boundary_fn_fraction,
                'fp_correctable': total_boundary_fp_correctable,
                'fp_original': total_boundary_fp_original,
                'fp_fraction': boundary_fp_fraction,
                'total_correctable': total_boundary_fn_correctable + total_boundary_fp_correctable,
                'total_original': total_boundary_fn_original + total_boundary_fp_original,
                'total_fraction': boundary_total_fraction
            },
            'interior': {
                'fn_correctable': total_interior_fn_correctable,
                'fn_original': total_interior_fn_original,
                'fn_fraction': interior_fn_fraction,
                'fp_correctable': total_interior_fp_correctable,
                'fp_original': total_interior_fp_original,
                'fp_fraction': interior_fp_fraction,
                'total_correctable': total_interior_fn_correctable + total_interior_fp_correctable,
                'total_original': total_interior_fn_original + total_interior_fp_original,
                'total_fraction': interior_total_fraction
            }
        }
    }


def aggregate_C3(results_list):
    """Aggregate C3 best view oracle."""
    return {
        'dice_I_mean': np.mean([r['dice_I'] for r in results_list]),
        'best_dice_mean': np.mean([r['best_dice'] for r in results_list]),
        'oracle_improvement_mean': np.mean([r['oracle_improvement'] for r in results_list]),
        'oracle_improvement_std': np.std([r['oracle_improvement'] for r in results_list])
    }


def aggregate_C4(results_list):
    """Aggregate C4 pixelwise hard oracle."""
    return {
        'oracle_dice_mean': np.mean([r['oracle_dice'] for r in results_list]),
        'original_dice_mean': np.mean([r['original_dice'] for r in results_list]),
        'oracle_improvement_mean': np.mean([r['oracle_improvement'] for r in results_list]),
        'oracle_improvement_std': np.std([r['oracle_improvement'] for r in results_list])
    }


def aggregate_C5(results_list):
    """Aggregate C5 pixelwise soft oracle."""
    return {
        'bce_improvement_mean': np.mean([r['bce_improvement'] for r in results_list]),
        'soft_dice_improvement_mean': np.mean([r['soft_dice_improvement'] for r in results_list]),
        'hard_dice_improvement_mean': np.mean([r['hard_dice_improvement'] for r in results_list]),
        'hard_dice_oracle_mean': np.mean([r['hard_dice_oracle'] for r in results_list]),
        'hard_dice_I_mean': np.mean([r['hard_dice_I'] for r in results_list])
    }


def aggregate_C6(results_list):
    """Aggregate C6 fusion baselines."""
    return {
        'dice_I_mean': np.mean([r['dice_I'] for r in results_list]),
        'dice_mean_mean': np.mean([r['dice_mean'] for r in results_list]),
        'dice_median_mean': np.mean([r['dice_median'] for r in results_list]),
        'dice_majority_mean': np.mean([r['dice_majority'] for r in results_list]),
        'improvement_mean_mean': np.mean([r['improvement_mean'] for r in results_list]),
        'improvement_median_mean': np.mean([r['improvement_median'] for r in results_list]),
        'improvement_majority_mean': np.mean([r['improvement_majority'] for r in results_list])
    }


def main():
    parser = argparse.ArgumentParser(description='Measurement C: Cross-View Error Complementarity')
    parser.add_argument('--predictions', type=str, nargs='+', required=True,
                       help='HDF5 prediction files')
    parser.add_argument('--output', type=str, default='measurement_C_results.json',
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
    print("MEASUREMENT C SUMMARY")
    print("="*60)

    for res in all_results:
        print(f"\n{res['network']} - {res['checkpoint_prefix']}:")
        for seed_name, seed_res in res['seeds'].items():
            print(f"  {seed_name}:")
            for split_name, split_res in seed_res['splits'].items():
                C4 = split_res['C4_pixelwise_hard_oracle']
                C6 = split_res['C6_fusion_baselines']
                print(f"    {split_name:15s} Pixelwise Oracle: +{C4['oracle_improvement_mean']:.4f}  " +
                      f"Mean Fusion: +{C6['improvement_mean_mean']:.4f}")


if __name__ == '__main__':
    main()
