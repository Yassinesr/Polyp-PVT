#!/usr/bin/env python
"""Measurement F Extended: Incremental information analysis.

Compares pixel/image selection strategies and measures their
incremental value beyond supervised signals.

Usage:
  python measure_F_extended.py --predictions diag_predictions_pvt_PVT_FLIP1.h5
"""
import argparse
import json
from pathlib import Path

import numpy as np
import h5py
from scipy import stats
from scipy.ndimage import uniform_filter
from tqdm import tqdm


def compute_bce_per_pixel(prob, gt, eps=1e-7):
    """BCE per pixel (for difficulty scoring)."""
    prob_clipped = np.clip(prob, eps, 1 - eps)
    return -(gt * np.log(prob_clipped) + (1 - gt) * np.log(1 - prob_clipped))


def compute_boundary_weight(mask):
    """Structure loss boundary weight."""
    smoothed = uniform_filter(mask.astype(np.float32), size=31, mode='constant')
    return 1 + 5 * np.abs(smoothed - mask)


def compute_supervised_difficulty(prob, gt):
    """Upright supervised difficulty (BCE per pixel).

    Note: This uses ground truth, so it's not a realistic difficulty estimator
    in practice (we wouldn't have GT during training). But for analysis purposes,
    this tells us how well supervised loss localizes actual errors.
    """
    return compute_bce_per_pixel(prob, gt)


def compute_disagreement_per_pixel(prob_I, prob_H, prob_V):
    """Soft disagreement (MAE) per pixel."""
    mae_H = np.abs(prob_I - prob_H)
    mae_V = np.abs(prob_I - prob_V)
    return (mae_H + mae_V) / 2.0


def compute_flip_gap_per_pixel(mask_I, mask_H, mask_V):
    """Hard flip gap per pixel."""
    gap_H = (mask_I != mask_H).astype(np.float32)
    gap_V = (mask_I != mask_V).astype(np.float32)
    return (gap_H + gap_V) / 2.0


def select_top_pixels(difficulty_map, budget_fraction):
    """Select top pixels by difficulty."""
    n_pixels = int(difficulty_map.size * budget_fraction)
    flat = difficulty_map.flatten()
    threshold = np.partition(flat, -n_pixels)[-n_pixels]
    return difficulty_map >= threshold


def compute_correctable_errors(mask_I, mask_H, mask_V, gt):
    """Compute correctable and shared errors (from Measurement C)."""
    gt_bool = gt.astype(bool)

    # Per-view errors
    fn_I = gt_bool & (~mask_I)
    fp_I = (~gt_bool) & mask_I
    fn_H = gt_bool & (~mask_H)
    fp_H = (~gt_bool) & mask_H
    fn_V = gt_bool & (~mask_V)
    fp_V = (~gt_bool) & mask_V

    # Correctable: at least one view gets it right
    fn_correctable = fn_I & (~fn_H | ~fn_V)
    fp_correctable = fp_I & (~fp_H | ~fp_V)

    # Shared: all views get it wrong
    fn_shared = fn_I & fn_H & fn_V
    fp_shared = fp_I & fp_H & fp_V

    return {
        'fn_correctable': fn_correctable,
        'fp_correctable': fp_correctable,
        'fn_shared': fn_shared,
        'fp_shared': fp_shared,
        'total_correctable': fn_correctable | fp_correctable,
        'total_shared': fn_shared | fp_shared,
        'total_error': (fn_I | fp_I)
    }


def process_image_selections(pred_dict, budgets=[0.1, 0.25, 0.5]):
    """Process all selection strategies for one image."""
    prob_I = pred_dict['prob_I']
    prob_H = pred_dict['prob_H']
    prob_V = pred_dict['prob_V']
    mask_I = pred_dict['mask_I']
    mask_H = pred_dict['mask_H']
    mask_V = pred_dict['mask_V']
    gt = pred_dict['gt_mask'].astype(np.float32)

    # Compute difficulty maps
    diff_upright = compute_supervised_difficulty(prob_I, gt)
    diff_H = compute_supervised_difficulty(prob_H, gt)
    diff_V = compute_supervised_difficulty(prob_V, gt)
    diff_mean = (diff_upright + diff_H + diff_V) / 3.0
    diff_worst = np.maximum(np.maximum(diff_upright, diff_H), diff_V)

    disagreement = compute_disagreement_per_pixel(prob_I, prob_H, prob_V)
    flip_gap = compute_flip_gap_per_pixel(mask_I, mask_H, mask_V)

    # Combined: normalize and add
    def normalize(x):
        """Min-max normalize to [0, 1]."""
        x_min, x_max = x.min(), x.max()
        if x_max > x_min:
            return (x - x_min) / (x_max - x_min)
        return np.zeros_like(x)

    diff_upright_norm = normalize(diff_upright)
    disagreement_norm = normalize(disagreement)
    combined = diff_upright_norm + disagreement_norm

    # Compute correctable errors
    errors = compute_correctable_errors(mask_I, mask_H, mask_V, gt)

    # Lesion area and boundary
    lesion_area = gt.sum()
    lesion_fraction = gt.mean()

    # Boundary complexity (perimeter approximation)
    from scipy.ndimage import binary_erosion
    if lesion_area > 0:
        eroded = binary_erosion(gt > 0.5)
        boundary = (gt > 0.5) & (~eroded)
        boundary_pixels = boundary.sum()
    else:
        boundary_pixels = 0

    results = {
        'metadata': {
            'lesion_area': int(lesion_area),
            'lesion_fraction': float(lesion_fraction),
            'boundary_pixels': int(boundary_pixels),
            'total_pixels': int(gt.size)
        },
        'budgets': {}
    }

    strategies = {
        'upright': diff_upright,
        'mean': diff_mean,
        'worst': diff_worst,
        'disagreement': disagreement,
        'flip_gap': flip_gap,
        'combined': combined
    }

    for budget in budgets:
        budget_results = {
            'selections': {},
            'overlaps': {},
            'enrichment': {}
        }

        # Select pixels for each strategy
        selections = {}
        for name, diff_map in strategies.items():
            selections[name] = select_top_pixels(diff_map, budget)

        # Compute pairwise overlaps
        strategy_names = list(strategies.keys())
        overlap_matrix = {}
        for i, name1 in enumerate(strategy_names):
            overlap_matrix[name1] = {}
            for name2 in strategy_names:
                sel1 = selections[name1]
                sel2 = selections[name2]
                intersection = (sel1 & sel2).sum()
                union = (sel1 | sel2).sum()
                jaccard = intersection / union if union > 0 else 0.0
                overlap_matrix[name1][name2] = float(jaccard)

        budget_results['overlaps'] = overlap_matrix

        # Base rates for enrichment computation (computed once per budget)
        total_pixels = gt.size
        base_rate_correctable = errors['total_correctable'].sum() / total_pixels
        base_rate_shared = errors['total_shared'].sum() / total_pixels

        # Compute enrichment in selected regions
        for name, selection in selections.items():
            n_selected = selection.sum()
            if n_selected == 0:
                enrichment = {
                    'n_selected': 0,
                    'correctable_error_rate': 0.0,
                    'shared_error_rate': 0.0,
                    'total_error_rate': 0.0,
                    'correctable_pixels': 0,
                    'shared_pixels': 0,
                    'enrichment_ratio_correctable': 0.0,
                    'enrichment_ratio_shared': 0.0
                }
            else:
                # Errors in selected region
                correctable_in_sel = (errors['total_correctable'] & selection).sum()
                shared_in_sel = (errors['total_shared'] & selection).sum()
                total_error_in_sel = (errors['total_error'] & selection).sum()

                # Rate in selected region
                selected_rate_correctable = correctable_in_sel / n_selected
                selected_rate_shared = shared_in_sel / n_selected

                # Enrichment ratio: (rate in selection) / (base rate)
                enrichment_ratio_correctable = (selected_rate_correctable / base_rate_correctable
                                               if base_rate_correctable > 0 else 0.0)
                enrichment_ratio_shared = (selected_rate_shared / base_rate_shared
                                          if base_rate_shared > 0 else 0.0)

                enrichment = {
                    'n_selected': int(n_selected),
                    'correctable_error_rate': float(selected_rate_correctable),
                    'shared_error_rate': float(selected_rate_shared),
                    'total_error_rate': float(total_error_in_sel / n_selected),
                    'correctable_pixels': int(correctable_in_sel),
                    'shared_pixels': int(shared_in_sel),
                    'enrichment_ratio_correctable': float(enrichment_ratio_correctable),
                    'enrichment_ratio_shared': float(enrichment_ratio_shared)
                }

            budget_results['enrichment'][name] = enrichment

        results['budgets'][f'{int(budget*100)}pct'] = budget_results

    return results


def process_predictions_extended(h5_file, budgets=[0.1, 0.25, 0.5]):
    """Process HDF5 and compute extended selection analysis."""
    results = {
        'file': str(h5_file),
        'budgets_tested': [f'{int(b*100)}pct' for b in budgets],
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

                # Collect per-image results
                image_results = []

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

                    img_result = process_image_selections(pred_dict, budgets)
                    img_result['image'] = img_name
                    image_results.append(img_result)

                # Aggregate across images
                split_results = aggregate_split_results(image_results, budgets)
                split_results['n_images'] = len(image_results)

                seed_results['splits'][split_name] = split_results

            results['seeds'][seed_name] = seed_results

    return results


def aggregate_split_results(image_results, budgets):
    """Aggregate results across images in a split."""
    aggregated = {
        'budgets': {}
    }

    for budget in budgets:
        budget_key = f'{int(budget*100)}pct'

        # Collect overlaps and enrichments across images
        all_overlaps = {
            'upright': {}, 'mean': {}, 'worst': {},
            'disagreement': {}, 'flip_gap': {}, 'combined': {}
        }
        all_enrichments = {
            'upright': [], 'mean': [], 'worst': {},
            'disagreement': [], 'flip_gap': [], 'combined': []
        }

        for img_res in image_results:
            img_budget = img_res['budgets'][budget_key]

            # Accumulate overlaps
            for name1 in all_overlaps.keys():
                if name1 not in all_overlaps[name1]:
                    for name2 in all_overlaps.keys():
                        if name2 not in all_overlaps[name1]:
                            all_overlaps[name1][name2] = []
                for name2 in all_overlaps.keys():
                    overlap_val = img_budget['overlaps'][name1][name2]
                    if name2 not in all_overlaps[name1]:
                        all_overlaps[name1][name2] = []
                    all_overlaps[name1][name2].append(overlap_val)

            # Accumulate enrichments
            for name in all_enrichments.keys():
                if isinstance(all_enrichments[name], list):
                    all_enrichments[name].append(img_budget['enrichment'][name])
                else:
                    all_enrichments[name] = [img_budget['enrichment'][name]]

        # Average overlaps
        avg_overlaps = {}
        for name1 in all_overlaps.keys():
            avg_overlaps[name1] = {}
            for name2 in all_overlaps[name1].keys():
                avg_overlaps[name1][name2] = float(np.mean(all_overlaps[name1][name2]))

        # Average enrichments
        avg_enrichments = {}
        for name in all_enrichments.keys():
            enrich_list = all_enrichments[name]
            avg_enrichments[name] = {
                'correctable_error_rate_mean': float(np.mean([e['correctable_error_rate'] for e in enrich_list])),
                'correctable_error_rate_std': float(np.std([e['correctable_error_rate'] for e in enrich_list])),
                'shared_error_rate_mean': float(np.mean([e['shared_error_rate'] for e in enrich_list])),
                'enrichment_ratio_correctable_mean': float(np.mean([e['enrichment_ratio_correctable'] for e in enrich_list])),
                'enrichment_ratio_correctable_std': float(np.std([e['enrichment_ratio_correctable'] for e in enrich_list])),
                'enrichment_ratio_shared_mean': float(np.mean([e['enrichment_ratio_shared'] for e in enrich_list])),
                'n_images': len(enrich_list)
            }

        # Incremental value: disagreement given supervised signals
        # Compare enrichment of disagreement vs upright
        incr_correctable = (avg_enrichments['disagreement']['enrichment_ratio_correctable_mean'] -
                           avg_enrichments['upright']['enrichment_ratio_correctable_mean'])
        incr_shared = (avg_enrichments['disagreement']['enrichment_ratio_shared_mean'] -
                      avg_enrichments['upright']['enrichment_ratio_shared_mean'])

        aggregated['budgets'][budget_key] = {
            'overlap_matrix': avg_overlaps,
            'enrichment_by_strategy': avg_enrichments,
            'incremental_value': {
                'disagreement_vs_upright_correctable': float(incr_correctable),
                'disagreement_vs_upright_shared': float(incr_shared),
                'combined_vs_upright_correctable': float(
                    avg_enrichments['combined']['enrichment_ratio_correctable_mean'] -
                    avg_enrichments['upright']['enrichment_ratio_correctable_mean']
                )
            }
        }

    return aggregated


def main():
    parser = argparse.ArgumentParser(description='Measurement F Extended: Incremental Information Analysis')
    parser.add_argument('--predictions', type=str, nargs='+', required=True,
                       help='HDF5 prediction files')
    parser.add_argument('--output', type=str, default='measurement_F_extended.json',
                       help='Output JSON file')
    parser.add_argument('--budgets', type=float, nargs='+', default=[0.1, 0.25, 0.5],
                       help='Selection budget fractions (default: 0.1 0.25 0.5)')

    args = parser.parse_args()

    all_results = []

    for pred_file in args.predictions:
        print(f"\nProcessing {pred_file}...")
        results = process_predictions_extended(Path(pred_file), args.budgets)
        all_results.append(results)

    with open(args.output, 'w') as f:
        json.dump(all_results, f, indent=2, default=float)

    print(f"\nResults saved to {args.output}")

    # Print summary
    print("\n" + "="*70)
    print("MEASUREMENT F EXTENDED SUMMARY")
    print("="*70)

    for res in all_results:
        print(f"\n{res['network']} - {res['checkpoint_prefix']}:")
        for seed_name, seed_res in res['seeds'].items():
            for split_name, split_res in seed_res['splits'].items():
                print(f"\n  {seed_name}/{split_name} (n={split_res['n_images']}):")
                for budget_key in res['budgets_tested']:
                    budget_data = split_res['budgets'][budget_key]
                    incr = budget_data['incremental_value']
                    print(f"    {budget_key:6s} Incremental value (disagreement vs upright):")
                    print(f"           Correctable: {incr['disagreement_vs_upright_correctable']:+.3f}")
                    print(f"           Combined:    {incr['combined_vs_upright_correctable']:+.3f}")


if __name__ == '__main__':
    main()
