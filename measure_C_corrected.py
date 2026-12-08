#!/usr/bin/env python
"""Reprocess Measurement C with corrected boundary masks.

Reads existing HDF5 caches and recomputes C2 boundary/interior stratification
with the corrected boundary mask logic.

Usage:
  python measure_C_corrected.py --predictions diag_predictions_pvt_PVT_FLIP1.h5 diag_predictions_pranetv2_PRANETV2_FLIP1.h5
"""
import argparse
import json
from pathlib import Path
import numpy as np
import h5py
from tqdm import tqdm
from scipy.ndimage import distance_transform_edt


def compute_boundary_mask_corrected(gt_mask, band_width=3):
    """Corrected: Boundary = within band_width of BOTH FG and BG edges."""
    gt_bool = gt_mask.astype(bool)
    dist_from_fg = distance_transform_edt(~gt_bool)
    dist_from_bg = distance_transform_edt(gt_bool)
    boundary = (dist_from_fg <= band_width) & (dist_from_bg <= band_width)
    return boundary


def analyze_boundary_stratification(pred_dict, band_width=3):
    """Recompute boundary/interior stratification with corrected masks."""
    mask_I = pred_dict['mask_I']
    mask_H = pred_dict['mask_H']
    mask_V = pred_dict['mask_V']
    gt = pred_dict['gt_mask']

    # Errors
    fn_I = gt & (~mask_I)
    fp_I = (~gt) & mask_I

    # Corrected boundary mask
    boundary = compute_boundary_mask_corrected(gt, band_width)
    interior_fg = gt & (~boundary)
    far_bg = (~gt) & (~boundary)

    def safe_divide(num, denom):
        return num / denom if denom > 0 else 0.0

    # Correctable errors
    correctable_fn = fn_I & (mask_H | mask_V)
    correctable_fp = fp_I & ((~mask_H) | (~mask_V))

    # Stratify by region
    boundary_fn_correctable = (correctable_fn & boundary).sum()
    boundary_fn_original = (fn_I & boundary).sum()
    boundary_fp_correctable = (correctable_fp & boundary).sum()
    boundary_fp_original = (fp_I & boundary).sum()

    interior_fn_correctable = (correctable_fn & interior_fg).sum()
    interior_fn_original = (fn_I & interior_fg).sum()

    far_bg_fp_correctable = (correctable_fp & far_bg).sum()
    far_bg_fp_original = (fp_I & far_bg).sum()

    return {
        'boundary': {
            'fn_correctable': boundary_fn_correctable,
            'fn_original': boundary_fn_original,
            'fn_fraction': safe_divide(boundary_fn_correctable, boundary_fn_original),
            'fp_correctable': boundary_fp_correctable,
            'fp_original': boundary_fp_original,
            'fp_fraction': safe_divide(boundary_fp_correctable, boundary_fp_original),
            'total_correctable': boundary_fn_correctable + boundary_fp_correctable,
            'total_original': boundary_fn_original + boundary_fp_original,
            'total_fraction': safe_divide(boundary_fn_correctable + boundary_fp_correctable,
                                         boundary_fn_original + boundary_fp_original)
        },
        'interior_fg': {
            'fn_correctable': interior_fn_correctable,
            'fn_original': interior_fn_original,
            'fn_fraction': safe_divide(interior_fn_correctable, interior_fn_original)
        },
        'far_bg': {
            'fp_correctable': far_bg_fp_correctable,
            'fp_original': far_bg_fp_original,
            'fp_fraction': safe_divide(far_bg_fp_correctable, far_bg_fp_original)
        },
        'region_pixels': {
            'boundary': boundary.sum(),
            'interior_fg': interior_fg.sum(),
            'far_bg': far_bg.sum(),
            'total': gt.size
        }
    }


def process_predictions(h5_file, band_width=3):
    """Reprocess HDF5 file with corrected boundary logic."""
    results = {'file': str(h5_file), 'seeds': {}}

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
                image_results = []

                for img_name in tqdm(split_group.keys(),
                                   desc=f"{seed_name}/{split_name}",
                                   leave=False):
                    img_group = split_group[img_name]

                    pred_dict = {
                        'mask_I': img_group['prob_I'][:] > 0.5,
                        'mask_H': img_group['prob_H'][:] > 0.5,
                        'mask_V': img_group['prob_V'][:] > 0.5,
                        'gt_mask': img_group['gt_mask'][:]
                    }

                    image_results.append(analyze_boundary_stratification(pred_dict, band_width))

                # Aggregate
                seed_results['splits'][split_name] = aggregate_results(image_results)

            results['seeds'][seed_name] = seed_results

    return results


def aggregate_results(results_list):
    """Aggregate boundary stratification across images."""
    # Pooled totals
    boundary_fn_correctable = sum(r['boundary']['fn_correctable'] for r in results_list)
    boundary_fn_original = sum(r['boundary']['fn_original'] for r in results_list)
    boundary_fp_correctable = sum(r['boundary']['fp_correctable'] for r in results_list)
    boundary_fp_original = sum(r['boundary']['fp_original'] for r in results_list)

    interior_fn_correctable = sum(r['interior_fg']['fn_correctable'] for r in results_list)
    interior_fn_original = sum(r['interior_fg']['fn_original'] for r in results_list)

    far_bg_fp_correctable = sum(r['far_bg']['fp_correctable'] for r in results_list)
    far_bg_fp_original = sum(r['far_bg']['fp_original'] for r in results_list)

    total_boundary_pixels = sum(r['region_pixels']['boundary'] for r in results_list)
    total_interior_fg_pixels = sum(r['region_pixels']['interior_fg'] for r in results_list)
    total_far_bg_pixels = sum(r['region_pixels']['far_bg'] for r in results_list)
    total_pixels = sum(r['region_pixels']['total'] for r in results_list)

    def safe_divide(num, denom):
        return num / denom if denom > 0 else 0.0

    return {
        'n_images': len(results_list),
        'boundary': {
            'fn_correctable': boundary_fn_correctable,
            'fn_original': boundary_fn_original,
            'fn_fraction': safe_divide(boundary_fn_correctable, boundary_fn_original),
            'fp_correctable': boundary_fp_correctable,
            'fp_original': boundary_fp_original,
            'fp_fraction': safe_divide(boundary_fp_correctable, boundary_fp_original),
            'total_correctable': boundary_fn_correctable + boundary_fp_correctable,
            'total_original': boundary_fn_original + boundary_fp_original,
            'total_fraction': safe_divide(boundary_fn_correctable + boundary_fp_correctable,
                                         boundary_fn_original + boundary_fp_original)
        },
        'interior_fg': {
            'fn_correctable': interior_fn_correctable,
            'fn_original': interior_fn_original,
            'fn_fraction': safe_divide(interior_fn_correctable, interior_fn_original)
        },
        'far_bg': {
            'fp_correctable': far_bg_fp_correctable,
            'fp_original': far_bg_fp_original,
            'fp_fraction': safe_divide(far_bg_fp_correctable, far_bg_fp_original)
        },
        'region_pixels': {
            'boundary': total_boundary_pixels,
            'interior_fg': total_interior_fg_pixels,
            'far_bg': total_far_bg_pixels,
            'total': total_pixels,
            'boundary_fraction': safe_divide(total_boundary_pixels, total_pixels),
            'interior_fg_fraction': safe_divide(total_interior_fg_pixels, total_pixels),
            'far_bg_fraction': safe_divide(total_far_bg_pixels, total_pixels)
        }
    }


def main():
    parser = argparse.ArgumentParser(description='Reprocess Measurement C with corrected boundary masks')
    parser.add_argument('--predictions', type=str, nargs='+', required=True,
                       help='HDF5 prediction files')
    parser.add_argument('--output', type=str, default='measurement_C_corrected.json',
                       help='Output JSON file')
    parser.add_argument('--band-width', type=int, default=3,
                       help='Boundary band width in pixels (default: 3)')

    args = parser.parse_args()

    all_results = []

    for pred_file in args.predictions:
        print(f"\nProcessing {pred_file}...")
        results = process_predictions(Path(pred_file), args.band_width)
        all_results.append(results)

    with open(args.output, 'w') as f:
        json.dump(all_results, f, indent=2, default=float)

    print(f"\nResults saved to {args.output}")

    # Print summary
    print("\n" + "="*70)
    print("CORRECTED BOUNDARY STRATIFICATION")
    print("="*70)

    for res in all_results:
        print(f"\n{res['network']} - {res['checkpoint_prefix']}:")
        for seed_name, seed_res in res['seeds'].items():
            print(f"  {seed_name}:")
            for split_name, split_res in seed_res['splits'].items():
                b = split_res['boundary']
                i = split_res['interior_fg']
                fb = split_res['far_bg']
                print(f"    {split_name}:")
                print(f"      Boundary:     {b['total_correctable']:5d}/{b['total_original']:5d} ({b['total_fraction']:.1%}) correctable")
                print(f"      Interior FG:  {i['fn_correctable']:5d}/{i['fn_original']:5d} ({i['fn_fraction']:.1%}) correctable")
                print(f"      Far BG:       {fb['fp_correctable']:5d}/{fb['fp_original']:5d} ({fb['fp_fraction']:.1%}) correctable")


if __name__ == '__main__':
    main()

