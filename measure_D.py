#!/usr/bin/env python
"""Measurement D: Spatial and Structural Error Decomposition.

Breaks down errors by spatial location and structure type to guide mechanism design.

Usage:
  python measure_D.py --predictions diag_predictions_pvt_PVT_FLIP1.h5
"""
import argparse
import json
from pathlib import Path

import numpy as np
import h5py
from tqdm import tqdm
from scipy.ndimage import label, distance_transform_edt


def compute_dice(mask1, mask2, smooth=1.0):
    """Dice coefficient between binary masks."""
    m1 = mask1.flatten()
    m2 = mask2.flatten()
    intersection = (m1 * m2).sum()
    return (2.0 * intersection + smooth) / (m1.sum() + m2.sum() + smooth)


def measure_D1_spatial_distribution(pred_dict):
    """D1: Spatial distribution of errors (center vs periphery, by quadrant).

    Categorizes error pixels by distance from GT centroid.
    """
    mask_I = pred_dict['mask_I']
    gt = pred_dict['gt_mask']

    fn = gt & (~mask_I)
    fp = (~gt) & mask_I

    # GT centroid
    if gt.sum() == 0:
        return None

    y_coords, x_coords = np.where(gt)
    centroid_y = y_coords.mean()
    centroid_x = x_coords.mean()

    H, W = gt.shape
    y_grid, x_grid = np.ogrid[:H, :W]

    # Distance from centroid
    dist_from_centroid = np.sqrt((y_grid - centroid_y)**2 + (x_grid - centroid_x)**2)

    # Quadrants (relative to centroid)
    q1 = (y_grid < centroid_y) & (x_grid >= centroid_x)  # top-right
    q2 = (y_grid < centroid_y) & (x_grid < centroid_x)   # top-left
    q3 = (y_grid >= centroid_y) & (x_grid < centroid_x)  # bottom-left
    q4 = (y_grid >= centroid_y) & (x_grid >= centroid_x) # bottom-right

    # Center vs periphery (using median distance as threshold)
    max_dist = dist_from_centroid[gt].max() if gt.sum() > 0 else 1.0
    threshold = max_dist / 2.0
    center = dist_from_centroid <= threshold
    periphery = dist_from_centroid > threshold

    return {
        'fn_center': (fn & center).sum(),
        'fn_periphery': (fn & periphery).sum(),
        'fp_center': (fp & center).sum(),
        'fp_periphery': (fp & periphery).sum(),
        'fn_q1': (fn & q1).sum(),
        'fn_q2': (fn & q2).sum(),
        'fn_q3': (fn & q3).sum(),
        'fn_q4': (fn & q4).sum(),
        'fp_q1': (fp & q1).sum(),
        'fp_q2': (fp & q2).sum(),
        'fp_q3': (fp & q3).sum(),
        'fp_q4': (fp & q4).sum(),
        'total_fn': fn.sum(),
        'total_fp': fp.sum()
    }


def measure_D2_structural_type(pred_dict):
    """D2: Error structure types via connected components analysis.

    Categorizes error blobs by size distribution.
    """
    mask_I = pred_dict['mask_I']
    gt = pred_dict['gt_mask']

    fn = gt & (~mask_I)
    fp = (~gt) & mask_I

    # Connected components
    fn_labeled, fn_num = label(fn)
    fp_labeled, fp_num = label(fp)

    # Blob sizes
    fn_sizes = [np.sum(fn_labeled == i) for i in range(1, fn_num + 1)]
    fp_sizes = [np.sum(fp_labeled == i) for i in range(1, fp_num + 1)]

    # Size categories (pixels)
    def categorize_sizes(sizes):
        if not sizes:
            return {'tiny': 0, 'small': 0, 'medium': 0, 'large': 0}
        return {
            'tiny': sum(1 for s in sizes if s <= 10),
            'small': sum(1 for s in sizes if 10 < s <= 50),
            'medium': sum(1 for s in sizes if 50 < s <= 200),
            'large': sum(1 for s in sizes if s > 200)
        }

    return {
        'fn_num_blobs': fn_num,
        'fp_num_blobs': fp_num,
        'fn_blob_sizes': fn_sizes,
        'fp_blob_sizes': fp_sizes,
        'fn_size_categories': categorize_sizes(fn_sizes),
        'fp_size_categories': categorize_sizes(fp_sizes),
        'fn_mean_blob_size': np.mean(fn_sizes) if fn_sizes else 0.0,
        'fp_mean_blob_size': np.mean(fp_sizes) if fp_sizes else 0.0
    }


def measure_D3_complementarity_by_structure(pred_dict):
    """D3: Do H/V views fail on different structure types?

    Analyze if error complementarity varies by spatial location or blob size.
    """
    mask_I = pred_dict['mask_I']
    mask_H = pred_dict['mask_H']
    mask_V = pred_dict['mask_V']
    gt = pred_dict['gt_mask']

    fn_I = gt & (~mask_I)
    fn_H = gt & (~mask_H)
    fn_V = gt & (~mask_V)

    fp_I = (~gt) & mask_I
    fp_H = (~gt) & mask_H
    fp_V = (~gt) & mask_V

    # Label error blobs in I
    fn_I_labeled, fn_I_num = label(fn_I)
    fp_I_labeled, fp_I_num = label(fp_I)

    # For each blob in I, check if H or V corrects it
    fn_correctable_by_blob = []
    fp_correctable_by_blob = []

    for blob_id in range(1, fn_I_num + 1):
        blob_mask = (fn_I_labeled == blob_id)
        blob_size = blob_mask.sum()
        # Correctable if H or V gets any pixel right
        h_correct = (mask_H & blob_mask).sum()
        v_correct = (mask_V & blob_mask).sum()
        correctable = (h_correct > 0) or (v_correct > 0)
        fn_correctable_by_blob.append({
            'size': blob_size,
            'correctable': correctable,
            'h_coverage': h_correct / blob_size,
            'v_coverage': v_correct / blob_size
        })

    for blob_id in range(1, fp_I_num + 1):
        blob_mask = (fp_I_labeled == blob_id)
        blob_size = blob_mask.sum()
        # Correctable if H or V suppresses any pixel
        h_suppressed = ((~mask_H) & blob_mask).sum()
        v_suppressed = ((~mask_V) & blob_mask).sum()
        correctable = (h_suppressed > 0) or (v_suppressed > 0)
        fp_correctable_by_blob.append({
            'size': blob_size,
            'correctable': correctable,
            'h_suppression': h_suppressed / blob_size,
            'v_suppression': v_suppressed / blob_size
        })

    # Aggregate by size
    def aggregate_by_size(blob_list):
        # Always return all keys; None where no blobs in that size category
        empty = {
            'tiny_correctable_frac': None,
            'small_correctable_frac': None,
            'medium_correctable_frac': None,
            'large_correctable_frac': None,
            'overall_correctable_frac': 0.0
        }
        if not blob_list:
            return empty
        correctables = [b['correctable'] for b in blob_list]

        # Group by size category
        tiny = [c for b, c in zip(blob_list, correctables) if b['size'] <= 10]
        small = [c for b, c in zip(blob_list, correctables) if 10 < b['size'] <= 50]
        medium = [c for b, c in zip(blob_list, correctables) if 50 < b['size'] <= 200]
        large = [c for b, c in zip(blob_list, correctables) if b['size'] > 200]

        return {
            'tiny_correctable_frac': np.mean(tiny) if tiny else None,
            'small_correctable_frac': np.mean(small) if small else None,
            'medium_correctable_frac': np.mean(medium) if medium else None,
            'large_correctable_frac': np.mean(large) if large else None,
            'overall_correctable_frac': np.mean(correctables) if correctables else 0.0
        }

    return {
        'fn_by_structure': aggregate_by_size(fn_correctable_by_blob),
        'fp_by_structure': aggregate_by_size(fp_correctable_by_blob),
        'fn_num_blobs': fn_I_num,
        'fp_num_blobs': fp_I_num
    }


def process_predictions(h5_file, store_per_image=False):
    """Process one HDF5 file and compute all Measurement D metrics."""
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

                D1_results = []
                D2_results = []
                D3_results = []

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

                    D1 = measure_D1_spatial_distribution(pred_dict)
                    D2 = measure_D2_structural_type(pred_dict)
                    D3 = measure_D3_complementarity_by_structure(pred_dict)

                    if D1 is not None:
                        D1_results.append(D1)
                    D2_results.append(D2)
                    D3_results.append(D3)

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
                            'D1': D1,
                            'D2': D2,
                            'D3': D3
                        })

                split_results = {
                    'n_images': len(D2_results),
                    'D1_spatial_distribution': aggregate_D1(D1_results) if D1_results else None,
                    'D2_structural_type': aggregate_D2(D2_results),
                    'D3_complementarity_by_structure': aggregate_D3(D3_results)
                }

                seed_results['splits'][split_name] = split_results

            results['seeds'][seed_name] = seed_results

    return results, per_image_records


def aggregate_D1(results_list):
    """Aggregate D1 spatial distribution."""
    if not results_list:
        return None

    total_fn = sum(r['total_fn'] for r in results_list)
    total_fp = sum(r['total_fp'] for r in results_list)

    return {
        'fn_center_frac': sum(r['fn_center'] for r in results_list) / total_fn if total_fn > 0 else 0,
        'fn_periphery_frac': sum(r['fn_periphery'] for r in results_list) / total_fn if total_fn > 0 else 0,
        'fp_center_frac': sum(r['fp_center'] for r in results_list) / total_fp if total_fp > 0 else 0,
        'fp_periphery_frac': sum(r['fp_periphery'] for r in results_list) / total_fp if total_fp > 0 else 0,
        'fn_by_quadrant': {
            'q1': sum(r['fn_q1'] for r in results_list) / total_fn if total_fn > 0 else 0,
            'q2': sum(r['fn_q2'] for r in results_list) / total_fn if total_fn > 0 else 0,
            'q3': sum(r['fn_q3'] for r in results_list) / total_fn if total_fn > 0 else 0,
            'q4': sum(r['fn_q4'] for r in results_list) / total_fn if total_fn > 0 else 0
        },
        'fp_by_quadrant': {
            'q1': sum(r['fp_q1'] for r in results_list) / total_fp if total_fp > 0 else 0,
            'q2': sum(r['fp_q2'] for r in results_list) / total_fp if total_fp > 0 else 0,
            'q3': sum(r['fp_q3'] for r in results_list) / total_fp if total_fp > 0 else 0,
            'q4': sum(r['fp_q4'] for r in results_list) / total_fp if total_fp > 0 else 0
        }
    }


def aggregate_D2(results_list):
    """Aggregate D2 structural type."""
    all_fn_sizes = []
    all_fp_sizes = []

    for r in results_list:
        all_fn_sizes.extend(r['fn_blob_sizes'])
        all_fp_sizes.extend(r['fp_blob_sizes'])

    total_fn_blobs = sum(r['fn_num_blobs'] for r in results_list)
    total_fp_blobs = sum(r['fp_num_blobs'] for r in results_list)

    # Aggregate size categories
    fn_tiny = sum(r['fn_size_categories']['tiny'] for r in results_list)
    fn_small = sum(r['fn_size_categories']['small'] for r in results_list)
    fn_medium = sum(r['fn_size_categories']['medium'] for r in results_list)
    fn_large = sum(r['fn_size_categories']['large'] for r in results_list)

    fp_tiny = sum(r['fp_size_categories']['tiny'] for r in results_list)
    fp_small = sum(r['fp_size_categories']['small'] for r in results_list)
    fp_medium = sum(r['fp_size_categories']['medium'] for r in results_list)
    fp_large = sum(r['fp_size_categories']['large'] for r in results_list)

    return {
        'fn_total_blobs': total_fn_blobs,
        'fp_total_blobs': total_fp_blobs,
        'fn_mean_blob_size': np.mean(all_fn_sizes) if all_fn_sizes else 0.0,
        'fp_mean_blob_size': np.mean(all_fp_sizes) if all_fp_sizes else 0.0,
        'fn_median_blob_size': np.median(all_fn_sizes) if all_fn_sizes else 0.0,
        'fp_median_blob_size': np.median(all_fp_sizes) if all_fp_sizes else 0.0,
        'fn_size_distribution': {
            'tiny': fn_tiny / total_fn_blobs if total_fn_blobs > 0 else 0,
            'small': fn_small / total_fn_blobs if total_fn_blobs > 0 else 0,
            'medium': fn_medium / total_fn_blobs if total_fn_blobs > 0 else 0,
            'large': fn_large / total_fn_blobs if total_fn_blobs > 0 else 0
        },
        'fp_size_distribution': {
            'tiny': fp_tiny / total_fp_blobs if total_fp_blobs > 0 else 0,
            'small': fp_small / total_fp_blobs if total_fp_blobs > 0 else 0,
            'medium': fp_medium / total_fp_blobs if total_fp_blobs > 0 else 0,
            'large': fp_large / total_fp_blobs if total_fp_blobs > 0 else 0
        }
    }


def aggregate_D3(results_list):
    """Aggregate D3 complementarity by structure."""
    # Collect all correctable fractions by size
    fn_tiny = [r['fn_by_structure']['tiny_correctable_frac'] for r in results_list
               if r['fn_by_structure']['tiny_correctable_frac'] is not None]
    fn_small = [r['fn_by_structure']['small_correctable_frac'] for r in results_list
                if r['fn_by_structure']['small_correctable_frac'] is not None]
    fn_medium = [r['fn_by_structure']['medium_correctable_frac'] for r in results_list
                 if r['fn_by_structure']['medium_correctable_frac'] is not None]
    fn_large = [r['fn_by_structure']['large_correctable_frac'] for r in results_list
                if r['fn_by_structure']['large_correctable_frac'] is not None]

    fp_tiny = [r['fp_by_structure']['tiny_correctable_frac'] for r in results_list
               if r['fp_by_structure']['tiny_correctable_frac'] is not None]
    fp_small = [r['fp_by_structure']['small_correctable_frac'] for r in results_list
                if r['fp_by_structure']['small_correctable_frac'] is not None]
    fp_medium = [r['fp_by_structure']['medium_correctable_frac'] for r in results_list
                 if r['fp_by_structure']['medium_correctable_frac'] is not None]
    fp_large = [r['fp_by_structure']['large_correctable_frac'] for r in results_list
                if r['fp_by_structure']['large_correctable_frac'] is not None]

    return {
        'fn_complementarity_by_size': {
            'tiny': np.mean(fn_tiny) if fn_tiny else None,
            'small': np.mean(fn_small) if fn_small else None,
            'medium': np.mean(fn_medium) if fn_medium else None,
            'large': np.mean(fn_large) if fn_large else None
        },
        'fp_complementarity_by_size': {
            'tiny': np.mean(fp_tiny) if fp_tiny else None,
            'small': np.mean(fp_small) if fp_small else None,
            'medium': np.mean(fp_medium) if fp_medium else None,
            'large': np.mean(fp_large) if fp_large else None
        },
        'overall_fn_complementarity': np.mean([r['fn_by_structure']['overall_correctable_frac']
                                               for r in results_list]),
        'overall_fp_complementarity': np.mean([r['fp_by_structure']['overall_correctable_frac']
                                               for r in results_list])
    }


def main():
    parser = argparse.ArgumentParser(description='Measurement D: Spatial and Structural Error Decomposition')
    parser.add_argument('--predictions', type=str, nargs='+', required=True,
                       help='HDF5 prediction files')
    parser.add_argument('--output', type=str, default='measurement_D_results.json',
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
    print("MEASUREMENT D SUMMARY")
    print("="*60)

    for res in all_results:
        print(f"\n{res['network']} - {res['checkpoint_prefix']}:")
        for seed_name, seed_res in res['seeds'].items():
            print(f"  {seed_name}:")
            for split_name, split_res in seed_res['splits'].items():
                D2 = split_res['D2_structural_type']
                D3 = split_res['D3_complementarity_by_structure']
                print(f"    {split_name:15s} FN blobs: {D2['fn_total_blobs']} (mean size: {D2['fn_mean_blob_size']:.1f})  " +
                      f"Complementarity: {D3['overall_fn_complementarity']:.3f}")


if __name__ == '__main__':
    main()

