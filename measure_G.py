#!/usr/bin/env python
"""Measurement G: Exact Gradient Decomposition.

Decomposes FCT gradient into components to understand what it actually optimizes:
1. Gradient magnitude from consistency vs supervised
2. Cosine similarity between gradient vectors
3. Per-pixel gradient analysis on disagreement regions

NOTE: This requires actual forward/backward passes during training, not post-hoc
      analysis on saved predictions. Integration with training loop required.

Usage:
  # Training integration required - see measure_gradient_during_training()
  python measure_G.py --help
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def measure_gradient_during_training(model, images, gt_masks, consistency_loss_fn, supervised_loss_fn):
    """Measure gradient components during training.

    This function should be called during training to decompose gradients.

    Args:
        model: Neural network model (must be in training mode)
        images: Batch of images [B, C, H, W]
        gt_masks: Ground truth masks [B, 1, H, W]
        consistency_loss_fn: Function that computes consistency loss
        supervised_loss_fn: Function that computes supervised loss

    Returns:
        Dictionary with gradient analysis results
    """
    assert model.training, "Model must be in training mode"

    # Zero gradients
    model.zero_grad()

    # Forward pass
    with torch.enable_grad():
        outputs = model(images)

        # Compute losses separately
        loss_supervised = supervised_loss_fn(outputs, gt_masks)
        loss_consistency = consistency_loss_fn(outputs, images, gt_masks)

        # Get model parameters
        params = [p for p in model.parameters() if p.requires_grad]

        # Compute supervised gradient
        grad_supervised = torch.autograd.grad(
            loss_supervised, params,
            retain_graph=True,
            create_graph=False
        )

        # Compute consistency gradient
        grad_consistency = torch.autograd.grad(
            loss_consistency, params,
            retain_graph=True,
            create_graph=False
        )

        # Analyze gradients
        results = analyze_gradient_components(
            grad_supervised,
            grad_consistency,
            outputs,
            gt_masks
        )

        results['loss_supervised'] = loss_supervised.item()
        results['loss_consistency'] = loss_consistency.item()

    return results


def analyze_gradient_components(grad_supervised, grad_consistency, outputs, gt_masks):
    """Analyze gradient components.

    Args:
        grad_supervised: Tuple of gradient tensors from supervised loss
        grad_consistency: Tuple of gradient tensors from consistency loss
        outputs: Model predictions
        gt_masks: Ground truth masks

    Returns:
        Dictionary with analysis results
    """
    # Flatten gradients
    grad_sup_flat = torch.cat([g.flatten() for g in grad_supervised])
    grad_con_flat = torch.cat([g.flatten() for g in grad_consistency])

    # G1: Gradient magnitude ratio
    mag_supervised = torch.norm(grad_sup_flat).item()
    mag_consistency = torch.norm(grad_con_flat).item()
    mag_ratio = mag_consistency / (mag_supervised + 1e-10)

    # G2: Cosine similarity
    cosine_sim = F.cosine_similarity(
        grad_sup_flat.unsqueeze(0),
        grad_con_flat.unsqueeze(0),
        dim=1
    ).item()

    # G3: Conflicting pixels (gradients point in opposite directions)
    dot_product = (grad_sup_flat * grad_con_flat).sum().item()
    conflict_indicator = -1 if dot_product < 0 else 1

    # G4: Layer-wise analysis
    layer_analysis = []
    for i, (g_sup, g_con) in enumerate(zip(grad_supervised, grad_consistency)):
        g_sup_flat = g_sup.flatten()
        g_con_flat = g_con.flatten()

        layer_mag_sup = torch.norm(g_sup_flat).item()
        layer_mag_con = torch.norm(g_con_flat).item()

        if layer_mag_sup > 1e-10:
            layer_cosine = F.cosine_similarity(
                g_sup_flat.unsqueeze(0),
                g_con_flat.unsqueeze(0),
                dim=1
            ).item()
        else:
            layer_cosine = 0.0

        layer_analysis.append({
            'layer_idx': i,
            'mag_supervised': layer_mag_sup,
            'mag_consistency': layer_mag_con,
            'mag_ratio': layer_mag_con / (layer_mag_sup + 1e-10),
            'cosine_similarity': layer_cosine
        })

    return {
        'magnitude_supervised': mag_supervised,
        'magnitude_consistency': mag_consistency,
        'magnitude_ratio': mag_ratio,
        'cosine_similarity': cosine_sim,
        'conflict_indicator': conflict_indicator,
        'layer_analysis': layer_analysis
    }


def measure_G1_magnitude_ratio(grad_supervised, grad_consistency):
    """G1: Gradient magnitude ratio.

    Measures how much gradient comes from consistency vs supervised.
    """
    grad_sup_flat = torch.cat([g.flatten() for g in grad_supervised])
    grad_con_flat = torch.cat([g.flatten() for g in grad_consistency])

    mag_sup = torch.norm(grad_sup_flat).item()
    mag_con = torch.norm(grad_con_flat).item()

    ratio = mag_con / (mag_sup + 1e-10)

    return {
        'magnitude_supervised': mag_sup,
        'magnitude_consistency': mag_con,
        'ratio': ratio
    }


def measure_G2_cosine_similarity(grad_supervised, grad_consistency):
    """G2: Cosine similarity between gradient vectors.

    Measures whether consistency gradient points in same direction as supervised.
    """
    grad_sup_flat = torch.cat([g.flatten() for g in grad_supervised])
    grad_con_flat = torch.cat([g.flatten() for g in grad_consistency])

    cosine = F.cosine_similarity(
        grad_sup_flat.unsqueeze(0),
        grad_con_flat.unsqueeze(0),
        dim=1
    ).item()

    return {
        'cosine_similarity': cosine
    }


def measure_G3_per_pixel_gradient(model, image, gt_mask, consistency_loss_fn, supervised_loss_fn):
    """G3: Per-pixel gradient analysis on disagreement regions.

    NOTE: This is computationally expensive and should be run on a small sample.
    """
    # Identify disagreement regions (requires flipped predictions)
    with torch.no_grad():
        pred_I = model(image)
        pred_H = model(torch.flip(image, dims=[3]))  # Horizontal flip
        pred_H_flipped_back = torch.flip(pred_H, dims=[3])

        disagreement = torch.abs(pred_I - pred_H_flipped_back)
        high_disagreement = disagreement > 0.1  # Threshold

    # Compute per-pixel gradients (approximation via output gradients)
    model.zero_grad()
    pred = model(image)

    # Supervised gradient w.r.t. output
    loss_sup = supervised_loss_fn(pred, gt_mask)
    grad_output_sup = torch.autograd.grad(
        loss_sup, pred,
        retain_graph=True,
        create_graph=False
    )[0]

    # Consistency gradient w.r.t. output
    loss_con = consistency_loss_fn(pred, image, gt_mask)
    grad_output_con = torch.autograd.grad(
        loss_con, pred,
        retain_graph=True,
        create_graph=False
    )[0]

    # Analyze in disagreement regions
    grad_sup_disagree = grad_output_sup[high_disagreement]
    grad_con_disagree = grad_output_con[high_disagreement]

    if len(grad_sup_disagree) > 0:
        # Mean magnitude in disagreement regions
        mag_sup_mean = torch.norm(grad_sup_disagree, dim=0).mean().item()
        mag_con_mean = torch.norm(grad_con_disagree, dim=0).mean().item()

        # Fraction of conflicting pixels (opposite sign)
        conflict_pixels = (grad_sup_disagree * grad_con_disagree < 0).float().mean().item()
    else:
        mag_sup_mean = mag_con_mean = conflict_pixels = 0.0

    return {
        'disagreement_region_size': high_disagreement.sum().item(),
        'total_pixels': high_disagreement.numel(),
        'disagreement_fraction': high_disagreement.float().mean().item(),
        'gradient_mag_supervised_mean': mag_sup_mean,
        'gradient_mag_consistency_mean': mag_con_mean,
        'conflict_pixel_fraction': conflict_pixels
    }


def aggregate_measurements(measurements_list):
    """Aggregate measurements across batches/images."""
    if not measurements_list:
        return {}

    # Simple averaging
    keys = measurements_list[0].keys()
    aggregated = {}

    for key in keys:
        if key == 'layer_analysis':
            # Average layer-wise metrics
            n_layers = len(measurements_list[0]['layer_analysis'])
            layer_agg = []
            for i in range(n_layers):
                layer_metrics = {}
                for metric in ['mag_supervised', 'mag_consistency', 'mag_ratio', 'cosine_similarity']:
                    values = [m['layer_analysis'][i][metric] for m in measurements_list]
                    layer_metrics[f'{metric}_mean'] = np.mean(values)
                    layer_metrics[f'{metric}_std'] = np.std(values)
                layer_agg.append(layer_metrics)
            aggregated['layer_analysis'] = layer_agg
        else:
            values = [m[key] for m in measurements_list if key in m and not isinstance(m[key], list)]
            if values:
                aggregated[f'{key}_mean'] = float(np.mean(values))
                aggregated[f'{key}_std'] = float(np.std(values))

    return aggregated


def main():
    parser = argparse.ArgumentParser(description='Measurement G: Exact Gradient Decomposition')
    parser.add_argument('--help-integration', action='store_true',
                       help='Show how to integrate with training loop')

    args = parser.parse_args()

    if args.help_integration:
        print(__doc__)
        print("\n" + "="*60)
        print("TRAINING INTEGRATION REQUIRED")
        print("="*60)
        print("""
This measurement requires integration with the training loop.

Example integration in Train_noaug.py or similar:

```python
from measure_G import measure_gradient_during_training

# During training loop:
for batch_idx, (images, gts) in enumerate(train_loader):
    images = images.cuda()
    gts = gts.cuda()

    # Periodic gradient measurement (e.g., every N batches)
    if batch_idx % measurement_interval == 0:
        gradient_results = measure_gradient_during_training(
            model=model,
            images=images,
            gt_masks=gts,
            consistency_loss_fn=lambda out, img, gt: consistency_loss(model, img),
            supervised_loss_fn=lambda out, gt: structure_loss(out, gt)
        )

        # Log or save results
        log_gradient_measurements(gradient_results, epoch, batch_idx)

    # Normal training forward/backward
    optimizer.zero_grad()
    pred = model(images)
    loss = compute_total_loss(pred, images, gts)
    loss.backward()
    optimizer.step()
```

Key points:
- Must be called during training, not post-hoc
- Requires separate backward passes for each loss component
- Use retain_graph=True to compute multiple gradients
- Can be expensive; measure periodically, not every step
""")
        return

    print("Measurement G: Exact Gradient Decomposition")
    print("\nThis measurement requires integration with the training loop.")
    print("Run with --help-integration for integration instructions.")
    print("\nNo standalone analysis available - gradient decomposition requires")
    print("forward/backward passes during training.")


if __name__ == '__main__':
    main()
