#!/usr/bin/env python3
"""Measurement G: gradient decomposition of FCT loss components.

Measures gradient norms, cosine similarity, and spatial contributions for:
  - g_sup_upright: upright supervised (BCE + IoU)
  - g_sup_H: H-flip supervised
  - g_sup_V: V-flip supervised
  - g_cons_H: H consistency pull
  - g_cons_V: V consistency pull
  - g_total: sum of all components

No optimizer updates. Uses first 50 training batches as representative sample.
"""
import os
import sys
import json
import argparse
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from torch.autograd import Variable

from hosts import get_host, _boundary_weight
from utils.dataloader import get_loader

HOST = None

def _hflip(t):
    return torch.flip(t, dims=[-1])

def _vflip(t):
    return torch.flip(t, dims=[-2])

def _flat_grad(model):
    """Flatten all gradients into one vector."""
    return torch.cat([
        (p.grad if p.grad is not None else torch.zeros_like(p)).detach().float().reshape(-1)
        for p in model.parameters()
    ])

def _layer_grads(model):
    """Extract per-layer gradient norms."""
    layers = {}
    for name, param in model.named_parameters():
        if param.grad is not None:
            layers[name] = float(param.grad.detach().norm())
        else:
            layers[name] = 0.0
    return layers

def compute_spatial_contributions(grad_dict, images, gts, p_o):
    """Compute gradient contributions on boundary vs interior vs background regions.

    Returns dict with 'boundary', 'interior', 'background' pixel counts and gradient norms.
    """
    # Boundary mask using structure_loss boundary weight
    b_mask = _boundary_weight(gts.float())  # shape (N, 1, H, W)
    boundary = (b_mask > 1.0).float()  # boundary pixels have weight > 1

    # Interior: foreground but not boundary
    fg = (gts > 0.5).float()
    interior = fg * (1.0 - boundary)

    # Background
    background = 1.0 - fg

    results = {}
    for region_name, mask in [('boundary', boundary), ('interior', interior), ('background', background)]:
        pixel_count = float(mask.sum())
        results[region_name] = {'pixel_count': pixel_count}

    return results

def compute_error_contributions(p_o, p_H, p_V, gts):
    """Classify pixels by agreement/disagreement and correctness.

    Returns:
      - agree_correct: views agree, both correct
      - agree_wrong: shared errors (views agree, both wrong)
      - disagree_H_correct: views disagree, H is correct
      - disagree_V_correct: views disagree, V is correct
      - disagree_both_wrong: views disagree, both wrong
    """
    y = (gts > 0.5).float()

    # Predictions (thresholded)
    pred_o = (p_o > 0.5).float()
    pred_H = (p_H > 0.5).float()
    pred_V = (p_V > 0.5).float()

    # Correctness
    correct_o = (pred_o == y).float()
    correct_H = (pred_H == y).float()
    correct_V = (pred_V == y).float()

    # Agreement (using continuous probabilities for finer measure)
    agree_HV = ((p_o - p_H).abs() < 0.1).float()  # H and upright agree

    # Categories
    agree_correct = agree_HV * correct_o * correct_H
    agree_wrong = agree_HV * (1.0 - correct_o) * (1.0 - correct_H)

    disagree = 1.0 - agree_HV
    disagree_H_correct = disagree * correct_H * (1.0 - correct_o)
    disagree_V_correct = disagree * correct_V * (1.0 - correct_o)
    disagree_both_wrong = disagree * (1.0 - correct_H) * (1.0 - correct_V)

    results = {
        'agree_correct': float(agree_correct.sum()),
        'agree_wrong': float(agree_wrong.sum()),
        'disagree_H_correct': float(disagree_H_correct.sum()),
        'disagree_V_correct': float(disagree_V_correct.sum()),
        'disagree_both_wrong': float(disagree_both_wrong.sum()),
    }

    return results

def measure_gradient_batch(model, images, gts, host):
    """Measure gradient components for one batch.

    Returns dict with gradient statistics for each component and their relationships.
    """
    model.train()
    model.zero_grad()

    # Upright supervised forward
    heads_o = host.heads(model(images))
    loss_sup_o = host.sup_loss(heads_o, gts)
    z_o = host.logit(heads_o)
    p_o = torch.sigmoid(z_o).detach()

    # Backward for upright supervised
    loss_sup_o.backward()
    g_sup_upright = _flat_grad(model).clone()
    layers_sup_o = _layer_grads(model)
    model.zero_grad()

    # H-flip supervised forward
    images_H = _hflip(images)
    heads_H = [_hflip(h) for h in host.heads(model(images_H))]
    loss_sup_H = host.sup_loss(heads_H, gts)
    z_H = host.logit(heads_H)
    p_H = torch.sigmoid(z_H).detach()

    loss_sup_H.backward()
    g_sup_H = _flat_grad(model).clone()
    layers_sup_H = _layer_grads(model)
    model.zero_grad()

    # V-flip supervised forward
    images_V = _vflip(images)
    heads_V = [_vflip(h) for h in host.heads(model(images_V))]
    loss_sup_V = host.sup_loss(heads_V, gts)
    z_V = host.logit(heads_V)
    p_V = torch.sigmoid(z_V).detach()

    loss_sup_V.backward()
    g_sup_V = _flat_grad(model).clone()
    layers_sup_V = _layer_grads(model)
    model.zero_grad()

    # H consistency: flipped view pulled toward upright
    images_H = _hflip(images)
    heads_H_cons = [_hflip(h) for h in host.heads(model(images_H))]
    z_H_cons = host.logit(heads_H_cons)
    p_H_cons = torch.sigmoid(z_H_cons.float())
    cons_H = F.mse_loss(p_H_cons, p_o)

    cons_H.backward()
    g_cons_H = _flat_grad(model).clone()
    layers_cons_H = _layer_grads(model)
    model.zero_grad()

    # V consistency
    images_V = _vflip(images)
    heads_V_cons = [_vflip(h) for h in host.heads(model(images_V))]
    z_V_cons = host.logit(heads_V_cons)
    p_V_cons = torch.sigmoid(z_V_cons.float())
    cons_V = F.mse_loss(p_V_cons, p_o)

    cons_V.backward()
    g_cons_V = _flat_grad(model).clone()
    layers_cons_V = _layer_grads(model)
    model.zero_grad()

    # Total gradient (sum of all components)
    g_total = g_sup_upright + g_sup_H + g_sup_V + g_cons_H + g_cons_V

    # Compute norms
    norms = {
        'g_sup_upright': float(g_sup_upright.norm()),
        'g_sup_H': float(g_sup_H.norm()),
        'g_sup_V': float(g_sup_V.norm()),
        'g_cons_H': float(g_cons_H.norm()),
        'g_cons_V': float(g_cons_V.norm()),
        'g_total': float(g_total.norm()),
    }

    # Cosine similarities
    def cos_sim(a, b):
        return float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)))

    cosines = {
        'cons_H_vs_sup_upright': cos_sim(g_cons_H, g_sup_upright),
        'cons_V_vs_sup_upright': cos_sim(g_cons_V, g_sup_upright),
        'cons_H_vs_cons_V': cos_sim(g_cons_H, g_cons_V),
        'sup_H_vs_sup_upright': cos_sim(g_sup_H, g_sup_upright),
        'sup_V_vs_sup_upright': cos_sim(g_sup_V, g_sup_upright),
        'cons_H_vs_sup_H': cos_sim(g_cons_H, g_sup_H),
        'cons_V_vs_sup_V': cos_sim(g_cons_V, g_sup_V),
    }

    # Projection of g_cons onto g_sup
    g_cons_total = g_cons_H + g_cons_V
    g_sup_total = g_sup_upright + g_sup_H + g_sup_V
    proj_cons_onto_sup = float((g_cons_total * g_sup_total).sum() / (g_sup_total.norm() ** 2 + 1e-12))

    # Spatial and error contributions
    spatial = compute_spatial_contributions({}, images, gts, p_o)
    error_cats = compute_error_contributions(p_o, p_H, p_V, gts)

    # Loss values
    losses = {
        'loss_sup_upright': float(loss_sup_o.detach()),
        'loss_sup_H': float(loss_sup_H.detach()),
        'loss_sup_V': float(loss_sup_V.detach()),
        'loss_cons_H': float(cons_H.detach()),
        'loss_cons_V': float(cons_V.detach()),
    }

    return {
        'norms': norms,
        'cosines': cosines,
        'proj_cons_onto_sup': proj_cons_onto_sup,
        'losses': losses,
        'spatial': spatial,
        'error_categories': error_cats,
        'layer_norms': {
            'sup_upright': layers_sup_o,
            'sup_H': layers_sup_H,
            'sup_V': layers_sup_V,
            'cons_H': layers_cons_H,
            'cons_V': layers_cons_V,
        }
    }

def run_measurement(checkpoint_path, host_name, n_batches=50):
    """Run gradient measurement on first n_batches of training data."""
    global HOST
    HOST = get_host(host_name)

    # Build model
    model = HOST.build()
    model.cuda()
    model.train()

    # Load checkpoint
    state_dict = torch.load(checkpoint_path, map_location='cuda:0')
    model.load_state_dict(state_dict)
    print(f"Loaded checkpoint: {checkpoint_path}")

    # Get training data loader
    train_loader = get_loader(
        image_root='dataset/TrainDataset/images/',
        gt_root='dataset/TrainDataset/masks/',
        batchsize=16,
        trainsize=352,
        augmentation=False
    )

    results = []

    for i, pack in enumerate(train_loader):
        if i >= n_batches:
            break

        images, gts = pack[0], pack[1]
        images = Variable(images).cuda()
        gts = Variable(gts).cuda()

        print(f"Processing batch {i+1}/{n_batches}...")

        batch_result = measure_gradient_batch(model, images, gts, HOST)
        batch_result['batch_idx'] = i
        batch_result['batch_size'] = images.shape[0]
        results.append(batch_result)

    return results

def aggregate_results(results):
    """Aggregate per-batch results into summary statistics."""
    summary = {
        'n_batches': len(results),
        'total_samples': sum(r['batch_size'] for r in results),
    }

    # Average norms
    norms_avg = defaultdict(float)
    for r in results:
        for k, v in r['norms'].items():
            norms_avg[k] += v
    norms_avg = {k: v / len(results) for k, v in norms_avg.items()}
    summary['avg_norms'] = norms_avg

    # Average cosines
    cosines_avg = defaultdict(float)
    for r in results:
        for k, v in r['cosines'].items():
            cosines_avg[k] += v
    cosines_avg = {k: v / len(results) for k, v in cosines_avg.items()}
    summary['avg_cosines'] = cosines_avg

    # Average projection
    proj_avg = sum(r['proj_cons_onto_sup'] for r in results) / len(results)
    summary['avg_proj_cons_onto_sup'] = proj_avg

    # Average losses
    losses_avg = defaultdict(float)
    for r in results:
        for k, v in r['losses'].items():
            losses_avg[k] += v
    losses_avg = {k: v / len(results) for k, v in losses_avg.items()}
    summary['avg_losses'] = losses_avg

    return summary

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True, help='Path to checkpoint')
    parser.add_argument('--host', default='polyppvt', choices=['polyppvt', 'pranetv2'])
    parser.add_argument('--n_batches', type=int, default=50)
    parser.add_argument('--output', default='measurement_G.json')
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = '0'

    print(f"Measurement G: Gradient Decomposition")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Host: {args.host}")
    print(f"Batches: {args.n_batches}")
    print("=" * 60)

    results = run_measurement(args.checkpoint, args.host, args.n_batches)
    summary = aggregate_results(results)

    output = {
        'checkpoint': args.checkpoint,
        'host': args.host,
        'n_batches': args.n_batches,
        'summary': summary,
        'per_batch': results,
    }

    with open(args.output, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\nResults saved to: {args.output}")
    print("\nSummary:")
    print(f"  Average gradient norms:")
    for k, v in summary['avg_norms'].items():
        print(f"    {k}: {v:.6f}")
    print(f"\n  Average cosine similarities:")
    for k, v in summary['avg_cosines'].items():
        print(f"    {k}: {v:.4f}")
    print(f"\n  Average projection (cons onto sup): {summary['avg_proj_cons_onto_sup']:.4f}")
