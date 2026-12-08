#!/usr/bin/env python3
"""
Measurement G: Exact gradient decomposition of FCT and comparison methods.

Decomposes the exact weighted objective into constituent gradient contributions:
- Upright supervised loss
- Horizontal/vertical supervised losses (if --fct_sup 1)
- Consistency pulls (upright toward flips, flips toward upright)
- Full consistency contribution

Compares:
- Existing FCT (default v1 seq mode)
- S3SIG (if implemented)
- Ordinary multi-view supervision (3 views, equal weight)
- Supervised hard-pixel mining (boundary weighting)
- Disagreement-guided supervised weighting (diagnostic reference)

Requirements:
- Same batch, stochastic state, model state across all comparisons
- Numerical gradient reconstruction verification
- CPU-compatible where possible, GPU 0 only where needed
"""
import os
import sys
import json
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

# Import from Train_noaug for FCT implementation
from hosts import HOSTS, get_host, structure_loss, _boundary_weight
from lib.pvt import PolypPVT

# Ensure GPU 0 only
if torch.cuda.is_available():
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'


# ---------------------------------------------------------------- Data loading utilities
def load_batches_from_dataset(dataset_path, n_batches, batchsize, trainsize=352):
    """Load batches from dataset without torchvision dependency."""
    from PIL import Image
    import glob

    image_root = os.path.join(dataset_path, 'TrainDataset', 'images')
    gt_root = os.path.join(dataset_path, 'TrainDataset', 'masks')

    image_paths = sorted(glob.glob(os.path.join(image_root, '*')))
    gt_paths = sorted(glob.glob(os.path.join(gt_root, '*')))

    # Shuffle with fixed seed
    indices = list(range(min(len(image_paths), len(gt_paths))))
    np.random.shuffle(indices)

    batches = []
    for start_idx in range(0, min(n_batches * batchsize, len(indices)), batchsize):
        batch_indices = indices[start_idx:start_idx + batchsize]
        if len(batch_indices) < batchsize:
            break

        images = []
        gts = []

        for idx in batch_indices:
            # Load image
            img = Image.open(image_paths[idx]).convert('RGB')
            img = img.resize((trainsize, trainsize), Image.BILINEAR)
            img = np.array(img) / 255.0
            img = (img - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
            img = torch.from_numpy(img).float().permute(2, 0, 1)

            # Load GT
            gt = Image.open(gt_paths[idx]).convert('L')
            gt = gt.resize((trainsize, trainsize), Image.NEAREST)
            gt = np.array(gt) / 255.0
            gt = torch.from_numpy(gt).float().unsqueeze(0)

            images.append(img)
            gts.append(gt)

        batches.append((torch.stack(images), torch.stack(gts)))

    return batches


# ---------------------------------------------------------------- Gradient utilities
def _zero_grad(model):
    """Zero all gradients."""
    for p in model.parameters():
        if p.grad is not None:
            p.grad.zero_()


def _flat_grad(model):
    """Extract flattened gradient vector."""
    return torch.cat([
        (p.grad if p.grad is not None else torch.zeros_like(p)).detach().float().reshape(-1)
        for p in model.parameters()
    ])


def _copy_grad(model):
    """Return a copy of current gradients."""
    return [(p.grad.clone() if p.grad is not None else None) for p in model.parameters()]


def _set_grad(model, grads):
    """Restore gradients from a copy."""
    for p, g in zip(model.parameters(), grads):
        if g is not None:
            if p.grad is None:
                p.grad = g.clone()
            else:
                p.grad.copy_(g)
        elif p.grad is not None:
            p.grad.zero_()


def _grad_stats(g1, g2=None, name1="g1", name2="g2"):
    """Compute gradient statistics: norm, cosine similarity, projection residual."""
    n1 = g1.norm().item()
    if g2 is None:
        return {'norm': n1}

    n2 = g2.norm().item()
    cos = F.cosine_similarity(g1.unsqueeze(0), g2.unsqueeze(0)).item()

    # Projection of g1 onto g2: (g1 · g2 / ||g2||²) * g2
    if n2 > 1e-12:
        proj_coef = (g1 @ g2) / (n2 ** 2)
        residual = (g1 - proj_coef * g2).norm().item()
        residual_ratio = residual / (n1 + 1e-12)
    else:
        proj_coef = 0.0
        residual = n1
        residual_ratio = 1.0

    return {
        f'{name1}_norm': n1,
        f'{name2}_norm': n2,
        'cosine': cos,
        'projection_coef': proj_coef,
        'residual': residual,
        'residual_ratio': residual_ratio
    }


# ---------------------------------------------------------------- RNG control
def _rng_snapshot():
    """Capture RNG state."""
    st = (torch.get_rng_state(),)
    if torch.cuda.is_available():
        st = st + (torch.cuda.get_rng_state_all(),)
    return st


def _rng_restore(st):
    """Restore RNG state."""
    torch.set_rng_state(st[0])
    if len(st) > 1:
        torch.cuda.set_rng_state_all(st[1])


# ---------------------------------------------------------------- Flip utilities
def _hflip(t):
    return torch.flip(t, dims=[-1])


def _vflip(t):
    return torch.flip(t, dims=[-2])


# ---------------------------------------------------------------- Model prediction
def _prob(model, x, host):
    """Inference-equivalent probability: sigmoid(logit(heads(model(x))))."""
    return torch.sigmoid(host.logit(host.heads(model(x))))


# ---------------------------------------------------------------- Gradient decomposition methods
def measure_fct_v1_decomposition(model, images, gts, host, lam=0.5, device='cuda'):
    """
    FCT v1 (seq mode): L = L_sup(upright) + λ * L_cons

    Decomposition:
    - g_sup_upright: gradient from upright supervised loss
    - g_cons_h: gradient from horizontal flip consistency
    - g_cons_v: gradient from vertical flip consistency
    - g_total: sum of all components

    Returns dict with gradients and verification.
    """
    model.train()
    _zero_grad(model)

    # Save RNG state for consistent stochastic depth masks
    rng0 = _rng_snapshot()

    # 1. Upright supervised loss
    _rng_restore(rng0)
    heads = host.heads(model(images))
    loss_sup = host.sup_loss(heads, gts)
    loss_sup.backward()
    g_sup = _flat_grad(model)

    # 2. Consistency: detached upright target
    _zero_grad(model)
    _rng_restore(rng0)
    p_o = _prob(model, images, host).detach()

    # Horizontal flip consistency
    _zero_grad(model)
    _rng_restore(rng0)
    p_h = _hflip(_prob(model, _hflip(images), host))
    cons_h = F.mse_loss(p_h, p_o)
    (lam * 0.5 * cons_h).backward()
    g_cons_h = _flat_grad(model)

    # Vertical flip consistency
    _zero_grad(model)
    _rng_restore(rng0)
    p_v = _vflip(_prob(model, _vflip(images), host))
    cons_v = F.mse_loss(p_v, p_o)
    (lam * 0.5 * cons_v).backward()
    g_cons_v = _flat_grad(model)

    # 3. Full objective for verification
    _zero_grad(model)
    _rng_restore(rng0)
    heads = host.heads(model(images))
    loss_sup_full = host.sup_loss(heads, gts)
    p_o_full = torch.sigmoid(host.logit(heads)).detach()

    _rng_restore(rng0)
    p_h_full = _hflip(_prob(model, _hflip(images), host))
    _rng_restore(rng0)
    p_v_full = _vflip(_prob(model, _vflip(images), host))
    cons_full = 0.5 * (F.mse_loss(p_h_full, p_o_full) + F.mse_loss(p_v_full, p_o_full))

    total_loss = loss_sup_full + lam * cons_full
    total_loss.backward()
    g_total_actual = _flat_grad(model)

    # Reconstruct from components
    g_total_recon = g_sup + g_cons_h + g_cons_v

    # Verification
    recon_error = (g_total_actual - g_total_recon).norm().item()
    recon_relative = recon_error / (g_total_actual.norm().item() + 1e-12)

    return {
        'method': 'fct_v1',
        'g_sup': g_sup,
        'g_cons_h': g_cons_h,
        'g_cons_v': g_cons_v,
        'g_cons_total': g_cons_h + g_cons_v,
        'g_total_actual': g_total_actual,
        'g_total_recon': g_total_recon,
        'loss_sup': loss_sup.item(),
        'loss_cons_h': cons_h.item(),
        'loss_cons_v': cons_v.item(),
        'loss_total': total_loss.item(),
        'recon_error_abs': recon_error,
        'recon_error_rel': recon_relative,
        'lambda': lam
    }


def measure_multiview_supervision(model, images, gts, host, device='cuda'):
    """
    Ordinary multi-view supervision: L = (1/3) * [L_sup(upright) + L_sup(hflip) + L_sup(vflip)]

    Each view gets equal weight 1/3.
    """
    model.train()
    _zero_grad(model)

    rng0 = _rng_snapshot()

    # Upright
    _rng_restore(rng0)
    heads_up = host.heads(model(images))
    loss_up = host.sup_loss(heads_up, gts)
    (loss_up / 3.0).backward()
    g_up = _flat_grad(model)

    # Horizontal flip
    _zero_grad(model)
    _rng_restore(rng0)
    heads_h = [_hflip(h) for h in host.heads(model(_hflip(images)))]
    loss_h = host.sup_loss(heads_h, gts)
    (loss_h / 3.0).backward()
    g_h = _flat_grad(model)

    # Vertical flip
    _zero_grad(model)
    _rng_restore(rng0)
    heads_v = [_vflip(h) for h in host.heads(model(_vflip(images)))]
    loss_v = host.sup_loss(heads_v, gts)
    (loss_v / 3.0).backward()
    g_v = _flat_grad(model)

    # Verification
    _zero_grad(model)
    _rng_restore(rng0)
    heads_up_full = host.heads(model(images))
    loss_up_full = host.sup_loss(heads_up_full, gts)
    _rng_restore(rng0)
    heads_h_full = [_hflip(h) for h in host.heads(model(_hflip(images)))]
    loss_h_full = host.sup_loss(heads_h_full, gts)
    _rng_restore(rng0)
    heads_v_full = [_vflip(h) for h in host.heads(model(_vflip(images)))]
    loss_v_full = host.sup_loss(heads_v_full, gts)

    total_loss = (loss_up_full + loss_h_full + loss_v_full) / 3.0
    total_loss.backward()
    g_total_actual = _flat_grad(model)

    g_total_recon = g_up + g_h + g_v
    recon_error = (g_total_actual - g_total_recon).norm().item()
    recon_relative = recon_error / (g_total_actual.norm().item() + 1e-12)

    return {
        'method': 'multiview_sup',
        'g_sup_up': g_up,
        'g_sup_h': g_h,
        'g_sup_v': g_v,
        'g_total_actual': g_total_actual,
        'g_total_recon': g_total_recon,
        'loss_up': loss_up.item(),
        'loss_h': loss_h.item(),
        'loss_v': loss_v.item(),
        'loss_total': total_loss.item(),
        'recon_error_abs': recon_error,
        'recon_error_rel': recon_relative
    }


def measure_hard_pixel_mining(model, images, gts, host, device='cuda'):
    """
    Supervised hard-pixel mining: L = weighted structure_loss with boundary weighting.

    Uses the existing _boundary_weight (1 + 5 * |avgpool31(y) - y|).
    """
    model.train()
    _zero_grad(model)

    rng0 = _rng_snapshot()
    _rng_restore(rng0)

    heads = host.heads(model(images))
    loss = host.sup_loss(heads, gts)  # Already uses boundary weighting
    loss.backward()
    g_total = _flat_grad(model)

    return {
        'method': 'hard_pixel_mining',
        'g_total': g_total,
        'loss': loss.item()
    }


def measure_disagreement_weighted(model, images, gts, host, device='cuda'):
    """
    Disagreement-guided supervised weighting (diagnostic reference).

    Weight = 1 - |p_avg - y| where p_avg is mean of 3 views' predictions.
    Supervise upright view with this per-pixel weight.
    """
    model.train()
    model.eval()  # Get predictions without dropout

    rng0 = _rng_snapshot()

    # Get predictions from all 3 views
    with torch.no_grad():
        _rng_restore(rng0)
        p_up = _prob(model, images, host)
        _rng_restore(rng0)
        p_h = _hflip(_prob(model, _hflip(images), host))
        _rng_restore(rng0)
        p_v = _vflip(_prob(model, _vflip(images), host))

        p_avg = (p_up + p_h + p_v) / 3.0
        weight = 1.0 - (p_avg - gts.float()).abs()
        weight = weight.clamp(min=0.0)

    # Now train with weighted loss
    model.train()
    _zero_grad(model)
    _rng_restore(rng0)

    heads = host.heads(model(images))
    pred = torch.sigmoid(host.logit(heads))

    # Weighted BCE + weighted IoU
    weit_total = weight * _boundary_weight(gts.float())
    bce = F.binary_cross_entropy(pred, gts.float(), reduction='none')
    wbce = (weit_total * bce).sum(dim=(2, 3)) / (weit_total.sum(dim=(2, 3)) + 1e-6)

    inter = ((pred * gts.float()) * weit_total).sum(dim=(2, 3))
    union = ((pred + gts.float()) * weit_total).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)

    loss = (wbce + wiou).mean()
    loss.backward()
    g_total = _flat_grad(model)

    return {
        'method': 'disagreement_weighted',
        'g_total': g_total,
        'loss': loss.item(),
        'weight_mean': weight.mean().item(),
        'weight_std': weight.std().item()
    }


# ---------------------------------------------------------------- Comparison analysis
def compare_gradients(results, baseline_key='fct_v1'):
    """
    Compare all gradient methods against baseline.

    Computes:
    - Norm ratios
    - Cosine similarities
    - Projection residuals
    """
    baseline = results[baseline_key]
    g_base = baseline['g_total_actual'] if 'g_total_actual' in baseline else baseline['g_total']

    comparisons = {}
    for key, res in results.items():
        if key == baseline_key:
            continue

        g = res.get('g_total_actual') if 'g_total_actual' in res else res.get('g_total')
        if g is None:
            continue

        stats = _grad_stats(g, g_base, name1=key, name2=baseline_key)
        comparisons[key] = stats

    return comparisons


def layerwise_contributions(model, grad_dict):
    """
    Analyze layerwise gradient contributions.

    Returns norm contribution per layer group (encoder, decoder, heads).
    """
    layer_groups = {
        'backbone': [],
        'decoder': [],
        'heads': []
    }

    idx = 0
    for name, p in model.named_parameters():
        numel = p.numel()
        if 'backbone' in name or 'pvt' in name.lower():
            layer_groups['backbone'].append((idx, idx + numel))
        elif 'head' in name or 'rfb' in name:
            layer_groups['heads'].append((idx, idx + numel))
        else:
            layer_groups['decoder'].append((idx, idx + numel))
        idx += numel

    contributions = {}
    for method, grad_data in grad_dict.items():
        g = grad_data.get('g_total_actual') if 'g_total_actual' in grad_data else grad_data.get('g_total')
        if g is None:
            continue

        layer_norms = {}
        for group_name, ranges in layer_groups.items():
            if not ranges:
                layer_norms[group_name] = 0.0
                continue
            group_grad = torch.cat([g[start:end] for start, end in ranges])
            layer_norms[group_name] = group_grad.norm().item()

        total_norm = g.norm().item()
        layer_fracs = {k: v / (total_norm + 1e-12) for k, v in layer_norms.items()}

        contributions[method] = {
            'norms': layer_norms,
            'fractions': layer_fracs
        }

    return contributions


def analyze_error_contributions(model, images, gts, host, results, device='cuda'):
    """
    Analyze gradient contributions on shared vs complementary errors.

    Shared errors: all 3 views make the same mistake
    Complementary errors: views disagree
    """
    model.eval()
    rng0 = _rng_snapshot()

    with torch.no_grad():
        _rng_restore(rng0)
        p_up = _prob(model, images, host)
        _rng_restore(rng0)
        p_h = _hflip(_prob(model, _hflip(images), host))
        _rng_restore(rng0)
        p_v = _vflip(_prob(model, _vflip(images), host))

        # Binary predictions
        b_up = (p_up > 0.5).float()
        b_h = (p_h > 0.5).float()
        b_v = (p_v > 0.5).float()
        y = (gts > 0.5).float()

        # Error masks
        err_up = (b_up != y).float()
        err_h = (b_h != y).float()
        err_v = (b_v != y).float()

        # Shared errors: all wrong
        shared_err = (err_up * err_h * err_v)

        # Complementary errors: at least one right, at least one wrong
        any_right = ((1 - err_up) + (1 - err_h) + (1 - err_v)) > 0
        any_wrong = (err_up + err_h + err_v) > 0
        comp_err = (any_right * any_wrong).float()

        shared_pixels = shared_err.sum().item()
        comp_pixels = comp_err.sum().item()
        total_pixels = float(y.numel())

    return {
        'shared_error_pixels': shared_pixels,
        'complementary_error_pixels': comp_pixels,
        'total_pixels': total_pixels,
        'shared_fraction': shared_pixels / total_pixels,
        'complementary_fraction': comp_pixels / total_pixels
    }


# ---------------------------------------------------------------- Main measurement
def run_measurement_g(architecture='pvt', n_seeds=2, n_batches=10, batchsize=8, device='cuda'):
    """
    Run Measurement G: exact gradient decomposition.

    Args:
        architecture: 'pvt' or 'pranetv2'
        n_seeds: number of random seeds
        n_batches: number of batches per seed
        batchsize: batch size
        device: 'cuda' or 'cpu'
    """
    print(f"\n{'='*70}")
    print(f"Measurement G: Exact Gradient Decomposition")
    print(f"{'='*70}")
    print(f"Architecture: {architecture}")
    print(f"Seeds: {n_seeds}, Batches/seed: {n_batches}, Batch size: {batchsize}")
    print(f"Device: {device}\n")

    # Setup
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = 'cpu'

    if device == 'cuda':
        torch.cuda.set_device(0)

    # Host
    host = get_host('polyppvt' if architecture == 'pvt' else 'pranetv2')

    # Load batches
    dataset_path = '/home/yassine/projects/Polyp-PVT/dataset'
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    all_results = []

    for seed in range(n_seeds):
        print(f"\n--- Seed {seed} ---")
        torch.manual_seed(seed)
        if device == 'cuda':
            torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)

        # Build model
        if architecture == 'pvt':
            model = PolypPVT()
        else:
            raise NotImplementedError(f"Architecture {architecture} not implemented")

        model = model.to(device)
        model.train()

        # Sample batches
        batches = load_batches_from_dataset(dataset_path, n_batches, batchsize)
        print(f"Collected {len(batches)} batches")

        # Run measurements on each batch
        for batch_idx, (images, gts) in enumerate(batches):
            images = images.to(device)
            gts = gts.to(device)
            print(f"  Batch {batch_idx}/{len(batches)}...", end=' ')

            # Save model state
            state_dict = {k: v.clone() for k, v in model.state_dict().items()}

            batch_results = {}

            # 1. FCT v1
            model.load_state_dict(state_dict)
            batch_results['fct_v1'] = measure_fct_v1_decomposition(
                model, images, gts, host, lam=0.5, device=device
            )

            # 2. Multi-view supervision
            model.load_state_dict(state_dict)
            batch_results['multiview_sup'] = measure_multiview_supervision(
                model, images, gts, host, device=device
            )

            # 3. Hard pixel mining
            model.load_state_dict(state_dict)
            batch_results['hard_pixel'] = measure_hard_pixel_mining(
                model, images, gts, host, device=device
            )

            # 4. Disagreement-weighted
            model.load_state_dict(state_dict)
            batch_results['disagreement_weighted'] = measure_disagreement_weighted(
                model, images, gts, host, device=device
            )

            # Gradient comparisons
            comparisons = compare_gradients(batch_results, baseline_key='fct_v1')

            # Layerwise contributions
            layerwise = layerwise_contributions(model, batch_results)

            # Error analysis
            error_analysis = analyze_error_contributions(
                model, images, gts, host, batch_results, device=device
            )

            all_results.append({
                'seed': seed,
                'batch': batch_idx,
                'methods': batch_results,
                'comparisons': comparisons,
                'layerwise': layerwise,
                'error_analysis': error_analysis
            })

            print("done")

    # Aggregate results
    print(f"\n{'='*70}")
    print("Aggregating results...")
    summary = aggregate_results(all_results)

    return summary, all_results


def aggregate_results(all_results):
    """Aggregate statistics across seeds and batches."""
    summary = {
        'n_samples': len(all_results),
        'methods': {},
        'comparisons': {},
        'layerwise': {},
        'error_analysis': {}
    }

    # Aggregate per method
    method_names = all_results[0]['methods'].keys()
    for method in method_names:
        losses = []
        recon_errors = []
        g_norms = []

        for r in all_results:
            m = r['methods'][method]
            if 'loss_total' in m:
                losses.append(m['loss_total'])
            elif 'loss' in m:
                losses.append(m['loss'])

            if 'recon_error_rel' in m:
                recon_errors.append(m['recon_error_rel'])

            g = m.get('g_total_actual') if 'g_total_actual' in m else m.get('g_total')
            if g is not None:
                g_norms.append(g.norm().item())

        summary['methods'][method] = {
            'loss_mean': np.mean(losses) if losses else None,
            'loss_std': np.std(losses) if losses else None,
            'recon_error_mean': np.mean(recon_errors) if recon_errors else None,
            'recon_error_std': np.std(recon_errors) if recon_errors else None,
            'grad_norm_mean': np.mean(g_norms) if g_norms else None,
            'grad_norm_std': np.std(g_norms) if g_norms else None
        }

    # Aggregate comparisons
    if all_results[0]['comparisons']:
        comp_keys = all_results[0]['comparisons'].keys()
        for key in comp_keys:
            cosines = [r['comparisons'][key]['cosine'] for r in all_results]
            norm_ratios = [
                r['comparisons'][key][f'{key}_norm'] / (r['comparisons'][key]['fct_v1_norm'] + 1e-12)
                for r in all_results
            ]
            residual_ratios = [r['comparisons'][key]['residual_ratio'] for r in all_results]

            summary['comparisons'][key] = {
                'cosine_mean': np.mean(cosines),
                'cosine_std': np.std(cosines),
                'norm_ratio_mean': np.mean(norm_ratios),
                'norm_ratio_std': np.std(norm_ratios),
                'residual_ratio_mean': np.mean(residual_ratios),
                'residual_ratio_std': np.std(residual_ratios)
            }

    # Aggregate layerwise
    if all_results[0]['layerwise']:
        method_names = all_results[0]['layerwise'].keys()
        for method in method_names:
            layer_fracs = {
                'backbone': [],
                'decoder': [],
                'heads': []
            }
            for r in all_results:
                if method in r['layerwise']:
                    for layer in layer_fracs:
                        layer_fracs[layer].append(r['layerwise'][method]['fractions'][layer])

            summary['layerwise'][method] = {
                layer: {
                    'mean': np.mean(vals),
                    'std': np.std(vals)
                }
                for layer, vals in layer_fracs.items()
            }

    # Aggregate error analysis
    shared_fracs = [r['error_analysis']['shared_fraction'] for r in all_results]
    comp_fracs = [r['error_analysis']['complementary_fraction'] for r in all_results]

    summary['error_analysis'] = {
        'shared_error_fraction_mean': np.mean(shared_fracs),
        'shared_error_fraction_std': np.std(shared_fracs),
        'complementary_error_fraction_mean': np.mean(comp_fracs),
        'complementary_error_fraction_std': np.std(comp_fracs)
    }

    return summary


def print_summary(summary):
    """Print human-readable summary."""
    print(f"\n{'='*70}")
    print("MEASUREMENT G SUMMARY")
    print(f"{'='*70}")
    print(f"Samples: {summary['n_samples']}")

    print(f"\n{'='*70}")
    print("METHOD LOSSES AND GRADIENT NORMS")
    print(f"{'='*70}")
    for method, stats in summary['methods'].items():
        print(f"\n{method}:")
        if stats['loss_mean'] is not None:
            print(f"  Loss: {stats['loss_mean']:.6f} ± {stats['loss_std']:.6f}")
        if stats['grad_norm_mean'] is not None:
            print(f"  Gradient norm: {stats['grad_norm_mean']:.4f} ± {stats['grad_norm_std']:.4f}")
        if stats['recon_error_mean'] is not None:
            print(f"  Reconstruction error: {stats['recon_error_mean']:.2e} ± {stats['recon_error_std']:.2e}")

    print(f"\n{'='*70}")
    print("GRADIENT COMPARISONS (vs FCT v1)")
    print(f"{'='*70}")
    for method, stats in summary['comparisons'].items():
        print(f"\n{method}:")
        print(f"  Cosine similarity: {stats['cosine_mean']:.4f} ± {stats['cosine_std']:.4f}")
        print(f"  Norm ratio: {stats['norm_ratio_mean']:.4f} ± {stats['norm_ratio_std']:.4f}")
        print(f"  Residual ratio: {stats['residual_ratio_mean']:.4f} ± {stats['residual_ratio_std']:.4f}")

    print(f"\n{'='*70}")
    print("LAYERWISE CONTRIBUTIONS")
    print(f"{'='*70}")
    for method, layers in summary['layerwise'].items():
        print(f"\n{method}:")
        for layer, stats in layers.items():
            print(f"  {layer}: {stats['mean']:.4f} ± {stats['std']:.4f}")

    print(f"\n{'='*70}")
    print("ERROR ANALYSIS")
    print(f"{'='*70}")
    ea = summary['error_analysis']
    print(f"Shared errors (all views wrong): {ea['shared_error_fraction_mean']:.4f} ± {ea['shared_error_fraction_std']:.4f}")
    print(f"Complementary errors (views disagree): {ea['complementary_error_fraction_mean']:.4f} ± {ea['complementary_error_fraction_std']:.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Measurement G: Exact gradient decomposition')
    parser.add_argument('--architecture', type=str, default='pvt', choices=['pvt', 'pranetv2'])
    parser.add_argument('--n_seeds', type=int, default=2)
    parser.add_argument('--n_batches', type=int, default=10)
    parser.add_argument('--batchsize', type=int, default=8)
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'])
    parser.add_argument('--output', type=str, default='measurement_G_{architecture}.json')

    args = parser.parse_args()

    output_path = args.output.format(architecture=args.architecture)

    summary, all_results = run_measurement_g(
        architecture=args.architecture,
        n_seeds=args.n_seeds,
        n_batches=args.n_batches,
        batchsize=args.batchsize,
        device=args.device
    )

    print_summary(summary)

    # Save results
    output_data = {
        'config': vars(args),
        'summary': summary
    }

    # Convert tensors to lists for JSON serialization
    def clean_for_json(obj):
        if isinstance(obj, torch.Tensor):
            return obj.cpu().tolist()
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: clean_for_json(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [clean_for_json(x) for x in obj]
        elif isinstance(obj, (np.floating, float)):
            return float(obj)
        elif isinstance(obj, (np.integer, int)):
            return int(obj)
        return obj

    output_data = clean_for_json(output_data)

    with open(output_path, 'w') as f:
        json.dump(output_data, f, indent=2)

    print(f"\nResults saved to: {output_path}")
