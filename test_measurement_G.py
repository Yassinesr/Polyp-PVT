#!/usr/bin/env python3
"""
CPU test for Measurement G: gradient decomposition.

Verifies:
1. Gradient reconstruction from components (numerical tolerance)
2. All methods produce valid gradients
3. Comparisons run without errors

Uses synthetic models to avoid missing dependencies.
"""
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# CPU only for testing
torch.set_num_threads(2)


# ---------------------------------------------------------------- Synthetic model for testing
class SimpleHost:
    """Simple host that mimics PolypPVT interface."""

    def heads(self, x):
        """Return two heads (P1, P2)."""
        # x is already output from model, just split channels
        c = x.shape[1] // 2
        return [x[:, :c], x[:, c:]]

    def logit(self, heads):
        """Combine heads."""
        return heads[0] + heads[1]

    def sup_loss(self, heads, gts, *extra):
        """Structure loss."""
        pred = self.logit(heads)
        return structure_loss(pred, gts)


class SimpleModel(nn.Module):
    """Simple model for testing gradient decomposition."""

    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU()
        )
        self.heads = nn.Conv2d(32, 2, 1)  # 2 channels for 2 heads

    def forward(self, x):
        x = self.backbone(x)
        x = self.decoder(x)
        return self.heads(x)


def structure_loss(pred, mask):
    """Simplified structure loss."""
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction='none')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    pred = torch.sigmoid(pred)
    inter = ((pred * mask) * weit).sum(dim=(2, 3))
    union = ((pred + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)
    return (wbce + wiou).mean()


# ---------------------------------------------------------------- Core gradient utilities
def _zero_grad(model):
    for p in model.parameters():
        if p.grad is not None:
            p.grad.zero_()


def _flat_grad(model):
    return torch.cat([
        (p.grad if p.grad is not None else torch.zeros_like(p)).detach().float().reshape(-1)
        for p in model.parameters()
    ])


def _hflip(t):
    return torch.flip(t, dims=[-1])


def _vflip(t):
    return torch.flip(t, dims=[-2])


def _prob(model, x, host):
    return torch.sigmoid(host.logit(host.heads(model(x))))


# ---------------------------------------------------------------- Core measurement: FCT decomposition
def measure_fct_v1_decomposition(model, images, gts, host, lam=0.5):
    """FCT v1: L = L_sup(upright) + λ * L_cons"""
    model.train()
    _zero_grad(model)

    # 1. Upright supervised
    heads = host.heads(model(images))
    loss_sup = host.sup_loss(heads, gts)
    loss_sup.backward()
    g_sup = _flat_grad(model)

    # 2. Consistency
    _zero_grad(model)
    p_o = _prob(model, images, host).detach()

    # Horizontal
    _zero_grad(model)
    p_h = _hflip(_prob(model, _hflip(images), host))
    cons_h = F.mse_loss(p_h, p_o)
    (lam * 0.5 * cons_h).backward()
    g_cons_h = _flat_grad(model)

    # Vertical
    _zero_grad(model)
    p_v = _vflip(_prob(model, _vflip(images), host))
    cons_v = F.mse_loss(p_v, p_o)
    (lam * 0.5 * cons_v).backward()
    g_cons_v = _flat_grad(model)

    # 3. Verification
    _zero_grad(model)
    heads = host.heads(model(images))
    loss_sup_full = host.sup_loss(heads, gts)
    p_o_full = torch.sigmoid(host.logit(heads)).detach()

    p_h_full = _hflip(_prob(model, _hflip(images), host))
    p_v_full = _vflip(_prob(model, _vflip(images), host))
    cons_full = 0.5 * (F.mse_loss(p_h_full, p_o_full) + F.mse_loss(p_v_full, p_o_full))

    total_loss = loss_sup_full + lam * cons_full
    total_loss.backward()
    g_total_actual = _flat_grad(model)

    # Reconstruct
    g_total_recon = g_sup + g_cons_h + g_cons_v
    recon_error = (g_total_actual - g_total_recon).norm().item()
    recon_relative = recon_error / (g_total_actual.norm().item() + 1e-12)

    return {
        'g_total_actual': g_total_actual,
        'g_total_recon': g_total_recon,
        'recon_error_rel': recon_relative,
        'loss': total_loss.item()
    }


def measure_multiview_supervision(model, images, gts, host):
    """Multi-view supervision: L = (1/3) * sum of supervised losses."""
    model.train()
    _zero_grad(model)

    # Upright
    heads_up = host.heads(model(images))
    loss_up = host.sup_loss(heads_up, gts)
    (loss_up / 3.0).backward()
    g_up = _flat_grad(model)

    # Horizontal
    _zero_grad(model)
    heads_h = [_hflip(h) for h in host.heads(model(_hflip(images)))]
    loss_h = host.sup_loss(heads_h, gts)
    (loss_h / 3.0).backward()
    g_h = _flat_grad(model)

    # Vertical
    _zero_grad(model)
    heads_v = [_vflip(h) for h in host.heads(model(_vflip(images)))]
    loss_v = host.sup_loss(heads_v, gts)
    (loss_v / 3.0).backward()
    g_v = _flat_grad(model)

    # Verification
    _zero_grad(model)
    heads_up_full = host.heads(model(images))
    loss_up_full = host.sup_loss(heads_up_full, gts)
    heads_h_full = [_hflip(h) for h in host.heads(model(_hflip(images)))]
    loss_h_full = host.sup_loss(heads_h_full, gts)
    heads_v_full = [_vflip(h) for h in host.heads(model(_vflip(images)))]
    loss_v_full = host.sup_loss(heads_v_full, gts)

    total_loss = (loss_up_full + loss_h_full + loss_v_full) / 3.0
    total_loss.backward()
    g_total_actual = _flat_grad(model)

    g_total_recon = g_up + g_h + g_v
    recon_error = (g_total_actual - g_total_recon).norm().item()
    recon_relative = recon_error / (g_total_actual.norm().item() + 1e-12)

    return {
        'g_total_actual': g_total_actual,
        'g_total_recon': g_total_recon,
        'recon_error_rel': recon_relative,
        'loss': total_loss.item()
    }


# ---------------------------------------------------------------- Tests
def test_gradient_reconstruction():
    """Test that FCT gradient reconstruction is accurate."""
    print("\nTest 1: Gradient reconstruction...")

    model = SimpleModel()
    model.train()
    host = SimpleHost()

    torch.manual_seed(42)
    images = torch.randn(2, 3, 64, 64)
    gts = torch.randint(0, 2, (2, 1, 64, 64)).float()

    result = measure_fct_v1_decomposition(model, images, gts, host, lam=0.5)

    recon_err = result['recon_error_rel']
    print(f"  Reconstruction relative error: {recon_err:.2e}")

    assert recon_err < 1e-5, f"Reconstruction error too large: {recon_err}"
    print("  ✓ Gradient reconstruction accurate")


def test_multiview_reconstruction():
    """Test that multi-view gradient reconstruction is accurate."""
    print("\nTest 2: Multi-view reconstruction...")

    model = SimpleModel()
    model.train()
    host = SimpleHost()

    torch.manual_seed(42)
    images = torch.randn(2, 3, 64, 64)
    gts = torch.randint(0, 2, (2, 1, 64, 64)).float()

    result = measure_multiview_supervision(model, images, gts, host)

    recon_err = result['recon_error_rel']
    print(f"  Reconstruction relative error: {recon_err:.2e}")

    assert recon_err < 1e-5, f"Reconstruction error too large: {recon_err}"
    print("  ✓ Multi-view reconstruction accurate")


def test_gradient_comparison():
    """Test gradient comparison between methods."""
    print("\nTest 3: Gradient comparison...")

    model = SimpleModel()
    host = SimpleHost()

    torch.manual_seed(42)
    images = torch.randn(2, 3, 64, 64)
    gts = torch.randint(0, 2, (2, 1, 64, 64)).float()

    # FCT
    model_state = {k: v.clone() for k, v in model.state_dict().items()}
    result_fct = measure_fct_v1_decomposition(model, images, gts, host, lam=0.5)

    # Multi-view
    model.load_state_dict(model_state)
    result_mv = measure_multiview_supervision(model, images, gts, host)

    # Compare
    g_fct = result_fct['g_total_actual']
    g_mv = result_mv['g_total_actual']

    cos = F.cosine_similarity(g_fct.unsqueeze(0), g_mv.unsqueeze(0)).item()
    norm_ratio = g_mv.norm().item() / g_fct.norm().item()

    print(f"  Cosine similarity: {cos:.4f}")
    print(f"  Norm ratio (MV/FCT): {norm_ratio:.4f}")
    print("  ✓ Gradient comparison valid")


if __name__ == '__main__':
    print("="*70)
    print("Measurement G CPU Tests (Synthetic Model)")
    print("="*70)

    test_gradient_reconstruction()
    test_multiview_reconstruction()
    test_gradient_comparison()

    print("\n" + "="*70)
    print("All tests passed ✓")
    print("="*70)
