"""Per-image PraNet-V2 supervised loss.

Returns per-image losses before batch averaging so flip-consistency training can
select different images at different flip states. All 8 supervised heads (4 fg + 4 bg)
contribute to each image's loss. The mean of per-image losses equals the original scalar.
"""
import torch
import torch.nn.functional as F


def _boundary_weight(mask):
    """The PraNet-V2 boundary weight: 1 in flat regions, up to 6 near a boundary."""
    return 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)


def structure_loss_fgbg_per_image(pred, pred_bg, mask_fg, mask_bg):
    """PraNet-V2's loss for one head pair, returning per-image losses [B].

    Args:
        pred: foreground logits [B, 1, H, W]
        pred_bg: background logits [B, 1, H, W]
        mask_fg: foreground ground truth [B, 1, H, W]
        mask_bg: background ground truth [B, 1, H, W]

    Returns:
        per_image_loss: [B] tensor of losses, one per image
    """
    weit = _boundary_weight(mask_fg)

    # Foreground BCE
    wbce = F.binary_cross_entropy_with_logits(pred, mask_fg, reduction='none')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    # Background BCE
    wbce2 = F.binary_cross_entropy_with_logits(pred_bg, mask_bg, reduction='none')
    wbce2 = (weit * wbce2).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    # Weighted IoU
    pred_sigmoid = torch.sigmoid(pred)
    inter = ((pred_sigmoid * mask_fg) * weit).sum(dim=(2, 3))
    union = ((pred_sigmoid + mask_fg) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)

    # [B, 1] -> [B]
    return (wbce + wiou + 0.8 * wbce2).squeeze(1)


def pranetv2_supervised_loss_per_image(outputs, mask_fg, mask_bg):
    """PraNet-V2 full supervised loss returning per-image losses.

    Aggregates 4 head pairs with equal weights (1.0 each), returns per-image losses
    before batch averaging.

    Args:
        outputs: dict with keys lateral_map_{2,3,4,5}_{fg,bg}, each [B, 1, H, W]
        mask_fg: foreground ground truth [B, 1, H, W]
        mask_bg: background ground truth [B, 1, H, W]

    Returns:
        per_image_loss: [B] tensor of losses, one per image
    """
    loss5 = structure_loss_fgbg_per_image(
        outputs['lateral_map_2_fg'], outputs['lateral_map_2_bg'], mask_fg, mask_bg
    )
    loss4 = structure_loss_fgbg_per_image(
        outputs['lateral_map_3_fg'], outputs['lateral_map_3_bg'], mask_fg, mask_bg
    )
    loss3 = structure_loss_fgbg_per_image(
        outputs['lateral_map_4_fg'], outputs['lateral_map_4_bg'], mask_fg, mask_bg
    )
    loss2 = structure_loss_fgbg_per_image(
        outputs['lateral_map_5_fg'], outputs['lateral_map_5_bg'], mask_fg, mask_bg
    )

    return loss5 + loss4 + loss3 + loss2


# ========== Equivalence Tests ==========

def test_loss_equivalence():
    """Verify mean of per-image losses equals original scalar loss."""
    from hosts import structure_loss_fgbg

    torch.manual_seed(42)
    B = 4
    pred = torch.randn(B, 1, 352, 352)
    pred_bg = torch.randn(B, 1, 352, 352)
    mask_fg = torch.rand(B, 1, 352, 352)
    mask_bg = 1 - mask_fg

    original_loss = structure_loss_fgbg(pred, pred_bg, mask_fg, mask_bg)
    per_image = structure_loss_fgbg_per_image(pred, pred_bg, mask_fg, mask_bg)
    per_image_mean = per_image.mean()

    assert torch.allclose(per_image_mean, original_loss, rtol=1e-5), \
        f"Mean mismatch: {per_image_mean.item()} vs {original_loss.item()}"
    print(f"✓ Loss equivalence: {per_image_mean.item():.6f} == {original_loss.item():.6f}")


def test_gradient_equivalence():
    """Verify gradients match within numerical tolerance."""
    from hosts import structure_loss_fgbg

    torch.manual_seed(43)
    B = 4

    # Original path
    pred1 = torch.randn(B, 1, 352, 352, requires_grad=True)
    pred_bg1 = torch.randn(B, 1, 352, 352, requires_grad=True)
    mask_fg = torch.rand(B, 1, 352, 352)
    mask_bg = 1 - mask_fg

    loss1 = structure_loss_fgbg(pred1, pred_bg1, mask_fg, mask_bg)
    loss1.backward()
    grad1 = pred1.grad.clone()
    grad_bg1 = pred_bg1.grad.clone()

    # Per-image path
    pred2 = torch.randn(B, 1, 352, 352, requires_grad=True)
    pred_bg2 = torch.randn(B, 1, 352, 352, requires_grad=True)
    pred2.data.copy_(pred1.data)
    pred_bg2.data.copy_(pred_bg1.data)

    per_image = structure_loss_fgbg_per_image(pred2, pred_bg2, mask_fg, mask_bg)
    per_image.mean().backward()
    grad2 = pred2.grad.clone()
    grad_bg2 = pred_bg2.grad.clone()

    assert torch.allclose(grad1, grad2, rtol=1e-4, atol=1e-6), "FG gradient mismatch"
    assert torch.allclose(grad_bg1, grad_bg2, rtol=1e-4, atol=1e-6), "BG gradient mismatch"
    print(f"✓ Gradient equivalence: max fg diff {(grad1 - grad2).abs().max().item():.2e}")


def test_empty_foreground():
    """Handle empty masks correctly (no division by zero)."""
    B = 2
    pred = torch.randn(B, 1, 352, 352)
    pred_bg = torch.randn(B, 1, 352, 352)
    mask_fg = torch.zeros(B, 1, 352, 352)
    mask_bg = torch.ones(B, 1, 352, 352)

    per_image = structure_loss_fgbg_per_image(pred, pred_bg, mask_fg, mask_bg)

    assert per_image.shape == (B,), f"Wrong shape: {per_image.shape}"
    assert torch.isfinite(per_image).all(), "NaN/Inf on empty mask"
    print(f"✓ Empty foreground: loss={per_image.mean().item():.6f}, finite={torch.isfinite(per_image).all()}")


def test_saturated_logits():
    """Handle near-saturated predictions (logits ±20)."""
    B = 2
    pred = torch.full((B, 1, 352, 352), 20.0)  # sigmoid ≈ 1
    pred_bg = torch.full((B, 1, 352, 352), -20.0)  # sigmoid ≈ 0
    mask_fg = torch.ones(B, 1, 352, 352)
    mask_bg = torch.zeros(B, 1, 352, 352)

    per_image = structure_loss_fgbg_per_image(pred, pred_bg, mask_fg, mask_bg)

    assert torch.isfinite(per_image).all(), "NaN/Inf on saturated logits"
    assert (per_image < 1.0).all(), f"Loss too high on saturated: {per_image}"
    print(f"✓ Saturated logits: loss={per_image.mean().item():.6f}, max={per_image.max().item():.6f}")


def test_all_heads_included():
    """Verify all 8 supervised heads contribute to each image's loss."""
    torch.manual_seed(44)
    B = 2
    H, W = 352, 352

    outputs = {
        'lateral_map_2_fg': torch.randn(B, 1, H, W),
        'lateral_map_2_bg': torch.randn(B, 1, H, W),
        'lateral_map_3_fg': torch.randn(B, 1, H, W),
        'lateral_map_3_bg': torch.randn(B, 1, H, W),
        'lateral_map_4_fg': torch.randn(B, 1, H, W),
        'lateral_map_4_bg': torch.randn(B, 1, H, W),
        'lateral_map_5_fg': torch.randn(B, 1, H, W),
        'lateral_map_5_bg': torch.randn(B, 1, H, W),
    }
    mask_fg = torch.rand(B, 1, H, W)
    mask_bg = 1 - mask_fg

    full_loss = pranetv2_supervised_loss_per_image(outputs, mask_fg, mask_bg)

    # Zero out each head pair and verify loss changes
    for head_idx in [2, 3, 4, 5]:
        outputs_zeroed = outputs.copy()
        outputs_zeroed[f'lateral_map_{head_idx}_fg'] = torch.zeros(B, 1, H, W)
        outputs_zeroed[f'lateral_map_{head_idx}_bg'] = torch.zeros(B, 1, H, W)

        loss_without = pranetv2_supervised_loss_per_image(outputs_zeroed, mask_fg, mask_bg)
        assert not torch.allclose(full_loss, loss_without, rtol=1e-3), \
            f"Head {head_idx} does not contribute"

    print(f"✓ All heads included: 4 head pairs each contribute to loss")


if __name__ == '__main__':
    test_loss_equivalence()
    test_gradient_equivalence()
    test_empty_foreground()
    test_saturated_logits()
    test_all_heads_included()
    print("\n✓ All tests passed")
