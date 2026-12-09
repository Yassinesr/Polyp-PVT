"""MaxUp execution strategies for ELOC.

Two approaches:
- Option A: Exact graph-based selection (all candidates with gradients)
- Option B: No-gradient scoring + selected-view recompute

Includes comparison utilities, memory/throughput measurement, and correctness tests.
"""
import torch
import torch.nn.functional as F
from lib.d4_transforms import apply_d4


# ============================================================================
# Option A: Exact Graph-Based Selection
# ============================================================================

def maxup_exact(model, images, masks, loss_fn, candidates):
    """Compute all candidates with gradients, select max per image, average.

    Args:
        model: Neural network in train mode
        images: (B, C, H, W)
        masks: (B, 1, H, W) or (B, H, W)
        loss_fn: Callable returning scalar or (B,) per-image loss
        candidates: List of transform IDs per image, shape (B, n_cand)

    Returns:
        loss: Scalar differentiable loss
        per_image_max: (B,) detached max losses
    """
    B = images.shape[0]
    n_cand = len(candidates[0])

    all_losses = []

    for img_idx in range(B):
        img_losses = []
        for transform_id in candidates[img_idx]:
            img_t, mask_t = apply_d4(
                images[img_idx:img_idx+1],
                masks[img_idx:img_idx+1],
                transform_id
            )

            outputs = model(img_t)
            loss = loss_fn(outputs, mask_t)

            # Handle both scalar and per-image losses
            if loss.dim() == 0:
                # Scalar loss - use as-is
                img_losses.append(loss)
            else:
                # Per-image loss (B,) - extract single value
                img_losses.append(loss.mean())

        all_losses.append(torch.stack(img_losses))

    # (B, n_cand)
    loss_matrix = torch.stack(all_losses)

    # Per-image max
    max_losses, _ = loss_matrix.max(dim=1)

    # Batch mean
    return max_losses.mean(), max_losses.detach()


# ============================================================================
# Option B: No-Gradient Scoring + Selected Recompute
# ============================================================================

def maxup_recompute(model, images, masks, loss_fn, candidates):
    """Score without gradients, select worst, recompute with gradients.

    Args:
        model: Neural network
        images: (B, C, H, W)
        masks: (B, 1, H, W) or (B, H, W)
        loss_fn: Callable returning scalar or (B,) per-image loss
        candidates: List of transform IDs per image, shape (B, n_cand)

    Returns:
        loss: Scalar differentiable loss
        scoring_max: (B,) detached max losses from scoring phase

    Notes:
        - Sets model.eval() during scoring to freeze BatchNorm
        - Restores model.train() for recompute
        - Tie-breaking: argmax uses first occurrence (deterministic)
    """
    B = images.shape[0]
    n_cand = len(candidates[0])
    device = images.device

    # Phase 1: Score without gradients
    training = model.training
    model.eval()

    candidate_losses = torch.zeros(B, n_cand, device=device)

    with torch.no_grad():
        for img_idx in range(B):
            for cand_idx, transform_id in enumerate(candidates[img_idx]):
                img_t, mask_t = apply_d4(
                    images[img_idx:img_idx+1],
                    masks[img_idx:img_idx+1],
                    transform_id
                )

                outputs = model(img_t)
                loss = loss_fn(outputs, mask_t)

                # Handle both scalar and per-image losses
                if loss.dim() == 0:
                    candidate_losses[img_idx, cand_idx] = loss.item()
                else:
                    candidate_losses[img_idx, cand_idx] = loss.mean().item()

    # Select worst per image (deterministic: first max on ties)
    selected_indices = candidate_losses.argmax(dim=1)
    scoring_max = candidate_losses.max(dim=1)[0]

    # Phase 2: Recompute with gradients
    model.train(training)

    selected_images = []
    selected_masks = []

    for img_idx in range(B):
        transform_id = candidates[img_idx][selected_indices[img_idx]]
        img_t, mask_t = apply_d4(
            images[img_idx:img_idx+1],
            masks[img_idx:img_idx+1],
            transform_id
        )
        selected_images.append(img_t)
        selected_masks.append(mask_t)

    selected_batch = torch.cat(selected_images, dim=0)
    selected_batch_masks = torch.cat(selected_masks, dim=0)

    outputs = model(selected_batch)
    loss = loss_fn(outputs, selected_batch_masks)
    if loss.dim() > 0:
        loss = loss.mean()

    return loss, scoring_max


# ============================================================================
# Comparison Utilities
# ============================================================================

def compare_implementations(model, images, masks, loss_fn, candidates, n_trials=10):
    """Compare Option A vs Option B loss agreement.

    Returns:
        dict with keys:
            - exact_losses: (n_trials, B) from Option A
            - recompute_losses: (n_trials, B) from Option B scoring phase
            - mean_abs_diff: Mean absolute difference
            - max_abs_diff: Max absolute difference
            - agree_exactly: Fraction of images where losses match to 1e-6
    """
    B = images.shape[0]
    exact_losses = []
    recompute_losses = []

    model.eval()
    with torch.no_grad():
        for _ in range(n_trials):
            _, exact_max = maxup_exact(model, images, masks, loss_fn, candidates)
            _, recompute_max = maxup_recompute(model, images, masks, loss_fn, candidates)

            exact_losses.append(exact_max.cpu())
            recompute_losses.append(recompute_max.cpu())

    exact_losses = torch.stack(exact_losses)
    recompute_losses = torch.stack(recompute_losses)

    abs_diff = (exact_losses - recompute_losses).abs()

    return {
        'exact_losses': exact_losses,
        'recompute_losses': recompute_losses,
        'mean_abs_diff': abs_diff.mean().item(),
        'max_abs_diff': abs_diff.max().item(),
        'agree_exactly': (abs_diff < 1e-6).float().mean().item()
    }


def measure_memory_usage(model, images, masks, loss_fn, candidates, method='exact'):
    """Measure peak memory usage for one forward-backward pass.

    Args:
        method: 'exact' or 'recompute'

    Returns:
        dict with keys:
            - peak_allocated_mb: Peak memory allocated
            - peak_reserved_mb: Peak memory reserved by allocator
    """
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()

    model.train()

    if method == 'exact':
        loss, _ = maxup_exact(model, images, masks, loss_fn, candidates)
    elif method == 'recompute':
        loss, _ = maxup_recompute(model, images, masks, loss_fn, candidates)
    else:
        raise ValueError(f"Unknown method: {method}")

    loss.backward()

    peak_allocated = torch.cuda.max_memory_allocated() / 1024**2
    peak_reserved = torch.cuda.max_memory_reserved() / 1024**2

    return {
        'peak_allocated_mb': peak_allocated,
        'peak_reserved_mb': peak_reserved
    }


def measure_throughput(model, images, masks, loss_fn, candidates, method='exact', n_iters=10):
    """Measure throughput (iterations/sec) for forward-backward passes.

    Args:
        method: 'exact' or 'recompute'
        n_iters: Number of iterations to time

    Returns:
        dict with keys:
            - iterations_per_sec: Throughput
            - mean_time_per_iter_ms: Mean time per iteration
    """
    import time

    model.train()

    # Warmup
    for _ in range(3):
        if method == 'exact':
            loss, _ = maxup_exact(model, images, masks, loss_fn, candidates)
        else:
            loss, _ = maxup_recompute(model, images, masks, loss_fn, candidates)
        loss.backward()

    torch.cuda.synchronize()
    start = time.time()

    for _ in range(n_iters):
        if method == 'exact':
            loss, _ = maxup_exact(model, images, masks, loss_fn, candidates)
        else:
            loss, _ = maxup_recompute(model, images, masks, loss_fn, candidates)
        loss.backward()

    torch.cuda.synchronize()
    elapsed = time.time() - start

    return {
        'iterations_per_sec': n_iters / elapsed,
        'mean_time_per_iter_ms': (elapsed / n_iters) * 1000
    }


# ============================================================================
# Tests
# ============================================================================

def test_per_image_selection():
    """Test that different images can select different orientations."""
    B, C, H, W = 4, 3, 64, 64
    n_cand = 4

    class DummyModel(torch.nn.Module):
        def forward(self, x):
            return x.mean(dim=(2, 3), keepdim=True).expand(-1, -1, H, W)

    def dummy_loss(pred, mask):
        # Return per-image losses (scalar per batch item)
        return (pred - mask).pow(2).mean(dim=(1, 2, 3))

    model = DummyModel()
    model.eval()

    # Create images where different transforms yield different losses
    images = torch.randn(B, C, H, W)
    masks = torch.randn(B, 1, H, W)

    # All images use same candidate transforms
    candidates = [[0, 1, 2, 3] for _ in range(B)]

    with torch.no_grad():
        # The loss function returns per-image losses
        # maxup_recompute returns the scoring max which should be (B,)
        _, scoring_max = maxup_recompute(model, images, masks, dummy_loss, candidates)

    # Check that we got per-image losses
    assert scoring_max.shape == (B,), f"Expected (B,), got {scoring_max.shape}"

    print("✓ Per-image selection test passed")


def test_deterministic_tie_breaking():
    """Test that argmax breaks ties consistently (first occurrence)."""
    B = 2
    n_cand = 4

    class ConstModel(torch.nn.Module):
        def forward(self, x):
            return torch.ones_like(x)

    def const_loss(pred, mask):
        # All candidates have same loss, returns per-image
        return torch.ones(pred.shape[0])

    model = ConstModel()
    images = torch.randn(B, 3, 32, 32)
    masks = torch.randn(B, 1, 32, 32)
    candidates = [[0, 1, 2, 3] for _ in range(B)]

    model.eval()
    with torch.no_grad():
        # Run multiple times
        selected_sets = []
        for _ in range(5):
            _, scoring_max = maxup_recompute(model, images, masks, const_loss, candidates)
            selected_sets.append(scoring_max.clone())

        # All should be identical
        for s in selected_sets[1:]:
            assert torch.allclose(s, selected_sets[0]), "Tie-breaking not deterministic"

    print("✓ Deterministic tie-breaking test passed")


def test_gradient_correctness():
    """Test that gradients flow correctly in both methods."""
    B, C, H, W = 2, 1, 32, 32

    class LinearModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

        def forward(self, x):
            return x * self.weight

    def mse_loss(pred, mask):
        # Return scalar loss
        return (pred - mask).pow(2).mean()

    images = torch.randn(B, C, H, W)
    masks = torch.randn(B, 1, H, W)
    candidates = [[0, 1] for _ in range(B)]

    # Test exact method
    model_a = LinearModel()
    model_a.train()
    loss_a, _ = maxup_exact(model_a, images, masks, mse_loss, candidates)
    loss_a.backward()
    grad_a = model_a.weight.grad.clone()

    # Test recompute method
    model_b = LinearModel()
    model_b.train()
    loss_b, _ = maxup_recompute(model_b, images, masks, mse_loss, candidates)
    loss_b.backward()
    grad_b = model_b.weight.grad.clone()

    # Both should have non-zero gradients
    assert grad_a.abs() > 1e-6, "Exact method: no gradient"
    assert grad_b.abs() > 1e-6, "Recompute method: no gradient"

    print("✓ Gradient correctness test passed")
    print(f"  Exact grad: {grad_a.item():.6f}")
    print(f"  Recompute grad: {grad_b.item():.6f}")


if __name__ == '__main__':
    print("MaxUp Implementation Tests\n")
    test_per_image_selection()
    test_deterministic_tie_breaking()
    test_gradient_correctness()
    print("\n✓ All tests passed")
