#!/usr/bin/env python
"""CPU unit tests for Measurement F Extended."""
import numpy as np
import sys

sys.path.insert(0, '.')
from measure_F_extended import (
    compute_supervised_difficulty,
    compute_disagreement_per_pixel,
    compute_flip_gap_per_pixel,
    select_top_pixels,
    compute_correctable_errors,
    process_image_selections
)


def test_supervised_difficulty():
    """Test supervised difficulty computation."""
    # High error areas should have high BCE
    prob = np.ones((10, 10), dtype=np.float32) * 0.9
    gt = np.zeros((10, 10), dtype=np.float32)
    gt[5:, :] = 1.0  # Bottom half is foreground

    diff = compute_supervised_difficulty(prob, gt)

    # Top half: predict 0.9, GT 0 -> high BCE
    # Bottom half: predict 0.9, GT 1 -> low BCE
    assert diff[:5, :].mean() > diff[5:, :].mean()
    print("✓ Supervised difficulty computation")


def test_disagreement_per_pixel():
    """Test disagreement computation."""
    prob_I = np.ones((10, 10), dtype=np.float32) * 0.5
    prob_H = np.ones((10, 10), dtype=np.float32) * 0.7
    prob_V = np.ones((10, 10), dtype=np.float32) * 0.3

    disagreement = compute_disagreement_per_pixel(prob_I, prob_H, prob_V)

    # MAE = (|0.5-0.7| + |0.5-0.3|) / 2 = (0.2 + 0.2) / 2 = 0.2
    assert np.allclose(disagreement, 0.2)
    print("✓ Disagreement per pixel")


def test_flip_gap():
    """Test flip gap computation."""
    mask_I = np.zeros((10, 10), dtype=bool)
    mask_H = np.zeros((10, 10), dtype=bool)
    mask_V = np.zeros((10, 10), dtype=bool)

    mask_I[5:, :] = True  # Bottom half
    mask_H[6:, :] = True  # Smaller region
    mask_V[5:, :] = True  # Same as I

    gap = compute_flip_gap_per_pixel(mask_I, mask_H, mask_V)

    # Row 5: I=True, H=False, V=True -> gap = (1 + 0) / 2 = 0.5
    # Row 6+: I=True, H=True, V=True -> gap = (0 + 0) / 2 = 0.0
    # Row 0-4: I=False, H=False, V=False -> gap = 0.0
    assert np.allclose(gap[5, :], 0.5)
    assert np.allclose(gap[6:, :], 0.0)
    print("✓ Flip gap computation")


def test_select_top_pixels():
    """Test pixel selection."""
    diff = np.arange(100).reshape(10, 10).astype(np.float32)

    # Select top 10%
    selection = select_top_pixels(diff, 0.1)

    assert selection.sum() == 10  # 10% of 100
    # Should select the highest values (90-99)
    assert selection[9, :].all()  # Last row has 90-99
    print("✓ Top pixel selection")


def test_correctable_errors():
    """Test correctable error computation."""
    # Create scenario with known correctable errors
    mask_I = np.array([[True, True, False, False],
                       [True, False, False, False]], dtype=bool)
    mask_H = np.array([[True, False, True, False],
                       [False, True, False, False]], dtype=bool)
    mask_V = np.array([[True, False, False, True],
                       [False, False, True, False]], dtype=bool)
    gt = np.array([[True, True, True, False],
                   [True, True, False, False]], dtype=np.float32)

    errors = compute_correctable_errors(mask_I, mask_H, mask_V, gt)

    # Position [0,2]: GT=True, I=False (FN), H=True, V=False
    # This is correctable (H got it right)
    assert errors['fn_correctable'][0, 2]

    # Position [1,1]: GT=True, I=False (FN), H=True, V=False
    # This is correctable (H got it right)
    assert errors['fn_correctable'][1, 1]

    print("✓ Correctable error identification")


def test_process_image_selections():
    """Test full image processing."""
    np.random.seed(42)

    # Create synthetic data
    prob_I = np.random.rand(20, 20).astype(np.float32)
    prob_H = prob_I + np.random.randn(20, 20).astype(np.float32) * 0.1
    prob_V = prob_I + np.random.randn(20, 20).astype(np.float32) * 0.1

    prob_I = np.clip(prob_I, 0, 1)
    prob_H = np.clip(prob_H, 0, 1)
    prob_V = np.clip(prob_V, 0, 1)

    mask_I = prob_I > 0.5
    mask_H = prob_H > 0.5
    mask_V = prob_V > 0.5

    gt = np.random.rand(20, 20).astype(np.float32)
    gt = (gt > 0.5).astype(np.float32)

    pred_dict = {
        'prob_I': prob_I,
        'prob_H': prob_H,
        'prob_V': prob_V,
        'mask_I': mask_I,
        'mask_H': mask_H,
        'mask_V': mask_V,
        'gt_mask': gt
    }

    result = process_image_selections(pred_dict, budgets=[0.1, 0.25])

    # Check structure
    assert 'metadata' in result
    assert 'budgets' in result
    assert '10pct' in result['budgets']
    assert '25pct' in result['budgets']

    # Check 10% budget
    budget_10 = result['budgets']['10pct']
    assert 'overlaps' in budget_10
    assert 'enrichment' in budget_10

    # Check strategies exist
    strategies = ['upright', 'mean', 'worst', 'disagreement', 'flip_gap', 'combined']
    for strat in strategies:
        assert strat in budget_10['enrichment']
        enr = budget_10['enrichment'][strat]
        assert 'n_selected' in enr
        assert 'enrichment_ratio_correctable' in enr

    # Overlap matrix should be symmetric
    overlap = budget_10['overlaps']
    assert overlap['upright']['disagreement'] == overlap['disagreement']['upright']

    # Self-overlap should be 1.0
    assert overlap['upright']['upright'] == 1.0

    print("✓ Full image processing")


if __name__ == '__main__':
    test_supervised_difficulty()
    test_disagreement_per_pixel()
    test_flip_gap()
    test_select_top_pixels()
    test_correctable_errors()
    test_process_image_selections()
    print("\nAll Measurement F Extended tests passed!")
