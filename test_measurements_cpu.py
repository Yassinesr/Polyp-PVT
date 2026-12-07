#!/usr/bin/env python3
"""
Synthetic CPU unit tests for diagnostic measurements.

Tests cover:
- Perfect predictions
- Shared errors (all views wrong on same pixels)
- Complementary errors (views wrong on different pixels)
- Empty masks (no foreground)
- Threshold ties (prob exactly 0.5)
"""

import numpy as np
import sys
from pathlib import Path

# Import measurement functions
from measure_A import (
    measure_A1_hard_flip_gap,
    measure_A2_threshold_dependent,
    measure_A4_soft_disagreement,
    js_divergence,
    compute_dice
)
from measure_C import (
    measure_C1_correctness_patterns,
    measure_C2_shared_vs_specific_errors,
    measure_C3_best_view_oracle,
    measure_C4_pixelwise_hard_oracle,
    measure_C5_pixelwise_soft_oracle,
    measure_C6_fusion_baselines
)


def test_perfect_predictions():
    """All views perfect - should have zero disagreement and oracle = 1.0."""
    print("TEST: Perfect predictions...")

    H, W = 64, 64
    gt = np.random.rand(H, W) > 0.5

    prob_I = gt.astype(np.float32)
    prob_H = gt.astype(np.float32)
    prob_V = gt.astype(np.float32)

    pred_dict = {
        'prob_I': prob_I,
        'prob_H': prob_H,
        'prob_V': prob_V,
        'mask_I': prob_I > 0.5,
        'mask_H': prob_H > 0.5,
        'mask_V': prob_V > 0.5,
        'gt_mask': gt
    }

    # A1: Should have zero disagreement
    a1 = measure_A1_hard_flip_gap(pred_dict)
    assert a1['gap_H'] == 0.0, f"A1 gap_H = {a1['gap_H']}, expected 0"
    assert a1['gap_V'] == 0.0, f"A1 gap_V = {a1['gap_V']}, expected 0"

    # C1: All pixels correct
    c1 = measure_C1_correctness_patterns(pred_dict)
    assert c1['three_view']['all_correct'] == 1.0, f"C1 all_correct = {c1['three_view']['all_correct']}"
    assert c1['three_view']['all_wrong'] == 0.0, f"C1 all_wrong = {c1['three_view']['all_wrong']}"

    # C4: Oracle should be perfect
    c4 = measure_C4_pixelwise_hard_oracle(pred_dict)
    assert c4['oracle_dice'] == 1.0, f"C4 oracle = {c4['oracle_dice']}"
    assert c4['oracle_improvement'] == 0.0, f"C4 improvement = {c4['oracle_improvement']}"

    # C5: Oracle should be perfect
    c5 = measure_C5_pixelwise_soft_oracle(pred_dict)
    assert c5['hard_dice_oracle'] == 1.0, f"C5 hard oracle = {c5['hard_dice_oracle']}"

    # C4 and C5 masks should match exactly
    assert np.array_equal(c4['oracle_mask'], c5['oracle_mask_c5']), "C4/C5 mask mismatch"

    print("  ✓ Perfect predictions pass")


def test_shared_errors():
    """All views wrong on same pixels - zero complementarity."""
    print("TEST: Shared errors...")

    H, W = 64, 64
    gt = np.zeros((H, W), dtype=bool)
    gt[20:40, 20:40] = True  # GT polyp in center

    # All views predict offset polyp (shared error)
    prob_I = np.zeros((H, W), dtype=np.float32)
    prob_I[25:45, 25:45] = 0.9

    prob_H = prob_I.copy()
    prob_V = prob_I.copy()

    pred_dict = {
        'prob_I': prob_I,
        'prob_H': prob_H,
        'prob_V': prob_V,
        'mask_I': prob_I > 0.5,
        'mask_H': prob_H > 0.5,
        'mask_V': prob_V > 0.5,
        'gt_mask': gt
    }

    # C2: Should have ~zero correctable errors
    c2 = measure_C2_shared_vs_specific_errors(pred_dict)
    assert c2['correctable_errors']['total_fraction'] < 0.01, \
        f"C2 correctable = {c2['correctable_errors']['total_fraction']}, expected ~0"

    # C4: Oracle should not improve (all views have same errors)
    c4 = measure_C4_pixelwise_hard_oracle(pred_dict)
    assert abs(c4['oracle_improvement']) < 0.01, \
        f"C4 improvement = {c4['oracle_improvement']}, expected ~0"

    print("  ✓ Shared errors pass")


def test_complementary_errors():
    """Views wrong on different pixels - high complementarity."""
    print("TEST: Complementary errors...")

    H, W = 64, 64
    gt = np.zeros((H, W), dtype=bool)
    gt[20:40, 20:40] = True  # GT square polyp

    # View I: misses left half
    prob_I = np.zeros((H, W), dtype=np.float32)
    prob_I[20:40, 30:40] = 0.9

    # View H: misses right half
    prob_H = np.zeros((H, W), dtype=np.float32)
    prob_H[20:40, 20:30] = 0.9

    # View V: misses top half
    prob_V = np.zeros((H, W), dtype=np.float32)
    prob_V[30:40, 20:40] = 0.9

    pred_dict = {
        'prob_I': prob_I,
        'prob_H': prob_H,
        'prob_V': prob_V,
        'mask_I': prob_I > 0.5,
        'mask_H': prob_H > 0.5,
        'mask_V': prob_V > 0.5,
        'gt_mask': gt
    }

    # C2: Should have high correctable error fraction
    c2 = measure_C2_shared_vs_specific_errors(pred_dict)
    assert c2['correctable_errors']['total_fraction'] > 0.3, \
        f"C2 correctable = {c2['correctable_errors']['total_fraction']}, expected > 0.3"

    # C4: Oracle should improve significantly
    c4 = measure_C4_pixelwise_hard_oracle(pred_dict)
    assert c4['oracle_improvement'] > 0.1, \
        f"C4 improvement = {c4['oracle_improvement']}, expected > 0.1"

    # C4 oracle should be >= all individual views
    assert c4['oracle_dice'] >= c4['original_dice'], "C4 oracle < original"
    assert c4['oracle_dice'] >= c4['dice_H'], "C4 oracle < H"
    assert c4['oracle_dice'] >= c4['dice_V'], "C4 oracle < V"

    print("  ✓ Complementary errors pass")


def test_empty_masks():
    """Empty GT and predictions - should not crash."""
    print("TEST: Empty masks...")

    H, W = 64, 64
    gt = np.zeros((H, W), dtype=bool)  # Empty GT

    prob_I = np.full((H, W), 0.1, dtype=np.float32)  # Low everywhere
    prob_H = np.full((H, W), 0.15, dtype=np.float32)
    prob_V = np.full((H, W), 0.12, dtype=np.float32)

    pred_dict = {
        'prob_I': prob_I,
        'prob_H': prob_H,
        'prob_V': prob_V,
        'mask_I': prob_I > 0.5,
        'mask_H': prob_H > 0.5,
        'mask_V': prob_V > 0.5,
        'gt_mask': gt
    }

    # Should not crash
    try:
        c1 = measure_C1_correctness_patterns(pred_dict)
        c2 = measure_C2_shared_vs_specific_errors(pred_dict)
        c4 = measure_C4_pixelwise_hard_oracle(pred_dict)
        c5 = measure_C5_pixelwise_soft_oracle(pred_dict)
        c6 = measure_C6_fusion_baselines(pred_dict)

        # Dice with empty GT and empty pred should be 1.0 (laplace smoothing)
        assert c4['oracle_dice'] == 1.0, f"Empty oracle Dice = {c4['oracle_dice']}, expected 1.0"

        print("  ✓ Empty masks pass")
    except Exception as e:
        print(f"  ✗ Empty masks FAILED: {e}")
        raise


def test_threshold_ties():
    """Probabilities exactly at 0.5 - tie-breaking should be consistent."""
    print("TEST: Threshold ties...")

    H, W = 64, 64
    gt = np.ones((H, W), dtype=bool)

    # All probabilities exactly 0.5
    prob_I = np.full((H, W), 0.5, dtype=np.float32)
    prob_H = np.full((H, W), 0.5, dtype=np.float32)
    prob_V = np.full((H, W), 0.5, dtype=np.float32)

    pred_dict = {
        'prob_I': prob_I,
        'prob_H': prob_H,
        'prob_V': prob_V,
        'mask_I': prob_I > 0.5,  # Should be False everywhere
        'mask_H': prob_H > 0.5,
        'mask_V': prob_V > 0.5,
        'gt_mask': gt
    }

    # Should not crash
    try:
        c4 = measure_C4_pixelwise_hard_oracle(pred_dict)
        c5 = measure_C5_pixelwise_soft_oracle(pred_dict)

        # C4 and C5 should agree on threshold behavior
        assert np.array_equal(c4['oracle_mask'], c5['oracle_mask_c5']), \
            "C4/C5 disagree on threshold ties"

        print("  ✓ Threshold ties pass")
    except Exception as e:
        print(f"  ✗ Threshold ties FAILED: {e}")
        raise


def test_js_divergence_stability():
    """JS divergence numerical stability."""
    print("TEST: JS divergence stability...")

    H, W = 32, 32

    # Case 1: Identical distributions
    p = np.full((H, W), 0.7, dtype=np.float32)
    q = p.copy()
    js = js_divergence(p, q)
    assert js is not None, "JS returned None for identical distributions"
    assert js < 1e-6, f"JS = {js} for identical distributions, expected ~0"

    # Case 2: Extreme values (0 and 1)
    p = np.zeros((H, W), dtype=np.float32)
    q = np.ones((H, W), dtype=np.float32)
    js = js_divergence(p, q)
    assert js is not None, "JS returned None for extreme values"
    assert np.isfinite(js), f"JS = {js} not finite"

    # Case 3: NaN input should be handled
    p = np.full((H, W), 0.5, dtype=np.float32)
    p[0, 0] = np.nan
    q = np.full((H, W), 0.5, dtype=np.float32)
    js = js_divergence(p, q)
    # Either return None or finite value after handling
    if js is not None:
        assert np.isfinite(js), f"JS with NaN input returned non-finite: {js}"

    print("  ✓ JS divergence stability pass")


def test_c4_c5_consistency():
    """C4 and C5 hard oracle masks should be identical."""
    print("TEST: C4/C5 consistency...")

    H, W = 64, 64
    np.random.seed(42)

    gt = np.random.rand(H, W) > 0.5
    prob_I = np.random.rand(H, W).astype(np.float32)
    prob_H = np.random.rand(H, W).astype(np.float32)
    prob_V = np.random.rand(H, W).astype(np.float32)

    pred_dict = {
        'prob_I': prob_I,
        'prob_H': prob_H,
        'prob_V': prob_V,
        'mask_I': prob_I > 0.5,
        'mask_H': prob_H > 0.5,
        'mask_V': prob_V > 0.5,
        'gt_mask': gt
    }

    c4 = measure_C4_pixelwise_hard_oracle(pred_dict)
    c5 = measure_C5_pixelwise_soft_oracle(pred_dict)

    # Hard oracle masks must match exactly
    assert np.array_equal(c4['oracle_mask'], c5['oracle_mask_c5']), \
        f"C4/C5 mask mismatch: {np.sum(c4['oracle_mask'] != c5['oracle_mask_c5'])} pixels differ"

    # Hard Dice should be very close
    assert abs(c4['oracle_dice'] - c5['hard_dice_oracle']) < 1e-6, \
        f"C4 Dice = {c4['oracle_dice']}, C5 hard Dice = {c5['hard_dice_oracle']}"

    print("  ✓ C4/C5 consistency pass")


def run_all_tests():
    """Run all CPU unit tests."""
    print("=" * 60)
    print("DIAGNOSTIC MEASUREMENTS - CPU UNIT TESTS")
    print("=" * 60)

    tests = [
        test_perfect_predictions,
        test_shared_errors,
        test_complementary_errors,
        test_empty_masks,
        test_threshold_ties,
        test_js_divergence_stability,
        test_c4_c5_consistency
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"  ✗ FAILED: {e}")
            failed += 1

    print("=" * 60)
    print(f"RESULTS: {passed} passed, {failed} failed")
    print("=" * 60)

    return failed == 0


if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)
