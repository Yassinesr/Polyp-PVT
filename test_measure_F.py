#!/usr/bin/env python
"""CPU unit tests for Measurement F."""
import numpy as np
import sys

sys.path.insert(0, '.')
from measure_F import (
    measure_F1_supervised_loss_per_image,
    measure_F2_disagreement_metrics,
    measure_F3_segmentation_errors,
    compute_correlations
)


def test_F1_supervised_loss():
    """Test supervised loss computation."""
    # Perfect prediction
    prob = np.ones((10, 10), dtype=np.float32) * 0.9
    gt = np.ones((10, 10), dtype=np.float32)
    
    pred_dict = {'prob_I': prob, 'gt_mask': gt}
    result = measure_F1_supervised_loss_per_image(pred_dict)
    
    assert 'bce' in result
    assert 'dice_loss' in result
    assert 'structure_loss' in result
    assert result['bce'] < 0.2  # Should be low for good prediction
    print("✓ F1 supervised loss computation")


def test_F2_disagreement():
    """Test disagreement metrics."""
    # Identical views = zero disagreement
    prob_I = np.random.rand(10, 10).astype(np.float32)
    prob_H = prob_I.copy()
    prob_V = prob_I.copy()
    
    pred_dict = {
        'prob_I': prob_I,
        'prob_H': prob_H,
        'prob_V': prob_V,
        'mask_I': prob_I > 0.5,
        'mask_H': prob_H > 0.5,
        'mask_V': prob_V > 0.5
    }
    
    result = measure_F2_disagreement_metrics(pred_dict)
    
    assert result['mae_H'] < 1e-6
    assert result['mae_V'] < 1e-6
    assert result['gap_H'] < 1e-6
    assert result['gap_V'] < 1e-6
    print("✓ F2 disagreement metrics")


def test_F3_error_counts():
    """Test error counting."""
    # Known errors
    mask_I = np.array([[1, 1, 0], [1, 0, 0]], dtype=bool)
    gt = np.array([[1, 0, 0], [1, 1, 0]], dtype=bool)
    
    pred_dict = {'mask_I': mask_I, 'gt_mask': gt}
    result = measure_F3_segmentation_errors(pred_dict)
    
    assert result['fn'] == 1  # One false negative
    assert result['fp'] == 1  # One false positive
    assert result['total_error'] == 2
    print("✓ F3 error counting")


def test_correlations():
    """Test correlation computation."""
    # Create synthetic data with known correlation
    image_data = []
    for i in range(50):
        bce = i * 0.01
        structure_loss = bce + np.random.randn() * 0.001
        mae_mean = bce * 0.5 + np.random.randn() * 0.01  # Correlated with BCE
        
        image_data.append({
            'bce': bce,
            'dice_loss': bce * 0.9,
            'structure_loss': structure_loss,
            'mae_mean': mae_mean,
            'gap_mean': mae_mean * 0.8,
            'total_error': int(bce * 1000),
            'fn': int(bce * 500),
            'fp': int(bce * 500)
        })
    
    result = compute_correlations(image_data)
    
    assert 'correlation_disagreement_vs_loss' in result
    assert 'redundancy_analysis' in result
    assert 'partial_correlation' in result
    
    # MAE should be correlated with structure loss
    r = result['correlation_disagreement_vs_loss']['mae_vs_structure_loss']['r']
    assert r is not None and r > 0.5
    
    # R² should be computed
    r2 = result['redundancy_analysis']['r2_mae_explained_by_structure']
    assert r2 is not None and 0 <= r2 <= 1
    
    print("✓ Correlation analysis")


if __name__ == '__main__':
    test_F1_supervised_loss()
    test_F2_disagreement()
    test_F3_error_counts()
    test_correlations()
    print("\nAll Measurement F tests passed!")
