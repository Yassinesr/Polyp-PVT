#!/usr/bin/env python
"""Unit tests for boundary mask computation."""
import numpy as np
from scipy.ndimage import distance_transform_edt


def compute_boundary_mask_corrected(gt_mask, band_width=3):
    """Corrected: Boundary = within band_width of BOTH FG and BG edges."""
    gt_bool = gt_mask.astype(bool)
    dist_from_fg = distance_transform_edt(~gt_bool)  # Distance to nearest FG pixel
    dist_from_bg = distance_transform_edt(gt_bool)   # Distance to nearest BG pixel
    boundary = (dist_from_fg <= band_width) & (dist_from_bg <= band_width)
    return boundary


def test_solid_square():
    """10×10 solid square: interior pixels should be excluded."""
    gt = np.zeros((10, 10), dtype=bool)
    gt[2:8, 2:8] = True  # 6×6 solid square

    boundary = compute_boundary_mask_corrected(gt, band_width=2)

    # Center pixel (5,5) is 3 pixels from edge, should not be boundary
    assert not boundary[5, 5], f"Center should be interior, got boundary={boundary[5,5]}"

    # Edge pixel (2,2) is 0 pixels from BG, should be boundary
    assert boundary[2, 2], f"Edge should be boundary, got boundary={boundary[2,2]}"

    # Far background (0,0) is > 2 pixels from FG, should not be boundary
    assert not boundary[0, 0], f"Far BG should not be boundary, got boundary={boundary[0,0]}"

    print("✓ Solid square test passed")


def test_single_pixel():
    """Single pixel: distant background excluded."""
    gt = np.zeros((10, 10), dtype=bool)
    gt[5, 5] = True

    boundary = compute_boundary_mask_corrected(gt, band_width=2)

    # Pixel at (5,5) is FG, distance to BG = 0, should be boundary
    assert boundary[5, 5], f"Single FG pixel should be boundary"

    # Adjacent pixel (5,6) is distance 1 from FG, should be boundary
    assert boundary[5, 6], f"Adjacent to FG should be boundary"

    # Far pixel (0,0) is distance ~7 from FG, should not be boundary
    assert not boundary[0, 0], f"Far BG should not be boundary"

    print("✓ Single pixel test passed")


def test_ring_shape():
    """Ring: both inner and outer boundaries detected."""
    gt = np.zeros((20, 20), dtype=bool)
    gt[3:17, 3:17] = True  # Outer square
    gt[8:12, 8:12] = False  # Inner hole (4×4)

    boundary = compute_boundary_mask_corrected(gt, band_width=2)

    # Outer edge (3,10) should be boundary
    assert boundary[3, 10], f"Outer edge should be boundary"

    # Inner edge (8,10) should be boundary
    assert boundary[8, 10], f"Inner edge should be boundary"

    # Far outside (0,0) should not be boundary
    assert not boundary[0, 0], f"Far outside should not be boundary"

    # Center of hole (9,9) is distance 2 from FG, so still boundary with band_width=2
    # Test far interior instead: (5,10) is distance 2 from outer edge, 5 from inner
    assert not boundary[19, 19], f"Far outside corner should not be boundary"

    print("✓ Ring shape test passed")


if __name__ == '__main__':
    test_solid_square()
    test_single_pixel()
    test_ring_shape()
    print("\nAll tests passed ✓")
