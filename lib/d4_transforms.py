"""D4 dihedral group transformations for ELOC.

The D4 group contains 8 unique orientation-preserving transformations:
- Identity (I)
- Rotations: R (90°), R² (180°), R³ (270°)
- Reflections: H (horizontal), HR, HR², HR³

All transformations use exact tensor permutations (torch.rot90, torch.flip).
No interpolation, cropping, or padding required for square inputs.
"""
import torch
import numpy as np


def apply_d4(image, mask, transform_id):
    """Apply D4 transformation to image-mask pair.

    Args:
        image: (C, H, W) tensor
        mask: (1, H, W) or (H, W) tensor
        transform_id: 0-7 (I, R, R², R³, H, HR, HR², HR³)

    Returns:
        Transformed image, mask (same shapes)
    """
    if transform_id == 0:  # Identity
        return image, mask
    elif transform_id == 1:  # R (90° CCW)
        return torch.rot90(image, 1, [1, 2]), torch.rot90(mask, 1, [-2, -1])
    elif transform_id == 2:  # R² (180°)
        return torch.rot90(image, 2, [1, 2]), torch.rot90(mask, 2, [-2, -1])
    elif transform_id == 3:  # R³ (270° CCW = 90° CW)
        return torch.rot90(image, 3, [1, 2]), torch.rot90(mask, 3, [-2, -1])
    elif transform_id == 4:  # H (horizontal flip)
        return torch.flip(image, [2]), torch.flip(mask, [-1])
    elif transform_id == 5:  # HR (H then R)
        img_h, mask_h = torch.flip(image, [2]), torch.flip(mask, [-1])
        return torch.rot90(img_h, 1, [1, 2]), torch.rot90(mask_h, 1, [-2, -1])
    elif transform_id == 6:  # HR² (H then R²)
        img_h, mask_h = torch.flip(image, [2]), torch.flip(mask, [-1])
        return torch.rot90(img_h, 2, [1, 2]), torch.rot90(mask_h, 2, [-2, -1])
    elif transform_id == 7:  # HR³ (H then R³)
        img_h, mask_h = torch.flip(image, [2]), torch.flip(mask, [-1])
        return torch.rot90(img_h, 3, [1, 2]), torch.rot90(mask_h, 3, [-2, -1])
    else:
        raise ValueError(f"transform_id must be 0-7, got {transform_id}")


def inverse_d4(image, mask, transform_id):
    """Apply inverse D4 transformation (undo transform_id)."""
    if transform_id == 0:  # Identity
        return image, mask
    elif transform_id == 1:  # R⁻¹ = R³
        return torch.rot90(image, 3, [1, 2]), torch.rot90(mask, 3, [-2, -1])
    elif transform_id == 2:  # (R²)⁻¹ = R²
        return torch.rot90(image, 2, [1, 2]), torch.rot90(mask, 2, [-2, -1])
    elif transform_id == 3:  # R³⁻¹ = R
        return torch.rot90(image, 1, [1, 2]), torch.rot90(mask, 1, [-2, -1])
    elif transform_id == 4:  # H⁻¹ = H
        return torch.flip(image, [2]), torch.flip(mask, [-1])
    elif transform_id == 5:  # (HR)⁻¹ = R³H = HR³
        img_r3, mask_r3 = torch.rot90(image, 3, [1, 2]), torch.rot90(mask, 3, [-2, -1])
        return torch.flip(img_r3, [2]), torch.flip(mask_r3, [-1])
    elif transform_id == 6:  # (HR²)⁻¹ = R²H = HR²
        img_r2, mask_r2 = torch.rot90(image, 2, [1, 2]), torch.rot90(mask, 2, [-2, -1])
        return torch.flip(img_r2, [2]), torch.flip(mask_r2, [-1])
    elif transform_id == 7:  # (HR³)⁻¹ = RH = HR
        img_r, mask_r = torch.rot90(image, 1, [1, 2]), torch.rot90(mask, 1, [-2, -1])
        return torch.flip(img_r, [2]), torch.flip(mask_r, [-1])
    else:
        raise ValueError(f"transform_id must be 0-7, got {transform_id}")


def sample_d4_candidates(n_candidates, seed, include_identity=True):
    """Sample D4 transformation IDs for candidate selection.

    Args:
        n_candidates: Number of candidates to sample (e.g., 3)
        seed: Random seed for deterministic sampling
        include_identity: If True, always include identity (0)

    Returns:
        List of transform IDs, e.g. [0, 4, 7]
    """
    rng = np.random.RandomState(seed)

    if include_identity:
        # Always include identity, sample n_candidates-1 from {1,2,3,4,5,6,7}
        if n_candidates < 1:
            raise ValueError("n_candidates must be >= 1 when include_identity=True")
        if n_candidates == 1:
            return [0]

        nonidentity = rng.choice(range(1, 8), size=n_candidates-1, replace=False)
        return [0] + nonidentity.tolist()
    else:
        # Sample n_candidates from {0,1,2,3,4,5,6,7}
        return rng.choice(8, size=n_candidates, replace=False).tolist()


def verify_d4_uniqueness():
    """Verify all 8 D4 transformations produce unique results."""
    # Create a simple asymmetric pattern
    image = torch.arange(16, dtype=torch.float32).reshape(1, 4, 4)
    mask = torch.arange(16, dtype=torch.float32).reshape(4, 4)

    transforms = []
    for tid in range(8):
        img_t, mask_t = apply_d4(image, mask, tid)
        transforms.append((img_t.flatten().tolist(), mask_t.flatten().tolist()))

    # Check all are unique
    unique_transforms = set(str(t) for t in transforms)
    if len(unique_transforms) != 8:
        raise AssertionError(f"D4 transformations not unique: got {len(unique_transforms)}/8")

    print("✓ All 8 D4 transformations are unique")


def test_d4_inverse():
    """Test that inverse_d4 correctly undoes apply_d4."""
    image = torch.randn(3, 32, 32)
    mask = torch.randn(32, 32)

    for tid in range(8):
        img_t, mask_t = apply_d4(image, mask, tid)
        img_inv, mask_inv = inverse_d4(img_t, mask_t, tid)

        if not torch.allclose(img_inv, image, atol=1e-6):
            raise AssertionError(f"Inverse failed for transform {tid}")
        if not torch.allclose(mask_inv, mask, atol=1e-6):
            raise AssertionError(f"Mask inverse failed for transform {tid}")

    print("✓ All D4 inverses correct")


if __name__ == '__main__':
    verify_d4_uniqueness()
    test_d4_inverse()
    print("\n✓ D4 transformations verified")
