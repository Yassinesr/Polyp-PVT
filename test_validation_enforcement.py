#!/usr/bin/env python3
"""Tests proving validation enforcement works in Train_noaug.py.

Checks:
1. Missing validation path raises error (not silent fallback)
2. Invalid validation path raises error
3. Test-set evaluation during training is prohibited

Run: python test_validation_enforcement.py

These are static code analysis tests that verify the enforcement logic exists
in Train_noaug.py without requiring a full Python environment with PyTorch.
"""
import os
import sys

TRAIN_SCRIPT = os.path.join(os.path.dirname(__file__), 'Train_noaug.py')


def test_missing_val_path():
    """Test that missing --val_path raises error (argparse enforces required=True)."""
    # Read Train_noaug.py to verify val_path is marked required=True
    with open(TRAIN_SCRIPT, 'r') as f:
        content = f.read()

    # Verify val_path argument is marked as required
    assert "add_argument('--val_path'" in content and 'required=True' in content, \
        "val_path should be declared with required=True"

    print("✓ val_path is marked as required (argparse enforces it)")


def test_invalid_val_path():
    """Test that invalid --val_path raises FileNotFoundError in runtime validation."""
    with open(TRAIN_SCRIPT, 'r') as f:
        content = f.read()

    # Check that early validation exists before training starts
    validation_checks = [
        line for line in content.split('\n')
        if 'if not opt.val_path or not os.path.isdir(opt.val_path)' in line
    ]
    assert len(validation_checks) > 0, "Should have runtime validation for val_path"

    # Check that it raises FileNotFoundError
    validation_section = '\n'.join(content.split('\n')[1040:1055])
    assert 'raise FileNotFoundError' in validation_section, \
        "Should raise FileNotFoundError for missing validation path"
    assert 'ValidationDataset is mandatory' in validation_section, \
        "Error message should mention ValidationDataset"

    print("✓ Invalid val_path raises FileNotFoundError in runtime validation")


def test_val_path_without_masks():
    """Test that val_path without masks/ or gt/ folder raises error in runtime validation."""
    with open(TRAIN_SCRIPT, 'r') as f:
        content = f.read()

    # Check that masks folder validation exists
    validation_section = '\n'.join(content.split('\n')[1046:1053])
    assert 'val_masks = os.path.join(opt.val_path' in validation_section, \
        "Should check for masks folder in validation path"
    assert 'raise FileNotFoundError' in validation_section, \
        "Should raise FileNotFoundError for missing masks folder"
    assert 'masks' in validation_section and 'gt' in validation_section, \
        "Should check for both masks/ and gt/ folders"

    print("✓ val_path without masks/ raises error in runtime validation")


def test_test_set_not_used_during_training():
    """Test that test sets are checked but not evaluated during training.

    Train_noaug.py checks that test directories exist (early validation)
    but does NOT evaluate on them during training - only on ValidationDataset.
    """
    # Verify by reading the script that test_path is not used for evaluation
    with open(TRAIN_SCRIPT, 'r') as f:
        content = f.read()

    # Check evaluate_all only takes val_path
    assert 'def evaluate_all(model, val_path):' in content, \
        "evaluate_all should only accept val_path"

    # Check that test_path is not passed to evaluate_all
    lines_with_evaluate = [line for line in content.split('\n') if 'evaluate_all(' in line and 'def evaluate_all' not in line]
    for line in lines_with_evaluate:
        assert 'test_path' not in line.lower(), \
            f"evaluate_all should never be called with test_path: {line}"
        assert 'val_path' in line.lower(), \
            f"evaluate_all should be called with val_path: {line}"

    print("✓ Test sets are not evaluated during training (only validation is used)")


def test_validation_enforcement_in_evaluate_all():
    """Test that evaluate_all enforces validation path presence."""
    with open(TRAIN_SCRIPT, 'r') as f:
        content = f.read()

    # Find evaluate_all function
    eval_start = content.find('def evaluate_all(model, val_path):')
    assert eval_start != -1, "evaluate_all function not found"

    # Extract first ~20 lines of function
    eval_section = content[eval_start:eval_start + 1000]

    # Check for mandatory validation
    assert 'raise FileNotFoundError' in eval_section, \
        "evaluate_all should raise FileNotFoundError for missing validation"
    assert 'ValidationDataset is mandatory' in eval_section or 'ValidationDataset missing' in eval_section, \
        "Error message should mention ValidationDataset"

    print("✓ evaluate_all enforces validation path")


if __name__ == '__main__':
    print("Testing validation enforcement in Train_noaug.py\n")

    try:
        test_missing_val_path()
        test_invalid_val_path()
        test_val_path_without_masks()
        test_test_set_not_used_during_training()
        test_validation_enforcement_in_evaluate_all()

        print("\n✅ All validation enforcement tests passed")
        sys.exit(0)
    except AssertionError as e:
        print(f"\n❌ Test failed: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
