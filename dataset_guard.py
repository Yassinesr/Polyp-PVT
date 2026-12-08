"""Dataset policy enforcement for scientific integrity.

Prevents accidental use of test data during development, debugging, and feature work.
Test data should only be used for pre-registered experiments.
"""
import os


class DatasetPolicyViolation(Exception):
    """Raised when test data is accessed without explicit permission."""
    pass


def check_dataset_allowed(path, purpose='development', allow_test_data=False):
    """Check if a dataset path is allowed for the given purpose.

    Args:
        path: Dataset path to check
        purpose: Purpose string (for error messages)
        allow_test_data: If False, raises on TestDataset access

    Returns:
        List of allowed dataset names

    Raises:
        DatasetPolicyViolation: If test data accessed without permission
    """
    # Normalize path
    path = os.path.normpath(path)

    # Check if accessing TestDataset
    if 'TestDataset' in path and not allow_test_data:
        raise DatasetPolicyViolation(
            f"Test data access blocked for {purpose}. "
            "Test splits should only be used for pre-registered experiments. "
            "Use --allow-test-data flag if this is scientifically appropriate."
        )

    # Return allowed datasets based on policy
    if allow_test_data:
        return ['TrainDataset', 'ValidationDataset', 'TestDataset']
    else:
        return ['TrainDataset', 'ValidationDataset']
