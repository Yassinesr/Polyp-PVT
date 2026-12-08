#!/usr/bin/env python
"""Unit tests for dataset policy enforcement."""
import unittest
from dataset_guard import check_dataset_allowed, DatasetPolicyViolation


class TestDatasetGuard(unittest.TestCase):
    """Test dataset access policy enforcement."""

    def test_blocks_test_dataset_in_development(self):
        """Guard should block TestDataset access without flag."""
        with self.assertRaises(DatasetPolicyViolation) as ctx:
            check_dataset_allowed('./dataset/TestDataset/CVC-300/images/',
                                purpose='development',
                                allow_test_data=False)

        self.assertIn('Test data access blocked', str(ctx.exception))
        self.assertIn('--allow-test-data', str(ctx.exception))

    def test_allows_train_dataset(self):
        """Guard should allow TrainDataset in development."""
        allowed = check_dataset_allowed('./dataset/TrainDataset/images/',
                                       purpose='development',
                                       allow_test_data=False)

        self.assertIn('TrainDataset', allowed)
        self.assertIn('ValidationDataset', allowed)
        self.assertNotIn('TestDataset', allowed)

    def test_allows_validation_dataset(self):
        """Guard should allow ValidationDataset in development."""
        allowed = check_dataset_allowed('./dataset/ValidationDataset/images/',
                                       purpose='development',
                                       allow_test_data=False)

        self.assertIn('ValidationDataset', allowed)

    def test_allows_test_with_flag(self):
        """Guard should allow TestDataset when flag is set."""
        allowed = check_dataset_allowed('./dataset/TestDataset/ETIS-LaribPolypDB/masks/',
                                       purpose='experiment',
                                       allow_test_data=True)

        self.assertIn('TestDataset', allowed)

    def test_normalized_paths(self):
        """Guard should handle path variations."""
        # Relative paths with ..
        with self.assertRaises(DatasetPolicyViolation):
            check_dataset_allowed('../dataset/TestDataset/Kvasir/images/',
                                purpose='development',
                                allow_test_data=False)

        # Absolute paths
        with self.assertRaises(DatasetPolicyViolation):
            check_dataset_allowed('/home/user/TestDataset/images/',
                                purpose='development',
                                allow_test_data=False)


if __name__ == '__main__':
    unittest.main()
