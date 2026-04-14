"""Test suite for Delta._do_ignore_order_get_old method"""
import pytest
from deepdiff import Delta


class TestDeltaDoIgnoreOrderGetOld:
    """Test Delta._do_ignore_order_get_old method"""

    def test_do_ignore_order_get_old_with_fixed_indexes_values(self):
        """Test _do_ignore_order_get_old when current_old_obj is in fixed_indexes_values"""
        # Create a Delta instance
        delta = Delta({}, raise_errors=False)

        # Test data
        obj = [1, 2, 3, 4, 5]
        remove_indexes_per_path = {}
        fixed_indexes_values = {2, 4}  # Items at index 1 and 3 should be skipped
        path = "root"

        # Call the method and collect results
        result = list(delta._do_ignore_order_get_old(
            obj, remove_indexes_per_path, fixed_indexes_values, path
        ))

        # Elements 2 and 4 should be skipped because they're in fixed_indexes_values
        assert result == [1, 3, 5]

    def test_do_ignore_order_get_old_with_remove_indexes_matching_values(self):
        """Test _do_ignore_order_get_old when remove_indexes has matching values"""
        # Create a Delta instance
        delta = Delta({}, raise_errors=False)

        # Test data
        obj = [1, 2, 3, 4, 5]
        remove_indexes_per_path = {1: 2, 3: 4}  # Remove item at index 1 (value 2) and index 3 (value 4)
        fixed_indexes_values = set()
        path = "root"

        # Call the method and collect results
        result = list(delta._do_ignore_order_get_old(
            obj, remove_indexes_per_path, fixed_indexes_values, path
        ))

        # Items at indexes 1 and 3 should be removed because values match
        assert result == [1, 3, 5]
        # remove_indexes_per_path should be empty after popping
        assert len(remove_indexes_per_path) == 0

    def test_do_ignore_order_get_old_with_remove_indexes_mismatched_values_no_raise(self):
        """Test _do_ignore_order_get_old when remove_indexes has mismatched values (log mode)"""
        # Create a Delta instance with raise_errors=False (will log instead)
        delta = Delta({}, raise_errors=False, log_errors=True)

        # Test data
        obj = [1, 2, 3, 4, 5]
        remove_indexes_per_path = {1: 999}  # Expect 999 at index 1, but actual value is 2
        fixed_indexes_values = set()
        path = "root"

        # Call the method and collect results
        # This should log an error but continue yielding items
        result = list(delta._do_ignore_order_get_old(
            obj, remove_indexes_per_path, fixed_indexes_values, path
        ))

        # Even with mismatched value, we continue and yield item at index 1
        assert 2 in result
        assert len(result) == 5

    def test_do_ignore_order_get_old_with_remove_indexes_mismatched_values_raise(self):
        """Test _do_ignore_order_get_old when remove_indexes has mismatched values (raise mode)"""
        from deepdiff.delta import DeltaError

        # Create a Delta instance with raise_errors=True
        delta = Delta({}, raise_errors=True)

        # Test data
        obj = [1, 2, 3, 4, 5]
        remove_indexes_per_path = {1: 999}  # Expect 999 at index 1, but actual value is 2
        fixed_indexes_values = set()
        path = "root"

        # Call the method - should raise DeltaError due to mismatch
        generator = delta._do_ignore_order_get_old(
            obj, remove_indexes_per_path, fixed_indexes_values, path
        )

        # Consume the generator until it hits the error
        with pytest.raises(DeltaError, match="Failed to remove index"):
            list(generator)

    def test_do_ignore_order_get_old_combined_fixed_and_remove(self):
        """Test _do_ignore_order_get_old with both fixed_indexes_values and remove_indexes"""
        # Create a Delta instance
        delta = Delta({}, raise_errors=False)

        # Test data
        obj = [1, 2, 3, 4, 5, 6]
        remove_indexes_per_path = {1: 2, 4: 5}  # Remove items at indexes 1 and 4
        fixed_indexes_values = {4, 6}  # Skip items with values 4 and 6
        path = "root"

        # Call the method and collect results
        result = list(delta._do_ignore_order_get_old(
            obj, remove_indexes_per_path, fixed_indexes_values, path
        ))

        # Item at index 0 (value 1): yielded
        # Item at index 1 (value 2): removed (in remove_indexes with matching value)
        # Item at index 2 (value 3): yielded
        # Item at index 3 (value 4): skipped (in fixed_indexes_values)
        # Item at index 4 (value 5): removed (in remove_indexes with matching value)
        # Item at index 5 (value 6): skipped (in fixed_indexes_values)
        assert result == [1, 3]

    def test_do_ignore_order_get_old_empty_obj(self):
        """Test _do_ignore_order_get_old with empty object"""
        # Create a Delta instance
        delta = Delta({}, raise_errors=False)

        # Test data
        obj = []
        remove_indexes_per_path = {}
        fixed_indexes_values = set()
        path = "root"

        # Call the method and collect results
        result = list(delta._do_ignore_order_get_old(
            obj, remove_indexes_per_path, fixed_indexes_values, path
        ))

        # Should yield nothing for empty object
        assert result == []

    def test_do_ignore_order_get_old_all_items_fixed(self):
        """Test _do_ignore_order_get_old when all items are in fixed_indexes_values"""
        # Create a Delta instance
        delta = Delta({}, raise_errors=False)

        # Test data
        obj = [1, 2, 3]
        remove_indexes_per_path = {}
        fixed_indexes_values = {1, 2, 3}  # All items are fixed
        path = "root"

        # Call the method and collect results
        result = list(delta._do_ignore_order_get_old(
            obj, remove_indexes_per_path, fixed_indexes_values, path
        ))

        # All items should be skipped
        assert result == []

    def test_do_ignore_order_get_old_all_items_removed(self):
        """Test _do_ignore_order_get_old when all items should be removed"""
        # Create a Delta instance
        delta = Delta({}, raise_errors=False)

        # Test data
        obj = [10, 20, 30]
        remove_indexes_per_path = {0: 10, 1: 20, 2: 30}  # Remove all items
        fixed_indexes_values = set()
        path = "root"

        # Call the method and collect results
        result = list(delta._do_ignore_order_get_old(
            obj, remove_indexes_per_path, fixed_indexes_values, path
        ))

        # All items should be removed
        assert result == []
        # All indexes should be popped
        assert len(remove_indexes_per_path) == 0
