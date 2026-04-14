"""Test suite for Delta._do_ignore_order method"""
import pytest
from deepdiff import DeepDiff, Delta


class TestDeltaDoIgnoreOrder:
    """Test Delta._do_ignore_order method"""

    def test_do_ignore_order_with_numpy_array(self):
        """Test _do_ignore_order with numpy ndarray"""
        try:
            import numpy as np
        except ImportError:
            pytest.skip("numpy not available")

        # Create two numpy arrays with different values
        t1 = {"data": np.array([1, 2, 3])}
        t2 = {"data": np.array([1, 2, 3, 4])}

        # Create diff with ignore_order=True and report_repetition=True
        diff = DeepDiff(t1, t2, ignore_order=True, report_repetition=True)
        delta = Delta(diff)

        # Apply delta to t1
        result = delta + t1

        # Verify the result contains the new item
        assert 4 in result["data"]
        assert len(result["data"]) == 4

    def test_do_ignore_order_with_empty_numpy_array(self):
        """Test _do_ignore_order with empty numpy ndarray"""
        try:
            import numpy as np
        except ImportError:
            pytest.skip("numpy not available")

        # Create an empty numpy array and a non-empty one
        t1 = {"data": np.array([])}
        t2 = {"data": np.array([1, 2])}

        # Create diff with ignore_order=True and report_repetition=True
        diff = DeepDiff(t1, t2, ignore_order=True, report_repetition=True)
        delta = Delta(diff)

        # Apply delta to t1
        result = delta + t1

        # Verify the result contains the new items
        assert len(result["data"]) == 2

    def test_do_ignore_order_with_tuple(self):
        """Test _do_ignore_order with tuple objects"""
        # Create two tuples with different values
        t1 = {"data": (1, 2, 3)}
        t2 = {"data": (1, 2, 3, 4)}

        # Create diff with ignore_order=True and report_repetition=True
        diff = DeepDiff(t1, t2, ignore_order=True, report_repetition=True)
        delta = Delta(diff)

        # Apply delta to t1
        result = delta + t1

        # Verify the result is a tuple and contains the new item
        assert isinstance(result["data"], tuple)
        assert 4 in result["data"]
        assert len(result["data"]) == 4

    def test_do_ignore_order_with_tuple_reordering(self):
        """Test _do_ignore_order with tuple that needs reordering"""
        # Create two tuples with reordered values
        t1 = {"data": (5, 1, 2)}
        t2 = {"data": (1, 2, 6)}

        # Create diff with ignore_order=True and report_repetition=True
        diff = DeepDiff(t1, t2, ignore_order=True, report_repetition=True)
        delta = Delta(diff)

        # Apply delta to t1
        result = delta + t1

        # Verify the result is a tuple
        assert isinstance(result["data"], tuple)
        assert 6 in result["data"]

    def test_do_ignore_order_with_mismatched_indexes(self):
        """Test _do_ignore_order when indexes don't match up (error case)"""
        # Create a diff manually with mismatched indexes
        # This simulates a scenario where fixed_indexes has items but there are no old items left
        diff_dict = {
            'iterable_items_added_at_indexes': {
                'root': {
                    10: 'new_item',  # Index 10 is too far for a small list
                    11: 'another_item'
                }
            },
            'iterable_items_removed_at_indexes': {
                'root': {}
            }
        }

        delta = Delta(diff_dict, raise_errors=False)

        # Apply to a small list - this should trigger the error handling
        t1 = [1, 2]

        # This should not raise but log the error
        result = delta + t1

        # The result should contain the new items even though indexes were mismatched
        assert 'new_item' in result
        assert 'another_item' in result

    def test_do_ignore_order_with_mismatched_indexes_raise_errors(self):
        """Test _do_ignore_order when indexes don't match up with raise_errors=True"""
        # Create a diff manually with mismatched indexes
        diff_dict = {
            'iterable_items_added_at_indexes': {
                'root': {
                    10: 'new_item',
                    11: 'another_item'
                }
            },
            'iterable_items_removed_at_indexes': {
                'root': {}
            }
        }

        delta = Delta(diff_dict, raise_errors=True)

        # Apply to a small list - this should trigger the error
        t1 = [1, 2]

        # This should raise an error
        with pytest.raises(ValueError, match='Unable to add the following items'):
            result = delta + t1

    def test_do_ignore_order_complex_reordering(self):
        """Test _do_ignore_order with complex list reordering"""
        # Test the example from the docstring
        t1 = [5, 1, 1, 1, 6]
        t2 = [7, 1, 1, 1, 8]

        # Create diff with ignore_order=True and report_repetition=True
        diff = DeepDiff(t1, t2, ignore_order=True, report_repetition=True)
        delta = Delta(diff)

        # Apply delta to t1
        result = delta + t1

        # Verify the result has the new items
        assert 7 in result
        assert 8 in result
        assert 5 not in result
        assert 6 not in result
