"""Tests for DeepDiff._create_hashtable method"""
import pytest
from unittest.mock import Mock, patch, MagicMock
from deepdiff import DeepDiff
from deepdiff.operator import BaseOperator
from deepdiff.deephash import DeepHash


def test_create_hashtable_unicode_decode_error():
    """Test _create_hashtable when UnicodeDecodeError is raised during hashing (lines 1161-1163)"""
    # Create bytes with invalid UTF-8 encoding that will trigger UnicodeDecodeError
    # when DeepHash tries to hash them
    invalid_bytes = b'\xff\xfe\x00\x00'  # Invalid UTF-8

    # Create lists with invalid bytes
    t1 = [invalid_bytes]
    t2 = []

    # DeepHash should raise UnicodeDecodeError with our custom error message
    with pytest.raises(UnicodeDecodeError) as exc_info:
        DeepDiff(t1, t2, ignore_order=True)

    # Verify the error reason was updated with path information
    assert "Can not produce a hash for" in str(exc_info.value.reason)


def test_create_hashtable_not_implemented_error():
    """Test _create_hashtable when NotImplementedError is raised during hashing (lines 1164-1165)"""
    # Create a custom operator that doesn't implement normalize_value_for_hashing
    class IncompleteOperator(BaseOperator):
        """Custom operator without normalize_value_for_hashing method"""
        pass

    # Try to use this operator with ignore_order=True
    # This should trigger NotImplementedError because the operator needs
    # normalize_value_for_hashing to work with ignore_order
    operator = IncompleteOperator(types=[str])

    with pytest.raises(NotImplementedError) as exc_info:
        DeepDiff(
            ['test1', 'test2'],
            ['test2', 'test3'],
            ignore_order=True,
            custom_operators=[operator]
        )

    # Verify the error message mentions the missing method
    assert "normalize_value_for_hashing" in str(exc_info.value)


def test_create_hashtable_key_error_handling():
    """Test _create_hashtable handles KeyError when item not in deep_hash (lines 1173-1174)"""
    # Mock DeepHash to return a hash object that raises KeyError for certain items
    with patch('deepdiff.diff.DeepHash') as mock_deephash_class:
        # Create a mock hash object that raises KeyError when accessing some items
        mock_hash_instance = MagicMock()

        # Make the mock instance raise KeyError for item access
        def getitem_side_effect(key):
            # Simulate KeyError for specific items
            raise KeyError(f"Item not found: {key}")

        mock_hash_instance.__getitem__.side_effect = getitem_side_effect
        mock_deephash_class.return_value = mock_hash_instance

        # Create a simple diff with ignore_order to trigger _create_hashtable
        t1 = [1, 2, 3]
        t2 = [2, 3, 4]

        # The KeyError should be caught and passed (lines 1173-1174)
        # The diff should complete without raising an exception
        diff = DeepDiff(t1, t2, ignore_order=True)

        # Verify DeepHash was called (hashtable creation was attempted)
        assert mock_deephash_class.called


def test_create_hashtable_unicode_error_with_path_context():
    """Test that UnicodeDecodeError includes path context in error message (line 1162)"""
    # Create a list with invalid bytes at a specific index
    invalid_bytes = b'\x80\x81\x82\x83'  # Invalid UTF-8 sequence

    t1 = ['valid', invalid_bytes, 'another']
    t2 = []

    with pytest.raises(UnicodeDecodeError) as exc_info:
        DeepDiff(t1, t2, ignore_order=True)

    # The error message should include the path (root[1] for second item)
    error_reason = str(exc_info.value.reason)
    assert "Can not produce a hash for root" in error_reason


def test_create_hashtable_not_implemented_reraise():
    """Test that NotImplementedError is re-raised without modification (line 1165)"""
    # Create a custom operator that raises NotImplementedError
    class BrokenOperator(BaseOperator):
        """Operator that explicitly raises NotImplementedError"""
        pass

    operator = BrokenOperator(types=[dict])

    # Use with dictionaries to trigger the operator
    with pytest.raises(NotImplementedError):
        DeepDiff(
            [{'a': 1}, {'b': 2}],
            [{'b': 2}, {'c': 3}],
            ignore_order=True,
            custom_operators=[operator]
        )


def test_create_hashtable_keyerror_silent_pass():
    """Test that KeyError in deep_hash[item] is silently handled (lines 1173-1174)"""
    # This test verifies that when DeepHash returns a result but accessing
    # the item with deep_hash[item] raises KeyError, it's silently caught

    with patch('deepdiff.diff.DeepHash') as mock_deephash_class:
        # Create instances for each DeepHash call
        call_count = [0]

        def deephash_side_effect(*args, **kwargs):
            call_count[0] += 1
            mock_instance = MagicMock()

            # For the first few calls (hashing items), raise KeyError on access
            if call_count[0] <= 3:
                mock_instance.__getitem__.side_effect = KeyError("Not found")
            else:
                # For later calls (like hashing the iterable itself), return valid hash
                mock_instance.__getitem__.return_value = "somehash"

            return mock_instance

        mock_deephash_class.side_effect = deephash_side_effect

        # Run diff - should not raise despite KeyError
        t1 = [1, 2, 3]
        t2 = [4, 5, 6]

        # Should complete without error (KeyError is caught and passed)
        try:
            diff = DeepDiff(t1, t2, ignore_order=True)
            # If we get here, the test passed - KeyError was silently handled
            assert True
        except KeyError:
            pytest.fail("KeyError was not properly handled in _create_hashtable")


def test_create_hashtable_successful_hash_creation():
    """Test successful hashtable creation path (covered lines)"""
    # Test the normal successful path to ensure covered lines work correctly
    t1 = [1, 2, 3, 4, 5]
    t2 = [2, 3, 4, 5, 6]

    # Create diff with ignore_order to trigger hashtable creation
    diff = DeepDiff(t1, t2, ignore_order=True)

    # Should detect changes (could be values_changed or item removed/added)
    assert diff  # There should be differences detected


def test_create_hashtable_with_complex_objects():
    """Test hashtable creation with complex nested objects"""
    # Test with nested structures to ensure hashtable handles them
    t1 = [{'name': 'Alice', 'data': [1, 2, 3]}, {'name': 'Bob', 'data': [4, 5, 6]}]
    t2 = [{'name': 'Bob', 'data': [4, 5, 6]}, {'name': 'Charlie', 'data': [7, 8, 9]}]

    diff = DeepDiff(t1, t2, ignore_order=True)

    # Should detect changes
    assert diff
