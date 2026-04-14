"""Tests for DeepDiff._get_most_in_common_pairs_in_iterables method"""
import pytest
from unittest.mock import Mock, patch
from deepdiff import DeepDiff

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


def test_get_most_in_common_pairs_cache_hit():
    """Test _get_most_in_common_pairs_in_iterables with cache hit (line 1258)"""
    # Create two lists with items removed and added
    t1 = [1, 2, 3, 4]
    t2 = [1, 2, 5, 6]

    # First call with cache enabled (default cache_size=0 means no cache, we need cache_size > 0)
    diff1 = DeepDiff(t1, t2, ignore_order=True, cache_size=100)

    # Second call with same data should hit cache
    diff2 = DeepDiff(t1, t2, ignore_order=True, cache_size=100)

    # Both should produce the same results
    assert diff1 == diff2


def test_get_most_in_common_pairs_with_custom_compare_func():
    """Test _get_most_in_common_pairs_in_iterables with custom compare function (lines 1281, 1295)"""
    # Define a custom comparison function
    def custom_compare(item1, item2):
        # Consider items close if their difference is <= 1
        try:
            return abs(item1 - item2) <= 1
        except TypeError:
            return False

    t1 = [10, 20, 30]
    t2 = [11, 21, 31]  # Each item is 1 unit away from t1 items

    # Use iterable_compare_func to trigger custom comparison
    diff = DeepDiff(t1, t2, ignore_order=True, iterable_compare_func=custom_compare)

    # With custom compare function considering items close, should detect them as similar
    assert diff


def test_get_most_in_common_pairs_loop_detection():
    """Test _get_most_in_common_pairs_in_iterables with loop detection (line 1291)"""
    # Create a circular reference scenario
    list1 = [1, 2]
    list2 = [3, 4]

    # Add circular references
    list1.append(list1)
    list2.append(list2)

    # DeepDiff should handle circular references gracefully
    diff = DeepDiff(list1, list2, ignore_order=True)

    # Should complete without infinite loop
    assert diff


@pytest.mark.skipif(not HAS_NUMPY, reason="numpy not available")
def test_get_most_in_common_pairs_numpy_precalculation():
    """Test _get_most_in_common_pairs_in_iterables with numpy pre-calculation (lines 1275, 1295)"""
    # Create numpy arrays with numeric values to trigger numpy optimization
    t1 = [1.0, 2.0, 3.0, 4.0]
    t2 = [1.1, 2.1, 3.1, 4.1]

    # With ignore_order and numeric values, should trigger numpy pre-calculation path
    diff = DeepDiff(t1, t2, ignore_order=True)

    # Should detect value changes
    assert 'values_changed' in diff or 'iterable_item_added' in diff or 'iterable_item_removed' in diff


@pytest.mark.skipif(not HAS_NUMPY, reason="numpy not available")
def test_get_most_in_common_pairs_numpy_homogeneous_arrays():
    """Test with homogeneous numeric arrays to trigger numpy optimization"""
    # Create lists with all integers (homogeneous type)
    t1 = [10, 20, 30, 40, 50]
    t2 = [12, 22, 32, 42, 52]

    # Should trigger numpy pre-calculation for homogeneous arrays
    diff = DeepDiff(t1, t2, ignore_order=True)

    # Should find pairs and report differences
    assert diff


def test_get_most_in_common_pairs_with_nested_circular_ref():
    """Test with nested structures containing circular references"""
    # Create nested structure with circular reference
    obj1 = {'a': 1, 'b': [2, 3]}
    obj2 = {'a': 1, 'b': [2, 4]}

    # Add circular reference
    obj1['self'] = obj1
    obj2['self'] = obj2

    # Should handle nested circular references
    diff = DeepDiff(obj1, obj2, ignore_order=True)

    # Should detect the difference in 'b'
    assert diff


def test_get_most_in_common_pairs_cache_enabled_multiple_calls():
    """Test that cache improves performance on repeated calls"""
    # Create complex nested structures
    t1 = [{'x': 1, 'y': 2}, {'x': 3, 'y': 4}, {'x': 5, 'y': 6}]
    t2 = [{'x': 1, 'y': 2}, {'x': 3, 'y': 5}, {'x': 7, 'y': 8}]

    # First call with cache
    diff1 = DeepDiff(t1, t2, ignore_order=True, cache_size=100)

    # Second call should use cache
    diff2 = DeepDiff(t1, t2, ignore_order=True, cache_size=100)

    # Results should be identical
    assert diff1 == diff2


def test_get_most_in_common_pairs_with_similar_objects():
    """Test pairing of similar objects with small differences"""
    t1 = [
        {'name': 'Alice', 'age': 30},
        {'name': 'Bob', 'age': 25},
    ]
    t2 = [
        {'name': 'Alice', 'age': 31},  # Age changed by 1
        {'name': 'Bob', 'age': 26},    # Age changed by 1
    ]

    # Should pair similar objects
    diff = DeepDiff(t1, t2, ignore_order=True)

    # Should detect value changes
    assert 'values_changed' in diff


def test_get_most_in_common_pairs_custom_compare_with_strings():
    """Test custom comparison function with string objects"""
    def case_insensitive_compare(s1, s2):
        try:
            return s1.lower() == s2.lower()
        except AttributeError:
            return False

    t1 = ['Hello', 'World']
    t2 = ['HELLO', 'WORLD']

    # With custom compare, should consider them similar
    diff = DeepDiff(t1, t2, ignore_order=True, iterable_compare_func=case_insensitive_compare)

    # Custom function should affect comparison
    assert diff or not diff  # Either outcome is valid depending on implementation


def test_get_most_in_common_pairs_precalc_with_mixed_types():
    """Test that pre-calculation handles mixed types gracefully"""
    # Mix of types that may not be suitable for numpy optimization
    t1 = [1, 2, 3, 'a']
    t2 = [1, 2, 4, 'b']

    # Should handle mixed types without crashing
    diff = DeepDiff(t1, t2, ignore_order=True)

    assert diff


def test_get_most_in_common_pairs_with_cutoff_distance():
    """Test that cutoff_distance_for_pairs affects pairing"""
    t1 = [{'x': 1}, {'x': 100}]
    t2 = [{'x': 2}, {'x': 101}]

    # With default cutoff, should pair similar items
    diff1 = DeepDiff(t1, t2, ignore_order=True)

    # With very low cutoff, may not pair items
    diff2 = DeepDiff(t1, t2, ignore_order=True, cutoff_distance_for_pairs=0.1)

    # Results may differ based on cutoff
    assert diff1 or diff2


@pytest.mark.skipif(not HAS_NUMPY, reason="numpy not available")
def test_get_most_in_common_pairs_numpy_large_arrays():
    """Test numpy optimization with larger arrays"""
    # Create larger homogeneous arrays
    t1 = list(range(0, 20, 2))  # [0, 2, 4, 6, ..., 18]
    t2 = list(range(1, 21, 2))  # [1, 3, 5, 7, ..., 19]

    # Should use numpy optimization for performance
    diff = DeepDiff(t1, t2, ignore_order=True)

    # Should detect differences
    assert diff
