"""Tests to improve coverage for DeepDiff._diff_dict method"""
import pytest
from deepdiff import DeepDiff


def test_diff_dict_without_ignore_private_variables():
    """Test _diff_dict when ignore_private_variables=False (lines 668-669)"""
    # Create dictionaries with private variables
    dict1 = {'__private': 1, 'public': 2}
    dict2 = {'__private': 1, 'public': 3}

    # Test with ignore_private_variables=False (default behavior)
    diff = DeepDiff(dict1, dict2, ignore_private_variables=False)

    # Should detect changes in public key
    assert 'values_changed' in diff
    assert "root['public']" in diff['values_changed']


def test_diff_dict_max_diffs_during_added_keys():
    """Test _diff_dict returns when max_diffs reached during added keys processing (line 695)"""
    # Create dictionaries with added keys and ensure max_diffs triggers during added keys loop
    # Start with a value change to increment diff count, then added keys
    dict1 = {'x': 1}
    dict2 = {'x': 2, 'a': 1, 'b': 2}

    # Set max_diffs to 1, so after first diff (value change), the next check returns StopIteration
    diff = DeepDiff(dict1, dict2, max_diffs=1)

    # Should stop early when max_diffs is reached
    stats = diff.get_stats()
    assert stats['MAX DIFF LIMIT REACHED'] is True
    # Should have at least one diff reported
    assert 'dictionary_item_added' in diff or 'values_changed' in diff


def test_diff_dict_circular_reference():
    """Test _diff_dict handles circular references in dictionaries (line 729)"""
    # Create dictionaries with circular references
    dict1 = {'a': 1, 'self': None}
    dict1['self'] = dict1  # Circular reference

    dict2 = {'a': 1, 'self': None}
    dict2['self'] = dict2  # Circular reference

    # DeepDiff should handle circular references gracefully
    diff = DeepDiff(dict1, dict2)

    # Should not crash and should report no differences (both have same structure)
    # The circular reference should be detected and skipped
    assert not diff or 'values_changed' not in diff


def test_diff_dict_circular_reference_with_changes():
    """Test _diff_dict detects changes even with circular references"""
    # Create dictionaries with circular references and actual differences
    dict1 = {'a': 1, 'b': 2, 'self': None}
    dict1['self'] = dict1

    dict2 = {'a': 1, 'b': 3, 'self': None}
    dict2['self'] = dict2

    # Should detect the change in 'b' while handling circular reference
    diff = DeepDiff(dict1, dict2)

    assert 'values_changed' in diff
    assert "root['b']" in diff['values_changed']


def test_diff_dict_nested_circular_reference():
    """Test _diff_dict with nested circular references"""
    # Create more complex circular reference scenario
    dict1 = {'level1': {'level2': None}}
    dict1['level1']['level2'] = dict1['level1']  # Nested circular reference

    dict2 = {'level1': {'level2': None}}
    dict2['level1']['level2'] = dict2['level1']

    # Should handle nested circular references
    diff = DeepDiff(dict1, dict2)

    # Both have same circular structure, should be equal
    assert not diff or len(diff) == 0
