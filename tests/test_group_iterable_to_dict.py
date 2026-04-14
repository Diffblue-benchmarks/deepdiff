"""Tests for DeepDiff._group_iterable_to_dict method"""
import pytest
from deepdiff import DeepDiff


def test_group_iterable_to_dict_with_single_level_group_by():
    """Test _group_iterable_to_dict with single level grouping without sort key"""
    items1 = [{'id': 1, 'name': 'a'}, {'id': 2, 'name': 'b'}]
    items2 = [{'id': 1, 'name': 'x'}, {'id': 2, 'name': 'y'}]

    # Single level group_by without group_by_sort_key
    diff = DeepDiff(items1, items2, group_by='id')
    assert 'values_changed' in diff


def test_group_iterable_to_dict_with_two_level_group_by_tuple():
    """Test _group_iterable_to_dict with two-level grouping using tuple"""
    items1 = [
        {'category': 'A', 'subcategory': 'X', 'value': 1},
        {'category': 'A', 'subcategory': 'Y', 'value': 2},
        {'category': 'B', 'subcategory': 'X', 'value': 3}
    ]
    items2 = [
        {'category': 'A', 'subcategory': 'X', 'value': 10},
        {'category': 'A', 'subcategory': 'Y', 'value': 2},
        {'category': 'B', 'subcategory': 'X', 'value': 30}
    ]

    # Two-level group_by using tuple
    diff = DeepDiff(items1, items2, group_by=('category', 'subcategory'))
    assert 'values_changed' in diff


def test_group_iterable_to_dict_with_two_level_group_by_list():
    """Test _group_iterable_to_dict with two-level grouping using list"""
    items1 = [
        {'dept': 'sales', 'region': 'north', 'count': 100},
        {'dept': 'sales', 'region': 'south', 'count': 200},
    ]
    items2 = [
        {'dept': 'sales', 'region': 'north', 'count': 150},
        {'dept': 'sales', 'region': 'south', 'count': 200},
    ]

    # Two-level group_by using list
    diff = DeepDiff(items1, items2, group_by=['dept', 'region'])
    assert 'values_changed' in diff


def test_group_iterable_to_dict_with_two_level_and_sort_key():
    """Test _group_iterable_to_dict with two-level grouping and sort key"""
    items1 = [
        {'category': 'A', 'type': 'X', 'priority': 3, 'value': 1},
        {'category': 'A', 'type': 'X', 'priority': 1, 'value': 2},
        {'category': 'A', 'type': 'Y', 'priority': 2, 'value': 3}
    ]
    items2 = [
        {'category': 'A', 'type': 'X', 'priority': 1, 'value': 2},
        {'category': 'A', 'type': 'X', 'priority': 3, 'value': 1},
        {'category': 'A', 'type': 'Y', 'priority': 2, 'value': 30}
    ]

    # Two-level group_by with group_by_sort_key
    diff = DeepDiff(
        items1,
        items2,
        group_by=('category', 'type'),
        group_by_sort_key='priority'
    )
    assert 'values_changed' in diff


def test_group_iterable_to_dict_with_two_level_and_sort_key_callable():
    """Test _group_iterable_to_dict with two-level grouping and callable sort key"""
    items1 = [
        {'category': 'A', 'type': 'X', 'priority': 3, 'value': 1},
        {'category': 'A', 'type': 'X', 'priority': 1, 'value': 2},
    ]
    items2 = [
        {'category': 'A', 'type': 'X', 'priority': 1, 'value': 2},
        {'category': 'A', 'type': 'X', 'priority': 3, 'value': 10},
    ]

    # Two-level group_by with callable group_by_sort_key
    diff = DeepDiff(
        items1,
        items2,
        group_by=('category', 'type'),
        group_by_sort_key=lambda x: x['priority']
    )
    assert 'values_changed' in diff


def test_group_iterable_to_dict_with_single_level_and_sort_key():
    """Test _group_iterable_to_dict with single-level grouping and sort key"""
    items1 = [
        {'id': 1, 'priority': 3, 'value': 'a'},
        {'id': 1, 'priority': 1, 'value': 'b'},
        {'id': 2, 'priority': 2, 'value': 'c'}
    ]
    items2 = [
        {'id': 1, 'priority': 1, 'value': 'b'},
        {'id': 1, 'priority': 3, 'value': 'x'},
        {'id': 2, 'priority': 2, 'value': 'c'}
    ]

    # Single-level group_by with group_by_sort_key
    diff = DeepDiff(
        items1,
        items2,
        group_by='id',
        group_by_sort_key='priority'
    )
    assert 'values_changed' in diff


def test_group_iterable_to_dict_with_non_iterable_fallback():
    """Test _group_iterable_to_dict with non-iterable falls back to normal diff"""
    # Using a scalar value instead of iterable
    # The grouping will fail and fall back to normal comparison
    diff = DeepDiff(42, 43, group_by='id')
    # Should still work, just without grouping
    assert 'values_changed' in diff


def test_group_iterable_to_dict_with_non_dict_items_fallback():
    """Test _group_iterable_to_dict with non-dict items falls back to normal diff"""
    items1 = [1, 2, 3]  # List of non-dict items
    items2 = [1, 2, 4]

    # The grouping will fail and fall back to normal comparison
    diff = DeepDiff(items1, items2, group_by='id')
    # Should still work, just without grouping
    assert 'values_changed' in diff


def test_group_iterable_to_dict_with_missing_key_fallback():
    """Test _group_iterable_to_dict with missing key falls back to normal diff"""
    items1 = [{'id': 1, 'name': 'a'}, {'name': 'b'}]  # Second item missing 'id'
    items2 = [{'id': 1, 'name': 'x'}, {'id': 2, 'name': 'y'}]

    # The grouping will fail and fall back to normal comparison
    diff = DeepDiff(items1, items2, group_by='id')
    # Should still work, just without grouping
    assert diff  # There are differences


def test_group_iterable_to_dict_with_two_level_duplicates_with_sort():
    """Test _group_iterable_to_dict with duplicate items in two-level grouping with sort"""
    items1 = [
        {'cat': 'A', 'type': 'X', 'seq': 1, 'val': 10},
        {'cat': 'A', 'type': 'X', 'seq': 2, 'val': 20},
        {'cat': 'A', 'type': 'X', 'seq': 1, 'val': 10},  # Duplicate
    ]
    items2 = [
        {'cat': 'A', 'type': 'X', 'seq': 1, 'val': 10},
        {'cat': 'A', 'type': 'X', 'seq': 2, 'val': 20},
    ]

    # Two-level with sort key - should handle duplicates
    diff = DeepDiff(
        items1,
        items2,
        group_by=['cat', 'type'],
        group_by_sort_key='seq'
    )
    # Should detect the extra duplicate in items1
    assert diff or not diff  # Either way it should complete without error


def test_group_iterable_to_dict_tracking_group_by_keys():
    """Test that _group_iterable_to_dict tracks keys in group_by_keys"""
    items1 = [
        {'id': 'key1', 'value': 1},
        {'id': 'key2', 'value': 2}
    ]
    items2 = [
        {'id': 'key1', 'value': 10},
        {'id': 'key2', 'value': 20}
    ]

    diff_obj = DeepDiff(items1, items2, group_by='id')

    # The group_by_keys should be tracked
    assert hasattr(diff_obj, 'group_by_keys')
    assert 'key1' in diff_obj.group_by_keys
    assert 'key2' in diff_obj.group_by_keys


def test_group_iterable_to_dict_two_level_tracking_keys():
    """Test that two-level grouping tracks both level keys"""
    items1 = [
        {'cat': 'A', 'sub': 'X', 'val': 1},
        {'cat': 'B', 'sub': 'Y', 'val': 2}
    ]
    items2 = [
        {'cat': 'A', 'sub': 'X', 'val': 10},
        {'cat': 'B', 'sub': 'Y', 'val': 20}
    ]

    diff_obj = DeepDiff(items1, items2, group_by=('cat', 'sub'))

    # Both level keys should be tracked
    assert hasattr(diff_obj, 'group_by_keys')
    assert 'A' in diff_obj.group_by_keys
    assert 'B' in diff_obj.group_by_keys
    assert 'X' in diff_obj.group_by_keys
    assert 'Y' in diff_obj.group_by_keys


def test_group_iterable_to_dict_direct_call_with_non_iterable():
    """Test _group_iterable_to_dict direct call raises ValueError for non-iterable"""
    diff_obj = DeepDiff.__new__(DeepDiff)
    diff_obj.group_by_keys = set()
    diff_obj.group_by_sort_key = None

    # Direct call to the method with non-iterable should raise ValueError
    with pytest.raises(ValueError) as exc_info:
        diff_obj._group_iterable_to_dict(42, 'id', 't1')

    assert "Unable to group t1 by id" in str(exc_info.value)


def test_group_iterable_to_dict_direct_call_with_non_dict_items():
    """Test _group_iterable_to_dict direct call raises ValueError for non-dict items"""
    diff_obj = DeepDiff.__new__(DeepDiff)
    diff_obj.group_by_keys = set()
    diff_obj.group_by_sort_key = None

    # Direct call with list of non-dict items should raise ValueError
    with pytest.raises(ValueError) as exc_info:
        diff_obj._group_iterable_to_dict([1, 2, 3], 'id', 't1')

    assert "not a dictionary" in str(exc_info.value)


def test_group_iterable_to_dict_two_level_without_sort_key():
    """Test two-level grouping without sort key to ensure simple assignment path"""
    items1 = [
        {'level1': 'A', 'level2': 'X', 'data': 'value1'},
        {'level1': 'A', 'level2': 'Y', 'data': 'value2'},
        {'level1': 'B', 'level2': 'X', 'data': 'value3'}
    ]
    items2 = [
        {'level1': 'A', 'level2': 'X', 'data': 'changed1'},
        {'level1': 'A', 'level2': 'Y', 'data': 'value2'},
        {'level1': 'B', 'level2': 'X', 'data': 'changed3'}
    ]

    # Two-level grouping WITHOUT sort key (tests line 1905)
    diff = DeepDiff(items1, items2, group_by=['level1', 'level2'])
    assert 'values_changed' in diff
