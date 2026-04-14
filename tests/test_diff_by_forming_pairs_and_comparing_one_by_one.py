"""Tests to improve coverage for DeepDiff._diff_by_forming_pairs_and_comparing_one_by_one"""
import pytest
from deepdiff import DeepDiff


def test_iterable_item_moved_with_iterable_compare_func():
    """Test item moved detection with iterable_compare_func (lines 979-986, 988-991)"""
    # Define a custom compare function
    def compare_func(item1, item2, level):
        # Compare by id field if both are dicts with id
        if isinstance(item1, dict) and isinstance(item2, dict):
            if 'id' in item1 and 'id' in item2:
                return item1['id'] == item2['id']
        return item1 == item2

    # Items with same id but reordered
    t1 = [
        {'id': 1, 'value': 'a'},
        {'id': 2, 'value': 'b'},
        {'id': 3, 'value': 'c'}
    ]
    t2 = [
        {'id': 2, 'value': 'b'},
        {'id': 3, 'value': 'c'},
        {'id': 1, 'value': 'a'}
    ]

    # With verbose_level=2 to see iterable_item_moved
    diff = DeepDiff(t1, t2, iterable_compare_func=compare_func, verbose_level=2)

    # Should report items moved
    assert 'iterable_item_moved' in diff


def test_iterable_item_moved_without_iterable_compare_func():
    """Test item moved detection without iterable_compare_func (lines 979-986, 994)"""
    # Simple equal items at different positions
    t1 = ['a', 'b', 'c']
    t2 = ['b', 'a', 'c']

    # Without iterable_compare_func, use zip_ordered_iterables to force the pairing method
    diff = DeepDiff(t1, t2, zip_ordered_iterables=True, verbose_level=2)

    # Should detect changes (values_changed or iterable_item_moved)
    assert diff  # Should have some difference reported


def test_circular_reference_in_iterable_comparison():
    """Test circular reference detection in iterables (line 998)"""
    # Create a list with circular reference
    list1 = [1, 2]
    list1.append(list1)  # Circular reference

    list2 = [1, 2]
    list2.append(list2)  # Circular reference

    # DeepDiff should handle circular references
    diff = DeepDiff(list1, list2, zip_ordered_iterables=True)

    # Should not raise recursion error
    assert isinstance(diff, DeepDiff)


def test_iterable_item_moved_with_nested_objects():
    """Test item moved with nested objects and custom compare function"""
    def compare_by_id(item1, item2, level):
        """Compare objects by their 'id' field"""
        if isinstance(item1, dict) and isinstance(item2, dict):
            return item1.get('id') == item2.get('id')
        return item1 == item2

    t1 = [
        {'id': 'a', 'data': {'x': 1}},
        {'id': 'b', 'data': {'x': 2}},
        {'id': 'c', 'data': {'x': 3}}
    ]

    t2 = [
        {'id': 'c', 'data': {'x': 3}},
        {'id': 'a', 'data': {'x': 1}},
        {'id': 'b', 'data': {'x': 2}}
    ]

    diff = DeepDiff(
        t1, t2,
        iterable_compare_func=compare_by_id,
        verbose_level=2
    )

    # Should detect items moved
    assert 'iterable_item_moved' in diff
    # Items were reordered so should show movement
    moved = diff.get('iterable_item_moved', {})
    assert len(moved) > 0


def test_item_moved_equal_items_different_positions():
    """Test when equal items are at different positions (lines 979-986, 994)"""
    # List with duplicate values at different positions
    t1 = [1, 2, 3, 4]
    t2 = [2, 1, 4, 3]

    # Force sequential comparison
    diff = DeepDiff(t1, t2, zip_ordered_iterables=True, verbose_level=2)

    # Should show some differences
    assert diff
