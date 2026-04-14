"""Tests to improve coverage for deepdiff/diff.py DeepDiff.__init__"""
import pytest
from deepdiff import DeepDiff


def test_deepdiff_init_with_group_by_t1_success_t2_keyerror():
    """Test DeepDiff.__init__ when group_by succeeds for t1 but fails for t2 with KeyError"""
    # t1 has items with 'id' key that can be grouped
    t1 = [{'id': 1, 'name': 'Alice'}, {'id': 2, 'name': 'Bob'}]
    # t2 has items missing the 'id' key
    t2 = [{'name': 'Charlie'}, {'name': 'Dave'}]

    # When t1 grouping succeeds but t2 fails, should fall back to not grouping
    diff = DeepDiff(t1, t2, group_by='id')

    # Should not crash and should detect differences
    assert diff


def test_deepdiff_init_with_group_by_t1_success_t2_valueerror():
    """Test DeepDiff.__init__ when group_by succeeds for t1 but fails for t2 with ValueError"""
    # t1 is an iterable that can be grouped
    t1 = [{'id': 1, 'name': 'Alice'}, {'id': 2, 'name': 'Bob'}]
    # t2 is not an iterable of mappings (it's a plain list)
    t2 = [1, 2, 3]

    # When t1 grouping succeeds but t2 fails (not mappings), should fall back to not grouping
    diff = DeepDiff(t1, t2, group_by='id')

    # Should not crash and should detect differences
    assert diff


def test_deepdiff_init_with_colored_view():
    """Test DeepDiff.__init__ with view='colored' to trigger ColoredView handling"""
    t1 = {'a': 1, 'b': 2}
    t2 = {'a': 2, 'b': 3}

    diff = DeepDiff(t1, t2, view='colored')

    # Should have the ColoredView stored
    assert hasattr(diff, '_colored_view')
    assert diff._colored_view is not None
    # Should also have the tree data
    assert 'values_changed' in diff


def test_deepdiff_init_with_colored_compact_view():
    """Test DeepDiff.__init__ with view='colored_compact' to trigger ColoredView handling"""
    t1 = {'a': 1, 'b': {'c': 3}}
    t2 = {'a': 2, 'b': {'c': 4}}

    diff = DeepDiff(t1, t2, view='colored_compact')

    # Should have the ColoredView stored
    assert hasattr(diff, '_colored_view')
    assert diff._colored_view is not None
    # Should also have the tree data
    assert 'values_changed' in diff
