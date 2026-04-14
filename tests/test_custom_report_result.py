"""Tests to improve coverage for DeepDiff.custom_report_result method"""
import pytest
from deepdiff import DeepDiff
from deepdiff.model import DiffLevel, CUSTOM_FIELD


def test_custom_report_result_basic():
    """Test custom_report_result adds level to tree with custom report type"""
    # Create a simple diff instance
    diff = DeepDiff({'a': 1}, {'a': 1})

    # Create a DiffLevel for testing
    level = DiffLevel(t1={'a': 1}, t2={'a': 2}, verbose_level=1)

    # Call custom_report_result
    custom_type = 'custom_change_type'
    extra = {'reason': 'test custom report'}
    diff.custom_report_result(custom_type, level, extra_info=extra)

    # Verify the level was added to tree
    assert custom_type in diff.tree
    assert level in diff.tree[custom_type]

    # Verify report_type was set on level
    assert level.report_type == custom_type

    # Verify extra_info was stored in additional field
    assert CUSTOM_FIELD in level.additional
    assert level.additional[CUSTOM_FIELD] == extra


def test_custom_report_result_without_extra_info():
    """Test custom_report_result works without extra_info parameter"""
    diff = DeepDiff([1, 2, 3], [1, 2, 3])

    level = DiffLevel(t1=[1, 2], t2=[1, 3], verbose_level=1)

    custom_type = 'custom_list_change'
    diff.custom_report_result(custom_type, level)

    # Verify the level was added
    assert level in diff.tree[custom_type]
    assert level.report_type == custom_type

    # Verify extra_info is None when not provided
    assert level.additional[CUSTOM_FIELD] is None


def test_custom_report_result_with_excluded_path():
    """Test custom_report_result skips level when path is excluded"""
    diff = DeepDiff(
        {'a': 1, 'b': 2},
        {'a': 10, 'b': 20},
        exclude_paths=['root']
    )

    # Create a level that should be skipped due to exclude_paths
    level = DiffLevel(t1={'a': 1}, t2={'a': 10}, verbose_level=1)

    custom_type = 'should_be_skipped'
    extra = {'info': 'this should not be added'}
    diff.custom_report_result(custom_type, level, extra_info=extra)

    # Verify the level was NOT added (because _skip_this returned True)
    if custom_type in diff.tree:
        assert level not in diff.tree[custom_type]


def test_custom_report_result_multiple_levels():
    """Test custom_report_result can add multiple levels with same report type"""
    diff = DeepDiff({'x': 1}, {'x': 2})

    level1 = DiffLevel(t1=1, t2=2, verbose_level=1)
    level2 = DiffLevel(t1='a', t2='b', verbose_level=1)
    level3 = DiffLevel(t1=[1], t2=[2], verbose_level=1)

    custom_type = 'batch_custom_changes'

    diff.custom_report_result(custom_type, level1, extra_info={'item': 1})
    diff.custom_report_result(custom_type, level2, extra_info={'item': 2})
    diff.custom_report_result(custom_type, level3, extra_info={'item': 3})

    # All three levels should be in the same report type
    assert len(diff.tree[custom_type]) == 3
    assert level1 in diff.tree[custom_type]
    assert level2 in diff.tree[custom_type]
    assert level3 in diff.tree[custom_type]

    # Each should have its own extra_info
    assert level1.additional[CUSTOM_FIELD] == {'item': 1}
    assert level2.additional[CUSTOM_FIELD] == {'item': 2}
    assert level3.additional[CUSTOM_FIELD] == {'item': 3}
