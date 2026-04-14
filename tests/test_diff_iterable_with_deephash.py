"""Tests for DeepDiff._diff_iterable_with_deephash method"""
import pytest
from unittest.mock import Mock, patch
from deepdiff import DeepDiff
from deepdiff.diff import PASSES_COUNT, MAX_PASS_LIMIT_REACHED


def test_diff_iterable_with_deephash_max_passes_reached():
    """Test _diff_iterable_with_deephash when max_passes limit is reached (lines 1363-1366)"""
    # Create two lists with some overlap to ensure get_pairs=True
    # We need the ratio (hashes_added + hashes_removed) / (total) <= 0.7
    t1 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    t2 = [1, 2, 3, 4, 5, 6, 7, 8, 11, 12]  # Only 2 differences

    # Create a DeepDiff with max_passes set to 0 to trigger the limit
    # The PASSES_COUNT starts at 0, so with max_passes=0, it will hit the limit
    diff = DeepDiff(t1, t2, ignore_order=True, max_passes=0)

    # Check that MAX_PASS_LIMIT_REACHED was set
    stats = diff.get_stats()
    assert stats.get(MAX_PASS_LIMIT_REACHED, False) is True


def test_diff_iterable_with_deephash_report_repetition_added():
    """Test _diff_iterable_with_deephash with report_repetition and items added (lines 1395-1419)"""
    # Create lists where items are added
    t1 = [1, 2, 3]
    t2 = [1, 2, 3, 4, 4, 5]  # 4 appears twice, 5 appears once

    # Use report_repetition=True and ignore_order=True
    diff = DeepDiff(t1, t2, ignore_order=True, report_repetition=True)

    # Should report items added with repetition info
    assert 'iterable_item_added' in diff or 'repetition_change' in diff


def test_diff_iterable_with_deephash_report_repetition_added_single_index():
    """Test _diff_iterable_with_deephash with report_repetition, items added with single index (lines 1403-1404)"""
    # Create lists where a new item is added with a single index
    t1 = [1, 2, 3]
    t2 = [1, 2, 3, 4]  # 4 appears once

    # Use report_repetition=True and ignore_order=True
    diff = DeepDiff(t1, t2, ignore_order=True, report_repetition=True)

    # Should report item added
    assert 'iterable_item_added' in diff


def test_diff_iterable_with_deephash_report_repetition_added_multiple_indexes():
    """Test _diff_iterable_with_deephash with report_repetition, items added with multiple indexes (lines 1406-1407)"""
    # Create lists where a new item is added multiple times
    t1 = [1, 2, 3]
    t2 = [1, 2, 3, 4, 4, 4]  # 4 appears three times

    # Use report_repetition=True and ignore_order=True
    diff = DeepDiff(t1, t2, ignore_order=True, report_repetition=True)

    # Should report item added with repetition
    assert 'iterable_item_added' in diff


def test_diff_iterable_with_deephash_report_repetition_added_with_matching_item():
    """Test _diff_iterable_with_deephash with report_repetition, items added that match removed items (lines 1418-1419)"""
    # Create lists where items are both added and removed but can be paired
    t1 = [{'a': 1}, {'b': 2}]
    t2 = [{'b': 2}, {'c': 3}, {'c': 3}]  # {'a': 1} removed, {'c': 3} added twice

    # Use report_repetition=True and ignore_order=True with low cutoff to enable pairing
    diff = DeepDiff(t1, t2, ignore_order=True, report_repetition=True,
                   cutoff_distance_for_pairs=0.1, cutoff_intersection_for_pairs=0.1)

    # Should report changes
    assert diff  # There should be differences


def test_diff_iterable_with_deephash_report_repetition_removed():
    """Test _diff_iterable_with_deephash with report_repetition and items removed (lines 1420-1441)"""
    # Create lists where items are removed
    t1 = [1, 2, 3, 4, 5]
    t2 = [1, 2, 3]

    # Use report_repetition=True and ignore_order=True
    diff = DeepDiff(t1, t2, ignore_order=True, report_repetition=True)

    # Should report items removed
    assert 'iterable_item_removed' in diff


def test_diff_iterable_with_deephash_report_repetition_removed_notpresent():
    """Test _diff_iterable_with_deephash with report_repetition, items removed with no match (lines 1428-1429, 1440-1441)"""
    # Create lists where items are removed and have no match in t2
    t1 = [1, 2, 3, 4]
    t2 = [5, 6, 7]  # Completely different items

    # Use report_repetition=True and ignore_order=True
    diff = DeepDiff(t1, t2, ignore_order=True, report_repetition=True)

    # Should report items removed and added
    assert 'iterable_item_removed' in diff
    assert 'iterable_item_added' in diff


def test_diff_iterable_with_deephash_report_repetition_removed_single_index():
    """Test _diff_iterable_with_deephash with report_repetition, items removed with single index (lines 1431-1432)"""
    # Create lists where item removed has a single index in the matched pair
    t1 = [1, 2, 3, 4, 5]
    t2 = [2, 3, 4]  # 1 and 5 removed, each appears once

    # Use report_repetition=True and ignore_order=True
    diff = DeepDiff(t1, t2, ignore_order=True, report_repetition=True)

    # Should report items removed
    assert 'iterable_item_removed' in diff


def test_diff_iterable_with_deephash_report_repetition_removed_multiple_times():
    """Test _diff_iterable_with_deephash with report_repetition, items removed that appeared multiple times (lines 1428-1429)"""
    # Create lists where removed items appeared multiple times
    t1 = [1, 1, 1, 2, 3]  # 1 appears three times
    t2 = [2, 3]  # all instances of 1 removed

    # Use report_repetition=True and ignore_order=True
    diff = DeepDiff(t1, t2, ignore_order=True, report_repetition=True)

    # Should report items removed with repetition
    assert 'iterable_item_removed' in diff


def test_diff_iterable_with_deephash_max_diffs_without_report_repetition():
    """Test _diff_iterable_with_deephash hits max_diffs without report_repetition (line 1475)"""
    # Create lists with many differences but limit diffs to 1
    t1 = list(range(100))
    t2 = list(range(100, 200))

    # Use ignore_order=True to trigger deephash, max_diffs=1 to stop early
    # report_repetition=False (default)
    diff = DeepDiff(t1, t2, ignore_order=True, max_diffs=1)

    # Should stop early due to max_diffs
    stats = diff.get_stats()
    assert stats.get('MAX DIFF LIMIT REACHED', False) is True


def test_diff_iterable_with_deephash_report_repetition_with_nested_objects():
    """Test _diff_iterable_with_deephash with report_repetition and nested objects"""
    # Create lists with nested dictionaries
    t1 = [{'name': 'Alice', 'age': 30}, {'name': 'Bob', 'age': 25}]
    t2 = [{'name': 'Bob', 'age': 25}, {'name': 'Charlie', 'age': 35}, {'name': 'Charlie', 'age': 35}]

    # Use report_repetition=True and ignore_order=True
    diff = DeepDiff(t1, t2, ignore_order=True, report_repetition=True)

    # Should report changes
    assert diff  # There should be differences


def test_diff_iterable_with_deephash_repetition_change():
    """Test _diff_iterable_with_deephash with items that change repetition count"""
    # Create lists where the same item appears different number of times
    t1 = [1, 1, 2, 3]  # 1 appears 2 times
    t2 = [1, 1, 1, 2, 3]  # 1 appears 3 times

    # Use report_repetition=True and ignore_order=True
    diff = DeepDiff(t1, t2, ignore_order=True, report_repetition=True)

    # Should report repetition_change
    assert 'repetition_change' in diff
