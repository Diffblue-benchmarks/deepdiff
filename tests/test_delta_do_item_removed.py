"""
Unit tests targeting uncovered lines in Delta._do_item_removed
"""
import pytest

from deepdiff import DeepDiff
from deepdiff.delta import Delta


class TestDoItemRemovedSortTypeFallback:
    def test_do_item_removed_sort_type_error_fallback(self):
        """Lines 603-604: TypeError in primary sort falls back to _sort_comparison.

        Dictionaries with mixed-type keys (None + int) make the primary sort raise
        TypeError; the except branch re-sorts using cmp_to_key(_sort_comparison).
        """
        t1 = {None: 'alpha', 1: 'beta', 2: 'gamma'}
        t2 = {}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2

    def test_do_item_removed_sort_type_error_two_items(self):
        """Lines 603-604: Two paths with non-comparable keys trigger TypeError in sort."""
        t1 = {None: 'x', 'a': 'y'}
        t2 = {}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2


class TestDoItemRemovedExceptionHandling:
    def test_do_item_removed_index_error_sets_look_for_value(self):
        """Lines 620-621: IndexError accessing elem sets look_for_expected_old_value=True.

        Applying a delta to a list where the expected index is out of bounds causes
        IndexError; the except clause sets look_for_expected_old_value=True and
        _find_closest_iterable_element_for_index is called (line 625).
        Since the value 'missing' is not in the short list, elem becomes None
        and the item is skipped (line 629).
        """
        diff_dict = {'iterable_item_removed': {"root[5]": 'missing'}}
        delta = Delta(diff_dict, raise_errors=False)
        t1 = [1, 2, 3]
        result = delta + t1
        assert result == [1, 2, 3]

    def test_do_item_removed_key_error_non_list_skips_item(self):
        """Lines 620-621, 629: KeyError on a dict skips the item (current_old_value is not_found).

        When the object is not a list the closest-element search is bypassed
        (lines 625-627 not reached), and the continue at line 629 fires because
        current_old_value is still not_found.
        """
        diff_dict = {'dictionary_item_removed': {"root['nonexistent']": 'value'}}
        delta = Delta(diff_dict, raise_errors=False)
        t1 = {'a': 1, 'b': 2}
        result = delta + t1
        assert result == {'a': 1, 'b': 2}


class TestDoItemRemovedFindClosestElement:
    def test_do_item_removed_finds_value_at_nearby_index(self):
        """Lines 625-627: Value found at a different index and removed.

        look_for_expected_old_value becomes True because obj[1] != 'x'.
        _find_closest_iterable_element_for_index locates 'x' at index 2,
        so current_old_value is set to expected_old_value and the item is deleted.
        """
        diff_dict = {'iterable_item_removed': {"root[1]": 'x'}}
        delta = Delta(diff_dict, raise_errors=False)
        t1 = [1, 10, 'x', 3]
        result = delta + t1
        assert result == [1, 10, 3]

    def test_do_item_removed_value_not_found_in_list_skips(self):
        """Lines 625, 629: elem is None when value not in list → item skipped.

        look_for_expected_old_value is True because obj[0] != 'absent'.
        _find_closest_iterable_element_for_index returns None because 'absent'
        is nowhere in the list, so elem is None and line 629 skips the item.
        """
        diff_dict = {'iterable_item_removed': {"root[0]": 'absent'}}
        delta = Delta(diff_dict, raise_errors=False)
        t1 = [1, 2, 3]
        result = delta + t1
        assert result == [1, 2, 3]

    def test_do_item_removed_finds_value_at_first_index(self):
        """Lines 625-627: Value found at index 0 when delta expected index 1."""
        diff_dict = {'iterable_item_removed': {"root[1]": 'target'}}
        delta = Delta(diff_dict, raise_errors=False)
        t1 = ['target', 10, 20]
        result = delta + t1
        assert result == [10, 20]
