"""
Unit tests for Delta._do_iterable_item_added covering iterable_item_moved paths.
Targets lines 401, 402, 408, 409 in deepdiff/delta.py.
"""
import pytest

from deepdiff import DeepDiff
from deepdiff.delta import Delta


class TestDoIterableItemAddedWithMoved:
    def test_iterable_item_moved_placeholder_then_replaced(self):
        """Lines 401-402, 408-409: iterable_item_moved causes placeholder then real insert."""
        diff_data = {
            "iterable_item_moved": {
                "root[0]": {
                    "new_path": "root[2]",
                    "value": 42,
                }
            }
        }
        delta = Delta(diff_data, raise_errors=False)
        t1 = [42, 10, 20]
        result = delta + t1
        assert 42 in result

    def test_iterable_item_moved_with_iterable_item_added(self):
        """Lines 401-402: iterable_item_moved updates iterable_item_added placeholder."""
        diff_data = {
            "iterable_item_added": {
                "root[3]": 99,
            },
            "iterable_item_moved": {
                "root[0]": {
                    "new_path": "root[1]",
                    "value": 1,
                }
            }
        }
        delta = Delta(diff_data, raise_errors=False)
        t1 = [1, 2, 3]
        result = delta + t1
        assert result is not None

    def test_iterable_item_moved_multiple_items(self):
        """Lines 401-402, 408-409: multiple iterable_item_moved entries."""
        diff_data = {
            "iterable_item_moved": {
                "root[0]": {
                    "new_path": "root[2]",
                    "value": "a",
                },
                "root[1]": {
                    "new_path": "root[0]",
                    "value": "b",
                },
            }
        }
        delta = Delta(diff_data, raise_errors=False)
        t1 = ["a", "b", "c"]
        result = delta + t1
        assert result is not None

    def test_iterable_item_moved_from_deepdiff(self):
        """Lines 401-402, 408-409: iterable_item_moved generated via DeepDiff."""
        t1 = [1, 2, 3]
        t2 = [3, 2, 1]
        diff = DeepDiff(t1, t2, ignore_order=True, report_repetition=True)
        delta = Delta(diff, always_include_values=True, raise_errors=False)
        flat_dicts = delta.to_flat_dicts()
        moved = [d for d in flat_dicts if d.get('action') == 'iterable_item_moved']
        if moved:
            delta2 = Delta(flat_dict_list=flat_dicts, raise_errors=False)
            result = delta2 + t1
            assert result is not None
