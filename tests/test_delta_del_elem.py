"""
Unit tests targeting uncovered lines in Delta._del_elem (lines 383-385, 390).

Lines 383-385: isinstance(obj, tuple) branch - converts tuple to list for mutation
Line 390: obj_is_new and parent branch - re-instates mutated tuple into parent
"""
import pytest

from deepdiff import DeepDiff
from deepdiff.delta import Delta


class TestDelElemTupleBranch:
    def test_remove_item_from_tuple_in_dict(self):
        """Lines 383-385, 390: remove element from a tuple nested in a dict.

        obj is a tuple so it must be converted to list (lines 383-385) and then
        re-instated in the parent dict (line 390).
        """
        t1 = {'items': (1, 2, 3)}
        t2 = {'items': (1, 3)}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2

    def test_remove_item_from_tuple_in_list(self):
        """Lines 383-385, 390: remove element from a tuple nested in a list.

        The parent is a list and obj is a tuple, triggering both the tuple
        conversion branch and the re-instatement branch.
        """
        t1 = [(10, 20, 30)]
        t2 = [(10, 30)]
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2

    def test_remove_first_item_from_nested_tuple(self):
        """Lines 383-385, 390: remove first element from a tuple in a dict."""
        t1 = {'data': (1, 2, 3)}
        t2 = {'data': (2, 3)}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2

    def test_remove_item_from_tuple_in_nested_dict(self):
        """Lines 383-385, 390: remove element from a tuple in a doubly-nested dict."""
        t1 = {'outer': {'inner': (100, 200, 300)}}
        t2 = {'outer': {'inner': (100, 300)}}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2
