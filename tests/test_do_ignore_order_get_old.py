"""
Unit tests for Delta._do_ignore_order_get_old
Targets lines 745-755, 757, 759 in deepdiff/delta.py
"""
import pytest
import logging

from deepdiff.delta import Delta, DeltaError


class TestDoIgnoreOrderGetOld:
    """Tests for the _do_ignore_order_get_old generator method."""

    def _make_delta(self, raise_errors=False, log_errors=False):
        """Create a minimal Delta instance without a real diff for direct method testing."""
        d = {"values_changed": {"root['x']": {"new_value": 1, "old_value": 0}}}
        return Delta(d, raise_errors=raise_errors, log_errors=log_errors)

    def test_yields_all_items_when_no_skips(self):
        """Lines 745-749, 759: basic iteration with no fixed values and no removals."""
        delta = self._make_delta()
        obj = [10, 20, 30]
        result = list(delta._do_ignore_order_get_old(obj, {}, set(), "root"))
        assert result == [10, 20, 30]

    def test_empty_obj_yields_nothing(self):
        """Lines 745-747: empty list exits while loop immediately."""
        delta = self._make_delta()
        result = list(delta._do_ignore_order_get_old([], {}, set(), "root"))
        assert result == []

    def test_skip_item_in_fixed_indexes_values(self):
        """Lines 750-751: items present in fixed_indexes_values are skipped."""
        delta = self._make_delta()
        obj = [1, 2, 3]
        fixed = {2}  # item 2 should be skipped
        result = list(delta._do_ignore_order_get_old(obj, {}, fixed, "root"))
        assert result == [1, 3]

    def test_skip_when_index_in_remove_indexes_and_values_match(self):
        """Lines 752-755: index in remove_indexes_per_path and values match -> skip (continue)."""
        delta = self._make_delta()
        obj = [10, 20, 30]
        remove_indexes = {1: 20}  # index 1 should be removed, expected value 20
        result = list(delta._do_ignore_order_get_old(obj, remove_indexes, set(), "root"))
        assert result == [10, 30]
        assert remove_indexes == {}  # popped

    def test_yield_item_when_index_not_in_remove_indexes(self):
        """Line 759: items whose index is not in remove_indexes_per_path are yielded."""
        delta = self._make_delta()
        obj = [5, 6, 7]
        remove_indexes = {0: 5}  # only index 0 removed
        result = list(delta._do_ignore_order_get_old(obj, remove_indexes, set(), "root"))
        assert 6 in result
        assert 7 in result
        assert 5 not in result

    def test_raise_error_when_values_mismatch(self):
        """Line 757: _raise_or_log called when expected != current; raise_errors=True raises DeltaError."""
        delta = self._make_delta(raise_errors=True, log_errors=False)
        obj = [99]
        remove_indexes = {0: 42}  # index 0 expected to be 42, but obj[0] is 99
        with pytest.raises(DeltaError):
            list(delta._do_ignore_order_get_old(obj, remove_indexes, set(), "root"))

    def test_log_error_when_values_mismatch(self, caplog):
        """Line 757: _raise_or_log logs error when values mismatch and log_errors=True."""
        delta = self._make_delta(raise_errors=False, log_errors=True)
        obj = [99]
        remove_indexes = {0: 42}
        with caplog.at_level(logging.ERROR):
            result = list(delta._do_ignore_order_get_old(obj, remove_indexes, set(), "root"))
        assert any("Failed to remove" in record.message for record in caplog.records)
        # After mismatch, item is NOT yielded (we returned after _raise_or_log)
        # Actually let's check what happens - the code does _raise_or_log and then falls through to yield
        # Let's check the source: after _raise_or_log there's no yield, so nothing yielded for that index
        # Actually looking at line 757-759, after the else block, execution falls through to yield
        # No wait: the else block ends and the next line is `yield current_old_obj` at line 759
        # So after _raise_or_log (when not raising), it falls through to yield
        # Result depends on whether raise_errors=True caused an exception
        # With raise_errors=False, log_errors=True -> logs and then falls to yield
        assert 99 in result  # item is yielded after logging

    def test_multiple_removes_some_matching_some_not(self):
        """Comprehensive test: mix of matching and mismatching removals."""
        delta = self._make_delta(raise_errors=True, log_errors=False)
        obj = [1, 2, 3, 4]
        # index 0 matches (value 1), index 2 mismatches (value 3 != 99)
        remove_indexes = {0: 1, 2: 99}
        with pytest.raises(DeltaError):
            list(delta._do_ignore_order_get_old(obj, remove_indexes, set(), "root"))

    def test_all_items_in_fixed_indexes_values(self):
        """Line 750-751: all items in fixed_indexes_values -> nothing yielded."""
        delta = self._make_delta()
        obj = [10, 20]
        fixed = {10, 20}
        result = list(delta._do_ignore_order_get_old(obj, {}, fixed, "root"))
        assert result == []

    def test_integration_via_delta_apply(self):
        """Integration: _do_ignore_order_get_old is exercised when applying a delta with ignore_order."""
        from deepdiff import DeepDiff
        t1 = [1, 2, 3, 4]
        t2 = [2, 3, 4, 5]
        diff = DeepDiff(t1, t2, ignore_order=True, report_repetition=True)
        delta = Delta(diff)
        result = delta + t1
        assert 5 in result
        assert 1 not in result
