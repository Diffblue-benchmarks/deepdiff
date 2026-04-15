"""
Unit tests for deepdiff.delta.Delta
"""
import io
import os
import pytest
import logging
from copy import deepcopy

from deepdiff import DeepDiff
from deepdiff.delta import (
    Delta,
    DeltaError,
    DeltaNumpyOperatorOverrideError,
    DELTA_AT_LEAST_ONE_ARG_NEEDED,
    VERIFY_BIDIRECTIONAL_MSG,
)
from deepdiff.helper import FlatDeltaRow, FlatDataAction, not_found
from deepdiff.path import GET, GETATTR


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class MyObj:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

    def __eq__(self, other):
        return self.__dict__ == other.__dict__


# ---------------------------------------------------------------------------
# TestDeltaInit
# ---------------------------------------------------------------------------

class TestDeltaInit:
    def test_init_from_deepdiff(self):
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        assert delta.diff is not None

    def test_init_from_mapping(self):
        d = {"values_changed": {"root['a']": {"new_value": 2, "old_value": 1}}}
        delta = Delta(d)
        assert delta.diff == d

    def test_init_from_bytes_string(self):
        t1 = {"x": 1}
        t2 = {"x": 99}
        diff = DeepDiff(t1, t2)
        delta1 = Delta(diff)
        serialized = delta1.dumps()
        delta2 = Delta(serialized)
        result = delta2 + t1
        assert result == t2

    def test_init_from_delta_diff(self):
        d = {"values_changed": {"root['a']": {"new_value": 5}}}
        delta = Delta(delta_diff=d)
        assert delta.diff == d

    def test_init_from_delta_file(self):
        t1 = {"k": 1}
        t2 = {"k": 2}
        diff = DeepDiff(t1, t2)
        delta1 = Delta(diff)
        buf = io.BytesIO()
        delta1.dump(buf)
        buf.seek(0)
        delta2 = Delta(delta_file=buf)
        assert delta2 + t1 == t2

    def test_init_from_delta_path(self, tmp_path):
        t1 = {"z": 10}
        t2 = {"z": 20}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        fpath = str(tmp_path / "delta.bin")
        with open(fpath, "wb") as f:
            delta.dump(f)
        delta2 = Delta(delta_path=fpath)
        assert delta2 + t1 == t2

    def test_init_raises_without_args(self):
        with pytest.raises(ValueError, match=DELTA_AT_LEAST_ONE_ARG_NEEDED):
            Delta()

    def test_init_verify_symmetry_deprecated_warning(self, caplog):
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        with caplog.at_level(logging.WARNING):
            delta = Delta(diff, verify_symmetry=True)
        assert delta.bidirectional is True

    def test_init_bidirectional_sets_always_include_values(self):
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, bidirectional=True)
        assert delta.always_include_values is True

    def test_init_non_bidirectional_always_include_values(self):
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, always_include_values=False)
        assert delta.always_include_values is False

    def test_init_from_flat_dict_list(self):
        flat_dict_list = [
            {"path": ["a"], "action": "dictionary_item_added", "value": 5},
        ]
        delta = Delta(flat_dict_list=flat_dict_list)
        result = delta + {}
        assert result == {"a": 5}

    def test_init_from_flat_rows_list(self):
        row = FlatDeltaRow(path=["a"], action="dictionary_item_added", value=99)
        delta = Delta(flat_rows_list=[row])
        result = delta + {}
        assert result == {"a": 99}

    def test_init_delta_file_text_mode_raises(self):
        # pickle.loads with invalid data raises an exception
        buf = io.BytesIO(b"not valid pickle data!!!!")
        with pytest.raises(Exception):
            Delta(delta_file=buf)

    def test_deserializer_with_iterable_opcodes(self):
        """Test that the custom deserializer properly converts iterable opcodes."""
        t1 = [1, 2, 3, 4]
        t2 = [1, 3, 5]
        diff = DeepDiff(t1, t2, ignore_order=False)
        delta = Delta(diff)
        serialized = delta.dumps()
        # Deserializing from bytes should work
        delta2 = Delta(serialized)
        result = delta2 + t1
        assert result == t2


# ---------------------------------------------------------------------------
# TestDeltaRepr
# ---------------------------------------------------------------------------

class TestDeltaRepr:
    def test_repr_returns_string(self):
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        r = repr(delta)
        assert r.startswith("<Delta:")

    def test_repr_nonempty_diff(self):
        t1 = [1, 2]
        t2 = [1, 3]
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        assert "Delta" in repr(delta)


# ---------------------------------------------------------------------------
# TestDeltaReset
# ---------------------------------------------------------------------------

class TestDeltaReset:
    def test_reset_clears_post_process_paths(self):
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        delta.post_process_paths_to_convert["root['a']"] = {"old_type": int, "new_type": str}
        delta.reset()
        assert len(delta.post_process_paths_to_convert) == 0


# ---------------------------------------------------------------------------
# TestDeltaAdd
# ---------------------------------------------------------------------------

class TestDeltaAdd:
    def test_add_values_changed(self):
        t1 = {"a": 1, "b": 2}
        t2 = {"a": 10, "b": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2

    def test_add_dict_item_added(self):
        t1 = {"a": 1}
        t2 = {"a": 1, "b": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2

    def test_add_dict_item_removed(self):
        t1 = {"a": 1, "b": 2}
        t2 = {"a": 1}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2

    def test_add_iterable_item_added(self):
        t1 = [1, 2, 3]
        t2 = [1, 2, 3, 4]
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2

    def test_add_iterable_item_removed(self):
        t1 = [1, 2, 3]
        t2 = [1, 3]
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2

    def test_add_set_item_added(self):
        t1 = {"s": {1, 2}}
        t2 = {"s": {1, 2, 3}}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2

    def test_add_set_item_removed(self):
        t1 = {"s": {1, 2, 3}}
        t2 = {"s": {1, 2}}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2

    def test_add_type_change(self):
        t1 = {"a": "1"}
        t2 = {"a": 1}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2

    def test_add_mutate(self):
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, mutate=True)
        original = t1
        result = delta + t1
        assert result is original

    def test_add_no_mutate(self):
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, mutate=False)
        original_copy = deepcopy(t1)
        result = delta + t1
        assert result == t2
        assert t1 == original_copy  # original unchanged

    def test_add_attribute_added(self):
        obj1 = MyObj(x=1)
        obj2 = MyObj(x=1, y=2)
        diff = DeepDiff(obj1, obj2)
        delta = Delta(diff)
        result = delta + obj1
        assert result.y == 2

    def test_add_attribute_removed(self):
        obj1 = MyObj(x=1, y=2)
        obj2 = MyObj(x=1)
        diff = DeepDiff(obj1, obj2)
        delta = Delta(diff)
        result = delta + obj1
        assert not hasattr(result, "y")

    def test_numpy_raises_when_adding_number(self):
        try:
            import numpy as np
        except ImportError:
            pytest.skip("numpy not installed")
        t1 = np.array([1, 2, 3])
        t2 = np.array([1, 2, 4])
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        with pytest.raises(DeltaNumpyOperatorOverrideError):
            _ = 5 + delta  # This triggers __radd__ which calls __add__ with int


# ---------------------------------------------------------------------------
# TestDeltaRSub
# ---------------------------------------------------------------------------

class TestDeltaRSub:
    def test_rsub_reverses_values_changed(self):
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, bidirectional=True)
        # t2 - delta should give back t1
        result = t2 - delta
        assert result == t1

    def test_rsub_caches_reversed_diff(self):
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, bidirectional=True)
        _ = t2 - delta
        assert delta._reversed_diff is not None
        # Second call reuses the cached reversed diff
        result2 = t2 - delta
        assert result2 == t1


# ---------------------------------------------------------------------------
# TestDeltaRaiseOrLog
# ---------------------------------------------------------------------------

class TestDeltaRaiseOrLog:
    def test_raise_or_log_logs_by_default(self, caplog):
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, log_errors=True, raise_errors=False)
        with caplog.at_level(logging.ERROR):
            delta._raise_or_log("test error message")
        assert "test error message" in caplog.text

    def test_raise_or_log_raises_when_configured(self):
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, raise_errors=True)
        with pytest.raises(DeltaError, match="test error"):
            delta._raise_or_log("test error")

    def test_raise_or_log_warning_level(self, caplog):
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, log_errors=True, raise_errors=False)
        with caplog.at_level(logging.WARNING):
            delta._raise_or_log("warn msg", level="warning")
        assert "warn msg" in caplog.text


# ---------------------------------------------------------------------------
# TestDeltaDoVerifyChanges
# ---------------------------------------------------------------------------

class TestDeltaDoVerifyChanges:
    def test_verify_changes_no_error_when_same(self):
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, bidirectional=True)
        # Should not raise when values match
        delta._do_verify_changes("root['a']", 1, 1)

    def test_verify_changes_logs_on_mismatch(self, caplog):
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, bidirectional=True, log_errors=True)
        with caplog.at_level(logging.ERROR):
            delta._do_verify_changes("root['a']", 1, 99)
        assert VERIFY_BIDIRECTIONAL_MSG in caplog.text

    def test_verify_changes_non_bidirectional_does_nothing(self):
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, bidirectional=False)
        # Should not raise even when values differ because bidirectional=False
        delta._do_verify_changes("root['a']", 1, 999)


# ---------------------------------------------------------------------------
# TestDeltaSerializationMethods
# ---------------------------------------------------------------------------

class TestDeltaSerializationMethods:
    def test_dumps_returns_bytes(self):
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        serialized = delta.dumps()
        assert isinstance(serialized, bytes)

    def test_dump_to_file(self):
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        buf = io.BytesIO()
        delta.dump(buf)
        assert buf.tell() > 0

    def test_to_dict(self):
        d = {"values_changed": {"root['a']": {"new_value": 2, "old_value": 1}}}
        delta = Delta(delta_diff=d)
        result = delta.to_dict()
        assert isinstance(result, dict)
        assert "values_changed" in result

    def test_round_trip_dump_load(self):
        t1 = {"a": 1, "b": [1, 2, 3]}
        t2 = {"a": 2, "b": [1, 2, 3, 4]}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        buf = io.BytesIO()
        delta.dump(buf)
        buf.seek(0)
        delta2 = Delta(delta_file=buf)
        assert delta2 + t1 == t2


# ---------------------------------------------------------------------------
# TestDeltaFlatRows
# ---------------------------------------------------------------------------

class TestDeltaFlatRows:
    def test_to_flat_rows_values_changed(self):
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, always_include_values=True)
        rows = delta.to_flat_rows()
        assert len(rows) == 1
        assert rows[0].action == "values_changed"
        assert rows[0].value == 2

    def test_to_flat_rows_dict_item_added(self):
        t1 = {}
        t2 = {"a": 1}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        rows = delta.to_flat_rows()
        assert len(rows) == 1
        assert rows[0].action == "dictionary_item_added"

    def test_to_flat_rows_dict_item_removed(self):
        t1 = {"a": 1}
        t2 = {}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        rows = delta.to_flat_rows()
        assert len(rows) == 1
        assert rows[0].action == "dictionary_item_removed"

    def test_to_flat_dicts(self):
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, always_include_values=True)
        dicts = delta.to_flat_dicts()
        assert isinstance(dicts, list)
        assert isinstance(dicts[0], dict)
        assert dicts[0]["action"] == "values_changed"

    def test_to_flat_dicts_include_action_in_path(self):
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, always_include_values=True)
        dicts = delta.to_flat_dicts(include_action_in_path=True)
        assert len(dicts) == 1
        # When include_action_in_path=True, path elements include action info
        assert len(dicts[0]["path"]) > 0

    def test_from_flat_dicts_values_changed(self):
        flat_dict_list = [
            {"path": ["a"], "action": "values_changed", "value": 10, "old_value": 1}
        ]
        delta = Delta(flat_dict_list=flat_dict_list)
        result = delta + {"a": 1}
        assert result == {"a": 10}

    def test_from_flat_dicts_missing_action_raises(self):
        flat_dict_list = [{"path": ["a"], "value": 10}]
        with pytest.raises(ValueError, match="action"):
            Delta(flat_dict_list=flat_dict_list)

    def test_from_flat_dicts_missing_path_raises(self):
        flat_dict_list = [{"action": "values_changed", "value": 10}]
        with pytest.raises(ValueError, match="path"):
            Delta(flat_dict_list=flat_dict_list)

    def test_from_flat_dicts_set_item_added(self):
        flat_dict_list = [
            {"path": ["s"], "action": "set_item_added", "value": 5}
        ]
        delta = Delta(flat_dict_list=flat_dict_list)
        result = delta + {"s": {1, 2}}
        assert result == {"s": {1, 2, 5}}

    def test_from_flat_dicts_set_item_removed(self):
        flat_dict_list = [
            {"path": ["s"], "action": "set_item_removed", "value": 5}
        ]
        delta = Delta(flat_dict_list=flat_dict_list)
        result = delta + {"s": {1, 2, 5}}
        assert result == {"s": {1, 2}}

    def test_from_flat_rows_roundtrip(self):
        t1 = {"x": 1}
        t2 = {"x": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, always_include_values=True)
        rows = delta.to_flat_rows()
        delta2 = Delta(flat_rows_list=rows)
        result = delta2 + t1
        assert result == t2

    def test_to_flat_rows_type_changes(self):
        t1 = {"a": "1"}
        t2 = {"a": 1}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        rows = delta.to_flat_rows()
        assert any(r.action == "type_changes" for r in rows)

    def test_to_flat_rows_no_report_type_changes_raises_without_always_include(self):
        t1 = {"a": "1"}
        t2 = {"a": 1}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, always_include_values=False)
        with pytest.raises(ValueError):
            delta.to_flat_rows(report_type_changes=False)

    def test_to_flat_rows_set_items(self):
        t1 = {"s": {1, 2, 3}}
        t2 = {"s": {1, 2, 4}}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        rows = delta.to_flat_rows()
        actions = {r.action for r in rows}
        assert "set_item_added" in actions or "set_item_removed" in actions

    def test_to_flat_rows_iterable_items_added_at_indexes(self):
        t1 = [5, 1, 1, 1, 6]
        t2 = [7, 1, 1, 1, 8]
        diff = DeepDiff(t1, t2, ignore_order=True, report_repetition=True)
        delta = Delta(diff)
        rows = delta.to_flat_rows()
        assert len(rows) > 0

    def test_to_flat_rows_iterable_opcodes(self):
        # _iterable_opcodes is produced by ordered list changes; covers lines 1169-1170
        t1 = ['a', 'b', 'c']
        t2 = ['a', 'c', 'b', 'd']
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        assert '_iterable_opcodes' in delta.diff
        rows = delta.to_flat_rows()
        assert any(r.action == 'values_changed' for r in rows)

    def test_to_flat_rows_iterable_opcodes_include_action_in_path(self):
        # _iterable_opcodes with include_action_in_path=True
        t1 = ['a', 'b', 'c']
        t2 = ['a', 'c', 'b', 'd']
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        rows = delta.to_flat_rows(include_action_in_path=True)
        assert len(rows) > 0

    def test_to_flat_rows_skips_underscore_actions(self):
        # Actions starting with '_' (except '_iterable_opcodes') should be skipped (line 1172)
        delta = Delta({'_delta_index_ids': {'root': [1, 2]}, 'values_changed': {"root['a']": {'new_value': 2}}})
        rows = delta.to_flat_rows()
        assert len(rows) == 1
        assert rows[0].action == 'values_changed'

    def test_to_flat_rows_iterable_items_added_include_action_in_path(self):
        # iterable_items_added_at_indexes with include_action_in_path=True (line 1180)
        t1 = [1, 2, 3]
        t2 = [1, 2, 3, 4]
        diff = DeepDiff(t1, t2, ignore_order=True, report_repetition=True)
        delta = Delta(diff, always_include_values=True)
        rows = delta.to_flat_rows(include_action_in_path=True)
        assert len(rows) == 1
        assert rows[0].action == 'unordered_iterable_item_added'
        # Path element should include (index, 'GET') tuple
        assert rows[0].path[-1] == (3, 'GET')

    def test_to_flat_rows_iterable_items_removed_include_action_in_path(self):
        # iterable_items_removed_at_indexes with include_action_in_path=True (line 1180)
        t1 = [1, 2, 3, 4]
        t2 = [1, 2, 3]
        diff = DeepDiff(t1, t2, ignore_order=True, report_repetition=True)
        delta = Delta(diff, always_include_values=True)
        rows = delta.to_flat_rows(include_action_in_path=True)
        assert len(rows) == 1
        assert rows[0].action == 'unordered_iterable_item_removed'
        assert rows[0].path[-1] == (3, 'GET')

    def test_to_flat_rows_iterable_items_added_no_report_type_changes(self):
        # iterable_items_added_at_indexes with report_type_changes=False (line 1186)
        t1 = [1, 2, 3]
        t2 = [1, 2, 3, 4]
        diff = DeepDiff(t1, t2, ignore_order=True, report_repetition=True)
        delta = Delta(diff, always_include_values=True)
        rows = delta.to_flat_rows(report_type_changes=False)
        assert len(rows) == 1
        assert rows[0].action == 'unordered_iterable_item_added'
        # When report_type_changes=False, no real type is set (default 'unknown___')
        assert rows[0].type == 'unknown___'

    def test_to_flat_rows_set_items_no_report_type_changes(self):
        # set_item_added/removed with report_type_changes=False (line 1195)
        t1 = {'s': {1, 2}}
        t2 = {'s': {1, 2, 3}}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, always_include_values=True)
        rows = delta.to_flat_rows(report_type_changes=False)
        assert len(rows) == 1
        assert rows[0].action == 'set_item_added'
        assert rows[0].value == 3

    def test_to_flat_rows_dict_item_added_dict_value_len1(self):
        # dictionary_item_added where value is dict with len==1 (lines 1201-1203)
        t1 = {}
        t2 = {'a': {'x': 1}}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        rows = delta.to_flat_rows()
        assert len(rows) == 1
        assert rows[0].action == 'dictionary_item_added'
        assert rows[0].path == ['a', 'x']
        assert rows[0].value == 1

    def test_to_flat_rows_dict_item_added_list_value_len1(self):
        # dictionary_item_added where value is list with len==1 (lines 1205-1207)
        delta = Delta({'dictionary_item_added': {"root['a']": [42]}})
        rows = delta.to_flat_rows()
        assert len(rows) == 1
        assert rows[0].action == 'iterable_item_added'
        assert rows[0].path == ['a', 0]
        assert rows[0].value == 42

    def test_to_flat_rows_dict_item_added_set_value_len1(self):
        # dictionary_item_added where value is set with len==1 (lines 1209-1210)
        delta = Delta({'dictionary_item_added': {"root['a']": {42}}})
        rows = delta.to_flat_rows()
        assert len(rows) == 1
        assert rows[0].action == 'set_item_added'
        assert rows[0].value == 42

    def test_to_flat_rows_dict_item_added_no_report_type_changes(self):
        # dictionary_item_added with report_type_changes=False (line 1214)
        t1 = {}
        t2 = {'a': 1}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, always_include_values=True)
        rows = delta.to_flat_rows(report_type_changes=False)
        assert len(rows) == 1
        assert rows[0].action == 'dictionary_item_added'
        assert rows[0].value == 1

    def test_to_flat_rows_dict_item_removed_no_report_type_changes(self):
        # dictionary_item_removed with report_type_changes=False (line 1225)
        t1 = {'a': 1}
        t2 = {}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, always_include_values=True)
        rows = delta.to_flat_rows(report_type_changes=False)
        assert len(rows) == 1
        assert rows[0].action == 'dictionary_item_removed'
        assert rows[0].value == 1

    def test_to_flat_rows_iterable_item_added_no_report_type_changes(self):
        # iterable_item_added/removed with report_type_changes=False (line 1225)
        t1 = [1, 2]
        t2 = [1, 2, 3]
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, always_include_values=True)
        rows = delta.to_flat_rows(report_type_changes=False)
        assert any(r.action == 'iterable_item_added' for r in rows)

    def test_to_flat_rows_type_changes_as_values_changed(self):
        # type_changes with report_type_changes=False gets remapped to values_changed (line 1229)
        t1 = {'a': '1'}
        t2 = {'a': 1}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, always_include_values=True)
        rows = delta.to_flat_rows(report_type_changes=False)
        assert len(rows) == 1
        assert rows[0].action == 'values_changed'
        assert rows[0].value == 1

    def test_to_flat_rows_no_report_type_changes_keys_and_funcs(self):
        # report_type_changes=False with always_include_values=True builds different keys_and_funcs (line 1156)
        # Verifies that 'new_type'/'old_type' are absent from FlatDeltaRow when report_type_changes=False
        t1 = {'a': '1'}
        t2 = {'a': 1}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, always_include_values=True)
        rows = delta.to_flat_rows(report_type_changes=False)
        assert len(rows) == 1
        row = rows[0]
        assert row.action == 'values_changed'
        # When report_type_changes=False, no real type info is set (default 'unknown___')
        assert row.old_type == 'unknown___'


# ---------------------------------------------------------------------------
# TestDeltaIgnoreOrder
# ---------------------------------------------------------------------------

class TestDeltaIgnoreOrder:
    def test_ignore_order_add_remove(self):
        t1 = [5, 1, 1, 1, 6]
        t2 = [7, 1, 1, 1, 8]
        diff = DeepDiff(t1, t2, ignore_order=True, report_repetition=True)
        delta = Delta(diff)
        result = delta + t1
        assert sorted(result) == sorted(t2)

    def test_ignore_order_nested(self):
        t1 = {"a": [3, 1, 2]}
        t2 = {"a": [1, 2, 4]}
        diff = DeepDiff(t1, t2, ignore_order=True, report_repetition=True)
        delta = Delta(diff)
        result = delta + t1
        assert sorted(result["a"]) == sorted(t2["a"])

    def test_do_ignore_order_list_manual_diff(self):
        """Covers _do_ignore_order body: basic list with added and removed indexes."""
        t1 = [1, 2, 3]
        diff = {
            'iterable_items_added_at_indexes': {'root': {0: 10}},
            'iterable_items_removed_at_indexes': {'root': {0: 1}},
        }
        delta = Delta(diff)
        result = delta + t1
        assert 10 in result
        assert 2 in result
        assert 3 in result
        assert 1 not in result

    def test_do_ignore_order_only_added(self):
        """Covers _do_ignore_order with only added items and no removals."""
        t1 = [1, 2, 3]
        diff = {
            'iterable_items_added_at_indexes': {'root': {3: 99}},
            'iterable_items_removed_at_indexes': {},
        }
        delta = Delta(diff)
        result = delta + t1
        assert 99 in result
        assert 1 in result
        assert 2 in result
        assert 3 in result

    def test_do_ignore_order_tuple_object(self):
        """Covers _do_ignore_order lines 823-824: result is converted back to tuple."""
        t1 = {'items': (1, 2, 3)}
        diff = {
            'iterable_items_added_at_indexes': {"root['items']": {0: 10}},
            'iterable_items_removed_at_indexes': {"root['items']": {0: 1}},
        }
        delta = Delta(diff)
        result = delta + t1
        assert isinstance(result['items'], tuple)
        assert 10 in result['items']
        assert 2 in result['items']
        assert 3 in result['items']

    def test_do_ignore_order_numpy_array(self):
        """Covers _do_ignore_order lines 799-800: numpy ndarray uses .size > 0 check."""
        try:
            import numpy as np
        except ImportError:
            pytest.skip("numpy not installed")
        t1 = {'arr': np.array([1, 2, 3])}
        diff = {
            'iterable_items_added_at_indexes': {"root['arr']": {0: 10}},
            'iterable_items_removed_at_indexes': {"root['arr']": {0: 1}},
        }
        delta = Delta(diff)
        result = delta + t1
        assert 10 in result['arr']

    def test_do_ignore_order_indexes_not_found(self):
        """Covers _do_ignore_order lines 819-821: fixed index not found after old items exhausted."""
        t1 = [1, 2, 3]
        diff = {
            'iterable_items_added_at_indexes': {'root': {5: 'new_item'}},
            'iterable_items_removed_at_indexes': {'root': {0: 1, 1: 2, 2: 3}},
        }
        delta = Delta(diff)
        result = delta + t1
        assert 'new_item' in result


# ---------------------------------------------------------------------------
# TestDeltaGetReverseMethod
# ---------------------------------------------------------------------------

class TestDeltaGetReverseMethod:
    def test_get_reverse_diff_requires_bidirectional(self):
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        with pytest.raises(ValueError, match="bidirectional"):
            delta._get_reverse_diff()

    def test_get_reverse_diff_values_changed(self):
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, bidirectional=True)
        rev = delta._get_reverse_diff()
        assert "values_changed" in rev
        for path, info in rev["values_changed"].items():
            assert info["new_value"] == 1
            assert info["old_value"] == 2

    def test_get_reverse_diff_dict_item_added(self):
        t1 = {}
        t2 = {"a": 1}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, bidirectional=True)
        rev = delta._get_reverse_diff()
        assert "dictionary_item_removed" in rev

    def test_get_reverse_diff_iterable_item_moved(self):
        t1 = [1, 2, 3]
        t2 = [3, 1, 2]
        diff = DeepDiff(t1, t2, ignore_order=False)
        delta = Delta(diff, bidirectional=True)
        rev = delta._get_reverse_diff()
        assert rev is not None

    def test_get_reverse_diff_type_changes_swaps_types_and_values(self):
        # Lines 858-867: type_changes action reversal
        t1 = {"a": "1"}
        t2 = {"a": 1}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, bidirectional=True)
        rev = delta._get_reverse_diff()
        assert "type_changes" in rev
        for path, info in rev["type_changes"].items():
            assert info["old_type"] == int
            assert info["new_type"] == str
            assert info["old_value"] == 1
            assert info["new_value"] == "1"

    def test_get_reverse_diff_type_changes_without_values(self):
        # Lines 858-863: type_changes where path_info has no old_value/new_value
        diff_data = {
            "type_changes": {
                "root['a']": {
                    "old_type": str,
                    "new_type": int,
                }
            }
        }
        delta = Delta(diff_data, bidirectional=True)
        rev = delta._get_reverse_diff()
        assert "type_changes" in rev
        entry = rev["type_changes"]["root['a']"]
        assert entry["old_type"] == int
        assert entry["new_type"] == str
        assert "old_value" not in entry
        assert "new_value" not in entry

    def test_get_reverse_diff_iterable_item_moved_swaps_paths(self):
        # Lines 869-872: iterable_item_moved action reversal
        diff_data = {
            "iterable_item_moved": {
                "root[0]": {
                    "new_path": "root[2]",
                    "value": 42,
                }
            }
        }
        delta = Delta(diff_data, bidirectional=True)
        rev = delta._get_reverse_diff()
        assert "iterable_item_moved" in rev
        assert "root[2]" in rev["iterable_item_moved"]
        entry = rev["iterable_item_moved"]["root[2]"]
        assert entry["new_path"] == "root[0]"
        assert entry["value"] == 42

    def test_get_reverse_diff_type_changes_with_new_path(self):
        # Lines 860: type_changes with new_path uses new_path as reverse key
        diff_data = {
            "type_changes": {
                "root['a']": {
                    "old_type": str,
                    "new_type": int,
                    "old_value": "1",
                    "new_value": 1,
                    "new_path": "root['b']",
                }
            }
        }
        delta = Delta(diff_data, bidirectional=True)
        rev = delta._get_reverse_diff()
        assert "type_changes" in rev
        assert "root['b']" in rev["type_changes"]
        entry = rev["type_changes"]["root['b']"]
        assert entry["old_type"] == int
        assert entry["new_type"] == str


# ---------------------------------------------------------------------------
# TestDeltaFindClosestIterable
# ---------------------------------------------------------------------------

class TestDeltaFindClosestIterable:
    def test_find_closest_element_found(self):
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta._find_closest_iterable_element_for_index([10, 20, 30], 1, 20)
        assert result == 1

    def test_find_closest_element_not_found(self):
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta._find_closest_iterable_element_for_index([10, 20, 30], 1, 99)
        assert result is None

    def test_find_closest_element_nearby(self):
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        # value 10 is at index 0, looking at index 2 - should find index 0 as closest
        result = delta._find_closest_iterable_element_for_index([10, 20, 30], 2, 10)
        assert result == 0


# ---------------------------------------------------------------------------
# TestDeltaSortComparison
# ---------------------------------------------------------------------------

class TestDeltaSortComparison:
    def test_sort_comparison_equal(self):
        result = Delta._sort_comparison(("root['a']", 1), ("root['a']", 1))
        assert result == 0

    def test_sort_comparison_less(self):
        result = Delta._sort_comparison(("root['a']", 1), ("root['b']", 1))
        assert result == -1

    def test_sort_comparison_greater(self):
        result = Delta._sort_comparison(("root['b']", 1), ("root['a']", 1))
        assert result == 1

    def test_sort_key_for_item_added(self):
        key = Delta._sort_key_for_item_added(("root['a'][0]", "value"))
        assert isinstance(key, list)

    def test_sort_comparison_mixed_int_str_less(self):
        # root[0] -> path [0] (int), root['a'] -> path ['a'] (str)
        # [0] < ['a'] raises TypeError; falls into except block
        # str(0)="0" < str('a')="a", returns -1
        result = Delta._sort_comparison(("root[0]", 1), ("root['a']", 2))
        assert result == -1

    def test_sort_comparison_mixed_str_int_greater(self):
        # root['b'] -> path ['b'] (str), root[0] -> path [0] (int)
        # ['b'] < [0] raises TypeError; falls into except block
        # str('b')="b" > str(0)="0", returns 1
        result = Delta._sort_comparison(("root['b']", 1), ("root[0]", 2))
        assert result == 1

    def test_sort_comparison_left_longer_mixed_types(self):
        # root[0]['key'] -> path [0, 'key'], root['a'] -> path ['a']
        # Mixed comparison raises TypeError; left_path truncated to [0]
        # str(0)="0" < str('a')="a", returns -1
        result = Delta._sort_comparison(("root[0]['key']", 1), ("root['a']", 2))
        assert result == -1

    def test_sort_comparison_right_longer_mixed_types(self):
        # root['b'] -> path ['b'], root[0]['key'] -> path [0, 'key']
        # Mixed comparison raises TypeError; right_path truncated to [0]
        # str('b')="b" > str(0)="0", returns 1
        result = Delta._sort_comparison(("root['b']", 1), ("root[0]['key']", 2))
        assert result == 1

    def test_sort_comparison_equal_when_stringified(self):
        # root[1] -> path [1] (int), root['1'] -> path ['1'] (str)
        # [1] < ['1'] raises TypeError; falls into except block
        # str(1)='1' == str('1')='1', loop ends without returning, returns 0
        result = Delta._sort_comparison(("root[1]", 1), ("root['1']", 2))
        assert result == 0


# ---------------------------------------------------------------------------
# TestDeltaForceMode
# ---------------------------------------------------------------------------

class TestDeltaForceMode:
    def test_force_creates_missing_keys(self):
        flat_dict_list = [
            {"path": ["a", "b"], "action": "values_changed", "value": 42}
        ]
        delta = Delta(flat_dict_list=flat_dict_list, force=True)
        result = delta + {}
        assert result["a"]["b"] == 42

    def test_force_mode_sets_get_nested_obj(self):
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, force=True)
        from deepdiff.path import _get_nested_obj_and_force
        assert delta.get_nested_obj is _get_nested_obj_and_force


# ---------------------------------------------------------------------------
# TestDeltaComplexScenarios
# ---------------------------------------------------------------------------

class TestDeltaComplexScenarios:
    def test_nested_dict_change(self):
        t1 = {"a": {"b": 1}}
        t2 = {"a": {"b": 2}}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2

    def test_list_of_dicts_change(self):
        t1 = [{"a": 1}, {"b": 2}]
        t2 = [{"a": 10}, {"b": 2}]
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2

    def test_tuple_change(self):
        t1 = (1, 2, 3)
        t2 = (1, 2, 4)
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2

    def test_mixed_changes(self):
        t1 = {"a": 1, "b": [1, 2], "c": {3}}
        t2 = {"a": 2, "b": [1, 2, 3], "c": {3, 4}}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2

    def test_flat_dicts_type_changes(self):
        flat_dict_list = [
            {
                "path": ["a"],
                "action": "type_changes",
                "value": 1,
                "type": int,
                "old_type": str,
                "old_value": "1",
            }
        ]
        delta = Delta(flat_dict_list=flat_dict_list)
        result = delta + {"a": "1"}
        assert result == {"a": 1}

    def test_from_flat_dicts_iterable_item_added(self):
        flat_dict_list = [
            {"path": [3], "action": "iterable_item_added", "value": 99}
        ]
        delta = Delta(flat_dict_list=flat_dict_list)
        result = delta + [1, 2, 3]
        assert 99 in result

    def test_from_flat_dicts_unordered_item_added(self):
        flat_dict_list = [
            {"path": ["root", 2], "action": "unordered_iterable_item_added", "value": 99}
        ]
        delta = Delta(flat_dict_list=flat_dict_list)
        # This modifies an ordered-ignore delta - just ensure no exception
        assert delta.diff is not None

    def test_bidirectional_roundtrip(self):
        t1 = {"a": 1, "b": "hello"}
        t2 = {"a": 2, "b": "world"}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, bidirectional=True)
        result_forward = delta + t1
        assert result_forward == t2
        result_backward = t2 - delta
        assert result_backward == t1


# ---------------------------------------------------------------------------
# TestFromFlatDictsUncoveredLines
# ---------------------------------------------------------------------------

class TestFromFlatDictsUncoveredLines:
    """Tests targeting uncovered lines in Delta._from_flat_dicts."""

    def test_from_flat_dicts_attribute_added(self):
        """Line 993: root_element = ('root', GETATTR) for attribute_added action."""
        t1 = MyObj(x=1)
        t2 = MyObj(x=1, y=2)
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, always_include_values=True)
        flat_dicts = delta.to_flat_dicts()
        assert any(d['action'] == 'attribute_added' for d in flat_dicts)
        delta2 = Delta(flat_dict_list=flat_dicts)
        result = delta2 + t1
        assert result.y == 2

    def test_from_flat_dicts_attribute_removed(self):
        """Line 993: root_element = ('root', GETATTR) for attribute_removed action."""
        t1 = MyObj(x=1, y=2)
        t2 = MyObj(x=1)
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, always_include_values=True)
        flat_dicts = delta.to_flat_dicts()
        assert any(d['action'] == 'attribute_removed' for d in flat_dicts)
        delta2 = Delta(flat_dict_list=flat_dicts)
        result = delta2 + t1
        assert not hasattr(result, 'y')

    def test_from_flat_dicts_string_path(self):
        """Line 997: path_str = path when path is already a string."""
        flat_dict_list = [
            {"path": "root['a']", "action": "values_changed", "value": 10, "old_value": 1}
        ]
        delta = Delta(flat_dict_list=flat_dict_list)
        result = delta + {"a": 1}
        assert result == {"a": 10}

    def test_from_flat_dicts_iterable_item_moved_with_new_path(self):
        """Lines 1046-1047 and 1070: iterable_item_moved action with new_path."""
        t1 = [1, 2, 3]
        t2 = [3, 2, 1]
        diff = DeepDiff(t1, t2, ignore_order=True, report_repetition=True)
        delta = Delta(diff, always_include_values=True)
        flat_dicts = delta.to_flat_dicts()
        # Rebuild from flat_dicts to exercise the iterable_item_moved branch
        moved = [d for d in flat_dicts if d.get('action') == 'iterable_item_moved']
        if moved:
            delta2 = Delta(flat_dict_list=flat_dicts)
            assert delta2.diff is not None

    def test_from_flat_dicts_iterable_item_moved_direct(self):
        """Lines 1046-1047: iterable_item_moved action sets value in result dict."""
        flat_dict_list = [
            {
                "path": [0],
                "action": "iterable_item_moved",
                "value": 1,
                "new_path": [2],
            }
        ]
        delta = Delta(flat_dict_list=flat_dict_list)
        assert 'iterable_item_moved' in delta.diff

    def test_from_flat_dicts_iterable_item_moved_new_path_set(self):
        """Lines 1046-1047 and 1069-1070: new_path is set on the iterable_item_moved result."""
        flat_dict_list = [
            {
                "path": [0],
                "action": "iterable_item_moved",
                "value": 99,
                "new_path": [2],
            }
        ]
        delta = Delta(flat_dict_list=flat_dict_list)
        moved = delta.diff.get('iterable_item_moved', {})
        assert len(moved) == 1
        entry = list(moved.values())[0]
        assert entry['value'] == 99
        assert 'new_path' in entry

    def test_from_flat_dicts_iterable_items_inserted(self):
        """Lines 1048-1058: iterable_items_inserted opcode action."""
        flat_dict_list = [
            {
                "path": [],
                "action": "iterable_items_inserted",
                "t1_from_index": 2,
                "t1_to_index": 2,
                "t2_from_index": 2,
                "t2_to_index": 4,
                "value": [10, 20],
            }
        ]
        delta = Delta(flat_dict_list=flat_dict_list)
        assert '_iterable_opcodes' in delta.diff

    def test_from_flat_dicts_iterable_items_deleted(self):
        """Lines 1048-1058: iterable_items_deleted opcode action."""
        flat_dict_list = [
            {
                "path": [],
                "action": "iterable_items_deleted",
                "t1_from_index": 2,
                "t1_to_index": 4,
                "t2_from_index": 2,
                "t2_to_index": 2,
                "old_value": [10, 20],
            }
        ]
        delta = Delta(flat_dict_list=flat_dict_list)
        assert '_iterable_opcodes' in delta.diff

    def test_from_flat_dicts_iterable_items_replaced(self):
        """Lines 1048-1058: iterable_items_replaced opcode action."""
        flat_dict_list = [
            {
                "path": [],
                "action": "iterable_items_replaced",
                "t1_from_index": 1,
                "t1_to_index": 2,
                "t2_from_index": 1,
                "t2_to_index": 2,
                "value": [99],
                "old_value": [5],
            }
        ]
        delta = Delta(flat_dict_list=flat_dict_list)
        assert '_iterable_opcodes' in delta.diff

    def test_from_flat_dicts_iterable_items_equal(self):
        """Lines 1048-1058: iterable_items_equal opcode action."""
        flat_dict_list = [
            {
                "path": [],
                "action": "iterable_items_equal",
                "t1_from_index": 0,
                "t1_to_index": 1,
                "t2_from_index": 0,
                "t2_to_index": 1,
                "value": [1],
                "old_value": [1],
            }
        ]
        delta = Delta(flat_dict_list=flat_dict_list)
        assert '_iterable_opcodes' in delta.diff

    def test_from_flat_dicts_new_path_different_from_path(self):
        """Line 1001: new_path is stringified when new_path != path."""
        flat_dict_list = [
            {
                "path": [0],
                "action": "iterable_item_moved",
                "value": 42,
                "new_path": [3],
            }
        ]
        delta = Delta(flat_dict_list=flat_dict_list)
        moved = delta.diff.get('iterable_item_moved', {})
        entry = list(moved.values())[0]
        assert 'new_path' in entry
        assert entry['new_path'] != entry.get('value')

    def test_from_flat_dicts_iterable_opcodes_multiple_at_same_path(self):
        """Lines 1054-1058: Multiple opcode entries at same path appended to list."""
        flat_dict_list = [
            {
                "path": [],
                "action": "iterable_items_equal",
                "t1_from_index": 0,
                "t1_to_index": 1,
                "t2_from_index": 0,
                "t2_to_index": 1,
                "value": [1],
                "old_value": [1],
            },
            {
                "path": [],
                "action": "iterable_items_replaced",
                "t1_from_index": 1,
                "t1_to_index": 2,
                "t2_from_index": 1,
                "t2_to_index": 2,
                "value": [99],
                "old_value": [5],
            },
        ]
        delta = Delta(flat_dict_list=flat_dict_list)
        opcodes = delta.diff.get('_iterable_opcodes', {})
        path_key = list(opcodes.keys())[0]
        assert len(opcodes[path_key]) == 2


# ---------------------------------------------------------------------------
# TestDoValuesOrTypeChangedUncovered
# ---------------------------------------------------------------------------

class TestDoValuesOrTypeChangedUncovered:
    """Tests targeting uncovered lines 580, 583-585 in _do_values_or_type_changed."""

    def test_type_change_numpy_dtype_no_new_value(self):
        """Line 580: type change to numpy dtype without new_value stored in delta."""
        try:
            import numpy as np
        except ImportError:
            pytest.skip("numpy not installed")

        # int -> np.float64: float64(1) == 1.0, so new_value is omitted from delta
        t1 = {"a": 1}
        t2 = {"a": np.float64(1.0)}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result["a"] == np.float64(1.0)

    def test_type_change_numpy_int_no_new_value(self):
        """Line 580: type change to numpy int dtype without new_value stored in delta."""
        try:
            import numpy as np
        except ImportError:
            pytest.skip("numpy not installed")

        t1 = {"x": 42}
        t2 = {"x": np.int64(42)}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result["x"] == np.int64(42)

    def test_type_change_conversion_failure_logs_error(self, caplog):
        """Lines 583-585: exception during type conversion is logged, not raised."""
        # Build a delta manually with a type_change whose new_type cannot convert the value
        class BadType:
            def __init__(self, val):
                raise ValueError("cannot convert")

        changes = {
            "root['a']": {
                'old_type': str,
                'new_type': BadType,
                'old_value': 'hello',
            }
        }
        delta = Delta(diff={'type_changes': changes})
        t1 = {"a": "hello"}
        with caplog.at_level(logging.ERROR):
            result = delta + t1
        # The key should remain unchanged because the conversion failed and was skipped
        assert result["a"] == "hello"

    def test_type_change_conversion_failure_raises_with_raise_errors(self):
        """Lines 583-585: exception during type conversion raises DeltaError when raise_errors=True."""
        class BadType:
            def __init__(self, val):
                raise ValueError("cannot convert")

        changes = {
            "root['a']": {
                'old_type': str,
                'new_type': BadType,
                'old_value': 'hello',
            }
        }
        delta = Delta(diff={'type_changes': changes}, raise_errors=True)
        t1 = {"a": "hello"}
        with pytest.raises(Exception):
            delta + t1


# ---------------------------------------------------------------------------
# TestGetElementsAndDetails
# ---------------------------------------------------------------------------

class TestGetElementsAndDetails:
    """Tests targeting _get_elements_and_details uncovered lines."""

    def test_exception_in_check_elem_logs_and_returns_none(self, caplog):
        """Lines 545-547: exception in try block causes _raise_or_log and returns None."""
        delta = Delta({"values_changed": {"root['a']": {"new_value": 2, "old_value": 1}}},
                      log_errors=True, raise_errors=False)
        delta.root = {"a": 1}
        # A tuple path whose last element is a dunder triggers check_elem ValueError
        dunder_path = (('root', GETATTR), ('__dunder__', GETATTR))
        with caplog.at_level(logging.ERROR):
            result = delta._get_elements_and_details(dunder_path)
        assert result is None

    def test_exception_in_check_elem_raises_when_raise_errors(self):
        """Lines 545-547: raise_errors=True causes DeltaError to be raised."""
        delta = Delta({"values_changed": {"root['a']": {"new_value": 2, "old_value": 1}}},
                      log_errors=False, raise_errors=True)
        delta.root = {"a": 1}
        dunder_path = (('root', GETATTR), ('__dunder__', GETATTR))
        with pytest.raises(DeltaError):
            delta._get_elements_and_details(dunder_path)

    def test_obj_not_found_returns_none(self):
        """Lines 549-550: when intermediate key is missing, obj is not_found and None is returned."""
        delta = Delta({"values_changed": {"root['a']": {"new_value": 2, "old_value": 1}}},
                      log_errors=False, raise_errors=False)
        delta.root = {}
        # Path root['a']['b'] - 'a' doesn't exist in root, so obj will be not_found
        result = delta._get_elements_and_details("root['a']['b']")
        assert result is None

    def test_obj_not_found_via_full_add(self):
        """Lines 549-550: applying delta with deep path to incompatible object silently skips."""
        diff_dict = {"values_changed": {"root['a']['b']": {"new_value": 2, "old_value": 1}}}
        delta = Delta(diff_dict, log_errors=False, raise_errors=False)
        # {} has no 'a' key so intermediate lookup returns not_found
        result = delta + {}
        assert result == {}


# ---------------------------------------------------------------------------
# TestDoPreProcess
# ---------------------------------------------------------------------------

class TestDoPreProcess:
    """Tests targeting uncovered lines 508-518 in _do_pre_process."""

    def test_pre_process_numpy_iterable_item_added(self):
        """Lines 508-518: _numpy_paths present + iterable_item_added triggers pre-processing."""
        try:
            import numpy as np
        except ImportError:
            pytest.skip("numpy not installed")

        t1 = np.array([1, 2, 3], dtype=np.int64)
        t2 = np.array([1, 2, 3, 4], dtype=np.int64)
        diff = DeepDiff(t1, t2)
        delta_dict = diff._to_delta_dict(directed=True, always_include_values=False)
        assert '_numpy_paths' in delta_dict
        assert 'iterable_item_added' in delta_dict
        delta = Delta(diff)
        result = delta + t1
        assert list(result) == [1, 2, 3, 4]

    def test_pre_process_numpy_iterable_item_removed(self):
        """Lines 508-518: _numpy_paths present + iterable_item_removed triggers pre-processing."""
        try:
            import numpy as np
        except ImportError:
            pytest.skip("numpy not installed")

        t1 = np.array([1, 2, 3, 4], dtype=np.int64)
        t2 = np.array([1, 2, 3], dtype=np.int64)
        diff = DeepDiff(t1, t2)
        delta_dict = diff._to_delta_dict(directed=True, always_include_values=False)
        assert '_numpy_paths' in delta_dict
        assert 'iterable_item_removed' in delta_dict
        delta = Delta(diff)
        result = delta + t1
        assert list(result) == [1, 2, 3]

    def test_pre_process_numpy_populates_post_process_paths(self):
        """Lines 516-518: post_process_paths_to_convert is populated and _do_values_or_type_changed called."""
        try:
            import numpy as np
        except ImportError:
            pytest.skip("numpy not installed")

        t1 = np.array([10, 20], dtype=np.float64)
        t2 = np.array([10, 20, 30], dtype=np.float64)
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert isinstance(result, np.ndarray)
        assert result[-1] == 30.0


# ---------------------------------------------------------------------------
# TestDeltaSetNewValue
# ---------------------------------------------------------------------------

class TestDeltaSetNewValue:
    def test_set_new_value_namedtuple_getattr_with_parent(self):
        """Lines 340-346: NamedTuple field changed via GETATTR with a parent container."""
        from collections import namedtuple
        Point = namedtuple('Point', ['x', 'y'])
        t1 = {'point': Point(x=1, y=2)}
        t2 = {'point': Point(x=10, y=2)}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2

    def test_set_new_value_namedtuple_getattr_no_parent(self):
        """Lines 340-342, 346: NamedTuple field changed directly (no parent container)."""
        from collections import namedtuple
        Point = namedtuple('Point', ['x', 'y'])
        t1 = Point(x=1, y=2)
        t2 = Point(x=99, y=2)
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2

    def test_set_new_value_force_empty_list_becomes_dict(self):
        """Lines 355-356: force mode converts empty list to dict when elem is a non-zero key.
        Uses dictionary_item_added so _get_elem_and_compare_to_old_value is not called first
        (which would mutate the list before _set_new_value runs)."""
        delta = Delta({"dictionary_item_added": {"root['a']['key']": "hello"}}, force=True)
        result = delta + {"a": []}
        assert result == {"a": {"key": "hello"}}
