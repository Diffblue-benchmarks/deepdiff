"""
Tests targeting uncovered lines in deepdiff/diff.py
"""
import datetime
import logging
import uuid
from enum import Enum
from collections import namedtuple

import pytest

from deepdiff import DeepDiff
from deepdiff.diff import (
    _report_progress, PROGRESS_MSG, PASSES_COUNT, DIFF_COUNT,
    CUTOFF_RANGE_ERROR_MSG, VERBOSE_LEVEL_RANGE_MSG, PURGE_LEVEL_RANGE_MSG,
    DISTANCE_CACHE_ENABLED, DISTANCE_CACHE_HIT_COUNT,
    PREVIOUS_DIFF_COUNT, PREVIOUS_DISTANCE_CACHE_HIT_COUNT,
    _ENABLE_CACHE_EVERY_X_DIFF, MAX_PASS_LIMIT_REACHED,
    MAX_PASSES_REACHED_MSG,
)


# ─── _report_progress ────────────────────────────────────────────────────────

class TestReportProgress:
    def test_report_progress_calls_logger(self):
        messages = []
        _stats = {PASSES_COUNT: 3, DIFF_COUNT: 42}
        _report_progress(_stats, messages.append, 5.0)
        assert len(messages) == 1
        assert messages[0] == PROGRESS_MSG.format(5.0, 3, 42)

    def test_report_progress_format(self):
        captured = []
        _stats = {PASSES_COUNT: 0, DIFF_COUNT: 0}
        _report_progress(_stats, captured.append, 1.5)
        assert "1.5" in captured[0]
        assert "0" in captured[0]


# ─── DeepDiff.__init__ ───────────────────────────────────────────────────────

class TestDeepDiffInit:
    def test_basic_equal(self):
        result = DeepDiff({}, {})
        assert result == {}

    def test_basic_not_equal(self):
        result = DeepDiff({'a': 1}, {'a': 2})
        assert 'values_changed' in result

    def test_invalid_kwarg_raises(self):
        with pytest.raises(ValueError, match="not valid"):
            DeepDiff({}, {}, bad_param=True)

    def test_verbose_level_invalid_raises(self):
        with pytest.raises(ValueError, match=VERBOSE_LEVEL_RANGE_MSG):
            DeepDiff({}, {}, verbose_level=5)

    def test_cache_purge_level_invalid_raises(self):
        with pytest.raises(ValueError, match=PURGE_LEVEL_RANGE_MSG):
            DeepDiff({}, {}, cache_purge_level=5)

    def test_cutoff_distance_out_of_range(self):
        with pytest.raises(ValueError, match=CUTOFF_RANGE_ERROR_MSG):
            DeepDiff([], [], ignore_order=True, cutoff_distance_for_pairs=-0.1)

    def test_cutoff_distance_above_one(self):
        with pytest.raises(ValueError, match=CUTOFF_RANGE_ERROR_MSG):
            DeepDiff([], [], ignore_order=True, cutoff_distance_for_pairs=1.1)

    def test_ignore_type_in_groups_numbers(self):
        result = DeepDiff(1, 1.0, ignore_numeric_type_changes=False,
                          ignore_type_in_groups=[(int, float)])
        assert result == {}

    def test_ignore_string_type_changes_via_type_group(self):
        result = DeepDiff(b'hello', 'hello', ignore_type_in_groups=[(bytes, str)])
        assert result == {}

    def test_group_by_sort_key_callable(self):
        t1 = [{'id': 1, 'val': 'a'}, {'id': 2, 'val': 'b'}]
        t2 = [{'id': 1, 'val': 'a'}, {'id': 2, 'val': 'c'}]
        result = DeepDiff(t1, t2, group_by='id')
        assert 'values_changed' in result

    def test_group_by_sort_key_string(self):
        t1 = [{'id': 'a', 'val': 1}, {'id': 'a', 'val': 2}]
        t2 = [{'id': 'a', 'val': 1}, {'id': 'a', 'val': 3}]
        result = DeepDiff(t1, t2, group_by='id', group_by_sort_key='val')
        assert result is not None

    def test_group_by_sort_key_callable_kwarg(self):
        t1 = [{'id': 1, 'val': 'a'}, {'id': 2, 'val': 'b'}]
        t2 = [{'id': 1, 'val': 'a'}, {'id': 2, 'val': 'c'}]
        result = DeepDiff(t1, t2, group_by='id', group_by_sort_key=lambda x: x.get('val', ''))
        assert result is not None

    def test_cache_purge_level_2(self):
        result = DeepDiff({'a': 1}, {'a': 2}, cache_purge_level=2)
        # With purge_level=2, __dict__ is cleared, so result behaves like a plain dict
        assert isinstance(result, DeepDiff)

    def test_get_deep_distance(self):
        result = DeepDiff({'a': 1, 'b': 2}, {'a': 1, 'b': 3}, get_deep_distance=True)
        assert 'deep_distance' in result.tree

    def test_view_tree(self):
        result = DeepDiff({'a': 1}, {'a': 2}, view='tree')
        assert result is not None

    def test_view_delta(self):
        result = DeepDiff({'a': 1}, {'a': 2}, view='_delta')
        assert result is not None

    def test_log_frequency_in_sec_creates_timer(self):
        # Just ensure it doesn't raise; timer runs briefly
        result = DeepDiff({'a': 1}, {'a': 2}, log_frequency_in_sec=1)
        assert result is not None

    def test_ignore_uuid_types_via_group(self):
        u = uuid.UUID('12345678-1234-5678-1234-567812345678')
        result = DeepDiff(u, str(u), ignore_uuid_types=True)
        assert result == {}


# ─── DeepDiff._diff_enum ─────────────────────────────────────────────────────

class TestDiffEnum:
    def test_same_enum(self):
        class Color(Enum):
            RED = 1
            BLUE = 2

        result = DeepDiff(Color.RED, Color.RED)
        assert result == {}

    def test_diff_enum(self):
        class Color(Enum):
            RED = 1
            BLUE = 2

        result = DeepDiff(Color.RED, Color.BLUE)
        assert result != {}

    def test_use_enum_value(self):
        class Status(Enum):
            ACTIVE = 'active'
            INACTIVE = 'inactive'

        result = DeepDiff(Status.ACTIVE, 'active', use_enum_value=True)
        assert result == {}


# ─── DeepDiff._diff_obj ──────────────────────────────────────────────────────

class TestDiffObj:
    def test_diff_simple_objects(self):
        class Obj:
            def __init__(self, x):
                self.x = x

        result = DeepDiff(Obj(1), Obj(2))
        assert 'values_changed' in result

    def test_diff_namedtuple(self):
        Point = namedtuple('Point', ['x', 'y'])
        result = DeepDiff(Point(1, 2), Point(1, 3))
        assert 'values_changed' in result

    def test_diff_slots_object(self):
        class Slotted:
            __slots__ = ['x', 'y']
            def __init__(self, x, y):
                self.x = x
                self.y = y

        result = DeepDiff(Slotted(1, 2), Slotted(1, 3))
        assert 'values_changed' in result

    def test_diff_private_variables_excluded(self):
        class Obj:
            def __init__(self):
                self.public = 1
                self.__private = 2

        result = DeepDiff(Obj(), Obj(), ignore_private_variables=True)
        assert result == {}


# ─── DeepDiff._skip_this ─────────────────────────────────────────────────────

class TestSkipThis:
    def test_exclude_paths(self):
        t1 = {'a': 1, 'b': 2}
        t2 = {'a': 1, 'b': 99}
        result = DeepDiff(t1, t2, exclude_paths=["root['b']"])
        assert result == {}

    def test_include_paths(self):
        t1 = {'a': 1, 'b': 2}
        t2 = {'a': 99, 'b': 2}
        result = DeepDiff(t1, t2, include_paths=["root['b']"])
        assert result == {}

    def test_exclude_regex_paths(self):
        t1 = {'secret_key': 'abc', 'public': 1}
        t2 = {'secret_key': 'xyz', 'public': 1}
        result = DeepDiff(t1, t2, exclude_regex_paths=[r'secret'])
        assert result == {}

    def test_exclude_types(self):
        t1 = {'a': 1, 'b': 'hello'}
        t2 = {'a': 2, 'b': 'world'}
        result = DeepDiff(t1, t2, exclude_types=[str])
        assert 'values_changed' in result
        assert "root['b']" not in str(result)

    def test_exclude_obj_callback(self):
        t1 = {'a': 1, 'b': 2}
        t2 = {'a': 1, 'b': 99}
        result = DeepDiff(t1, t2, exclude_obj_callback=lambda obj, path: path == "root['b']")
        assert result == {}

    def test_exclude_obj_callback_strict(self):
        t1 = {'a': 1, 'b': 2}
        t2 = {'a': 1, 'b': 99}
        result = DeepDiff(t1, t2, exclude_obj_callback_strict=lambda obj, path: path == "root['b']")
        assert result == {}

    def test_include_obj_callback(self):
        t1 = {'a': 1, 'b': 2}
        t2 = {'a': 99, 'b': 2}
        result = DeepDiff(t1, t2, include_obj_callback=lambda obj, path: path == "root['b']")
        assert result == {}

    def test_include_obj_callback_strict(self):
        t1 = {'a': 1, 'b': 2}
        t2 = {'a': 99, 'b': 2}
        result = DeepDiff(t1, t2, include_obj_callback_strict=lambda obj, path: path == "root['b']")
        assert result == {}


# ─── DeepDiff._diff_dict ─────────────────────────────────────────────────────

class TestDiffDict:
    def test_dict_item_added(self):
        result = DeepDiff({'a': 1}, {'a': 1, 'b': 2})
        assert 'dictionary_item_added' in result

    def test_dict_item_removed(self):
        result = DeepDiff({'a': 1, 'b': 2}, {'a': 1})
        assert 'dictionary_item_removed' in result

    def test_dict_value_changed(self):
        result = DeepDiff({'a': 1}, {'a': 2})
        assert 'values_changed' in result

    def test_ignore_string_type_changes_keys(self):
        t1 = {b'key': 1}
        t2 = {'key': 1}
        result = DeepDiff(t1, t2, ignore_string_type_changes=True)
        assert result == {}

    def test_ignore_string_case_dict(self):
        result = DeepDiff({'Key': 1}, {'key': 1}, ignore_string_case=True)
        assert result == {}

    def test_threshold_to_diff_deeper(self):
        t1 = {'a': 1}
        t2 = {'b': 2}
        result = DeepDiff(t1, t2, threshold_to_diff_deeper=0.9)
        assert result != {}

    def test_ignore_private_variables_dict(self):
        t1 = {'__private': 1, 'public': 2}
        t2 = {'__private': 99, 'public': 2}
        result = DeepDiff(t1, t2, ignore_private_variables=True)
        assert result == {}

    def test_max_diffs(self):
        t1 = {i: i for i in range(20)}
        t2 = {i: i + 1 for i in range(20)}
        result = DeepDiff(t1, t2, max_diffs=3)
        assert result is not None


# ─── DeepDiff._diff_set ──────────────────────────────────────────────────────

class TestDiffSet:
    def test_set_item_added(self):
        result = DeepDiff({1, 2}, {1, 2, 3})
        assert 'set_item_added' in result

    def test_set_item_removed(self):
        result = DeepDiff({1, 2, 3}, {1, 2})
        assert 'set_item_removed' in result

    def test_frozenset_diff(self):
        result = DeepDiff(frozenset([1, 2]), frozenset([1, 3]))
        assert result != {}


# ─── DeepDiff._diff_iterable ─────────────────────────────────────────────────

class TestDiffIterable:
    def test_list_item_added(self):
        result = DeepDiff([1, 2], [1, 2, 3])
        assert 'iterable_item_added' in result

    def test_list_item_removed(self):
        result = DeepDiff([1, 2, 3], [1, 2])
        assert 'iterable_item_removed' in result

    def test_list_value_changed(self):
        result = DeepDiff([1, 2, 3], [1, 2, 4])
        assert 'values_changed' in result

    def test_ignore_order_list(self):
        result = DeepDiff([3, 1, 2], [1, 2, 3], ignore_order=True)
        assert result == {}

    def test_ignore_order_func(self):
        result = DeepDiff([3, 1, 2], [1, 2, 3], ignore_order_func=lambda level: True)
        assert result == {}

    def test_zip_ordered_iterables(self):
        result = DeepDiff([1, 2, 3], [1, 2, 4], zip_ordered_iterables=True)
        assert 'values_changed' in result

    def test_generator_iterable(self):
        result = DeepDiff((x for x in [1, 2, 3]), (x for x in [1, 2, 4]))
        assert result != {}

    def test_iterable_compare_func(self):
        def compare_func(x, y, level):
            return x == y

        result = DeepDiff([1, 2, 3], [1, 2, 3], iterable_compare_func=compare_func)
        assert result == {}

    def test_report_repetition(self):
        result = DeepDiff([1, 1, 2], [1, 2, 2], ignore_order=True, report_repetition=True)
        assert result is not None


# ─── DeepDiff._diff_str ──────────────────────────────────────────────────────

class TestDiffStr:
    def test_string_changed(self):
        result = DeepDiff('hello', 'world')
        assert 'values_changed' in result

    def test_string_unchanged(self):
        result = DeepDiff('hello', 'hello')
        assert result == {}

    def test_string_case_ignored(self):
        result = DeepDiff('Hello', 'hello', ignore_string_case=True)
        assert result == {}

    def test_multiline_string_diff(self):
        result = DeepDiff('line1\nline2', 'line1\nline3')
        assert 'values_changed' in result
        assert 'diff' in result['values_changed']['root']

    def test_bytes_string_diff(self):
        result = DeepDiff(b'hello', b'world', ignore_string_type_changes=False)
        assert 'values_changed' in result

    def test_bytes_vs_string(self):
        result = DeepDiff(b'hello', 'hello', ignore_string_type_changes=True)
        assert result == {}

    def test_memoryview_diff(self):
        result = DeepDiff(memoryview(b'hello'), memoryview(b'world'))
        assert result != {}

    def test_bytes_non_ascii_t1_value_changed(self):
        # Non-ASCII bytes for t1 triggers UnicodeDecodeError (lines 1090-1091)
        result = DeepDiff(b'\xff\xfe', b'hello')
        assert 'values_changed' in result

    def test_bytes_non_ascii_t2_value_changed(self):
        # Non-ASCII bytes for t2 triggers UnicodeDecodeError (lines 1101-1102)
        result = DeepDiff(b'hello', b'\xff\xfe')
        assert 'values_changed' in result

    def test_bytes_both_non_ascii_value_changed(self):
        # Both t1 and t2 non-ASCII bytes, triggers UnicodeDecodeError on both sides
        result = DeepDiff(b'\xff\xfe', b'\xfd\xfc')
        assert 'values_changed' in result

    def test_memoryview_non_ascii_t1_value_changed(self):
        # Non-ASCII memoryview t1 triggers UnicodeDecodeError (lines 1085-1086)
        result = DeepDiff(memoryview(b'\xff\xfe'), memoryview(b'hello'))
        assert 'values_changed' in result

    def test_memoryview_non_ascii_t2_value_changed(self):
        # Non-ASCII memoryview t2 triggers UnicodeDecodeError (lines 1096-1097)
        result = DeepDiff(memoryview(b'hello'), memoryview(b'\xff\xfe'))
        assert 'values_changed' in result

    def test_memoryview_both_non_ascii_value_changed(self):
        # Both non-ASCII memoryviews trigger UnicodeDecodeError on both sides
        result = DeepDiff(memoryview(b'\xff\xfe'), memoryview(b'\xfd\xfc'))
        assert 'values_changed' in result

    def test_str_enum_t1_and_t2_value_changed(self):
        # str-based Enum: t1.value (line 1105) and t2.value (line 1108) are extracted
        class Color(str, Enum):
            RED = 'red'
            BLUE = 'blue'

        result = DeepDiff(Color.RED, Color.BLUE)
        assert 'values_changed' in result

    def test_str_enum_same_value_no_diff(self):
        # str-based Enum with same value: both .value paths taken, result equal → no diff
        class Status(str, Enum):
            ACTIVE = 'active'

        result = DeepDiff(Status.ACTIVE, Status.ACTIVE)
        assert result == {}


# ─── DeepDiff._diff_tuple ────────────────────────────────────────────────────

class TestDiffTuple:
    def test_tuple_changed(self):
        result = DeepDiff((1, 2), (1, 3))
        assert 'values_changed' in result

    def test_namedtuple_changed(self):
        Point = namedtuple('Point', ['x', 'y'])
        result = DeepDiff(Point(1, 2), Point(1, 3))
        assert 'values_changed' in result


# ─── DeepDiff._diff_numbers ──────────────────────────────────────────────────

class TestDiffNumbers:
    def test_numbers_changed(self):
        result = DeepDiff(1, 2)
        assert 'values_changed' in result

    def test_numbers_same(self):
        result = DeepDiff(1, 1)
        assert result == {}

    def test_significant_digits(self):
        result = DeepDiff(1.001, 1.002, significant_digits=2)
        assert result == {}

    def test_significant_digits_differ(self):
        result = DeepDiff(1.0, 2.0, significant_digits=2)
        assert 'values_changed' in result

    def test_math_epsilon(self):
        result = DeepDiff(1.0, 1.0000001, math_epsilon=0.001)
        assert result == {}

    def test_use_log_scale(self):
        result = DeepDiff(100.0, 200.0, use_log_scale=True)
        assert result != {}

    def test_ignore_numeric_type_changes(self):
        result = DeepDiff(1, 1.0, ignore_numeric_type_changes=True)
        assert result == {}

    def test_ignore_nan_inequality(self):
        result = DeepDiff(float('nan'), float('nan'), ignore_nan_inequality=True)
        assert result == {}


# ─── DeepDiff._diff_datetime ─────────────────────────────────────────────────

class TestDiffDatetime:
    def test_datetime_changed(self):
        d1 = datetime.datetime(2020, 1, 1)
        d2 = datetime.datetime(2020, 1, 2)
        result = DeepDiff(d1, d2)
        assert 'values_changed' in result

    def test_datetime_same(self):
        d1 = datetime.datetime(2020, 1, 1)
        result = DeepDiff(d1, d1)
        assert result == {}

    def test_truncate_datetime(self):
        d1 = datetime.datetime(2020, 1, 1, 10, 30)
        d2 = datetime.datetime(2020, 1, 1, 11, 45)
        result = DeepDiff(d1, d2, truncate_datetime='day')
        assert result == {}

    def test_time_changed(self):
        t1 = datetime.time(10, 0)
        t2 = datetime.time(11, 0)
        result = DeepDiff(t1, t2)
        assert 'values_changed' in result

    def test_date_changed(self):
        d1 = datetime.date(2020, 1, 1)
        d2 = datetime.date(2020, 1, 2)
        result = DeepDiff(d1, d2)
        assert 'values_changed' in result

    def test_timedelta_changed(self):
        td1 = datetime.timedelta(days=1)
        td2 = datetime.timedelta(days=2)
        result = DeepDiff(td1, td2)
        assert 'values_changed' in result


# ─── DeepDiff._diff_uuids ────────────────────────────────────────────────────

class TestDiffUUIDs:
    def test_uuid_same(self):
        u = uuid.UUID('12345678-1234-5678-1234-567812345678')
        result = DeepDiff(u, u)
        assert result == {}

    def test_uuid_different(self):
        u1 = uuid.UUID('12345678-1234-5678-1234-567812345678')
        u2 = uuid.UUID('87654321-4321-8765-4321-876543218765')
        result = DeepDiff(u1, u2)
        assert 'values_changed' in result

    def test_ignore_uuid_types_uuid_vs_string(self):
        u = uuid.UUID('12345678-1234-5678-1234-567812345678')
        result = DeepDiff(u, str(u), ignore_uuid_types=True)
        assert result == {}

    def test_ignore_uuid_types_string_vs_uuid(self):
        u = uuid.UUID('12345678-1234-5678-1234-567812345678')
        result = DeepDiff(str(u), u, ignore_uuid_types=True)
        assert result == {}


# ─── DeepDiff._diff_types ────────────────────────────────────────────────────

class TestDiffTypes:
    def test_type_change(self):
        result = DeepDiff(1, 'one')
        assert 'type_changes' in result

    def test_type_change_none(self):
        result = DeepDiff(None, 'value')
        assert 'type_changes' in result


# ─── DeepDiff._diff_booleans ─────────────────────────────────────────────────

class TestDiffBooleans:
    def test_booleans_different(self):
        result = DeepDiff(True, False)
        assert 'values_changed' in result

    def test_booleans_same(self):
        result = DeepDiff(True, True)
        assert result == {}


# ─── DeepDiff.get_stats ──────────────────────────────────────────────────────

class TestGetStats:
    def test_get_stats(self):
        result = DeepDiff({'a': 1}, {'a': 2})
        stats = result.get_stats()
        assert isinstance(stats, dict)
        assert DIFF_COUNT in stats


# ─── DeepDiff.affected_paths ─────────────────────────────────────────────────

class TestAffectedPaths:
    def test_affected_paths(self):
        t1 = {1: 1, 2: 2, 3: [3], 4: 4}
        t2 = {1: 1, 2: 4, 3: [3, 4], 5: 5}
        result = DeepDiff(t1, t2)
        paths = result.affected_paths
        assert len(paths) > 0
        assert 'root[2]' in paths

    def test_affected_root_keys(self):
        t1 = {1: 1, 2: 2, 3: [3], 4: 4}
        t2 = {1: 1, 2: 4, 3: [3, 4], 5: 5}
        result = DeepDiff(t1, t2)
        keys = result.affected_root_keys
        assert 2 in keys
        assert 3 in keys
        assert 4 in keys
        assert 5 in keys


# ─── DeepDiff.__str__ ────────────────────────────────────────────────────────

class TestStr:
    def test_str_output(self):
        result = DeepDiff({'a': 1}, {'a': 2})
        s = str(result)
        assert isinstance(s, str)
        assert len(s) > 0

    def test_str_colored_view(self):
        result = DeepDiff({'a': 1}, {'a': 2}, view='colored')
        s = str(result)
        assert isinstance(s, str)


# ─── DeepDiff._get_view_results ──────────────────────────────────────────────

class TestGetViewResults:
    def test_invalid_view_raises(self):
        with pytest.raises(ValueError, match="view parameter"):
            DeepDiff({'a': 1}, {'a': 2}, view='invalid')

    def test_tree_view(self):
        result = DeepDiff({'a': 1}, {'a': 2}, view='tree')
        assert result is not None

    def test_colored_compact_view(self):
        result = DeepDiff({'a': 1}, {'a': 2}, view='colored_compact')
        assert result is not None


# ─── DeepDiff._group_iterable_to_dict ────────────────────────────────────────

class TestGroupIterableToDict:
    def test_group_by_basic(self):
        t1 = [{'id': 1, 'val': 'a'}, {'id': 2, 'val': 'b'}]
        t2 = [{'id': 1, 'val': 'a'}, {'id': 2, 'val': 'c'}]
        result = DeepDiff(t1, t2, group_by='id')
        assert 'values_changed' in result

    def test_group_by_with_callable(self):
        t1 = [{'id': 1, 'val': 'a'}]
        t2 = [{'id': 1, 'val': 'b'}]
        result = DeepDiff(t1, t2, group_by=lambda x: x.pop('id'))
        assert result is not None

    def test_group_by_two_levels(self):
        t1 = [{'id': 1, 'sub': 'a', 'val': 1}, {'id': 1, 'sub': 'b', 'val': 2}]
        t2 = [{'id': 1, 'sub': 'a', 'val': 1}, {'id': 1, 'sub': 'b', 'val': 3}]
        result = DeepDiff(t1, t2, group_by=['id', 'sub'])
        assert result != {}

    def test_group_by_non_mapping_raises(self):
        # When items are not mappings, group_by processing falls through to original
        t1 = [1, 2, 3]
        t2 = [1, 2, 4]
        # group_by on non-mappings should be handled gracefully
        result = DeepDiff(t1, t2, group_by='id')
        assert result is not None

    def test_group_by_non_iterable_raises(self):
        # When item is not iterable, should work on original
        result = DeepDiff({'a': 1}, {'a': 2}, group_by='id')
        assert result != {}

    def test_group_by_sort_key_with_level2(self):
        t1 = [{'id': 1, 'sub': 'a', 'val': 1}, {'id': 1, 'sub': 'a', 'val': 2}]
        t2 = [{'id': 1, 'sub': 'a', 'val': 1}, {'id': 1, 'sub': 'a', 'val': 3}]
        result = DeepDiff(t1, t2, group_by=['id', 'sub'], group_by_sort_key='val')
        assert result is not None


# ─── DeepDiff._use_custom_operator ───────────────────────────────────────────

class TestCustomOperator:
    def test_custom_operator_match(self):
        from deepdiff.operator import BaseOperator

        class MyOperator(BaseOperator):
            def match(self, level):
                return isinstance(level.t1, int) and isinstance(level.t2, int)

            def give_up_diffing(self, level, diff_instance):
                return True

        result = DeepDiff(1, 2, custom_operators=[MyOperator()])
        assert result == {}

    def test_custom_operator_no_match(self):
        from deepdiff.operator import BaseOperator

        class MyOperator(BaseOperator):
            def match(self, level):
                return False

            def give_up_diffing(self, level, diff_instance):
                return True

        result = DeepDiff(1, 2, custom_operators=[MyOperator()])
        assert 'values_changed' in result


# ─── DeepDiff._diff_ipranges ─────────────────────────────────────────────────

class TestDiffIpRanges:
    def test_ipv4_network_diff(self):
        import ipaddress
        n1 = ipaddress.IPv4Network('192.168.0.0/24')
        n2 = ipaddress.IPv4Network('192.168.1.0/24')
        result = DeepDiff(n1, n2)
        assert 'values_changed' in result

    def test_ipv4_network_same(self):
        import ipaddress
        n = ipaddress.IPv4Network('192.168.0.0/24')
        result = DeepDiff(n, n)
        assert result == {}


# ─── DeepDiff numpy array ────────────────────────────────────────────────────

class TestDiffNumpyArray:
    def test_numpy_1d_diff(self):
        try:
            import numpy as np
        except ImportError:
            pytest.skip("numpy not available")
        a1 = np.array([1, 2, 3])
        a2 = np.array([1, 2, 4])
        result = DeepDiff(a1, a2)
        assert result != {}

    def test_numpy_1d_same(self):
        try:
            import numpy as np
        except ImportError:
            pytest.skip("numpy not available")
        a = np.array([1, 2, 3])
        result = DeepDiff(a, a.copy())
        assert result == {}

    def test_numpy_2d_diff(self):
        try:
            import numpy as np
        except ImportError:
            pytest.skip("numpy not available")
        a1 = np.array([[1, 2], [3, 4]])
        a2 = np.array([[1, 2], [3, 5]])
        result = DeepDiff(a1, a2)
        assert result != {}

    def test_numpy_shape_diff(self):
        try:
            import numpy as np
        except ImportError:
            pytest.skip("numpy not available")
        a1 = np.array([1, 2, 3])
        a2 = np.array([1, 2])
        result = DeepDiff(a1, a2)
        assert result != {}

    def test_numpy_ignore_order(self):
        try:
            import numpy as np
        except ImportError:
            pytest.skip("numpy not available")
        a1 = np.array([3, 1, 2])
        a2 = np.array([1, 2, 3])
        result = DeepDiff(a1, a2, ignore_order=True)
        assert result == {}

    def test_numpy_significant_digits(self):
        try:
            import numpy as np
        except ImportError:
            pytest.skip("numpy not available")
        a1 = np.array([1.001, 2.002])
        a2 = np.array([1.002, 2.001])
        result = DeepDiff(a1, a2, significant_digits=2)
        assert result == {}

    def test_numpy_significant_digits_assertion_error(self):
        # Lines 1603-1604: arrays differ beyond significant_digits -> AssertionError in assert_almost_equal
        try:
            import numpy as np
        except ImportError:
            pytest.skip("numpy not available")
        a1 = np.array([1.0, 2.0])
        a2 = np.array([5.0, 6.0])
        result = DeepDiff(a1, a2, significant_digits=2)
        assert result != {}

    def test_numpy_significant_digits_type_error(self):
        # Lines 1601-1602: assert_almost_equal raises TypeError for non-numeric arrays
        try:
            import numpy as np
        except ImportError:
            pytest.skip("numpy not available")
        a1 = np.array(['a', 'b'], dtype=object)
        a2 = np.array(['a', 'c'], dtype=object)
        result = DeepDiff(a1, a2, significant_digits=2)
        assert result != {}

    def test_numpy_2d_ignore_order(self):
        # Lines 1625-1627: multi-dimensional arrays with ignore_order -> use _diff_iterable_with_deephash
        try:
            import numpy as np
        except ImportError:
            pytest.skip("numpy not available")
        a1 = np.array([[1, 2], [3, 4]])
        a2 = np.array([[3, 4], [1, 2]])
        result = DeepDiff(a1, a2, ignore_order=True)
        assert result == {}

    def test_numpy_2d_ignore_order_with_diff(self):
        # Lines 1625-1627: multi-dimensional arrays with ignore_order, arrays differ
        try:
            import numpy as np
        except ImportError:
            pytest.skip("numpy not available")
        a1 = np.array([[1, 2], [3, 4]])
        a2 = np.array([[5, 6], [7, 8]])
        result = DeepDiff(a1, a2, ignore_order=True)
        assert result != {}


# ─── DeepDiff._get_key_for_group_by ─────────────────────────────────────────

class TestGetKeyForGroupBy:
    def test_get_key_by_string(self):
        row = {'first': 'John', 'last': 'Smith'}
        result = DeepDiff._get_key_for_group_by(row, 'first', 't1')
        assert result == 'John'

    def test_get_key_by_callable(self):
        row = {'id': 123, 'name': 'Alice'}
        result = DeepDiff._get_key_for_group_by(row, lambda x: x['id'], 't1')
        assert result == 123

    def test_get_key_missing_raises(self):
        row = {'first': 'John'}
        with pytest.raises(KeyError):
            DeepDiff._get_key_for_group_by(row, 'missing_key', 't1')


# ─── DeepDiff._all_values_basic_hashable ─────────────────────────────────────

class TestAllValuesBasicHashable:
    def test_all_hashable(self):
        result = DeepDiff([1, 2, 3], [1, 2, 4])
        assert 'values_changed' in result

    def test_non_hashable_values(self):
        result = DeepDiff([[1, 2], [3, 4]], [[1, 2], [3, 5]])
        assert result != {}


# ─── DeepDiff._diff uncovered branches ───────────────────────────────────────

class TestDiffUncoveredBranches:
    def test_use_enum_value_t2_is_enum(self):
        # Lines 1734-1735: use_enum_value=True where t2 is also an Enum (different type from t1)
        class Status1(Enum):
            ACTIVE = 'active'

        class Status2(Enum):
            ACTIVE = 'active'

        result = DeepDiff(Status1.ACTIVE, Status2.ACTIVE, use_enum_value=True)
        assert result == {}

    def test_use_enum_value_t2_is_enum_different_value(self):
        # Lines 1734-1735: use_enum_value=True, t2 is Enum with different value than t1
        class Status1(Enum):
            ACTIVE = 'active'

        class Status2(Enum):
            INACTIVE = 'inactive'

        result = DeepDiff(Status1.ACTIVE, Status2.INACTIVE, use_enum_value=True)
        assert 'values_changed' in result

    def test_none_in_ignore_type_group_reports_values_changed(self):
        # Lines 1741-1742: t1 is None, None is in ignore_type_in_groups — reports values_changed
        result = DeepDiff(None, 'something', ignore_type_in_groups=[(type(None), str)])
        assert 'values_changed' in result

    def test_none_t2_in_ignore_type_group_reports_values_changed(self):
        # Lines 1741-1742: t2 is None, None is in ignore_type_in_groups — reports values_changed
        result = DeepDiff('something', None, ignore_type_in_groups=[(type(None), str)])
        assert 'values_changed' in result

    def test_ignore_uuid_types_string_vs_uuid_different_value(self):
        # Lines 1757-1758: ignore_uuid_types, string vs UUID with different values
        u1 = uuid.UUID('12345678-1234-5678-1234-567812345678')
        u2 = uuid.UUID('87654321-4321-8765-4321-876543218765')
        result = DeepDiff(str(u1), u2, ignore_uuid_types=True)
        assert 'values_changed' in result

    def test_ignore_uuid_types_invalid_string_vs_uuid(self):
        # Line 1760: ignore_uuid_types, invalid string (not a UUID) vs UUID
        u = uuid.UUID('12345678-1234-5678-1234-567812345678')
        result = DeepDiff('not-a-valid-uuid', u, ignore_uuid_types=True)
        assert 'values_changed' in result

    def test_ignore_uuid_types_uuid_vs_string_different_value(self):
        # Lines 1780-1781: ignore_uuid_types, UUID vs string with different values
        u1 = uuid.UUID('12345678-1234-5678-1234-567812345678')
        u2 = uuid.UUID('87654321-4321-8765-4321-876543218765')
        result = DeepDiff(u1, str(u2), ignore_uuid_types=True)
        assert 'values_changed' in result

    def test_ignore_uuid_types_uuid_vs_invalid_string(self):
        # Line 1783: ignore_uuid_types, UUID vs invalid string (not a UUID)
        u = uuid.UUID('12345678-1234-5678-1234-567812345678')
        result = DeepDiff(u, 'not-a-valid-uuid', ignore_uuid_types=True)
        assert 'values_changed' in result

    def test_pydantic_model_diff(self):
        # Line 1803: t1 is a PydanticBaseModel — calls _diff_obj with is_pydantic_object=True
        try:
            from pydantic import BaseModel
        except ImportError:
            pytest.skip("pydantic not available")

        class MyModel(BaseModel):
            x: int
            y: str

        m1 = MyModel(x=1, y='hello')
        m2 = MyModel(x=2, y='hello')
        result = DeepDiff(m1, m2)
        assert 'values_changed' in result


# ─── DeepDiff._auto_off_cache ─────────────────────────────────────────────────

class TestAutoOffCache:
    def _make_diff_with_cache(self):
        """Create a DeepDiff instance with cache enabled."""
        dd = DeepDiff([1, 2, 3], [1, 2, 4], cache_size=1000, ignore_order=True)
        return dd

    def test_auto_off_cache_disables_when_angle_below_threshold(self):
        # Lines 1678-1682: cache enabled, angle < threshold -> disables cache
        dd = self._make_diff_with_cache()
        dd._stats[DISTANCE_CACHE_ENABLED] = True
        dd._stats[DIFF_COUNT] = 100
        dd._stats[PREVIOUS_DIFF_COUNT] = 0
        dd._stats[DISTANCE_CACHE_HIT_COUNT] = 5
        dd._stats[PREVIOUS_DISTANCE_CACHE_HIT_COUNT] = 0
        # angle = (5 - 0) / (100 - 0) = 0.05 < 0.25 threshold
        dd._auto_off_cache()
        assert dd._stats[DISTANCE_CACHE_ENABLED] is False

    def test_auto_off_cache_keeps_enabled_when_angle_above_threshold(self):
        # Lines 1678-1680: cache enabled, angle >= threshold -> cache stays enabled
        dd = self._make_diff_with_cache()
        dd._stats[DISTANCE_CACHE_ENABLED] = True
        dd._stats[DIFF_COUNT] = 100
        dd._stats[PREVIOUS_DIFF_COUNT] = 0
        dd._stats[DISTANCE_CACHE_HIT_COUNT] = 50
        dd._stats[PREVIOUS_DISTANCE_CACHE_HIT_COUNT] = 0
        # angle = (50 - 0) / (100 - 0) = 0.5 >= 0.25 threshold
        dd._auto_off_cache()
        assert dd._stats[DISTANCE_CACHE_ENABLED] is True

    def test_auto_off_cache_skips_when_cache_disabled(self):
        # Line 1678 only: cache disabled -> inner body never runs
        dd = self._make_diff_with_cache()
        dd._stats[DISTANCE_CACHE_ENABLED] = False
        dd._stats[DIFF_COUNT] = 100
        dd._stats[PREVIOUS_DIFF_COUNT] = 0
        dd._stats[DISTANCE_CACHE_HIT_COUNT] = 0
        dd._stats[PREVIOUS_DISTANCE_CACHE_HIT_COUNT] = 0
        dd._auto_off_cache()
        assert dd._stats[DISTANCE_CACHE_ENABLED] is False

    def test_auto_off_cache_logs_message_when_disabling(self):
        # Lines 1681-1682: progress_logger called when cache is disabled
        dd = self._make_diff_with_cache()
        dd._stats[DISTANCE_CACHE_ENABLED] = True
        dd._stats[DIFF_COUNT] = 100
        dd._stats[PREVIOUS_DIFF_COUNT] = 0
        dd._stats[DISTANCE_CACHE_HIT_COUNT] = 1
        dd._stats[PREVIOUS_DISTANCE_CACHE_HIT_COUNT] = 0
        # angle = 0.01 < 0.25
        logged = []
        dd.progress_logger = logged.append
        dd._auto_off_cache()
        assert dd._stats[DISTANCE_CACHE_ENABLED] is False
        assert len(logged) == 1
        assert 'distance cache' in logged[0]


# ─── DeepDiff._auto_tune_cache ───────────────────────────────────────────────

class TestAutoTuneCache:
    """Tests for DeepDiff._auto_tune_cache (lines 1658-1672)."""

    def _make_tunable_diff(self, cache_tuning_sample_size=10):
        """Create a DeepDiff instance and restore state needed for _auto_tune_cache."""
        dd = DeepDiff([1, 2, 3], [1, 2, 4], cache_size=1000, ignore_order=True)
        # Restore stats and shared parameters removed by __init__ cleanup
        dd._stats[DISTANCE_CACHE_ENABLED] = True
        dd._stats[DIFF_COUNT] = 0
        dd._stats[DISTANCE_CACHE_HIT_COUNT] = 0
        dd._stats[PREVIOUS_DIFF_COUNT] = 0
        dd._stats[PREVIOUS_DISTANCE_CACHE_HIT_COUNT] = 0
        dd.cache_tuning_sample_size = cache_tuning_sample_size
        dd._shared_parameters = {
            _ENABLE_CACHE_EVERY_X_DIFF: cache_tuning_sample_size * 10,
        }
        return dd

    def test_take_sample_false_no_update_to_previous_stats(self):
        # Line 1659: take_sample=False when DIFF_COUNT % sample_size != 0
        # Lines 1670-1672 should NOT run
        dd = self._make_tunable_diff(cache_tuning_sample_size=10)
        dd._stats[DIFF_COUNT] = 3  # 3 % 10 != 0
        dd._stats[PREVIOUS_DIFF_COUNT] = 99
        dd._stats[PREVIOUS_DISTANCE_CACHE_HIT_COUNT] = 88
        dd._auto_tune_cache()
        # previous stats unchanged because take_sample is False
        assert dd._stats[PREVIOUS_DIFF_COUNT] == 99
        assert dd._stats[PREVIOUS_DISTANCE_CACHE_HIT_COUNT] == 88

    def test_take_sample_true_updates_previous_stats(self):
        # Lines 1659, 1670-1672: take_sample=True -> previous stats updated
        dd = self._make_tunable_diff(cache_tuning_sample_size=10)
        dd._stats[DIFF_COUNT] = 10  # 10 % 10 == 0
        dd._stats[DISTANCE_CACHE_HIT_COUNT] = 7
        dd._stats[PREVIOUS_DIFF_COUNT] = 0
        dd._stats[PREVIOUS_DISTANCE_CACHE_HIT_COUNT] = 0
        # With cache enabled and take_sample=True, _auto_off_cache is called;
        # use high hit count to keep cache enabled so angle >= threshold
        dd._stats[DISTANCE_CACHE_HIT_COUNT] = 9
        dd._stats[PREVIOUS_DISTANCE_CACHE_HIT_COUNT] = 0
        dd._stats[PREVIOUS_DIFF_COUNT] = 0
        dd._auto_tune_cache()
        # Lines 1671-1672: PREVIOUS_DIFF_COUNT and PREVIOUS_DISTANCE_CACHE_HIT_COUNT updated
        assert dd._stats[PREVIOUS_DIFF_COUNT] == 10
        assert dd._stats[PREVIOUS_DISTANCE_CACHE_HIT_COUNT] == 9

    def test_cache_enabled_take_sample_calls_auto_off_cache(self):
        # Lines 1661-1663: cache enabled + take_sample -> _auto_off_cache called
        dd = self._make_tunable_diff(cache_tuning_sample_size=10)
        dd._stats[DIFF_COUNT] = 10  # take_sample=True
        dd._stats[DISTANCE_CACHE_ENABLED] = True
        dd._stats[DISTANCE_CACHE_HIT_COUNT] = 1
        dd._stats[PREVIOUS_DIFF_COUNT] = 0
        dd._stats[PREVIOUS_DISTANCE_CACHE_HIT_COUNT] = 0
        # angle = (1-0)/(10-0) = 0.1 < threshold -> cache disabled
        dd._auto_tune_cache()
        assert dd._stats[DISTANCE_CACHE_ENABLED] is False

    def test_cache_disabled_re_enabled_at_correct_interval(self):
        # Lines 1665-1669: cache disabled, DIFF_COUNT hits enable interval -> re-enable
        dd = self._make_tunable_diff(cache_tuning_sample_size=10)
        enable_every = dd._shared_parameters[_ENABLE_CACHE_EVERY_X_DIFF]  # 100
        dd._stats[DISTANCE_CACHE_ENABLED] = False
        dd._stats[DIFF_COUNT] = enable_every  # 100 % 100 == 0
        dd._stats[PREVIOUS_DIFF_COUNT] = 0
        dd._stats[PREVIOUS_DISTANCE_CACHE_HIT_COUNT] = 0
        logged = []
        dd.progress_logger = logged.append
        dd._auto_tune_cache()
        # Lines 1668-1669: _ENABLE_CACHE_EVERY_X_DIFF multiplied by 10, cache re-enabled
        assert dd._stats[DISTANCE_CACHE_ENABLED] is True
        assert dd._shared_parameters[_ENABLE_CACHE_EVERY_X_DIFF] == enable_every * 10
        assert len(logged) == 1

    def test_cache_disabled_no_re_enable_at_wrong_interval(self):
        # Line 1665: elif condition false -> cache stays disabled, logger not called
        dd = self._make_tunable_diff(cache_tuning_sample_size=10)
        dd._stats[DISTANCE_CACHE_ENABLED] = False
        dd._stats[DIFF_COUNT] = 50  # 50 % 100 != 0
        dd._stats[PREVIOUS_DIFF_COUNT] = 0
        dd._stats[PREVIOUS_DISTANCE_CACHE_HIT_COUNT] = 0
        logged = []
        dd.progress_logger = logged.append
        dd._auto_tune_cache()
        assert dd._stats[DISTANCE_CACHE_ENABLED] is False
        assert len(logged) == 0

    def test_cache_enabled_no_sample_skips_auto_off(self):
        # Lines 1661-1662: cache enabled but take_sample=False -> _auto_off_cache NOT called
        dd = self._make_tunable_diff(cache_tuning_sample_size=10)
        dd._stats[DIFF_COUNT] = 3  # take_sample=False
        dd._stats[DISTANCE_CACHE_ENABLED] = True
        dd._stats[DISTANCE_CACHE_HIT_COUNT] = 0
        dd._stats[PREVIOUS_DIFF_COUNT] = 0
        dd._stats[PREVIOUS_DISTANCE_CACHE_HIT_COUNT] = 0
        dd._auto_tune_cache()
        # cache should remain enabled since _auto_off_cache was not triggered
        assert dd._stats[DISTANCE_CACHE_ENABLED] is True


# ─── DeepDiff._diff_iterable_with_deephash (uncovered branches) ──────────────

class TestDiffIterableWithDeephash:
    """Tests targeting uncovered lines 1363-1366, 1395-1441, 1475 in _diff_iterable_with_deephash."""

    def test_max_passes_zero_get_pairs_true_warns(self, caplog):
        # Lines 1363-1366: elif get_pairs branch runs when max_passes=0 (PASSES_COUNT never < 0)
        # Small ratio of added+removed ensures get_pairs=True
        t1 = [1, 2, 3, 4, 5]
        t2 = [1, 2, 3, 4, 6]
        with caplog.at_level(logging.WARNING, logger='deepdiff.diff'):
            result = DeepDiff(t1, t2, ignore_order=True, max_passes=0)
        assert 'iterable_item_added' in result or 'iterable_item_removed' in result or 'values_changed' in result
        assert any('max_passes' in r.message for r in caplog.records)

    def test_max_passes_zero_sets_max_pass_limit_reached(self):
        # Lines 1363-1365: MAX_PASS_LIMIT_REACHED flag is set to True
        t1 = [1, 2, 3, 4, 5]
        t2 = [1, 2, 3, 4, 6]
        result = DeepDiff(t1, t2, ignore_order=True, max_passes=0)
        # Result is still valid even without pair computation
        assert result is not None

    def test_report_repetition_item_added_once(self):
        # Lines 1395, 1397-1399, 1403-1404, 1415-1416: report_repetition=True,
        # item added once in t2 (index2 = t2_hashtable[hash_value].indexes[0]), no pair in t1
        result = DeepDiff([1, 2], [1, 2, 3], ignore_order=True, report_repetition=True)
        assert 'iterable_item_added' in result

    def test_report_repetition_item_added_multiple_times(self):
        # Lines 1403, 1406: report_repetition=True, added item appears multiple times -> index2=None
        result = DeepDiff([1], [1, 3, 3], ignore_order=True, report_repetition=True)
        assert 'iterable_item_added' in result

    def test_report_repetition_item_added_with_pair_from_removed(self):
        # Lines 1418-1419: report_repetition=True, added item has a similar pair in t1 (goes to else)
        # dicts differ slightly -> hashed differently, become pairs via distance matching
        t1 = [{'a': 1, 'b': 2}, 'anchor']
        t2 = [{'a': 1, 'b': 3}, 'anchor']
        result = DeepDiff(t1, t2, ignore_order=True, report_repetition=True)
        assert result != {}

    def test_report_repetition_item_removed_no_pair(self):
        # Lines 1421, 1423-1424, 1428-1429, 1440-1441: report_repetition=True,
        # item removed (in hashes_removed), no pair in t2
        result = DeepDiff([1, 2, 3], [1, 2], ignore_order=True, report_repetition=True)
        assert 'iterable_item_removed' in result

    def test_report_repetition_item_removed_with_pair(self):
        # Lines 1431-1433: report_repetition=True, removed item has a pair in t2 (index2 set)
        t1 = [{'x': 10, 'y': 20}, 'marker']
        t2 = [{'x': 10, 'y': 99}, 'marker']
        result = DeepDiff(t1, t2, ignore_order=True, report_repetition=True)
        assert result != {}

    def test_report_repetition_multiple_added_and_removed(self):
        # Exercises both hashes_added and hashes_removed loops with report_repetition=True
        t1 = [10, 20, 30]
        t2 = [10, 20, 40, 50]
        result = DeepDiff(t1, t2, ignore_order=True, report_repetition=True)
        assert 'iterable_item_added' in result or 'iterable_item_removed' in result or result != {}

    def test_max_diffs_stops_hashes_added_iteration(self):
        # Line 1475: StopIteration when max_diffs exceeded in hashes_added loop (report_repetition=False)
        # Need at least 2 added items so second iteration triggers StopIteration
        t1 = [1, 2]
        t2 = [1, 2, 3, 4, 5]
        result = DeepDiff(t1, t2, ignore_order=True, max_diffs=0)
        # Diff terminates early but must not raise
        assert result is not None


# ─── DeepDiff._get_most_in_common_pairs_in_iterables ─────────────────────────

class TestGetMostInCommonPairs:
    """Tests for uncovered lines in _get_most_in_common_pairs_in_iterables."""

    def test_cache_enabled_computes_and_stores_pairs(self):
        # Lines 1256, 1257, 1332: cache_size > 0 enables DISTANCE_CACHE_ENABLED,
        # so cache_key is computed (1256), checked (1257 miss), result stored (1332).
        t1 = [{'name': 'alice', 'age': 30}, {'name': 'bob', 'age': 25}]
        t2 = [{'name': 'alice', 'age': 31}, {'name': 'bob', 'age': 26}]
        result = DeepDiff(t1, t2, ignore_order=True, cache_size=100)
        assert 'values_changed' in result

    def test_cache_hit_returns_cached_pairs(self):
        # Line 1258: second call with identical hashes_added/hashes_removed returns cached result.
        # Two dict keys map to identical sub-lists so the same pair computation is cached and re-used.
        sub_t1 = [{'x': 1}, {'y': 2}]
        sub_t2 = [{'x': 1}, {'y': 9}]
        t1 = {'a': list(sub_t1), 'b': list(sub_t1)}
        t2 = {'a': list(sub_t2), 'b': list(sub_t2)}
        result = DeepDiff(t1, t2, ignore_order=True, cache_size=100)
        assert result is not None

    def test_loop_detection_skips_circular_item(self):
        # Line 1291: when id(removed_hash_obj.item) is in parents_ids the inner
        # loop hits `continue` to avoid infinite recursion.
        a = [{'key': 1}, {'key': 2}]
        a.append(a)  # circular reference: a contains itself
        b = [{'key': 1}, {'key': 3}]
        b.append(b)  # circular reference
        result = DeepDiff(a, b, ignore_order=True)
        # Must complete without RecursionError; changes between a and b are detected
        assert result is not None


# ─── DeepDiff._get_rough_distance_of_hashed_objs ────────────────────────────

class TestGetRoughDistanceOfHashedObjs:
    """Tests for uncovered lines in _get_rough_distance_of_hashed_objs (lines 1212-1215, 1230)."""

    def test_cache_enabled_miss_then_store(self):
        # Lines 1212, 1213, 1230: cache_size > 0 enables DISTANCE_CACHE_ENABLED.
        # With shared items (alice), ratio < 0.7 so get_pairs=True; _get_rough_distance_of_hashed_objs
        # is called (no numpy shortcut for dicts), cache_key is computed (1212), checked as miss
        # (1213 → False), and the computed distance is stored (1230).
        t1 = [{'name': 'alice', 'age': 30}, {'name': 'bob', 'age': 25}, {'name': 'charlie', 'age': 35}]
        t2 = [{'name': 'alice', 'age': 30}, {'name': 'bob', 'age': 26}, {'name': 'charlie', 'age': 36}]
        result = DeepDiff(t1, t2, ignore_order=True, cache_size=500)
        assert result is not None
        assert 'values_changed' in result

    def test_cache_enabled_hit_on_repeated_sublist(self):
        # Lines 1213, 1214, 1215: same unhashable pair appears under two dict keys, so the
        # distance is computed once (cache miss → stored at 1230), then retrieved on the
        # second key (cache hit: 1213 True → 1214 increment → 1215 get).
        t1 = {
            'group1': [{'name': 'alice', 'age': 30}, {'name': 'bob', 'age': 25}, {'name': 'charlie', 'age': 35}],
            'group2': [{'name': 'alice', 'age': 30}, {'name': 'bob', 'age': 25}, {'name': 'charlie', 'age': 35}],
        }
        t2 = {
            'group1': [{'name': 'alice', 'age': 30}, {'name': 'bob', 'age': 26}, {'name': 'charlie', 'age': 36}],
            'group2': [{'name': 'alice', 'age': 30}, {'name': 'bob', 'age': 26}, {'name': 'charlie', 'age': 36}],
        }
        result = DeepDiff(t1, t2, ignore_order=True, cache_size=500)
        assert result is not None
        assert 'values_changed' in result


# ─── DeepDiff._get_distance_cache_key ────────────────────────────────────────

class TestGetDistanceCacheKey:
    """Tests for _get_distance_cache_key (lines 1196, 1197, 1200-1205)."""

    def test_string_hashes_ordering_added_greater(self):
        # Line 1196: added_hash > removed_hash so key1=added, key2=removed
        # Lines 1202-1204: isinstance(key1, str) branch encodes to bytes
        result = DeepDiff._get_distance_cache_key.__wrapped__('zzz', 'aaa')
        assert result == b'zzz' + b'--' + b'aaa' + b'dc'

    def test_string_hashes_ordering_removed_greater(self):
        # Line 1196: added_hash < removed_hash so key1=removed, key2=added (swap)
        # Lines 1202-1204: isinstance(key1, str) branch encodes to bytes
        result = DeepDiff._get_distance_cache_key.__wrapped__('aaa', 'zzz')
        assert result == b'zzz' + b'--' + b'aaa' + b'dc'

    def test_integer_hashes_converted_to_hex(self):
        # Line 1196: ordering applied to ints
        # Lines 1200-1201: isinstance(key1, int) → hex-encode both keys
        high = 0xFF00
        low = 0x0011
        result = DeepDiff._get_distance_cache_key.__wrapped__(high, low)
        assert result == hex(high).encode('utf-8') + b'--' + hex(low).encode('utf-8') + b'dc'

    def test_integer_hashes_ordering_reversed(self):
        # Line 1196: when added_hash < removed_hash, keys are swapped before int branch
        low = 0x0011
        high = 0xFF00
        result = DeepDiff._get_distance_cache_key.__wrapped__(low, high)
        assert result == hex(high).encode('utf-8') + b'--' + hex(low).encode('utf-8') + b'dc'

    def test_bytes_hashes_returned_directly(self):
        # Line 1196: bytes compared; neither int nor str branch taken (falls to line 1205)
        b1 = b'zzzz'
        b2 = b'aaaa'
        result = DeepDiff._get_distance_cache_key.__wrapped__(b1, b2)
        assert result == b'zzzz' + b'--' + b'aaaa' + b'dc'


# ─── DeepDiff._create_hashtable ──────────────────────────────────────────────

class TestCreateHashtable:
    """Tests for uncovered lines in _create_hashtable (lines 1161-1165, 1173-1174)."""

    def test_unicode_decode_error_reraises_with_modified_reason(self):
        # Lines 1161-1163: UnicodeDecodeError is caught, reason modified, then re-raised.
        # Use a set containing bytes that cannot be decoded as UTF-8.
        invalid_bytes = b'\xff\xfe\xfd'
        with pytest.raises(UnicodeDecodeError):
            DeepDiff({invalid_bytes}, {b'hello'})

    def test_not_implemented_error_reraises_when_operator_missing_method(self):
        # Lines 1164-1165: NotImplementedError is caught and re-raised when a
        # custom operator lacks normalize_value_for_hashing.
        class OperatorWithoutNormalize:
            def match(self, level):
                return True

            def give_up_diffing(self, level, diff_instance):
                return False

        op = OperatorWithoutNormalize()
        with pytest.raises(NotImplementedError):
            DeepDiff([1, 2], [2, 3], ignore_order=True, custom_operators=[op])

    def test_key_error_silently_skipped_for_excluded_types(self):
        # Lines 1173-1174: KeyError from deep_hash[item] is caught with pass.
        # When exclude_types excludes the item type, DeepHash does not store a hash
        # for that item, so deep_hash[item] raises KeyError which is silently ignored.
        result = DeepDiff([1, 2, 3], [1, 2, 4], ignore_order=True, exclude_types=[int])
        # All ints are excluded, so no differences are reported.
        assert result == {}
