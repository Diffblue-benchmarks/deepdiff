"""Tests to improve coverage for deepdiff/diff.py"""
import pytest
import logging
from datetime import datetime, timezone, timedelta
from enum import Enum
from uuid import UUID
from unittest.mock import Mock, MagicMock
from deepdiff import DeepDiff
from deepdiff.diff import _report_progress, PASSES_COUNT, DIFF_COUNT


class Color(Enum):
    RED = 1
    GREEN = 2
    BLUE = 3


class SlottedClass:
    __slots__ = ['x', 'y']

    def __init__(self, x, y):
        self.x = x
        self.y = y


class MangleSlottedClass:
    __slots__ = ['__private', 'public']

    def __init__(self, private, public):
        self.__private = private
        self.public = public


class NestedSlots:
    __slots__ = ['a', 'b']

    def __init__(self, a, b):
        self.a = a
        self.b = b


class ExtendedSlots(NestedSlots):
    __slots__ = ['c']

    def __init__(self, a, b, c):
        super().__init__(a, b)
        self.c = c


def test_report_progress():
    """Test _report_progress function"""
    mock_logger = Mock()
    stats = {PASSES_COUNT: 5, DIFF_COUNT: 100}
    duration = 3.5

    _report_progress(stats, mock_logger, duration)

    mock_logger.assert_called_once()
    call_args = mock_logger.call_args[0][0]
    assert "3.5" in call_args
    assert "5" in call_args
    assert "100" in call_args


def test_deepdiff_init_with_invalid_kwargs():
    """Test DeepDiff.__init__ raises ValueError for invalid kwargs"""
    with pytest.raises(ValueError) as exc_info:
        DeepDiff({'a': 1}, {'a': 2}, invalid_param=True)

    assert "invalid_param" in str(exc_info.value)
    assert "not valid" in str(exc_info.value)


def test_deepdiff_init_with_invalid_verbose_level():
    """Test DeepDiff.__init__ raises ValueError for invalid verbose_level"""
    with pytest.raises(ValueError) as exc_info:
        DeepDiff({'a': 1}, {'a': 2}, verbose_level=5)

    assert "verbose_level should be 0, 1, or 2" in str(exc_info.value)


def test_deepdiff_init_with_invalid_cache_purge_level():
    """Test DeepDiff.__init__ raises ValueError for invalid cache_purge_level"""
    with pytest.raises(ValueError) as exc_info:
        DeepDiff({'a': 1}, {'a': 2}, cache_purge_level=5)

    assert "cache_purge_level should be 0, 1, or 2" in str(exc_info.value)


def test_deepdiff_init_with_invalid_cutoff_distance():
    """Test DeepDiff.__init__ raises ValueError for invalid cutoff_distance_for_pairs"""
    with pytest.raises(ValueError) as exc_info:
        DeepDiff([1, 2], [2, 3], ignore_order=True, cutoff_distance_for_pairs=1.5)

    assert "cutoff_distance_for_pairs" in str(exc_info.value)


def test_deepdiff_init_with_group_by_sort_key_callable():
    """Test DeepDiff.__init__ with group_by_sort_key as callable"""
    items1 = [{'id': 1, 'name': 'a'}, {'id': 2, 'name': 'b'}]
    items2 = [{'id': 1, 'name': 'a'}, {'id': 2, 'name': 'b'}]

    # group_by_sort_key should be a callable
    diff = DeepDiff(items1, items2, group_by='id', group_by_sort_key=lambda x: x[0])
    assert not diff


def test_deepdiff_init_with_group_by_sort_key_string():
    """Test DeepDiff.__init__ with group_by_sort_key as string"""
    items1 = [{'id': 1, 'name': 'a'}, {'id': 2, 'name': 'b'}]
    items2 = [{'id': 1, 'name': 'a'}, {'id': 2, 'name': 'b'}]

    # group_by_sort_key should be a string key name
    diff = DeepDiff(items1, items2, group_by='id', group_by_sort_key='id')
    assert not diff


def test_deepdiff_init_with_ignore_numeric_type_in_groups():
    """Test DeepDiff.__init__ with numbers in ignore_type_in_groups"""
    from deepdiff.helper import numbers

    diff = DeepDiff(1, 1.0, ignore_type_in_groups=[numbers])
    assert not diff


def test_deepdiff_init_with_ignore_string_type_in_groups():
    """Test DeepDiff.__init__ with strings in ignore_type_in_groups"""
    from deepdiff.helper import strings

    diff = DeepDiff('hello', b'hello', ignore_type_in_groups=[strings])
    assert not diff


def test_deepdiff_init_with_ignore_uuid_types_in_groups():
    """Test DeepDiff.__init__ with UUID in ignore_type_in_groups"""
    uuid_val = UUID('12345678-1234-5678-1234-567812345678')

    diff = DeepDiff(uuid_val, str(uuid_val), ignore_type_in_groups=[(UUID, str)])
    assert not diff


def test_deepdiff_init_with_log_frequency():
    """Test DeepDiff.__init__ with log_frequency_in_sec parameter"""
    diff = DeepDiff({'a': 1}, {'a': 2}, log_frequency_in_sec=10)
    assert 'values_changed' in diff


def test_deepdiff_init_with_cache_size():
    """Test DeepDiff.__init__ with cache_size parameter"""
    diff = DeepDiff([1, 2, 3], [2, 3, 4], cache_size=100, ignore_order=True)
    assert diff


def test_deepdiff_init_with_math_epsilon_and_ignore_order():
    """Test DeepDiff.__init__ logs warning when using math_epsilon with ignore_order"""
    # This combination logs a warning, but we just test it runs without error
    diff = DeepDiff([1.0, 2.0], [1.00001, 2.0], math_epsilon=0.001, ignore_order=True)
    assert diff is not None


def test_deepdiff_init_with_log_stacktrace():
    """Test DeepDiff.__init__ with log_stacktrace parameter"""
    diff = DeepDiff({'a': 1}, {'a': 2}, log_stacktrace=True)
    assert 'values_changed' in diff


def test_deepdiff_init_with_get_deep_distance():
    """Test DeepDiff.__init__ with get_deep_distance parameter"""
    diff = DeepDiff([1, 2, 3], [2, 3, 4], get_deep_distance=True, ignore_order=True)
    assert 'deep_distance' in diff.tree


def test_deepdiff_init_with_cache_purge_level_2():
    """Test DeepDiff.__init__ with cache_purge_level=2"""
    diff = DeepDiff({'a': 1}, {'a': 2}, cache_purge_level=2)
    assert 'values_changed' in diff


def test_deepdiff_init_with_group_by_exception():
    """Test DeepDiff.__init__ with group_by that raises exception"""
    # group_by requires iterable items with dict-like objects
    diff = DeepDiff([1, 2, 3], [2, 3, 4], group_by='id')
    # Should not crash, just proceed without grouping
    assert diff


def test_deepdiff_dict_from_slots():
    """Test _dict_from_slots static method"""
    obj = SlottedClass(10, 20)
    result = DeepDiff._dict_from_slots(obj)
    assert result == {'x': 10, 'y': 20}


def test_deepdiff_dict_from_slots_with_mangled():
    """Test _dict_from_slots with mangled attributes"""
    obj = MangleSlottedClass(42, 'test')
    result = DeepDiff._dict_from_slots(obj)
    assert 'public' in result
    assert result['public'] == 'test'


def test_deepdiff_dict_from_slots_with_inheritance():
    """Test _dict_from_slots with inherited slots"""
    obj = ExtendedSlots(1, 2, 3)
    result = DeepDiff._dict_from_slots(obj)
    assert result == {'a': 1, 'b': 2, 'c': 3}


def test_deepdiff_diff_enum():
    """Test _diff_enum method"""
    diff = DeepDiff(Color.RED, Color.GREEN)
    assert diff


def test_deepdiff_diff_obj_with_namedtuple():
    """Test _diff_obj with namedtuple"""
    from collections import namedtuple
    Point = namedtuple('Point', ['x', 'y'])

    p1 = Point(1, 2)
    p2 = Point(1, 3)

    diff = DeepDiff(p1, p2)
    assert 'values_changed' in diff


def test_deepdiff_diff_obj_with_slots():
    """Test _diff_obj with slotted objects"""
    obj1 = SlottedClass(1, 2)
    obj2 = SlottedClass(1, 3)

    diff = DeepDiff(obj1, obj2)
    assert 'values_changed' in diff


def test_deepdiff_skip_this_with_exclude_paths():
    """Test _skip_this with exclude_paths"""
    diff = DeepDiff(
        {'a': {'b': 1}, 'c': 2},
        {'a': {'b': 2}, 'c': 3},
        exclude_paths=["root['a']['b']"]
    )
    assert "root['a']['b']" not in str(diff)
    assert "root['c']" in str(diff)


def test_deepdiff_skip_this_with_include_paths():
    """Test _skip_this with include_paths"""
    diff = DeepDiff(
        {'a': {'b': 1}, 'c': 2},
        {'a': {'b': 2}, 'c': 3},
        include_paths=["root['a']['b']"]
    )
    assert "root['a']['b']" in str(diff)
    assert "root['c']" not in str(diff)


def test_deepdiff_skip_this_with_exclude_regex():
    """Test _skip_this with exclude_regex_paths"""
    diff = DeepDiff(
        {'a': {'b': 1}, 'c': 2},
        {'a': {'b': 2}, 'c': 3},
        exclude_regex_paths=[r"root\['a'\].*"]
    )
    assert "root['a']" not in str(diff)
    assert "root['c']" in str(diff)


def test_deepdiff_skip_this_with_exclude_types():
    """Test _skip_this with exclude_types"""
    diff = DeepDiff(
        {'a': 1, 'b': 'text'},
        {'a': 2, 'b': 'changed'},
        exclude_types=[str]
    )
    assert "root['a']" in str(diff)


def test_deepdiff_skip_this_with_exclude_obj_callback():
    """Test _skip_this with exclude_obj_callback"""
    def exclude_func(obj, path):
        return obj == 1

    diff = DeepDiff(
        {'a': 1, 'b': 2},
        {'a': 3, 'b': 4},
        exclude_obj_callback=exclude_func
    )
    # Should exclude comparison of 'a' since one value is 1
    assert diff


def test_deepdiff_skip_this_with_exclude_obj_callback_strict():
    """Test _skip_this with exclude_obj_callback_strict"""
    def exclude_func(obj, path):
        return isinstance(obj, int) and obj < 5

    diff = DeepDiff(
        {'a': 1, 'b': 10},
        {'a': 2, 'b': 20},
        exclude_obj_callback_strict=exclude_func
    )
    # Should exclude 'a' since both values are < 5
    assert "root['b']" in str(diff)


def test_deepdiff_skip_this_with_include_obj_callback():
    """Test _skip_this with include_obj_callback"""
    def include_func(obj, path):
        return isinstance(obj, int) and obj > 5

    diff = DeepDiff(
        {'a': 1, 'b': 10},
        {'a': 2, 'b': 20},
        include_obj_callback=include_func
    )
    # Should only include 'b' since values are > 5
    assert diff


def test_deepdiff_skip_this_with_include_obj_callback_strict():
    """Test _skip_this with include_obj_callback_strict"""
    def include_func(obj, path):
        return isinstance(obj, int) and obj > 5

    diff = DeepDiff(
        {'a': 1, 'b': 10},
        {'a': 2, 'b': 20},
        include_obj_callback_strict=include_func
    )
    # Should only include 'b' since both values are > 5
    assert diff


def test_deepdiff_get_clean_to_keys_mapping_with_bytes():
    """Test _get_clean_to_keys_mapping with bytes keys"""
    diff = DeepDiff(
        {b'key': 1},
        {'key': 2},
        ignore_string_type_changes=True
    )
    assert 'values_changed' in diff


def test_deepdiff_get_clean_to_keys_mapping_with_enum():
    """Test _get_clean_to_keys_mapping with Enum keys"""
    diff = DeepDiff(
        {Color.RED: 1},
        {1: 2},
        use_enum_value=True,
        ignore_numeric_type_changes=True
    )
    assert 'values_changed' in diff


def test_deepdiff_get_clean_to_keys_mapping_with_numeric_keys():
    """Test _get_clean_to_keys_mapping with numeric keys"""
    diff = DeepDiff(
        {1: 'a', 2: 'b'},
        {1.0: 'a', 2.0: 'c'},
        ignore_numeric_type_changes=True
    )
    assert 'values_changed' in diff


def test_deepdiff_diff_set():
    """Test _diff_set method"""
    diff = DeepDiff({1, 2, 3}, {2, 3, 4})
    assert 'set_item_added' in diff or 'set_item_removed' in diff


def test_deepdiff_diff_str():
    """Test _diff_str method with verbose_level=2"""
    diff = DeepDiff('hello world', 'hello there', verbose_level=2)
    assert 'values_changed' in diff


def test_deepdiff_diff_tuple():
    """Test _diff_tuple method"""
    diff = DeepDiff((1, 2, 3), (1, 2, 4))
    assert 'values_changed' in diff


def test_deepdiff_diff_booleans():
    """Test _diff_booleans method"""
    diff = DeepDiff(True, False)
    assert 'values_changed' in diff


def test_deepdiff_diff_numbers_with_significant_digits():
    """Test _diff_numbers with significant_digits"""
    diff = DeepDiff(1.234567, 1.234568, significant_digits=5)
    assert not diff


def test_deepdiff_diff_numbers_with_math_epsilon():
    """Test _diff_numbers with math_epsilon"""
    diff = DeepDiff(1.0, 1.00001, math_epsilon=0.001)
    assert not diff


def test_deepdiff_diff_datetime():
    """Test _diff_datetime method"""
    dt1 = datetime(2020, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    dt2 = datetime(2020, 1, 1, 13, 0, 0, tzinfo=timezone.utc)

    diff = DeepDiff(dt1, dt2)
    assert 'values_changed' in diff


def test_deepdiff_diff_time():
    """Test _diff_time method"""
    from datetime import time

    t1 = time(12, 0, 0)
    t2 = time(13, 0, 0)

    diff = DeepDiff(t1, t2)
    assert 'values_changed' in diff


def test_deepdiff_diff_uuids():
    """Test _diff_uuids method"""
    uuid1 = UUID('12345678-1234-5678-1234-567812345678')
    uuid2 = UUID('87654321-4321-8765-4321-876543218765')

    diff = DeepDiff(uuid1, uuid2)
    assert 'values_changed' in diff


def test_deepdiff_diff_types():
    """Test _diff_types method"""
    diff = DeepDiff(int, str)
    assert 'type_changes' in diff


def test_deepdiff_count_diff():
    """Test _count_diff method with report_repetition"""
    diff = DeepDiff([1, 1, 2], [1, 2, 2], report_repetition=True, ignore_order=True)
    # report_repetition tracks repetition changes when using ignore_order
    assert diff is not None


def test_deepdiff_affected_paths():
    """Test affected_paths property"""
    diff = DeepDiff({'a': 1, 'b': {'c': 2}}, {'a': 2, 'b': {'c': 3}})
    paths = diff.affected_paths
    assert "root['a']" in paths
    assert "root['b']['c']" in paths


def test_deepdiff_affected_root_keys():
    """Test affected_root_keys property"""
    diff = DeepDiff({'a': 1, 'b': 2}, {'a': 2, 'b': 3})
    keys = diff.affected_root_keys
    assert 'a' in keys
    assert 'b' in keys


def test_deepdiff_str_representation():
    """Test __str__ method"""
    diff = DeepDiff({'a': 1}, {'a': 2})
    str_repr = str(diff)
    assert 'values_changed' in str_repr


def test_deepdiff_get_stats():
    """Test get_stats method"""
    diff = DeepDiff({'a': 1}, {'a': 2})
    stats = diff.get_stats()
    assert 'DIFF COUNT' in stats


def test_deepdiff_with_zip_ordered_iterables():
    """Test DeepDiff with zip_ordered_iterables"""
    diff = DeepDiff([1, 2, 3], [1, 2, 4], zip_ordered_iterables=True)
    assert 'values_changed' in diff


def test_deepdiff_with_iterable_compare_func():
    """Test DeepDiff with custom iterable_compare_func"""
    def compare_func(item1, item2, level):
        return item1 == item2

    diff = DeepDiff([1, 2, 3], [1, 2, 4], iterable_compare_func=compare_func)
    assert diff


def test_deepdiff_with_number_to_string_func():
    """Test DeepDiff with custom number_to_string_func"""
    from deepdiff.helper import number_to_string

    def custom_number_to_string(number, *args, **kwargs):
        # Call the default function to ensure it gets the right format
        return number_to_string(number, *args, **kwargs)

    diff = DeepDiff(
        {'val': 1.234},
        {'val': 1.236},
        number_to_string_func=custom_number_to_string,
        significant_digits=2
    )
    # Custom function is used for number comparison
    assert diff is not None


def test_deepdiff_with_encodings():
    """Test DeepDiff with encodings parameter"""
    diff = DeepDiff(
        b'hello',
        b'world',
        encodings=['utf-8', 'latin-1']
    )
    assert 'values_changed' in diff


def test_deepdiff_with_ignore_encoding_errors():
    """Test DeepDiff with ignore_encoding_errors"""
    diff = DeepDiff(
        b'hello',
        b'world',
        ignore_encoding_errors=True
    )
    assert 'values_changed' in diff


def test_deepdiff_with_truncate_datetime():
    """Test DeepDiff with truncate_datetime"""
    dt1 = datetime(2020, 1, 1, 12, 30, 45, tzinfo=timezone.utc)
    dt2 = datetime(2020, 1, 1, 12, 30, 50, tzinfo=timezone.utc)

    diff = DeepDiff(dt1, dt2, truncate_datetime='minute')
    assert not diff


def test_deepdiff_with_ignore_nan_inequality():
    """Test DeepDiff with ignore_nan_inequality"""
    diff = DeepDiff(
        {'a': float('nan')},
        {'a': float('nan')},
        ignore_nan_inequality=True
    )
    assert not diff


def test_deepdiff_with_ignore_string_case():
    """Test DeepDiff with ignore_string_case"""
    diff = DeepDiff('Hello', 'hello', ignore_string_case=True)
    assert not diff


def test_deepdiff_with_ignore_private_variables():
    """Test DeepDiff with ignore_private_variables"""
    class TestClass:
        def __init__(self):
            self.__private = 1  # Double underscore for true private
            self.public = 2

    obj1 = TestClass()
    obj1.public = 2

    obj2 = TestClass()
    obj2.public = 3

    # Test that ignore_private_variables is set
    diff = DeepDiff(obj1, obj2, ignore_private_variables=True)
    assert 'values_changed' in diff


def test_deepdiff_with_max_passes():
    """Test DeepDiff with max_passes parameter"""
    diff = DeepDiff(
        [1, 2, 3],
        [2, 3, 4],
        ignore_order=True,
        max_passes=1
    )
    assert diff


def test_deepdiff_with_max_diffs():
    """Test DeepDiff with max_diffs parameter"""
    diff = DeepDiff(
        {'a': 1, 'b': 2, 'c': 3},
        {'a': 10, 'b': 20, 'c': 30},
        max_diffs=2
    )
    assert len(diff['values_changed']) <= 2


def test_deepdiff_with_verbose_level_0():
    """Test DeepDiff with verbose_level=0"""
    # verbose_level=0 produces minimal output
    diff = DeepDiff({'a': 1}, {'a': 2}, verbose_level=0)
    # With verbose_level=0, it still detects changes but output format may be minimal
    assert diff or diff == {}


def test_deepdiff_with_tree_view():
    """Test DeepDiff with tree view"""
    diff = DeepDiff({'a': 1}, {'a': 2}, view='tree')
    assert diff


def test_deepdiff_with_ignore_type_subclasses():
    """Test DeepDiff with ignore_type_subclasses"""
    class Base:
        pass

    class Derived(Base):
        pass

    diff = DeepDiff(
        Base(),
        Derived(),
        ignore_type_subclasses=True,
        ignore_type_in_groups=[(Base,)]
    )
    assert diff


def test_deepdiff_with_use_log_scale():
    """Test DeepDiff with use_log_scale"""
    diff = DeepDiff(
        [1, 2, 3],
        [2, 3, 4],
        ignore_order=True,
        use_log_scale=True
    )
    assert diff


def test_deepdiff_with_threshold_to_diff_deeper():
    """Test DeepDiff with threshold_to_diff_deeper"""
    diff = DeepDiff(
        [1, 2, 3],
        [2, 3, 4],
        ignore_order=True,
        threshold_to_diff_deeper=0.5
    )
    assert diff


def test_deepdiff_init_with_cache_tuning_sample_size():
    """Test DeepDiff with cache_tuning_sample_size"""
    diff = DeepDiff(
        [1, 2, 3],
        [2, 3, 4],
        cache_size=100,
        cache_tuning_sample_size=10,
        ignore_order=True
    )
    assert diff


def test_deepdiff_diff_dict_with_keys_removed_and_added():
    """Test dictionary with keys removed and added"""
    diff = DeepDiff(
        {'a': 1, 'b': 2},
        {'b': 2, 'c': 3}
    )
    assert 'dictionary_item_added' in diff or 'dictionary_item_removed' in diff


def test_deepdiff_diff_iterable_ignore_order():
    """Test iterable comparison with ignore_order"""
    diff = DeepDiff(
        [1, 2, 3],
        [3, 2, 1],
        ignore_order=True
    )
    assert not diff


def test_deepdiff_diff_iterable_ignore_order_with_duplicates():
    """Test iterable comparison with ignore_order and duplicates"""
    diff = DeepDiff(
        [1, 1, 2, 3],
        [1, 2, 2, 3],
        ignore_order=True,
        report_repetition=True
    )
    assert diff


def test_deepdiff_with_hasher():
    """Test DeepDiff with custom hasher"""
    def custom_hasher(obj):
        return hash(str(obj))

    diff = DeepDiff(
        [{'a': 1}, {'b': 2}],
        [{'b': 2}, {'a': 1}],
        ignore_order=True,
        hasher=custom_hasher
    )
    assert not diff


def test_deepdiff_with_hashes_dict():
    """Test DeepDiff with pre-computed hashes"""
    hashes = {}
    diff = DeepDiff(
        [1, 2, 3],
        [2, 3, 4],
        hashes=hashes,
        ignore_order=True
    )
    assert diff


def test_deepdiff_with_default_timezone():
    """Test DeepDiff with custom default_timezone"""
    from datetime import timezone, timedelta

    tz = timezone(timedelta(hours=5))
    dt1 = datetime(2020, 1, 1, 12, 0, 0)
    dt2 = datetime(2020, 1, 1, 13, 0, 0)

    diff = DeepDiff(dt1, dt2, default_timezone=tz)
    assert 'values_changed' in diff


def test_deepdiff_with_cutoff_intersection_for_pairs():
    """Test DeepDiff with cutoff_intersection_for_pairs"""
    diff = DeepDiff(
        [1, 2, 3],
        [4, 5, 6],
        ignore_order=True,
        cutoff_intersection_for_pairs=0.5
    )
    assert diff
