import math
import datetime
import pytest
import numpy as np

from deepdiff import DeepDiff
from deepdiff.distance import (
    _get_item_length,
    _get_numbers_distance,
    _numpy_div,
    numpy_apply_log_keep_sign,
    logarithmic_similarity,
    logarithmic_distance,
    _get_numpy_array_distance,
    _get_datetime_distance,
    _get_date_distance,
    _get_timedelta_distance,
    _get_time_distance,
    get_numeric_types_distance,
    MATH_LOG_OFFSET,
)
from deepdiff.helper import not_found


class TestGetItemLength:
    def test_empty_dict(self):
        assert _get_item_length({}) == 0

    def test_simple_dict_with_number(self):
        assert _get_item_length({'a': 1}) == 1

    def test_simple_dict_with_string(self):
        assert _get_item_length({'key': 'value'}) == 1

    def test_nested_dict(self):
        result = _get_item_length({'a': {'b': 1}})
        assert result == 1

    def test_number_directly(self):
        assert _get_item_length(42) == 1

    def test_string_directly(self):
        assert _get_item_length('hello') == 1

    def test_list_of_numbers(self):
        assert _get_item_length([1, 2, 3]) == 3

    def test_empty_list(self):
        assert _get_item_length([]) == 0

    def test_type_class(self):
        assert _get_item_length(int) == 1

    def test_object_with_dict(self):
        class Obj:
            def __init__(self):
                self.x = 1
                self.y = 2
        obj = Obj()
        result = _get_item_length(obj)
        assert result >= 2

    def test_dict_with_underscore_key_skipped(self):
        assert _get_item_length({'_internal': 1}) == 0

    def test_dict_deep_distance_key_skipped(self):
        assert _get_item_length({'deep_distance': 0.5}) == 0

    def test_dict_new_path_key_skipped(self):
        assert _get_item_length({'new_path': 'some.path'}) == 0

    def test_dict_old_type_key_skipped(self):
        assert _get_item_length({'old_type': int}) == 0

    def test_dict_old_value_key_skipped(self):
        assert _get_item_length({'old_value': 1}) == 0

    def test_iterable_items_added_at_indexes_deduped(self):
        # Deduplication: same integer value appears twice, should count once
        val = 42
        item = {
            'iterable_items_added_at_indexes': {
                'root': {0: val, 1: val}
            }
        }
        # val is the same object at both indexes - after dedup only 1 remains
        result_deduped = _get_item_length(item)
        # Confirm it's less than or equal to non-deduped count
        item_no_dedup = {
            'iterable_items_added_at_indexes': {
                'root': {0: 1, 1: 2}  # different objects
            }
        }
        result_no_dedup = _get_item_length(item_no_dedup)
        assert result_deduped <= result_no_dedup

    def test_iterable_items_removed_at_indexes_deduped(self):
        val = 10
        item = {
            'iterable_items_removed_at_indexes': {
                'root': {0: val, 1: val}
            }
        }
        result_deduped = _get_item_length(item)
        item_no_dedup = {
            'iterable_items_removed_at_indexes': {
                'root': {0: 10, 1: 20}  # different objects
            }
        }
        result_no_dedup = _get_item_length(item_no_dedup)
        assert result_deduped <= result_no_dedup

    def test_list_of_strings(self):
        assert _get_item_length(['a', 'b']) == 2

    def test_nested_list(self):
        assert _get_item_length([[1, 2], [3]]) == 3


class TestGetNumbersDistance:
    def test_equal_numbers(self):
        assert _get_numbers_distance(5, 5) == 0

    def test_zero_and_zero(self):
        assert _get_numbers_distance(0, 0) == 0

    def test_symmetry(self):
        d1 = _get_numbers_distance(3, 7)
        d2 = _get_numbers_distance(7, 3)
        assert abs(d1 - d2) < 1e-10

    def test_positive_numbers(self):
        result = _get_numbers_distance(1.0, 2.0)
        assert 0 < result <= 1

    def test_max_clamp(self):
        result = _get_numbers_distance(1.0, 1000.0, max_=1)
        assert result <= 1

    def test_use_log_scale(self):
        result = _get_numbers_distance(1.0, 10.0, use_log_scale=True)
        assert result >= 0

    def test_log_scale_equal_numbers(self):
        result = _get_numbers_distance(5.0, 5.0, use_log_scale=True)
        assert result == 0

    def test_log_scale_distance_negative_returns_zero(self):
        # logarithmic_distance shouldn't be negative but guard is there
        result = _get_numbers_distance(1.0, 1.0, use_log_scale=True)
        assert result == 0

    def test_integer_inputs_converted_to_float(self):
        result = _get_numbers_distance(1, 3)
        assert isinstance(result, float)

    def test_both_negative_equal(self):
        assert _get_numbers_distance(-5, -5) == 0

    def test_divisor_zero_returns_max(self):
        # When num1 + num2 == 0 (e.g. -1 and 1 with max_=2), divisor could be 0
        # num1=-1, num2=1 -> num1+num2=0 -> divisor=0 -> return max_
        result = _get_numbers_distance(-1, 1, max_=1)
        assert result == 1


class TestNumpyDiv:
    def test_basic_division(self):
        a = np.array([4.0, 6.0])
        b = np.array([2.0, 3.0])
        result = _numpy_div(a, b)
        np.testing.assert_array_almost_equal(result, [2.0, 2.0])

    def test_zero_denominator_replaced(self):
        a = np.array([4.0, 0.0])
        b = np.array([0.0, 0.0])
        result = _numpy_div(a, b, replace_inf_with=1)
        # where b==0, out=replace_inf_with except where a==b
        assert result[0] == 1.0  # 4/0 -> 1
        assert result[1] == 0.0  # 0/0 -> 0 (a==b)

    def test_same_values_zero_distance(self):
        a = np.array([3.0, 3.0])
        b = np.array([3.0, 3.0])
        result = _numpy_div(a, b)
        np.testing.assert_array_equal(result, [0.0, 0.0])

    def test_custom_replace_inf_with(self):
        a = np.array([1.0])
        b = np.array([0.0])
        result = _numpy_div(a, b, replace_inf_with=99.0)
        assert result[0] == 99.0


class TestNumpyApplyLogKeepSign:
    def test_positive_values(self):
        arr = np.array([1.0, math.e - MATH_LOG_OFFSET])
        result = numpy_apply_log_keep_sign(arr)
        assert result[0] > 0

    def test_negative_values_keep_sign(self):
        arr = np.array([-1.0])
        result = numpy_apply_log_keep_sign(arr)
        assert result[0] < 0

    def test_zero_value(self):
        arr = np.array([0.0])
        result = numpy_apply_log_keep_sign(arr)
        # log(0 + offset) with sign 0 -> should be near log(offset) but copysign with 0 gives +0.0
        assert math.isfinite(result[0])

    def test_custom_offset(self):
        arr = np.array([0.0])
        result1 = numpy_apply_log_keep_sign(arr, offset=1e-5)
        result2 = numpy_apply_log_keep_sign(arr, offset=1e-10)
        # Larger offset gives a less-negative log, so smaller absolute value
        # log(1e-5) ~ -11.5, log(1e-10) ~ -23.0; copysign with +0 makes both positive
        assert result1[0] < result2[0]


class TestLogarithmicDistance:
    def test_equal_values(self):
        result = logarithmic_distance(5.0, 5.0)
        assert result == pytest.approx(0.0)

    def test_different_values(self):
        result = logarithmic_distance(1.0, 10.0)
        assert result > 0

    def test_integer_inputs(self):
        result = logarithmic_distance(1, 100)
        assert isinstance(result, float)
        assert result > 0

    def test_symmetry(self):
        d1 = logarithmic_distance(2.0, 8.0)
        d2 = logarithmic_distance(8.0, 2.0)
        assert d1 == pytest.approx(d2)


class TestLogarithmicSimilarity:
    def test_similar_values(self):
        assert logarithmic_similarity(5.0, 5.5, threshold=0.1)

    def test_dissimilar_values(self):
        assert not logarithmic_similarity(1.0, 1000.0, threshold=0.1)

    def test_custom_threshold(self):
        assert logarithmic_similarity(1.0, 1.05, threshold=0.5)


class TestGetNumpyArrayDistance:
    def test_equal_arrays(self):
        a = np.array([1.0, 2.0, 3.0])
        result = _get_numpy_array_distance(a, a)
        np.testing.assert_array_equal(result, [0.0, 0.0, 0.0])

    def test_different_arrays(self):
        a = np.array([1.0, 2.0])
        b = np.array([3.0, 4.0])
        result = _get_numpy_array_distance(a, b)
        assert all(r >= 0 for r in result)
        assert all(r <= 1 for r in result)

    def test_max_clip(self):
        a = np.array([1.0])
        b = np.array([1000.0])
        result = _get_numpy_array_distance(a, b, max_=0.5)
        assert result[0] <= 0.5

    def test_use_log_scale(self):
        a = np.array([1.0, 10.0])
        b = np.array([2.0, 20.0])
        result = _get_numpy_array_distance(a, b, use_log_scale=True)
        assert all(r >= 0 for r in result)

    def test_log_scale_threshold_zeros(self):
        a = np.array([1.0])
        b = np.array([1.01])
        result = _get_numpy_array_distance(a, b, use_log_scale=True, log_scale_similarity_threshold=1.0)
        # Small difference should be zeroed out
        assert result[0] == 0.0


class TestGetDatetimeDistance:
    def test_equal_datetimes(self):
        dt = datetime.datetime(2023, 1, 1, 12, 0, 0)
        result = _get_datetime_distance(dt, dt, max_=1, use_log_scale=False, log_scale_similarity_threshold=0.1)
        assert result == 0

    def test_different_datetimes(self):
        dt1 = datetime.datetime(2023, 1, 1)
        dt2 = datetime.datetime(2023, 6, 1)
        result = _get_datetime_distance(dt1, dt2, max_=1, use_log_scale=False, log_scale_similarity_threshold=0.1)
        assert 0 < result <= 1


class TestGetDateDistance:
    def test_equal_dates(self):
        d = datetime.date(2023, 1, 1)
        result = _get_date_distance(d, d, max_=1, use_log_scale=False, log_scale_similarity_threshold=0.1)
        assert result == 0

    def test_different_dates(self):
        d1 = datetime.date(2023, 1, 1)
        d2 = datetime.date(2023, 12, 31)
        result = _get_date_distance(d1, d2, max_=1, use_log_scale=False, log_scale_similarity_threshold=0.1)
        assert 0 < result <= 1


class TestGetTimedeltaDistance:
    def test_equal_timedeltas(self):
        td = datetime.timedelta(hours=1)
        result = _get_timedelta_distance(td, td, max_=1, use_log_scale=False, log_scale_similarity_threshold=0.1)
        assert result == 0

    def test_different_timedeltas(self):
        td1 = datetime.timedelta(hours=1)
        td2 = datetime.timedelta(hours=10)
        result = _get_timedelta_distance(td1, td2, max_=1, use_log_scale=False, log_scale_similarity_threshold=0.1)
        assert 0 < result <= 1


class TestGetTimeDistance:
    def test_equal_times(self):
        t = datetime.time(12, 0, 0)
        result = _get_time_distance(t, t, max_=1, use_log_scale=False, log_scale_similarity_threshold=0.1)
        assert result == 0

    def test_different_times(self):
        t1 = datetime.time(8, 0, 0)
        t2 = datetime.time(20, 0, 0)
        result = _get_time_distance(t1, t2, max_=1, use_log_scale=False, log_scale_similarity_threshold=0.1)
        assert 0 < result <= 1


class TestGetNumericTypesDistance:
    def test_numbers(self):
        result = get_numeric_types_distance(1.0, 2.0, max_=1)
        assert 0 < result <= 1

    def test_integers(self):
        result = get_numeric_types_distance(1, 1, max_=1)
        assert result == 0

    def test_datetime(self):
        dt1 = datetime.datetime(2023, 1, 1)
        dt2 = datetime.datetime(2023, 6, 1)
        result = get_numeric_types_distance(dt1, dt2, max_=1)
        assert 0 < result <= 1

    def test_date(self):
        d1 = datetime.date(2023, 1, 1)
        d2 = datetime.date(2023, 12, 31)
        result = get_numeric_types_distance(d1, d2, max_=1)
        assert 0 < result <= 1

    def test_timedelta(self):
        td1 = datetime.timedelta(hours=1)
        td2 = datetime.timedelta(hours=5)
        result = get_numeric_types_distance(td1, td2, max_=1)
        assert 0 < result <= 1

    def test_time(self):
        t1 = datetime.time(8, 0, 0)
        t2 = datetime.time(16, 0, 0)
        result = get_numeric_types_distance(t1, t2, max_=1)
        assert 0 < result <= 1

    def test_non_numeric_returns_not_found(self):
        result = get_numeric_types_distance('a', 'b', max_=1)
        assert result is not_found

    def test_mixed_types_returns_not_found(self):
        result = get_numeric_types_distance(1.0, 'b', max_=1)
        assert result is not_found


class TestDeepDiffDistanceMixin:
    def test_get_rough_distance_equal(self):
        diff = DeepDiff({'a': 1}, {'a': 1}, get_deep_distance=True)
        assert diff.tree.get('deep_distance') == 0

    def test_get_rough_distance_different(self):
        diff = DeepDiff({'a': 1}, {'a': 2}, get_deep_distance=True)
        assert 0 < diff.tree['deep_distance'] <= 1

    def test_get_rough_distance_numeric_types(self):
        diff = DeepDiff(1, 2, get_deep_distance=True)
        assert 0 < diff.tree['deep_distance'] <= 1

    def test_get_rough_distance_with_ignore_order(self):
        diff = DeepDiff([1, 2, 3], [3, 2, 1], ignore_order=True, get_deep_distance=True)
        assert diff.tree.get('deep_distance') == 0

    def test_get_rough_distance_ignore_order_different(self):
        diff = DeepDiff([1, 2, 3], [1, 2, 4], ignore_order=True, get_deep_distance=True)
        assert diff.tree['deep_distance'] > 0

    def test_precalculate_distance_by_custom_compare_func(self):
        from deepdiff.helper import CannotCompare

        def compare_func(x, y, level=None):
            if isinstance(x, str) or isinstance(y, str):
                raise CannotCompare
            return abs(x - y) < 2

        diff = DeepDiff([1, 2, 10], [2, 3, 11], ignore_order=True, iterable_compare_func=compare_func)
        # just verifying it doesn't raise
        assert diff is not None

    def test_get_rough_distance_with_numpy_arrays(self):
        t1 = [1.0, 2.0, 3.0]
        t2 = [1.5, 2.5, 3.5]
        diff = DeepDiff(t1, t2, ignore_order=True, get_deep_distance=True)
        assert diff.tree['deep_distance'] >= 0

    def test_get_rough_distance_log_scale(self):
        diff = DeepDiff({'a': 1.0}, {'a': 2.0}, get_deep_distance=True, use_log_scale=True)
        assert diff.tree['deep_distance'] >= 0

    def test_deep_diff_delta_view(self):
        from deepdiff.helper import DELTA_VIEW
        diff = DeepDiff({'a': 1}, {'a': 2}, view=DELTA_VIEW, get_deep_distance=True)
        assert diff.tree['deep_distance'] is not None
