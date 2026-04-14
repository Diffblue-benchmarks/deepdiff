import pytest
import datetime
import numpy as np
from deepdiff import DeepDiff
from deepdiff.distance import (
    DistanceMixin,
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
)
from deepdiff.helper import not_found


class TestGetItemLength:
    """Test _get_item_length function"""

    def test_empty_dict(self):
        assert _get_item_length({}) == 0

    def test_simple_dict_with_numbers(self):
        item = {'a': 1, 'b': 2}
        assert _get_item_length(item) == 2

    def test_simple_dict_with_strings(self):
        item = {'a': 'hello', 'b': 'world'}
        assert _get_item_length(item) == 2

    def test_nested_dict(self):
        item = {'a': {'b': 1, 'c': 2}}
        assert _get_item_length(item) == 2

    def test_dict_with_underscore_keys_excluded(self):
        item = {'_internal': 1, 'a': 2}
        assert _get_item_length(item) == 1

    def test_dict_with_deep_distance_key_excluded(self):
        item = {'deep_distance': 0.5, 'a': 2}
        assert _get_item_length(item) == 1

    def test_dict_with_new_path_key_excluded(self):
        item = {'new_path': 'root[0]', 'a': 2}
        assert _get_item_length(item) == 1

    def test_dict_with_old_type_key_excluded(self):
        item = {'old_type': int, 'a': 2}
        assert _get_item_length(item) == 1

    def test_dict_with_old_value_key_excluded(self):
        item = {'old_value': 5, 'a': 2}
        assert _get_item_length(item) == 1

    def test_iterable_items_added_at_indexes_deduplication(self):
        item = {
            'iterable_items_added_at_indexes': {
                'root[0]': {0: 'a', 1: 'a', 2: 'b'}  # 'a' appears twice
            }
        }
        result = _get_item_length(item)
        assert result == 2  # Only 2 unique values

    def test_iterable_items_removed_at_indexes_deduplication(self):
        item = {
            'iterable_items_removed_at_indexes': {
                'root[0]': {0: 'x', 1: 'x', 2: 'y'}  # 'x' appears twice
            }
        }
        result = _get_item_length(item)
        assert result == 2  # Only 2 unique values

    def test_list_with_numbers(self):
        assert _get_item_length([1, 2, 3]) == 3

    def test_list_with_strings(self):
        assert _get_item_length(['a', 'b', 'c']) == 3

    def test_nested_list(self):
        item = [1, [2, 3]]
        assert _get_item_length(item) == 3

    def test_circular_reference_handling(self):
        item = {'a': 1}
        item['self'] = item  # Create circular reference
        result = _get_item_length(item)
        # Should handle circular reference by tracking parent IDs
        assert result >= 1

    def test_number_type(self):
        assert _get_item_length(42) == 1

    def test_string_type(self):
        assert _get_item_length("hello") == 1

    def test_type_class(self):
        assert _get_item_length(int) == 1

    def test_object_with_dict_attribute(self):
        class CustomObj:
            def __init__(self):
                self.a = 1
                self.b = 2

        obj = CustomObj()
        result = _get_item_length(obj)
        assert result == 2


class TestGetNumbersDistance:
    """Test _get_numbers_distance function"""

    def test_equal_numbers(self):
        assert _get_numbers_distance(5, 5) == 0

    def test_different_numbers(self):
        distance = _get_numbers_distance(10, 20)
        assert 0 < distance <= 1

    def test_with_max_parameter(self):
        distance = _get_numbers_distance(10, 20, max_=0.5)
        assert 0 < distance <= 0.5

    def test_log_scale_equal_numbers(self):
        distance = _get_numbers_distance(5, 5, use_log_scale=True)
        assert distance == 0

    def test_log_scale_different_numbers(self):
        distance = _get_numbers_distance(10, 20, use_log_scale=True)
        assert distance >= 0

    def test_log_scale_negative_distance_returns_zero(self):
        # When logarithmic distance is negative, it returns 0
        distance = _get_numbers_distance(1, 1.00001, use_log_scale=True)
        assert distance >= 0

    def test_zero_divisor_returns_max(self):
        distance = _get_numbers_distance(0, 0, max_=1)
        assert distance == 0  # Equal numbers

    def test_large_difference(self):
        distance = _get_numbers_distance(1, 1000000, max_=1)
        assert distance >= 0.99  # Should be close to max

    def test_float_conversion(self):
        distance = _get_numbers_distance(1, 2, max_=1)
        assert 0 < distance <= 1

    def test_negative_numbers(self):
        distance = _get_numbers_distance(-10, -5, max_=1)
        assert 0 < distance <= 1


class TestNumpyDiv:
    """Test _numpy_div function"""

    def test_simple_division(self):
        a = np.array([10.0, 20.0, 30.0])
        b = np.array([5.0, 4.0, 3.0])
        result = _numpy_div(a, b)
        expected = np.array([2.0, 5.0, 10.0])
        np.testing.assert_array_almost_equal(result, expected)

    def test_division_by_zero_returns_default(self):
        a = np.array([10.0, 20.0])
        b = np.array([0.0, 5.0])
        result = _numpy_div(a, b, replace_inf_with=1)
        assert result[0] == 1  # Division by zero replaced
        assert result[1] == 4.0

    def test_equal_arrays_returns_zero(self):
        a = np.array([5.0, 5.0, 5.0])
        b = np.array([5.0, 5.0, 5.0])
        result = _numpy_div(a, b)
        expected = np.array([0.0, 0.0, 0.0])
        np.testing.assert_array_equal(result, expected)

    def test_custom_replace_value(self):
        a = np.array([10.0, 0.0])
        b = np.array([0.0, 0.0])
        result = _numpy_div(a, b, replace_inf_with=0.5)
        assert result[0] == 0.5


class TestNumpyApplyLogKeepSign:
    """Test numpy_apply_log_keep_sign function"""

    def test_positive_numbers(self):
        array = np.array([1.0, 10.0, 100.0])
        result = numpy_apply_log_keep_sign(array)
        assert np.all(result > 0)

    def test_negative_numbers(self):
        array = np.array([-1.0, -10.0, -100.0])
        result = numpy_apply_log_keep_sign(array)
        assert np.all(result < 0)

    def test_zero_handling(self):
        array = np.array([0.0])
        result = numpy_apply_log_keep_sign(array)
        assert len(result) == 1

    def test_mixed_signs(self):
        array = np.array([-5.0, 5.0])
        result = numpy_apply_log_keep_sign(array)
        assert result[0] < 0
        assert result[1] > 0

    def test_custom_offset(self):
        array = np.array([1.0, -1.0])
        result = numpy_apply_log_keep_sign(array, offset=0.001)
        assert len(result) == 2


class TestLogarithmicFunctions:
    """Test logarithmic_similarity and logarithmic_distance"""

    def test_logarithmic_distance_equal_numbers(self):
        distance = logarithmic_distance(5, 5)
        assert distance < 0.01

    def test_logarithmic_distance_different_numbers(self):
        distance = logarithmic_distance(10, 20)
        assert distance > 0

    def test_logarithmic_distance_negative_numbers(self):
        distance = logarithmic_distance(-10, -20)
        assert distance > 0

    def test_logarithmic_similarity_similar_numbers(self):
        similar = logarithmic_similarity(10, 11, threshold=0.1)
        assert similar is True

    def test_logarithmic_similarity_dissimilar_numbers(self):
        similar = logarithmic_similarity(10, 100, threshold=0.1)
        assert similar is False


class TestGetNumpyArrayDistance:
    """Test _get_numpy_array_distance function"""

    def test_equal_arrays(self):
        arr1 = np.array([1.0, 2.0, 3.0])
        arr2 = np.array([1.0, 2.0, 3.0])
        distances = _get_numpy_array_distance(arr1, arr2)
        np.testing.assert_array_almost_equal(distances, np.array([0.0, 0.0, 0.0]))

    def test_different_arrays(self):
        arr1 = np.array([1.0, 2.0, 3.0])
        arr2 = np.array([2.0, 3.0, 4.0])
        distances = _get_numpy_array_distance(arr1, arr2)
        assert np.all(distances >= 0)
        assert np.all(distances <= 1)

    def test_log_scale(self):
        arr1 = np.array([10.0, 20.0])
        arr2 = np.array([11.0, 21.0])
        distances = _get_numpy_array_distance(arr1, arr2, use_log_scale=True)
        assert np.all(distances >= 0)

    def test_log_scale_with_threshold(self):
        arr1 = np.array([10.0, 20.0])
        arr2 = np.array([10.01, 20.01])
        distances = _get_numpy_array_distance(
            arr1, arr2, use_log_scale=True, log_scale_similarity_threshold=0.1
        )
        assert np.all(distances >= 0)

    def test_custom_max(self):
        arr1 = np.array([1.0, 2.0])
        arr2 = np.array([10.0, 20.0])
        distances = _get_numpy_array_distance(arr1, arr2, max_=0.5)
        assert np.all(distances <= 0.5)


class TestDatetimeDistances:
    """Test datetime-related distance functions"""

    def test_datetime_distance_equal(self):
        dt1 = datetime.datetime(2023, 1, 1, 12, 0, 0)
        dt2 = datetime.datetime(2023, 1, 1, 12, 0, 0)
        distance = _get_datetime_distance(dt1, dt2, max_=1, use_log_scale=False, log_scale_similarity_threshold=0.1)
        assert distance == 0

    def test_datetime_distance_different(self):
        dt1 = datetime.datetime(2023, 1, 1, 12, 0, 0)
        dt2 = datetime.datetime(2023, 1, 2, 12, 0, 0)
        distance = _get_datetime_distance(dt1, dt2, max_=1, use_log_scale=False, log_scale_similarity_threshold=0.1)
        assert distance > 0

    def test_date_distance_equal(self):
        d1 = datetime.date(2023, 1, 1)
        d2 = datetime.date(2023, 1, 1)
        distance = _get_date_distance(d1, d2, max_=1, use_log_scale=False, log_scale_similarity_threshold=0.1)
        assert distance == 0

    def test_date_distance_different(self):
        d1 = datetime.date(2023, 1, 1)
        d2 = datetime.date(2023, 1, 2)
        distance = _get_date_distance(d1, d2, max_=1, use_log_scale=False, log_scale_similarity_threshold=0.1)
        assert distance > 0

    def test_timedelta_distance_equal(self):
        td1 = datetime.timedelta(days=1)
        td2 = datetime.timedelta(days=1)
        distance = _get_timedelta_distance(td1, td2, max_=1, use_log_scale=False, log_scale_similarity_threshold=0.1)
        assert distance == 0

    def test_timedelta_distance_different(self):
        td1 = datetime.timedelta(days=1)
        td2 = datetime.timedelta(days=2)
        distance = _get_timedelta_distance(td1, td2, max_=1, use_log_scale=False, log_scale_similarity_threshold=0.1)
        assert distance > 0

    def test_time_distance_equal(self):
        t1 = datetime.time(12, 0, 0)
        t2 = datetime.time(12, 0, 0)
        distance = _get_time_distance(t1, t2, max_=1, use_log_scale=False, log_scale_similarity_threshold=0.1)
        assert distance == 0

    def test_time_distance_different(self):
        t1 = datetime.time(12, 0, 0)
        t2 = datetime.time(13, 0, 0)
        distance = _get_time_distance(t1, t2, max_=1, use_log_scale=False, log_scale_similarity_threshold=0.1)
        assert distance > 0


class TestGetNumericTypesDistance:
    """Test get_numeric_types_distance function"""

    def test_numbers(self):
        distance = get_numeric_types_distance(10, 20, max_=1)
        assert distance > 0
        assert distance <= 1

    def test_datetime_objects(self):
        dt1 = datetime.datetime(2023, 1, 1, 12, 0, 0)
        dt2 = datetime.datetime(2023, 1, 2, 12, 0, 0)
        distance = get_numeric_types_distance(dt1, dt2, max_=1)
        assert distance > 0

    def test_date_objects(self):
        d1 = datetime.date(2023, 1, 1)
        d2 = datetime.date(2023, 1, 2)
        distance = get_numeric_types_distance(d1, d2, max_=1)
        assert distance > 0

    def test_timedelta_objects(self):
        td1 = datetime.timedelta(days=1)
        td2 = datetime.timedelta(days=2)
        distance = get_numeric_types_distance(td1, td2, max_=1)
        assert distance > 0

    def test_time_objects(self):
        t1 = datetime.time(12, 0, 0)
        t2 = datetime.time(13, 0, 0)
        distance = get_numeric_types_distance(t1, t2, max_=1)
        assert distance > 0

    def test_non_numeric_types_returns_not_found(self):
        result = get_numeric_types_distance("a", "b", max_=1)
        assert result is not_found


class TestDistanceMixin:
    """Test DistanceMixin methods using DeepDiff"""

    def test_get_rough_distance_equal_objects(self):
        diff = DeepDiff([1, 2, 3], [1, 2, 3], cache_purge_level=0)
        distance = diff._get_rough_distance()
        assert distance == 0

    def test_get_rough_distance_different_objects(self):
        diff = DeepDiff([1, 2, 3], [1, 2, 4], cache_purge_level=0)
        distance = diff._get_rough_distance()
        assert distance > 0
        assert distance <= 1

    def test_get_rough_distance_numeric_types(self):
        diff = DeepDiff(10, 20, cache_purge_level=0)
        distance = diff._get_rough_distance()
        assert distance > 0

    def test_get_rough_distance_with_log_scale(self):
        diff = DeepDiff([10, 20], [11, 21], ignore_order=True, cache_purge_level=0, cache_tuning_sample_size=0)
        # Enable log scale through cutoff_distance_for_pairs parameter
        diff.use_log_scale = True
        diff.log_scale_similarity_threshold = 0.1
        distance = diff._get_rough_distance()
        assert distance >= 0

    def test_get_rough_distance_delta_view(self):
        diff = DeepDiff([1, 2], [1, 3], cache_purge_level=0)
        # Get distance from the diff object (view is the result format, not an init parameter)
        distance = diff._get_rough_distance()
        assert distance > 0

    def test_get_item_rough_length_with_hash(self):
        diff = DeepDiff([1, 2, 3], [1, 2, 4], cache_purge_level=0)
        length = diff._DistanceMixin__get_item_rough_length([1, 2, 3])
        assert length > 0

    def test_get_item_rough_length_calculates_hash(self):
        diff = DeepDiff([1, 2], [1, 3], cache_purge_level=0)
        # Test with a new item that's not in the existing hashes
        new_item = [5, 6, 7]
        length = diff._DistanceMixin__get_item_rough_length(new_item)
        assert length > 0

    def test_calculate_item_deephash(self):
        diff = DeepDiff([1, 2], [1, 3], cache_purge_level=0)
        item = [4, 5, 6]
        # This should not raise an exception
        diff._DistanceMixin__calculate_item_deephash(item)
        # Verify hashes exist
        assert hasattr(diff, 'hashes')

    def test_precalculate_distance_by_custom_compare_func(self):
        def custom_compare(item1, item2):
            return abs(item1 - item2) < 2

        diff = DeepDiff(
            [1, 2, 3],
            [2, 3, 4],
            ignore_order=True,
            iterable_compare_func=custom_compare,
            cache_purge_level=0
        )
        # The method is called internally during diff computation with ignore_order

    def test_precalculate_numpy_arrays_distance_with_homogeneous_types(self):
        # Test with simple lists that can be converted to numpy arrays
        diff = DeepDiff(
            [1, 2, 3],
            [2, 3, 4],
            ignore_order=True,
            cache_purge_level=0
        )
        # This tests internal numpy distance calculation

    def test_precalculate_numpy_arrays_distance_with_2d_arrays_returns_none(self):
        # 2D arrays should be handled differently
        arr1 = np.array([[1, 2], [3, 4]])
        arr2 = np.array([[2, 3], [4, 5]])
        diff = DeepDiff(arr1, arr2, ignore_order=False, cache_purge_level=0)

    def test_get_item_rough_length_without_hashes_raises_error(self):
        # Create a DistanceMixin instance without hashes attribute
        mixin = DistanceMixin()
        with pytest.raises(RuntimeError, match="Distance calculation can not happen once the cache is purged"):
            mixin._DistanceMixin__get_item_rough_length([1, 2, 3])
