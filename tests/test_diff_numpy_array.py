"""Tests to improve coverage for DeepDiff._diff_numpy_array method"""
import pytest


try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

pytestmark = pytest.mark.skipif(not HAS_NUMPY, reason="numpy not available")

from deepdiff import DeepDiff


def test_diff_numpy_array_path_recording():
    """Test that numpy array paths are recorded (lines 1586-1587)"""
    arr1 = np.array([1, 2, 3])
    arr2 = np.array([1, 2, 3])

    diff = DeepDiff(arr1, arr2)
    # Arrays are equal, but path should be recorded
    assert not diff


def test_diff_numpy_array_fast_check_no_significant_digits():
    """Test fast check with significant_digits=None (lines 1595-1597)"""
    arr1 = np.array([1.0, 2.0, 3.0])
    arr2 = np.array([1.0, 2.0, 3.0])

    diff = DeepDiff(arr1, arr2, significant_digits=None)
    # Should return early on line 1597
    assert not diff


def test_diff_numpy_array_fast_check_with_nan():
    """Test fast check with NaN values (lines 1595-1597)"""
    arr1 = np.array([1.0, np.nan, 3.0])
    arr2 = np.array([1.0, np.nan, 3.0])

    # With ignore_nan_inequality=True, NaNs are considered equal
    diff = DeepDiff(arr1, arr2, ignore_nan_inequality=True)
    assert not diff


def test_diff_numpy_array_fast_check_significant_digits_success():
    """Test fast check with significant_digits - success case (lines 1599-1606)"""
    arr1 = np.array([1.0001, 2.0002, 3.0003])
    arr2 = np.array([1.0002, 2.0001, 3.0001])

    # Should pass assert_almost_equal and return on line 1606
    diff = DeepDiff(arr1, arr2, significant_digits=2)
    assert not diff


def test_diff_numpy_array_fast_check_significant_digits_type_error():
    """Test fast check with significant_digits - TypeError case (lines 1601-1602)"""
    # Create arrays with complex dtypes that might cause TypeError in assert_almost_equal
    arr1 = np.array(['a', 'b', 'c'], dtype=object)
    arr2 = np.array(['a', 'b', 'c'], dtype=object)

    # Should catch TypeError and fall back to array_equal
    diff = DeepDiff(arr1, arr2, significant_digits=2)
    assert not diff


def test_diff_numpy_array_fast_check_significant_digits_assertion_error():
    """Test fast check with significant_digits - AssertionError case (lines 1603-1604)"""
    arr1 = np.array([1.0, 2.0, 3.0])
    arr2 = np.array([1.5, 2.5, 3.5])

    # Should raise AssertionError and continue to detailed checking
    diff = DeepDiff(arr1, arr2, significant_digits=2)
    assert 'values_changed' in diff


def test_diff_numpy_array_different_shapes():
    """Test arrays with different shapes (lines 1610, 1613-1615)"""
    arr1 = np.array([1, 2, 3])
    arr2 = np.array([[1, 2], [3, 4]])

    # Different shapes should trigger conversion to list and iterable diff
    diff = DeepDiff(arr1, arr2)
    assert 'type_changes' in diff or 'values_changed' in diff


def test_diff_numpy_array_1d_same_shape():
    """Test 1D arrays with same shape (lines 1618-1621)"""
    arr1 = np.array([1, 2, 3, 4])
    arr2 = np.array([1, 2, 5, 6])

    # 1D arrays should be diffed as iterables
    diff = DeepDiff(arr1, arr2)
    assert 'values_changed' in diff


def test_diff_numpy_array_ignore_order_multi_dimensional():
    """Test multi-dimensional arrays with ignore_order (lines 1622, 1625-1627)"""
    arr1 = np.array([[1, 2], [3, 4]])
    arr2 = np.array([[3, 4], [1, 2]])

    # With ignore_order, arrays should be converted to lists and diffed with deephash
    diff = DeepDiff(arr1, arr2, ignore_order=True)
    assert not diff


def test_diff_numpy_array_multi_dimensional_no_ignore_order():
    """Test multi-dimensional arrays without ignore_order (lines 1629, 1633, 1641)"""
    arr1 = np.array([[1, 2, 3], [4, 5, 6]])
    arr2 = np.array([[1, 2, 3], [4, 5, 7]])

    # Multi-dimensional arrays should be diffed row by row
    diff = DeepDiff(arr1, arr2)
    assert 'values_changed' in diff


def test_diff_numpy_array_3d_no_ignore_order():
    """Test 3D arrays without ignore_order (lines 1629, 1633, 1641)"""
    arr1 = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
    arr2 = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 9]]])

    # 3D arrays should iterate through rows
    diff = DeepDiff(arr1, arr2)
    assert 'values_changed' in diff


def test_diff_numpy_array_ignore_order_func():
    """Test ignore_order_func returning False (line 1593)"""
    arr1 = np.array([1, 2, 3])
    arr2 = np.array([1, 2, 3])

    # ignore_order_func that always returns False
    def never_ignore_order(level):
        return False

    # Should not use ignore_order path even though ignore_order=True
    diff = DeepDiff(arr1, arr2, ignore_order=True, ignore_order_func=never_ignore_order)
    assert not diff


def test_diff_numpy_array_ignore_order_func_true():
    """Test ignore_order_func returning True (line 1622)"""
    arr1 = np.array([[1, 2], [3, 4]])
    arr2 = np.array([[3, 4], [1, 2]])

    # ignore_order_func that always returns True
    def always_ignore_order(level):
        return True

    # Should use ignore_order path with deephash
    diff = DeepDiff(arr1, arr2, ignore_order_func=always_ignore_order)
    assert not diff


def test_diff_numpy_array_2d_different_values():
    """Test 2D arrays with different values (lines 1609, 1629, 1633, 1641)"""
    arr1 = np.array([[1, 2], [3, 4]])
    arr2 = np.array([[1, 2], [5, 6]])

    # Should detect differences in second row
    diff = DeepDiff(arr1, arr2)
    assert 'values_changed' in diff


def test_diff_numpy_array_different_dtypes():
    """Test arrays with different dtypes (line 1609)"""
    arr1 = np.array([1, 2, 3], dtype=np.int32)
    arr2 = np.array([1, 2, 3], dtype=np.float64)

    # Even with different dtypes, values should be compared
    diff = DeepDiff(arr1, arr2)
    # May or may not report differences depending on comparison logic
    # Just ensure it runs without error


def test_diff_numpy_array_nested_with_ignore_order():
    """Test nested structure with numpy arrays and ignore_order"""
    data1 = {'arr': np.array([[1, 2], [3, 4]])}
    data2 = {'arr': np.array([[3, 4], [1, 2]])}

    diff = DeepDiff(data1, data2, ignore_order=True)
    assert not diff


def test_diff_numpy_array_ignore_order_false():
    """Test with ignore_order=False explicitly (line 1593)"""
    arr1 = np.array([1, 2, 3])
    arr2 = np.array([3, 2, 1])

    diff = DeepDiff(arr1, arr2, ignore_order=False)
    assert 'values_changed' in diff


def test_diff_numpy_array_significant_digits_with_multidim():
    """Test significant_digits with multi-dimensional arrays"""
    arr1 = np.array([[1.001, 2.002], [3.003, 4.004]])
    arr2 = np.array([[1.002, 2.001], [3.001, 4.002]])

    # Should pass with 2 significant digits
    diff = DeepDiff(arr1, arr2, significant_digits=2)
    assert not diff


def test_diff_numpy_array_path_in_nested_structure():
    """Test numpy path recording in nested structures (lines 1586-1587)"""
    data1 = {
        'level1': {
            'level2': np.array([1, 2, 3])
        }
    }
    data2 = {
        'level1': {
            'level2': np.array([1, 2, 4])
        }
    }

    diff = DeepDiff(data1, data2)
    assert 'values_changed' in diff
