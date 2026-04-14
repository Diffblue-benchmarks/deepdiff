"""Tests to improve coverage for deepdiff.diff.DeepDiff._get_view_results"""
import pytest
from deepdiff import DeepDiff
from deepdiff.helper import DELTA_VIEW, COLORED_VIEW, COLORED_COMPACT_VIEW
from deepdiff.colored_view import ColoredView


def test_get_view_results_with_delta_view():
    """Test _get_view_results with DELTA_VIEW"""
    diff = DeepDiff({'a': 1, 'b': 2}, {'a': 2, 'b': 3})
    result = diff._get_view_results(DELTA_VIEW)

    # DELTA_VIEW should return a delta dict
    assert isinstance(result, dict)
    # Delta dict should have values in the expected format
    assert result is not None


def test_get_view_results_with_colored_view():
    """Test _get_view_results with COLORED_VIEW"""
    diff = DeepDiff({'a': 1, 'b': 2}, {'a': 2, 'b': 3})
    result = diff._get_view_results(COLORED_VIEW)

    # COLORED_VIEW should return a ColoredView instance
    assert isinstance(result, ColoredView)
    # Verify it was created with compact=False
    assert result.compact is False


def test_get_view_results_with_colored_compact_view():
    """Test _get_view_results with COLORED_COMPACT_VIEW"""
    diff = DeepDiff({'a': 1, 'b': 2}, {'a': 2, 'b': 3})
    result = diff._get_view_results(COLORED_COMPACT_VIEW)

    # COLORED_COMPACT_VIEW should return a ColoredView instance
    assert isinstance(result, ColoredView)
    # Verify it was created with compact=True
    assert result.compact is True


def test_get_view_results_with_invalid_view():
    """Test _get_view_results with invalid view parameter"""
    diff = DeepDiff({'a': 1}, {'a': 2})

    # Invalid view should raise ValueError
    with pytest.raises(ValueError) as exc_info:
        diff._get_view_results('invalid_view')

    # Verify the error message mentions the invalid view
    assert 'invalid_view' in str(exc_info.value)
    assert "must be one of" in str(exc_info.value)
