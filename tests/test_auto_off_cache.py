"""Tests for DeepDiff._auto_off_cache method"""
import pytest
from unittest.mock import Mock
from deepdiff import DeepDiff
from deepdiff.diff import (
    DISTANCE_CACHE_ENABLED,
    DISTANCE_CACHE_HIT_COUNT,
    DIFF_COUNT,
    PREVIOUS_DIFF_COUNT,
    PREVIOUS_DISTANCE_CACHE_HIT_COUNT
)


def test_auto_off_cache_when_cache_disabled():
    """Test _auto_off_cache when cache is already disabled - should do nothing"""
    # Create a simple DeepDiff instance
    diff = DeepDiff({'a': 1}, {'a': 2})

    # Set cache to disabled
    diff._stats[DISTANCE_CACHE_ENABLED] = False
    diff._stats[DIFF_COUNT] = 100
    diff._stats[PREVIOUS_DIFF_COUNT] = 50
    diff._stats[DISTANCE_CACHE_HIT_COUNT] = 10
    diff._stats[PREVIOUS_DISTANCE_CACHE_HIT_COUNT] = 5

    # Mock progress_logger to ensure it's not called
    diff.progress_logger = Mock()

    # Call the method
    diff._auto_off_cache()

    # Assert cache remains disabled and logger was not called
    assert diff._stats[DISTANCE_CACHE_ENABLED] is False
    diff.progress_logger.assert_not_called()


def test_auto_off_cache_when_angle_above_threshold():
    """Test _auto_off_cache when angle >= threshold - cache should remain enabled"""
    # Create a simple DeepDiff instance
    diff = DeepDiff({'a': 1}, {'a': 2})

    # Set up stats so that angle >= 0.25
    # angle = (cache_hit_delta) / (diff_count_delta)
    # Let's make angle = 0.5 (well above threshold of 0.25)
    # If diff_count went from 50 to 100 (delta = 50)
    # And cache_hit went from 5 to 30 (delta = 25)
    # Then angle = 25 / 50 = 0.5
    diff._stats[DISTANCE_CACHE_ENABLED] = True
    diff._stats[DIFF_COUNT] = 100
    diff._stats[PREVIOUS_DIFF_COUNT] = 50
    diff._stats[DISTANCE_CACHE_HIT_COUNT] = 30
    diff._stats[PREVIOUS_DISTANCE_CACHE_HIT_COUNT] = 5

    # Mock progress_logger to ensure it's not called
    diff.progress_logger = Mock()

    # Call the method
    diff._auto_off_cache()

    # Assert cache remains enabled and logger was not called
    assert diff._stats[DISTANCE_CACHE_ENABLED] is True
    diff.progress_logger.assert_not_called()


def test_auto_off_cache_when_angle_below_threshold():
    """Test _auto_off_cache when angle < threshold - cache should be disabled"""
    # Create a simple DeepDiff instance
    diff = DeepDiff({'a': 1}, {'a': 2})

    # Set up stats so that angle < 0.25
    # angle = (cache_hit_delta) / (diff_count_delta)
    # Let's make angle = 0.1 (below threshold of 0.25)
    # If diff_count went from 50 to 100 (delta = 50)
    # And cache_hit went from 5 to 10 (delta = 5)
    # Then angle = 5 / 50 = 0.1
    diff._stats[DISTANCE_CACHE_ENABLED] = True
    diff._stats[DIFF_COUNT] = 100
    diff._stats[PREVIOUS_DIFF_COUNT] = 50
    diff._stats[DISTANCE_CACHE_HIT_COUNT] = 10
    diff._stats[PREVIOUS_DISTANCE_CACHE_HIT_COUNT] = 5

    # Mock progress_logger to capture the call
    diff.progress_logger = Mock()

    # Call the method
    diff._auto_off_cache()

    # Assert cache is now disabled
    assert diff._stats[DISTANCE_CACHE_ENABLED] is False

    # Assert progress_logger was called with the expected message
    diff.progress_logger.assert_called_once()
    call_args = diff.progress_logger.call_args[0][0]
    assert 'Due to minimal cache hits' in call_args
    assert 'distance cache' in call_args
    assert 'disabled' in call_args


def test_auto_off_cache_with_exact_threshold():
    """Test _auto_off_cache when angle equals threshold - cache should remain enabled"""
    # Create a simple DeepDiff instance
    diff = DeepDiff({'a': 1}, {'a': 2})

    # Set up stats so that angle = 0.25 exactly (equal to threshold)
    # If diff_count went from 50 to 100 (delta = 50)
    # And cache_hit went from 5 to 17.5 (delta = 12.5)
    # Then angle = 12.5 / 50 = 0.25
    diff._stats[DISTANCE_CACHE_ENABLED] = True
    diff._stats[DIFF_COUNT] = 100
    diff._stats[PREVIOUS_DIFF_COUNT] = 50
    diff._stats[DISTANCE_CACHE_HIT_COUNT] = 17.5
    diff._stats[PREVIOUS_DISTANCE_CACHE_HIT_COUNT] = 5

    # Mock progress_logger to ensure it's not called
    diff.progress_logger = Mock()

    # Call the method
    diff._auto_off_cache()

    # Assert cache remains enabled (angle == threshold, not <)
    assert diff._stats[DISTANCE_CACHE_ENABLED] is True
    diff.progress_logger.assert_not_called()
