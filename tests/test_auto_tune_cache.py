"""Tests for DeepDiff._auto_tune_cache method"""
import pytest
from unittest.mock import Mock
from deepdiff import DeepDiff
from deepdiff.diff import (
    DISTANCE_CACHE_ENABLED,
    DISTANCE_CACHE_HIT_COUNT,
    DIFF_COUNT,
    PREVIOUS_DIFF_COUNT,
    PREVIOUS_DISTANCE_CACHE_HIT_COUNT,
    _ENABLE_CACHE_EVERY_X_DIFF
)


def test_auto_tune_cache_calls_auto_off_cache_when_sampling():
    """Test _auto_tune_cache calls _auto_off_cache when take_sample is True and cache is enabled (line 1663)"""
    # Create a DeepDiff instance with cache tuning enabled
    diff = DeepDiff({'a': 1}, {'a': 2}, cache_size=100, cache_tuning_sample_size=10)

    # Set up state so that take_sample will be True
    # take_sample = (DIFF_COUNT % cache_tuning_sample_size == 0)
    # So DIFF_COUNT should be a multiple of 10
    diff._stats[DIFF_COUNT] = 10
    diff._stats[DISTANCE_CACHE_ENABLED] = True
    diff._stats[PREVIOUS_DIFF_COUNT] = 0
    diff._stats[DISTANCE_CACHE_HIT_COUNT] = 5
    diff._stats[PREVIOUS_DISTANCE_CACHE_HIT_COUNT] = 0

    # Mock _auto_off_cache to verify it's called
    diff._auto_off_cache = Mock()

    # Call the method
    diff._auto_tune_cache()

    # Assert _auto_off_cache was called
    diff._auto_off_cache.assert_called_once()


def test_auto_tune_cache_reenables_cache_when_disabled():
    """Test _auto_tune_cache re-enables cache when it's disabled and condition is met (lines 1665-1669)"""
    # Create a DeepDiff instance with cache tuning enabled
    diff = DeepDiff({'a': 1}, {'a': 2}, cache_size=100, cache_tuning_sample_size=10)

    # Recreate _shared_parameters (it gets deleted after comparison completes)
    diff._shared_parameters = {_ENABLE_CACHE_EVERY_X_DIFF: 100}

    # Set cache to disabled
    diff._stats[DISTANCE_CACHE_ENABLED] = False

    # Set DIFF_COUNT to be a multiple of _ENABLE_CACHE_EVERY_X_DIFF
    diff._stats[DIFF_COUNT] = 100

    # Mock progress_logger to verify it's called
    diff.progress_logger = Mock()

    # Call the method
    diff._auto_tune_cache()

    # Assert cache is now enabled
    assert diff._stats[DISTANCE_CACHE_ENABLED] is True

    # Assert _ENABLE_CACHE_EVERY_X_DIFF was multiplied by 10
    assert diff._shared_parameters[_ENABLE_CACHE_EVERY_X_DIFF] == 1000

    # Assert progress_logger was called with re-enabling message
    diff.progress_logger.assert_called_once()
    call_args = diff.progress_logger.call_args[0][0]
    assert 'Re-enabling' in call_args
    assert 'distance' in call_args
    assert 'cache' in call_args


def test_auto_tune_cache_updates_previous_stats_when_sampling():
    """Test _auto_tune_cache updates previous stats when take_sample is True (lines 1671-1672)"""
    # Create a DeepDiff instance with cache tuning enabled
    diff = DeepDiff({'a': 1}, {'a': 2}, cache_size=100, cache_tuning_sample_size=10)

    # Set up state so that take_sample will be True
    diff._stats[DIFF_COUNT] = 20  # Multiple of cache_tuning_sample_size (10)
    diff._stats[DISTANCE_CACHE_ENABLED] = True
    diff._stats[DISTANCE_CACHE_HIT_COUNT] = 15
    diff._stats[PREVIOUS_DIFF_COUNT] = 5
    diff._stats[PREVIOUS_DISTANCE_CACHE_HIT_COUNT] = 2

    # Mock _auto_off_cache to prevent actual cache adjustment
    diff._auto_off_cache = Mock()

    # Call the method
    diff._auto_tune_cache()

    # Assert previous stats were updated
    assert diff._stats[PREVIOUS_DIFF_COUNT] == 20
    assert diff._stats[PREVIOUS_DISTANCE_CACHE_HIT_COUNT] == 15


def test_auto_tune_cache_no_sampling_no_previous_stats_update():
    """Test _auto_tune_cache does not update previous stats when take_sample is False"""
    # Create a DeepDiff instance with cache tuning enabled
    diff = DeepDiff({'a': 1}, {'a': 2}, cache_size=100, cache_tuning_sample_size=10)

    # Set up state so that take_sample will be False
    diff._stats[DIFF_COUNT] = 15  # NOT a multiple of cache_tuning_sample_size (10)
    diff._stats[DISTANCE_CACHE_ENABLED] = True
    diff._stats[DISTANCE_CACHE_HIT_COUNT] = 15
    diff._stats[PREVIOUS_DIFF_COUNT] = 5
    diff._stats[PREVIOUS_DISTANCE_CACHE_HIT_COUNT] = 2

    # Mock _auto_off_cache
    diff._auto_off_cache = Mock()

    # Call the method
    diff._auto_tune_cache()

    # Assert previous stats were NOT updated
    assert diff._stats[PREVIOUS_DIFF_COUNT] == 5
    assert diff._stats[PREVIOUS_DISTANCE_CACHE_HIT_COUNT] == 2

    # Assert _auto_off_cache was NOT called (because take_sample is False)
    diff._auto_off_cache.assert_not_called()


def test_auto_tune_cache_does_not_reenable_when_not_multiple():
    """Test _auto_tune_cache does not re-enable cache when DIFF_COUNT is not a multiple of _ENABLE_CACHE_EVERY_X_DIFF"""
    # Create a DeepDiff instance with cache tuning enabled
    diff = DeepDiff({'a': 1}, {'a': 2}, cache_size=100, cache_tuning_sample_size=10)

    # Recreate _shared_parameters (it gets deleted after comparison completes)
    diff._shared_parameters = {_ENABLE_CACHE_EVERY_X_DIFF: 100}

    # Set cache to disabled
    diff._stats[DISTANCE_CACHE_ENABLED] = False

    # Set DIFF_COUNT to NOT be a multiple of _ENABLE_CACHE_EVERY_X_DIFF
    diff._stats[DIFF_COUNT] = 150

    # Mock progress_logger
    diff.progress_logger = Mock()

    # Call the method
    diff._auto_tune_cache()

    # Assert cache remains disabled
    assert diff._stats[DISTANCE_CACHE_ENABLED] is False

    # Assert _ENABLE_CACHE_EVERY_X_DIFF was NOT changed
    assert diff._shared_parameters[_ENABLE_CACHE_EVERY_X_DIFF] == 100

    # Assert progress_logger was NOT called
    diff.progress_logger.assert_not_called()


def test_auto_tune_cache_combined_scenario():
    """Test _auto_tune_cache in a combined scenario where both sampling and re-enabling can occur"""
    # Create a DeepDiff instance with cache tuning enabled
    diff = DeepDiff({'a': 1}, {'a': 2}, cache_size=100, cache_tuning_sample_size=10)

    # Recreate _shared_parameters (it gets deleted after comparison completes)
    diff._shared_parameters = {_ENABLE_CACHE_EVERY_X_DIFF: 10}

    # Set cache to disabled
    diff._stats[DISTANCE_CACHE_ENABLED] = False

    # Set DIFF_COUNT to be a multiple of both cache_tuning_sample_size and _ENABLE_CACHE_EVERY_X_DIFF
    diff._stats[DIFF_COUNT] = 10
    diff._stats[DISTANCE_CACHE_HIT_COUNT] = 5
    diff._stats[PREVIOUS_DIFF_COUNT] = 0
    diff._stats[PREVIOUS_DISTANCE_CACHE_HIT_COUNT] = 0

    # Mock progress_logger
    diff.progress_logger = Mock()

    # Call the method
    diff._auto_tune_cache()

    # Assert cache was re-enabled
    assert diff._stats[DISTANCE_CACHE_ENABLED] is True

    # Assert _ENABLE_CACHE_EVERY_X_DIFF was multiplied by 10
    assert diff._shared_parameters[_ENABLE_CACHE_EVERY_X_DIFF] == 100

    # Assert previous stats were updated (because take_sample is True)
    assert diff._stats[PREVIOUS_DIFF_COUNT] == 10
    assert diff._stats[PREVIOUS_DISTANCE_CACHE_HIT_COUNT] == 5

    # Assert progress_logger was called
    diff.progress_logger.assert_called_once()
