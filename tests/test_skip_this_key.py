"""Tests to improve coverage for DeepDiff._skip_this_key method"""
import pytest
from deepdiff import DeepDiff
from unittest.mock import Mock


def test_skip_this_key_when_level_path_in_include_paths():
    """Test _skip_this_key returns False when level.path() is in include_paths (line 574)"""
    # Create a DeepDiff instance with include_paths
    diff = DeepDiff({}, {}, include_paths=["root['foo']"])

    # Create a mock level where level.path() returns a path that's in include_paths
    mock_level = Mock()
    mock_level.path.return_value = "root['foo']"

    # The key we're checking
    key = 'bar'

    # When level.path() is in include_paths, _skip_this_key should return False
    # because the parent level is included, so child keys should be processed
    result = diff._skip_this_key(mock_level, key)

    assert result is False


def test_skip_this_key_when_ancestor_in_include_paths():
    """Test _skip_this_key returns False when ancestor level is in include_paths (lines 587-589)"""
    # Create a DeepDiff instance with include_paths pointing to a parent level
    diff = DeepDiff({}, {}, include_paths=["root['foo']"])

    # Create a hierarchy of mock levels
    # grandparent -> parent -> current
    mock_grandparent = Mock()
    mock_grandparent.path.return_value = "root['foo']"
    mock_grandparent.up = None

    mock_parent = Mock()
    mock_parent.path.return_value = "root['foo']['bar']"
    mock_parent.up = mock_grandparent

    mock_current = Mock()
    mock_current.path.return_value = "root['foo']['bar']['baz']"
    mock_current.up = mock_parent

    # The key we're checking
    key = 'qux'

    # When we traverse up and find an ancestor in include_paths,
    # _skip_this_key should return False (lines 587-589)
    result = diff._skip_this_key(mock_current, key)

    assert result is False


def test_skip_this_key_ancestor_not_in_include_paths():
    """Test _skip_this_key returns True when no ancestor is in include_paths"""
    # Create a DeepDiff instance with include_paths that doesn't match ancestors
    diff = DeepDiff({}, {}, include_paths=["root['other']"])

    # Create a hierarchy where none of the ancestors match include_paths
    mock_grandparent = Mock()
    mock_grandparent.path.return_value = "root['foo']"
    mock_grandparent.up = None

    mock_parent = Mock()
    mock_parent.path.return_value = "root['foo']['bar']"
    mock_parent.up = mock_grandparent

    mock_current = Mock()
    mock_current.path.return_value = "root['foo']['bar']['baz']"
    mock_current.up = mock_parent

    # The key we're checking
    key = 'qux'

    # When no ancestors are in include_paths, _skip_this_key should return True
    result = diff._skip_this_key(mock_current, key)

    assert result is True


def test_skip_this_key_up_is_none():
    """Test _skip_this_key handles when level.up is None (root level)"""
    # Create a DeepDiff instance with include_paths
    diff = DeepDiff({}, {}, include_paths=["root['other']"])

    # Create a mock level at root level (up is None)
    mock_level = Mock()
    mock_level.path.return_value = "root"
    mock_level.up = None

    key = 'foo'

    # When at root level and path doesn't match, should return True
    result = diff._skip_this_key(mock_level, key)

    assert result is True
