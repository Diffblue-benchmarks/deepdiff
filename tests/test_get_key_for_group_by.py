"""Tests for DeepDiff._get_key_for_group_by static method"""
import pytest
from deepdiff import DeepDiff


def test_get_key_for_group_by_with_callable():
    """Test _get_key_for_group_by with callable group_by parameter"""
    row = {'id': 123, 'demographics': {'names': {'first': 'John', 'middle': 'Joe', 'last': 'Smith'}}}
    group_by = lambda x: x['demographics']['names']['first']

    result = DeepDiff._get_key_for_group_by(row, group_by, 't1')

    assert result == 'John'


def test_get_key_for_group_by_with_callable_simple():
    """Test _get_key_for_group_by with simple callable extracting a direct key"""
    row = {'name': 'Alice', 'age': 30, 'city': 'NYC'}
    group_by = lambda x: x['name']

    result = DeepDiff._get_key_for_group_by(row, group_by, 't1')

    assert result == 'Alice'


def test_get_key_for_group_by_with_callable_raises_key_error():
    """Test _get_key_for_group_by with callable that raises KeyError"""
    row = {'id': 1, 'name': 'Bob'}
    group_by = lambda x: x['missing_key']  # This key doesn't exist

    with pytest.raises(KeyError) as exc_info:
        DeepDiff._get_key_for_group_by(row, group_by, 't1')

    assert 'missing_key' in str(exc_info.value)


def test_get_key_for_group_by_with_string_key_missing():
    """Test _get_key_for_group_by with string key that doesn't exist in row"""
    row = {'id': 1, 'name': 'Charlie'}
    group_by = 'missing_key'

    with pytest.raises(KeyError) as exc_info:
        DeepDiff._get_key_for_group_by(row, group_by, 't1')

    assert 'missing_key' in str(exc_info.value)


def test_get_key_for_group_by_with_callable_nested_missing_key():
    """Test _get_key_for_group_by with callable accessing nested missing key"""
    row = {'user': {'profile': {'email': 'test@example.com'}}}
    group_by = lambda x: x['user']['profile']['phone']  # 'phone' doesn't exist

    with pytest.raises(KeyError) as exc_info:
        DeepDiff._get_key_for_group_by(row, group_by, 't2')

    assert 'phone' in str(exc_info.value)


def test_get_key_for_group_by_with_callable_complex():
    """Test _get_key_for_group_by with callable doing complex extraction"""
    row = {'values': [1, 2, 3], 'metadata': {'type': 'numbers'}}
    group_by = lambda x: f"{x['metadata']['type']}_{len(x['values'])}"

    result = DeepDiff._get_key_for_group_by(row, group_by, 't1')

    assert result == 'numbers_3'
