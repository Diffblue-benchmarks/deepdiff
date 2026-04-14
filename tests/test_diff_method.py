"""Tests to improve coverage for DeepDiff._diff method"""
import pytest
import ipaddress
from enum import Enum
from uuid import UUID
from deepdiff import DeepDiff
from deepdiff.operator import BaseOperator


class Status(Enum):
    ACTIVE = 'active'
    INACTIVE = 'inactive'


class Priority(Enum):
    HIGH = 1
    MEDIUM = 2
    LOW = 3


def test_diff_max_diffs_reached():
    """Test _diff returns when max_diffs is reached (line 1713)"""
    # Create a large diff but limit to 1 diff
    diff = DeepDiff(
        {'a': 1, 'b': 2, 'c': 3, 'd': 4},
        {'a': 10, 'b': 20, 'c': 30, 'd': 40},
        max_diffs=1
    )
    # Should stop early, stats should show max diff limit reached
    stats = diff.get_stats()
    assert stats.get('MAX DIFF LIMIT REACHED', False) is True


def test_diff_custom_operator_with_prevent_default():
    """Test _diff returns when custom operator prevents default (line 1716)"""
    class AlwaysEqualOperator(BaseOperator):
        def give_up_diffing(self, level, diff_instance):
            # Return True to prevent default diffing
            return True

    operator = AlwaysEqualOperator(types=[int])
    diff = DeepDiff(
        {'a': 1, 'b': 2},
        {'a': 100, 'b': 200},
        custom_operators=[operator]
    )
    # Operator should prevent default diffing for integers
    assert not diff


def test_diff_use_enum_value_for_t1():
    """Test use_enum_value when t1 is Enum (lines 1731-1732)"""
    # When t1 is an Enum and t2 is different type
    diff = DeepDiff(
        Status.ACTIVE,
        'active',
        use_enum_value=True
    )
    # Should convert enum to value and compare
    assert not diff


def test_diff_use_enum_value_for_t2():
    """Test use_enum_value when t2 is Enum (lines 1734-1735)"""
    # When t2 is an Enum and t1 is different type
    diff = DeepDiff(
        1,
        Priority.HIGH,
        use_enum_value=True
    )
    # Should convert enum to value and compare
    assert not diff


def test_diff_use_enum_value_both_enums():
    """Test use_enum_value when both are Enums of different types"""
    diff = DeepDiff(
        Status.ACTIVE,
        Priority.HIGH,
        use_enum_value=True
    )
    # Should convert both enums to values and compare
    assert 'type_changes' in diff or 'values_changed' in diff


def test_diff_none_in_ignore_type_group_t1_none():
    """Test edge case where t1=None in ignore_type_in_groups (lines 1741-1742)"""
    diff = DeepDiff(
        None,
        'something',
        ignore_type_in_groups=[(type(None), str)]
    )
    # Should report values_changed instead of type_changes
    assert 'values_changed' in diff


def test_diff_none_in_ignore_type_group_t2_none():
    """Test edge case where t2=None in ignore_type_in_groups (lines 1741-1742)"""
    diff = DeepDiff(
        'something',
        None,
        ignore_type_in_groups=[(type(None), str)]
    )
    # Should report values_changed instead of type_changes
    assert 'values_changed' in diff


def test_diff_string_to_uuid_with_ignore_uuid_types_valid():
    """Test string to UUID comparison with ignore_uuid_types (lines 1753-1757)"""
    uuid_obj = UUID('12345678-1234-5678-1234-567812345678')
    uuid_str = '12345678-1234-5678-1234-567812345678'

    diff = DeepDiff(
        uuid_str,
        uuid_obj,
        ignore_uuid_types=True
    )
    # String matches UUID, should be no diff
    assert not diff


def test_diff_string_to_uuid_with_ignore_uuid_types_different():
    """Test string to UUID comparison with different values (lines 1755-1757)"""
    uuid_obj = UUID('12345678-1234-5678-1234-567812345678')
    uuid_str = '87654321-4321-8765-4321-876543218765'

    diff = DeepDiff(
        uuid_str,
        uuid_obj,
        ignore_uuid_types=True
    )
    # String doesn't match UUID, should report values_changed
    assert 'values_changed' in diff


def test_diff_string_to_uuid_with_ignore_uuid_types_invalid():
    """Test string to UUID comparison with invalid UUID string (lines 1758-1760)"""
    uuid_obj = UUID('12345678-1234-5678-1234-567812345678')
    invalid_uuid_str = 'not-a-valid-uuid'

    diff = DeepDiff(
        invalid_uuid_str,
        uuid_obj,
        ignore_uuid_types=True
    )
    # Invalid UUID string should report values_changed
    assert 'values_changed' in diff


def test_diff_ipranges():
    """Test _diff_ipranges method (line 1768)"""
    ip1 = ipaddress.IPv4Address('192.168.1.1')
    ip2 = ipaddress.IPv4Address('192.168.1.2')

    diff = DeepDiff(ip1, ip2)
    assert 'values_changed' in diff


def test_diff_uuid_to_string_with_ignore_uuid_types_valid():
    """Test UUID to string comparison with ignore_uuid_types (lines 1775-1780)"""
    uuid_obj = UUID('12345678-1234-5678-1234-567812345678')
    uuid_str = '12345678-1234-5678-1234-567812345678'

    diff = DeepDiff(
        uuid_obj,
        uuid_str,
        ignore_uuid_types=True
    )
    # UUID matches string, should be no diff
    assert not diff


def test_diff_uuid_to_string_with_ignore_uuid_types_different():
    """Test UUID to string comparison with different values (lines 1779-1780)"""
    uuid_obj = UUID('12345678-1234-5678-1234-567812345678')
    uuid_str = '87654321-4321-8765-4321-876543218765'

    diff = DeepDiff(
        uuid_obj,
        uuid_str,
        ignore_uuid_types=True
    )
    # UUID doesn't match string, should report values_changed
    assert 'values_changed' in diff


def test_diff_uuid_to_string_with_ignore_uuid_types_invalid():
    """Test UUID to string comparison with invalid UUID string (lines 1781-1783)"""
    uuid_obj = UUID('12345678-1234-5678-1234-567812345678')
    invalid_uuid_str = 'not-a-valid-uuid'

    diff = DeepDiff(
        uuid_obj,
        invalid_uuid_str,
        ignore_uuid_types=True
    )
    # Invalid UUID string should report values_changed
    assert 'values_changed' in diff


def test_diff_numpy_array():
    """Test _diff_numpy_array method (line 1800)"""
    try:
        import numpy as np

        arr1 = np.array([1, 2, 3])
        arr2 = np.array([1, 2, 4])

        diff = DeepDiff(arr1, arr2)
        assert 'values_changed' in diff
    except ImportError:
        pytest.skip("numpy not available")


def test_diff_pydantic_model():
    """Test _diff_obj with is_pydantic_object=True (line 1803)"""
    try:
        from pydantic import BaseModel

        class User(BaseModel):
            name: str
            age: int

        user1 = User(name='Alice', age=30)
        user2 = User(name='Alice', age=31)

        diff = DeepDiff(user1, user2)
        assert 'values_changed' in diff
    except ImportError:
        pytest.skip("pydantic not available")
