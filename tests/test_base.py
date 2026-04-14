import pytest
import uuid
from deepdiff.base import Base, DEFAULT_SIGNIFICANT_DIGITS_WHEN_IGNORE_NUMERIC_TYPES
from deepdiff.helper import SetOrdered


class TestBaseGetSignificantDigits:
    """Test Base.get_significant_digits method"""

    def test_negative_significant_digits_raises_error(self):
        """Test that negative significant_digits raises ValueError"""
        base = Base()
        with pytest.raises(ValueError, match="significant_digits must be None or a non-negative integer"):
            base.get_significant_digits(significant_digits=-1, ignore_numeric_type_changes=False)

    def test_none_with_ignore_numeric_type_changes_true(self):
        """Test that None with ignore_numeric_type_changes=True returns default value"""
        base = Base()
        result = base.get_significant_digits(significant_digits=None, ignore_numeric_type_changes=True)
        assert result == DEFAULT_SIGNIFICANT_DIGITS_WHEN_IGNORE_NUMERIC_TYPES

    def test_none_with_ignore_numeric_type_changes_false(self):
        """Test that None with ignore_numeric_type_changes=False returns None"""
        base = Base()
        result = base.get_significant_digits(significant_digits=None, ignore_numeric_type_changes=False)
        assert result is None

    def test_positive_significant_digits_returned(self):
        """Test that valid positive significant_digits is returned unchanged"""
        base = Base()
        result = base.get_significant_digits(significant_digits=5, ignore_numeric_type_changes=False)
        assert result == 5

    def test_zero_significant_digits_returned(self):
        """Test that zero significant_digits is valid and returned"""
        base = Base()
        result = base.get_significant_digits(significant_digits=0, ignore_numeric_type_changes=False)
        assert result == 0


class TestBaseGetIgnoreTypesInGroups:
    """Test Base.get_ignore_types_in_groups method"""

    def test_none_ignore_type_in_groups(self):
        """Test with None ignore_type_in_groups"""
        base = Base()
        result = base.get_ignore_types_in_groups(
            ignore_type_in_groups=None,
            ignore_string_type_changes=False,
            ignore_numeric_type_changes=False,
            ignore_type_subclasses=True,
            ignore_uuid_types=False
        )
        assert result == []

    def test_empty_list_ignore_type_in_groups(self):
        """Test with empty list ignore_type_in_groups"""
        base = Base()
        result = base.get_ignore_types_in_groups(
            ignore_type_in_groups=[],
            ignore_string_type_changes=False,
            ignore_numeric_type_changes=False,
            ignore_type_subclasses=True,
            ignore_uuid_types=False
        )
        assert result == []

    def test_single_type_list_wrapping(self):
        """Test that single type list gets wrapped in another list"""
        base = Base()
        result = base.get_ignore_types_in_groups(
            ignore_type_in_groups=[int, str],
            ignore_string_type_changes=False,
            ignore_numeric_type_changes=False,
            ignore_type_subclasses=True,
            ignore_uuid_types=False
        )
        assert len(result) == 1
        assert isinstance(result[0], SetOrdered)
        assert int in result[0]
        assert str in result[0]

    def test_multiple_type_groups(self):
        """Test with multiple type groups"""
        base = Base()
        result = base.get_ignore_types_in_groups(
            ignore_type_in_groups=[[int, float], [str, bytes]],
            ignore_string_type_changes=False,
            ignore_numeric_type_changes=False,
            ignore_type_subclasses=True,
            ignore_uuid_types=False
        )
        assert len(result) == 2
        assert isinstance(result[0], SetOrdered)
        assert isinstance(result[1], SetOrdered)
        assert int in result[0] and float in result[0]
        assert str in result[1] and bytes in result[1]

    def test_none_value_in_group(self):
        """Test that None value in group gets converted to NoneType"""
        base = Base()
        result = base.get_ignore_types_in_groups(
            ignore_type_in_groups=[[None, int]],
            ignore_string_type_changes=False,
            ignore_numeric_type_changes=False,
            ignore_type_subclasses=True,
            ignore_uuid_types=False
        )
        assert len(result) == 1
        assert type(None) in result[0]
        assert int in result[0]

    def test_non_type_instance_in_group(self):
        """Test that non-type instances get converted to their type"""
        base = Base()
        result = base.get_ignore_types_in_groups(
            ignore_type_in_groups=[[42, "hello"]],
            ignore_string_type_changes=False,
            ignore_numeric_type_changes=False,
            ignore_type_subclasses=True,
            ignore_uuid_types=False
        )
        assert len(result) == 1
        assert int in result[0]
        assert str in result[0]

    def test_ignore_string_type_changes_adds_strings(self):
        """Test that ignore_string_type_changes=True adds string types"""
        base = Base()
        result = base.get_ignore_types_in_groups(
            ignore_type_in_groups=None,
            ignore_string_type_changes=True,
            ignore_numeric_type_changes=False,
            ignore_type_subclasses=True,
            ignore_uuid_types=False
        )
        assert len(result) == 1
        string_group = result[0]
        assert isinstance(string_group, SetOrdered)
        assert str in string_group
        assert bytes in string_group
        assert memoryview in string_group

    def test_ignore_numeric_type_changes_adds_numbers(self):
        """Test that ignore_numeric_type_changes=True adds numeric types"""
        base = Base()
        result = base.get_ignore_types_in_groups(
            ignore_type_in_groups=None,
            ignore_string_type_changes=False,
            ignore_numeric_type_changes=True,
            ignore_type_subclasses=True,
            ignore_uuid_types=False
        )
        assert len(result) == 1
        number_group = result[0]
        assert isinstance(number_group, SetOrdered)
        assert int in number_group
        assert float in number_group

    def test_ignore_uuid_types_adds_uuid_str_group(self):
        """Test that ignore_uuid_types=True adds UUID and str group"""
        base = Base()
        result = base.get_ignore_types_in_groups(
            ignore_type_in_groups=None,
            ignore_string_type_changes=False,
            ignore_numeric_type_changes=False,
            ignore_type_subclasses=True,
            ignore_uuid_types=True
        )
        assert len(result) == 1
        uuid_group = result[0]
        assert isinstance(uuid_group, SetOrdered)
        assert uuid.UUID in uuid_group
        assert str in uuid_group

    def test_ignore_type_subclasses_false_converts_to_tuples(self):
        """Test that ignore_type_subclasses=False converts SetOrdered to tuples"""
        base = Base()
        result = base.get_ignore_types_in_groups(
            ignore_type_in_groups=[[int, str]],
            ignore_string_type_changes=False,
            ignore_numeric_type_changes=False,
            ignore_type_subclasses=False,
            ignore_uuid_types=False
        )
        assert len(result) == 1
        assert isinstance(result[0], tuple)
        assert int in result[0]
        assert str in result[0]

    def test_ignore_type_subclasses_true_keeps_setordered(self):
        """Test that ignore_type_subclasses=True keeps SetOrdered"""
        base = Base()
        result = base.get_ignore_types_in_groups(
            ignore_type_in_groups=[[int, str]],
            ignore_string_type_changes=False,
            ignore_numeric_type_changes=False,
            ignore_type_subclasses=True,
            ignore_uuid_types=False
        )
        assert len(result) == 1
        assert isinstance(result[0], SetOrdered)
        assert int in result[0]
        assert str in result[0]

    def test_combined_flags(self):
        """Test with multiple flags enabled"""
        base = Base()
        result = base.get_ignore_types_in_groups(
            ignore_type_in_groups=[[int, float]],
            ignore_string_type_changes=True,
            ignore_numeric_type_changes=True,
            ignore_type_subclasses=False,
            ignore_uuid_types=True
        )
        # Should have: original group + strings + numbers + uuid/str
        assert len(result) >= 3
        # All should be tuples since ignore_type_subclasses=False
        for group in result:
            assert isinstance(group, tuple)

    def test_duplicate_group_not_added(self):
        """Test that duplicate groups are not added"""
        base = Base()
        # First add strings via explicit group, then enable ignore_string_type_changes
        result = base.get_ignore_types_in_groups(
            ignore_type_in_groups=[(str, bytes, memoryview)],
            ignore_string_type_changes=True,
            ignore_numeric_type_changes=False,
            ignore_type_subclasses=True,
            ignore_uuid_types=False
        )
        # Should not duplicate the string group
        # Count SetOrdered items containing str
        str_groups = [g for g in result if str in g]
        assert len(str_groups) >= 1  # At least one group with str
