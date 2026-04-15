import pytest
import uuid
from deepdiff.base import Base, DEFAULT_SIGNIFICANT_DIGITS_WHEN_IGNORE_NUMERIC_TYPES
from deepdiff.helper import SetOrdered


class TestGetSignificantDigits:

    def setup_method(self):
        self.base = Base()

    def test_negative_significant_digits_raises(self):
        with pytest.raises(ValueError, match="significant_digits must be None or a non-negative integer"):
            self.base.get_significant_digits(-1, False)

    def test_negative_significant_digits_raises_with_ignore_numeric(self):
        with pytest.raises(ValueError, match="significant_digits must be None or a non-negative integer"):
            self.base.get_significant_digits(-5, True)

    def test_none_without_ignore_numeric_type_changes_returns_none(self):
        result = self.base.get_significant_digits(None, False)
        assert result is None

    def test_none_with_ignore_numeric_type_changes_returns_default(self):
        result = self.base.get_significant_digits(None, True)
        assert result == DEFAULT_SIGNIFICANT_DIGITS_WHEN_IGNORE_NUMERIC_TYPES

    def test_valid_significant_digits_returned_as_is(self):
        result = self.base.get_significant_digits(5, False)
        assert result == 5

    def test_zero_significant_digits_returned(self):
        result = self.base.get_significant_digits(0, False)
        assert result == 0


class TestGetIgnoreTypesInGroups:

    def setup_method(self):
        self.base = Base()

    def test_empty_ignore_type_in_groups_returns_empty(self):
        result = self.base.get_ignore_types_in_groups(
            None, False, False, False)
        assert result == []

    def test_empty_list_returns_empty(self):
        result = self.base.get_ignore_types_in_groups([], False, False, False)
        assert result == []

    def test_single_type_group_wrapped_in_list(self):
        result = self.base.get_ignore_types_in_groups(
            [int, float], False, False, True)
        assert len(result) == 1
        assert int in result[0]
        assert float in result[0]

    def test_nested_type_group(self):
        result = self.base.get_ignore_types_in_groups(
            [[int, float]], False, False, True)
        assert len(result) == 1
        assert int in result[0]
        assert float in result[0]

    def test_ignore_string_type_changes_appends_strings(self):
        result = self.base.get_ignore_types_in_groups(
            None, True, False, True)
        assert len(result) == 1
        expected = SetOrdered(self.base.strings)
        assert result[0] == expected

    def test_ignore_numeric_type_changes_appends_numbers(self):
        result = self.base.get_ignore_types_in_groups(
            None, False, True, True)
        assert len(result) == 1
        expected = SetOrdered(self.base.numbers)
        assert result[0] == expected

    def test_ignore_string_and_numeric_type_changes(self):
        result = self.base.get_ignore_types_in_groups(
            None, True, True, True)
        assert len(result) == 2

    def test_ignore_uuid_types_appends_uuid_str_group(self):
        result = self.base.get_ignore_types_in_groups(
            None, False, False, True, ignore_uuid_types=True)
        assert len(result) == 1
        assert uuid.UUID in result[0]
        assert str in result[0]

    def test_no_ignore_type_subclasses_converts_to_tuples(self):
        result = self.base.get_ignore_types_in_groups(
            None, True, False, False)
        assert all(isinstance(item, tuple) for item in result)

    def test_ignore_type_subclasses_keeps_set_ordered(self):
        result = self.base.get_ignore_types_in_groups(
            None, True, False, True)
        assert all(isinstance(item, SetOrdered) for item in result)

    def test_none_item_in_group_converts_to_none_type(self):
        result = self.base.get_ignore_types_in_groups(
            [[None, int]], False, False, True)
        assert len(result) == 1
        assert type(None) in result[0]
        assert int in result[0]

    def test_strings_not_duplicated_when_already_in_groups(self):
        strings_group = [str, bytes, memoryview]
        result = self.base.get_ignore_types_in_groups(
            [strings_group], True, False, True)
        assert len(result) == 1

    def test_numbers_not_duplicated_when_already_in_groups(self):
        numbers_list = list(self.base.numbers)
        result = self.base.get_ignore_types_in_groups(
            [numbers_list], False, True, True)
        assert len(result) == 1
