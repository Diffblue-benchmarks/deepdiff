"""Tests to improve coverage for DeepDiff._use_custom_operator method"""
import pytest
from deepdiff import DeepDiff
from deepdiff.operator import BaseOperator


def test_use_custom_operator_match_and_prevent_default():
    """Test _use_custom_operator when operator matches and prevents default diffing (lines 1695-1698)"""
    class CustomOperator(BaseOperator):
        def give_up_diffing(self, level, diff_instance):
            # Return True to prevent default diffing
            return True

    operator = CustomOperator(types=[str])
    diff = DeepDiff(
        {'key': 'value1'},
        {'key': 'value2'},
        custom_operators=[operator]
    )
    # Operator should prevent default diffing for strings
    # So no differences should be reported
    assert not diff


def test_use_custom_operator_match_but_no_prevent_default():
    """Test _use_custom_operator when operator matches but does not prevent default diffing"""
    class CustomOperator(BaseOperator):
        def give_up_diffing(self, level, diff_instance):
            # Return False to allow default diffing
            return False

    operator = CustomOperator(types=[str])
    diff = DeepDiff(
        {'key': 'value1'},
        {'key': 'value2'},
        custom_operators=[operator]
    )
    # Operator allows default diffing, so differences should be reported
    assert 'values_changed' in diff


def test_use_custom_operator_with_regex_path_match():
    """Test _use_custom_operator with regex path matching (lines 1695-1698)"""
    class PathBasedOperator(BaseOperator):
        def give_up_diffing(self, level, diff_instance):
            # For specific paths, prevent diffing
            return True

    operator = PathBasedOperator(regex_paths=[r"root\['data'\]"])
    diff = DeepDiff(
        {'data': 100, 'other': 200},
        {'data': 999, 'other': 300},
        custom_operators=[operator]
    )
    # Operator should prevent diffing for 'data' key
    # But 'other' key should still be diffed
    assert 'values_changed' in diff
    # Check that 'data' is not in the diff
    if 'values_changed' in diff:
        paths = [str(path) for path in diff['values_changed'].keys()]
        assert not any('data' in path for path in paths)


def test_use_custom_operator_multiple_operators():
    """Test _use_custom_operator with multiple custom operators (line 1694)"""
    class FirstOperator(BaseOperator):
        def give_up_diffing(self, level, diff_instance):
            return False

    class SecondOperator(BaseOperator):
        def give_up_diffing(self, level, diff_instance):
            # This one prevents diffing
            return True

    operator1 = FirstOperator(types=[int])
    operator2 = SecondOperator(types=[int])

    diff = DeepDiff(
        {'num': 1},
        {'num': 2},
        custom_operators=[operator1, operator2]
    )
    # Second operator should prevent diffing
    assert not diff


def test_use_custom_operator_no_match():
    """Test _use_custom_operator when no operator matches (returns False at line 1700)"""
    class NoMatchOperator(BaseOperator):
        def give_up_diffing(self, level, diff_instance):
            return True

    # Operator only matches floats, but we're comparing ints
    operator = NoMatchOperator(types=[float])
    diff = DeepDiff(
        {'num': 1},
        {'num': 2},
        custom_operators=[operator]
    )
    # No operator matches, so default diffing occurs
    assert 'values_changed' in diff


def test_use_custom_operator_nested_objects():
    """Test _use_custom_operator with nested objects"""
    class NestedOperator(BaseOperator):
        def give_up_diffing(self, level, diff_instance):
            # Prevent diffing for nested dictionaries
            return True

    operator = NestedOperator(types=[dict])
    diff = DeepDiff(
        {'outer': {'inner': {'value': 1}}},
        {'outer': {'inner': {'value': 2}}},
        custom_operators=[operator]
    )
    # Operator should prevent diffing for nested dicts
    assert not diff
