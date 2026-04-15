"""
Unit tests for Delta._get_elem_and_compare_to_old_value targeting uncovered lines.
"""
import pytest

from deepdiff.delta import (
    Delta,
    DeltaError,
    UNABLE_TO_GET_ITEM_MSG,
    UNABLE_TO_GET_PATH_MSG,
    INVALID_ACTION_WHEN_CALLING_GET_ELEM,
    VERIFICATION_MSG,
)
from deepdiff.helper import not_found
from deepdiff.path import GET, GETATTR


def _make_delta(**kwargs):
    """Create a minimal Delta with an empty diff and optional kwargs."""
    return Delta(diff={}, **kwargs)


class WeirdList(list):
    """List subclass that raises IndexError for a specific index on read."""
    def __init__(self, data, bad_index):
        super().__init__(data)
        self._bad_index = bad_index

    def __getitem__(self, idx):
        if idx == self._bad_index:
            raise IndexError(f"forced error at index {idx}")
        return super().__getitem__(idx)


class TestGetElemDunderCheck:
    """Lines 242-244: check_elem raises ValueError for dunder attributes."""

    def test_dunder_elem_returns_not_found(self):
        delta = _make_delta(raise_errors=False, log_errors=False)
        obj = {}
        result = delta._get_elem_and_compare_to_old_value(
            obj, 'root.__foo__', expected_old_value=None, elem='__foo__', action=GET
        )
        assert result is not_found

    def test_dunder_elem_raises_when_raise_errors(self):
        delta = _make_delta(raise_errors=True)
        obj = {}
        with pytest.raises(DeltaError):
            delta._get_elem_and_compare_to_old_value(
                obj, 'root.__foo__', expected_old_value=None, elem='__foo__', action=GET
            )


class TestGetElemInvalidAction:
    """Line 252: invalid action raises DeltaError."""

    def test_invalid_action_raises(self):
        delta = _make_delta(raise_errors=True)
        obj = {'key': 'val'}
        with pytest.raises(DeltaError):
            delta._get_elem_and_compare_to_old_value(
                obj, 'root', expected_old_value=None, elem='key', action='invalid_action'
            )


class TestGetElemForceNextElementList:
    """Line 259: force=True, forced_old_value=None, next_element is not a string -> _forced_old_value = []"""

    def test_force_with_non_string_next_element_uses_list(self):
        delta = _make_delta(force=True, raise_errors=False, log_errors=False)
        obj = {}
        # 'missing' key doesn't exist -> KeyError -> force path
        result = delta._get_elem_and_compare_to_old_value(
            obj, 'root', expected_old_value=None, elem='missing', action=GET,
            next_element=0  # not None and not str -> _forced_old_value = []
        )
        assert result == []
        assert obj['missing'] == []


class TestGetElemForceForcedOldValue:
    """Line 261: force=True, forced_old_value is not None -> use provided forced_old_value."""

    def test_force_with_provided_forced_old_value(self):
        delta = _make_delta(force=True, raise_errors=False, log_errors=False)
        obj = {}
        custom_value = {'preset': True}
        result = delta._get_elem_and_compare_to_old_value(
            obj, 'root', expected_old_value=None, elem='missing', action=GET,
            forced_old_value=custom_value
        )
        assert result == custom_value
        assert obj['missing'] == custom_value


class TestGetElemForceListElemInRange:
    """Lines 264-265: force=True, action=GET, obj is list, elem is int and elem < len(obj)."""

    def test_force_list_elem_in_range_sets_existing_slot(self):
        delta = _make_delta(force=True, raise_errors=False, log_errors=False)
        # WeirdList raises IndexError for index 0, but len > 0 so elem < len is True
        obj = WeirdList([1, 2, 3], bad_index=0)
        result = delta._get_elem_and_compare_to_old_value(
            obj, 'root[0]', expected_old_value=None, elem=0, action=GET
        )
        assert result == {}
        assert list.__getitem__(obj, 0) == {}  # bypass WeirdList.__getitem__ override


class TestGetElemForceListAppend:
    """Line 267: force=True, action=GET, obj is list, elem >= len(obj) -> append."""

    def test_force_list_elem_out_of_range_appends(self):
        delta = _make_delta(force=True, raise_errors=False, log_errors=False)
        obj = []
        result = delta._get_elem_and_compare_to_old_value(
            obj, 'root[0]', expected_old_value=None, elem=0, action=GET
        )
        assert result == {}
        assert obj == [{}]

    def test_force_list_large_elem_appends(self):
        delta = _make_delta(force=True, raise_errors=False, log_errors=False)
        obj = [1]
        result = delta._get_elem_and_compare_to_old_value(
            obj, 'root[5]', expected_old_value=None, elem=5, action=GET
        )
        assert result == {}
        assert obj[-1] == {}


class TestGetElemForceGetattr:
    """Lines 270-271: force=True, action=GETATTR -> setattr and return."""

    def test_force_getattr_sets_attribute(self):
        delta = _make_delta(force=True, raise_errors=False, log_errors=False)

        class Obj:
            pass

        obj = Obj()
        result = delta._get_elem_and_compare_to_old_value(
            obj, 'root.missing_attr', expected_old_value=None, elem='missing_attr', action=GETATTR
        )
        assert result == {}
        assert getattr(obj, 'missing_attr') == {}

    def test_force_getattr_with_forced_old_value(self):
        delta = _make_delta(force=True, raise_errors=False, log_errors=False)

        class Obj:
            pass

        obj = Obj()
        result = delta._get_elem_and_compare_to_old_value(
            obj, 'root.attr', expected_old_value=None, elem='attr', action=GETATTR,
            forced_old_value=[1, 2, 3]
        )
        assert result == [1, 2, 3]
        assert getattr(obj, 'attr') == [1, 2, 3]


class TestGetElemNotFoundPathAsList:
    """Lines 273-275: path_for_err_reporting is list/tuple, stringify it."""

    def test_path_as_list_stringified_for_error(self):
        delta = _make_delta(raise_errors=True, log_errors=False)
        obj = {}
        path_as_list = [('root', GET), ('key', GET)]
        with pytest.raises(DeltaError):
            delta._get_elem_and_compare_to_old_value(
                obj, path_as_list, expected_old_value=None, elem='missing', action=GET
            )

    def test_path_as_tuple_stringified_for_error(self):
        delta = _make_delta(raise_errors=True, log_errors=False)
        obj = {}
        path_as_tuple = (('root', GET), ('key', GET))
        with pytest.raises(DeltaError):
            delta._get_elem_and_compare_to_old_value(
                obj, path_as_tuple, expected_old_value=None, elem='missing', action=GET
            )


class TestGetElemBidirectionalVerification:
    """Lines 276-279: bidirectional=True logs/raises VERIFICATION_MSG on missing key."""

    def test_bidirectional_raises_on_missing_key(self):
        delta = _make_delta(bidirectional=True, raise_errors=True, log_errors=False)
        obj = {}
        with pytest.raises(DeltaError):
            delta._get_elem_and_compare_to_old_value(
                obj, 'root.key', expected_old_value='old', elem='key', action=GET
            )

    def test_bidirectional_returns_not_found_when_no_raise(self):
        delta = _make_delta(bidirectional=True, raise_errors=False, log_errors=False)
        obj = {}
        result = delta._get_elem_and_compare_to_old_value(
            obj, 'root.key', expected_old_value='old', elem='key', action=GET
        )
        assert result is not_found


class TestGetElemUnidirectionalUnableToGetPath:
    """Line 281: bidirectional=False logs/raises UNABLE_TO_GET_PATH_MSG."""

    def test_unidirectional_raises_on_missing_key(self):
        delta = _make_delta(bidirectional=False, raise_errors=True, log_errors=False)
        obj = {}
        with pytest.raises(DeltaError):
            delta._get_elem_and_compare_to_old_value(
                obj, 'root.key', expected_old_value=None, elem='missing', action=GET
            )

    def test_unidirectional_returns_not_found_when_no_raise(self):
        delta = _make_delta(bidirectional=False, raise_errors=False, log_errors=False)
        obj = {}
        result = delta._get_elem_and_compare_to_old_value(
            obj, 'root.key', expected_old_value=None, elem='missing', action=GET
        )
        assert result is not_found
