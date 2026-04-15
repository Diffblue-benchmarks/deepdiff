"""
Unit tests for Delta._simple_set_elem_value targeting uncovered lines.
"""
import pytest

from deepdiff.delta import Delta, DeltaError, ELEM_NOT_FOUND_TO_ADD_MSG
from deepdiff.helper import not_found
from deepdiff.path import GET, GETATTR


def _make_delta(**kwargs):
    """Create a minimal Delta with an empty diff and optional kwargs."""
    # Use diff={} (a Mapping) so it passes the `if diff is not None` check.
    return Delta(diff={}, **kwargs)


class TestSimpleSetElemValueFillStatic:
    """Lines 296-302: fill path with static value when elem > len(obj)."""

    def test_fill_static_value_fills_gaps_and_appends(self):
        delta = _make_delta(fill=None)
        obj = []
        delta._simple_set_elem_value(obj, 'root[3]', elem=3, value='v', action=GET)
        # indices 0,1,2 filled with None, index 3 has 'v'
        assert obj == [None, None, None, 'v']

    def test_fill_static_value_single_gap(self):
        delta = _make_delta(fill=0)
        obj = [10]
        delta._simple_set_elem_value(obj, 'root[3]', elem=3, value=99, action=GET)
        assert obj == [10, 0, 0, 99]

    def test_fill_static_value_no_existing_elements(self):
        delta = _make_delta(fill='placeholder')
        obj = []
        delta._simple_set_elem_value(obj, 'root[2]', elem=2, value='end', action=GET)
        assert obj == ['placeholder', 'placeholder', 'end']


class TestSimpleSetElemValueFillCallable:
    """Lines 298-299: fill path with callable fill."""

    def test_fill_callable_fills_gaps(self):
        delta = _make_delta(fill=lambda obj, val, path: len(obj))
        obj = []
        delta._simple_set_elem_value(obj, 'root[3]', elem=3, value='v', action=GET)
        # callable receives current obj length as fill value: 0, 1, 2
        assert obj == [0, 1, 2, 'v']

    def test_fill_callable_single_gap(self):
        call_count = []

        def filler(obj, val, path):
            call_count.append(1)
            return -1

        delta = _make_delta(fill=filler)
        obj = [10]
        delta._simple_set_elem_value(obj, 'root[3]', elem=3, value=99, action=GET)
        assert obj == [10, -1, -1, 99]
        assert len(call_count) == 2


class TestSimpleSetElemValueElemNotFound:
    """Line 304: elem not found when no fill and elem > len(obj) + 1."""

    def test_raises_when_no_fill_and_elem_out_of_range(self):
        delta = _make_delta(raise_errors=True)
        obj = []
        with pytest.raises(DeltaError):
            delta._simple_set_elem_value(obj, 'root[5]', elem=5, value='v', action=GET)

    def test_logs_when_no_fill_and_elem_out_of_range(self, caplog):
        import logging
        delta = _make_delta(raise_errors=False, log_errors=True)
        obj = []
        with caplog.at_level(logging.ERROR):
            delta._simple_set_elem_value(obj, 'root[5]', elem=5, value='v', action=GET)
        assert any('5' in r.message for r in caplog.records)


class TestSimpleSetElemValueInvalidAction:
    """Line 308: invalid action raises DeltaError (not caught by inner except)."""

    def test_invalid_action_raises_delta_error(self):
        delta = _make_delta(raise_errors=True)
        obj = [1, 2, 3]
        with pytest.raises(DeltaError):
            delta._simple_set_elem_value(obj, 'root', elem=0, value=99, action='invalid_action')


class TestSimpleSetElemValueOuterExcept:
    """Lines 309-310: outer except catches AttributeError/TypeError."""

    def test_setattr_on_non_settable_raises_and_logs(self):
        delta = _make_delta(raise_errors=True)
        # setattr on an int will raise AttributeError, caught by outer except and re-raised
        with pytest.raises(DeltaError):
            delta._simple_set_elem_value(1, 'root.x', elem='x', value=5, action=GETATTR)

    def test_unhashable_key_raises_and_logs(self):
        delta = _make_delta(raise_errors=True)
        obj = {}
        # using an unhashable type as dict key raises TypeError
        with pytest.raises(DeltaError):
            delta._simple_set_elem_value(obj, 'root', elem=[], value=1, action=GET)
