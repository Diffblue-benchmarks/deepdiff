import re
import time
import datetime
from decimal import Decimal
from fractions import Fraction
from typing import NamedTuple
from unittest.mock import patch

import pytest
import numpy as np

from deepdiff.helper import (
    SetOrdered,
    EnumBase,
    _int_or_zero,
    get_semvar_as_integer,
    short_repr,
    OtherTypes,
    Skipped,
    add_to_frozen_set,
    convert_item_or_items_into_set_else_none,
    add_root_to_paths,
    convert_item_or_items_into_compiled_regexes_else_none,
    get_id,
    get_type,
    numpy_dtype_string_to_type,
    type_in_type_group,
    type_is_subclass_of_type_group,
    get_doc,
    number_to_string,
    cartesian_product,
    cartesian_product_of_shape,
    get_numpy_ndarray_rows,
    _NotFound,
    not_found,
    RepeatedTimer,
    _eval_decimal,
    _eval_datetime,
    _eval_date,
    literal_eval_extended,
    time_to_seconds,
    datetime_normalize,
    has_timezone,
    get_truncate_datetime,
    cartesian_product_numpy,
    diff_numpy_array,
    get_homogeneous_numpy_compatible_type_of_seq,
    detailed__dict__,
    named_tuple_repr,
)


class TestSetOrderedRepr:
    def test_repr_returns_list_string(self):
        s = SetOrdered([1, 2, 3])
        result = repr(s)
        assert result == str(list(s))

    def test_repr_empty(self):
        s = SetOrdered()
        assert repr(s) == '[]'


class TestEnumBase:
    def test_repr(self):
        class Color(EnumBase):
            red = 'red'

        assert repr(Color.red) == "'red'"

    def test_str(self):
        class Color(EnumBase):
            blue = 'blue'

        assert str(Color.blue) == 'blue'


class TestIntOrZero:
    def test_integer_string(self):
        assert _int_or_zero('42') == 42

    def test_mixed_string(self):
        assert _int_or_zero('12c') == 12

    def test_no_digits(self):
        assert _int_or_zero('abc') == 0

    def test_digits_scattered(self):
        assert _int_or_zero('a1b2c') == 12

    def test_empty_string(self):
        assert _int_or_zero('') == 0


class TestGetSemvarAsInteger:
    def test_full_version(self):
        assert get_semvar_as_integer('1.23.5') == 1023005

    def test_short_version(self):
        assert get_semvar_as_integer('1.2') == 1002000

    def test_long_version(self):
        result = get_semvar_as_integer('1.2.3.4')
        assert result == get_semvar_as_integer('1.2.3')

    def test_single_version(self):
        assert get_semvar_as_integer('5') == 5000000

    def test_version_with_suffix(self):
        # '1rc1' -> _int_or_zero extracts digits: 1 and 1 -> 11
        result = get_semvar_as_integer('1.0.1rc1')
        assert result == 1000011


class TestShortRepr:
    def test_short_item(self):
        result = short_repr('hi')
        assert result == "'hi'"

    def test_long_item(self):
        long_str = 'a' * 100
        result = short_repr(long_str)
        assert len(result) <= 15 + 4  # max_length + quotes
        assert '...' in result

    def test_exactly_max_length(self):
        item = 'x' * 15
        result = short_repr(item, max_length=15)
        # repr adds quotes, so it will be > 15 and get truncated
        assert '...' in result

    def test_custom_max_length(self):
        result = short_repr('hello world', max_length=8)
        # The repr of 'hello world' is "'hello world'" (13 chars), which is > max_length=8
        # result becomes "'hell...'" which has length 9 (max_length - 3 chars from start + '...' + last char)
        assert '...' in result


class TestOtherTypesRepr:
    def test_skipped_repr(self):
        s = Skipped()
        result = repr(s)
        assert 'Skipped' in result

    def test_skipped_str(self):
        s = Skipped()
        assert str(s) == repr(s)


class TestAddToFrozenSet:
    def test_adds_item(self):
        fs = frozenset({1, 2})
        result = add_to_frozen_set(fs, 3)
        assert result == frozenset({1, 2, 3})

    def test_empty_set(self):
        result = add_to_frozen_set(frozenset(), 5)
        assert result == frozenset({5})


class TestConvertItemOrItemsIntoSetElseNone:
    def test_string_input(self):
        result = convert_item_or_items_into_set_else_none('hello')
        assert result == {'hello'}

    def test_list_input(self):
        result = convert_item_or_items_into_set_else_none(['a', 'b'])
        assert result == {'a', 'b'}

    def test_none_input(self):
        assert convert_item_or_items_into_set_else_none(None) is None

    def test_empty_list(self):
        assert convert_item_or_items_into_set_else_none([]) is None


class TestAddRootToPaths:
    def test_none_returns_none(self):
        assert add_root_to_paths(None) is None

    def test_already_has_root(self):
        result = add_root_to_paths(['root.foo'])
        assert 'root.foo' in result

    def test_digit_path(self):
        result = add_root_to_paths(['5'])
        assert "root['5']" in result
        assert 'root[5]' in result

    def test_starts_with_digit(self):
        result = add_root_to_paths(['5foo'])
        assert "root['5foo']" in result

    def test_normal_key(self):
        result = add_root_to_paths(['foo'])
        assert 'root.foo' in result
        assert "root['foo']" in result


class TestConvertItemOrItemsIntoCompiledRegexes:
    def test_string_input(self):
        result = convert_item_or_items_into_compiled_regexes_else_none(r'\d+')
        assert len(result) == 1
        assert result[0].pattern == r'\d+'

    def test_compiled_regex_input(self):
        compiled = re.compile(r'\w+')
        result = convert_item_or_items_into_compiled_regexes_else_none(compiled)
        assert result[0] is compiled

    def test_list_input(self):
        result = convert_item_or_items_into_compiled_regexes_else_none([r'\d+', r'\w+'])
        assert len(result) == 2

    def test_none_input(self):
        assert convert_item_or_items_into_compiled_regexes_else_none(None) is None

    def test_empty_list(self):
        assert convert_item_or_items_into_compiled_regexes_else_none([]) is None


class TestGetId:
    def test_returns_string_with_prefix(self):
        obj = object()
        result = get_id(obj)
        assert result.startswith('!>*id')
        assert str(id(obj)) in result


class TestGetType:
    def test_regular_object(self):
        assert get_type(42) == int

    def test_class_returns_class(self):
        assert get_type(int) == int

    def test_numpy_array(self):
        arr = np.array([1, 2, 3], dtype=np.int32)
        assert get_type(arr) == np.int32


class TestNumpyDtypeStringToType:
    def test_int64(self):
        result = numpy_dtype_string_to_type('int64')
        assert result == np.int64

    def test_float64(self):
        result = numpy_dtype_string_to_type('float64')
        assert result == np.float64


class TestTypeInTypeGroup:
    def test_in_group(self):
        assert type_in_type_group(42, (int, str)) is True

    def test_not_in_group(self):
        assert type_in_type_group(42.0, (int, str)) is False


class TestTypeIsSubclassOfTypeGroup:
    def test_isinstance(self):
        assert type_is_subclass_of_type_group(True, (int,)) is True

    def test_issubclass(self):
        assert type_is_subclass_of_type_group(bool, (int,)) is True

    def test_not_subclass(self):
        assert type_is_subclass_of_type_group('hello', (int,)) is False

    def test_type_in_group(self):
        assert type_is_subclass_of_type_group(42, (int,)) is True


class TestGetDoc:
    def test_returns_string(self):
        # Should return a string (either the doc or an error message)
        result = get_doc('diff.rst')
        assert isinstance(result, str)


class TestNumberToString:
    def test_integer(self):
        assert number_to_string(1, 5) == '1.00000'

    def test_float(self):
        assert number_to_string(3.14159, 2) == '3.14'

    def test_decimal(self):
        result = number_to_string(Decimal('1.23456'), 2)
        assert result == '1.23'

    def test_fraction(self):
        result = number_to_string(Fraction(1, 3), 2)
        assert '0.33' in result

    def test_complex(self):
        result = number_to_string(1.0 + 2.0j, 1)
        assert '+' in result

    def test_zero(self):
        result = number_to_string(0.0, 2)
        assert result == '0.00'

    def test_negative_zero(self):
        result = number_to_string(-0.0, 2)
        assert result == '0.00'

    def test_non_number_returned_as_is(self):
        result = number_to_string('hello', 2)
        assert result == 'hello'

    def test_exponential_notation(self):
        result = number_to_string(12345.0, 2, 'e')
        assert 'e' in result

    def test_invalid_notation_raises(self):
        with pytest.raises(ValueError):
            number_to_string(1.0, 2, 'x')

    def test_zero_significant_digits(self):
        result = number_to_string(3.7, 0)
        assert result == '4'

    def test_fraction_zero_digits(self):
        result = number_to_string(Fraction(5, 2), 0)
        assert result == '2' or result == '3'  # round(2.5) = 2 in Python3


class TestCartesianProduct:
    def test_basic(self):
        result = list(cartesian_product([(1,), (2,)], [3, 4]))
        assert (1, 3) in result
        assert (1, 4) in result
        assert (2, 3) in result
        assert (2, 4) in result

    def test_empty(self):
        result = list(cartesian_product([], [1, 2]))
        assert result == []


class TestCartesianProductOfShape:
    def test_single_dimension(self):
        result = list(cartesian_product_of_shape([3]))
        assert result == [(0,), (1,), (2,)]

    def test_two_dimensions(self):
        result = list(cartesian_product_of_shape([2, 3]))
        assert len(result) == 6
        assert (0, 0) in result
        assert (1, 2) in result

    def test_empty(self):
        result = list(cartesian_product_of_shape([]))
        assert result == [()]


class TestGetNumpyNdarrayRows:
    def test_1d_array(self):
        arr = np.array([10, 20, 30])
        rows = list(get_numpy_ndarray_rows(arr))
        assert len(rows) == 1
        assert rows[0][0] == ()

    def test_2d_array(self):
        arr = np.array([[1, 2], [3, 4]])
        rows = list(get_numpy_ndarray_rows(arr))
        assert len(rows) == 2
        paths = [r[0] for r in rows]
        assert (0,) in paths
        assert (1,) in paths

    def test_with_explicit_shape(self):
        arr = np.array([[1, 2], [3, 4]])
        rows = list(get_numpy_ndarray_rows(arr, shape=(2, 2)))
        assert len(rows) == 2


class TestNotFound:
    def test_eq_returns_false(self):
        nf = _NotFound()
        assert (nf == nf) is False
        assert (nf == 'anything') is False

    def test_repr(self):
        nf = _NotFound()
        assert repr(nf) == 'not found'

    def test_str(self):
        nf = _NotFound()
        assert str(nf) == 'not found'


class TestRepeatedTimer:
    def test_init_and_stop(self):
        called = []

        def fn(duration):
            called.append(duration)

        timer = RepeatedTimer(10, fn)
        assert timer.is_running is True
        duration = timer.stop()
        assert timer.is_running is False
        assert isinstance(duration, int)

    def test_get_duration_sec(self):
        called = []

        def fn(duration):
            called.append(duration)

        timer = RepeatedTimer(10, fn)
        d = timer._get_duration_sec()
        timer.stop()
        assert d >= 0

    def test_stop_when_timer_is_none(self):
        called = []

        def fn(duration):
            called.append(duration)

        timer = RepeatedTimer(10, fn)
        timer._timer.cancel()
        timer._timer = None
        duration = timer.stop()
        assert isinstance(duration, int)

    def test_start_does_not_double_start(self):
        called = []

        def fn(duration):
            called.append(duration)

        timer = RepeatedTimer(10, fn)
        assert timer.is_running is True
        timer.start()  # calling start again should be a no-op
        assert timer.is_running is True
        timer.stop()


class TestEvalDecimal:
    def test_decimal(self):
        assert _eval_decimal('10.5') == Decimal('10.5')


class TestEvalDatetime:
    def test_datetime(self):
        result = _eval_datetime('2021, 1, 15, 10, 30, 0')
        assert result == datetime.datetime(2021, 1, 15, 10, 30, 0)


class TestEvalDate:
    def test_date(self):
        result = _eval_date('2021, 6, 15')
        assert result == datetime.date(2021, 6, 15)


class TestLiteralEvalExtended:
    def test_basic_int(self):
        assert literal_eval_extended('42') == 42

    def test_basic_string(self):
        assert literal_eval_extended("'hello'") == 'hello'

    def test_decimal(self):
        result = literal_eval_extended("Decimal('10.5')")
        assert result == Decimal('10.5')

    def test_datetime(self):
        result = literal_eval_extended('datetime.datetime(2021, 1, 15, 10, 30, 0)')
        assert result == datetime.datetime(2021, 1, 15, 10, 30, 0)

    def test_date(self):
        result = literal_eval_extended('datetime.date(2021, 6, 15)')
        assert result == datetime.date(2021, 6, 15)

    def test_invalid_raises(self):
        with pytest.raises((SyntaxError, ValueError)):
            literal_eval_extended('not_valid_python_value_xyz')


class TestTimeToSeconds:
    def test_midnight(self):
        assert time_to_seconds(datetime.time(0, 0, 0)) == 0

    def test_one_hour(self):
        assert time_to_seconds(datetime.time(1, 0, 0)) == 3600

    def test_specific_time(self):
        assert time_to_seconds(datetime.time(1, 1, 1)) == 3661


class TestDatetimeNormalize:
    def test_no_truncation(self):
        dt = datetime.datetime(2021, 1, 15, 10, 30, 45, 123456)
        result = datetime_normalize(None, dt)
        # adds timezone
        assert result.tzinfo is not None

    def test_truncate_second(self):
        dt = datetime.datetime(2021, 1, 15, 10, 30, 45, 123456)
        result = datetime_normalize('second', dt)
        assert result.microsecond == 0

    def test_truncate_minute(self):
        dt = datetime.datetime(2021, 1, 15, 10, 30, 45, 123456)
        result = datetime_normalize('minute', dt)
        assert result.second == 0
        assert result.microsecond == 0

    def test_truncate_hour(self):
        dt = datetime.datetime(2021, 1, 15, 10, 30, 45, 123456)
        result = datetime_normalize('hour', dt)
        assert result.minute == 0
        assert result.second == 0

    def test_truncate_day(self):
        dt = datetime.datetime(2021, 1, 15, 10, 30, 45, 123456)
        result = datetime_normalize('day', dt)
        assert result.hour == 0
        assert result.minute == 0

    def test_time_object(self):
        t = datetime.time(1, 30, 45)
        result = datetime_normalize(None, t)
        assert isinstance(result, int)
        assert result == time_to_seconds(t)

    def test_datetime_with_timezone(self):
        dt = datetime.datetime(2021, 1, 15, 10, 30, 0, tzinfo=datetime.timezone.utc)
        result = datetime_normalize(None, dt)
        assert result.tzinfo == datetime.timezone.utc


class TestHasTimezone:
    def test_with_timezone(self):
        dt = datetime.datetime(2021, 1, 15, tzinfo=datetime.timezone.utc)
        assert has_timezone(dt) is True

    def test_without_timezone(self):
        dt = datetime.datetime(2021, 1, 15)
        assert has_timezone(dt) is False


class TestGetTruncateDatetime:
    def test_none(self):
        assert get_truncate_datetime(None) is None

    def test_valid_values(self):
        for val in ('second', 'minute', 'hour', 'day'):
            assert get_truncate_datetime(val) == val

    def test_invalid_raises(self):
        with pytest.raises(ValueError):
            get_truncate_datetime('week')


class TestCartesianProductNumpy:
    def test_basic(self):
        a = np.array([1, 2])
        b = np.array([3, 4])
        result = cartesian_product_numpy(a, b)
        assert result.shape[1] == 2
        assert len(result) == 4


class TestDiffNumpyArray:
    def test_diff(self):
        A = np.array([1, 2, 3, 4])
        B = np.array([2, 4])
        result = diff_numpy_array(A, B)
        assert set(result.tolist()) == {1, 3}

    def test_empty_diff(self):
        A = np.array([1, 2])
        B = np.array([1, 2])
        result = diff_numpy_array(A, B)
        assert len(result) == 0


class TestGetHomogeneousNumpyCompatibleType:
    def test_all_ints(self):
        result = get_homogeneous_numpy_compatible_type_of_seq([1, 2, 3])
        assert result == np.int64

    def test_all_floats(self):
        result = get_homogeneous_numpy_compatible_type_of_seq([1.0, 2.0, 3.0])
        assert result == np.float64

    def test_mixed_types(self):
        result = get_homogeneous_numpy_compatible_type_of_seq([1, 2.0, 3])
        assert result is False

    def test_strings(self):
        result = get_homogeneous_numpy_compatible_type_of_seq(['a', 'b'])
        assert result is False

    def test_all_decimals(self):
        result = get_homogeneous_numpy_compatible_type_of_seq([Decimal('1'), Decimal('2')])
        assert result == np.float64


class TestDetailedDict:
    def test_basic_object(self):
        class Foo:
            def __init__(self):
                self.x = 1
                self.y = 2

        result = detailed__dict__(Foo())
        assert result['x'] == 1
        assert result['y'] == 2

    def test_include_keys(self):
        class Foo:
            x = 10
            y = 20

        result = detailed__dict__(Foo(), include_keys=['x'])
        assert result == {'x': 10}

    def test_ignore_keys(self):
        class Foo:
            def __init__(self):
                self.x = 1
                self.y = 2

        result = detailed__dict__(Foo(), ignore_keys=frozenset({'x'}))
        assert 'x' not in result
        assert result['y'] == 2

    def test_ignore_private(self):
        class Foo:
            def __init__(self):
                self.x = 1
                self.__private = 2

        result = detailed__dict__(Foo(), ignore_private_variables=True)
        assert 'x' in result
        assert '__private' not in result

    def test_include_key_not_found(self):
        class Foo:
            x = 1

        result = detailed__dict__(Foo(), include_keys=['x', 'nonexistent'])
        assert 'x' in result
        assert 'nonexistent' not in result

    def test_property_attribute_included(self):
        class Foo:
            def __init__(self):
                self.x = 1

            @property
            def computed(self):
                return 42

        result = detailed__dict__(Foo())
        assert result['x'] == 1
        assert result['computed'] == 42

    def test_class_level_non_callable_attribute(self):
        class Foo:
            class_var = 99

            def __init__(self):
                self.x = 1

        result = detailed__dict__(Foo())
        assert result['x'] == 1
        assert result['class_var'] == 99

    def test_pydantic_model(self):
        try:
            from pydantic import BaseModel

            class MyModel(BaseModel):
                name: str
                value: int

            obj = MyModel(name='test', value=10)
            result = detailed__dict__(obj)
            assert 'name' in result or 'value' in result
        except ImportError:
            pytest.skip("pydantic not installed")

    def test_pydantic_model_getter_uses_type(self):
        try:
            from pydantic import BaseModel
            from deepdiff.helper import PydanticBaseModel
            if PydanticBaseModel.__name__ == 'pydantic_base_model_type':
                pytest.skip("pydantic not installed")

            class MyModel(BaseModel):
                name: str = 'hello'

            obj = MyModel(name='world')
            result = detailed__dict__(obj)
            assert isinstance(result, dict)
        except ImportError:
            pytest.skip("pydantic not installed")


class TestNamedTupleRepr:
    def test_basic_named_tuple(self):
        class Point(NamedTuple):
            x: int
            y: int

        Point.__repr__ = named_tuple_repr
        p = Point(1, 2)
        result = named_tuple_repr(p)
        assert 'Point' in result
        assert 'x=1' in result
        assert 'y=2' in result

    def test_named_tuple_with_defaults(self):
        class Config(NamedTuple):
            name: str
            value: int = 0

        Config.__repr__ = named_tuple_repr
        c = Config(name='test')
        result = named_tuple_repr(c)
        assert 'name=' in result
        # 'value' should not appear since it's at default
        assert 'value' not in result

    def test_named_tuple_with_non_default_value(self):
        class Config(NamedTuple):
            name: str
            value: int = 0

        Config.__repr__ = named_tuple_repr
        c = Config(name='test', value=5)
        result = named_tuple_repr(c)
        assert 'value=5' in result
