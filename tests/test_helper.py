import pytest
import re
import datetime
from decimal import Decimal
from fractions import Fraction
from typing import NamedTuple
from deepdiff.helper import (
    SetOrdered,
    EnumBase,
    _int_or_zero,
    get_semvar_as_integer,
    short_repr,
    OtherTypes,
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
    np,
    strings,
    numbers,
)
import time as time_module


class TestSetOrdered:
    def test_repr(self):
        s = SetOrdered([1, 2, 3])
        result = repr(s)
        assert result == '[1, 2, 3]'


class Color(EnumBase):
    RED = 'red'
    BLUE = 'blue'


class TestEnumBase:
    def test_repr(self):
        color = Color.RED
        result = repr(color)
        assert result == "'RED'"

    def test_str(self):
        color = Color.BLUE
        result = str(color)
        assert result == 'BLUE'


class TestIntOrZero:
    def test_valid_integer(self):
        assert _int_or_zero('123') == 123

    def test_mixed_string(self):
        assert _int_or_zero('12c') == 12

    def test_string_with_numbers_scattered(self):
        assert _int_or_zero('a1b2c3') == 123

    def test_no_numbers(self):
        assert _int_or_zero('abc') == 0


class TestGetSemvarAsInteger:
    def test_full_version(self):
        assert get_semvar_as_integer('1.23.5') == 1023005

    def test_two_part_version(self):
        result = get_semvar_as_integer('2.5')
        assert result == 2005000

    def test_single_part_version(self):
        result = get_semvar_as_integer('3')
        assert result == 3000000

    def test_version_with_more_than_three_parts(self):
        result = get_semvar_as_integer('1.2.3.4.5')
        assert result == 1002003


class TestShortRepr:
    def test_short_string(self):
        result = short_repr('hello')
        assert result == "'hello'"

    def test_long_string(self):
        result = short_repr('a' * 20, max_length=15)
        assert result == "'aaaaaaaaaaa...'"

    def test_long_string_preserves_last_char(self):
        result = short_repr('[1, 2, 3, 4, 5, 6, 7, 8, 9]', max_length=15)
        assert "'[1, 2, 3, 4..." in result


class TestOtherTypes:
    def test_repr(self):
        obj = OtherTypes()
        result = repr(obj)
        assert result == 'Error: OtherTypes'


class TestAddToFrozenSet:
    def test_add_to_empty_frozenset(self):
        parents = frozenset()
        result = add_to_frozen_set(parents, 5)
        assert result == frozenset({5})

    def test_add_to_existing_frozenset(self):
        parents = frozenset({1, 2, 3})
        result = add_to_frozen_set(parents, 4)
        assert result == frozenset({1, 2, 3, 4})


class TestConvertItemOrItemsIntoSetElseNone:
    def test_single_string(self):
        result = convert_item_or_items_into_set_else_none('test')
        assert result == {'test'}

    def test_list_of_strings(self):
        result = convert_item_or_items_into_set_else_none(['a', 'b', 'c'])
        assert result == {'a', 'b', 'c'}

    def test_none(self):
        result = convert_item_or_items_into_set_else_none(None)
        assert result is None

    def test_empty_list(self):
        result = convert_item_or_items_into_set_else_none([])
        assert result is None


class TestAddRootToPaths:
    def test_none(self):
        result = add_root_to_paths(None)
        assert result is None

    def test_path_with_root(self):
        result = add_root_to_paths(['root.field'])
        assert 'root.field' in result

    def test_path_without_root(self):
        result = add_root_to_paths(['field'])
        assert 'root.field' in result
        assert "root['field']" in result

    def test_numeric_string_path(self):
        result = add_root_to_paths(['123'])
        assert "root['123']" in result
        assert "root[123]" in result

    def test_path_starting_with_digit(self):
        result = add_root_to_paths(['1field'])
        assert "root['1field']" in result


class TestConvertItemOrItemsIntoCompiledRegexesElseNone:
    def test_single_string(self):
        result = convert_item_or_items_into_compiled_regexes_else_none(r'\d+')
        assert len(result) == 1
        assert result[0].pattern == r'\d+'

    def test_compiled_regex(self):
        pattern = re.compile(r'\w+')
        result = convert_item_or_items_into_compiled_regexes_else_none(pattern)
        assert len(result) == 1
        assert result[0] is pattern

    def test_list_of_patterns(self):
        result = convert_item_or_items_into_compiled_regexes_else_none([r'\d+', r'\w+'])
        assert len(result) == 2

    def test_none(self):
        result = convert_item_or_items_into_compiled_regexes_else_none(None)
        assert result is None


class TestGetId:
    def test_get_id(self):
        obj = object()
        result = get_id(obj)
        assert result.startswith('!>*id')
        assert str(id(obj)) in result


class TestGetType:
    def test_regular_object(self):
        obj = 'test'
        result = get_type(obj)
        assert result == str

    def test_type_object(self):
        result = get_type(str)
        assert result == str

    @pytest.mark.skipif(np is None, reason="numpy not available")
    def test_numpy_array(self):
        arr = np.array([1, 2, 3])
        result = get_type(arr)
        assert result == np.int64 or result == np.int_


class TestNumpyDtypeStringToType:
    @pytest.mark.skipif(np is None, reason="numpy not available")
    def test_int64(self):
        result = numpy_dtype_string_to_type('int64')
        assert result == np.int64


class TestTypeInTypeGroup:
    def test_type_in_group(self):
        result = type_in_type_group('test', strings)
        assert result is True

    def test_type_not_in_group(self):
        result = type_in_type_group(123, strings)
        assert result is False


class TestTypeIsSubclassOfTypeGroup:
    def test_instance_of_type(self):
        result = type_is_subclass_of_type_group('test', strings)
        assert result is True

    def test_subclass_of_type(self):
        result = type_is_subclass_of_type_group(str, strings)
        assert result is True


class TestGetDoc:
    def test_get_doc_nonexistent_file(self):
        result = get_doc('nonexistent.rst')
        assert 'Failed to load the docstrings' in result or 'orphan' in result


class TestNumberToString:
    def test_integer(self):
        result = number_to_string(123, 2)
        assert result == '123.00'

    def test_float(self):
        result = number_to_string(123.456, 2)
        assert result == '123.46'

    def test_decimal(self):
        result = number_to_string(Decimal('123.456'), 2)
        assert 'Decimal' in str(type(result)) or '123.46' in result

    def test_fraction(self):
        result = number_to_string(Fraction(1, 3), 2)
        assert '0.33' in result

    def test_complex_number(self):
        result = number_to_string(complex(1.234, 5.678), 2)
        assert 'j' in str(result)

    def test_zero(self):
        result = number_to_string(0.0, 2)
        assert result == '0.00'

    def test_exponential_notation(self):
        result = number_to_string(1234.5, 2, 'e')
        assert 'e' in result.lower()

    def test_invalid_notation(self):
        with pytest.raises(ValueError):
            number_to_string(123, 2, 'x')

    def test_non_number(self):
        result = number_to_string('not a number', 2)
        assert result == 'not a number'

    def test_fraction_zero_significant_digits(self):
        result = number_to_string(Fraction(10, 3), 0)
        assert result == '3'

    def test_float_zero_significant_digits(self):
        result = number_to_string(3.7, 0)
        assert result == '4.0' or result == '4'


class TestCartesianProduct:
    def test_cartesian_product(self):
        a = [(1,), (2,)]
        b = [3, 4]
        result = list(cartesian_product(a, b))
        assert result == [(1, 3), (1, 4), (2, 3), (2, 4)]


class TestCartesianProductOfShape:
    def test_simple_shape(self):
        result = list(cartesian_product_of_shape([2, 2]))
        assert len(result) == 4
        assert (0, 0) in result
        assert (0, 1) in result
        assert (1, 0) in result
        assert (1, 1) in result

    def test_with_result_param(self):
        result = list(cartesian_product_of_shape([2], result=((),)))
        assert len(result) == 2


class TestGetNumpyNdarrayRows:
    @pytest.mark.skipif(np is None, reason="numpy not available")
    def test_2d_array(self):
        arr = np.array([[1, 2], [3, 4]])
        rows = list(get_numpy_ndarray_rows(arr))
        assert len(rows) == 2
        assert rows[0][0] == (0,)
        assert list(rows[0][1]) == [1, 2]

    @pytest.mark.skipif(np is None, reason="numpy not available")
    def test_3d_array(self):
        arr = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
        rows = list(get_numpy_ndarray_rows(arr))
        assert len(rows) == 4

    @pytest.mark.skipif(np is None, reason="numpy not available")
    def test_with_shape_param(self):
        arr = np.array([[1, 2], [3, 4]])
        rows = list(get_numpy_ndarray_rows(arr, shape=(2, 2)))
        assert len(rows) == 2


class TestNotFound:
    def test_eq(self):
        result = not_found == 'anything'
        assert result is False

    def test_repr(self):
        result = repr(not_found)
        assert result == 'not found'


class TestRepeatedTimer:
    def test_init_and_basic_operation(self):
        counter = {'count': 0}

        def increment_counter(**kwargs):
            counter['count'] += 1

        timer = RepeatedTimer(0.05, increment_counter)
        time_module.sleep(0.15)
        timer.stop()

        assert counter['count'] >= 1

    def test_get_duration_sec(self):
        counter = {'count': 0}

        def dummy_func(**kwargs):
            counter['count'] += 1

        timer = RepeatedTimer(0.05, dummy_func)
        time_module.sleep(0.1)
        duration = timer._get_duration_sec()
        timer.stop()

        assert duration >= 0

    def test_start_and_stop(self):
        counter = {'count': 0}

        def increment(**kwargs):
            counter['count'] += 1

        timer = RepeatedTimer(0.05, increment)
        assert timer.is_running
        duration = timer.stop()
        assert not timer.is_running
        assert duration >= 0


class TestEvalDecimal:
    def test_eval_decimal(self):
        result = _eval_decimal('10.5')
        assert result == Decimal('10.5')


class TestEvalDatetime:
    def test_eval_datetime(self):
        result = _eval_datetime('2023, 12, 25, 10, 30')
        assert result == datetime.datetime(2023, 12, 25, 10, 30)

    def test_eval_datetime_full(self):
        result = _eval_datetime('2023, 12, 25, 10, 30, 45')
        assert result == datetime.datetime(2023, 12, 25, 10, 30, 45)


class TestEvalDate:
    def test_eval_date(self):
        result = _eval_date('2023, 12, 25')
        assert result == datetime.date(2023, 12, 25)


class TestLiteralEvalExtended:
    def test_regular_literal_eval(self):
        result = literal_eval_extended('[1, 2, 3]')
        assert result == [1, 2, 3]

    def test_decimal(self):
        result = literal_eval_extended("Decimal('10.5')")
        assert result == Decimal('10.5')

    def test_datetime(self):
        result = literal_eval_extended('datetime.datetime(2023, 12, 25)')
        assert result == datetime.datetime(2023, 12, 25)

    def test_date(self):
        result = literal_eval_extended('datetime.date(2023, 12, 25)')
        assert result == datetime.date(2023, 12, 25)

    def test_invalid_literal(self):
        with pytest.raises((SyntaxError, ValueError)):
            literal_eval_extended('invalid syntax @#$')


class TestTimeToSeconds:
    def test_midnight(self):
        t = datetime.time(0, 0, 0)
        result = time_to_seconds(t)
        assert result == 0

    def test_one_hour(self):
        t = datetime.time(1, 0, 0)
        result = time_to_seconds(t)
        assert result == 3600


class TestDatetimeNormalize:
    def test_truncate_second(self):
        dt = datetime.datetime(2023, 12, 25, 10, 30, 45, 123456)
        result = datetime_normalize('second', dt)
        assert result.microsecond == 0
        assert result.second == 45

    def test_truncate_minute(self):
        dt = datetime.datetime(2023, 12, 25, 10, 30, 45, 123456)
        result = datetime_normalize('minute', dt)
        assert result.second == 0
        assert result.microsecond == 0

    def test_truncate_hour(self):
        dt = datetime.datetime(2023, 12, 25, 10, 30, 45, 123456)
        result = datetime_normalize('hour', dt)
        assert result.minute == 0
        assert result.second == 0
        assert result.microsecond == 0

    def test_truncate_day(self):
        dt = datetime.datetime(2023, 12, 25, 10, 30, 45, 123456)
        result = datetime_normalize('day', dt)
        assert result.hour == 0
        assert result.minute == 0
        assert result.second == 0
        assert result.microsecond == 0

    def test_no_truncate(self):
        dt = datetime.datetime(2023, 12, 25, 10, 30, 45)
        result = datetime_normalize(None, dt)
        assert result.hour == 10

    def test_time_object(self):
        t = datetime.time(10, 30, 45)
        result = datetime_normalize(None, t)
        assert isinstance(result, int)

    def test_datetime_with_timezone(self):
        dt = datetime.datetime(2023, 12, 25, 10, 30, tzinfo=datetime.timezone.utc)
        result = datetime_normalize(None, dt)
        assert result.tzinfo is not None


class TestHasTimezone:
    def test_with_timezone(self):
        dt = datetime.datetime(2023, 12, 25, tzinfo=datetime.timezone.utc)
        result = has_timezone(dt)
        assert result is True

    def test_without_timezone(self):
        dt = datetime.datetime(2023, 12, 25)
        result = has_timezone(dt)
        assert result is False


class TestGetTruncateDatetime:
    def test_valid_values(self):
        assert get_truncate_datetime('second') == 'second'
        assert get_truncate_datetime('minute') == 'minute'
        assert get_truncate_datetime('hour') == 'hour'
        assert get_truncate_datetime('day') == 'day'
        assert get_truncate_datetime(None) is None

    def test_invalid_value(self):
        with pytest.raises(ValueError):
            get_truncate_datetime('invalid')


class TestCartesianProductNumpy:
    @pytest.mark.skipif(np is None, reason="numpy not available")
    def test_cartesian_product_numpy(self):
        arr1 = np.array([1, 2])
        arr2 = np.array([3, 4])
        result = cartesian_product_numpy(arr1, arr2)
        assert result.shape == (4, 2)


class TestDiffNumpyArray:
    @pytest.mark.skipif(np is None, reason="numpy not available")
    def test_diff_numpy_array(self):
        A = np.array([1, 2, 3, 4])
        B = np.array([2, 4])
        result = diff_numpy_array(A, B)
        assert list(result) == [1, 3]


class TestGetHomogeneousNumpyCompatibleTypeOfSeq:
    @pytest.mark.skipif(np is None, reason="numpy not available")
    def test_int_sequence(self):
        result = get_homogeneous_numpy_compatible_type_of_seq([1, 2, 3])
        assert result == np.int64

    @pytest.mark.skipif(np is None, reason="numpy not available")
    def test_float_sequence(self):
        result = get_homogeneous_numpy_compatible_type_of_seq([1.0, 2.0, 3.0])
        assert result == np.float64

    @pytest.mark.skipif(np is None, reason="numpy not available")
    def test_mixed_sequence(self):
        result = get_homogeneous_numpy_compatible_type_of_seq([1, 2.0, 3])
        assert result is False

    @pytest.mark.skipif(np is None, reason="numpy not available")
    def test_string_sequence(self):
        result = get_homogeneous_numpy_compatible_type_of_seq(['a', 'b', 'c'])
        assert result is False


class TestDetailedDict:
    def test_basic_object(self):
        class SimpleClass:
            def __init__(self):
                self.attr1 = 'value1'
                self.attr2 = 'value2'

        obj = SimpleClass()
        result = detailed__dict__(obj)
        assert 'attr1' in result
        assert 'attr2' in result

    def test_ignore_private_variables(self):
        class ClassWithPrivate:
            def __init__(self):
                self.public = 'public'
                self.__private = 'private'

        obj = ClassWithPrivate()
        result = detailed__dict__(obj, ignore_private_variables=True)
        assert 'public' in result

    def test_with_properties(self):
        class ClassWithProperty:
            def __init__(self):
                self._value = 10

            @property
            def value(self):
                return self._value

        obj = ClassWithProperty()
        result = detailed__dict__(obj)
        assert 'value' in result

    def test_include_keys(self):
        class SimpleClass:
            def __init__(self):
                self.attr1 = 'value1'
                self.attr2 = 'value2'

        obj = SimpleClass()
        result = detailed__dict__(obj, include_keys=['attr1'])
        assert 'attr1' in result
        assert 'attr2' not in result

    def test_ignore_keys(self):
        class SimpleClass:
            def __init__(self):
                self.attr1 = 'value1'
                self.attr2 = 'value2'

        obj = SimpleClass()
        result = detailed__dict__(obj, ignore_keys=frozenset(['attr2']))
        assert 'attr1' in result
        assert 'attr2' not in result


class SampleNamedTuple(NamedTuple):
    field1: str
    field2: int
    field3: str = 'default'


class TestNamedTupleRepr:
    def test_all_fields(self):
        obj = SampleNamedTuple(field1='test', field2=42, field3='custom')
        result = named_tuple_repr(obj)
        assert 'SampleNamedTuple' in result
        assert 'field1=' in result
        assert 'field2=' in result

    def test_with_default(self):
        obj = SampleNamedTuple(field1='test', field2=42)
        result = named_tuple_repr(obj)
        assert 'SampleNamedTuple' in result
