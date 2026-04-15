"""
Tests for deepdiff/deephash.py - focused on improving coverage.
"""
import datetime
import ipaddress
import uuid
from collections import namedtuple
from pathlib import Path

import pytest

from deepdiff.deephash import (
    DeepHash,
    sha256hex,
    sha1hex,
    combine_hashes_lists,
    prepare_string_for_hashing,
    BoolObj,
    UNPROCESSED_KEY,
)


class TestSha256Hex:
    def test_sha256hex_with_string(self):
        result = sha256hex("hello")
        assert isinstance(result, str)
        assert len(result) == 64

    def test_sha256hex_with_bytes(self):
        result = sha256hex(b"hello")
        assert isinstance(result, str)
        assert len(result) == 64

    def test_sha256hex_string_equals_bytes(self):
        assert sha256hex("hello") == sha256hex(b"hello")

    def test_sha256hex_different_inputs(self):
        assert sha256hex("hello") != sha256hex("world")


class TestSha1Hex:
    def test_sha1hex_with_string(self):
        result = sha1hex("hello")
        assert isinstance(result, str)
        assert len(result) == 40

    def test_sha1hex_with_bytes(self):
        result = sha1hex(b"hello")
        assert isinstance(result, str)
        assert len(result) == 40

    def test_sha1hex_string_equals_bytes(self):
        assert sha1hex("hello") == sha1hex(b"hello")

    def test_sha1hex_different_inputs(self):
        assert sha1hex("hello") != sha1hex("world")


class TestCombineHashesLists:
    def test_combine_hashes_lists_basic(self):
        result = combine_hashes_lists([["a", "b"], ["c"]], prefix="prefix:")
        assert isinstance(result, str)
        assert result.startswith("prefix:")

    def test_combine_hashes_lists_with_bytes_prefix(self):
        result = combine_hashes_lists([["a", "b"]], prefix=b"bytes_prefix:")
        assert isinstance(result, str)
        assert result.startswith("bytes_prefix:")

    def test_combine_hashes_lists_empty(self):
        result = combine_hashes_lists([], prefix="pre:")
        assert isinstance(result, str)
        assert result.startswith("pre:")

    def test_combine_hashes_lists_order_insensitive(self):
        r1 = combine_hashes_lists([["b", "a"]], prefix="p:")
        r2 = combine_hashes_lists([["a", "b"]], prefix="p:")
        assert r1 == r2


class TestPrepareStringForHashing:
    def test_basic_string(self):
        result = prepare_string_for_hashing("hello")
        assert "hello" in result

    def test_bytes_default(self):
        result = prepare_string_for_hashing(b"hello")
        assert "hello" in result

    def test_memoryview(self):
        mv = memoryview(b"hello")
        result = prepare_string_for_hashing(mv)
        assert "hello" in result

    def test_ignore_string_type_changes(self):
        result = prepare_string_for_hashing("hello", ignore_string_type_changes=True)
        assert result == "hello"

    def test_ignore_string_case(self):
        result = prepare_string_for_hashing("Hello", ignore_string_case=True)
        assert result == result.lower()

    def test_bytes_with_custom_encoding(self):
        result = prepare_string_for_hashing(b"hello", encodings=["ascii"])
        assert "hello" in result

    def test_bytes_unicode_error_ignored(self):
        bad_bytes = b"\xff\xfe"
        result = prepare_string_for_hashing(bad_bytes, ignore_encoding_errors=True)
        assert isinstance(result, str)

    def test_bytes_unicode_error_raises(self):
        bad_bytes = b"\xff\xfe"
        with pytest.raises(UnicodeDecodeError):
            prepare_string_for_hashing(bad_bytes, ignore_encoding_errors=False)

    def test_with_type_prefix(self):
        result = prepare_string_for_hashing("hello", ignore_string_type_changes=False)
        assert "str" in result
        assert "hello" in result


class TestDeepHashInit:
    def test_basic_init(self):
        dh = DeepHash("hello")
        assert dh["hello"] is not None

    def test_invalid_kwargs_raises(self):
        with pytest.raises(ValueError):
            DeepHash("hello", invalid_param=True)

    def test_with_hashes_dict(self):
        existing = {}
        dh = DeepHash("test", hashes=existing)
        assert dh.hashes is existing

    def test_with_hashes_deephash(self):
        dh1 = DeepHash("test1")
        dh2 = DeepHash("test2", hashes=dh1)
        assert dh2.hashes is dh1.hashes

    def test_exclude_types(self):
        dh = DeepHash({"a": 1, "b": "text"}, exclude_types=[str])
        assert dh.exclude_types_tuple == (str,)

    def test_hasher_param(self):
        dh = DeepHash("hello", hasher=sha1hex)
        assert dh.hasher is sha1hex

    def test_apply_hash_false(self):
        dh = DeepHash("hello", apply_hash=False)
        assert dh["hello"] is not None

    def test_use_enum_value(self):
        from enum import Enum

        class Color(Enum):
            RED = 1

        dh = DeepHash(Color.RED, use_enum_value=True)
        assert dh[Color.RED] is not None

    def test_ignore_string_type_changes(self):
        dh1 = DeepHash("hello", ignore_string_type_changes=True)
        dh2 = DeepHash(b"hello", ignore_string_type_changes=True)
        assert dh1["hello"] == dh2[b"hello"]

    def test_ignore_numeric_type_changes(self):
        dh1 = DeepHash(1, ignore_numeric_type_changes=True)
        dh2 = DeepHash(1.0, ignore_numeric_type_changes=True)
        assert dh1[1] == dh2[1.0]

    def test_exclude_paths(self):
        obj = {"a": 1, "b": 2}
        dh = DeepHash(obj, exclude_paths=["root['a']"])
        assert dh.exclude_paths is not None

    def test_include_paths(self):
        obj = {"a": 1, "b": 2}
        dh = DeepHash(obj, include_paths=["root['a']"])
        assert dh.include_paths is not None

    def test_exclude_regex_paths(self):
        obj = {"a": 1, "b": 2}
        dh = DeepHash(obj, exclude_regex_paths=[r"root\['a'\]"])
        assert dh.exclude_regex_paths is not None

    def test_significant_digits(self):
        dh = DeepHash(1.234567, significant_digits=3)
        assert dh.significant_digits is not None

    def test_truncate_datetime(self):
        dh = DeepHash(datetime.datetime.now(), truncate_datetime="day")
        assert dh.truncate_datetime is not None


class TestDeepHashGetItem:
    def test_getitem_basic(self):
        dh = DeepHash("hello")
        result = dh["hello"]
        assert isinstance(result, str)

    def test_getitem_missing_raises(self):
        dh = DeepHash("hello")
        with pytest.raises(KeyError):
            dh["world"]


class TestDeepHashGetSlotsDict:
    def test_get_slots_dict_basic(self):
        class MyObj:
            __slots__ = ['x', 'y']

            def __init__(self):
                self.x = 1
                self.y = 2

        obj = MyObj()
        result = DeepHash._get_slots_dict(obj)
        assert result == {'x': 1, 'y': 2}

    def test_get_slots_dict_uninitialized_slot(self):
        class MyObj:
            __slots__ = ['x', 'y']

            def __init__(self):
                self.x = 1
                # y not initialized

        obj = MyObj()
        result = DeepHash._get_slots_dict(obj)
        assert result == {'x': 1}

    def test_get_slots_dict_with_getattr(self):
        class MyObj:
            __slots__ = ['x']

            def __init__(self):
                self.x = 10

            def __getattr__(self, name):
                return 42

        obj = MyObj()
        result = DeepHash._get_slots_dict(obj)
        assert result['x'] == 10


class TestDeepHashGetitem:
    def test_getitem_true(self):
        dh = DeepHash(True)
        result = dh[True]
        assert isinstance(result, str)

    def test_getitem_false(self):
        dh = DeepHash(False)
        result = dh[False]
        assert isinstance(result, str)

    def test_getitem_extract_index_none(self):
        dh = DeepHash("hello")
        result = DeepHash._getitem(dh.hashes, "hello", extract_index=None)
        assert isinstance(result, tuple)

    def test_getitem_numeric(self):
        dh = DeepHash(42)
        result = dh[42]
        assert isinstance(result, str)

    def test_getitem_fallback_to_id(self):
        class Unhashable:
            def __hash__(self):
                raise TypeError("unhashable")

        obj = Unhashable()
        dh = DeepHash(obj)
        result = dh[obj]
        assert isinstance(result, str)


class TestDeepHashContains:
    def test_contains_true(self):
        dh = DeepHash("hello")
        assert "hello" in dh

    def test_contains_false(self):
        dh = DeepHash("hello")
        assert "world" not in dh

    def test_contains_with_id_fallback(self):
        class Unhashable:
            def __hash__(self):
                raise TypeError("unhashable")

        obj = Unhashable()
        dh = DeepHash(obj)
        assert obj in dh


class TestDeepHashGet:
    def test_get_existing(self):
        dh = DeepHash("hello")
        result = dh.get("hello")
        assert result is not None

    def test_get_missing_returns_default(self):
        dh = DeepHash("hello")
        result = dh.get("world", default="default_value")
        assert result == "default_value"


class TestDeepHashGetKey:
    def test_get_key_existing(self):
        dh = DeepHash("hello")
        result = DeepHash.get_key(dh.hashes, "hello")
        assert result is not None

    def test_get_key_missing_returns_default(self):
        dh = DeepHash("hello")
        result = DeepHash.get_key(dh.hashes, "missing", default="default")
        assert result == "default"


class TestDeepHashUnwrapHashKey:
    def test_unwrap_numeric_tuple(self):
        key = (int, 42)
        result = DeepHash._unwrap_hash_key(key)
        assert result == 42

    def test_unwrap_non_numeric_tuple(self):
        key = ("a", "b")
        result = DeepHash._unwrap_hash_key(key)
        assert result == ("a", "b")

    def test_unwrap_string(self):
        result = DeepHash._unwrap_hash_key("hello")
        assert result == "hello"


class TestDeepHashGetObjectsToHashesDict:
    def test_get_objects_to_hashes_dict(self):
        dh = DeepHash({"a": 1})
        result = dh._get_objects_to_hashes_dict()
        assert isinstance(result, dict)


class TestDeepHashEq:
    def test_eq_two_deephashes(self):
        dh1 = DeepHash("hello")
        dh2 = DeepHash("hello")
        assert dh1 == dh2

    def test_eq_deephash_and_dict(self):
        dh = DeepHash("hello")
        regular_dict = dh._get_objects_to_hashes_dict()
        assert dh == regular_dict

    def test_not_eq(self):
        dh1 = DeepHash("hello")
        dh2 = DeepHash("world")
        assert dh1 != dh2


class TestDeepHashRepr:
    def test_repr(self):
        dh = DeepHash("hello")
        r = repr(dh)
        assert isinstance(r, str)


class TestDeepHashStr:
    def test_str(self):
        dh = DeepHash("hello")
        s = str(dh)
        assert isinstance(s, str)


class TestDeepHashBool:
    def test_bool_true(self):
        dh = DeepHash("hello")
        assert bool(dh) is True


class TestDeepHashKeys:
    def test_keys(self):
        dh = DeepHash({"a": 1})
        keys = dh.keys()
        assert isinstance(keys, list)


class TestDeepHashValues:
    def test_values(self):
        dh = DeepHash("hello")
        values = list(dh.values())
        assert len(values) > 0


class TestDeepHashItems:
    def test_items(self):
        dh = DeepHash("hello")
        items = list(dh.items())
        assert len(items) > 0


class TestDeepHashPrepObj:
    def test_prep_obj_with_regular_object(self):
        class MyObj:
            def __init__(self):
                self.x = 1
                self.y = 2

        obj = MyObj()
        dh = DeepHash(obj)
        assert obj in dh

    def test_prep_obj_with_slots(self):
        class SlottedObj:
            __slots__ = ['a', 'b']

            def __init__(self):
                self.a = 1
                self.b = 2

        obj = SlottedObj()
        dh = DeepHash(obj)
        assert obj in dh

    def test_namedtuple(self):
        Point = namedtuple('Point', ['x', 'y'])
        pt = Point(1, 2)
        dh = DeepHash(pt)
        assert pt in dh


class TestDeepHashSkipThis:
    def test_skip_exclude_paths(self):
        obj = {"a": 1, "b": 2}
        dh1 = DeepHash(obj)
        dh2 = DeepHash(obj, exclude_paths=["root['a']"])
        assert dh1["a"] != dh2.get("a", default=None) or dh2.get("a", default=None) is None

    def test_skip_include_paths(self):
        obj = {"a": 1, "b": 2}
        dh = DeepHash(obj, include_paths=["root['a']"])
        assert dh.include_paths is not None

    def test_skip_exclude_types(self):
        obj = {"a": 1, "b": "text"}
        dh = DeepHash(obj, exclude_types=[str])
        assert dh.get("text", default=None) is None

    def test_skip_exclude_regex_paths(self):
        obj = {"a": 1}
        dh = DeepHash(obj, exclude_regex_paths=[r"root\['a'\]"])
        assert dh.exclude_regex_paths is not None

    def test_skip_exclude_obj_callback(self):
        obj = {"a": 1, "b": 2}
        dh = DeepHash(obj, exclude_obj_callback=lambda x, p: x == 1)
        assert dh.get(1, default=None) is None


class TestDeepHashPrepDict:
    def test_prep_dict_basic(self):
        dh = DeepHash({"key": "value"})
        assert "key" in dh
        assert "value" in dh

    def test_prep_dict_ignores_private_variables(self):
        obj = {"__private": "secret", "public": "visible"}
        dh = DeepHash(obj, ignore_private_variables=True)
        assert dh.get("secret", default=None) is None

    def test_prep_dict_keeps_private_when_not_ignored(self):
        obj = {"__private": "secret", "public": "visible"}
        dh = DeepHash(obj, ignore_private_variables=False)
        assert dh.get("secret") is not None


class TestDeepHashPrepIterable:
    def test_prep_list(self):
        dh = DeepHash([1, 2, 3])
        assert [1, 2, 3] in dh

    def test_prep_set(self):
        dh = DeepHash({1, 2, 3})
        assert {1, 2, 3} in dh

    def test_prep_iterable_no_ignore_repetition(self):
        dh1 = DeepHash([1, 1, 2], ignore_repetition=True)
        dh2 = DeepHash([1, 1, 2], ignore_repetition=False)
        assert dh1[[1, 1, 2]] != dh2[[1, 1, 2]]

    def test_prep_iterable_no_ignore_order(self):
        dh1 = DeepHash([1, 2, 3], ignore_iterable_order=True)
        dh2 = DeepHash([3, 2, 1], ignore_iterable_order=True)
        assert dh1[[1, 2, 3]] == dh2[[3, 2, 1]]

    def test_prep_iterable_order_matters(self):
        dh1 = DeepHash([1, 2, 3], ignore_iterable_order=False)
        dh2 = DeepHash([3, 2, 1], ignore_iterable_order=False)
        assert dh1[[1, 2, 3]] != dh2[[3, 2, 1]]


class TestDeepHashPrepBool:
    def test_prep_bool_true(self):
        dh = DeepHash(True)
        result = dh[True]
        assert isinstance(result, str)

    def test_prep_bool_false(self):
        dh = DeepHash(False)
        result = dh[False]
        assert isinstance(result, str)


class TestDeepHashPrepPath:
    def test_prep_path(self):
        p = Path("/tmp/test")
        dh = DeepHash(p)
        assert p in dh


class TestDeepHashPrepNumber:
    def test_prep_int(self):
        dh = DeepHash(42)
        assert 42 in dh

    def test_prep_float(self):
        dh = DeepHash(3.14)
        assert 3.14 in dh

    def test_prep_number_with_significant_digits(self):
        dh = DeepHash(3.14159, significant_digits=2)
        assert 3.14159 in dh

    def test_prep_number_ignore_type_changes(self):
        dh1 = DeepHash(1, ignore_numeric_type_changes=True)
        dh2 = DeepHash(1.0, ignore_numeric_type_changes=True)
        assert dh1[1] == dh2[1.0]


class TestDeepHashPrepIpRanges:
    def test_prep_ipv4_network(self):
        net = ipaddress.IPv4Network("192.168.0.0/24")
        dh = DeepHash(net)
        assert net in dh

    def test_prep_ipv6_network(self):
        net = ipaddress.IPv6Network("2001:db8::/32")
        dh = DeepHash(net)
        assert net in dh


class TestDeepHashPrepDatetime:
    def test_prep_datetime(self):
        dt = datetime.datetime(2021, 1, 1, 12, 0, 0)
        dh = DeepHash(dt)
        assert dt in dh

    def test_prep_date(self):
        d = datetime.date(2021, 1, 1)
        dh = DeepHash(d)
        assert d in dh


class TestDeepHashPrepTuple:
    def test_prep_regular_tuple(self):
        t = (1, 2, 3)
        dh = DeepHash(t)
        assert t in dh

    def test_prep_namedtuple(self):
        Point = namedtuple('Point', ['x', 'y'])
        pt = Point(1, 2)
        dh = DeepHash(pt)
        assert pt in dh


class TestDeepHashMakeHashKey:
    def test_make_hash_key_int(self):
        dh = DeepHash(42)
        key = dh._make_hash_key(42)
        assert key == (int, 42)

    def test_make_hash_key_float(self):
        dh = DeepHash(3.14)
        key = dh._make_hash_key(3.14)
        assert key == (float, 3.14)

    def test_make_hash_key_non_numeric(self):
        dh = DeepHash("hello")
        key = dh._make_hash_key("hello")
        assert key == "hello"

    def test_make_hash_key_ignore_numeric_type_changes(self):
        dh = DeepHash(42, ignore_numeric_type_changes=True)
        key = dh._make_hash_key(42)
        assert key == 42


class TestDeepHashMakeHashKeyForLookup:
    def test_lookup_int(self):
        key = DeepHash._make_hash_key_for_lookup(42)
        assert key == (int, 42)

    def test_lookup_non_numeric(self):
        key = DeepHash._make_hash_key_for_lookup("hello")
        assert key == "hello"

    def test_lookup_ignore_numeric_type_changes(self):
        key = DeepHash._make_hash_key_for_lookup(42, ignore_numeric_type_changes=True)
        assert key == 42


class TestDeepHashMainHash:
    def test_hash_none(self):
        dh = DeepHash(None)
        assert None in dh

    def test_hash_string(self):
        dh = DeepHash("hello")
        assert "hello" in dh

    def test_hash_number(self):
        dh = DeepHash(42)
        assert 42 in dh

    def test_hash_list(self):
        dh = DeepHash([1, 2, 3])
        assert [1, 2, 3] in dh

    def test_hash_dict(self):
        dh = DeepHash({"a": 1})
        assert {"a": 1} in dh

    def test_hash_uuid(self):
        u = uuid.UUID("12345678-1234-5678-1234-567812345678")
        dh = DeepHash(u)
        assert u in dh

    def test_hash_datetime(self):
        dt = datetime.datetime(2021, 1, 1)
        dh = DeepHash(dt)
        assert dt in dh

    def test_hash_custom_operator(self):
        class MyOperator:
            def normalize_value_for_hashing(self, parent, value):
                return value

        dh = DeepHash("hello", custom_operators=[MyOperator()])
        assert "hello" in dh

    def test_hash_custom_operator_missing_method(self):
        class BadOperator:
            pass

        with pytest.raises(NotImplementedError):
            DeepHash("hello", custom_operators=[BadOperator()])

    def test_hash_circular_reference(self):
        a = [1, 2]
        a.append(a)
        dh = DeepHash(a)
        assert a in dh

    def test_hash_apply_hash_false(self):
        dh = DeepHash("hello", apply_hash=False)
        result = dh["hello"]
        assert isinstance(result, str)
        assert "hello" in result

    def test_hash_with_sha1_hasher(self):
        dh = DeepHash("hello", hasher=sha1hex)
        result = dh["hello"]
        assert len(result) == 40

    def test_hash_path_object(self):
        p = Path("/tmp/test")
        dh = DeepHash(p)
        assert p in dh

    def test_hash_bool_true(self):
        dh = DeepHash(True)
        result = dh[True]
        assert isinstance(result, str)

    def test_hash_bool_false(self):
        dh = DeepHash(False)
        result = dh[False]
        assert isinstance(result, str)

    def test_hash_enum_use_enum_value(self):
        from enum import Enum

        class Color(Enum):
            RED = 1

        dh = DeepHash(Color.RED, use_enum_value=True)
        assert dh[Color.RED] is not None


class TestDeepHashPolarsDataFrame:
    def test_hash_polars_dataframe(self):
        import polars as pl

        df = pl.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
        dh = DeepHash(df)
        assert df in dh

    def test_hash_polars_dataframe_same_content_same_hash(self):
        import polars as pl

        df1 = pl.DataFrame({"a": [1, 2], "b": [3, 4]})
        df2 = pl.DataFrame({"a": [1, 2], "b": [3, 4]})
        dh1 = DeepHash(df1)
        dh2 = DeepHash(df2)
        assert dh1[df1] == dh2[df2]

    def test_hash_polars_dataframe_different_content_different_hash(self):
        import polars as pl

        df1 = pl.DataFrame({"a": [1, 2], "b": [3, 4]})
        df2 = pl.DataFrame({"a": [1, 2], "b": [3, 5]})
        dh1 = DeepHash(df1)
        dh2 = DeepHash(df2)
        assert dh1[df1] != dh2[df2]
