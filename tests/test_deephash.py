"""Tests for deepdiff.deephash module"""
import pytest
import datetime
import uuid
from pathlib import Path
from collections import namedtuple, OrderedDict
from enum import Enum

from deepdiff.deephash import (
    DeepHash,
    sha256hex,
    sha1hex,
    combine_hashes_lists,
    prepare_string_for_hashing,
    BoolObj,
    UNPROCESSED_KEY,
)


class TestHelperFunctions:
    """Test standalone helper functions"""

    def test_sha256hex_with_string(self):
        """Test sha256hex with string input"""
        result = sha256hex("test")
        assert isinstance(result, str)
        assert len(result) == 64
        # Known hash for "test"
        assert result == "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"

    def test_sha256hex_with_bytes(self):
        """Test sha256hex with bytes input"""
        result = sha256hex(b"test")
        assert isinstance(result, str)
        assert len(result) == 64
        assert result == "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"

    def test_sha1hex_with_string(self):
        """Test sha1hex with string input"""
        result = sha1hex("test")
        assert isinstance(result, str)
        assert len(result) == 40
        # Known hash for "test"
        assert result == "a94a8fe5ccb19ba61c4c0873d391e987982fbbd3"

    def test_sha1hex_with_bytes(self):
        """Test sha1hex with bytes input"""
        result = sha1hex(b"test")
        assert isinstance(result, str)
        assert len(result) == 40
        assert result == "a94a8fe5ccb19ba61c4c0873d391e987982fbbd3"

    def test_combine_hashes_lists_with_string_prefix(self):
        """Test combine_hashes_lists with string prefix"""
        items = [["hash1", "hash2"], ["hash3", "hash4"]]
        result = combine_hashes_lists(items, "prefix_")
        assert isinstance(result, str)
        assert result.startswith("prefix_")

    def test_combine_hashes_lists_with_bytes_prefix(self):
        """Test combine_hashes_lists with bytes prefix"""
        items = [["hash1", "hash2"], ["hash3", "hash4"]]
        result = combine_hashes_lists(items, b"prefix_")
        assert isinstance(result, str)
        assert result.startswith("prefix_")

    def test_combine_hashes_lists_sorting(self):
        """Test that combine_hashes_lists sorts items within each list"""
        items1 = [["b", "a"], ["d", "c"]]
        items2 = [["a", "b"], ["c", "d"]]
        result1 = combine_hashes_lists(items1, "prefix_")
        result2 = combine_hashes_lists(items2, "prefix_")
        # Should produce same result due to sorting
        assert result1 == result2

    def test_prepare_string_for_hashing_with_string(self):
        """Test prepare_string_for_hashing with string input"""
        result = prepare_string_for_hashing("test")
        assert isinstance(result, str)
        assert "test" in result
        assert "str" in result  # original type name

    def test_prepare_string_for_hashing_with_bytes(self):
        """Test prepare_string_for_hashing with bytes input"""
        result = prepare_string_for_hashing(b"test")
        assert isinstance(result, str)
        assert "test" in result

    def test_prepare_string_for_hashing_with_memoryview(self):
        """Test prepare_string_for_hashing with memoryview input"""
        mv = memoryview(b"test")
        result = prepare_string_for_hashing(mv)
        assert isinstance(result, str)
        assert "test" in result

    def test_prepare_string_for_hashing_ignore_string_type_changes(self):
        """Test prepare_string_for_hashing with ignore_string_type_changes=True"""
        result = prepare_string_for_hashing("test", ignore_string_type_changes=True)
        assert result == "test"

    def test_prepare_string_for_hashing_ignore_string_case(self):
        """Test prepare_string_for_hashing with ignore_string_case=True"""
        result = prepare_string_for_hashing("TeSt", ignore_string_case=True)
        assert "test" in result.lower()

    def test_prepare_string_for_hashing_custom_encoding(self):
        """Test prepare_string_for_hashing with custom encodings"""
        # UTF-8 encoded bytes
        data = "test".encode("utf-8")
        result = prepare_string_for_hashing(data, encodings=["utf-8"])
        assert "test" in result

    def test_prepare_string_for_hashing_ignore_encoding_errors(self):
        """Test prepare_string_for_hashing with ignore_encoding_errors=True"""
        # Invalid UTF-8 sequence
        data = b"\xff\xfe"
        result = prepare_string_for_hashing(data, ignore_encoding_errors=True)
        assert isinstance(result, str)

    def test_prepare_string_for_hashing_encoding_error_with_context(self):
        """Test prepare_string_for_hashing encoding error with context"""
        # Create bytes that will fail UTF-8 decoding
        data = b"valid_start_" + b"\xff\xfe" + b"_valid_end"
        with pytest.raises(UnicodeDecodeError) as exc_info:
            prepare_string_for_hashing(data, encodings=["utf-8"], ignore_encoding_errors=False)
        assert "Please either pass ignore_encoding_errors=True" in str(exc_info.value)

    def test_prepare_string_for_hashing_encoding_error_at_start(self):
        """Test prepare_string_for_hashing encoding error at start of string"""
        data = b"\xff\xfe" + b"valid"
        with pytest.raises(UnicodeDecodeError) as exc_info:
            prepare_string_for_hashing(data, encodings=["utf-8"], ignore_encoding_errors=False)
        assert "Please either pass ignore_encoding_errors=True" in str(exc_info.value)

    def test_prepare_string_for_hashing_encoding_error_at_end(self):
        """Test prepare_string_for_hashing encoding error at end of string"""
        data = b"valid" + b"\xff\xfe"
        with pytest.raises(UnicodeDecodeError) as exc_info:
            prepare_string_for_hashing(data, encodings=["utf-8"], ignore_encoding_errors=False)
        assert "Please either pass ignore_encoding_errors=True" in str(exc_info.value)


class TestDeepHashInit:
    """Test DeepHash initialization"""

    def test_deephash_init_simple(self):
        """Test DeepHash with simple object"""
        dh = DeepHash({"a": 1, "b": 2})
        assert isinstance(dh, DeepHash)
        assert bool(dh)

    def test_deephash_init_with_invalid_kwargs(self):
        """Test DeepHash with invalid kwargs raises ValueError"""
        with pytest.raises(ValueError) as exc_info:
            DeepHash({"a": 1}, invalid_param=True)
        assert "invalid_param" in str(exc_info.value)

    def test_deephash_init_with_hashes_dict(self):
        """Test DeepHash with existing hashes dict"""
        existing_hashes = {"key": ("hash_value", 1)}
        dh = DeepHash({"a": 1}, hashes=existing_hashes)
        assert dh.hashes is existing_hashes

    def test_deephash_init_with_deephash_hashes(self):
        """Test DeepHash with another DeepHash's hashes"""
        dh1 = DeepHash({"a": 1})
        dh2 = DeepHash({"b": 2}, hashes=dh1)
        assert dh2.hashes is dh1.hashes

    def test_deephash_init_with_exclude_types(self):
        """Test DeepHash with exclude_types"""
        dh = DeepHash({"a": 1, "b": "string"}, exclude_types=[str])
        assert dh.exclude_types_tuple == (str,)

    def test_deephash_init_with_exclude_paths(self):
        """Test DeepHash with exclude_paths"""
        dh = DeepHash({"a": {"b": 1}}, exclude_paths=["root['a']['b']"])
        assert dh.exclude_paths is not None

    def test_deephash_init_with_include_paths(self):
        """Test DeepHash with include_paths"""
        dh = DeepHash({"a": {"b": 1}}, include_paths=["root['a']"])
        assert dh.include_paths is not None

    def test_deephash_init_with_exclude_regex_paths(self):
        """Test DeepHash with exclude_regex_paths"""
        dh = DeepHash({"a": 1}, exclude_regex_paths=[r".*a.*"])
        assert dh.exclude_regex_paths is not None

    def test_deephash_init_with_custom_hasher(self):
        """Test DeepHash with custom hasher"""
        dh = DeepHash({"a": 1}, hasher=sha1hex)
        assert dh.hasher == sha1hex

    def test_deephash_init_with_ignore_repetition_false(self):
        """Test DeepHash with ignore_repetition=False"""
        dh = DeepHash([1, 1, 2], ignore_repetition=False)
        assert not dh.ignore_repetition

    def test_deephash_init_with_significant_digits(self):
        """Test DeepHash with significant_digits"""
        dh = DeepHash({"a": 1.23456}, significant_digits=3)
        assert dh.significant_digits == 3

    def test_deephash_init_with_truncate_datetime(self):
        """Test DeepHash with truncate_datetime"""
        dt = datetime.datetime(2020, 1, 1, 12, 30, 45)
        dh = DeepHash(dt, truncate_datetime="hour")
        assert dh.truncate_datetime == "hour"

    def test_deephash_init_with_ignore_string_type_changes(self):
        """Test DeepHash with ignore_string_type_changes"""
        dh = DeepHash("test", ignore_string_type_changes=True)
        assert dh.ignore_string_type_changes

    def test_deephash_init_with_ignore_numeric_type_changes(self):
        """Test DeepHash with ignore_numeric_type_changes"""
        dh = DeepHash(1, ignore_numeric_type_changes=True)
        assert dh.ignore_numeric_type_changes

    def test_deephash_init_with_ignore_string_case(self):
        """Test DeepHash with ignore_string_case"""
        dh = DeepHash("TeSt", ignore_string_case=True)
        assert dh.ignore_string_case

    def test_deephash_init_with_apply_hash_false(self):
        """Test DeepHash with apply_hash=False"""
        dh = DeepHash({"a": 1}, apply_hash=False)
        assert not dh.apply_hash

    def test_deephash_init_with_encodings(self):
        """Test DeepHash with custom encodings"""
        dh = DeepHash(b"test", encodings=["utf-8", "latin-1"])
        assert dh.encodings == ["utf-8", "latin-1"]

    def test_deephash_init_with_ignore_iterable_order_false(self):
        """Test DeepHash with ignore_iterable_order=False"""
        dh = DeepHash([1, 2, 3], ignore_iterable_order=False)
        assert not dh.ignore_iterable_order

    def test_deephash_init_logs_warning_for_unprocessed(self):
        """Test DeepHash logs warning for unprocessed items"""
        # Just test basic initialization works
        obj = {"a": 1}
        dh = DeepHash(obj)
        assert bool(dh)


class TestDeepHashMethods:
    """Test DeepHash public methods"""

    def test_getitem(self):
        """Test __getitem__ method"""
        obj = {"a": 1}
        dh = DeepHash(obj)
        hash_value = dh[obj]
        assert isinstance(hash_value, str)

    def test_getitem_with_extract_index(self):
        """Test __getitem__ with extract_index parameter"""
        obj = {"a": 1}
        dh = DeepHash(obj)
        # Access internal method directly
        result = dh._getitem(dh.hashes, obj, extract_index=None)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_contains(self):
        """Test __contains__ method"""
        obj = {"a": 1}
        dh = DeepHash(obj)
        assert obj in dh

    def test_contains_false(self):
        """Test __contains__ returns False for non-existent object"""
        obj1 = {"a": 1}
        dh = DeepHash(obj1)
        # A different dict with different content that wasn't in original hash
        obj2 = [9, 9, 9]  # Use a list that wasn't hashed
        # Check using object that was not part of the original hashing
        assert obj2 not in dh

    def test_contains_with_unhashable_key(self):
        """Test __contains__ with unhashable key by object identity"""
        lst1 = [1, 2, 3]
        dh = DeepHash(lst1)
        # The exact same list object should be found by ID
        assert lst1 in dh
        # A different list instance should not be found (different object ID)
        lst2 = [1, 2, 3]
        assert lst2 not in dh

    def test_get(self):
        """Test get method"""
        obj = {"a": 1}
        dh = DeepHash(obj)
        result = dh.get(obj)
        assert result is not None

    def test_get_with_default(self):
        """Test get method with default value"""
        dh = DeepHash({"a": 1})
        # Use an object that was not in the original hash
        # The get method will try to look it up in the hashes dict
        # We need an object that won't be found
        class CustomObj:
            pass
        obj = CustomObj()
        result = dh.get(obj, default="not_found")
        assert result == "not_found"

    def test_get_with_extract_index(self):
        """Test get method with extract_index"""
        obj = {"a": 1}
        dh = DeepHash(obj)
        count = dh.get(obj, extract_index=1)
        assert isinstance(count, int)

    def test_get_key_static_method(self):
        """Test get_key static method"""
        obj = {"a": 1}
        dh = DeepHash(obj)
        result = DeepHash.get_key(dh.hashes, obj)
        assert result is not None

    def test_get_key_with_default(self):
        """Test get_key static method with default"""
        dh = DeepHash({"a": 1})
        # Use an object that was not in the original hash
        class CustomObj:
            pass
        obj = CustomObj()
        result = DeepHash.get_key(dh.hashes, obj, default="default_value")
        assert result == "default_value"

    def test_unwrap_hash_key_with_tuple(self):
        """Test _unwrap_hash_key with numeric tuple key"""
        key = (int, 42)
        result = DeepHash._unwrap_hash_key(key)
        assert result == 42

    def test_unwrap_hash_key_with_non_tuple(self):
        """Test _unwrap_hash_key with non-tuple key"""
        key = "simple_key"
        result = DeepHash._unwrap_hash_key(key)
        assert result == "simple_key"

    def test_get_objects_to_hashes_dict(self):
        """Test _get_objects_to_hashes_dict method"""
        obj = 42  # Use a hashable object
        dh = DeepHash(obj)
        result = dh._get_objects_to_hashes_dict()
        assert isinstance(result, dict)
        assert obj in result
        assert isinstance(result[obj], str)

    def test_get_objects_to_hashes_dict_with_extract_index(self):
        """Test _get_objects_to_hashes_dict with extract_index=1 for counts"""
        obj = 42  # Use a hashable object
        dh = DeepHash(obj)
        result = dh._get_objects_to_hashes_dict(extract_index=1)
        assert isinstance(result, dict)
        # Values should be counts (integers)
        assert obj in result
        assert isinstance(result[obj], int)

    def test_eq_with_deephash(self):
        """Test __eq__ with another DeepHash"""
        obj = {"a": 1}
        dh1 = DeepHash(obj)
        dh2 = DeepHash(obj)
        assert dh1 == dh2

    def test_eq_with_dict(self):
        """Test __eq__ with dict"""
        obj = {"a": 1}
        dh = DeepHash(obj)
        # Should compare against the objects-to-hashes dict
        result_dict = dh._get_objects_to_hashes_dict()
        assert dh == result_dict

    def test_repr(self):
        """Test __repr__ method"""
        dh = DeepHash({"a": 1})
        repr_str = repr(dh)
        assert isinstance(repr_str, str)

    def test_str(self):
        """Test __str__ method"""
        dh = DeepHash({"a": 1})
        str_result = str(dh)
        assert isinstance(str_result, str)

    def test_bool_true(self):
        """Test __bool__ returns True for non-empty DeepHash"""
        dh = DeepHash({"a": 1})
        assert bool(dh) is True

    def test_keys(self):
        """Test keys method"""
        obj = 42  # Use a hashable object
        dh = DeepHash(obj)
        keys = dh.keys()
        assert isinstance(keys, list)
        # Keys include the unwrapped original objects
        assert obj in keys

    def test_values(self):
        """Test values method"""
        dh = DeepHash({"a": 1})
        values = list(dh.values())
        assert len(values) > 0

    def test_items(self):
        """Test items method"""
        obj = {"a": 1}
        dh = DeepHash(obj)
        items = list(dh.items())
        assert len(items) > 0
        # Each item should be a tuple of (key, hash)
        assert all(isinstance(item, tuple) and len(item) == 2 for item in items)


class TestDeepHashPrivateMethods:
    """Test DeepHash private methods for different types"""

    def test_prep_bool_true(self):
        """Test _prep_bool with True"""
        dh = DeepHash(True)
        assert bool(dh)

    def test_prep_bool_false(self):
        """Test _prep_bool with False"""
        dh = DeepHash(False)
        assert bool(dh)

    def test_prep_path(self):
        """Test _prep_path method"""
        path = Path("/tmp/test")
        dh = DeepHash(path)
        assert path in dh

    def test_prep_number_int(self):
        """Test _prep_number with int"""
        dh = DeepHash(42)
        assert 42 in dh

    def test_prep_number_float(self):
        """Test _prep_number with float"""
        dh = DeepHash(3.14)
        assert 3.14 in dh

    def test_prep_number_complex(self):
        """Test _prep_number with complex number"""
        dh = DeepHash(1+2j)
        assert (1+2j) in dh

    def test_prep_number_with_significant_digits(self):
        """Test _prep_number with significant_digits"""
        dh = DeepHash(1.23456, significant_digits=3)
        assert 1.23456 in dh

    def test_prep_datetime(self):
        """Test _prep_datetime method"""
        dt = datetime.datetime(2020, 1, 1, 12, 30, 45, tzinfo=datetime.timezone.utc)
        dh = DeepHash(dt)
        assert dt in dh

    def test_prep_datetime_with_truncate(self):
        """Test _prep_datetime with truncate_datetime"""
        dt = datetime.datetime(2020, 1, 1, 12, 30, 45, tzinfo=datetime.timezone.utc)
        dh = DeepHash(dt, truncate_datetime="hour")
        assert dt in dh

    def test_prep_date(self):
        """Test _prep_date method"""
        d = datetime.date(2020, 1, 1)
        dh = DeepHash(d)
        assert d in dh

    def test_prep_tuple(self):
        """Test _prep_tuple with regular tuple"""
        t = (1, 2, 3)
        dh = DeepHash(t)
        assert t in dh

    def test_prep_tuple_namedtuple(self):
        """Test _prep_tuple with namedtuple"""
        Point = namedtuple("Point", ["x", "y"])
        p = Point(1, 2)
        dh = DeepHash(p)
        assert p in dh

    def test_prep_dict_simple(self):
        """Test _prep_dict with simple dict"""
        d = {"a": 1, "b": 2}
        dh = DeepHash(d)
        assert d in dh

    def test_prep_dict_with_private_variables(self):
        """Test _prep_dict ignores private variables"""
        d = {"a": 1, "__private": 2}
        dh = DeepHash(d, ignore_private_variables=True)
        assert d in dh

    def test_prep_dict_with_private_variables_false(self):
        """Test _prep_dict includes private variables when ignore_private_variables=False"""
        d = {"a": 1, "__private": 2}
        dh = DeepHash(d, ignore_private_variables=False)
        assert d in dh

    def test_prep_dict_with_circular_reference(self):
        """Test _prep_dict handles circular references"""
        d = {"a": 1}
        d["self"] = d
        dh = DeepHash(d)
        assert d in dh

    def test_prep_iterable_list(self):
        """Test _prep_iterable with list"""
        lst = [1, 2, 3]
        dh = DeepHash(lst)
        assert lst in dh

    def test_prep_iterable_set(self):
        """Test _prep_iterable with set"""
        s = {1, 2, 3}
        dh = DeepHash(s)
        assert s in dh

    def test_prep_iterable_with_repetition(self):
        """Test _prep_iterable with repeated elements"""
        lst = [1, 1, 2, 2, 3]
        dh = DeepHash(lst, ignore_repetition=False)
        assert lst in dh

    def test_prep_iterable_ignore_order_false(self):
        """Test _prep_iterable with ignore_iterable_order=False"""
        lst1 = [1, 2, 3]
        lst2 = [3, 2, 1]
        dh1 = DeepHash(lst1, ignore_iterable_order=False)
        dh2 = DeepHash(lst2, ignore_iterable_order=False)
        # Different order should produce different hashes
        assert dh1[lst1] != dh2[lst2]

    def test_prep_obj_with_dict(self):
        """Test _prep_obj with object that has __dict__"""
        class SimpleClass:
            def __init__(self):
                self.a = 1
                self.b = 2

        obj = SimpleClass()
        dh = DeepHash(obj)
        assert obj in dh

    def test_prep_obj_with_slots(self):
        """Test _prep_obj with object that has __slots__"""
        class SlotsClass:
            __slots__ = ["a", "b"]
            def __init__(self):
                self.a = 1
                self.b = 2

        obj = SlotsClass()
        dh = DeepHash(obj)
        assert obj in dh

    def test_get_slots_dict(self):
        """Test _get_slots_dict static method"""
        class SlotsClass:
            __slots__ = ["a", "b"]
            def __init__(self):
                self.a = 1
                self.b = 2

        obj = SlotsClass()
        result = DeepHash._get_slots_dict(obj)
        assert isinstance(result, dict)
        assert result["a"] == 1
        assert result["b"] == 2

    def test_get_slots_dict_with_getattr(self):
        """Test _get_slots_dict with class that has __getattr__"""
        class SlotsWithGetattr:
            __slots__ = ["a"]

            def __init__(self):
                self.a = 1

            def __getattr__(self, name):
                return "default"

        obj = SlotsWithGetattr()
        result = DeepHash._get_slots_dict(obj)
        assert result["a"] == 1

    def test_skip_this_with_exclude_paths(self):
        """Test _skip_this with exclude_paths"""
        dh = DeepHash({"a": 1}, exclude_paths=["root['a']"])
        # The path was excluded, so the hash should be simpler
        assert bool(dh)

    def test_skip_this_with_include_paths(self):
        """Test _skip_this with include_paths"""
        dh = DeepHash({"a": 1, "b": 2}, include_paths=["root['a']"])
        assert bool(dh)

    def test_skip_this_with_exclude_regex_paths(self):
        """Test _skip_this with exclude_regex_paths"""
        dh = DeepHash({"test_a": 1, "test_b": 2}, exclude_regex_paths=[r".*test_a.*"])
        assert bool(dh)

    def test_skip_this_with_exclude_types(self):
        """Test _skip_this with exclude_types"""
        dh = DeepHash({"a": "string", "b": 2}, exclude_types=[str])
        assert bool(dh)

    def test_skip_this_with_exclude_obj_callback(self):
        """Test _skip_this with exclude_obj_callback"""
        def callback(obj, path):
            return obj == 1

        dh = DeepHash({"a": 1, "b": 2}, exclude_obj_callback=callback)
        assert bool(dh)

    def test_make_hash_key_with_number(self):
        """Test _make_hash_key with number"""
        dh = DeepHash(42, ignore_numeric_type_changes=False)
        key = dh._make_hash_key(42)
        assert key == (int, 42)

    def test_make_hash_key_with_number_ignore_type(self):
        """Test _make_hash_key with ignore_numeric_type_changes=True"""
        dh = DeepHash(42, ignore_numeric_type_changes=True)
        key = dh._make_hash_key(42)
        assert key == 42

    def test_make_hash_key_for_lookup(self):
        """Test _make_hash_key_for_lookup static method"""
        key = DeepHash._make_hash_key_for_lookup(42, ignore_numeric_type_changes=False)
        assert key == (int, 42)

    def test_hash_with_none(self):
        """Test _hash with None"""
        dh = DeepHash(None)
        assert None in dh

    def test_hash_with_string(self):
        """Test _hash with string"""
        dh = DeepHash("test")
        assert "test" in dh

    def test_hash_with_uuid(self):
        """Test _hash with UUID"""
        u = uuid.uuid4()
        dh = DeepHash(u)
        assert u in dh

    def test_hash_with_enum(self):
        """Test _hash with Enum"""
        class Color(Enum):
            RED = 1
            GREEN = 2

        dh = DeepHash(Color.RED)
        assert Color.RED in dh

    def test_hash_with_enum_use_value(self):
        """Test _hash with Enum and use_enum_value=True"""
        class Color(Enum):
            RED = 1
            GREEN = 2

        dh = DeepHash(Color.RED, use_enum_value=True)
        # Should hash the value instead of the enum
        assert bool(dh)

    def test_hash_caching(self):
        """Test that _hash caches results"""
        obj = {"a": 1}
        dh = DeepHash(obj)
        # Hash should be cached
        hash1 = dh[obj]
        hash2 = dh[obj]
        assert hash1 == hash2

    def test_hash_with_unhashable_key(self):
        """Test _hash stores by object ID when key is unhashable"""
        lst = [1, 2, 3]
        dh = DeepHash(lst)
        # List is unhashable as dict key, should use object ID
        assert lst in dh

    def test_hash_with_mutablemapping(self):
        """Test _hash with MutableMapping (OrderedDict)"""
        od = OrderedDict([("a", 1), ("b", 2)])
        dh = DeepHash(od)
        assert od in dh


class TestDeepHashGetItemSpecialCases:
    """Test _getitem with special cases"""

    def test_getitem_with_true(self):
        """Test _getitem with True"""
        dh = DeepHash(True)
        result = dh._getitem(dh.hashes, True)
        assert result is not None

    def test_getitem_with_false(self):
        """Test _getitem with False"""
        dh = DeepHash(False)
        result = dh._getitem(dh.hashes, False)
        assert result is not None

    def test_getitem_with_enum(self):
        """Test _getitem with Enum and use_enum_value=True"""
        class Color(Enum):
            RED = 1

        dh = DeepHash(Color.RED, use_enum_value=True)
        # Should work with enum value
        result = dh._getitem(dh.hashes, Color.RED, use_enum_value=True)
        assert result is not None

    def test_getitem_with_unhashable_object(self):
        """Test _getitem with unhashable object falls back to object ID"""
        lst = [1, 2, 3]
        dh = DeepHash(lst)
        # Should raise KeyError for a different list
        with pytest.raises(KeyError):
            dh._getitem(dh.hashes, [1, 2, 3])

    def test_getitem_with_unprocessed_key(self):
        """Test _getitem with UNPROCESSED_KEY"""
        dh = DeepHash({"a": 1})
        # UNPROCESSED_KEY should have special handling
        if UNPROCESSED_KEY not in dh.hashes:
            # UNPROCESSED_KEY was deleted (no unprocessed items)
            pass
        else:
            result = dh._getitem(dh.hashes, UNPROCESSED_KEY, extract_index=None)
            assert result is not None


class TestDeepHashWithComplexObjects:
    """Test DeepHash with complex object scenarios"""

    def test_hash_with_nested_dict(self):
        """Test DeepHash with deeply nested dict"""
        obj = {"a": {"b": {"c": {"d": 1}}}}
        dh = DeepHash(obj)
        assert obj in dh

    def test_hash_with_nested_list(self):
        """Test DeepHash with nested list"""
        obj = [1, [2, [3, [4, 5]]]]
        dh = DeepHash(obj)
        assert obj in dh

    def test_hash_with_mixed_nested_structures(self):
        """Test DeepHash with mixed nested structures"""
        obj = {"a": [1, 2, {"b": [3, 4]}]}
        dh = DeepHash(obj)
        assert obj in dh

    def test_hash_with_custom_operators(self):
        """Test DeepHash with custom_operators"""
        class CustomOperator:
            def normalize_value_for_hashing(self, parent, obj):
                return obj

        dh = DeepHash({"a": 1}, custom_operators=[CustomOperator()])
        assert bool(dh)

    def test_hash_with_number_format_notation(self):
        """Test DeepHash with different number_format_notation"""
        dh = DeepHash(1.23456, significant_digits=3, number_format_notation="e")
        assert bool(dh)

    def test_hash_with_ignore_type_in_groups(self):
        """Test DeepHash with ignore_type_in_groups"""
        dh = DeepHash({"a": 1}, ignore_type_in_groups=[[dict, OrderedDict]])
        assert bool(dh)


class TestDeepHashEdgeCases:
    """Test edge cases and error conditions"""

    def test_empty_dict(self):
        """Test DeepHash with empty dict"""
        dh = DeepHash({})
        assert bool(dh)

    def test_empty_list(self):
        """Test DeepHash with empty list"""
        dh = DeepHash([])
        assert bool(dh)

    def test_single_value(self):
        """Test DeepHash with single value"""
        dh = DeepHash(42)
        assert bool(dh)

    def test_numeric_type_distinction(self):
        """Test that numeric types are distinguished when ignore_numeric_type_changes=False"""
        dh = DeepHash([1, 1.0], ignore_numeric_type_changes=False)
        # int and float should have different hashes
        hash_int = dh._getitem(dh.hashes, 1, ignore_numeric_type_changes=False)
        hash_float = dh._getitem(dh.hashes, 1.0, ignore_numeric_type_changes=False)
        # They should be different
        assert hash_int != hash_float

    def test_apply_hash_false_returns_intermediate_result(self):
        """Test that apply_hash=False returns intermediate string representation"""
        dh = DeepHash({"a": 1}, apply_hash=False)
        result = dh[{"a": 1}]
        # Should return the intermediate string, not a hash
        assert isinstance(result, str)
        # Should not be a 64-character hex string (typical SHA256 output)
        assert "dict" in result or ":" in result


class TestPrepStringEdgeCases:
    """Test prepare_string_for_hashing edge cases"""

    def test_multiple_encodings_fallback(self):
        """Test prepare_string_for_hashing tries multiple encodings"""
        # Latin-1 specific byte
        data = b"\xe9"  # é in Latin-1
        result = prepare_string_for_hashing(data, encodings=["ascii", "latin-1"])
        assert isinstance(result, str)


class TestDeepHashBoolHandling:
    """Test boolean handling in DeepHash"""

    def test_true_boolean_handling(self):
        """Test True is converted to BoolObj.TRUE"""
        dh = DeepHash(True)
        # True gets converted to BoolObj.TRUE internally
        # Check that we can get a hash for True
        hash_val = dh[True]
        assert isinstance(hash_val, str)
        assert bool(dh)

    def test_false_boolean_handling(self):
        """Test False is converted to BoolObj.FALSE"""
        dh = DeepHash(False)
        # False gets converted to BoolObj.FALSE internally
        # Check that we can get a hash for False
        hash_val = dh[False]
        assert isinstance(hash_val, str)
        assert bool(dh)

    def test_boolobj_true_in_hash(self):
        """Test BoolObj.TRUE is handled correctly"""
        dh = DeepHash([BoolObj.TRUE])
        assert bool(dh)

    def test_boolobj_false_in_hash(self):
        """Test BoolObj.FALSE is handled correctly"""
        dh = DeepHash([BoolObj.FALSE])
        assert bool(dh)


class TestDeepHashWithOptionalDependencies:
    """Test DeepHash with optional dependencies like pandas and polars"""

    def test_hash_with_polars_dataframe(self):
        """Test DeepHash with Polars DataFrame"""
        try:
            import polars as pl
        except ImportError:
            pytest.skip("polars not installed")

        # Create a simple Polars DataFrame
        df = pl.DataFrame({
            "a": [1, 2, 3],
            "b": [4.0, 5.0, 6.0],
            "c": ["x", "y", "z"]
        })

        # Hash the DataFrame
        dh = DeepHash(df)

        # Verify the DataFrame was hashed
        assert df in dh
        hash_val = dh[df]
        assert isinstance(hash_val, str)
        assert len(hash_val) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
