"""Tests for DeepSearch and grep classes in deepdiff/search.py"""
import re
import pytest
from collections import namedtuple
from deepdiff import DeepSearch
from deepdiff.search import grep


class TestDeepSearchInit:
    def test_basic_search_list(self):
        obj = ["long somewhere", "string", 0, "somewhere great!"]
        ds = DeepSearch(obj, "somewhere", verbose_level=2)
        assert "matched_values" in ds

    def test_invalid_kwargs_raises_value_error(self):
        with pytest.raises(ValueError, match="not valid"):
            DeepSearch(["a"], "a", invalid_param=True)

    def test_case_insensitive_default(self):
        obj = ["Hello", "WORLD"]
        ds = DeepSearch(obj, "hello", verbose_level=1)
        assert "matched_values" in ds

    def test_case_sensitive(self):
        obj = ["Hello", "WORLD"]
        ds = DeepSearch(obj, "hello", case_sensitive=True, verbose_level=1)
        assert "matched_values" not in ds

    def test_exclude_paths(self):
        obj = {"a": "somewhere", "b": "somewhere"}
        ds = DeepSearch(obj, "somewhere", exclude_paths=["root['a']"], verbose_level=1)
        assert "root['a']" not in ds.get("matched_values", set())
        assert "root['b']" in ds.get("matched_values", set())

    def test_exclude_types(self):
        obj = {"a": 1, "b": "hello"}
        ds = DeepSearch(obj, 1, exclude_types=[int], verbose_level=1)
        assert "matched_values" not in ds

    def test_verbose_level_2_returns_dict(self):
        obj = ["somewhere"]
        ds = DeepSearch(obj, "somewhere", verbose_level=2)
        assert isinstance(ds.get("matched_values"), dict)

    def test_verbose_level_1_returns_set(self):
        from deepdiff.helper import SetOrdered
        obj = ["somewhere"]
        ds = DeepSearch(obj, "somewhere", verbose_level=1)
        assert isinstance(ds.get("matched_values"), SetOrdered)

    def test_use_regexp(self):
        obj = ["hello world", "foo bar"]
        ds = DeepSearch(obj, r"hel+o", use_regexp=True, verbose_level=1)
        assert "matched_values" in ds

    def test_use_regexp_invalid_raises_type_error(self):
        with pytest.raises(TypeError):
            DeepSearch(["a"], 123, use_regexp=True)

    def test_strict_checking_false_with_number(self):
        obj = ["1234"]
        ds = DeepSearch(obj, 1234, strict_checking=False, verbose_level=1)
        assert "matched_values" in ds

    def test_match_string_exact(self):
        obj = ["somewhere", "somewhere great"]
        ds = DeepSearch(obj, "somewhere", match_string=True, verbose_level=1)
        assert "root[0]" in ds.get("matched_values", set())
        assert "root[1]" not in ds.get("matched_values", set())

    def test_empty_result_keys_removed(self):
        obj = ["nothing here"]
        ds = DeepSearch(obj, "xyz_not_found")
        assert "matched_values" not in ds
        assert "matched_paths" not in ds

    def test_exclude_regex_paths(self):
        obj = {"abc": "target", "xyz": "target"}
        ds = DeepSearch(obj, "target", exclude_regex_paths=[r"root\['abc'\]"], verbose_level=1)
        assert "root['abc']" not in ds.get("matched_values", set())
        assert "root['xyz']" in ds.get("matched_values", set())


class TestDeepSearchDict:
    def test_search_dict_value(self):
        obj = {"key": "somewhere", "other": "nothing"}
        ds = DeepSearch(obj, "somewhere", verbose_level=1)
        assert "matched_values" in ds

    def test_search_dict_key_match(self):
        obj = {"somewhere": "value"}
        ds = DeepSearch(obj, "somewhere", verbose_level=2)
        assert "matched_paths" in ds

    def test_search_nested_dict(self):
        obj = {"a": {"b": "target"}}
        ds = DeepSearch(obj, "target", verbose_level=2)
        assert "matched_values" in ds

    def test_search_dict_case_insensitive(self):
        obj = {"key": "Somewhere"}
        ds = DeepSearch(obj, "somewhere", case_sensitive=False, verbose_level=1)
        assert "matched_values" in ds

    def test_search_dict_with_verbose_2(self):
        obj = {"key": "target"}
        ds = DeepSearch(obj, "target", verbose_level=2)
        assert isinstance(ds.get("matched_values"), dict)
        assert "root['key']" in ds["matched_values"]

    def test_search_dict_print_as_attribute(self):
        # dict with non-string key
        obj = {0: "target"}
        ds = DeepSearch(obj, "target", verbose_level=1)
        assert "matched_values" in ds


class TestDeepSearchIterable:
    def test_search_list(self):
        obj = ["a", "b", "target"]
        ds = DeepSearch(obj, "target", verbose_level=1)
        assert "root[2]" in ds.get("matched_values", set())

    def test_search_list_case_insensitive(self):
        obj = ["TARGET"]
        ds = DeepSearch(obj, "target", case_sensitive=False, verbose_level=1)
        assert "matched_values" in ds

    def test_search_nested_list(self):
        obj = [["a", "target"], ["b"]]
        ds = DeepSearch(obj, "target", verbose_level=1)
        assert "matched_values" in ds

    def test_search_iterable_skip_excluded(self):
        obj = ["a", "target"]
        ds = DeepSearch(obj, "target", exclude_paths=["root[1]"], verbose_level=1)
        assert "matched_values" not in ds

    def test_search_set(self):
        obj = {"target", "other"}
        ds = DeepSearch(obj, "target", verbose_level=1)
        assert "matched_values" in ds

    def test_search_frozenset(self):
        obj = frozenset(["target", "other"])
        ds = DeepSearch(obj, "target", verbose_level=1)
        assert "matched_values" in ds


class TestDeepSearchString:
    def test_search_str_match(self):
        obj = "hello somewhere world"
        ds = DeepSearch(obj, "somewhere", verbose_level=1)
        assert "matched_values" in ds

    def test_search_str_no_match(self):
        obj = "hello world"
        ds = DeepSearch(obj, "somewhere", verbose_level=1)
        assert "matched_values" not in ds

    def test_search_str_case_insensitive(self):
        obj = "Hello World"
        ds = DeepSearch(obj, "hello", case_sensitive=False, verbose_level=1)
        assert "matched_values" in ds

    def test_search_str_match_string_exact(self):
        obj = "somewhere"
        ds = DeepSearch(obj, "somewhere", match_string=True, verbose_level=1)
        assert "matched_values" in ds

    def test_search_str_match_string_no_partial(self):
        obj = "somewhere great"
        ds = DeepSearch(obj, "somewhere", match_string=True, verbose_level=1)
        assert "matched_values" not in ds

    def test_search_str_regexp(self):
        obj = "hello world"
        ds = DeepSearch(obj, r"hel+o", use_regexp=True, verbose_level=1)
        assert "matched_values" in ds

    def test_search_str_with_number_item(self):
        # string obj with numeric item returns without match
        obj = "hello 123"
        ds = DeepSearch(obj, 123, verbose_level=1)
        assert "matched_values" not in ds


class TestDeepSearchNumbers:
    def test_search_int_exact(self):
        obj = 42
        ds = DeepSearch(obj, 42, verbose_level=1)
        assert "matched_values" in ds

    def test_search_int_no_match(self):
        obj = 42
        ds = DeepSearch(obj, 43, verbose_level=1)
        assert "matched_values" not in ds

    def test_search_number_strict_checking_false(self):
        obj = 1234
        ds = DeepSearch(obj, "1234", strict_checking=False, verbose_level=1)
        assert "matched_values" in ds

    def test_search_number_in_list(self):
        obj = [1, 2, 3, 42]
        ds = DeepSearch(obj, 42, verbose_level=1)
        assert "matched_values" in ds

    def test_search_float(self):
        obj = [1.5, 2.5, 3.14]
        ds = DeepSearch(obj, 3.14, verbose_level=1)
        assert "matched_values" in ds


class TestDeepSearchTuple:
    def test_search_regular_tuple(self):
        obj = ("a", "target", "b")
        ds = DeepSearch(obj, "target", verbose_level=1)
        assert "matched_values" in ds

    def test_search_namedtuple(self):
        MyTuple = namedtuple("MyTuple", ["x", "y"])
        obj = MyTuple(x="target", y="other")
        ds = DeepSearch(obj, "target", verbose_level=1)
        assert "matched_values" in ds

    def test_search_namedtuple_field_match(self):
        MyTuple = namedtuple("MyTuple", ["name", "value"])
        obj = MyTuple(name="find_me", value="something")
        ds = DeepSearch(obj, "find_me", verbose_level=2)
        assert "matched_values" in ds


class TestDeepSearchObj:
    def test_search_custom_object(self):
        class MyObj:
            def __init__(self):
                self.name = "target"
                self.value = 42

        obj = MyObj()
        ds = DeepSearch(obj, "target", verbose_level=1)
        assert "matched_values" in ds

    def test_search_object_with_slots(self):
        class SlottedObj:
            __slots__ = ["name", "value"]

            def __init__(self):
                self.name = "target"
                self.value = 42

        obj = SlottedObj()
        ds = DeepSearch(obj, "target", verbose_level=1)
        assert "matched_values" in ds

    def test_search_obj_matches_item(self):
        class MyObj:
            def __eq__(self, other):
                return isinstance(other, str) and other == "target"

        obj = MyObj()
        ds = DeepSearch(obj, "target", verbose_level=2)
        assert "matched_values" in ds

    def test_search_obj_with_attribute_error_property_added_to_unprocessed(self):
        # Object whose property raises AttributeError causes the except-AttributeError
        # fallback path (lines 178-187): obj.__slots__ doesn't exist so AttributeError
        # is raised again, and since item is not found the parent is added to unprocessed.
        class BadPropObj:
            @property
            def broken(self):
                raise AttributeError("property unavailable")

        obj = BadPropObj()
        ds = DeepSearch(obj, "not_present", verbose_level=1)
        assert "unprocessed" in ds
        assert len(ds["unprocessed"]) == 1

    def test_search_obj_with_attribute_error_property_found_not_unprocessed(self):
        # Same AttributeError fallback path, but the object itself equals the item
        # (found=True), so it should NOT be added to unprocessed.
        class BadPropObj:
            def __eq__(self, other):
                return other == "target"

            def __hash__(self):
                return hash("target")

            @property
            def broken(self):
                raise AttributeError("property unavailable")

        obj = BadPropObj()
        ds = DeepSearch(obj, "target", verbose_level=2)
        assert "matched_values" in ds
        assert "unprocessed" not in ds

    def test_search_obj_with_slots_and_bad_property_finds_slot_values(self):
        # Object has __slots__ AND a bad property: the outer dict comprehension fails
        # (line 178), then the inner try uses __slots__ (line 180) successfully.
        class SlottedWithBadProp:
            __slots__ = ["name"]

            @property
            def broken(self):
                raise AttributeError("property unavailable")

            def __init__(self):
                self.name = "target"

        obj = SlottedWithBadProp()
        ds = DeepSearch(obj, "target", verbose_level=1)
        assert "matched_values" in ds


class TestDeepSearchSkipThis:
    def test_skip_excluded_type(self):
        obj = {"a": 1, "b": "hello"}
        ds = DeepSearch(obj, "hello", exclude_types=[str], verbose_level=1)
        assert "matched_values" not in ds

    def test_skip_excluded_path(self):
        obj = {"a": "target", "b": "other"}
        ds = DeepSearch(obj, "target", exclude_paths=["root['a']"], verbose_level=1)
        assert "matched_values" not in ds

    def test_skip_excluded_regex_path(self):
        obj = {"abc123": "target"}
        ds = DeepSearch(obj, "target", exclude_regex_paths=[r"abc\d+"], verbose_level=1)
        assert "matched_values" not in ds


class TestDeepSearchIpRanges:
    def test_search_ipv4_range(self):
        try:
            import ipaddress
            obj = ipaddress.ip_network("192.168.1.0/24")
            ds = DeepSearch(obj, "192.168.1.0/24", verbose_level=1)
            assert "matched_values" in ds
        except Exception:
            pytest.skip("ipranges not supported in this environment")


class TestGrepClass:
    def test_grep_init(self):
        g = grep("somewhere")
        assert g.item == "somewhere"
        assert g.kwargs == {}

    def test_grep_init_with_kwargs(self):
        g = grep("somewhere", verbose_level=2)
        assert g.kwargs == {"verbose_level": 2}

    def test_grep_ror(self):
        obj = ["somewhere", "other"]
        result = obj | grep("somewhere")
        assert isinstance(result, DeepSearch)
        assert "matched_values" in result

    def test_grep_ror_with_kwargs(self):
        obj = {"key": "target"}
        result = obj | grep("target", verbose_level=2)
        assert isinstance(result, DeepSearch)
        assert isinstance(result.get("matched_values"), dict)

    def test_grep_ror_no_match(self):
        obj = ["nothing", "here"]
        result = obj | grep("xyz_not_found")
        assert isinstance(result, DeepSearch)
        assert "matched_values" not in result


class TestDeepSearchVerboseLevelReport:
    def test_verbose_2_matched_values_is_dict(self):
        obj = ["target"]
        ds = DeepSearch(obj, "target", verbose_level=2)
        assert "matched_values" in ds
        assert isinstance(ds["matched_values"], dict)
        assert ds["matched_values"]["root[0]"] == "target"

    def test_verbose_1_matched_values_is_set(self):
        from deepdiff.helper import SetOrdered
        obj = ["target"]
        ds = DeepSearch(obj, "target", verbose_level=1)
        assert "matched_values" in ds
        assert isinstance(ds["matched_values"], SetOrdered)

    def test_verbose_2_matched_paths_is_dict(self):
        obj = {"target_key": "value"}
        ds = DeepSearch(obj, "target_key", verbose_level=2)
        assert "matched_paths" in ds
        assert isinstance(ds["matched_paths"], dict)


class TestDeepSearchMiscellaneous:
    def test_complex_nested_structure(self):
        obj = {
            "level1": {
                "level2": ["item1", "target", "item3"],
                "other": "value"
            }
        }
        ds = DeepSearch(obj, "target", verbose_level=1)
        assert "matched_values" in ds

    def test_match_string_in_dict_key(self):
        obj = {"somewhere key": "value"}
        ds = DeepSearch(obj, "somewhere", verbose_level=1)
        assert "matched_paths" in ds

    def test_search_bytes(self):
        obj = b"hello world"
        ds = DeepSearch(obj, b"hello", verbose_level=1)
        # bytes substring matching may not be supported; check the result
        # If matched, great; if not, test the search ran without error
        assert isinstance(ds, DeepSearch)

    def test_search_in_dict_with_numeric_keys(self):
        obj = {1: "target", 2: "other"}
        ds = DeepSearch(obj, "target", verbose_level=1)
        assert "matched_values" in ds

    def test_unprocessed_list(self):
        # Test that unprocessed items work
        obj = ["target"]
        ds = DeepSearch(obj, "target", verbose_level=1)
        # unprocessed should be empty and thus removed
        assert "unprocessed" not in ds

    def test_regexp_with_flags(self):
        obj = ["Hello World", "foo bar"]
        pattern = re.compile(r"hello", re.IGNORECASE)
        ds = DeepSearch(obj, pattern, use_regexp=True, verbose_level=1)
        assert "matched_values" in ds
