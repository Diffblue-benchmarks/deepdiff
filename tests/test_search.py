import pytest
import re
import ipaddress
from collections import namedtuple
from deepdiff import DeepSearch
from deepdiff.search import grep
from deepdiff.helper import SetOrdered


class TestDeepSearchInit:
    """Test suite for DeepSearch initialization"""

    def test_init_basic(self):
        """Test basic DeepSearch initialization"""
        obj = {"a": 1, "b": 2}
        item = "a"
        ds = DeepSearch(obj, item)

        assert ds.obj == obj
        assert ds.verbose_level == 1
        assert ds.case_sensitive is False

    def test_init_with_invalid_kwargs(self):
        """Test initialization with invalid kwargs raises ValueError"""
        obj = {"a": 1}
        item = "a"

        with pytest.raises(ValueError) as exc_info:
            DeepSearch(obj, item, invalid_param=True)

        assert "invalid_param" in str(exc_info.value)
        assert "not valid" in str(exc_info.value)

    def test_init_with_exclude_paths(self):
        """Test initialization with exclude_paths"""
        obj = {"a": 1, "b": 2}
        item = 1
        exclude_paths = ["root['a']"]

        ds = DeepSearch(obj, item, exclude_paths=exclude_paths)

        assert ds.exclude_paths == SetOrdered(exclude_paths)

    def test_init_with_exclude_regex_paths(self):
        """Test initialization with exclude_regex_paths"""
        obj = {"a": 1, "b": 2}
        item = 1
        exclude_regex_paths = [r"root\['a'\]"]

        ds = DeepSearch(obj, item, exclude_regex_paths=exclude_regex_paths)

        assert len(ds.exclude_regex_paths) == 1
        assert isinstance(ds.exclude_regex_paths[0], type(re.compile('')))

    def test_init_with_exclude_types(self):
        """Test initialization with exclude_types"""
        obj = {"a": 1, "b": "string"}
        item = 1
        exclude_types = [str]

        ds = DeepSearch(obj, item, exclude_types=exclude_types)

        assert ds.exclude_types == SetOrdered(exclude_types)
        assert str in ds.exclude_types_tuple

    def test_init_with_case_sensitive(self):
        """Test initialization with case_sensitive flag"""
        obj = {"A": 1}
        item = "a"

        ds = DeepSearch(obj, item, case_sensitive=True)

        assert ds.case_sensitive is True

    def test_init_with_case_insensitive_string(self):
        """Test initialization with case insensitive string search"""
        obj = {"A": "HELLO"}
        item = "hello"

        ds = DeepSearch(obj, item, case_sensitive=False, verbose_level=2)

        assert "root['A']" in ds.get('matched_values', {})

    def test_init_with_match_string(self):
        """Test initialization with match_string flag"""
        obj = ["somewhere", "here"]
        item = "where"

        ds = DeepSearch(obj, item, match_string=True)

        assert len(ds.get('matched_values', SetOrdered())) == 0

    def test_init_with_use_regexp(self):
        """Test initialization with use_regexp flag"""
        obj = ["test123", "test456"]
        item = r"test\d+"

        ds = DeepSearch(obj, item, use_regexp=True, verbose_level=2)

        assert len(ds.get('matched_values', {})) > 0

    def test_init_with_invalid_regexp(self):
        """Test initialization with invalid regexp raises TypeError"""
        obj = ["test"]
        item = 123

        with pytest.raises(TypeError) as exc_info:
            DeepSearch(obj, item, use_regexp=True)

        assert "not usable for regex" in str(exc_info.value)

    def test_init_with_strict_checking_false(self):
        """Test initialization with strict_checking=False for numbers"""
        obj = {"a": 123}
        item = 123

        ds = DeepSearch(obj, item, strict_checking=False)

        assert ds.strict_checking is False

    def test_init_with_strict_checking_and_ipaddress(self):
        """Test initialization with strict_checking=False for IP addresses"""
        obj = {"ip": ipaddress.IPv4Address("192.168.1.1")}
        item = ipaddress.IPv4Address("192.168.1.1")

        ds = DeepSearch(obj, item, strict_checking=False)

        assert ds.strict_checking is False

    def test_init_verbose_level_2(self):
        """Test initialization with verbose_level=2 returns dict"""
        obj = {"a": 1}
        item = 1

        ds = DeepSearch(obj, item, verbose_level=2)

        assert isinstance(ds.get('matched_values', {}), dict)

    def test_init_verbose_level_1(self):
        """Test initialization with verbose_level=1 returns SetOrdered"""
        obj = {"a": 1}
        item = 1

        ds = DeepSearch(obj, item, verbose_level=1)

        matched_values = ds.get('matched_values', SetOrdered())
        assert isinstance(matched_values, SetOrdered)

    def test_init_removes_empty_keys(self):
        """Test that empty keys are removed from result"""
        obj = {"a": 1}
        item = "nonexistent"

        ds = DeepSearch(obj, item)

        # Should not have matched_paths or matched_values keys if empty
        assert 'matched_values' not in ds or len(ds['matched_values']) > 0


class TestDeepSearchDictSearch:
    """Test suite for dictionary searching"""

    def test_search_dict_simple(self):
        """Test simple dictionary search"""
        obj = {"key": "value"}
        item = "value"

        ds = DeepSearch(obj, item, verbose_level=2)

        assert "root['key']" in ds.get('matched_values', {})

    def test_search_dict_key_match(self):
        """Test dictionary key path matching"""
        obj = {"somewhere": "value"}
        item = "somewhere"

        ds = DeepSearch(obj, item, verbose_level=2)

        assert "root['somewhere']" in ds.get('matched_paths', {})

    def test_search_dict_nested(self):
        """Test nested dictionary search"""
        obj = {"outer": {"inner": "target"}}
        item = "target"

        ds = DeepSearch(obj, item, verbose_level=2)

        assert "root['outer']['inner']" in ds.get('matched_values', {})

    def test_search_dict_attribute_style(self):
        """Test dictionary search with attribute-style printing"""
        obj = {"a": 1}
        item = 1

        # This is tested indirectly via __search_obj which calls __search_dict with print_as_attribute=True
        ds = DeepSearch(obj, item)

        assert len(ds) > 0

    def test_search_dict_with_regex_path_match(self):
        """Test dictionary search with regex path matching"""
        obj = {"test_key": "value"}
        item = "test"

        ds = DeepSearch(obj, item, use_regexp=True, verbose_level=2)

        assert len(ds.get('matched_paths', {})) > 0

    def test_search_dict_circular_reference(self):
        """Test dictionary search with circular references"""
        obj = {"a": 1}
        obj["self"] = obj
        item = 1

        ds = DeepSearch(obj, item, verbose_level=2)

        # Should handle circular reference without infinite loop
        assert "root['a']" in ds.get('matched_values', {})


class TestDeepSearchIterableSearch:
    """Test suite for iterable searching"""

    def test_search_list(self):
        """Test searching in lists"""
        obj = [1, 2, 3, 4]
        item = 3

        ds = DeepSearch(obj, item, verbose_level=2)

        assert "root[2]" in ds.get('matched_values', {})

    def test_search_list_nested(self):
        """Test searching in nested lists"""
        obj = [[1, 2], [3, 4]]
        item = 4

        ds = DeepSearch(obj, item, verbose_level=2)

        assert "root[1][1]" in ds.get('matched_values', {})

    def test_search_list_with_skip(self):
        """Test searching list with excluded paths"""
        obj = [1, 2, 3]
        item = 2
        exclude_paths = ["root[1]"]

        ds = DeepSearch(obj, item, exclude_paths=exclude_paths, verbose_level=2)

        assert "root[1]" not in ds.get('matched_values', {})

    def test_search_list_case_insensitive(self):
        """Test searching list with case insensitive strings"""
        obj = ["Hello", "World"]
        item = "hello"

        ds = DeepSearch(obj, item, case_sensitive=False, verbose_level=2)

        assert "root[0]" in ds.get('matched_values', {})

    def test_search_list_circular_reference(self):
        """Test list search with circular references"""
        obj = [1, 2]
        obj.append(obj)
        item = 1

        ds = DeepSearch(obj, item, verbose_level=2)

        # Should handle circular reference
        assert "root[0]" in ds.get('matched_values', {})


class TestDeepSearchStringSearch:
    """Test suite for string searching"""

    def test_search_string_substring(self):
        """Test searching for substring in string"""
        obj = "hello world"
        item = "world"

        ds = DeepSearch(obj, item, verbose_level=2)

        assert "root" in ds.get('matched_values', {})

    def test_search_string_exact_match(self):
        """Test searching for exact string match"""
        obj = "hello"
        item = "hello"

        ds = DeepSearch(obj, item, match_string=True, verbose_level=2)

        assert "root" in ds.get('matched_values', {})

    def test_search_string_regex(self):
        """Test searching string with regex"""
        obj = "test123"
        item = r"\d+"

        ds = DeepSearch(obj, item, use_regexp=True, verbose_level=2)

        assert "root" in ds.get('matched_values', {})

    def test_search_string_case_insensitive(self):
        """Test searching string case insensitive"""
        obj = "HELLO"
        item = "hello"

        ds = DeepSearch(obj, item, case_sensitive=False, verbose_level=2)

        assert "root" in ds.get('matched_values', {})

    def test_search_string_in_list(self):
        """Test searching strings in list"""
        obj = ["apple", "banana", "cherry"]
        item = "banana"

        ds = DeepSearch(obj, item, verbose_level=2)

        assert "root[1]" in ds.get('matched_values', {})


class TestDeepSearchNumberSearch:
    """Test suite for number searching"""

    def test_search_number_exact(self):
        """Test searching for exact number match"""
        obj = {"a": 42}
        item = 42

        ds = DeepSearch(obj, item, verbose_level=2)

        assert "root['a']" in ds.get('matched_values', {})

    def test_search_number_not_strict(self):
        """Test searching for number with strict_checking=False"""
        obj = {"a": 123}
        item = "123"

        ds = DeepSearch(obj, item, strict_checking=False, verbose_level=2)

        assert "root['a']" in ds.get('matched_values', {})

    def test_search_number_with_regexp_not_strict(self):
        """Test searching number with regexp when not strict"""
        obj = {"a": 123}
        item = r"12\d"

        ds = DeepSearch(obj, item, use_regexp=True, strict_checking=False, verbose_level=2)

        assert "root['a']" in ds.get('matched_values', {})

    def test_search_number_in_list(self):
        """Test searching for number in list"""
        obj = [1, 2, 3, 4, 5]
        item = 3

        ds = DeepSearch(obj, item, verbose_level=2)

        assert "root[2]" in ds.get('matched_values', {})


class TestDeepSearchTupleSearch:
    """Test suite for tuple searching"""

    def test_search_tuple_regular(self):
        """Test searching in regular tuple"""
        obj = (1, 2, 3)
        item = 2

        ds = DeepSearch(obj, item, verbose_level=2)

        assert "root[1]" in ds.get('matched_values', {})

    def test_search_named_tuple(self):
        """Test searching in named tuple"""
        Point = namedtuple('Point', ['x', 'y'])
        obj = Point(1, 2)
        item = 2

        ds = DeepSearch(obj, item, verbose_level=2)

        assert len(ds.get('matched_values', {})) > 0

    def test_search_tuple_nested(self):
        """Test searching in nested tuples"""
        obj = ((1, 2), (3, 4))
        item = 4

        ds = DeepSearch(obj, item, verbose_level=2)

        assert "root[1][1]" in ds.get('matched_values', {})


class TestDeepSearchObjectSearch:
    """Test suite for object searching"""

    def test_search_custom_object(self):
        """Test searching in custom objects"""
        class CustomObj:
            def __init__(self):
                self.value = 42
                self.name = "test"

        obj = CustomObj()
        item = 42

        ds = DeepSearch(obj, item, verbose_level=2)

        assert len(ds.get('matched_values', {})) > 0

    def test_search_object_with_slots(self):
        """Test searching in objects with __slots__"""
        class SlottedObj:
            __slots__ = ['value', 'name']
            def __init__(self):
                self.value = 100
                self.name = "slotted"

        obj = SlottedObj()
        item = 100

        ds = DeepSearch(obj, item, verbose_level=2)

        assert len(ds.get('matched_values', {})) > 0

    def test_search_object_unprocessed(self):
        """Test searching object that cannot be processed"""
        class UnprocessableObj:
            __slots__ = []

        obj = {"key": UnprocessableObj()}
        item = "test"

        ds = DeepSearch(obj, item)

        # Should have unprocessed entry for the unprocesable object
        # The empty keys are removed, so we check if ds is empty or has unprocessed
        assert 'unprocessed' in ds or len(ds) == 0

    def test_search_object_equal_to_item(self):
        """Test searching when object equals item"""
        class EqualObj:
            def __eq__(self, other):
                return True

        obj = EqualObj()
        item = "anything"

        ds = DeepSearch(obj, item, verbose_level=2)

        assert "root" in ds.get('matched_values', {})


class TestDeepSearchSetSearch:
    """Test suite for set and frozenset searching"""

    def test_search_set(self):
        """Test searching in set"""
        obj = {1, 2, 3}
        item = 2

        ds = DeepSearch(obj, item, verbose_level=2)

        # Should find the item and show warning about sets
        assert len(ds.get('matched_values', {})) > 0

    def test_search_frozenset(self):
        """Test searching in frozenset"""
        obj = frozenset([1, 2, 3])
        item = 3

        ds = DeepSearch(obj, item, verbose_level=2)

        assert len(ds.get('matched_values', {})) > 0


class TestDeepSearchSkipLogic:
    """Test suite for skip logic"""

    def test_skip_with_exclude_paths(self):
        """Test skipping items with exclude_paths"""
        obj = {"a": 1, "b": 2}
        item = 1
        exclude_paths = ["root['a']"]

        ds = DeepSearch(obj, item, exclude_paths=exclude_paths, verbose_level=2)

        assert "root['a']" not in ds.get('matched_values', {})

    def test_skip_with_exclude_regex_paths(self):
        """Test skipping items with exclude_regex_paths"""
        obj = {"test_a": 1, "test_b": 2}
        item = 1
        exclude_regex_paths = [r".*test_a.*"]

        ds = DeepSearch(obj, item, exclude_regex_paths=exclude_regex_paths, verbose_level=2)

        # test_a should be skipped
        assert "root['test_a']" not in ds.get('matched_values', {})

    def test_skip_with_exclude_types(self):
        """Test skipping items with exclude_types"""
        obj = {"a": "string", "b": 123}
        item = "string"
        exclude_types = [str]

        ds = DeepSearch(obj, item, exclude_types=exclude_types, verbose_level=2)

        # String should be excluded
        assert len(ds.get('matched_values', {})) == 0


class TestDeepSearchIPAddress:
    """Test suite for IP address searching"""

    def test_search_ipv4_address(self):
        """Test searching IPv4 address"""
        obj = {"ip": ipaddress.IPv4Address("192.168.1.1")}
        item = "192.168.1.1"

        ds = DeepSearch(obj, item, verbose_level=2)

        assert len(ds.get('matched_values', {})) > 0

    def test_search_ipv4_network(self):
        """Test searching IPv4 network"""
        obj = {"net": ipaddress.IPv4Network("192.168.0.0/24")}
        item = "192.168.0.0"

        ds = DeepSearch(obj, item, verbose_level=2)

        assert len(ds.get('matched_values', {})) > 0


class TestDeepSearchEdgeCases:
    """Test suite for edge cases"""

    def test_search_empty_dict(self):
        """Test searching in empty dictionary"""
        obj = {}
        item = "anything"

        ds = DeepSearch(obj, item)

        # Should return empty result
        assert len(ds) == 0

    def test_search_empty_list(self):
        """Test searching in empty list"""
        obj = []
        item = "anything"

        ds = DeepSearch(obj, item)

        assert len(ds) == 0

    def test_search_none_value(self):
        """Test searching for None value"""
        obj = {"a": None}
        item = None

        ds = DeepSearch(obj, item, verbose_level=2)

        assert "root['a']" in ds.get('matched_values', {})

    def test_search_string_vs_number(self):
        """Test that searching string in number returns nothing"""
        obj = 123
        item = "123"

        ds = DeepSearch(obj, item, strict_checking=True)

        # With strict checking, string should not match number
        assert len(ds) == 0


class TestGrep:
    """Test suite for grep class"""

    def test_grep_init(self):
        """Test grep initialization"""
        g = grep("test")

        assert g.item == "test"
        assert g.kwargs == {}

    def test_grep_init_with_kwargs(self):
        """Test grep initialization with kwargs"""
        g = grep("test", case_sensitive=True, verbose_level=2)

        assert g.item == "test"
        assert g.kwargs['case_sensitive'] is True
        assert g.kwargs['verbose_level'] == 2

    def test_grep_ror_operator(self):
        """Test grep with | operator"""
        obj = ["hello", "world", "test"]
        result = obj | grep("test")

        assert isinstance(result, DeepSearch)
        assert len(result) > 0

    def test_grep_ror_with_dict(self):
        """Test grep with | operator on dict"""
        obj = {"a": "test", "b": "other"}
        result = obj | grep("test", verbose_level=2)

        assert isinstance(result, DeepSearch)
        assert "root['a']" in result.get('matched_values', {})

    def test_grep_ror_with_kwargs(self):
        """Test grep with | operator and kwargs"""
        obj = ["HELLO", "WORLD"]
        result = obj | grep("hello", case_sensitive=False, verbose_level=2)

        assert isinstance(result, DeepSearch)
        assert "root[0]" in result.get('matched_values', {})
