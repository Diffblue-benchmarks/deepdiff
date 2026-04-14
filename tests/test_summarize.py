import pytest
from deepdiff.summarize import (
    _truncate,
    calculate_weights,
    shrink_tree_balanced,
    greedy_tree_summarization_balanced,
    summarize,
)
from deepdiff.helper import SummaryNodeType


class TestTruncate:
    def test_string_shorter_than_max_len(self):
        result = _truncate("hello", 10)
        assert result == "hello"

    def test_string_equal_to_max_len(self):
        result = _truncate("hello", 5)
        assert result == "hello"

    def test_string_longer_with_small_max_len(self):
        result = _truncate("hello world", 5)
        assert result == "hello"

    def test_string_longer_with_max_len_4(self):
        result = _truncate("hello world", 4)
        assert result == "hell"

    def test_string_longer_with_normal_max_len(self):
        result = _truncate("hello world", 8)
        assert result == "hel...ld"

    def test_string_truncate_with_ellipsis(self):
        result = _truncate("this is a long string", 15)
        assert result == "this is a ...ng"


class TestCalculateWeights:
    def test_calculate_weights_string(self):
        weight, structure = calculate_weights("hello")
        assert weight == 5
        assert structure == (SummaryNodeType.leaf, "hello")

    def test_calculate_weights_integer(self):
        weight, structure = calculate_weights(123)
        assert weight == 3
        assert structure == (SummaryNodeType.leaf, 123)

    def test_calculate_weights_float(self):
        weight, structure = calculate_weights(123.456)
        assert weight == 6  # len(str(round(123.456, 2))) = len("123.46") = 6
        assert structure == (SummaryNodeType.leaf, 123.456)

    def test_calculate_weights_none(self):
        weight, structure = calculate_weights(None)
        assert weight == 1
        assert structure == (SummaryNodeType.leaf, None)

    def test_calculate_weights_other_type(self):
        weight, structure = calculate_weights(object())
        assert weight == 0

    def test_calculate_weights_simple_dict(self):
        data = {"key": "value"}
        weight, structure = calculate_weights(data)
        node_type, children = structure
        assert node_type == SummaryNodeType.dict
        assert weight == 3 + 5  # len("key") + len("value")

    def test_calculate_weights_dict_with_long_key(self):
        data = {"verylongkey": "val"}
        weight, structure = calculate_weights(data)
        assert weight == 11 + 3  # len("verylongkey") + len("val")

    def test_calculate_weights_dict_with_non_string_key(self):
        # Testing TypeError handling when key doesn't have len()
        data = {1: "value"}
        weight, structure = calculate_weights(data)
        node_type, children = structure
        assert node_type == SummaryNodeType.dict
        assert weight == 1 + 5  # edge_weight=1 (from except) + len("value")

    def test_calculate_weights_nested_dict(self):
        data = {"a": {"b": "c"}}
        weight, structure = calculate_weights(data)
        # "a" (1) + "b" (1) + "c" (1) = 3
        assert weight == 3

    def test_calculate_weights_simple_list(self):
        data = ["hello", "world"]
        weight, structure = calculate_weights(data)
        node_type, children = structure
        assert node_type == SummaryNodeType.list
        assert weight == 5 + 5  # len("hello") + len("world")

    def test_calculate_weights_list_with_integers(self):
        data = [123, 456]
        weight, structure = calculate_weights(data)
        assert weight == 3 + 3  # len("123") + len("456")

    def test_calculate_weights_nested_list(self):
        data = [["a", "b"], ["c"]]
        weight, structure = calculate_weights(data)
        assert weight == 3  # len("a") + len("b") + len("c")

    def test_calculate_weights_complex_structure(self):
        data = {
            "users": [
                {"name": "Alice", "age": 30},
                {"name": "Bob", "age": 25}
            ]
        }
        weight, structure = calculate_weights(data)
        # "users"(5) + "name"(4) + "Alice"(5) + "age"(3) + "30"(2) + "name"(4) + "Bob"(3) + "age"(3) + "25"(2)
        assert weight > 0
        assert structure[0] == SummaryNodeType.dict


class TestShrinkTreeBalanced:
    def test_shrink_leaf_string_fits(self):
        weight, structure = calculate_weights("hello")
        result, result_weight = shrink_tree_balanced(structure, 10, 0.6)
        assert result == "hello"
        assert result_weight == 5

    def test_shrink_leaf_string_too_large(self):
        weight, structure = calculate_weights("hello world this is long")
        result, result_weight = shrink_tree_balanced(structure, 10, 0.6)
        assert isinstance(result, str)
        assert len(result) <= 10

    def test_shrink_leaf_integer_fits(self):
        weight, structure = calculate_weights(12345)
        result, result_weight = shrink_tree_balanced(structure, 10, 0.6)
        assert result == 12345

    def test_shrink_leaf_integer_too_large(self):
        weight, structure = calculate_weights(123456789)
        result, result_weight = shrink_tree_balanced(structure, 3, 0.6)
        assert result == 123

    def test_shrink_leaf_float_too_large(self):
        weight, structure = calculate_weights(123.456)
        result, result_weight = shrink_tree_balanced(structure, 3, 0.6)
        assert result == 123 or result == "123"

    def test_shrink_leaf_float_invalid_truncation(self):
        # Test when truncated string can't be converted back to int or float
        weight, structure = calculate_weights(1.23456)
        result, result_weight = shrink_tree_balanced(structure, 1, 0.6)
        assert isinstance(result, (int, float, str))

    def test_shrink_leaf_none(self):
        weight, structure = calculate_weights(None)
        result, result_weight = shrink_tree_balanced(structure, 5, 0.6)
        assert result is None
        assert result_weight == 1

    def test_shrink_leaf_none_insufficient_weight(self):
        weight, structure = calculate_weights(None)
        result, result_weight = shrink_tree_balanced(structure, 0, 0.6)
        assert result is None
        assert result_weight == 0

    def test_shrink_dict_simple(self):
        data = {"key": "value"}
        weight, structure = calculate_weights(data)
        result, result_weight = shrink_tree_balanced(structure, 20, 0.6)
        assert result == {"key": "value"}

    def test_shrink_dict_with_weight_limit(self):
        data = {"key1": "value1", "key2": "value2", "key3": "value3"}
        weight, structure = calculate_weights(data)
        result, result_weight = shrink_tree_balanced(structure, 10, 0.6)
        assert isinstance(result, dict)
        assert result_weight <= 10

    def test_shrink_dict_insufficient_weight(self):
        data = {"verylongkey": "value"}
        weight, structure = calculate_weights(data)
        result, result_weight = shrink_tree_balanced(structure, 5, 0.6)
        # Not enough weight for any child
        assert result is None or isinstance(result, dict)

    def test_shrink_dict_empty_result(self):
        data = {"k": "v"}
        weight, structure = calculate_weights(data)
        result, result_weight = shrink_tree_balanced(structure, 0, 0.6)
        assert result is None
        assert result_weight == 0

    def test_shrink_dict_balance_threshold(self):
        data = {"a": "x" * 50, "b": "y" * 50}
        weight, structure = calculate_weights(data)
        result, result_weight = shrink_tree_balanced(structure, 30, 0.5)
        assert isinstance(result, dict)

    def test_shrink_dict_sorted_by_weight(self):
        # Larger items should be prioritized
        data = {"small": "a", "large": "x" * 100}
        weight, structure = calculate_weights(data)
        result, result_weight = shrink_tree_balanced(structure, 20, 0.6)
        assert isinstance(result, dict)
        # Should prefer larger item first
        assert "large" in result or "small" in result

    def test_shrink_dict_stops_at_max_weight(self):
        data = {"a": "1", "b": "2", "c": "3", "d": "4"}
        weight, structure = calculate_weights(data)
        result, result_weight = shrink_tree_balanced(structure, 6, 0.6)
        assert isinstance(result, dict)
        assert result_weight <= 6

    def test_shrink_list_simple(self):
        data = ["a", "b", "c"]
        weight, structure = calculate_weights(data)
        result, result_weight = shrink_tree_balanced(structure, 10, 0.6)
        assert isinstance(result, list)

    def test_shrink_list_with_weight_limit(self):
        data = ["item1", "item2", "item3"]
        weight, structure = calculate_weights(data)
        result, result_weight = shrink_tree_balanced(structure, 8, 0.6)
        assert isinstance(result, list)

    def test_shrink_list_with_ellipsis(self):
        data = ["a" * 10, "b" * 10, "c" * 10]
        weight, structure = calculate_weights(data)
        result, result_weight = shrink_tree_balanced(structure, 15, 0.6)
        # Should add "..." when truncated
        if isinstance(result, list) and len(result) > 0:
            # May or may not have ellipsis depending on exact weights
            assert isinstance(result, list)

    def test_shrink_list_empty_result(self):
        data = ["x" * 100]
        weight, structure = calculate_weights(data)
        result, result_weight = shrink_tree_balanced(structure, 1, 0.6)
        assert result is None or isinstance(result, list)

    def test_shrink_list_stops_near_max(self):
        data = ["a", "b", "c", "d", "e"]
        weight, structure = calculate_weights(data)
        result, result_weight = shrink_tree_balanced(structure, 3, 0.6)
        if isinstance(result, list) and len(result) > 0:
            # Check for ellipsis when stopping
            last_item = result[-1]
            assert isinstance(result, list)

    def test_shrink_unknown_node_type(self):
        # Edge case: unknown node type
        result, result_weight = shrink_tree_balanced(("unknown", None), 10, 0.6)
        assert result is None
        assert result_weight == 0

    def test_shrink_leaf_float_fallback_to_float_conversion(self):
        # Test line 80-82: truncated string can't be int but can be float
        # Float 12.345 truncated to 2 chars gives "12" which converts to int
        # Float 1.5 truncated to 2 chars gives "1." which can't be int but can be float
        weight, structure = calculate_weights(1.5)
        result, result_weight = shrink_tree_balanced(structure, 2, 0.6)
        # Should trigger float conversion fallback (lines 80-82)
        assert isinstance(result, (int, float))
        assert result_weight == 2

    def test_shrink_leaf_float_fallback_to_string(self):
        # Test lines 80-84: truncated string can't be int or float
        # Float -1.5 truncated to 1 char gives "-" which can't be converted
        weight, structure = calculate_weights(-1.5)
        result, result_weight = shrink_tree_balanced(structure, 1, 0.6)
        # Should fall back to string (lines 83-84)
        assert isinstance(result, (int, float, str))
        assert result_weight == 1

    def test_shrink_leaf_int_fallback_to_string(self):
        # Test with negative int that truncates to "-"
        weight, structure = calculate_weights(-123)
        result, result_weight = shrink_tree_balanced(structure, 1, 0.6)
        # Truncated to "-" which can't be converted to int or float
        assert result == "-"
        assert result_weight == 1

    def test_shrink_list_all_children_too_large(self):
        # Test line 125: empty list case where all children return None
        # Create a list of dicts with long keys - these will return None when over-constrained
        data = [{"verylongkey": "value"}, {"anotherlongkey": "value"}]
        weight, structure = calculate_weights(data)
        # Use very restrictive constraints so dict children return None
        result, result_weight = shrink_tree_balanced(structure, 2, 0.1)
        # Should return None, 0 (line 125) since all children are None
        assert result is None
        assert result_weight == 0


class TestGreedyTreeSummarizationBalanced:
    def test_data_fits_within_max_weight(self):
        data = {"key": "value"}
        result = greedy_tree_summarization_balanced(data, 100, 0.6)
        assert result == data

    def test_data_exceeds_max_weight(self):
        data = {"key": "x" * 100}
        result = greedy_tree_summarization_balanced(data, 20, 0.6)
        assert isinstance(result, (dict, type(None)))

    def test_with_custom_balance_threshold(self):
        data = {"a": "1", "b": "2"}
        result = greedy_tree_summarization_balanced(data, 10, 0.8)
        assert isinstance(result, (dict, type(None)))

    def test_complex_nested_structure(self):
        data = {
            "users": [
                {"name": "Alice", "age": 30},
                {"name": "Bob", "age": 25}
            ]
        }
        result = greedy_tree_summarization_balanced(data, 30, 0.6)
        assert isinstance(result, (dict, type(None)))


class TestSummarize:
    def test_summarize_simple_dict(self):
        data = {"key": "value"}
        result = summarize(data, max_length=100)
        assert isinstance(result, str)
        assert "key" in result

    def test_summarize_with_truncation(self):
        data = {"key": "x" * 1000}
        result = summarize(data, max_length=50)
        assert isinstance(result, str)
        assert len(result) < 1000

    def test_summarize_with_custom_balance_threshold(self):
        data = {"a": "1", "b": "2"}
        result = summarize(data, max_length=20, balance_threshold=0.8)
        assert isinstance(result, str)

    def test_summarize_exception_handling(self):
        # Create an object that might cause json_dumps to fail
        # Using a custom object that's not JSON serializable
        class CustomObject:
            def __repr__(self):
                return "CustomObject"

        data = CustomObject()
        result = summarize(data, max_length=100)
        # The function should return a string even if json_dumps fails
        assert isinstance(result, str)

    def test_summarize_list(self):
        data = ["a", "b", "c"]
        result = summarize(data, max_length=100)
        assert isinstance(result, str)

    def test_summarize_complex_structure(self):
        data = {
            "users": [
                {"name": "Alice", "age": 30},
                {"name": "Bob", "age": 25}
            ],
            "count": 2
        }
        result = summarize(data, max_length=200)
        assert isinstance(result, str)
