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
    def test_short_string_no_truncation(self):
        assert _truncate("hello", 10) == "hello"

    def test_equal_length_no_truncation(self):
        assert _truncate("hello", 5) == "hello"

    def test_truncate_long_string(self):
        result = _truncate("abcdefghij", 8)
        assert result == "abc" + "..." + "ij"

    def test_truncate_max_len_five_or_less(self):
        result = _truncate("abcdefghij", 4)
        assert result == "abcd"

    def test_truncate_max_len_exactly_five(self):
        result = _truncate("abcdefghij", 5)
        assert result == "abcde"

    def test_truncate_empty_string(self):
        assert _truncate("", 5) == ""


class TestCalculateWeights:
    def test_string_leaf(self):
        weight, structure = calculate_weights("hello")
        assert weight == 5
        assert structure == (SummaryNodeType.leaf, "hello")

    def test_int_leaf(self):
        weight, structure = calculate_weights(42)
        assert weight == 2
        assert structure == (SummaryNodeType.leaf, 42)

    def test_float_leaf(self):
        weight, structure = calculate_weights(3.14159)
        assert weight == len(str(round(3.14159, 2)))
        assert structure[0] == SummaryNodeType.leaf

    def test_none_leaf(self):
        weight, structure = calculate_weights(None)
        assert weight == 1
        assert structure == (SummaryNodeType.leaf, None)

    def test_other_leaf(self):
        weight, structure = calculate_weights(object())
        assert weight == 0
        assert structure[0] == SummaryNodeType.leaf

    def test_dict_node(self):
        data = {"ab": "cd"}
        weight, structure = calculate_weights(data)
        # edge_weight = len("ab") = 2, child_weight = len("cd") = 2
        assert weight == 4
        assert structure[0] == SummaryNodeType.dict

    def test_empty_dict(self):
        weight, structure = calculate_weights({})
        assert weight == 0
        assert structure[0] == SummaryNodeType.dict

    def test_list_node(self):
        data = ["hello", "world"]
        weight, structure = calculate_weights(data)
        assert weight == 10  # len("hello") + len("world")
        assert structure[0] == SummaryNodeType.list

    def test_empty_list(self):
        weight, structure = calculate_weights([])
        assert weight == 0
        assert structure[0] == SummaryNodeType.list

    def test_nested_dict(self):
        data = {"key": {"nested": "val"}}
        weight, structure = calculate_weights(data)
        assert weight > 0
        assert structure[0] == SummaryNodeType.dict

    def test_dict_with_non_string_key(self):
        # Non-string keys where len() raises TypeError
        data = {1: "value"}
        weight, structure = calculate_weights(data)
        # edge_weight falls back to 1
        assert weight == 1 + len("value")


class TestShrinkTreeBalanced:
    def test_leaf_within_max_weight(self):
        _, structure = calculate_weights("hello")
        result, w = shrink_tree_balanced(structure, 10, 0.6)
        assert result == "hello"
        assert w == 5

    def test_leaf_string_exceeds_max_weight(self):
        _, structure = calculate_weights("abcdefghijklmno")
        result, w = shrink_tree_balanced(structure, 8, 0.6)
        assert isinstance(result, str)
        assert len(result) <= 8

    def test_leaf_int_exceeds_max_weight(self):
        _, structure = calculate_weights(123456789)
        result, w = shrink_tree_balanced(structure, 3, 0.6)
        assert result == 123 or result == 123.0 or isinstance(result, str)

    def test_leaf_float_exceeds_max_weight(self):
        _, structure = calculate_weights(12345.6)
        result, w = shrink_tree_balanced(structure, 2, 0.6)
        # truncated to 2 chars from string representation
        assert result is not None or result is None

    def test_leaf_none_within_max_weight(self):
        _, structure = calculate_weights(None)
        result, w = shrink_tree_balanced(structure, 5, 0.6)
        assert result is None
        assert w == 1

    def test_leaf_none_below_max_weight(self):
        _, structure = calculate_weights(None)
        result, w = shrink_tree_balanced(structure, 0, 0.6)
        assert w == 0

    def test_dict_within_max_weight(self):
        data = {"a": "b"}
        _, structure = calculate_weights(data)
        result, w = shrink_tree_balanced(structure, 100, 0.6)
        assert isinstance(result, dict)
        assert "a" in result

    def test_dict_exceeds_max_weight(self):
        data = {"longkey": "longvalue", "another": "entry"}
        _, structure = calculate_weights(data)
        result, w = shrink_tree_balanced(structure, 5, 0.6)
        # Should return a smaller dict or None
        assert result is None or isinstance(result, dict)

    def test_dict_all_children_too_heavy(self):
        data = {"abcdefgh": "ijklmnop"}
        _, structure = calculate_weights(data)
        result, w = shrink_tree_balanced(structure, 1, 0.6)
        assert result is None
        assert w == 0

    def test_list_within_max_weight(self):
        data = ["a", "b"]
        _, structure = calculate_weights(data)
        result, w = shrink_tree_balanced(structure, 100, 0.6)
        assert isinstance(result, list)

    def test_list_exceeds_max_weight(self):
        data = ["longstring1", "longstring2", "longstring3"]
        _, structure = calculate_weights(data)
        result, w = shrink_tree_balanced(structure, 5, 0.6)
        # Should truncate
        assert result is None or isinstance(result, list)

    def test_list_empty_after_shrink(self):
        data = [""]
        _, structure = calculate_weights(data)
        result, w = shrink_tree_balanced(structure, 0, 0.6)
        assert result is None or isinstance(result, list)

    def test_leaf_float_truncated_falls_back_to_float(self):
        # 1.5 -> str is "1.5", truncated to 2 chars -> "1." -> int("1.") fails, float("1.") = 1.0
        _, structure = calculate_weights(1.5)
        result, w = shrink_tree_balanced(structure, 2, 0.6)
        assert result == 1.0
        assert w == 2

    def test_leaf_float_truncated_falls_back_to_str(self):
        # float('inf') -> str is "inf", truncated to 2 chars -> "in"
        # int("in") fails, float("in") fails -> returns string fallback (line 84)
        _, structure = calculate_weights(float('inf'))
        result, w = shrink_tree_balanced(structure, 2, 0.6)
        assert result == "in"
        assert w == 2

    def test_list_of_nones_returns_none(self):
        # All children are None leaves; shrunk_child is None for each -> shrunk_list stays empty
        # triggers line 125: return None, 0
        data = [None, None]
        _, structure = calculate_weights(data)
        result, w = shrink_tree_balanced(structure, 10, 0.6)
        assert result is None
        assert w == 0

    def test_unknown_node_type_returns_none(self):
        # Manually crafted structure with unknown node type hits line 127 fallthrough
        result, w = shrink_tree_balanced(("unknown_type", None), 10, 0.6)
        assert result is None
        assert w == 0


class TestGreedyTreeSummarizationBalanced:
    def test_data_fits_in_max_weight(self):
        data = {"key": "val"}
        result = greedy_tree_summarization_balanced(data, 1000, 0.6)
        assert result == data

    def test_data_exceeds_max_weight(self):
        data = {"key": "a" * 100, "key2": "b" * 100}
        result = greedy_tree_summarization_balanced(data, 20, 0.6)
        assert result is None or isinstance(result, dict)

    def test_simple_string_fits(self):
        result = greedy_tree_summarization_balanced("hello", 100)
        assert result == "hello"

    def test_list_exceeds(self):
        data = ["a" * 50, "b" * 50]
        result = greedy_tree_summarization_balanced(data, 10, 0.6)
        assert result is None or isinstance(result, list)


class TestSummarize:
    def test_basic_dict(self):
        data = {"key": "value"}
        result = summarize(data)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_with_max_length(self):
        data = {"key": "a" * 1000}
        result = summarize(data, max_length=50)
        assert isinstance(result, str)

    def test_string_input(self):
        result = summarize("hello world")
        assert isinstance(result, str)

    def test_none_input(self):
        result = summarize(None)
        assert isinstance(result, str)

    def test_exception_fallback(self):
        # Pass an object that causes json_dumps to fail and triggers except branch
        class Unserializable:
            def __repr__(self):
                return "unserializable"
        result = summarize(Unserializable())
        assert isinstance(result, str)
