import pytest
from unittest.mock import MagicMock
from deepdiff.operator import BaseOperatorPlus, BaseOperator, PrefixOrSuffixOperator


class ConcreteOperatorPlus(BaseOperatorPlus):
    def match(self, level) -> bool:
        return True

    def give_up_diffing(self, level, diff_instance) -> bool:
        return True

    def normalize_value_for_hashing(self, parent, obj):
        return obj


class TestBaseOperatorPlus:

    def test_match_is_abstract(self):
        op = ConcreteOperatorPlus()
        level = MagicMock()
        assert op.match(level) is True

    def test_give_up_diffing_is_abstract(self):
        op = ConcreteOperatorPlus()
        level = MagicMock()
        diff_instance = MagicMock()
        assert op.give_up_diffing(level, diff_instance) is True

    def test_normalize_value_for_hashing_is_abstract(self):
        op = ConcreteOperatorPlus()
        result = op.normalize_value_for_hashing(None, "hello")
        assert result == "hello"

    def test_cannot_instantiate_abstract(self):
        with pytest.raises(TypeError):
            BaseOperatorPlus()


class TestBaseOperatorInit:

    def test_init_with_no_args(self):
        op = BaseOperator()
        assert op.regex_paths is None
        assert op.types is None

    def test_init_with_regex_paths(self):
        op = BaseOperator(regex_paths=[r"root\['name'\]"])
        assert op.regex_paths is not None
        assert op.types is None

    def test_init_with_types(self):
        op = BaseOperator(types=[str, int])
        assert op.types == [str, int]
        assert op.regex_paths is None

    def test_init_with_empty_regex_paths(self):
        op = BaseOperator(regex_paths=[])
        assert op.regex_paths is None

    def test_init_with_both(self):
        op = BaseOperator(regex_paths=[r"root\['x'\]"], types=[str])
        assert op.regex_paths is not None
        assert op.types == [str]


class TestBaseOperatorMatch:

    def _make_level(self, path_str, t1=None, t2=None):
        level = MagicMock()
        level.path.return_value = path_str
        level.t1 = t1
        level.t2 = t2
        return level

    def test_match_returns_false_with_no_patterns_or_types(self):
        op = BaseOperator()
        level = self._make_level("root['name']", t1="a", t2="b")
        assert op.match(level) is False

    def test_match_returns_true_when_regex_path_matches(self):
        op = BaseOperator(regex_paths=[r"root\['name'\]"])
        level = self._make_level("root['name']", t1="a", t2="b")
        assert op.match(level) is True

    def test_match_returns_false_when_regex_path_does_not_match(self):
        op = BaseOperator(regex_paths=[r"root\['age'\]"])
        level = self._make_level("root['name']", t1="a", t2="b")
        assert op.match(level) is False

    def test_match_returns_true_when_type_matches(self):
        op = BaseOperator(types=[str])
        level = self._make_level("root", t1="hello", t2="world")
        assert op.match(level) is True

    def test_match_returns_false_when_type_does_not_match(self):
        op = BaseOperator(types=[int])
        level = self._make_level("root", t1="hello", t2="world")
        assert op.match(level) is False

    def test_match_returns_true_when_both_have_same_type(self):
        op = BaseOperator(types=[int])
        level = self._make_level("root", t1=1, t2=2)
        assert op.match(level) is True

    def test_match_returns_false_when_only_one_type_matches(self):
        op = BaseOperator(types=[int])
        level = self._make_level("root", t1=1, t2="hello")
        assert op.match(level) is False

    def test_match_with_multiple_types(self):
        op = BaseOperator(types=[int, str])
        level = self._make_level("root", t1="a", t2="b")
        assert op.match(level) is True


class TestBaseOperatorGiveUpDiffing:

    def test_give_up_diffing_raises_not_implemented(self):
        op = BaseOperator()
        level = MagicMock()
        diff_instance = MagicMock()
        with pytest.raises(NotImplementedError):
            op.give_up_diffing(level, diff_instance)


class TestPrefixOrSuffixOperatorMatch:

    def _make_level(self, t1, t2):
        level = MagicMock()
        level.t1 = t1
        level.t2 = t2
        return level

    def test_match_returns_true_for_strings(self):
        op = PrefixOrSuffixOperator()
        level = self._make_level("hello", "world")
        assert op.match(level) is True

    def test_match_returns_false_when_t1_is_not_string(self):
        op = PrefixOrSuffixOperator()
        level = self._make_level(123, "world")
        assert op.match(level) is False

    def test_match_returns_false_when_t2_is_not_string(self):
        op = PrefixOrSuffixOperator()
        level = self._make_level("hello", 456)
        assert op.match(level) is False

    def test_match_returns_false_when_t1_is_empty(self):
        op = PrefixOrSuffixOperator()
        level = self._make_level("", "world")
        assert not op.match(level)

    def test_match_returns_false_when_t2_is_empty(self):
        op = PrefixOrSuffixOperator()
        level = self._make_level("hello", "")
        assert not op.match(level)


class TestPrefixOrSuffixOperatorGiveUpDiffing:

    def _make_level(self, t1, t2):
        level = MagicMock()
        level.t1 = t1
        level.t2 = t2
        return level

    def test_give_up_diffing_true_when_t1_starts_with_t2(self):
        op = PrefixOrSuffixOperator()
        level = self._make_level("hello world", "hello")
        diff_instance = MagicMock()
        assert op.give_up_diffing(level, diff_instance) is True

    def test_give_up_diffing_true_when_t2_starts_with_t1(self):
        op = PrefixOrSuffixOperator()
        level = self._make_level("hello", "hello world")
        diff_instance = MagicMock()
        assert op.give_up_diffing(level, diff_instance) is True

    def test_give_up_diffing_true_when_equal(self):
        op = PrefixOrSuffixOperator()
        level = self._make_level("hello", "hello")
        diff_instance = MagicMock()
        assert op.give_up_diffing(level, diff_instance) is True

    def test_give_up_diffing_false_when_no_prefix_relation(self):
        op = PrefixOrSuffixOperator()
        level = self._make_level("hello", "world")
        diff_instance = MagicMock()
        assert op.give_up_diffing(level, diff_instance) is False
