import pytest
import re
from unittest.mock import Mock
from deepdiff.operator import (
    BaseOperator,
    BaseOperatorPlus,
    PrefixOrSuffixOperator
)


class TestBaseOperator:
    """Test BaseOperator class"""

    def test_init_with_no_parameters(self):
        """Test BaseOperator initialization with no parameters"""
        operator = BaseOperator()
        assert operator.regex_paths is None
        assert operator.types is None

    def test_init_with_regex_paths(self):
        """Test BaseOperator initialization with regex paths"""
        regex_paths = [r'root\[\d+\]', r'root\.name']
        operator = BaseOperator(regex_paths=regex_paths)
        assert operator.regex_paths is not None
        assert len(operator.regex_paths) == 2
        assert operator.types is None

    def test_init_with_types(self):
        """Test BaseOperator initialization with types"""
        types = [str, int]
        operator = BaseOperator(types=types)
        assert operator.regex_paths is None
        assert operator.types == types

    def test_init_with_both_parameters(self):
        """Test BaseOperator initialization with both regex_paths and types"""
        regex_paths = [r'root\.field']
        types = [dict, list]
        operator = BaseOperator(regex_paths=regex_paths, types=types)
        assert operator.regex_paths is not None
        assert operator.types == types

    def test_match_with_regex_paths_matching(self):
        """Test match method with regex paths that match"""
        regex_paths = [r'root\[0\]']
        operator = BaseOperator(regex_paths=regex_paths)

        mock_level = Mock()
        mock_level.path.return_value = 'root[0]'
        mock_level.t1 = 'value1'
        mock_level.t2 = 'value2'

        assert operator.match(mock_level) is True

    def test_match_with_regex_paths_not_matching(self):
        """Test match method with regex paths that don't match"""
        regex_paths = [r'root\[0\]']
        operator = BaseOperator(regex_paths=regex_paths)

        mock_level = Mock()
        mock_level.path.return_value = 'root[1]'
        mock_level.t1 = 'value1'
        mock_level.t2 = 'value2'

        assert operator.match(mock_level) is False

    def test_match_with_multiple_regex_paths_one_matching(self):
        """Test match method with multiple regex paths where one matches"""
        regex_paths = [r'root\[0\]', r'root\.name']
        operator = BaseOperator(regex_paths=regex_paths)

        mock_level = Mock()
        mock_level.path.return_value = 'root.name'
        mock_level.t1 = 'value1'
        mock_level.t2 = 'value2'

        assert operator.match(mock_level) is True

    def test_match_with_types_matching(self):
        """Test match method with types that match"""
        types = [str]
        operator = BaseOperator(types=types)

        mock_level = Mock()
        mock_level.path.return_value = 'root[0]'
        mock_level.t1 = 'string1'
        mock_level.t2 = 'string2'

        assert operator.match(mock_level) is True

    def test_match_with_types_not_matching(self):
        """Test match method with types that don't match"""
        types = [str]
        operator = BaseOperator(types=types)

        mock_level = Mock()
        mock_level.path.return_value = 'root[0]'
        mock_level.t1 = 123
        mock_level.t2 = 456

        assert operator.match(mock_level) is False

    def test_match_with_types_one_not_matching(self):
        """Test match method when only t1 matches type but not t2"""
        types = [str]
        operator = BaseOperator(types=types)

        mock_level = Mock()
        mock_level.path.return_value = 'root[0]'
        mock_level.t1 = 'string'
        mock_level.t2 = 123

        assert operator.match(mock_level) is False

    def test_match_with_multiple_types_one_matching(self):
        """Test match method with multiple types where one matches"""
        types = [str, int]
        operator = BaseOperator(types=types)

        mock_level = Mock()
        mock_level.path.return_value = 'root[0]'
        mock_level.t1 = 42
        mock_level.t2 = 100

        assert operator.match(mock_level) is True

    def test_match_with_no_regex_paths_or_types(self):
        """Test match method with neither regex_paths nor types"""
        operator = BaseOperator()

        mock_level = Mock()
        mock_level.path.return_value = 'root[0]'
        mock_level.t1 = 'value1'
        mock_level.t2 = 'value2'

        assert operator.match(mock_level) is False

    def test_give_up_diffing_raises_not_implemented(self):
        """Test that give_up_diffing raises NotImplementedError"""
        operator = BaseOperator()
        mock_level = Mock()
        mock_diff = Mock()

        with pytest.raises(NotImplementedError, match='Please implement the diff function.'):
            operator.give_up_diffing(mock_level, mock_diff)


class TestPrefixOrSuffixOperator:
    """Test PrefixOrSuffixOperator class"""

    def test_match_with_both_strings(self):
        """Test match method with both t1 and t2 as strings"""
        operator = PrefixOrSuffixOperator()

        mock_level = Mock()
        mock_level.t1 = 'hello'
        mock_level.t2 = 'world'

        assert operator.match(mock_level) is True

    def test_match_with_t1_not_string(self):
        """Test match method when t1 is not a string"""
        operator = PrefixOrSuffixOperator()

        mock_level = Mock()
        mock_level.t1 = 123
        mock_level.t2 = 'world'

        assert operator.match(mock_level) is False

    def test_match_with_t2_not_string(self):
        """Test match method when t2 is not a string"""
        operator = PrefixOrSuffixOperator()

        mock_level = Mock()
        mock_level.t1 = 'hello'
        mock_level.t2 = 456

        assert operator.match(mock_level) is False

    def test_match_with_t1_none(self):
        """Test match method when t1 is None"""
        operator = PrefixOrSuffixOperator()

        mock_level = Mock()
        mock_level.t1 = None
        mock_level.t2 = 'world'

        assert not operator.match(mock_level)

    def test_match_with_t2_none(self):
        """Test match method when t2 is None"""
        operator = PrefixOrSuffixOperator()

        mock_level = Mock()
        mock_level.t1 = 'hello'
        mock_level.t2 = None

        assert not operator.match(mock_level)

    def test_match_with_both_none(self):
        """Test match method when both t1 and t2 are None"""
        operator = PrefixOrSuffixOperator()

        mock_level = Mock()
        mock_level.t1 = None
        mock_level.t2 = None

        assert not operator.match(mock_level)

    def test_give_up_diffing_t1_starts_with_t2(self):
        """Test give_up_diffing when t1 starts with t2"""
        operator = PrefixOrSuffixOperator()

        mock_level = Mock()
        mock_level.t1 = 'hello world'
        mock_level.t2 = 'hello'

        mock_diff = Mock()

        assert operator.give_up_diffing(mock_level, mock_diff) is True

    def test_give_up_diffing_t2_starts_with_t1(self):
        """Test give_up_diffing when t2 starts with t1"""
        operator = PrefixOrSuffixOperator()

        mock_level = Mock()
        mock_level.t1 = 'hello'
        mock_level.t2 = 'hello world'

        mock_diff = Mock()

        assert operator.give_up_diffing(mock_level, mock_diff) is True

    def test_give_up_diffing_no_prefix_relationship(self):
        """Test give_up_diffing when neither is a prefix of the other"""
        operator = PrefixOrSuffixOperator()

        mock_level = Mock()
        mock_level.t1 = 'hello'
        mock_level.t2 = 'world'

        mock_diff = Mock()

        assert operator.give_up_diffing(mock_level, mock_diff) is False

    def test_give_up_diffing_identical_strings(self):
        """Test give_up_diffing when strings are identical"""
        operator = PrefixOrSuffixOperator()

        mock_level = Mock()
        mock_level.t1 = 'test'
        mock_level.t2 = 'test'

        mock_diff = Mock()

        # "test" starts with "test", so should return True
        assert operator.give_up_diffing(mock_level, mock_diff) is True


class TestBaseOperatorPlus:
    """Test BaseOperatorPlus abstract class"""

    def test_cannot_instantiate_directly(self):
        """Test that BaseOperatorPlus cannot be instantiated directly"""
        with pytest.raises(TypeError):
            BaseOperatorPlus()

    def test_concrete_implementation_must_implement_match(self):
        """Test that concrete implementation must implement match method"""

        class IncompleteOperator(BaseOperatorPlus):
            def give_up_diffing(self, level, diff_instance):
                return False

            def normalize_value_for_hashing(self, parent, obj):
                return obj

        # Should raise TypeError because match is not implemented
        with pytest.raises(TypeError):
            IncompleteOperator()

    def test_concrete_implementation_must_implement_give_up_diffing(self):
        """Test that concrete implementation must implement give_up_diffing method"""

        class IncompleteOperator(BaseOperatorPlus):
            def match(self, level):
                return True

            def normalize_value_for_hashing(self, parent, obj):
                return obj

        # Should raise TypeError because give_up_diffing is not implemented
        with pytest.raises(TypeError):
            IncompleteOperator()

    def test_concrete_implementation_must_implement_normalize_value_for_hashing(self):
        """Test that concrete implementation must implement normalize_value_for_hashing method"""

        class IncompleteOperator(BaseOperatorPlus):
            def match(self, level):
                return True

            def give_up_diffing(self, level, diff_instance):
                return False

        # Should raise TypeError because normalize_value_for_hashing is not implemented
        with pytest.raises(TypeError):
            IncompleteOperator()

    def test_complete_implementation_can_be_instantiated(self):
        """Test that complete implementation of BaseOperatorPlus can be instantiated"""

        class CompleteOperator(BaseOperatorPlus):
            def match(self, level):
                return True

            def give_up_diffing(self, level, diff_instance):
                return False

            def normalize_value_for_hashing(self, parent, obj):
                return obj

        operator = CompleteOperator()
        assert operator is not None

        # Test that methods work
        mock_level = Mock()
        assert operator.match(mock_level) is True

        mock_diff = Mock()
        assert operator.give_up_diffing(mock_level, mock_diff) is False

        assert operator.normalize_value_for_hashing(None, 'test') == 'test'
