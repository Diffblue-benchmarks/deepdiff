import pytest
from deepdiff import DeepDiff
from deepdiff.colored_view import ColoredView, RED, GREEN, RESET


def make_cv(t1, t2, compact=False):
    d = DeepDiff(t1, t2)
    return ColoredView(t2, d.tree, compact=compact)


class TestColoredViewInit:
    def test_init_stores_t2(self):
        t1 = {'a': 1}
        t2 = {'a': 2}
        cv = make_cv(t1, t2)
        assert cv.t2 is t2

    def test_init_stores_tree(self):
        t1 = {'a': 1}
        t2 = {'a': 2}
        d = DeepDiff(t1, t2)
        cv = ColoredView(t2, d.tree)
        assert cv.tree is d.tree

    def test_init_default_compact_false(self):
        cv = make_cv({'a': 1}, {'a': 2})
        assert cv.compact is False

    def test_init_compact_true(self):
        cv = make_cv({'a': 1}, {'a': 2}, compact=True)
        assert cv.compact is True

    def test_init_collects_diff_paths(self):
        cv = make_cv({'a': 1}, {'a': 2})
        assert isinstance(cv.diff_paths, dict)
        assert len(cv.diff_paths) > 0


class TestCollectDiffPaths:
    def test_values_changed(self):
        cv = make_cv({'a': 1}, {'a': 2})
        assert "root['a']" in cv.diff_paths
        diff_type, old, new = cv.diff_paths["root['a']"]
        assert diff_type == 'changed'
        assert old == 1
        assert new == 2

    def test_dictionary_item_added(self):
        cv = make_cv({'a': 1}, {'a': 1, 'b': 2})
        assert "root['b']" in cv.diff_paths
        diff_type, old, new = cv.diff_paths["root['b']"]
        assert diff_type == 'added'
        assert old is None
        assert new == 2

    def test_dictionary_item_removed(self):
        cv = make_cv({'a': 1, 'b': 2}, {'a': 1})
        assert "root['b']" in cv.diff_paths
        diff_type, old, new = cv.diff_paths["root['b']"]
        assert diff_type == 'removed'
        assert old == 2
        assert new is None

    def test_iterable_item_added(self):
        cv = make_cv([1, 2], [1, 2, 3])
        assert 'root[2]' in cv.diff_paths
        diff_type, old, new = cv.diff_paths['root[2]']
        assert diff_type == 'added'
        assert new == 3

    def test_iterable_item_removed(self):
        cv = make_cv([1, 2, 3], [1, 3])
        assert 'root[1]' in cv.diff_paths
        diff_type, old, new = cv.diff_paths['root[1]']
        assert diff_type == 'removed'
        assert old == 2

    def test_no_differences(self):
        cv = make_cv({'a': 1}, {'a': 1})
        assert cv.diff_paths == {}


class TestFormatValue:
    def setup_method(self):
        self.cv = make_cv({'x': 1}, {'x': 2})

    def test_format_bool_true(self):
        assert self.cv._format_value(True) == 'true'

    def test_format_bool_false(self):
        assert self.cv._format_value(False) == 'false'

    def test_format_string(self):
        assert self.cv._format_value('hello') == '"hello"'

    def test_format_dict(self):
        result = self.cv._format_value({'a': 1})
        assert result == '{"a": 1}'

    def test_format_list(self):
        result = self.cv._format_value([1, 2, 3])
        assert result == '[1, 2, 3]'

    def test_format_tuple(self):
        result = self.cv._format_value((1, 2))
        assert result == '[1, 2]'

    def test_format_int(self):
        assert self.cv._format_value(42) == '42'

    def test_format_none(self):
        assert self.cv._format_value(None) == 'None'

    def test_format_float(self):
        assert self.cv._format_value(3.14) == '3.14'


class TestGetPathRemoved:
    def test_returns_removed_items_for_path(self):
        cv = make_cv({'a': 1, 'b': 2}, {'a': 1})
        removed = cv._get_path_removed('root')
        assert 'b' in removed
        assert removed['b'] == 2

    def test_returns_empty_dict_if_no_removed(self):
        cv = make_cv({'a': 1}, {'a': 2})
        removed = cv._get_path_removed('root')
        assert removed == {}

    def test_only_returns_direct_children(self):
        cv = make_cv({'a': {'x': 1, 'y': 2}, 'b': 3}, {'a': {'x': 1}, 'b': 3})
        removed_root = cv._get_path_removed('root')
        assert removed_root == {}
        removed_a = cv._get_path_removed("root['a']")
        assert 'y' in removed_a

    def test_removed_list_items(self):
        cv = make_cv([1, 2, 3], [1, 3])
        removed = cv._get_path_removed('root')
        assert 1 in removed
        assert removed[1] == 2


class TestHasDifferences:
    def test_returns_true_when_nested_diff_exists(self):
        cv = make_cv({'a': {'x': 1}}, {'a': {'x': 2}})
        assert cv._has_differences("root['a']") is True

    def test_returns_false_when_no_nested_diff(self):
        cv = make_cv({'a': 1, 'b': 2}, {'a': 2, 'b': 2})
        assert cv._has_differences("root['b']") is False

    def test_returns_false_for_empty_diffs(self):
        cv = make_cv({'a': 1}, {'a': 1})
        assert cv._has_differences('root') is False


class TestColorizeJson:
    def test_changed_value_shows_old_and_new(self):
        cv = make_cv({'a': 1}, {'a': 2})
        result = str(cv)
        assert RED in result
        assert GREEN in result
        assert RESET in result
        assert '1' in result
        assert '2' in result

    def test_added_value_shown_in_green(self):
        cv = make_cv({'a': 1}, {'a': 1, 'b': 2})
        result = str(cv)
        assert GREEN in result
        assert '2' in result

    def test_removed_value_shown_in_red(self):
        cv = make_cv({'a': 1, 'b': 2}, {'a': 1})
        result = str(cv)
        assert RED in result
        assert '2' in result

    def test_unchanged_value_no_color(self):
        cv = make_cv({'a': 1, 'b': 5}, {'a': 2, 'b': 5})
        result = str(cv)
        # 'b': 5 should appear without color codes around '5'
        assert '"b": 5' in result

    def test_empty_dict(self):
        cv = make_cv({'a': {}}, {'a': {}})
        result = str(cv)
        assert '{}' in result

    def test_empty_list(self):
        cv = make_cv({'a': []}, {'a': []})
        result = str(cv)
        assert '[]' in result

    def test_list_with_removed_item(self):
        cv = make_cv([1, 2, 3], [1, 3])
        result = str(cv)
        assert RED in result
        assert '2' in result

    def test_compact_mode_hides_unchanged_nested(self):
        cv = make_cv({'a': {'x': 1}, 'b': 10}, {'a': {'x': 1}, 'b': 20}, compact=True)
        result = str(cv)
        assert '{...}' in result

    def test_compact_mode_shows_changed_nested(self):
        cv = make_cv({'a': {'x': 1}}, {'a': {'x': 2}}, compact=True)
        result = str(cv)
        # Changed nested dict should still be shown
        assert '{...}' not in result or RED in result

    def test_nested_dict_diff(self):
        cv = make_cv({'a': {'x': 1, 'y': 2}}, {'a': {'x': 3, 'y': 2}})
        result = str(cv)
        assert '1' in result
        assert '3' in result

    def test_primitive_value(self):
        d = DeepDiff([1], [2])
        cv = ColoredView([2], d.tree)
        result = str(cv)
        assert '2' in result

    def test_string_values_formatted_with_quotes(self):
        cv = make_cv({'a': 'old'}, {'a': 'new'})
        result = str(cv)
        assert '"old"' in result
        assert '"new"' in result

    def test_bool_value_formatted(self):
        cv = make_cv({'a': True}, {'a': False})
        result = str(cv)
        assert 'true' in result
        assert 'false' in result


class TestStr:
    def test_str_returns_string(self):
        cv = make_cv({'a': 1}, {'a': 2})
        result = str(cv)
        assert isinstance(result, str)

    def test_str_contains_json_structure(self):
        cv = make_cv({'a': 1, 'b': 2}, {'a': 3, 'b': 2})
        result = str(cv)
        assert '"a"' in result
        assert '"b"' in result

    def test_str_multiple_calls_consistent(self):
        cv = make_cv({'a': 1}, {'a': 2})
        result1 = str(cv)
        result2 = str(cv)
        assert result1 == result2


class TestIter:
    def test_iter_yields_tree_items(self):
        t1 = {'a': 1}
        t2 = {'a': 2}
        d = DeepDiff(t1, t2)
        cv = ColoredView(t2, d.tree)
        items = list(cv)
        assert len(items) > 0

    def test_iter_yields_diff_types(self):
        t1 = {'a': 1}
        t2 = {'a': 2}
        d = DeepDiff(t1, t2)
        cv = ColoredView(t2, d.tree)
        keys = [item[0] for item in cv]
        assert 'values_changed' in keys

    def test_iter_multiple_times(self):
        cv = make_cv({'a': 1}, {'a': 2})
        first = list(cv)
        second = list(cv)
        assert first == second
