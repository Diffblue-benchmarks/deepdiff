"""Test suite for Delta.to_flat_rows method"""
import pytest
from deepdiff import DeepDiff, Delta
from deepdiff.helper import FlatDeltaRow


class TestDeltaToFlatRows:
    """Test Delta.to_flat_rows method"""

    def test_to_flat_rows_with_include_action_in_path_true(self):
        """Test to_flat_rows with include_action_in_path=True"""
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        rows = delta.to_flat_rows(include_action_in_path=True)
        assert isinstance(rows, list)
        assert len(rows) > 0
        assert all(isinstance(row, FlatDeltaRow) for row in rows)

    def test_to_flat_rows_report_type_changes_false_without_always_include_values(self):
        """Test to_flat_rows raises ValueError when report_type_changes=False without always_include_values"""
        t1 = {"a": 1}
        t2 = {"a": "string"}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, always_include_values=False)
        with pytest.raises(ValueError, match="When converting to flat dictionaries"):
            delta.to_flat_rows(report_type_changes=False)

    def test_to_flat_rows_report_type_changes_false_with_always_include_values(self):
        """Test to_flat_rows with report_type_changes=False and always_include_values=True"""
        t1 = {"a": 1}
        t2 = {"a": "string"}
        diff = DeepDiff(t1, t2, verbose_level=2)
        delta = Delta(diff, always_include_values=True)
        rows = delta.to_flat_rows(report_type_changes=False)
        assert isinstance(rows, list)
        assert len(rows) > 0
        for row in rows:
            assert isinstance(row, FlatDeltaRow)

    def test_to_flat_rows_with_iterable_opcodes(self):
        """Test to_flat_rows with _iterable_opcodes action"""
        t1 = [1, 2, 3]
        t2 = [1, 3, 4]
        diff = DeepDiff(t1, t2, ignore_order=False, report_repetition=True)
        delta = Delta(diff)
        rows = delta.to_flat_rows()
        assert isinstance(rows, list)

    def test_to_flat_rows_with_action_starting_with_underscore(self):
        """Test that actions starting with underscore are skipped"""
        # Create a delta with a custom diff that has underscore actions
        diff_dict = {
            'values_changed': {"root['a']": {'new_value': 2, 'old_value': 1}},
            '_internal_action': {"root['b']": {'value': 3}}
        }
        delta = Delta(diff_dict)
        rows = delta.to_flat_rows()
        # _internal_action should be skipped
        assert all(row.action != '_internal_action' for row in rows)

    def test_to_flat_rows_with_iterable_items_added_at_indexes(self):
        """Test to_flat_rows with iterable_items_added_at_indexes action"""
        diff_dict = {
            'iterable_items_added_at_indexes': {
                "root": {0: 'new_item', 1: 'another_item'}
            }
        }
        delta = Delta(diff_dict)
        rows = delta.to_flat_rows()
        assert isinstance(rows, list)
        assert len(rows) == 2
        for row in rows:
            assert row.action == 'unordered_iterable_item_added'
            assert row.value in ['new_item', 'another_item']

    def test_to_flat_rows_with_iterable_items_removed_at_indexes(self):
        """Test to_flat_rows with iterable_items_removed_at_indexes action"""
        diff_dict = {
            'iterable_items_removed_at_indexes': {
                "root": {0: 'removed_item', 2: 'another_removed'}
            }
        }
        delta = Delta(diff_dict)
        rows = delta.to_flat_rows()
        assert isinstance(rows, list)
        assert len(rows) == 2
        for row in rows:
            assert row.action == 'unordered_iterable_item_removed'
            assert row.value in ['removed_item', 'another_removed']

    def test_to_flat_rows_with_iterable_items_added_include_action_in_path(self):
        """Test to_flat_rows with iterable_items_added_at_indexes and include_action_in_path=True"""
        diff_dict = {
            'iterable_items_added_at_indexes': {
                "root": {0: 'item'}
            }
        }
        delta = Delta(diff_dict)
        rows = delta.to_flat_rows(include_action_in_path=True)
        assert len(rows) == 1
        assert rows[0].action == 'unordered_iterable_item_added'

    def test_to_flat_rows_with_iterable_items_report_type_changes_false(self):
        """Test to_flat_rows with iterable items and report_type_changes=False"""
        diff_dict = {
            'iterable_items_added_at_indexes': {
                "root": {0: 'item'}
            }
        }
        delta = Delta(diff_dict, always_include_values=True)
        rows = delta.to_flat_rows(report_type_changes=False)
        assert len(rows) == 1
        # Type should not be included when report_type_changes=False

    def test_to_flat_rows_with_set_item_added(self):
        """Test to_flat_rows with set_item_added action"""
        t1 = {1, 2}
        t2 = {1, 2, 3, 4}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        rows = delta.to_flat_rows()
        set_added_rows = [r for r in rows if r.action == 'set_item_added']
        assert len(set_added_rows) == 2
        values = {r.value for r in set_added_rows}
        assert values == {3, 4}

    def test_to_flat_rows_with_set_item_removed(self):
        """Test to_flat_rows with set_item_removed action"""
        t1 = {1, 2, 3}
        t2 = {1}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        rows = delta.to_flat_rows()
        set_removed_rows = [r for r in rows if r.action == 'set_item_removed']
        assert len(set_removed_rows) == 2
        values = {r.value for r in set_removed_rows}
        assert values == {2, 3}

    def test_to_flat_rows_with_set_items_report_type_changes_false(self):
        """Test to_flat_rows with set items and report_type_changes=False"""
        t1 = {1, 2}
        t2 = {1, 2, 3}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, always_include_values=True)
        rows = delta.to_flat_rows(report_type_changes=False)
        set_added_rows = [r for r in rows if r.action == 'set_item_added']
        assert len(set_added_rows) == 1

    def test_to_flat_rows_with_dictionary_item_added_single_dict(self):
        """Test to_flat_rows with dictionary_item_added containing single dict"""
        diff_dict = {
            'dictionary_item_added': {
                "root": {'new_key': 'new_value'}
            }
        }
        delta = Delta(diff_dict)
        rows = delta.to_flat_rows()
        assert len(rows) == 1
        assert rows[0].action == 'dictionary_item_added'
        assert rows[0].value == 'new_value'

    def test_to_flat_rows_with_dictionary_item_added_single_list(self):
        """Test to_flat_rows with dictionary_item_added containing single list"""
        diff_dict = {
            'dictionary_item_added': {
                "root": ['single_item']
            }
        }
        delta = Delta(diff_dict)
        rows = delta.to_flat_rows()
        assert len(rows) == 1
        assert rows[0].action == 'iterable_item_added'
        assert rows[0].value == 'single_item'

    def test_to_flat_rows_with_dictionary_item_added_single_tuple(self):
        """Test to_flat_rows with dictionary_item_added containing single tuple"""
        diff_dict = {
            'dictionary_item_added': {
                "root": ('single_item',)
            }
        }
        delta = Delta(diff_dict)
        rows = delta.to_flat_rows()
        assert len(rows) == 1
        assert rows[0].action == 'iterable_item_added'
        assert rows[0].value == 'single_item'

    def test_to_flat_rows_with_dictionary_item_added_single_set(self):
        """Test to_flat_rows with dictionary_item_added containing single set"""
        diff_dict = {
            'dictionary_item_added': {
                "root": {'single_item'}
            }
        }
        delta = Delta(diff_dict)
        rows = delta.to_flat_rows()
        assert len(rows) == 1
        assert rows[0].action == 'set_item_added'
        assert rows[0].value == 'single_item'

    def test_to_flat_rows_with_dictionary_item_added_report_type_changes(self):
        """Test to_flat_rows with dictionary_item_added and report_type_changes=True"""
        diff_dict = {
            'dictionary_item_added': {
                "root": {'key': 'value'}
            }
        }
        delta = Delta(diff_dict)
        rows = delta.to_flat_rows(report_type_changes=True)
        assert len(rows) == 1
        assert rows[0].type == str

    def test_to_flat_rows_with_dictionary_item_added_report_type_changes_false(self):
        """Test to_flat_rows with dictionary_item_added and report_type_changes=False"""
        diff_dict = {
            'dictionary_item_added': {
                "root": {'key': 'value'}
            }
        }
        delta = Delta(diff_dict, always_include_values=True)
        rows = delta.to_flat_rows(report_type_changes=False)
        assert len(rows) == 1

    def test_to_flat_rows_with_dictionary_item_removed(self):
        """Test to_flat_rows with dictionary_item_removed action"""
        t1 = {"a": 1, "b": 2}
        t2 = {"a": 1}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        rows = delta.to_flat_rows()
        removed_rows = [r for r in rows if r.action == 'dictionary_item_removed']
        assert len(removed_rows) == 1
        assert removed_rows[0].value == 2

    def test_to_flat_rows_with_iterable_item_added(self):
        """Test to_flat_rows with iterable_item_added action"""
        t1 = [1, 2]
        t2 = [1, 2, 3]
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        rows = delta.to_flat_rows()
        added_rows = [r for r in rows if r.action == 'iterable_item_added']
        assert len(added_rows) >= 1

    def test_to_flat_rows_with_iterable_item_removed(self):
        """Test to_flat_rows with iterable_item_removed action"""
        t1 = [1, 2, 3]
        t2 = [1, 2]
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        rows = delta.to_flat_rows()
        removed_rows = [r for r in rows if r.action == 'iterable_item_removed']
        assert len(removed_rows) >= 1

    def test_to_flat_rows_with_attribute_added(self):
        """Test to_flat_rows with attribute_added action"""
        class Obj:
            def __init__(self):
                self.a = 1

        t1 = Obj()
        t2 = Obj()
        t2.b = 2

        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        rows = delta.to_flat_rows()
        added_rows = [r for r in rows if r.action == 'attribute_added']
        assert len(added_rows) == 1
        assert added_rows[0].value == 2

    def test_to_flat_rows_with_attribute_removed(self):
        """Test to_flat_rows with attribute_removed action"""
        class Obj:
            def __init__(self):
                self.a = 1
                self.b = 2

        t1 = Obj()
        t2 = Obj()
        del t2.b

        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        rows = delta.to_flat_rows()
        removed_rows = [r for r in rows if r.action == 'attribute_removed']
        assert len(removed_rows) == 1
        assert removed_rows[0].value == 2

    def test_to_flat_rows_with_attribute_report_type_changes_false(self):
        """Test to_flat_rows with attribute and report_type_changes=False"""
        class Obj:
            def __init__(self):
                self.a = 1

        t1 = Obj()
        t2 = Obj()
        t2.b = 2

        diff = DeepDiff(t1, t2)
        delta = Delta(diff, always_include_values=True)
        rows = delta.to_flat_rows(report_type_changes=False)
        added_rows = [r for r in rows if r.action == 'attribute_added']
        assert len(added_rows) == 1

    def test_to_flat_rows_with_type_changes(self):
        """Test to_flat_rows with type_changes action"""
        t1 = {"a": 1}
        t2 = {"a": "string"}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        rows = delta.to_flat_rows()
        type_change_rows = [r for r in rows if r.action == 'type_changes']
        assert len(type_change_rows) == 1
        assert type_change_rows[0].value == "string"

    def test_to_flat_rows_with_type_changes_report_false(self):
        """Test to_flat_rows with type_changes and report_type_changes=False"""
        t1 = {"a": 1}
        t2 = {"a": "string"}
        diff = DeepDiff(t1, t2, verbose_level=2)
        delta = Delta(diff, always_include_values=True)
        rows = delta.to_flat_rows(report_type_changes=False)
        # When report_type_changes=False, type_changes become values_changed
        assert all(r.action != 'type_changes' for r in rows)
        values_changed_rows = [r for r in rows if r.action == 'values_changed']
        assert len(values_changed_rows) >= 1

    def test_to_flat_rows_with_values_changed(self):
        """Test to_flat_rows with values_changed action (goes through _get_flat_row)"""
        t1 = {"a": 1, "b": 2}
        t2 = {"a": 2, "b": 3}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        rows = delta.to_flat_rows()
        assert len(rows) == 2
        assert all(row.action == 'values_changed' for row in rows)

    def test_to_flat_rows_returns_list_of_flat_delta_rows(self):
        """Test that to_flat_rows returns a list of FlatDeltaRow objects"""
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        rows = delta.to_flat_rows()
        assert isinstance(rows, list)
        assert all(isinstance(row, FlatDeltaRow) for row in rows)

    def test_to_flat_rows_empty_diff(self):
        """Test to_flat_rows with empty diff"""
        t1 = {"a": 1}
        t2 = {"a": 1}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        rows = delta.to_flat_rows()
        assert isinstance(rows, list)
        assert len(rows) == 0
