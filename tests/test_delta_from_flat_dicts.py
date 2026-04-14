"""Test suite for Delta._from_flat_dicts method"""
import pytest
from deepdiff import Delta
from deepdiff.helper import FlatDataAction


class TestDeltaFromFlatDicts:
    """Test Delta._from_flat_dicts static method"""

    def test_missing_action_raises_error(self):
        """Test that missing action in flat dict raises ValueError"""
        flat_dict_list = [
            {
                'path': ['a'],
                'value': 2
            }
        ]
        with pytest.raises(ValueError, match="Flat dict need to include the 'action'"):
            Delta._from_flat_dicts(flat_dict_list)

    def test_missing_path_raises_error(self):
        """Test that missing path in flat dict raises ValueError"""
        flat_dict_list = [
            {
                'action': 'values_changed',
                'value': 2
            }
        ]
        with pytest.raises(ValueError, match="Flat dict need to include the 'path'"):
            Delta._from_flat_dicts(flat_dict_list)

    def test_unordered_iterable_item_added(self):
        """Test handling unordered_iterable_item_added action"""
        flat_dict_list = [
            {
                'path': ['items', 0],
                'action': 'unordered_iterable_item_added',
                'value': 'new_item'
            }
        ]
        result = Delta._from_flat_dicts(flat_dict_list)
        assert 'iterable_items_added_at_indexes' in result
        assert "root['items']" in result['iterable_items_added_at_indexes']
        assert 0 in result['iterable_items_added_at_indexes']["root['items']"]

    def test_unordered_iterable_item_removed(self):
        """Test handling unordered_iterable_item_removed action"""
        flat_dict_list = [
            {
                'path': ['items', 1],
                'action': 'unordered_iterable_item_removed',
                'value': 'old_item'
            }
        ]
        result = Delta._from_flat_dicts(flat_dict_list)
        assert 'iterable_items_removed_at_indexes' in result
        assert "root['items']" in result['iterable_items_removed_at_indexes']
        assert 1 in result['iterable_items_removed_at_indexes']["root['items']"]

    def test_attribute_added_uses_getattr_root(self):
        """Test that attribute_added uses GETATTR root element"""
        flat_dict_list = [
            {
                'path': ['my_attr'],
                'action': FlatDataAction.attribute_added,
                'value': 'new_value'
            }
        ]
        result = Delta._from_flat_dicts(flat_dict_list)
        assert FlatDataAction.attribute_added in result
        assert 'root.my_attr' in result[FlatDataAction.attribute_added]

    def test_attribute_removed_uses_getattr_root(self):
        """Test that attribute_removed uses GETATTR root element"""
        flat_dict_list = [
            {
                'path': ['my_attr'],
                'action': FlatDataAction.attribute_removed,
                'value': 'old_value'
            }
        ]
        result = Delta._from_flat_dicts(flat_dict_list)
        assert FlatDataAction.attribute_removed in result
        assert 'root.my_attr' in result[FlatDataAction.attribute_removed]

    def test_path_as_string(self):
        """Test handling path when it's already a string"""
        flat_dict_list = [
            {
                'path': "root['a']",
                'action': 'values_changed',
                'value': 2
            }
        ]
        result = Delta._from_flat_dicts(flat_dict_list)
        assert 'values_changed' in result
        assert "root['a']" in result['values_changed']

    def test_new_path_different_from_path(self):
        """Test handling new_path when it differs from path"""
        flat_dict_list = [
            {
                'path': ['old_key'],
                'action': 'values_changed',
                'value': 2,
                'new_path': ['new_key']
            }
        ]
        result = Delta._from_flat_dicts(flat_dict_list)
        assert 'values_changed' in result
        assert "root['old_key']" in result['values_changed']
        assert 'new_path' in result['values_changed']["root['old_key']"]
        assert result['values_changed']["root['old_key']"]['new_path'] == "root['new_key']"

    def test_iterable_items_added_at_indexes(self):
        """Test iterable_items_added_at_indexes action (direct, not from unordered)"""
        flat_dict_list = [
            {
                'path': ['items', 2],
                'action': 'iterable_items_added_at_indexes',
                'value': 'item'
            }
        ]
        result = Delta._from_flat_dicts(flat_dict_list)
        assert 'iterable_items_added_at_indexes' in result
        # When action is already iterable_items_added_at_indexes, path includes the index
        assert "root['items'][2]" in result['iterable_items_added_at_indexes']
        assert None in result['iterable_items_added_at_indexes']["root['items'][2]"]

    def test_iterable_items_removed_at_indexes(self):
        """Test iterable_items_removed_at_indexes action (direct, not from unordered)"""
        flat_dict_list = [
            {
                'path': ['items', 3],
                'action': 'iterable_items_removed_at_indexes',
                'value': 'removed'
            }
        ]
        result = Delta._from_flat_dicts(flat_dict_list)
        assert 'iterable_items_removed_at_indexes' in result
        # When action is already iterable_items_removed_at_indexes, path includes the index
        assert "root['items'][3]" in result['iterable_items_removed_at_indexes']

    def test_set_item_added(self):
        """Test set_item_added action"""
        flat_dict_list = [
            {
                'path': ['my_set'],
                'action': FlatDataAction.set_item_added,
                'value': 'new_item'
            }
        ]
        result = Delta._from_flat_dicts(flat_dict_list)
        assert FlatDataAction.set_item_added in result
        assert "root['my_set']" in result[FlatDataAction.set_item_added]
        assert 'new_item' in result[FlatDataAction.set_item_added]["root['my_set']"]

    def test_set_item_removed(self):
        """Test set_item_removed action"""
        flat_dict_list = [
            {
                'path': ['my_set'],
                'action': FlatDataAction.set_item_removed,
                'value': 'old_item'
            }
        ]
        result = Delta._from_flat_dicts(flat_dict_list)
        assert FlatDataAction.set_item_removed in result
        assert "root['my_set']" in result[FlatDataAction.set_item_removed]
        assert 'old_item' in result[FlatDataAction.set_item_removed]["root['my_set']"]

    def test_dictionary_item_added(self):
        """Test dictionary_item_added action"""
        flat_dict_list = [
            {
                'path': ['new_key'],
                'action': FlatDataAction.dictionary_item_added,
                'value': 'new_value'
            }
        ]
        result = Delta._from_flat_dicts(flat_dict_list)
        assert FlatDataAction.dictionary_item_added in result
        assert "root['new_key']" in result[FlatDataAction.dictionary_item_added]

    def test_dictionary_item_removed(self):
        """Test dictionary_item_removed action"""
        flat_dict_list = [
            {
                'path': ['old_key'],
                'action': FlatDataAction.dictionary_item_removed,
                'value': 'old_value'
            }
        ]
        result = Delta._from_flat_dicts(flat_dict_list)
        assert FlatDataAction.dictionary_item_removed in result

    def test_iterable_item_added(self):
        """Test iterable_item_added action"""
        flat_dict_list = [
            {
                'path': ['list', 0],
                'action': FlatDataAction.iterable_item_added,
                'value': 'item'
            }
        ]
        result = Delta._from_flat_dicts(flat_dict_list)
        assert FlatDataAction.iterable_item_added in result

    def test_iterable_item_removed(self):
        """Test iterable_item_removed action"""
        flat_dict_list = [
            {
                'path': ['list', 0],
                'action': FlatDataAction.iterable_item_removed,
                'value': 'item'
            }
        ]
        result = Delta._from_flat_dicts(flat_dict_list)
        assert FlatDataAction.iterable_item_removed in result

    def test_type_changes_with_full_info(self):
        """Test type_changes with all type information"""
        flat_dict_list = [
            {
                'path': ['key'],
                'action': 'type_changes',
                'value': '10',
                'old_value': 10,
                'type': str,
                'old_type': int
            }
        ]
        result = Delta._from_flat_dicts(flat_dict_list)
        assert 'type_changes' in result
        assert "root['key']" in result['type_changes']
        assert 'new_value' in result['type_changes']["root['key']"]
        assert 'new_type' in result['type_changes']["root['key']"]
        assert 'old_type' in result['type_changes']["root['key']"]
        assert 'old_value' in result['type_changes']["root['key']"]

    def test_type_changes_minimal(self):
        """Test type_changes with minimal information"""
        flat_dict_list = [
            {
                'path': ['key'],
                'action': 'type_changes',
                'value': '10'
            }
        ]
        result = Delta._from_flat_dicts(flat_dict_list)
        assert 'type_changes' in result
        assert "root['key']" in result['type_changes']
        assert 'new_value' in result['type_changes']["root['key']"]

    def test_iterable_item_moved(self):
        """Test iterable_item_moved action"""
        flat_dict_list = [
            {
                'path': ['list', 2],
                'action': FlatDataAction.iterable_item_moved,
                'value': 'moved_item'
            }
        ]
        result = Delta._from_flat_dicts(flat_dict_list)
        assert FlatDataAction.iterable_item_moved in result
        assert "root['list'][2]" in result[FlatDataAction.iterable_item_moved]
        assert 'value' in result[FlatDataAction.iterable_item_moved]["root['list'][2]"]

    def test_iterable_items_inserted_opcode(self):
        """Test iterable_items_inserted opcode action"""
        flat_dict_list = [
            {
                'path': ['list'],
                'action': FlatDataAction.iterable_items_inserted,
                'value': ['a', 'b'],
                't1_from_index': 0,
                't1_to_index': 0,
                't2_from_index': 0,
                't2_to_index': 2
            }
        ]
        result = Delta._from_flat_dicts(flat_dict_list)
        assert '_iterable_opcodes' in result
        assert "root['list']" in result['_iterable_opcodes']
        assert len(result['_iterable_opcodes']["root['list']"]) > 0

    def test_iterable_items_deleted_opcode(self):
        """Test iterable_items_deleted opcode action"""
        flat_dict_list = [
            {
                'path': ['list'],
                'action': FlatDataAction.iterable_items_deleted,
                'old_value': ['x', 'y'],
                't1_from_index': 0,
                't1_to_index': 2,
                't2_from_index': 0,
                't2_to_index': 0
            }
        ]
        result = Delta._from_flat_dicts(flat_dict_list)
        assert '_iterable_opcodes' in result
        assert "root['list']" in result['_iterable_opcodes']

    def test_iterable_items_replaced_opcode(self):
        """Test iterable_items_replaced opcode action"""
        flat_dict_list = [
            {
                'path': ['list'],
                'action': FlatDataAction.iterable_items_replaced,
                'value': ['new1', 'new2'],
                'old_value': ['old1', 'old2'],
                't1_from_index': 0,
                't1_to_index': 2,
                't2_from_index': 0,
                't2_to_index': 2
            }
        ]
        result = Delta._from_flat_dicts(flat_dict_list)
        assert '_iterable_opcodes' in result

    def test_iterable_items_equal_opcode(self):
        """Test iterable_items_equal opcode action"""
        flat_dict_list = [
            {
                'path': ['list'],
                'action': FlatDataAction.iterable_items_equal,
                't1_from_index': 0,
                't1_to_index': 3,
                't2_from_index': 0,
                't2_to_index': 3
            }
        ]
        result = Delta._from_flat_dicts(flat_dict_list)
        assert '_iterable_opcodes' in result

    def test_new_path_when_equal_to_path(self):
        """Test that new_path is not set when it equals path"""
        flat_dict_list = [
            {
                'path': ['key'],
                'action': 'values_changed',
                'value': 2,
                'new_path': ['key']
            }
        ]
        result = Delta._from_flat_dicts(flat_dict_list)
        assert 'values_changed' in result
        assert "root['key']" in result['values_changed']
        # new_path should not be in result when it equals path
        assert 'new_path' not in result['values_changed']["root['key']"]

    def test_multiple_set_items_same_path(self):
        """Test adding multiple set items to the same path"""
        flat_dict_list = [
            {
                'path': ['my_set'],
                'action': FlatDataAction.set_item_added,
                'value': 'item1'
            },
            {
                'path': ['my_set'],
                'action': FlatDataAction.set_item_added,
                'value': 'item2'
            }
        ]
        result = Delta._from_flat_dicts(flat_dict_list)
        assert FlatDataAction.set_item_added in result
        assert "root['my_set']" in result[FlatDataAction.set_item_added]
        assert 'item1' in result[FlatDataAction.set_item_added]["root['my_set']"]
        assert 'item2' in result[FlatDataAction.set_item_added]["root['my_set']"]

    def test_multiple_iterable_items_at_indexes_same_path(self):
        """Test adding multiple iterable items at indexes to the same path"""
        flat_dict_list = [
            {
                'path': ['items', 0],
                'action': 'iterable_items_added_at_indexes',
                'value': 'first'
            },
            {
                'path': ['items', 2],
                'action': 'iterable_items_added_at_indexes',
                'value': 'third'
            }
        ]
        result = Delta._from_flat_dicts(flat_dict_list)
        assert 'iterable_items_added_at_indexes' in result
        # When action is already iterable_items_added_at_indexes, each has full path
        assert "root['items'][0]" in result['iterable_items_added_at_indexes']
        assert "root['items'][2]" in result['iterable_items_added_at_indexes']

    def test_multiple_opcodes_same_path(self):
        """Test multiple opcode actions on the same path"""
        flat_dict_list = [
            {
                'path': ['list'],
                'action': FlatDataAction.iterable_items_inserted,
                'value': ['a'],
                't1_from_index': 0,
                't1_to_index': 0,
                't2_from_index': 0,
                't2_to_index': 1
            },
            {
                'path': ['list'],
                'action': FlatDataAction.iterable_items_equal,
                't1_from_index': 1,
                't1_to_index': 2,
                't2_from_index': 1,
                't2_to_index': 2
            }
        ]
        result = Delta._from_flat_dicts(flat_dict_list)
        assert '_iterable_opcodes' in result
        assert "root['list']" in result['_iterable_opcodes']
        assert len(result['_iterable_opcodes']["root['list']"]) == 2

    def test_iterable_item_moved_with_new_path(self):
        """Test iterable_item_moved with new_path"""
        flat_dict_list = [
            {
                'path': ['list', 2],
                'action': FlatDataAction.iterable_item_moved,
                'value': 'item',
                'new_path': ['list', 5]
            }
        ]
        result = Delta._from_flat_dicts(flat_dict_list)
        assert FlatDataAction.iterable_item_moved in result
        assert "root['list'][2]" in result[FlatDataAction.iterable_item_moved]
        assert 'new_path' in result[FlatDataAction.iterable_item_moved]["root['list'][2]"]
