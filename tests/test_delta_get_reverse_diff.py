"""Test suite for Delta._get_reverse_diff method"""
import pytest
from deepdiff import DeepDiff, Delta
from deepdiff.helper import Opcode


class TestDeltaGetReverseDiff:
    """Test Delta._get_reverse_diff method"""

    def test_get_reverse_diff_raises_error_without_bidirectional(self):
        """Test that _get_reverse_diff raises ValueError when bidirectional=False"""
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, bidirectional=False)

        with pytest.raises(ValueError, match='Please recreate the delta with bidirectional=True'):
            delta._get_reverse_diff()

    def test_get_reverse_diff_simple_action_reversal(self):
        """Test that simple actions are reversed correctly"""
        # Test iterable_item_added -> iterable_item_removed
        diff_dict = {
            'iterable_item_added': {"root[2]": 3}
        }
        delta = Delta(diff_dict, bidirectional=True)
        r_diff = delta._get_reverse_diff()

        assert 'iterable_item_removed' in r_diff
        assert r_diff['iterable_item_removed'] == {"root[2]": 3}

    def test_get_reverse_diff_attribute_added(self):
        """Test that attribute_added is reversed to attribute_removed"""
        diff_dict = {
            'attribute_added': {"root.new_attr": 'value'}
        }
        delta = Delta(diff_dict, bidirectional=True)
        r_diff = delta._get_reverse_diff()

        assert 'attribute_removed' in r_diff
        assert r_diff['attribute_removed'] == {"root.new_attr": 'value'}

    def test_get_reverse_diff_set_item_added(self):
        """Test that set_item_added is reversed to set_item_removed"""
        diff_dict = {
            'set_item_added': {"root[3]": 3}
        }
        delta = Delta(diff_dict, bidirectional=True)
        r_diff = delta._get_reverse_diff()

        assert 'set_item_removed' in r_diff
        assert r_diff['set_item_removed'] == {"root[3]": 3}

    def test_get_reverse_diff_dictionary_item_added(self):
        """Test that dictionary_item_added is reversed to dictionary_item_removed"""
        diff_dict = {
            'dictionary_item_added': {"root['new_key']": 'new_value'}
        }
        delta = Delta(diff_dict, bidirectional=True)
        r_diff = delta._get_reverse_diff()

        assert 'dictionary_item_removed' in r_diff
        assert r_diff['dictionary_item_removed'] == {"root['new_key']": 'new_value'}

    def test_get_reverse_diff_type_changes(self):
        """Test that type_changes are reversed correctly"""
        diff_dict = {
            'type_changes': {
                "root['a']": {
                    'old_type': int,
                    'new_type': str,
                    'old_value': 1,
                    'new_value': '1'
                }
            }
        }
        delta = Delta(diff_dict, bidirectional=True)
        r_diff = delta._get_reverse_diff()

        assert 'type_changes' in r_diff
        assert "root['a']" in r_diff['type_changes']
        assert r_diff['type_changes']["root['a']"]['old_type'] == str
        assert r_diff['type_changes']["root['a']"]['new_type'] == int
        assert r_diff['type_changes']["root['a']"]['old_value'] == '1'
        assert r_diff['type_changes']["root['a']"]['new_value'] == 1

    def test_get_reverse_diff_type_changes_with_new_path(self):
        """Test that type_changes with new_path are reversed correctly"""
        diff_dict = {
            'type_changes': {
                "root['a']": {
                    'old_type': int,
                    'new_type': str,
                    'old_value': 1,
                    'new_value': '1',
                    'new_path': "root['b']"
                }
            }
        }
        delta = Delta(diff_dict, bidirectional=True)
        r_diff = delta._get_reverse_diff()

        assert 'type_changes' in r_diff
        # The reverse should use new_path as the key
        assert "root['b']" in r_diff['type_changes']
        assert r_diff['type_changes']["root['b']"]['old_type'] == str
        assert r_diff['type_changes']["root['b']"]['new_type'] == int

    def test_get_reverse_diff_type_changes_without_values(self):
        """Test that type_changes without old_value/new_value are handled correctly"""
        diff_dict = {
            'type_changes': {
                "root['a']": {
                    'old_type': int,
                    'new_type': str
                }
            }
        }
        delta = Delta(diff_dict, bidirectional=True)
        r_diff = delta._get_reverse_diff()

        assert 'type_changes' in r_diff
        assert "root['a']" in r_diff['type_changes']
        assert r_diff['type_changes']["root['a']"]['old_type'] == str
        assert r_diff['type_changes']["root['a']"]['new_type'] == int
        # Should not have old_value or new_value
        assert 'old_value' not in r_diff['type_changes']["root['a']"]
        assert 'new_value' not in r_diff['type_changes']["root['a']"]

    def test_get_reverse_diff_iterable_item_moved(self):
        """Test that iterable_item_moved is reversed correctly"""
        diff_dict = {
            'iterable_item_moved': {
                "root[1]": {
                    'new_path': "root[3]",
                    'value': 'item'
                }
            }
        }
        delta = Delta(diff_dict, bidirectional=True)
        r_diff = delta._get_reverse_diff()

        assert 'iterable_item_moved' in r_diff
        # The reverse should use new_path as the key
        assert "root[3]" in r_diff['iterable_item_moved']
        assert r_diff['iterable_item_moved']["root[3]"]['new_path'] == "root[1]"
        assert r_diff['iterable_item_moved']["root[3]"]['value'] == 'item'

    def test_get_reverse_diff_iterable_opcodes_insert(self):
        """Test that _iterable_opcodes with insert are reversed to delete"""
        opcode = Opcode(
            tag='insert',
            t1_from_index=2,
            t1_to_index=2,
            t2_from_index=2,
            t2_to_index=3,
            old_values=[],
            new_values=['new_item']
        )
        diff_dict = {
            '_iterable_opcodes': {
                "root": [opcode]
            }
        }
        delta = Delta(diff_dict, bidirectional=True)
        r_diff = delta._get_reverse_diff()

        assert '_iterable_opcodes' in r_diff
        assert "root" in r_diff['_iterable_opcodes']
        reversed_opcodes = r_diff['_iterable_opcodes']["root"]
        assert len(reversed_opcodes) == 1

        reversed_opcode = reversed_opcodes[0]
        assert reversed_opcode.tag == 'delete'
        assert reversed_opcode.t1_from_index == opcode.t2_from_index
        assert reversed_opcode.t1_to_index == opcode.t2_to_index
        assert reversed_opcode.t2_from_index == opcode.t1_from_index
        assert reversed_opcode.t2_to_index == opcode.t1_to_index
        assert reversed_opcode.new_values == opcode.old_values
        assert reversed_opcode.old_values == opcode.new_values

    def test_get_reverse_diff_iterable_opcodes_delete(self):
        """Test that _iterable_opcodes with delete are reversed to insert"""
        opcode = Opcode(
            tag='delete',
            t1_from_index=2,
            t1_to_index=3,
            t2_from_index=2,
            t2_to_index=2,
            old_values=['deleted_item'],
            new_values=[]
        )
        diff_dict = {
            '_iterable_opcodes': {
                "root": [opcode]
            }
        }
        delta = Delta(diff_dict, bidirectional=True)
        r_diff = delta._get_reverse_diff()

        assert '_iterable_opcodes' in r_diff
        assert "root" in r_diff['_iterable_opcodes']
        reversed_opcodes = r_diff['_iterable_opcodes']["root"]
        assert len(reversed_opcodes) == 1

        reversed_opcode = reversed_opcodes[0]
        assert reversed_opcode.tag == 'insert'

    def test_get_reverse_diff_iterable_opcodes_equal(self):
        """Test that _iterable_opcodes with equal remain equal"""
        opcode = Opcode(
            tag='equal',
            t1_from_index=0,
            t1_to_index=1,
            t2_from_index=0,
            t2_to_index=1,
            old_values=['item'],
            new_values=['item']
        )
        diff_dict = {
            '_iterable_opcodes': {
                "root": [opcode]
            }
        }
        delta = Delta(diff_dict, bidirectional=True)
        r_diff = delta._get_reverse_diff()

        assert '_iterable_opcodes' in r_diff
        reversed_opcodes = r_diff['_iterable_opcodes']["root"]
        assert len(reversed_opcodes) == 1

        reversed_opcode = reversed_opcodes[0]
        # Equal should remain equal
        assert reversed_opcode.tag == 'equal'

    def test_get_reverse_diff_iterable_opcodes_replace(self):
        """Test that _iterable_opcodes with replace remain replace"""
        opcode = Opcode(
            tag='replace',
            t1_from_index=1,
            t1_to_index=2,
            t2_from_index=1,
            t2_to_index=2,
            old_values=['old_item'],
            new_values=['new_item']
        )
        diff_dict = {
            '_iterable_opcodes': {
                "root": [opcode]
            }
        }
        delta = Delta(diff_dict, bidirectional=True)
        r_diff = delta._get_reverse_diff()

        assert '_iterable_opcodes' in r_diff
        reversed_opcodes = r_diff['_iterable_opcodes']["root"]
        assert len(reversed_opcodes) == 1

        reversed_opcode = reversed_opcodes[0]
        # Replace should remain replace but with swapped values and indices
        assert reversed_opcode.tag == 'replace'
        assert reversed_opcode.old_values == opcode.new_values
        assert reversed_opcode.new_values == opcode.old_values

    def test_get_reverse_diff_multiple_actions(self):
        """Test that multiple different actions are all reversed correctly"""
        diff_dict = {
            'values_changed': {
                "root['a']": {'old_value': 1, 'new_value': 2}
            },
            'iterable_item_added': {
                "root[2]": 3
            },
            'dictionary_item_removed': {
                "root['old_key']": 'old_value'
            }
        }
        delta = Delta(diff_dict, bidirectional=True)
        r_diff = delta._get_reverse_diff()

        # Check values_changed
        assert 'values_changed' in r_diff
        assert r_diff['values_changed']["root['a']"]['old_value'] == 2
        assert r_diff['values_changed']["root['a']"]['new_value'] == 1

        # Check iterable_item_added -> iterable_item_removed
        assert 'iterable_item_removed' in r_diff
        assert r_diff['iterable_item_removed'] == {"root[2]": 3}

        # Check dictionary_item_removed -> dictionary_item_added
        assert 'dictionary_item_added' in r_diff
        assert r_diff['dictionary_item_added'] == {"root['old_key']": 'old_value'}

    def test_get_reverse_diff_iterable_items_added_at_indexes(self):
        """Test that iterable_items_added_at_indexes is reversed correctly"""
        diff_dict = {
            'iterable_items_added_at_indexes': {
                "root[2]": 'value1',
                "root[5]": 'value2'
            }
        }
        delta = Delta(diff_dict, bidirectional=True)
        r_diff = delta._get_reverse_diff()

        assert 'iterable_items_removed_at_indexes' in r_diff
        assert r_diff['iterable_items_removed_at_indexes'] == diff_dict['iterable_items_added_at_indexes']

    def test_get_reverse_diff_multiple_opcodes(self):
        """Test that multiple opcodes in a single path are all reversed"""
        opcode1 = Opcode(
            tag='insert',
            t1_from_index=0,
            t1_to_index=0,
            t2_from_index=0,
            t2_to_index=1,
            old_values=[],
            new_values=['item1']
        )
        opcode2 = Opcode(
            tag='delete',
            t1_from_index=5,
            t1_to_index=6,
            t2_from_index=5,
            t2_to_index=5,
            old_values=['item2'],
            new_values=[]
        )
        diff_dict = {
            '_iterable_opcodes': {
                "root": [opcode1, opcode2]
            }
        }
        delta = Delta(diff_dict, bidirectional=True)
        r_diff = delta._get_reverse_diff()

        assert '_iterable_opcodes' in r_diff
        reversed_opcodes = r_diff['_iterable_opcodes']["root"]
        assert len(reversed_opcodes) == 2

        # First opcode should be reversed
        assert reversed_opcodes[0].tag == 'delete'
        # Second opcode should be reversed
        assert reversed_opcodes[1].tag == 'insert'
