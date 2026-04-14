"""Test suite for Delta._flatten_iterable_opcodes method"""
import pytest
from deepdiff import Delta
from deepdiff.helper import Opcode, FlatDeltaRow, OpcodeTag, FlatDataAction
from deepdiff.path import parse_path


class TestDeltaFlattenIterableOpcodes:
    """Test Delta._flatten_iterable_opcodes method"""

    def test_flatten_iterable_opcodes_with_insert_tag(self):
        """Test flattening iterable opcodes with insert tag"""
        # Create a Delta object with _iterable_opcodes
        opcodes = [
            Opcode(
                tag=OpcodeTag.insert,
                t1_from_index=0,
                t1_to_index=0,
                t2_from_index=0,
                t2_to_index=2,
                old_values=[],
                new_values=[1, 2]
            )
        ]
        diff = {'_iterable_opcodes': {"root[0]": opcodes}}
        delta = Delta(delta_diff=diff)

        # Call the method
        result = delta._flatten_iterable_opcodes(_parse_path=parse_path)

        # Verify result
        assert len(result) == 1
        assert isinstance(result[0], FlatDeltaRow)
        assert result[0].path == [0]
        assert result[0].action == FlatDataAction.iterable_items_inserted
        assert result[0].value == [1, 2]
        assert result[0].old_value == []
        assert result[0].t1_from_index == 0
        assert result[0].t1_to_index == 0
        assert result[0].t2_from_index == 0
        assert result[0].t2_to_index == 2

    def test_flatten_iterable_opcodes_with_delete_tag(self):
        """Test flattening iterable opcodes with delete tag"""
        opcodes = [
            Opcode(
                tag=OpcodeTag.delete,
                t1_from_index=0,
                t1_to_index=2,
                t2_from_index=0,
                t2_to_index=0,
                old_values=[3, 4],
                new_values=[]
            )
        ]
        diff = {'_iterable_opcodes': {"root['items']": opcodes}}
        delta = Delta(delta_diff=diff)

        result = delta._flatten_iterable_opcodes(_parse_path=parse_path)

        assert len(result) == 1
        assert result[0].action == FlatDataAction.iterable_items_deleted
        assert result[0].old_value == [3, 4]
        assert result[0].value == []

    def test_flatten_iterable_opcodes_with_replace_tag(self):
        """Test flattening iterable opcodes with replace tag"""
        opcodes = [
            Opcode(
                tag=OpcodeTag.replace,
                t1_from_index=1,
                t1_to_index=2,
                t2_from_index=1,
                t2_to_index=2,
                old_values=[5],
                new_values=[10]
            )
        ]
        diff = {'_iterable_opcodes': {"root['data'][0]": opcodes}}
        delta = Delta(delta_diff=diff)

        result = delta._flatten_iterable_opcodes(_parse_path=parse_path)

        assert len(result) == 1
        assert result[0].action == FlatDataAction.iterable_items_replaced
        assert result[0].old_value == [5]
        assert result[0].value == [10]

    def test_flatten_iterable_opcodes_with_equal_tag(self):
        """Test flattening iterable opcodes with equal tag"""
        opcodes = [
            Opcode(
                tag=OpcodeTag.equal,
                t1_from_index=0,
                t1_to_index=1,
                t2_from_index=0,
                t2_to_index=1,
                old_values=[7],
                new_values=[7]
            )
        ]
        diff = {'_iterable_opcodes': {"root": opcodes}}
        delta = Delta(delta_diff=diff)

        result = delta._flatten_iterable_opcodes(_parse_path=parse_path)

        assert len(result) == 1
        assert result[0].action == FlatDataAction.iterable_items_equal
        assert result[0].value == [7]
        assert result[0].old_value == [7]

    def test_flatten_iterable_opcodes_with_multiple_paths(self):
        """Test flattening iterable opcodes with multiple paths"""
        opcodes1 = [
            Opcode(
                tag=OpcodeTag.insert,
                t1_from_index=0,
                t1_to_index=0,
                t2_from_index=0,
                t2_to_index=1,
                old_values=[],
                new_values=[100]
            )
        ]
        opcodes2 = [
            Opcode(
                tag=OpcodeTag.delete,
                t1_from_index=0,
                t1_to_index=1,
                t2_from_index=0,
                t2_to_index=0,
                old_values=[200],
                new_values=[]
            )
        ]
        diff = {
            '_iterable_opcodes': {
                "root['list1']": opcodes1,
                "root['list2']": opcodes2
            }
        }
        delta = Delta(delta_diff=diff)

        result = delta._flatten_iterable_opcodes(_parse_path=parse_path)

        assert len(result) == 2

    def test_flatten_iterable_opcodes_with_multiple_opcodes_per_path(self):
        """Test flattening iterable opcodes with multiple opcodes for the same path"""
        opcodes = [
            Opcode(
                tag=OpcodeTag.insert,
                t1_from_index=0,
                t1_to_index=0,
                t2_from_index=0,
                t2_to_index=1,
                old_values=[],
                new_values=[1]
            ),
            Opcode(
                tag=OpcodeTag.delete,
                t1_from_index=1,
                t1_to_index=2,
                t2_from_index=1,
                t2_to_index=1,
                old_values=[2],
                new_values=[]
            ),
            Opcode(
                tag=OpcodeTag.replace,
                t1_from_index=3,
                t1_to_index=4,
                t2_from_index=2,
                t2_to_index=3,
                old_values=[3],
                new_values=[4]
            )
        ]
        diff = {'_iterable_opcodes': {"root['sequence']": opcodes}}
        delta = Delta(delta_diff=diff)

        result = delta._flatten_iterable_opcodes(_parse_path=parse_path)

        assert len(result) == 3
        assert result[0].action == FlatDataAction.iterable_items_inserted
        assert result[1].action == FlatDataAction.iterable_items_deleted
        assert result[2].action == FlatDataAction.iterable_items_replaced

    def test_flatten_iterable_opcodes_verifies_types(self):
        """Test that types are correctly captured in flattened rows"""
        opcodes = [
            Opcode(
                tag=OpcodeTag.replace,
                t1_from_index=0,
                t1_to_index=1,
                t2_from_index=0,
                t2_to_index=1,
                old_values=["string"],
                new_values=[42]
            )
        ]
        diff = {'_iterable_opcodes': {"root[0]": opcodes}}
        delta = Delta(delta_diff=diff)

        result = delta._flatten_iterable_opcodes(_parse_path=parse_path)

        assert len(result) == 1
        assert result[0].type == type([42])
        assert result[0].old_type == type(["string"])
        assert result[0].value == [42]
        assert result[0].old_value == ["string"]
