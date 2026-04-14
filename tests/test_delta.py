"""Test suite for Delta class"""
import pytest
import tempfile
import pickle
import json
from io import BytesIO
from deepdiff import DeepDiff, Delta
from deepdiff.delta import DeltaError, DeltaNumpyOperatorOverrideError
from deepdiff.helper import FlatDeltaRow


class TestDeltaInit:
    """Test Delta initialization"""

    def test_init_with_deepdiff_object(self):
        """Test initializing Delta with a DeepDiff object"""
        t1 = {"a": 1, "b": 2}
        t2 = {"a": 1, "b": 3}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        assert delta.diff is not None
        assert 'values_changed' in delta.diff

    def test_init_with_mapping(self):
        """Test initializing Delta with a dictionary mapping"""
        diff_dict = {'values_changed': {"root['b']": {'new_value': 3}}}
        delta = Delta(diff_dict)
        assert delta.diff == diff_dict

    def test_init_with_string(self):
        """Test initializing Delta with a serialized string"""
        t1 = {"a": 1, "b": 2}
        t2 = {"a": 1, "b": 3}
        diff = DeepDiff(t1, t2)
        delta1 = Delta(diff)
        serialized = delta1.dumps()
        delta2 = Delta(serialized)
        assert delta2.diff is not None

    def test_init_with_delta_path(self):
        """Test initializing Delta from a file path"""
        t1 = {"a": 1, "b": 2}
        t2 = {"a": 1, "b": 3}
        diff = DeepDiff(t1, t2)
        delta1 = Delta(diff)

        with tempfile.NamedTemporaryFile(mode='wb', delete=False, suffix='.pkl') as f:
            delta1.dump(f)
            temp_path = f.name

        try:
            delta2 = Delta(delta_path=temp_path)
            assert delta2.diff is not None
        finally:
            import os
            os.unlink(temp_path)

    def test_init_with_delta_file(self):
        """Test initializing Delta from a file object"""
        t1 = {"a": 1, "b": 2}
        t2 = {"a": 1, "b": 3}
        diff = DeepDiff(t1, t2)
        delta1 = Delta(diff)

        file_obj = BytesIO()
        delta1.dump(file_obj)
        file_obj.seek(0)

        delta2 = Delta(delta_file=file_obj)
        assert delta2.diff is not None

    def test_init_with_delta_diff(self):
        """Test initializing Delta with delta_diff parameter"""
        diff_dict = {'values_changed': {"root['b']": {'new_value': 3}}}
        delta = Delta(delta_diff=diff_dict)
        assert delta.diff == diff_dict

    def test_init_with_flat_dict_list(self):
        """Test initializing Delta from flat dict list"""
        flat_dict_list = [
            {
                'path': ['a'],
                'action': 'values_changed',
                'value': 2,
                'old_value': 1
            }
        ]
        delta = Delta(flat_dict_list=flat_dict_list)
        assert delta.diff is not None

    def test_init_with_flat_rows_list(self):
        """Test initializing Delta from flat rows list"""
        flat_row = FlatDeltaRow(
            path=['a'],
            action='values_changed',
            value=2,
            old_value=1,
            type=int,
            old_type=int,
            new_path=None,
            t1_from_index=None,
            t1_to_index=None,
            t2_from_index=None,
            t2_to_index=None
        )
        delta = Delta(flat_rows_list=[flat_row])
        assert delta.diff is not None

    def test_init_no_args_raises_error(self):
        """Test that initializing without arguments raises ValueError"""
        with pytest.raises(ValueError, match="At least one"):
            Delta()

    def test_init_with_bidirectional(self):
        """Test initializing with bidirectional=True sets always_include_values"""
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, bidirectional=True)
        assert delta.bidirectional is True
        assert delta.always_include_values is True

    def test_init_with_verify_symmetry_deprecated(self):
        """Test that verify_symmetry parameter works but is deprecated"""
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        # The deprecation warning is logged but not raised as a warning
        delta = Delta(diff, verify_symmetry=True)
        assert delta.bidirectional is True

    def test_init_with_mutate_false(self):
        """Test initializing with mutate=False"""
        diff_dict = {'values_changed': {"root['b']": {'new_value': 3}}}
        delta = Delta(diff_dict, mutate=False)
        assert delta.mutate is False

    def test_init_with_raise_errors(self):
        """Test initializing with raise_errors=True"""
        diff_dict = {'values_changed': {"root['b']": {'new_value': 3}}}
        delta = Delta(diff_dict, raise_errors=True)
        assert delta.raise_errors is True

    def test_init_with_force(self):
        """Test initializing with force=True"""
        diff_dict = {'values_changed': {"root['b']": {'new_value': 3}}}
        delta = Delta(diff_dict, force=True)
        assert delta.force is True

    def test_init_with_custom_deserializer(self):
        """Test initializing with custom deserializer"""
        def custom_deserializer(obj):
            return pickle.loads(obj)

        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta1 = Delta(diff)
        serialized = delta1.dumps()

        delta2 = Delta(serialized, deserializer=custom_deserializer)
        assert delta2.diff is not None


class TestDeltaRepr:
    """Test Delta __repr__ method"""

    def test_repr(self):
        """Test string representation of Delta"""
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        repr_str = repr(delta)
        assert repr_str.startswith("<Delta:")
        assert repr_str.endswith(">")


class TestDeltaReset:
    """Test Delta reset method"""

    def test_reset(self):
        """Test reset method clears post_process_paths_to_convert"""
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        delta.post_process_paths_to_convert['test'] = {'old_type': list, 'new_type': tuple}
        delta.reset()
        assert len(delta.post_process_paths_to_convert) == 0


class TestDeltaAdd:
    """Test Delta __add__ method (applying delta)"""

    def test_add_simple_value_change(self):
        """Test applying delta with simple value change"""
        t1 = {"a": 1, "b": 2}
        t2 = {"a": 1, "b": 3}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2

    def test_add_with_mutate_false(self):
        """Test that mutate=False doesn't modify original object"""
        t1 = {"a": 1, "b": 2}
        t2 = {"a": 1, "b": 3}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, mutate=False)
        original_id = id(t1)
        result = delta + t1
        assert result == t2
        assert t1 == {"a": 1, "b": 2}  # Original unchanged

    def test_add_with_mutate_true(self):
        """Test that mutate=True modifies original object"""
        t1 = {"a": 1, "b": 2}
        t2 = {"a": 1, "b": 3}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, mutate=True)
        result = delta + t1
        assert result == t2
        assert t1 == t2  # Original modified

    def test_add_dictionary_item_added(self):
        """Test applying delta with dictionary item added"""
        t1 = {"a": 1}
        t2 = {"a": 1, "b": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2

    def test_add_dictionary_item_removed(self):
        """Test applying delta with dictionary item removed"""
        t1 = {"a": 1, "b": 2}
        t2 = {"a": 1}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2

    def test_add_list_item_added(self):
        """Test applying delta with list item added"""
        t1 = [1, 2, 3]
        t2 = [1, 2, 3, 4]
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2

    def test_add_list_item_removed(self):
        """Test applying delta with list item removed"""
        t1 = [1, 2, 3, 4]
        t2 = [1, 2, 3]
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2

    def test_add_type_change(self):
        """Test applying delta with type change"""
        t1 = {"a": 1}
        t2 = {"a": "1"}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2

    def test_add_nested_changes(self):
        """Test applying delta with nested changes"""
        t1 = {"a": {"b": {"c": 1}}}
        t2 = {"a": {"b": {"c": 2}}}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2

    def test_add_with_attribute_added(self):
        """Test applying delta with attribute added to an object"""
        class Obj:
            def __init__(self):
                self.a = 1

        t1 = Obj()
        t2 = Obj()
        t2.b = 2

        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert hasattr(result, 'b')
        assert result.b == 2

    def test_add_with_attribute_removed(self):
        """Test applying delta with attribute removed from an object"""
        class Obj:
            def __init__(self):
                self.a = 1
                self.b = 2

        t1 = Obj()
        t2 = Obj()
        del t2.b

        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert not hasattr(result, 'b')

    def test_add_set_item_added(self):
        """Test applying delta with set item added"""
        t1 = {1, 2, 3}
        t2 = {1, 2, 3, 4}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2

    def test_add_set_item_removed(self):
        """Test applying delta with set item removed"""
        t1 = {1, 2, 3, 4}
        t2 = {1, 2, 3}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2


class TestDeltaRsub:
    """Test Delta __rsub__ method (reverse delta)"""

    def test_rsub_reverse_delta(self):
        """Test applying reverse delta"""
        t1 = {"a": 1, "b": 2}
        t2 = {"a": 1, "b": 3}
        diff = DeepDiff(t1, t2)
        # Need bidirectional delta to support reverse operation
        delta = Delta(diff, bidirectional=True)
        # Apply reverse: t2 - delta should give t1
        result = t2 - delta
        assert result == t1


class TestDeltaRaiseOrLog:
    """Test Delta _raise_or_log method"""

    def test_raise_or_log_with_raise_errors(self):
        """Test _raise_or_log raises when raise_errors=True"""
        diff_dict = {'values_changed': {"root['b']": {'new_value': 3}}}
        delta = Delta(diff_dict, raise_errors=True, log_errors=False)
        with pytest.raises(DeltaError):
            delta._raise_or_log("Test error")

    def test_raise_or_log_without_raise_errors(self):
        """Test _raise_or_log doesn't raise when raise_errors=False"""
        diff_dict = {'values_changed': {"root['b']": {'new_value': 3}}}
        delta = Delta(diff_dict, raise_errors=False, log_errors=True)
        # Should not raise
        delta._raise_or_log("Test error")


class TestDeltaVerifyChanges:
    """Test Delta _do_verify_changes method"""

    def test_do_verify_changes_with_mismatch(self):
        """Test _do_verify_changes with value mismatch"""
        diff_dict = {'values_changed': {"root['b']": {'new_value': 3, 'old_value': 2}}}
        delta = Delta(diff_dict, bidirectional=True, raise_errors=False, log_errors=True)
        delta._do_verify_changes("root['b']", 2, 999)
        # Should log error but not raise


class TestDeltaDumpMethods:
    """Test Delta dump, dumps, and to_dict methods"""

    def test_dumps(self):
        """Test dumps method returns serialized bytes"""
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        serialized = delta.dumps()
        assert isinstance(serialized, bytes)

    def test_dump_to_file(self):
        """Test dump method writes to file"""
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)

        with tempfile.NamedTemporaryFile(mode='wb', delete=False) as f:
            delta.dump(f)
            temp_path = f.name

        try:
            # Verify file has content
            with open(temp_path, 'rb') as f:
                content = f.read()
            assert len(content) > 0
        finally:
            import os
            os.unlink(temp_path)

    def test_to_dict(self):
        """Test to_dict method returns dictionary"""
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta.to_dict()
        assert isinstance(result, dict)
        assert 'values_changed' in result


class TestDeltaFlatConversion:
    """Test Delta flat dict/rows conversion methods"""

    def test_to_flat_dicts(self):
        """Test to_flat_dicts converts delta to flat dict list"""
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        flat_dicts = delta.to_flat_dicts()
        assert isinstance(flat_dicts, list)
        assert len(flat_dicts) > 0

    def test_from_flat_dicts_to_delta(self):
        """Test creating delta from flat dicts and applying it"""
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta1 = Delta(diff)
        flat_dicts = delta1.to_flat_dicts()

        delta2 = Delta(flat_dict_list=flat_dicts)
        result = delta2 + t1
        assert result["a"] == 2


class TestDeltaComplexScenarios:
    """Test Delta with complex scenarios"""

    def test_tuple_modification(self):
        """Test modifying a tuple (should convert to list and back)"""
        t1 = {"a": (1, 2, 3)}
        t2 = {"a": (1, 5, 3)}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2
        assert isinstance(result["a"], tuple)

    def test_nested_list_changes(self):
        """Test nested list changes"""
        t1 = {"a": [1, 2, [3, 4]]}
        t2 = {"a": [1, 2, [3, 5]]}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2

    def test_force_mode_creates_missing_paths(self):
        """Test that force=True creates missing paths"""
        diff_dict = {
            'values_changed': {
                "root['a']['b']['c']": {'new_value': 10}
            }
        }
        delta = Delta(diff_dict, force=True, raise_errors=False)
        t1 = {}
        result = delta + t1
        # With force=True, it should create the nested structure
        assert 'a' in result

    def test_empty_delta(self):
        """Test applying an empty delta"""
        t1 = {"a": 1}
        diff = DeepDiff(t1, t1)
        delta = Delta(diff)
        result = delta + t1
        assert result == t1

    def test_multiple_operations_in_delta(self):
        """Test delta with multiple different operations"""
        t1 = {"a": 1, "b": [1, 2], "c": 3}
        t2 = {"a": 2, "b": [1, 2, 3], "d": 4}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2


class TestDeltaErrorHandling:
    """Test Delta error handling"""

    def test_invalid_path_without_force(self):
        """Test that invalid paths are handled gracefully without force"""
        diff_dict = {
            'values_changed': {
                "root['nonexistent']['path']": {'new_value': 10}
            }
        }
        delta = Delta(diff_dict, force=False, raise_errors=False, log_errors=True)
        t1 = {"a": 1}
        result = delta + t1
        # Should log error but not crash
        assert result == {"a": 1}

    @pytest.mark.skip(reason="Binary mode check is difficult to test with file objects")
    def test_file_not_binary_mode_error(self):
        """Test error when file is not opened in binary mode"""
        # This test is skipped because the error only occurs when
        # trying to read binary data from a text mode file,
        # which is difficult to simulate in a unit test
        pass


class TestDeltaSpecialTypes:
    """Test Delta with special Python types"""

    def test_frozenset_changes(self):
        """Test delta with frozenset changes"""
        t1 = {"a": frozenset([1, 2, 3])}
        t2 = {"a": frozenset([1, 2, 4])}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2

    def test_named_tuple_changes(self):
        """Test delta with named tuple changes"""
        from collections import namedtuple
        Point = namedtuple('Point', ['x', 'y'])

        t1 = {"p": Point(1, 2)}
        t2 = {"p": Point(1, 3)}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result["p"].y == 3

    def test_ignore_order_changes(self):
        """Test delta with ignore_order changes"""
        t1 = {"items": [1, 2, 3]}
        t2 = {"items": [1, 2, 3, 4]}
        # Need report_repetition=True for ignore_order with delta
        diff = DeepDiff(t1, t2, ignore_order=True, report_repetition=True)
        delta = Delta(diff)
        result = delta + t1
        # With ignore_order, the delta should still apply
        assert 4 in result["items"]


class TestDeltaBidirectional:
    """Test Delta bidirectional functionality"""

    def test_bidirectional_forward_and_reverse(self):
        """Test bidirectional delta can go forward and reverse"""
        t1 = {"a": 1, "b": 2}
        t2 = {"a": 2, "b": 3}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, bidirectional=True)

        # Forward: t1 + delta = t2
        result_forward = delta + t1
        assert result_forward == t2

        # Reverse: t2 - delta = t1
        result_reverse = t2 - delta
        assert result_reverse == t1

    def test_bidirectional_always_includes_values(self):
        """Test bidirectional sets always_include_values"""
        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, bidirectional=True)
        assert delta.always_include_values is True


class TestDeltaFillParameter:
    """Test Delta fill parameter"""

    def test_fill_with_constant(self):
        """Test fill parameter with constant value"""
        diff_dict = {
            'iterable_item_added': {
                "root[5]": 10
            }
        }
        delta = Delta(diff_dict, fill=0, force=True, raise_errors=False)
        t1 = [1, 2]
        result = delta + t1
        # Should fill gaps with 0
        assert len(result) >= 3

    def test_fill_with_callable(self):
        """Test fill parameter with callable"""
        def filler(obj, value, path):
            return None

        diff_dict = {
            'iterable_item_added': {
                "root[5]": 10
            }
        }
        delta = Delta(diff_dict, fill=filler, force=True, raise_errors=False)
        t1 = [1, 2]
        result = delta + t1
        assert len(result) >= 3


class TestDeltaCustomSerializer:
    """Test Delta with custom serializer"""

    def test_custom_serializer(self):
        """Test Delta with custom serializer"""
        def custom_serializer(obj):
            return pickle.dumps(obj)

        t1 = {"a": 1}
        t2 = {"a": 2}
        diff = DeepDiff(t1, t2)
        delta = Delta(diff, serializer=custom_serializer)
        serialized = delta.dumps()
        assert isinstance(serialized, bytes)


class TestDeltaListIndexOperations:
    """Test Delta list index operations"""

    def test_list_insert_at_beginning(self):
        """Test inserting item at beginning of list"""
        t1 = [2, 3]
        t2 = [1, 2, 3]
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2

    def test_list_insert_at_end(self):
        """Test inserting item at end of list"""
        t1 = [1, 2]
        t2 = [1, 2, 3]
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2

    def test_list_insert_in_middle(self):
        """Test inserting item in middle of list"""
        t1 = [1, 3]
        t2 = [1, 2, 3]
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2

    def test_list_remove_from_beginning(self):
        """Test removing item from beginning of list"""
        t1 = [1, 2, 3]
        t2 = [2, 3]
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2

    def test_list_remove_from_end(self):
        """Test removing item from end of list"""
        t1 = [1, 2, 3]
        t2 = [1, 2]
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2

    def test_list_remove_from_middle(self):
        """Test removing item from middle of list"""
        t1 = [1, 2, 3]
        t2 = [1, 3]
        diff = DeepDiff(t1, t2)
        delta = Delta(diff)
        result = delta + t1
        assert result == t2
