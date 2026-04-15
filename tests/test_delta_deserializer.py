"""
Unit tests for Delta._deserializer (the wrapper created when the
deserializer callable does NOT have 'safe_to_import' in its parameters).
Covers deepdiff/delta.py lines 95-108.
"""
import json
import pytest

from deepdiff import DeepDiff
from deepdiff.delta import Delta
from deepdiff.helper import Opcode


class TestDeltaDeserializer:

    def test_custom_deserializer_without_safe_to_import_no_iterable_opcodes(self):
        """Covers lines 95-96, 108: wrapper is created and called; no _iterable_opcodes."""
        data = {"values_changed": {"root['a']": {"new_value": 2, "old_value": 1}}}
        serialized = json.dumps(data)

        def simple_deserializer(obj):
            return json.loads(obj)

        delta = Delta(diff=serialized, deserializer=simple_deserializer)
        assert delta.diff == data

    def test_custom_deserializer_without_safe_to_import_with_iterable_opcodes(self):
        """Covers lines 97-107: wrapper converts _iterable_opcodes dicts to Opcode objects."""
        op_code_dict = {
            "tag": "equal",
            "t1_from_index": 0,
            "t1_to_index": 1,
            "t2_from_index": 0,
            "t2_to_index": 1,
        }
        data = {
            "values_changed": {},
            "_iterable_opcodes": {
                "root['x']": [op_code_dict],
            },
        }
        serialized = json.dumps(data)

        def simple_deserializer(obj):
            return json.loads(obj)

        delta = Delta(diff=serialized, deserializer=simple_deserializer)
        opcodes = delta.diff["_iterable_opcodes"]["root['x']"]
        assert len(opcodes) == 1
        assert isinstance(opcodes[0], Opcode)
        assert opcodes[0].tag == "equal"
        assert opcodes[0].t1_from_index == 0
        assert opcodes[0].t2_to_index == 1

    def test_custom_deserializer_without_safe_to_import_multiple_paths(self):
        """Covers lines 99-106: multiple paths in _iterable_opcodes each with multiple opcodes."""
        op1 = {"tag": "equal", "t1_from_index": 0, "t1_to_index": 1, "t2_from_index": 0, "t2_to_index": 1}
        op2 = {"tag": "insert", "t1_from_index": 1, "t1_to_index": 1, "t2_from_index": 1, "t2_to_index": 2}
        data = {
            "_iterable_opcodes": {
                "root[0]": [op1],
                "root[1]": [op1, op2],
            }
        }
        serialized = json.dumps(data)

        def simple_deserializer(obj):
            return json.loads(obj)

        delta = Delta(diff=serialized, deserializer=simple_deserializer)
        assert len(delta.diff["_iterable_opcodes"]["root[0]"]) == 1
        assert len(delta.diff["_iterable_opcodes"]["root[1]"]) == 2
        assert isinstance(delta.diff["_iterable_opcodes"]["root[0]"][0], Opcode)
        assert isinstance(delta.diff["_iterable_opcodes"]["root[1]"][1], Opcode)
        assert delta.diff["_iterable_opcodes"]["root[1]"][1].tag == "insert"


class TestDeltaFileUnicodeError:

    def test_delta_file_unicode_decode_error_raises_value_error(self):
        """Covers lines 141-142: UnicodeDecodeError when reading delta_file raises ValueError."""
        import io

        class BadFile(io.RawIOBase):
            def read(self, size=-1):
                raise UnicodeDecodeError("utf-8", b"", 0, 1, "invalid byte")

        with pytest.raises(ValueError, match="binary mode"):
            Delta(delta_file=BadFile())
