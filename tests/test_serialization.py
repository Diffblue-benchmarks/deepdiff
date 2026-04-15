import io
import os
import json
import pickle
import decimal
import fractions
import datetime
import uuid
import pytest

from deepdiff import DeepDiff
from deepdiff.serialization import (
    _SafeConstructor,
    _RestrictedUnpickler,
    _RestrictedPickler,
    _get_pretty_form_text,
    pretty_print_diff,
    pickle_dump,
    pickle_load,
    load_path_content,
    save_content_to_path,
    _save_content,
    _serialize_decimal,
    _serialize_fraction,
    _serialize_tuple,
    _serialize_bytes,
    json_convertor_default,
    JSONDecoder,
    json_dumps,
    _convert_oversized_ints,
    SAFE_TO_IMPORT,
    ForbiddenModule,
    ModuleNotFoundError,
    UnsupportedFormatErr,
    NONE_TYPE,
    _MAX_ALLOC_SIZE,
)


class TestSerializeDecimal:
    def test_integer_decimal(self):
        assert _serialize_decimal(decimal.Decimal('5')) == 5

    def test_float_decimal(self):
        result = _serialize_decimal(decimal.Decimal('5.5'))
        assert result == 5.5


class TestSerializeFraction:
    def test_whole_fraction(self):
        assert _serialize_fraction(fractions.Fraction(4, 2)) == 2

    def test_float_fraction(self):
        result = _serialize_fraction(fractions.Fraction(1, 3))
        assert abs(result - 1/3) < 1e-10


class TestSerializeTuple:
    def test_regular_tuple(self):
        t = (1, 2, 3)
        assert _serialize_tuple(t) == t

    def test_namedtuple(self):
        from collections import namedtuple
        Point = namedtuple('Point', ['x', 'y'])
        p = Point(1, 2)
        result = _serialize_tuple(p)
        assert result == {'x': 1, 'y': 2}


class TestSerializeBytes:
    def test_utf8_bytes(self):
        assert _serialize_bytes(b'hello') == 'hello'

    def test_binary_bytes(self):
        data = bytes([0xFF, 0xFE, 0x00, 0x01])
        result = _serialize_bytes(data)
        import base64
        assert result == base64.b64encode(data).decode('ascii')


class TestSafeConstructor:
    def test_init(self):
        sc = _SafeConstructor(bytes)
        assert sc._wrapped is bytes

    def test_call_normal_size(self):
        sc = _SafeConstructor(bytes)
        result = sc(3)
        assert result == bytes(3)

    def test_call_exceeds_max_size(self):
        sc = _SafeConstructor(bytes)
        with pytest.raises(pickle.UnpicklingError, match='exceeds the maximum allowed size'):
            sc(_MAX_ALLOC_SIZE + 1)

    def test_call_with_kwargs(self):
        sc = _SafeConstructor(dict)
        result = sc()
        assert result == {}


class TestRestrictedUnpickler:
    def test_init_no_safe_to_import(self):
        data = pickle_dump({'key': 'value'})
        file_obj = io.BytesIO(data)
        up = _RestrictedUnpickler(file_obj)
        assert up.safe_to_import == SAFE_TO_IMPORT

    def test_init_with_string_safe_to_import(self):
        data = pickle_dump({'key': 'value'})
        file_obj = io.BytesIO(data)
        up = _RestrictedUnpickler(file_obj, safe_to_import='mymodule.MyClass')
        assert 'mymodule.MyClass' in up.safe_to_import
        assert SAFE_TO_IMPORT.issubset(up.safe_to_import)

    def test_init_with_set_safe_to_import(self):
        data = pickle_dump({'key': 'value'})
        file_obj = io.BytesIO(data)
        up = _RestrictedUnpickler(file_obj, safe_to_import={'mymodule.MyClass'})
        assert 'mymodule.MyClass' in up.safe_to_import

    def test_init_with_list_safe_to_import(self):
        data = pickle_dump({'key': 'value'})
        file_obj = io.BytesIO(data)
        up = _RestrictedUnpickler(file_obj, safe_to_import=['mymodule.MyClass'])
        assert 'mymodule.MyClass' in up.safe_to_import

    def test_find_class_allowed(self):
        data = pickle_dump(decimal.Decimal('1.5'))
        result = pickle_load(content=data)
        assert result == decimal.Decimal('1.5')

    def test_find_class_forbidden(self):
        # Create a pickle payload that uses os.system
        import pickle as _pickle
        buf = io.BytesIO()
        _pickle.dump({'x': 1}, buf, protocol=2)
        # Manually craft forbidden class attempt
        data = pickle_dump({'key': 'value'})
        file_obj = io.BytesIO(data)
        up = _RestrictedUnpickler(file_obj)
        with pytest.raises(ForbiddenModule):
            up.find_class('os', 'system')

    def test_find_class_module_not_found(self):
        data = pickle_dump({'key': 'value'})
        file_obj = io.BytesIO(data)
        up = _RestrictedUnpickler(file_obj, safe_to_import={'notloaded.SomeClass'})
        with pytest.raises(ModuleNotFoundError):
            up.find_class('notloaded', 'SomeClass')

    def test_find_class_size_sensitive(self):
        # bytes and bytearray should be wrapped in _SafeConstructor
        data = pickle_dump(b'hello')
        file_obj = io.BytesIO(data)
        up = _RestrictedUnpickler(file_obj)
        result = up.find_class('builtins', 'bytes')
        assert isinstance(result, _SafeConstructor)

    def test_persistent_load_nonetype(self):
        data = pickle_dump({'key': 'value'})
        file_obj = io.BytesIO(data)
        up = _RestrictedUnpickler(file_obj)
        result = up.persistent_load("<<NoneType>>")
        assert result is type(None)


class TestRestrictedPickler:
    def test_persistent_id_nonetype(self):
        buf = io.BytesIO()
        p = _RestrictedPickler(buf)
        result = p.persistent_id(NONE_TYPE)
        assert result == "<<NoneType>>"

    def test_persistent_id_other(self):
        buf = io.BytesIO()
        p = _RestrictedPickler(buf)
        result = p.persistent_id(int)
        assert result is None


class TestPickleDump:
    def test_dump_returns_bytes(self):
        result = pickle_dump({'a': 1, 'b': 2})
        assert isinstance(result, bytes)

    def test_dump_to_file_obj(self):
        file_obj = io.BytesIO()
        result = pickle_dump({'a': 1}, file_obj=file_obj)
        assert result is None
        assert len(file_obj.getvalue()) > 0

    def test_dump_and_load_roundtrip(self):
        obj = {'key': [1, 2, 3], 'nested': {'a': 'b'}}
        data = pickle_dump(obj)
        loaded = pickle_load(content=data)
        assert loaded == obj


class TestPickleLoad:
    def test_load_bytes(self):
        data = pickle_dump([1, 2, 3])
        result = pickle_load(content=data)
        assert result == [1, 2, 3]

    def test_load_string_content(self):
        # Test that pickle_load accepts content=None with file_obj
        data = pickle_dump({'x': 1})
        file_obj = io.BytesIO(data)
        result = pickle_load(file_obj=file_obj)
        assert result == {'x': 1}

    def test_load_no_content_or_file_raises(self):
        with pytest.raises(ValueError, match='Please either pass the content or the file_obj'):
            pickle_load()

    def test_load_from_file_obj(self):
        data = pickle_dump({'test': 'value'})
        file_obj = io.BytesIO(data)
        result = pickle_load(file_obj=file_obj)
        assert result == {'test': 'value'}

    def test_load_with_safe_to_import(self):
        data = pickle_dump(decimal.Decimal('1.5'))
        result = pickle_load(content=data, safe_to_import={'decimal.Decimal'})
        assert result == decimal.Decimal('1.5')

    def test_load_forbidden_module_raises(self):
        # Craft a pickle payload that references a forbidden module
        import pickletools
        # Use a simple approach: create a valid pickle that tries to import os.system
        # by using the __reduce__ approach
        class EvilObj:
            def __reduce__(self):
                return (os.system, ('echo hi',))
        import os
        buf = io.BytesIO()
        p = pickle.Pickler(buf)
        p.dump({'key': 1})  # safe content
        buf.seek(0)
        # Instead, test directly via find_class
        data = pickle_dump({'key': 'value'})
        file_obj = io.BytesIO(data)
        up = _RestrictedUnpickler(file_obj)
        with pytest.raises(ForbiddenModule):
            up.find_class('os', 'system')

    def test_load_none_type_roundtrip(self):
        # NoneType is special - uses persistent_id
        data = pickle_dump(NONE_TYPE)
        result = pickle_load(content=data)
        assert result is NONE_TYPE


class TestGetPrettyFormText:
    def test_default_verbose_level(self):
        texts = _get_pretty_form_text(1)
        assert 'type_changes' in texts
        assert 'values_changed' in texts

    def test_verbose_level_2(self):
        texts = _get_pretty_form_text(2)
        assert '{val_t2}' in texts['dictionary_item_added']
        assert '{val_t1}' in texts['dictionary_item_removed']


class TestPrettyPrintDiff:
    def test_values_changed(self):
        diff = DeepDiff(1, 2)
        result = diff.pretty()
        assert 'Value of root changed from 1 to 2.' in result

    def test_type_changes(self):
        diff = DeepDiff(1, '1')
        result = diff.pretty()
        assert 'Type of root changed' in result

    def test_set_item_added(self):
        diff = DeepDiff({1, 2}, {1, 2, 3})
        result = diff.pretty()
        assert 'added to set' in result

    def test_prefix_callable(self):
        diff = DeepDiff(1, 2)
        result = diff.pretty(prefix=lambda diff: '[PREFIX] ')
        assert '[PREFIX] ' in result

    def test_prefix_string(self):
        diff = DeepDiff(1, 2)
        result = diff.pretty(prefix='>>> ')
        assert '>>> Value of root' in result


class TestLoadPathContent:
    def test_load_json(self, tmp_path):
        data = {'key': 'value', 'num': 42}
        p = tmp_path / 'test.json'
        p.write_text(json.dumps(data))
        result = load_path_content(str(p))
        assert result == data

    def test_load_json_explicit_type(self, tmp_path):
        data = {'key': 'value'}
        p = tmp_path / 'test.txt'
        p.write_text(json.dumps(data))
        result = load_path_content(str(p), file_type='json')
        assert result == data

    def test_load_pickle(self, tmp_path):
        obj = {'key': [1, 2, 3]}
        data = pickle_dump(obj)
        p = tmp_path / 'test.pickle'
        p.write_bytes(data)
        result = load_path_content(str(p))
        assert result == obj

    def test_load_csv(self, tmp_path):
        content = "name,age\nAlice,30\nBob,25\n"
        p = tmp_path / 'test.csv'
        p.write_text(content)
        result = load_path_content(str(p))
        assert len(result) == 2
        assert result[0]['name'] == 'Alice'

    def test_load_unsupported_format(self, tmp_path):
        p = tmp_path / 'test.xyz'
        p.write_text('some content')
        with pytest.raises(UnsupportedFormatErr):
            load_path_content(str(p))

    def test_load_yaml(self, tmp_path):
        pytest.importorskip('yaml')
        data = {'key': 'value', 'num': 42}
        import yaml
        p = tmp_path / 'test.yaml'
        p.write_text(yaml.dump(data))
        result = load_path_content(str(p))
        assert result == data

    def test_load_yaml_with_mock(self, tmp_path, mocker):
        import sys
        import types

        mock_yaml = mocker.MagicMock()
        data = {'key': 'value', 'num': 42}
        mock_yaml.safe_load.return_value = data
        mocker.patch.dict(sys.modules, {'yaml': mock_yaml})

        p = tmp_path / 'test_mock.yaml'
        p.write_text('key: value\nnum: 42\n')
        result = load_path_content(str(p))
        assert result == data
        mock_yaml.safe_load.assert_called_once()

    def test_load_yml_extension_with_mock(self, tmp_path, mocker):
        import sys

        mock_yaml = mocker.MagicMock()
        data = {'foo': 'bar'}
        mock_yaml.safe_load.return_value = data
        mocker.patch.dict(sys.modules, {'yaml': mock_yaml})

        p = tmp_path / 'test_mock.yml'
        p.write_text('foo: bar\n')
        result = load_path_content(str(p))
        assert result == data

    def test_load_toml_with_mock(self, tmp_path, mocker):
        import sys

        mock_tomli = mocker.MagicMock()
        data = {'key': 'value', 'num': 42}
        mock_tomli.load.return_value = data
        patch = {'tomli': mock_tomli}
        if sys.version_info >= (3, 11):
            patch['tomllib'] = mock_tomli
        mocker.patch.dict(sys.modules, patch)

        p = tmp_path / 'test_mock.toml'
        p.write_bytes(b'key = "value"\nnum = 42\n')
        result = load_path_content(str(p))
        assert result == data
        mock_tomli.load.assert_called_once()

    def test_load_csv_with_clevercsv(self, tmp_path, mocker):
        import sys

        mock_clevercsv = mocker.MagicMock()
        mock_clevercsv.read_dicts.return_value = [{'name': 'Alice', 'age': '30'}]
        mocker.patch.dict(sys.modules, {'clevercsv': mock_clevercsv})

        p = tmp_path / 'test_clever.csv'
        p.write_text('name,age\nAlice,30\n')
        result = load_path_content(str(p))
        assert result[0]['name'] == 'Alice'
        mock_clevercsv.read_dicts.assert_called_once_with(str(p))

    def test_load_tsv(self, tmp_path):
        content = "name\tage\nAlice\t30\nBob\t25\n"
        p = tmp_path / 'test.tsv'
        p.write_text(content)
        result = load_path_content(str(p))
        assert len(result) == 2


class TestSaveContentToPath:
    def test_save_json(self, tmp_path):
        data = {'key': 'value'}
        p = tmp_path / 'test.json'
        p.write_text(json.dumps({'old': 'data'}))
        save_content_to_path(data, str(p), file_type='json', keep_backup=False)
        assert json.loads(p.read_text()) == data
        assert not (tmp_path / 'test.json.bak').exists()

    def test_save_json_keep_backup(self, tmp_path):
        old_data = {'old': 'data'}
        new_data = {'new': 'data'}
        p = tmp_path / 'test.json'
        p.write_text(json.dumps(old_data))
        save_content_to_path(new_data, str(p), file_type='json', keep_backup=True)
        assert json.loads(p.read_text()) == new_data
        bak = tmp_path / 'test.json.bak'
        assert bak.exists()
        assert json.loads(bak.read_text()) == old_data

    def test_save_pickle(self, tmp_path):
        obj = {'key': [1, 2, 3]}
        p = tmp_path / 'test.pickle'
        # Need existing file for rename
        p.write_bytes(pickle_dump({'old': 'data'}))
        save_content_to_path(obj, str(p), file_type='pickle', keep_backup=False)
        result = load_path_content(str(p))
        assert result == obj

    def test_save_restores_on_error(self, tmp_path):
        old_data = {'old': 'data'}
        p = tmp_path / 'test.json'
        p.write_text(json.dumps(old_data))
        with pytest.raises(Exception):
            # Passing unsupported file_type to trigger error
            save_content_to_path({'new': 'data'}, str(p), file_type='xyz')
        # File should be restored
        assert json.loads(p.read_text()) == old_data


class TestSaveContent:
    def test_save_json(self, tmp_path):
        data = {'key': 'value'}
        p = tmp_path / 'test.json'
        _save_content(data, str(p), file_type='json')
        assert json.loads(p.read_text()) == data

    def test_save_pickle(self, tmp_path):
        obj = [1, 2, 3]
        p = tmp_path / 'test.pickle'
        _save_content(obj, str(p), file_type='pickle')
        result = load_path_content(str(p))
        assert result == obj

    def test_save_csv(self, tmp_path):
        data = [{'name': 'Alice', 'age': 30}, {'name': 'Bob', 'age': 25}]
        p = tmp_path / 'test.csv'
        _save_content(data, str(p), file_type='csv')
        result = load_path_content(str(p))
        assert len(result) == 2

    def test_save_yaml(self, tmp_path):
        pytest.importorskip('yaml')
        data = {'key': 'value'}
        p = tmp_path / 'test.yaml'
        _save_content(data, str(p), file_type='yaml')
        result = load_path_content(str(p))
        assert result == data

    def test_save_unsupported(self, tmp_path):
        p = tmp_path / 'test.xyz'
        with pytest.raises(UnsupportedFormatErr):
            _save_content({'key': 'value'}, str(p), file_type='xyz')

    def test_save_toml(self, tmp_path):
        import sys
        if 'tomli_w' not in sys.modules:
            pytest.importorskip('tomli_w')
        data = {'key': 'value', 'number': 42}
        p = tmp_path / 'test.toml'
        _save_content(data, str(p), file_type='toml')
        assert p.exists()
        result = load_path_content(str(p))
        assert result == data

    def test_save_toml_branch(self, tmp_path):
        import tomli_w as _tomli_w
        data = {'name': 'test', 'enabled': True}
        p = tmp_path / 'test2.toml'
        result = _save_content(data, str(p), file_type='toml')
        assert p.exists()

    def test_save_yaml_mocked(self, tmp_path, mocker):
        import sys
        import io

        written_content = []

        mock_yaml = mocker.MagicMock()

        def fake_safe_dump(content, stream):
            text = 'key: value\n'
            stream.write(text)
            written_content.append(text)

        mock_yaml.safe_dump.side_effect = fake_safe_dump
        mocker.patch.dict(sys.modules, {'yaml': mock_yaml})

        data = {'key': 'value'}
        p = tmp_path / 'test_mock.yaml'
        _save_content(data, str(p), file_type='yaml')
        assert p.exists()
        mock_yaml.safe_dump.assert_called_once()

    def test_save_yml_variant_mocked(self, tmp_path, mocker):
        import sys

        mock_yaml = mocker.MagicMock()

        def fake_safe_dump(content, stream):
            stream.write('key: value\n')

        mock_yaml.safe_dump.side_effect = fake_safe_dump
        mocker.patch.dict(sys.modules, {'yaml': mock_yaml})

        data = {'key': 'value'}
        p = tmp_path / 'test_mock.yml'
        _save_content(data, str(p), file_type='yml')
        assert p.exists()
        mock_yaml.safe_dump.assert_called_once()

    def test_save_csv_with_clevercsv(self, tmp_path, mocker):
        import sys
        import csv

        mock_clevercsv = mocker.MagicMock()
        mock_clevercsv.DictWriter = csv.DictWriter
        mocker.patch.dict(sys.modules, {'clevercsv': mock_clevercsv})

        data = [{'name': 'Alice', 'age': '30'}, {'name': 'Bob', 'age': '25'}]
        p = tmp_path / 'test_clever.csv'
        _save_content(data, str(p), file_type='csv')
        assert p.exists()
        content = p.read_text()
        assert 'Alice' in content


class TestJsonConvertorDefault:
    def test_decimal(self):
        convertor = json_convertor_default()
        result = convertor(decimal.Decimal('5'))
        assert result == 5

    def test_fraction(self):
        convertor = json_convertor_default()
        result = convertor(fractions.Fraction(1, 2))
        assert result == 0.5

    def test_set(self):
        convertor = json_convertor_default()
        result = convertor({1, 2, 3})
        assert set(result) == {1, 2, 3}

    def test_bytes(self):
        convertor = json_convertor_default()
        result = convertor(b'hello')
        assert result == 'hello'

    def test_datetime(self):
        convertor = json_convertor_default()
        dt = datetime.datetime(2023, 1, 1, 12, 0, 0)
        result = convertor(dt)
        assert result == dt.isoformat()

    def test_uuid(self):
        convertor = json_convertor_default()
        u = uuid.UUID('12345678-1234-5678-1234-567812345678')
        result = convertor(u)
        assert result == str(u)

    def test_type(self):
        convertor = json_convertor_default()
        result = convertor(int)
        assert result == 'int'

    def test_custom_default_mapping(self):
        class MyObj:
            pass
        convertor = json_convertor_default(default_mapping={MyObj: lambda x: 'custom'})
        result = convertor(MyObj())
        assert result == 'custom'

    def test_list_reverseiterator(self):
        convertor = json_convertor_default()
        lst = [1, 2, 3]
        rev = reversed(lst)
        result = convertor(rev)
        assert result == [3, 2, 1]

    def test_object_with_public_dict(self):
        class MyObj:
            def __init__(self):
                self.x = 1
                self.y = 2
                self._private = 3
        convertor = json_convertor_default()
        result = convertor(MyObj())
        assert result == {'x': 1, 'y': 2}

    def test_object_with_properties(self):
        class MyObj:
            @property
            def value(self):
                return 42
        convertor = json_convertor_default()
        result = convertor(MyObj())
        assert 'value' in result
        assert result['value'] == 42

    def test_unserializable_raises_type_error(self):
        class Unserializable:
            __slots__ = ()
        convertor = json_convertor_default()
        with pytest.raises(TypeError, match="Don't know how to JSON-serialize"):
            convertor(Unserializable())


class TestJSONDecoder:
    def test_init(self):
        decoder = JSONDecoder()
        assert decoder is not None

    def test_object_hook_with_type_changes(self):
        decoder = JSONDecoder()
        obj = {'old_type': 'int', 'new_type': 'str', 'old_value': 1, 'new_value': '1'}
        result = decoder.object_hook(obj)
        assert result['old_type'] is int
        assert result['new_type'] is str

    def test_object_hook_without_type_changes(self):
        decoder = JSONDecoder()
        obj = {'key': 'value'}
        result = decoder.object_hook(obj)
        assert result == {'key': 'value'}

    def test_object_hook_unknown_type_str(self):
        decoder = JSONDecoder()
        obj = {'old_type': 'UnknownType', 'new_type': 'int'}
        result = decoder.object_hook(obj)
        assert result['old_type'] == 'UnknownType'


class TestConvertOversizedInts:
    def test_normal_int_unchanged(self):
        assert _convert_oversized_ints(42) == 42

    def test_bool_unchanged(self):
        assert _convert_oversized_ints(True) is True
        assert _convert_oversized_ints(False) is False

    def test_oversized_int_to_string(self):
        big = 9223372036854775808  # INT64_MAX + 1
        result = _convert_oversized_ints(big)
        assert result == str(big)

    def test_negative_oversized_int_to_string(self):
        small = -9223372036854775809  # INT64_MIN - 1
        result = _convert_oversized_ints(small)
        assert result == str(small)

    def test_dict_with_oversized_int(self):
        big = 9223372036854775808
        result = _convert_oversized_ints({'key': big})
        assert result == {'key': str(big)}

    def test_list_with_oversized_int(self):
        big = 9223372036854775808
        result = _convert_oversized_ints([1, big, 3])
        assert result == [1, str(big), 3]

    def test_nested_structure(self):
        big = 9223372036854775808
        result = _convert_oversized_ints({'nested': [big, 1]})
        assert result == {'nested': [str(big), 1]}

    def test_namedtuple_with_oversized_int(self):
        from collections import namedtuple
        Point = namedtuple('Point', ['x', 'y'])
        big = 9223372036854775808
        p = Point(1, big)
        result = _convert_oversized_ints(p)
        assert result.x == 1
        assert result.y == str(big)

    def test_string_unchanged(self):
        assert _convert_oversized_ints('hello') == 'hello'


class TestJsonDumps:
    def test_basic_dict(self):
        result = json_dumps({'key': 'value'})
        assert isinstance(result, str)
        assert json.loads(result) == {'key': 'value'}

    def test_with_decimal(self):
        result = json_dumps({'val': decimal.Decimal('3.14')})
        loaded = json.loads(result)
        assert abs(loaded['val'] - 3.14) < 0.01

    def test_return_bytes(self):
        result = json_dumps({'key': 'value'}, return_bytes=True)
        assert isinstance(result, bytes)

    def test_force_builtin_json(self):
        result = json_dumps({'key': 'value'}, force_use_builtin_json=True)
        assert isinstance(result, str)
        assert json.loads(result) == {'key': 'value'}

    def test_force_builtin_return_bytes(self):
        result = json_dumps({'key': 'value'}, force_use_builtin_json=True, return_bytes=True)
        assert isinstance(result, bytes)

    def test_with_datetime(self):
        dt = datetime.datetime(2023, 1, 1, 12, 0, 0)
        result = json_dumps({'dt': dt})
        loaded = json.loads(result)
        assert loaded['dt'] == dt.isoformat()

    def test_oversized_int(self):
        big = 9223372036854775808
        # builtin json handles large ints natively as numbers
        result = json_dumps({'val': big}, force_use_builtin_json=True)
        assert isinstance(result, str)
        assert str(big) in result

    def test_sort_keys_raises_with_orjson(self, mocker):
        mock_orjson = mocker.MagicMock()
        mock_orjson.OPT_NON_STR_KEYS = 1
        mock_orjson.OPT_SERIALIZE_NUMPY = 2
        mocker.patch('deepdiff.serialization.orjson', mock_orjson)
        with pytest.raises(TypeError, match="orjson does not accept the sort_keys parameter"):
            json_dumps({'key': 'value'}, sort_keys=True)

    def test_oversized_int_with_orjson(self, mocker):
        import orjson as real_orjson
        mock_orjson = mocker.MagicMock()
        mock_orjson.OPT_NON_STR_KEYS = real_orjson.OPT_NON_STR_KEYS
        mock_orjson.OPT_SERIALIZE_NUMPY = real_orjson.OPT_SERIALIZE_NUMPY
        mock_orjson.OPT_INDENT_2 = real_orjson.OPT_INDENT_2
        call_count = {'n': 0}

        def fake_dumps(item, **kwargs):
            call_count['n'] += 1
            if call_count['n'] == 1:
                raise TypeError("Integer exceeds 64-bit range")
            return real_orjson.dumps(item, **kwargs)

        mock_orjson.dumps = fake_dumps
        mocker.patch('deepdiff.serialization.orjson', mock_orjson)

        big = 9223372036854775808
        result = json_dumps({'val': big})
        assert isinstance(result, (str, bytes))

    def test_orjson_other_type_error_reraises(self, mocker):
        import orjson as real_orjson
        mock_orjson = mocker.MagicMock()
        mock_orjson.OPT_NON_STR_KEYS = real_orjson.OPT_NON_STR_KEYS
        mock_orjson.OPT_SERIALIZE_NUMPY = real_orjson.OPT_SERIALIZE_NUMPY
        mock_orjson.OPT_INDENT_2 = real_orjson.OPT_INDENT_2
        mock_orjson.dumps.side_effect = TypeError("some other error")
        mocker.patch('deepdiff.serialization.orjson', mock_orjson)

        with pytest.raises(TypeError, match="some other error"):
            json_dumps({'key': 'value'})


class TestSerializationMixinToJson:
    def test_to_json(self):
        diff = DeepDiff({'a': 1}, {'a': 2})
        result = diff.to_json()
        assert isinstance(result, str)
        loaded = json.loads(result)
        assert 'values_changed' in loaded

    def test_to_json_with_default_mapping(self):
        class MyObj:
            pass
        t1 = {'x': MyObj()}
        t2 = {'x': MyObj()}
        diff = DeepDiff(t1, t2)
        result = diff.to_json(default_mapping={MyObj: lambda x: 'obj'})
        assert isinstance(result, str)

    def test_to_json_force_builtin(self):
        diff = DeepDiff({'a': 1}, {'a': 2})
        result = diff.to_json(force_use_builtin_json=True)
        assert isinstance(result, str)
        loaded = json.loads(result)
        assert 'values_changed' in loaded


class TestSerializationMixinToDict:
    def test_to_dict(self):
        diff = DeepDiff({'a': 1, 'b': 2}, {'a': 1, 'b': 3})
        result = diff.to_dict()
        assert isinstance(result, dict)
        assert 'values_changed' in result

    def test_to_dict_verbose_level_0(self):
        diff = DeepDiff({'a': 1}, {'a': 2})
        result = diff.to_dict(verbose_level=0)
        assert isinstance(result, dict)

    def test_to_dict_verbose_level_2(self):
        diff = DeepDiff({'a': 1}, {'a': 2})
        result = diff.to_dict(verbose_level=2)
        assert isinstance(result, dict)

    def test_to_dict_invalid_verbose_level_raises(self):
        diff = DeepDiff({'a': 1}, {'a': 2})
        with pytest.raises(ValueError, match='verbose_level should be 0, 1, or 2'):
            diff.to_dict(verbose_level=5)

    def test_to_dict_tree_view(self):
        diff = DeepDiff({'a': 1}, {'a': 2}, view='tree')
        result = diff.to_dict()
        assert isinstance(result, dict)


class TestSerializationMixinToJsonPickle:
    def test_to_json_pickle(self):
        jsonpickle = pytest.importorskip('jsonpickle')
        diff = DeepDiff({'a': 1}, {'a': 2})
        result = diff.to_json_pickle()
        assert isinstance(result, str)

    def test_from_json_pickle(self):
        jsonpickle = pytest.importorskip('jsonpickle')
        diff = DeepDiff({'a': 1}, {'a': 2})
        serialized = diff.to_json_pickle()
        result = DeepDiff.from_json_pickle(serialized)
        assert result is not None


class TestSerializationMixinPretty:
    def test_pretty_no_diff(self):
        diff = DeepDiff({}, {})
        result = diff.pretty()
        assert result == ''

    def test_pretty_values_changed(self):
        diff = DeepDiff({'a': 1}, {'a': 2})
        result = diff.pretty()
        assert 'Value of root' in result

    def test_pretty_added(self):
        diff = DeepDiff({}, {'a': 1})
        result = diff.pretty()
        assert 'added' in result.lower()

    def test_pretty_with_prefix(self):
        diff = DeepDiff({'a': 1}, {'a': 2})
        result = diff.pretty(prefix='PREFIX: ')
        assert 'PREFIX: ' in result


class TestToDeltaDict:
    def test_basic_delta_dict(self):
        diff = DeepDiff({'a': 1}, {'a': 2})
        result = diff._to_delta_dict()
        assert isinstance(result, dict)
        assert 'values_changed' in result

    def test_delta_dict_directed_removes_old_value(self):
        diff = DeepDiff({'a': 1}, {'a': 2})
        result = diff._to_delta_dict(directed=True)
        for path, value in result.get('values_changed', {}).items():
            assert 'old_value' not in value

    def test_delta_dict_not_directed_keeps_old_value(self):
        diff = DeepDiff({'a': 1}, {'a': 2})
        result = diff._to_delta_dict(directed=False)
        for path, value in result.get('values_changed', {}).items():
            assert 'old_value' in value

    def test_delta_dict_ignore_order_no_report_repetition_raises(self):
        diff = DeepDiff([1, 2, 3], [3, 2, 1], ignore_order=True)
        with pytest.raises(ValueError, match='report_repetition must be set to True'):
            diff._to_delta_dict(report_repetition_required=True)

    def test_delta_dict_group_by_raises(self):
        diff = DeepDiff(
            [{'id': 1, 'val': 'a'}],
            [{'id': 1, 'val': 'b'}],
            group_by='id'
        )
        with pytest.raises(ValueError, match='Delta can not be made when group_by is used'):
            diff._to_delta_dict()

    def test_delta_dict_with_iterable_opcodes_directed(self):
        # Lines 280-282, 290: directed=True with _iterable_opcodes populated
        diff = DeepDiff([1, 2, 3], [3, 1, 2], ignore_order=True, report_repetition=True)
        result = diff._to_delta_dict(directed=True)
        assert isinstance(result, dict)

    def test_delta_dict_with_iterable_opcodes_not_directed(self):
        # Line 292: directed=False path for _iterable_opcodes
        diff = DeepDiff([1, 2, 3], [3, 1, 2], ignore_order=True, report_repetition=True)
        result = diff._to_delta_dict(directed=False, report_repetition_required=False)
        assert isinstance(result, dict)

    def test_delta_dict_includes_numpy_paths(self):
        # Line 312: _numpy_paths included in result when numpy arrays differ
        try:
            import numpy as np
        except ImportError:
            pytest.skip("numpy not available")
        t1 = np.array([1, 2, 3])
        t2 = np.array([1, 2, 4])
        diff = DeepDiff(t1, t2)
        result = diff._to_delta_dict()
        assert '_numpy_paths' in result

    def test_delta_dict_iterable_compare_func_flag(self):
        # Line 315: _iterable_compare_func_was_used set when iterable_compare_func is used
        def compare_func(x, y, level=None):
            return x == y
        diff = DeepDiff([{'id': 1}, {'id': 2}], [{'id': 2}, {'id': 1}],
                        ignore_order=True, report_repetition=True,
                        iterable_compare_func=compare_func)
        result = diff._to_delta_dict(report_repetition_required=False)
        assert result.get('_iterable_compare_func_was_used') is True
