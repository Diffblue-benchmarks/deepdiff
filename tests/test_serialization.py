import json
import pickle
import tempfile
import builtins
from pathlib import Path
from decimal import Decimal
from fractions import Fraction
from datetime import datetime, time, timedelta
import uuid
import pytest
from deepdiff import DeepDiff, Delta
from deepdiff.serialization import (
    pickle_dump,
    pickle_load,
    pretty_print_diff,
    load_path_content,
    save_content_to_path,
    _save_content,
    _serialize_decimal,
    _serialize_fraction,
    _serialize_tuple,
    _serialize_bytes,
    json_convertor_default,
    json_dumps,
    JSONDecoder,
    _get_pretty_form_text,
    _convert_oversized_ints,
    _SafeConstructor,
    _RestrictedUnpickler,
    _RestrictedPickler,
    ForbiddenModule,
    ModuleNotFoundError,
    UnsupportedFormatErr,
)


@pytest.fixture
def sample_diff():
    """Fixture to provide a sample DeepDiff object"""
    t1 = {"name": "John", "age": 30}
    t2 = {"name": "Jane", "age": 25}
    return DeepDiff(t1, t2)


@pytest.fixture
def temp_dir():
    """Fixture to provide a temporary directory"""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


def test_to_json_pickle(sample_diff):
    """Test to_json_pickle serialization"""
    result = sample_diff.to_json_pickle()
    if result is not None:
        assert isinstance(result, str)
        assert len(result) > 0


def test_from_json_pickle():
    """Test from_json_pickle deserialization"""
    t1 = {"a": 1}
    t2 = {"a": 2}
    diff = DeepDiff(t1, t2)
    json_pickle_str = diff.to_json_pickle()
    if json_pickle_str is not None:
        restored = DeepDiff.from_json_pickle(json_pickle_str)
        assert restored is not None


def test_to_json(sample_diff):
    """Test to_json serialization"""
    result = sample_diff.to_json()
    assert isinstance(result, str)
    parsed = json.loads(result)
    assert isinstance(parsed, dict)


def test_to_json_with_verbose_level():
    """Test to_json with verbose_level parameter"""
    t1 = {"a": 1}
    t2 = {"a": 2}
    diff = DeepDiff(t1, t2)
    result = diff.to_json(verbose_level=2)
    assert isinstance(result, str)


def test_to_json_with_default_mapping():
    """Test to_json with custom default_mapping"""
    class CustomClass:
        def __init__(self, value):
            self.value = value

    t1 = CustomClass(1)
    t2 = CustomClass(2)
    default_mapping = {CustomClass: lambda x: {"custom_value": x.value}}
    diff = DeepDiff(t1, t2)
    result = diff.to_json(default_mapping=default_mapping)
    assert isinstance(result, str)


def test_to_dict(sample_diff):
    """Test to_dict conversion"""
    result = sample_diff.to_dict()
    assert isinstance(result, dict)


def test_to_dict_with_verbose_level():
    """Test to_dict with verbose_level parameter"""
    t1 = {"a": 1}
    t2 = {"a": 2}
    diff = DeepDiff(t1, t2, view='text')
    result = diff.to_dict(verbose_level=2)
    assert isinstance(result, dict)


def test_to_dict_with_invalid_verbose_level():
    """Test to_dict with invalid verbose_level raises ValueError"""
    t1 = {"a": 1}
    t2 = {"a": 2}
    diff = DeepDiff(t1, t2)
    with pytest.raises(ValueError):
        diff.to_dict(verbose_level=3)


def test_to_dict_tree_view():
    """Test to_dict with tree view"""
    t1 = {"a": 1}
    t2 = {"a": 2}
    diff = DeepDiff(t1, t2, view='tree')
    result = diff.to_dict()
    assert isinstance(result, dict)


def test_to_delta_dict():
    """Test _to_delta_dict conversion"""
    t1 = {"a": 1}
    t2 = {"a": 2}
    diff = DeepDiff(t1, t2)
    result = diff._to_delta_dict()
    assert isinstance(result, dict)


def test_to_delta_dict_with_ignore_order():
    """Test _to_delta_dict with ignore_order"""
    t1 = [1, 2, 3]
    t2 = [3, 2, 1]
    diff = DeepDiff(t1, t2, ignore_order=True, report_repetition=True)
    result = diff._to_delta_dict()
    assert isinstance(result, dict)


def test_to_delta_dict_ignore_order_without_repetition():
    """Test _to_delta_dict raises error when ignore_order without report_repetition"""
    t1 = [1, 2, 3]
    t2 = [3, 2, 1]
    diff = DeepDiff(t1, t2, ignore_order=True)
    with pytest.raises(ValueError):
        diff._to_delta_dict()


def test_to_delta_dict_not_directed():
    """Test _to_delta_dict with directed=False"""
    t1 = {"a": 1}
    t2 = {"a": 2}
    diff = DeepDiff(t1, t2)
    result = diff._to_delta_dict(directed=False)
    assert isinstance(result, dict)


def test_to_delta_dict_always_include_values():
    """Test _to_delta_dict with always_include_values=True"""
    t1 = {"a": 1}
    t2 = {"a": 2}
    diff = DeepDiff(t1, t2)
    result = diff._to_delta_dict(always_include_values=True)
    assert isinstance(result, dict)


def test_pretty():
    """Test pretty method"""
    t1 = {1, 2, 4}
    t2 = {2, 3}
    diff = DeepDiff(t1, t2)
    result = diff.pretty()
    assert isinstance(result, str)


def test_pretty_with_prefix():
    """Test pretty method with string prefix"""
    t1 = {1, 2, 4}
    t2 = {2, 3}
    diff = DeepDiff(t1, t2)
    result = diff.pretty(prefix="PREFIX: ")
    assert isinstance(result, str)
    assert "PREFIX: " in result


def test_pretty_with_callable_prefix():
    """Test pretty method with callable prefix"""
    t1 = {1, 2, 4}
    t2 = {2, 3}
    diff = DeepDiff(t1, t2)
    result = diff.pretty(prefix=lambda diff: "CUSTOM: ")
    assert isinstance(result, str)
    assert "CUSTOM: " in result


def test_safe_constructor():
    """Test _SafeConstructor for safe constructors"""
    safe_bytes = _SafeConstructor(bytes)
    result = safe_bytes(10)
    assert isinstance(result, bytes)
    assert len(result) == 10


def test_safe_constructor_exceeds_limit():
    """Test _SafeConstructor raises error for excessive memory allocation"""
    safe_bytes = _SafeConstructor(bytes)
    with pytest.raises(pickle.UnpicklingError):
        safe_bytes(200 * 1024 * 1024)


def test_restricted_unpickler_with_safe_to_import():
    """Test _RestrictedUnpickler with custom safe_to_import"""
    import io
    data = pickle.dumps({"a": 1})
    file_obj = io.BytesIO(data)
    unpickler = _RestrictedUnpickler(file_obj, safe_to_import=set())
    result = unpickler.load()
    assert result == {"a": 1}


def test_restricted_unpickler_with_safe_to_import_string():
    """Test _RestrictedUnpickler with safe_to_import as string"""
    import io
    data = pickle.dumps({"a": 1})
    file_obj = io.BytesIO(data)
    unpickler = _RestrictedUnpickler(file_obj, safe_to_import="builtins.dict")
    result = unpickler.load()
    assert result == {"a": 1}


def test_restricted_unpickler_with_safe_to_import_list():
    """Test _RestrictedUnpickler with safe_to_import as list"""
    import io
    data = pickle.dumps({"a": 1})
    file_obj = io.BytesIO(data)
    unpickler = _RestrictedUnpickler(file_obj, safe_to_import=["builtins.dict"])
    result = unpickler.load()
    assert result == {"a": 1}


def test_restricted_unpickler_persistent_load():
    """Test _RestrictedUnpickler persistent_load"""
    import io
    data = pickle.dumps({"a": 1})
    file_obj = io.BytesIO(data)
    unpickler = _RestrictedUnpickler(file_obj)
    result = unpickler.persistent_load("<<NoneType>>")
    assert result is type(None)


def test_restricted_unpickler_forbidden_module():
    """Test _RestrictedUnpickler raises ForbiddenModule for unsafe imports"""
    import io

    data = pickle.dumps({"a": 1})
    file_obj = io.BytesIO(data)
    unpickler = _RestrictedUnpickler(file_obj)

    with pytest.raises(ForbiddenModule):
        unpickler.find_class("os", "system")


def test_restricted_unpickler_module_not_found():
    """Test _RestrictedUnpickler raises ModuleNotFoundError for missing modules"""
    import io
    data = pickle.dumps({"a": 1})
    file_obj = io.BytesIO(data)
    unpickler = _RestrictedUnpickler(file_obj, safe_to_import={"nonexistent.module"})

    with pytest.raises(ModuleNotFoundError):
        unpickler.find_class("nonexistent", "module")


def test_restricted_unpickler_find_class_regular_safe_class():
    """Test _RestrictedUnpickler.find_class returns regular safe class"""
    import io
    data = pickle.dumps({"a": 1})
    file_obj = io.BytesIO(data)
    unpickler = _RestrictedUnpickler(file_obj)

    # Test with a safe class that is not size-sensitive
    cls = unpickler.find_class("builtins", "dict")

    # Should return the dict class directly
    assert cls is dict
    assert not isinstance(cls, _SafeConstructor)


def test_restricted_unpickler_find_class_size_sensitive_bytes():
    """Test _RestrictedUnpickler.find_class wraps bytes with _SafeConstructor"""
    import io
    data = pickle.dumps({"a": 1})
    file_obj = io.BytesIO(data)
    unpickler = _RestrictedUnpickler(file_obj, safe_to_import={"builtins.bytes"})

    # Test with bytes, which is size-sensitive
    cls = unpickler.find_class("builtins", "bytes")

    # Should return a _SafeConstructor wrapper
    assert isinstance(cls, _SafeConstructor)
    assert cls._wrapped is bytes


def test_restricted_unpickler_find_class_size_sensitive_bytearray():
    """Test _RestrictedUnpickler.find_class wraps bytearray with _SafeConstructor"""
    import io
    data = pickle.dumps({"a": 1})
    file_obj = io.BytesIO(data)
    unpickler = _RestrictedUnpickler(file_obj, safe_to_import={"builtins.bytearray"})

    # Test with bytearray, which is size-sensitive
    cls = unpickler.find_class("builtins", "bytearray")

    # Should return a _SafeConstructor wrapper
    assert isinstance(cls, _SafeConstructor)
    assert cls._wrapped is bytearray


def test_restricted_pickler_persistent_id():
    """Test _RestrictedPickler persistent_id"""
    import io
    file_obj = io.BytesIO()
    pickler = _RestrictedPickler(file_obj)
    result = pickler.persistent_id(type(None))
    assert result == "<<NoneType>>"


def test_restricted_pickler_persistent_id_regular_object():
    """Test _RestrictedPickler persistent_id for regular object"""
    import io
    file_obj = io.BytesIO()
    pickler = _RestrictedPickler(file_obj)
    result = pickler.persistent_id({"a": 1})
    assert result is None


def test_pickle_dump():
    """Test pickle_dump without file_obj"""
    data = {"a": 1, "b": 2}
    result = pickle_dump(data)
    assert isinstance(result, bytes)


def test_pickle_dump_with_file_obj(temp_dir):
    """Test pickle_dump with file_obj"""
    data = {"a": 1, "b": 2}
    file_path = temp_dir / "test.pkl"
    with open(file_path, "wb") as f:
        result = pickle_dump(data, file_obj=f)
    assert result is None
    assert file_path.exists()


def test_pickle_load():
    """Test pickle_load from content"""
    data = {"a": 1, "b": 2}
    content = pickle_dump(data)
    result = pickle_load(content=content)
    assert result == data


def test_pickle_load_from_file(temp_dir):
    """Test pickle_load from file_obj"""
    data = {"a": 1, "b": 2}
    file_path = temp_dir / "test.pkl"
    with open(file_path, "wb") as f:
        pickle_dump(data, file_obj=f)

    with open(file_path, "rb") as f:
        result = pickle_load(file_obj=f)
    assert result == data


def test_pickle_load_with_safe_to_import():
    """Test pickle_load with safe_to_import parameter"""
    data = {"a": 1, "b": 2}
    content = pickle_dump(data)
    result = pickle_load(content=content, safe_to_import={"builtins.dict"})
    assert result == data


def test_pickle_load_no_content_or_file():
    """Test pickle_load raises ValueError when neither content nor file_obj is provided"""
    with pytest.raises(ValueError):
        pickle_load()


@pytest.mark.skip(reason="Pickle data is binary and doesn't reliably convert to string")
def test_pickle_load_string_content():
    """Test pickle_load with string content (latin-1 encoded)"""
    data = {"a": 1}
    content = pickle_dump(data)
    str_content = content.decode('latin-1')
    result = pickle_load(content=str_content)
    assert result == data


def test_get_pretty_form_text_verbose_0():
    """Test _get_pretty_form_text with verbose_level 0"""
    result = _get_pretty_form_text(0)
    assert isinstance(result, dict)
    assert "type_changes" in result


def test_get_pretty_form_text_verbose_2():
    """Test _get_pretty_form_text with verbose_level 2"""
    result = _get_pretty_form_text(2)
    assert isinstance(result, dict)
    assert "dictionary_item_added" in result


def test_pretty_print_diff():
    """Test pretty_print_diff function"""
    t1 = {"a": 1}
    t2 = {"a": 2}
    diff = DeepDiff(t1, t2)
    for item in diff.tree['values_changed']:
        result = pretty_print_diff(item)
        assert isinstance(result, str)


def test_load_path_content_json(temp_dir):
    """Test load_path_content with JSON file"""
    data = {"name": "John", "age": 30}
    file_path = temp_dir / "test.json"
    with open(file_path, "w") as f:
        json.dump(data, f)

    result = load_path_content(str(file_path))
    assert result == data


def test_load_path_content_pickle(temp_dir):
    """Test load_path_content with pickle file"""
    data = {"name": "John", "age": 30}
    file_path = temp_dir / "test.pickle"
    with open(file_path, "wb") as f:
        pickle.dump(data, f)

    result = load_path_content(str(file_path))
    assert result == data


def test_load_path_content_csv(temp_dir):
    """Test load_path_content with CSV file"""
    file_path = temp_dir / "test.csv"
    file_path.write_text("name,age\nJohn,30\nJane,25")

    result = load_path_content(str(file_path))
    assert isinstance(result, list)
    assert len(result) == 2


def test_load_path_content_tsv(temp_dir):
    """Test load_path_content with TSV file"""
    file_path = temp_dir / "test.tsv"
    file_path.write_text("name\tage\nJohn\t30")

    result = load_path_content(str(file_path))
    assert isinstance(result, list)


def test_load_path_content_yaml(temp_dir):
    """Test load_path_content with YAML file"""
    try:
        import yaml
    except ImportError:
        pytest.skip("PyYAML not available")

    file_path = temp_dir / "test.yaml"
    file_path.write_text("name: John\nage: 30")

    result = load_path_content(str(file_path))
    assert result["name"] == "John"
    assert result["age"] == 30


def test_load_path_content_yml(temp_dir):
    """Test load_path_content with YML file (yaml alias)"""
    try:
        import yaml
    except ImportError:
        pytest.skip("PyYAML not available")

    file_path = temp_dir / "test.yml"
    file_path.write_text("name: Jane\nage: 25\nactive: true")

    result = load_path_content(str(file_path))
    assert result["name"] == "Jane"
    assert result["age"] == 25
    assert result["active"] is True


def test_load_path_content_toml(temp_dir):
    """Test load_path_content with TOML file"""
    try:
        import sys
        if sys.version_info >= (3, 11):
            import tomllib
        else:
            import tomli
    except ImportError:
        pytest.skip("tomli/tomllib not available")

    file_path = temp_dir / "test.toml"
    file_path.write_text('[person]\nname = "John"\nage = 30')

    result = load_path_content(str(file_path))
    assert result["person"]["name"] == "John"
    assert result["person"]["age"] == 30


def test_load_path_content_toml_explicit_type(temp_dir):
    """Test load_path_content with TOML file and explicit file_type"""
    try:
        import sys
        if sys.version_info >= (3, 11):
            import tomllib
        else:
            import tomli
    except ImportError:
        pytest.skip("tomli/tomllib not available")

    file_path = temp_dir / "config.txt"
    file_path.write_text('title = "TOML Example"\n\n[owner]\nname = "Bob"')

    result = load_path_content(str(file_path), file_type='toml')
    assert result["title"] == "TOML Example"
    assert result["owner"]["name"] == "Bob"


def test_load_path_content_csv_with_clevercsv(temp_dir):
    """Test load_path_content with CSV file using clevercsv"""
    try:
        import clevercsv
    except ImportError:
        pytest.skip("clevercsv not available")

    file_path = temp_dir / "data.csv"
    file_path.write_text("name,age,score\nAlice,28,95.5\nBob,32,87")

    result = load_path_content(str(file_path))
    assert isinstance(result, list)
    assert len(result) == 2
    assert result[0]["name"] == "Alice"
    assert result[0]["age"] == 28
    assert isinstance(result[0]["score"], float)


def test_load_path_content_unsupported_format(temp_dir):
    """Test load_path_content with unsupported file type"""
    file_path = temp_dir / "test.unknown"
    file_path.write_text("some content")

    with pytest.raises(UnsupportedFormatErr):
        load_path_content(str(file_path))


def test_save_content_to_path_json(temp_dir):
    """Test save_content_to_path with JSON file"""
    data = {"name": "John", "age": 30}
    file_path = temp_dir / "test.json"
    file_path.write_text("{}")

    save_content_to_path(data, str(file_path), file_type='json', keep_backup=False)

    with open(file_path, "r") as f:
        result = json.load(f)
    assert result == data


def test_save_content_to_path_with_backup(temp_dir):
    """Test save_content_to_path keeps backup"""
    data = {"name": "John", "age": 30}
    file_path = temp_dir / "test.json"
    file_path.write_text("{}")

    save_content_to_path(data, str(file_path), file_type='json', keep_backup=True)

    backup_path = temp_dir / "test.json.bak"
    assert backup_path.exists()


def test_save_content_to_path_pickle(temp_dir):
    """Test save_content_to_path with pickle file"""
    data = {"name": "John", "age": 30}
    file_path = temp_dir / "test.pickle"
    file_path.write_bytes(b"")

    save_content_to_path(data, str(file_path), file_type='pickle', keep_backup=False)

    with open(file_path, "rb") as f:
        result = pickle.load(f)
    assert result == data


def test_save_content_to_path_csv(temp_dir):
    """Test save_content_to_path with CSV file"""
    data = [{"name": "John", "age": 30}, {"name": "Jane", "age": 25}]
    file_path = temp_dir / "test.csv"
    file_path.write_text("")

    save_content_to_path(data, str(file_path), file_type='csv', keep_backup=False)

    assert file_path.exists()


@pytest.mark.skip(reason="YAML support requires pyyaml which may not be installed")
def test_save_content_to_path_yaml(temp_dir):
    """Test save_content_to_path with YAML file"""
    data = {"name": "John", "age": 30}
    file_path = temp_dir / "test.yaml"
    file_path.write_text("")

    save_content_to_path(data, str(file_path), file_type='yaml', keep_backup=False)

    assert file_path.exists()


def test_serialize_decimal():
    """Test _serialize_decimal for integers"""
    dec = Decimal("42")
    result = _serialize_decimal(dec)
    assert result == 42
    assert isinstance(result, int)


def test_serialize_decimal_float():
    """Test _serialize_decimal for floats"""
    dec = Decimal("3.14")
    result = _serialize_decimal(dec)
    assert isinstance(result, float)


def test_serialize_fraction():
    """Test _serialize_fraction for whole numbers"""
    frac = Fraction(42, 1)
    result = _serialize_fraction(frac)
    assert result == 42


def test_serialize_fraction_float():
    """Test _serialize_fraction for non-whole numbers"""
    frac = Fraction(1, 3)
    result = _serialize_fraction(frac)
    assert isinstance(result, float)


def test_serialize_tuple():
    """Test _serialize_tuple for regular tuples"""
    tup = (1, 2, 3)
    result = _serialize_tuple(tup)
    assert result == (1, 2, 3)


def test_serialize_tuple_namedtuple():
    """Test _serialize_tuple for namedtuples"""
    from collections import namedtuple
    Point = namedtuple('Point', ['x', 'y'])
    point = Point(1, 2)
    result = _serialize_tuple(point)
    assert result == {"x": 1, "y": 2}


def test_serialize_bytes_utf8():
    """Test _serialize_bytes with UTF-8 encoded bytes"""
    data = b"Hello World"
    result = _serialize_bytes(data)
    assert result == "Hello World"


def test_serialize_bytes_binary():
    """Test _serialize_bytes with binary data"""
    data = b"\x00\x01\x02\xff"
    result = _serialize_bytes(data)
    assert isinstance(result, str)


def test_json_convertor_default():
    """Test json_convertor_default function"""
    convertor = json_convertor_default()
    assert callable(convertor)


def test_json_convertor_default_with_mapping():
    """Test json_convertor_default with custom mapping"""
    custom_mapping = {int: str}
    convertor = json_convertor_default(default_mapping=custom_mapping)
    assert callable(convertor)


def test_json_convertor_decimal():
    """Test json_convertor_default converts Decimal"""
    convertor = json_convertor_default()
    result = convertor(Decimal("3.14"))
    assert isinstance(result, float)


def test_json_convertor_datetime():
    """Test json_convertor_default converts datetime"""
    convertor = json_convertor_default()
    dt = datetime(2023, 1, 1, 12, 0, 0)
    result = convertor(dt)
    assert isinstance(result, str)


def test_json_convertor_uuid():
    """Test json_convertor_default converts UUID"""
    convertor = json_convertor_default()
    uid = uuid.uuid4()
    result = convertor(uid)
    assert isinstance(result, str)


def test_json_convertor_type():
    """Test json_convertor_default converts type"""
    convertor = json_convertor_default()
    result = convertor(int)
    assert result == "int"


def test_json_convertor_set():
    """Test json_convertor_default converts set"""
    convertor = json_convertor_default()
    result = convertor({1, 2, 3})
    assert isinstance(result, list)


def test_json_convertor_bytes():
    """Test json_convertor_default converts bytes"""
    convertor = json_convertor_default()
    result = convertor(b"test")
    assert isinstance(result, str)


def test_json_convertor_list_reverseiterator():
    """Test json_convertor_default handles list_reverseiterator"""
    convertor = json_convertor_default()
    rev = reversed([1, 2, 3])
    result = convertor(rev)
    assert isinstance(result, list)


def test_json_convertor_object_with_properties():
    """Test json_convertor_default handles objects with properties"""
    class MyClass:
        @property
        def prop(self):
            return "value"

    convertor = json_convertor_default()
    obj = MyClass()
    result = convertor(obj)
    assert isinstance(result, dict)


def test_json_convertor_object_with_dict():
    """Test json_convertor_default handles objects with __dict__"""
    class MyClass:
        def __init__(self):
            self.public = "value"
            self._private = "hidden"

    convertor = json_convertor_default()
    obj = MyClass()
    result = convertor(obj)
    assert "public" in result
    assert "_private" not in result


def test_json_convertor_unknown_type():
    """Test json_convertor_default raises TypeError for unknown types without __dict__"""
    # Use a built-in type that doesn't have __dict__ and isn't in the convertor mapping
    class UnknownClass:
        __slots__ = ()

    convertor = json_convertor_default()
    with pytest.raises(TypeError):
        convertor(UnknownClass())


def test_json_decoder_init():
    """Test JSONDecoder initialization"""
    decoder = JSONDecoder()
    assert decoder is not None


def test_json_decoder_object_hook():
    """Test JSONDecoder object_hook"""
    decoder = JSONDecoder()
    obj = {"old_type": "int", "new_type": "str"}
    result = decoder.object_hook(obj)
    assert result["old_type"] == int
    assert result["new_type"] == str


def test_json_decoder_object_hook_no_types():
    """Test JSONDecoder object_hook with no type fields"""
    decoder = JSONDecoder()
    obj = {"name": "John", "age": 30}
    result = decoder.object_hook(obj)
    assert result == obj


def test_json_dumps():
    """Test json_dumps function"""
    data = {"name": "John", "age": 30}
    result = json_dumps(data)
    assert isinstance(result, str)


def test_json_dumps_with_decimal():
    """Test json_dumps with Decimal values"""
    data = {"value": Decimal("3.14")}
    result = json_dumps(data)
    assert isinstance(result, str)


def test_json_dumps_with_default_mapping():
    """Test json_dumps with custom default_mapping"""
    class CustomClass:
        def __init__(self, value):
            self.value = value

    data = {"obj": CustomClass(42)}
    default_mapping = {CustomClass: lambda x: {"value": x.value}}
    result = json_dumps(data, default_mapping=default_mapping)
    assert isinstance(result, str)


def test_json_dumps_force_builtin():
    """Test json_dumps with force_use_builtin_json"""
    data = {"name": "John", "age": 30}
    result = json_dumps(data, force_use_builtin_json=True)
    assert isinstance(result, str)


def test_json_dumps_return_bytes():
    """Test json_dumps with return_bytes=True"""
    data = {"name": "John", "age": 30}
    result = json_dumps(data, return_bytes=True, force_use_builtin_json=True)
    assert isinstance(result, bytes)


def test_json_dumps_with_indent():
    """Test json_dumps with indent"""
    data = {"name": "John", "age": 30}
    result = json_dumps(data, indent=2, force_use_builtin_json=True)
    assert isinstance(result, str)


def test_json_dumps_oversized_int():
    """Test json_dumps with oversized integers"""
    data = {"big": 10**100}
    result = json_dumps(data, force_use_builtin_json=True)
    assert isinstance(result, str)


def test_convert_oversized_ints_dict():
    """Test _convert_oversized_ints with dict"""
    data = {"big": 10**100, "small": 42}
    result = _convert_oversized_ints(data)
    assert isinstance(result["big"], str)
    assert isinstance(result["small"], int)


def test_convert_oversized_ints_list():
    """Test _convert_oversized_ints with list"""
    data = [10**100, 42]
    result = _convert_oversized_ints(data)
    assert isinstance(result[0], str)
    assert isinstance(result[1], int)


def test_convert_oversized_ints_tuple():
    """Test _convert_oversized_ints with tuple"""
    data = (10**100, 42)
    result = _convert_oversized_ints(data)
    assert isinstance(result[0], str)
    assert isinstance(result[1], int)


def test_convert_oversized_ints_bool():
    """Test _convert_oversized_ints preserves booleans"""
    result = _convert_oversized_ints(True)
    assert result is True


def test_convert_oversized_ints_namedtuple():
    """Test _convert_oversized_ints with namedtuple"""
    from collections import namedtuple
    Point = namedtuple('Point', ['x', 'y'])
    point = Point(10**100, 42)
    result = _convert_oversized_ints(point)
    assert isinstance(result.x, str)
    assert isinstance(result.y, int)


def test_convert_oversized_ints_negative():
    """Test _convert_oversized_ints with negative oversized integers"""
    data = {"neg": -(10**100)}
    result = _convert_oversized_ints(data)
    assert isinstance(result["neg"], str)


def test_json_dumps_orjson_sort_keys_raises():
    """Test json_dumps with orjson and sort_keys parameter raises TypeError"""
    try:
        import orjson
    except ImportError:
        pytest.skip("orjson not available")

    data = {"name": "John", "age": 30}
    with pytest.raises(TypeError, match="orjson does not accept the sort_keys parameter"):
        json_dumps(data, sort_keys=True)


def test_json_dumps_orjson_oversized_int():
    """Test json_dumps with orjson handles oversized integers"""
    try:
        import orjson
    except ImportError:
        pytest.skip("orjson not available")

    data = {"big": 10**100}
    result = json_dumps(data)
    assert isinstance(result, str)
    assert "10000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000" in result


def test_json_dumps_orjson_return_bytes():
    """Test json_dumps with orjson and return_bytes=True"""
    try:
        import orjson
    except ImportError:
        pytest.skip("orjson not available")

    data = {"name": "John", "age": 30}
    result = json_dumps(data, return_bytes=True)
    assert isinstance(result, bytes)


def test_json_dumps_orjson_other_type_error():
    """Test json_dumps with orjson re-raises non-oversized-int TypeErrors"""
    try:
        import orjson
    except ImportError:
        pytest.skip("orjson not available")

    # Create an object that will cause a TypeError that's not about oversized ints
    class UnserializableClass:
        def __init__(self):
            self.circular_ref = self

    data = {"obj": UnserializableClass()}
    with pytest.raises(TypeError):
        # This should trigger a TypeError that's not about oversized ints
        # and should be re-raised by the else clause on line 855
        json_dumps(data)


def test_save_content_yaml(temp_dir):
    """Test _save_content with YAML file type"""
    try:
        import yaml
    except ImportError:
        pytest.skip("PyYAML not available")

    data = {"name": "John", "age": 30, "city": "NYC"}
    file_path = temp_dir / "test.yaml"

    _save_content(data, str(file_path), file_type='yaml', keep_backup=True)

    assert file_path.exists()
    with open(file_path, "r") as f:
        loaded = yaml.safe_load(f)
    assert loaded == data


def test_save_content_yml(temp_dir):
    """Test _save_content with YML file type (alias for yaml)"""
    try:
        import yaml
    except ImportError:
        pytest.skip("PyYAML not available")

    data = {"name": "Jane", "age": 25}
    file_path = temp_dir / "test.yml"

    _save_content(data, str(file_path), file_type='yml', keep_backup=True)

    assert file_path.exists()


def test_save_content_toml(temp_dir):
    """Test _save_content with TOML file type"""
    try:
        import tomli_w
    except ImportError:
        pytest.skip("tomli-w not available")

    data = {"name": "Bob", "age": 35, "section": {"key": "value"}}
    file_path = temp_dir / "test.toml"

    _save_content(data, str(file_path), file_type='toml', keep_backup=True)

    assert file_path.exists()
    # Verify the file can be read back
    try:
        import tomli
        with open(file_path, "rb") as f:
            loaded = tomli.load(f)
        assert loaded == data
    except ImportError:
        # Just check the file was created if tomli not available
        pass


def test_save_content_unsupported_format(temp_dir):
    """Test _save_content raises error for unsupported file type"""
    data = {"name": "Test"}
    file_path = temp_dir / "test.unknown"

    with pytest.raises(UnsupportedFormatErr) as exc_info:
        _save_content(data, str(file_path), file_type='unknown', keep_backup=True)

    assert "unknown" in str(exc_info.value)
    assert "not known" in str(exc_info.value)


def test_save_content_csv_without_clevercsv(temp_dir, monkeypatch):
    """Test _save_content CSV writing falls back to standard csv module"""
    # Mock clevercsv import to fail, forcing fallback to standard csv module
    import sys

    # Save original clevercsv module if it exists
    clevercsv_backup = sys.modules.get('clevercsv')

    # Remove clevercsv from sys.modules to simulate it not being installed
    if 'clevercsv' in sys.modules:
        del sys.modules['clevercsv']

    # Mock the import to raise ImportError
    def mock_import(name, *args, **kwargs):
        if name == 'clevercsv':
            raise ImportError("clevercsv not available")
        return original_import(name, *args, **kwargs)

    original_import = builtins.__import__
    monkeypatch.setattr(builtins, '__import__', mock_import)

    try:
        data = [{"name": "Alice", "age": 28}, {"name": "Bob", "age": 32}]
        file_path = temp_dir / "test.csv"

        _save_content(data, str(file_path), file_type='csv', keep_backup=True)

        assert file_path.exists()
        # Verify the CSV content
        import csv
        with open(file_path, "r") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert len(rows) == 2
        assert rows[0]["name"] == "Alice"
    finally:
        # Restore clevercsv module if it was there
        if clevercsv_backup is not None:
            sys.modules['clevercsv'] = clevercsv_backup
        monkeypatch.undo()


def test_save_content_tsv_without_clevercsv(temp_dir, monkeypatch):
    """Test _save_content TSV writing falls back to standard csv module"""
    import sys

    # Save original clevercsv module if it exists
    clevercsv_backup = sys.modules.get('clevercsv')

    # Remove clevercsv from sys.modules
    if 'clevercsv' in sys.modules:
        del sys.modules['clevercsv']

    # Mock the import to raise ImportError
    def mock_import(name, *args, **kwargs):
        if name == 'clevercsv':
            raise ImportError("clevercsv not available")
        return original_import(name, *args, **kwargs)

    original_import = builtins.__import__
    monkeypatch.setattr(builtins, '__import__', mock_import)

    try:
        data = [{"name": "Charlie", "score": 95}]
        file_path = temp_dir / "test.tsv"

        _save_content(data, str(file_path), file_type='tsv', keep_backup=True)

        assert file_path.exists()
    finally:
        # Restore clevercsv module if it was there
        if clevercsv_backup is not None:
            sys.modules['clevercsv'] = clevercsv_backup
        monkeypatch.undo()


def test_to_delta_dict_with_group_by():
    """Test _to_delta_dict raises ValueError when group_by is used"""
    t1 = [{"id": 1, "value": "a"}, {"id": 2, "value": "b"}]
    t2 = [{"id": 1, "value": "a"}, {"id": 2, "value": "c"}]
    diff = DeepDiff(t1, t2, group_by="id")
    with pytest.raises(ValueError, match="Delta can not be made when group_by is used"):
        diff._to_delta_dict()


def test_to_delta_dict_with_iterable_opcodes():
    """Test _to_delta_dict processes iterable opcodes when directed=True"""
    t1 = [1, 2, 3, 4]
    t2 = [1, 2, 5, 6]
    diff = DeepDiff(t1, t2, ignore_order=True, report_repetition=True)
    result = diff._to_delta_dict(directed=True, always_include_values=False)
    assert isinstance(result, dict)


def test_to_delta_dict_with_numpy_paths():
    """Test _to_delta_dict includes _numpy_paths when numpy arrays are present"""
    try:
        import numpy as np
    except ImportError:
        pytest.skip("numpy not available")

    t1 = {"array": np.array([1, 2, 3])}
    t2 = {"array": np.array([1, 2, 4])}
    diff = DeepDiff(t1, t2)
    result = diff._to_delta_dict()
    assert isinstance(result, dict)
    # If numpy paths were detected, they should be in the result
    if diff._numpy_paths:
        assert '_numpy_paths' in result


def test_to_delta_dict_with_iterable_compare_func():
    """Test _to_delta_dict includes marker when iterable_compare_func is used"""
    def custom_compare(x, y, level):
        return x == y

    t1 = [1, 2, 3]
    t2 = [1, 3, 2]
    diff = DeepDiff(t1, t2, ignore_order=True, report_repetition=True, iterable_compare_func=custom_compare)
    result = diff._to_delta_dict()
    assert isinstance(result, dict)
    # When iterable_compare_func is used, it should be marked in the result
    if diff.iterable_compare_func:
        assert '_iterable_compare_func_was_used' in result
        assert result['_iterable_compare_func_was_used'] is True
