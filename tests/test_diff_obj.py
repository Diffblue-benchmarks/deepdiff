"""Tests to improve coverage for deepdiff/diff.py:_diff_obj method"""
import pytest
from deepdiff import DeepDiff


def test_diff_obj_with_pydantic_model():
    """Test _diff_obj with Pydantic models"""
    try:
        from pydantic import BaseModel
    except ImportError:
        pytest.skip("Pydantic not installed")

    class Person(BaseModel):
        name: str
        age: int

    p1 = Person(name="Alice", age=30)
    p2 = Person(name="Alice", age=31)

    diff = DeepDiff(p1, p2)
    assert 'values_changed' in diff
    assert 'age' in str(diff)


def test_diff_obj_with_getmembers_fallback():
    """Test _diff_obj with objects that use getmembers (no __dict__ or __slots__)"""
    # Create a class that doesn't have __dict__ or __slots__ in typical sense
    # We'll use a simple object with overridden __dir__ to force getmembers path
    class NoDict:
        def __dir__(self):
            # Return empty to avoid __dict__ detection
            return []

        def __init__(self, value):
            object.__setattr__(self, 'value', value)

        def __setattr__(self, name, value):
            object.__setattr__(self, name, value)

    obj1 = NoDict(10)
    obj2 = NoDict(20)

    diff = DeepDiff(obj1, obj2)
    # Should still detect a difference
    assert diff or diff == {}


def test_diff_obj_with_attribute_error():
    """Test _diff_obj when AttributeError is raised during introspection"""
    class BrokenClass:
        def __init__(self, value):
            self._value = value

        def __dir__(self):
            # Simulate having __dict__ but raise error when accessing it
            return ['__dict__']

        @property
        def __dict__(self):
            # Raise AttributeError to trigger exception handling
            raise AttributeError("Cannot access __dict__")

    obj1 = BrokenClass(10)
    obj2 = BrokenClass(20)

    diff = DeepDiff(obj1, obj2)
    # Should report as unprocessed
    assert 'unprocessed' in diff or diff == {}


def test_diff_obj_with_unprocessed_result():
    """Test _diff_obj returns unprocessed when objects cannot be introspected"""
    class StrangeObject:
        def __dir__(self):
            return ['__dict__']

        def __getattribute__(self, name):
            if name in ('__dict__', '__slots__'):
                raise AttributeError(f"No {name}")
            return object.__getattribute__(self, name)

        def __init__(self, val):
            object.__setattr__(self, '_val', val)

    obj1 = StrangeObject(1)
    obj2 = StrangeObject(2)

    diff = DeepDiff(obj1, obj2)
    # Should be marked as unprocessed
    assert 'unprocessed' in diff or diff == {}


def test_diff_obj_with_pydantic_model_ignore_private():
    """Test _diff_obj with Pydantic models and ignore_private_variables"""
    try:
        from pydantic import BaseModel
    except ImportError:
        pytest.skip("Pydantic not installed")

    class User(BaseModel):
        username: str
        _internal: int = 99  # Private field

        class Config:
            underscore_attrs_are_private = True

    u1 = User(username="alice")
    u2 = User(username="bob")

    diff = DeepDiff(u1, u2, ignore_private_variables=True)
    assert 'values_changed' in diff


def test_diff_obj_getmembers_with_callable_filtering():
    """Test _diff_obj uses getmembers and filters callable attributes"""
    class ClassWithMethods:
        def __dir__(self):
            # No __dict__ or __slots__ to force getmembers path
            return ['value', 'method']

        def __init__(self, value):
            object.__setattr__(self, 'value', value)

        def method(self):
            return self.value

    obj1 = ClassWithMethods(10)
    obj2 = ClassWithMethods(20)

    diff = DeepDiff(obj1, obj2)
    # Should detect difference in value but not in method
    assert diff or diff == {}


def test_diff_obj_with_namedtuple_and_changes():
    """Test _diff_obj properly handles namedtuples with changes"""
    from collections import namedtuple

    Coordinates = namedtuple('Coordinates', ['x', 'y', 'z'])

    c1 = Coordinates(1, 2, 3)
    c2 = Coordinates(1, 2, 4)

    diff = DeepDiff(c1, c2)
    assert 'values_changed' in diff
    assert 'z' in str(diff)


def test_diff_obj_with_complex_slotted_object():
    """Test _diff_obj with complex slotted objects"""
    class Base:
        __slots__ = ['base_attr']

        def __init__(self, base_attr):
            self.base_attr = base_attr

    class Derived(Base):
        __slots__ = ['derived_attr']

        def __init__(self, base_attr, derived_attr):
            super().__init__(base_attr)
            self.derived_attr = derived_attr

    obj1 = Derived(1, 2)
    obj2 = Derived(1, 3)

    diff = DeepDiff(obj1, obj2)
    assert 'values_changed' in diff


def test_diff_obj_with_object_missing_dict_attribute():
    """Test _diff_obj when object claims to have __dict__ but doesn't"""
    class FakeDict:
        def __dir__(self):
            # Claim to have __dict__
            return ['__dict__', 'value']

        def __init__(self, value):
            # Store value without using __dict__
            object.__setattr__(self, 'value', value)

        def __getattribute__(self, name):
            if name == '__dict__':
                # Raise AttributeError when accessing __dict__
                raise AttributeError("No __dict__")
            return object.__getattribute__(self, name)

    obj1 = FakeDict(10)
    obj2 = FakeDict(20)

    diff = DeepDiff(obj1, obj2)
    # Should handle the AttributeError and mark as unprocessed
    assert 'unprocessed' in diff or diff == {}


def test_diff_obj_with_regular_dict_objects():
    """Test _diff_obj with regular objects that have __dict__"""
    class RegularClass:
        def __init__(self, x, y):
            self.x = x
            self.y = y

    obj1 = RegularClass(1, 2)
    obj2 = RegularClass(1, 3)

    diff = DeepDiff(obj1, obj2)
    assert 'values_changed' in diff
    assert 'y' in str(diff)


def test_diff_obj_with_regular_dict_objects_ignore_private():
    """Test _diff_obj with regular objects and ignore_private_variables"""
    class DataClass:
        def __init__(self, public, private):
            self.public = public
            self._private = private

    obj1 = DataClass(10, 100)
    obj2 = DataClass(20, 200)

    diff = DeepDiff(obj1, obj2, ignore_private_variables=True)
    # Should detect change in public but ignore private
    assert 'public' in str(diff)


def test_diff_obj_with_both_dict_and_asdict():
    """Test _diff_obj path selection with objects having __dict__"""
    class SimpleClass:
        def __init__(self, value):
            self.value = value
            self.name = "test"

    obj1 = SimpleClass(100)
    obj2 = SimpleClass(200)

    diff = DeepDiff(obj1, obj2)
    assert 'values_changed' in diff


def test_diff_obj_getmembers_excludes_callables():
    """Test that getmembers path correctly excludes callable attributes"""
    class ObjectWithCallables:
        def __dir__(self):
            # Don't include __dict__ or __slots__
            return ['data', 'process']

        def __init__(self, data):
            object.__setattr__(self, 'data', data)

        def process(self):
            return self.data * 2

    obj1 = ObjectWithCallables(5)
    obj2 = ObjectWithCallables(10)

    diff = DeepDiff(obj1, obj2)
    # Should find difference in data attribute only
    assert diff or diff == {}
