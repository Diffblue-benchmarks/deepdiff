import pytest
from deepdiff.anyset import AnySet


class TestAnySetInit:
    """Test AnySet initialization"""

    def test_init_empty(self):
        """Test creating an empty AnySet"""
        anyset = AnySet()
        assert len(anyset) == 0
        assert not anyset

    def test_init_with_hashable_items(self):
        """Test creating AnySet with hashable items"""
        anyset = AnySet([1, 2, 3, 'a', 'b'])
        assert len(anyset) == 5
        assert 1 in anyset
        assert 'a' in anyset

    def test_init_with_nonhashable_items(self):
        """Test creating AnySet with non-hashable items"""
        anyset = AnySet([[1, 2], [3, 4], {'a': 1}])
        assert len(anyset) == 3
        assert [1, 2] in anyset
        assert {'a': 1} in anyset

    def test_init_with_mixed_items(self):
        """Test creating AnySet with mixed hashable and non-hashable items"""
        anyset = AnySet([1, [2, 3], 'test', {'key': 'value'}])
        assert len(anyset) == 4
        assert 1 in anyset
        assert [2, 3] in anyset
        assert 'test' in anyset
        assert {'key': 'value'} in anyset


class TestAnySetAdd:
    """Test AnySet add method"""

    def test_add_hashable_item(self):
        """Test adding a hashable item"""
        anyset = AnySet()
        anyset.add(1)
        assert 1 in anyset
        assert len(anyset) == 1

    def test_add_multiple_hashable_items(self):
        """Test adding multiple hashable items"""
        anyset = AnySet()
        anyset.add(1)
        anyset.add('test')
        anyset.add(3.14)
        assert len(anyset) == 3
        assert 1 in anyset
        assert 'test' in anyset
        assert 3.14 in anyset

    def test_add_nonhashable_item(self):
        """Test adding a non-hashable item (list)"""
        anyset = AnySet()
        anyset.add([1, 2, 3])
        assert [1, 2, 3] in anyset
        assert len(anyset) == 1

    def test_add_nonhashable_dict(self):
        """Test adding a non-hashable item (dict)"""
        anyset = AnySet()
        anyset.add({'key': 'value', 'number': 42})
        assert {'key': 'value', 'number': 42} in anyset
        assert len(anyset) == 1

    def test_add_duplicate_hashable(self):
        """Test adding duplicate hashable items"""
        anyset = AnySet()
        anyset.add(5)
        anyset.add(5)
        assert len(anyset) == 1

    def test_add_duplicate_nonhashable(self):
        """Test adding duplicate non-hashable items"""
        anyset = AnySet()
        anyset.add([1, 2])
        anyset.add([1, 2])
        assert len(anyset) == 1


class TestAnySetContains:
    """Test AnySet __contains__ method"""

    def test_contains_hashable_present(self):
        """Test checking for hashable item that is present"""
        anyset = AnySet([1, 2, 3])
        assert 2 in anyset

    def test_contains_hashable_absent(self):
        """Test checking for hashable item that is absent"""
        anyset = AnySet([1, 2, 3])
        assert 5 not in anyset

    def test_contains_nonhashable_present(self):
        """Test checking for non-hashable item that is present"""
        anyset = AnySet([[1, 2], [3, 4]])
        assert [1, 2] in anyset

    def test_contains_nonhashable_absent(self):
        """Test checking for non-hashable item that is absent"""
        anyset = AnySet([[1, 2], [3, 4]])
        assert [5, 6] not in anyset

    def test_contains_dict_present(self):
        """Test checking for dict that is present"""
        anyset = AnySet([{'a': 1}, {'b': 2}])
        assert {'a': 1} in anyset

    def test_contains_dict_absent(self):
        """Test checking for dict that is absent"""
        anyset = AnySet([{'a': 1}, {'b': 2}])
        assert {'c': 3} not in anyset


class TestAnySetPop:
    """Test AnySet pop method"""

    def test_pop_from_hashable_set(self):
        """Test popping from set with hashable items"""
        anyset = AnySet([1, 2, 3])
        popped = anyset.pop()
        assert popped in [1, 2, 3]
        assert len(anyset) == 2

    def test_pop_from_nonhashable_set(self):
        """Test popping from set with non-hashable items"""
        anyset = AnySet([[1, 2], [3, 4]])
        popped = anyset.pop()
        assert popped in [[1, 2], [3, 4]]
        assert len(anyset) == 1

    def test_pop_until_empty(self):
        """Test popping all items until empty"""
        anyset = AnySet([1, 2])
        anyset.pop()
        anyset.pop()
        assert len(anyset) == 0
        assert not anyset

    def test_pop_from_mixed_set(self):
        """Test popping from set with mixed items"""
        anyset = AnySet([1, [2, 3]])
        first = anyset.pop()
        assert first in [1, [2, 3]]
        assert len(anyset) == 1
        second = anyset.pop()
        assert second in [1, [2, 3]]
        assert len(anyset) == 0


class TestAnySetEquality:
    """Test AnySet __eq__ method"""

    def test_equality_empty_sets(self):
        """Test equality of two empty sets"""
        anyset1 = AnySet()
        anyset2 = AnySet()
        assert anyset1 == (anyset2._set, anyset2._hash_to_objects)

    def test_equality_with_hashable_items(self):
        """Test equality with hashable items"""
        anyset1 = AnySet([1, 2, 3])
        anyset2 = AnySet([1, 2, 3])
        assert anyset1 == (anyset2._set, anyset2._hash_to_objects)

    def test_equality_with_nonhashable_items(self):
        """Test equality with non-hashable items"""
        anyset1 = AnySet([[1, 2], [3, 4]])
        anyset2 = AnySet([[1, 2], [3, 4]])
        assert anyset1 == (anyset2._set, anyset2._hash_to_objects)


class TestAnySetRepr:
    """Test AnySet __repr__ method"""

    def test_repr_empty(self):
        """Test string representation of empty set"""
        anyset = AnySet()
        repr_str = repr(anyset)
        assert "< AnySet" in repr_str
        assert ">" in repr_str

    def test_repr_with_items(self):
        """Test string representation with items"""
        anyset = AnySet([1, 2])
        repr_str = repr(anyset)
        assert "< AnySet" in repr_str
        assert ">" in repr_str


class TestAnySetLen:
    """Test AnySet __len__ method"""

    def test_len_empty(self):
        """Test length of empty set"""
        anyset = AnySet()
        assert len(anyset) == 0

    def test_len_with_hashable_items(self):
        """Test length with hashable items"""
        anyset = AnySet([1, 2, 3, 4, 5])
        assert len(anyset) == 5

    def test_len_with_nonhashable_items(self):
        """Test length with non-hashable items"""
        anyset = AnySet([[1], [2], [3]])
        assert len(anyset) == 3

    def test_len_with_mixed_items(self):
        """Test length with mixed items"""
        anyset = AnySet([1, [2, 3], 'test', {'key': 'val'}])
        assert len(anyset) == 4


class TestAnySetIter:
    """Test AnySet __iter__ method"""

    def test_iter_empty(self):
        """Test iterating over empty set"""
        anyset = AnySet()
        items = list(anyset)
        assert items == []

    def test_iter_hashable_items(self):
        """Test iterating over hashable items"""
        anyset = AnySet([1, 2, 3])
        items = list(anyset)
        assert len(items) == 3
        assert set(items) == {1, 2, 3}

    def test_iter_nonhashable_items(self):
        """Test iterating over non-hashable items"""
        anyset = AnySet([[1, 2], [3, 4]])
        items = list(anyset)
        assert len(items) == 2
        assert [1, 2] in items
        assert [3, 4] in items

    def test_iter_mixed_items(self):
        """Test iterating over mixed items"""
        anyset = AnySet([1, [2, 3], 'test'])
        items = list(anyset)
        assert len(items) == 3
        assert 1 in items
        assert [2, 3] in items
        assert 'test' in items

    def test_iter_order(self):
        """Test that iteration yields all items"""
        anyset = AnySet([1, 2, [3, 4], {'a': 5}])
        items = list(anyset)
        assert len(items) == 4


class TestAnySetBool:
    """Test AnySet __bool__ method"""

    def test_bool_empty(self):
        """Test boolean value of empty set"""
        anyset = AnySet()
        assert not anyset
        assert bool(anyset) is False

    def test_bool_with_hashable_items(self):
        """Test boolean value with hashable items"""
        anyset = AnySet([1])
        assert anyset
        assert bool(anyset) is True

    def test_bool_with_nonhashable_items(self):
        """Test boolean value with non-hashable items"""
        anyset = AnySet([[1, 2]])
        assert anyset
        assert bool(anyset) is True

    def test_bool_after_pop(self):
        """Test boolean value after popping items"""
        anyset = AnySet([1])
        assert anyset
        anyset.pop()
        assert not anyset
