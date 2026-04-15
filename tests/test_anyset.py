import pytest
from deepdiff.anyset import AnySet


class TestAnySetInit:
    def test_init_empty(self):
        s = AnySet()
        assert len(s) == 0

    def test_init_with_hashable_items(self):
        s = AnySet([1, 2, 3])
        assert len(s) == 3

    def test_init_with_unhashable_items(self):
        s = AnySet([{"a": 1}, {"b": 2}])
        assert len(s) == 2

    def test_init_with_none_items(self):
        s = AnySet(None)
        assert len(s) == 0


class TestAnySetAdd:
    def test_add_hashable(self):
        s = AnySet()
        s.add(1)
        assert 1 in s

    def test_add_multiple_hashable(self):
        s = AnySet()
        s.add("a")
        s.add("b")
        assert len(s) == 2

    def test_add_unhashable_dict(self):
        s = AnySet()
        item = {"key": "value"}
        s.add(item)
        assert item in s

    def test_add_duplicate_unhashable(self):
        s = AnySet()
        item = {"key": "value"}
        s.add(item)
        s.add(item)
        assert len(s) == 1

    def test_add_unhashable_list(self):
        s = AnySet()
        item = [1, 2, 3]
        s.add(item)
        assert item in s


class TestAnySetContains:
    def test_contains_hashable_present(self):
        s = AnySet([1, 2, 3])
        assert 1 in s

    def test_contains_hashable_absent(self):
        s = AnySet([1, 2, 3])
        assert 4 not in s

    def test_contains_unhashable_present(self):
        s = AnySet()
        item = {"x": 10}
        s.add(item)
        assert {"x": 10} in s

    def test_contains_unhashable_absent(self):
        s = AnySet()
        s.add({"x": 10})
        assert {"x": 99} not in s


class TestAnySetPop:
    def test_pop_from_hashable_set(self):
        s = AnySet([1, 2])
        item = s.pop()
        assert item in [1, 2]
        assert len(s) == 1

    def test_pop_from_unhashable_only(self):
        s = AnySet()
        s.add({"a": 1})
        item = s.pop()
        assert item == {"a": 1}

    def test_pop_prefers_set(self):
        s = AnySet([42])
        item = s.pop()
        assert item == 42


class TestAnySetEq:
    def test_eq_empty(self):
        s = AnySet()
        from deepdiff.helper import dict_, SetOrdered
        assert s == (SetOrdered(), dict_())

    def test_eq_with_hashable(self):
        s = AnySet([1, 2])
        from deepdiff.helper import dict_, SetOrdered
        expected_set = SetOrdered([1, 2])
        assert s == (expected_set, dict_())

    def test_neq(self):
        s = AnySet([1])
        from deepdiff.helper import dict_, SetOrdered
        assert not (s == (SetOrdered([2]), dict_()))


class TestAnySetRepr:
    def test_repr_empty(self):
        s = AnySet()
        r = repr(s)
        assert "AnySet" in r

    def test_repr_with_items(self):
        s = AnySet([1])
        r = repr(s)
        assert "AnySet" in r


class TestAnySetLen:
    def test_len_empty(self):
        s = AnySet()
        assert len(s) == 0

    def test_len_mixed(self):
        s = AnySet([1])
        s.add({"a": 1})
        assert len(s) == 2


class TestAnySetIter:
    def test_iter_hashable(self):
        s = AnySet([1, 2, 3])
        items = list(s)
        assert sorted(items) == [1, 2, 3]

    def test_iter_unhashable(self):
        s = AnySet()
        s.add({"a": 1})
        items = list(s)
        assert items == [{"a": 1}]

    def test_iter_mixed(self):
        s = AnySet([1])
        s.add({"x": 2})
        items = list(s)
        assert 1 in items
        assert {"x": 2} in items


class TestAnySetBool:
    def test_bool_empty_is_false(self):
        s = AnySet()
        assert not s

    def test_bool_with_hashable_is_true(self):
        s = AnySet([1])
        assert s

    def test_bool_with_unhashable_is_true(self):
        s = AnySet()
        s.add({"a": 1})
        assert s
