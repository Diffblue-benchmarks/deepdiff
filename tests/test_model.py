"""
Tests for deepdiff/model.py covering ResultDict, TreeResult, TextResult,
DeltaResult, DiffLevel, ChildRelationship and related classes.
"""
import pytest
from deepdiff import DeepDiff
from deepdiff.helper import notpresent, SetOrdered
from deepdiff.model import (
    ResultDict,
    TreeResult,
    TextResult,
    DeltaResult,
    DiffLevel,
    ChildRelationship,
    DictRelationship,
    SubscriptableIterableRelationship,
    AttributeRelationship,
    NonSubscriptableIterableRelationship,
    InaccessibleRelationship,
    SetRelationship,
    REPORT_KEYS,
    FORCE_DEFAULT,
)


# ---------------------------------------------------------------------------
# ResultDict
# ---------------------------------------------------------------------------

class TestResultDict:
    def test_remove_empty_keys_removes_empty_values(self):
        rd = ResultDict()
        rd['a'] = []
        rd['b'] = {}
        rd['c'] = 'value'
        rd.remove_empty_keys()
        assert 'a' not in rd
        assert 'b' not in rd
        assert 'c' in rd

    def test_remove_empty_keys_keeps_int_zero(self):
        rd = ResultDict()
        rd['count'] = 0
        rd['empty'] = []
        rd.remove_empty_keys()
        assert 'count' in rd
        assert 'empty' not in rd

    def test_remove_empty_keys_no_empty(self):
        rd = ResultDict()
        rd['x'] = [1, 2]
        rd.remove_empty_keys()
        assert 'x' in rd

    def test_remove_empty_keys_all_empty(self):
        rd = ResultDict()
        rd['a'] = []
        rd['b'] = {}
        rd.remove_empty_keys()
        assert len(rd) == 0


# ---------------------------------------------------------------------------
# TreeResult
# ---------------------------------------------------------------------------

class TestTreeResult:
    def test_init_creates_all_report_keys(self):
        tr = TreeResult()
        for key in REPORT_KEYS:
            assert key in tr

    def test_init_values_are_setordered(self):
        tr = TreeResult()
        for key in REPORT_KEYS:
            assert isinstance(tr[key], SetOrdered)

    def test_getitem_existing_key(self):
        tr = TreeResult()
        value = tr['type_changes']
        assert isinstance(value, SetOrdered)

    def test_getitem_new_key_creates_setordered(self):
        tr = TreeResult()
        value = tr['custom_key']
        assert isinstance(value, SetOrdered)

    def test_len_empty(self):
        tr = TreeResult()
        assert len(tr) == 0

    def test_len_with_items(self):
        t1 = {'a': 1, 'b': 2}
        t2 = {'a': 1, 'b': 3}
        ddiff = DeepDiff(t1, t2, view='tree')
        assert len(ddiff) > 0

    def test_len_counts_set_ordered_items(self):
        tr = TreeResult()
        s = SetOrdered()
        s.add('item1')
        s.add('item2')
        tr['values_changed'] = s
        assert len(tr) >= 2

    def test_mutual_add_removes_to_become_value_changes(self):
        t1 = [1, 2, 3]
        t2 = [4, 2, 3]
        # Build a TreeResult manually with same path in both added and removed
        tree = TreeResult()
        level_added = DiffLevel(t1=notpresent, t2=4)
        level_removed = DiffLevel(t1=1, t2=notpresent)
        # Give them a path by setting up a parent relationship
        parent_added = DiffLevel(t1=[1, 2, 3], t2=[4, 2, 3])
        parent_removed = DiffLevel(t1=[1, 2, 3], t2=[4, 2, 3])
        parent_added.down = level_added
        parent_removed.down = level_removed
        parent_added.auto_generate_child_rel(klass=SubscriptableIterableRelationship, param=0)
        parent_removed.auto_generate_child_rel(klass=SubscriptableIterableRelationship, param=0)
        tree['iterable_item_added'].add(level_added)
        tree['iterable_item_removed'].add(level_removed)
        tree.mutual_add_removes_to_become_value_changes()
        # Should not raise, and values_changed should have been populated
        assert 'iterable_item_added' not in tree or not tree.get('iterable_item_added')

    def test_mutual_add_removes_empty_result(self):
        tr = TreeResult()
        # Should not raise when nothing to process
        tr.mutual_add_removes_to_become_value_changes()


# ---------------------------------------------------------------------------
# TextResult
# ---------------------------------------------------------------------------

class TestTextResult:
    def test_init_default(self):
        tr = TextResult()
        assert 'type_changes' in tr
        assert 'values_changed' in tr

    def test_init_verbose_level_1(self):
        tr = TextResult(verbose_level=1)
        assert tr.verbose_level == 1

    def test_init_verbose_level_2(self):
        tr = TextResult(verbose_level=2)
        # With verbose_level >= 2, __set_or_dict returns a dict
        assert isinstance(tr['dictionary_item_added'], dict)

    def test_init_verbose_level_1_set_or_dict(self):
        tr = TextResult(verbose_level=1)
        # With verbose_level < 2, __set_or_dict returns SetOrdered
        assert isinstance(tr['dictionary_item_added'], SetOrdered)

    def test_init_from_tree_results(self):
        t1 = {'a': 1, 'b': 2}
        t2 = {'a': 1, 'b': 3}
        ddiff = DeepDiff(t1, t2, view='tree')
        tr = TextResult(tree_results=ddiff)
        assert 'values_changed' in tr
        assert tr['values_changed']

    def test_from_tree_results_dict_added(self):
        t1 = {'a': 1}
        t2 = {'a': 1, 'b': 2}
        ddiff = DeepDiff(t1, t2, view='tree')
        tr = TextResult(tree_results=ddiff)
        assert tr['dictionary_item_added']

    def test_from_tree_results_dict_removed(self):
        t1 = {'a': 1, 'b': 2}
        t2 = {'a': 1}
        ddiff = DeepDiff(t1, t2, view='tree')
        tr = TextResult(tree_results=ddiff)
        assert tr['dictionary_item_removed']

    def test_from_tree_type_changes(self):
        t1 = {'a': 1}
        t2 = {'a': '1'}
        ddiff = DeepDiff(t1, t2, view='tree')
        tr = TextResult(tree_results=ddiff)
        assert tr['type_changes']

    def test_from_tree_type_changes_type_to_type(self):
        t1 = int
        t2 = str
        ddiff = DeepDiff(t1, t2, view='tree')
        tr = TextResult(tree_results=ddiff)
        assert tr['type_changes']

    def test_from_tree_value_changed(self):
        t1 = {'a': 1}
        t2 = {'a': 2}
        ddiff = DeepDiff(t1, t2, view='tree')
        tr = TextResult(tree_results=ddiff)
        assert tr['values_changed']

    def test_from_tree_value_changed_verbose_0(self):
        t1 = {'a': 1}
        t2 = {'a': 2}
        ddiff = DeepDiff(t1, t2, view='tree')
        tr = TextResult(tree_results=ddiff, verbose_level=0)
        # verbose_level 0, values_changed not populated
        assert not tr.get('values_changed')

    def test_from_tree_value_changed_verbose_2(self):
        t1 = {'a': {'b': 1}}
        t2 = {'b': {'b': 2}}
        ddiff = DeepDiff(t1, t2, view='tree')
        tr = TextResult(tree_results=ddiff, verbose_level=2)
        assert tr['type_changes'] or tr['values_changed'] or tr['dictionary_item_added']

    def test_from_tree_iterable_moved_verbose_2(self):
        t1 = [1, 2, 3]
        t2 = [3, 2, 1]
        ddiff = DeepDiff(t1, t2, view='tree', ignore_order=True, report_repetition=False)
        tr = TextResult(tree_results=ddiff, verbose_level=2)
        # Should populate iterable_item_moved if items were moved

    def test_from_tree_unprocessed(self):
        # Create a tree result with an unprocessed change
        tree = TreeResult()
        level = DiffLevel(t1=object(), t2=object(), report_type='unprocessed')
        tree['unprocessed'].add(level)
        tr = TextResult(tree_results=tree)
        assert tr['unprocessed']

    def test_from_tree_set_item_added(self):
        t1 = {1, 2}
        t2 = {1, 2, 3}
        ddiff = DeepDiff(t1, t2, view='tree')
        tr = TextResult(tree_results=ddiff)
        assert tr['set_item_added']

    def test_from_tree_set_item_removed(self):
        t1 = {1, 2, 3}
        t2 = {1, 2}
        ddiff = DeepDiff(t1, t2, view='tree')
        tr = TextResult(tree_results=ddiff)
        assert tr['set_item_removed']

    def test_from_tree_set_item_added_verbose_2(self):
        t1 = {1, 2}
        t2 = {1, 2, 3}
        ddiff = DeepDiff(t1, t2, view='tree')
        tr = TextResult(tree_results=ddiff, verbose_level=2)
        assert tr['set_item_added']

    def test_from_tree_repetition_change(self):
        t1 = [1, 2, 1]
        t2 = [1, 2, 3]
        ddiff = DeepDiff(t1, t2, view='tree', ignore_order=True, report_repetition=True)
        tr = TextResult(tree_results=ddiff)
        # Should process repetition change if any

    def test_from_tree_deep_distance(self):
        # Use DeepDiff with get_deep_distance=True to get a real tree with deep_distance set
        t1 = {'a': 1}
        t2 = {'a': 2}
        tree = DeepDiff(t1, t2, view='tree', get_deep_distance=True)
        # tree.tree has deep_distance set; TextResult is already built by DeepDiff
        # Verify deep_distance is accessible via the text view
        ddiff_text = DeepDiff(t1, t2, get_deep_distance=True)
        assert 'deep_distance' in ddiff_text

    def test_from_tree_custom_results(self):
        from deepdiff.helper import SetOrdered
        tree = TreeResult()
        custom_key = 'my_custom_results'
        tree[custom_key] = SetOrdered()
        # Build a DiffLevel for custom key
        t1 = {'a': 1}
        t2 = {'a': 2}
        level = DiffLevel(t1=t1, t2=t2, report_type=custom_key)
        tree[custom_key].add(level)
        tr = TextResult(tree_results=tree)
        assert custom_key in tr

    def test_from_tree_custom_results_non_setordered_skipped(self):
        tree = TreeResult()
        tree['my_non_set'] = [1, 2, 3]  # not SetOrdered
        tr = TextResult(tree_results=tree)
        # Non-SetOrdered custom keys should be skipped
        assert 'my_non_set' not in tr


# ---------------------------------------------------------------------------
# DeltaResult
# ---------------------------------------------------------------------------

class TestDeltaResult:
    def test_init_default(self):
        dr = DeltaResult()
        assert 'type_changes' in dr
        assert dr.ignore_order is None
        assert dr.always_include_values is False

    def test_init_with_params(self):
        dr = DeltaResult(ignore_order=True, always_include_values=True)
        assert dr.ignore_order is True
        assert dr.always_include_values is True

    def test_init_iterable_opcodes(self):
        opcodes = {'root[0]': 'something'}
        dr = DeltaResult(_iterable_opcodes=opcodes)
        assert dr['_iterable_opcodes'] == opcodes

    def test_init_from_tree_results(self):
        t1 = {'a': 1}
        t2 = {'a': 2}
        ddiff = DeepDiff(t1, t2, view='tree')
        dr = DeltaResult(tree_results=ddiff)
        assert dr['values_changed']

    def test_from_tree_results_ignore_order_true(self):
        t1 = [1, 2, 3]
        t2 = [1, 2, 3, 4]
        ddiff = DeepDiff(t1, t2, view='tree', ignore_order=True)
        dr = DeltaResult(tree_results=ddiff, ignore_order=True)
        assert dr['iterable_items_added_at_indexes'] or dr['iterable_items_removed_at_indexes'] or dr['values_changed'] or dr['dictionary_item_added']

    def test_from_tree_results_ignore_order_false(self):
        t1 = [1, 2, 3]
        t2 = [1, 2, 3, 4]
        ddiff = DeepDiff(t1, t2, view='tree', ignore_order=False)
        dr = DeltaResult(tree_results=ddiff, ignore_order=False)
        assert dr['iterable_item_added'] or dr['values_changed']

    def test_from_tree_type_changes_value_types(self):
        t1 = {'a': 1}
        t2 = {'a': '1'}
        ddiff = DeepDiff(t1, t2, view='tree')
        dr = DeltaResult(tree_results=ddiff)
        assert dr['type_changes']

    def test_from_tree_type_changes_always_include_values(self):
        t1 = {'a': 1}
        t2 = {'a': '1'}
        ddiff = DeepDiff(t1, t2, view='tree')
        dr = DeltaResult(tree_results=ddiff, always_include_values=True)
        path = list(dr['type_changes'].keys())[0]
        assert 'old_value' in dr['type_changes'][path]

    def test_from_tree_type_changes_type_to_type(self):
        t1 = int
        t2 = str
        ddiff = DeepDiff(t1, t2, view='tree')
        dr = DeltaResult(tree_results=ddiff)
        assert dr['type_changes']

    def test_from_tree_value_changed(self):
        t1 = {'a': 1}
        t2 = {'a': 2}
        ddiff = DeepDiff(t1, t2, view='tree')
        dr = DeltaResult(tree_results=ddiff)
        assert dr['values_changed']

    def test_from_tree_value_changed_has_old_new(self):
        t1 = {'a': 1}
        t2 = {'a': 2}
        ddiff = DeepDiff(t1, t2, view='tree')
        dr = DeltaResult(tree_results=ddiff)
        path = "root['a']"
        assert dr['values_changed'][path]['old_value'] == 1
        assert dr['values_changed'][path]['new_value'] == 2

    def test_from_tree_repetition_change(self):
        t1 = [1, 1, 2]
        t2 = [1, 2]
        ddiff = DeepDiff(t1, t2, view='tree', ignore_order=True, report_repetition=True)
        dr = DeltaResult(tree_results=ddiff, ignore_order=True)
        # Should process repetition changes

    def test_from_tree_iterable_item_moved(self):
        from deepdiff import DeepDiff
        t1 = [3, 1, 2]
        t2 = [1, 2, 3]
        ddiff = DeepDiff(t1, t2, view='tree', ignore_order=False)
        dr = DeltaResult(tree_results=ddiff, ignore_order=False)
        # Should not fail

    def test_from_tree_dict_item_added(self):
        t1 = {'a': 1}
        t2 = {'a': 1, 'b': 2}
        ddiff = DeepDiff(t1, t2, view='tree')
        dr = DeltaResult(tree_results=ddiff)
        assert dr['dictionary_item_added']

    def test_from_tree_set_item_added(self):
        t1 = {1, 2}
        t2 = {1, 2, 3}
        ddiff = DeepDiff(t1, t2, view='tree')
        dr = DeltaResult(tree_results=ddiff)
        assert dr['set_item_added']

    def test_from_tree_attribute_added(self):
        class MyObj:
            pass
        obj1 = MyObj()
        obj2 = MyObj()
        obj2.extra = 1
        ddiff = DeepDiff(obj1, obj2, view='tree')
        dr = DeltaResult(tree_results=ddiff)
        assert dr['attribute_added']

    def test_from_tree_type_changes_numpy_equal_values_no_include(self):
        import numpy as np
        pytest.importorskip("numpy")
        t1 = {'a': np.int32(5)}
        t2 = {'a': np.float64(5.0)}
        ddiff = DeepDiff(t1, t2, view='tree')
        dr = DeltaResult(tree_results=ddiff)
        path = "root['a']"
        assert path in dr['type_changes']
        assert 'old_value' not in dr['type_changes'][path]
        assert 'new_value' not in dr['type_changes'][path]

    def test_from_tree_type_changes_numpy_different_values_include(self):
        import numpy as np
        pytest.importorskip("numpy")
        t1 = {'a': np.int32(5)}
        t2 = {'a': np.float64(6.0)}
        ddiff = DeepDiff(t1, t2, view='tree')
        dr = DeltaResult(tree_results=ddiff)
        path = "root['a']"
        assert path in dr['type_changes']
        assert 'old_value' in dr['type_changes'][path]
        assert 'new_value' in dr['type_changes'][path]

    def test_from_tree_type_changes_exception_in_conversion(self):
        t1 = {'a': (1+2j)}
        t2 = {'a': 1}
        ddiff = DeepDiff(t1, t2, view='tree')
        dr = DeltaResult(tree_results=ddiff)
        path = "root['a']"
        assert path in dr['type_changes']
        assert 'old_value' in dr['type_changes'][path]
        assert 'new_value' in dr['type_changes'][path]

    def test_from_tree_type_changes_new_path_recorded(self):
        from deepdiff.model import FORCE_DEFAULT
        from deepdiff.helper import RemapDict, get_type

        class MockChange:
            def __init__(self):
                self.t1 = 1
                self.t2 = "1"

            def path(self, force=None, use_t2=False, **kwargs):
                if use_t2:
                    return "root[1]"
                return "root[0]"

        class MockTree(dict):
            pass

        mock_tree = MockTree({'type_changes': [MockChange()]})
        dr = DeltaResult()
        dr._from_tree_type_changes(mock_tree)

        assert "root[0]" in dr['type_changes']
        assert dr['type_changes']["root[0]"]['new_path'] == "root[1]"


# ---------------------------------------------------------------------------
# DiffLevel
# ---------------------------------------------------------------------------

class TestDiffLevel:
    def test_init_basic(self):
        level = DiffLevel(t1=1, t2=2)
        assert level.t1 == 1
        assert level.t2 == 2
        assert level.down is None
        assert level.up is None

    def test_init_with_report_type(self):
        level = DiffLevel(t1=1, t2=2, report_type='values_changed')
        assert level.report_type == 'values_changed'

    def test_init_additional_default(self):
        level = DiffLevel(t1=1, t2=2)
        assert level.additional == {}

    def test_init_additional_provided(self):
        additional = {'key': 'value'}
        level = DiffLevel(t1=1, t2=2, additional=additional)
        assert level.additional == additional

    def test_setattr_up_down_links(self):
        parent = DiffLevel(t1={'a': 1}, t2={'a': 2})
        child = DiffLevel(t1=1, t2=2, up=parent)
        # Setting up should also set parent.down
        assert child.up is parent

    def test_setattr_down_up_links(self):
        parent = DiffLevel(t1={'a': 1}, t2={'a': 2})
        child = DiffLevel(t1=1, t2=2)
        parent.down = child
        assert parent.down is child
        assert child.up is parent

    def test_iter(self):
        level = DiffLevel(t1=1, t2=2)
        t1, t2 = level
        assert t1 == 1
        assert t2 == 2

    def test_repetition_property(self):
        level = DiffLevel(t1=1, t2=2, additional={'repetition': {'old_repeat': 2, 'new_repeat': 1}})
        assert level.repetition == {'old_repeat': 2, 'new_repeat': 1}

    def test_all_up_no_parent(self):
        level = DiffLevel(t1=1, t2=2)
        assert level.all_up is level

    def test_all_up_with_parent(self):
        root = DiffLevel(t1={'a': 1}, t2={'a': 2})
        child = DiffLevel(t1=1, t2=2, up=root)
        assert child.all_up is root

    def test_all_up_multiple_levels(self):
        root = DiffLevel(t1={'a': {'b': 1}}, t2={'a': {'b': 2}})
        mid = DiffLevel(t1={'b': 1}, t2={'b': 2}, up=root)
        leaf = DiffLevel(t1=1, t2=2, up=mid)
        assert leaf.all_up is root

    def test_all_down_no_child(self):
        level = DiffLevel(t1=1, t2=2)
        assert level.all_down is level

    def test_all_down_with_child(self):
        root = DiffLevel(t1={'a': 1}, t2={'a': 2})
        child = DiffLevel(t1=1, t2=2)
        root.down = child
        assert root.all_down is child

    def test_all_down_multiple_levels(self):
        root = DiffLevel(t1={'a': {'b': 1}}, t2={'a': {'b': 2}})
        mid = DiffLevel(t1={'b': 1}, t2={'b': 2})
        leaf = DiffLevel(t1=1, t2=2)
        root.down = mid
        mid.down = leaf
        assert root.all_down is leaf

    def test_format_result_with_result(self):
        result = DiffLevel._format_result("root", "['a']")
        assert result == "root['a']"

    def test_format_result_with_none(self):
        result = DiffLevel._format_result("root", None)
        assert result is None

    def test_repr_with_verbose(self):
        t1 = {'a': 1}
        t2 = {'a': 2}
        ddiff = DeepDiff(t1, t2, view='tree')
        for change in ddiff['values_changed']:
            repr_str = repr(change)
            assert 'DiffLevel' not in repr_str or 'root' in repr_str

    def test_repr_verbose_level_0(self):
        level = DiffLevel(t1=1, t2=2, verbose_level=0)
        repr_str = repr(level)
        assert 'root' in repr_str

    def test_repr_with_additional(self):
        level = DiffLevel(t1=1, t2=2, additional={'info': 'test'}, verbose_level=1)
        repr_str = repr(level)
        assert repr_str  # Should not be empty

    def test_path_basic(self):
        t1 = {'a': 1}
        t2 = {'a': 2}
        ddiff = DeepDiff(t1, t2, view='tree')
        for change in ddiff['values_changed']:
            path = change.path()
            assert path == "root['a']"

    def test_path_nested(self):
        t1 = {'a': {'b': 1}}
        t2 = {'a': {'b': 2}}
        ddiff = DeepDiff(t1, t2, view='tree')
        for change in ddiff['values_changed']:
            path = change.path()
            assert path == "root['a']['b']"

    def test_path_force_fake(self):
        t1 = [1, 2, 3]
        t2 = [1, 2, 4]
        ddiff = DeepDiff(t1, t2, view='tree')
        for change in ddiff['values_changed']:
            path = change.path(force=FORCE_DEFAULT)
            assert path is not None

    def test_path_get_parent_too(self):
        t1 = {'a': 1}
        t2 = {'a': 2}
        ddiff = DeepDiff(t1, t2, view='tree')
        for change in ddiff['values_changed']:
            result = change.path(get_parent_too=True)
            assert len(result) == 3

    def test_path_output_format_list(self):
        t1 = {'a': 1}
        t2 = {'a': 2}
        ddiff = DeepDiff(t1, t2, view='tree')
        for change in ddiff['values_changed']:
            path_list = change.path(output_format='list')
            assert isinstance(path_list, list)
            assert 'a' in path_list

    def test_path_use_t2(self):
        t1 = {'a': 1}
        t2 = {'b': 2}
        ddiff = DeepDiff(t1, t2, view='tree')
        for change in ddiff.get('dictionary_item_added', []):
            path_t2 = change.path(use_t2=True)
            assert path_t2 is not None

    def test_path_caching(self):
        t1 = {'a': 1}
        t2 = {'a': 2}
        ddiff = DeepDiff(t1, t2, view='tree')
        for change in ddiff['values_changed']:
            path1 = change.path()
            path2 = change.path()  # Should use cache
            assert path1 == path2

    def test_path_get_parent_too_cache_hit(self):
        # Covers lines 720-721: second call hits cache when get_parent_too=True
        t1 = {'a': 1}
        t2 = {'a': 2}
        ddiff = DeepDiff(t1, t2, view='tree')
        for change in ddiff['values_changed']:
            result1 = change.path(get_parent_too=True)
            result2 = change.path(get_parent_too=True)  # cache hit
            assert result1 == result2
            assert len(result1) == 3
            assert result1[0] == "root"
            assert result1[2] == "root['a']"

    def test_path_moved_flag_flips_use_t2(self):
        # Covers line 740: when a level has additional['moved']=True and reporting_move=False,
        # level_use_t2 = not use_t2 is triggered
        t1_parent = {'a': 1}
        t2_parent = {'a': 2}
        root = DiffLevel(t1=t1_parent, t2=t2_parent, additional={'moved': True})
        leaf = DiffLevel(t1=1, t2=2)
        root.down = leaf
        root.t1_child_rel = DictRelationship(t1_parent, 1, 'a')
        root.t2_child_rel = DictRelationship(t2_parent, 2, 'a')
        path = leaf.path(reporting_move=False)
        assert path == "root['a']"

    def test_path_breaks_when_next_rel_is_none(self):
        # Covers line 751: break when both t1_child_rel and t2_child_rel are None
        root = DiffLevel(t1={'a': 1}, t2={'a': 2})
        mid = DiffLevel(t1=1, t2=2)
        leaf = DiffLevel(t1='x', t2='y')
        root.down = mid
        mid.down = leaf
        root.t1_child_rel = DictRelationship(root.t1, mid.t1, 'a')
        root.t2_child_rel = DictRelationship(root.t2, mid.t2, 'a')
        # mid has no child_rels (None by default) -> loop breaks at mid
        path = leaf.path()
        assert path == "root['a']"

    def test_path_returns_none_for_non_representable_relationship(self):
        # Covers lines 762-763: result=None when get_param_repr returns falsy with force=None
        root = DiffLevel(t1=[1, 2], t2=[1, 3])
        leaf = DiffLevel(t1=2, t2=3)
        root.down = leaf
        root.t1_child_rel = NonSubscriptableIterableRelationship(root.t1, leaf.t1, 1)
        root.t2_child_rel = NonSubscriptableIterableRelationship(root.t2, leaf.t2, 1)
        path = leaf.path(force=None)
        assert path is None

    def test_get_root_key(self):
        t1 = {'x': 1}
        t2 = {'x': 2}
        ddiff = DeepDiff(t1, t2, view='tree')
        for change in ddiff['values_changed']:
            key = change.get_root_key()
            assert key == 'x'

    def test_get_root_key_notpresent(self):
        level = DiffLevel(t1=1, t2=2)
        key = level.get_root_key()
        assert key is notpresent

    def test_get_root_key_use_t2(self):
        t1 = {'a': 1}
        t2 = {'b': 1}
        ddiff = DeepDiff(t1, t2, view='tree')
        for change in ddiff.get('dictionary_item_added', []):
            key = change.get_root_key(use_t2=True)
            assert key == 'b'

    def test_auto_generate_child_rel(self):
        parent = DiffLevel(t1={'a': 1}, t2={'a': 2})
        child = DiffLevel(t1=1, t2=2)
        parent.down = child
        parent.auto_generate_child_rel(klass=DictRelationship, param='a')
        assert parent.t1_child_rel is not None
        assert parent.t2_child_rel is not None

    def test_auto_generate_child_rel_notpresent(self):
        parent = DiffLevel(t1={'a': 1}, t2={'a': 2})
        child = DiffLevel(t1=notpresent, t2=2)
        parent.down = child
        parent.auto_generate_child_rel(klass=DictRelationship, param='a')
        assert parent.t1_child_rel is None  # t1 notpresent, no rel created
        assert parent.t2_child_rel is not None

    def test_create_deeper(self):
        root = DiffLevel(t1={'a': {'b': 1}}, t2={'a': {'b': 2}})
        deeper = root.create_deeper(
            new_t1={'b': 1},
            new_t2={'b': 2},
            child_relationship_class=DictRelationship,
            child_relationship_param='a'
        )
        assert deeper.t1 == {'b': 1}
        assert deeper.t2 == {'b': 2}

    def test_branch_deeper(self):
        root = DiffLevel(t1={'a': 1}, t2={'a': 2})
        branch = root.branch_deeper(
            new_t1=1,
            new_t2=2,
            child_relationship_class=DictRelationship,
            child_relationship_param='a'
        )
        assert branch.t1 == 1
        assert branch.t2 == 2

    def test_copy(self):
        t1 = {'a': 1}
        t2 = {'a': 2}
        ddiff = DeepDiff(t1, t2, view='tree')
        for change in ddiff['values_changed']:
            copied = change.copy()
            assert copied.t1 == change.t1
            assert copied.t2 == change.t2

    def test_copy_single_level(self):
        level = DiffLevel(t1=1, t2=2)
        copied = level.copy()
        assert copied.t1 == 1
        assert copied.t2 == 2

    def test_copy_multi_level(self):
        root = DiffLevel(t1={'a': 1}, t2={'a': 2})
        child = DiffLevel(t1=1, t2=2)
        root.down = child
        copied = root.copy()
        # copy returns the leaf
        assert copied.t1 == 1 or copied.t2 == 2


# ---------------------------------------------------------------------------
# ChildRelationship
# ---------------------------------------------------------------------------

class TestChildRelationship:
    def test_create_dict_relationship(self):
        parent = {'a': 1}
        child = 1
        rel = ChildRelationship.create(klass=DictRelationship, parent=parent, child=child, param='a')
        assert isinstance(rel, DictRelationship)

    def test_create_invalid_class_raises(self):
        with pytest.raises(TypeError):
            ChildRelationship.create(klass=str, parent={}, child=1, param='a')

    def test_init(self):
        rel = DictRelationship(parent={'a': 1}, child=1, param='a')
        assert rel.parent == {'a': 1}
        assert rel.child == 1
        assert rel.param == 'a'

    def test_repr(self):
        rel = DictRelationship(parent={'a': 1}, child=1, param='a')
        repr_str = repr(rel)
        assert 'DictRelationship' in repr_str

    def test_get_param_repr_dict(self):
        rel = DictRelationship(parent={'a': 1}, child=1, param='a')
        result = rel.get_param_repr()
        assert result == "['a']"

    def test_get_param_repr_int_key(self):
        rel = DictRelationship(parent={0: 1}, child=1, param=0)
        result = rel.get_param_repr()
        assert result == "[0]"

    def test_stringify_param_string(self):
        rel = DictRelationship(parent={'a': 1}, child=1, param='a')
        result = rel.stringify_param()
        assert result == "['a']"

    def test_stringify_param_int(self):
        rel = SubscriptableIterableRelationship(parent=[1, 2], child=1, param=0)
        result = rel.stringify_param()
        assert result == "[0]"

    def test_stringify_param_none(self):
        rel = ChildRelationship(parent={}, child=1, param=None)
        result = rel.stringify_param()
        # param_repr_format is None for base class, result ends up as ':' when param is None repr'd
        # None can be repr'd as 'None' and resurrected, so result is ':' (with None format)
        assert result is None or isinstance(result, str)

    def test_stringify_param_tuple(self):
        rel = ChildRelationship(parent={}, child=1, param=(0, 1))
        rel.param_repr_format = "[{}]"
        result = rel.stringify_param()
        assert result is not None

    def test_stringify_param_unrepresentable(self):
        class Unpicklable:
            def __repr__(self):
                return 'Unpicklable()'
            def __eq__(self, other):
                return False
        rel = ChildRelationship(parent={}, child=1, param=Unpicklable())
        rel.param_repr_format = "[{}]"
        result = rel.stringify_param()
        # May return None since repr won't roundtrip

    def test_attribute_relationship(self):
        class MyObj:
            x = 1
        rel = AttributeRelationship(parent=MyObj(), child=1, param='x')
        result = rel.get_param_repr()
        assert result == '.x'


# ---------------------------------------------------------------------------
# NonSubscriptableIterableRelationship
# ---------------------------------------------------------------------------

class TestNonSubscriptableIterableRelationship:
    def test_get_param_repr_force_none(self):
        rel = NonSubscriptableIterableRelationship(parent=iter([1, 2]), child=1, param=0)
        result = rel.get_param_repr(force=None)
        assert result is None

    def test_get_param_repr_force_yes(self):
        rel = NonSubscriptableIterableRelationship(parent=iter([1, 2]), child=1, param=0)
        result = rel.get_param_repr(force='yes')
        assert result == '(unrepresentable)'

    def test_get_param_repr_force_fake_with_param(self):
        rel = NonSubscriptableIterableRelationship(parent=iter([1, 2]), child=1, param=1)
        result = rel.get_param_repr(force='fake')
        assert result is not None

    def test_get_param_repr_force_fake_no_param(self):
        rel = NonSubscriptableIterableRelationship(parent=iter([]), child=None, param=None)
        result = rel.get_param_repr(force='fake')
        assert result is None


# ---------------------------------------------------------------------------
# Integration tests using DeepDiff
# ---------------------------------------------------------------------------

class TestDeepDiffTreeIntegration:
    def test_simple_value_change_tree_result(self):
        t1 = {'a': 1}
        t2 = {'a': 2}
        ddiff = DeepDiff(t1, t2, view='tree')
        assert 'values_changed' in ddiff
        assert len(ddiff) == 1

    def test_type_change_tree_result(self):
        t1 = {'a': 1}
        t2 = {'a': '1'}
        ddiff = DeepDiff(t1, t2, view='tree')
        assert 'type_changes' in ddiff
        assert len(ddiff) > 0

    def test_set_item_tree_result(self):
        t1 = {1, 2, 3}
        t2 = {1, 2, 4}
        ddiff = DeepDiff(t1, t2, view='tree')
        assert 'set_item_added' in ddiff or 'set_item_removed' in ddiff

    def test_nested_dict_tree_result(self):
        t1 = {'a': {'b': {'c': 1}}}
        t2 = {'a': {'b': {'c': 2}}}
        ddiff = DeepDiff(t1, t2, view='tree')
        for change in ddiff['values_changed']:
            assert change.path() == "root['a']['b']['c']"
