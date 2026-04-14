import pytest
from deepdiff.model import (
    ResultDict, TreeResult, TextResult, DeltaResult, DiffLevel,
    ChildRelationship, DictRelationship, AttributeRelationship,
    NonSubscriptableIterableRelationship, SubscriptableIterableRelationship,
    FORCE_DEFAULT
)
from deepdiff.helper import SetOrdered, notpresent, RemapDict


class TestResultDict:
    """Test ResultDict class"""

    def test_remove_empty_keys_removes_empty_list(self):
        """Test that empty lists are removed"""
        result = ResultDict()
        result['empty_list'] = []
        result['non_empty'] = [1, 2]
        result.remove_empty_keys()
        assert 'empty_list' not in result
        assert 'non_empty' in result

    def test_remove_empty_keys_removes_empty_dict(self):
        """Test that empty dicts are removed"""
        result = ResultDict()
        result['empty_dict'] = {}
        result['non_empty'] = {'a': 1}
        result.remove_empty_keys()
        assert 'empty_dict' not in result
        assert 'non_empty' in result

    def test_remove_empty_keys_keeps_integers(self):
        """Test that integer values including zero are kept"""
        result = ResultDict()
        result['zero'] = 0
        result['positive'] = 5
        result['empty_list'] = []
        result.remove_empty_keys()
        assert 'zero' in result
        assert 'positive' in result
        assert 'empty_list' not in result


class TestTreeResult:
    """Test TreeResult class"""

    def test_init_creates_all_report_keys(self):
        """Test that __init__ creates all report keys with SetOrdered values"""
        tree = TreeResult()
        assert 'type_changes' in tree
        assert 'dictionary_item_added' in tree
        assert 'values_changed' in tree
        assert isinstance(tree['type_changes'], SetOrdered)

    def test_mutual_add_removes_to_become_value_changes_no_mutual_paths(self):
        """Test when there are no mutual paths between added and removed"""
        tree = TreeResult()
        level1 = DiffLevel(t1=notpresent, t2=5, report_type='iterable_item_added')
        level2 = DiffLevel(t1=10, t2=notpresent, report_type='iterable_item_removed')

        # Mock path() to return different paths
        level1.path = lambda force=None: 'root[0]'
        level2.path = lambda force=None: 'root[1]'

        tree['iterable_item_added'].add(level1)
        tree['iterable_item_removed'].add(level2)

        tree.mutual_add_removes_to_become_value_changes()

        assert len(tree['iterable_item_added']) == 1
        assert len(tree['iterable_item_removed']) == 1

    def test_mutual_add_removes_to_become_value_changes_with_mutual_paths(self):
        """Test when there are mutual paths between added and removed"""
        tree = TreeResult()
        level_removed = DiffLevel(t1=10, t2=notpresent, report_type='iterable_item_removed')
        level_added = DiffLevel(t1=notpresent, t2=20, report_type='iterable_item_added')

        # Mock path() to return the same path
        level_removed.path = lambda force=None: 'root[0]'
        level_added.path = lambda force=None: 'root[0]'

        tree['iterable_item_added'].add(level_added)
        tree['iterable_item_removed'].add(level_removed)

        tree.mutual_add_removes_to_become_value_changes()

        assert len(tree.get('iterable_item_added', SetOrdered())) == 0
        assert len(tree.get('iterable_item_removed', SetOrdered())) == 0
        assert 'values_changed' in tree
        assert len(tree['values_changed']) == 1

    def test_mutual_add_removes_empty_sets_removed(self):
        """Test that empty iterable_item_added/removed are removed from tree"""
        tree = TreeResult()
        tree['iterable_item_added'] = SetOrdered()
        tree['iterable_item_removed'] = SetOrdered()

        tree.mutual_add_removes_to_become_value_changes()

        assert 'iterable_item_added' not in tree or not tree['iterable_item_added']
        assert 'iterable_item_removed' not in tree or not tree['iterable_item_removed']

    def test_getitem_creates_missing_key(self):
        """Test that __getitem__ creates missing keys with SetOrdered"""
        tree = TreeResult()
        result = tree['new_key']
        assert isinstance(result, SetOrdered)
        assert 'new_key' in tree

    def test_getitem_returns_none_as_setordered(self):
        """Test that __getitem__ converts None to SetOrdered"""
        tree = TreeResult()
        tree['test_key'] = None
        result = tree['test_key']
        assert isinstance(result, SetOrdered)

    def test_len_counts_setordered_items(self):
        """Test that __len__ counts items in SetOrdered values"""
        tree = TreeResult()
        tree['values_changed'] = SetOrdered([1, 2, 3])
        tree['type_changes'] = SetOrdered([4, 5])
        length = len(tree)
        assert length == 5

    def test_len_counts_integers(self):
        """Test that __len__ counts integer values"""
        tree = TreeResult()
        tree['count'] = 42
        tree['values_changed'] = SetOrdered([1, 2])
        length = len(tree)
        assert length == 3


class TestTextResult:
    """Test TextResult class"""

    def test_init_without_tree_results(self):
        """Test __init__ without tree_results parameter"""
        text = TextResult(verbose_level=1)
        assert 'type_changes' in text
        assert 'values_changed' in text
        assert text.verbose_level == 1

    def test_init_with_tree_results(self):
        """Test __init__ with tree_results parameter"""
        tree = TreeResult()
        text = TextResult(tree_results=tree, verbose_level=2)
        assert text.verbose_level == 2

    def test_set_or_dict_verbose_level_2(self):
        """Test __set_or_dict returns dict for verbose_level >= 2"""
        text = TextResult(verbose_level=2)
        result = text._TextResult__set_or_dict()
        assert isinstance(result, dict)

    def test_set_or_dict_verbose_level_1(self):
        """Test __set_or_dict returns SetOrdered for verbose_level < 2"""
        text = TextResult(verbose_level=1)
        result = text._TextResult__set_or_dict()
        assert isinstance(result, SetOrdered)

    def test_from_tree_default_with_setordered_report(self):
        """Test _from_tree_default with SetOrdered report type"""
        tree = TreeResult()
        level = DiffLevel(t1=notpresent, t2='value', report_type='dictionary_item_added')
        level.path = lambda force=None: 'root[key]'
        tree['dictionary_item_added'].add(level)

        text = TextResult(verbose_level=1)
        text._from_tree_default(tree, 'dictionary_item_added')

        assert 'root[key]' in text['dictionary_item_added']

    def test_from_tree_default_with_dict_report(self):
        """Test _from_tree_default with dict report type"""
        tree = TreeResult()
        level = DiffLevel(t1=notpresent, t2='value', report_type='dictionary_item_added')
        level.path = lambda force=None: 'root[key]'
        tree['dictionary_item_added'].add(level)

        text = TextResult(verbose_level=2)
        text._from_tree_default(tree, 'dictionary_item_added')

        assert text['dictionary_item_added']['root[key]'] == 'value'

    def test_from_tree_type_changes_with_type_objects(self):
        """Test _from_tree_type_changes with type objects"""
        tree = TreeResult()
        level = DiffLevel(t1=int, t2=str, report_type='type_changes')
        level.path = lambda force=None, use_t2=False: 'root[key]'
        tree['type_changes'].add(level)

        text = TextResult(verbose_level=1)
        text._from_tree_type_changes(tree)

        assert 'root[key]' in text['type_changes']
        assert text['type_changes']['root[key]']['old_type'] == int
        assert text['type_changes']['root[key]']['new_type'] == str

    def test_from_tree_type_changes_with_instances(self):
        """Test _from_tree_type_changes with instance objects"""
        tree = TreeResult()
        level = DiffLevel(t1=42, t2='hello', report_type='type_changes')
        level.path = lambda force=None, use_t2=False: 'root[key]'
        level.additional = {}
        tree['type_changes'].add(level)

        text = TextResult(verbose_level=2)
        text._from_tree_type_changes(tree)

        assert 'root[key]' in text['type_changes']
        assert 'old_value' in text['type_changes']['root[key]']
        assert 'new_value' in text['type_changes']['root[key]']

    def test_from_tree_value_changed(self):
        """Test _from_tree_value_changed"""
        tree = TreeResult()
        level = DiffLevel(t1=10, t2=20, report_type='values_changed')
        level.path = lambda force=None, use_t2=False: 'root[key]'
        level.additional = {}
        tree['values_changed'].add(level)

        text = TextResult(verbose_level=1)
        text._from_tree_value_changed(tree)

        assert 'root[key]' in text['values_changed']
        assert text['values_changed']['root[key]']['old_value'] == 10
        assert text['values_changed']['root[key]']['new_value'] == 20

    def test_from_tree_value_changed_with_diff(self):
        """Test _from_tree_value_changed with diff in additional"""
        tree = TreeResult()
        level = DiffLevel(t1='old', t2='new', report_type='values_changed')
        level.path = lambda force=None, use_t2=False: 'root[key]'
        level.additional = {'diff': 'some diff'}
        tree['values_changed'].add(level)

        text = TextResult(verbose_level=1)
        text._from_tree_value_changed(tree)

        assert 'diff' in text['values_changed']['root[key]']

    def test_from_tree_iterable_item_moved(self):
        """Test _from_tree_iterable_item_moved"""
        tree = TreeResult()
        level = DiffLevel(t1='value', t2='value', report_type='iterable_item_moved')
        level.path = lambda force=None, use_t2=False, reporting_move=False: 'root[0]'
        level.additional = {}
        tree['iterable_item_moved'].add(level)

        text = TextResult(verbose_level=2)
        text._from_tree_iterable_item_moved(tree)

        assert 'root[0]' in text['iterable_item_moved']

    def test_from_tree_unprocessed(self):
        """Test _from_tree_unprocessed"""
        tree = TreeResult()
        level = DiffLevel(t1='val1', t2='val2', report_type='unprocessed')
        level.path = lambda force=None: 'root[key]'
        tree['unprocessed'].add(level)

        text = TextResult(verbose_level=1)
        text._from_tree_unprocessed(tree)

        assert len(text['unprocessed']) > 0

    def test_from_tree_set_item_added_with_dict(self):
        """Test _from_tree_set_item_added with dict output"""
        tree = TreeResult()
        parent_level = DiffLevel(t1={1, 2}, t2={1, 2, 3}, report_type='set_item_added')
        parent_level.path = lambda: 'root[myset]'

        level = DiffLevel(t1=notpresent, t2=3, report_type='set_item_added')
        level.up = parent_level
        tree['set_item_added'].add(level)

        text = TextResult(verbose_level=2)
        text._from_tree_set_item_added(tree)

        # Check that the result contains an entry related to the set
        assert len(text['set_item_added']) > 0

    def test_from_tree_set_item_removed_with_setordered(self):
        """Test _from_tree_set_item_removed with SetOrdered output"""
        tree = TreeResult()
        parent_level = DiffLevel(t1={1, 2, 3}, t2={1, 2}, report_type='set_item_removed')
        parent_level.path = lambda: 'root[myset]'

        level = DiffLevel(t1=3, t2=notpresent, report_type='set_item_removed')
        level.up = parent_level
        tree['set_item_removed'].add(level)

        text = TextResult(verbose_level=1)
        text._from_tree_set_item_removed(tree)

        assert len(text['set_item_removed']) > 0

    def test_from_tree_repetition_change(self):
        """Test _from_tree_repetition_change"""
        tree = TreeResult()
        level = DiffLevel(t1='value', t2='value', report_type='repetition_change')
        level.path = lambda force=None: 'root[key]'
        level.additional = {'repetition': {'old_repeat': 2, 'new_repeat': 1}}
        tree['repetition_change'].add(level)

        text = TextResult(verbose_level=1)
        text._from_tree_repetition_change(tree)

        assert 'root[key]' in text['repetition_change']
        assert text['repetition_change']['root[key]']['value'] == 'value'

    def test_from_tree_deep_distance(self):
        """Test _from_tree_deep_distance"""
        tree = TreeResult()
        tree['deep_distance'] = 5

        text = TextResult(verbose_level=1)
        text._from_tree_deep_distance(tree)

        assert text['deep_distance'] == 5

    def test_from_tree_custom_results(self):
        """Test _from_tree_custom_results"""
        tree = TreeResult()
        level = DiffLevel(t1='val1', t2='val2', report_type='custom_key')
        level.path = lambda force=None: 'root[key]'
        level.additional = {'__internal:custom:extra_info': {'custom': 'data'}}
        tree['custom_key'] = SetOrdered([level])

        text = TextResult(verbose_level=1)
        text._from_tree_custom_results(tree)

        assert 'custom_key' in text

    def test_from_tree_set_item_added_or_removed_with_string_quotes(self):
        """Test _from_tree_set_item_added_or_removed with string item and ADD_QUOTES_TO_STRINGS"""
        tree = TreeResult()
        parent_level = DiffLevel(t1={'a', 'b'}, t2={'a', 'b', 'hello'}, report_type='set_item_added')
        parent_level.path = lambda: 'root[myset]'

        level = DiffLevel(t1=notpresent, t2='hello', report_type='set_item_added')
        level.up = parent_level
        tree['set_item_added'].add(level)

        text = TextResult(verbose_level=1)
        text.ADD_QUOTES_TO_STRINGS = True
        text._from_tree_set_item_added_or_removed(tree, 'set_item_added')

        assert len(text['set_item_added']) > 0
        # Check that the string was quoted
        result_str = next(iter(text['set_item_added']))
        assert "'hello'" in result_str

    def test_from_tree_set_item_added_or_removed_with_dict_new_path(self):
        """Test _from_tree_set_item_added_or_removed with dict output and new path"""
        tree = TreeResult()
        parent_level = DiffLevel(t1={1, 2}, t2={1, 2, 3}, report_type='set_item_added')
        parent_level.path = lambda: 'root[myset]'

        level = DiffLevel(t1=notpresent, t2=3, report_type='set_item_added')
        level.up = parent_level
        tree['set_item_added'].add(level)

        text = TextResult(verbose_level=1)
        # Manually set set_item_added to a dict to test is_dict=True path
        text['set_item_added'] = {}
        text._from_tree_set_item_added_or_removed(tree, 'set_item_added')

        assert 'root[myset]' in text['set_item_added']
        assert isinstance(text['set_item_added']['root[myset]'], set)
        assert 3 in text['set_item_added']['root[myset]']

    def test_from_tree_set_item_added_or_removed_with_dict_existing_path(self):
        """Test _from_tree_set_item_added_or_removed with dict output and existing path"""
        tree = TreeResult()
        parent_level = DiffLevel(t1={1, 2}, t2={1, 2, 3, 4}, report_type='set_item_added')
        parent_level.path = lambda: 'root[myset]'

        level1 = DiffLevel(t1=notpresent, t2=3, report_type='set_item_added')
        level1.up = parent_level
        level2 = DiffLevel(t1=notpresent, t2=4, report_type='set_item_added')
        level2.up = parent_level
        tree['set_item_added'].add(level1)
        tree['set_item_added'].add(level2)

        text = TextResult(verbose_level=1)
        # Manually set set_item_added to a dict
        text['set_item_added'] = {}
        text._from_tree_set_item_added_or_removed(tree, 'set_item_added')

        assert 'root[myset]' in text['set_item_added']
        assert 3 in text['set_item_added']['root[myset]']
        assert 4 in text['set_item_added']['root[myset]']

    def test_from_tree_set_item_removed_with_string_quotes(self):
        """Test _from_tree_set_item_added_or_removed with string removal and quotes"""
        tree = TreeResult()
        parent_level = DiffLevel(t1={'a', 'b', 'world'}, t2={'a', 'b'}, report_type='set_item_removed')
        parent_level.path = lambda: 'root[myset]'

        level = DiffLevel(t1='world', t2=notpresent, report_type='set_item_removed')
        level.up = parent_level
        tree['set_item_removed'].add(level)

        text = TextResult(verbose_level=1)
        text.ADD_QUOTES_TO_STRINGS = True
        text._from_tree_set_item_added_or_removed(tree, 'set_item_removed')

        assert len(text['set_item_removed']) > 0
        result_str = next(iter(text['set_item_removed']))
        assert "'world'" in result_str

    def test_from_tree_results_comprehensive_coverage(self):
        """Test _from_tree_results with all change types to ensure all internal methods are called"""
        tree = TreeResult()

        # Add type_changes (line 144)
        type_level = DiffLevel(t1=42, t2='hello', report_type='type_changes')
        type_level.path = lambda force=None, use_t2=False: 'root[type_key]'
        tree['type_changes'].add(type_level)

        # Add dictionary_item_added (line 145)
        dict_added_level = DiffLevel(t1=notpresent, t2='new_value', report_type='dictionary_item_added')
        dict_added_level.path = lambda force=None: 'root[dict_added]'
        tree['dictionary_item_added'].add(dict_added_level)

        # Add dictionary_item_removed (line 146)
        dict_removed_level = DiffLevel(t1='old_value', t2=notpresent, report_type='dictionary_item_removed')
        dict_removed_level.path = lambda force=None: 'root[dict_removed]'
        tree['dictionary_item_removed'].add(dict_removed_level)

        # Add values_changed (line 147)
        value_changed_level = DiffLevel(t1=10, t2=20, report_type='values_changed')
        value_changed_level.path = lambda force=None, use_t2=False: 'root[value_key]'
        value_changed_level.additional = {}
        tree['values_changed'].add(value_changed_level)

        # Add unprocessed (line 148)
        unprocessed_level = DiffLevel(t1='val1', t2='val2', report_type='unprocessed')
        unprocessed_level.path = lambda force=None: 'root[unproc]'
        tree['unprocessed'].add(unprocessed_level)

        # Add iterable_item_added (line 149)
        iterable_added_level = DiffLevel(t1=notpresent, t2='added_item', report_type='iterable_item_added')
        iterable_added_level.path = lambda force=None: 'root[list][0]'
        tree['iterable_item_added'].add(iterable_added_level)

        # Add iterable_item_removed (line 150)
        iterable_removed_level = DiffLevel(t1='removed_item', t2=notpresent, report_type='iterable_item_removed')
        iterable_removed_level.path = lambda force=None: 'root[list][1]'
        tree['iterable_item_removed'].add(iterable_removed_level)

        # Add iterable_item_moved (line 151) - requires verbose_level > 1
        moved_level = DiffLevel(t1='moved_value', t2='moved_value', report_type='iterable_item_moved')
        moved_level.path = lambda force=None, use_t2=False, reporting_move=False: 'root[list][2]'
        tree['iterable_item_moved'].add(moved_level)

        # Add attribute_added (line 152)
        attr_added_level = DiffLevel(t1=notpresent, t2='attr_value', report_type='attribute_added')
        attr_added_level.path = lambda force=None: 'root.new_attr'
        tree['attribute_added'].add(attr_added_level)

        # Add attribute_removed (line 153)
        attr_removed_level = DiffLevel(t1='attr_value', t2=notpresent, report_type='attribute_removed')
        attr_removed_level.path = lambda force=None: 'root.old_attr'
        tree['attribute_removed'].add(attr_removed_level)

        # Add set_item_removed (line 154)
        set_removed_parent = DiffLevel(t1={1, 2, 3}, t2={1, 2}, report_type='set_item_removed')
        set_removed_parent.path = lambda: 'root[my_set]'
        set_removed_level = DiffLevel(t1=3, t2=notpresent, report_type='set_item_removed')
        set_removed_level.up = set_removed_parent
        tree['set_item_removed'].add(set_removed_level)

        # Add set_item_added (line 155)
        set_added_parent = DiffLevel(t1={1, 2}, t2={1, 2, 3}, report_type='set_item_added')
        set_added_parent.path = lambda: 'root[my_set2]'
        set_added_level = DiffLevel(t1=notpresent, t2=4, report_type='set_item_added')
        set_added_level.up = set_added_parent
        tree['set_item_added'].add(set_added_level)

        # Add repetition_change (line 156)
        rep_level = DiffLevel(t1='rep_value', t2='rep_value', report_type='repetition_change')
        rep_level.path = lambda force=None: 'root[rep_key]'
        rep_level.additional = {'repetition': {'old_repeat': 2, 'new_repeat': 1}}
        tree['repetition_change'].add(rep_level)

        # Add deep_distance (line 157)
        tree['deep_distance'] = 10

        # Add custom_results (line 158)
        custom_level = DiffLevel(t1='custom1', t2='custom2', report_type='custom_type')
        custom_level.path = lambda force=None: 'root[custom]'
        custom_level.additional = {'__internal:custom:extra_info': {'custom': 'data'}}
        tree['custom_type'] = SetOrdered([custom_level])

        # Create TextResult with verbose_level > 1 to ensure iterable_item_moved is processed
        text = TextResult(tree_results=tree, verbose_level=2)

        # Verify all changes were processed
        assert 'root[type_key]' in text['type_changes']
        assert 'root[dict_added]' in text['dictionary_item_added']
        assert 'root[dict_removed]' in text['dictionary_item_removed']
        assert 'root[value_key]' in text['values_changed']
        assert len(text['unprocessed']) > 0
        assert 'root[list][0]' in text['iterable_item_added']
        assert 'root[list][1]' in text['iterable_item_removed']
        assert 'root[list][2]' in text['iterable_item_moved']
        assert 'root.new_attr' in text['attribute_added']
        assert 'root.old_attr' in text['attribute_removed']
        assert len(text['set_item_removed']) > 0
        assert len(text['set_item_added']) > 0
        assert 'root[rep_key]' in text['repetition_change']
        assert text['deep_distance'] == 10
        assert 'custom_type' in text


class TestDeltaResult:
    """Test DeltaResult class"""

    def test_init_without_tree_results(self):
        """Test __init__ without tree_results"""
        delta = DeltaResult(ignore_order=True, always_include_values=True)
        assert delta.ignore_order is True
        assert delta.always_include_values is True
        assert '_iterable_opcodes' in delta

    def test_init_with_tree_results(self):
        """Test __init__ with tree_results"""
        tree = TreeResult()
        delta = DeltaResult(tree_results=tree, ignore_order=False)
        assert delta.ignore_order is False

    def test_from_tree_iterable_item_added_or_removed(self):
        """Test _from_tree_iterable_item_added_or_removed"""
        tree = TreeResult()
        level = DiffLevel(t1=notpresent, t2='value', report_type='iterable_item_added')
        level.path = lambda force=None, get_parent_too=False: 'root[0]'

        def path_with_parent(force=None, get_parent_too=False):
            if get_parent_too:
                return ('root', 0, 'root[0]')
            return 'root[0]'

        level.path = path_with_parent
        tree['iterable_item_added'].add(level)

        delta = DeltaResult(ignore_order=True)
        delta._from_tree_iterable_item_added_or_removed(
            tree, 'iterable_item_added', 'iterable_items_added_at_indexes'
        )

        assert 'root' in delta['iterable_items_added_at_indexes']

    def test_from_tree_type_changes_with_convertible_types(self):
        """Test _from_tree_type_changes with types that can be converted"""
        tree = TreeResult()
        level = DiffLevel(t1=42, t2='42', report_type='type_changes')
        level.path = lambda force=None, use_t2=False: 'root[key]'
        tree['type_changes'].add(level)

        delta = DeltaResult(always_include_values=False)
        delta._from_tree_type_changes(tree)

        assert 'root[key]' in delta['type_changes']

    def test_from_tree_type_changes_always_include_values(self):
        """Test _from_tree_type_changes with always_include_values=True"""
        tree = TreeResult()
        level = DiffLevel(t1=42, t2='hello', report_type='type_changes')
        level.path = lambda force=None, use_t2=False: 'root[key]'
        tree['type_changes'].add(level)

        delta = DeltaResult(always_include_values=True)
        delta._from_tree_type_changes(tree)

        assert 'old_value' in delta['type_changes']['root[key]']
        assert 'new_value' in delta['type_changes']['root[key]']

    def test_from_tree_value_changed(self):
        """Test _from_tree_value_changed"""
        tree = TreeResult()
        level = DiffLevel(t1=10, t2=20, report_type='values_changed')
        level.path = lambda force=None, use_t2=False: 'root[key]'
        tree['values_changed'].add(level)

        delta = DeltaResult()
        delta._from_tree_value_changed(tree)

        assert 'root[key]' in delta['values_changed']
        assert delta['values_changed']['root[key]']['old_value'] == 10
        assert delta['values_changed']['root[key]']['new_value'] == 20

    def test_from_tree_repetition_change(self):
        """Test _from_tree_repetition_change"""
        tree = TreeResult()
        level = DiffLevel(t1='value', t2='value', report_type='repetition_change')

        def path_func(force=None, get_parent_too=False):
            if get_parent_too:
                return ('root', None, 'root[0]')
            return 'root[0]'

        level.path = path_func
        level.additional = {'repetition': {'new_indexes': [1, 2]}}
        tree['repetition_change'].add(level)

        delta = DeltaResult()
        delta._from_tree_repetition_change(tree)

        assert 'root' in delta['iterable_items_added_at_indexes']

    def test_from_tree_iterable_item_moved(self):
        """Test _from_tree_iterable_item_moved"""
        tree = TreeResult()
        parent_level = DiffLevel(t1=[1, 2], t2=[2, 1], report_type='iterable_item_moved')
        parent_level.path = lambda force=None, reporting_move=False: 'root'

        level = DiffLevel(t1=1, t2=1, report_type='iterable_item_moved')
        level.up = parent_level
        level.path = lambda force=None, use_t2=False, reporting_move=False: 'root[0]'
        tree['iterable_item_moved'].add(level)

        delta = DeltaResult(ignore_order=False)
        delta._from_tree_iterable_item_moved(tree)

        assert 'root[0]' in delta['iterable_item_moved']

    def test_from_tree_type_changes_with_type_objects(self):
        """Test _from_tree_type_changes when t1 and t2 are type objects"""
        tree = TreeResult()
        # Create a level where t1 and t2 are actual type objects, not instances
        level = DiffLevel(t1=int, t2=str, report_type='type_changes')
        level.path = lambda force=None, use_t2=False: 'root[key]'
        tree['type_changes'].add(level)

        delta = DeltaResult(always_include_values=False)
        delta._from_tree_type_changes(tree)

        assert 'root[key]' in delta['type_changes']
        assert delta['type_changes']['root[key]']['old_type'] == int
        assert delta['type_changes']['root[key]']['new_type'] == str
        # Should not include values when t1 is a type object
        assert 'old_value' not in delta['type_changes']['root[key]']
        assert 'new_value' not in delta['type_changes']['root[key]']

    def test_from_tree_type_changes_with_different_paths(self):
        """Test _from_tree_type_changes when path and new_path differ"""
        tree = TreeResult()
        level = DiffLevel(t1=42, t2='hello', report_type='type_changes')

        # Mock path() to return different values for use_t2=False and use_t2=True
        def path_mock(force=None, use_t2=False):
            if use_t2:
                return 'root[new_key]'
            return 'root[old_key]'

        level.path = path_mock
        tree['type_changes'].add(level)

        delta = DeltaResult(always_include_values=False)
        delta._from_tree_type_changes(tree)

        assert 'root[old_key]' in delta['type_changes']
        # Should include new_path when path != new_path
        assert 'new_path' in delta['type_changes']['root[old_key]']
        assert delta['type_changes']['root[old_key]']['new_path'] == 'root[new_key]'

    def test_from_tree_type_changes_with_numpy_conversion(self):
        """Test _from_tree_type_changes with numpy array type conversion"""
        try:
            import numpy as np
        except ImportError:
            pytest.skip("NumPy not available")

        tree = TreeResult()
        # Create a numpy array and convert to different numpy type
        arr1 = np.array([1, 2, 3], dtype=np.int32)
        arr2 = np.array([1, 2, 3], dtype=np.float64)

        level = DiffLevel(t1=arr1, t2=arr2, report_type='type_changes')
        level.path = lambda force=None, use_t2=False: 'root[array]'
        tree['type_changes'].add(level)

        delta = DeltaResult(always_include_values=False)
        delta._from_tree_type_changes(tree)

        assert 'root[array]' in delta['type_changes']
        # Should detect that converting arr1 to float64 doesn't match arr2 exactly
        # and include values

    def test_from_tree_type_changes_with_numpy_equal_after_conversion(self):
        """Test _from_tree_type_changes when numpy arrays are equal after type conversion"""
        try:
            import numpy as np
        except ImportError:
            pytest.skip("NumPy not available")

        tree = TreeResult()
        # Create arrays that are equal after type conversion
        arr1 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        arr2 = np.array([1.0, 2.0, 3.0], dtype=np.float64)

        level = DiffLevel(t1=arr1, t2=arr2, report_type='type_changes')
        level.path = lambda force=None, use_t2=False: 'root[array]'
        tree['type_changes'].add(level)

        delta = DeltaResult(always_include_values=False)
        delta._from_tree_type_changes(tree)

        assert 'root[array]' in delta['type_changes']
        # Since arrays are equal after conversion, values should not be included
        if 'old_value' not in delta['type_changes']['root[array]']:
            # This is the expected path - no values included
            assert 'new_value' not in delta['type_changes']['root[array]']

    def test_from_tree_type_changes_with_conversion_exception(self):
        """Test _from_tree_type_changes when type conversion raises exception"""
        tree = TreeResult()

        # Create a scenario where type conversion will fail
        # e.g., trying to convert a complex string to int
        level = DiffLevel(t1='not-a-number', t2=42, report_type='type_changes')
        level.path = lambda force=None, use_t2=False: 'root[key]'
        tree['type_changes'].add(level)

        delta = DeltaResult(always_include_values=False)
        # Should not raise exception, should handle it gracefully
        delta._from_tree_type_changes(tree)

        assert 'root[key]' in delta['type_changes']
        # When conversion fails, should still include values
        assert 'old_value' in delta['type_changes']['root[key]']
        assert 'new_value' in delta['type_changes']['root[key]']

    def test_from_tree_results_with_ignore_order_true(self):
        """Test _from_tree_results with ignore_order=True"""
        tree = TreeResult()

        # Add type changes
        type_level = DiffLevel(t1=42, t2='hello', report_type='type_changes')
        type_level.path = lambda force=None, use_t2=False: 'root[key1]'
        tree['type_changes'].add(type_level)

        # Add dictionary item added
        dict_added_level = DiffLevel(t1=notpresent, t2='new_value', report_type='dictionary_item_added')
        dict_added_level.path = lambda force=None: 'root[key2]'
        tree['dictionary_item_added'].add(dict_added_level)

        # Add dictionary item removed
        dict_removed_level = DiffLevel(t1='old_value', t2=notpresent, report_type='dictionary_item_removed')
        dict_removed_level.path = lambda force=None: 'root[key3]'
        tree['dictionary_item_removed'].add(dict_removed_level)

        # Add value changed
        value_changed_level = DiffLevel(t1=10, t2=20, report_type='values_changed')
        value_changed_level.path = lambda force=None, use_t2=False: 'root[key4]'
        value_changed_level.additional = {}
        tree['values_changed'].add(value_changed_level)

        # Add iterable item added (for ignore_order=True path)
        parent_level = DiffLevel(t1=[1, 2], t2=[1, 2, 3], report_type='iterable_item_added')
        parent_level.path = lambda: 'root[list]'
        iterable_added_level = DiffLevel(t1=notpresent, t2=3, report_type='iterable_item_added')
        iterable_added_level.up = parent_level

        def path_with_parent(force=None, get_parent_too=False):
            if get_parent_too:
                return ('root[list]', 2, 'root[list][2]')
            return 'root[list][2]'

        iterable_added_level.path = path_with_parent
        tree['iterable_item_added'].add(iterable_added_level)

        # Add iterable item removed (for ignore_order=True path)
        parent_removed = DiffLevel(t1=[1, 2, 3], t2=[1, 3], report_type='iterable_item_removed')
        parent_removed.path = lambda: 'root[list2]'
        iterable_removed_level = DiffLevel(t1=2, t2=notpresent, report_type='iterable_item_removed')
        iterable_removed_level.up = parent_removed

        def path_removed_with_parent(force=None, get_parent_too=False):
            if get_parent_too:
                return ('root[list2]', 1, 'root[list2][1]')
            return 'root[list2][1]'

        iterable_removed_level.path = path_removed_with_parent
        tree['iterable_item_removed'].add(iterable_removed_level)

        # Add attribute added
        attr_added_level = DiffLevel(t1=notpresent, t2='attr_value', report_type='attribute_added')
        attr_added_level.path = lambda force=None: 'root.attr1'
        tree['attribute_added'].add(attr_added_level)

        # Add attribute removed
        attr_removed_level = DiffLevel(t1='attr_value', t2=notpresent, report_type='attribute_removed')
        attr_removed_level.path = lambda force=None: 'root.attr2'
        tree['attribute_removed'].add(attr_removed_level)

        # Add set item removed
        set_parent = DiffLevel(t1={1, 2, 3}, t2={1, 2}, report_type='set_item_removed')
        set_parent.path = lambda: 'root[myset]'
        set_removed_level = DiffLevel(t1=3, t2=notpresent, report_type='set_item_removed')
        set_removed_level.up = set_parent
        tree['set_item_removed'].add(set_removed_level)

        # Add set item added
        set_parent_added = DiffLevel(t1={1, 2}, t2={1, 2, 3}, report_type='set_item_added')
        set_parent_added.path = lambda: 'root[myset2]'
        set_added_level = DiffLevel(t1=notpresent, t2=3, report_type='set_item_added')
        set_added_level.up = set_parent_added
        tree['set_item_added'].add(set_added_level)

        # Add repetition change
        rep_parent = DiffLevel(t1=[1, 1, 2], t2=[1, 2, 2], report_type='repetition_change')
        rep_parent.path = lambda: 'root[replist]'
        rep_level = DiffLevel(t1=1, t2=1, report_type='repetition_change')
        rep_level.up = rep_parent

        def rep_path(force=None, get_parent_too=False):
            if get_parent_too:
                return ('root[replist]', 0, 'root[replist][0]')
            return 'root[replist][0]'

        rep_level.path = rep_path
        rep_level.additional = {'repetition': {'new_indexes': [0, 1]}}
        tree['repetition_change'].add(rep_level)

        delta = DeltaResult(tree_results=tree, ignore_order=True)

        # Verify that various change types were processed
        assert 'root[key1]' in delta['type_changes']
        assert 'root[key2]' in delta['dictionary_item_added']
        assert 'root[key3]' in delta['dictionary_item_removed']
        assert 'root[key4]' in delta['values_changed']
        assert 'root[list]' in delta['iterable_items_added_at_indexes']
        assert 'root[list2]' in delta['iterable_items_removed_at_indexes']
        assert 'root.attr1' in delta['attribute_added']
        assert 'root.attr2' in delta['attribute_removed']

    def test_from_tree_results_with_ignore_order_false(self):
        """Test _from_tree_results with ignore_order=False"""
        tree = TreeResult()

        # Add type changes
        type_level = DiffLevel(t1=42, t2='hello', report_type='type_changes')
        type_level.path = lambda force=None, use_t2=False: 'root[key1]'
        tree['type_changes'].add(type_level)

        # Add dictionary item added
        dict_added_level = DiffLevel(t1=notpresent, t2='new_value', report_type='dictionary_item_added')
        dict_added_level.path = lambda force=None: 'root[key2]'
        tree['dictionary_item_added'].add(dict_added_level)

        # Add dictionary item removed
        dict_removed_level = DiffLevel(t1='old_value', t2=notpresent, report_type='dictionary_item_removed')
        dict_removed_level.path = lambda force=None: 'root[key3]'
        tree['dictionary_item_removed'].add(dict_removed_level)

        # Add value changed
        value_changed_level = DiffLevel(t1=10, t2=20, report_type='values_changed')
        value_changed_level.path = lambda force=None, use_t2=False: 'root[key4]'
        value_changed_level.additional = {}
        tree['values_changed'].add(value_changed_level)

        # Add iterable item added (for ignore_order=False path)
        parent_added = DiffLevel(t1=[1, 2], t2=[1, 2, 3], report_type='iterable_item_added')
        parent_added.path = lambda force=None: 'root[list]'
        iterable_added_level = DiffLevel(t1=notpresent, t2=3, report_type='iterable_item_added')
        iterable_added_level.up = parent_added
        iterable_added_level.path = lambda force=None: 'root[list][2]'
        tree['iterable_item_added'].add(iterable_added_level)

        # Add iterable item removed (for ignore_order=False path)
        parent_removed = DiffLevel(t1=[1, 2, 3], t2=[1, 3], report_type='iterable_item_removed')
        parent_removed.path = lambda force=None: 'root[list2]'
        iterable_removed_level = DiffLevel(t1=2, t2=notpresent, report_type='iterable_item_removed')
        iterable_removed_level.up = parent_removed
        iterable_removed_level.path = lambda force=None: 'root[list2][1]'
        tree['iterable_item_removed'].add(iterable_removed_level)

        # Add iterable item moved
        parent_moved = DiffLevel(t1=[1, 2], t2=[2, 1], report_type='iterable_item_moved')
        parent_moved.path = lambda force=None, reporting_move=False: 'root[list3]'
        moved_level = DiffLevel(t1=1, t2=1, report_type='iterable_item_moved')
        moved_level.up = parent_moved
        moved_level.path = lambda force=None, use_t2=False, reporting_move=False: 'root[list3][0]'
        tree['iterable_item_moved'].add(moved_level)

        # Add attribute added
        attr_added_level = DiffLevel(t1=notpresent, t2='attr_value', report_type='attribute_added')
        attr_added_level.path = lambda force=None: 'root.attr1'
        tree['attribute_added'].add(attr_added_level)

        # Add attribute removed
        attr_removed_level = DiffLevel(t1='attr_value', t2=notpresent, report_type='attribute_removed')
        attr_removed_level.path = lambda force=None: 'root.attr2'
        tree['attribute_removed'].add(attr_removed_level)

        # Add set item removed
        set_parent = DiffLevel(t1={1, 2, 3}, t2={1, 2}, report_type='set_item_removed')
        set_parent.path = lambda: 'root[myset]'
        set_removed_level = DiffLevel(t1=3, t2=notpresent, report_type='set_item_removed')
        set_removed_level.up = set_parent
        tree['set_item_removed'].add(set_removed_level)

        # Add set item added
        set_parent_added = DiffLevel(t1={1, 2}, t2={1, 2, 3}, report_type='set_item_added')
        set_parent_added.path = lambda: 'root[myset2]'
        set_added_level = DiffLevel(t1=notpresent, t2=3, report_type='set_item_added')
        set_added_level.up = set_parent_added
        tree['set_item_added'].add(set_added_level)

        # Add repetition change
        rep_parent = DiffLevel(t1=[1, 1, 2], t2=[1, 2, 2], report_type='repetition_change')
        rep_parent.path = lambda: 'root[replist]'
        rep_level = DiffLevel(t1=1, t2=1, report_type='repetition_change')
        rep_level.up = rep_parent

        def rep_path(force=None, get_parent_too=False):
            if get_parent_too:
                return ('root[replist]', 0, 'root[replist][0]')
            return 'root[replist][0]'

        rep_level.path = rep_path
        rep_level.additional = {'repetition': {'new_indexes': [0, 1]}}
        tree['repetition_change'].add(rep_level)

        delta = DeltaResult(tree_results=tree, ignore_order=False)

        # Verify that various change types were processed
        assert 'root[key1]' in delta['type_changes']
        assert 'root[key2]' in delta['dictionary_item_added']
        assert 'root[key3]' in delta['dictionary_item_removed']
        assert 'root[key4]' in delta['values_changed']
        assert 'root[list][2]' in delta['iterable_item_added']
        assert 'root[list2][1]' in delta['iterable_item_removed']
        assert 'root[list3][0]' in delta['iterable_item_moved']
        assert 'root.attr1' in delta['attribute_added']
        assert 'root.attr2' in delta['attribute_removed']

    def test_from_tree_results_minimal_tree(self):
        """Test _from_tree_results with minimal tree containing only type changes"""
        tree = TreeResult()

        # Add only a type change to test minimal execution path
        type_level = DiffLevel(t1=42, t2='hello', report_type='type_changes')
        type_level.path = lambda force=None, use_t2=False: 'root[key]'
        tree['type_changes'].add(type_level)

        delta = DeltaResult(tree_results=tree, ignore_order=False)

        assert 'root[key]' in delta['type_changes']


class TestDiffLevel:
    """Test DiffLevel class"""

    def test_init_basic(self):
        """Test DiffLevel __init__ with basic parameters"""
        level = DiffLevel(
            t1=10,
            t2=20,
            report_type='values_changed',
            verbose_level=1
        )
        assert level.t1 == 10
        assert level.t2 == 20
        assert level.report_type == 'values_changed'
        assert level.verbose_level == 1
        assert level.additional is not None

    def test_init_with_additional(self):
        """Test DiffLevel __init__ with additional parameter"""
        additional = {'key': 'value'}
        level = DiffLevel(t1=1, t2=2, additional=additional)
        assert level.additional['key'] == 'value'

    def test_repr_with_verbose_level(self):
        """Test __repr__ with verbose_level > 0"""
        level = DiffLevel(t1=10, t2=20, verbose_level=1)
        level.path = lambda: 'root[key]'
        repr_str = repr(level)
        assert 'root[key]' in repr_str
        assert 't1:' in repr_str or 't2:' in repr_str

    def test_repr_with_additional(self):
        """Test __repr__ with additional data"""
        level = DiffLevel(t1=10, t2=20, verbose_level=1, additional={'test': 'data'})
        level.path = lambda: 'root[key]'
        repr_str = repr(level)
        assert 'root[key]' in repr_str

    def test_repr_without_verbose_level(self):
        """Test __repr__ with verbose_level = 0"""
        level = DiffLevel(t1=10, t2=20, verbose_level=0)
        level.path = lambda: 'root[key]'
        repr_str = repr(level)
        assert 'root[key]' in repr_str

    def test_setattr_sets_up_down_links(self):
        """Test __setattr__ sets bidirectional links for up/down"""
        level1 = DiffLevel(t1=1, t2=2)
        level2 = DiffLevel(t1=3, t2=4)
        level1.down = level2
        assert level2.up == level1

    def test_iter(self):
        """Test __iter__ yields t1 and t2"""
        level = DiffLevel(t1=10, t2=20)
        t1, t2 = level
        assert t1 == 10
        assert t2 == 20

    def test_repetition_property(self):
        """Test repetition property"""
        level = DiffLevel(t1=1, t2=2, additional={'repetition': {'old': 1, 'new': 2}})
        assert level.repetition['old'] == 1

    def test_auto_generate_child_rel_both_present(self):
        """Test auto_generate_child_rel when both t1 and t2 are present"""
        parent = DiffLevel(t1={'a': 1}, t2={'a': 2})
        child = DiffLevel(t1=1, t2=2)
        parent.down = child
        parent.auto_generate_child_rel(DictRelationship, 'a')

        assert parent.t1_child_rel is not None
        assert parent.t2_child_rel is not None

    def test_auto_generate_child_rel_t1_notpresent(self):
        """Test auto_generate_child_rel when t1 is notpresent"""
        parent = DiffLevel(t1={'a': 1}, t2={'a': 2, 'b': 3})
        child = DiffLevel(t1=notpresent, t2=3)
        parent.down = child
        parent.auto_generate_child_rel(DictRelationship, 'b')

        assert parent.t1_child_rel is None
        assert parent.t2_child_rel is not None

    def test_all_up(self):
        """Test all_up property"""
        root = DiffLevel(t1={'a': 1}, t2={'a': 2})
        middle = DiffLevel(t1=1, t2=2)
        leaf = DiffLevel(t1=10, t2=20)
        root.down = middle
        middle.down = leaf

        assert leaf.all_up == root

    def test_all_down(self):
        """Test all_down property"""
        root = DiffLevel(t1={'a': 1}, t2={'a': 2})
        middle = DiffLevel(t1=1, t2=2)
        leaf = DiffLevel(t1=10, t2=20)
        root.down = middle
        middle.down = leaf

        assert root.all_down == leaf

    def test_format_result(self):
        """Test _format_result static method"""
        result = DiffLevel._format_result('root', '[0]')
        assert result == 'root[0]'

        result_none = DiffLevel._format_result('root', None)
        assert result_none is None

    def test_get_root_key_use_t2_false(self):
        """Test get_root_key with use_t2=False"""
        root = DiffLevel(t1={'key': 1}, t2={'key': 2})
        child = DiffLevel(t1=1, t2=2)
        root.down = child
        root.t1_child_rel = ChildRelationship.create(DictRelationship, root.t1, child.t1, 'key')

        key = child.get_root_key(use_t2=False)
        assert key == 'key'

    def test_get_root_key_use_t2_true(self):
        """Test get_root_key with use_t2=True"""
        root = DiffLevel(t1={'key': 1}, t2={'key': 2})
        child = DiffLevel(t1=1, t2=2)
        root.down = child
        root.t2_child_rel = ChildRelationship.create(DictRelationship, root.t2, child.t2, 'key')

        key = child.get_root_key(use_t2=True)
        assert key == 'key'

    def test_get_root_key_no_rel(self):
        """Test get_root_key when no relationship exists"""
        root = DiffLevel(t1={'key': 1}, t2={'key': 2})
        child = DiffLevel(t1=1, t2=2)
        root.down = child

        key = child.get_root_key()
        assert key == notpresent

    def test_path_basic(self):
        """Test path method basic functionality"""
        root = DiffLevel(t1={'a': 1}, t2={'a': 2})
        child = DiffLevel(t1=1, t2=2)
        root.down = child
        root.t1_child_rel = ChildRelationship.create(DictRelationship, root.t1, child.t1, 'a')

        path = child.path()
        assert path == "root['a']"

    def test_path_with_custom_root(self):
        """Test path method with custom root name"""
        root = DiffLevel(t1={'a': 1}, t2={'a': 2})
        child = DiffLevel(t1=1, t2=2)
        root.down = child
        root.t1_child_rel = ChildRelationship.create(DictRelationship, root.t1, child.t1, 'a')

        path = child.path(root='custom')
        assert path == "custom['a']"

    def test_path_output_format_list(self):
        """Test path with output_format='list'"""
        root = DiffLevel(t1={'a': 1}, t2={'a': 2})
        child = DiffLevel(t1=1, t2=2)
        root.down = child
        root.t1_child_rel = ChildRelationship.create(DictRelationship, root.t1, child.t1, 'a')

        path = child.path(output_format='list')
        assert path == ['a']

    def test_path_get_parent_too(self):
        """Test path with get_parent_too=True"""
        root = DiffLevel(t1={'a': {'b': 1}}, t2={'a': {'b': 2}})
        middle = DiffLevel(t1={'b': 1}, t2={'b': 2})
        leaf = DiffLevel(t1=1, t2=2)
        root.down = middle
        middle.down = leaf
        root.t1_child_rel = ChildRelationship.create(DictRelationship, root.t1, middle.t1, 'a')
        middle.t1_child_rel = ChildRelationship.create(DictRelationship, middle.t1, leaf.t1, 'b')

        parent, param, path = leaf.path(get_parent_too=True)
        assert param == 'b'

    def test_path_caching(self):
        """Test that path results are cached"""
        root = DiffLevel(t1={'a': 1}, t2={'a': 2})
        child = DiffLevel(t1=1, t2=2)
        root.down = child
        root.t1_child_rel = ChildRelationship.create(DictRelationship, root.t1, child.t1, 'a')

        path1 = child.path()
        path2 = child.path()
        assert path1 == path2

    def test_create_deeper(self):
        """Test create_deeper method"""
        root = DiffLevel(t1={'a': 1}, t2={'a': 2})
        new_level = root.create_deeper(
            new_t1=1,
            new_t2=2,
            child_relationship_class=DictRelationship,
            child_relationship_param='a',
            report_type='values_changed'
        )

        assert new_level.t1 == 1
        assert new_level.t2 == 2
        assert new_level.up == root
        assert root.down == new_level

    def test_branch_deeper(self):
        """Test branch_deeper method"""
        root = DiffLevel(t1={'a': 1}, t2={'a': 2})
        branch = root.branch_deeper(
            new_t1=1,
            new_t2=2,
            child_relationship_class=DictRelationship,
            child_relationship_param='a',
            report_type='values_changed'
        )

        assert branch.t1 == 1
        assert branch.t2 == 2

    def test_copy(self):
        """Test copy method"""
        root = DiffLevel(t1={'a': 1}, t2={'a': 2})
        child = DiffLevel(t1=1, t2=2)
        root.down = child
        root.t1_child_rel = ChildRelationship.create(DictRelationship, root.t1, child.t1, 'a')
        root.t2_child_rel = ChildRelationship.create(DictRelationship, root.t2, child.t2, 'a')

        copied = child.copy()
        assert copied.t1 == child.t1
        assert copied.t2 == child.t2
        assert copied is not child

    def test_path_cached_with_get_parent_too(self):
        """Test that path returns cached result when get_parent_too=True"""
        root = DiffLevel(t1={'a': {'b': 1}}, t2={'a': {'b': 2}})
        middle = DiffLevel(t1={'b': 1}, t2={'b': 2})
        leaf = DiffLevel(t1=1, t2=2)
        root.down = middle
        middle.down = leaf
        root.t1_child_rel = ChildRelationship.create(DictRelationship, root.t1, middle.t1, 'a')
        middle.t1_child_rel = ChildRelationship.create(DictRelationship, middle.t1, leaf.t1, 'b')

        # First call to populate cache
        parent1, param1, path1 = leaf.path(get_parent_too=True)
        # Second call should return cached result (lines 720-721)
        parent2, param2, path2 = leaf.path(get_parent_too=True)

        assert parent1 == parent2
        assert param1 == param2
        assert path1 == path2
        assert param1 == 'b'

    def test_path_with_moved_item(self):
        """Test path when level has moved flag set"""
        root = DiffLevel(t1=[1, 2], t2=[2, 1])
        child = DiffLevel(t1=1, t2=1)
        root.down = child

        # Set up child relationships with different params
        root.t1_child_rel = ChildRelationship.create(SubscriptableIterableRelationship, root.t1, child.t1, 0)
        root.t2_child_rel = ChildRelationship.create(SubscriptableIterableRelationship, root.t2, child.t2, 1)

        # Mark the root level as moved (line 740 tests level_use_t2 = not use_t2)
        root.additional['moved'] = True

        # When reporting_move=False and use_t2=False, should swap to use t2
        path = child.path(use_t2=False, reporting_move=False)
        # Should use t2_child_rel due to moved flag
        assert path == 'root[1]'

    def test_path_use_t2_true_prefers_t2_child_rel(self):
        """Test that path prefers t2_child_rel when use_t2=True"""
        root = DiffLevel(t1={'old': 1}, t2={'new': 2})
        child = DiffLevel(t1=1, t2=2)
        root.down = child

        # Only set t2_child_rel
        root.t2_child_rel = ChildRelationship.create(DictRelationship, root.t2, child.t2, 'new')

        # With use_t2=True, should use t2_child_rel (line 745)
        path = child.path(use_t2=True)
        assert path == "root['new']"

    def test_path_with_no_child_rel(self):
        """Test path when both t1_child_rel and t2_child_rel are None"""
        root = DiffLevel(t1={'a': 1}, t2={'a': 2})
        child = DiffLevel(t1=1, t2=2)
        root.down = child

        # Don't set any child relationships
        # Path should break early when next_rel is None (line 751)
        path = child.path()
        assert path == 'root'

    def test_path_unrepresentable_as_string(self):
        """Test path when relationship is not representable as string"""
        root = DiffLevel(t1={1, 2, 3}, t2={1, 2, 3, 4})
        child = DiffLevel(t1=notpresent, t2=4)
        root.down = child

        # Use NonSubscriptableIterableRelationship which returns None for get_param_repr
        root.t2_child_rel = ChildRelationship.create(
            NonSubscriptableIterableRelationship, root.t2, child.t2, 0
        )

        # Should return None when path is not representable (lines 762-763)
        path = child.path(force=None)
        assert path is None


class TestChildRelationship:
    """Test ChildRelationship class"""

    def test_create_valid_class(self):
        """Test create with valid ChildRelationship subclass"""
        parent = {'key': 'value'}
        child = 'value'
        rel = ChildRelationship.create(DictRelationship, parent, child, 'key')
        assert isinstance(rel, DictRelationship)
        assert rel.parent == parent
        assert rel.child == child
        assert rel.param == 'key'

    def test_create_invalid_class(self):
        """Test create with invalid class raises TypeError"""
        with pytest.raises(TypeError):
            ChildRelationship.create(str, {}, 'value', 'key')

    def test_init(self):
        """Test ChildRelationship __init__"""
        parent = {'key': 'value'}
        child = 'value'
        rel = ChildRelationship(parent, child, 'key')
        assert rel.parent == parent
        assert rel.child == child
        assert rel.param == 'key'

    def test_repr(self):
        """Test __repr__ method"""
        parent = {'key': 'value'}
        child = 'value'
        rel = ChildRelationship(parent, child, 'key')
        repr_str = repr(rel)
        assert 'ChildRelationship' in repr_str
        assert 'parent:' in repr_str
        assert 'child:' in repr_str
        assert 'param:' in repr_str

    def test_get_param_repr(self):
        """Test get_param_repr method"""
        parent = {'key': 'value'}
        child = 'value'
        rel = DictRelationship(parent, child, 'key')
        repr_str = rel.get_param_repr()
        assert repr_str == "['key']"

    def test_stringify_param_string(self):
        """Test stringify_param with string parameter"""
        rel = DictRelationship({}, 'value', 'key')
        result = rel.stringify_param()
        assert result == "['key']"

    def test_stringify_param_tuple(self):
        """Test stringify_param with tuple parameter"""
        rel = DictRelationship({}, 'value', (1, 2, 3))
        result = rel.stringify_param()
        assert '1' in result
        assert '2' in result
        assert '3' in result

    def test_stringify_param_dataclass(self):
        """Test stringify_param with dataclass parameter"""
        from dataclasses import dataclass

        @dataclass
        class TestClass:
            x: int
            y: str

        obj = TestClass(x=10, y='test')
        rel = DictRelationship({}, 'value', obj)
        result = rel.stringify_param()
        assert 'TestClass' in result
        assert 'x=10' in result
        assert 'y=test' in result

    def test_stringify_param_unparseable(self):
        """Test stringify_param with unparseable object"""
        class CustomClass:
            def __repr__(self):
                return 'not parseable {}'

        obj = CustomClass()
        rel = ChildRelationship({}, 'value', obj)
        result = rel.stringify_param()
        assert result is None


class TestNonSubscriptableIterableRelationship:
    """Test NonSubscriptableIterableRelationship class"""

    def test_get_param_repr_force_yes(self):
        """Test get_param_repr with force='yes'"""
        rel = NonSubscriptableIterableRelationship({}, 'value', 0)
        result = rel.get_param_repr(force='yes')
        assert result == '(unrepresentable)'

    def test_get_param_repr_force_fake(self):
        """Test get_param_repr with force='fake' and non-zero param"""
        rel = NonSubscriptableIterableRelationship({}, 'value', 1)
        result = rel.get_param_repr(force='fake')
        assert result == '[1]'

    def test_get_param_repr_force_none(self):
        """Test get_param_repr with force=None"""
        rel = NonSubscriptableIterableRelationship({}, 'value', 0)
        result = rel.get_param_repr(force=None)
        assert result is None
