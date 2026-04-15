"""
Tests for deepdiff/lfucache.py
"""
import pytest
from collections import defaultdict
from deepdiff.lfucache import CacheNode, FreqNode, LFUCache, DummyLFU
from deepdiff.helper import not_found, SetOrdered


class TestCacheNode:
    def test_init_with_report_type(self):
        freq_node = FreqNode(1, None, None)
        node = CacheNode(key='k', report_type='type_changes', value='val', freq_node=freq_node, pre=None, nxt=None)
        assert node.key == 'k'
        assert isinstance(node.content, defaultdict)
        assert 'val' in node.content['type_changes']
        assert node.freq_node is freq_node
        assert node.pre is None
        assert node.nxt is None

    def test_init_without_report_type(self):
        freq_node = FreqNode(1, None, None)
        node = CacheNode(key='k', report_type=None, value=42, freq_node=freq_node, pre=None, nxt=None)
        assert node.content == 42

    def test_free_myself_single_node(self):
        freq_node = FreqNode(1, None, None)
        node = CacheNode(key='k', report_type=None, value=42, freq_node=freq_node, pre=None, nxt=None)
        freq_node.cache_head = node
        freq_node.cache_tail = node
        node.free_myself()
        assert freq_node.cache_head is None
        assert freq_node.cache_tail is None
        assert node.freq_node is None

    def test_free_myself_head_node(self):
        freq_node = FreqNode(1, None, None)
        node1 = CacheNode(key='k1', report_type=None, value=1, freq_node=freq_node, pre=None, nxt=None)
        node2 = CacheNode(key='k2', report_type=None, value=2, freq_node=freq_node, pre=node1, nxt=None)
        node1.nxt = node2
        freq_node.cache_head = node1
        freq_node.cache_tail = node2
        node1.free_myself()
        assert freq_node.cache_head is node2
        assert node2.pre is None

    def test_free_myself_tail_node(self):
        freq_node = FreqNode(1, None, None)
        node1 = CacheNode(key='k1', report_type=None, value=1, freq_node=freq_node, pre=None, nxt=None)
        node2 = CacheNode(key='k2', report_type=None, value=2, freq_node=freq_node, pre=node1, nxt=None)
        node1.nxt = node2
        freq_node.cache_head = node1
        freq_node.cache_tail = node2
        node2.free_myself()
        assert freq_node.cache_tail is node1
        assert node1.nxt is None

    def test_free_myself_middle_node(self):
        freq_node = FreqNode(1, None, None)
        node1 = CacheNode(key='k1', report_type=None, value=1, freq_node=freq_node, pre=None, nxt=None)
        node2 = CacheNode(key='k2', report_type=None, value=2, freq_node=freq_node, pre=node1, nxt=None)
        node3 = CacheNode(key='k3', report_type=None, value=3, freq_node=freq_node, pre=node2, nxt=None)
        node1.nxt = node2
        node2.nxt = node3
        freq_node.cache_head = node1
        freq_node.cache_tail = node3
        node2.free_myself()
        assert node1.nxt is node3
        assert node3.pre is node1


class TestFreqNode:
    def test_init(self):
        fn = FreqNode(5, None, None)
        assert fn.freq == 5
        assert fn.pre is None
        assert fn.nxt is None
        assert fn.cache_head is None
        assert fn.cache_tail is None

    def test_count_caches_empty(self):
        fn = FreqNode(0, None, None)
        assert fn.count_caches() == 0

    def test_count_caches_one(self):
        fn = FreqNode(0, None, None)
        node = CacheNode('k', None, 1, fn, None, None)
        fn.cache_head = fn.cache_tail = node
        assert fn.count_caches() == 1

    def test_count_caches_many(self):
        fn = FreqNode(0, None, None)
        node1 = CacheNode('k1', None, 1, fn, None, None)
        node2 = CacheNode('k2', None, 2, fn, node1, None)
        node1.nxt = node2
        fn.cache_head = node1
        fn.cache_tail = node2
        assert fn.count_caches() == '2+'

    def test_remove_with_neighbors(self):
        fn1 = FreqNode(1, None, None)
        fn2 = FreqNode(2, fn1, None)
        fn3 = FreqNode(3, fn2, None)
        fn1.nxt = fn2
        fn2.nxt = fn3
        pre, nxt = fn2.remove()
        assert pre is fn1
        assert nxt is fn3
        assert fn1.nxt is fn3
        assert fn3.pre is fn1

    def test_remove_no_neighbors(self):
        fn = FreqNode(1, None, None)
        pre, nxt = fn.remove()
        assert pre is None
        assert nxt is None

    def test_pop_head_cache_empty(self):
        fn = FreqNode(0, None, None)
        assert fn.pop_head_cache() is None

    def test_pop_head_cache_single(self):
        fn = FreqNode(0, None, None)
        node = CacheNode('k', None, 1, fn, None, None)
        fn.cache_head = fn.cache_tail = node
        result = fn.pop_head_cache()
        assert result is node
        assert fn.cache_head is None
        assert fn.cache_tail is None

    def test_pop_head_cache_multiple(self):
        fn = FreqNode(0, None, None)
        node1 = CacheNode('k1', None, 1, fn, None, None)
        node2 = CacheNode('k2', None, 2, fn, node1, None)
        node1.nxt = node2
        fn.cache_head = node1
        fn.cache_tail = node2
        result = fn.pop_head_cache()
        assert result is node1
        assert fn.cache_head is node2
        assert node2.pre is None

    def test_append_cache_to_tail_empty(self):
        fn = FreqNode(0, None, None)
        node = CacheNode('k', None, 1, None, None, None)
        fn.append_cache_to_tail(node)
        assert fn.cache_head is node
        assert fn.cache_tail is node
        assert node.freq_node is fn

    def test_append_cache_to_tail_existing(self):
        fn = FreqNode(0, None, None)
        node1 = CacheNode('k1', None, 1, fn, None, None)
        fn.cache_head = fn.cache_tail = node1
        node2 = CacheNode('k2', None, 2, None, None, None)
        fn.append_cache_to_tail(node2)
        assert fn.cache_tail is node2
        assert node1.nxt is node2
        assert node2.pre is node1
        assert node2.nxt is None

    def test_insert_after_me(self):
        fn1 = FreqNode(1, None, None)
        fn3 = FreqNode(3, fn1, None)
        fn1.nxt = fn3
        fn2 = FreqNode(2, None, None)
        fn1.insert_after_me(fn2)
        assert fn2.pre is fn1
        assert fn2.nxt is fn3
        assert fn1.nxt is fn2
        assert fn3.pre is fn2

    def test_insert_after_me_no_next(self):
        fn1 = FreqNode(1, None, None)
        fn2 = FreqNode(2, None, None)
        fn1.insert_after_me(fn2)
        assert fn2.pre is fn1
        assert fn2.nxt is None
        assert fn1.nxt is fn2

    def test_insert_before_me(self):
        fn1 = FreqNode(1, None, None)
        fn3 = FreqNode(3, fn1, None)
        fn1.nxt = fn3
        fn2 = FreqNode(2, None, None)
        fn3.insert_before_me(fn2)
        assert fn2.pre is fn1
        assert fn2.nxt is fn3
        assert fn3.pre is fn2
        assert fn1.nxt is fn2

    def test_insert_before_me_no_pre(self):
        fn2 = FreqNode(2, None, None)
        fn1 = FreqNode(1, None, None)
        fn2.insert_before_me(fn1)
        assert fn1.pre is None
        assert fn1.nxt is fn2
        assert fn2.pre is fn1


class TestLFUCache:
    def test_init(self):
        cache = LFUCache(5)
        assert cache.capacity == 5
        assert cache.freq_link_head is None

    def test_get_missing_key(self):
        cache = LFUCache(5)
        result = cache.get('missing')
        assert result is not_found

    def test_set_and_get(self):
        cache = LFUCache(5)
        cache.set('key1', value=100)
        result = cache.get('key1')
        assert result == 100

    def test_set_with_report_type(self):
        cache = LFUCache(5)
        cache.set('key1', report_type='type_changes', value='val1')
        result = cache.get('key1')
        assert 'val1' in result['type_changes']

    def test_set_updates_existing(self):
        cache = LFUCache(5)
        cache.set('key1', value=100)
        cache.set('key1', value=200)
        result = cache.get('key1')
        assert result == 200

    def test_set_updates_existing_with_report_type(self):
        cache = LFUCache(5)
        cache.set('key1', report_type='type_changes', value='val1')
        cache.set('key1', report_type='type_changes', value='val2')
        result = cache.get('key1')
        assert 'val1' in result['type_changes']
        assert 'val2' in result['type_changes']

    def test_contains(self):
        cache = LFUCache(5)
        assert 'key1' not in cache
        cache.set('key1', value=100)
        assert 'key1' in cache

    def test_capacity_eviction(self):
        cache = LFUCache(2)
        cache.set('key1', value=1)
        cache.set('key2', value=2)
        cache.set('key3', value=3)
        assert len(cache.cache) == 2

    def test_lfu_evicts_least_frequently_used(self):
        cache = LFUCache(2)
        cache.set('key1', value=1)
        cache.set('key2', value=2)
        # access key1 multiple times to increase its frequency
        cache.get('key1')
        cache.get('key1')
        # set key3 - should evict key2 (lowest frequency)
        cache.set('key3', value=3)
        assert 'key1' in cache
        assert 'key3' in cache
        assert 'key2' not in cache

    def test_get_sorted_cache_keys(self):
        cache = LFUCache(5)
        cache.set('a', value=1)
        cache.set('b', value=2)
        cache.get('b')
        cache.get('b')
        result = cache.get_sorted_cache_keys()
        keys = [r[0] for r in result]
        assert keys[0] == 'b'  # b has higher frequency

    def test_get_average_frequency(self):
        cache = LFUCache(5)
        cache.set('a', value=1)
        cache.set('b', value=2)
        cache.get('a')
        avg = cache.get_average_frequency()
        assert isinstance(avg, (int, float))

    def test_move_forward_creates_new_freq_node(self):
        cache = LFUCache(5)
        cache.set('k', value=1)
        cache.get('k')  # move forward
        assert cache.freq_link_head is not None
        assert cache.freq_link_head.freq == 1

    def test_multiple_gets_increase_frequency(self):
        cache = LFUCache(5)
        cache.set('k', value=99)
        for _ in range(5):
            cache.get('k')
        sorted_keys = cache.get_sorted_cache_keys()
        assert sorted_keys[0][0] == 'k'
        assert sorted_keys[0][1] == 5

    def test_dump_cache_removes_entry(self):
        cache = LFUCache(1)
        cache.set('k1', value=1)
        cache.set('k2', value=2)  # triggers dump
        assert len(cache.cache) == 1

    def test_create_cache_node_with_existing_head(self):
        cache = LFUCache(5)
        cache.set('k1', value=1)
        cache.set('k2', value=2)
        assert 'k1' in cache
        assert 'k2' in cache
        assert cache.freq_link_head.freq == 0

    def test_create_cache_node_head_not_freq0(self):
        cache = LFUCache(5)
        cache.set('k1', value=1)
        cache.get('k1')  # freq becomes 1
        cache.set('k2', value=2)  # new node, freq head changes
        assert cache.freq_link_head.freq == 0


class TestDummyLFU:
    def test_init(self):
        dummy = DummyLFU()
        # Should not raise

    def test_set_does_nothing(self):
        dummy = DummyLFU()
        dummy.set('k', value=1)  # Should not raise

    def test_get_does_nothing(self):
        dummy = DummyLFU()
        dummy.get('k')  # Should not raise

    def test_contains_always_false(self):
        dummy = DummyLFU()
        assert 'anything' not in dummy
        assert 42 not in dummy
