"""Tests for LFU cache implementation."""
import pytest
from collections import defaultdict
from deepdiff.lfucache import CacheNode, FreqNode, LFUCache, DummyLFU
from deepdiff.helper import not_found, SetOrdered


class TestCacheNode:
    def test_init_with_report_type(self):
        freq_node = FreqNode(freq=1, pre=None, nxt=None)
        node = CacheNode(key="key1", report_type="type1", value="value1",
                        freq_node=freq_node, pre=None, nxt=None)

        assert node.key == "key1"
        assert isinstance(node.content, defaultdict)
        assert "value1" in node.content["type1"]
        assert node.freq_node == freq_node
        assert node.pre is None
        assert node.nxt is None

    def test_init_without_report_type(self):
        freq_node = FreqNode(freq=1, pre=None, nxt=None)
        node = CacheNode(key="key2", report_type=None, value="direct_value",
                        freq_node=freq_node, pre=None, nxt=None)

        assert node.key == "key2"
        assert node.content == "direct_value"
        assert node.freq_node == freq_node

    def test_free_myself_single_node(self):
        freq_node = FreqNode(freq=1, pre=None, nxt=None)
        node = CacheNode(key="key1", report_type=None, value="val",
                        freq_node=freq_node, pre=None, nxt=None)
        freq_node.cache_head = node
        freq_node.cache_tail = node

        node.free_myself()

        assert freq_node.cache_head is None
        assert freq_node.cache_tail is None
        assert node.pre is None
        assert node.nxt is None
        assert node.freq_node is None

    def test_free_myself_head_node(self):
        freq_node = FreqNode(freq=1, pre=None, nxt=None)
        node1 = CacheNode(key="key1", report_type=None, value="val1",
                         freq_node=freq_node, pre=None, nxt=None)
        node2 = CacheNode(key="key2", report_type=None, value="val2",
                         freq_node=freq_node, pre=node1, nxt=None)
        node1.nxt = node2
        freq_node.cache_head = node1
        freq_node.cache_tail = node2

        node1.free_myself()

        assert freq_node.cache_head == node2
        assert node2.pre is None
        assert node1.freq_node is None

    def test_free_myself_tail_node(self):
        freq_node = FreqNode(freq=1, pre=None, nxt=None)
        node1 = CacheNode(key="key1", report_type=None, value="val1",
                         freq_node=freq_node, pre=None, nxt=None)
        node2 = CacheNode(key="key2", report_type=None, value="val2",
                         freq_node=freq_node, pre=node1, nxt=None)
        node1.nxt = node2
        freq_node.cache_head = node1
        freq_node.cache_tail = node2

        node2.free_myself()

        assert freq_node.cache_tail == node1
        assert node1.nxt is None
        assert node2.freq_node is None

    def test_free_myself_middle_node(self):
        freq_node = FreqNode(freq=1, pre=None, nxt=None)
        node1 = CacheNode(key="key1", report_type=None, value="val1",
                         freq_node=freq_node, pre=None, nxt=None)
        node2 = CacheNode(key="key2", report_type=None, value="val2",
                         freq_node=freq_node, pre=node1, nxt=None)
        node3 = CacheNode(key="key3", report_type=None, value="val3",
                         freq_node=freq_node, pre=node2, nxt=None)
        node1.nxt = node2
        node2.nxt = node3
        freq_node.cache_head = node1
        freq_node.cache_tail = node3

        node2.free_myself()

        assert node1.nxt == node3
        assert node3.pre == node1
        assert node2.freq_node is None


class TestFreqNode:
    def test_init(self):
        pre_node = FreqNode(freq=0, pre=None, nxt=None)
        nxt_node = FreqNode(freq=2, pre=None, nxt=None)
        node = FreqNode(freq=1, pre=pre_node, nxt=nxt_node)

        assert node.freq == 1
        assert node.pre == pre_node
        assert node.nxt == nxt_node
        assert node.cache_head is None
        assert node.cache_tail is None

    def test_count_caches_empty(self):
        node = FreqNode(freq=1, pre=None, nxt=None)
        assert node.count_caches() == 0

    def test_count_caches_single(self):
        freq_node = FreqNode(freq=1, pre=None, nxt=None)
        cache_node = CacheNode(key="key1", report_type=None, value="val",
                              freq_node=freq_node, pre=None, nxt=None)
        freq_node.cache_head = cache_node
        freq_node.cache_tail = cache_node

        assert freq_node.count_caches() == 1

    def test_count_caches_multiple(self):
        freq_node = FreqNode(freq=1, pre=None, nxt=None)
        cache_node1 = CacheNode(key="key1", report_type=None, value="val1",
                               freq_node=freq_node, pre=None, nxt=None)
        cache_node2 = CacheNode(key="key2", report_type=None, value="val2",
                               freq_node=freq_node, pre=cache_node1, nxt=None)
        cache_node1.nxt = cache_node2
        freq_node.cache_head = cache_node1
        freq_node.cache_tail = cache_node2

        assert freq_node.count_caches() == '2+'

    def test_remove_with_neighbors(self):
        node1 = FreqNode(freq=0, pre=None, nxt=None)
        node2 = FreqNode(freq=1, pre=node1, nxt=None)
        node3 = FreqNode(freq=2, pre=node2, nxt=None)
        node1.nxt = node2
        node2.nxt = node3

        pre, nxt = node2.remove()

        assert pre == node1
        assert nxt == node3
        assert node1.nxt == node3
        assert node3.pre == node1
        assert node2.pre is None
        assert node2.nxt is None

    def test_remove_no_neighbors(self):
        node = FreqNode(freq=1, pre=None, nxt=None)
        pre, nxt = node.remove()

        assert pre is None
        assert nxt is None

    def test_pop_head_cache_empty(self):
        freq_node = FreqNode(freq=1, pre=None, nxt=None)
        result = freq_node.pop_head_cache()

        assert result is None

    def test_pop_head_cache_single(self):
        freq_node = FreqNode(freq=1, pre=None, nxt=None)
        cache_node = CacheNode(key="key1", report_type=None, value="val",
                              freq_node=freq_node, pre=None, nxt=None)
        freq_node.cache_head = cache_node
        freq_node.cache_tail = cache_node

        result = freq_node.pop_head_cache()

        assert result == cache_node
        assert freq_node.cache_head is None
        assert freq_node.cache_tail is None

    def test_pop_head_cache_multiple(self):
        freq_node = FreqNode(freq=1, pre=None, nxt=None)
        cache_node1 = CacheNode(key="key1", report_type=None, value="val1",
                               freq_node=freq_node, pre=None, nxt=None)
        cache_node2 = CacheNode(key="key2", report_type=None, value="val2",
                               freq_node=freq_node, pre=cache_node1, nxt=None)
        cache_node1.nxt = cache_node2
        freq_node.cache_head = cache_node1
        freq_node.cache_tail = cache_node2

        result = freq_node.pop_head_cache()

        assert result == cache_node1
        assert freq_node.cache_head == cache_node2
        assert cache_node2.pre is None

    def test_append_cache_to_tail_empty(self):
        freq_node = FreqNode(freq=1, pre=None, nxt=None)
        cache_node = CacheNode(key="key1", report_type=None, value="val",
                              freq_node=None, pre=None, nxt=None)

        freq_node.append_cache_to_tail(cache_node)

        assert cache_node.freq_node == freq_node
        assert freq_node.cache_head == cache_node
        assert freq_node.cache_tail == cache_node

    def test_append_cache_to_tail_existing(self):
        freq_node = FreqNode(freq=1, pre=None, nxt=None)
        cache_node1 = CacheNode(key="key1", report_type=None, value="val1",
                               freq_node=freq_node, pre=None, nxt=None)
        freq_node.cache_head = cache_node1
        freq_node.cache_tail = cache_node1

        cache_node2 = CacheNode(key="key2", report_type=None, value="val2",
                               freq_node=None, pre=None, nxt=None)

        freq_node.append_cache_to_tail(cache_node2)

        assert cache_node2.freq_node == freq_node
        assert cache_node2.pre == cache_node1
        assert cache_node2.nxt is None
        assert cache_node1.nxt == cache_node2
        assert freq_node.cache_tail == cache_node2

    def test_insert_after_me_with_next(self):
        node1 = FreqNode(freq=0, pre=None, nxt=None)
        node3 = FreqNode(freq=2, pre=node1, nxt=None)
        node1.nxt = node3

        node2 = FreqNode(freq=1, pre=None, nxt=None)
        node1.insert_after_me(node2)

        assert node2.pre == node1
        assert node2.nxt == node3
        assert node1.nxt == node2
        assert node3.pre == node2

    def test_insert_after_me_no_next(self):
        node1 = FreqNode(freq=0, pre=None, nxt=None)
        node2 = FreqNode(freq=1, pre=None, nxt=None)

        node1.insert_after_me(node2)

        assert node2.pre == node1
        assert node2.nxt is None
        assert node1.nxt == node2

    def test_insert_before_me_with_prev(self):
        node1 = FreqNode(freq=0, pre=None, nxt=None)
        node3 = FreqNode(freq=2, pre=node1, nxt=None)
        node1.nxt = node3

        node2 = FreqNode(freq=1, pre=None, nxt=None)
        node3.insert_before_me(node2)

        assert node2.pre == node1
        assert node2.nxt == node3
        assert node3.pre == node2
        assert node1.nxt == node2

    def test_insert_before_me_no_prev(self):
        node2 = FreqNode(freq=1, pre=None, nxt=None)
        node1 = FreqNode(freq=0, pre=None, nxt=None)

        node2.insert_before_me(node1)

        assert node1.pre is None
        assert node1.nxt == node2
        assert node2.pre == node1


class TestLFUCache:
    def test_init_valid_capacity(self):
        cache = LFUCache(capacity=5)

        assert cache.capacity == 5
        assert len(cache.cache) == 0
        assert cache.freq_link_head is None
        assert cache.lock is not None

    def test_init_invalid_capacity(self):
        with pytest.raises(ValueError, match="Capacity of LFUCache needs to be positive"):
            LFUCache(capacity=0)

        with pytest.raises(ValueError, match="Capacity of LFUCache needs to be positive"):
            LFUCache(capacity=-1)

    def test_set_and_get_simple(self):
        cache = LFUCache(capacity=3)

        cache.set(key="key1", report_type=None, value="value1")
        result = cache.get("key1")

        assert result == "value1"

    def test_get_not_found(self):
        cache = LFUCache(capacity=3)
        result = cache.get("nonexistent")

        assert result is not_found

    def test_contains(self):
        cache = LFUCache(capacity=3)
        cache.set(key="key1", report_type=None, value="value1")

        assert "key1" in cache
        assert "key2" not in cache

    def test_set_with_report_type(self):
        cache = LFUCache(capacity=3)

        cache.set(key="key1", report_type="type1", value="value1")
        result = cache.get("key1")

        assert isinstance(result, defaultdict)
        assert "value1" in result["type1"]

    def test_set_update_existing_with_report_type(self):
        cache = LFUCache(capacity=3)

        cache.set(key="key1", report_type="type1", value="value1")
        cache.set(key="key1", report_type="type1", value="value2")
        result = cache.get("key1")

        assert "value1" in result["type1"]
        assert "value2" in result["type1"]

    def test_set_update_existing_without_report_type(self):
        cache = LFUCache(capacity=3)

        cache.set(key="key1", report_type=None, value="value1")
        cache.set(key="key1", report_type=None, value="value2")
        result = cache.get("key1")

        assert result == "value2"

    def test_dump_cache_eviction(self):
        cache = LFUCache(capacity=2)

        cache.set(key="key1", report_type=None, value="value1")
        cache.set(key="key2", report_type=None, value="value2")
        cache.set(key="key3", report_type=None, value="value3")

        assert "key1" not in cache
        assert "key2" in cache
        assert "key3" in cache

    def test_get_increases_frequency(self):
        cache = LFUCache(capacity=2)

        cache.set(key="key1", report_type=None, value="value1")
        cache.set(key="key2", report_type=None, value="value2")

        cache.get("key1")

        cache.set(key="key3", report_type=None, value="value3")

        assert "key1" in cache
        assert "key2" not in cache
        assert "key3" in cache

    def test_move_forward_creates_new_freq_node(self):
        cache = LFUCache(capacity=3)

        cache.set(key="key1", report_type=None, value="value1")
        cache.get("key1")

        cache_node = cache.cache["key1"]
        assert cache_node.freq_node.freq == 1

    def test_move_forward_reuses_existing_freq_node(self):
        cache = LFUCache(capacity=3)

        cache.set(key="key1", report_type=None, value="value1")
        cache.set(key="key2", report_type=None, value="value2")

        cache.get("key1")
        cache.get("key2")

        cache_node1 = cache.cache["key1"]
        cache_node2 = cache.cache["key2"]

        assert cache_node1.freq_node == cache_node2.freq_node
        assert cache_node1.freq_node.freq == 1

    def test_move_forward_removes_empty_freq_node(self):
        cache = LFUCache(capacity=2)

        cache.set(key="key1", report_type=None, value="value1")
        initial_freq_node = cache.freq_link_head

        cache.get("key1")

        assert cache.freq_link_head != initial_freq_node
        assert cache.freq_link_head.freq == 1

    def test_create_cache_node_first_node(self):
        cache = LFUCache(capacity=3)

        cache.create_cache_node(key="key1", report_type=None, value="value1")

        assert "key1" in cache.cache
        assert cache.freq_link_head is not None
        assert cache.freq_link_head.freq == 0

    def test_create_cache_node_with_existing_freq_0(self):
        cache = LFUCache(capacity=3)

        cache.create_cache_node(key="key1", report_type=None, value="value1")
        first_freq_node = cache.freq_link_head

        cache.create_cache_node(key="key2", report_type=None, value="value2")

        assert cache.freq_link_head == first_freq_node
        assert cache.freq_link_head.cache_head.key == "key1"
        assert cache.freq_link_head.cache_tail.key == "key2"

    def test_create_cache_node_without_freq_0(self):
        cache = LFUCache(capacity=3)

        cache.set(key="key1", report_type=None, value="value1")
        cache.get("key1")

        cache.set(key="key2", report_type=None, value="value2")

        assert cache.freq_link_head.freq == 0
        new_freq_node = cache.freq_link_head
        assert new_freq_node.nxt.freq == 1

    def test_get_sorted_cache_keys(self):
        cache = LFUCache(capacity=3)

        cache.set(key="key1", report_type=None, value="value1")
        cache.set(key="key2", report_type=None, value="value2")
        cache.set(key="key3", report_type=None, value="value3")

        cache.get("key1")
        cache.get("key1")
        cache.get("key2")

        result = cache.get_sorted_cache_keys()

        assert result[0][0] == "key1"
        assert result[0][1] == 2
        assert result[1][0] == "key2"
        assert result[1][1] == 1
        assert result[2][0] == "key3"
        assert result[2][1] == 0

    def test_get_average_frequency(self):
        cache = LFUCache(capacity=3)

        cache.set(key="key1", report_type=None, value="value1")
        cache.set(key="key2", report_type=None, value="value2")
        cache.set(key="key3", report_type=None, value="value3")

        cache.get("key1")
        cache.get("key1")
        cache.get("key2")

        avg_freq = cache.get_average_frequency()

        assert avg_freq == (2 + 1 + 0) / 3

    def test_dump_cache_single_node_in_freq(self):
        cache = LFUCache(capacity=1)

        cache.set(key="key1", report_type=None, value="value1")
        cache.set(key="key2", report_type=None, value="value2")

        assert "key1" not in cache
        assert "key2" in cache

    def test_complex_scenario(self):
        cache = LFUCache(capacity=3)

        cache.set("a", None, "value_a")
        cache.set("b", None, "value_b")
        cache.set("c", None, "value_c")

        cache.get("a")
        cache.get("a")
        cache.get("b")

        cache.set("d", None, "value_d")

        assert "c" not in cache
        assert "a" in cache
        assert "b" in cache
        assert "d" in cache


class TestDummyLFU:
    def test_init(self):
        dummy = DummyLFU()
        assert dummy is not None

    def test_init_with_args(self):
        dummy = DummyLFU(1, 2, 3, key="value")
        assert dummy is not None

    def test_set(self):
        dummy = DummyLFU()
        result = dummy.set("key", "value")
        assert result is None

    def test_get(self):
        dummy = DummyLFU()
        result = dummy.get("key")
        assert result is None

    def test_contains(self):
        dummy = DummyLFU()
        assert "any_key" not in dummy
