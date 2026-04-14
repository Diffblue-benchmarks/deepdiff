"""Tests to improve coverage for DeepDiff._diff_str method"""
import pytest
from enum import Enum
from deepdiff import DeepDiff


class Color(Enum):
    RED = 'red'
    BLUE = 'blue'
    GREEN = 'green'


class Size(Enum):
    SMALL = 'small'
    MEDIUM = 'medium'
    LARGE = 'large'


def test_diff_str_memoryview_ascii_decodable():
    """Test _diff_str with memoryview that can be decoded as ASCII (lines 1083-1084)"""
    # memoryview that can be decoded as ASCII - must ignore type differences
    t1 = memoryview(b'hello')
    t2 = 'world'
    diff = DeepDiff(t1, t2, ignore_type_in_groups=[(str, bytes, memoryview)])
    assert 'values_changed' in diff


def test_diff_str_memoryview_non_ascii():
    """Test _diff_str with memoryview that cannot be decoded as ASCII (lines 1085-1086)"""
    # memoryview with non-ASCII bytes that will raise UnicodeDecodeError
    t1 = memoryview(b'\xff\xfe\x00\x01')
    t2 = 'test'
    diff = DeepDiff(t1, t2, ignore_type_in_groups=[(str, bytes, memoryview)])
    # Should still report values_changed but without diff details
    assert 'values_changed' in diff


def test_diff_str_bytes_non_ascii_t1():
    """Test _diff_str with bytes (t1) that cannot be decoded as ASCII (lines 1090-1091)"""
    # bytes with non-ASCII that will raise UnicodeDecodeError
    t1 = b'\xff\xfe\x00\x01'
    t2 = 'test'
    diff = DeepDiff(t1, t2, ignore_type_in_groups=[(str, bytes)])
    # Should still report values_changed but without diff details
    assert 'values_changed' in diff


def test_diff_str_memoryview_ascii_decodable_t2():
    """Test _diff_str with memoryview as t2 that can be decoded as ASCII (lines 1094-1095)"""
    # memoryview as t2 that can be decoded as ASCII
    t1 = 'hello'
    t2 = memoryview(b'world')
    diff = DeepDiff(t1, t2, ignore_type_in_groups=[(str, bytes, memoryview)])
    assert 'values_changed' in diff


def test_diff_str_memoryview_non_ascii_t2():
    """Test _diff_str with memoryview as t2 that cannot be decoded as ASCII (lines 1096-1097)"""
    # memoryview with non-ASCII bytes that will raise UnicodeDecodeError
    t1 = 'test'
    t2 = memoryview(b'\xff\xfe\x00\x01')
    diff = DeepDiff(t1, t2, ignore_type_in_groups=[(str, bytes, memoryview)])
    # Should still report values_changed but without diff details
    assert 'values_changed' in diff


def test_diff_str_bytes_non_ascii_t2():
    """Test _diff_str with bytes (t2) that cannot be decoded as ASCII (lines 1101-1102)"""
    # bytes with non-ASCII that will raise UnicodeDecodeError
    t1 = 'test'
    t2 = b'\xff\xfe\x00\x01'
    diff = DeepDiff(t1, t2, ignore_type_in_groups=[(str, bytes)])
    # Should still report values_changed but without diff details
    assert 'values_changed' in diff


def test_diff_str_enum_t1():
    """Test _diff_str when t1 is Enum (line 1105)"""
    # When t1 is an Enum - use ignore_type_in_groups to force _diff_str path
    t1 = Color.RED
    t2 = 'blue'
    diff = DeepDiff(t1, t2, ignore_type_in_groups=[(Color, str)])
    assert 'values_changed' in diff


def test_diff_str_enum_t2():
    """Test _diff_str when t2 is Enum (line 1108)"""
    # When t2 is an Enum - use ignore_type_in_groups to force _diff_str path
    t1 = 'small'
    t2 = Size.LARGE
    diff = DeepDiff(t1, t2, ignore_type_in_groups=[(str, Size)])
    assert 'values_changed' in diff


def test_diff_str_both_enums():
    """Test _diff_str when both t1 and t2 are Enums (lines 1105, 1108)"""
    # When both are Enums with different values
    t1 = Color.RED
    t2 = Color.BLUE
    diff = DeepDiff(t1, t2)
    assert 'values_changed' in diff


def test_diff_str_multiline_with_diff():
    """Test _diff_str with multiline strings that generates unified diff (lines 1115-1119)"""
    # Multiline strings with differences
    t1 = "line1\nline2\nline3"
    t2 = "line1\nmodified\nline3"
    diff = DeepDiff(t1, t2)
    assert 'values_changed' in diff
    # Check that diff was generated
    values_changed = diff['values_changed']['root']
    # In text result, diff is stored as a dict key
    assert 'diff' in values_changed
    # Verify the diff contains expected markers
    diff_text = values_changed['diff']
    assert '- line2' in diff_text or '-line2' in diff_text
    assert '+ modified' in diff_text or '+modified' in diff_text


def test_diff_str_multiline_t1_only():
    """Test _diff_str with only t1 having newlines (line 1114)"""
    # Only t1 has newlines
    t1 = "line1\nline2\nline3"
    t2 = "different"
    diff = DeepDiff(t1, t2)
    assert 'values_changed' in diff
    # Should generate diff since t1 has newlines
    values_changed = diff['values_changed']['root']
    assert 'diff' in values_changed


def test_diff_str_multiline_t2_only():
    """Test _diff_str with only t2 having newlines (line 1114)"""
    # Only t2 has newlines (checking isinstance(t2_str, str) condition)
    t1 = "different"
    t2 = "line1\nline2\nline3"
    diff = DeepDiff(t1, t2)
    assert 'values_changed' in diff
    # Should generate diff since t2 has newlines and is a string
    values_changed = diff['values_changed']['root']
    assert 'diff' in values_changed


def test_diff_str_multiline_both():
    """Test _diff_str with both having newlines but same content (line 1114)"""
    # Both have newlines, same content
    t1 = "line1\nline2\nline3"
    t2 = "line1\nline2\nline3"
    diff = DeepDiff(t1, t2)
    # Should be empty since they're equal
    assert not diff


def test_diff_str_memoryview_both():
    """Test _diff_str with both t1 and t2 as memoryview"""
    # Both as memoryview
    t1 = memoryview(b'hello')
    t2 = memoryview(b'world')
    diff = DeepDiff(t1, t2)
    assert 'values_changed' in diff
