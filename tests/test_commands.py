import json
import os
import tempfile
from pathlib import Path
from click.testing import CliRunner
import pytest
from deepdiff.commands import cli, diff, patch, grep, extract
from deepdiff import DeepDiff, Delta


@pytest.fixture
def runner():
    """Fixture to provide a Click CLI runner"""
    return CliRunner()


@pytest.fixture
def temp_json_files():
    """Fixture to create temporary JSON files for testing"""
    with tempfile.TemporaryDirectory() as tmpdir:
        file1 = Path(tmpdir) / "test1.json"
        file2 = Path(tmpdir) / "test2.json"
        file1.write_text('{"name": "John", "age": 30, "city": "New York"}')
        file2.write_text('{"name": "Jane", "age": 25, "city": "New York"}')
        yield str(file1), str(file2)


@pytest.fixture
def temp_csv_files():
    """Fixture to create temporary CSV files for testing"""
    with tempfile.TemporaryDirectory() as tmpdir:
        file1 = Path(tmpdir) / "test1.csv"
        file2 = Path(tmpdir) / "test2.csv"
        file1.write_text("name,age\nJohn,30\nJane,25")
        file2.write_text("name,age\nJohn,31\nJane,25")
        yield str(file1), str(file2)


@pytest.fixture
def temp_delta_files():
    """Fixture to create temporary files for patch testing"""
    with tempfile.TemporaryDirectory() as tmpdir:
        original = Path(tmpdir) / "original.json"
        modified = Path(tmpdir) / "modified.json"
        delta_file = Path(tmpdir) / "delta.bin"

        original_data = {"name": "John", "age": 30}
        modified_data = {"name": "John", "age": 31}

        original.write_text(json.dumps(original_data))
        modified.write_text(json.dumps(modified_data))

        # Create a delta
        diff = DeepDiff(original_data, modified_data)
        delta = Delta(diff)
        delta_file.write_bytes(delta.dumps())

        yield str(original), str(delta_file)


def test_cli_group(runner):
    """Test the main CLI group command"""
    result = runner.invoke(cli, ['--help'])
    assert result.exit_code == 0
    assert 'A simple command line tool' in result.output


def test_diff_basic_json(runner, temp_json_files):
    """Test basic diff command with JSON files"""
    file1, file2 = temp_json_files
    result = runner.invoke(cli, ['diff', file1, file2])
    assert result.exit_code == 0
    assert 'name' in result.output or 'age' in result.output


def test_diff_with_ignore_order(runner, temp_json_files):
    """Test diff with ignore-order flag"""
    file1, file2 = temp_json_files
    result = runner.invoke(cli, ['diff', file1, file2, '--ignore-order'])
    assert result.exit_code == 0


def test_diff_with_verbose_level(runner, temp_json_files):
    """Test diff with verbose level option"""
    file1, file2 = temp_json_files
    result = runner.invoke(cli, ['diff', file1, file2, '--verbose-level', '2'])
    assert result.exit_code == 0


def test_diff_with_view_tree(runner, temp_json_files):
    """Test diff with tree view (default)"""
    file1, file2 = temp_json_files
    result = runner.invoke(cli, ['diff', file1, file2, '--view', 'tree'])
    assert result.exit_code == 0


def test_diff_with_view_colored(runner, temp_json_files):
    """Test diff with colored view"""
    file1, file2 = temp_json_files
    result = runner.invoke(cli, ['diff', file1, file2, '--view', 'colored'])
    assert result.exit_code == 0


def test_diff_with_view_colored_compact(runner, temp_json_files):
    """Test diff with colored_compact view"""
    file1, file2 = temp_json_files
    result = runner.invoke(cli, ['diff', file1, file2, '--view', 'colored_compact'])
    assert result.exit_code == 0


def test_diff_csv_files(runner, temp_csv_files):
    """Test diff with CSV files"""
    file1, file2 = temp_csv_files
    result = runner.invoke(cli, ['diff', file1, file2])
    assert result.exit_code == 0


def test_diff_with_create_patch(runner, temp_json_files):
    """Test diff with create-patch flag"""
    file1, file2 = temp_json_files
    result = runner.invoke(cli, ['diff', file1, file2, '--create-patch'])
    assert result.exit_code == 0


def test_diff_with_exclude_paths(runner, temp_json_files):
    """Test diff with exclude-paths option"""
    file1, file2 = temp_json_files
    result = runner.invoke(cli, ['diff', file1, file2, '--exclude-paths', 'root[\'name\']'])
    assert result.exit_code == 0


def test_diff_with_ignore_string_type_changes(runner, temp_json_files):
    """Test diff with ignore-string-type-changes flag"""
    file1, file2 = temp_json_files
    result = runner.invoke(cli, ['diff', file1, file2, '--ignore-string-type-changes'])
    assert result.exit_code == 0


def test_diff_with_ignore_numeric_type_changes(runner, temp_json_files):
    """Test diff with ignore-numeric-type-changes flag"""
    file1, file2 = temp_json_files
    result = runner.invoke(cli, ['diff', file1, file2, '--ignore-numeric-type-changes'])
    assert result.exit_code == 0


def test_diff_with_ignore_type_subclasses(runner, temp_json_files):
    """Test diff with ignore-type-subclasses flag"""
    file1, file2 = temp_json_files
    result = runner.invoke(cli, ['diff', file1, file2, '--ignore-type-subclasses'])
    assert result.exit_code == 0


def test_diff_with_ignore_string_case(runner, temp_json_files):
    """Test diff with ignore-string-case flag"""
    file1, file2 = temp_json_files
    result = runner.invoke(cli, ['diff', file1, file2, '--ignore-string-case'])
    assert result.exit_code == 0


def test_diff_with_ignore_nan_inequality(runner, temp_json_files):
    """Test diff with ignore-nan-inequality flag"""
    file1, file2 = temp_json_files
    result = runner.invoke(cli, ['diff', file1, file2, '--ignore-nan-inequality'])
    assert result.exit_code == 0


def test_diff_with_include_private_variables(runner, temp_json_files):
    """Test diff with include-private-variables flag"""
    file1, file2 = temp_json_files
    result = runner.invoke(cli, ['diff', file1, file2, '--include-private-variables'])
    assert result.exit_code == 0


def test_diff_with_report_repetition(runner, temp_json_files):
    """Test diff with report-repetition flag"""
    file1, file2 = temp_json_files
    result = runner.invoke(cli, ['diff', file1, file2, '--report-repetition'])
    assert result.exit_code == 0


def test_diff_with_significant_digits(runner, temp_json_files):
    """Test diff with significant-digits option"""
    file1, file2 = temp_json_files
    result = runner.invoke(cli, ['diff', file1, file2, '--significant-digits', '3'])
    assert result.exit_code == 0


def test_diff_with_progress_logger_info(runner, temp_json_files):
    """Test diff with progress-logger set to info"""
    file1, file2 = temp_json_files
    result = runner.invoke(cli, ['diff', file1, file2, '--progress-logger', 'info'])
    assert result.exit_code == 0


def test_diff_with_progress_logger_error(runner, temp_json_files):
    """Test diff with progress-logger set to error"""
    file1, file2 = temp_json_files
    result = runner.invoke(cli, ['diff', file1, file2, '--progress-logger', 'error'])
    assert result.exit_code == 0


def test_diff_with_get_deep_distance(runner, temp_json_files):
    """Test diff with get-deep-distance flag"""
    file1, file2 = temp_json_files
    result = runner.invoke(cli, ['diff', file1, file2, '--get-deep-distance'])
    assert result.exit_code == 0


def test_patch_basic(runner, temp_delta_files):
    """Test basic patch command"""
    original, delta_file = temp_delta_files
    result = runner.invoke(cli, ['patch', original, delta_file])
    assert result.exit_code == 0

    # Verify the file was patched
    with open(original) as f:
        patched_data = json.load(f)
    assert patched_data['age'] == 31


def test_patch_with_backup(runner):
    """Test patch command with backup flag"""
    with tempfile.TemporaryDirectory() as tmpdir:
        original = Path(tmpdir) / "original.json"
        delta_file = Path(tmpdir) / "delta.bin"

        original_data = {"name": "John", "age": 30}
        modified_data = {"name": "John", "age": 31}

        original.write_text(json.dumps(original_data))

        # Create a delta
        diff = DeepDiff(original_data, modified_data)
        delta = Delta(diff)
        delta_file.write_bytes(delta.dumps())

        result = runner.invoke(cli, ['patch', str(original), str(delta_file), '--backup'])
        assert result.exit_code == 0

        # Verify the file was patched
        with open(original) as f:
            patched_data = json.load(f)
        assert patched_data['age'] == 31


def test_patch_with_raise_errors(runner, temp_delta_files):
    """Test patch command with raise-errors flag"""
    original, delta_file = temp_delta_files
    result = runner.invoke(cli, ['patch', original, delta_file, '--raise-errors'])
    assert result.exit_code == 0


def test_grep_basic(runner):
    """Test basic grep command"""
    with tempfile.TemporaryDirectory() as tmpdir:
        test_file = Path(tmpdir) / "test.json"
        test_file.write_text('{"name": "John", "age": 30, "nested": {"key": "value"}}')

        result = runner.invoke(cli, ['grep', 'John', str(test_file)])
        assert result.exit_code == 0
        assert 'John' in result.output or 'name' in result.output


def test_grep_with_ignore_case(runner):
    """Test grep with ignore-case flag"""
    with tempfile.TemporaryDirectory() as tmpdir:
        test_file = Path(tmpdir) / "test.json"
        test_file.write_text('{"name": "John", "age": 30}')

        result = runner.invoke(cli, ['grep', 'john', str(test_file), '--ignore-case'])
        assert result.exit_code == 0


def test_grep_with_exact_match(runner):
    """Test grep with exact-match flag"""
    with tempfile.TemporaryDirectory() as tmpdir:
        test_file = Path(tmpdir) / "test.json"
        test_file.write_text('{"name": "John", "age": 30}')

        result = runner.invoke(cli, ['grep', 'John', str(test_file), '--exact-match'])
        assert result.exit_code == 0


def test_grep_with_verbose_level(runner):
    """Test grep with verbose-level option"""
    with tempfile.TemporaryDirectory() as tmpdir:
        test_file = Path(tmpdir) / "test.json"
        test_file.write_text('{"name": "John", "age": 30}')

        result = runner.invoke(cli, ['grep', 'John', str(test_file), '--verbose-level', '2'])
        assert result.exit_code == 0


def test_grep_with_exclude_paths(runner):
    """Test grep with exclude-paths option"""
    with tempfile.TemporaryDirectory() as tmpdir:
        test_file = Path(tmpdir) / "test.json"
        test_file.write_text('{"name": "John", "age": 30, "city": "John"}')

        result = runner.invoke(cli, ['grep', 'John', str(test_file), '--exclude-paths', 'root[\'city\']'])
        assert result.exit_code == 0


def test_extract_basic(runner):
    """Test basic extract command"""
    with tempfile.TemporaryDirectory() as tmpdir:
        test_file = Path(tmpdir) / "test.json"
        test_file.write_text('{"name": "John", "age": 30, "address": {"city": "New York"}}')

        result = runner.invoke(cli, ['extract', 'root[\'name\']', str(test_file)])
        assert result.exit_code == 0
        assert 'John' in result.output


def test_extract_nested_path(runner):
    """Test extract with nested path"""
    with tempfile.TemporaryDirectory() as tmpdir:
        test_file = Path(tmpdir) / "test.json"
        test_file.write_text('{"name": "John", "age": 30, "address": {"city": "New York"}}')

        result = runner.invoke(cli, ['extract', 'root[\'address\'][\'city\']', str(test_file)])
        assert result.exit_code == 0
        assert 'New York' in result.output


def test_extract_with_debug(runner):
    """Test extract with debug flag"""
    with tempfile.TemporaryDirectory() as tmpdir:
        test_file = Path(tmpdir) / "test.json"
        test_file.write_text('{"name": "John", "age": 30}')

        result = runner.invoke(cli, ['extract', 'root[\'name\']', str(test_file), '--debug'])
        assert result.exit_code == 0


def test_diff_with_cache_size(runner, temp_json_files):
    """Test diff with cache-size option"""
    file1, file2 = temp_json_files
    result = runner.invoke(cli, ['diff', file1, file2, '--cache-size', '100'])
    assert result.exit_code == 0


def test_diff_with_cache_tuning_sample_size(runner, temp_json_files):
    """Test diff with cache-tuning-sample-size option"""
    file1, file2 = temp_json_files
    result = runner.invoke(cli, ['diff', file1, file2, '--cache-tuning-sample-size', '10'])
    assert result.exit_code == 0


def test_diff_with_cache_purge_level(runner, temp_json_files):
    """Test diff with cache-purge-level option"""
    file1, file2 = temp_json_files
    result = runner.invoke(cli, ['diff', file1, file2, '--cache-purge-level', '2'])
    assert result.exit_code == 0


def test_diff_with_cutoff_distance_for_pairs(runner, temp_json_files):
    """Test diff with cutoff-distance-for-pairs option"""
    file1, file2 = temp_json_files
    result = runner.invoke(cli, ['diff', file1, file2, '--cutoff-distance-for-pairs', '0.5'])
    assert result.exit_code == 0


def test_diff_with_cutoff_intersection_for_pairs(runner, temp_json_files):
    """Test diff with cutoff-intersection-for-pairs option"""
    file1, file2 = temp_json_files
    result = runner.invoke(cli, ['diff', file1, file2, '--cutoff-intersection-for-pairs', '0.5'])
    assert result.exit_code == 0


def test_diff_with_max_passes(runner, temp_json_files):
    """Test diff with max-passes option"""
    file1, file2 = temp_json_files
    result = runner.invoke(cli, ['diff', file1, file2, '--max-passes', '100'])
    assert result.exit_code == 0


def test_diff_with_max_diffs(runner, temp_json_files):
    """Test diff with max_diffs option"""
    file1, file2 = temp_json_files
    result = runner.invoke(cli, ['diff', file1, file2, '--max_diffs', '10'])
    assert result.exit_code == 0


def test_diff_with_number_format_notation_f(runner, temp_json_files):
    """Test diff with number-format-notation set to 'f'"""
    file1, file2 = temp_json_files
    result = runner.invoke(cli, ['diff', file1, file2, '--number-format-notation', 'f'])
    assert result.exit_code == 0


def test_diff_with_number_format_notation_e(runner, temp_json_files):
    """Test diff with number-format-notation set to 'e'"""
    file1, file2 = temp_json_files
    result = runner.invoke(cli, ['diff', file1, file2, '--number-format-notation', 'e'])
    assert result.exit_code == 0


def test_diff_tsv_files(runner):
    """Test diff with TSV files"""
    with tempfile.TemporaryDirectory() as tmpdir:
        file1 = Path(tmpdir) / "test1.tsv"
        file2 = Path(tmpdir) / "test2.tsv"
        file1.write_text("name\tage\nJohn\t30\nJane\t25")
        file2.write_text("name\tage\nJohn\t31\nJane\t25")

        result = runner.invoke(cli, ['diff', str(file1), str(file2)])
        assert result.exit_code == 0


def test_diff_with_exclude_regex_paths(runner, temp_json_files):
    """Test diff with exclude-regex-paths option"""
    file1, file2 = temp_json_files
    result = runner.invoke(cli, ['diff', file1, file2, '--exclude-regex-paths', '.*name.*'])
    assert result.exit_code == 0


def test_grep_with_exclude_regex_paths(runner):
    """Test grep with exclude-regex-paths option"""
    with tempfile.TemporaryDirectory() as tmpdir:
        test_file = Path(tmpdir) / "test.json"
        test_file.write_text('{"name": "John", "age": 30}')

        result = runner.invoke(cli, ['grep', 'John', str(test_file), '--exclude-regex-paths', '.*age.*'])
        assert result.exit_code == 0
