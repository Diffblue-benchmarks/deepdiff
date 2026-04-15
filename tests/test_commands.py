import json
import os
import pytest
from click.testing import CliRunner
from deepdiff.commands import cli


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def t1_json(tmp_path):
    data = {"a": 1, "b": 2, "c": [1, 2, 3]}
    p = tmp_path / "t1.json"
    p.write_text(json.dumps(data))
    return str(p)


@pytest.fixture
def t2_json(tmp_path):
    data = {"a": 1, "b": 3, "c": [1, 2, 4]}
    p = tmp_path / "t2.json"
    p.write_text(json.dumps(data))
    return str(p)


@pytest.fixture
def t1_csv(tmp_path):
    content = "name,age\nAlice,30\nBob,25\n"
    p = tmp_path / "t1.csv"
    p.write_text(content)
    return str(p)


@pytest.fixture
def t2_csv(tmp_path):
    content = "name,age\nAlice,31\nBob,25\n"
    p = tmp_path / "t2.csv"
    p.write_text(content)
    return str(p)


class TestDiffCommand:
    def test_diff_basic(self, runner, t1_json, t2_json):
        result = runner.invoke(cli, ['diff', t1_json, t2_json])
        assert result.exit_code == 0
        assert result.output

    def test_diff_tree_view(self, runner, t1_json, t2_json):
        result = runner.invoke(cli, ['diff', t1_json, t2_json, '--view', 'tree'])
        assert result.exit_code == 0

    def test_diff_colored_view(self, runner, t1_json, t2_json):
        result = runner.invoke(cli, ['diff', t1_json, t2_json, '--view', 'colored'])
        assert result.exit_code == 0

    def test_diff_colored_compact_view(self, runner, t1_json, t2_json):
        result = runner.invoke(cli, ['diff', t1_json, t2_json, '--view', 'colored_compact'])
        assert result.exit_code == 0

    def test_diff_create_patch(self, runner, t1_json, t2_json):
        result = runner.invoke(cli, ['diff', t1_json, t2_json, '--create-patch'])
        assert result.exit_code == 0
        assert result.output_bytes or result.output is not None

    def test_diff_identical_files(self, runner, tmp_path):
        data = {"x": 10}
        p1 = tmp_path / "same1.json"
        p2 = tmp_path / "same2.json"
        p1.write_text(json.dumps(data))
        p2.write_text(json.dumps(data))
        result = runner.invoke(cli, ['diff', str(p1), str(p2)])
        assert result.exit_code == 0

    def test_diff_csv_files(self, runner, t1_csv, t2_csv):
        result = runner.invoke(cli, ['diff', t1_csv, t2_csv])
        assert result.exit_code == 0

    def test_diff_ignore_order(self, runner, t1_json, t2_json):
        result = runner.invoke(cli, ['diff', t1_json, t2_json, '--ignore-order'])
        assert result.exit_code == 0

    def test_diff_significant_digits(self, runner, t1_json, t2_json):
        result = runner.invoke(cli, ['diff', t1_json, t2_json, '--significant-digits', '2'])
        assert result.exit_code == 0

    def test_diff_verbose_level(self, runner, t1_json, t2_json):
        result = runner.invoke(cli, ['diff', t1_json, t2_json, '--verbose-level', '0'])
        assert result.exit_code == 0

    def test_diff_exclude_paths(self, runner, t1_json, t2_json):
        result = runner.invoke(cli, ['diff', t1_json, t2_json, '--exclude-paths', 'root["b"]'])
        assert result.exit_code == 0

    def test_diff_progress_logger_error(self, runner, t1_json, t2_json):
        result = runner.invoke(cli, ['diff', t1_json, t2_json, '--progress-logger', 'error'])
        assert result.exit_code == 0


class TestPatchCommand:
    def test_patch_basic(self, runner, tmp_path):
        t1_data = {"a": 1, "b": 2}
        t2_data = {"a": 1, "b": 3}
        t1_file = tmp_path / "data.json"
        t1_file.write_text(json.dumps(t1_data))
        t2_file = tmp_path / "t2.json"
        t2_file.write_text(json.dumps(t2_data))

        # First create the delta
        from deepdiff import DeepDiff, Delta
        from deepdiff.serialization import save_content_to_path
        diff_result = DeepDiff(t1_data, t2_data)
        delta = Delta(diff_result)
        delta_file = tmp_path / "delta.delta"
        delta_file.write_bytes(delta.dumps())

        result = runner.invoke(cli, ['patch', str(t1_file), str(delta_file)])
        assert result.exit_code == 0

    def test_patch_with_backup(self, runner, tmp_path):
        t1_data = {"key": "old_value"}
        t2_data = {"key": "new_value"}
        data_file = tmp_path / "data.json"
        data_file.write_text(json.dumps(t1_data))

        from deepdiff import DeepDiff, Delta
        diff_result = DeepDiff(t1_data, t2_data)
        delta = Delta(diff_result)
        delta_file = tmp_path / "delta.delta"
        delta_file.write_bytes(delta.dumps())

        result = runner.invoke(cli, ['patch', str(data_file), str(delta_file), '--backup'])
        assert result.exit_code == 0


class TestGrepCommand:
    def test_grep_basic(self, runner, tmp_path):
        data = {"name": "Alice", "city": "Wonderland"}
        json_file = tmp_path / "data.json"
        json_file.write_text(json.dumps(data))
        result = runner.invoke(cli, ['grep', 'Alice', str(json_file)])
        assert result.exit_code == 0
        assert 'matched_values' in result.output or "root[" in result.output

    def test_grep_ignore_case(self, runner, tmp_path):
        data = {"name": "Alice", "city": "Wonderland"}
        json_file = tmp_path / "data.json"
        json_file.write_text(json.dumps(data))
        result = runner.invoke(cli, ['grep', 'alice', str(json_file), '--ignore-case'])
        assert result.exit_code == 0

    def test_grep_exact_match(self, runner, tmp_path):
        data = {"name": "Alice", "city": "Wonderland"}
        json_file = tmp_path / "data.json"
        json_file.write_text(json.dumps(data))
        result = runner.invoke(cli, ['grep', 'Alice', str(json_file), '--exact-match'])
        assert result.exit_code == 0

    def test_grep_not_found(self, runner, tmp_path):
        data = {"name": "Bob"}
        json_file = tmp_path / "data.json"
        json_file.write_text(json.dumps(data))
        result = runner.invoke(cli, ['grep', 'NonExistent', str(json_file)])
        assert result.exit_code == 0


class TestExtractCommand:
    def test_extract_basic(self, runner, tmp_path):
        data = {"a": {"b": 42}}
        json_file = tmp_path / "data.json"
        json_file.write_text(json.dumps(data))
        result = runner.invoke(cli, ['extract', "root['a']['b']", str(json_file)])
        assert result.exit_code == 0
        assert '42' in result.output

    def test_extract_list_item(self, runner, tmp_path):
        data = [10, 20, 30]
        json_file = tmp_path / "data.json"
        json_file.write_text(json.dumps(data))
        result = runner.invoke(cli, ['extract', 'root[1]', str(json_file)])
        assert result.exit_code == 0
        assert '20' in result.output

    def test_extract_nested(self, runner, tmp_path):
        data = {"users": [{"name": "Alice"}, {"name": "Bob"}]}
        json_file = tmp_path / "data.json"
        json_file.write_text(json.dumps(data))
        result = runner.invoke(cli, ['extract', "root['users'][0]['name']", str(json_file)])
        assert result.exit_code == 0
        assert 'Alice' in result.output
