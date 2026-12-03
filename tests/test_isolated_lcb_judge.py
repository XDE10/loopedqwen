"""Synthetic-only integration checks; no benchmark/private data is loaded."""
import hashlib
import json
import os
from pathlib import Path

import pytest

from scripts.isolated_lcb_judge import AUTHOR_GRADER_SHA256, grade_one


@pytest.fixture(scope="module")
def runtime_and_grader():
    runtime = os.environ.get("LCB_JUDGE_PYTHON")
    grader = os.environ.get("LCB_AUTHOR_GRADER")
    if not runtime or not grader:
        pytest.skip("Set LCB_JUDGE_PYTHON and LCB_AUTHOR_GRADER for sandbox integration tests")
    return runtime, grader


def functional_row():
    return {
        "public_test_cases": json.dumps([{"input": "2\n3", "output": "5", "testtype": "functional"}]),
        "private_test_cases": "[]", "metadata": json.dumps({"func_name": "add"}),
    }


def stdin_row():
    return {
        "public_test_cases": json.dumps([{"input": "2 3\n", "output": "5\n", "testtype": "stdin"}]),
        "private_test_cases": "[]", "metadata": "{}",
    }


@pytest.mark.parametrize("code,expected", [
    ("class Solution:\n    def add(self,a,b): return a+b", True),
    ("def add(a,b): return a+b", True),
    ("class Solution: pass\ndef add(a,b): return a+b", True),
    ("class Solution: add = 0\ndef add(a,b): return a+b", False),
    ("class Solution:\n    def add(self,a,b): return a-b", False),
    ("class Solution:\n    def add(self,a,b): raise ValueError('synthetic-secret')", False),
    (None, False),
])
def test_functional_dispatch(runtime_and_grader, code, expected):
    runtime, grader = runtime_and_grader
    result = grade_one(functional_row(), code, runtime, grader)
    assert result["execution_status"] == "judged", result
    assert result["passed"] is expected
    assert result["python_version"] == "3.12.3"
    assert result["grader_hash"] == AUTHOR_GRADER_SHA256
    assert "synthetic-secret" not in json.dumps(result)
    assert result["cpu_s"] >= 0


def test_stdin_stdout_normalization(runtime_and_grader):
    runtime, grader = runtime_and_grader
    result = grade_one(stdin_row(), "a,b=map(int,input().split()); print('\\n',a+b,'  \\n')", runtime, grader)
    assert result["execution_status"] == "judged", result
    assert result["passed"] is True


def test_isolation(runtime_and_grader):
    runtime, grader = runtime_and_grader
    # The synthetic submission asserts that host paths and network endpoints
    # cannot be used. It cannot see the repository mounted on the host.
    repo = str(Path(__file__).resolve().parents[1])
    code = (
        "import os, socket\n"
        f"assert not os.path.exists({repo!r})\n"
        "assert not os.path.exists('/home')\n"
        "assert not any('TOKEN' in k or 'PROXY' in k for k in os.environ)\n"
        "s=socket.socket(); s.settimeout(.2)\n"
        "assert s.connect_ex(('127.0.0.1',9)) != 0\n"
        "print(sum(map(int,input().split())))\n"
    )
    result = grade_one(stdin_row(), code, runtime, grader)
    assert result["execution_status"] == "judged", result
    assert result["passed"] is True
    isolation = result["isolation"]
    assert isolation["network_namespace_changed"]
    assert isolation["pid_namespace_changed"]
    assert isolation["grader_mount_readonly"]
    assert not isolation["host_repo_visible"]
    assert not isolation["host_home_visible"]


def test_author_stdin_timeout_is_a_verdict(runtime_and_grader):
    runtime, grader = runtime_and_grader
    result = grade_one(stdin_row(), "while True: pass", runtime, grader)
    assert result["execution_status"] == "judged", result
    assert result["passed"] is False
    assert 2.8 <= result["judge_elapsed_s"] < 6


def test_modified_grader_is_infrastructure_error(runtime_and_grader, tmp_path):
    runtime, _ = runtime_and_grader
    path = tmp_path / "modified.py"
    path.write_text("# different judge\n")
    result = grade_one(stdin_row(), "print(5)", runtime, path)
    assert result["passed"] is None
    assert result["execution_status"] == "infra_error"
    assert result["error_type"] == "GraderHashMismatch"
    assert result["grader_hash"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_bad_dataset_is_infrastructure_error(runtime_and_grader):
    runtime, grader = runtime_and_grader
    result = grade_one({"public_test_cases": "not-json"}, "print(5)", runtime, grader)
    assert result["passed"] is None
    assert result["execution_status"] == "infra_error"
    assert result["error_type"] == "JSONDecodeError"
