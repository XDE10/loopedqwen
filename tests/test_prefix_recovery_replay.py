"""Accounting/integrity tests; no benchmark private cases or model calls."""
import pytest

from scripts.compare_prefix_recovery import ARMS, paired_comparison, summarize
from scripts.replay_prefix_recovery import (
    execution_id, sha_file, validate_judge_receipt, verify_frozen, write_json,
)


def row(index, author=False, legacy=False, full=False, compiled=False):
    arms = {}
    for arm in ARMS:
        passed = author if arm == "author" else legacy if arm == "legacy" else full
        arms[arm] = {
            "passed": passed, "execution_status": "judged", "code_sha256": "original" if compiled or arm == "author" else arm,
            "budget_violation": False, "selector_cpu_seconds": .01, "selector_wall_seconds": .02,
        }
    return {"question_id": str(index), "platform": "synthetic", "index": index,
            "archived_passed": author, "original_compiles": compiled, "arms": arms}


def test_paired_counts_directions_and_exact_small_sample_test():
    rows = [row(i, full=True) for i in range(6)]
    comparison = paired_comparison(rows, "full", "author")
    assert comparison["wins"] == comparison["net"] == 6
    assert comparison["losses"] == 0
    assert comparison["exact_mcnemar_two_sided_p"] == .03125
    assert paired_comparison(rows[:4], "full", "author")["exact_mcnemar_two_sided_p"] == .125
    assert paired_comparison(rows, "author", "full")["net"] == -6


def test_gate_requires_incremental_win_over_legacy_and_preservation():
    rows = [row(i, legacy=i < 5, full=True) for i in range(6)]
    rows.append(row(6, author=True, legacy=True, full=True, compiled=True))
    result = summarize(rows)
    assert result["gate"]["recommend_prepare_independent_holdout"]
    rows[5]["arms"]["legacy"]["passed"] = True
    assert not summarize(rows)["gate"]["recommend_prepare_independent_holdout"]
    rows[5]["arms"]["legacy"]["passed"] = False
    rows[6]["arms"]["full"]["code_sha256"] = "changed"
    assert not summarize(rows)["gate"]["recommend_prepare_independent_holdout"]


def test_gate_rejects_budget_violations_and_baseline_drift():
    rows = [row(i, full=True) for i in range(6)]
    rows[0]["arms"]["full"]["budget_violation"] = True
    assert not summarize(rows)["gate"]["numerical_thresholds_met"]
    rows[0]["arms"]["full"]["budget_violation"] = False
    rows[0]["archived_passed"] = True
    result = summarize(rows)
    assert result["gate"]["numerical_thresholds_met"]
    assert not result["gate"]["recommend_prepare_independent_holdout"]
    assert result["author_replay_mismatch_ids"] == ["0"]


def test_infrastructure_errors_and_nonboolean_labels_never_count_as_wrong():
    rows = [row(0)]
    rows[0]["arms"]["full"].update(execution_status="infra_error", passed=None)
    with pytest.raises(ValueError, match="infrastructure"):
        summarize(rows)
    rows[0]["arms"]["full"].update(execution_status="judged", passed="false")
    with pytest.raises(ValueError, match="boolean"):
        summarize(rows)


def test_execution_id_does_not_reuse_code_across_questions_or_protocols():
    assert execution_id(1, "same", "p1") != execution_id(2, "same", "p1")
    assert execution_id(1, "same", "p1") != execution_id(1, "same", "p2")
    assert execution_id(1, None, "p1") != execution_id(1, "", "p1")


def valid_receipt():
    job = {"index": 0, "question_id": "example", "code_sha256": "code"}
    protocol = {"canonical_grader_sha256": "judge", "judge_python": "3.12.3"}
    receipt = {**job, "execution_id": execution_id(0, "code", "protocol"),
               "protocol_sha256": "protocol", "grader_hash": "judge", "python_version": "3.12.3",
               "passed": True, "execution_status": "judged", "isolation": {
                   "network_namespace_changed": True, "pid_namespace_changed": True,
                   "grader_mount_readonly": True, "host_repo_visible": False,
                   "host_home_visible": False, "effective_capabilities": "0000000000000000", "gpu_used": False}}
    return job, protocol, receipt


@pytest.mark.parametrize("field,bad_value", [
    ("question_id", "other"), ("index", 1), ("code_sha256", "other"),
    ("grader_hash", "other"), ("python_version", "3.12.16"), ("passed", 1),
    ("protocol_sha256", "other"), ("execution_id", "other"),
])
def test_resume_rejects_misattributed_receipts(field, bad_value):
    job, protocol, receipt = valid_receipt()
    validate_judge_receipt(receipt, job, protocol, "protocol")
    receipt[field] = bad_value
    with pytest.raises(ValueError):
        validate_judge_receipt(receipt, job, protocol, "protocol")


@pytest.mark.parametrize("field,bad_value", [
    ("network_namespace_changed", False), ("host_repo_visible", True),
    ("grader_mount_readonly", False), ("gpu_used", True),
])
def test_resume_rejects_broken_isolation(field, bad_value):
    job, protocol, receipt = valid_receipt()
    receipt["isolation"][field] = bad_value
    with pytest.raises(ValueError, match="isolation"):
        validate_judge_receipt(receipt, job, protocol, "protocol")


def test_frozen_manifest_and_receipt_tampering_is_detected(tmp_path):
    out, materialized = tmp_path / "out", tmp_path / "inputs"
    out.mkdir(); materialized.mkdir()
    grader = tmp_path / "grader.py"
    grader.write_text("frozen grader")
    for name in ("prefix_inputs.jsonl", "archive_receipts.jsonl"):
        (materialized / name).write_text("frozen " + name)
    (out / "selection_manifest.jsonl").write_text("frozen selections")
    protocol = {"selection_manifest_sha256": sha_file(out / "selection_manifest.jsonl"),
                "prefix_inputs_sha256": sha_file(materialized / "prefix_inputs.jsonl"),
                "archive_receipts_sha256": sha_file(materialized / "archive_receipts.jsonl"),
                "canonical_grader_sha256": sha_file(grader), "source_file_sha256": {}}
    write_json(out / "protocol.json", protocol)
    write_json(out / "freeze_receipt.json", {"protocol_sha256": sha_file(out / "protocol.json")})
    verify_frozen(out, materialized, grader)
    (out / "selection_manifest.jsonl").write_text("changed after test feedback")
    with pytest.raises(ValueError, match="modified"):
        verify_frozen(out, materialized, grader)
