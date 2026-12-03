"""Freeze prefix-only selections, then independently replay the canonical CPU judge.

The freeze command cannot open the full benchmark. The judge command consumes
already-frozen code and never invokes a selector. Identical code is judged once
per question and shared across arms with an explicit execution ID.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.compare_prefix_recovery import ARMS, read_jsonl, summarize

DATA_SHA256 = "bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5"
TOKENIZER_SHA256 = "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"
GRADER_SHA256 = "02da748bc53f36b89c99f0f407e255ecf6c64d3c99ce9abc59b28ab6f5282362"
HANDOFF_SHA256 = "a336625b86be0ec6f1c02e98269f0c27df72cedfca317d425f657e1fe327e294"
SOURCE_FILES = (
    "scripts/capped_code_recovery.py", "scripts/eval_public_coding.py",
    "scripts/vllm_eval_uncapped.py", "requirements-prefix-recovery.txt",
    "scripts/materialize_prefix_inputs.py", "scripts/isolated_lcb_judge.py",
    "scripts/replay_prefix_recovery.py", "scripts/compare_prefix_recovery.py",
)
EXPECTED_CHANGED = {
    "legacy": {"abc387_f", "abc389_f", "abc394_e", "abc397_f", "abc397_e", "arc193_d"},
    "starter_fix": {"abc387_f", "abc389_f", "abc394_e", "abc397_f", "abc397_e", "arc193_d", "3674", "3781", "3701"},
    "natural_stop": {"abc387_f", "abc389_f", "abc394_e", "abc397_f", "abc397_e", "arc193_d", "3674", "3781", "3701", "3786"},
    "full": {"abc387_f", "abc389_f", "abc394_e", "abc397_f", "abc397_e", "arc193_d", "3674", "3781", "3701", "3786", "3789"},
}


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(1024 * 1024):
            h.update(block)
    return h.hexdigest()


def sha_json(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sha_code(code):
    return hashlib.sha256(code.encode()).hexdigest() if code is not None else None


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def write_jsonl(path, rows):
    with Path(path).open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def freeze_selections(materialized_dir, tokenizer_dir, output_dir, baseline_protocol, grader_source):
    """Select from public prefix inputs only, without importing the judge runner."""
    from tokenizers import Tokenizer, __version__ as tokenizers_version
    from scripts.capped_code_recovery import select_prefix_code, parse_starter_interface

    if platform.python_version() != "3.12.3":
        raise ValueError("Freeze under the judge's Python 3.12.3 for the compile-preservation guard")
    materialized_dir, tokenizer_dir, output_dir = map(Path, (materialized_dir, tokenizer_dir, output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "protocol.json").exists() or (output_dir / "selection_manifest.jsonl").exists():
        raise FileExistsError("Use a fresh output directory; frozen selections are never overwritten")
    if sha_file(tokenizer_dir / "tokenizer.json") != TOKENIZER_SHA256:
        raise ValueError("Tokenizer hash mismatch")
    if sha_file(grader_source) != GRADER_SHA256:
        raise ValueError("Canonical author grader hash mismatch")
    if tokenizers_version != "0.22.2":
        raise ValueError("Require the archived tokenizers 0.22.2")
    prefixes = read_jsonl(materialized_dir / "prefix_inputs.jsonl")
    receipts = read_jsonl(materialized_dir / "archive_receipts.jsonl")
    if [r["index"] for r in prefixes] != list(range(175)) or [r["index"] for r in receipts] != list(range(175)):
        raise ValueError("Require all 175 original indices in order")
    tokenizer = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
    prefix_keys = {"index", "question_id", "platform", "public_fields", "prefix_token_ids", "online_finish_reason", "max_tokens"}
    public_keys = {"original_index", "question_id", "question_title", "question_content", "platform", "difficulty", "contest_date", "contest_id", "starter_code", "public_test_cases"}
    selections, interfaces, extraction_mismatches = [], [], []
    for p, archived in zip(prefixes, receipts):
        if set(p) != prefix_keys or set(p["public_fields"]) - public_keys:
            raise ValueError("Prefix input violates public-field whitelist")
        if (p["question_id"], p["platform"]) != (archived["question_id"], archived["platform"]):
            raise ValueError("Archive identity mismatch")
        if p["max_tokens"] != 24576 or len(p["prefix_token_ids"]) > 24576:
            raise ValueError("Budget mismatch")
        starter = p["public_fields"].get("starter_code") or ""
        if p["platform"] == "leetcode":
            interfaces.append({"question_id": p["question_id"], "interface": parse_starter_interface(starter)})
        arms = {}
        for arm in ARMS:
            selected = select_prefix_code(p["prefix_token_ids"], tokenizer=tokenizer,
                                          starter_code=starter, finish_reason=p["online_finish_reason"],
                                          variant=arm, max_tokens=p["max_tokens"])
            if selected["selected_code_sha256"] != sha_code(selected["code"]):
                raise ValueError("Selector code/hash mismatch")
            arms[arm] = selected
        if arms["author"]["code"] != archived["original_code"]:
            extraction_mismatches.append(p["question_id"])
        if any(a["original_code"] != arms["author"]["code"] for a in arms.values()):
            raise ValueError("Experiment arms disagree about the original answer")
        selections.append({"index": p["index"], "question_id": p["question_id"], "platform": p["platform"],
                           "public_fields_sha256": sha_json(p["public_fields"]),
                           "prefix_token_ids_sha256": sha_json(p["prefix_token_ids"]),
                           "prefix_tokens": len(p["prefix_token_ids"]), "budget_tokens": p["max_tokens"],
                           "online_finish_reason": p["online_finish_reason"], "seed": archived["seed"],
                           "prompt_sha256": archived["prompt_sha256"], "raw_sha256": archived["raw_sha256"],
                           "original_compiles": arms["author"]["original_compiles"], "arms": arms})
    if extraction_mismatches:
        raise ValueError(f"Original extraction mismatch: {extraction_mismatches}")
    changed = {a: [r["question_id"] for r in selections if r["arms"][a]["changed"]] for a in ARMS}
    compiled_changes = {a: [r["question_id"] for r in selections if r["original_compiles"] and r["arms"][a]["changed"]] for a in ARMS}
    if any(compiled_changes.values()):
        raise ValueError(f"Compilable-original preservation failed: {compiled_changes}")
    expected_difference = {a: {"missing": sorted(want - set(changed[a])), "extra": sorted(set(changed[a]) - want)} for a, want in EXPECTED_CHANGED.items()}
    write_jsonl(output_dir / "selection_manifest.jsonl", selections)
    diagnostics = {"static": {"n": len(selections), "original_extraction_matches": len(selections),
                    "original_compilable_count": sum(r["original_compiles"] for r in selections),
                    "leetcode_interfaces": interfaces, "leetcode_interface_count": len(interfaces),
                    "invalid_interface_ids": [r["question_id"] for r in interfaces
                                              if not r["interface"]["valid"] or r["interface"]["kind"] != "functional"],
                    "changed_ids": changed,
                    "changed_counts": {a: len(ids) for a, ids in changed.items()},
                    "compilable_original_change_ids": compiled_changes,
                    "prior_report_candidate_differences": expected_difference,
                    "dispatch_correction": "getattr(Solution(), name, globals().get(name)): absent method falls back; present noncallable attribute shadows module function."}}
    protocol = {
        "schema_version": 1, "scope": "frozen_prefix_only_development_archive_cpu_replay",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(), "n": 175,
        "arms": list(ARMS), "budget_tokens": 24576, "judge_timeout_seconds": 12.0,
        "stdin_per_case_timeout_seconds": 3.0, "outer_sandbox_timeout_seconds": 45,
        "judge_workers": 4, "judge_python": platform.python_version(), "tokenizers_version": tokenizers_version,
        "canonical_grader_sha256": GRADER_SHA256, "dataset_sha256": DATA_SHA256,
        "tokenizer_sha256": TOKENIZER_SHA256, "handoff_sha256": HANDOFF_SHA256,
        "baseline_generation_protocol": json.loads(Path(baseline_protocol).read_text()),
        "selection_manifest_sha256": sha_file(output_dir / "selection_manifest.jsonl"),
        "prefix_inputs_sha256": sha_file(materialized_dir / "prefix_inputs.jsonl"),
        "archive_receipts_sha256": sha_file(materialized_dir / "archive_receipts.jsonl"),
        "materialization_receipt": json.loads((materialized_dir / "materialization_receipt.json").read_text()),
        "source_commit": _git("rev-parse", "HEAD"),
        "source_dirty_at_freeze": bool(_git("status", "--porcelain")),
        "source_file_sha256": {p: sha_file(ROOT / p) for p in SOURCE_FILES},
        "candidate_policy": "Each arm selects once before judging; no test feedback, suffix, resampling, model call, or candidate replacement.",
        "verdict_reuse_policy": "One actual judge invocation per question and unique code hash, shared only across identical frozen submissions.",
        "gate": {"net_vs_author_min": 6, "new_correct_vs_legacy_min": 1,
                 "compilable_original_changes_max": 0, "budget_violations_max": 0},
        "model_calls": 0, "gpu_hours": 0,
    }
    write_json(output_dir / "protocol.json", protocol)
    write_json(output_dir / "diagnostics.json", diagnostics)
    write_json(output_dir / "freeze_receipt.json", {
        "protocol_sha256": sha_file(output_dir / "protocol.json"),
        "selection_manifest_sha256": protocol["selection_manifest_sha256"],
    })
    for name in ("protocol.json", "selection_manifest.jsonl", "freeze_receipt.json"):
        (output_dir / name).chmod(0o444)
    return diagnostics["static"]


def verify_frozen(output_dir, materialized_dir, grader_source):
    output_dir, materialized_dir = Path(output_dir), Path(materialized_dir)
    receipt = json.loads((output_dir / "freeze_receipt.json").read_text())
    if sha_file(output_dir / "protocol.json") != receipt["protocol_sha256"]:
        raise ValueError("Frozen protocol was modified")
    protocol = json.loads((output_dir / "protocol.json").read_text())
    checks = [(output_dir / "selection_manifest.jsonl", protocol["selection_manifest_sha256"]),
              (materialized_dir / "prefix_inputs.jsonl", protocol["prefix_inputs_sha256"]),
              (materialized_dir / "archive_receipts.jsonl", protocol["archive_receipts_sha256"]),
              (Path(grader_source), protocol["canonical_grader_sha256"])]
    checks.extend((ROOT / p, h) for p, h in protocol["source_file_sha256"].items())
    for path, expected in checks:
        if sha_file(path) != expected:
            raise ValueError(f"Frozen dependency was modified: {path.name}")
    return protocol


def execution_id(index, code_hash, protocol_hash):
    return sha_json({"index": index, "code_sha256": code_hash, "protocol_sha256": protocol_hash})


def validate_judge_receipt(rec, job, protocol, protocol_hash):
    """Reject stale/misattributed receipts before reusing an actual verdict."""
    expected = {"index": job["index"], "question_id": job["question_id"],
                "code_sha256": job["code_sha256"], "protocol_sha256": protocol_hash,
                "grader_hash": protocol["canonical_grader_sha256"],
                "python_version": protocol["judge_python"], "execution_status": "judged",
                "execution_id": execution_id(job["index"], job["code_sha256"], protocol_hash)}
    if any(rec.get(k) != value for k, value in expected.items()) or type(rec.get("passed")) is not bool:
        raise ValueError("Judge receipt does not match the frozen submission/environment")
    isolation = rec.get("isolation") or {}
    if not (isolation.get("network_namespace_changed") is True
            and isolation.get("pid_namespace_changed") is True
            and isolation.get("grader_mount_readonly") is True
            and isolation.get("host_repo_visible") is False
            and isolation.get("host_home_visible") is False
            and isolation.get("effective_capabilities") == "0000000000000000"
            and isolation.get("gpu_used") is False):
        raise ValueError("Judge receipt lacks verified CPU-only isolation")


def judge_frozen(output_dir, materialized_dir, dataset, runtime_python, grader_source):
    from scripts.isolated_lcb_judge import grade_one

    output_dir, materialized_dir, dataset = map(Path, (output_dir, materialized_dir, dataset))
    protocol = verify_frozen(output_dir, materialized_dir, grader_source)
    if sha_file(dataset) != DATA_SHA256:
        raise ValueError("Full benchmark hash mismatch")
    runtime_version = subprocess.check_output([str(runtime_python), "-I", "-c", "import platform;print(platform.python_version())"], text=True).strip()
    if runtime_version != protocol["judge_python"]:
        raise ValueError("Judge Python differs from frozen compile-guard Python")
    # The full dataset is opened only in this judging stage. Private payloads stay
    # opaque here; decoding takes place inside grade_one's isolated process.
    items = read_jsonl(dataset)
    selections = read_jsonl(output_dir / "selection_manifest.jsonl")
    archives = read_jsonl(materialized_dir / "archive_receipts.jsonl")
    prefixes = read_jsonl(materialized_dir / "prefix_inputs.jsonl")
    if len(items) != protocol["n"] or len(selections) != protocol["n"]:
        raise ValueError("Frozen question count mismatch")
    protocol_hash = sha_file(output_dir / "protocol.json")
    jobs = {}
    for selection, p, item in zip(selections, prefixes, items):
        if (str(item["question_id"]), item["platform"]) != (selection["question_id"], selection["platform"]):
            raise ValueError("Benchmark identity differs from frozen selection")
        for key, val in p["public_fields"].items():
            actual = selection["index"] if key == "original_index" else item.get(key)
            if key == "question_id":
                actual = str(actual)
            if actual != val:
                raise ValueError(f"Public field mismatch at index {selection['index']}: {key}")
        for arm in ARMS:
            a = selection["arms"][arm]
            if a["selected_code_sha256"] != sha_code(a["code"]):
                raise ValueError("Frozen code/hash mismatch")
            key = execution_id(selection["index"], a["selected_code_sha256"], protocol_hash)
            jobs.setdefault(key, {"index": selection["index"], "question_id": selection["question_id"],
                                  "code_sha256": a["selected_code_sha256"], "code": a["code"]})
    journal = output_dir / "judge_executions.jsonl"
    completed = {}
    if journal.exists():
        for rec in read_jsonl(journal):
            if rec["execution_id"] not in jobs or rec["protocol_sha256"] != protocol_hash:
                raise ValueError("Stale or foreign judge journal")
            if rec["execution_status"] != "judged":
                raise ValueError("Existing infrastructure failure: preserve this run and repair in a separate judge attempt")
            if rec["execution_id"] in completed:
                raise ValueError("Duplicate judge execution receipt")
            validate_judge_receipt(rec, jobs[rec["execution_id"]], protocol, protocol_hash)
            completed[rec["execution_id"]] = rec
    pending = {k: v for k, v in jobs.items() if k not in completed}
    started = time.perf_counter()
    def invoke(key, job):
        result = grade_one(items[job["index"]], job["code"], runtime_python=runtime_python,
                           grader_source=grader_source, outer_timeout=protocol["outer_sandbox_timeout_seconds"])
        receipt = {**result, "execution_id": key, "index": job["index"], "question_id": job["question_id"],
                   "code_sha256": job["code_sha256"], "protocol_sha256": protocol_hash,
                   "has_submission": bool(job["code"])}
        if receipt["execution_status"] == "judged":
            try:
                validate_judge_receipt(receipt, job, protocol, protocol_hash)
            except ValueError:
                receipt.update(execution_status="infra_error", passed=None, error_type="ReceiptValidationError")
        return receipt
    with journal.open("a", buffering=1) as log, ThreadPoolExecutor(max_workers=protocol["judge_workers"]) as pool:
        futures = {pool.submit(invoke, k, v): k for k, v in pending.items()}
        for f in as_completed(futures):
            rec = f.result()
            log.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
            log.flush()
            os.fsync(log.fileno())
            completed[rec["execution_id"]] = rec
            if len(completed) % 10 == 0 or len(completed) == len(jobs):
                print(json.dumps({"completed_unique_judgements": len(completed), "total_unique_judgements": len(jobs),
                                  "infrastructure_errors": sum(r["execution_status"] != "judged" for r in completed.values())}), flush=True)
    if any(r["execution_status"] != "judged" for r in completed.values()):
        raise RuntimeError("Infrastructure errors recorded; no score or gate is claimed")
    paired = []
    for selection, archived in zip(selections, archives):
        if selection["index"] != archived["index"]:
            raise ValueError("Archive receipt order mismatch")
        arms = {}
        for arm in ARMS:
            selected = selection["arms"][arm]
            key = execution_id(selection["index"], selected["selected_code_sha256"], protocol_hash)
            judged = completed[key]
            fence = selected["selected_fence"]
            over = selection["prefix_tokens"] > selection["budget_tokens"] or bool(fence and fence["fence_end_token"] > selection["budget_tokens"])
            arms[arm] = {"passed": judged["passed"], "execution_status": judged["execution_status"],
                         "execution_id": key, "code_sha256": selected["selected_code_sha256"],
                         "changed": selected["changed"], "trigger_reason": selected["trigger_reason"],
                         "budget_violation": over,
                         "selector_cpu_seconds": selected["selector_cpu_seconds"],
                         "selector_wall_seconds": selected["selector_wall_seconds"],
                         "sandbox_elapsed_seconds": judged.get("elapsed_s"),
                         "judge_elapsed_seconds": judged.get("judge_elapsed_s"),
                         "judge_cpu_seconds": judged.get("cpu_s"),
                         "failure_detail": "unknown_author_grader_returns_boolean" if not judged["passed"] else None}
        paired.append({"index": selection["index"], "question_id": selection["question_id"], "platform": selection["platform"],
                       "archived_passed": archived["archived_verdict"] == "pass",
                       "original_compiles": selection["original_compiles"], "arms": arms})
    write_jsonl(output_dir / "paired_results.jsonl", paired)
    summary = summarize(paired, expected_n=175)
    summary["judge_execution"] = {"unique_judgements": len(jobs),
                                   "nonempty_submissions": sum(v["has_submission"] for v in completed.values()),
                                   "arm_question_records": len(paired) * len(ARMS),
                                   "workers": protocol["judge_workers"],
                                   "elapsed_seconds_this_invocation": time.perf_counter() - started,
                                   "sum_judge_cpu_seconds": sum(v.get("cpu_s", 0) or 0 for v in completed.values()),
                                   "judge_journal_sha256": sha_file(journal),
                                   "protocol_sha256": protocol_hash}
    write_json(output_dir / "summary.json", summary)
    diagnostics = json.loads((output_dir / "diagnostics.json").read_text())
    diagnostics["judge"] = {"actual_execution": True, "python_version": runtime_version,
                             "canonical_grader_sha256": sha_file(grader_source),
                             "dataset_sha256": sha_file(dataset),
                             "author_replay_mismatch_ids": summary["author_replay_mismatch_ids"],
                             "infrastructure_errors": [],
                             "private_test_content_in_artifacts": False,
                             "isolation_examples": [next(iter(completed.values())).get("isolation")],
                             "cpu_environment": {"logical_cpus": os.cpu_count(), "machine": platform.machine(), "system": platform.system()}}
    write_json(output_dir / "diagnostics.json", diagnostics)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("freeze", "judge"):
        s = sub.add_parser(name)
        s.add_argument("--materialized-dir", required=True, type=Path)
        s.add_argument("--output-dir", required=True, type=Path)
        s.add_argument("--grader-source", required=True, type=Path)
        if name == "freeze":
            s.add_argument("--tokenizer-dir", required=True, type=Path)
            s.add_argument("--baseline-protocol", required=True, type=Path)
        else:
            s.add_argument("--dataset", required=True, type=Path)
            s.add_argument("--runtime-python", required=True, type=Path)
    a = p.parse_args()
    if a.command == "freeze":
        static = freeze_selections(a.materialized_dir, a.tokenizer_dir, a.output_dir, a.baseline_protocol, a.grader_source)
        print(json.dumps({"original_extraction_matches": static["original_extraction_matches"],
                          "original_compilable_count": static["original_compilable_count"],
                          "changed_counts": static["changed_counts"],
                          "prior_report_candidate_differences": static["prior_report_candidate_differences"]}, indent=2))
    else:
        summary = judge_frozen(a.output_dir, a.materialized_dir, a.dataset, a.runtime_python, a.grader_source)
        print(json.dumps({"arms": {a: r["passed"] for a, r in summary["arms"].items()}, "gate": summary["gate"]}, indent=2))


if __name__ == "__main__":
    main()
