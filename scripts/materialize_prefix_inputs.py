#!/usr/bin/env python3
"""Verify an archive and create the only inputs permitted to a prefix selector.

This module may read a complete generation to verify the original receipt. It
never reads the full LiveCodeBench judging dataset, invokes a selector, or runs
submitted code. Archived verdicts and full-generation diagnostics are written
to a separate receipt file and MUST NOT be supplied to a selector.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import html
import json
from pathlib import Path
import re
import shutil
import unicodedata
from typing import Any


PUBLIC_FIELDS = (
    "original_index", "question_id", "question_title", "question_content",
    "platform", "difficulty", "contest_date", "contest_id", "starter_code",
    "public_test_cases",
)
PREFIX_FIELDS = frozenset((
    "index", "question_id", "platform", "public_fields", "prefix_token_ids",
    "online_finish_reason", "max_tokens",
))
PRIOR_AUDIT_NAMES = (
    "loopedqwen_audit_evidence.json", "loopedqwen_per_question.jsonl",
)


def sha256_file(path: str | Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def code_sha256(code: str | None) -> str | None:
    return None if code is None else hashlib.sha256(code.encode("utf-8")).hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    _atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def _atomic_write(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _write_jsonl(path: Path, values: list[dict[str, Any]]) -> None:
    _atomic_write(path, "".join(
        json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"
        for value in values
    ))


def verify_manifest(handoff: str | Path) -> dict[str, Any]:
    """Verify every listed byte stream without interpreting optional snapshots."""
    handoff = Path(handoff).resolve()
    manifest_path = handoff / "MANIFEST.json"
    manifest = _read_json(manifest_path)
    _require(isinstance(manifest, dict), "MANIFEST.json must map paths to receipts")
    total_bytes = 0
    for relative, receipt in sorted(manifest.items()):
        path = (handoff / relative).resolve()
        _require(path.is_relative_to(handoff), f"manifest path escapes handoff: {relative}")
        _require(path.is_file(), f"manifest file missing: {relative}")
        size = path.stat().st_size
        _require(size == receipt["bytes"], f"manifest size mismatch: {relative}")
        _require(sha256_file(path) == receipt["sha256"], f"manifest hash mismatch: {relative}")
        total_bytes += size
    return {
        "manifest_sha256": sha256_file(manifest_path),
        "verified_files": len(manifest), "verified_bytes": total_bytes,
    }


def make_prefix_input(
    public_row: dict[str, Any],
    packet: dict[str, Any],
    *,
    budget: int,
    eos_token_ids: set[int] | frozenset[int],
) -> dict[str, Any]:
    """Project a packet to online information; suffix content cannot affect it.

    At an observed budget boundary, an EOS in the final permitted position is
    visible, while the packet's later finish reason is not. A short stream uses
    its observed termination state. No archived code or verdict is copied.
    """
    _require(isinstance(budget, int) and budget > 0, "budget must be a positive integer")
    tokens = packet["token_ids"]
    _require(isinstance(tokens, list), "token_ids must be a list")
    prefix = tokens[:budget]
    _require(all(type(token) is int and token >= 0 for token in prefix),
             "prefix token IDs must be nonnegative integers")
    if len(prefix) >= budget:
        finish = "stop" if prefix[-1] in eos_token_ids else "length"
    else:
        finish = packet["finish_reason"]
        _require(finish in ("stop", "length"), "unsupported observed finish reason")
    public = {name: public_row[name] for name in PUBLIC_FIELDS if name in public_row}
    for required in ("original_index", "question_id", "platform", "question_content", "starter_code"):
        _require(required in public, f"missing public field: {required}")
    return {
        "index": public["original_index"],
        "question_id": str(public["question_id"]),
        "platform": public["platform"],
        "public_fields": public,
        "prefix_token_ids": prefix,
        "online_finish_reason": finish,
        "max_tokens": budget,
    }


def _statement_sha256(text: str) -> str:
    text = unicodedata.normalize("NFKC", html.unescape(text)).lower()
    text = re.sub(r"\s+", " ", text).strip()
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def historical_exposure(handoff: Path, public_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Record already-exposed IDs; these records are never selector inputs."""
    directory = handoff / "recovery-history"
    prompts_path = directory / "holdout-prompts.json"
    result_path = directory / "holdout-result.json"
    receipt_path = directory / "holdout-receipt.json"
    baseline = [{
        "index": row["original_index"], "question_id": str(row["question_id"]),
        "platform": row["platform"],
        "normalized_statement_sha256": _statement_sha256(row["question_content"]),
    } for row in public_rows]
    result: dict[str, Any] = {
        "usage": "already used for development; exclude from future independent holdout",
        "baseline_v6": baseline,
        "historical_40": [],
    }
    if not all(path.is_file() for path in (prompts_path, result_path, receipt_path)):
        result["historical_40_status"] = "missing historical files"
        return result
    prompts = _read_json(prompts_path)
    historical_result = _read_json(result_path)
    receipt = _read_json(receipt_path)
    _require(sha256_file(prompts_path) == receipt["prompt_sha256"],
             "historical prompt receipt mismatch")
    items = historical_result["items"]
    _require(len(prompts) == len(items) == receipt["questions"],
             "historical exposure count mismatch")
    identities = set()
    for index, (prompt, item) in enumerate(zip(prompts, items)):
        question_id = str(prompt["question_id"])
        identity = (prompt["platform"], question_id)
        _require(identity not in identities, f"duplicate historical ID: {identity}")
        identities.add(identity)
        _require(item["index"] == index and str(item["id"]) == question_id
                 and item["platform"] == prompt["platform"],
                 f"historical item identity mismatch at {index}")
        result["historical_40"].append({
            "index": index, "question_id": question_id,
            "platform": prompt["platform"], "difficulty": prompt.get("difficulty"),
            "normalized_statement_sha256": _statement_sha256(prompt["question_content"]),
            "archived_author_pass": item["base_pass"],
            "archived_recovery_pass": item["recovery_pass"],
        })
    result["historical_40_status"] = "verified"
    result["historical_40_summary"] = {
        "n": len(items), "author_pass": sum(item["base_pass"] for item in items),
        "recovery_pass": sum(item["recovery_pass"] for item in items),
        "source_dataset_revision": receipt["dataset_rev"],
        "source_dataset_sha256": receipt["source_sha256"],
        "prompts_sha256": sha256_file(prompts_path),
        "result_sha256": sha256_file(result_path),
    }
    return result


def _copy_prior_audit(handoff: Path, output_dir: Path) -> list[dict[str, Any]]:
    receipts = []
    for name in PRIOR_AUDIT_NAMES:
        source = next((root / name for root in (handoff, handoff.parent, handoff.parent.parent)
                       if (root / name).is_file()), None)
        if source is None:
            receipts.append({"name": name, "status": "not available; nonblocking"})
            continue
        target = output_dir / "prior_audit" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.resolve() != target.resolve():
            shutil.copyfile(source, target)
        receipts.append({"name": name, "status": "copied", "sha256": sha256_file(target)})
    return receipts


def materialize_inputs(
    handoff: str | Path,
    tokenizer_dir: str | Path,
    output_dir: str | Path,
    budget: int = 24576,
) -> dict[str, Any]:
    """Verify archive joins, write disjoint selector/receipt files, return receipt.

    The returned dict provides ``prefix_inputs_path``, ``archive_receipts_path``,
    and hashes. Only the prefix file may be loaded by the selection stage.
    ``tokenizers`` is a CPU-only runtime dependency loaded lazily here.
    """
    from tokenizers import Tokenizer

    handoff = Path(handoff).resolve()
    tokenizer_dir = Path(tokenizer_dir).resolve()
    output_dir = Path(output_dir).resolve()
    _require(not output_dir.is_relative_to(handoff), "output directory must be outside handoff")
    for required in ("READ-ME-FIRST.txt", "report.txt", "baseline/run-protocol.json", "MANIFEST.json"):
        _require((handoff / required).is_file(), f"missing initial handoff file: {required}")
    manifest_receipt = verify_manifest(handoff)
    baseline = handoff / "baseline"
    protocol = _read_json(baseline / "run-protocol.json")
    summary = _read_json(baseline / "result-24k.json")
    _require(budget == protocol["generation"]["grade_prefix_tokens"],
             "requested budget must equal archived grading budget")
    public_path = baseline / "test6-public-fields.jsonl"
    public_rows = [json.loads(line) for line in public_path.read_text(encoding="utf-8").splitlines() if line]
    expected_n = protocol["dataset"]["items"]
    _require(len(public_rows) == expected_n == summary["n"], "public/summary/protocol item count mismatch")
    _require([row["original_index"] for row in public_rows] == list(range(expected_n)),
             "public rows must retain contiguous original indices")
    _require(len({(row["platform"], str(row["question_id"])) for row in public_rows}) == expected_n,
             "duplicate public question identity")
    for directory, pattern, suffix in (("packets", "*.json.gz", ".json.gz"),
                                       ("incoming", "*.code.json", ".code.json"),
                                       ("graded", "*.graded.json", ".graded.json")):
        actual = sorted(path.name for path in (baseline / directory).glob(pattern))
        expected = [f"{index:03d}{suffix}" for index in range(expected_n)]
        _require(actual == expected, f"{directory} file index coverage mismatch")
    tokenizer_path = tokenizer_dir / "tokenizer.json"
    tokenizer_hash = sha256_file(tokenizer_path)
    _require(tokenizer_hash == summary["tokenizer_sha256"], "tokenizer hash does not match archived judge")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    config = _read_json(tokenizer_dir / "generation_config.json")
    eos_ids = config["eos_token_id"]
    eos_ids = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids)
    _require(bool(eos_ids) and all(type(value) is int for value in eos_ids), "invalid EOS token IDs")
    prefixes, receipts = [], []
    for public in public_rows:
        index = public["original_index"]
        raw_path = baseline / "packets" / f"{index:03d}.json.gz"
        code_path = baseline / "incoming" / f"{index:03d}.code.json"
        grade_path = baseline / "graded" / f"{index:03d}.graded.json"
        packet = json.loads(gzip.decompress(raw_path.read_bytes()))
        incoming, graded = _read_json(code_path), _read_json(grade_path)
        for label, record in (("packet", packet), ("incoming", incoming), ("graded", graded)):
            _require(record["index"] == index and str(record["question_id"]) == str(public["question_id"])
                     and record["platform"] == public["platform"], f"{label} identity mismatch at {index}")
        raw_hash, incoming_hash = sha256_file(raw_path), sha256_file(code_path)
        _require(raw_hash == incoming["raw_sha256"] == graded["raw_sha256"],
                 f"raw receipt hash mismatch at {index}")
        _require(incoming_hash == graded["code_packet_sha256"], f"code receipt hash mismatch at {index}")
        for key in packet.keys() & incoming.keys():
            _require(packet[key] == incoming[key], f"packet/incoming field {key} mismatch at {index}")
        for key in incoming.keys() & graded.keys():
            _require(incoming[key] == graded[key], f"incoming/graded field {key} mismatch at {index}")
        _require(graded["tokenizer_sha256"] == tokenizer_hash, f"tokenizer receipt mismatch at {index}")
        _require(graded["verdict"] in ("pass", "fail"), f"unrecognized archived verdict at {index}")
        _require(packet["seed"] == 42 + index, f"seed no longer uses original index at {index}")
        _require(packet["grade_cap_tokens"] == budget == graded["grading_token_limit"],
                 f"archived grading budget mismatch at {index}")
        expected_protocol = {
            "base_revision": protocol.get("model", {}).get("base_revision"),
            "adapter_revision": protocol.get("model", {}).get("adapter_revision"),
            "adapter_sha256": protocol.get("model", {}).get("adapter_sha256"),
            "depth": protocol.get("model", {}).get("passes"),
            "dataset_sha256": protocol["dataset"].get("sha256"),
            "cap_tokens": protocol["generation"].get("max_new_tokens"),
            "context_tokens": protocol["generation"].get("max_model_len"),
        }
        for key, value in expected_protocol.items():
            if value is not None:
                _require(packet.get(key) == value, f"protocol field {key} mismatch at {index}")
        source_revision = protocol.get("reference", {}).get("source_revision")
        if source_revision is not None:
            _require(graded["author_commit"] == source_revision, f"author revision mismatch at {index}")
        tokens = packet["token_ids"]
        _require(len(tokens) == packet["output_tokens"], f"output token count mismatch at {index}")
        _require(all(type(token) is int and token >= 0 for token in tokens), f"invalid token ID at {index}")
        _require(tokenizer.decode(tokens, skip_special_tokens=True) == packet["text"],
                 f"full token decode differs from archived text at {index}")
        prefix = make_prefix_input(public, packet, budget=budget, eos_token_ids=eos_ids)
        prefixes.append(prefix)
        receipts.append({
            "index": index, "question_id": str(public["question_id"]), "platform": public["platform"],
            "original_code": incoming["code"], "original_code_sha256": code_sha256(incoming["code"]),
            "archived_verdict": graded["verdict"],
            "raw_sha256": raw_hash, "code_packet_sha256": incoming_hash,
            "graded_sha256": sha256_file(grade_path),
            "prompt_sha256": packet["prompt_sha256"], "seed": packet["seed"],
            "full_output_tokens": len(tokens), "full_finish_reason": packet["finish_reason"],
            "archived_finish_24k": packet["finish_24k"],
            "author_commit": graded["author_commit"],
            "author_grader_source_sha256": graded["author_grader_source_sha256"],
            "judge_python": graded["judge_python"],
            "tokenizer_sha256": tokenizer_hash,
            "raw_source": str(raw_path.relative_to(handoff)),
            "incoming_source": str(code_path.relative_to(handoff)),
            "graded_source": str(grade_path.relative_to(handoff)),
        })
    passed = sum(row["archived_verdict"] == "pass" for row in receipts)
    _require(passed == summary["passed"], "archived verdict count differs from summary")
    exposure = historical_exposure(handoff, public_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix_path, archive_path = output_dir / "prefix_inputs.jsonl", output_dir / "archive_receipts.jsonl"
    _write_jsonl(prefix_path, prefixes)
    _write_jsonl(archive_path, receipts)
    _write_json(output_dir / "historical_exposure.json", exposure)
    prior = _copy_prior_audit(handoff, output_dir)
    receipt = {
        "schema_version": 1, "n": expected_n, "budget_tokens": budget,
        "manifest": manifest_receipt, "archived_passed": passed,
        "prefix_inputs_path": str(prefix_path), "archive_receipts_path": str(archive_path),
        "prefix_inputs_sha256": sha256_file(prefix_path),
        "archive_receipts_sha256": sha256_file(archive_path),
        "public_fields_sha256": sha256_file(public_path), "tokenizer_sha256": tokenizer_hash,
        "generation_config_sha256": sha256_file(tokenizer_dir / "generation_config.json"),
        "eos_token_ids": sorted(eos_ids),
        "verified_record_identity_and_hash_joins": expected_n,
        "verified_original_index_seeds_and_protocol": expected_n,
        "verified_full_token_decodes": expected_n,
        "prefix_input_keys": sorted(PREFIX_FIELDS), "public_field_allowlist": list(PUBLIC_FIELDS),
        "private_judging_dataset_read": False, "candidate_selection_or_execution_performed": False,
        "prior_audit": prior,
    }
    _write_json(output_dir / "materialization_receipt.json", receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", required=True)
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--budget", type=int, default=24576)
    args = parser.parse_args()
    receipt = materialize_inputs(args.handoff, args.tokenizer_dir, args.output_dir, args.budget)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
