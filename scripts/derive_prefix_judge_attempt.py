"""Derive a serial CPU judging attempt without rerunning or changing selection.

Used only for a documented infrastructure/CPU-contention investigation. Every
question and unique frozen submission is rerun; individual results are never
spliced into an earlier score. The source attempt remains intact.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.replay_prefix_recovery import sha_file, verify_frozen, write_json


def derive_serial_attempt(source, destination, materialized, grader):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError("A derived attempt requires a new destination")
    protocol = verify_frozen(source, materialized, grader)
    if protocol["judge_workers"] != 4:
        raise ValueError("This repair only derives serial judging from the frozen four-worker attempt")
    destination.mkdir(parents=True)
    shutil.copyfile(source / "selection_manifest.jsonl", destination / "selection_manifest.jsonl")
    if sha_file(destination / "selection_manifest.jsonl") != protocol["selection_manifest_sha256"]:
        raise ValueError("Frozen selection copy mismatch")
    protocol["judge_workers"] = 1
    protocol["judge_attempt"] = {
        "kind": "serial_cpu_contention_repair",
        "derived_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_protocol_sha256": sha_file(source / "protocol.json"),
        "source_selection_manifest_sha256": protocol["selection_manifest_sha256"],
        "derivation_script_sha256": sha_file(__file__),
        "reason": "Investigate archived-baseline timeout drift using one worker; retain all original timeouts and frozen submissions; rerun every question and arm.",
        "changed_protocol_fields": ["judge_workers", "judge_attempt"],
    }
    write_json(destination / "protocol.json", protocol)
    source_diagnostics = json.loads((source / "diagnostics.json").read_text())
    write_json(destination / "diagnostics.json", {"static": source_diagnostics["static"],
                                                  "judge_attempt": protocol["judge_attempt"]})
    write_json(destination / "freeze_receipt.json", {
        "protocol_sha256": sha_file(destination / "protocol.json"),
        "selection_manifest_sha256": protocol["selection_manifest_sha256"],
        "source_protocol_sha256": protocol["judge_attempt"]["source_protocol_sha256"],
    })
    for name in ("protocol.json", "selection_manifest.jsonl", "freeze_receipt.json"):
        (destination / name).chmod(0o444)
    verify_frozen(destination, materialized, grader)
    return protocol["judge_attempt"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-dir", required=True, type=Path)
    parser.add_argument("--to-dir", required=True, type=Path)
    parser.add_argument("--materialized-dir", required=True, type=Path)
    parser.add_argument("--grader-source", required=True, type=Path)
    args = parser.parse_args()
    result = derive_serial_attempt(args.from_dir, args.to_dir, args.materialized_dir, args.grader_source)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
