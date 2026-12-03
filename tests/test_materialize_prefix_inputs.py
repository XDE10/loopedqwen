"""Information-boundary and archive-integrity tests (no submitted code runs)."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest

from scripts.materialize_prefix_inputs import (
    PREFIX_FIELDS, PUBLIC_FIELDS, make_prefix_input, materialize_inputs,
    sha256_file, verify_manifest,
)


PUBLIC = {
    "original_index": 0, "question_id": "example", "platform": "leetcode",
    "question_content": "A public statement", "starter_code": "class Solution:\n    def solve(self, x):",
    "public_test_cases": "[]", "private_test_cases": "MUST_NOT_REACH_SELECTOR",
    "verdict": "MUST_NOT_REACH_SELECTOR", "reference_solution": "MUST_NOT_REACH_SELECTOR",
}


class PrefixBoundaryTests(unittest.TestCase):
    def project(self, tokens, finish="stop", budget=4):
        return make_prefix_input(PUBLIC, {
            "token_ids": tokens, "finish_reason": finish,
            "text": "SECRET_FULL_TEXT", "code": "SECRET_ARCHIVED_CODE", "verdict": "pass",
        }, budget=budget, eos_token_ids={99})

    def test_suffix_removal_replacement_and_stop_reason_do_not_change_prefix(self):
        expected = self.project([1, 2, 3, 4, 5, 99])
        self.assertEqual(expected, self.project([1, 2, 3, 4]))
        self.assertEqual(expected, self.project([1, 2, 3, 4, 88, 77], finish="length"))
        self.assertEqual(expected["online_finish_reason"], "length")

    def test_eos_at_budget_is_visible_and_eos_after_budget_is_not(self):
        self.assertEqual(self.project([1, 2, 3, 99])["online_finish_reason"], "stop")
        self.assertEqual(self.project([1, 2, 3, 4, 99])["online_finish_reason"], "length")
        self.assertEqual(self.project([1, 2, 3, 99, 5], finish="length")["online_finish_reason"], "stop")

    def test_natural_short_stop_uses_observed_state(self):
        self.assertEqual(self.project([1, 2])["online_finish_reason"], "stop")
        self.assertEqual(self.project([1, 2], finish="length")["online_finish_reason"], "length")

    def test_selector_input_is_exact_allowlist(self):
        value = self.project([1, 2])
        self.assertEqual(set(value), PREFIX_FIELDS)
        self.assertLessEqual(set(value["public_fields"]), set(PUBLIC_FIELDS))
        encoded = json.dumps(value)
        for forbidden in ("MUST_NOT_REACH_SELECTOR", "SECRET_FULL_TEXT", "SECRET_ARCHIVED_CODE"):
            self.assertNotIn(forbidden, encoded)
        self.assertNotIn("verdict", value)

    def test_invalid_budget_and_noninteger_prefix_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            self.project([1, 2], budget=0)
        with self.assertRaisesRegex(ValueError, "integers"):
            self.project([True, 2])


class ArchiveFixture:
    def __init__(self, root):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel

        self.root = Path(root)
        self.handoff = self.root / "handoff"
        self.baseline = self.handoff / "baseline"
        self.tokenizer_dir = self.root / "tokenizer"
        self.output = self.root / "output"
        self.tokenizer_dir.mkdir()
        for directory in ("packets", "incoming", "graded"):
            (self.baseline / directory).mkdir(parents=True)
        self.tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "hello": 1, "<eos>": 2}, unk_token="[UNK]"))
        self.tokenizer.add_special_tokens(["<eos>"])
        self.tokenizer.save(str(self.tokenizer_dir / "tokenizer.json"))
        self.write(self.tokenizer_dir / "generation_config.json", {"eos_token_id": [2]})
        self.tokenizer_hash = sha256_file(self.tokenizer_dir / "tokenizer.json")
        (self.handoff / "READ-ME-FIRST.txt").write_text("Fixture", encoding="utf-8")
        (self.handoff / "report.txt").write_text("Fixture report", encoding="utf-8")
        self.write(self.baseline / "run-protocol.json", {
            "dataset": {"items": 2}, "generation": {"grade_prefix_tokens": 4},
        })
        self.write(self.baseline / "result-24k.json", {
            "n": 2, "passed": 1, "tokenizer_sha256": self.tokenizer_hash,
        })
        public = []
        for index, tokens in enumerate(([1, 2], [1, 1, 1, 1, 2])):
            row = dict(PUBLIC, original_index=index, question_id=f"example-{index}")
            public.append(row)
            packet = {
                "index": index, "question_id": row["question_id"], "platform": "leetcode",
                "output_tokens": len(tokens), "finish_reason": "stop",
                "finish_24k": "stop" if index == 0 else "length",
                "code": "print(1)" if index == 0 else None,
                "seed": 42 + index, "prompt_sha256": "a" * 64,
                "grade_cap_tokens": 4,
                "text": self.tokenizer.decode(tokens, skip_special_tokens=True), "token_ids": tokens,
            }
            raw_path = self.baseline / "packets" / f"{index:03d}.json.gz"
            raw_path.write_bytes(gzip.compress(json.dumps(packet).encode(), mtime=0))
            incoming = {key: value for key, value in packet.items() if key not in ("text", "token_ids")}
            incoming["raw_sha256"] = sha256_file(raw_path)
            code_path = self.baseline / "incoming" / f"{index:03d}.code.json"
            self.write(code_path, incoming)
            graded = {key: value for key, value in incoming.items() if key != "code"}
            graded.update({
                "code_packet_sha256": sha256_file(code_path), "verdict": "pass" if index == 0 else "fail",
                "tokenizer_sha256": self.tokenizer_hash, "author_commit": "b" * 40,
                "grading_token_limit": 4,
                "author_grader_source_sha256": "c" * 64, "judge_python": "3.12.3",
            })
            self.write(self.baseline / "graded" / f"{index:03d}.graded.json", graded)
        (self.baseline / "test6-public-fields.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in public), encoding="utf-8")
        self.update_manifest()

    @staticmethod
    def write(path, value):
        Path(path).write_text(json.dumps(value) + "\n", encoding="utf-8")

    def update_manifest(self):
        self.write(self.handoff / "MANIFEST.json", {
            str(path.relative_to(self.handoff)): {"sha256": sha256_file(path), "bytes": path.stat().st_size}
            for path in self.handoff.rglob("*") if path.is_file() and path.name != "MANIFEST.json"
        })

    def materialize(self):
        return materialize_inputs(self.handoff, self.tokenizer_dir, self.output, 4)


class ArchiveIntegrityTests(unittest.TestCase):
    def setUp(self):
        try:
            import tokenizers  # noqa: F401
        except ImportError:
            self.skipTest("CPU tokenizers dependency is required for archive integration tests")
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.fixture = ArchiveFixture(self.temp.name)

    def test_complete_materialization_is_deterministic_and_separates_labels(self):
        receipt = self.fixture.materialize()
        first = (self.fixture.output / "prefix_inputs.jsonl").read_bytes()
        self.assertEqual(receipt["n"], 2)
        self.assertEqual(receipt["archived_passed"], 1)
        rows = [json.loads(line) for line in first.splitlines()]
        self.assertEqual([row["online_finish_reason"] for row in rows], ["stop", "length"])
        self.assertNotIn(b"MUST_NOT_REACH_SELECTOR", first)
        self.assertNotIn(b"verdict", first)
        archive = [json.loads(line) for line in (self.fixture.output / "archive_receipts.jsonl").read_text().splitlines()]
        self.assertEqual([row["archived_verdict"] for row in archive], ["pass", "fail"])
        self.assertEqual(archive[0]["original_code"], "print(1)")
        second_receipt = self.fixture.materialize()
        self.assertEqual(first, (self.fixture.output / "prefix_inputs.jsonl").read_bytes())
        self.assertEqual(receipt, second_receipt)

    def test_manifest_tampering_is_rejected_before_output(self):
        path = self.fixture.baseline / "result-24k.json"
        path.write_text(path.read_text() + " ", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "manifest size mismatch"):
            self.fixture.materialize()
        self.assertFalse(self.fixture.output.exists())

    def test_raw_receipt_chain_is_checked_even_with_updated_manifest(self):
        path = self.fixture.baseline / "incoming/000.code.json"
        value = json.loads(path.read_text())
        value["raw_sha256"] = "0" * 64
        self.fixture.write(path, value)
        self.fixture.update_manifest()
        with self.assertRaisesRegex(ValueError, "raw receipt hash mismatch"):
            self.fixture.materialize()

    def test_duplicate_or_reordered_public_identity_is_rejected(self):
        path = self.fixture.baseline / "test6-public-fields.jsonl"
        rows = path.read_text().splitlines()
        path.write_text("\n".join(reversed(rows)) + "\n", encoding="utf-8")
        self.fixture.update_manifest()
        with self.assertRaisesRegex(ValueError, "contiguous original indices"):
            self.fixture.materialize()

    def test_manifest_path_traversal_is_rejected(self):
        outside = self.fixture.root / "outside.json"
        outside.write_text("{}", encoding="utf-8")
        self.fixture.write(self.fixture.handoff / "MANIFEST.json", {
            "../outside.json": {"bytes": 2, "sha256": sha256_file(outside)},
        })
        with self.assertRaisesRegex(ValueError, "escapes handoff"):
            verify_manifest(self.fixture.handoff)


if __name__ == "__main__":
    unittest.main()
