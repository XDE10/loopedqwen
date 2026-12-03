"""CPU-only checks for split isolation and the autoregressive target mask."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_pass_trajectory import batch_fields, encode, make_batches, read_splits


class Tokenizer:
    eos_token_id = 99

    def apply_chat_template(self, messages, **options):
        assert options == dict(tokenize=True, add_generation_prompt=True, enable_thinking=False)
        return [2, 3] if messages[0]["content"] == "short" else [2, 3, 4, 5]

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(map(int, text))


def sample(identifier, prompt, answer, group="one"):
    return dict(id=identifier, prompt=prompt, answer=answer, group=group)


def test_supervise_first_answer_and_eos_only():
    rows = [encode(Tokenizer(), sample("a", "short", "12"), 12),
            encode(Tokenizer(), sample("b", "longer", "9"), 12)]
    ids, batch, indices, targets, weights = batch_fields(rows, 99)
    assert ids == [[2, 3, 1, 2, 99], [2, 3, 4, 5, 9]]
    assert list(zip(batch, indices, targets)) == [
        (0, 1, 1), (0, 2, 2), (0, 3, 99), (1, 3, 9), (1, 4, 99)]
    assert sum(weights[:3]) == pytest.approx(0.5)
    assert sum(weights[3:]) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="limit"):
        encode(Tokenizer(), sample("b", "longer", "9"), 4)
    assert make_batches(rows, 1, epoch=0) == make_batches(rows, 1, epoch=0)


def test_splits_reject_contamination(tmp_path):
    train, test = tmp_path / "train.jsonl", tmp_path / "heldout.jsonl"
    train.write_text(json.dumps(sample("a", "short", "2")))
    test.write_text(json.dumps(sample("b", "longer", "9")))
    with pytest.raises(ValueError, match="groups overlap"):
        read_splits(train, test)
    test.write_text(json.dumps(sample("b", " ShOrt  ", "2", group="two")))
    with pytest.raises(ValueError, match="Duplicate"):
        read_splits(train, test)
    test.write_text(json.dumps(sample("b", "longer", "9", group="two")))
    tr, ev = read_splits(train, test)
    assert [len(tr), len(ev)] == [1, 1]
