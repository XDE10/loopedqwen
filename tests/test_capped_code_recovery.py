import ast
import json
import sys

import pytest

from scripts.capped_code_recovery import (
    PREFIX_VARIANTS,
    matches_judge_dispatch,
    parse_starter_interface,
    recover_capped_code,
    select_prefix_code,
)


STDIN_PROGRAM = """def solve():
    print(int(input()) + 1)

if __name__ == "__main__":
    solve()"""
STARTER = "class Solution:\n    def solve(self, n):\n        pass"
FUNCTIONAL_PROGRAM = "class Solution:\n    def solve(self, n):\n        return n + 1"


def fence(code, language="python"):
    ticks = chr(96) * 3
    return f"{ticks}{language}\n{code}\n{ticks}\n"


def recover(trace, starter_code=""):
    return recover_capped_code(trace, finish_reason="length", final_code=None, starter_code=starter_code)


def test_completed_output_and_explicit_final_code_are_unchanged():
    trace = fence(STDIN_PROGRAM)
    assert recover_capped_code(trace, finish_reason="stop", final_code=None) is None
    assert recover_capped_code(trace, finish_reason="length", final_code="original") == "original"


def test_latest_structurally_complete_stdin_program_is_recovered():
    latest = STDIN_PROGRAM.replace("+ 1", "+ 2")
    trace = fence(STDIN_PROGRAM) + fence(latest) + fence("def helper(x):\n    return x")
    assert recover(trace) == latest


def test_functional_draft_must_match_public_interface():
    unrelated = FUNCTIONAL_PROGRAM.replace("def solve", "def other")
    assert recover(fence(FUNCTIONAL_PROGRAM) + fence(unrelated), STARTER) == FUNCTIONAL_PROGRAM
    assert recover(fence(unrelated), STARTER) is None


def test_non_python_invalid_and_post_think_blocks_are_ignored():
    assert recover(fence(STDIN_PROGRAM, "text")) is None
    assert recover(fence("return 5")) is None
    assert recover("</think>\n" + fence(STDIN_PROGRAM)) is None


class CharacterTokenizer:
    """A deterministic token boundary fixture; no model/runtime dependency."""

    @staticmethod
    def decode(ids, skip_special_tokens=True):
        return "".join(chr(value) for value in ids if value != 999999)


def select(trace, *, variant="full", starter_code="", finish="length", budget=None):
    tokens = list(map(ord, trace))
    return select_prefix_code(
        tokens, tokenizer=CharacterTokenizer(), starter_code=starter_code,
        finish_reason=finish, variant=variant, max_tokens=budget or max(1, len(tokens)),
    )


def test_bodyless_public_stub_is_interface_only_and_candidate_is_unchanged():
    starter = "class Solution:\n    def solve(self, n: int) -> int:\n        "
    interface = parse_starter_interface(starter)
    assert interface == {
        "kind": "functional", "names": ["solve"], "valid": True,
        "placeholder_bodies_added": 1,
    }
    result = select(fence(FUNCTIONAL_PROGRAM), starter_code=starter)
    assert result["code"] == FUNCTIONAL_PROGRAM
    assert "pass" not in result["code"]
    assert select(fence(starter), starter_code=starter)["code"] is None
    assert select(fence(FUNCTIONAL_PROGRAM), starter_code=starter, variant="legacy")["code"] is None


def test_multiline_and_multiple_empty_starter_signatures():
    starter = "class Solution:\n    def solve(\n        self, n: int\n    ) -> int:\n    def other(self):\n        "
    interface = parse_starter_interface(starter)
    assert interface["valid"]
    assert interface["names"] == ["other", "solve"]
    assert interface["placeholder_bodies_added"] == 2


@pytest.mark.parametrize("starter", ["def solve(n): pass", "def solve(n):\n    return n", STARTER])
def test_complete_starter_is_not_patched(starter):
    interface = parse_starter_interface(starter)
    assert interface["valid"] and interface["placeholder_bodies_added"] == 0


@pytest.mark.parametrize("starter", ["class Solution:\n    def solve(", "not python!", "class Empty: pass"])
def test_unknown_starter_fails_closed(starter):
    assert not parse_starter_interface(starter)["valid"]
    assert select(fence(FUNCTIONAL_PROGRAM), starter_code=starter)["code"] is None


def test_dispatch_missing_solution_method_falls_back_to_module_function():
    code = "class Solution:\n    def other(self): return 0\n\ndef solve(n): return n + 1"
    assert matches_judge_dispatch(ast.parse(code), parse_starter_interface(STARTER))
    assert select(fence(code), starter_code=STARTER)["code"] == code
    namespace = {}
    exec(code, namespace)
    actual = getattr(namespace["Solution"](), "solve", namespace.get("solve"))
    assert actual(2) == 3


def test_dispatch_solution_method_precedes_module_function():
    code = FUNCTIONAL_PROGRAM + "\n\ndef solve(n): return -99"
    assert matches_judge_dispatch(ast.parse(code), parse_starter_interface(STARTER))
    namespace = {}
    exec(code, namespace)
    assert getattr(namespace["Solution"](), "solve", namespace.get("solve"))(2) == 3


@pytest.mark.parametrize("code", [
    "class Solution:\n    solve = 0\n\ndef solve(n): return n",
    "class Solution:\n    def solve(self, n): return n\n    solve = None\n\ndef solve(n): return n",
    "class Solution:\n    @property\n    def solve(self): return 4\n\ndef solve(n): return n",
    "def solve(n): return n\nsolve = 4",
    "def solve(n): return n\nSolution = None",
    "class Solution(UnknownBase): pass\n\ndef solve(n): return n",
])
def test_noncallable_or_unknown_dispatch_binding_is_rejected(code):
    assert not matches_judge_dispatch(ast.parse(code), parse_starter_interface(STARTER))
    assert select(fence(code), starter_code=STARTER)["code"] is None


def test_natural_stop_ablation_and_full_recover_unclosed_thinking():
    trace = fence(STDIN_PROGRAM)
    for variant in ("author", "legacy", "starter_fix"):
        assert select(trace, variant=variant, finish="stop")["code"] is None
    for variant in ("natural_stop", "full"):
        result = select(trace, variant=variant, finish="stop")
        assert result["code"] == STDIN_PROGRAM and result["changed"]


def test_nonempty_invalid_final_is_only_replaced_by_full_variant():
    trace = fence(STDIN_PROGRAM) + "</think>\n```python\ndef broken("
    original = select(trace, variant="author")["code"]
    assert original and not select(trace, variant="author")["original_compiles"]
    for variant in ("legacy", "starter_fix", "natural_stop"):
        assert select(trace, variant=variant)["code"] == original
    result = select(trace)
    assert result["code"] == STDIN_PROGRAM
    assert result["trigger_reason"] == "uncompilable_final"
    assert result["changed"]


@pytest.mark.parametrize("variant", PREFIX_VARIANTS)
def test_compilable_original_is_preserved_even_if_obviously_wrong(variant):
    original = 'print("wrong answer")'
    trace = fence(STDIN_PROGRAM) + "</think>\n" + fence(original)
    result = select(trace, variant=variant)
    assert result["code"] == original
    assert not result["changed"]
    assert result["original_code_sha256"] == result["selected_code_sha256"]


def test_latest_qualified_closed_fence_and_metadata():
    later = STDIN_PROGRAM.replace("+ 1", "+ 2")
    trace = fence(STDIN_PROGRAM) + fence(later) + fence("def helper(n): return n")
    result = select(trace)
    assert result["code"] == later
    assert result["closed_fence_count"] == 3
    assert result["compiled_candidate_count"] == 3
    assert result["qualified_candidate_count"] == 2
    position = result["selected_fence"]
    assert position["fence_start_token"] == len(fence(STDIN_PROGRAM)) + 1
    assert trace[position["fence_start_char"]:position["fence_end_char"]].endswith("```")
    assert position["fence_end_token"] == position["fence_end_char"]
    assert position["code_sha256"] == result["selected_code_sha256"]


def test_fence_closing_exactly_at_budget_is_visible_but_after_budget_is_not():
    trace = fence(STDIN_PROGRAM).rstrip("\n")
    budget = len(trace)
    at_boundary = select(trace, budget=budget)
    assert at_boundary["code"] == STDIN_PROGRAM
    assert at_boundary["selected_fence"]["fence_end_token"] == budget
    before_boundary = select(trace[:-1], budget=budget - 1)
    assert before_boundary["code"] is None


def test_suffix_removal_or_replacement_cannot_change_selection():
    prefix = fence(STDIN_PROGRAM) + "still thinking"
    suffixes = ["", "</think>\n" + fence("print('different')"), "random suffix" * 100]
    outputs = []
    for suffix in suffixes:
        materialized = list(map(ord, prefix + suffix))[:len(prefix)]
        outputs.append(select_prefix_code(
            materialized, tokenizer=CharacterTokenizer(), finish_reason="length", max_tokens=len(prefix),
        ))
    assert len({result["selected_code_sha256"] for result in outputs}) == 1
    assert all(result["selected_fence"] == outputs[0]["selected_fence"] for result in outputs)


def test_full_trace_cannot_be_accidentally_passed_to_prefix_api():
    with pytest.raises(ValueError, match="already materialized"):
        select(fence(STDIN_PROGRAM), budget=5)


def test_eos_does_not_shift_selected_token_position():
    trace = fence(STDIN_PROGRAM).rstrip("\n")
    tokens = list(map(ord, trace)) + [999999]
    result = select_prefix_code(tokens, tokenizer=CharacterTokenizer(), finish_reason="stop")
    assert result["prefix_tokens"] == len(trace) + 1
    assert result["selected_fence"]["fence_end_token"] == len(trace)


@pytest.mark.parametrize("variant", ["legacy", "starter_fix", "natural_stop", "full"])
def test_post_think_fences_do_not_become_recovery_candidates(variant):
    trace = "</think>\n" + fence("def broken(")
    result = select(trace, variant=variant)
    assert result["selected_fence"] is None


def test_fixed_scan_bound_and_latest_order():
    trace = fence(STDIN_PROGRAM) + fence("def helper(n): return n") * 64
    result = select(trace)
    assert result["closed_fence_count"] == 65
    assert result["scanned_fence_count"] == 64
    assert result["code"] is None
    assert select(trace, variant="legacy")["code"] == STDIN_PROGRAM


def test_vllm_entry_default_leaves_recovery_disabled(monkeypatch, tmp_path):
    from scripts import vllm_eval_uncapped as entry

    monkeypatch.setattr(sys, "argv", ["eval", "--passes", "", "--out-dir", str(tmp_path), "--prev-dir", ""])
    entry.main()
    assert not (tmp_path / "prefix-code-recovery-v1.json").exists()
    assert not (tmp_path / "capped-code-recovery-v1.enabled").exists()


def test_vllm_entry_recovery_modes_cannot_be_combined(monkeypatch, tmp_path):
    from scripts import vllm_eval_uncapped as entry

    monkeypatch.setattr(sys, "argv", [
        "eval", "--passes", "", "--out-dir", str(tmp_path), "--prev-dir", "",
        "--recover-capped-code", "--prefix-recovery", "full",
    ])
    with pytest.raises(SystemExit) as exc:
        entry.main()
    assert exc.value.code == 2


def test_vllm_entry_pins_variant_and_prevents_cross_mode_resume(monkeypatch, tmp_path):
    from scripts import vllm_eval_uncapped as entry

    arguments = ["eval", "--passes", "", "--out-dir", str(tmp_path), "--prev-dir", ""]
    monkeypatch.setattr(sys, "argv", arguments + ["--prefix-recovery", "full"])
    entry.main()
    marker = json.loads((tmp_path / "prefix-code-recovery-v1.json").read_text())
    assert marker["variant"] == "full" and marker["budget_tokens"] == 24576
    monkeypatch.setattr(sys, "argv", arguments + ["--prefix-recovery", "starter_fix"])
    with pytest.raises(SystemExit) as exc:
        entry.main()
    assert exc.value.code == 2
    monkeypatch.setattr(sys, "argv", arguments)
    with pytest.raises(SystemExit) as exc:
        entry.main()
    assert exc.value.code == 2


def test_vllm_entry_rejects_recovery_in_preexisting_unmarked_output(monkeypatch, tmp_path):
    from scripts import vllm_eval_uncapped as entry

    (tmp_path / "old.jsonl").write_text("{}\n")
    monkeypatch.setattr(sys, "argv", [
        "eval", "--passes", "", "--out-dir", str(tmp_path), "--prev-dir", "",
        "--prefix-recovery", "full",
    ])
    with pytest.raises(SystemExit) as exc:
        entry.main()
    assert exc.value.code == 2


@pytest.mark.parametrize("visible_eos", [False, True])
@pytest.mark.parametrize("later_finish", ["stop", "length"])
def test_vllm_prefix_boundary_uses_visible_eos_not_later_finish(visible_eos, later_finish):
    from scripts.vllm_eval_uncapped import prefix_boundary_finish

    prefix = [1, 2, 9 if visible_eos else 3]
    assert prefix_boundary_finish(
        prefix, budget=3, observed_finish_reason=later_finish, eos_token_ids={8, 9},
    ) == ("stop" if visible_eos else "length")
    assert prefix_boundary_finish(
        prefix[:2], budget=3, observed_finish_reason=later_finish, eos_token_ids={8, 9},
    ) == later_finish


@pytest.mark.parametrize("token_count", [2, 3, 4])
@pytest.mark.parametrize("changed", [False, True])
def test_vllm_new_prefix_grades_candidate_at_most_once(token_count, changed):
    from scripts.vllm_eval_uncapped import grade_24k_prefix

    calls = []

    def grade_original(trace, finish):
        calls.append("original")
        raise AssertionError("New mode must not regrade discarded original 24k code")

    def grade_selected(code):
        calls.append(code)
        return True

    result = grade_24k_prefix(
        token_ids=[65] * token_count, tokenizer=CharacterTokenizer(), thinking=True,
        finish_80k="stop", pass_80k=False, rescued_80k=False,
        grade_at=grade_original, grade_selected=grade_selected,
        prefix_selection={"code": "frozen", "changed": changed}, prefix_finish="length", budget=3,
    )
    expected_regrade = changed or token_count > 3
    assert calls == (["frozen"] if expected_regrade else [])
    assert result == (expected_regrade, changed, "length")


@pytest.mark.parametrize("token_count", [2, 3, 4])
@pytest.mark.parametrize("finish", ["stop", "length"])
def test_vllm_default_24k_grading_preserves_previous_behavior(token_count, finish):
    from scripts.vllm_eval_uncapped import grade_24k_prefix

    calls = []

    def grade_original(trace, boundary_finish):
        calls.append((trace, boundary_finish))
        return False, False

    def grade_selected(code):
        raise AssertionError("Default mode must never use candidate grading")

    result = grade_24k_prefix(
        token_ids=[65] * token_count, tokenizer=CharacterTokenizer(), thinking=True,
        finish_80k=finish, pass_80k=True, rescued_80k=True,
        grade_at=grade_original, grade_selected=grade_selected, budget=3,
    )
    if token_count <= 3:
        assert result == (True, True, finish)
        assert calls == []
    else:
        assert result == (False, False, "length")
        assert calls == [("<think>\nAAA", "length")]
