from scripts.capped_code_recovery import recover_capped_code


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
