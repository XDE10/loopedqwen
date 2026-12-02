"""Recover a previously drafted Python answer when a thinking trace hits its cap."""

import ast
import re
import textwrap


PYTHON_FENCE = re.compile(
    r"^ {0,3}`{3}(?:python3?|py)?[ \t]*\r?\n(.*?)^ {0,3}`{3}[ \t]*\r?$",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def parse_program(source):
    try:
        program = ast.parse(source)
        compile(program, "<draft>", "exec")
    except (SyntaxError, ValueError):
        return None
    return program


def functions_at_module_level(program):
    return {node.name for node in program.body if isinstance(node, FUNCTIONS)}


def solution_methods(program):
    return {
        method.name
        for node in program.body
        if isinstance(node, ast.ClassDef) and node.name == "Solution"
        for method in node.body
        if isinstance(method, FUNCTIONS) and not method.name.startswith("_")
    }


def meets_starter_interface(program, starter):
    methods = solution_methods(starter)
    if methods:
        return methods <= (solution_methods(program) | functions_at_module_level(program))
    functions = functions_at_module_level(starter)
    return bool(functions) and functions <= functions_at_module_level(program)


def has_stdin_entry(program):
    # A helper alone cannot answer a standard-input problem.
    top_level = [node for node in program.body if not isinstance(node, (*FUNCTIONS, ast.ClassDef))]
    if not any(isinstance(node, ast.Call) for statement in top_level for node in ast.walk(statement)):
        return False
    names = {node.id for node in ast.walk(program) if isinstance(node, ast.Name)}
    attributes = {node.attr for node in ast.walk(program) if isinstance(node, ast.Attribute)}
    descriptor = any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "open"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == 0
        for node in ast.walk(program)
    )
    return ("input" in names or "stdin" in attributes or descriptor) and (
        "print" in names or "stdout" in attributes
    )


def recover_capped_code(trace, *, finish_reason, final_code, starter_code=""):
    """Return the final answer or the latest structurally complete in-thought draft.

    Recovery is restricted to a length-capped output whose normal extractor returned
    no program. Candidate selection depends only on the trace and public interface.
    """
    if final_code or finish_reason != "length":
        return final_code
    starter_text = starter_code.strip()
    starter = parse_program(starter_text) if starter_text else None
    if starter_text and starter is None:
        return None
    thought = trace.partition("</think>")[0]
    for match in reversed(list(PYTHON_FENCE.finditer(thought))):
        code = textwrap.dedent(match[1]).strip()
        program = parse_program(code)
        if program is None:
            continue
        if starter is not None and meets_starter_interface(program, starter):
            return code
        if starter is None and has_stdin_entry(program):
            return code
    return None
