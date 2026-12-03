"""Recover a previously drafted Python answer when a thinking trace hits its cap."""

import ast
import hashlib
import io
import re
import textwrap
import time
import tokenize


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


# The function above is the historical R0 control. Keep its selection semantics
# unchanged. New selectors only accept a materialized, bounded token prefix.
PREFIX_VARIANTS = ("author", "legacy", "starter_fix", "natural_stop", "full")
MAX_RECOVERY_FENCES = 64


def code_sha256(code):
    return hashlib.sha256(code.encode("utf-8")).hexdigest() if code is not None else None


def _compiles(code):
    if code is None:
        return False
    try:
        compile(code, "<answer>", "exec")
    except (SyntaxError, ValueError, TypeError, OverflowError, RecursionError):
        return False
    return True


def _complete_starter_bodies(source):
    """Add placeholders to *a parsing copy* of empty public function stubs.

    Tokenization recognizes multiline signatures without interpreting annotations.
    A placeholder is added only after a def header with no existing suite. No
    candidate answer is passed through this helper or changed by it.
    """
    lines = source.expandtabs(8).splitlines()
    tokens = list(tokenize.generate_tokens(io.StringIO("\n".join(lines) + "\n").readline))
    insertions = {}
    for start, token in enumerate(tokens):
        if token.type != tokenize.NAME or token.string != "def":
            continue
        depth = 0
        for end in range(start + 1, len(tokens)):
            current = tokens[end]
            if current.type == tokenize.OP:
                if current.string in "([{":
                    depth += 1
                elif current.string in ")]}":
                    depth -= 1
                elif current.string == ":" and depth == 0:
                    # A one-line suite is already a body; leave it untouched.
                    after = end + 1
                    while after < len(tokens) and tokens[after].type == tokenize.COMMENT:
                        after += 1
                    if after < len(tokens) and tokens[after].type != tokenize.NEWLINE:
                        break
                    header_end = current.end[0]
                    indent = len(lines[token.start[0] - 1]) - len(lines[token.start[0] - 1].lstrip())
                    following = next(
                        (line for line in lines[header_end:]
                         if line.strip() and not line.lstrip().startswith("#")),
                        None,
                    )
                    if following is None or len(following) - len(following.lstrip()) <= indent:
                        insertions[header_end] = " " * (indent + 4) + "pass"
                    break
    completed = []
    for number, line in enumerate(lines, 1):
        completed.append(line)
        if number in insertions:
            completed.append(insertions[number])
    return "\n".join(completed) + "\n", len(insertions)


def parse_starter_interface(starter_code):
    """Read only public interface names, allowing body-less LeetCode stubs."""
    source = (starter_code or "").strip()
    if not source:
        return {"kind": "stdin", "names": [], "valid": True, "placeholder_bodies_added": 0}
    added = 0
    try:
        try:
            program = ast.parse(source)
        except (SyntaxError, ValueError):
            completed, added = _complete_starter_bodies(source)
            program = ast.parse(completed)
        names = solution_methods(program) or functions_at_module_level(program)
        return {
            "kind": "functional", "names": sorted(names), "valid": bool(names),
            "placeholder_bodies_added": added,
            **({} if names else {"error": "no_public_function"}),
        }
    except (SyntaxError, ValueError, tokenize.TokenError, IndentationError, RecursionError) as exc:
        return {
            "kind": "functional", "names": [], "valid": False,
            "placeholder_bodies_added": added, "error": type(exc).__name__,
        }


def _assigned_names(target):
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        return set().union(*(_assigned_names(item) for item in target.elts))
    return set()


def _bindings(statements):
    """Conservative direct bindings; assignments can shadow a def/class."""
    result = {}
    for node in statements:
        if isinstance(node, (*FUNCTIONS, ast.ClassDef)):
            result[node.name] = node
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            # Annotation-only statements do not replace an existing value.
            if isinstance(node, ast.AnnAssign) and node.value is None:
                continue
            for target in targets:
                for name in _assigned_names(target):
                    result[name] = None
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                result[alias.asname or alias.name.split(".")[0]] = None
        elif isinstance(node, ast.Delete):
            for target in node.targets:
                for name in _assigned_names(target):
                    result.pop(name, None)
        elif isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With, ast.AsyncWith)):
            # Do not execute dynamic definitions or guess which branch wins.
            for inner in ast.walk(node):
                if isinstance(inner, (*FUNCTIONS, ast.ClassDef)):
                    result[inner.name] = None
                elif isinstance(inner, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                    targets = inner.targets if isinstance(inner, ast.Assign) else [inner.target]
                    for target in targets:
                        for name in _assigned_names(target):
                            result[name] = None
    return result


def _known_callable(node):
    if not isinstance(node, FUNCTIONS):
        return False
    return all(
        isinstance(decorator, ast.Name) and decorator.id in ("staticmethod", "classmethod")
        for decorator in node.decorator_list
    )


def matches_judge_dispatch(program, interface):
    """Match the author's getattr(Solution(), name, globals().get(name)).

    A missing Solution method falls back to a module function. An existing
    noncallable class attribute shadows that fallback. This is structural
    screening, not execution or a correctness verifier; dynamic bindings are
    rejected rather than evaluated.
    """
    if not interface["valid"]:
        return False
    if interface["kind"] == "stdin":
        return has_stdin_entry(program)
    module = _bindings(program.body)
    solution = module.get("Solution")
    if "Solution" in module and not isinstance(solution, ast.ClassDef):
        return False
    attributes = _bindings(solution.body) if solution is not None else {}
    for name in interface["names"]:
        if name in attributes:
            if not _known_callable(attributes[name]):
                return False
        else:
            if solution is not None and any(
                not (isinstance(base, ast.Name) and base.id == "object") for base in solution.bases
            ):
                return False  # An unknown inherited attribute may shadow fallback.
            if not _known_callable(module.get(name)):
                return False
    return bool(interface["names"])


def _token_position(prefix_token_ids, tokenizer, decoded, char_end):
    """First token count at which the requested character prefix is visible.

    Compare decoded text, not re-tokenized offsets: skipped EOS tokens and
    partial UTF-8 byte sequences must not shift the original token budget.
    """
    if char_end <= 0:
        return 0
    target = decoded[:char_end]
    low, high = 1, len(prefix_token_ids)
    while low < high:
        middle = (low + high) // 2
        if tokenizer.decode(prefix_token_ids[:middle], skip_special_tokens=True).startswith(target):
            high = middle
        else:
            low = middle + 1
    return low


def select_prefix_code(
    prefix_token_ids, *, tokenizer, starter_code="", finish_reason,
    variant="full", max_tokens=24576,
):
    """Freeze one answer using only bounded tokens and a public starter.

    ``finish_reason`` describes the *prefix boundary*, never the later full
    generation. A materializer must slice first; this API rejects oversized
    inputs rather than silently accepting a full trace. Private tests, labels,
    full-output length/text and future finish state are not accepted.
    """
    from scripts.eval_public_coding import extract_code

    if variant not in PREFIX_VARIANTS:
        raise ValueError(f"Unknown recovery variant: {variant}")
    if finish_reason not in ("stop", "length"):
        raise ValueError("finish_reason must be prefix-visible 'stop' or 'length'")
    if not isinstance(max_tokens, int) or max_tokens <= 0 or len(prefix_token_ids) > max_tokens:
        raise ValueError("Selection requires an already materialized token prefix within the budget")
    prefix_token_ids = list(prefix_token_ids)
    started_cpu, started_wall = time.process_time(), time.perf_counter()
    trace = tokenizer.decode(prefix_token_ids, skip_special_tokens=True)
    original = extract_code(trace, True)
    original_compiles = _compiles(original)
    result = {
        "variant": variant, "code": original, "original_code": original,
        "original_code_sha256": code_sha256(original),
        "selected_code_sha256": code_sha256(original), "changed": False,
        "original_compiles": original_compiles, "trigger_reason": "author_extraction",
        "starter_interface": None, "closed_fence_count": 0,
        "scanned_fence_count": 0, "compiled_candidate_count": 0,
        "qualified_candidate_count": 0, "selected_fence": None,
        "prefix_tokens": len(prefix_token_ids), "budget_tokens": max_tokens,
        "max_scanned_fences": None if variant == "legacy" else MAX_RECOVERY_FENCES,
    }

    def finish():
        result["selected_code_sha256"] = code_sha256(result["code"])
        result["changed"] = result["code"] != original
        result["selector_cpu_seconds"] = time.process_time() - started_cpu
        result["selector_wall_seconds"] = time.perf_counter() - started_wall
        return result

    if variant == "author":
        return finish()
    if (variant == "full" and original_compiles) or (variant != "full" and original):
        result["trigger_reason"] = "preserved_compilable_final" if original_compiles else "preserved_nonempty_final"
        return finish()
    if variant in ("legacy", "starter_fix") and finish_reason != "length":
        result["trigger_reason"] = "legacy_non_length_stop"
        return finish()
    result["trigger_reason"] = "missing_final" if original is None else "uncompilable_final"
    starter = None
    if variant == "legacy":
        result["code"] = recover_capped_code(
            trace, finish_reason=finish_reason, final_code=original, starter_code=starter_code,
        )
        starter_text = starter_code.strip()
        starter = parse_program(starter_text) if starter_text else None
        if starter_text and starter is None:
            result["starter_interface"] = {"valid": False, "error": "legacy_incomplete_starter"}
            return finish()
    else:
        interface = parse_starter_interface(starter_code)
        result["starter_interface"] = interface
        if not interface["valid"]:
            return finish()
    thought = trace.partition("</think>")[0]
    fences = list(PYTHON_FENCE.finditer(thought))
    result["closed_fence_count"] = len(fences)
    # R0 is deliberately unbounded to preserve its exact historical behavior.
    scanned = fences if variant == "legacy" else fences[-MAX_RECOVERY_FENCES:]
    result["scanned_fence_count"] = len(scanned)
    selected = None
    for match in reversed(scanned):
        code = textwrap.dedent(match[1]).strip()
        program = parse_program(code)
        if program is None:
            continue
        result["compiled_candidate_count"] += 1
        if variant == "legacy":
            eligible = meets_starter_interface(program, starter) if starter is not None else has_stdin_entry(program)
        else:
            eligible = matches_judge_dispatch(program, interface)
        if not eligible:
            continue
        result["qualified_candidate_count"] += 1
        if selected is None:
            selected = (match, code)
    if selected is not None:
        match, code = selected
        result["code"] = code
        result["selected_fence"] = {
            "fence_start_char": match.start(), "fence_end_char": match.end(),
            "fence_start_token": _token_position(prefix_token_ids, tokenizer, trace, match.start() + 1),
            "fence_end_token": _token_position(prefix_token_ids, tokenizer, trace, match.end()),
            "code_sha256": code_sha256(code),
        }
    return finish()
