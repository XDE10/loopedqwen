"""Paired summaries for frozen prefix-recovery selections (no model calls)."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ARMS = ("author", "legacy", "starter_fix", "natural_stop", "full")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def paired_comparison(rows, candidate, reference):
    wins, losses, both_pass, both_fail = [], [], [], []
    for row in rows:
        a = row["arms"][reference]["passed"]
        b = row["arms"][candidate]["passed"]
        if type(a) is not bool or type(b) is not bool:
            raise ValueError("A paired comparison requires actual boolean verdicts")
        target = wins if b and not a else losses if a and not b else both_pass if a else both_fail
        target.append(row["question_id"])
    n, w, l = len(rows), len(wins), len(losses)
    discordant = w + l
    p = min(1.0, 2 * sum(math.comb(discordant, k) for k in range(min(w, l) + 1)) / 2**discordant) if discordant else 1.0
    return {
        "reference": reference, "candidate": candidate, "n": n,
        "wins": w, "losses": l, "net": w - l,
        "delta_percentage_points": 100 * (w - l) / n if n else 0.0,
        "win_ids": wins, "loss_ids": losses,
        "both_pass": len(both_pass), "both_fail": len(both_fail),
        "exact_mcnemar_two_sided_p": p,
    }


def _distribution(values):
    values = sorted(values)
    if not values:
        return {"n": 0, "total": 0.0}
    def percentile(p):
        return values[min(len(values) - 1, max(0, math.ceil(p * len(values)) - 1))]
    return {"n": len(values), "total": sum(values), "mean": sum(values) / len(values),
            "p50": percentile(.5), "p95": percentile(.95), "max": values[-1]}


def summarize(rows, *, expected_n=None):
    if not rows or len({(r["platform"], r["question_id"]) for r in rows}) != len(rows):
        raise ValueError("Require nonempty unique question records")
    if expected_n is not None and len(rows) != expected_n:
        raise ValueError(f"Expected {expected_n} questions, got {len(rows)}")
    if any(r["arms"][a].get("execution_status") != "judged" for r in rows for a in ARMS):
        raise ValueError("Cannot summarize incomplete or infrastructure-error verdicts")
    if any(type(r["arms"][a].get("passed")) is not bool for r in rows for a in ARMS):
        raise ValueError("All actual verdicts must be boolean")
    arms = {}
    for arm in ARMS:
        passed = sum(r["arms"][arm]["passed"] for r in rows)
        changed = [r["question_id"] for r in rows if r["arms"][arm]["code_sha256"] != r["arms"]["author"]["code_sha256"]]
        compiled_changed = [r["question_id"] for r in rows if r["original_compiles"] and r["arms"][arm]["code_sha256"] != r["arms"]["author"]["code_sha256"]]
        passed_changed = [r["question_id"] for r in rows if r["arms"]["author"]["passed"] and r["arms"][arm]["code_sha256"] != r["arms"]["author"]["code_sha256"]]
        over = [r["question_id"] for r in rows if r["arms"][arm]["budget_violation"]]
        arms[arm] = {
            "passed": passed, "n": len(rows), "accuracy_pct": 100 * passed / len(rows),
            "vs_author": paired_comparison(rows, arm, "author"),
            "vs_legacy": paired_comparison(rows, arm, "legacy"),
            "changed_original_answers": len(changed), "changed_original_ids": changed,
            "changed_compilable_originals": len(compiled_changed), "changed_compilable_ids": compiled_changed,
            "changed_passing_originals": len(passed_changed), "changed_passing_ids": passed_changed,
            "budget_violations": len(over), "budget_violation_ids": over,
            "selector_cpu_seconds": _distribution([r["arms"][arm]["selector_cpu_seconds"] for r in rows]),
            "selector_wall_seconds": _distribution([r["arms"][arm]["selector_wall_seconds"] for r in rows]),
        }
    mismatch = [r["question_id"] for r in rows if r["archived_passed"] != r["arms"]["author"]["passed"]]
    full = arms["full"]
    conditions = {
        "net_vs_author_at_least_6": full["vs_author"]["net"] >= 6,
        "new_correct_vs_legacy_at_least_1": full["vs_legacy"]["wins"] >= 1,
        "compilable_original_changes_zero": full["changed_compilable_originals"] == 0,
        "budget_violations_zero": full["budget_violations"] == 0,
    }
    return {
        "n": len(rows), "scope": "development_archive_cpu_replay_not_independent_holdout",
        "arms": arms, "archived_author_passed": sum(r["archived_passed"] for r in rows),
        "author_replay_mismatch_count": len(mismatch), "author_replay_mismatch_ids": mismatch,
        "gate": {"conditions": conditions, "numerical_thresholds_met": all(conditions.values()),
                 "baseline_exactly_reproduced": not mismatch,
                 "recommend_prepare_independent_holdout": all(conditions.values()) and not mismatch},
        "model_calls": 0, "gpu_hours": 0, "training_performed": False,
        "interpretation": "Frozen output selection only; no claim of stronger model weights or independent generalization.",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paired-results", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--expected-n", type=int, default=175)
    a = p.parse_args()
    result = summarize(read_jsonl(a.paired_results), expected_n=a.expected_n)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"arms": {k: v["passed"] for k, v in result["arms"].items()}, "gate": result["gate"]}, indent=2))


if __name__ == "__main__":
    main()
