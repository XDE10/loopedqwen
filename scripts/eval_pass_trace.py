"""Greedy, direct-answer comparison on the held-out Python trace programs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path, help="Omit to evaluate the unmodified author v3.")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")

    from mlx_lm import load
    from looped_qwen38 import LoopConfig, LoopedQwen38
    from scripts.eval_public_coding import run_batch_depth

    data = args.eval.read_bytes()
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected a nonempty evaluation set with unique IDs")
    meta = json.loads(args.checkpoint.with_suffix(".json").read_bytes())
    base, tokenizer = load(args.model)
    model = LoopedQwen38(base, LoopConfig.from_metadata(meta, num_passes=3, deep_supervision=False,
                                                        loop_cd_omega=0.0))
    model.load_adapters(str(args.checkpoint), strict=True)
    model.eval()
    if args.trajectory:
        from pass_trajectory import load_pass_trajectory
        load_pass_trajectory(model, args.trajectory)
    eos = list(getattr(tokenizer, "eos_token_ids", None) or [tokenizer.eos_token_id])
    prompts = []
    for i, row in enumerate(rows):
        chat = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}],
                                             tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
        prompts.append((i, tokenizer.encode(chat, add_special_tokens=False)))
    start = perf_counter()
    items = []
    for offset in range(0, len(rows), args.batch_size):
        batch = prompts[offset:offset + args.batch_size]
        answers = run_batch_depth(model, 3, batch, max_tokens=16, eos_ids=eos, think_end_seq=None,
                                  think_cap=None, batch_size=args.batch_size)
        for idx, _ in batch:
            tokens, finish, _ = answers[idx]
            reply = tokenizer.decode(tokens).strip()
            row = rows[idx]
            items.append({"id": row["id"], "group": row["group"], "expected": row["answer"],
                          "reply": reply, "correct": reply == row["answer"], "tokens": len(tokens),
                          "finish": finish})
        print(f"graded {len(items)}/{len(rows)}", flush=True)
    elapsed = perf_counter() - start
    result = {"correct": sum(it["correct"] for it in items), "n": len(items), "items": items,
              "wall_seconds": elapsed, "batch_size": args.batch_size, "max_tokens": 16,
              "data_sha256": hashlib.sha256(data).hexdigest(),
              "trajectory_sha256": hashlib.sha256(args.trajectory.read_bytes()).hexdigest()
              if args.trajectory else None}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temp.replace(args.out)
    print(f"exact match {result['correct']}/{result['n']}", flush=True)


if __name__ == "__main__":
    main()
