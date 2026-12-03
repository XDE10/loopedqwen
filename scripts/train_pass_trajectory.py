"""Fit a token-wise pass-trajectory coefficient on a frozen LoopedQwen v3.

The scalar control receives the same initialization, examples and updates.
Teacher-forced supervision covers the answer and the end-of-turn token.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_splits(train, heldout):
    seen_ids, seen_prompts = set(), set()
    splits = []
    for path in (train, heldout):
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ("id", "group", "prompt", "answer"):
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f"{path}: missing or empty {key}")
            prompt = " ".join(row["prompt"].casefold().split())
            if row["id"] in seen_ids or prompt in seen_prompts:
                raise ValueError(f"Duplicate example {row['id']}")
            seen_ids.add(row["id"])
            seen_prompts.add(prompt)
            rows.append(row)
        if not rows:
            raise ValueError(f"Empty split {path}")
        splits.append(rows)
    if {r["group"] for r in splits[0]} & {r["group"] for r in splits[1]}:
        raise ValueError("Train and evaluation groups overlap")
    return splits


def encode(tok, row, max_length):
    prompt = list(tok.apply_chat_template(
        [{"role": "user", "content": row["prompt"]}],
        tokenize=True, add_generation_prompt=True, enable_thinking=False,
    ))
    answer = list(tok.encode(row["answer"], add_special_tokens=False))
    if not prompt or not answer or tok.eos_token_id is None:
        raise ValueError(f"Cannot encode assistant target for {row['id']}")
    targets = answer + [int(tok.eos_token_id)]
    ids = prompt + targets[:-1]
    if len(ids) > max_length:
        raise ValueError(f"{row['id']}: input has {len(ids)} tokens, limit {max_length}")
    return dict(id=row["id"], group=row["group"], ids=ids, start=len(prompt)-1, targets=targets)


def batch_fields(rows, pad):
    width = max(len(row["ids"]) for row in rows)
    ids, bi, ti, targets, weights = [], [], [], [], []
    for b, row in enumerate(rows):
        n = len(row["targets"])
        ids.append(row["ids"] + [pad] * (width - len(row["ids"])))
        bi.extend([b] * n)
        ti.extend(range(row["start"], row["start"] + n))
        targets.extend(row["targets"])
        weights.extend([1.0 / (len(rows) * n)] * n)
    return ids, bi, ti, targets, weights


def make_batches(rows, size, epoch=None):
    order = sorted(rows, key=lambda row: len(row["ids"]))
    batches = [order[i:i+size] for i in range(0, len(order), size)]
    if epoch is not None:
        random.Random(101 + epoch).shuffle(batches)
    return batches


def materialize(model, rows, pad):
    import mlx.core as mx

    ids, bi, ti, targets, weights = batch_fields(rows, pad)
    anchor, first, _ = model.compute_stem(mx.array(ids, dtype=mx.int32))
    # No coda is requested here. The two trainable arms share exactly these states.
    _, states = model.forward_from_stem(
        anchor, first, num_passes=3, deep_supervision=True, decode_passes=[], return_core=True,
    )
    states = [mx.stop_gradient(h) for h in states]
    mx.eval(states)
    return states, mx.array(bi), mx.array(ti), mx.array(targets), mx.array(weights)


def token_scores(model, gate, batch, checkpoint=False):
    import mlx.core as mx
    import mlx.nn as nn

    states, bi, ti, targets, _ = batch
    h = states[-1] if gate is None else gate(states)
    # Causal coda receives the full prompt. Only target positions enter the vocabulary head.
    hidden, _ = model._head(h, None, ckpt=checkpoint, skip_lm_head=True)
    logits = model._project_logits(hidden[bi, ti]).astype(mx.float32)
    return nn.losses.cross_entropy(logits, targets), mx.argmax(logits, axis=-1) == targets


def _update(gate, optimizer, model, batch):
    import mlx.core as mx
    import mlx.nn as nn

    def loss():
        scores, _ = token_scores(model, gate, batch, checkpoint=True)
        return mx.sum(scores * batch[-1])

    # On Metal the fused inference-only GDN kernel has no input VJP. Only the
    # linear attention layers need the differentiable scan during this update.
    linear_attention = [layer.linear_attn for layer in model.coda if layer.is_linear]
    for attention in linear_attention:
        attention.train()
    for lora in model._coda_loras:
        lora.eval()
    try:
        value, grads = nn.value_and_grad(gate, loss)()
        mx.eval(value, grads)
    finally:
        for attention in linear_attention:
            attention.eval()
    if not math.isfinite(value.item()) or not mx.all(mx.isfinite(grads["weight"])).item():
        raise FloatingPointError("Non-finite trajectory loss or gradient")
    optimizer.update(gate, grads)
    mx.eval(gate.parameters(), optimizer.state)
    return value.item()


def training(args, model, rows, pad, signature):
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_unflatten
    from pass_trajectory import PassTrajectoryGate

    gates = {"gate": PassTrajectoryGate(), "scalar": PassTrajectoryGate(scalar_only=True)}
    opts = {name: optim.Adam(learning_rate=args.lr) for name in gates}
    check = args.out / "train-progress.json"
    protocol = {**signature, "epochs": args.epochs, "lr": args.lr}
    step = 0
    if check.is_file():
        state = json.loads(check.read_text())
        if state["protocol"] != protocol:
            raise ValueError("Train resume protocol mismatch")
        step = state["step"]
        for name, gate in gates.items():
            gate.weight = mx.array(state["weights"][name], dtype=mx.float32)
            fields = [(k, mx.array(v["value"], dtype=getattr(mx, v["dtype"])))
                      for k, v in state["optimizers"][name].items()]
            opts[name].state = tree_unflatten(fields)
    for epoch in range(args.epochs):
        batches = make_batches(rows, args.batch_size, epoch)
        for offset, examples in enumerate(batches):
            next_step = epoch * len(batches) + offset + 1
            if next_step <= step:
                continue
            batch = materialize(model, examples, pad)
            losses = {k: _update(g, opts[k], model, batch) for k, g in gates.items()}
            weights = {k: g.weight.tolist() for k, g in gates.items()}
            optimizers = {k: {key: {"dtype": str(v.dtype).split(".")[-1], "value": v.tolist()}
                              for key, v in tree_flatten(opt.state)} for k, opt in opts.items()}
            save_json(check, dict(protocol=protocol, step=next_step, weights=weights,
                                  optimizers=optimizers, last_losses=losses))
            print(json.dumps(dict(step=next_step, losses=losses, weights=weights)), flush=True)
    for name, gate in gates.items():
        gate.save(args.out / f"{name}.json")


def evaluation(args, model, rows, pad, signature):
    import mlx.core as mx
    from pass_trajectory import PassTrajectoryGate

    gates = {"author": None}
    if args.mode == "evaluate":
        weights = {name: args.out / f"{name}.json" for name in ("gate", "scalar")}
        gates.update({k: PassTrajectoryGate.load(path) for k, path in weights.items()})
        signature = dict(signature, gates={k: digest(path) for k, path in weights.items()})
    check = args.out / f"{args.mode}-result.json"
    results = {}
    if check.is_file():
        old = json.loads(check.read_text())
        if old["protocol"] != signature:
            raise ValueError("Eval resume protocol mismatch")
        results = old["items"]
    for examples in make_batches(rows, args.batch_size):
        examples = [ex for ex in examples if ex["id"] not in results]
        if not examples:
            continue
        batch = materialize(model, examples, pad)
        scored = {}
        for name, gate in gates.items():
            losses, correct = token_scores(model, gate, batch)
            mx.eval(losses, correct)
            scored[name] = losses.tolist(), correct.tolist()
        coefficients = None
        if "gate" in gates:
            states, bi, ti, _, _ = batch
            coefficients = gates["gate"].coefficient(states)[bi, ti, 0].tolist()
        i = 0
        for ex in examples:
            n = len(ex["targets"])
            item = {"group": ex["group"], "target_tokens": n}
            for name, (loss, hit) in scored.items():
                item[name] = {"mean_ce": sum(loss[i:i+n]) / n, "exact_token_sequence": all(hit[i:i+n])}
            if coefficients is not None:
                values = coefficients[i:i+n]
                item["coefficient"] = {"mean": sum(values) / n, "min": min(values), "max": max(values)}
            results[ex["id"]] = item
            i += n
        summary = {name: {
            "item_mean_ce": sum(v[name]["mean_ce"] for v in results.values()) / len(results),
            "exact_token_sequences": sum(v[name]["exact_token_sequence"] for v in results.values()),
        } for name in gates}
        if coefficients is not None:
            summary["gate"]["supervised_coefficient"] = {
                "min": min(row["coefficient"]["min"] for row in results.values()),
                "mean": sum(row["coefficient"]["mean"] * row["target_tokens"] for row in results.values())
                        / sum(row["target_tokens"] for row in results.values()),
                "max": max(row["coefficient"]["max"] for row in results.values()),
            }
        save_json(check, dict(protocol=signature, count=len(results), complete=len(results) == len(rows),
                              summary=summary, items=results))
        print(json.dumps(dict(count=len(results), summary=summary)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "baseline", "evaluate"])
    for name in ("model", "checkpoint", "train", "eval", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--max-length", type=int, default=1024)
    args = parser.parse_args()
    if min(args.batch_size, args.epochs, args.max_length) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("positive batch size, epochs, max length and learning rate required")

    import mlx.core as mx
    from mlx_lm import load
    from looped_qwen38 import LoopedQwen38, LoopConfig, install_chunked_gated_delta_training

    train, heldout = read_splits(args.train, args.eval)
    signature = {
        "train_sha256": digest(args.train), "eval_sha256": digest(args.eval),
        "adapter_sha256": digest(args.checkpoint), "metadata_sha256": digest(args.checkpoint.with_suffix(".json")),
        "model_config_sha256": digest(args.model / "config.json"), "batch_size": args.batch_size,
        "max_length": args.max_length, "num_passes": 3, "loop_cd_omega": 0.0,
    }
    args.out.mkdir(exist_ok=True, parents=True)
    install_chunked_gated_delta_training(64)
    base, tok = load(str(args.model))
    meta = json.loads(args.checkpoint.with_suffix(".json").read_bytes())
    model = LoopedQwen38(base, LoopConfig.from_metadata(meta, num_passes=3, loop_cd_omega=0.0))
    model.load_adapters(str(args.checkpoint), strict=True)
    model.freeze()
    model.eval()
    if model.num_trainable_parameters() != 0:
        raise ValueError("Base or author adapters remain trainable")
    rows = [encode(tok, row, args.max_length) for row in (train if args.mode == "train" else heldout)]
    print(json.dumps(dict(mode=args.mode, examples=len(rows), protocol=signature)), flush=True)
    pad = int(tok.eos_token_id)
    if args.mode == "train":
        training(args, model, rows, pad, signature)
    else:
        evaluation(args, model, rows, pad, signature)


if __name__ == "__main__":
    main()
