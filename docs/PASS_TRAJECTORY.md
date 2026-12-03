# Learning a correction from the last three core states

This experiment starts from the original LoopedQwen v3 adapter. It adds three trainable coefficients before the final coda. The 27B base, the author's adapter, and the number of recurrent passes are fixed.

For each token, let `h0, h1, h2` be the outputs of the three core passes. Define `d1 = h1 - h0` and `d2 = h2 - h1`. The features are the cosine similarity of the two updates and their relative change in magnitude, `(rms(d2) - rms(d1)) / (rms(d2) + rms(d1))`. RMS floors keep stationary updates finite. A linear combination of the two features and a bias goes through `0.5 * tanh`. The model adds that coefficient times `d2` to `h2` and matches the original token's RMS before the coda. A negative coefficient retracts part of the last update. Zero initialization recovers the author's unguided logits. The method uses the same three passes during prefill and generation.

The author's LoopCD provides a related, fixed extrapolation at inference. This experiment asks whether learning the coefficient from the direction and magnitude of successive hidden updates helps on code tracing. A one-coefficient control learns a constant from the same data, initialization and optimizer. It separates the effect of learning an overall step size from the effect of using the two trajectory features.

## Observed on the 27B model

After 12 updates on a G4, the mean per-item cross-entropy on the 48 held-out traces was 2.45194 for the original v3, 2.45487 for the learned constant, and 2.42612 for the learned trajectory correction. The adaptive coefficient ranged from −0.445 to +0.226 at supervised positions. These values cover answer tokens and EOS under teacher forcing. Greedy exact match measures whether the model can produce the entire answer on its own.

All three models answered the same one of the 48 synthetic holdout problems correctly. On the 97 integer-output CRUXEval problems, original v3 and the learned constant each scored 61/97. The trajectory model scored 59/97. Against original v3 it recovered one answer and lost three (exact paired McNemar p = 0.625). The three public-data arms ran on the same G4. The fitted correction improved held-out likelihood, while the observed exact-match scores provide no evidence of a task accuracy gain. The [pilot record](../release/pass_trajectory/pilot.json) includes the discordant IDs, checkpoint hashes and evaluation file digests.

## Reproduce the pilot

The experiment uses the MLX 8-bit conversion of `Qwen/Qwen3.8-27B` at `37561816e66b5b9153b1b64c10968c18c1e6f4a0` and the author's `ckpt_final.safetensors` and adjacent metadata from `sliderforthewin/Looped-Qwen3.8-27B` at `121768407da1c98dc883dc5b2390cfaa06d234a3`. The adapter's SHA-256 is `0983e9d8c0c44d8d8daa5f0f8213724a33ca6498c5bcc9dd5ee962511b918596`. The original BF16 LiveCodeBench reproduction used a separate evaluation protocol.

Training uses 48 deterministic Python execution traces from six program families. The held-out set uses 48 traces from six different families. The additional public evaluation includes every CRUXEval item whose reference output is an integer literal, with a direct-answer prompt. That yields 97 of the 800 public problems. These problems are evaluation-only. All three generation arms use greedy decoding, a 16-token cap, and exact equality after stripping surrounding whitespace.

With the base in `$MODEL`, the author's adapter in `$CKPT` and a writable output directory in `$OUT`, run the following from the repository root in an MLX environment with `mlx-lm` installed.

```bash
mkdir -p "$OUT"
curl -fL --max-time 60 https://huggingface.co/datasets/cruxeval-org/cruxeval/resolve/b96af0450242eb4da433032b90998f25588a5d0f/test.jsonl -o "$OUT/crux-source.jsonl"
python scripts/build_pass_trace_data.py --out "$OUT/data" --crux-source "$OUT/crux-source.jsonl"
common=(--model "$MODEL" --checkpoint "$CKPT")
fit=(--train "$OUT/data/train.jsonl" --eval "$OUT/data/eval.jsonl" --out "$OUT/fit")
python scripts/train_pass_trajectory.py train "${common[@]}" "${fit[@]}"
python scripts/train_pass_trajectory.py evaluate "${common[@]}" "${fit[@]}"
for split in eval crux; do
  python scripts/eval_pass_trace.py "${common[@]}" --eval "$OUT/data/$split.jsonl" --out "$OUT/$split-author.json"
  for arm in scalar gate; do
    python scripts/eval_pass_trace.py "${common[@]}" --eval "$OUT/data/$split.jsonl" --trajectory "$OUT/fit/$arm.json" --out "$OUT/$split-$arm.json"
  done
done
```

Training minimizes cross-entropy on the answer and its EOS, averaging first within each item and then across the batch. Frozen core states are shared between the two arms. Each arm updates once per batch. The final step supplies the checkpoint. Evaluation writes per-item scores and generated answers. Prompt tokens and padding are excluded from the loss.

The fitted [trajectory weights](../release/pass_trajectory/gate.json) and the [constant control](../release/pass_trajectory/scalar.json) are included. They were fitted for one epoch at batch size four with MLX Adam at learning rate 0.05.

To use the fitted checkpoint on a new prompt:

```bash
python scripts/run_mlx.py --model "$MODEL" --checkpoint "$CKPT" --pass-trajectory release/pass_trajectory/gate.json --passes 3 --no-mtp --no-thinking --prompt "What integer does print(sum(range(7))) output?"
```
