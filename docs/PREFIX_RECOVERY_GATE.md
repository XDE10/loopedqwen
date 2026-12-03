# Prefix-only recovery gate

This is a CPU replay of an already-exposed 175-question development archive.
It changes output selection, not weights, generation, loop depth, or sampling.
No GPU, model invocation, resampling, training, or independent holdout evaluation
is part of this experiment.

## Branch and source provenance

The feature branch starts at fork `main`,
`e910c67771580fd5e8a4a856fb53d1df8af84a83`, preserving the pass-trajectory work.
It first cherry-picks the existing recovery implementation
`a2d7712622f22b6f7328c97aecbe0d57dbb46d2c` (local commit `fa8b6b1`).
Both histories share the author baseline
`556e3e6c446a0323f672390d5ca05ad9ab2e3e84`.

The original `recover_capped_code` and its original helpers remain the R0
control. The main-branch extractor has the same function AST as the author
baseline; only a lazy pyarrow import differs elsewhere in that file. Actual
judging loads the byte-identical author file obtained with `git show`.

Canonical author grader SHA-256:

`02da748bc53f36b89c99f0f407e255ecf6c64d3c99ce9abc59b28ab6f5282362`

The handoff tar's copy has CRLF line endings. Its 473 CRLF-to-LF conversions
produce exactly the canonical bytes. Keep the original tar copy as provenance;
do not silently replace its receipt hash.

## Inputs

- Handoff zip SHA-256:
  `a336625b86be0ec6f1c02e98269f0c27df72cedfca317d425f657e1fe327e294`.
- All 636 manifest entries are checked before materialization.
- `baseline/packets`, `incoming`, and `graded` each contain indices 0–174.
- The archived author score is 117/175. The public-only view is
  `baseline/test6-public-fields.jsonl`.
- Full benchmark: `livecodebench/code_generation_lite` revision
  `0fe84c3912ea0c4d4a78037083943e8f0c4dd505`, `test6.jsonl`, SHA-256
  `bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5`.
- Fixed tokenizer SHA-256:
  `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3`.

Materialization validates file hashes, indices, identities, seeds, model/data
protocol fields, full token decoding, and the original archive join. Its output
has two separate views:

1. `prefix_inputs.jsonl`: public-field whitelist, at most 24,576 generated
   token IDs, and online-visible termination state. No label, original code,
   full output length/text, private field, or future stopping state is included.
2. `archive_receipts.jsonl`: original code, archived verdict and provenance,
   used only by the outer audit and paired comparison, never by the selector.

The historic 40-question test5 pilot is recorded in
`historical_exposure.json` and must be excluded from any future independent
holdout. Optional previous audit exports are copied without blocking replay.
The trace-head and depth-router snapshots in the handoff are not merged here.

## Frozen arms

| Arm | Policy |
| --- | --- |
| `author` | Original author extraction |
| `legacy` | Existing R0, preserving its historical selection semantics |
| `starter_fix` | Parse body-less public stubs and screen the real judge dispatch; keep the legacy length-stop and nonempty-final guards |
| `natural_stop` | Also allow missing-final recovery after a visible natural stop |
| `full` | Also recover an uncompilable nonempty final; preserve every compilable original byte-for-byte |

Recovery scans only already-closed Python fences before the first `</think>`
in the permitted prefix, latest first. New arms inspect at most the latest 64
closed fences, a fixed bound chosen before judging. They select one candidate
by compilation and public-interface structure, never by test feedback. The
legacy control retains its historical unbounded scan. A `pass` placeholder may
be inserted only into a parsing copy of the public starter, never into an
answer. Candidate code is neither completed nor repaired.

The author functional judge uses
`getattr(Solution(), name, globals().get(name))`: a missing method falls back
to a module function, while a present noncallable attribute shadows it. The
new structural filter models this priority and rejects unknown dynamic
bindings. It does not prove runtime correctness or execute submitted code.

Fence token positions are one-based generated-token counts, excluding the
prompt. Character spans are zero-based half-open. The end position is the
first original token count where the complete matched fence is visible.

## Isolation and accounting

`freeze` selects all five arms for all 175 questions and writes the unique
code/hash, trigger, candidate counts, fence position and selector CPU/wall time
before any benchmark test executes. It seals `selection_manifest.jsonl` and
`protocol.json` with a separate hash receipt and read-only permissions.

`judge` does not call a selector. It verifies the frozen inputs and code hashes,
then opens the pinned full dataset. Private payloads remain opaque on the host
and are decoded only inside a fresh `unshare` + `bwrap` sandbox. The sandbox
has a separate network/PID namespace, no host repository/home, no inherited
credentials, no GPU devices, read-only runtime/grader mounts, and a temporary
filesystem. There is no unsandboxed fallback.

The canonical author judge retains its original 12-second per-question limit,
3-second stdin per-case limit, normalization, imports, and functional dispatch.
An outer 45-second watchdog is an infrastructure guard, not a replacement
judge timeout. Infrastructure errors have `passed=null` and cannot be scored
as wrong answers. Original stdout/stderr and private test values are not
included in returned diagnostics.

Each unique `(question, code hash, frozen protocol)` is actually judged once.
Identical submissions in different arms cite that same execution ID. This
avoids stochastic timeout differences being mistaken for selector effects.
Resume validates the code, question, protocol, Python, grader and isolation
receipt. It never substitutes archived verdicts for actual replay.

The archive originally generated up to 81,920 tokens and graded its first
24,576. This experiment makes zero new model calls and compares selectors on
those same archived prefixes. It is not evidence for a direct-24k generation
score, improved weights, or independent generalization.

## Reproduce

Requirements: Linux with functional `unshare --user --map-root-user --net`
and bubblewrap, CPython **3.12.3**, and the pinned CPU packages in
`requirements-prefix-recovery.txt`. A namespace restriction fails closed.

The paths below are examples; set them to the downloaded handoff, fixed
tokenizer, full benchmark, and a new output directory. Do not put private
benchmark data or generated submissions in Git.

```bash
uv python install 3.12.3
uv venv --python 3.12.3 /path/to/prefix-runtime
uv pip install --python /path/to/prefix-runtime/bin/python -r requirements-prefix-recovery.txt

GATE_PY=/path/to/prefix-runtime/bin/python
GATE_INPUTS=/path/to/inputs
GATE_OUT=/path/to/new-replay

git show 556e3e6c446a0323f672390d5ca05ad9ab2e3e84:scripts/eval_public_coding.py > "$GATE_INPUTS/author_grader.py"

"$GATE_PY" scripts/materialize_prefix_inputs.py \
  --handoff "$GATE_INPUTS/handoff" \
  --tokenizer-dir "$GATE_INPUTS/tokenizer" \
  --output-dir "$GATE_OUT/materialized" --budget 24576

LCB_JUDGE_PYTHON="$GATE_PY" LCB_AUTHOR_GRADER="$GATE_INPUTS/author_grader.py" \
  "$GATE_PY" -m pytest tests/test_capped_code_recovery.py \
  tests/test_materialize_prefix_inputs.py tests/test_isolated_lcb_judge.py \
  tests/test_prefix_recovery_replay.py -q

"$GATE_PY" scripts/replay_prefix_recovery.py freeze \
  --materialized-dir "$GATE_OUT/materialized" \
  --tokenizer-dir "$GATE_INPUTS/tokenizer" --output-dir "$GATE_OUT/results" \
  --baseline-protocol "$GATE_INPUTS/handoff/baseline/run-protocol.json" \
  --grader-source "$GATE_INPUTS/author_grader.py"

"$GATE_PY" scripts/replay_prefix_recovery.py judge \
  --materialized-dir "$GATE_OUT/materialized" --output-dir "$GATE_OUT/results" \
  --dataset "$GATE_INPUTS/test6.jsonl" --runtime-python "$GATE_PY" \
  --grader-source "$GATE_INPUTS/author_grader.py"

"$GATE_PY" scripts/compare_prefix_recovery.py \
  --paired-results "$GATE_OUT/results/paired_results.jsonl" \
  --output "$GATE_OUT/recomputed_summary.json"
```

The five main deliverables are `protocol.json`, `selection_manifest.jsonl`,
`paired_results.jsonl`, `summary.json`, and `diagnostics.json`. Supplementary
receipts preserve the materialized inputs, environment, exposure list, prior
audit exports, freeze hashes, execution journal and test logs. Original input
archives and the pinned benchmark URL remain separately identified by hash.

## vLLM integration

The ordinary evaluator behavior is unchanged by default. Opt in with
`--prefix-recovery full` (or an ablation), an empty `--prev-dir`, and a separate
`--out-dir`. It is mutually exclusive with `--recover-capped-code`, the R0
flag. Only the 24k LCB score uses the new choice; 64k/80k retain their previous
behavior. Selection is written before testing, and a protocol marker prevents
mixing variants or changed evaluator sources in one results directory. The
same compiled code is not redundantly regraded for the 24k score when an
already-computed identical short-output verdict can be reused.

This path uses the vLLM token output and standard author extraction. It has no
MLX, intermediate hidden-state, extra forward-pass or model-training dependency.
No vLLM model execution is performed by the CPU gate tests.

## Predeclared investment gate

Prepare an independent holdout only if all are true:

- Full recovery nets at least **6/175** over author extraction.
- It adds at least **one correct question** beyond R0.
- It changes **zero compilable original answers**.
- It makes **zero budget violations**.

The author replay must also match the archive question by question before
claiming validated attribution. Report W/L/net and IDs against both author and
R0. Exact two-sided McNemar is descriptive on this exposed development set;
passing a resource gate does not turn it into an independent result. A failed
gate is retained and delivered without rule tuning or selective reruns.

## CPU-contention investigation and serial attempt

The first four-worker replay produced 115/118/120/121/122 for
author/legacy/starter_fix/natural_stop/full. It differed from the archived
author verdicts on `abc396_g` and `3717`, both near the unchanged 12-second
limit. Separate serial diagnostics passed the same frozen submissions in
11.6216 and 10.8381 seconds respectively. Both use only standard-library
imports. Python, grader and candidate hashes were unchanged.

The serial repair derives a new protocol with `judge_workers=1`, keeps the
original selection manifest byte-identical, and reruns the complete 175
questions and all unique submissions. It does not substitute the diagnostic
passes into the first score. Preserve both complete attempts and the separate
diagnostic record.

```bash
"$GATE_PY" scripts/derive_prefix_judge_attempt.py \
  --from-dir "$GATE_OUT/results" --to-dir "$GATE_OUT/results_serial" \
  --materialized-dir "$GATE_OUT/materialized" \
  --grader-source "$GATE_INPUTS/author_grader.py"

"$GATE_PY" scripts/replay_prefix_recovery.py judge \
  --materialized-dir "$GATE_OUT/materialized" --output-dir "$GATE_OUT/results_serial" \
  --dataset "$GATE_INPUTS/test6.jsonl" --runtime-python "$GATE_PY" \
  --grader-source "$GATE_INPUTS/author_grader.py"
```

## Measured development replay results (2026-12-03)

The complete serial attempt, selected before observing its scores, produced:

| Arm | Passed / 175 | Accuracy | W / L vs same-run author | W / L vs R0 |
| --- | ---: | ---: | ---: | ---: |
| Author extraction | 117 | 66.86% | 0 / 0 | 0 / 3 |
| Legacy R0 | 120 | 68.57% | 3 / 0 | 0 / 0 |
| Starter/dispatch fix | 122 | 69.71% | 5 / 0 | 2 / 0 |
| Natural-stop recovery | 123 | 70.29% | 6 / 0 | 3 / 0 |
| Full recovery | **124** | **70.86%** | **7 / 0** | **4 / 0** |

The seven wins are `abc387_f`, `abc397_f`, `abc397_e`, `3674`, `3781`,
`3786`, and `3789`. The last four are incremental wins over R0. The four
remaining changed candidates (`abc389_f`, `abc394_e`, `arc193_d`, `3701`)
still fail; no alternative draft was tried after seeing these results.

Both complete attempts have exactly the same paired wins/losses and IDs.
The full method gains 4.00 percentage points over the same-run author
extractor. The development-set exact McNemar p is 0.015625 (vs R0: 0.125).
These are exposed-development measurements, not independent holdout evidence.

Validation: **97 CPU tests passed**; 175/175 original extraction matches;
63/63 valid LeetCode public interfaces; static changes 0/6/9/10/11; all 140
compilable original code hashes preserved; zero budget violations. Each
complete attempt actually judged 186 unique question/code pairs, including
152 nonempty submissions, and linked those receipts to all 875 arm/question
records. No infrastructure error or unsandboxed fallback occurred.

Full selection consumed 2.0632 CPU seconds over 175 questions (mean 11.79 ms,
p95 154.22 ms); the instrumented author extraction arm consumed 0.4491 s.
The serial judging stage took 350.26 s wall time and 344.62 s summed worker
and child CPU time. There were zero new generated tokens or model calls.

### Numerical gate passed; exact archive reproduction remains unresolved

All four numerical thresholds pass: +7 over author, +4 over R0, zero
compilable-original modifications, and zero budget violations. The stricter
archive-reproduction guard remains false. Although the serial author's total
is also 117, its verdict set matches only **173/175** archived labels:

| Question | Archived | Four workers | Complete serial |
| --- | --- | --- | --- |
| `abc396_g` | Pass | Fail, 12.0055 s | Pass, 11.0665 s |
| `3794` | Fail | Fail, 12.0172 s | Pass, 8.7514 s |
| `3717` | Pass | Fail, 12.1135 s | Fail, 12.1209 s |

Code, Python and canonical grader hashes are identical across these attempts.
The earlier isolated diagnostic for `3717` passed, but that result was not
spliced into either complete score. Timing near the unchanged deadline and
the cross-attempt changes support execution-time sensitivity; the canonical
boolean-only logs do not capture a precise exception class for every failure.

`summary.json` therefore records `numerical_thresholds_met=true`,
`baseline_exactly_reproduced=false`, and
`recommend_prepare_independent_holdout=false`. First stabilize the CPU judge
environment before opening an independent holdout. GPU work and training
remain paused. No further best-of retries or rule tuning were performed.

Artifacts, both complete attempts, frozen manifests, source equivalence,
independent verification, previous audit exports and timeout diagnostics:
[project Drive delivery folder](https://drive.google.com/drive/folders/1xJ-F27qbRFnRdyWAMDn-qpuKHoRgpzBK).
