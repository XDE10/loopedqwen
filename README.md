# Looped Qwen3.8-27B

This fork adds a [trainable three-pass correction for code tracing](docs/PASS_TRAJECTORY.md). It learns how far to advance or retract each token's final hidden-state update on top of the original v3 checkpoint.

**A smarter, 2× more concise local coding & reasoning AI — upgrading `Qwen 3.8 27B` to loop internally before speaking so it solves harder problems in half the `<think>` tokens (`~2–3.5×` faster time-to-answer).**

- **New to local AI? Read the plain-English [Everyday AI User Guide](docs/USER_GUIDE.md)** *(Browser Chat, Mac App, Claude Code, Cursor, Cline)*
- **Download Mac `.dmg` & Installers:** [**GitHub Releases (`v3.1.2` Latest)**](https://github.com/jasontitus/loopedqwen/releases/latest) · [**Changelog & Resolved Issues**](CHANGELOG.md)
- **Weights & MTP Sidecar:** [`sliderforthewin/Looped-Qwen3.8-27B`](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B)
- **Developer Plugins:** [`plugins/looped_qwen38/`](plugins/looped_qwen38/README.md) (`mlx-serve` `v0.3.5`) · [`vllm_looped_qwen38/`](vllm_looped_qwen38/README.md) (`vLLM` `v0.3.1`)

> [!IMPORTANT]
> **Updated in [`v3.1.2`](https://github.com/jasontitus/loopedqwen/releases/tag/v3.1.2) (`liblooped_qwen38` `v0.3.5`):**
> - **Fixed Bonsai `1.76-bit` MTP speculative decoding (`0%` → `71.8%–79.3%` acceptance, `+41%` faster `<think>` decode, `~1.3 GB` less RAM):** Synced with the official `CommunityServe/plugins` catalog (`v0.3.5`, PR #3), letting the host rotate Bonsai's MTP head directly and fixing error-path memory safety. Fits comfortably on `16 GB` & `24 GB` Macs (`12.1–12.6 GB` peak Unified Memory at `16k–32k` context with full MTP ON or `6×` concurrent streams!).
> - **Safe pack re-exports (PR #2):** `export_mlx_serve_pack.py` now never overwrites base model `generation_config.json` through stale symlinks, refuses overlapping `--out` paths, and cleans stale base links (`8/8` regression tests).
> - **`vLLM`, MLX, & CUDA reliability fixes (PR #1):** Atomic two-phase `reload_loop_adapters()`, `TP=1` validation, `T_max` pass-slot clamping, packed 1D `thinking_mask` isolation for `LoopCD-Hidden`, opt-in `loop_guards.py`, plus MIT `LICENSE`.
> - *Installed an earlier release? Re-run the one-line Mac installer below to upgrade in ~5 seconds (`0 GB` re-downloaded).*

![Official 80k Benchmark Scorecard](assets/charts/01_hero_benchmark_comparison.png)

---

## Start Here — For Everyday AI Users (No Coding Needed)

### 1. Run on an Apple Silicon Mac (`24 GB+` RAM)

*(Already use **[MLX-Serve](https://mlxserve.com/)** or Homebrew `mlx-serve` and already downloaded `Qwen 3.8`? Our installer reuses your existing model automatically with **`0 GB` re-downloaded**!)*

- **Fastest (1 line in Terminal — zero macOS security popups):**
  Open **Terminal** (`Cmd + Space` → type `Terminal`) and paste:
  ```bash
  curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen/main/install_mac.sh | bash
  ```
- **Or use the Mac Disk Image (`.dmg`):**
  Download **[`Looped-Qwen3.8-Mac-Installer.dmg`](https://github.com/jasontitus/loopedqwen/releases/latest/download/Looped-Qwen3.8-Mac-Installer.dmg)**, open it, and right-click → **Open** on **`Install Looped Qwen3.8.command`**.

As soon as setup finishes, **your browser automatically opens `http://127.0.0.1:11234` to a local ChatGPT-style chat window!** It also appears automatically inside **[MLX-Serve.app](https://github.com/ddalcu/mlx-serve/releases/latest/download/MLX-Serve.dmg)** as `Looped-Qwen3.8-27B`.

### 2. Connect Claude Code, Cursor, Cline, or Any Chat App

Once running (`http://127.0.0.1:11234` on Mac, or `http://<gpu-ip>:8000` on NVIDIA GPUs):

- **Claude Code / Codex / OpenCode / Aider (1 command on Mac):**
  ```bash
  mlx-serve launch claude     # or: codex, opencode, aider
  ```
- **Cursor / Cline / Roo Code / Continue / ChatBox / OpenWebUI (OpenAI-compatible settings):**
  - **Base URL:** `http://127.0.0.1:11234/v1` *(Mac)* or `http://<gpu-ip>:8000/v1` *(CUDA)*
  - **API Key:** `local`
  - **Model:** `Looped-Qwen3.8-27B` *(Mac)* or `Qwen/Qwen3.8-27B` *(CUDA)*

### 3. Run on a PC or Cloud GPU (`RunPod` / `Vast.ai` / `Lambda` — `48 GB+` NVIDIA GPU)

Open a terminal on your Linux GPU machine or cloud pod and paste **one line** (automatically picks `FP8` on `48 GB` GPUs or `BF16` on `80 GB+` GPUs, `TP=1`):

```bash
curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen/main/install_cuda.sh | bash
```

See **[`docs/USER_GUIDE.md`](docs/USER_GUIDE.md)** for full hardware sizing (`24 GB / 36 GB / 48 GB+`), step-by-step cloud GPU rental instructions, and troubleshooting.

---

## For AI Developers & ML Engineers

### Option A: Pure Python on Apple Silicon (`mlx-lm`, No `mlx-serve` Binary)

```bash
# One-line isolated venv installer:
curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen/main/install_mac.sh | bash -s -- --python

# Or from a local clone (reuses "$HOME/.mlx-serve/models" or HF cache automatically):
pip install -r requirements.txt
python3 scripts/run_mlx.py --prompt "Find all positive integers n such that n^2 + 19n + 89 is a perfect square."
```

### Option B: Existing `vLLM` Environment (2 Commands) or Docker

`vllm-looped-qwen38` (`v0.3.1`) registers via `vllm.general_plugins` and **auto-downloads the `240 MB` `v3.1` adapter** from HuggingFace on first launch (`T=3 + LoopCD-Hidden ω=0.15` by default):

```bash
pip install "git+https://github.com/jasontitus/loopedqwen.git#subdirectory=vllm_looped_qwen38"

# 80 GB+ GPU (BF16) — swap to Qwen/Qwen3.8-27B-FP8 on 48 GB GPUs (currently requires TP=1):
vllm serve Qwen/Qwen3.8-27B \
  --hf-overrides '{"architectures":["LoopedQwen3_5ForCausalLM"]}' \
  --dtype bfloat16 \
  --max-model-len 81920
```

Docker:

```bash
docker build -f docker/vllm_looped/Dockerfile -t looped-qwen38-vllm .
docker run --gpus all --ipc=host -p 8000:8000 \
  -v "$HOME/.cache/huggingface:/workspace/.cache/huggingface" \
  looped-qwen38-vllm
```

### Option C: Build From Source & Run Architectural Tests (No 27B Download Required)

```bash
# Build liblooped_qwen38.dylib from Zig source (auto-fetches mlx-serve-plugin-kit-26.11.4 + Zig 0.17.0)
./plugins/looped_qwen38/build_from_source.sh

# Miniature MLX & PyTorch/vLLM invariant suites (< 50 MB RAM, offline)
python3 tests/test_flash_loop_invariants.py
HF_HUB_OFFLINE=1 python3 tests/test_vllm_flash_plugin.py
```

---

## Official `80k` Uncapped Public Benchmark Scorecard (`v3` / `v3.1` + `LoopCD`)

Evaluated under official `Qwen3.8` sampling (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `max_tokens=80,000`) on EvalScope (`LiveCodeBench v6`, `AIME 2024`, `AIME 2025`, `GPQA Diamond`, `MMLU-Pro`) and greedy `pass@1` on EvalPlus (`HumanEval+`, `MBPP+`, `HumanEvalFix`), alongside unmodified **Base `Inkling-2-Mini` (`3p`)** on `mlx-serve v26.11.4`:

| Public Benchmark | `Qwen3.8-27B` (`T=1`) | Looped Unguided (`T=2` / `T=3`, `ω=0`) | **Looped + `LoopCD-Hidden` / `v3.1` Best** | Base `Inkling-2-Mini` (`3p`) | Token Delta (`T=1 → Looped`) |
|---|---:|---:|---:|---:|---:|
| **LiveCodeBench v6** (`175`, `80k`) | `72.6%` (`31,566` tok) | `73.1%` (`T=2`) / **`78.9%` (`15,117` tok, `T=3`)** | `73.3% →` **`85.0%`** *(`v3.1 T=2`, `n=60` @ `64k`)*;<br>`56.7% →` **`80.0%`** *(`T=3 + LoopCD`, `n=60` @ `24k`)* | **`82.3%`** (`23,205` tok) | **`-52%` to `-58%` tok** (`-35%` vs Ink) |
| **AIME 2024** (`30`, `80k`) | `93.3%` (`20,184` tok) | **`96.7%` (`9,526` tok `T=2` / `11,477` tok `T=3`, `0` caps)** | `83.3% →` **`93.3%` @ `24k`** *(`v3.1 T=2 + LoopCD`, `9,009` tok)* | — | **`-53%` tok** |
| **AIME 2025** (`30`, `80k`) | **`90.0%`** (`19,567` tok)<br>*(`73.3%` @ `24k`)* | `86.7%` (`12,255` tok `v3 T=3`; `9,137` tok `v3.1 T=3`) | `73.3% →` **`90.0%` @ `24k`** *(`v3.1 T=3 + LoopCD`, `9,957` tok)*;<br>`90.0% →` **`93.3%` @ `64k`** *(`v3.1 ckpt_300 T=2`)* | **`96.7%`** (`17,158` tok) | **`-49%` tok** |
| **MMLU-Pro** (`500`, `80k`) | `82.2%` (`4,968` tok) | `80.0%` (`T=2`) / **`83.2%` (`1,580` tok, `T=3`)** | `86.0% →` **`89.3%`** *(`v3 T=3 + LoopCD`, `n=150` @ `24k`, `1,432` tok)* | — | **`-68%` to `-69%` tok** |
| **HumanEvalFix** (`164`, `<think>`) | **`98.8%`** (`2,289` tok) | `93.3%` (`T=2`) / `95.1%` (`254` tok, `T=3`) | **`97.0%` (`159/164`)** *(`v3 T=3 + LoopCD`, `223` tok)*;<br>**`96.3%`** *(`v3 T=2 + LoopCD` & `v3.1 T=4`)* | — | **`-90%` tok** |
| **HumanEval+ (`<think>`)** (`164`, greedy) | `81.7%` (`1,878` tok) | `82.3%` (`T=2`) / **`82.9%` (`640` tok, `T=3`)** | **`82.9%`** (`640` tok) | **`90.2%`** *(med. effort)* | **`-66%` tok** |
| **MBPP+ Direct** (`378`, no-think) | `77.5%` (`108` tok) | **`79.6%` (`93` tok, `T=2`, `+2.1 pp`)** | **`79.6%`** *(`ω=0` on Direct)* | `77.8%` (`395` tok) | **`-14%` vs Base** (`-76%` vs Ink) |
| **HumanEval+ Direct** (`164`, no-think) | `79.9%` (`255` tok) | **`81.7%` (`254` tok, `T=2`, `+1.8 pp`, `0` caps)** | **`81.7%`** *(`ω=0` on Direct)* | **`82.9%`** (`562` tok) | `-0.6%` vs Base (`-55%` vs Ink) |
| **MBPP+ (`<think>`)** (`378`, greedy) | **`83.6%`** (`2,254` tok) | `83.1%` (`810` tok `T=2` / `707` tok `T=3`) | `83.1%` *(ties `24k` Base `83.1%`)* | `81.2%` (`499` tok) | **`-64%` to `-69%` tok** |
| **GPQA Diamond** (`198`, `80k`) | **`86.9%`** (`18,655` tok)<br>*(`80.8%` @ `24k`)* | `80.8%` (`4,740` tok `T=2`) / `82.3%` (`4,940` tok `T=3`) | **Ties `24k` Base `80.8%`** in `3.6×` fewer tok;<br>`Gate-50`: `68% →` **`80%`** *(`T=3 + LoopCD`)* & **`82%`** *(`T=4`)* | `86.6%` *(pub)* (`87.5%` @ `63/72`, `10,409` tok) | **`-73%` tok** |

> **Update (`LoopCD-Hidden` + `v3.1`):** Thanks to [`@beamivalice`](https://github.com/beamivalice) (author of [`sushi`](https://github.com/beamivalice/sushi)) for highlighting Apple's **LoopCD** paper ([`arXiv:2610.02185`](https://arxiv.org/abs/2610.02185)) and adding `LoopCD` support to `mlx-serve` ([`ddalcu/mlx-serve#1348`](https://github.com/ddalcu/mlx-serve/pull/1348)). Adding `LoopCD-Hidden` (`0` extra FLOPs, `0` extra cache) at `T=3` (`ω=0.15, ref="prev"`) lifts `v3.1` **`+3.2 pp` across `314` thinking items (`+15 / -5`)** and is built into both `liblooped_qwen38.dylib` (`mlx-serve`) and `vllm_looped_qwen38` (`vLLM`). See [`docs/V31_AND_LOOPCD_REVIEW.md`](docs/V31_AND_LOOPCD_REVIEW.md).

---

## Optional recovery for capped coding answers

The vLLM coding evaluator can recover a complete Python draft from a thinking trace that reaches its token cap without a final program. It uses the latest fenced draft that compiles and matches the public starter interface or provides a standard-input entry point. The selection requires zero extra model tokens and reads no test results. Explicit final code and natural completions retain the original behavior.

Use a dedicated directory for this experimental mode:

```bash
python scripts/vllm_eval_uncapped.py --mode full-external --passes 3 \
  --ckpt /path/to/ckpt_final.safetensors --cap-tokens 24576 \
  --recover-capped-code --prev-dir '' --out-dir runs/capped-code-recovery
```

The output marks which items used a draft. A marked item still has to pass the existing benchmark grader.

---

## Twice the Core Depth — Half the Surface Tokens

![Token Compression and MTP Speed Parity](assets/charts/02_speed_and_latency_breakthrough.png)

1. **52%–71% Reasoning Token Compression:** Looping middle layers `24..39` (`16` hybrid GatedDeltaNet + Gated Attention blocks) via a `240 MB` (`0.23%` / `62.85M`-parameter) gated workspace adapter shifts iterative refinement into 5120-d latent representations, cutting visible Chain-of-Thought tokens by more than half.
2. **Calibrated BF16 MTP Speculative Decoding:** Calibrating Qwen3.8's native 1-layer BF16 Multi-Token Prediction (`MTP`) head (`model-mtp.safetensors`) achieves **`3.57` accepted draft tokens/round (`4.57` tok/step)** — delivering **`36.7 tok/s`** single-stream at `T=2` vs. **`37.1 tok/s`** at `T=1` on Apple M5 Max (`99%` per-token throughput parity).

![Selective T=3 Depth Scaling & v3.1 Recovery](assets/charts/03_depth_scaling_and_efficiency.png)

![Architecture and Zero-Fork Serving Plugins](assets/charts/04_architecture_and_training_card.png)

---

## To Explore Next (Open Optimizations & Research Directions)

Full implementation recipes and architectural notes live in **[`docs/TO_EXPLORE.md`](docs/TO_EXPLORE.md)** — PRs and benchmarks welcome:

1. **Loop-Aware Mixed-Precision (`4/6/8-bit` Cliff & Core Protection) + Offline `G1–G3` Gauge Folding (`24–32 GB` Macs):** In `LoopedQwen38`, core layers `L24..39` run `3×` per token so 4-bit PTQ error compounds across passes, while `L0`, `L23` (anchor seam), and `L63` (MTP seam) sit on high-sensitivity boundaries. Both `liblooped_qwen38.dylib` and `mlx-lm` *already* resolve `bits`/`group_size` per tensor dynamically — so an offline script keeping `L0/L23/L63/lm_head` in `8-bit`, core `L24..39` in `6-bit`, and remaining layers in `4-bit` (`~17.2 GB` / `~4.65 bpw`), paired with offline `RMSNorm ↔ Linear` (`G1–G2`) and `RoPE q ↔ k` (`G3`) gauge folding + LoRA conjugation, can be tested in ~15 minutes with zero engine or plugin changes.
2. **CUDA-Graph `LoopedQwen3_5MTP` Speculator in `vllm_looped_qwen38`:** Wiring our calibrated `model-mtp.safetensors` (`pre_norm` `L63` hidden state) into `vLLM`'s `--speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'` (with `num_speculative_tokens_per_batch_size` auto-disabling above `BS=8`) for **`2×+` faster single-user (`BS=1..4`) CUDA `tok/s`**.
3. **Adaptive Per-Token / Per-Chunk Depth (`T=2` vs. `T=3 + LoopCD`):** Using latent step norms (`||m_1 - m_0|| / ||m_1||`) to exit boilerplate tokens early while keeping `T=3 + LoopCD` on hard reasoning steps.
4. **Training `Looped Qwen3.8-Flash-Next` (`qwen4_exp` 125B-A6B MoE):** Full MLX + `vLLM` loop infrastructure is already merged and unit-tested ([`docs/QWEN38_FLASH_LOOP_DESIGN.md`](docs/QWEN38_FLASH_LOOP_DESIGN.md)) and ready for Stage 1/2 training runs.

---

## Repository Map

- [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md), [`docs/TO_EXPLORE.md`](docs/TO_EXPLORE.md), & [`CHANGELOG.md`](CHANGELOG.md) — Plain-English AI User Guide, open optimization roadmap, and release changelog
- [`install_mac.sh`](install_mac.sh) & [`scripts/build_mac_dmg.sh`](scripts/build_mac_dmg.sh) — One-command Apple Silicon installer (`mlx-serve` & `--python` modes) and `.dmg` builder
- [`install_cuda.sh`](install_cuda.sh) & [`docker/vllm_looped/Dockerfile`](docker/vllm_looped/Dockerfile) — One-command NVIDIA CUDA (`vLLM`) installer and Docker image
- [`plugins/looped_qwen38/`](plugins/looped_qwen38/README.md) — Standalone zero-fork `mlx-serve v26.11.4+` Zig plugin (`liblooped_qwen38.dylib` `v0.3.1` with `LoopCD-Hidden` + `BF16 MTP`)
- [`vllm_looped_qwen38/`](vllm_looped_qwen38/README.md) — Standalone zero-fork `vLLM` Python plugin (`vllm.general_plugins`) for `Qwen3.8-27B` and `Qwen3.8-Flash-Next`
- [`scripts/export_mlx_serve_pack.py`](scripts/export_mlx_serve_pack.py) & [`scripts/run_mlx.py`](scripts/run_mlx.py) — Zero-copy `mlx-serve` pack exporter and pure-Python `mlx-lm` runner
- [`looped_qwen38.py`](looped_qwen38.py), [`looped_qwen38_flash.py`](looped_qwen38_flash.py), & [`speculative.py`](speculative.py) — MLX `gated_workspace` wrappers (`Qwen3.8-27B` & `Qwen3.8-Flash-Next`), log-space WY GatedDeltaNet chunk scan, and MTP/DFlash2 speculative decoding
- [`train_loop.py`](train_loop.py), [`scripts/train_flash_loop.py`](scripts/train_flash_loop.py), & [`train_drafter.py`](train_drafter.py) — Stage 1 SFT, Stage 2 RLVR, and BF16 MTP drafter training
- [`runs/v3_bugopt/V3_SCORECARD.md`](runs/v3_bugopt/V3_SCORECARD.md) & [`docs/V31_AND_LOOPCD_REVIEW.md`](docs/V31_AND_LOOPCD_REVIEW.md) — Complete `80k` benchmark scorecard and `v3.1 + LoopCD` ablations

## Prefix-only recovery CPU gate

For the frozen five-arm replay of the existing 175-question archive, see
[the prefix recovery gate protocol](docs/PREFIX_RECOVERY_GATE.md). It preserves
the legacy recovery control, adds opt-in prefix-only recovery, and separates
candidate selection from isolated canonical CPU judging. Ordinary evaluator
calls keep their previous defaults; no model execution is required for replay.
