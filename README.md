<div align="center">

<img src="assets/banner.svg" alt="What The LLM Banner" width="100%"/>

<br/>

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)](https://github.com/tonydetonyprime/localaifit)
[![Runtimes](https://img.shields.io/badge/Runtimes-llama.cpp%20%7C%20Ollama%20%7C%20LM%20Studio-8B5CF6?style=for-the-badge)](#-commands)
[![Harnesses](https://img.shields.io/badge/Harnesses-10%20Supported-FF7FA8?style=for-the-badge)](#-ai-harness-picker)
[![Tests](https://img.shields.io/badge/Tests-21%20passed-10B981?style=for-the-badge)](#-development--tests)
[![Web UI](https://img.shields.io/badge/Web%20UI-wtl%20web-FF7FA8?style=for-the-badge)](#-interactive-web-dashboard)
[![Auto Registry](https://img.shields.io/badge/Registry-Daily%20Auto--Sync-FFD21E?style=for-the-badge)](#-live-multi-source-registry)

**Find out exactly which local LLMs fit your hardware, tune them for maximum speed, and pair them with the right AI harness — in one command.**

[Install](#-install-in-one-command) • [Preview](#-preview) • [Commands](#-commands) • [AI Harnesses](#-ai-harness-picker) • [Customize](#-customization) • [Simulate](#-simulate-any-pc) • [Math](#-physics-under-the-hood)

</div>

---

## Why What The LLM (`wtl` / `laf`)?

Most local AI calculators only look at the `.gguf` file size and ignore what actually makes models crash or crawl:
- **KV cache growth** at long context lengths (`8k`, `16k`, `32k`+)
- **Real empirical bits-per-weight (`bpw`)** of GGUF quants (`Q4_K_M` is ~`4.89 bpw`, not `4.0`)
- **VRAM already occupied** by Windows, browsers, or games
- **Memory bandwidth** — the real bottleneck for `tokens/sec`
- Modern architectures: **MoE** (`Qwen3-30B-A3B`), **MLA** (`DeepSeek-R1`), and **hybrid sliding-window attention** (`Gemma 3`)

**What The LLM** scans your machine, computes realistic VRAM/RAM/TPS numbers, generates copy-paste configs for **`llama.cpp`**, **`Ollama`**, and **`LM Studio`**, and recommends the best **AI harness** (or lets you pick your own).

---

## Install in one command

### Using `uv` *(recommended)*
```powershell
uv tool install git+https://github.com/tonydetonyprime/localaifit.git
```

### Using `pipx` or `pip`
```powershell
pipx install git+https://github.com/tonydetonyprime/localaifit.git
# or
pip install git+https://github.com/tonydetonyprime/localaifit.git
```

### From a local clone
```powershell
# Windows (PowerShell)
powershell -ExecutionPolicy Bypass -File .\install.ps1

# Linux / macOS
bash ./install.sh
```

> Installed CLI aliases: **`wtl`**, **`what-the-llm`**, **`laf`**, and **`local-ai-fit`** (all invoke the same tool).  
> If `wtl` / `laf` isn't found right away on Windows with `uv`, run `uv tool update-shell` and reopen your terminal.

---

## Preview

```text
$ wtl recommend --total-vram --limit 5

                               Detected Hardware
┌────────────────────┬─────────────────────────────────────────────────────────┐
│ CPU                │ AMD Ryzen 7 5700X (8 phys. cores / 16 threads, AVX2)    │
│ RAM                │ 16.9 GiB free / 31.9 GiB total (DDR4, 2133 MT/s)        │
│ GPU 0              │ NVIDIA GeForce GTX 1660 — 6.00 GiB (192 GB/s, CUDA 7.5) │
│ Installed runtimes │ lmstudio (lms)                                          │
└────────────────────┴─────────────────────────────────────────────────────────┘
                    Best Local LLMs (budget: total VRAM)
┌──────────────────────┬────────┬─────────┬───────┬──────┬──────┬──────────┬───┐
│ Model                │ Quant  │ Ctx/KV  │  GPU  │ VRAM │  t/s │   Mode   │ ★ │
├──────────────────────┼────────┼─────────┼───────┼──────┼──────┼──────────┼───┤
│ Qwen3 4B             │ Q4_K_M │ 8k/q8_0 │ 36/36 │ 3.7G │ 42.0 │ 100% GPU │81 │
│ Gemma 3 4B           │ Q4_K_M │ 8k/q8_0 │ 34/34 │ 3.5G │ 42.0 │ 100% GPU │80 │
│ Qwen2.5-Coder 3B     │ Q4_K_M │ 8k/q8_0 │ 36/36 │ 2.7G │ 57.6 │ 100% GPU │78 │
│ Qwen2.5-Coder 7B     │ Q3_K_L │ 8k/q8_0 │ 28/28 │ 4.5G │ 28.3 │ 100% GPU │78 │
│ DeepSeek-R1 7B       │ Q3_K_L │ 8k/q8_0 │ 28/28 │ 4.5G │ 28.3 │ 100% GPU │77 │
└──────────────────────┴────────┴─────────┴───────┴──────┴──────┴──────────┴───┘
```

<div align="center">
  <img src="assets/sakura-logo.svg" alt="What The LLM Sakura Logo" width="110"/>
</div>

---

## Commands

| Command | Description |
| :--- | :--- |
| `wtl` | Sakura hardware panel + 4 smart proposals + ranked models with speed bars |
| `wtl web` | Launch the interactive **Sakura Web Dashboard** (`http://127.0.0.1:8765`) |
| `wtl scan` | Inspect GPU, free/total VRAM, RAM bandwidth, CPU/AVX, disk, and runtimes |
| `wtl doctor` | Full health check (`PATH`, GPU, disk space, **RAM XMP hint**, calibration) |
| `wtl recommend --use-case coding` | Filter by use case (`coding`, `reasoning`, `general`, `vision`, `fast`) |
| `wtl recommend --priority speed` | Tune ranking (`balanced`, `quality`, `speed`, `context`) |
| `wtl check qwen3-4b --total-vram` | Full breakdown + **llama.cpp**, **Ollama**, **LM Studio** + **harness** |
| `wtl export qwen3-4b --total-vram` | Export ready-to-run `.ps1`, `.sh`, `Modelfile`, and LM Studio checklist |
| `wtl compare qwen3-4b --total-vram` | Side-by-side matrix across quants and KV cache formats |
| `wtl inspect-gguf .\model.gguf` | Pure-Python binary `.gguf` header reader + exact sizing |
| `wtl apps` | Recommend launcher apps matched to your PC (**LM Studio**, **Atomic Chat**, **Ollama**, **Unsloth Studio**, **Jan**, **Herdr**...) |
| `wtl harness` | Recommend the best AI harness for your PC and engine |
| `wtl bench --ollama qwen3:4b --calibrate` | Run a real benchmark and calibrate future TPS estimates |
| `wtl bench --gguf .\model.gguf --calibrate` | Benchmark via `llama-bench` and update calibration |
| `wtl research "gemma 4 12b"` | Type **any** model name (local + live HF) → instant fit verdict, max GPU ctx & sampling |
| `wtl sync` | Pull the latest trending GGUF LLMs live from **Hugging Face Hub** |
| `wtl search-hf "gemma-4"` | Search any GGUF model on Hugging Face (add `--add` to save it) |
| `wtl models` | List built-in 2026 models, HF-synced cache, and custom models |
| `wtl recommend --json` | Clean JSON output ready for scripts or the upcoming Web UI |

---

## Interactive Web Dashboard

Zero extra dependencies — runs directly on Python's stdlib HTTP server:

```powershell
wtl web                     # Opens http://127.0.0.1:8765 automatically
wtl web --port 9000         # Custom port
```

Includes:
- Live GPU/VRAM/RAM/CPU/disk cards with bandwidth & XMP/storage warnings
- Hardware simulator presets (`RTX 3060`, `RTX 4060 Ti`, `RTX 3090`, `RTX 4090`, `RTX 5090`, `M4 Pro`, `CPU Only`) & custom sliders
- **4 curated proposal cards**: *Best Overall*, *Fastest Response*, *Best for Coding*, *Max Context*
- Stacked **VRAM allocation bar** (`Weights | KV Cache | Compute | Overhead | Free`)
- Interactive **Quant × KV Cache heatmap matrix** (click any cell to inspect & copy its exact command)
- One-click copy tabs for **`llama.cpp`**, **`Ollama`**, **`LM Studio`**, and your chosen **AI Harness** + JSON report export

---

## Live Multi-Source Registry

**What The LLM** stays automatically up to date every day — zero reinstall required:
- A **GitHub Actions workflow** (`.github/workflows/update-catalog.yml`) runs daily at `06:00 UTC` via `scripts/update_registry.py`, combining:
  1. **Hugging Face Hub** (trending + trusted labs + public `config.json` architectures)
  2. **OpenRouter API** (open-weight release dates & context windows)
  3. **Ollama Library** (exact official `ollama run` tags)
- It validates against `pytest` and commits [`registry/models.json`](registry/models.json) right back into this repo.
- **`wtl` and `wtl web` auto-fetch that lightweight JSON once every 24h** (`auto_sync_hf=true` by default, with silent offline fallback).

```powershell
wtl sync                                  # Pull daily multi-source registry (HF + OpenRouter + Ollama)
wtl sync --live                           # Query Hugging Face Hub API directly right now
wtl search-hf "qwen4"                     # Search live on Hugging Face
wtl search-hf "gemma-4" --add             # Save matching models into your catalog
wtl config set auto_sync_hf false         # Optional: disable daily auto-fetch
```

- Automatically extracts real `gguf.total`, `context_length`, and fetches public `config.json` (detecting MoE experts, MLA, sliding windows, and hybrid linear DeltaNet `layer_types`).
- Filters out bogus/partial shards (`mmproj`, LoRAs) and noisy duplicate forks.
- Safe offline fallback when disconnected; also available as the **Sync Hugging Face** button in `wtl web`.

---

## AI Harness Picker

An **AI harness** is the coding agent or chat workspace sitting on top of your local runtime (`llama.cpp`, `Ollama`, or `LM Studio`). `wtl` recommends the best ones for your hardware — or lets you lock in your favorite.

**Supported launcher apps:** `lmstudio` • `atomic-chat` • `ollama` • `llama.cpp` • `unsloth-studio` • `jan` • `koboldcpp` • `msty` • `vllm` • `herdr` *(agent orchestrator)*

```powershell
wtl apps                                  # Rank best apps for your exact GPU/RAM
wtl apps setup atomic-chat                # Show API port, strengths, install & fit note
wtl apps use lmstudio                     # Save your preferred default launcher
```

**Supported harnesses:** `opencode` • `aider` • `cline` • `continue` • `open-webui` • `anythingllm` • `lmstudio-chat` • `goose` • `cherry-studio` • `sillytavern` • `herdr`

```powershell
# Auto-recommend based on your hardware, use case, and installed runtime
wtl harness recommend --use-case coding

# List all supported harnesses
wtl harness list

# Get exact install + endpoint setup for a specific harness & model
wtl harness setup aider --model qwen3-4b --engine llama.cpp

# Save your preferred harness persistently
wtl harness use opencode

# Override per run
wtl check qwen3-4b --harness open-webui
```

---

## Customization

Preferences persist in `%APPDATA%\local-ai-fit\config.json` (Windows) or `~/.config/local-ai-fit/config.json` (Linux/macOS).

```powershell
wtl config show                         # Inspect active config
wtl config set default_engine ollama    # all | llama.cpp | ollama | lmstudio
wtl config set default_harness opencode # auto | opencode | aider | open-webui | ...
wtl config set vram_reserve_gib 0.5     # Keep 0.5 GiB GPU headroom free
wtl config set ram_reserve_gib 3.0      # Keep 3.0 GiB OS headroom free
wtl config set n_parallel 2             # Concurrent slots (scales KV cache)
wtl config set disk_path D:\            # Check free space on another drive
wtl config reset                        # Reset defaults
```

### Add custom models
```powershell
# Import exact metadata straight from a local .gguf file
wtl add-model --from-gguf .\my-model.gguf --id my-llm --ollama-tag my-llm:latest

# Or define manually
wtl add-model my-llm --params 12 --layers 40 --kv-heads 8 --use-case coding,general

wtl remove-model my-llm
```

---

## Simulate any PC

Check what fits on a friend's PC or preview a GPU upgrade without touching the hardware:

```powershell
wtl recommend --gpu-name "RTX 3090" --gpu-vram 24 --ram 64
wtl check qwen3-32b --gpu-name "RTX 4070 Ti Super" --gpu-vram 16
wtl recommend --cpu-only --ram 32
```

---

## Physics Under the Hood

<details>
<summary><b>Click to expand formulas & official engineering references</b></summary>

### 1. Memory Sizing
```text
Total VRAM = GGUF Weights + KV Cache + Activation Buffer + Runtime Overhead
```
- **Weights**: `params × empirical_bpw / 8 + metadata` (`Q4_K_M` = `4.89`, `Q5_K_M` = `5.70`, `Q6_K` = `6.56`, `Q8_0` = `8.50`, `IQ4_XS` = `4.46`, `IQ3_XXS` = `3.06`).
- **KV Cache**:
  - **MHA / GQA / MQA**: `2 × n_layers × n_kv_heads × head_dim × ctx × n_parallel × b_kv`
  - **MLA (DeepSeek-V3 / R1)**: `n_layers × (kv_lora_rank + qk_rope_head_dim) × ctx × n_parallel × b_kv`
  - **Hybrid sliding-window (Gemma 3)**: local layers capped at `sliding_window`.
  - **Bytes per scalar element**: `f16` = `2.0 B`, `q8_0` = `34/32 B`, `q4_0` = `18/32 B`.
- **Hybrid GPU + CPU offload**: layer-by-layer placement (`-ngl`) accounting for Flash Attention, compute scratchpad, and fragmentation overhead.

### 2. Roofline Speed Estimate
- **Decode** is memory-bandwidth bound:
  `TPS ≈ effective_bandwidth_GBps / (active_weights_GB + kv_read_GB)`
- **MoE models** stream only active parameters per token.
- **Hybrid offload** adds system DDR bandwidth + PCIe transfer/barrier latency.
- **`wtl bench --calibrate`** saves a rolling multiplier measured on *your* actual machine.

### 3. Official References
- Google DeepMind — [*How to Scale Your Model*](https://jax-ml.github.io/scaling-book/inference/)
- Modular & BentoML — [*LLM Inference Handbook*](https://handbook.modular.com/)
- NVIDIA Technical Blog — [*Mastering LLM Techniques: Inference Optimization*](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/)
- Tsinghua / Infinigence-AI — [*A Survey on Efficient Inference for LLMs*](https://arxiv.org/pdf/2404.14294)
- EleutherAI — *Transformer Math 101* & Kipply — *Transformer Inference Arithmetic*
- `llama.cpp` official docs (GGUF, K-quants, Flash Attention, KV cache quantization)

</details>

---

## Roadmap

- [x] Cross-platform hardware scanner (NVIDIA, Apple Silicon, AMD/Intel fallback, DDR speed, AVX2/512)
- [x] Realistic GGUF / KV cache (`GQA`, `MLA`, sliding window) / MoE / hybrid offload math
- [x] Full config generation & script export for **`llama.cpp`**, **`Ollama`**, and **`LM Studio`**
- [x] **AI Harness recommender & selector** (`OpenCode`, `Aider`, `Cline`, `Continue`, `Open WebUI`, `Herdr`, etc.)
- [x] **Local AI App & Orchestrator recommender (`wtl apps`)** — `LM Studio`, `Atomic Chat`, `Unsloth Studio`, `Jan`, `KoboldCpp`, `Msty`, `vLLM`, `Herdr`
- [x] Pure-Python `.gguf` binary header reader (`inspect-gguf`)
- [x] Persistent config, custom models, hardware simulation & real benchmark calibration
- [x] Sakura SVG logo & banner branding
- [x] **Local Sakura Web UI (`wtl web`)** — zero extra dependencies, heatmap, VRAM stack bar & REST API
- [x] **Live Hugging Face Hub sync (`wtl sync` / `wtl search-hf`)** + verified 2026 catalog (`Gemma 4`, `Qwen3.5`, `Qwen4`, `gpt-oss`)

---

## Development & Tests

```powershell
git clone https://github.com/tonydetonyprime/localaifit.git
cd localaifit
uv run --with pytest pytest -v
```

```text
21 passed
```

<div align="center">

Built with a sakura soul 🌸 for fast, zero-guesswork local AI.  
If **What The LLM** saved you from an OOM crash, drop a ⭐!

</div>
