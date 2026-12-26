<div align="center">

<img src="assets/banner.svg" alt="What The LLM Banner" width="100%"/>

<br/>

[![Release](https://img.shields.io/badge/Release-v1.0.0-FF7FA8?style=for-the-badge)](https://github.com/tonydetonyprime/localaifit)
[![Tests](https://img.shields.io/badge/Tests-23%20passed-10B981?style=for-the-badge)](#-development--tests)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)](LICENSE)
[![Auto Registry](https://img.shields.io/badge/Registry-Daily%20Auto--Sync-FFD21E?style=for-the-badge)](#-live-multi-source-registry)

**Find out exactly which local LLMs, image, video, audio & embedding models fit your PC — tune every parameter, pick the best app & AI harness, and launch in one command.**

[Install](#-install-in-one-command) • [Dashboard](#-interactive-web-dashboard) • [Commands](#-commands) • [Auto Registry](#-live-multi-source-registry) • [Apps & Harnesses](#-apps--ai-harnesses) • [Math](#-physics-under-the-hood)

</div>

---

## Why What The LLM (`wtl` / `laf`)?

Most local AI calculators only look at the `.gguf` file size and ignore what actually makes models crash or crawl:
- **KV cache growth** at long context lengths (`8k` → `1M`)
- **Real empirical bits-per-weight (`bpw`)** (`Q4_K_M` ≈ `4.89 bpw`, not `4.0`)
- **Vision/audio projector overhead (`mmproj`)** for multimodal models (`Gemma 4`, `Qwen3.5`, `Muse Glimmer`)
- **Actual free VRAM** (or total VRAM with `--total-vram`) and **memory bandwidth** (`tokens/sec` roofline)
- Modern architectures: **MoE**, **MLA** (`DeepSeek`), **sliding window** (`Gemma 4`), **hybrid linear DeltaNet** (`Qwen3.5`/`Qwen4`), and **asymmetric multi-GPU `--tensor-split`**

---

## Install in one command

```powershell
# Recommended (uv)
uv tool install --force --refresh git+https://github.com/tonydetonyprime/localaifit.git

# Or with pipx / pip
pipx install git+https://github.com/tonydetonyprime/localaifit.git
pip install git+https://github.com/tonydetonyprime/localaifit.git
```

> CLI aliases: **`wtl`**, **`what-the-llm`**, **`laf`**, and **`local-ai-fit`**.  
> If `wtl` isn't found on Windows right after installing with `uv`, run `uv tool update-shell` and open a new terminal.

---

## Interactive Web Dashboard

<div align="center">
  <img src="assets/web-preview.svg" alt="What The LLM Web Dashboard Preview" width="100%"/>
</div>

Zero extra dependencies — launches on Python's stdlib HTTP server:

```powershell
wtl web                     # Opens http://127.0.0.1:8765
wtl web --port 9000         # Custom port
```

Features: live hardware cards (CUDA / ROCm / XPU / Metal / Vulkan), simulator presets, **Check Compatibility** search bar (local + live HF), 4 curated proposals, stacked VRAM bar (including **`MMProj`**), interactive **Quant × KV Cache heatmap**, **side-by-side A vs B compare**, **Image/Video/Audio/Embedding sizer**, **Recommended Launcher Apps**, and one-click copy tabs for **`llama.cpp`**, **`Ollama`**, **`LM Studio`**, and your **AI Harness**.

---

## Preview (2026 Models on GTX 1660 6 GB)

```text
$ wtl recommend --total-vram --limit 5

┌───────────────────── What The LLM v1.0.0 • Windows 11 ──────────────────────┐
│ GPU 0   NVIDIA GeForce GTX 1660 — 4.22 / 6.00 GiB free (192 GB/s, FA ON)    │
│ RAM     16.0 / 31.9 GiB free (DDR4, 2133 MT/s, ~34.1 GB/s)                  │
│ Apps    LM Studio • Atomic Chat • Unsloth Studio • Herdr                    │
└─────────────────────────────────────────────────────────────────────────────┘
  1. Qwen3.5 4B            Q4_K_M  16k/q8_0  32/32 GPU  40.6 tok/s  100% GPU
  2. Nemotron Dory 2.0 4B  Q4_K_M  16k/q8_0  32/32 GPU  41.7 tok/s  100% GPU
  3. Gemma 4 E2B           Q4_K_M  16k/q8_0  35/35 GPU  39.8 tok/s  100% GPU
```

---

## Commands

| Command | Description |
| :--- | :--- |
| `wtl` | Sakura hardware dashboard + 4 proposals + ranked models with speed bars |
| `wtl web` | Launch the interactive Sakura Web UI (`http://127.0.0.1:8765`) |
| `wtl research "gemma 4"` | Type **any** model name (local + live HF) → instant fit verdict, max GPU ctx & sampling |
| `wtl run qwen3.5-4b` | Launch directly via installed runner (`--dry-run` to preview command) |
| `wtl vs qwen3.5-4b gemma4-e2b` | Compare two models side-by-side on your hardware |
| `wtl media --category image` | Size **FLUX**, **SDXL**, **SD 3.5**, **Wan 2.2**, **Whisper**, **Kokoro TTS**, **Embeddings** |
| `wtl apps` | Recommend apps (**LM Studio**, **Atomic Chat**, **Ollama**, **Unsloth Studio**, **Jan**, **Herdr**...) |
| `wtl harness` | Recommend or select your AI harness (**OpenCode**, **Aider**, **Cline**, **Open WebUI**, **Herdr**...) |
| `wtl check qwen3.5-4b --total-vram` | Full breakdown + sampling (`temp`/`top_p`/`top_k`/`min_p`) + 3 engine configs |
| `wtl export qwen3.5-4b` | Export ready-to-run `.ps1`, `.sh`, `Modelfile`, and LM Studio checklist |
| `wtl compare qwen3.5-4b` | Quantization × KV Cache matrix |
| `wtl inspect-gguf .\model.gguf` | Pure-Python binary `.gguf` header reader |
| `wtl sync [--live]` | Pull daily multi-source registry (`--live` hits HF API directly) |
| `wtl search-hf "qwen4" [--add]` | Search live on Hugging Face Hub |
| `wtl bench --ollama qwen3:4b --calibrate` | Real benchmark + save rolling speed calibration |
| `wtl config show / set / reset` | Persistent config (`%APPDATA%\local-ai-fit\config.json`) |
| `wtl doctor` | Full diagnostic (PATH, GPU, XMP RAM check, disk, apps, registry cache) |

---

## Live Multi-Source Registry

- **`.github/workflows/update-catalog.yml`** runs automatically every day (`06:00 UTC`) via `scripts/update_registry.py`, merging **Hugging Face Hub**, **OpenRouter**, and **Ollama Library**.
- **`wtl` & `wtl web` auto-fetch [`registry/models.json`](registry/models.json) every 24h** (`auto_sync_hf=true`, silent offline fallback).
- Optional Discord notification: add `DISCORD_WEBHOOK_URL` in GitHub *Settings → Secrets and variables → Actions*.

---

## Apps & AI Harnesses

- **Launcher Apps (`wtl apps`)**: `lmstudio`, `atomic-chat`, `ollama`, `llama.cpp`, `unsloth-studio`, `jan`, `koboldcpp`, `msty`, `vllm`, `herdr` *(agent orchestrator)*
- **AI Harnesses (`wtl harness`)**: `opencode`, `aider`, `cline`, `continue`, `open-webui`, `anythingllm`, `lmstudio-chat`, `goose`, `cherry-studio`, `sillytavern`, `herdr`

---

## Physics Under the Hood

<details>
<summary><b>Formulas & official engineering references</b></summary>

- **Memory**: `Weights (empirical bpw) + KV Cache + MMProj (vision/audio) + Compute Buffer + Runtime Overhead`
- **KV Cache**:
  - MHA/GQA/MQA: `2 × n_layers × n_kv_heads × head_dim × ctx × n_parallel × b_kv`
  - MLA (`DeepSeek`): `n_layers × (kv_lora_rank + qk_rope_head_dim) × ctx × n_parallel × b_kv`
  - Sliding-window (`Gemma 4`): local layers capped at `sliding_window`
  - Hybrid linear DeltaNet (`Qwen3.5`/`Qwen4`): only `n_kv_layers` grow with context
- **Multi-GPU**: harmonic VRAM-weighted effective bandwidth + `--tensor-split` hint
- **References**: Google DeepMind [*How to Scale Your Model*](https://jax-ml.github.io/scaling-book/inference/), Modular/BentoML [*LLM Inference Handbook*](https://handbook.modular.com/), NVIDIA [*Mastering LLM Techniques*](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/), [*arXiv:2404.14294*](https://arxiv.org/pdf/2404.14294), EleutherAI *Transformer Math 101*, Kipply *Transformer Inference Arithmetic*, `llama.cpp` official docs.

</details>

---

## Development & Tests

```powershell
git clone https://github.com/tonydetonyprime/localaifit.git
cd localaifit
uv run --with pytest pytest -v
```

```text
23 passed
```

Licensed under the [MIT License](LICENSE). Built with a sakura soul 🌸.
