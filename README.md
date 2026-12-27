<div align="center">

<img src="assets/banner.svg" alt="What The LLM" width="100%"/>

<br/>

[![Release](https://img.shields.io/badge/Release-v1.2.0-FF7FA8?style=for-the-badge)](https://github.com/tonydetonyprime/localaifit/releases)
[![Tests](https://img.shields.io/badge/Tests-73%20passed-10B981?style=for-the-badge)](#development)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)](LICENSE)

**Find the local AI models that really fit your PC, then run them with the right settings for your app and your coding agent.**

**[Try it in your browser](https://tonydetonyprime.github.io/localaifit/)** (nothing to install)

[Quick start](#quick-start) • [Tune](#tune-a-model-for-your-app-and-agent) • [Commands](#commands) • [Accuracy](#how-accurate-is-it) • [Dashboard](#web-dashboard) • [Troubleshooting](#troubleshooting)

</div>

---

`wtl` looks at your GPU, RAM and installed AI apps. It then reads the real file sizes and architecture of **any GGUF repository on Hugging Face**, without downloading the model, and answers three questions:

1. **Does it fit?** Which file to download, how many layers go on the GPU, and how long the context can be.
2. **How fast will it be?** An estimate in tokens per second, before you download 20 GB.
3. **Which settings should I use?** Commands and config files for your app and your agent, with a reason for every value.

<div align="center">
  <img src="assets/terminal-hf.svg" alt="wtl hf lists every published file of a Hugging Face model with its size, quality, GPU placement and estimated speed" width="85%"/>
</div>

## Quick start

Install with [uv](https://docs.astral.sh/uv/) (recommended), `pipx` or `pip`:

```powershell
uv tool install git+https://github.com/tonydetonyprime/localaifit.git
```

```powershell
pipx install git+https://github.com/tonydetonyprime/localaifit.git
```

Then ask your first questions:

```powershell
wtl                                      # What should I run on this PC?
wtl hf Qwen/Qwen3.6-35B-A3B              # Which file of this model should I download?
wtl tune qwen3.5-4b --harness opencode   # Which settings for my app and my agent?
wtl run qwen3.5-4b                       # Start it
```

> [!TIP]
> Results use the VRAM that is free **right now**. Add `--total-vram` to plan as if your other apps were closed.

It runs on Windows, Linux and macOS with Python 3.10 or newer. The only dependency is [Rich](https://github.com/Textualize/rich). `wtl` is also installed as `what-the-llm`, `laf` and `local-ai-fit`.

## Tune a model for your app and agent

A model that works in a chat window can fail in a coding agent, usually because the context is too short or the sampling is wrong. `wtl tune` chooses the file, context, KV cache type, GPU/CPU split, batch sizes, sampling and thinking mode **together**, then explains each choice.

<div align="center">
  <img src="assets/terminal-tune.svg" alt="wtl tune shows every LM Studio and OpenCode setting for a model, with the reason for each value" width="85%"/>
</div>

The output ends with the commands that start the model and the configuration of your agent, ready to paste. Add `--out` to write them to a folder:

```powershell
wtl tune Qwen/Qwen3.6-35B-A3B --app lmstudio --harness opencode --out ./my-setup
```

<table>
<tr><th align="left">Apps (<code>--app</code>)</th><th align="left">What you get</th></tr>
<tr><td><code>llama.cpp</code></td><td>Full <code>llama-server</code> command and start scripts</td></tr>
<tr><td><code>ollama</code></td><td><code>Modelfile</code>, server environment variables and commands</td></tr>
<tr><td><code>lmstudio</code></td><td><code>lms</code> commands and the values to set in the load panel</td></tr>
<tr><td><code>koboldcpp</code>, <code>unsloth-studio</code></td><td>Start command and settings</td></tr>
<tr><td><code>jan</code>, <code>atomic-chat</code></td><td>Values to set in the app</td></tr>
</table>

| Harness (`--harness`) | Minimum context | What you get |
| :--- | :---: | :--- |
| `opencode`, `herdr` | 64k | `opencode.json` |
| `claude-code` | 64k | Environment variables and launch command |
| `codex` | 64k | A separate Codex profile (`codex --profile wtl-local`) |
| `goose` | 32k | Environment variables |
| `cline` (and Roo Code) | 32k | Values for the settings page |
| `aider` | 16k | Model settings and metadata files |
| `continue` | 8k | `config.yaml` |
| `open-webui` | 8k | Environment variables |
| `anythingllm`, `cherry-studio`, `lmstudio-chat`, `sillytavern` | 8k | Values for the settings page |

If you leave out `--app`, `wtl` picks the best one installed on your PC.

## Use any model

Commands that take a model accept all of these:

| You type | Example |
| :--- | :--- |
| A catalog name | `qwen3.5-4b` |
| A Hugging Face repository | `unsloth/Qwen3.5-4B-GGUF` |
| A repository and a file format | `unsloth/Qwen3.5-4B-GGUF:UD-Q4_K_XL` |
| A Hugging Face link | `https://huggingface.co/unsloth/Qwen3.5-4B-GGUF` |
| An original repository without GGUF | `Qwen/Qwen3.6-35B-A3B` (finds its most trusted conversion) |
| A file on your disk | `./models/my-model-Q4_K_M.gguf` |

For gated models, accept the license on the model page and set the `HF_TOKEN` environment variable.

## Commands

**Choose a model**

| Command | What it does |
| :--- | :--- |
| `wtl` | Shows your hardware and the best models for it |
| `wtl hf <repo or text>` | Checks every file of a Hugging Face repository, or searches by text |
| `wtl research "gemma 4"` | Finds models by name and tells you whether they fit |
| `wtl check <model>` | Gives the full memory and speed breakdown of one model |
| `wtl compare <model>` | Compares every file with every KV cache type |
| `wtl vs <model> <model>` | Compares two models on your hardware |
| `wtl media` | Sizes image, video, speech and embedding models |

**Set it up and run it**

| Command | What it does |
| :--- | :--- |
| `wtl tune <model>` | Gives every setting for your app and harness |
| `wtl run <model>` | Starts the model in an installed app (`--dry-run` only shows the command) |
| `wtl export <model>` | Writes start scripts for llama.cpp, Ollama and LM Studio |
| `wtl apps` / `wtl harness` | Recommends apps and agents, and saves your choice |
| `wtl bench --gguf <file> --calibrate` | Measures real speed and corrects future estimates |

**Maintain**

| Command | What it does |
| :--- | :--- |
| `wtl doctor` | Finds common problems: GPU access, RAM speed, disk space, PATH |
| `wtl web` | Opens the dashboard in your browser |
| `wtl sync` | Updates the model list |
| `wtl add-model` / `wtl remove-model` | Manages your own catalog entries |
| `wtl config` | Shows or changes the defaults |

<details>
<summary><b>Options worth knowing</b></summary>

<br/>

| Option | Effect |
| :--- | :--- |
| `--total-vram`, `--total-ram` | Plan with all memory available, as if other apps were closed |
| `--ctx 32768` | Force a context size |
| `--quant UD-Q4_K_XL` | Force a published file format |
| `--kv q8_0` | Force the KV cache type (`f16`, `q8_0`, `q4_0`) |
| `--priority speed` | Favor `speed`, `quality`, `context` or `balanced` |
| `--thinking off` | Turn reasoning on or off (`wtl tune`) |
| `--offline` | Use cached Hugging Face data only |
| `--json` | Print one JSON document and nothing else, errors included (every command except `wtl web`) |

You can also test a PC you do not own yet:

```powershell
wtl hf Qwen/Qwen3.6-35B-A3B --gpu-name "RTX 4070" --gpu-vram 12 --ram 32
```

Run `wtl <command> --help` for the full list.

</details>

## How accurate is it?

| Value | Source |
| :--- | :--- |
| File sizes, layers, context limit, KV cache layout | **Read** from the published files and their GGUF header |
| Sampling settings | **Published** by the model authors when available, otherwise generic defaults |
| Compute buffers and runtime overhead | **Estimated** |
| Tokens per second | **Estimated** from memory bandwidth |

Speed is the least certain number. It depends on drivers, app version and background load. If it matters to you, measure it once: `--calibrate` then corrects every later estimate.

```powershell
wtl bench --gguf ./models/my-model-Q4_K_M.gguf --calibrate
wtl bench --ollama qwen3:4b --calibrate
```

Models without any GGUF file, and gated models you have no access to, rely on estimates for their architecture too.

## Web dashboard

The dashboard is also online at **[tonydetonyprime.github.io/localaifit](https://tonydetonyprime.github.io/localaifit/)**. The same Python engine runs inside the page, with no server. A browser only reveals the name of your graphics card and the number of processor threads, so check your video memory and RAM under *My PC*. For an exact scan and measured speeds, run `wtl` on your computer.

```powershell
wtl web
```

<div align="center">
  <img src="assets/dashboard.png" alt="The What The LLM dashboard: a tab bar, the speed, video memory and context of the best model, and the list of models that fit" width="80%"/>
</div>

The dashboard runs locally at `http://127.0.0.1:8765` and has five tabs: **Models** (what fits your PC), **Tune** (the settings of `wtl tune` for your app and agent), **Search** (any Hugging Face repository, like `wtl hf`), **Compare**, and **My PC** (your hardware, or another PC you want to simulate).

## Privacy and network

There is no account and no telemetry. `wtl` contacts Hugging Face to read model data, and GitHub to download the daily [model list](registry/models.json), which is built from Hugging Face, OpenRouter and Ollama. Results are cached for 24 hours, and an old cache is used when you are offline.

The online dashboard loads Python (Pyodide) from the jsDelivr CDN and makes the same requests to Hugging Face and GitHub from your browser. What you type under *My PC* stays in your browser.

To stop the automatic update:

```powershell
wtl config set auto_sync_hf false
```

Settings are stored in `%APPDATA%\local-ai-fit` on Windows and `~/.config/local-ai-fit` on Linux and macOS.

## Troubleshooting

<details>
<summary><b><code>wtl</code> is not recognized after the installation</b></summary>

<br/>

Run `uv tool update-shell`, then open a new terminal.

</details>

<details>
<summary><b>The model runs much slower than estimated</b></summary>

<br/>

Run `wtl doctor`. Two common causes are a `llama-server` build that cannot see the GPU (install a CUDA or Vulkan build) and RAM running below its rated speed (enable XMP or DOCP in the BIOS). Also check that other apps are not using your VRAM.

</details>

<details>
<summary><b>A model that should fit is shown as too large</b></summary>

<br/>

Other apps are probably using memory. Try again with `--total-vram --total-ram`.

</details>

<details>
<summary><b>The agent forgets its instructions or stops calling tools</b></summary>

<br/>

The context is probably too short. Coding agents need 32k to 64k tokens, and many apps start with much less. Use the values from `wtl tune <model> --harness <agent>`.

</details>

<details>
<summary><b>LM Studio does not find the model</b></summary>

<br/>

Copy its exact key from `lms ls` and use it in the `lms load` command.

</details>

## How the numbers are computed

<details>
<summary><b>Formulas and references</b></summary>

<br/>

**Memory** = weights + KV cache + vision or audio encoder + compute buffer + runtime overhead

**KV cache**, when the GGUF header does not give the exact layout of each layer:

- MHA, GQA, MQA: `2 × layers × kv_heads × head_dim × context × slots × bytes`
- MLA (DeepSeek): `layers × (kv_lora_rank + rope_head_dim) × context × slots × bytes`
- Sliding window (Gemma): local layers stop growing at the window size
- Hybrid models (Qwen3.5, Qwen4, Nemotron): only attention layers grow with the context

**Mixture of experts**: when a model does not fit in VRAM, its experts can stay in RAM (`--n-cpu-moe`) while everything else runs on the GPU. This is used when it is faster than splitting whole layers.

**Speed**: decoding is limited by memory bandwidth, so the estimate divides the usable bandwidth by the bytes read per token. With several GPUs, bandwidth is weighted by the share of VRAM each one holds.

**References**

- Google DeepMind, [*How to Scale Your Model*](https://jax-ml.github.io/scaling-book/inference/)
- [*LLM Inference Handbook*](https://handbook.modular.com/)
- NVIDIA, [*Mastering LLM Techniques: Inference Optimization*](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/)
- [*A Survey on Efficient Inference for Large Language Models*](https://arxiv.org/abs/2404.14294)
- [llama.cpp](https://github.com/ggml-org/llama.cpp) documentation and source code

</details>

## Development

```powershell
git clone https://github.com/tonydetonyprime/localaifit.git
cd localaifit
uv run --with pytest pytest
```

The 73 tests run offline. The core uses only the Python standard library plus Rich, so please keep new code free of extra dependencies.

Bug reports and ideas are welcome in the [issues](https://github.com/tonydetonyprime/localaifit/issues). For a wrong estimate, include the output of `wtl check <model> --json` and the speed you measured. Remove personal folder names from the paths first.

## License

[MIT](LICENSE). Built with a sakura soul 🌸
