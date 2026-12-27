<div align="center">

<img src="https://raw.githubusercontent.com/tonydetonyprime/What-The-LLM/main/assets/banner.svg" alt="What The LLM" width="100%"/>

<br/>

[![Release](https://img.shields.io/badge/Release-v1.3.0-FF7FA8?style=for-the-badge)](https://github.com/tonydetonyprime/What-The-LLM/releases)
[![Tests](https://img.shields.io/badge/Tests-299%20passed-10B981?style=for-the-badge)](#development)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)](https://github.com/tonydetonyprime/What-The-LLM/blob/main/LICENSE)

**Find the local AI model that is best at your work, on your PC. Check the ones you already have. Run them with the right settings.**

**[Try it in your browser](https://tonydetonyprime.github.io/What-The-LLM/)** (nothing to install)

[Quick start](#quick-start) • [Best for your work](#the-best-model-for-your-work) • [Check your models](#check-the-models-you-already-have) • [Tune](#tune-a-model-for-your-app-and-agent) • [Ready setups](#ready-setups-for-your-computer) • [Commands](#commands) • [Accuracy](#how-accurate-is-it) • [Dashboard](#web-dashboard) • [Chat](#chat-in-one-click) • [Community](#community) • [Troubleshooting](#troubleshooting)

</div>

---

`wtl` looks at your GPU, RAM and installed AI apps. It reads the real file sizes and architecture of **any GGUF repository on Hugging Face**, without downloading the model, and answers:

1. **Which model is best at what I do?** Your own requests, tried on your own models, judged blind ([`wtl best`](#the-best-model-for-your-work)).
2. **Are the models I have still good?** Fixed versions published since, broken tool calls, cut or doubled files, and the corrected file put in place when you ask ([`wtl health`](#check-the-models-you-already-have)).
3. **Will a model fit, and how fast?** Which file to download, how many layers go on the GPU, how long the context can be, before you download 20 GB.
4. **Which settings should I use?** Commands and config files for your app and your agent, with a reason for every value.

<div align="center">
  <img src="https://raw.githubusercontent.com/tonydetonyprime/What-The-LLM/main/assets/terminal-hf.svg" alt="wtl hf lists every published file of a Hugging Face model with its size, quality, GPU placement and estimated speed" width="85%"/>
</div>

## Quick start

**Windows, nothing to install:** download [WhatTheLLM.exe](https://github.com/tonydetonyprime/What-The-LLM/releases/latest/download/WhatTheLLM.exe) and double-click it. Your browser opens on the dashboard. The file is not signed yet, so Windows asks before the first start (*More info*, then *Run anyway*); its checksum is published [next to it](https://github.com/tonydetonyprime/What-The-LLM/releases/latest) in `WhatTheLLM.exe.sha256`.

**Or** install the command with [uv](https://docs.astral.sh/uv/) (recommended), `pipx` or `pip`:

```powershell
uv tool install git+https://github.com/tonydetonyprime/What-The-LLM.git
```

```powershell
pipx install git+https://github.com/tonydetonyprime/What-The-LLM.git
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

It runs on Windows, Linux and macOS with Python 3.10 or newer, with an NVIDIA, AMD or Intel card, an Apple chip, or no graphics card at all. The only dependency is [Rich](https://github.com/Textualize/rich). `wtl` is also installed as `what-the-llm`, `laf` and `local-ai-fit`.

## The best model for your work

Rankings say which model is best on average. `wtl best` says which one is best **on your requests, on your PC**:

```powershell
wtl best                                  # the kinds of work
wtl best translate --lang fr              # our requests, on your own models
wtl best code --prompt "Write a PowerShell script that ..." --prompt "Explain this error: ..."
```

Up to four of your models are loaded one after another, with this PC's settings and the sampling values for that kind of work. What a program can check is checked (the code parses, the JSON holds the right values, the sum is right); the rest you judge **without seeing which model wrote what**. Then you get a ranking with your choices, the checks passed and the measured time per answer. Generated code is never executed, and nothing leaves your PC.

- **Kinds of work**: everyday questions, code, translation, writing, summaries, extraction, reasoning and reading images (with your own picture).
- **Images, video, speech, document search**: these cannot be tried from `wtl`, so it lists the models that fit your PC and the program that runs them.
- **Models you do not have**: it names a few that fit your PC and are worth downloading for that work. Nothing is downloaded for you.

The dashboard does the same with our requests, under **My work**. A few requests are a small sample: the more of your own you give to the command, the more the answer means.

## Check the models you already have

```powershell
wtl health          # seconds: sizes and publication dates
wtl health --deep   # reads every file and compares its content (slow on large files)
```

Model files are corrected after publication, often for a broken chat template, and your app usually does not tell you. For each model in LM Studio, Ollama, the Hugging Face cache (and any `--folder`), `wtl health` says:

- whether the publisher changed the file **after you downloaded it**, with the date and what they wrote;
- whether **tool calls** can work: a template that lost them, compared with the maker's own;
- whether a file is **cut short**, unreadable or missing a part;
- whether the **same model is stored twice**, and the space one copy would free.

The check only reads. It asks Hugging Face about the repositories your files came from (`--offline` to check the files alone), and says *unsure* when it cannot know.

**The dashboard looks once a day** and says on its first page when one of your models has a corrected version (turn it off with `wtl config set auto_check_models false`).

**Updating is your choice**, with the *Update* button under *My PC* or:

```powershell
wtl health --update "Qwythos-9B"   # asks first; --yes does not
```

The new file is downloaded next to the old one and compared with the published checksum; only then does it take its place. An interrupted download resumes, a failed one leaves your copy untouched, and a model that is in use is left alone. This works for files of LM Studio and plain folders: Ollama and the Hugging Face cache keep their own update commands, which are shown instead.

## Tune a model for your app and agent

A model that works in a chat window can fail in a coding agent, usually because the context is too short or the sampling is wrong. `wtl tune` chooses the file, context, KV cache type, GPU/CPU split, batch sizes, sampling and thinking mode **together**, then explains each choice.

<div align="center">
  <img src="https://raw.githubusercontent.com/tonydetonyprime/What-The-LLM/main/assets/terminal-tune.svg" alt="wtl tune shows every LM Studio and OpenCode setting for a model, with the reason for each value" width="85%"/>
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

### Settings you can check

Say what the model is for with `--use-case` (`general`, `coding`, `reasoning`, `writing`, `translation`, `documents`), or pick it in the dashboard:

```powershell
wtl tune qwen3.5-9b --use-case translation
```

Every temperature says where it comes from, with a link when there is a page to check:

| Source | What it means |
| :--- | :--- |
| Model card | The maker's advice for this use and thinking mode, only for that maker's own model and version |
| Maker's file | `generation_config.json` of the maker: one setting for every use |
| Model file | Values stored in the GGUF by whoever published it |
| Usual starting point | The maker publishes nothing. `wtl` says so and you adjust to taste |

The maker's files are copied by `scripts/update_sampling.py`, never typed by hand. The context depends on your hardware and on the use (long documents ask for more than translation); those targets are `wtl`'s own choice.

## Ready setups for your computer

A **blueprint** is a need (a coding assistant, pulling data out of text, asking your documents) with its settings left open. Each computer fills them in: the file, the context, the program and the commands. The same blueprint gives a graphics card, a laptop without one and a Mac each their own setup.

```powershell
wtl blueprint use coding-agent
wtl blueprint use documents --set language=fr --out ./my-setup
```

Using one again shows what changed since last time. `wtl blueprint import` keeps one from a file or an https address, and `wtl blueprint share` offers yours to others. A blueprint can only carry known settings within fixed limits, never a command.

**Several models at once.** `wtl plan` says which chat, code and search models fit your memory together, what to load in turn when they do not, and writes the commands for llama.cpp or Ollama. `--measure-disk` times your drive, to say how long each change of model takes.

```powershell
wtl plan chat code search --lang fr --measure-disk
```

**Keep it, move it.** `wtl lock write --blueprint coding-agent` records the exact files, their checksums, the engine version and the settings in `wtl.lock`; `wtl lock check` compares a PC with it. `wtl migrate` turns an Ollama `Modelfile` or a `llama-server` command into another program's settings, and lists what is translated, approximated and lost.

In the dashboard and the online page, *Ready setups* is under **My PC**.

## Check that it works with your agent

Fitting in memory is not enough for a coding agent: the model has to call tools correctly through your server. Start a model, then run:

```powershell
wtl test --agent opencode
```

It finds llama.cpp, LM Studio or Ollama on this PC (or takes `--url`), asks the model to read, edit and fix a few files that exist only in memory, and reports what passed and how fast it answered. Nothing on your disk is touched and no generated code is run. It is a short check of tool use, not a measure of code quality.

## Find what slows your PC down

Some losses show no error message. `wtl doctor` looks for them and **changes nothing**: every fix is an instruction for you to apply.

```powershell
wtl doctor
```

| It looks at | For example |
| :--- | :--- |
| Memory | modules running below the speed they are sold for, two channels holding different amounts |
| Graphics card | fewer PCIe lanes than it has, an old NVIDIA driver, a lowered power limit |
| Engines | a llama.cpp or LM Studio engine that only uses the processor |
| Drives | models stored on a hard disk or a network drive, with the time your drive takes to read them |
| Power | running on battery, a power saving plan |
| Shared memory | the graphics part of a Ryzen AI Max, the macOS graphics limit |

What cannot be read is shown as not readable, never guessed, and no speed gain is promised. Measure it instead: run `wtl doctor --measure`, apply one fix, and run it again. It times a memory copy (add `--model <name>` to time a model too) and shows what changed on your PC. The same check is in the *My PC* tab of `wtl web`.

If something is found, you can share the name of your computer or board and the kinds of problem through a prefilled GitHub form, so owners of the same one know what to look for.

## Look before you act

These read, estimate and tell you; they change nothing on your PC.

| Command | What it tells you |
| :--- | :--- |
| `wtl words --lang fr` | How many words and pages a context holds in your language, counted by your running model or taken from published figures |
| `wtl tiers <model>` | What goes on the graphics card, in RAM and on the drive, and how long loading takes |
| `wtl devices` | Whether a neural processor or several cards are of any use, with the source |
| `wtl sustain` | Whether speed holds after minutes of work, plugged in or on battery |
| `wtl docs <folder>` | Before indexing documents: scanned pages, duplicates, language, size of the index |
| `wtl gpu-ad` | What an advert for a used graphics card says and leaves out, and what it would change on your PC |
| `wtl egress` | Which AI programs can send data outside, by host and by the presence of a key. Never the key itself |

The advert check is also under **My PC** in the dashboard, in English or French. It never judges a price without a source.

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

## Every model on Hugging Face

The **Search** tab of the dashboard, and `wtl explore`, browse the whole Hub through its public API (no account needed): text, code, hard tasks, translation, reading images and documents, creating and editing images, video, speech, music and document search, ordered by trending, newest, most liked or most downloaded. In the dashboard, models that come as GGUF files can also be ordered by size: the best for your PC, lightest or heaviest first. Each line says who published it and under which license, and *Check on my PC* sizes every file of a GGUF repository for your hardware.

```powershell
wtl explore --kind vision --sort new
```

This is Hugging Face's own list, in its order. `wtl` has not checked those models.

Under its own short list, the first page of the dashboard also shows what is trending or much downloaded on Hugging Face this year and would fit your PC, judged by the size of the published files. Only model makers and well-known converters appear there; modified copies and add-on files are left out, and stay visible in *Search*.

## Commands

**Choose a model**

| Command | What it does |
| :--- | :--- |
| `wtl` | Shows your hardware and the best models for it |
| `wtl best <work>` | Tries your own requests on your own models and ranks them |
| `wtl health` | Checks the models you have: newer versions, broken tool calls, cut files, doubles. `--update NAME` puts the corrected file in place |
| `wtl hf <repo or text>` | Checks every file of a Hugging Face repository, or searches by text |
| `wtl explore` | Browses every model on Hugging Face by kind: trending, new, most liked or most downloaded |
| `wtl research "gemma 4"` | Finds models by name and tells you whether they fit |
| `wtl check <model>` | Gives the full memory and speed breakdown of one model |
| `wtl compare <model>` | Compares every file with every KV cache type |
| `wtl vs <model> <model>` | Compares two models on your hardware |
| `wtl media` | Sizes image, video, speech and embedding models |
| `wtl plan` | Fits several models at once, or says what to load in turn |
| `wtl tiers <model>` / `wtl words` / `wtl devices` | Memory split and loading time, words in a context, other processors |

**Set it up and run it**

| Command | What it does |
| :--- | :--- |
| `wtl tune <model>` | Gives every setting for your app and harness |
| `wtl run <model>` | Starts the model in an installed app (`--dry-run` only shows the command) |
| `wtl test` | Checks that the running model can use tools, as coding agents need |
| `wtl verify <name>` | Runs a model from your PC, checks tool use, times it and prepares a report |
| `wtl follow` / `wtl news` | Keeps track of your models and shows what changed for your card |
| `wtl export <model>` | Writes start scripts for llama.cpp, Ollama and LM Studio |
| `wtl blueprint` | Turns a need into a setup computed for this PC, and shares it |
| `wtl lock` / `wtl migrate` | Pins a setup to check it later; moves settings to another program |
| `wtl sustain` | Times a model over several minutes |
| `wtl apps` / `wtl harness` | Recommends apps and agents, and saves your choice |
| `wtl bench --gguf <file> --calibrate` | Measures real speed and corrects future estimates |

**Maintain**

| Command | What it does |
| :--- | :--- |
| `wtl doctor` | Finds silent losses (memory, card, drives, power) and checks the setup; changes nothing |
| `wtl doctor --measure` | Times a memory copy, to compare before and after a fix |
| `wtl egress` / `wtl docs` / `wtl gpu-ad` | Where data can go; documents before indexing; a used card advert |
| `wtl wanted` | What others are asking for, and how to ask |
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

In terminals that can draw it, `wtl`, `wtl scan`, `wtl web` and `wtl doctor` open with a sakura banner. Set `WTL_NO_BANNER=1` to hide it.

## Any computer

Every answer is worked out for the hardware `wtl` reads, so two people get different ones. Without a graphics card, models are planned in RAM; a slow machine is told how long reading a full context takes; commands are written for PowerShell or for the Linux and macOS shell. You can ask about a computer you do not own with `--gpu-name`, `--gpu-vram` and `--ram`, or *Try another computer* in the dashboard.

The automatic tests cover twelve profiles, from an old office PC to two large cards and a 64 GB Mac. Speeds on them are computed, not measured: only the NVIDIA PC described below was tried for real. Reports from other machines are welcome through `wtl verify`.

## How accurate is it?

| Value | Source |
| :--- | :--- |
| File sizes, layers, context limit, KV cache layout | **Read** from the published files and their GGUF header |
| Sampling settings | **Published** by the model authors when available, otherwise generic defaults |
| Compute buffers and runtime overhead | **Estimated** |
| Tokens per second | **Estimated** from memory bandwidth and shown as a range, or **measured** by people and shown with the number of reports |
| Publisher, license, login | **Read** from Hugging Face; a repository we do not know is labelled unknown |

Speed is the least certain number. It depends on drivers, app version and background load. As a check, estimates were compared with LM Studio on one PC (GTX 1660 6 GiB, DDR4-2133, 8k context, other apps open):

| File | Estimated | Measured | Memory on the card, estimated / added |
| :--- | ---: | ---: | ---: |
| Nemotron 3 Nano 4B, Q8 | 7.9 tok/s | 8.8 tok/s | 3.4 / 3.0 GiB |
| Qwen3.5 9B, Q8 | 2.1 tok/s | 2.8 tok/s | 3.7 / 3.6 GiB |
| Gemma 4 12B, Q6 | 1.9 tok/s | 2.2 tok/s | 3.6 / 4.2 GiB |
| A 9B Q8 with a built-in predictor (MTP) | 1.8 tok/s | 6.2 tok/s | 3.6 / 3.6 GiB |

All four spill into RAM. Without a predictor, speed was 10 to 35% above the estimate. Files with one can be several times faster, and `wtl` says so. This is one PC: treat other machines as unverified until measured. `--calibrate` corrects every later estimate with your own measurement. The speed of reading the prompt is a much rougher estimate: in one measurement it was less than half of it.

```powershell
wtl bench --gguf ./models/my-model-Q4_K_M.gguf --calibrate
wtl bench --ollama qwen3:4b --calibrate
```

Models without any GGUF file, and gated models you have no access to, rely on estimates for their architecture too.

**The order of the model list is `wtl`'s own**, chosen by hand and informed by public evaluations. It is not a benchmark, and no score is presented as one. Models placed automatically by their size are labelled *Not ranked*.

## Web dashboard

```powershell
wtl web
```

<div align="center">
  <img src="https://raw.githubusercontent.com/tonydetonyprime/What-The-LLM/main/assets/dashboard.png" alt="The What The LLM dashboard: the best model for this PC with its speed in words a second, the memory it uses and how many words it remembers, then the list of models that run" width="80%"/>
</div>

The dashboard runs locally at `http://127.0.0.1:8765`. It has a dark theme, plum fading into night, and a light one, white and blossom pink: it follows your system, and the sakura blossom at the top left switches it. It speaks plain words (*Runs well*, *very fast*, *12k words remembered*) and keeps the technical figures behind *Technical details* and *Advanced* buttons.

| Tab | What you do there |
| :--- | :--- |
| **Models** | See what runs well on your PC, then **Get this model** for download links |
| **My work** | Choose a kind of work, and find which of your models is best at it |
| **Chat** | Talk to a model you already have, in one click |
| **Settings** | Say what it is for and get temperature, top-p, top-k and context, with where they come from |
| **Search** | Check any Hugging Face repository, like `wtl hf` |
| **Compare** | Put two models side by side |
| **My PC** | See your hardware, check the models you have, or try another computer |

Click a model field to see the models that run on your PC first. Type to narrow the list: it also suggests matching repositories from Hugging Face.

It is also online at **[tonydetonyprime.github.io/What-The-LLM](https://tonydetonyprime.github.io/What-The-LLM/)**. The same Python engine runs inside the page, with no server, and everything works except **Chat**, which needs your own computer. A browser only reveals the name of your graphics card and the number of processor threads, so check your video memory and RAM under *My PC*.

On a phone or a tablet the page shows something else: you choose how much memory your device has, and it lists the models whose Q4_K_M file fits in half of it, with the apps that can run them. It shows no speed, which depends on a chip the page cannot see.

### Chat in one click

The **Chat** tab lists the models already on your PC (LM Studio's library and, for llama.cpp, GGUF files in the Hugging Face cache). Press **Chat** and the model starts with settings worked out for your hardware:

- **Web browser** (llama.cpp) gets every `wtl tune` setting, and the chat page opens in your browser.
- **LM Studio** gets the context length and GPU offload, and you chat in its window.

**Check it works for code** runs `wtl test` on the model you just started. **Stop** unloads what was started here and nothing else.

Only the dashboard on your own PC can start programs: it is refused to other websites, and switched off if you serve the dashboard on the network.

## Community

Tried it? [Say what worked and what did not](https://github.com/tonydetonyprime/What-The-LLM/issues/new?template=test-report.yml), or run `wtl feedback` to get the form with your computer already filled in. Reports from Macs, AMD and Intel cards and laptops are the most useful: so far the tool has been run for real on one NVIDIA PC.

The *Community* button, at the top right of the dashboard, has three parts: **What works**, measured by people on their own PC, **Shared models** worth trying, and **Wanted**, what people need.

### What works

Each report says which file ran on which graphics card, with which program and version, at what measured speed, and how tool calling went. Reports of one model on one kind of card are summed up, with the number of reports and the spread of speeds. Recent reports weigh more than old ones, and so do those made with the current version of a program.

| Level | Meaning |
| :--- | :--- |
| Platinum | Every tool check passed, 20 tokens a second or more on the graphics card |
| Gold | Every tool check passed, 8 tokens a second or more |
| Silver | 3 checks in 4 or better, 4 tokens a second or more (or speed not measured) |
| Bronze | Runs, but fails checks or writes under 4 tokens a second |
| Borked | Could not use tools at all |

The levels are `wtl`'s own rules, not a quality score for the model. *My card* and *Cards like mine* filter the list, and *Details* shows each report with its settings and how tool calling went per program. `wtl tune` warns when reports say tool calling is broken, or when the proposed context is smaller than any that was shown to work.

**Send one in a minute**, with nothing to type that your PC already knows:

```powershell
wtl verify
```

It lists the models on your PC. `wtl verify <name>` starts one, runs the tool checks, times it, prints everything that would be public and gives you a link. In the dashboard, the same is under *Share these settings* in the Chat tab. Nothing is sent until you confirm on GitHub, under your GitHub name.

Reports are not verified by us. A report can only carry known fields within fixed limits, never a command, a file path or an address.

### Wanted

Ask for what is missing (a model that handles a language, a fix for a card) with `wtl wanted ask` or the form. Others help with a comment starting with `/pledge`. A request counts as delivered only when it is closed with a link that anyone can check. There is no money in it.

### Follow what you use

*Follow* on a model's page, or `wtl follow <model>`. **New for your card** on the first page, and `wtl news`, then show only what reports and the model list show for a PC like yours: a model measured better than what you follow, a new report, a newer program version doing worse, the fastest reported settings, a new model that fits. The list stays on your PC.

There is also a [weekly page](https://tonydetonyprime.github.io/What-The-LLM/digest.html), rebuilt every Monday.

### Shared models

Ranked by votes, in sections: **Text**, **Image to text**, **Images**, **Video**, **Sound** and **Search** (embeddings).

- **Share one**: [open the form](https://github.com/tonydetonyprime/What-The-LLM/issues/new?template=share-model.yml). The repository is checked on Hugging Face. Language models need GGUF files; image, video, sound and search models may use other formats.
- **Vote**: add 👍 or 👎 on the model's issue.
- **Try it**: for a language model, *Check on my PC* sizes every published file for your hardware. For the other kinds, the card shows the published file sizes and license only: their memory needs depend on the workflow.

A [scheduled job](https://github.com/tonydetonyprime/What-The-LLM/blob/main/.github/workflows/community.yml) rebuilds [the model list](https://github.com/tonydetonyprime/What-The-LLM/blob/main/registry/community.json) and [the reports](https://github.com/tonydetonyprime/What-The-LLM/blob/main/registry/setups.json) every 3 hours. To have an AI assistant look for new models for you, give it [this prompt](https://github.com/tonydetonyprime/What-The-LLM/blob/main/docs/scout-prompt.md).

## Privacy and network

There is no account and no telemetry. `wtl` contacts Hugging Face to read model data (`wtl health` asks about the repositories your files came from, and the Ollama library about your Ollama models; the dashboard does this once a day), downloads a model from Hugging Face only when you press *Update* or run `--update`, and contacts GitHub to download the daily [model list](https://github.com/tonydetonyprime/What-The-LLM/blob/main/registry/models.json), which is built from Hugging Face, OpenRouter and Ollama. Results are cached for 24 hours, and an old cache is used when you are offline. Typing in a model field of the dashboard searches Hugging Face for that text, and the community lists, reports and doctor findings are read from GitHub (kept 6 hours). The models you follow and your doctor measurements are stored on your PC or in your browser and are never sent.

The online dashboard loads Python (Pyodide) from the jsDelivr CDN and makes the same requests to Hugging Face and GitHub from your browser. What you type under *My PC* stays in your browser.

To stop the automatic update of the list and the daily check of your models:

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

Run [`wtl doctor`](#find-what-slows-your-pc-down): it finds, among other things, a `llama.cpp` build that cannot see the graphics card and memory running below its rated speed. Also check that other apps are not using your video memory.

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
git clone https://github.com/tonydetonyprime/What-The-LLM.git
cd What-The-LLM
uv run --with pytest pytest
```

The 299 tests run offline. The core uses only the Python standard library plus Rich, so please keep new code free of extra dependencies.

Bug reports and ideas are welcome in the [issues](https://github.com/tonydetonyprime/What-The-LLM/issues). For a wrong estimate, include the output of `wtl check <model> --json` and the speed you measured. Remove personal folder names from the paths first.

## License

[MIT](https://github.com/tonydetonyprime/What-The-LLM/blob/main/LICENSE). Built with a sakura soul 🌸
