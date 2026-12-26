<div align="center">

# ⚡ local-ai-fit (`laf`)

**Découvre exactement quelles IA locales tournent sur ton PC — et avec quels réglages pour tirer 100 % de ton matériel.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)](https://github.com/tonydetonyprime/localaifit)
[![Engines](https://img.shields.io/badge/Engines-llama.cpp%20%7C%20Ollama%20%7C%20LM%20Studio-8B5CF6?style=for-the-badge)](#commandes-principales)
[![Tests](https://img.shields.io/badge/Tests-12%20passed-10B981?style=for-the-badge)](#developpement--tests)

*Calculs physiques réels (VRAM, KV cache, `bpw` GGUF, bande passante mémoire, MoE, MLA) • Zéro devinette • Installation en 1 commande*

[Installation](#-installation-en-1-commande) • [Aperçu](#-aperçu) • [Commandes](#-commandes-principales) • [Personnalisation](#-personnalisation) • [Simulation](#-simuler-le-pc-dun-pote) • [Formules](#-les-vraies-formules-sous-le-capot)

</div>

---

## 🎯 Pourquoi `local-ai-fit` ?

La plupart des calculateurs d'IA locale regardent juste la taille du fichier `.gguf` et oublient ce qui fait vraiment planter ou ramer un modèle :
- le **KV cache** qui explose en contexte long (`8k`, `16k`, `32k`…),
- les vrais **bits par poids (`bpw`)** des formats GGUF (`Q4_K_M` ≈ `4.89 bpw`, pas `4.0` !),
- la **VRAM déjà utilisée** par Windows / ton navigateur,
- la **bande passante mémoire** (le vrai goulot d'étranglement des `tokens/s`),
- les architectures modernes (**MoE** comme Qwen3-30B-A3B, **MLA** comme DeepSeek-R1, **fenêtre glissante hybride** comme Gemma 3).

**`laf`** scanne ton PC, fait les vrais calculs, et te donne **directement les commandes optimisées** pour **`llama.cpp`**, **`Ollama`** et **`LM Studio`**.

---

## 🚀 Installation en 1 commande

### Avec `uv` *(recommandé — ultra rapide)*
```powershell
uv tool install git+https://github.com/tonydetonyprime/localaifit.git
```

### Avec `pipx` ou `pip`
```powershell
pipx install git+https://github.com/tonydetonyprime/localaifit.git
# ou
pip install git+https://github.com/tonydetonyprime/localaifit.git
```

### Depuis le dépôt local
```powershell
# Windows (PowerShell)
powershell -ExecutionPolicy Bypass -File .\install.ps1

# Linux / macOS
bash ./install.sh
```

> **Astuce Windows** : si `laf` n'est pas reconnu juste après l'installation avec `uv`, lance `uv tool update-shell` puis rouvre ton terminal.

---

## ✨ Aperçu

```text
$ laf recommend --total-vram --limit 5

                               Materiel detecte
┌───────────────────┬──────────────────────────────────────────────────────────┐
│ CPU               │ AMD Ryzen 7 5700X (8 coeurs phys. / 16 threads, AVX2)    │
│ RAM               │ 16.9 GiB libre / 31.9 GiB total (DDR4, 2133 MT/s)        │
│ GPU 0             │ NVIDIA GeForce GTX 1660 — 6.00 GiB (192 GB/s, CUDA 7.5)  │
│ Moteurs installes │ lmstudio (lms)                                           │
└───────────────────┴──────────────────────────────────────────────────────────┘
              Meilleurs modeles LLM locaux (budget: VRAM totale)
┌──────────────────────┬────────┬─────────┬───────┬──────┬──────┬──────────┬───┐
│ Modele               │ Quant  │ Ctx/KV  │  GPU  │ VRAM │  t/s │   Mode   │ ★ │
├──────────────────────┼────────┼─────────┼───────┼──────┼──────┼──────────┼───┤
│ Qwen3 4B             │ Q4_K_M │ 8k/q8_0 │ 36/36 │ 3.7G │ 42.0 │ 100% GPU │81 │
│ Gemma 3 4B           │ Q4_K_M │ 8k/q8_0 │ 34/34 │ 3.5G │ 42.0 │ 100% GPU │80 │
│ Qwen2.5-Coder 3B     │ Q4_K_M │ 8k/q8_0 │ 36/36 │ 2.7G │ 57.6 │ 100% GPU │78 │
│ Qwen2.5-Coder 7B     │ Q3_K_L │ 8k/q8_0 │ 28/28 │ 4.5G │ 28.3 │ 100% GPU │78 │
│ DeepSeek-R1 7B       │ Q3_K_L │ 8k/q8_0 │ 28/28 │ 4.5G │ 28.3 │ 100% GPU │77 │
└──────────────────────┴────────┴─────────┴───────┴──────┴──────┴──────────┴───┘
```

---

## 🛠️ Commandes principales

| Commande | Ce qu'elle fait |
| :--- | :--- |
| `laf` | Classe les meilleurs modèles pour ton PC |
| `laf scan` | Détails complets GPU, VRAM libre/totale, RAM, CPU, bande passante, moteurs |
| `laf doctor` | Diagnostic complet (`PATH`, GPU, disque, **vitesse RAM / XMP**, calibration) |
| `laf recommend --use-case coding` | Filtre par usage (`coding`, `reasoning`, `general`, `vision`, `fast`) |
| `laf recommend --priority speed` | Priorise (`balanced`, `quality`, `speed`, `context`) |
| `laf check qwen3-4b --total-vram` | Analyse détaillée + commandes **llama.cpp**, **Ollama** et **LM Studio** |
| `laf export qwen3-4b --total-vram` | Génère `.ps1`, `.sh`, `Modelfile` et checklist LM Studio prêts à lancer |
| `laf compare qwen3-4b --total-vram` | Matrice comparative de toutes les quantifications & types de KV cache |
| `laf inspect-gguf .\modele.gguf` | Lit le **header binaire exact** d'un fichier `.gguf` local (pur Python) |
| `laf bench --ollama qwen3:4b --calibrate` | Benchmark réel + calibre automatiquement les futures estimations |
| `laf bench --gguf .\modele.gguf --calibrate` | Benchmark réel via `llama-bench` + calibration |
| `laf models` | Liste les 25 modèles intégrés + tes modèles personnalisés |
| `laf recommend --json` | Sortie JSON propre (prête pour scripts / future Web UI) |

---

## 🎛️ Personnalisation

Toutes tes préférences sont sauvegardées dans `%APPDATA%\local-ai-fit\config.json` (Windows) ou `~/.config/local-ai-fit/config.json` (Linux/macOS).

```powershell
laf config show                         # Voir ta configuration active
laf config set default_engine ollama    # all | llama.cpp | ollama | lmstudio
laf config set default_use_case coding  # Filtre par défaut
laf config set vram_reserve_gib 0.5     # Garde 0.5 GiB de marge GPU
laf config set ram_reserve_gib 3.0      # Garde 3.0 GiB de marge OS
laf config set n_parallel 2             # Multiplie le KV cache pour 2 slots
laf config set disk_path D:\            # Vérifie l'espace disque sur D:\
laf config reset                        # Remet les réglages par défaut
```

### Ajouter tes propres modèles
```powershell
# Importer automatiquement depuis un vrai fichier .gguf
laf add-model --from-gguf .\mon-modele.gguf --id mon-llm --ollama-tag mon-llm:latest

# Ou manuellement
laf add-model mon-llm --params 12 --layers 40 --kv-heads 8 --use-case coding,general

# Supprimer un modèle perso
laf remove-model mon-llm
```

---

## 🧪 Simuler le PC d'un pote (ou un futur GPU)

Pas besoin d'être sur la machine pour savoir ce qui tournera dessus :

```powershell
laf recommend --gpu-name "RTX 3090" --gpu-vram 24 --ram 64
laf check qwen3-32b --gpu-name "RTX 4070 Ti Super" --gpu-vram 16
laf recommend --cpu-only --ram 32
```

---

## 🔬 Les vraies formules sous le capot

<details>
<summary><b>Clique pour voir le détail mathématique & les sources officielles</b></summary>

### 1. Mémoire totale réelle
```text
VRAM_totale = Poids_GGUF + KV_Cache + Buffer_Activations + Overhead_Runtime
```
- **Poids** : `params × bpw_empirique / 8 + metadata` (`Q4_K_M` = `4.89`, `Q5_K_M` = `5.70`, `Q6_K` = `6.56`, `Q8_0` = `8.50`, `IQ4_XS` = `4.46`, `IQ3_XXS` = `3.06`).
- **KV Cache** :
  - **MHA / GQA / MQA** : `2 × n_layers × n_kv_heads × head_dim × ctx × n_parallel × b_kv`
  - **MLA (DeepSeek-V3 / R1)** : `n_layers × (kv_lora_rank + qk_rope_head_dim) × ctx × n_parallel × b_kv`
  - **Fenêtre glissante hybride (Gemma 3)** : couches locales plafonnées à `sliding_window`.
  - **Tailles réelles par élément** : `f16` = `2.0 B`, `q8_0` = `34/32 B`, `q4_0` = `18/32 B`.
- **Offload hybride GPU + CPU** : placement couche par couche (`-ngl`) en réservant `Flash Attention`, le buffer de calcul et une marge anti-fragmentation.

### 2. Estimation de vitesse (modèle *roofline*)
- Le **decode** est limité par la **bande passante mémoire** (`GB/s`) :
  `TPS ≈ Bande_passante_effective / (Poids_actifs_lus + Part_KV_lue)`
- Pour les modèles **MoE**, seuls les **paramètres actifs** sont comptés par token.
- En mode **hybride**, le modèle intègre la bande passante **RAM DDR** + la latence **PCIe**.
- La commande `laf bench --calibrate` applique un facteur correctif mesuré sur **ta** vraie machine.

### 3. Guides officiels de référence
- Google DeepMind — [*How to Scale Your Model*](https://jax-ml.github.io/scaling-book/inference/)
- Modular & BentoML — [*LLM Inference Handbook*](https://handbook.modular.com/)
- NVIDIA Technical Blog — [*Mastering LLM Techniques: Inference Optimization*](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/)
- Tsinghua / Infinigence-AI — [*A Survey on Efficient Inference for LLMs*](https://arxiv.org/pdf/2404.14294)
- EleutherAI — *Transformer Math 101* & Kipply — *Transformer Inference Arithmetic*
- Documentation officielle `llama.cpp` (GGUF, K-quants, Flash Attention, KV cache quant)

</details>

---

## 🗺️ Roadmap

- [x] Scan matériel multi-OS (NVIDIA / Apple Silicon / fallback AMD & Intel, RAM DDR, CPU AVX)
- [x] Calculs réalistes GGUF / KV cache (`GQA`, `MLA`, sliding window) / MoE / hybride
- [x] Support complet **`llama.cpp`**, **`Ollama`** et **`LM Studio`** + export de lanceurs
- [x] Lecteur binaire `.gguf` pur Python (`inspect-gguf`)
- [x] Config persistante, modèles perso, simulation PC et calibration réelle (`bench --calibrate`)
- [ ] **Interface Web locale** (l'API JSON est déjà prête dans `src/local_ai_fit/service.py`)

---

## 🧪 Développement & Tests

```powershell
git clone https://github.com/tonydetonyprime/localaifit.git
cd localaifit
uv run --with pytest pytest -v
```

```text
12 passed in 0.06s
```

<div align="center">

Fait avec ❤️ pour faire tourner les meilleurs LLM en local sans cramer sa VRAM.  
Si l'outil t'est utile, laisse une ⭐ sur le repo !

</div>
