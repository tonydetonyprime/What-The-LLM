"""Who publishes a repository and what its licence allows, in a few fixed words.

Shown next to every model the program proposes. The publisher lists are our own and short on
purpose: a name that is not on them is said to be unknown, which is not a verdict on it.
The licence is the one the repository (or the model it was made from) declares on Hugging Face.
"""

from __future__ import annotations

from typing import Any

from .repo_facts import REPO_FACTS

# Organisations that make models themselves.
_MAKERS = frozenset({
    "01-ai", "allenai", "baidu", "bytedance-seed", "coherelabs", "cohereforai", "deepseek-ai", "google",
    "huggingfacetb", "ibm-granite", "internlm", "liquidai", "meta-llama", "microsoft", "minimaxai",
    "mistralai", "moonshotai", "nvidia", "openai", "openbmb", "qwen", "stepfun-ai", "tencent", "thudm",
    "tiiuae", "xiaomimimo", "zai-org",
    # Makers of image, video, speech and search models.
    "baai", "black-forest-labs", "hexgrad", "intfloat", "lightricks", "nomic-ai", "stabilityai", "wan-ai",
})
# Well-known publishers of GGUF conversions of other people's models.
_CONVERTERS = frozenset({
    "bartowski", "ggml-org", "lmstudio-community", "maziyarpanahi", "mradermacher", "second-state",
    "thebloke", "unsloth",
})
_FREE = frozenset({"apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause", "cc-by-4.0", "cc-by-sa-4.0", "cc0-1.0", "unlicense"})
# Commercial use is allowed under terms that have to be read.
_CONDITIONAL = (
    "bigcode", "bigscience", "creativeml", "deepseek", "falcon", "gemma", "llama", "modified-mit", "nemotron",
    "nvidia-open", "openmdw", "openrail", "qwen", "tongyi",
)
_NON_COMMERCIAL = ("-nc", "non-commercial", "noncommercial", "research", "mnpl", "mrl")
_COMMERCIAL_WORDS = {
    "yes": "commercial use allowed",
    "conditions": "commercial use with conditions",
    "no": "no commercial use",
    "unknown": "read the licence",
}


def commercial(licence: str | None) -> str:
    """``yes``, ``conditions``, ``no`` or ``unknown``."""
    name = (licence or "").strip().lower()
    if any(word in name for word in _NON_COMMERCIAL):
        return "no"
    if name in _FREE:
        return "yes"
    return "conditions" if name.startswith(_CONDITIONAL) else "unknown"


def badge(repo: str, licence: str | None = None, gated: bool | None = None) -> dict[str, Any]:
    """The facts to show beside ``repo``; ``None`` means not known."""
    owner = repo.split("/", 1)[0]
    facts = REPO_FACTS.get(repo.lower(), {})
    licence = facts.get("license") or licence
    if not licence or licence == "other":
        licence = facts.get("license") or ("other" if licence else None)
    gated = facts.get("gated", gated)
    low = owner.lower()
    return {
        "publisher": "official" if low in _MAKERS else "converter" if low in _CONVERTERS else "unknown",
        "owner": owner,
        "license": licence or "not stated",
        "commercial": commercial(licence),
        "gated": gated,
    }


def short(info: dict[str, Any]) -> str:
    """A few words for a table."""
    mark = {"yes": "yes", "conditions": "with conditions", "no": "no", "unknown": "?"}[info["commercial"]]
    gate = ", login" if info["gated"] else ""
    publisher = {"official": "official", "converter": "converter", "unknown": "unknown publisher"}[info["publisher"]]
    return f"{publisher}, {info['license']}, commercial: {mark}{gate}"


def of(model: Any) -> dict[str, Any] | None:
    """The badge of a model that says which repository it comes from."""
    repo = getattr(model, "hf_gguf_repo", None)
    return badge(repo, model.license) if repo and "/" in repo else None


def describe(info: dict[str, Any]) -> str:
    """One line for the terminal."""
    publisher = {"official": "Official publisher", "converter": "Known converter", "unknown": "Publisher not on our lists"}
    login = {True: "login and acceptance required", False: "no login needed", None: "login: not checked"}
    return (
        f"{publisher[info['publisher']]} ({info['owner']}), licence {info['license']}: "
        f"{_COMMERCIAL_WORDS[info['commercial']]}, {login[info['gated']]}"
    )


def label(node: Any) -> Any:
    """Add ``provenance`` beside every model found anywhere in an API answer."""
    if isinstance(node, dict):
        repo = node.get("hf_gguf_repo")
        if isinstance(repo, str) and "/" in repo:
            node["provenance"] = badge(repo, node.get("license"))
        for value in node.values():
            label(value)
    elif isinstance(node, list):
        for value in node:
            label(value)
    return node
