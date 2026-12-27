"""The commands that go beyond choosing a model: ``words``, ``blueprint``, ``plan`` and others."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from rich import box
from rich.table import Table
from rich.text import Text

from . import language
from .agent_check import ServerError, find_server, measure_speed
from .community_data import load_words


def _out() -> tuple[Any, Any]:
    from . import cli  # Loaded already: cli imports this module to register the commands.

    return cli.console, cli._print_json


def _cmd_words(args: argparse.Namespace) -> int:
    console, print_json = _out()
    if args.lang and args.lang not in language.NAMES:
        raise ValueError(f"Unknown language '{args.lang}'. Known: {', '.join(language.NAMES)}")
    own = Path(args.sample).read_text(encoding="utf-8", errors="replace")[:20000] if args.sample else None
    if own is not None and not args.lang:
        raise ValueError("Say which language your sample is in with --lang.")
    server = None
    if not args.published:
        try:
            server = find_server(args.url, args.model)
        except ServerError:
            if args.url or args.model:
                raise
    measured: dict[str, float] = {}
    tps = None
    if server:
        texts = dict(language.SAMPLES)
        if args.lang:
            texts = {k: v for k, v in texts.items() if k in ("en", args.lang)}
        if own is not None:
            texts[args.lang] = own
        with console.status(f"Counting tokens with {server.model}"):
            measured = language.tokens_per_word(server, texts)
            tps, _ = measure_speed(server)
    context = args.context or (server.context if server else None) or 8192

    listed = [*language.SAMPLES, *(language.PUBLISHED if args.all else [])]
    wanted = [args.lang] if args.lang else list(dict.fromkeys(listed))
    budgets = []
    for code in wanted:
        ratio = measured.get(code) or language.PUBLISHED.get(code, (None,))[0]
        if ratio is None:
            continue
        budgets.append(language.budget(code, ratio, context, measured=code in measured, system_tokens=args.system_tokens,
                                       reply_tokens=args.reply_tokens, tokens_per_second=tps))
    if not budgets:
        raise ValueError(f"No count for {language.NAMES[args.lang]}: start a model and give a text of yours with --sample.")
    share = language.share_url(server.model, measured) if server and measured and own is None else None
    shared = load_words() if server else []
    others = next((w for w in shared if server and w["model"] == server.model), None)

    if args.json:
        print_json({"model": server.model if server else None, "context": context, "system_tokens": args.system_tokens,
                    "reply_tokens": args.reply_tokens, "words_per_page": language.WORDS_PER_PAGE, "tokens_per_second": tps,
                    "published_source": language.SOURCE, "languages": [b.to_dict() for b in budgets],
                    "shared": others, "share_url": share})
        return 0

    english = measured.get("en") or language.PUBLISHED["en"][0]
    console.print(f"A context of [bold]{context:,} tokens[/bold], keeping {args.system_tokens:,} for instructions and "
                  f"{args.reply_tokens:,} for the answer.")
    table = Table(box=box.SIMPLE_HEAD)
    for column in ("Language", "Tokens per word", "Words of text", "Pages", "Words a second", "Counted"):
        table.add_column(column, justify="left" if column in ("Language", "Counted") else "right")
    for b in budgets:
        table.add_row(language.NAMES[b.language], f"{b.tokens_per_word:.2f}", f"{b.words:,}", f"{b.pages:,}",
                      "?" if b.words_per_second is None else f"{b.words_per_second:g}",
                      f"by {server.model}" if b.measured else "published mean")
    console.print(table)
    if args.lang and args.lang != "en":
        extra = budgets[0].tokens_per_word / english - 1
        console.print(f"{language.NAMES[args.lang]} takes {extra:+.0%} tokens per word compared with English: "
                      "the context, the memory it needs and the waiting all grow by that much.")
    more = "" if args.lang or args.all else " Add --all for every language with a published count."
    console.print(f"[dim]A page is taken as {language.WORDS_PER_PAGE} words.{more}[/dim]")
    if not all(b.measured for b in budgets):
        console.print(Text(f"Published means: {language.SOURCE_NOTE}. {language.SOURCE}", style="dim"))
    if not server:
        console.print("[dim]Start a model and run this again to count with its own tokenizer.[/dim]")
    if others:
        console.print(Text(f"Others counted this model too: {others['people']} shared result(s).", style="dim"))
    if share:
        console.print("\nTo help others, you can share these counts (the model's name and the ratios only):")
        console.print(Text(share, style="dim"), soft_wrap=True)
    return 0


def register(sub: Any) -> None:
    """Add these commands to the parser built by :mod:`local_ai_fit.cli`."""
    words = sub.add_parser("words", help="How many words and pages fit, in your language, counted with your model")
    words.add_argument("--lang", help="One language (en, fr, de, es, ...); default: all of them")
    words.add_argument("--context", type=int, help="Context in tokens (default: the running server's, or 8192)")
    words.add_argument("--system-tokens", type=int, default=1000, help="Kept for the instructions (default: 1000)")
    words.add_argument("--reply-tokens", type=int, default=1000, help="Kept for the answer (default: 1000)")
    words.add_argument("--sample", help="A text of yours, to count instead of ours (with --lang)")
    words.add_argument("--url", help="Model server to count with (default: llama.cpp, LM Studio or Ollama on this PC)")
    words.add_argument("--model", help="Model on that server")
    words.add_argument("--published", action="store_true", help="Use the published means without asking a model")
    words.add_argument("--all", action="store_true", help="Every language with a published count")
    words.add_argument("--json", action="store_true", help="Output as JSON")
    words.set_defaults(func=_cmd_words)
