"""The commands that go beyond choosing a model: ``words``, ``blueprint``, ``plan`` and others."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from rich import box
from rich.table import Table
from rich.text import Text

from . import (
    __version__,
    blueprints,
    devices,
    docs_preflight,
    doctor,
    egress,
    gpu_ad,
    language,
    lockfile,
    migrate,
    planner,
    sustain,
    tiers,
    wanted,
)
from .agent_check import ServerError, find_server, measure_speed
from .community_data import load_blueprints, load_wanted, load_words
from .config import load_config
from .service import resolve_model
from .tuning import env_script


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


def _all_blueprints(shared: bool = True) -> dict[str, tuple[str, dict[str, Any]]]:
    """``{name: (where it comes from, blueprint)}``: yours win over shared ones, built-in names are reserved."""
    out: dict[str, tuple[str, dict[str, Any]]] = {}
    for entry in load_blueprints() if shared else []:
        out[entry["blueprint"]["name"]] = (f"shared by {entry['author']}", entry["blueprint"])
    out.update({name: ("yours", b) for name, b in blueprints.imported().items()})
    out.update({name: ("built in", b) for name, b in blueprints.BUILTIN.items()})
    return out


def _find_blueprint(name: str) -> dict[str, Any]:
    known = _all_blueprints()
    if name not in known:
        raise ValueError(f"No blueprint named '{name}'. Known: {', '.join(known)}")
    return known[name][1]


def _cmd_blueprint_list(args: argparse.Namespace) -> int:
    console, print_json = _out()
    known = _all_blueprints()
    if args.json:
        print_json({"blueprints": [{**b, "from": origin} for origin, b in known.values()]})
        return 0
    table = Table(box=box.SIMPLE_HEAD)
    for column in ("Name", "What it is for", "From"):
        table.add_column(column, overflow="fold")
    for name, (origin, b) in known.items():
        table.add_row(name, Text(f"{b['title']}. {b['about']}"), Text(origin))
    console.print(table)
    console.print("Use one on this PC: wtl blueprint use <name>")
    return 0


def _cmd_blueprint_use(args: argparse.Namespace) -> int:
    console, print_json = _out()
    from .cli import _resolve_hw

    blueprint = _find_blueprint(args.name)
    values = {}
    for item in args.set or []:
        key, separator, value = item.partition("=")
        if not separator:
            raise ValueError(f"Write inputs as name=value, not '{item}'.")
        values[key.strip()] = value.strip()
    resolved = blueprints.resolve(blueprint, _resolve_hw(args), values)
    before = blueprints.last_applied(blueprint["name"])
    simulated = any(getattr(args, a, None) for a in ("gpu_name", "gpu_vram", "gpu_bw", "ram", "ram_bw", "cpu_cores", "cpu_only"))
    changes = blueprints.diff(before["summary"], blueprints.summary(resolved)) if before else []
    written, kept = blueprints.write_files(resolved, Path(args.out), args.force) if args.out else ([], [])
    if not simulated:
        blueprints.remember(blueprint["name"], resolved)
    if args.json:
        print_json({**resolved, "changes": changes, "since": before["date"] if before else None, "written": written, "kept": kept})
        return 0

    model = resolved["model"]
    console.print(Text.assemble((blueprint["title"], "bold"), " on this PC: ", (f"{model['name']} {model['quant']}", "bold #ff7fa8")))
    facts = (f"{resolved['app']}, context {resolved['context']:,}, {resolved['gpu_layers']} layers on the graphics card, "
             f"{resolved['memory_gib']} GiB, {resolved['tokens_per_second']} tokens a second")
    if resolved["pages"]:
        facts += f", about {resolved['pages']} pages of {language.NAMES[resolved['inputs']['language']]}"
    console.print(Text(facts + "."))
    if model["repo"] and model["file"]:
        console.print(Text(f"File: {model['file']} from https://huggingface.co/{model['repo']}", style="dim"))
    console.print(Text("Sampling: " + ", ".join(f"{k} {v}" for k, v in resolved["sampling"].items())))
    console.print()
    for command in resolved["commands"]:
        console.print(Text(command), soft_wrap=True)
    for warning in resolved["warnings"]:
        console.print(Text(warning, style="yellow"))
    if before:
        console.print(Text(f"\nSince you applied it on {before['date']}:", style="bold"))
        for line in changes or ["nothing changed."]:
            console.print(Text(f"  {line}"))
    if written:
        console.print(Text("\nWritten: " + ", ".join(written)))
    if kept:
        console.print(Text("Kept as they were (add --force to replace them): " + ", ".join(kept), style="yellow"))
    if not args.out:
        console.print("\n[dim]Add --out <folder> to write the files, then they are yours to edit.[/dim]")
    return 0


def _cmd_blueprint_import(args: argparse.Namespace) -> int:
    console, _ = _out()
    if args.source.startswith("https://"):
        request = urllib.request.Request(args.source, headers={"User-Agent": "wtl-client"})
        with urllib.request.urlopen(request, timeout=10) as response:
            text = response.read(50_000).decode("utf-8", "replace")
    else:
        text = Path(args.source).read_text(encoding="utf-8")[:50_000]
    blueprint = blueprints.clean_blueprint(json.loads(text))
    path = blueprints.save_imported(blueprint)
    console.print(Text(f"Imported '{blueprint['name']}' ({path}). Use it: wtl blueprint use {blueprint['name']}"))
    return 0


def _cmd_blueprint_share(args: argparse.Namespace) -> int:
    console, print_json = _out()
    blueprint = _find_blueprint(args.name)
    url = blueprints.share_url(blueprint)
    if args.json:
        print_json({"blueprint": blueprint, "share_url": url})
        return 0
    console.print("It holds no file, path or command of yours. Nothing is sent until you submit the form:")
    console.print(Text(url, style="dim"), soft_wrap=True)
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    console, print_json = _out()
    from .cli import _resolve_hw

    hw = _resolve_hw(args)
    roles = [r for r in ("chat", "code", "search") if r in args.roles] or ["chat", "code", "search"]
    result = planner.plan(hw, roles, {"chat": args.chat_context, "code": args.code_context}, args.lang)
    picks = result[result["recommended"]]
    read_mbs = drive = None
    if args.measure_disk:
        with console.status("Timing the drive that holds your models"):
            drives, _ = doctor.measured_drives(doctor.model_files())
        best = max((d for d in drives if d.get("read_mbs")), key=lambda d: len(d["models"]), default=None)
        if best:
            read_mbs, drive = best["read_mbs"], best["drive"]
    lines, warnings = planner.commands(hw, picks, args.app)
    if args.json:
        print_json({
            "recommended": result["recommended"], "budget_gib": result["budget_gib"], "memory": result["memory"],
            "together": None if result["together"] is None else [p.to_dict() for p in result["together"]],
            "swap": [p.to_dict() for p in result["swap"]], "commands": lines,
            "warnings": warnings, "drive": drive, "read_mbs": read_mbs,
        })
        return 0

    def show(title: str, layout: list[planner.Pick]) -> None:
        table = Table(title=title, box=box.SIMPLE_HEAD, title_justify="left")
        for column in ("For", "Model", "On the card", "In RAM", "Before it runs"):
            table.add_column(column, overflow="fold")
        for p in layout:
            table.add_row(p.role, f"{p.name} {p.quant}, {p.context:,} context", f"{p.gpu_gib:.1f} GiB",
                          f"{p.ram_gib:.1f} GiB", "; ".join(p.steps()))
        console.print(table)

    budget, memory = result["budget_gib"], result["memory"]
    if result["together"]:
        used = sum(p.ram_gib if memory == "RAM" else p.gpu_gib for p in result["together"])
        show(f"Loaded together: {used:.1f} of {budget:.1f} GiB of {memory}", result["together"])
    else:
        console.print(f"They do not fit together in {budget:.1f} GiB of {memory}.")
    show("Taking turns, each the best this PC can run", result["swap"])
    if read_mbs:
        for p in result["swap"]:
            if p.file_gib:
                console.print(Text(f"Changing to the {p.role} model reads {p.file_gib:.1f} GiB: "
                                   f"{doctor.duration(p.file_gib, read_mbs)} on {drive} ({read_mbs:,} MB/s, measured now)."))
    else:
        console.print("[dim]Each change of model reads its file again. Add --measure-disk to see how long that takes here.[/dim]")
    console.print(Text(f"\nProposed: {'all together' if result['recommended'] == 'together' else 'taking turns'}. Commands:", style="bold"))
    for line in lines:
        console.print(Text(line), soft_wrap=True)
    for warning in warnings:
        console.print(Text(warning, style="yellow"))
    console.print("[dim]Memory and speed are estimates.[/dim]")
    return 0


def _lock_entries(names: list[str], args: argparse.Namespace) -> list[dict[str, Any]]:
    from .cli import _resolve_hw

    hw = _resolve_hw(args)
    return [lockfile.entry_from_blueprint(blueprints.resolve(_find_blueprint(name), hw), hw.runtimes.llama_server_path, args.offline)
            for name in names]


def _cmd_lock_write(args: argparse.Namespace) -> int:
    console, print_json = _out()
    entries = _lock_entries(args.blueprint, args)
    path = Path(args.file)
    lockfile.save(path, entries, __version__)
    if args.json:
        print_json(lockfile.load(path))
        return 0
    for entry in entries:
        console.print(Text(f"{entry['name']}: {entry['file']} ({entry['app']} {entry['app_version'] or 'version unknown'})"))
        if not entry["sha256"]:
            console.print("[yellow]  Hugging Face could not be read for this file: no checksum recorded.[/yellow]")
    console.print(Text(f"Written to {path}. Keep it with your project; check it with: wtl lock check"))
    return 0


def _cmd_lock_check(args: argparse.Namespace) -> int:
    console, print_json = _out()
    from .cli import _resolve_hw

    path = Path(args.file)
    lock = lockfile.load(path)
    server = _resolve_hw(args).runtimes.llama_server_path
    known = lockfile.local_models()
    folder = path.parent / "wtl-config"
    results, written = [], []
    with console.status("Comparing this PC with the lock") if not args.json else nullcontext():
        for entry in lock["entries"]:
            if args.restore:
                written += lockfile.restore(entry, folder / str(entry["name"]), args.force)
            checks = lockfile.check_entry(entry, known, folder / str(entry["name"]), args.hash, server)
            results.append({"name": entry["name"], "checks": checks})
    bad = any(c["state"] in ("differs", "missing") for r in results for c in r["checks"])
    if args.json:
        print_json({"entries": results, "written": written})
        return 1 if bad else 0
    colors = {"same": "green", "differs": "yellow", "missing": "red", "unknown": "dim"}
    for result in results:
        console.print(Text(result["name"], style="bold"))
        for c in result["checks"]:
            console.print(Text.assemble("  ", (f"{c['state']:8}", colors[c["state"]]), f"{c['what']}: {c['detail']}" if c["detail"] else c["what"]))
    if written:
        console.print(Text("Written: " + ", ".join(written)))
    return 1 if bad else 0


def _cmd_lock_upgrade(args: argparse.Namespace) -> int:
    console, print_json = _out()
    path = Path(args.file)
    lock = lockfile.load(path)
    entries, changes = lockfile.upgrades(lock)
    changed = entries != lock["entries"]
    if args.yes and changed:
        lockfile.save(path, entries, __version__)
    if args.json:
        print_json({"changes": changes, "written": bool(args.yes and changed)})
        return 0
    for line in changes or ["Every locked file is still the one published."]:
        console.print(Text(line))
    if changed and not args.yes:
        console.print("Nothing was written. Add --yes to record the new files.")
    return 0


def _cmd_migrate(args: argparse.Namespace) -> int:
    console, print_json = _out()
    from .cli import _resolve_hw

    result = None
    if args.source:
        text = Path(args.source).read_text(encoding="utf-8", errors="replace")[:100_000]
        result = migrate.migrate(text, args.to, _resolve_hw(args).total_vram_gib)
        if args.out:
            target = Path(args.out)
            if target.exists() and not args.force:
                raise ValueError(f"{target} already exists: choose another name or add --force.")
            target.write_text("\n".join(result["output"]) + "\n", encoding="utf-8")
    elif not args.probe:
        raise ValueError("Give a Modelfile or a llama-server script, or --probe <server address>.")
    answers = []
    for url in args.probe or []:
        server = find_server(url)
        answers.append({"url": server.url, "model": server.model, "answers": migrate.probe(server)})
    if args.json:
        print_json({**(result or {}), "probes": answers})
        return 0
    if result:
        console.print(Text(f"From {result['from']} to {result['to']}", style="bold"))
        table = Table(box=box.SIMPLE_HEAD)
        for column in ("Your line", "State", "Becomes", "Why"):
            table.add_column(column, overflow="fold")
        colors = {"translated": "green", "approximated": "yellow", "lost": "red", "check": "yellow", "added": "cyan"}
        for r in result["report"]:
            table.add_row(Text(r["source"]), Text(r["status"], style=colors[r["status"]]), Text(r["target"]), Text(r["note"]))
        console.print(table)
        console.print(Text(", ".join(f"{n} {status}" for status, n in result["counts"].items() if n) + "."))
        console.print()
        if result["env"]:
            console.print(Text(env_script(result["env"], "powershell" if sys.platform == "win32" else "bash")))
        for line in result["output"]:
            console.print(Text(line), soft_wrap=True)
        if args.out:
            console.print(Text(f"Written to {args.out}."))
    for index, prompt in enumerate(migrate.PROBES if answers else []):
        console.print(Text(f"\n{prompt}", style="bold"))
        for a in answers:
            console.print(Text(f"  {a['url']} ({a['model']}):", style="dim"))
            console.print(Text(f"  {a['answers'][index]}"))
    return 0


def _cmd_egress(args: argparse.Namespace) -> int:
    console, print_json = _out()
    result = egress.scan()
    ports = egress.listening()
    since, changes = egress.diff_since(result, ports)
    checks = egress.checklist(result, ports, load_config().auto_sync_hf)
    if args.json:
        print_json({**result, "ports": ports, "since": since, "changes": changes,
                    "checklist": [{"ok": ok, "text": text} for ok, text in checks]})
        return 0
    console.print("Where your AI programs can send data. Keys are never read, only whether one is set.\n")
    if result["entries"]:
        table = Table(box=box.SIMPLE_HEAD)
        for column in ("From", "Name", "What", "Leaves this PC"):
            table.add_column(column, overflow="fold")
        words = {True: ("yes", "yellow"), False: ("no", "green"), None: ("cannot tell", "dim")}
        for e in result["entries"]:
            what = {"key": "a key is set", "address": e["detail"], "program": f"runs {e['detail']}", "setting": "set"}[e["kind"]]
            table.add_row(Text(e["where"]), Text(e["name"]), Text(what), Text(*words[e["leaves"]]))
        console.print(table)
    else:
        console.print("No key, address or connector found in the files looked at.")
    for port in ports or []:
        reach = "reachable from your network" if port["from_network"] else "this PC only"
        console.print(Text(f"Port {port['port']} open ({port['program']}): {reach}.", style="yellow" if port["from_network"] else ""))
    console.print(Text("\nBefore working without a network:", style="bold"))
    for ok, text in checks:
        mark = {True: ("done ", "green"), False: ("to do", "yellow"), None: ("check", "dim")}[ok]
        console.print(Text.assemble("  ", mark, "  ", text))
    if since:
        console.print(Text(f"\nSince the scan of {since}:", style="bold"))
        for line in changes or ["nothing changed."]:
            console.print(Text(f"  {line}"))
    console.print(Text(f"\n{len(result['looked_at'])} settings file(s) read; --json lists them. Not covered: what each program "
                       "sends on its own (updates, telemetry).", style="dim"))
    return 0


def _cmd_docs(args: argparse.Namespace) -> int:
    console, print_json = _out()
    with console.status("Reading the folder") if not args.json else nullcontext():
        report = docs_preflight.preflight(Path(args.folder), args.context)
    sample = report.pop("sample")
    report["indexing"] = docs_preflight.measure_embedding(args.url, sample, report["chunks"]) if args.url else None
    if args.json:
        print_json(report)
        return 0
    console.print(Text(f"{report['files']:,} files, {report['readable']:,} with text that can be read."))
    console.print(Text(", ".join(f"{kind} {n}" for kind, n in list(report["types"].items())[:8]), style="dim"))
    for label, value in (("PDF(s) with pictures only, to pass through OCR first", len(report["scanned_pdfs"])),
                         ("duplicate file(s), counted once", len(report["duplicates"])), ("password-protected", report["locked"]),
                         ("unreadable", report["unreadable"]), ("of a type that is not text", report["other"])):
        if value:
            console.print(Text(f"  {value} {label}", style="yellow"))
    for name in report["scanned_pdfs"][:5]:
        console.print(Text(f"    {name}", style="dim"))
    if not report["tokens"]:
        console.print("No text to index.")
        return 0
    shares = ", ".join(f"{language.NAMES.get(k, k)} {v:.0%}" for k, v in report["languages"].items()) or "not recognised"
    embedder = report["embedder"]
    console.print(Text(f"\nLanguage: {shares}. About {report['tokens']:,} tokens, {report['chunks']:,} chunks of {report['chunk_tokens']} "
                       f"(overlap {report['overlap_tokens']}); index about {report['index_mib']:g} MiB."))
    console.print(Text(f"Search model: {embedder['name']} ({embedder['download_mib']} MiB, {embedder['repo']})."))
    console.print(Text(f"With a {report['context']:,}-token context, give the answer model the {report['top_k']} best chunks."))
    if report["indexing"]:
        console.print(Text(f"Indexing all of it: about {report['indexing']['seconds_for_all']:,} s "
                           f"({report['indexing']['chunks_per_second']} chunks a second, measured now on a sample)."))
    else:
        console.print("[dim]Indexing time not measured: start the search model and add --url <its address>.[/dim]")
    if report["questions"]:
        console.print(Text("\nIndex a few files first and ask these; the answer must come from the file named:", style="bold"))
        for question in report["questions"]:
            console.print(Text(f"  {question}"))
    console.print("[dim]Token count and sizes are estimates. Nothing was sent or changed.[/dim]")
    return 0


def _cmd_gpu_ad(args: argparse.Namespace) -> int:
    console, print_json = _out()
    from .cli import _resolve_hw

    if args.text:
        text = args.text
    elif args.file:
        text = Path(args.file).read_text(encoding="utf-8", errors="replace")
    else:
        if sys.stdin.isatty():
            console.print("Paste the advert, then an empty line:")
        lines = []
        for line in sys.stdin:
            if not line.strip() and lines and sys.stdin.isatty():
                break
            lines.append(line)
        text = "".join(lines)
    if not text.strip():
        raise ValueError("The advert is empty.")
    result = gpu_ad.audit(text[:20_000], _resolve_hw(args), args.price, args.vram)
    if args.json:
        print_json(result)
        return 0
    card = result["gpu"].upper() if result["gpu"] else "card not recognised"
    if result["vram_gib"]:
        memory = f"{result['vram_gib']:g} GiB"
    else:
        memory = f"memory unclear ({', '.join(map(str, result['vram_choices'])) or 'not stated'}): use --vram"
    colors = {"walk away": "red", "ask first": "yellow", "worth a test": "green"}
    console.print(Text.assemble((f"{result['verdict'].capitalize()}. ", f"bold {colors[result['verdict']]}"), result["why"]))
    console.print(Text(f"Advert: {card}, {memory}."))
    for label, key in (("On this PC now", "now"), ("With this card", "after")):
        if result[key]:
            console.print(Text(f"{label}: {result[key]['model']}, {result[key]['where']}, {result[key]['speed']}."))
    if result["price"]:
        per = f" ({result['price_per_gib']:g} per GiB of graphics memory)" if result["price_per_gib"] else ""
        console.print(Text(f"Asked price {result['price']:g}{per}; {result['price_note']}."))
    for flag in result["flags"]:
        console.print(Text(f"  \"{flag['found']}\": {flag['why']}", style="red" if flag["level"] == "stop" else "yellow"))
    for title, key in (("Fits your PC?", "compatibility"), ("Ask the seller", "questions"), ("Before paying", "tests")):
        console.print(Text(f"\n{title}", style="bold"))
        for line in result[key]:
            console.print(Text(f"  {line}"))
    return 0


def _cmd_devices(args: argparse.Namespace) -> int:
    console, print_json = _out()
    from .cli import _resolve_hw

    hw = _resolve_hw(args)
    with console.status("Looking for processors") if not args.json else nullcontext():
        result = devices.advise(hw, devices.detect_npus())
    if args.json:
        print_json(result)
        return 0
    names = ", ".join(n["name"] for n in result["npus"]) or "none found"
    console.print(Text(f"Neural processor (NPU): {names}."))
    table = Table(box=box.SIMPLE_HEAD)
    for column in ("Task", "Use", "Why"):
        table.add_column(column, overflow="fold")
    for row in result["tasks"]:
        table.add_row(row["task"], Text(row["use"]), Text(row["why"]))
    console.print(table)
    for item in result["avoid"]:
        console.print(Text(item["text"], style="yellow"))
        if item["source"]:
            console.print(Text(f"  {item['source']} (read {result['checked_on']})", style="dim"), soft_wrap=True)
    console.print("[dim]Advertised TOPS are not used: they say nothing about these limits.[/dim]")
    return 0


def _cmd_tiers(args: argparse.Namespace) -> int:
    console, print_json = _out()
    from .cli import _resolve_hw

    hw = _resolve_hw(args)
    model, named = resolve_model(args.model, online=True)
    read_mbs = drive = None
    if not args.no_disk_test:
        with console.status("Timing the drive that holds your models") if not args.json else nullcontext():
            drives, _ = doctor.measured_drives(doctor.model_files())
        best = max((d for d in drives if d.get("read_mbs")), key=lambda d: len(d["models"]), default=None)
        if best:
            read_mbs, drive = best["read_mbs"], best["drive"]
    result = tiers.tiers(hw, model, args.quant or named, args.context, read_mbs)
    if args.json:
        print_json({**result, "drive": drive})
        return 0
    console.print(Text(f"{result['model']} {result['quant']}, {result['context']:,} tokens: file of {result['file_gib']} GiB.", style="bold"))
    for label, key in (("Graphics memory", "gpu_gib"), ("RAM", "ram_gib"), ("Read from disk while answering", "disk_gib")):
        console.print(Text(f"  {label}: {result[key]} GiB"))
    console.print(Text(f"  Layers on the card: {result['gpu_layers']}; speed {result['speed_estimate']} tokens a second (estimate)."))
    if result["load_seconds"] is not None:
        console.print(Text(f"  Loading the file takes {doctor.duration(result['file_gib'], read_mbs)} from {drive} ({read_mbs:,} MB/s, measured now)."))
    console.print(Text("llama-server flags: " + (" ".join(result["flags"]) or "none needed")), soft_wrap=True)
    for note in result["notes"]:
        console.print(Text(note, style="yellow"))
    return 0


def _cmd_sustain(args: argparse.Namespace) -> int:
    console, print_json = _out()
    server = find_server(args.url)
    battery = sustain.on_battery()
    label = args.label or ("on battery" if battery else "on mains")
    if not args.json:
        console.print(Text(f"{server.model} at {server.url}, {args.minutes:g} minutes, noted as '{label}'. No power limit is changed."))

    def show(sample: dict[str, Any]) -> None:
        if not args.json:
            extra = f", {sample['temperature']:g} °C, {sample['power']:g} W" if "temperature" in sample else ""
            console.print(Text(f"  {sample['seconds']:>5} s  {sample['tps']:g} tokens/s{extra}"))

    summary = sustain.summarize(sustain.run(server, args.minutes, show))
    earlier = sustain.record(label, server.model, summary)
    if args.json:
        print_json({"label": label, "model": server.model, **summary, "earlier": earlier[-10:]})
        return 0
    plateau = f"stable after {summary['plateau_after_seconds']} s" if summary["plateau_after_seconds"] is not None else "not stable yet: run longer"
    console.print(Text(f"Start {summary['start_tps']} tokens/s, end {summary['end_tps']}: {summary['kept']:.0%} kept, {plateau}.", style="bold"))
    for old in earlier[-5:]:
        console.print(Text(f"  {old['date']} {old['label']}: {old['start_tps']} -> {old['end_tps']} tokens/s", style="dim"))
    return 0


def _cmd_wanted(args: argparse.Namespace) -> int:
    console, print_json = _out()
    if getattr(args, "what", None):
        url = wanted.ask_url(args.what, args.done or "")
        if args.json:
            print_json({"ask_url": url})
            return 0
        console.print("Nothing is sent until you submit the form on GitHub:")
        console.print(Text(url, style="dim"), soft_wrap=True)
        return 0
    entries = load_wanted()
    if args.json:
        print_json({"requests": entries})
        return 0
    if not entries:
        console.print("No request yet. Add yours: wtl wanted ask \"what you need\" --done \"how to check it\"")
        return 0
    table = Table(box=box.SIMPLE_HEAD)
    for column in ("Wanted", "State", "Votes", "Pledges", "Where"):
        table.add_column(column, overflow="fold")
    for e in entries:
        where = e["deliverable"] or e["url"]
        table.add_row(Text(e["what"]), e["state"], str(e["votes"]), str(len(e["pledges"])), Text(where))
    console.print(table)
    console.print("To help, comment /pledge on the request; when done, comment /done <link>. No money is involved.")
    return 0


def register(sub: Any, cli_hw: Callable[[argparse.ArgumentParser], None]) -> None:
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

    blueprint = sub.add_parser("blueprint", help="Ready setups that are computed again for each PC")
    blueprint.set_defaults(func=_cmd_blueprint_list, json=False)
    actions = blueprint.add_subparsers(dest="action")
    listing = actions.add_parser("list", help="Built-in, shared and imported blueprints")
    listing.add_argument("--json", action="store_true", help="Output as JSON")
    listing.set_defaults(func=_cmd_blueprint_list)
    use = actions.add_parser("use", help="Compute a blueprint for this PC")
    use.add_argument("name")
    use.add_argument("--set", action="append", metavar="NAME=VALUE", help="Change an input (context=65536, app=ollama, ...)")
    use.add_argument("--out", help="Folder where to write the configuration files")
    use.add_argument("--force", action="store_true", help="Replace files that are already in --out")
    use.add_argument("--json", action="store_true", help="Output as JSON")
    cli_hw(use)
    use.set_defaults(func=_cmd_blueprint_use)
    bring = actions.add_parser("import", help="Keep a blueprint from a file or an https address")
    bring.add_argument("source")
    bring.set_defaults(func=_cmd_blueprint_import, json=False)
    share = actions.add_parser("share", help="Offer a blueprint to others")
    share.add_argument("name")
    share.add_argument("--json", action="store_true", help="Output as JSON")
    share.set_defaults(func=_cmd_blueprint_share)

    plan = sub.add_parser("plan", help="Chat, code and document search on one PC: together or in turns")
    plan.add_argument("roles", nargs="*", choices=["chat", "code", "search", []], help="Default: all three")
    plan.add_argument("--chat-context", type=int, default=8192, help="Context of the chat model (default: 8192)")
    plan.add_argument("--code-context", type=int, default=32768, help="Context of the code model (default: 32768)")
    plan.add_argument("--lang", default="en", help="Language of your documents (default: en)")
    plan.add_argument("--app", choices=["llama.cpp", "ollama"], default="llama.cpp", help="Program to write commands for")
    plan.add_argument("--measure-disk", action="store_true", help="Time your drive to say how long each change takes")
    plan.add_argument("--json", action="store_true", help="Output as JSON")
    cli_hw(plan)
    plan.set_defaults(func=_cmd_plan)

    lock = sub.add_parser("lock", help="Pin a working setup in wtl.lock, check it, upgrade it")
    lock_actions = lock.add_subparsers(dest="action", required=True)
    write = lock_actions.add_parser("write", help="Pin the setup of one or more blueprints on this PC")
    write.add_argument("--blueprint", action="append", required=True, help="Blueprint name (repeat for several)")
    write.add_argument("--offline", action="store_true", help="Do not ask Hugging Face for checksums")
    write.set_defaults(func=_cmd_lock_write)
    checking = lock_actions.add_parser("check", help="Compare this PC with the lock")
    checking.add_argument("--hash", action="store_true", help="Read every model file and compare its SHA-256 (slow on large files)")
    checking.add_argument("--restore", action="store_true", help="Write back the missing configuration files (wtl-config/)")
    checking.add_argument("--force", action="store_true", help="With --restore, also replace changed files")
    checking.set_defaults(func=_cmd_lock_check)
    upgrade = lock_actions.add_parser("upgrade", help="See which locked files changed on Hugging Face")
    upgrade.add_argument("--yes", action="store_true", help="Record the new files")
    upgrade.set_defaults(func=_cmd_lock_upgrade)
    for action in (write, checking, upgrade):
        action.add_argument("--file", default="wtl.lock", help="Lock file (default: wtl.lock)")
        action.add_argument("--json", action="store_true", help="Output as JSON")
    for action in (write, checking):
        cli_hw(action)

    outward = sub.add_parser("egress", help="Where your AI programs can send data, without reading any secret")
    outward.add_argument("--json", action="store_true", help="Output as JSON")
    outward.set_defaults(func=_cmd_egress)

    folder = sub.add_parser("docs", help="Check a folder before indexing it to chat with your documents")
    folder.add_argument("folder")
    folder.add_argument("--context", type=int, default=8192, help="Context of the model that will answer (default: 8192)")
    folder.add_argument("--url", help="Running embedding server, to measure the indexing time on a sample")
    folder.add_argument("--json", action="store_true", help="Output as JSON")
    folder.set_defaults(func=_cmd_docs)

    advert = sub.add_parser("gpu-ad", help="Check a used graphics card advert before paying")
    advert.add_argument("file", nargs="?", help="Text file holding the advert (default: paste it)")
    advert.add_argument("--text", help="The advert itself")
    advert.add_argument("--price", type=float, help="Asking price, in your currency")
    advert.add_argument("--vram", type=float, help="Graphics memory in GiB, when the advert is unclear")
    advert.add_argument("--json", action="store_true", help="Output as JSON")
    cli_hw(advert)
    advert.set_defaults(func=_cmd_gpu_ad)

    processors = sub.add_parser("devices", help="Which processor for which task (graphics card, NPU, processor)")
    processors.add_argument("--json", action="store_true", help="Output as JSON")
    cli_hw(processors)
    processors.set_defaults(func=_cmd_devices)

    split = sub.add_parser("tiers", help="How a large model splits across graphics memory, RAM and disk")
    split.add_argument("model", help="Catalog name, Hugging Face repository or .gguf file")
    split.add_argument("--quant", help="File version, e.g. Q4_K_M")
    split.add_argument("--context", type=int, help="Context length")
    split.add_argument("--no-disk-test", action="store_true", help="Do not time the drive")
    split.add_argument("--json", action="store_true", help="Output as JSON")
    cli_hw(split)
    split.set_defaults(func=_cmd_tiers)

    heat = sub.add_parser("sustain", help="How fast a running model stays after minutes of work")
    heat.add_argument("--url", help="Server address (default: the one that is running)")
    heat.add_argument("--minutes", type=float, default=10.0, help="How long to work (default: 10)")
    heat.add_argument("--label", help="cold, hot, battery, night... (default: mains or battery)")
    heat.add_argument("--json", action="store_true", help="Output as JSON")
    heat.set_defaults(func=_cmd_sustain)

    board = sub.add_parser("wanted", help="What people need: see it, ask for something")
    board.add_argument("--json", action="store_true", help="Output as JSON")
    board.set_defaults(func=_cmd_wanted, what=None)
    board_actions = board.add_subparsers(dest="action")
    ask = board_actions.add_parser("ask", help="Ask for something (opens a GitHub form to submit)")
    ask.add_argument("what")
    ask.add_argument("--done", help="How anyone can check it is done")
    ask.add_argument("--json", action="store_true", help="Output as JSON")
    ask.set_defaults(func=_cmd_wanted)

    moving = sub.add_parser("migrate", help="Move an Ollama or llama.cpp setup to another program, line by line")
    moving.add_argument("source", nargs="?", help="A Modelfile, or a file holding a llama-server command")
    moving.add_argument("--to", choices=migrate.TARGETS, default="llama.cpp", help="Program to move to (default: llama.cpp)")
    moving.add_argument("--out", help="Write the result to this file")
    moving.add_argument("--force", action="store_true", help="Replace --out if it exists")
    moving.add_argument("--probe", action="append", help="Ask a running server three fixed questions (repeat to compare two)")
    moving.add_argument("--json", action="store_true", help="Output as JSON")
    cli_hw(moving)
    moving.set_defaults(func=_cmd_migrate)
