"""The terminal banner: the website's blossom and handwritten wordmark, drawn with braille dots.

The two layers below were rasterised from the SVG paths of ``web_page.py``, so
the terminal and the website show the same artwork.
"""

from __future__ import annotations

import os
import sys

from rich.console import Console
from rich.text import Text

_WORD = (
    "",
    "",
    "                     ⢀⣤⡄                       ⣠⣤            ⢀⣤⣄ ⢀⣤⡄",
    "                    ⢰⡟⣼⠇          ⢠⡶      ⢰⡆  ⣾⢣⡿           ⢀⣾⢁⡿⢠⡿⢱⡏",
    "                   ⢀⣿⣼⠋          ⣠⣿⣁⣀   ⢀⣠⣿⣀⡀⣼⢧⡾⠁           ⣼⢃⡾⠁⣾⢡⡟",
    "        ⣠⣶⡄ ⢀⡄ ⢠⣄ ⢀⣼⢟⣥⣤⡀  ⣀⣤⣶⣤⡄ ⣻⣿⠋⠉⠉  ⠈⢻⣿⠉⠉⢡⣿⣿⣤⡀  ⣠⣤⣤     ⢰⣯⡟⠁⣸⣷⠟⢀⣤⣤⣠⣤⣤⣠⣤⣤",
    "      ⢀⡾⠋⣾⠃ ⣼⠃ ⢸⡟⠛⢫⣿⠟ ⣼⠇ ⣼⠟⠁⢠⡟ ⣰⣿⡏     ⢠⣿⠃ ⢠⣾⠏ ⣼⠃⢀⣾⣋⣴⠟    ⢀⡿⠋ ⣠⡿⠃⢠⡟⢁⣿⠋⢀⣿⠏⢀⣿",
    "        ⢸⡇⢀⣾⣿ ⣠⡟⠁ ⣼⠏ ⢰⡏⣠⣾⡏⢀⣴⣿⢁⣼⠋⣿ ⣠⡾   ⢿⡇⢀⣴⣿⠏ ⢰⡏⣠⣾⣟⠉⢀⣴⠟  ⠸⢻⡇⣠⡾⣿⠁⣰⠟ ⣾⠃ ⣼⠃ ⣼⢃⣠⡾",
    "        ⠈⠛⠋⠁⠙⠛⠉   ⠛  ⠈⠛⠉ ⠙⠛⠁⠙⠋⠁ ⠙⠛⠉    ⠈⠛⠋⠁⠋  ⠈⠛⠉ ⠙⠛⠋⠁    ⠈⠛⠋ ⠘⠛⠉ ⠘⠃  ⠋  ⠙⠛⠉",
    "",
    "",
)

_BLOSSOM = (
    "          ⡠⠖⢦⡞⠉⠉⠲⣄                                                        ⢠⣶⣶⡄",
    "         ⡼⠁      ⠈⣦⠤⠖⠒⠦⣄                                                  ⠘⠿⠛⠁",
    "        ⣀⣇⡀  ⢀⡄ ⢠⠎⣸     ⢀⡀",
    "     ⡤⠚⠉⠁⠹⣍⠓⢦⡀⢢⢀⡏⢠⠇     ⠈⢳",
    "    ⢸⡁    ⠈⠳⢄⡙⣞⣼⣠⣋⠄     ⢀⡞",
    "    ⢰⠚⠁                 ⠘",
    "    ⠘⡄",
    "                                                                                 ⢰⣲⡶",
    "                ⣄                                                                ⠈⠛⠛",
    " ⢜⣿⢷    ⠹⡄ ⢀⡀   ⢈⠿⢤⣀⣀⣀⡤⠃",
    " ⠈⠉⠉     ⠉⠓⠉⢇⣀⡠⠔⠋                                                    ⢠⣶⣶⡀",
)

_WIDTH = 84
_BLOSSOM_COLOR = "#8a455d"
_GRADIENT = ((255, 211, 225), (255, 163, 193), (255, 127, 168))  # Same stops as the website.


def _color(position: float) -> str:
    low, high = (0, 1) if position < 0.5 else (1, 2)
    share = position * 2 - low
    return "#" + "".join(f"{round(a + (b - a) * share):02x}" for a, b in zip(_GRADIENT[low], _GRADIENT[high]))


def _art() -> Text:
    out = Text()
    for word, blossom in zip(_WORD, _BLOSSOM):
        for column in range(max(len(word), len(blossom))):
            letter = word[column] if column < len(word) else " "
            petal = blossom[column] if column < len(blossom) else " "
            if letter != " ":
                out.append(letter, style=_color(column / _WIDTH))
            else:
                out.append(petal, style=_BLOSSOM_COLOR)
        out.append("\n")
    return out


def _can_draw(console: Console) -> bool:
    if console.width < _WIDTH or console.legacy_windows:
        return False
    # The classic Windows console has no braille glyphs; Windows Terminal and editors do.
    return sys.platform != "win32" or bool(os.environ.get("WT_SESSION") or os.environ.get("TERM_PROGRAM"))


def print_banner(console: Console, version: str) -> bool:
    """Greet in an interactive terminal; print nothing when piped, quiet or ``WTL_NO_BANNER`` is set.

    Returns whether a banner was printed, so the caller does not repeat the name.
    """
    if console.quiet or not console.is_terminal or os.environ.get("WTL_NO_BANNER"):
        return False
    unicode_ok = console.encoding.lower().startswith("utf")
    if unicode_ok and _can_draw(console):
        console.print(_art(), end="", soft_wrap=True)
        console.print(Text(f"v{version}".rjust(_WIDTH), style="dim"))
    else:
        flower = "✿" if unicode_ok else "*"
        console.print(Text.assemble((f"{flower} What The LLM", "bold #ff7fa8"), (f"  v{version}", "dim")))
    return True
