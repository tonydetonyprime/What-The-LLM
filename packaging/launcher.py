"""What the Windows program runs: the dashboard when double-clicked, ``wtl`` with arguments."""

from __future__ import annotations

import sys

from local_ai_fit.cli import main


def run() -> int:
    if sys.argv[1:]:
        return main(sys.argv[1:])
    print("What The LLM is starting. Your browser opens in a moment; close this window to stop.")
    try:
        code = main(["web"])
    except Exception as exc:  # The window would vanish with the message otherwise.
        print(f"Error: {exc}")
        code = 1
    if code not in (0, 130):
        input("Press Enter to close this window.")
    return code


if __name__ == "__main__":
    raise SystemExit(run())
