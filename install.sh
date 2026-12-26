#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if command -v uv >/dev/null 2>&1; then
  uv tool install --force --editable "$REPO_DIR"
elif command -v pipx >/dev/null 2>&1; then
  pipx install --force --editable "$REPO_DIR"
else
  python3 -m pip install --upgrade --editable "$REPO_DIR"
fi

echo "Done! Run: wtl  (or launch dashboard: wtl web)"
