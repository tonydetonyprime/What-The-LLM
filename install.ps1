# One-command Windows PowerShell installer for What The LLM (`wtl` / `laf`)
$ErrorActionPreference = "Stop"
$RepoDir = Split-Path -Parent $MyInvocation.MyCommand.Path

if (Get-Command uv -ErrorAction SilentlyContinue) {
    Write-Host "Installing via uv tool install..." -ForegroundColor Cyan
    uv tool install --force --editable "$RepoDir"
} elseif (Get-Command pipx -ErrorAction SilentlyContinue) {
    Write-Host "Installing via pipx..." -ForegroundColor Cyan
    pipx install --force --editable "$RepoDir"
} else {
    Write-Host "Installing via pip..." -ForegroundColor Cyan
    python -m pip install --upgrade --editable "$RepoDir"
}

Write-Host "`nDone! Run: wtl  (or launch dashboard: wtl web)" -ForegroundColor Green
