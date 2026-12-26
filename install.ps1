# Installation en une commande (Windows PowerShell) pour local-ai-fit (`laf`)
$ErrorActionPreference = "Stop"
$RepoDir = Split-Path -Parent $MyInvocation.MyCommand.Path

if (Get-Command uv -ErrorAction SilentlyContinue) {
    Write-Host "Installation via uv tool install..." -ForegroundColor Cyan
    uv tool install --force --editable "$RepoDir"
} elseif (Get-Command pipx -ErrorAction SilentlyContinue) {
    Write-Host "Installation via pipx..." -ForegroundColor Cyan
    pipx install --force --editable "$RepoDir"
} else {
    Write-Host "Installation via pip..." -ForegroundColor Cyan
    python -m pip install --upgrade --editable "$RepoDir"
}

Write-Host "`nInstallation terminee ! Lancez: laf" -ForegroundColor Green
