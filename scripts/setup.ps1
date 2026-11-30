# One-time setup on Windows: venv, dependencies, vector index, model choice, .env. Safe to re-run.
# Usage (PowerShell):  .\scripts\setup.ps1               # picks an Ollama model for this hardware
#                      .\scripts\setup.ps1 gemma3:27b    # or name the model yourself
# If scripts are blocked:  powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
param([string]$Model = "")
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

if (-not (Test-Path ".venv\Scripts\python.exe")) { python -m venv .venv }
$py = ".venv\Scripts\python.exe"
& $py -m pip install --quiet -r requirements-dev.txt
if (-not (Test-Path "vector_db\active_index.json")) { & $py -m navigator.vector_search index }
& $py -m navigator.answer --selfcheck
if (-not (Test-Path ".env")) { Copy-Item .env.example .env }

$hasGpu = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue)
$hasOllama = [bool](Get-Command ollama -ErrorAction SilentlyContinue)
$envText = Get-Content .env -Raw
if ($hasOllama -and $envText -notmatch "(?m)^NAVIGATOR_LLM_MODEL=") {
    $chosen = if ($Model) { $Model } elseif ($hasGpu) { "gemma3:12b" } else { "gemma3:4b" }
    Write-Host "Ollama found. Pulling $chosen (GPU: $hasGpu)..."
    ollama pull $chosen
    Add-Content .env "`nNAVIGATOR_LLM_BASE=http://127.0.0.1:11434/v1`nNAVIGATOR_LLM_KEY=ollama`nNAVIGATOR_LLM_MODEL=$chosen"
    if (-not $hasGpu) { Write-Host "No NVIDIA GPU: gemma3:4b runs on CPU at ~15-25 s per answer." }
} elseif (-not $hasOllama -and $envText -notmatch "(?m)^NVIDIA_API_KEY=\S") {
    Write-Host "No Ollama found. Install it from https://ollama.com and re-run, or put a free key from"
    Write-Host "https://build.nvidia.com into .env as NVIDIA_API_KEY=..."
}

Write-Host ""
Write-Host "Setup done. Start the app with:"
Write-Host "    .venv\Scripts\python.exe -m navigator.server"
Write-Host "then open http://localhost:8008"
