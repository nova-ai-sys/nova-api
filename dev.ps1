# NOVA API - Development server launcher (Windows)
# Usage: .\dev.ps1
#
# The web UI lives in the nova-frontend repository and is started there.

Write-Host "`n  NOVA API Server" -ForegroundColor Cyan
Write-Host "  ===============" -ForegroundColor Cyan
Write-Host ""

Set-Location $PSScriptRoot
# This machine only, unless NOVA_ALLOW_LAN=true: the API has no login.
$apiHost = if ($env:NOVA_HOST) { $env:NOVA_HOST } elseif ($env:NOVA_ALLOW_LAN -in @('true', '1', 'yes', 'on')) { '0.0.0.0' } else { '127.0.0.1' }
uv run uvicorn api.main:app --reload --host $apiHost --port 8000 --reload-exclude .venv
