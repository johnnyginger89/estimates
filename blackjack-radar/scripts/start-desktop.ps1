# Blackjack Radar - desktop watcher launcher for Windows (PowerShell).
#
# Run this on YOUR OWN computer (Docker cannot see your screen). It creates a virtual environment,
# installs the backend with the screen-capture extra, builds the dashboard if Node.js is present,
# asks you to confirm that you are allowed to observe the windows you will mark, and starts the
# server on http://127.0.0.1:8000 (this computer only).
#
# Blackjack Radar only copies pixels of the screen regions you mark. It never logs in, clicks, types,
# navigates or opens casino pages, and never places bets.
#
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\start-desktop.ps1   (or double-click start-desktop.bat)
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$Venv = if ($env:BJR_VENV) { $env:BJR_VENV } else { Join-Path $Root ".venv-desktop" }
$Port = if ($env:PORT) { $env:PORT } else { "8000" }

function Say($msg) { Write-Host ""; Write-Host "== $msg" }

# Python 3.11+ (the "py" launcher first, then python)
$Py = $null
$candidates = @(@{ Exe = "py"; Args = @("-3") }, @{ Exe = "python"; Args = @() })
foreach ($cand in $candidates) {
    try {
        $pyArgs = $cand.Args
        & $cand.Exe @pyArgs -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" 2>$null
        if ($LASTEXITCODE -eq 0) { $Py = $cand; break }
    } catch { }
}
if (-not $Py) {
    Write-Host "Python 3.11 or newer is required. Install it from https://www.python.org/ (tick 'Add to PATH') and retry."
    exit 1
}

$VenvPy = Join-Path $Venv "Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    Say "Creating virtual environment in $Venv"
    $pyArgs = $Py.Args
    & $Py.Exe @pyArgs -m venv $Venv
}
Say "Installing Blackjack Radar (backend + screen capture)"
& $VenvPy -m pip install --upgrade pip | Out-Null
& $VenvPy -m pip install -e "$(Join-Path $Root 'backend')[desktop,fast]"
if ($LASTEXITCODE -ne 0) { Write-Host "Installation failed."; exit 1 }

if ($env:SKIP_FRONTEND_BUILD -ne "1") {
    $node = Get-Command node -ErrorAction SilentlyContinue
    $nodeOk = $false
    if ($node) { & node -e "process.exit(parseInt(process.versions.node) >= 20 ? 0 : 1)"; $nodeOk = ($LASTEXITCODE -eq 0) }
    if ($nodeOk) {
        Say "Building the dashboard"
        Push-Location (Join-Path $Root "frontend")
        & npm ci; if ($LASTEXITCODE -ne 0) { Pop-Location; exit 1 }
        & npm run build; if ($LASTEXITCODE -ne 0) { Pop-Location; exit 1 }
        Pop-Location
    } elseif (Test-Path (Join-Path $Root "frontend\dist\index.html")) {
        Say "Node.js 20+ not found: using the existing dashboard build in frontend\dist"
    } else {
        Say "Node.js 20+ not found: the dashboard cannot be built"
        Write-Host "The API will run, but http://127.0.0.1:$Port will not show the dashboard until it is built."
        Write-Host "Install Node.js 20 or newer (https://nodejs.org/) and run this script again."
    }
}

Say "Windows display scaling"
Write-Host "Regions are in physical screen pixels (Blackjack Radar is DPI-aware), also at 125 % / 150 % scaling."
Write-Host "Mark the regions on the snapshot in the dashboard; do not change the scaling or resolution afterwards"
Write-Host "(if you do, mark the regions again). Browser zoom does not matter, only what is on screen."

Say "Authorisation"
Write-Host "Blackjack Radar will take read-only screenshots of the screen regions you mark (casino windows you"
Write-Host "opened and logged in to yourself). Many casinos' terms prohibit software aids; observing with"
Write-Host "software may also be restricted where you live. Only continue if you are allowed to observe these"
Write-Host "windows this way. It never logs in, clicks, types, navigates or places bets."
$answer = Read-Host "Type YES to confirm and start"
if ($answer -cne "YES") { Write-Host "Not confirmed: nothing started."; exit 1 }

if (-not $env:BJR_PROVIDERS_ENABLED) { $env:BJR_PROVIDERS_ENABLED = "desktop" }
$env:BJR_DESKTOP_AUTHORIZED = "true"
Say "Starting Blackjack Radar on http://127.0.0.1:$Port (this computer only). Press Ctrl+C to stop."
Write-Host "Open http://127.0.0.1:$Port/screen to mark your table windows."
Set-Location (Join-Path $Root "backend")
& $VenvPy -m bjradar serve --host 127.0.0.1 --port $Port
