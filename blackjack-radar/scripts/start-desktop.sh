#!/usr/bin/env bash
# Blackjack Radar - desktop watcher launcher for macOS and Linux.
#
# Run this on YOUR OWN computer (Docker cannot see your screen). It creates a virtual environment,
# installs the backend with the screen-capture extra, builds the dashboard if Node.js is present,
# asks you to confirm that you are allowed to observe the windows you will mark, and starts the
# server on http://127.0.0.1:8000 (this computer only).
#
# Blackjack Radar only copies pixels of the screen regions you mark. It never logs in, clicks, types,
# navigates or opens casino pages, and never places bets.
#
# Options (environment variables): PYTHON (default python3), BJR_VENV (default .venv-desktop),
# PORT (default 8000), SKIP_FRONTEND_BUILD=1.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${BJR_VENV:-$ROOT/.venv-desktop}"
PY="${PYTHON:-python3}"
PORT="${PORT:-8000}"

say() { printf '\n== %s\n' "$*"; }

if ! command -v "$PY" >/dev/null 2>&1; then
  echo "Python 3.11 or newer is required (python3 not found). Install it from https://www.python.org/ and retry." >&2
  exit 1
fi
if ! "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'; then
  echo "Python 3.11 or newer is required; found $("$PY" -V 2>&1)." >&2
  exit 1
fi

if [ ! -x "$VENV/bin/python" ]; then
  say "Creating virtual environment in $VENV"
  "$PY" -m venv "$VENV"
fi
say "Installing Blackjack Radar (backend + screen capture)"
"$VENV/bin/python" -m pip install --upgrade pip >/dev/null
"$VENV/bin/python" -m pip install -e "$ROOT/backend[desktop,fast]"

if [ "${SKIP_FRONTEND_BUILD:-0}" != "1" ]; then
  if command -v npm >/dev/null 2>&1 && node -e 'process.exit(parseInt(process.versions.node) >= 20 ? 0 : 1)' 2>/dev/null; then
    say "Building the dashboard"
    (cd "$ROOT/frontend" && npm ci && npm run build)
  elif [ -f "$ROOT/frontend/dist/index.html" ]; then
    say "Node.js 20+ not found: using the existing dashboard build in frontend/dist"
  else
    say "Node.js 20+ not found: the dashboard cannot be built"
    echo "The API will run, but http://127.0.0.1:$PORT will not show the dashboard until it is built."
    echo "Install Node.js 20 or newer (https://nodejs.org/) and run this script again."
  fi
fi

case "$(uname -s)" in
  Darwin)
    say "macOS: Screen Recording permission"
    echo "macOS only lets programs read the screen with permission. The first capture fails or shows only the"
    echo "desktop wallpaper until you allow it: System Settings > Privacy & Security > Screen & System Audio Recording"
    echo "(older macOS: Screen Recording) > enable the app you run this script from (Terminal, iTerm, ...), then"
    echo "quit and reopen that app. Retina displays: regions are in points; capture is at full resolution."
    ;;
  Linux)
    if [ "${XDG_SESSION_TYPE:-}" = "wayland" ]; then
      say "Linux: Wayland session detected"
      echo "Screen capture with mss needs an X11 session (on Wayland it returns black frames or fails)."
      echo "Log out and choose an 'Xorg' / 'X11' session, then run this script again."
    fi
    ;;
esac

say "Authorisation"
echo "Blackjack Radar will take read-only screenshots of the screen regions you mark (casino windows you"
echo "opened and logged in to yourself). Many casinos' terms prohibit software aids; observing with"
echo "software may also be restricted where you live. Only continue if you are allowed to observe these"
echo "windows this way. It never logs in, clicks, types, navigates or places bets."
printf 'Type YES to confirm and start: '
read -r answer
if [ "$answer" != "YES" ]; then
  echo "Not confirmed: nothing started."
  exit 1
fi

export BJR_PROVIDERS_ENABLED="${BJR_PROVIDERS_ENABLED:-desktop}"
export BJR_DESKTOP_AUTHORIZED=true
say "Starting Blackjack Radar on http://127.0.0.1:$PORT (this computer only). Press Ctrl+C to stop."
echo "Open http://127.0.0.1:$PORT/screen to mark your table windows."
cd "$ROOT/backend"
exec "$VENV/bin/python" -m bjradar serve --host 127.0.0.1 --port "$PORT"
