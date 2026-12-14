#!/usr/bin/env bash
# Start NOVA natively for development: the API (uvicorn --reload, :8000) and
# the web UI (Vite, :5173) from ../nova-frontend, in one terminal.
#
# Ctrl+C stops both, children included: each runs in its own process group
# (uvicorn's reloader and Vite both spawn workers), and the whole group is
# killed on exit, so nothing is left holding a port.
#
# Ollama is not started here -- it runs on its own (brew services start
# ollama); this only warns when it does not answer.

set -uo pipefail

API_DIR="$(cd "$(dirname "$0")/.." && pwd)"
UI_DIR="${NOVA_FRONTEND_DIR:-$API_DIR/../nova-frontend}"
OLLAMA_URL="${OLLAMA_BASE_URL:-http://localhost:11434}"

if [[ ! -f "$UI_DIR/package.json" ]]; then
  echo "✗ nova-frontend not found at $UI_DIR"
  echo "  Clone it next to nova-api, or set NOVA_FRONTEND_DIR."
  exit 1
fi

if ! curl -fsS -m 2 "$OLLAMA_URL/api/version" >/dev/null 2>&1; then
  echo "⚠ Ollama is not answering at $OLLAMA_URL."
  echo "  NOVA will start, but cannot reply until Ollama runs: brew services start ollama"
  echo ""
fi

if [[ ! -d "$UI_DIR/node_modules" ]]; then
  echo "→ Installing the web UI's dependencies (first run only)…"
  (cd "$UI_DIR" && npm install --no-audit --no-fund) || exit 1
fi

# Job control gives every background job its own process group.
set -m
pids=()

cleanup() {
  trap - INT TERM EXIT
  echo ""
  echo "→ Stopping NOVA…"
  for pid in "${pids[@]}"; do
    kill -TERM -- "-$pid" 2>/dev/null
  done
  # Give them a moment to exit cleanly, then make sure.
  sleep 1
  for pid in "${pids[@]}"; do
    kill -KILL -- "-$pid" 2>/dev/null
  done
  wait 2>/dev/null
  exit 0
}
trap cleanup INT TERM EXIT

# This machine only, unless the owner opts in: the API has no login.
# NOVA_ALLOW_LAN=true also makes Vite listen on the network (vite.config.ts).
case "${NOVA_ALLOW_LAN:-}" in
  true|1|yes|on) API_HOST="${NOVA_HOST:-0.0.0.0}" ;;
  *) API_HOST="${NOVA_HOST:-127.0.0.1}" ;;
esac

(cd "$API_DIR" && exec uv run uvicorn api.main:app --reload --host "$API_HOST" --port 8000 --reload-exclude .venv) &
pids+=($!)
(cd "$UI_DIR" && exec npm run dev) &
pids+=($!)

echo "→ NOVA is starting: API on http://localhost:8000, UI on the \"Local:\" address Vite prints"
echo "  (http://localhost:5173 unless that port is taken). Ctrl+C stops both."

# Stop everything as soon as either one exits (a crash should not leave the
# other running on its own).
while true; do
  for pid in "${pids[@]}"; do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "✗ A NOVA process exited; stopping the other one."
      exit 1
    fi
  done
  sleep 1
done
