#!/usr/bin/env bash
# Start Industrial Vision in the background and wait until the web UI answers.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PYTHON="$ROOT/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON="$(command -v python3)"
else
  echo "error: Python 3 was not found. Create .venv and install the project first." >&2
  exit 1
fi

# Make `python -m industrial_vision.main` work even before `pip install -e .`.
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

DATA_DIR="$ROOT/data"
PID_FILE="$DATA_DIR/app.pid"
LOG_FILE="$DATA_DIR/app.log"
mkdir -p "$DATA_DIR" "$DATA_DIR/samples"

is_our_process() {
  local pid="$1"
  [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null || return 1
  if [[ -r "/proc/$pid/cmdline" ]]; then
    tr '\0' ' ' <"/proc/$pid/cmdline" | grep -q "industrial_vision.main" || return 1
  fi
  return 0
}

if [[ -f "$PID_FILE" ]]; then
  OLD_PID="$(cat "$PID_FILE" 2>/dev/null || true)"
  if is_our_process "$OLD_PID"; then
    echo "Industrial Vision is already running (PID $OLD_PID)."
    echo "Use ./stop.sh first, or open the preview in your browser."
    exit 0
  fi
  rm -f "$PID_FILE"
fi

if ! "$PYTHON" -m industrial_vision.main --check-config "$@" >/dev/null 2>&1; then
  echo "Configuration check failed:" >&2
  "$PYTHON" -m industrial_vision.main --check-config "$@" >&2 || true
  exit 2
fi

if [[ ! -s "$ROOT/data/samples/sample.mp4" ]]; then
  echo "Generating the synthetic sample clip (first run only)..."
  "$PYTHON" "$ROOT/tools/make_synthetic_clip.py"
fi

read -r BIND_HOST PORT < <(
  "$PYTHON" - "$@" <<'PY'
import sys

from industrial_vision.config import load_configs
from industrial_vision.main import build_parser

args = build_parser().parse_args(sys.argv[1:])
app, _ = load_configs(args.config_dir)
print(f"{args.host or app.web.host} {args.port or app.web.port}")
PY
)

URL_HOST="$BIND_HOST"
if [[ "$BIND_HOST" == "0.0.0.0" || "$BIND_HOST" == "::" ]]; then
  URL_HOST="127.0.0.1"
fi
HEALTH_URL="http://${URL_HOST}:${PORT}/api/health"

echo "Starting Industrial Vision..."
nohup "$PYTHON" -m industrial_vision.main "$@" >"$LOG_FILE" 2>&1 &
APP_PID=$!
echo "$APP_PID" >"$PID_FILE"

READY=0
for _ in $(seq 1 60); do
  if ! kill -0 "$APP_PID" 2>/dev/null; then
    break
  fi
  if "$PYTHON" - "$HEALTH_URL" <<'PY'
import json
import sys
import urllib.request

try:
    with urllib.request.urlopen(sys.argv[1], timeout=1.0) as response:
        payload = json.load(response)
    raise SystemExit(0 if payload.get("status") in {"ok", "degraded"} else 1)
except Exception:
    raise SystemExit(1)
PY
  then
    READY=1
    break
  fi
  sleep 0.5
done

if [[ "$READY" -ne 1 ]]; then
  echo "error: the application did not become ready." >&2
  echo "Last log lines:" >&2
  tail -n 30 "$LOG_FILE" >&2 || true
  if kill -0 "$APP_PID" 2>/dev/null; then
    kill -TERM "$APP_PID" 2>/dev/null || true
    sleep 1
    kill -KILL "$APP_PID" 2>/dev/null || true
  fi
  rm -f "$PID_FILE"
  exit 1
fi

cat <<EOF

Industrial Vision is running.
  PID:      $APP_PID
  Preview:  http://${URL_HOST}:${PORT}/
  Health:   $HEALTH_URL
  Log:      $LOG_FILE
  Stop:     ./stop.sh
EOF
