#!/usr/bin/env bash
# Stop the background Industrial Vision process started by start.sh.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PID_FILE="$ROOT/data/app.pid"

if [[ ! -f "$PID_FILE" ]]; then
  echo "Industrial Vision is not running (no PID file)."
  exit 0
fi

PID="$(cat "$PID_FILE" 2>/dev/null || true)"
if [[ -z "$PID" ]] || ! kill -0 "$PID" 2>/dev/null; then
  echo "Industrial Vision is not running (stale PID file removed)."
  rm -f "$PID_FILE"
  exit 0
fi

if [[ -r "/proc/$PID/cmdline" ]]; then
  if ! tr '\0' ' ' <"/proc/$PID/cmdline" | grep -q "industrial_vision.main"; then
    echo "error: PID $PID is not Industrial Vision; refusing to stop it." >&2
    echo "Remove $PID_FILE manually if it is stale." >&2
    exit 1
  fi
fi

echo "Stopping Industrial Vision (PID $PID)..."
kill -TERM "$PID" 2>/dev/null || true

for _ in $(seq 1 40); do
  if ! kill -0 "$PID" 2>/dev/null; then
    rm -f "$PID_FILE"
    echo "Stopped."
    exit 0
  fi
  sleep 0.5
done

echo "Process did not stop cleanly; sending SIGKILL."
kill -KILL "$PID" 2>/dev/null || true
sleep 0.5
rm -f "$PID_FILE"
echo "Stopped."
