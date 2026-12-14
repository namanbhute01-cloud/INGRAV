#!/usr/bin/env bash
# One-time setup for INGRAV's permanent Google Drive archive.
#
# This installs the optional Drive dependencies, runs desktop OAuth for the
# configured archive account, creates/verifies INGRAV_ARCHIVE and its class
# folders, and writes the resulting STORAGE_DRIVE_* values to .env. After it
# succeeds once, normal starts use ./start.sh; setup.sh does not need to run
# again.
#
# Usage:
#   ./setup.sh
#   ./setup.sh --client ~/Downloads/client_secret_....json
#   ./setup.sh --reauth          # renew OAuth for the same account
#   ./setup.sh --reinit          # re-check/rebuild folders and rerun write test
#   ./setup.sh --no-browser      # print the OAuth URL (headless server)
#   ./setup.sh --no-install      # require the drive extra to be installed already
#
# Only the drive.file scope is requested. Credentials and tokens are written
# under data/credentials/ (or the paths already set in .env); .env and data/
# are ignored by Git.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

ENV_FILE="$ROOT/.env"
DEFAULT_ACCOUNT="datastorage846@gmail.com"
INSTALL_DEPS=1
FORCE_AUTH=0
FORCE_INIT=0
SKIP_WRITE_TEST=0
OPEN_BROWSER=1
CLIENT_SOURCE=""

usage() {
  cat <<'EOF'
One-time Google Drive archive setup for INGRAV.

Usage: ./setup.sh [options]

Options:
  --client PATH       copy a downloaded Desktop OAuth client JSON into place
  --reauth            force a fresh Google OAuth authorization
  --reinit            verify/rebuild folders and rerun the per-class write test
  --skip-write-test   create folders without uploading a test PNG per class
  --no-browser        print the OAuth URL instead of opening a browser
  --no-install        do not install the optional 'drive' dependencies
  -h, --help          show this help

First run:
  1. Create a Desktop app OAuth client in Google Cloud and enable Drive API.
  2. Run ./setup.sh --client /path/to/client_secret_....json
  3. Start INGRAV with ./start.sh

The script writes STORAGE_DRIVE_ROOT_FOLDER_ID, STORAGE_DRIVE_ENABLED and the
credential/token paths to .env. Re-running is safe; an existing token and root
folder are reused unless --reauth or --reinit is given. To use a different
Drive root, clear STORAGE_DRIVE_ROOT_FOLDER_ID in .env and run ./setup.sh.
EOF
}

log() { printf '%s\n' "$*"; }
warn() { printf 'warning: %s\n' "$*" >&2; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --client)
      [[ $# -ge 2 ]] || die "--client needs a path"
      CLIENT_SOURCE="$2"
      shift 2
      ;;
    --client=*)
      CLIENT_SOURCE="${1#*=}"
      shift
      ;;
    --reauth)
      FORCE_AUTH=1
      shift
      ;;
    --reinit)
      FORCE_INIT=1
      shift
      ;;
    --skip-write-test)
      SKIP_WRITE_TEST=1
      shift
      ;;
    --no-browser)
      OPEN_BROWSER=0
      shift
      ;;
    --no-install)
      INSTALL_DEPS=0
      shift
      ;;
    *)
      die "unknown option: $1 (try ./setup.sh --help)"
      ;;
  esac
done

log "INGRAV Google Drive archive setup"
log "Repository: $ROOT"

if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
  command -v python3 >/dev/null 2>&1 || die "Python 3 was not found"
  log "Creating .venv (first run)..."
  python3 -m venv "$ROOT/.venv" || die "could not create .venv"
fi
PYTHON="$ROOT/.venv/bin/python"
if ! "$PYTHON" -c 'import sys; raise SystemExit(0 if (3, 10) <= sys.version_info[:2] < (3, 13) else 1)'; then
  die "Python 3.10-3.12 is required (found $("$PYTHON" -V 2>&1))"
fi

if [[ "$INSTALL_DEPS" -eq 1 ]]; then
  if ! PYTHONPATH="$ROOT/src" "$PYTHON" -c \
    'import ingrav, googleapiclient, google_auth_oauthlib' >/dev/null 2>&1; then
    log "Installing the project with the optional 'drive' dependencies..."
    "$PYTHON" -m pip install -e '.[drive]' ||
      die "dependency installation failed; fix pip and rerun ./setup.sh"
  fi
elif ! PYTHONPATH="$ROOT/src" "$PYTHON" -c \
  'import ingrav, googleapiclient, google_auth_oauthlib' >/dev/null 2>&1; then
  die "Google Drive libraries are missing; rerun without --no-install"
fi

if [[ ! -f "$ENV_FILE" ]]; then
  [[ -f "$ROOT/.env.example" ]] || die ".env is missing and .env.example was not found"
  cp "$ROOT/.env.example" "$ENV_FILE"
  log "Created .env from .env.example."
fi

get_setting() {
  local key="$1" default="$2" value=""
  # Match the application: a real environment variable wins over .env, even
  # when it is set to an empty value.
  if [[ -v "$key" ]]; then
    printf '%s' "${!key}"
    return 0
  fi
  if [[ -f "$ENV_FILE" ]]; then
    value="$(sed -nE "s/^[[:space:]]*(export[[:space:]]+)?${key}[[:space:]]*=[[:space:]]*//p" "$ENV_FILE" | tail -n 1 || true)"
    value="${value%$'\r'}"
    value="${value#"${value%%[![:space:]]*}"}"
    value="${value%"${value##*[![:space:]]}"}"
    case "$value" in
      \"*\") value="${value:1:${#value}-2}" ;;
      \'*\') value="${value:1:${#value}-2}" ;;
    esac
  fi
  if [[ -n "$value" ]]; then
    printf '%s' "$value"
  else
    printf '%s' "$default"
  fi
}

resolve_path() {
  "$PYTHON" - "$1" "$ROOT" <<'PY'
import os
import sys

value = os.path.expanduser(sys.argv[1])
if not os.path.isabs(value):
    value = os.path.join(sys.argv[2], value)
print(os.path.normpath(value))
PY
}

same_path() {
  "$PYTHON" - "$1" "$2" <<'PY'
import os
import sys

left = os.path.realpath(os.path.expanduser(sys.argv[1]))
right = os.path.realpath(os.path.expanduser(sys.argv[2]))
raise SystemExit(0 if left == right else 1)
PY
}

CREDENTIALS_SETTING="$(get_setting STORAGE_DRIVE_CREDENTIALS_FILE "data/credentials/google_oauth_client.json")"
TOKEN_SETTING="$(get_setting STORAGE_DRIVE_TOKEN_FILE "data/credentials/google_token.json")"
ACCOUNT="$(get_setting STORAGE_DRIVE_ACCOUNT_EMAIL "$DEFAULT_ACCOUNT")"
ROOT_ID="$(get_setting STORAGE_DRIVE_ROOT_FOLDER_ID "")"
CREDENTIALS_FILE="$(resolve_path "$CREDENTIALS_SETTING")"
TOKEN_FILE="$(resolve_path "$TOKEN_SETTING")"

[[ -n "$ACCOUNT" && "$ACCOUNT" == *"@"* ]] ||
  die "STORAGE_DRIVE_ACCOUNT_EMAIL must be a valid email address"
mkdir -p "$(dirname "$CREDENTIALS_FILE")" "$(dirname "$TOKEN_FILE")"
chmod 700 "$(dirname "$CREDENTIALS_FILE")" "$(dirname "$TOKEN_FILE")" 2>/dev/null || true

if [[ -n "$CLIENT_SOURCE" ]]; then
  [[ -f "$CLIENT_SOURCE" ]] || die "OAuth client file not found: $CLIENT_SOURCE"
  if ! same_path "$CLIENT_SOURCE" "$CREDENTIALS_FILE"; then
    cp -- "$CLIENT_SOURCE" "$CREDENTIALS_FILE"
    log "Installed OAuth client JSON at $CREDENTIALS_FILE."
  fi
fi

if [[ ! -f "$CREDENTIALS_FILE" ]]; then
  cat >&2 <<EOF
error: OAuth client JSON not found at:
  $CREDENTIALS_FILE

Create the Desktop OAuth client once (about 5 minutes):
  1. Enable the Google Drive API:
     https://console.cloud.google.com/apis/library/drive.googleapis.com
  2. Configure the OAuth consent screen and add $ACCOUNT as a test user
     (or publish the app):
     https://console.cloud.google.com/auth/overview
  3. Create an OAuth client ID of type "Desktop app":
     https://console.cloud.google.com/apis/credentials
  4. Download the JSON and run:
     ./setup.sh --client /path/to/client_secret_....json

Only https://www.googleapis.com/auth/drive.file is requested. Never commit
the client JSON or the generated token.
EOF
  exit 2
fi
chmod 600 "$CREDENTIALS_FILE" 2>/dev/null || true

if ! "$PYTHON" - "$CREDENTIALS_FILE" <<'PY'
import json
import sys

try:
    with open(sys.argv[1], encoding="utf-8") as handle:
        payload = json.load(handle)
except (OSError, ValueError):
    raise SystemExit(1)
raise SystemExit(0 if isinstance(payload.get("installed"), dict) else 1)
PY
then
  die "$CREDENTIALS_FILE is not a Desktop app OAuth client JSON (missing 'installed')"
fi

DRIVE_CLI=("$PYTHON" -m ingrav.apps.cli.drive_cli)

# Setup commands must work before the archive is enabled in .env. The real
# environment wins over .env, so this also recovers from a half-written config.
run_setup_drive() {
  PYTHONPATH="$ROOT/src" STORAGE_DRIVE_ENABLED=false "${DRIVE_CLI[@]}" "$@"
}

if [[ ! -f "$TOKEN_FILE" || "$FORCE_AUTH" -eq 1 ]]; then
  log "Starting Google OAuth for $ACCOUNT..."
  AUTH_ARGS=(auth --credentials "$CREDENTIALS_FILE" --token "$TOKEN_FILE" --account "$ACCOUNT")
  if [[ "$OPEN_BROWSER" -eq 0 ]]; then
    AUTH_ARGS+=(--no-browser)
  fi
  if ! run_setup_drive "${AUTH_ARGS[@]}"; then
    die "OAuth authorization failed; .env was not changed"
  fi
else
  log "Existing OAuth token found; skipping auth (use --reauth to renew)."
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/ingrav-drive-setup.XXXXXX")"
INIT_JSON="$TMP_DIR/init.json"
cleanup() { rm -rf "$TMP_DIR"; }
trap cleanup EXIT

INIT_ARGS=(init --credentials "$CREDENTIALS_FILE" --token "$TOKEN_FILE" --account "$ACCOUNT")
if [[ -n "$ROOT_ID" ]]; then
  INIT_ARGS+=(--root-folder-id "$ROOT_ID")
fi
if [[ "$SKIP_WRITE_TEST" -eq 1 || ( -n "$ROOT_ID" && "$FORCE_INIT" -eq 0 ) ]]; then
  INIT_ARGS+=(--skip-write-test)
fi
if [[ -n "$ROOT_ID" && "$FORCE_INIT" -eq 0 ]]; then
  log "Existing archive root found; verifying folders and account access..."
else
  log "Creating/verifying INGRAV_ARCHIVE and its class folders..."
fi

set +e
run_setup_drive "${INIT_ARGS[@]}" >"$INIT_JSON"
INIT_STATUS=$?
set -e

if [[ "$INIT_STATUS" -ne 0 ]]; then
  [[ -s "$INIT_JSON" ]] && cat "$INIT_JSON" >&2 || true
  if [[ "$INIT_STATUS" -eq 2 ]]; then
    die "Drive setup failed during authentication/access. If the token is old, run ./setup.sh --reauth."
  fi
  die "Drive setup failed; .env was not changed"
fi

ROOT_ID="$("$PYTHON" - "$INIT_JSON" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    payload = json.load(handle)
print(str(payload.get("root_folder_id") or ""))
PY
)"
[[ -n "$ROOT_ID" ]] || die "Drive init did not return a root folder id"

"$PYTHON" - "$INIT_JSON" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    payload = json.load(handle)
print(f"Authorized account: {payload.get('account', '')}")
print(f"Archive root:       {payload.get('root_folder_id', '')}")
folders = payload.get("folders") or {}
if folders:
    print(f"Folders ready:      {', '.join(sorted(folders))}")
write_test = payload.get("write_test") or {}
if write_test:
    print(f"Write test:         {', '.join(f'{key}={value}' for key, value in sorted(write_test.items()))}")
PY

cp -p "$ENV_FILE" "$ENV_FILE.bak"
log "Backed up .env to $ENV_FILE.bak"

"$PYTHON" - "$ENV_FILE" "$ROOT_ID" "$CREDENTIALS_SETTING" "$TOKEN_SETTING" "$ACCOUNT" <<'PY'
import os
import re
import sys
import tempfile
from pathlib import Path

env_file = Path(sys.argv[1])
updates = {
    "STORAGE_DRIVE_ENABLED": "true",
    "STORAGE_DRIVE_ROOT_FOLDER_ID": sys.argv[2],
    "STORAGE_DRIVE_CREDENTIALS_FILE": sys.argv[3],
    "STORAGE_DRIVE_TOKEN_FILE": sys.argv[4],
    "STORAGE_DRIVE_ACCOUNT_EMAIL": sys.argv[5],
}
active = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=")
commented = re.compile(r"^#\s*([A-Za-z_][A-Za-z0-9_]*)\s*=")


def formatted(value: str) -> str:
    if not value:
        return ""
    if re.search(r"\s", value):
        return '"' + value.replace('"', '\\"') + '"'
    return value


lines = env_file.read_text(encoding="utf-8").splitlines()
output: list[str] = []
seen: set[str] = set()
had_drive_keys = False
for line in lines:
    match = active.match(line)
    if match is not None:
        key = match.group(1)
        if key.startswith("STORAGE_DRIVE_"):
            had_drive_keys = True
        if key in updates:
            if key not in seen:
                output.append(f"{key}={formatted(updates[key])}")
                seen.add(key)
            continue
        output.append(line)
        continue
    match = commented.match(line)
    if match is not None and match.group(1) in updates:
        key = match.group(1)
        if key not in seen:
            output.append(f"{key}={formatted(updates[key])}")
            seen.add(key)
        continue
    output.append(line)

missing = [key for key in updates if key not in seen]
if missing:
    if output and output[-1].strip():
        output.append("")
    if not had_drive_keys:
        output.append("# Permanent Google Drive archive (managed by ./setup.sh)")
    for key in missing:
        output.append(f"{key}={formatted(updates[key])}")

text = "\n".join(output).rstrip("\n") + "\n"
mode = env_file.stat().st_mode & 0o777
descriptor, temporary = tempfile.mkstemp(
    prefix=".env.", dir=str(env_file.parent), text=True
)
try:
    with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    os.chmod(temporary, mode)
    os.replace(temporary, env_file)
finally:
    if os.path.exists(temporary):
        os.unlink(temporary)
PY

if ! PYTHONPATH="$ROOT/src" "$PYTHON" - <<'PY'
from pathlib import Path

from ingrav.runtime.env import load_env_file
from ingrav.runtime.storage_config import load_storage_config

load_env_file(Path(".env"))
config = load_storage_config()
if not config.drive.enabled:
    raise SystemExit("archive is not enabled in .env")
if not config.drive.root_folder_id:
    raise SystemExit("root folder id is empty in .env")
print(f"Configuration loaded: account={config.drive.account_email}")
print(f"Archive root:         {config.drive.root_folder_id}")
print(f"Delete local after verification: {'yes' if config.drive.delete_local else 'no'}")
PY
then
  die "the updated .env did not validate; the previous file is at $ENV_FILE.bak"
fi

log ""
log "Drive archive setup complete."
log "  Account:        $ACCOUNT"
log "  Root folder id: $ROOT_ID"
log "  Configuration:  $ENV_FILE"
log "  Backup:         $ENV_FILE.bak"
log ""
if [[ -f "$ROOT/data/app.pid" ]] && kill -0 "$(cat "$ROOT/data/app.pid")" 2>/dev/null; then
  log "INGRAV is running. Restart it to start archiving:"
  log "  ./stop.sh && ./start.sh"
else
  log "Start INGRAV with:"
  log "  ./start.sh"
fi
log ""
log "Existing stored detections are queued automatically on the next start."
log "Check the archive later with: ingrav-drive status --remote"
