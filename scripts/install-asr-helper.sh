#!/usr/bin/env bash
# Builds asr-helper (Cohere Transcribe) and installs it to ~/.local/lib/asr-helper, keeping the previous binary as .prev; HARK_INSTALL_ASR_HELPER=<path> installs that binary without building.
# --uninstall removes that folder. hark, its config and its service are never changed or restarted.
set -euo pipefail

UNINSTALL=0
for arg in "$@"; do
  case "$arg" in
    --uninstall) UNINSTALL=1 ;;
    *) echo "usage: scripts/install-asr-helper.sh [--uninstall]" >&2; exit 2 ;;
  esac
done

if [[ "${EUID:-$(id -u)}" -eq 0 ]]; then
  echo "refusing to run as root: asr-helper is installed per user, run scripts/install-asr-helper.sh as your own user" >&2
  exit 1
fi

HELPER_DIR="$HOME/.local/lib/asr-helper"
BIN="$HELPER_DIR/asr-helper"
CONFIG="$HOME/.config/hark/config.toml"
# A relative path is meant from where the script was called, so it is resolved before the cd.
SRC_BIN="${HARK_INSTALL_ASR_HELPER:-}"
if [[ -n "$SRC_BIN" && "$SRC_BIN" != /* ]]; then SRC_BIN="$PWD/$SRC_BIN"; fi
cd "$(dirname "$0")/.."

require() {
  local tool
  for tool in "$@"; do
    command -v "$tool" >/dev/null || { echo "missing required tool: $tool (see README requirements)" >&2; exit 1; }
  done
}

default_model() {
  python3 -I - "$CONFIG" <<'PY'
import sys, tomllib
with open(sys.argv[1], "rb") as f:
    print(tomllib.load(f).get("engine", {}).get("default_model", ""))
PY
}

if (( UNINSTALL )); then
  if [[ ! -e "$HELPER_DIR" ]]; then
    echo "nothing to remove: $HELPER_DIR does not exist"
    exit 0
  fi
  if [[ -e "$CONFIG" ]]; then
    require python3
    model="$(default_model)" || { echo "cannot read $CONFIG; $HELPER_DIR is kept" >&2; exit 1; }
    if [[ "$model" == cohere-transcribe-2 ]]; then
      echo "refusing to uninstall: $CONFIG has default_model = \"cohere-transcribe-2\"; change it and restart hark first" >&2
      exit 1
    fi
  fi
  rm -rf "$HELPER_DIR"
  echo "removed $HELPER_DIR"
  exit 0
fi

if [[ -z "$SRC_BIN" ]]; then
  require cargo cmake glslc python3
  echo "== build"
  cargo build --release --features vulkan --manifest-path asr-helper/Cargo.toml
  target_dir="$(cargo metadata --format-version 1 --no-deps --manifest-path asr-helper/Cargo.toml |
    python3 -I -c 'import json, sys; print(json.load(sys.stdin)["target_directory"])')"
  SRC_BIN="$target_dir/release/asr-helper"
fi

echo "== check"
if ! "$SRC_BIN" --version; then
  echo "$SRC_BIN --version failed; nothing was installed" >&2
  exit 1
fi

echo "== install"
mkdir -p "$HELPER_DIR"
trap 'rm -f "$HELPER_DIR"/.*.new.$$' EXIT

# Copies $1 to $2 through a temp file in the target directory, so the target is never half-written.
place() {
  local src="$1" dst="$2" mode="$3" tmp
  tmp="$(dirname "$dst")/.$(basename "$dst").new.$$"
  cp "$src" "$tmp"
  chmod "$mode" "$tmp"
  mv -f "$tmp" "$dst"
}

# The new binary is staged before .prev is written, so the source may be the .prev itself.
staged="$HELPER_DIR/.asr-helper.staged.new.$$"
cp "$SRC_BIN" "$staged"
chmod 755 "$staged"
if [[ -e "$BIN" ]]; then place "$BIN" "$BIN.prev" 755; fi
mv -f "$staged" "$BIN"

shopt -s nullglob
for license in asr-helper/LICENSE* asr-helper/COPYING* asr-helper/NOTICE* asr-helper/THIRD_PARTY*; do
  if [[ -f "$license" ]]; then place "$license" "$HELPER_DIR/$(basename "$license")" 644; fi
done

echo "asr-helper: $BIN"
echo "two steps remain:"
echo "  1. hark models pull cohere-transcribe-2"
echo "  2. in $CONFIG set default_model = \"cohere-transcribe-2\" under [engine], then restart hark"
