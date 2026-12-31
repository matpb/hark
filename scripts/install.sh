#!/usr/bin/env bash
# Installs hark (built here, or bundled in a release archive) as a systemd user service and runs `hark doctor`; rerun to upgrade. Downloads the default and VAD models unless --no-models is given.
# Also copies an archive's speaker-helper/ to ~/.local/lib/speaker-helper (previous kept as .prev); a failed health wait, model pull or doctor run restores the previous binary, unit and helper (with --no-models a doctor failure is only reported).
set -euo pipefail
cd "$(dirname "$0")/.."

PULL_MODELS=1
for arg in "$@"; do
  case "$arg" in
    --no-models) PULL_MODELS=0 ;;
    *) echo "usage: scripts/install.sh [--no-models]" >&2; exit 2 ;;
  esac
done

if [[ "${EUID:-$(id -u)}" -eq 0 ]]; then
  echo "refusing to run as root: hark is a per-user service, run scripts/install.sh as your own user" >&2
  exit 1
fi

BIN_DIR="$HOME/.local/bin"
UNIT_DIR="$HOME/.config/systemd/user"
CONF_DIR="$HOME/.config/hark"
CONFIG="$CONF_DIR/config.toml"
BIN="$BIN_DIR/hark"
UNIT="$UNIT_DIR/hark.service"
HEALTH_SECS="${HARK_INSTALL_HEALTH_SECS:-60}"
# Inside a release archive (no Cargo.toml, hark beside scripts/) the bundled binary is installed, nothing is built.
if [[ -z "${HARK_INSTALL_BIN:-}" && ! -f Cargo.toml && -x ./hark ]]; then HARK_INSTALL_BIN=./hark; fi
SRC_BIN="${HARK_INSTALL_BIN:-target/release/hark}"
# A release archive carries speaker-helper/ beside scripts/; a repo checkout does not.
HELPER_SRC=""
if [[ -f speaker-helper/speaker-helper ]]; then HELPER_SRC="$PWD/speaker-helper"; fi
HELPER_DIR="$HOME/.local/lib/speaker-helper"

if ! command -v ffmpeg >/dev/null; then
  echo "missing required tool: ffmpeg (hark decodes audio with it); install it with your package manager, for example sudo apt install ffmpeg or sudo dnf install ffmpeg, then rerun scripts/install.sh" >&2
  exit 1
fi
tools=(systemctl timeout)
[[ -z "${HARK_INSTALL_BIN:-}" ]] && tools+=(cargo cmake glslc)
for tool in "${tools[@]}"; do
  command -v "$tool" >/dev/null || { echo "missing required tool: $tool (see docs/install.md)" >&2; exit 1; }
done

if [[ -z "${HARK_INSTALL_BIN:-}" ]]; then
  echo "== build"
  cargo build --release --features vulkan
fi

echo "== install"
mkdir -p "$BIN_DIR" "$UNIT_DIR" "$CONF_DIR"

# Copies $1 to $2 through a temp file in the target directory, so the target is never half-written.
place() {
  local src="$1" dst="$2" mode="$3" tmp
  tmp="$(dirname "$dst")/.$(basename "$dst").new.$$"
  cp "$src" "$tmp"
  chmod "$mode" "$tmp"
  mv -f "$tmp" "$dst"
}

# Stages the helper next to its final place, keeps the one in use as .prev and renames the new one into place.
install_helper() {
  mkdir -p "$(dirname "$HELPER_DIR")"
  rm -rf "$HELPER_DIR.new"
  cp -a "$HELPER_SRC" "$HELPER_DIR.new"
  chmod +x "$HELPER_DIR.new/speaker-helper"
  if [[ -e "$HELPER_DIR" ]]; then
    rm -rf "$HELPER_DIR.prev"
    mv "$HELPER_DIR" "$HELPER_DIR.prev"
    had_helper=1
  fi
  mv "$HELPER_DIR.new" "$HELPER_DIR"
  new_helper=1
}

had_bin=0
had_unit=0
had_helper=0
new_helper=0
if [[ -e "$BIN" ]]; then place "$BIN" "$BIN.prev" 755; had_bin=1; fi
if [[ -e "$UNIT" ]]; then place "$UNIT" "$UNIT.prev" 644; had_unit=1; fi

place "$SRC_BIN" "$BIN" 755
echo "binary: $BIN"
place scripts/hark.service "$UNIT" 644
echo "unit: $UNIT"
if [[ -n "$HELPER_SRC" ]]; then
  install_helper
  echo "speaker-helper: $HELPER_DIR"
fi

if [[ -e "$CONFIG" ]]; then
  echo "config: $CONFIG kept"
else
  cp scripts/config.example.toml "$CONFIG"
  echo "config: $CONFIG written (commented defaults)"
fi

# Healthy means `status` of the installed binary gets an answer; it reads the address and key from the config.
# On failure HEALTH_ERROR holds what status last said, which names the address it asked.
wait_healthy() {
  local end=$((SECONDS + HEALTH_SECS)) out
  HEALTH_ERROR=""
  while (( SECONDS < end )); do
    if out="$(timeout 5 "$BIN" status --config "$CONFIG" 2>&1)"; then
      HEALTH="$(grep -m1 '^status:' <<<"$out" || true)"
      return 0
    fi
    if [[ -n "$out" ]]; then HEALTH_ERROR="$out"; fi
    if [[ "$(systemctl --user is-active hark.service || true)" == failed ]]; then return 1; fi
    sleep 0.5
  done
  return 1
}

restart_service() {
  systemctl --user daemon-reload
  systemctl --user enable hark.service
  systemctl --user restart hark.service
}

rollback() {
  echo "rolling back to the previous install" >&2
  if (( had_bin )); then place "$BIN.prev" "$BIN" 755; fi
  if (( had_unit )); then place "$UNIT.prev" "$UNIT" 644; fi
  if (( new_helper )); then
    rm -rf "$HELPER_DIR"
    if (( had_helper )); then cp -a "$HELPER_DIR.prev" "$HELPER_DIR"; fi
  fi
  if (( had_bin )); then
    # A crash loop can leave the unit at its start limit, which refuses a restart.
    systemctl --user reset-failed hark.service >/dev/null 2>&1 || true
    restart_service || true
    if wait_healthy; then
      echo "the previous version is running again" >&2
    else
      echo "the previous version did not become healthy either; see journalctl --user -u hark.service" >&2
    fi
  else
    systemctl --user disable --now hark.service >/dev/null 2>&1 || true
    echo "there was no previous version; hark.service is stopped and disabled" >&2
  fi
}

echo "== service"
# With Type=notify the restart exits 1 when hark dies before READY, so the health wait decides.
restart_service || echo "restarting hark.service failed; checking whether hark comes up anyway" >&2
echo "waiting for hark to answer"
if ! wait_healthy; then
  echo "hark did not become healthy within ${HEALTH_SECS} s${HEALTH_ERROR:+: $HEALTH_ERROR}" >&2
  echo "recent log:" >&2
  journalctl --user -u hark.service -n 30 --no-pager >&2 || true
  rollback
  exit 1
fi
echo "health: ${HEALTH#status: }"

if (( PULL_MODELS )); then
  echo "== models"
  echo "downloading the default and VAD models (large-v3-turbo is about 1.6 GB)"
  if ! "$BIN" models pull --defaults --config "$CONFIG"; then
    echo "downloading the models failed; check the network and rerun scripts/install.sh (or use --no-models and put the model files in the models directory yourself)" >&2
    rollback
    exit 1
  fi
fi

echo "== doctor"
if ! "$BIN" doctor --config "$CONFIG"; then
  if (( ! PULL_MODELS )); then
    echo "hark is installed, but hark doctor failed (above); nothing was rolled back. Fetch the models with: $BIN models pull --defaults --config $CONFIG"
    exit 0
  fi
  echo "hark doctor reported a failure after the upgrade" >&2
  rollback
  exit 1
fi
