#!/usr/bin/env bash
# Installs hark (built here, or bundled in a release archive) as a systemd user service and runs `hark doctor`; rerun to upgrade. Downloads the default and VAD models unless --no-models is given.
# Also copies an archive's speaker-helper/ to ~/.local/lib/speaker-helper (previous kept as .prev); a failed or interrupted replacement, health wait, model pull or doctor run restores the previous binary, unit and helper (with --no-models a doctor failure is only reported).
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
  echo "missing required tool: ffmpeg (hark decodes audio with it); install it with your package manager, for example sudo apt install ffmpeg or sudo dnf install ffmpeg-free, then rerun scripts/install.sh" >&2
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
  cp "$src" "$tmp" && chmod "$mode" "$tmp" && mv -f "$tmp" "$dst"
}

# Keeps the helper in use as .prev and renames the staged one into place.
install_helper() {
  if [[ -e "$HELPER_DIR" ]]; then
    rm -rf "$HELPER_DIR.prev"
    had_helper=1
    mv "$HELPER_DIR" "$HELPER_DIR.prev"
  fi
  new_helper=1
  mv "$HELPER_DIR.new" "$HELPER_DIR"
}

cleanup() {
  rm -f "$BIN_DIR"/.*.new.$$ "$UNIT_DIR"/.*.new.$$ "$CONF_DIR"/.*.new.$$
  if [[ -n "$HELPER_SRC" ]]; then rm -rf "$HELPER_DIR.new"; fi
}
trap cleanup EXIT

# Every source is staged before anything is replaced, so HARK_INSTALL_BIN may be hark.prev itself.
staged_bin="$BIN_DIR/.hark.staged.new.$$"
staged_unit="$UNIT_DIR/.hark.service.staged.new.$$"
staged_config="$CONF_DIR/.config.toml.staged.new.$$"
cp "$SRC_BIN" "$staged_bin"
chmod 755 "$staged_bin"
cp scripts/hark.service "$staged_unit"
chmod 644 "$staged_unit"
if [[ ! -e "$CONFIG" ]]; then cp scripts/config.example.toml "$staged_config"; fi
if [[ -n "$HELPER_SRC" ]]; then
  mkdir -p "$(dirname "$HELPER_DIR")"
  rm -rf "$HELPER_DIR.new"
  cp -a "$HELPER_SRC" "$HELPER_DIR.new"
  chmod +x "$HELPER_DIR.new/speaker-helper"
fi

had_bin=0
had_unit=0
had_helper=0
new_helper=0
if [[ -e "$BIN" ]]; then place "$BIN" "$BIN.prev" 755; had_bin=1; fi
if [[ -e "$UNIT" ]]; then place "$UNIT" "$UNIT.prev" 644; had_unit=1; fi

# Healthy means `status` of the installed binary gets an answer and hark.service is active, so another hark on the port does not count.
# On failure HEALTH_ERROR holds what status last said (it names the address it asked), or that only another program answered.
wait_healthy() {
  local end=$((SECONDS + HEALTH_SECS)) out answered=0
  HEALTH_ERROR=""
  while (( SECONDS < end )); do
    if out="$(timeout 5 "$BIN" status --config "$CONFIG" 2>&1)"; then
      # Type=notify: a hark that cannot bind never becomes active.
      if [[ "$(systemctl --user is-active hark.service || true)" == active ]]; then
        HEALTH="$(grep -m1 '^status:' <<<"$out" || true)"
        return 0
      fi
      answered=1
    elif [[ -n "$out" ]]; then
      HEALTH_ERROR="$out"
    fi
    if [[ "$(systemctl --user is-active hark.service || true)" == failed ]]; then break; fi
    sleep 0.5
  done
  if (( answered )); then
    HEALTH_ERROR="another program answers as hark at the configured address, and hark.service is not running; stop it, then rerun scripts/install.sh"
  fi
  return 1
}

restart_service() {
  systemctl --user daemon-reload
  systemctl --user enable hark.service
  systemctl --user restart hark.service
}

rollback() {
  trap - ERR
  trap '' INT TERM
  echo "rolling back to the previous install" >&2
  if (( had_bin )); then place "$BIN.prev" "$BIN" 755 || echo "could not restore $BIN from $BIN.prev" >&2; fi
  if (( had_unit )); then place "$UNIT.prev" "$UNIT" 644 || echo "could not restore $UNIT from $UNIT.prev" >&2; fi
  if (( had_helper )); then
    # Without a .prev the helper in use was never moved away.
    if [[ -e "$HELPER_DIR.prev" ]]; then
      { rm -rf "$HELPER_DIR" && cp -a "$HELPER_DIR.prev" "$HELPER_DIR"; } || echo "could not restore $HELPER_DIR from $HELPER_DIR.prev" >&2
    fi
  elif (( new_helper )); then
    rm -rf "$HELPER_DIR"
  fi
  trap - INT TERM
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

abort() {
  rollback
  exit 1
}

# From the first replacement until the service answers, a failure or an interrupt restores the previous install.
set -E
trap abort ERR INT TERM
mv -f "$staged_bin" "$BIN"
echo "binary: $BIN"
mv -f "$staged_unit" "$UNIT"
echo "unit: $UNIT"
if [[ -n "$HELPER_SRC" ]]; then
  install_helper
  echo "speaker-helper: $HELPER_DIR"
fi

if [[ -e "$CONFIG" ]]; then
  echo "config: $CONFIG kept"
else
  mv -f "$staged_config" "$CONFIG"
  echo "config: $CONFIG written (commented defaults)"
fi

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
trap - ERR INT TERM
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
