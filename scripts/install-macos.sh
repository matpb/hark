#!/usr/bin/env bash
# Installs hark as a per-user LaunchAgent (com.matpb.hark); expects a built binary, rerun to upgrade.
# Touches only ~/.local/bin/hark, ~/.local/lib/speaker-helper (from a release archive, previous kept as .prev) and ~/Library/LaunchAgents/com.matpb.hark.plist, plus the models it downloads unless --no-models is given.
set -euo pipefail
cd "$(dirname "$0")/.."

PULL_MODELS=1
for arg in "$@"; do
  case "$arg" in
    --no-models) PULL_MODELS=0 ;;
    *) echo "usage: scripts/install-macos.sh [--no-models]" >&2; exit 2 ;;
  esac
done

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "scripts/install-macos.sh is for macOS; use scripts/install.sh on Linux" >&2
  exit 1
fi
if [[ "${EUID:-$(id -u)}" -eq 0 ]]; then
  echo "refusing to run as root: hark is a per-user agent" >&2
  exit 1
fi

LABEL="com.matpb.hark"
# Inside a release archive (no Cargo.toml, hark beside scripts/) the bundled binary is installed.
if [[ -z "${HARK_INSTALL_BIN:-}" && ! -f Cargo.toml && -x ./hark ]]; then HARK_INSTALL_BIN=./hark; fi
SRC_BIN="${HARK_INSTALL_BIN:-target/release/hark}"
# A release archive carries speaker-helper/ beside scripts/; a repo checkout does not.
HELPER_SRC=""
if [[ -f speaker-helper/speaker-helper ]]; then HELPER_SRC="$PWD/speaker-helper"; fi
HELPER_DIR="$HOME/.local/lib/speaker-helper"
BIN_DIR="$HOME/.local/bin"
AGENT_DIR="$HOME/Library/LaunchAgents"
PLIST="$AGENT_DIR/$LABEL.plist"
DOMAIN="gui/$(id -u)"
HEALTH_SECS="${HARK_INSTALL_HEALTH_SECS:-60}"

[[ -x "$SRC_BIN" ]] || { echo "no binary at $SRC_BIN; build with: cargo build --release --features metal" >&2; exit 1; }
command -v ffmpeg >/dev/null || echo "warning: ffmpeg is not on PATH; hark needs it to decode anything but plain WAV. Install it with: brew install ffmpeg" >&2

mkdir -p "$BIN_DIR" "$AGENT_DIR" "$HOME/Library/Logs"
tmp="$BIN_DIR/.hark.new.$$"
cp "$SRC_BIN" "$tmp"
chmod 755 "$tmp"
mv -f "$tmp" "$BIN_DIR/hark"
# Downloaded binaries carry a quarantine flag that makes Gatekeeper refuse them.
xattr -d com.apple.quarantine "$BIN_DIR/hark" 2>/dev/null || true
echo "binary: $BIN_DIR/hark"

# Same swap as the Linux installer: stage, keep the previous one as .prev, rename into place; the config is not touched.
if [[ -n "$HELPER_SRC" ]]; then
  mkdir -p "$(dirname "$HELPER_DIR")"
  rm -rf "$HELPER_DIR.new"
  cp -a "$HELPER_SRC" "$HELPER_DIR.new"
  chmod +x "$HELPER_DIR.new/speaker-helper"
  xattr -dr com.apple.quarantine "$HELPER_DIR.new" 2>/dev/null || true
  if [[ -e "$HELPER_DIR" ]]; then
    rm -rf "$HELPER_DIR.prev"
    mv "$HELPER_DIR" "$HELPER_DIR.prev"
  fi
  mv "$HELPER_DIR.new" "$HELPER_DIR"
  echo "speaker-helper: $HELPER_DIR"
fi

sed "s|@HOME@|$HOME|g" scripts/macos/$LABEL.plist > "$PLIST"
chmod 644 "$PLIST"
echo "agent: $PLIST"

if launchctl print "$DOMAIN/$LABEL" >/dev/null 2>&1; then
  launchctl bootout "$DOMAIN/$LABEL" || true
  # bootout returns before the job is gone; bootstrap fails with error 5 until it is.
  for _ in $(seq 1 50); do
    launchctl print "$DOMAIN/$LABEL" >/dev/null 2>&1 || break
    sleep 0.2
  done
fi
launchctl bootstrap "$DOMAIN" "$PLIST"
echo "loaded $DOMAIN/$LABEL; log: $HOME/Library/Logs/hark.log"

# Prints the agent's pid while launchd reports it running, nothing otherwise.
agent_pid() {
  local out
  out="$(launchctl print "$DOMAIN/$LABEL" 2>/dev/null)" || return 0
  grep -q '^[[:space:]]*state = running$' <<<"$out" || return 0
  sed -n 's/^[[:space:]]*pid = \([0-9][0-9]*\)$/\1/p' <<<"$out" | head -n 1
}

if (( PULL_MODELS )); then
  # `status` reads the address and key from the config and succeeds when any hark answers there, so the agent must also stay up.
  echo "waiting for hark to answer"
  healthy=0
  answered=0
  last_error=""
  end=$((SECONDS + HEALTH_SECS))
  while (( SECONDS < end )); do
    # macOS has no timeout(1); perl's alarm ends a status call that gets no answer.
    if out="$(perl -e 'alarm 5; exec @ARGV or exit 127' "$BIN_DIR/hark" status 2>&1)"; then
      answered=1
      # A restart loop shows running for a moment: the same pid must still be there 1 s later.
      pid="$(agent_pid)"
      if [[ -n "$pid" ]]; then
        sleep 1
        if [[ "$(agent_pid)" == "$pid" ]]; then healthy=1; break; fi
      fi
    elif [[ -n "$out" ]]; then
      last_error="$out"
    fi
    sleep 0.5
  done
  if (( ! healthy && answered )); then
    echo "hark did not become healthy within ${HEALTH_SECS} s: another program answers as hark at the configured address, and $LABEL is not running; stop it, then rerun scripts/install-macos.sh" >&2
    exit 1
  fi
  if (( ! healthy )); then
    echo "hark did not answer within ${HEALTH_SECS} s${last_error:+: $last_error}; see $HOME/Library/Logs/hark.log" >&2
    exit 1
  fi
  echo "downloading the default and VAD models (large-v3-turbo is about 1.6 GB)"
  "$BIN_DIR/hark" models pull --defaults || {
    echo "downloading the models failed; rerun scripts/install-macos.sh, or use --no-models and put the model files in the models directory yourself" >&2
    exit 1
  }
fi

case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *)
    echo "$BIN_DIR is not on your PATH; add it for zsh with this line, then open a new terminal:"
    echo '  echo '\''export PATH="$HOME/.local/bin:$PATH"'\'' >> ~/.zshrc'
    ;;
esac
