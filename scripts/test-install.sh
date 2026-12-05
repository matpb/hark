#!/usr/bin/env bash
# Runs scripts/install.sh and install-macos.sh against a fake HOME with stub systemctl, curl, launchctl and hark: root guard, upgrade, rollback and the speaker-helper copy.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
WORK="$(mktemp -d -t hark-install-test.XXXXXX)"
trap 'rm -rf "$WORK"' EXIT
STUBS="$WORK/stubs"
mkdir -p "$STUBS"

cat > "$STUBS/systemctl" <<'STUB'
#!/usr/bin/env bash
echo "$*" >> "$SANDBOX/systemctl.log"
case "$*" in
  *is-active*) echo active ;;
esac
exit 0
STUB
cat > "$STUBS/curl" <<'STUB'
#!/usr/bin/env bash
[[ -e "$SANDBOX/unhealthy" && ! -e "$SANDBOX/healed" ]] && exit 22
[[ -e "$SANDBOX/unhealthy_for_new" && "$(cat "$HOME/.local/bin/hark")" == *new* ]] && exit 22
echo '{"status":"ok","version":"0"}'
STUB
cat > "$STUBS/journalctl" <<'STUB'
#!/usr/bin/env bash
exit 0
STUB
chmod +x "$STUBS"/*

fail() { echo "FAIL: $*" >&2; exit 1; }

new_sandbox() {
  export SANDBOX="$WORK/$1"
  export HOME="$SANDBOX/home"
  rm -rf "$SANDBOX"
  mkdir -p "$HOME/.local/bin" "$HOME/.config/systemd/user" "$HOME/.config/hark"
  : > "$SANDBOX/systemctl.log"
  printf '#!/bin/sh\n# old\nexit 0\n' > "$HOME/.local/bin/hark"
  chmod +x "$HOME/.local/bin/hark"
  echo "[Service]  # old unit" > "$HOME/.config/systemd/user/hark.service"
  printf '[server]\nlisten = "127.0.0.1:18899"\n' > "$HOME/.config/hark/config.toml"
}

new_binary() { # $1 = doctor exit code, $2 = models pull exit code (default 0)
  printf '#!/bin/sh\n# new\nif [ "$1" = doctor ]; then exit %s; fi\nif [ "$1" = models ]; then echo "$*" >> "$SANDBOX/pull.log"; exit %s; fi\nexit 0\n' "$1" "${2:-0}" > "$WORK/hark-new"
  chmod +x "$WORK/hark-new"
}

run_install() {
  PATH="$STUBS:$PATH" HARK_INSTALL_BIN="$WORK/hark-new" HARK_INSTALL_HEALTH_SECS=2 \
    bash "${INSTALL_SCRIPT:-$ROOT/scripts/install.sh}" > "$SANDBOX/out.log" 2>&1
}

echo "== refuses to run as root"
if unshare -Ur true 2>/dev/null; then
  new_sandbox root
  if unshare -Ur env HOME="$HOME" PATH="$STUBS:$PATH" bash "${INSTALL_SCRIPT:-scripts/install.sh}" > "$SANDBOX/out.log" 2>&1; then
    fail "install.sh ran as root"
  fi
  grep -q "refusing to run as root" "$SANDBOX/out.log" || { cat "$SANDBOX/out.log"; fail "no root refusal message"; }
  grep -q "# old" "$HOME/.local/bin/hark" || fail "root run touched the binary"
  [[ ! -s "$SANDBOX/systemctl.log" ]] || fail "root run called systemctl"
else
  echo "skipped: no user namespaces"
fi

echo "== healthy upgrade keeps the previous binary and unit as .prev"
new_sandbox ok
new_binary 0
run_install || { cat "$SANDBOX/out.log"; fail "a healthy upgrade failed"; }
grep -q "# new" "$HOME/.local/bin/hark" || fail "new binary not installed"
grep -q "# old" "$HOME/.local/bin/hark.prev" || fail "no hark.prev"
grep -q "old unit" "$HOME/.config/systemd/user/hark.service.prev" || fail "no hark.service.prev"
grep -q "ExecStart" "$HOME/.config/systemd/user/hark.service" || fail "new unit not installed"
grep -q "^models pull --defaults --config $HOME/.config/hark/config.toml$" "$SANDBOX/pull.log" || { cat "$SANDBOX/pull.log"; fail "models were not pulled with --defaults"; }

echo "== --no-models skips the pull"
new_sandbox nomodels
new_binary 0
PATH="$STUBS:$PATH" HARK_INSTALL_BIN="$WORK/hark-new" HARK_INSTALL_HEALTH_SECS=2 \
  bash "${INSTALL_SCRIPT:-$ROOT/scripts/install.sh}" --no-models > "$SANDBOX/out.log" 2>&1 || { cat "$SANDBOX/out.log"; fail "--no-models install failed"; }
[[ ! -e "$SANDBOX/pull.log" ]] || fail "--no-models still pulled"

echo "== a failing model pull restores the previous binary and unit and exits non-zero"
new_sandbox pull
new_binary 0 1
if run_install; then fail "install succeeded although the model pull failed"; fi
grep -q "# old" "$HOME/.local/bin/hark" || { cat "$SANDBOX/out.log"; fail "binary not restored after a pull failure"; }
grep -q "downloading the models failed" "$SANDBOX/out.log" || fail "no pull failure message"
grep -q "rolling back" "$SANDBOX/out.log" || fail "no rollback message after a pull failure"

echo "== a failing doctor restores the previous binary and unit and exits non-zero"
new_sandbox doctor
new_binary 1
if run_install; then fail "install succeeded although doctor failed"; fi
grep -q "# old" "$HOME/.local/bin/hark" || { cat "$SANDBOX/out.log"; fail "binary not restored"; }
grep -q "old unit" "$HOME/.config/systemd/user/hark.service" || fail "unit not restored"
[[ "$(grep -c "restart hark.service" "$SANDBOX/systemctl.log")" == 2 ]] || { cat "$SANDBOX/systemctl.log"; fail "service not restarted after the rollback"; }
grep -q "rolling back" "$SANDBOX/out.log" || fail "no rollback message"

echo "== a service that never turns healthy is rolled back too"
new_sandbox health
new_binary 0
touch "$SANDBOX/unhealthy_for_new"
if run_install; then fail "install succeeded although the new version never became healthy"; fi
grep -q "# old" "$HOME/.local/bin/hark" || { cat "$SANDBOX/out.log"; fail "binary not restored after a health failure"; }
grep -q "did not become healthy" "$SANDBOX/out.log" || fail "no health failure message"
grep -q "previous version is running again" "$SANDBOX/out.log" || fail "rollback did not come back healthy"

echo "== a first install that fails leaves the service stopped"
new_sandbox first
rm -f "$HOME/.local/bin/hark" "$HOME/.config/systemd/user/hark.service"
new_binary 1
if run_install; then fail "first install succeeded although doctor failed"; fi
grep -q "disable --now hark.service" "$SANDBOX/systemctl.log" || fail "service not disabled after a failed first install"

# A fake release archive: scripts/ plus speaker-helper/ whose binary prints $1 (omitted when $1 is empty).
make_archive() { # $1 = helper marker, $2 = archive dir name
  local a="$WORK/$2"
  rm -rf "$a"
  mkdir -p "$a/scripts/macos"
  cp "$ROOT/scripts/install.sh" "$ROOT/scripts/install-macos.sh" "$ROOT/scripts/hark.service" "$ROOT/scripts/config.example.toml" "$a/scripts/"
  cp "$ROOT/scripts/macos/com.matpb.hark.plist" "$a/scripts/macos/"
  if [[ -n "$1" ]]; then
    mkdir -p "$a/speaker-helper/lib"
    printf '#!/bin/sh\necho %s\n' "$1" > "$a/speaker-helper/speaker-helper"
    chmod 644 "$a/speaker-helper/speaker-helper"
    echo "$1" > "$a/speaker-helper/lib/libfake.so.1"
    ln -s libfake.so.1 "$a/speaker-helper/lib/libfake.so"
    echo "licence" > "$a/speaker-helper/LICENSE"
  fi
  echo "$a"
}
helper_marker() { cat "$1/lib/libfake.so.1"; }

echo "== an archive with speaker-helper/ installs it to ~/.local/lib/speaker-helper and leaves the config alone"
new_sandbox helper1
new_binary 0
arch="$(make_archive helper-v1 arch1)"
cp "$HOME/.config/hark/config.toml" "$SANDBOX/config.before"
INSTALL_SCRIPT="$arch/scripts/install.sh" run_install || { cat "$SANDBOX/out.log"; fail "install with a helper failed"; }
H="$HOME/.local/lib/speaker-helper"
[[ -x "$H/speaker-helper" && "$("$H/speaker-helper")" == helper-v1 ]] || fail "helper binary missing or not executable"
[[ -L "$H/lib/libfake.so" && "$(helper_marker "$H")" == helper-v1 ]] || fail "helper lib/ not copied with its symlink"
[[ -f "$H/LICENSE" ]] || fail "helper LICENSE not copied"
[[ ! -e "$H.prev" && ! -e "$H.new" ]] || fail "unexpected .prev or .new after a first helper install"
grep -q "^speaker-helper: $H\$" "$SANDBOX/out.log" || { cat "$SANDBOX/out.log"; fail "no line saying where the helper went"; }
cmp -s "$HOME/.config/hark/config.toml" "$SANDBOX/config.before" || fail "the installer changed the config"

echo "== upgrading replaces the helper and keeps the previous one as .prev, replacing an older .prev"
arch="$(make_archive helper-v2 arch2)"
INSTALL_SCRIPT="$arch/scripts/install.sh" run_install || { cat "$SANDBOX/out.log"; fail "helper upgrade failed"; }
[[ "$(helper_marker "$H")" == helper-v2 && "$(helper_marker "$H.prev")" == helper-v1 ]] || fail "upgrade did not keep helper-v1 as .prev"
arch="$(make_archive helper-v3 arch3)"
INSTALL_SCRIPT="$arch/scripts/install.sh" run_install || { cat "$SANDBOX/out.log"; fail "second helper upgrade failed"; }
[[ "$(helper_marker "$H")" == helper-v3 && "$(helper_marker "$H.prev")" == helper-v2 && ! -e "$H.new" ]] || fail "second upgrade did not replace the older .prev"

echo "== a failing doctor restores the previous helper too"
new_sandbox helper2
mkdir -p "$HOME/.local/lib/speaker-helper/lib"
echo helper-old > "$HOME/.local/lib/speaker-helper/lib/libfake.so.1"
new_binary 1
arch="$(make_archive helper-new arch4)"
if INSTALL_SCRIPT="$arch/scripts/install.sh" run_install; then fail "install succeeded although doctor failed"; fi
[[ "$(helper_marker "$HOME/.local/lib/speaker-helper")" == helper-old ]] || { cat "$SANDBOX/out.log"; fail "previous helper not restored"; }
grep -q "# old" "$HOME/.local/bin/hark" || fail "binary not restored alongside the helper"

echo "== a failed first install removes the helper it just put in place"
new_sandbox helper3
rm -f "$HOME/.local/bin/hark" "$HOME/.config/systemd/user/hark.service"
new_binary 1
arch="$(make_archive helper-new arch5)"
if INSTALL_SCRIPT="$arch/scripts/install.sh" run_install; then fail "first install succeeded although doctor failed"; fi
[[ ! -e "$HOME/.local/lib/speaker-helper" ]] || fail "helper left behind after a failed first install"

echo "== an archive without speaker-helper/ installs as before and leaves an installed helper alone"
new_sandbox nohelper
mkdir -p "$HOME/.local/lib/speaker-helper/lib"
echo helper-keep > "$HOME/.local/lib/speaker-helper/lib/libfake.so.1"
new_binary 0
arch="$(make_archive "" arch6)"
INSTALL_SCRIPT="$arch/scripts/install.sh" run_install || { cat "$SANDBOX/out.log"; fail "install without a helper failed"; }
grep -q "# new" "$HOME/.local/bin/hark" || fail "new binary not installed"
[[ "$(helper_marker "$HOME/.local/lib/speaker-helper")" == helper-keep && ! -e "$HOME/.local/lib/speaker-helper.prev" ]] || fail "an archive without a helper touched the installed one"
! grep -q "speaker-helper:" "$SANDBOX/out.log" || fail "printed a helper line without a helper"

echo "== install-macos.sh copies the helper the same way (stubbed Darwin)"
cat > "$STUBS/uname" <<'STUB'
#!/usr/bin/env bash
[[ "${1:-}" == "-s" ]] && { echo Darwin; exit 0; }
exec /usr/bin/uname "$@"
STUB
cat > "$STUBS/launchctl" <<'STUB'
#!/usr/bin/env bash
case "$1" in print) exit 1 ;; *) exit 0 ;; esac
STUB
cat > "$STUBS/xattr" <<'STUB'
#!/usr/bin/env bash
echo "$*" >> "$SANDBOX/xattr.log"
STUB
chmod +x "$STUBS"/*
run_mac() { PATH="$STUBS:$PATH" HARK_INSTALL_BIN="$WORK/hark-new" bash "$1/scripts/install-macos.sh" --no-models > "$SANDBOX/out.log" 2>&1; }
new_sandbox mac1
new_binary 0
H="$HOME/.local/lib/speaker-helper"
arch="$(make_archive helper-v1 march1)"
run_mac "$arch" || { cat "$SANDBOX/out.log"; fail "macOS install with a helper failed"; }
[[ -x "$H/speaker-helper" && "$(helper_marker "$H")" == helper-v1 && ! -e "$H.prev" ]] || fail "macOS: helper not installed"
grep -q "^speaker-helper: $H\$" "$SANDBOX/out.log" || fail "macOS: no line saying where the helper went"
grep -q -- "-dr com.apple.quarantine $H.new" "$SANDBOX/xattr.log" || fail "macOS: quarantine not cleared on the helper folder"
arch="$(make_archive helper-v2 march2)"
run_mac "$arch" || { cat "$SANDBOX/out.log"; fail "macOS helper upgrade failed"; }
[[ "$(helper_marker "$H")" == helper-v2 && "$(helper_marker "$H.prev")" == helper-v1 ]] || fail "macOS: .prev not kept"
arch="$(make_archive "" march3)"
run_mac "$arch" || { cat "$SANDBOX/out.log"; fail "macOS install without a helper failed"; }
[[ "$(helper_marker "$H")" == helper-v2 ]] || fail "macOS: an archive without a helper touched the installed one"
echo "install script tests passed"
