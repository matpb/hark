#!/usr/bin/env bash
# Runs scripts/install.sh and install-macos.sh against a fake HOME with stub systemctl, launchctl, ffmpeg and hark: root guard, upgrade, rollback, health wait and the speaker-helper copy.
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
  *is-active*)
    # A marker file holds the state reported while the new binary is installed; the old one is always active.
    state=active
    if [[ -e "$SANDBOX/state_for_new" && "$(cat "$HOME/.local/bin/hark")" == *"# new"* ]]; then state="$(cat "$SANDBOX/state_for_new")"; fi
    if [[ -e "$SANDBOX/state_for_all" ]]; then state="$(cat "$SANDBOX/state_for_all")"; fi
    if [[ -e "$SANDBOX/active_on_third_ask" ]]; then
      echo . >> "$SANDBOX/state_asked"
      [[ "$(grep -c . "$SANDBOX/state_asked")" -lt 3 ]] && state=activating
    fi
    echo "$state"
    [[ "$state" == active ]] || exit 3 ;;
  "--user restart hark.service")
    # Type=notify: restart exits 1 when the new binary dies before READY.
    [[ -e "$SANDBOX/restart_fails" && "$(cat "$HOME/.local/bin/hark")" == *"# new"* ]] && exit 1 ;;
esac
exit 0
STUB
# The installers ask the installed hark, not curl or python3; a call to either is recorded.
for tool in curl python3; do
  cat > "$STUBS/$tool" <<'STUB'
#!/usr/bin/env bash
echo "$0 $*" >> "$SANDBOX/forbidden.log"
exit 127
STUB
done
cat > "$STUBS/ffmpeg" <<'STUB'
#!/usr/bin/env bash
exit 0
STUB
cat > "$STUBS/journalctl" <<'STUB'
#!/usr/bin/env bash
exit 0
STUB
chmod +x "$STUBS"/*

# A PATH holding only what the installers need: no python3, no curl, and ffmpeg only where a test adds it.
BARE="$WORK/bare-path"
mkdir -p "$BARE"
for t in bash cat chmod cp dirname basename grep head id mkdir mv perl rm sed seq sleep tail timeout uname; do
  ln -s "$(command -v "$t")" "$BARE/$t"
done
cp "$STUBS/systemctl" "$STUBS/journalctl" "$BARE/"

fail() { echo "FAIL: $*" >&2; exit 1; }

new_sandbox() {
  export SANDBOX="$WORK/$1"
  export HOME="$SANDBOX/home"
  rm -rf "$SANDBOX"
  mkdir -p "$HOME/.local/bin" "$HOME/.config/systemd/user" "$HOME/.config/hark"
  : > "$SANDBOX/systemctl.log"
  printf '#!/bin/sh\n# old\necho "status: ok"\n' > "$HOME/.local/bin/hark"
  chmod +x "$HOME/.local/bin/hark"
  echo "[Service]  # old unit" > "$HOME/.config/systemd/user/hark.service"
  printf '[server]\nlisten = "127.0.0.1:18899"\n' > "$HOME/.config/hark/config.toml"
}

# The new hark: $1 = doctor exit code, $2 = models pull exit code (default 0). `status` answers unless a marker file says otherwise.
new_binary() {
  cat > "$WORK/hark-new" <<STUB
#!/bin/sh
# new
echo "\$*" >> "\$SANDBOX/new.log"
case "\$1" in
  status)
    [ -e "\$SANDBOX/hang_for_new" ] && exec sleep 30
    if [ -e "\$SANDBOX/slow_start" ]; then
      echo . >> "\$SANDBOX/asked"
      [ "\$(grep -c . "\$SANDBOX/asked")" -lt 3 ] && exit 1
    fi
    if [ -e "\$SANDBOX/unhealthy_for_new" ]; then
      echo "Error: could not reach hark at http://127.0.0.1:18899: Connection refused" >&2
      exit 1
    fi
    echo "status: ok" ;;
  doctor) [ $1 = 0 ] || echo "FAIL  default model: not installed"; exit $1 ;;
  models) echo "\$*" >> "\$SANDBOX/pull.log"; exit ${2:-0} ;;
esac
exit 0
STUB
  chmod +x "$WORK/hark-new"
}

run_install() {
  PATH="${INSTALL_PATH:-$STUBS:$PATH}" HARK_INSTALL_BIN="${INSTALL_BIN:-$WORK/hark-new}" HARK_INSTALL_HEALTH_SECS="${HEALTH_SECS:-2}" \
    bash "${INSTALL_SCRIPT:-$ROOT/scripts/install.sh}" "$@" > "$SANDBOX/out.log" 2>&1
}

# The sandbox still holds exactly what new_sandbox wrote and nothing was asked of systemd or the new binary.
untouched() {
  grep -q "# old" "$HOME/.local/bin/hark" || return 1
  grep -q "old unit" "$HOME/.config/systemd/user/hark.service" || return 1
  [[ ! -e "$HOME/.local/bin/hark.prev" && ! -e "$HOME/.config/systemd/user/hark.service.prev" ]] || return 1
  [[ ! -s "$SANDBOX/systemctl.log" && ! -e "$SANDBOX/new.log" ]]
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
grep -q "^status --config $HOME/.config/hark/config.toml$" "$SANDBOX/new.log" || { cat "$SANDBOX/new.log"; fail "health was not asked of the installed hark with the config"; }

echo "== --no-models skips the pull"
new_sandbox nomodels
new_binary 0
run_install --no-models || { cat "$SANDBOX/out.log"; fail "--no-models install failed"; }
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
grep -q "could not reach hark at http://127.0.0.1:18899" "$SANDBOX/out.log" || { cat "$SANDBOX/out.log"; fail "the failure does not name the address hark gave"; }
! grep -q "8797" "$SANDBOX/out.log" || { cat "$SANDBOX/out.log"; fail "a message names the default port although the config has another"; }

conflict() { echo "another program answers as hark at the configured address, and hark.service is not running; stop it, then rerun scripts/install.sh"; }

# failed ends the wait at once; activating is a restart loop that lasts until the deadline.
for state in failed activating; do
  echo "== status answers but hark.service is $state: rolled back with the reason"
  new_sandbox "conflict-$state"
  new_binary 0
  echo "$state" > "$SANDBOX/state_for_new"
  if run_install; then cat "$SANDBOX/out.log"; fail "$state: install succeeded although hark.service never became active"; fi
  grep -qxF "hark did not become healthy within 2 s: $(conflict)" "$SANDBOX/out.log" || { cat "$SANDBOX/out.log"; fail "$state: no message about the other program"; }
  grep -q "# old" "$HOME/.local/bin/hark" || fail "$state: binary not restored"
  grep -q "old unit" "$HOME/.config/systemd/user/hark.service" || fail "$state: unit not restored"
  grep -q "previous version is running again" "$SANDBOX/out.log" || fail "$state: the old version did not come back"
  [[ ! -e "$SANDBOX/pull.log" ]] || fail "$state: models pulled although hark.service never became active"
done

echo "== a rollback is not healthy either while only another program answers"
new_sandbox conflict-both
new_binary 0
echo failed > "$SANDBOX/state_for_all"
if run_install; then fail "install succeeded although hark.service never became active"; fi
grep -q "previous version did not become healthy either" "$SANDBOX/out.log" || { cat "$SANDBOX/out.log"; fail "the rollback did not report an inactive service"; }
! grep -q "previous version is running again" "$SANDBOX/out.log" || { cat "$SANDBOX/out.log"; fail "the rollback claimed success with an inactive service"; }

echo "== the health wait keeps asking until hark.service is active"
new_sandbox lateactive
new_binary 0
touch "$SANDBOX/active_on_third_ask"
HEALTH_SECS=20 run_install || { cat "$SANDBOX/out.log"; fail "a service that became active later was not accepted"; }
grep -q "# new" "$HOME/.local/bin/hark" || fail "new binary not kept once the service was active"
[[ "$(grep -c "^status " "$SANDBOX/new.log")" -ge 2 ]] || { cat "$SANDBOX/new.log"; fail "accepted before the service was active"; }

echo "== a restart that fails because the new binary exits before READY is rolled back"
new_sandbox restart
new_binary 0
touch "$SANDBOX/restart_fails" "$SANDBOX/unhealthy_for_new"
if run_install; then fail "install succeeded although the restart failed"; fi
grep -q "# old" "$HOME/.local/bin/hark" || { cat "$SANDBOX/out.log"; fail "binary not restored after a failed restart"; }
grep -q "old unit" "$HOME/.config/systemd/user/hark.service" || { cat "$SANDBOX/out.log"; fail "unit not restored after a failed restart"; }
grep -q "rolling back" "$SANDBOX/out.log" || fail "no rollback message after a failed restart"
grep -q "previous version is running again" "$SANDBOX/out.log" || fail "the old version did not come back after a failed restart"
[[ "$(grep -c "restart hark.service" "$SANDBOX/systemctl.log")" == 2 ]] || { cat "$SANDBOX/systemctl.log"; fail "service not restarted after the rollback"; }
grep -q "reset-failed hark.service" "$SANDBOX/systemctl.log" || fail "the rollback did not clear the failed state before restarting"

echo "== the health wait, not the restart exit code, decides"
new_sandbox restartok
new_binary 0
touch "$SANDBOX/restart_fails"
run_install || { cat "$SANDBOX/out.log"; fail "a restart that failed once but came up was not kept"; }
grep -q "# new" "$HOME/.local/bin/hark" || fail "new binary not kept although hark answers"

echo "== the health wait keeps asking until the daemon answers"
new_sandbox slow
new_binary 0
touch "$SANDBOX/slow_start"
HEALTH_SECS=20 run_install || { cat "$SANDBOX/out.log"; fail "a daemon that answers on the third try was not accepted"; }
[[ "$(grep -c "^status " "$SANDBOX/new.log")" == 3 ]] || { cat "$SANDBOX/new.log"; fail "status was not asked three times"; }

echo "== a status call that hangs is cut off"
new_sandbox hang
new_binary 0
touch "$SANDBOX/hang_for_new"
SECONDS=0
if run_install; then fail "install succeeded although status never returned"; fi
(( SECONDS < 20 )) || fail "a hanging status call held the installer for ${SECONDS} s"
grep -q "# old" "$HOME/.local/bin/hark" || { cat "$SANDBOX/out.log"; fail "binary not restored after a hanging status"; }

echo "== needs neither python3 nor curl"
new_sandbox barepath
new_binary 0
cp "$STUBS/ffmpeg" "$BARE/ffmpeg"
INSTALL_PATH="$BARE" run_install || { cat "$SANDBOX/out.log"; fail "install needs something beyond the bare PATH"; }
grep -q "# new" "$HOME/.local/bin/hark" || fail "new binary not installed with the bare PATH"
rm "$BARE/ffmpeg"

echo "== without ffmpeg nothing is touched"
new_sandbox noffmpeg
new_binary 0
if INSTALL_PATH="$BARE" run_install; then fail "install succeeded without ffmpeg"; fi
untouched || { cat "$SANDBOX/out.log"; fail "an install without ffmpeg changed something"; }
[[ "$(wc -l < "$SANDBOX/out.log")" == 1 ]] || { cat "$SANDBOX/out.log"; fail "expected one message"; }
grep -q "^missing required tool: ffmpeg .*apt install ffmpeg.*dnf install ffmpeg-free" "$SANDBOX/out.log" || { cat "$SANDBOX/out.log"; fail "no ffmpeg message with an install hint"; }
new_sandbox noffmpegfresh
rm -rf "$HOME"
mkdir -p "$HOME"
new_binary 0
if INSTALL_PATH="$BARE" run_install; then fail "first install succeeded without ffmpeg"; fi
[[ -z "$(ls -A "$HOME")" ]] || { cat "$SANDBOX/out.log"; fail "a first install without ffmpeg wrote into HOME"; }

pull_hint() { echo "hark is installed, but hark doctor failed (above); nothing was rolled back. Fetch the models with: $HOME/.local/bin/hark models pull --defaults --config $HOME/.config/hark/config.toml"; }

echo "== --no-models keeps an upgrade that doctor rejects and says how to fetch the models"
new_sandbox keep
new_binary 1
run_install --no-models || { cat "$SANDBOX/out.log"; fail "--no-models exited non-zero on a doctor failure"; }
grep -q "# new" "$HOME/.local/bin/hark" || fail "--no-models rolled the binary back"
grep -q "ExecStart" "$HOME/.config/systemd/user/hark.service" || fail "--no-models rolled the unit back"
grep -q "FAIL  default model" "$SANDBOX/out.log" || fail "the doctor failure was not shown"
! grep -q "rolling back" "$SANDBOX/out.log" || fail "--no-models announced a rollback"
! grep -q "disable" "$SANDBOX/systemctl.log" || fail "--no-models disabled the service"
[[ "$(tail -n 1 "$SANDBOX/out.log")" == "$(pull_hint)" ]] || { cat "$SANDBOX/out.log"; fail "the last line does not say how to fetch the models"; }

echo "== --no-models keeps a first install that doctor rejects"
new_sandbox keepfresh
rm -f "$HOME/.local/bin/hark" "$HOME/.config/systemd/user/hark.service"
new_binary 1
run_install --no-models || { cat "$SANDBOX/out.log"; fail "--no-models first install exited non-zero on a doctor failure"; }
grep -q "# new" "$HOME/.local/bin/hark" || fail "--no-models removed the first install"
! grep -q "disable" "$SANDBOX/systemctl.log" || fail "--no-models disabled a first install"
[[ "$(tail -n 1 "$SANDBOX/out.log")" == "$(pull_hint)" ]] || { cat "$SANDBOX/out.log"; fail "first install: the last line does not say how to fetch the models"; }

echo "== --no-models still rolls back a service that never turns healthy"
new_sandbox keephealth
new_binary 0
touch "$SANDBOX/unhealthy_for_new"
if run_install --no-models; then fail "--no-models kept a version that never became healthy"; fi
grep -q "# old" "$HOME/.local/bin/hark" || fail "--no-models did not restore the binary after a health failure"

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

# Puts a $1 (cp or mv) in $SANDBOX/bin that runs $3 instead of the first call whose arguments match the glob $2.
break_tool() {
  mkdir -p "$SANDBOX/bin"
  cat > "$SANDBOX/bin/$1" <<STUB
#!/usr/bin/env bash
if [[ "\$*" == $2 && ! -e "\$SANDBOX/broke" ]]; then
  touch "\$SANDBOX/broke"
  $3
fi
exec $(command -v "$1") "\$@"
STUB
  chmod +x "$SANDBOX/bin/$1"
}

# An install over an old binary, unit and helper in which tool $1 breaks as break_tool describes.
run_broken_install() { # $1 = tool, $2 = argument glob, $3 = what it does instead, $4 = sandbox name
  new_sandbox "$4"
  new_binary 0
  mkdir -p "$HOME/.local/lib/speaker-helper/lib"
  echo helper-old > "$HOME/.local/lib/speaker-helper/lib/libfake.so.1"
  cp "$HOME/.local/bin/hark" "$SANDBOX/hark.before"
  cp "$HOME/.config/systemd/user/hark.service" "$SANDBOX/unit.before"
  break_tool "$1" "$2" "$3"
  local arch; arch="$(make_archive helper-new "arch-$4")"
  if INSTALL_PATH="$SANDBOX/bin:$STUBS:$PATH" INSTALL_SCRIPT="$arch/scripts/install.sh" run_install; then
    fail "$4: the install succeeded"
  fi
  [[ -e "$SANDBOX/broke" ]] || { cat "$SANDBOX/out.log"; fail "$4: $1 was never broken"; }
  cmp -s "$HOME/.local/bin/hark" "$SANDBOX/hark.before" || { cat "$SANDBOX/out.log"; fail "$4: binary not restored"; }
  cmp -s "$HOME/.config/systemd/user/hark.service" "$SANDBOX/unit.before" || { cat "$SANDBOX/out.log"; fail "$4: unit not restored"; }
  [[ "$(helper_marker "$HOME/.local/lib/speaker-helper")" == helper-old ]] || { cat "$SANDBOX/out.log"; fail "$4: helper not restored"; }
  [[ -z "$(find "$HOME" -name '*.new*')" ]] || { find "$HOME" -name '*.new*'; fail "$4: staged files left behind"; }
}

# The trap ran the rollback once and the previous service was restarted.
rolled_back() {
  [[ "$(grep -c "rolling back" "$SANDBOX/out.log")" == 1 ]] || { cat "$SANDBOX/out.log"; fail "$1: expected one rollback"; }
  [[ "$(grep -c "restart hark.service" "$SANDBOX/systemctl.log")" == 1 ]] || { cat "$SANDBOX/systemctl.log"; fail "$1: previous service not restarted"; }
  grep -q "previous version is running again" "$SANDBOX/out.log" || { cat "$SANDBOX/out.log"; fail "$1: the old version did not come back"; }
}

echo "== a unit copy that fails halfway leaves the previous install"
run_broken_install cp '*scripts/hark.service" "*' 'echo partial > "${@: -1}"; exit 1' halfunit

echo "== a helper copy that fails halfway leaves the previous install"
run_broken_install cp '*-a" "*speaker-helper.new' 'mkdir -p "${@: -1}/lib"; exit 1' halfhelper

echo "== a helper swap that fails after the binary and unit are in place restores all three"
run_broken_install mv '*speaker-helper.new" "*' 'exit 1' swaphelper
rolled_back swaphelper

echo "== a binary that cannot be put in place restores the previous install"
run_broken_install mv '*/.local/bin/hark' 'exit 1' swapbin
rolled_back swapbin

sigs=(TERM)
# A shell started in the background ignores SIGINT and cannot trap it.
if bash -c 'trap "exit 0" INT; kill -INT $$; exit 1'; then sigs+=(INT); fi
for sig in "${sigs[@]}"; do
  echo "== SIG$sig between two replacements restores the previous install"
  run_broken_install mv '*/systemd/user/hark.service' "$(command -v mv) \"\$@\"; kill -$sig \$PPID; exit 0" "signal$sig"
  rolled_back "signal$sig"
done

echo "== HARK_INSTALL_BIN may be the previous binary, ~/.local/bin/hark.prev"
new_sandbox fromprev
new_binary 0
cp "$WORK/hark-new" "$HOME/.local/bin/hark.prev"
INSTALL_BIN="$HOME/.local/bin/hark.prev" run_install || { cat "$SANDBOX/out.log"; fail "installing from hark.prev failed"; }
grep -q "# new" "$HOME/.local/bin/hark" || { cat "$SANDBOX/out.log"; fail "hark.prev was not installed"; }
grep -q "# old" "$HOME/.local/bin/hark.prev" || fail "the replaced binary is not the new hark.prev"

! ls "$WORK"/*/forbidden.log >/dev/null 2>&1 || { cat "$WORK"/*/forbidden.log; fail "install.sh called curl or python3"; }

echo "== install-macos.sh copies the helper the same way (stubbed Darwin)"
cat > "$STUBS/uname" <<'STUB'
#!/usr/bin/env bash
[[ "${1:-}" == "-s" ]] && { echo Darwin; exit 0; }
exec /usr/bin/uname "$@"
STUB
# The agent is loaded between bootstrap and bootout; marker files make it stopped, short lived or restarting.
cat > "$STUBS/launchctl" <<'STUB'
#!/usr/bin/env bash
case "$1" in
  bootstrap) : > "$SANDBOX/loaded" ;;
  bootout) rm -f "$SANDBOX/loaded" ;;
  print)
    [[ -e "$SANDBOX/loaded" ]] || exit 113
    echo . >> "$SANDBOX/printed"
    asked="$(grep -c . "$SANDBOX/printed")"
    state=running
    pid=4242
    [[ -e "$SANDBOX/agent_down" ]] && state="not running"
    [[ -e "$SANDBOX/agent_dies" && "$asked" -gt 1 ]] && state="not running"
    [[ -e "$SANDBOX/agent_restarts" ]] && pid=$((4242 + asked))
    printf '%s = {\n\tstate = %s\n' "$2" "$state"
    [[ "$state" != running ]] || printf '\tpid = %s\n' "$pid"
    printf '\tresource coalition = {\n\t\tstate = active\n\t}\n}\n' ;;
esac
exit 0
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

run_mac_pull() {
  PATH="${INSTALL_PATH:-$STUBS:$PATH}" HARK_INSTALL_BIN="$WORK/hark-new" HARK_INSTALL_HEALTH_SECS="${HEALTH_SECS:-2}" \
    bash "$ROOT/scripts/install-macos.sh" > "$SANDBOX/out.log" 2>&1
}

echo "== install-macos.sh waits for hark status before pulling the models"
new_sandbox macwait
new_binary 0
touch "$SANDBOX/slow_start"
HEALTH_SECS=20 run_mac_pull || { cat "$SANDBOX/out.log"; fail "macOS install with a model pull failed"; }
[[ "$(grep -c "^status$" "$SANDBOX/new.log")" == 3 ]] || { cat "$SANDBOX/new.log"; fail "macOS: status was not asked until it answered"; }
grep -q "^models pull --defaults$" "$SANDBOX/pull.log" || fail "macOS: models not pulled"
! grep -q "warning: ffmpeg" "$SANDBOX/out.log" || fail "macOS: warned although ffmpeg is there"
! grep -q "8797" "$SANDBOX/out.log" || { cat "$SANDBOX/out.log"; fail "macOS: a message names a fixed port"; }

echo "== install-macos.sh prints the PATH line only when ~/.local/bin is not on PATH"
path_line='echo '\''export PATH="$HOME/.local/bin:$PATH"'\'' >> ~/.zshrc'
new_sandbox macpath
new_binary 0
run_mac_pull || { cat "$SANDBOX/out.log"; fail "macOS install failed"; }
grep -qF -- "$path_line" "$SANDBOX/out.log" || { cat "$SANDBOX/out.log"; fail "macOS: no PATH line"; }
INSTALL_PATH="$STUBS:$HOME/.local/bin:$PATH" run_mac_pull || { cat "$SANDBOX/out.log"; fail "macOS install failed with the folder on PATH"; }
! grep -qF "zshrc" "$SANDBOX/out.log" || { cat "$SANDBOX/out.log"; fail "macOS: PATH line although the folder is on PATH"; }

echo "== install-macos.sh names the address hark gave when it never answers"
new_sandbox macdown
new_binary 0
touch "$SANDBOX/unhealthy_for_new"
if run_mac_pull; then fail "macOS: succeeded although hark never answered"; fi
grep -q "did not answer within 2 s.*could not reach hark at http://127.0.0.1:18899" "$SANDBOX/out.log" || { cat "$SANDBOX/out.log"; fail "macOS: no message with the address hark gave"; }
! grep -q "8797" "$SANDBOX/out.log" || { cat "$SANDBOX/out.log"; fail "macOS: a message names a fixed port"; }
[[ ! -e "$SANDBOX/pull.log" ]] || fail "macOS: pulled although hark never answered"

mac_conflict() { echo "hark did not become healthy within 2 s: another program answers as hark at the configured address, and com.matpb.hark is not running; stop it, then rerun scripts/install-macos.sh"; }

for agent in agent_down agent_dies agent_restarts; do
  echo "== install-macos.sh fails when status answers but the agent does not stay up ($agent)"
  new_sandbox "mac-$agent"
  new_binary 0
  touch "$SANDBOX/$agent"
  if run_mac_pull; then cat "$SANDBOX/out.log"; fail "macOS $agent: install succeeded"; fi
  grep -qxF "$(mac_conflict)" "$SANDBOX/out.log" || { cat "$SANDBOX/out.log"; fail "macOS $agent: no message about the other program"; }
  [[ ! -e "$SANDBOX/pull.log" ]] || fail "macOS $agent: models pulled"
done

echo "== install-macos.sh cuts off a status call that hangs"
new_sandbox machang
new_binary 0
touch "$SANDBOX/hang_for_new"
SECONDS=0
if run_mac_pull; then fail "macOS: succeeded although status never returned"; fi
(( SECONDS < 20 )) || fail "macOS: a hanging status call held the installer for ${SECONDS} s"

echo "== install-macos.sh warns without ffmpeg and carries on"
new_sandbox macnoffmpeg
new_binary 0
rm "$BARE/uname" # a symlink to the real one: cp would write through it
cp "$STUBS/uname" "$STUBS/launchctl" "$STUBS/xattr" "$BARE/"
INSTALL_PATH="$BARE" run_mac_pull || { cat "$SANDBOX/out.log"; fail "macOS: install without ffmpeg failed"; }
grep -q "^warning: ffmpeg .*brew install ffmpeg" "$SANDBOX/out.log" || { cat "$SANDBOX/out.log"; fail "macOS: no ffmpeg warning with the install hint"; }
! ls "$WORK"/*/forbidden.log >/dev/null 2>&1 || { cat "$WORK"/*/forbidden.log; fail "install-macos.sh called curl or python3"; }
echo "install script tests passed"
