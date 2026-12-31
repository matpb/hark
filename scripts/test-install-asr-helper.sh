#!/usr/bin/env bash
# Runs scripts/install-asr-helper.sh against a fake HOME with a fake helper and stub build tools: root guard, upgrade, broken binary, build path and uninstall. Nothing is built.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
SCRIPT="$ROOT/scripts/install-asr-helper.sh"
WORK="$(mktemp -d -t hark-asr-install-test.XXXXXX)"
trap 'rm -rf "$WORK"' EXIT
unset HARK_INSTALL_ASR_HELPER CARGO_TARGET_DIR
STUBS="$WORK/stubs"
mkdir -p "$STUBS"

# The installer must never call these.
for tool in systemctl hark launchctl; do
  cat > "$STUBS/$tool" <<'STUB'
#!/usr/bin/env bash
echo "$0 $*" >> "$SANDBOX/forbidden.log"
STUB
done
chmod +x "$STUBS"/*

fail() { echo "FAIL: $*" >&2; [[ -f "${SANDBOX:-}/out.log" ]] && cat "$SANDBOX/out.log" >&2; exit 1; }

new_sandbox() {
  export SANDBOX="$WORK/$1"
  export HOME="$SANDBOX/home"
  H="$HOME/.local/lib/asr-helper"
  CONFIG="$HOME/.config/hark/config.toml"
  rm -rf "$SANDBOX"
  mkdir -p "$HOME/.config/hark"
  printf '[engine]\ndefault_model = "large-v3-turbo"\n' > "$CONFIG"
}

# A fake helper: $1 = file name, $2 = marker, $3 = exit code of --version (default 0).
fake_binary() {
  printf '#!/bin/sh\n# %s\n[ "$1" = --version ] || exit 2\necho "asr-helper 0.1.0 protocol 1"\nexit %s\n' "$2" "${3:-0}" > "$WORK/$1"
  chmod +x "$WORK/$1"
}
marker() { sed -n '2s/^# //p' "$1"; }

run() { PATH="$STUBS:$PATH" bash "$SCRIPT" "$@" > "$SANDBOX/out.log" 2>&1; }
install_from() { HARK_INSTALL_ASR_HELPER="$1" run; }
no_leftovers() { [[ -z "$(find "$H" -name '.*' -type f)" ]] || fail "temp files left in $H"; }

fake_binary v1 v1
fake_binary v2 v2
fake_binary v3 v3
fake_binary broken broken 1

echo "== refuses to run as root"
if unshare -Ur true 2>/dev/null; then
  new_sandbox root
  if unshare -Ur env HOME="$HOME" HARK_INSTALL_ASR_HELPER="$WORK/v1" bash "$SCRIPT" > "$SANDBOX/out.log" 2>&1; then
    fail "installed as root"
  fi
  grep -q "refusing to run as root" "$SANDBOX/out.log" || fail "no root refusal message"
  [[ ! -e "$H" ]] || fail "a root run created $H"
  mkdir -p "$H"
  if unshare -Ur env HOME="$HOME" bash "$SCRIPT" --uninstall > "$SANDBOX/out.log" 2>&1; then
    fail "uninstalled as root"
  fi
  [[ -d "$H" ]] || fail "a root run removed $H"
else
  echo "skipped: no user namespaces"
fi

echo "== an unknown argument is a usage error"
new_sandbox usage
code=0; run --force || code=$?
[[ "$code" == 2 ]] || fail "exit $code for an unknown argument, not 2"
grep -qx "usage: scripts/install-asr-helper.sh \[--uninstall\]" "$SANDBOX/out.log" || fail "no usage line"
[[ ! -e "$H" ]] || fail "a usage error created $H"

echo "== fresh install"
new_sandbox fresh
cp "$CONFIG" "$SANDBOX/config.before"
install_from "$WORK/v1" || fail "a fresh install failed"
[[ -x "$H/asr-helper" && "$(marker "$H/asr-helper")" == v1 ]] || fail "helper not installed or not executable"
[[ ! -e "$H/asr-helper.prev" ]] || fail "a .prev after a fresh install"
no_leftovers
grep -qx "asr-helper 0.1.0 protocol 1" "$SANDBOX/out.log" || fail "--version was not run"
grep -qx "  1. hark models pull cohere-transcribe-2" "$SANDBOX/out.log" || fail "no pull step"
grep -qx "  2. in $CONFIG set default_model = \"cohere-transcribe-2\" under \[engine\], then restart hark" "$SANDBOX/out.log" || fail "no config step"
cmp -s "$CONFIG" "$SANDBOX/config.before" || fail "the installer changed the config"
[[ ! -e "$SANDBOX/forbidden.log" ]] || fail "the installer called hark or a service manager"

echo "== upgrade keeps the previous helper as .prev, replacing an older one"
install_from "$WORK/v2" || fail "upgrade failed"
[[ "$(marker "$H/asr-helper")" == v2 && "$(marker "$H/asr-helper.prev")" == v1 ]] || fail "v1 not kept as .prev"
install_from "$WORK/v3" || fail "second upgrade failed"
[[ "$(marker "$H/asr-helper")" == v3 && "$(marker "$H/asr-helper.prev")" == v2 ]] || fail "older .prev not replaced"
[[ -x "$H/asr-helper.prev" ]] || fail ".prev is not executable"
no_leftovers

echo "== the .prev can be installed back"
install_from "$H/asr-helper.prev" || fail "installing the .prev failed"
[[ "$(marker "$H/asr-helper")" == v2 && "$(marker "$H/asr-helper.prev")" == v3 ]] || fail "installing the .prev did not swap the two"

echo "== a broken or missing binary leaves the previous install untouched"
for bad in "$WORK/broken" "$WORK/does-not-exist"; do
  if install_from "$bad"; then fail "installed $bad"; fi
  grep -q -- "--version failed; nothing was installed" "$SANDBOX/out.log" || fail "no --version failure message for $bad"
  [[ "$(marker "$H/asr-helper")" == v2 && "$(marker "$H/asr-helper.prev")" == v3 ]] || fail "$bad changed the installed files"
  no_leftovers
done

echo "== a relative HARK_INSTALL_ASR_HELPER is taken from the caller's folder"
new_sandbox relative
(cd "$WORK" && HARK_INSTALL_ASR_HELPER=v1 PATH="$STUBS:$PATH" bash "$SCRIPT" > "$SANDBOX/out.log" 2>&1) || fail "relative path failed"
[[ "$(marker "$H/asr-helper")" == v1 ]] || fail "relative path not installed"

echo "== license files that asr-helper/ ships are copied"
new_sandbox license
REPO="$SANDBOX/repo"
mkdir -p "$REPO/scripts" "$REPO/asr-helper"
cp "$SCRIPT" "$REPO/scripts/"
echo "licence text" > "$REPO/asr-helper/LICENSE"
echo "notices" > "$REPO/asr-helper/THIRD_PARTY_LICENSES.md"
echo "readme" > "$REPO/asr-helper/README.md"
HARK_INSTALL_ASR_HELPER="$WORK/v1" bash "$REPO/scripts/install-asr-helper.sh" > "$SANDBOX/out.log" 2>&1 || fail "install with licenses failed"
[[ "$(cat "$H/LICENSE")" == "licence text" && "$(cat "$H/THIRD_PARTY_LICENSES.md")" == notices ]] || fail "license files not copied"
[[ ! -e "$H/README.md" ]] || fail "copied a file that is not a license"
no_leftovers

# Stub build tools: cargo records its calls and writes a fake helper under CARGO_TARGET_DIR.
BUILD_STUBS="$WORK/build-stubs"
mkdir -p "$BUILD_STUBS"
cat > "$BUILD_STUBS/cargo" <<'STUB'
#!/usr/bin/env bash
echo "$*" >> "$SANDBOX/cargo.log"
target="${CARGO_TARGET_DIR:-$SANDBOX/default-target}"
case "$1" in
  build)
    mkdir -p "$target/release"
    printf '#!/bin/sh\n# built\necho "asr-helper 0.1.0 protocol 1"\n' > "$target/release/asr-helper"
    chmod +x "$target/release/asr-helper" ;;
  metadata) printf '{"target_directory":"%s"}\n' "$target" ;;
esac
STUB
printf '#!/bin/sh\nexit 0\n' > "$BUILD_STUBS/cmake"
printf '#!/bin/sh\nexit 0\n' > "$BUILD_STUBS/glslc"
chmod +x "$BUILD_STUBS"/*

echo "== without HARK_INSTALL_ASR_HELPER the helper is built and found through cargo metadata"
for target in "" "elsewhere"; do
  new_sandbox "build$target"
  if [[ -n "$target" ]]; then export CARGO_TARGET_DIR="$SANDBOX/$target"; fi
  PATH="$BUILD_STUBS:$STUBS:$PATH" bash "$SCRIPT" > "$SANDBOX/out.log" 2>&1 || fail "build install failed"
  unset CARGO_TARGET_DIR
  [[ "$(marker "$H/asr-helper")" == built ]] || fail "the built helper was not installed"
  grep -qx "build --release --features vulkan --manifest-path asr-helper/Cargo.toml" "$SANDBOX/cargo.log" || fail "unexpected cargo build arguments"
  grep -q "^metadata " "$SANDBOX/cargo.log" || fail "cargo metadata not used"
  [[ -e "$SANDBOX/${target:-default-target}/release/asr-helper" ]] || fail "built in the wrong target folder"
done

echo "== a missing build tool stops before anything is built"
BASH_BIN="$(command -v bash)"
for missing in cargo cmake glslc; do
  new_sandbox "missing-$missing"
  bin="$SANDBOX/bin"
  mkdir -p "$bin"
  for tool in dirname id python3; do ln -s "$(command -v "$tool")" "$bin/$tool"; done
  for tool in cargo cmake glslc; do
    if [[ "$tool" != "$missing" ]]; then ln -s "$BUILD_STUBS/$tool" "$bin/$tool"; fi
  done
  if PATH="$bin" "$BASH_BIN" "$SCRIPT" > "$SANDBOX/out.log" 2>&1; then fail "succeeded without $missing"; fi
  grep -qx "missing required tool: $missing (see README requirements)" "$SANDBOX/out.log" || fail "no message about $missing"
  [[ ! -e "$SANDBOX/cargo.log" && ! -e "$H" ]] || fail "built or installed without $missing"
done

echo "== uninstall removes the helper folder only"
new_sandbox uninstall
install_from "$WORK/v1" || fail "install failed"
mkdir -p "$HOME/.local/lib/speaker-helper"
cp "$CONFIG" "$SANDBOX/config.before"
run --uninstall || fail "uninstall failed"
[[ ! -e "$H" ]] || fail "helper folder still there"
[[ -d "$HOME/.local/lib/speaker-helper" ]] || fail "uninstall removed another folder"
cmp -s "$CONFIG" "$SANDBOX/config.before" || fail "uninstall changed the config"
[[ ! -e "$SANDBOX/forbidden.log" ]] || fail "uninstall called hark or a service manager"
run --uninstall || fail "a second uninstall failed"
grep -qx "nothing to remove: $H does not exist" "$SANDBOX/out.log" || fail "no nothing-to-remove line"

echo "== uninstall works without a config and with a commented default_model"
install_from "$WORK/v1" || fail "install failed"
rm "$CONFIG"
run --uninstall || fail "uninstall without a config failed"
[[ ! -e "$H" ]] || fail "helper folder still there without a config"
install_from "$WORK/v1" || fail "install failed"
printf '[engine]\n# default_model = "cohere-transcribe-2"\n' > "$CONFIG"
run --uninstall || fail "uninstall with a commented default_model failed"
[[ ! -e "$H" ]] || fail "helper folder still there with a commented default_model"

echo "== uninstall is refused while cohere-transcribe-2 is the default, or the config is unreadable"
new_sandbox refused
install_from "$WORK/v1" || fail "install failed"
printf "[engine]\nstates = 1\ndefault_model = 'cohere-transcribe-2'  # in use\n" > "$CONFIG"
if run --uninstall; then fail "uninstalled the default engine"; fi
grep -q "refusing to uninstall" "$SANDBOX/out.log" || fail "no refusal message"
[[ -x "$H/asr-helper" ]] || fail "a refused uninstall removed the helper"
printf '[engine\n' > "$CONFIG"
if run --uninstall; then fail "uninstalled with an unreadable config"; fi
grep -q "cannot read $CONFIG" "$SANDBOX/out.log" || fail "no unreadable config message"
[[ -x "$H/asr-helper" ]] || fail "the helper was removed despite an unreadable config"

echo "asr helper install script tests passed"
