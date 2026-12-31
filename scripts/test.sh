#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

PORT=18797
WORK="$(mktemp -d -t hark-test.XXXXXX)"
LOG="$WORK/serve.log"
CONFIG="$WORK/config.toml"
SERVER_PID=""
LIVE_URL="${HARK_URL:-http://127.0.0.1:8797}"
LIVE_BIN="$HOME/.local/bin/hark"
RELOAD_MODELS=()

# True only when LIVE_URL answers with hark's /health shape and the user unit is active; nothing is sent to other listeners.
live_hark() {
  local body
  [[ -x "$LIVE_BIN" ]] || return 1
  [[ "$(systemctl --user is-active hark.service 2>/dev/null || true)" == active ]] || return 1
  body="$(curl -fsS --max-time 3 "$LIVE_URL/health" 2>/dev/null)" || return 1
  python3 -I -c 'import json,sys; d=json.loads(sys.argv[1]); sys.exit(0 if isinstance(d, dict) and "status" in d and "version" in d else 1)' "$body" 2>/dev/null
}

cleanup() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  rm -rf "$WORK"
  if [[ ${#RELOAD_MODELS[@]} -gt 0 ]] && live_hark; then
    local id
    for id in "${RELOAD_MODELS[@]}"; do
      echo "reloading $id into the installed service"
      timeout 120 "$LIVE_BIN" models load "$id" >/dev/null || echo "warning: could not reload $id into the installed service" >&2
    done
  fi
}
trap cleanup EXIT

# Test servers get their own jobs dir, so they never recover or sweep the installed service's jobs.
{
  cat tests/fixtures/test-config.toml
  printf '\n[jobs]\ndir = "%s/jobs"\n' "$WORK"
} > "$CONFIG"

# The installed service is left alone; HARK_TEST_FREE_LIVE=1 unloads its models (~2.6 GiB of VRAM) for the run, then reloads them.
if [[ "${HARK_TEST_FREE_LIVE:-}" == 1 ]] && live_hark; then
  # The status route is read directly: `hark status` prints text, not JSON.
  if status="$(curl -fsS --max-time 10 "$LIVE_URL/hark/v1/status")"; then
    mapfile -t RELOAD_MODELS < <(python3 -I -c 'import json,sys
d = json.load(sys.stdin)
for m in sorted(d.get("models", []), key=lambda m: bool(m.get("active"))):
    print(m["id"])' <<<"$status")
  else
    echo "warning: cannot read $LIVE_URL/hark/v1/status; no model is unloaded from the installed service" >&2
  fi
  for id in "${RELOAD_MODELS[@]}"; do
    timeout 30 "$LIVE_BIN" models unload "$id" >/dev/null \
      || echo "warning: unloading $id from the installed service failed or timed out; continuing" >&2
  done
fi

echo "== fmt"
cargo fmt --check
echo "== clippy"
cargo clippy --all-targets --features vulkan -- -D warnings
cargo clippy --all-targets -- -D warnings
echo "== unit tests"
cargo test --features vulkan
echo "== asr-helper tests"
# The tests run a fake engine, but the build compiles transcribe.cpp from source.
if [[ "$(uname -s)" == Linux ]] && command -v cmake >/dev/null && command -v c++ >/dev/null; then
  cargo test --manifest-path asr-helper/Cargo.toml
else
  echo "skipped: the asr-helper tests need Linux, cmake and a C++ compiler"
fi
echo "== install scripts: root guard, upgrade, rollback"
scripts/test-install.sh
scripts/test-install-asr-helper.sh
echo "== quality scoring tests"
python3 -I scripts/test_quality.py
echo "== model-backed tests"
cargo test --release --features vulkan --lib --test model_backed -- --include-ignored
echo "== failure tests (OOM fallback and return, bad audio, bind, Origin, Host, roots, key), model management, hardening"
cargo test --release --features vulkan --test failure --test models_admin --test hardening --test cli -- --include-ignored --test-threads=1
echo "== diarization with the real speaker-helper"
if [[ "${HARK_DIAR_TESTS:-}" == 1 ]]; then
  cargo test --release --features vulkan --test diarize_live -- --include-ignored
else
  echo "skipped: set HARK_DIAR_TESTS=1, HARK_SPEAKER_HELPER, HARK_DIAR_MODEL, HARK_EMBED_MODEL and HARK_DIAR_WAV"
fi

echo "== server + SDK compat"
if (exec 3<>/dev/tcp/127.0.0.1/$PORT) 2>/dev/null; then
  echo "port $PORT already in use" >&2
  exit 1
fi
# A private copy keeps vram.sh from counting other hark processes on the GPU by exe path.
cp target/release/hark "$WORK/hark-under-test"
"$WORK/hark-under-test" serve --config "$CONFIG" >"$LOG" 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 120); do
  if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then break; fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "server exited early:" >&2
    cat "$LOG" >&2
    exit 1
  fi
  sleep 1
done
curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null || { echo "health timeout" >&2; cat "$LOG" >&2; exit 1; }
grep -m1 "engine device" "$LOG" || true
uv run tests/compat/test_openai_sdk.py
echo "== parity vs whisper-cli"
HARK_URL="http://127.0.0.1:$PORT" scripts/parity.sh
echo "== vram: one weights copy under concurrent requests, then idle unload"
HARK_URL="http://127.0.0.1:$PORT" HARK_PID="$SERVER_PID" scripts/vram.sh
echo "== jobs: restart, cancel, delete, path roots"
# Only one test server holds a model at a time; two plus the desktop's GPU users overflow 16 GB.
kill "$SERVER_PID" 2>/dev/null || true
wait "$SERVER_PID" 2>/dev/null || true
SERVER_PID=""
scripts/jobs-restart.sh
echo "== all green"
