# Contributing to hark

This page covers building hark, finding your way in the source, running the tests and the project's conventions. Issues and pull requests are welcome.

## Build

```bash
cargo build --release --features vulkan     # Linux and Windows
cargo build --release --features metal      # macOS, Apple Silicon
cargo build                                 # any OS, CPU only
```

You need Rust 1.89 or newer, `cmake`, a C++ compiler and `libclang`, plus `glslc` and the Vulkan headers for `--features vulkan`. The packages per OS are in [docs/install.md](docs/install.md#build-from-source). `ffmpeg` must be on the PATH at run time.

To run your build beside an installed hark, give it its own port and jobs folder in a `dev.toml`:

```toml
[server]
listen = "127.0.0.1:8798"

[jobs]
dir = "~/hark-dev/jobs"
```

```bash
cargo run --release --features vulkan -- serve --config dev.toml
```

## Source map

| File | Holds |
|---|---|
| `src/main.rs`, `src/cli.rs` | The commands and their output |
| `src/config.rs` | Config keys, defaults and checks |
| `src/server.rs` | App state and router, model list, health and status |
| `src/server/transcriptions.rs` | The transcription route and its response |
| `src/server/form.rs` | Multipart fields and their checks |
| `src/server/error.rs` | Error envelope |
| `src/server/host_guard.rs` | `Origin`, `Host` and bearer key checks |
| `src/server/shutdown.rs` | Listening, signals, drain |
| `src/redact.rs` | Removes paths from logs and messages |
| `src/server/*_routes.rs` | Admin, job and diarization routes |
| `src/auth.rs` | Bearer key |
| `src/engine.rs` | `Transcriber` trait and `WhisperEngine`, which routes and runs a request |
| `src/engine/types.rs` | Options, requests, errors, status objects |
| `src/engine/whisper_backend.rs` | Model loading, CPU fallback, residency on whisper.cpp |
| `src/engine/decode.rs` | One whisper decode and the loop repair |
| `src/engine/gpu.rs` | GPU discovery and choice, device memory |
| `src/engine/vad.rs` | Silero speech regions |
| `src/engine/cohere.rs` | The helper's scheduler and loads inside the engine |
| `src/engine/backend_log.rs` | Recent whisper.cpp log lines |
| `src/scheduler.rs` | Public scheduler types and the `Backend` trait |
| `src/scheduler/core.rs` | Pure state machine: lanes, decode states, preemption, recycle |
| `src/scheduler/core/outcomes.rs` | Finished chunks, loads, failures, status report |
| `src/scheduler/driver.rs` | `Scheduler` and its threads |
| `src/pipeline.rs` | Segments, words, spans and chunk limits |
| `src/pipeline/vad_plan.rs` | Chunk planning and compacted audio |
| `src/pipeline/prompt.rs` | Initial prompt |
| `src/pipeline/tokens.rs` | Word timing from tokens |
| `src/pipeline/repetition.rs` | Repetition loops, collapsed timestamps, final assembly |
| `src/pipeline/sentences.rs` | Sentence segments for Cohere |
| `src/pipeline/correction.rs` | Vocabulary casing and `[corrections]` |
| `src/guard.rs` | Removes text where nobody spoke |
| `src/vocabulary.rs` | Profiles and their reload |
| `src/audio.rs` | WAV and `ffmpeg` decoding |
| `src/format.rs` | Response formats |
| `src/jobs.rs` | Job records, options and results |
| `src/jobs/store.rs` | Job files on disk |
| `src/jobs/runner.rs` | Queue, runner, expiry, restart recovery |
| `src/models.rs`, `src/pull.rs` | Catalog and downloads |
| `src/diarize.rs`, `src/speaker_join.rs` | `speaker-helper` process, words to speakers |
| `src/asr_helper.rs` | `asr-helper` process for Cohere |
| `src/doctor.rs` | `hark doctor` |
| `src/notify.rs`, `src/sys.rs` | systemd readiness, OS differences |
| `asr-helper/` | The Cohere helper, a crate of its own |
| `third_party/whisper-rs-sys/` | whisper.cpp with local patches, see [third_party/README.md](third_party/README.md) |

The large unit test modules of `src/<name>.rs` are in `src/<name>/tests.rs` (`src/engine/` also has `pinned_tests.rs`). The `pipeline` and `scheduler` tests are split by topic, in `src/<name>/<topic>/tests.rs`, with shared helpers in `src/<name>/tests.rs`. The small ones stay inside their file.

## Tests

Tests that need model weights, a GPU, the network or recordings are marked `#[ignore]` with the reason, so `cargo test` leaves them out. `scripts/test.sh` runs them.

### Without a GPU or models

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

`cargo test` needs `ffmpeg` and `python3`, which plays the two helper programs.

The Cohere helper, the scoring script and the install scripts have their own tests, which need no model either:

```bash
cargo test --manifest-path asr-helper/Cargo.toml
python3 scripts/test_quality.py
scripts/test-install.sh
scripts/test-install-asr-helper.sh
```

The two install tests run the installers in a temporary home with stub tools. They install nothing.

### With models

```bash
HARK_TEST_MODELS_DIR="$HOME/.local/share/hark/models" \
  cargo test --release --features vulkan --lib --test model_backed -- --include-ignored
```

The full set of tests uses `large-v3-turbo`, `silero-v5.1.2`, `base`, `small` and `medium`, all in one folder. `hark models pull <id>` downloads each one. `HARK_TEST_MODELS_DIR` defaults to `~/.config/Wspr/models`.

`tests/diarize_live.rs` runs the real speaker helper. It needs `HARK_SPEAKER_HELPER` (the binary), `HARK_DIAR_MODEL` and `HARK_EMBED_MODEL` (the two model files) and `HARK_DIAR_WAV` (a 16 kHz WAV recording of a meeting).

### Everything

```bash
scripts/test.sh
```

It runs on Linux. On top of the checks above it runs:

- clippy and the unit tests with `--features vulkan`;
- the failure, model management, hardening and command line tests with real models;
- `tests/diarize_live.rs`, only when you set `HARK_DIAR_TESTS=1` and the four variables above;
- the OpenAI Python SDK against a running hark (`tests/compat/test_openai_sdk.py`);
- `scripts/parity.sh`, word error rate against `whisper-cli`, scored by `scripts/wer.py`;
- `scripts/vram.sh`, one copy of the weights under concurrent requests, then the idle unload;
- `scripts/jobs-restart.sh`, a job across a restart, cancel, delete and path roots.

It needs an NVIDIA GPU with `nvidia-smi`, the models above, `curl`, `python3`, `ffmpeg`, `uv`, and whisper.cpp's `whisper-cli` 1.8.6 (`~/.local/bin/whisper-cli`, or set `WHISPER_CLI`). One test downloads `tiny-q5_1`.

Its servers use ports 18797 to 18799 and their own jobs folder. An installed hark, at `HARK_URL` (`http://127.0.0.1:8797` by default), is left alone. When GPU memory is short, `HARK_TEST_FREE_LIVE=1` unloads the models of the installed hark for the run and loads them again at the end.

### Other checks

| Script | Checks |
|---|---|
| `scripts/quality.py` | Vocabulary, silence, tails and repeated text on a corpus, against a running hark or `whisper-cli` |
| `scripts/quality-synth.py` | Generates that corpus with a local speech server |
| `scripts/cohere.py` | The Cohere engine with the real model |
| `scripts/soak.sh` | GPU and process memory stay flat under a mixed load. Two hours, or `SOAK_SECS=600` for a short run. NVIDIA only |
| `scripts/jobs-restart.sh --systemd` | A job survives a restart of the installed service |

```bash
python3 scripts/quality.py --corpus tests/fixtures/quality --url http://127.0.0.1:8798 --out quality.json
```

```bash
python3 scripts/cohere.py --hark target/release/hark --helper ~/.local/lib/asr-helper/asr-helper \
  --model-dir ~/.local/share/hark/models --models ~/.local/share/hark/models --audio speech.wav
```

`cohere.py` starts its own hark on port 18811 and needs `ffmpeg`, `nvidia-smi` and 6000 MiB of free GPU memory. It prints `ok` or `FAIL` per check, never a transcript.

## Conventions

- Code comments are one or two factual lines: a constraint or a decision that is not obvious, not what the code does.
- No em or en dashes in code, docs or commit messages.
- No GitHub Actions. The local scripts prove a build.
- No personal audio or transcripts. Test speech is synthetic or from public corpora, and [tests/fixtures/README.md](tests/fixtures/README.md) lists the sources and licences.
- A change in behaviour comes with a test and an update of the page in `docs/` that describes it.
- `scripts/test.sh` stays green.
- After a dependency change, run `scripts/licenses/generate.sh` (needs `cargo install cargo-about --locked --features cli`) and commit `THIRD_PARTY_LICENSES.md`.

## Release

`scripts/release.sh` builds, tests and publishes the archives for the three systems from a clean `main` that matches `origin/main`; a dry run only warns when it differs. The version comes from `Cargo.toml`.

1. Run `scripts/release.sh --help` for the tools, machines and `HARK_RELEASE_*` variables it needs.
2. Run `scripts/release.sh --dry-run`. It builds, signs and smoke-tests everything, without a tag or a release.
3. Run `scripts/release.sh`.
