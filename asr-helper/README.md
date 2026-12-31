# asr-helper

A child process for hark that runs the Cohere Transcribe 2 model through
[transcribe.cpp](https://github.com/handy-computer/transcribe.cpp). It is a
separate program because its ggml cannot be linked into hark. It reads commands
and audio on stdin and writes replies on stdout. Linux only.

## Build

```
cargo build --release --features vulkan
```

Needs `cmake`, a C++ compiler, and `glslc` for the Vulkan feature. Without `--features vulkan` the build runs on the CPU only.

`cargo test` needs no model and no GPU.

To install it where hark looks for it (`~/.local/lib/asr-helper/asr-helper`), run `scripts/install-asr-helper.sh` from the repository root.

## Usage

```
asr-helper --model PATH --device DEVICE [--device-ordinal N]
asr-helper --version
```

`DEVICE` is the exact description of a Vulkan GPU (for example
`NVIDIA GeForce RTX 5060 Ti`) or `cpu`. There is no fallback to another device.
With `cpu` the GPU driver is not loaded.

`--device-ordinal N` picks one of several Vulkan GPUs with that same
description: `N` counts them from 0 in the order the library lists them, and is 0
when not given. A number past the last one is `device_unavailable`. With `cpu`
it has no effect. hark passes it only when `N` is above 0.

`--version` prints `asr-helper 0.1.0 protocol 1`. Bad arguments exit 2.

## Protocol 1

### Start-up

The helper loads the model, decodes 1 s of silence to warm it up, then writes:

```
{"type":"hello","protocol":1,"device":"NVIDIA GeForce RTX 5060 Ti","languages":["en","fr"],"load_ms":812,"warm_ms":140}
```

If that fails it writes one error line and exits 4:

```
{"type":"error","code":"device_unavailable","message":"..."}
```

The code is `device_unavailable` or `model_unavailable`.

### Input

Each command is a JSON line ending in `\n`. After a `run` line come exactly
`samples * 4` bytes of little-endian f32 mono 16 kHz audio.

```
{"op":"run","id":7,"samples":176000,"language":"en"}
{"op":"cancel","id":7}
```

`language` may be null for automatic detection. `samples` is 1 to 9600000.
Non-finite samples are read as 0.0.

### Replies

Every run gets exactly one line with its id:

```
{"type":"result","id":7,"text":"And so, my fellow Americans.","truncated":false,"segments":[{"start":0.0,"end":11.0,"text":"And so, my fellow Americans.","words":[{"word":"And","start":0.32,"end":0.58}]}],"run_ms":153}
{"type":"cancelled","id":7}
{"type":"error","id":7,"code":"unsupported_language","message":"..."}
```

- The error code is `unsupported_language`, `invalid_audio` or `failed`.
  Audio under 320 samples (20 ms) is `invalid_audio`.
- Times are seconds from the start of that run's audio.
- `truncated` means the model stopped early and the text is partial.
- Transcripts use the clean style with word timestamps.

### Rules

- Send the next `run` only after the reply to the previous one.
- A `cancel` for any other id is ignored. A run that finishes before the cancel
  takes effect still replies with `result`. The model checks for a cancel between
  pieces of audio (at most 35 s each) and between decode steps, not while it
  encodes a piece.
- A protocol violation (a second run before the reply, an unreadable header, an
  unknown op, `samples` out of range, or end of input inside a command) prints a
  message on stderr and exits 2.
- End of input ends the process at once with code 0, during a run or the model
  load too. Keep stdin open until the replies are read.
- The helper is killed when its parent dies. Linux ties this to the parent
  thread that started it, so start it from a thread that lives as long as the
  parent.
- stdout carries only the protocol. Library messages go to stderr.

## Licences

- transcribe.cpp: MIT.
- ggml: MIT.
- miniz and the Silero VAD code vendored in transcribe.cpp: MIT.
- The Rust crates: MIT or Apache-2.0.
- The model file is Apache-2.0 and is downloaded separately.

This program is MIT.
