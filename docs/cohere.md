# Cohere Transcribe 2

This page covers the second engine: what it does differently from whisper, how to set it up on Linux, and what happens when it fails.

Whisper is the default engine. Cohere Transcribe 2 is an option for Linux with a GPU. hark runs it through `asr-helper`, a separate program you build from the source tree.

hark never changes engine by itself. A request for Cohere is answered by Cohere or fails with an error that says why.

## What differs from whisper

| | Whisper | Cohere |
|---|---|---|
| Languages | about 100 | [12](#languages) |
| Profiles, `prompt`, `keywords` | used | ignored |
| Word corrections | applied | applied |
| `language` in `verbose_json` | detected | empty unless the request names one |
| Segments | from whisper | sentences of at most 30 s |
| `tokens`, `avg_logprob`, `no_speech_prob` | filled | empty, 0 and 0 |
| Runs at once | `engine.states` | one |
| Without a GPU | runs on the CPU | refused with 503 `model_unavailable` |

Cohere has its own slot next to whisper, so `engine.states` and `engine.max_loaded_models` do not apply to it. `engine.idle_unload_secs` does, unless Cohere is the default model and `engine.pin_default_model` is on.

### Languages

`en`, `fr`, `de`, `it`, `es`, `pt`, `el`, `nl`, `pl`, `ko`, `vi` and `ar`. Any other language in the `language` field is refused with 400 `unsupported_language`. Name a whisper model for those.

## Set it up

You need:

- Linux, hark running on a Vulkan GPU, and 3112 MiB of free GPU memory;
- 2.4 GB of disk for the model;
- Rust with `cargo`, `cmake`, a C++ compiler, `glslc` and `python3` to build the helper. The build downloads its dependencies.

The release archive does not hold the helper's source or its installer, so start from the repository:

```bash
git clone https://github.com/matpb/hark && cd hark
scripts/install-asr-helper.sh
hark models pull cohere-transcribe-2
```

The script builds the helper, installs it as `~/.local/lib/asr-helper/asr-helper` and keeps the previous one as `asr-helper.prev`. It does not touch hark, its config or its service. To put the helper elsewhere, set [`HARK_ASR_HELPER`](cli.md#environment-variables) for the service.

Try it by name:

```bash
curl http://127.0.0.1:8797/v1/audio/transcriptions -F file=@memo.m4a -F model=cohere-transcribe-2
```

The `x-hark-model` header of the response names the model that answered.

## Choose who uses it

**One app.** Add an alias, restart hark, and set that app's model to `cohere`:

```toml
[aliases]
cohere = "cohere-transcribe-2"
```

**Every app.** Make it the default, so `whisper-1` means Cohere, and restart hark:

```toml
[engine]
default_model = "cohere-transcribe-2"
```

`hark doctor` then also checks the helper.

## Waiting for GPU memory

Cohere starts only when 3112 MiB of GPU memory are free. When whisper is a pinned default that is not loaded yet, hark also keeps room for it.

With less, a request gets 503 `insufficient_gpu_memory` and a `Retry-After` header, and the message says how much is needed and how much is free. The next request tries again.

When Cohere is the default and both `engine.pin_default_model` and `engine.preload` are on, hark also looks every 10 s by itself and loads Cohere once there is room. Unloading or deleting the model through the API ends that wait. A start that failed for another reason is not retried in the background.

## When a request fails

| Cause | Answer |
|---|---|
| The language is not one of the 12 | 400 `unsupported_language`; a job is refused when you submit it |
| Not enough free GPU memory | 503 `insufficient_gpu_memory` with `Retry-After` |
| The helper is missing or cannot start, or hark runs on the CPU | 503 `model_unavailable` |
| The model file is missing | 404 `model_not_found` |
| The helper crashes or hangs, twice in a row | 500 `model_crashed` |
| The helper reports an error for this audio | 500 `transcription_failed` |

A job that fails this way ends `failed`, with the same text in its `error`. Every failure logs one warning and is counted in the [status](api.md#cohere-in-the-status). It never makes hark `degraded`.

An app that prefers a whisper transcript to an error can send the request again with `model=large-v3-turbo`.

## Go back to whisper

1. Set `default_model = "large-v3-turbo"` and remove your `cohere` alias.
2. Restart hark.
3. To free the disk space:

   ```bash
   hark models rm cohere-transcribe-2
   scripts/install-asr-helper.sh --uninstall
   ```

The uninstall removes `~/.local/lib/asr-helper` and refuses while the config file still has Cohere as the default.

## The helper

The [asr-helper README](https://github.com/matpb/hark/blob/main/asr-helper/README.md) describes its command line, its protocol and its licences. The model is Apache-2.0: https://huggingface.co/handy-computer/cohere-transcribe-2.0-gguf
