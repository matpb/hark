# Configuration

This page lists every key of the config file, with its default and its limits.

The file is `~/.config/hark/config.toml` on Linux, `~/Library/Application Support/hark/config.toml` on macOS and `%APPDATA%\hark\config.toml` on Windows. `scripts/config.example.toml` in the archive shows every key with its default.

- Every key has a default, so an empty or missing file works.
- hark refuses to start on an unknown key or a value outside its limits, and says why.
- Paths may start with `~`.
- Changes need a [restart](install.md#files-restart-and-reload), except the `[vocabulary.*]` tables, which can be reloaded.

`hark doctor` checks the file.

## `[server]`

| Key | Default | Meaning |
|---|---|---|
| `listen` | `"127.0.0.1:8797"` | Address and port to bind. |
| `allow_non_loopback` | `false` | Allow `listen` to be an address other machines can reach. |
| `allow_unauthenticated_remote` | `false` | Allow such an address without `api_key_file`. |
| `allowed_hosts` | `[]` | `Host` header values to accept besides `127.0.0.1`, `localhost` and `[::1]` with the port of `listen`. Write them with the port, for example `["hark.lan:8797"]`. |
| `api_key_file` | `""` | File holding the bearer key. Empty means no key. See [API key](security.md#api-key). |
| `max_upload_mb` | `500` | Largest upload, 1 to 16384. hark holds an upload in memory while it receives it. |
| `max_concurrent_uploads` | `4` | Audio uploads being received at once, at least 1. Covers transcriptions, jobs, `POST /hark/v1/diarize` and `POST /hark/v1/embed`. |
| `sync_max_audio_secs` | `1800` | Longest audio a transcription request accepts. Longer audio goes through [jobs](api.md#jobs). |
| `max_interactive_waiting` | `16` | Interactive requests that may wait for a decoder, at least 1. |
| `ffmpeg_timeout_secs` | `300` | Time limit for decoding one upload, at least 1. |
| `log_text` | `false` | Log transcript text at debug level. |
| `log_file` | `""` | Append the log to this file instead of stderr. hark creates the file (mode 0600 on Linux and macOS) and never rotates it. |

[Open hark to other machines](security.md#open-hark-to-other-machines) shows the network keys together.

## `[engine]`

| Key | Default | Meaning |
|---|---|---|
| `device` | `"auto"` | `"auto"`, `"cpu"` or `"gpu:N"` with a number `hark doctor` prints. `auto` takes a discrete GPU, then any other GPU, then the CPU. |
| `default_model` | `"large-v3-turbo"` | The model behind `whisper-1`. |
| `preload` | `true` | Load the default model at start. |
| `states` | `2` | Whisper decodes that run at once, 1 to 8. Each one costs GPU memory. |
| `max_loaded_models` | `1` | Whisper models kept in memory, 1 to 8. Loading one more evicts the least recently used. |
| `idle_unload_secs` | `900` | Free a model after this long without a request. `0` never does. |
| `pin_default_model` | `false` | Keep the default model loaded. See [Keep the default model loaded](#keep-the-default-model-loaded). |
| `cpu_threads` | `8` | Threads for decoding on the CPU, shared between the states. At least 1. |
| `gpu_retry_secs` | `600` | After a fallback to the CPU, try the GPU again this often while idle. `0` never does. |
| `recycle_after_chunks` | `500` | Reload the model on a fresh GPU device after this many decoded chunks. `0` never does, 1000000000 is the maximum. |
| `vocabulary_prompt` | `"sentence"` | How [vocabulary](vocabulary.md) is written into whisper's prompt: `"sentence"` ("We talked about A, B and C.") or `"list"` ("A, B, C"). |

`states` and `max_loaded_models` do not apply to [Cohere](cohere.md), which runs one request at a time in its own slot.

### Start and preload

hark binds the port, loads the default model, then reports ready to systemd. Connections made meanwhile wait. When the preload fails, hark still reports ready, shows the error in `hark status` and tries again on the first request.

Each time the default model loads on a GPU, hark decodes a 3 s clip before it takes requests, so the first request is as fast as the next ones.

### Fallback to the CPU

When the GPU runs out of memory or fails, hark moves to the CPU, repeats the interrupted work there and reports `degraded` in `/health`. Every `gpu_retry_secs`, once idle, it tries the GPU again. Any other decode failure is retried once on the same device, then fails the request.

### Device recycle

GPU drivers keep a little memory for each decode. hark reloads the model on a fresh device at the first idle moment after `recycle_after_chunks` chunks, which keeps that memory flat over days of use. Past twice the count, it stops starting new chunks until the running ones finish, then recycles. The count is in `GET /hark/v1/status`.

### Keep the default model loaded

With `pin_default_model = true`:

- The default model is never unloaded for idleness, nor evicted by a request for another model. Unloading or deleting it through the API still works.
- `idle_unload_secs` applies to the other models only.
- `max_loaded_models` includes the default, and at least one other model fits beside it.
- Other models load beside the default and run at the same time. On a GPU they get fewer than `states` decode states when memory is short. One that does not fit is refused with 503 `insufficient_gpu_memory`.
- The device recycle waits until the other models have left and the default has been unused for 60 s. Past twice `recycle_after_chunks`, it no longer waits for the 60 s.

### A profile for an 8 GB card

```toml
[engine]
states = 1
idle_unload_secs = 300
```

One state keeps GPU memory near the size of the model plus one decode buffer. The shorter idle time hands the memory back to games and other programs sooner. A quantized model such as `large-v3-turbo-q5_0` lowers it further.

## `[models]`

| Key | Default | Meaning |
|---|---|---|
| `dir` | the models folder of [your OS](install.md#files-restart-and-reload) | Where `hark models pull` writes. |
| `extra_dirs` | the models folder of the Wspr dictation app (`~/.config/Wspr/models` on Linux) | Folders searched for existing model files. hark only reads them. `dir` may not be one of them or sit inside one. |

### `[models.word_timestamps]`

Maps a model id to `"dtw"` or `"heuristic"`:

```toml
[models.word_timestamps]
"large-v3-turbo" = "heuristic"
```

Every whisper model uses `dtw` unless you set it to `heuristic`. `dtw` gives better word times. `heuristic` decodes faster, because `dtw` turns off flash attention. A quantized model follows the setting of its base model.

## `[aliases]`

Extra model names, each pointing at a catalog id:

```toml
[aliases]
"fast" = "small"
"whisper-1" = "large-v3-turbo"
```

Two aliases are built in and follow `engine.default_model`: `whisper-1` and `gpt-4o-transcribe-diarize`. An entry of the same name overrides them.

## `[vad]`

Voice activity detection finds the speech in a recording, so silence is not decoded into invented text.

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `true` | Trim silence before decoding. A request can override it with `x_vad`. |
| `model` | `"ggml-silero-v5.1.2.bin"` | File name looked up in `models.dir` and `models.extra_dirs`, or an absolute path. |

The detector runs on the CPU. When its file is present it checks every request, also with `x_vad=false`: audio without speech returns no text, and text decoded where nobody spoke is removed. That check is more sensitive than the trimming, so a short word after a pause is kept. When the file is missing, hark logs a warning and works without it.

## `[jobs]`

| Key | Default | Meaning |
|---|---|---|
| `dir` | the jobs folder of [your OS](install.md#files-restart-and-reload) | One folder per job. Only one hark can use it at a time. |
| `path_roots` | `["~"]` | Folders a job may read local files from. `[]` turns path jobs off; uploads still work. |
| `keep_results_days` | `7` | Delete a finished job after this many days, at least 1. |
| `ffmpeg_timeout_secs` | `3600` | Time limit for decoding one job's audio, at least 1. |
| `min_free_mb` | `2048` | Refuse a job upload that would leave less than this free on the disk of `dir`. |
| `max_queued` | `100` | Jobs that may wait, at least 1. |

## `[diarization]`

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Turn speaker labels on. `hark serve --diarization` does the same. |
| `helper` | `"~/.local/lib/speaker-helper/speaker-helper"`, on Windows `%LOCALAPPDATA%\hark\speaker-helper\speaker-helper.exe` | The helper program. |
| `model` | `"nemotron3-diar"` | Catalog id of the diarization model. |
| `voiceprint_model` | `"titanet-large-192"` | Catalog id of the voiceprint model. |
| `device` | `"auto"` | `"auto"` uses hark's own GPU (on macOS the helper picks), `"cpu"`, or the exact description of a device. |
| `lease_secs` | `30` | Close a live session after this long without audio. |
| `max_concurrent` | `1` | File passes that run at once. Others wait in order. |
| `max_audio_secs` | `14400` | Longest audio `POST /hark/v1/diarize` accepts. |

Setup is in [Speaker labels](diarization.md).

## `[vocabulary.<name>]`

| Key | Default | Meaning |
|---|---|---|
| `terms` | `[]` | Words and phrases to expect. |
| `files` | `[]` | Text files with one term per line, up to 1 MiB each. |
| `wspr_config` | `""` | A `config.json` of the Wspr dictation app, whose custom vocabulary is imported. |

A name is 1 to 64 characters from `a-z`, `0-9`, `_` and `-`, and cannot be `none`. See [Vocabulary](vocabulary.md).

## `[corrections]`

Maps a decoded word to the word to write. Up to 200 entries, single words of at most 64 characters. See [Word corrections](vocabulary.md#word-corrections).
