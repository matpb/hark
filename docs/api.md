# API

This page is the reference for every HTTP route: transcriptions, jobs, models, status, errors and limits.

The base address is `http://127.0.0.1:8797`. OpenAI clients use `http://127.0.0.1:8797/v1`.

| Route | Does |
|---|---|
| `POST /v1/audio/transcriptions` | [Transcribe a file](#transcriptions) |
| `GET /v1/models` | [List installed models and aliases](#openai-model-list) |
| `GET /v1/models/{id}` | One of them |
| `GET /health` | [Is hark up](#health); needs no key |
| `GET /hark/v1/status` | [Device, models, queues, errors](#status) |
| `GET /hark/v1/models` | [The catalog](#model-management) |
| `POST /hark/v1/models/pull` | Download a model |
| `POST /hark/v1/models/{id}/load` | Load a model |
| `POST /hark/v1/models/{id}/unload` | Unload a model |
| `DELETE /hark/v1/models/{id}` | Delete a model |
| `POST /hark/v1/jobs` | [Submit a job](#jobs) |
| `GET /hark/v1/jobs` | List jobs |
| `GET /hark/v1/jobs/{id}` | One job |
| `GET /hark/v1/jobs/{id}/result` | Its transcript |
| `DELETE /hark/v1/jobs/{id}` | Cancel or delete it |
| `POST /hark/v1/diarize` | [Who spoke when](diarization.md#who-spoke-when-without-a-transcript) |
| `POST /hark/v1/diarize/sessions` | [Open a live session](diarization.md#live-sessions) |
| `POST /hark/v1/diarize/sessions/{id}/audio` | Send it audio |
| `PATCH /hark/v1/diarize/sessions/{id}` | Switch voiceprints on or off |
| `DELETE /hark/v1/diarize/sessions/{id}` | Close it |
| `POST /hark/v1/embed` | [Voiceprints for known turns](diarization.md#voiceprints) |

When you set a key, send `Authorization: Bearer <key>` on every route except `/health`. A request with an `Origin` header, or with a `Host` header hark does not know, gets 403 on every route. See [Security](security.md).

## Transcriptions

```bash
curl http://127.0.0.1:8797/v1/audio/transcriptions -F file=@memo.m4a -F model=whisper-1
```

### Request fields

The body is `multipart/form-data`.

| Field | Values | Meaning |
|---|---|---|
| `file` | required | The audio. See [Audio formats](#audio-formats). |
| `model` | required | A catalog id, an alias, or `whisper-1` for the default model. |
| `language` | ISO 639-1 code such as `en` | Spoken language. Detected when absent. |
| `prompt` | text | Context for whisper: names, topic, style. |
| `keywords[]` | one term per field, up to 100 | Terms to expect. See [Keywords](vocabulary.md#keywords-per-request). |
| `response_format` | `json` (default), `text`, `srt`, `vtt`, `verbose_json`, `diarized_json` | See [Response formats](#response-formats). |
| `temperature` | 0 to 1, default 0 | Sampling temperature. |
| `timestamp_granularities[]` | `segment`, `word` | What `verbose_json` returns, `segment` when absent. Only valid with that format. |
| `x_vocabulary` | profile name, default `default` | [Vocabulary profile](vocabulary.md#profiles). `none` sends none. |
| `x_priority` | `interactive` (default), `batch` | The lane. `live` is reserved and refused. |
| `x_vad` | `true`, `false` | Trim silence before decoding. Follows `vad.enabled` when absent. |
| `x_diarize` | `true`, `false` | [Speaker labels](diarization.md#transcripts-with-speakers). |

Fields that start with `x_` are hark's own. `stream` is accepted and ignored, and so are fields hark does not know. `x_embeddings` is refused here and on jobs: voiceprints come from the [diarization routes](diarization.md#voiceprints).

### Examples

Subtitles:

```bash
curl http://127.0.0.1:8797/v1/audio/transcriptions \
  -F file=@memo.m4a -F model=whisper-1 -F response_format=srt
```

Word and segment timestamps:

```bash
curl http://127.0.0.1:8797/v1/audio/transcriptions \
  -F file=@memo.m4a -F model=whisper-1 -F response_format=verbose_json \
  -F 'timestamp_granularities[]=word' -F 'timestamp_granularities[]=segment'
```

A language, a profile and a prompt:

```bash
curl http://127.0.0.1:8797/v1/audio/transcriptions \
  -F file=@memo.m4a -F model=whisper-1 -F language=en \
  -F x_vocabulary=work -F prompt="Meeting about the Q3 roadmap."
```

Background work that does not delay dictation:

```bash
curl http://127.0.0.1:8797/v1/audio/transcriptions \
  -F file=@long.m4a -F model=whisper-1 -F x_priority=batch
```

hark's own fields from the OpenAI Python SDK:

```python
result = client.audio.transcriptions.create(
    model="whisper-1",
    file=f,
    response_format="verbose_json",
    timestamp_granularities=["word", "segment"],
    extra_body={"x_vocabulary": "work", "x_priority": "batch"},
)
```

### Response formats

| Format | Body |
|---|---|
| `json` | `{"text", "usage": {"type": "duration", "seconds"}}` |
| `text` | The transcript as plain text |
| `srt`, `vtt` | Subtitles as plain text |
| `verbose_json` | `task`, `language`, `duration`, `text`, `usage`, `segments` and, when asked, `words` |
| `diarized_json` | `task`, `duration`, `text`, `usage` and one segment per speaker run. See [Speaker labels](diarization.md#transcripts-with-speakers). |

In `verbose_json`:

- `language` is the full name in lower case, such as `english`.
- `segments` holds `id`, `seek`, `start`, `end`, `text`, `tokens`, `temperature`, `avg_logprob`, `compression_ratio` and `no_speech_prob`. It is there unless you asked for `word` alone.
- `words` holds `word`, `start` and `end`. It is there when you asked for `word`.
- Times are in seconds.

Audio shorter than 1 s returns an empty `text` with status 200. So does audio without speech when the [voice activity model](configuration.md#vad) is installed.

### Response headers

| Header | When | Meaning |
|---|---|---|
| `x-request-id` | every transcription response, errors included | Finds the request in the log. |
| `x-hark-model` | successful transcriptions | The catalog id of the model that answered. |
| `Retry-After` | 429, and 503 `insufficient_gpu_memory` | Seconds to wait before trying again. |

### Audio formats

16 kHz WAV files are read directly, with 8 to 32-bit integer or 32-bit float samples and any number of channels. `ffmpeg` decodes the rest: WAV at other rates, MP3, AAC, M4A, MP4, MOV, FLAC, OGG and Opus, WebM, MKV, AMR, AIFF, CAF, AU, WMA, AVI, FLV, MPEG, AC-3, DTS, TrueHD, WavPack, APE, TTA, Musepack, GSM and VOC. Playlists and other formats that point at further files are refused.

### Scheduling

`x_priority` picks the lane. Interactive requests always run first, and hark interrupts batch chunks to make room for them; an interrupted chunk is decoded again later. [Jobs](#jobs) run in the batch lane.

When the client disconnects, hark stops its request.

## Jobs

Use a job for audio over `server.sync_max_audio_secs` (30 minutes by default), or for work that must survive a restart. One job runs at a time, oldest first, on up to 24 hours of audio.

```bash
# upload a file
curl http://127.0.0.1:8797/hark/v1/jobs -F file=@lecture.m4a -F model=whisper-1

# or name a local file under jobs.path_roots
curl http://127.0.0.1:8797/hark/v1/jobs -H 'content-type: application/json' \
  -d '{"path": "/home/you/audio/lecture.m4a", "model": "whisper-1"}'
```

The answer is 202 with the job:

```json
{
  "id": "job_k3v7q2m5x4a6b2cd",
  "status": "running",
  "progress": 0.42,
  "audio_seconds": 5400.0,
  "model": "large-v3-turbo",
  "created_at": "2030-01-15T09:00:00Z",
  "started_at": "2030-01-15T09:00:01Z",
  "finished_at": null,
  "error": null,
  "resumed_from_chunk": null
}
```

| Field | Meaning |
|---|---|
| `id` | `job_` and 16 characters. |
| `status` | `queued`, `running`, `succeeded`, `failed` or `cancelled`. |
| `progress` | 0 to 1. |
| `audio_seconds` | Length of the audio, null until it is decoded. |
| `model` | The model that transcribes it. |
| `created_at`, `started_at`, `finished_at` | UTC times, null until they happen. |
| `error` | Why it failed. |
| `resumed_from_chunk` | The chunk it continued from after a restart. |
| `diarization` | Only on a job with speakers. See [Speakers on jobs](diarization.md#speakers-on-jobs). |

### Submit

Both bodies take the [request fields](#request-fields) of a transcription. In JSON, `path` replaces `file`, `keywords` and `timestamp_granularities` are arrays, and `x_vad` and `x_diarize` are booleans. `path` must be absolute, and the file must sit under `jobs.path_roots` once symbolic links are resolved. `x_priority` is checked and has no effect: a job is always batch work.

A job keeps the vocabulary terms, keywords and corrections in force when you submit it.

### List

`GET /hark/v1/jobs` returns `{"object": "list", "data": [...]}`, newest first.

| Query | Values |
|---|---|
| `status` | One of the five statuses |
| `limit` | 1 to 1000, default 100 |

### Result

```bash
curl 'http://127.0.0.1:8797/hark/v1/jobs/job_k3v7q2m5x4a6b2cd/result?response_format=srt'
```

`response_format`, `x_diarize` and `timestamp_granularities[]` default to the values given at submit. You can fetch the same job in several formats.

### Cancel and delete

`DELETE` cancels a queued or running job and returns it. On a finished job it deletes the job and its transcript, and returns `{"id", "deleted": true}`.

### Restarts and retention

After a restart a running job continues from its first unfinished chunk, and a job that was still decoding its audio decodes it again. A job during which hark stops unexpectedly 3 times in a row, with no chunk finished in between, fails with `hark stopped unexpectedly 3 times while running this job`. Finished jobs are deleted after `jobs.keep_results_days` (7 by default).

## Models

### OpenAI model list

`GET /v1/models` lists the installed transcription models, then the aliases that point at one. Each item is `{"id", "object": "model", "created", "owned_by": "hark"}`.

### Model management

`GET /hark/v1/models` returns the whole catalog in `data`:

| Field | Meaning |
|---|---|
| `id`, `file`, `size_bytes`, `sha256` | The catalog entry. |
| `kind` | `transcription`, `vad` or `diarization`. |
| `installed` | The file is on disk. |
| `location` | `models_dir`, `extra_dir` or null. |
| `loaded` | It is in memory. |
| `active` | It is the one whose decode states are in use. |

```bash
curl http://127.0.0.1:8797/hark/v1/models/pull -H 'content-type: application/json' \
  -d '{"id": "large-v3-turbo-q5_0"}'
```

| Route | Answers |
|---|---|
| `pull` | `{"id", "file", "size_bytes", "status", "downloaded", "shared_download"}` once the file is there. `status` is `installed` or `already_installed`. Two pulls of one model share the download. |
| `load` | `{"id", "loaded": true}` once it is loaded. |
| `unload` | `{"id", "unloaded", "loaded": false}` once its running work is done. |
| `DELETE` | `{"id", "deleted": true}`. Takes a catalog id, not an alias, and never touches `models.extra_dirs`. |

## Health

`GET /health` answers `{"status": "ok", "version": "..."}`. `status` is `degraded` while hark runs on the CPU after a GPU failure.

## Status

`GET /hark/v1/status` describes the running daemon. `hark status` prints the main lines of it.

| Field | Meaning |
|---|---|
| `device` | `name`, `index`, and `fell_back_from`, the GPU hark left for the CPU. |
| `degraded` | True after such a fallback. |
| `models` | [Models in memory](#models-in-the-status). |
| `queues` | Waiting chunks per lane: `interactive`, `batch`, `live` (always 0). |
| `running` | One entry per decode state: `state`, `status` (`idle`, `reserved`, `running`, `aborting`), `lane`, `request_id`, `model`, `chunk`. |
| `aborted_chunks` | Batch chunks interrupted for interactive work. |
| `last_error` | `message` and `time`, or null. |
| `recycle_failures` | Device recycles that failed. |
| `jobs` | `queued` and `running` counts. |
| `default_model` | The model `whisper-1` resolves to. |
| `default_model_state` | [How it is doing](#default-model-state). |
| `cohere` | [Failures of the Cohere engine](#cohere-in-the-status). |
| `diarization` | [Speaker labels](#diarization-in-the-status). |

### Models in the status

| Field | Meaning |
|---|---|
| `id` | Catalog id. |
| `load_ms` | How long the load took. |
| `last_load_reason` | `preload`, `request`, `admin`, `reload_after_idle`, `device_fallback`, `gpu_retry` or `recycle`. |
| `states` | Decode states. |
| `vram_per_state_mib` | Measured GPU memory of one state. |
| `file_mib` | Size of the model file. |
| `realtime_factor` | Decode time divided by audio time, averaged over the last 50 chunks. Lower is faster. |
| `active` | False for a model that is loaded but not in use. |
| `chunks_since_recycle`, `recycles` | Counters of the [device recycle](configuration.md#device-recycle). |

### Default model state

```json
{
  "state": "waiting_for_gpu_memory",
  "reason": "insufficient_gpu_memory",
  "message": "not enough free GPU memory to load ...",
  "need_mib": 3112,
  "free_mib": 900
}
```

`state` is one of:

| State | Meaning |
|---|---|
| `ready` | Loaded. |
| `loading` | Being loaded. |
| `not_loaded` | Never loaded, or unloaded. The next request loads it. |
| `failed` | The last load failed. |
| `waiting_for_gpu_memory` | Cohere is the default and needs more free GPU memory. It stays during a new try, until Cohere starts. |

`reason` is `insufficient_gpu_memory`, `model_unavailable`, `model_crashed` or null, and `message` explains it. `need_mib` and `free_mib` are set after a refusal for memory.

### Cohere in the status

`cohere` holds `failures`, a count per reason since start, and `last_failure` with `reason`, `message` and `time`, or null. The reasons are `unsupported_language`, `insufficient_gpu_memory`, `model_unavailable`, `model_crashed` and `transcription_failed`. Each failed request or job counts once. Refusals because the queue is full, cancelled requests and a missing model file do not count.

### Diarization in the status

| Field | Meaning |
|---|---|
| `enabled` | `[diarization]` is on. |
| `installed` | The helper and the diarization model are there. |
| `voiceprint_model_installed` | Voiceprints are available. |
| `session` | The live session: `device`, `age_secs`, `slots`, `vram_mib`. Null when there is none. |
| `model` | The configured diarization model. |
| `running`, `queued` | File passes. |
| `device` | Where the last file pass ran. |
| `device_reason` | Why it ran there. See [Where a file pass runs](diarization.md#where-a-file-pass-runs). |
| `load_secs`, `realtime_factor` | Timing of the last file pass. |
| `last_error` | The last failure, or null. |

## Limits

| Limit | Value | Over it |
|---|---|---|
| Upload | `server.max_upload_mb`, 500 MB | 413 `file_too_large` |
| Audio in a transcription | `server.sync_max_audio_secs`, 1800 s | 413 `audio_too_long` |
| Audio in a job | 24 hours | the job fails |
| Audio in `POST /hark/v1/diarize` | `diarization.max_audio_secs`, 14400 s | 400 `audio_too_long` |
| Audio body of a live session request | 64 MiB | 400 `bad_audio` |
| Uploads received at once | `server.max_concurrent_uploads`, 4 | 429 `too_many_uploads` |
| Interactive requests waiting | `server.max_interactive_waiting`, 16 | 429 `rate_limit_exceeded` |
| Jobs waiting | `jobs.max_queued`, 100 | 429 `queue_full` |
| Form fields, keywords not counted | 64 | 400 `too_many_fields` |
| One text field | 64 KiB | 400 `field_too_large` |
| Keywords | 100, of 50 characters each | 400 `too_many_keywords`, `invalid_value` |
| Keywords and `prompt` together | 223 tokens | 400 `keywords_too_long` |
| `model` | 128 characters | 404 `model_not_found` |
| JSON body of a job | 1 MiB | 413 `body_too_large` |
| Turns in `POST /hark/v1/embed` | 1 to 20000 | 400 `invalid_value` |

A `prompt` without keywords has no token limit: whisper keeps the end that fits.

## Errors

Errors use OpenAI's envelope. `param` names the field at fault, or is null.

```json
{
  "error": {
    "message": "...",
    "type": "invalid_request_error",
    "param": "model",
    "code": "model_not_found"
  }
}
```

`type` is `invalid_request_error`, `rate_limit_error` or `server_error`.

| Status | Code | Meaning | What to do |
|---|---|---|---|
| 400 | `missing_required_parameter` | `file` or `model` is absent. | Send it. |
| 400 | `invalid_value` | A field has a value hark does not accept. | Read `param` and `message`. |
| 400 | `unsupported_value` | `x_priority=live`. | Use `interactive` or `batch`. |
| 400 | `unsupported_language` | Cohere lacks this language. | Name a [whisper model](cohere.md#languages). |
| 400 | `field_too_large`, `too_many_fields` | A [limit](#limits) on the form. | Send less. |
| 400 | `too_many_keywords`, `keywords_too_long` | Too many keywords, or they do not fit in the prompt. | Send fewer. |
| 400 | `invalid_multipart` | The form is malformed. | Let your HTTP client build the form and its header. |
| 400 | `invalid_json` | The JSON body of a job is malformed. | Fix it. |
| 400 | `invalid_audio` | The file cannot be decoded. | Check it with `ffprobe`. |
| 400 | `invalid_request` | `POST /hark/v1/diarize` without `file` or `path`. | Send one. |
| 400 | `missing_field` | `POST /hark/v1/embed` without `turns`. | Send it. |
| 400 | `audio_too_long` | Over `diarization.max_audio_secs`. | Split the file or raise the limit. |
| 400 | `diarization_disabled`, `diarizer_not_installed`, `diarization_failed`, `diarization_not_requested`, `voiceprint_model_not_installed`, `voiceprint_model_unavailable`, `no_capacity`, `session_limit`, `session_expired`, `bad_audio`, `embed_failed` | Speaker labels. | See [Speaker labels, errors](diarization.md#errors). |
| 401 | `invalid_api_key` | The key is missing or wrong. | Send `Authorization: Bearer <key>`. |
| 403 | `origin_forbidden` | The request comes from a web page. | Call hark from a server or a desktop app. |
| 403 | `host_forbidden` | hark does not know this `Host`. | Add it to [`allowed_hosts`](security.md#open-hark-to-other-machines). |
| 403 | `path_not_allowed` | The path is outside `jobs.path_roots`, or is not a readable file. | Move the file, extend the roots or upload it. |
| 404 | `model_not_found` | The model is unknown or not installed. | `hark models pull <id>`. |
| 404 | `job_not_found` | No such job. It may have been deleted after its retention time. | List the jobs. |
| 404 | `not_found` | No such route. | Check the URL. |
| 409 | `job_not_finished` | The result is not ready. | Poll the job. |
| 409 | `job_failed`, `job_cancelled` | There is no result. | Read the job's `error`, submit again. |
| 409 | `model_busy` | The model is being deleted. | Try again. |
| 409 | `model_read_only` | The model sits in `models.extra_dirs`. | Delete it with the program that owns it. |
| 413 | `file_too_large` | Over `server.max_upload_mb`. | Compress it, or submit a job by `path`. |
| 413 | `audio_too_long` | Over `server.sync_max_audio_secs`. | Submit a [job](#jobs). |
| 413 | `body_too_large` | The JSON body of a job is over 1 MiB. | Send less. |
| 415 | `unsupported_media_type` | A job that is neither multipart nor JSON. | Set `content-type`. |
| 429 | `rate_limit_exceeded` | The interactive queue is full. | Wait for `Retry-After`. |
| 429 | `too_many_uploads` | Too many uploads at once. | Wait for `Retry-After`. |
| 429 | `queue_full` | Too many jobs are waiting. | Wait for `Retry-After`. |
| 499 | `request_cancelled` | The request was cancelled before it finished. | Send it again if you still need it. |
| 500 | `transcription_failed` | The decode failed. | Read the log, try again. |
| 500 | `model_crashed` | The Cohere helper crashed or hung twice. | See [Cohere](cohere.md#when-a-request-fails). |
| 500 | `ffmpeg_unavailable` | `ffmpeg` is missing or cannot run. | Install it, run `hark doctor`. |
| 500 | `staging_failed`, `job_store_error`, `model_store_error` | hark cannot write or read its files. | Check the free space and permissions of `jobs.dir` or `models.dir`. |
| 500 | `internal_error` | An unexpected failure. | Look up the request id in the log and report it. |
| 502 | `model_download_failed` | The download broke or its checksum is wrong. | Try again. |
| 503 | `model_unavailable` | The model cannot be loaded. | Read the message, run `hark doctor`. |
| 503 | `insufficient_gpu_memory` | The model needs more free GPU memory. | See [Troubleshooting](troubleshooting.md#503-insufficient_gpu_memory). |
| 504 | `model_download_timeout` | The download was too slow. | Try again. |
| 507 | `insufficient_storage` | The upload would fill the jobs disk. | Free space, or lower `jobs.min_free_mb`. |

Error messages never hold file paths. When a message ends with a request id, that id finds the details in the log.

A wrong method on a known route gets a plain 405.
