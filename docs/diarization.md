# Speaker labels

This page covers speaker diarization: turning it on, transcripts with speakers, jobs, live sessions and voiceprints.

Diarization tells who spoke when. hark labels speakers `A`, `B`, `C` in order of first appearance, up to 8; more people are merged into 8. It is off by default, and a request that does not ask for speakers gets the same answer with it on or off.

## Set it up

The release archive ships `speaker-helper`, a separate program that does the work, and the installer puts it in place. You need about 1 GB of free GPU memory for a live session. File passes use the GPU when there is room and the CPU, more slowly, when there is not. The GPU backend is Vulkan on Linux and Windows and Metal on macOS.

1. Download the models. `titanet-large-192` is only for [voiceprints](#voiceprints).

   ```bash
   hark models pull nemotron3-diar
   hark models pull titanet-large-192
   ```

2. Turn it on in the [config file](install.md#files-restart-and-reload):

   ```toml
   [diarization]
   enabled = true
   ```

3. Restart hark, then check:

   ```bash
   hark doctor
   ```

`hark doctor` prints a line for the helper, one for the diarization model and one for the voiceprint model. A missing helper or diarization model is a FAIL. A missing voiceprint model is a warning.

`GET /hark/v1/status` shows `"enabled": true, "installed": true` under `diarization`. An app can read these two fields to decide whether to offer speaker labels.

The other settings are in [Configuration](configuration.md#diarization). To try it without touching the config file, run `hark serve --diarization` by hand.

## Transcripts with speakers

Ask for `diarized_json`:

```bash
curl http://127.0.0.1:8797/v1/audio/transcriptions \
  -F file=@meeting.m4a -F model=whisper-1 -F response_format=diarized_json
```

```json
{
  "task": "transcribe",
  "duration": 6.0,
  "text": "Good morning, shall we start? Yes, let's begin.",
  "segments": [
    {"type": "transcript.text.segment", "id": "seg_001", "start": 0.2, "end": 2.4, "text": "Good morning, shall we start?", "speaker": "A"},
    {"type": "transcript.text.segment", "id": "seg_002", "start": 2.9, "end": 5.1, "text": "Yes, let's begin.", "speaker": "B"}
  ],
  "usage": {"type": "duration", "seconds": 6.0}
}
```

Or add `x_diarize=true` to any other format:

```bash
curl http://127.0.0.1:8797/v1/audio/transcriptions \
  -F file=@meeting.m4a -F model=whisper-1 -F x_diarize=true -F response_format=srt
```

With the OpenAI Python SDK, where `gpt-4o-transcribe-diarize` is an alias of your default model:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8797/v1", api_key="unused")
with open("meeting.m4a", "rb") as f:
    r = client.audio.transcriptions.create(
        model="gpt-4o-transcribe-diarize", file=f, response_format="diarized_json"
    )
for seg in r.segments:
    print(seg.speaker, seg.start, seg.end, seg.text)
```

A speaker run is a series of words by one speaker inside one segment of the transcript.

| Request | Response |
|---|---|
| `diarized_json` | One segment per speaker run. `text` is the plain transcript. |
| `verbose_json` with `x_diarize` | `speaker` on every word and segment. A segment takes the speaker of most of its words. |
| `srt` with `x_diarize` | One cue per speaker run: `A: ...` |
| `vtt` with `x_diarize` | One cue per speaker run: `<v A>...` |
| `text` with `x_diarize` | One line each time the speaker changes: `A: ...` |
| `json` with `x_diarize` | The same lines in `text`. |

When nobody speaks, `diarized_json` has no segments, `verbose_json` has `"speaker": null`, and the other formats look as they do without speakers.

The transcription and the speaker pass run at the same time on the same audio. Each word goes to the speaker whose turns overlap it most.

When the speaker pass fails, the request fails: a transcript that should have speakers is never returned without them. OpenAI's `chunking_strategy`, `known_speaker_names[]` and `known_speaker_references[]` are ignored.

## Speakers on jobs

`x_diarize` and `diarized_json` work the same way on [jobs](api.md#jobs):

```bash
curl http://127.0.0.1:8797/hark/v1/jobs -F file=@meeting.m4a -F model=whisper-1 -F x_diarize=true
curl 'http://127.0.0.1:8797/hark/v1/jobs/job_k3v7q2m5x4a6b2cd/result?response_format=diarized_json'
```

The job then has a `diarization` object:

| Field | Meaning |
|---|---|
| `status` | `pending`, `running`, `succeeded` or `failed`. |
| `speakers` | How many, once it succeeded. |
| `error` | An error code, once it failed. |

- A failed speaker pass does not fail the job. The transcript is kept: fetch it with `x_diarize=false` and any format but `diarized_json`.
- A job with speakers renders them in every format, unless you ask for `x_diarize=false`.
- The result of a job submitted without speakers cannot have them: 400 `diarization_not_requested`.
- hark stores the speaker turns at the next chunk boundary after the pass ends. After a restart, a stored pass is not run again, one that was not stored is, and a failed one is not retried.
- Cancelling a job does not wait for its speaker pass. Deleting a job deletes its turns.

A job and a direct request can label the same audio slightly differently, because their transcripts can differ.

## Who spoke when, without a transcript

```bash
curl http://127.0.0.1:8797/hark/v1/diarize -F file=@meeting.m4a
```

```json
{
  "duration": 6.0,
  "speakers": ["A", "B"],
  "turns": [
    {"speaker": "A", "start": 0.2, "end": 2.4},
    {"speaker": "B", "start": 2.9, "end": 5.1}
  ]
}
```

The body is a form with `file`, or JSON with a `path` under `jobs.path_roots`: `{"path": "/home/you/audio/meeting.m4a"}`. Both take an optional `x_embeddings` for [voiceprints](#voiceprints). A file without speech answers empty lists.

### Where a file pass runs

A file pass covers a whole recording: transcripts, jobs and `POST /hark/v1/diarize` all use one. It runs on the GPU. When the GPU is not available, or the helper crashes, gives no result or takes longer than a quarter of the audio (at least 60 s), hark runs the pass once more on the CPU, and the client sees no error. `diarization.device_reason` in the [status](api.md#diarization-in-the-status) says why:

| `device_reason` | Meaning |
|---|---|
| null | The last pass ran on the GPU, or none has run. |
| `configured` | `diarization.device` is `"cpu"`, or hark itself is set to the CPU. |
| `hark_degraded` | hark is on the CPU after a GPU failure. |
| `low_vram` | Not enough free GPU memory. |
| `device_not_found` | The helper does not see the device. |
| `vulkan_failed` | The helper failed on the GPU. |

`diarization.max_concurrent` passes run at once, and the others wait in order.

## Live sessions

A session labels a stream while it is recorded. One session is open at a time. It runs on `diarization.device`, and it cannot start while hark is `degraded`.

| Route | Body | Answer |
|---|---|---|
| `POST /hark/v1/diarize/sessions` | `{"x_embeddings": false}`, or nothing | `{"id", "device", "slots_max", "voiceprint_model"}` |
| `POST /hark/v1/diarize/sessions/{id}/audio` | raw audio: 16-bit little-endian PCM, mono, 16 kHz, up to 64 MiB | `{"received_secs", "turns", "voiceprints"}` |
| `PATCH /hark/v1/diarize/sessions/{id}` | `{"x_embeddings": true}` | voiceprints on or off for the rest of the session |
| `DELETE /hark/v1/diarize/sessions/{id}` | none | the last turns and voiceprints |

Turns here are `{"slot": 0, "start": 1.0, "end": 2.5}`. A slot is a number from 0 to 7 that stays with one speaker for the session. `voiceprints` is there only when they are on.

A session that gets no audio for `diarization.lease_secs` (30 s) is closed, and its GPU memory is freed.

## Voiceprints

A voiceprint is a vector of 192 numbers that describes a voice. Compare vectors to recognise the same person in two recordings. They need the `titanet-large-192` model.

- **For a file**: `POST /hark/v1/diarize` with `x_embeddings=true` adds `"voiceprints": {"model", "dims", "speakers": {"A": {"speech_secs", "vector"}}}`. A speaker who talks alone for less than 5 s has none.
- **For a live session**: `x_embeddings` when you open it, or later with `PATCH`. They are keyed by slot.
- **For turns you know**: `POST /hark/v1/embed` takes a form with `file` and `turns`, and answers `{"voiceprints"}` keyed by slot.

```bash
curl http://127.0.0.1:8797/hark/v1/embed -F file=@meeting.m4a \
  -F 'turns=[{"slot": 0, "start": 1.0, "end": 9.5}]'
```

The audio for `embed` is limited by `server.sync_max_audio_secs`. Transcriptions and jobs refuse `x_embeddings`.

Vectors exist only in responses. hark never writes them to a log, the status, a job or the disk.

## Errors

These are 400, and `param` names the field that asked for speakers: `x_diarize`, `response_format` for `diarized_json`, `x_embeddings` for voiceprints, `x_diarize_session` for live sessions. `embed` answers `x_embeddings`, or `file` and `turns` for its own fields. A missing setup is reported before the audio is decoded.

| Code | Meaning | Fix |
|---|---|---|
| `diarization_disabled` | Diarization is off. | Set `enabled = true` under `[diarization]` and restart. |
| `diarizer_not_installed` | The helper or the diarization model is missing or unusable. | Run `hark doctor`, then `hark models pull nemotron3-diar` or fix `diarization.helper`. |
| `diarization_failed` | The pass failed, also on the CPU. | Read `diarization.last_error` in the status. |
| `diarization_not_requested` | The job was submitted without speakers. | Submit it again with `x_diarize=true`. |
| `voiceprint_model_not_installed` | The voiceprint model is missing. | `hark models pull titanet-large-192` |
| `voiceprint_model_unavailable` | The voiceprint model cannot be loaded. | Delete it and pull it again. |
| `embed_failed` | The helper gave no voiceprints for these turns. | Check the turns and the log. |
| `no_capacity` | A live session cannot start: too little GPU memory, no device, or hark is `degraded`. | Free GPU memory and try again. |
| `session_limit` | A session is already open. | Close it, or wait for its lease to end. |
| `session_expired` | The session is closed or unknown. | Open a new one. |
| `bad_audio` | The audio body is not 16-bit PCM, or is too large. | Send raw 16 kHz mono samples in smaller parts. |

The other codes of these routes are in the [error table](api.md#errors).

## Your own helper build

The helper is open source at https://github.com/matpb/speaker-helper and speaks protocol 1. Build it there when you build hark from source, and set `diarization.helper` to the binary.

## Licences

- The helper is MIT licensed. Its folder carries `LICENSE` and `THIRD_PARTY_NOTICES.md`.
- The diarization model is NVIDIA Nemotron 3 Diarization, under the OpenMDW-1.1 agreement: https://huggingface.co/nvidia/Nemotron-3-Diarization
- The voiceprint model is NVIDIA TitaNet-large, licensed CC-BY-4.0, credit NVIDIA: https://huggingface.co/nvidia/speakerverification_en_titanet_large. hark downloads an ONNX conversion from https://huggingface.co/csukuangfj/speaker-embedding-models
