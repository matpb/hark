# Speaker diarization

## What it does

Diarization tells who spoke when. With it on, hark labels the speakers of a transcript `A`, `B`, `C` in order of first appearance, up to 8 speakers (more people are merged into 8).

- Transcripts: `response_format=diarized_json` returns one segment per speaker run, and `x_diarize=true` adds speaker labels to the other formats (`verbose_json`, `srt`, `vtt`, `text`, `json`).
- Jobs: the same two fields work on `POST /hark/v1/jobs`.
- Diarize only: `POST /hark/v1/diarize` returns who spoke when, without a transcript.
- Live sessions: `POST /hark/v1/diarize/sessions` and its audio routes label a stream as it arrives.
- Voiceprints (optional): a vector per speaker, returned on the diarize-only and session routes, to recognise the same person across recordings.

It is off by default. Without `x_diarize` and `diarized_json`, every response is unchanged.

## What you need

- A hark release archive. It ships `speaker-helper/`, the program that does the work, and the installer copies it to the path in the table below. Until diarization is enabled it stays unused.
- About 1 GB of free graphics memory for a live session. File passes use the GPU when there is room and fall back to the CPU (slower) when there is not.
- macOS uses Metal; Linux and Windows use Vulkan; any OS can run on the CPU (`device = "cpu"`).

| OS | Helper installed at | Config file | Restart |
|---|---|---|---|
| Linux | `~/.local/lib/speaker-helper/` | `~/.config/hark/config.toml` | `systemctl --user restart hark` |
| macOS | `~/.local/lib/speaker-helper/` | `~/Library/Application Support/hark/config.toml` | `launchctl kickstart -k gui/$(id -u)/com.matpb.hark` |
| Windows | `%LOCALAPPDATA%\hark\speaker-helper\` | `%APPDATA%\hark\config.toml` | `Stop-ScheduledTask hark; Start-ScheduledTask hark` |

## Step 1: download the models

```
hark models pull nemotron3-diar
hark models pull titanet-large-192
```

`nemotron3-diar` (about 107 MB) is needed. `titanet-large-192` (about 101 MB) is only for voiceprints. On Windows use the full path to the binary: `& "$env:LOCALAPPDATA\hark\bin\hark.exe" models pull nemotron3-diar`.

The files come from Hugging Face over HTTPS: `nemotron3-diar` from `https://huggingface.co/nvidia/Nemotron-3-Diarization` and `titanet-large-192` from `https://huggingface.co/csukuangfj/speaker-embedding-models`. hark checks a SHA-256 pinned in the binary before it keeps a download.

## Step 2: turn it on

Add this to the config file from the table:

```toml
[diarization]
enabled = true
```

Then restart hark with the command from the table. To run by hand, use `hark serve --diarization`.

## Step 3: check

```
hark doctor
```

With diarization on, doctor prints three more lines: the helper (it is started once with no model and must answer with its usage error), the diarization model and the voiceprint model. A missing helper or diarization model is a FAIL; a missing voiceprint model is only a warning. With diarization off, doctor prints one line saying so.

```
curl -s http://127.0.0.1:8797/hark/v1/status
```

The `diarization` object must show `"enabled": true, "installed": true, ...`. Apps such as Wspr read exactly these two fields to offer speaker labels. `voiceprint_model_installed` tells whether voiceprints are available.

## Step 4: try it

A transcript with speakers:

```
curl http://127.0.0.1:8797/v1/audio/transcriptions \
  -F file=@meeting.m4a -F model=whisper-1 -F response_format=diarized_json
```

Subtitles with speaker labels:

```
curl http://127.0.0.1:8797/v1/audio/transcriptions \
  -F file=@meeting.m4a -F model=whisper-1 -F x_diarize=true -F response_format=srt
```

A job, then its result:

```
curl http://127.0.0.1:8797/hark/v1/jobs -F file=@meeting.m4a -F model=whisper-1 -F x_diarize=true
curl "http://127.0.0.1:8797/hark/v1/jobs/<id>/result?response_format=diarized_json"
```

Who spoke when, without a transcript:

```
curl http://127.0.0.1:8797/hark/v1/diarize -F file=@meeting.m4a
```

With the OpenAI Python SDK:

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

A `diarized_json` body looks like this:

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

## All settings

```toml
[diarization]
enabled = false                 # `hark serve --diarization` sets it true
helper = "~/.local/lib/speaker-helper/speaker-helper"   # Windows default: %LOCALAPPDATA%\hark\speaker-helper\speaker-helper.exe
model = "nemotron3-diar"        # catalog id, looked up in models.dir
voiceprint_model = "titanet-large-192"
device = "auto"                 # auto: hark's own GPU; "cpu"; or an exact device description
lease_secs = 30                 # no audio for this long closes the session
max_concurrent = 1              # file passes running at once; more wait in a FIFO
max_audio_secs = 14400          # longest file `POST /hark/v1/diarize` accepts
```

On Windows the default `helper` is `%LOCALAPPDATA%\hark\speaker-helper\speaker-helper.exe`. A `helper` you set is used as written.

## Troubleshooting

Errors carry `param` set to the field that asked for speakers (`x_diarize`, `response_format` for `diarized_json`, `x_embeddings` for voiceprint model problems, `x_diarize_session` on session routes).

| Code | Meaning and fix |
|---|---|
| `diarization_disabled` | Diarization is off. Set `enabled = true` under `[diarization]` and restart, or start with `hark serve --diarization`. |
| `diarizer_not_installed` | The helper or the diarization model is missing, or the helper reports an unusable model. Run `hark doctor`, then `hark models pull nemotron3-diar` or fix `helper`. |
| `voiceprint_model_not_installed` | Voiceprints were asked for but the model is missing. Run `hark models pull titanet-large-192`. |
| `diarization_failed` | The helper failed on this audio, also after the CPU rerun. `last_error` in `GET /hark/v1/status` has the last failure. |
| `audio_too_long` | Decoded audio is longer than `max_audio_secs` on `POST /hark/v1/diarize`. Raise the limit or split the file. |
| `no_capacity` | The helper could not start a session (not enough graphics memory, no device). Free memory or set `device = "cpu"`. |
| `session_limit` | A live session is already open; only one runs at a time. Close it with `DELETE /hark/v1/diarize/sessions/{id}`. |

`GET /hark/v1/status` shows why a file pass ran where it did in `diarization.device_reason`: `configured` (you set `device = "cpu"`, or hark itself runs on the CPU), `hark_degraded`, `low_vram`, `device_not_found`, `vulkan_failed`, or null (the last pass stayed on the GPU, or none has run).

When a file pass cannot use the GPU (the helper refuses for memory, cannot find the device, crashes, times out or prints no result), hark reruns it once on the CPU and the client sees no error.

A job and a single request on the same audio can show different speakers, because whisper's pass differs.

## Privacy

Voiceprint vectors exist only in responses. They are never written to a log, the status object, a job or disk.

## Using your own helper build

The helper is open source at https://github.com/matpb/speaker-helper. On a platform without a bundled helper, build it there and set `helper` to the binary. It speaks protocol 1.

## Licences

- The helper is MIT licensed; its folder in the archive carries `LICENSE` and `THIRD_PARTY_NOTICES.md`.
- The diarization model is NVIDIA Nemotron 3 Diarization, under the OpenMDW-1.1 agreement: https://huggingface.co/nvidia/Nemotron-3-Diarization
- The voiceprint model is NVIDIA TitaNet-large, licensed CC-BY-4.0, credit NVIDIA. The file hark downloads is an ONNX conversion of NVIDIA's checkpoint: https://huggingface.co/nvidia/speakerverification_en_titanet_large
