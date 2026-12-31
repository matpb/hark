# hark

hark is a local transcription server that speaks OpenAI's `POST /v1/audio/transcriptions` API. It loads one copy of whisper and shares it with every app on your computer. Point an OpenAI client at `http://127.0.0.1:8797/v1`, use the model name `whisper-1`, and it works unmodified.

- **OpenAI compatible**: `json`, `text`, `srt`, `vtt`, `verbose_json` with word timestamps, and `diarized_json`.
- **On your GPU**: Vulkan on Linux and Windows, Metal on macOS, with a fallback to the CPU.
- **Two lanes**: interactive requests run before batch work, and interrupt it when they need the decoder.
- **Jobs for long audio**: submit a file, poll it, fetch it in any format. A job resumes after a restart.
- **Your words**: vocabulary profiles, keywords per request and corrections after decoding.
- **Speaker labels**: who said what, on up to 8 speakers. Optional.
- **Cohere Transcribe 2**: a second engine for Linux. Optional.
- **Runs as you**: a systemd user unit, a LaunchAgent or a Scheduled Task, without root or administrator rights.

Your audio never leaves your machine. The only outbound connection hark makes is the download of a model you ask for, from Hugging Face.

## Is it for you

| | Linux | macOS | Windows |
|---|---|---|---|
| System | glibc 2.34 or newer, systemd | 11 or newer | 10 or 11 |
| Processor | x86_64 with AVX2 | Apple Silicon | x86_64 with AVX2 |
| GPU backend | Vulkan | Metal | Vulkan |
| CPU only mode | yes, slower | yes, slower | yes, slower |
| Also needs | `ffmpeg`, `libvulkan1` | `ffmpeg` | `ffmpeg`, `vulkan-1.dll` from the GPU driver |
| Speaker labels | yes | yes | yes |
| Cohere Transcribe 2 | yes, with a GPU | no | no |

The default model, whisper large-v3-turbo, takes 1.6 GB on disk. Loaded, it uses about 2.8 GB of GPU memory with the default two decode states, or 2.2 GB with one. Two long transcriptions at once raise the 2.8 GB to about 3.1 GB. Smaller models start at 32 MB: `hark models list` shows them all, and [docs/configuration.md](docs/configuration.md#a-profile-for-an-8-gb-card) has settings for a smaller card.

`ffmpeg` decodes everything except 16 kHz WAV files, so install it first (`apt install ffmpeg`, `dnf install ffmpeg-free`, `brew install ffmpeg` or `winget install Gyan.FFmpeg`).

## Quick start

The installer sets up the service and downloads the default model and the voice activity model.

Linux:

```bash
curl -LO https://github.com/matpb/hark/releases/latest/download/hark-x86_64-linux.tar.gz
tar -xzf hark-x86_64-linux.tar.gz && cd hark-x86_64-linux
scripts/install.sh
```

macOS:

```bash
curl -LO https://github.com/matpb/hark/releases/latest/download/hark-aarch64-macos.tar.gz
tar -xzf hark-aarch64-macos.tar.gz && cd hark-aarch64-macos
scripts/install-macos.sh
```

Windows, in PowerShell:

```powershell
Invoke-WebRequest https://github.com/matpb/hark/releases/latest/download/hark-x86_64-windows.zip -OutFile hark-x86_64-windows.zip
Expand-Archive hark-x86_64-windows.zip -DestinationPath . ; cd hark-x86_64-windows
powershell -ExecutionPolicy Bypass -File scripts\install-windows.ps1
```

Then transcribe any audio file of yours (on Windows, type `curl.exe`):

```bash
curl http://127.0.0.1:8797/v1/audio/transcriptions -F file=@memo.m4a -F model=whisper-1
```

```json
{"text": "Remember to water the plants before Friday.", "usage": {"type": "duration", "seconds": 3.4}}
```

On macOS, `~/.local/bin` is not on the default PATH. Add it for zsh, then open a new terminal:

```bash
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.zshrc
```

If something fails, run `hark doctor`, then see [docs/troubleshooting.md](docs/troubleshooting.md). Checksums, upgrades, uninstalling and building from source are in [docs/install.md](docs/install.md).

## Point your app at it

| Setting | Value |
|---|---|
| Base URL | `http://127.0.0.1:8797/v1` |
| Model | `whisper-1`, which follows your default model |
| API key | any text, for example `unused`, until you [set a key](docs/security.md#api-key) |

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8797/v1", api_key="unused")
with open("memo.m4a", "rb") as f:
    result = client.audio.transcriptions.create(model="whisper-1", file=f)
print(result.text)
```

Two kinds of clients need more:

- **Web pages** are refused. hark answers 403 to every request that carries an `Origin` header, so call it from a server or a desktop app.
- **Containers and other machines** cannot reach the default loopback address. Follow [Open hark to other machines](docs/security.md#open-hark-to-other-machines), which covers the bind address, the key and `allowed_hosts`.

## Optional features

- **Jobs**: for audio over 30 minutes, or work that must survive a restart. See [docs/api.md](docs/api.md#jobs).
- **Vocabulary**: lists of names and jargon whisper should expect, per profile or per request. See [docs/vocabulary.md](docs/vocabulary.md).
- **Corrections**: replace a word after decoding, in every output format. See [docs/vocabulary.md](docs/vocabulary.md#word-corrections).
- **Speaker labels**: enable `[diarization]` and send `x_diarize=true`. See [docs/diarization.md](docs/diarization.md).
- **Cohere Transcribe 2**: 12 languages, on Linux with a GPU. See [docs/cohere.md](docs/cohere.md).

## Privacy and security

hark listens on `127.0.0.1` by default and refuses any other address until you allow it. Without a key, every account on your computer can use it. Transcript text stays out of the log, uploads are deleted once decoded, and finished jobs are deleted after 7 days. The details are in [docs/security.md](docs/security.md). To report a vulnerability, see [SECURITY.md](https://github.com/matpb/hark/blob/main/SECURITY.md).

## Documentation

| Page | Covers |
|---|---|
| [Install](docs/install.md) | Release install, models, file locations, upgrade, uninstall, building from source |
| [Configuration](docs/configuration.md) | Every config key with its default |
| [API](docs/api.md) | Requests, formats, jobs, admin routes, errors, limits |
| [Command line](docs/cli.md) | Commands, flags, environment variables |
| [Vocabulary](docs/vocabulary.md) | Profiles, keywords, corrections |
| [Speaker labels](docs/diarization.md) | Setup, transcripts, live sessions, voiceprints |
| [Cohere](docs/cohere.md) | The second engine |
| [Security](docs/security.md) | Exposure, keys, what is stored and logged |
| [Troubleshooting](docs/troubleshooting.md) | Symptoms, causes, fixes |

## Contributing

Issues and pull requests are welcome. [CONTRIBUTING.md](https://github.com/matpb/hark/blob/main/CONTRIBUTING.md) explains the build, the source layout and the tests, most of which run without a GPU.

## License

MIT, see [LICENSE](LICENSE). Third-party notices are in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
