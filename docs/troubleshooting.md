# Troubleshooting

This page lists symptoms with their cause and fix. Start with `hark doctor`: it checks the whole setup and names what is wrong.

## Read the log

| OS | Command |
|---|---|
| Linux | `journalctl --user -u hark -f` |
| macOS | `tail -f ~/Library/Logs/hark.log` |
| Windows | `Get-Content -Wait "$env:LOCALAPPDATA\hark\hark.log"` |

An error message that ends with a request id, such as `(request req_...)`, has its details in the log under that id. For more detail, set [`RUST_LOG=debug`](cli.md#environment-variables). On Linux, `systemctl --user status hark` shows whether the service runs.

## Install and start

### The Linux installer rolled back

**Cause.** The new version did not answer in time, a model download failed, or `hark doctor` found a FAIL. The installer prints the reason, and the last log lines when hark did not answer.

**Fix.** Correct what it names and run it again. If a slow disk makes the first load long, give it more time with `HARK_INSTALL_HEALTH_SECS=180 scripts/install.sh`. If the download failed, use `--no-models` and pull the models later.

### The installer says another program answers as hark

**Cause.** A hark started by hand, or a port forward to another hark, holds the address in `server.listen`. The installed hark cannot use that address, so its service does not stay running. The Linux installer rolls back.

**Fix.** Stop the hark you started or the port forward, or set another `server.listen` in the [config file](configuration.md). Then run the installer again.

### The installer says `ffmpeg` is missing

Install it (`apt install ffmpeg` or `dnf install ffmpeg-free`) and run the installer again.

### The service does not become ready

**Cause.** The config file has an error, the port is taken, the key file is refused, or the default model takes too long to load. The systemd unit allows 120 s.

**Fix.** The log says which one. `hark doctor` checks the first three. For a slow load, set `engine.preload = false`.

### The port is already in use

`hark doctor` says what answers on `server.listen`. Stop that program or change the port. When it is another hark, for example one you started by hand, stop it first.

## Requests that are refused

### 401 `invalid_api_key`

**Cause.** `server.api_key_file` is set, and the request has no key or another one.

**Fix.** Give your app the content of that file as its API key.

### 403 `host_forbidden`

**Cause.** The name in the URL is not one hark knows. That is usual from a container, another machine or a reverse proxy.

**Fix.** Add the exact name and port to `server.allowed_hosts` and restart. See [Open hark to other machines](security.md#open-hark-to-other-machines).

### 403 `origin_forbidden`

**Cause.** The request comes from a web page, a browser extension or a desktop app that sends an `Origin` header.

**Fix.** Make the request from the server side of your app. hark has no setting to allow an origin.

### 403 `path_not_allowed`

**Cause.** The `path` of a job is relative, does not exist, or is outside `jobs.path_roots` once symbolic links are resolved. Under systemd, files in `/tmp` do not exist for hark.

**Fix.** Move the file, add its folder to `jobs.path_roots`, or upload it.

### 404 `model_not_found`

**Cause.** The model name is not in the catalog, or the model is not downloaded.

**Fix.** Use `whisper-1`, or look the id up with `hark models list` and download it with `hark models pull <id>`.

### 413 `audio_too_long`

**Cause.** The audio is over `server.sync_max_audio_secs`, 30 minutes by default.

**Fix.** Submit a [job](api.md#jobs), or raise the limit.

### 429

**Cause.** The queue is full, too many files are being uploaded at once, or too many jobs are waiting. The [error table](api.md#errors) has the codes.

**Fix.** Wait for the seconds in `Retry-After` and try again.

## GPU and speed

### 503 `insufficient_gpu_memory`

**Cause.** The model does not fit in the free GPU memory. It happens for a second model beside a pinned default, and for Cohere.

**Fix.** Close other programs that use the GPU, unload a model with `hark models unload <id>`, or ask for a smaller one. The message says how much is needed and free.

### `/health` says `degraded`

**Cause.** The GPU failed or ran out of memory, and hark moved to the CPU. `hark status` shows the error.

**Fix.** Close other programs that use the GPU, or set `engine.states = 1`. hark tries the GPU again every `engine.gpu_retry_secs` (10 minutes) while idle, and at once when you restart it.

### Transcription is slow, and doctor warns about an integrated GPU

**Cause.** On Linux with an NVIDIA card, the NVIDIA Vulkan driver did not load, usually because it picked up another copy of `libEGL`. `nvidia-smi` lists the card and `hark doctor` does not.

**Fix.** Preload the system's library:

```bash
mkdir -p ~/.config/systemd/user/hark.service.d
printf '[Service]\nEnvironment=LD_PRELOAD=/usr/lib64/libEGL.so.1\n' > ~/.config/systemd/user/hark.service.d/libegl.conf
systemctl --user daemon-reload && systemctl --user restart hark
```

That path is Fedora's. On Debian and Ubuntu use `/usr/lib/x86_64-linux-gnu/libEGL.so.1`. To test it first, run `LD_PRELOAD=<path> hark doctor`.

When hark sees both GPUs and picks the wrong one, set `engine.device = "gpu:N"` with the number `hark doctor` prints.

### The first request after a pause is slow

**Cause.** The model was unloaded after `engine.idle_unload_secs` (15 minutes), or another model took its place.

**Fix.** Set `engine.pin_default_model = true` to keep the default model loaded, or raise `idle_unload_secs`.

### 503 `model_unavailable`

**Cause.** The model file cannot be loaded.

**Fix.** Run `hark doctor --all`, which checks the SHA-256 of every installed model. Delete a damaged one with `hark models rm <id>` and pull it again. For Cohere, see below.

## Audio

### 500 `ffmpeg_unavailable`

**Cause.** The service does not find `ffmpeg` on its PATH. Only 16 kHz WAV files work without it.

**Fix.** Install it: `apt install ffmpeg`, `dnf install ffmpeg-free`, `brew install ffmpeg` or `winget install Gyan.FFmpeg`. No restart is needed on Linux and macOS when it lands in a usual folder. On Windows, sign out and in again so the task sees the new PATH.

### 400 `invalid_audio`

**Cause.** `ffmpeg` cannot decode the file, it took longer than `server.ffmpeg_timeout_secs`, or the format is a playlist.

**Fix.** Check the file with `ffprobe <file>`. Convert it with `ffmpeg -i <file> -ar 16000 -ac 1 out.wav`.

### The text is empty

**Cause.** The audio is shorter than 1 s, or no speech was detected.

**Fix.** Check the recording level and the input device of your app.

### A name comes out wrong

Add it to a [vocabulary profile](vocabulary.md#profiles), then to the [corrections](vocabulary.md#word-corrections) if it still does.

## Cohere

| Code | Cause | Fix |
|---|---|---|
| 503 `model_unavailable` | The helper is not installed or cannot start, or hark runs on the CPU. | Read the message. Run `scripts/install-asr-helper.sh` again, or give hark a GPU. |
| 503 `insufficient_gpu_memory` | Less than 3112 MiB of GPU memory are free. | Free some. See [Waiting for GPU memory](cohere.md#waiting-for-gpu-memory). |
| 400 `unsupported_language` | Cohere does not know the language. | Use a whisper model. |
| 500 `model_crashed` | The helper crashed or hung twice. | Read the log. Update the GPU driver and the helper. |
| 500 `transcription_failed` | The helper refused this audio. | Read the log, or use a whisper model. |
| 404 `model_not_found` | The model is not downloaded. | `hark models pull cohere-transcribe-2` |

## Speaker labels

The codes and their fixes are in [Speaker labels, errors](diarization.md#errors).
