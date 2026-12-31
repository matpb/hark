# Command line

This page lists every `hark` command, its flags and the environment variables hark and its scripts read.

Commands that talk to the daemon (`transcribe`, `models`, `status`, `jobs`) take its address and key from the config file. `--config <file>` on any command below names another one. `hark --help` and `hark <command> --help` print the same reference, and `hark --version` prints the version.

## Commands

| Command | Does |
|---|---|
| `hark serve` | Run the daemon. This is what the service runs. |
| `hark transcribe <file>` | Transcribe a file and print the result. |
| `hark models list` | Show the catalog, with what is installed and loaded. |
| `hark models pull <id>` | Download a model. |
| `hark models pull --defaults` | Download the default model and the voice activity model. |
| `hark models rm <id>` | Delete a model from `models.dir`. |
| `hark models load <id>` | Load a model now. |
| `hark models unload <id>` | Unload a model once it is idle. |
| `hark jobs submit <file>` | Submit a job. |
| `hark jobs list` | List jobs, newest first. |
| `hark jobs get <id>` | Show one job. |
| `hark jobs result <id>` | Print a finished job's transcript. |
| `hark jobs cancel <id>` | Cancel a queued or running job. On a finished job it deletes the job and its transcript. |
| `hark status` | Show the running daemon. |
| `hark doctor` | Check the setup. |

### `hark serve`

| Flag | Meaning |
|---|---|
| `--log-file <file>` | Append the log to this file. Overrides `server.log_file`. |
| `--diarization` | Turn [speaker labels](diarization.md) on. Same as `diarization.enabled = true`. |

### `hark transcribe`

| Flag | Meaning |
|---|---|
| `--model <id>` | Model or alias. The configured default when absent. |
| `--language <code>` | Spoken language, such as `en`. Detected when absent. |
| `--format <format>` | `text` (default), `json`, `srt`, `vtt`, `verbose_json`, or `diarized_json` through the daemon. |
| `--vocabulary <name>` | [Vocabulary profile](vocabulary.md#profiles). |
| `--keyword <term>` | A term to expect. Repeat it for more. |
| `--priority <lane>` | `interactive` (default) or `batch`. |
| `--local` | Transcribe in this process, without the daemon. There is no limit on the length of the audio. |

### `hark jobs`

`submit` takes `--model`, `--language`, `--format`, `--vocabulary` and `--keyword`, as above. It sends the path of a file under `jobs.path_roots`, and uploads any other file.

`list --status <status>` keeps the jobs in one status: `queued`, `running`, `succeeded`, `failed` or `cancelled`.

`result --format <format>` picks the format. The one given at submit applies when absent.

### `hark status`

It prints the state (`ok` or `degraded`), the device, each loaded model with its load time, decode states and realtime factor, the queues, the jobs, the interrupted chunks and the last error. GPU memory per state, the recycle counters and the state of the default model are in [`GET /hark/v1/status`](api.md#status).

### `hark doctor`

It prints one line per check and exits 1 on any FAIL:

- `ffmpeg`, the config file and the key file;
- the GPUs and the one `engine.device` picks;
- the default model and the voice activity model, with their SHA-256;
- the Cohere helper, when Cohere is the default model;
- the speaker helper and its models, when diarization is on;
- the port, and the state of the default model when hark is running;
- the service: systemd unit, LaunchAgent or Scheduled Task;
- on Linux, `jobs.path_roots` entries the service cannot see.

`--all` also checks the SHA-256 of every other installed model.

## Environment variables

### hark

| Variable | Meaning |
|---|---|
| `RUST_LOG` | Log level: `info` by default, `debug` for more. |
| `HARK_ASR_HELPER` | Path of the [Cohere](cohere.md) helper. Default `~/.local/lib/asr-helper/asr-helper`. |
| `XDG_RUNTIME_DIR` | On Linux, where uploads wait for decoding: `$XDG_RUNTIME_DIR/hark/`. |

To set one for the service: a drop-in on Linux (`systemctl --user edit hark`), `EnvironmentVariables` in the plist on macOS, a user environment variable on Windows. Restart the service after the change.

### Installers

| Variable | Read by | Meaning |
|---|---|---|
| `HARK_INSTALL_BIN` | `install.sh`, `install-macos.sh` | Install this binary instead of the bundled or freshly built one. |
| `HARK_INSTALL_HEALTH_SECS` | `install.sh`, `install-macos.sh` | How long to wait for hark to answer, 60 by default. |
| `HARK_INSTALL_ASR_HELPER` | `install-asr-helper.sh` | Install this helper binary without building. |

The variables of the test scripts are in [CONTRIBUTING.md](https://github.com/matpb/hark/blob/main/CONTRIBUTING.md).
