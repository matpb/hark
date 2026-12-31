# Install

This page covers installing, upgrading and removing hark on Linux, macOS and Windows, and building it from source.

## Requirements

| OS | Needs |
|---|---|
| Linux | x86_64 with AVX2, glibc 2.34 or newer, systemd, `ffmpeg`, `libvulkan1` (the Vulkan loader), and a Vulkan driver to use the GPU |
| macOS | 11 or newer on Apple Silicon, `ffmpeg` |
| Windows | 10 or 11 on x86_64 with AVX2, `ffmpeg`, and `vulkan-1.dll` from your GPU driver |

`ffmpeg` decodes every input except 16 kHz WAV files. The Linux installer stops when it is missing. The macOS installer warns and continues.

hark looks for `ffmpeg` on the PATH. On macOS it then looks in `/opt/homebrew/bin`, `/usr/local/bin` and `/opt/local/bin`, so a Homebrew or MacPorts install works for the LaunchAgent without any setup.

To run without a GPU, set `engine.device = "cpu"` in the [config file](configuration.md).

## Install from a release

1. Download the archive for your OS and `SHA256SUMS` from https://github.com/matpb/hark/releases.
2. Compare the archive's SHA-256 with its line in `SHA256SUMS`: `sha256sum <file>` on Linux, `shasum -a 256 <file>` on macOS, `Get-FileHash <file>` on Windows.
3. Extract it and run the installer for your OS.

Each archive holds the binary, the installer in `scripts/`, `scripts/config.example.toml`, the README, `docs/`, `LICENSE`, `THIRD_PARTY_LICENSES.md` and `speaker-helper/`, the program behind [speaker labels](diarization.md). The installer copies the helper, and it stays unused until you enable diarization.

### Linux

```bash
tar -xzf hark-x86_64-linux.tar.gz
cd hark-x86_64-linux
scripts/install.sh
```

Run it as your own user; it refuses root. The installer:

1. copies the binary to `~/.local/bin/hark` and the helper to `~/.local/lib/speaker-helper/`;
2. writes `~/.config/systemd/user/hark.service`, and `~/.config/hark/config.toml` when you have none;
3. enables and restarts the service, and waits up to 60 s for it to answer;
4. downloads the default model and the voice activity model;
5. runs `hark doctor`.

The previous binary, unit and helper are kept with a `.prev` suffix. When a file cannot be put in place, the service does not start or answer, a download fails or `hark doctor` reports a FAIL, the installer puts them back, restarts the previous version and exits with an error. On a first install there is nothing to put back: the service is stopped and disabled, and the files stay for you to inspect.

`scripts/install.sh --no-models` skips the downloads. `hark doctor` then fails for the missing model, which the installer reports without undoing the install.

Add `~/.local/bin` to your PATH if it is not there. To keep the service running while you are logged out:

```bash
loginctl enable-linger "$USER"
```

### macOS

```bash
tar -xzf hark-aarch64-macos.tar.gz
cd hark-aarch64-macos
scripts/install-macos.sh
```

The installer copies the binary to `~/.local/bin/hark` and the helper to `~/.local/lib/speaker-helper/`, clears the quarantine flag, and loads `~/Library/LaunchAgents/com.matpb.hark.plist`. hark starts at login and restarts if it dies. The installer then waits for hark to answer and downloads the models; `--no-models` skips both.

It writes no config file: the defaults apply until you create one from `scripts/config.example.toml`.

`~/.local/bin` is not on the default macOS PATH. Add it for zsh, then open a new terminal:

```bash
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.zshrc
```

### Windows

Extract the zip, then in PowerShell from the extracted folder:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install-windows.ps1
```

The installer copies `hark.exe` to `%LOCALAPPDATA%\hark\bin\` and the helper to `%LOCALAPPDATA%\hark\speaker-helper\`, registers a Scheduled Task named `hark` for your user, starts it, waits for hark to answer and downloads the models. The task starts at logon without a console window and restarts on failure. No administrator rights are needed.

`-NoModels` skips the downloads. No config file is written.

The binary folder is not added to your PATH. Add it, or use the full path:

```powershell
& "$env:LOCALAPPDATA\hark\bin\hark.exe" doctor
```

### Check it

```bash
curl http://127.0.0.1:8797/health
hark doctor
```

`/health` answers `{"status":"ok","version":"..."}`. With `engine.preload` on, it answers once the default model has loaded. `hark doctor` prints one line per check and exits with an error on any FAIL.

## Models

The installers download the default model and the voice activity model. To fetch them again or add others, with hark running:

```bash
hark models list
hark models pull --defaults
hark models pull large-v3-turbo-q5_0
```

`--defaults` pulls `engine.default_model` and the voice activity model. Every download goes to `models.dir` over HTTPS from Hugging Face, and hark keeps the file only when its size and SHA-256 match the ones pinned in the binary.

| Family | Ids | Download |
|---|---|---|
| Whisper tiny | `tiny`, `tiny-q5_1`, `tiny-q8_0`, `tiny.en`, `tiny.en-q5_1`, `tiny.en-q8_0` | 32 to 78 MB |
| Whisper base | `base`, `base-q5_1`, `base-q8_0`, `base.en`, `base.en-q5_1`, `base.en-q8_0` | 60 to 148 MB |
| Whisper small | `small`, `small-q5_1`, `small-q8_0`, `small.en`, `small.en-q5_1`, `small.en-q8_0` | 190 to 488 MB |
| Whisper medium | `medium`, `medium-q5_0`, `medium-q8_0`, `medium.en`, `medium.en-q5_0`, `medium.en-q8_0` | 539 MB to 1.5 GB |
| Whisper large | `large-v3`, `large-v3-q5_0` | 3.1 GB, 1.1 GB |
| Whisper large turbo | `large-v3-turbo` (default), `large-v3-turbo-q8_0`, `large-v3-turbo-q5_0` | 1.6 GB, 874 MB, 574 MB |
| Voice activity | `silero-v5.1.2` | 0.9 MB |
| Speaker labels | `nemotron3-diar`, `titanet-large-192` | 107 MB, 101 MB |
| Cohere (Linux) | `cohere-transcribe-2` | 2.4 GB |

Sources: `ggerganov/whisper.cpp`, `ggml-org/whisper-vad`, `nvidia/Nemotron-3-Diarization`, `csukuangfj/speaker-embedding-models` and `handy-computer/cohere-transcribe-2.0-gguf`. The `.en` models are English only. The `q5` and `q8` files are quantized and use less memory.

To change the default model, pull it, set it in the config file and restart:

```toml
[engine]
default_model = "large-v3-turbo-q5_0"
```

ggml files you already have are picked up from the folders in `models.extra_dirs`. hark never writes to or deletes from those.

## Files, restart and reload

| | Linux | macOS | Windows |
|---|---|---|---|
| Binary | `~/.local/bin/hark` | `~/.local/bin/hark` | `%LOCALAPPDATA%\hark\bin\hark.exe` |
| Config | `~/.config/hark/config.toml` | `~/Library/Application Support/hark/config.toml` | `%APPDATA%\hark\config.toml` |
| Models | `~/.local/share/hark/models` | `~/Library/Application Support/hark/models` | `%APPDATA%\hark\models` |
| Jobs | `~/.local/state/hark/jobs` | `~/Library/Application Support/hark/jobs` | `%LOCALAPPDATA%\hark\jobs` |
| Speaker helper | `~/.local/lib/speaker-helper/` | `~/.local/lib/speaker-helper/` | `%LOCALAPPDATA%\hark\speaker-helper\` |
| Service | `~/.config/systemd/user/hark.service` | `~/Library/LaunchAgents/com.matpb.hark.plist` | Scheduled Task `hark` |
| Logs | journald | `~/Library/Logs/hark.log` | `%LOCALAPPDATA%\hark\hark.log` |
| Restart | `systemctl --user restart hark` | `launchctl kickstart -k gui/$(id -u)/com.matpb.hark` | `Stop-ScheduledTask hark; Start-ScheduledTask hark` |
| Reload vocabulary | `systemctl --user kill -s HUP hark` | `launchctl kill SIGHUP gui/$(id -u)/com.matpb.hark` | restart |

A missing config file means all defaults. `[vocabulary.*]` tables reload without a restart; every other key needs one. Term files are read again on their own when they change, on every OS.

## Upgrade

Extract the new archive and run its installer again:

- **Linux**: `scripts/install.sh`. It rolls back when the new version does not start.
- **macOS**: `scripts/install-macos.sh`. To go back, run the installer of the older archive.
- **Windows**: `scripts\install-windows.ps1`. It stops the running task first. To go back, run the installer of the older archive.

Your config, models and jobs are kept. A running job resumes from its last finished chunk.

The archives do not hold the Cohere helper. To upgrade it, run its installer again from an updated checkout, see [Cohere](cohere.md#set-it-up).

## Uninstall

These commands remove everything the installers create, then your config, models and jobs. Leave out the last line to keep those. If you moved `models.dir` or `jobs.dir`, delete those folders too. Folders in `models.extra_dirs` belong to other programs.

Linux:

```bash
systemctl --user disable --now hark.service
rm -f ~/.config/systemd/user/hark.service ~/.config/systemd/user/hark.service.prev
rm -rf ~/.config/systemd/user/hark.service.d
systemctl --user daemon-reload
rm -f ~/.local/bin/hark ~/.local/bin/hark.prev
rm -rf ~/.local/lib/speaker-helper ~/.local/lib/speaker-helper.prev ~/.local/lib/asr-helper
rm -rf ~/.config/hark ~/.local/share/hark ~/.local/state/hark
```

macOS:

```bash
launchctl bootout "gui/$(id -u)/com.matpb.hark"
rm -f ~/Library/LaunchAgents/com.matpb.hark.plist ~/.local/bin/hark ~/Library/Logs/hark.log
rm -rf ~/.local/lib/speaker-helper ~/.local/lib/speaker-helper.prev
rm -rf ~/Library/"Application Support"/hark
```

Windows, in PowerShell:

```powershell
Stop-ScheduledTask -TaskName hark
Unregister-ScheduledTask -TaskName hark -Confirm:$false
Remove-Item -Recurse -Force "$env:LOCALAPPDATA\hark", "$env:APPDATA\hark"
```

On Windows the last line removes the binary, helper, logs, jobs, config and models together.

## Code signing

The macOS `hark` and `speaker-helper` binaries are signed with a Developer ID certificate, use the hardened runtime and are notarized by Apple.

The Windows `hark.exe` is not signed. If SmartScreen shows "Windows protected your PC", choose More info, then Run anyway, or run `Unblock-File` on the zip before you extract it.

## Build from source

You need Rust 1.89 or newer, `cmake`, a C++ compiler and `libclang`, plus the tools for your OS:

| OS | Also install |
|---|---|
| Debian, Ubuntu | `glslc`, `libvulkan-dev`, `libclang-dev` |
| Fedora | `glslc`, `vulkan-headers`, `vulkan-loader-devel`, `clang-devel` |
| macOS | Xcode command line tools |
| Windows | Visual Studio Build Tools (C++ workload), LLVM, the Vulkan SDK (it sets `VULKAN_SDK`) |

Linux, build and install in one step:

```bash
git clone https://github.com/matpb/hark && cd hark
scripts/install.sh
```

macOS:

```bash
git clone https://github.com/matpb/hark && cd hark
cargo build --release --features metal
scripts/install-macos.sh
```

Windows:

```powershell
git clone https://github.com/matpb/hark; cd hark
cargo build --release --features vulkan
powershell -ExecutionPolicy Bypass -File scripts\install-windows.ps1
```

Without `--features vulkan` or `--features metal` the build runs on the CPU only. A checkout does not hold `speaker-helper`; see [your own helper build](diarization.md#your-own-helper-build).

`scripts/build-windows.sh` cross-compiles `hark.exe` from Linux. It needs `cargo-xwin`, `cmake`, `clang`, `clang-cl`, `lld-link`, `llvm-dlltool`, `glslc` and the Vulkan headers.

To install a binary you built elsewhere, set `HARK_INSTALL_BIN` on Linux and macOS, or pass `-Binary <path>` on Windows. See [environment variables](cli.md#environment-variables).
