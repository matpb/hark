# Security and privacy

This page explains who can reach hark, how to set a key, and what hark stores, logs and sends.

## Who can reach it

By default hark listens on `127.0.0.1`, so only programs on your computer can connect. It has no key by default, which means every account on that computer can:

- transcribe;
- submit a job that reads an audio file under `jobs.path_roots`, with your permissions. The default root is your home folder;
- list, read and delete jobs.

On a computer you share, [set a key](#api-key) and narrow `jobs.path_roots` to your audio folder, or set it to `[]` to turn path jobs off.

### Web pages

A web page cannot use hark:

- Any request with an `Origin` header gets 403 `origin_forbidden`, and hark never sends CORS headers.
- The `Host` header must be `127.0.0.1`, `localhost` or `[::1]` with the port of `server.listen`, or an entry of `server.allowed_hosts`. Anything else gets 403 `host_forbidden`. This stops a page that points its own domain name at your computer. A request without a `Host` header is accepted only from your computer.

Both checks run on every route, before the key.

## API key

On Linux and macOS:

```bash
(umask 077; head -c 32 /dev/urandom | base64 > ~/.config/hark/key)
```

On macOS, create `~/.config/hark` first or choose another folder. Then name the file in the config and restart hark:

```toml
[server]
api_key_file = "~/.config/hark/key"
```

Clients send the content of the file as `Authorization: Bearer <key>`, which is what an OpenAI SDK does with its `api_key`. `/health` stays open. The `hark` command reads the key from the config.

hark refuses to start with a key file it cannot trust. On Linux and macOS it must be a regular file you own, with mode `0600` or `0400`, and not a symbolic link. On Windows it must be a regular file; keep it in your profile folder, which other users cannot read.

## Open hark to other machines

Containers and other machines cannot reach `127.0.0.1`. To let them in, set these keys together and restart hark:

```toml
[server]
listen = "0.0.0.0:8797"
allow_non_loopback = true
api_key_file = "~/.config/hark/key"
allowed_hosts = ["hark.lan:8797", "host.docker.internal:8797"]
```

- `allow_non_loopback` confirms that you want this. hark refuses to start without it.
- `api_key_file` is required. `allow_unauthenticated_remote = true` lifts that, for a network you fully trust.
- `allowed_hosts` lists the exact names clients put in the URL, port included. For `http://hark.lan:8797/v1` that is `hark.lan:8797`. An IP address needs an entry too.

hark speaks plain HTTP, so the key and the audio cross the network unencrypted. Put a reverse proxy with TLS in front of it when that matters.

With Docker on Linux, start the container with `--add-host=host.docker.internal:host-gateway`, then use `http://host.docker.internal:8797/v1` as the base URL.

## What hark stores

| What | Where | Until |
|---|---|---|
| Upload of a transcription | memory, then a private temporary file when `ffmpeg` decodes it | the audio is decoded |
| Upload of a job | the job's folder under `jobs.dir` | the audio is decoded |
| Decoded audio of a job | the job's folder | the job ends |
| Source path of a path job | the job's folder | the audio is decoded; a job that ends before that keeps it until the job is deleted |
| Transcript, speaker turns, `prompt`, vocabulary, keywords and corrections of a job | the job's folder | you delete the job, or `jobs.keep_results_days` (7) |
| Models | `models.dir` | you delete them |
| Voiceprints | nowhere | they exist only in the response |

The temporary folder is `$XDG_RUNTIME_DIR/hark/` on Linux, or a `hark` folder in the system's temporary folder. On Linux and macOS these folders and files are readable by you alone.

A path job reads your file where it is and never changes it. The path is resolved first, so a symbolic link that leaves `jobs.path_roots` is refused.

## What hark logs

Each request logs one line: its id, lane, model, audio length, waiting time and speed. Transcript text is never logged at info level or above. It appears at debug level only when you set both `server.log_text = true` and `RUST_LOG=debug`. Prompts, keywords and voiceprints are never logged.

File paths in error messages sent to clients are replaced with `<path>`. A request id in the message finds the details in the log.

## What hark sends

hark connects to the internet only to download a model you ask for, through `hark models pull`, the pull route or the installer. It uses HTTPS to Hugging Face, follows redirects only within Hugging Face's domains, and keeps a file only when its size and SHA-256 match the ones pinned in the binary. Part files left by an interrupted download are removed at the next start.

## The service

- hark runs as your user. The Linux and macOS installers refuse to run as root.
- The systemd unit adds `NoNewPrivileges`, `PrivateTmp`, `ProtectSystem=full`, an empty capability set and other restrictions, all listed in `scripts/hark.service`.
- `PrivateTmp` gives the service its own `/tmp`. A `jobs.path_roots` entry under `/tmp` or `/var/tmp` is invisible to it, and `hark doctor` warns about one.
- One hark uses a jobs folder at a time. A second one refuses to start.
- The macOS binaries are signed and notarized, the Windows one is not. See [Code signing](install.md#code-signing).
