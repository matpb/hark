#!/usr/bin/env python3
"""Acceptance run of the Cohere engine against the real model, with the request shapes of the client apps.

Starts its own hark in a temporary folder and prints one `ok` or `FAIL` line per check, never audio or
transcripts. Exit codes: 0 all passed, 1 a check failed, 2 bad arguments, 3 not enough free GPU memory.
"""

import argparse
import collections
import http.client
import json
import os
import random
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid

COHERE = "cohere-transcribe-2"
WHISPER = "large-v3-turbo"
COHERE_FILE = "cohere-transcribe-2.0-Q8_0.gguf"
WHISPER_FILE = "ggml-large-v3-turbo.bin"
VAD_FILE = "ggml-silero-v5.1.2.bin"
DIAR_FILE = "Nemotron-3-Diarization.q8_0.gguf"
# The port of the installed service, which this script never talks to.
SERVICE_PORT = 8797
MIN_FREE_MIB = 6000
RATE = 16000
# Bytes of one second of 16 kHz mono s16le.
SECOND = RATE * 2
MEMO_SECS = 600
CHUNK_SECS = 180
REPLACEMENT = "Zyxqvor"
KILL_LOG = b"asr helper killed"

# `whisper-1` request fields as each client app sends them.
JSON_CLIENT = {"model": "whisper-1", "response_format": "json"}
MIDMEETING = {
    "model": "whisper-1",
    "response_format": "verbose_json",
    "timestamp_granularities[]": ["word", "segment"],
    "x_vocabulary": "none",
    "prompt": "Meeting notes",
}
WSPR = {
    "model": "whisper-1",
    "response_format": "verbose_json",
    "timestamp_granularities[]": "segment",
    "x_vocabulary": "none",
    "x_priority": "interactive",
}

Reply = collections.namedtuple("Reply", "status model body secs")


# Pure helpers.


def join_clips(clips, size):
    """Clips joined with 0.5 s of silence to exactly `size` bytes, repeating them when short.
    Takes no more of `clips` than it needs."""
    gap = bytes(SECOND // 2)
    used, out = [], bytearray()
    for clip in clips:
        if clip:
            used.append(clip)
            out += clip + gap
        if len(out) >= size:
            return bytes(out[:size])
    if not used:
        raise ValueError("no audio could be decoded")
    again = 0
    while len(out) < size:
        out += used[again % len(used)] + gap
        again += 1
    return bytes(out[:size])


def wav_bytes(pcm):
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + len(pcm), b"WAVE",
        b"fmt ", 16, 1, 1, RATE, SECOND, 2, 16,
        b"data", len(pcm),
    )
    return header + pcm


def multipart(fields, wav):
    """Content type and body of an upload; a list value repeats its field."""
    boundary = uuid.uuid4().hex
    parts = []
    for name, value in fields.items():
        for item in value if isinstance(value, list) else [value]:
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{item}\r\n'.encode())
    head = f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n'
    parts += [head.encode(), wav, f"\r\n--{boundary}--\r\n".encode()]
    return f"multipart/form-data; boundary={boundary}", b"".join(parts)


def words_of(text):
    return re.findall(r"\w+(?:'\w+)*", text.lower().replace("\u2019", "'"))


def word_edits(reference, other):
    """(word edit distance, words in the reference)."""
    a, b = words_of(reference), words_of(other)
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        diagonal, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            diagonal, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diagonal + (x != y))
    return row[-1], len(a)


def shape_problems(body, secs, words=True):
    """What is wrong with a verbose_json body for `secs` of audio, without quoting any of it."""
    try:
        text, segments = body["text"], body["segments"]
        spoken = body["words"] if words else []
        starts = [s["start"] for s in segments]
        problems = []
        if text.strip() and not segments:
            problems.append("no segments")
        if words and text.strip() and not spoken:
            problems.append("no words")
        if starts != sorted(starts):
            problems.append("segment order")
        if any(s["end"] < s["start"] for s in segments):
            problems.append("negative segment")
        if any(a["end"] > b["start"] + 0.011 for a, b in zip(segments, segments[1:])):
            problems.append("segment overlap")
        if any(w["end"] < w["start"] for w in spoken):
            problems.append("negative word")
        if any(a["start"] > b["start"] + 0.001 for a, b in zip(spoken, spoken[1:])):
            problems.append("word order")
        if any(t["start"] < -0.001 or t["end"] > secs + 0.1 for t in segments + spoken):
            problems.append("time outside the audio")
        if "".join(s["text"] for s in segments).split() != text.split():
            problems.append("segments differ from text")
        letters = lambda s: re.sub(r"[^\w]", "", s)
        if spoken and letters("".join(w["word"] for w in spoken)) != letters(text):
            problems.append("words differ from text")
        return problems
    except KeyError as e:
        return [f"body without {e}"]
    except (TypeError, AttributeError):
        return ["malformed body"]


def whole_word(word):
    return re.compile(rf"(?<![^\W_]){re.escape(word)}(?![^\W_])", re.IGNORECASE)


def pick_word(text):
    """The most frequent (then longest) word of 4 letters or more, or None."""
    found = re.findall(r"(?<![^\W_])[^\W\d_]{4,64}(?![^\W_])", text)
    if not found:
        return None
    counts = collections.Counter(w.lower() for w in found)
    best = max(counts, key=lambda w: (counts[w], len(w)))
    return next(w for w in found if w.lower() == best)


def corrected(text, word):
    return REPLACEMENT in text and not whole_word(word).search(text)


def resume_chunks(total, chunk, transcribe):
    """Wspr's chunking over `total` samples: a non-final chunk drops its last segment and the next
    chunk starts where that segment did. `transcribe(start, end)` returns segments."""
    position, texts, chunks = 0, [], 0
    while position < total:
        end = min(position + chunk, total)
        segments = transcribe(position, end)
        advance = end - position
        if end < total and len(segments) >= 2:
            resume = int(segments[-1]["start"] * RATE)
            if resume > 0:
                segments, advance = segments[:-1], resume
        texts.append("".join(s["text"] for s in segments).strip())
        position += advance
        chunks += 1
    return " ".join(t for t in texts if t), chunks


def parse_free_mib(output):
    """The smallest free figure of `nvidia-smi --query-gpu=memory.free`, or None."""
    values = [int(line) for line in map(str.strip, output.splitlines()) if line.isdigit()]
    return min(values) if values else None


def parse_process_mib(output):
    """pid to MiB from `nvidia-smi --query-compute-apps=pid,used_memory`, summed over GPUs."""
    used = collections.Counter()
    for line in output.splitlines():
        fields = [f.strip() for f in line.split(",")]
        if len(fields) == 2 and fields[0].isdigit() and fields[1].isdigit():
            used[int(fields[0])] += int(fields[1])
    return dict(used)


def config_text(port, tmp, model_dir, models, diarize, word=None):
    def q(value):
        return json.dumps(value, ensure_ascii=False)

    lines = [
        "[server]", f"listen = {q(f'127.0.0.1:{port}')}",
        "[engine]", f"default_model = {q(COHERE)}", "pin_default_model = true", "states = 1",
        "max_loaded_models = 1", "idle_unload_secs = 60",
        "[models]", f"dir = {q(os.path.join(tmp, 'models'))}", f"extra_dirs = [{q(model_dir)}, {q(models)}]",
        "[jobs]", f"dir = {q(os.path.join(tmp, 'jobs'))}", "path_roots = []", "min_free_mb = 0",
        "[vocabulary.default]", "terms = []",
        "[diarization]", f"enabled = {'true' if diarize else 'false'}",
    ]
    if word is not None:
        lines += ["[corrections]", f"{q(word)} = {q(REPLACEMENT)}"]
    return "\n".join(lines) + "\n"


def code_of(reply):
    try:
        return reply.body["error"]["code"]
    except (KeyError, TypeError):
        return None


def text_of(reply):
    """The transcript of a 200 reply, else an empty string."""
    if reply.status != 200:
        return ""
    return reply.body if isinstance(reply.body, str) else reply.body["text"]


def describe(reply):
    code = code_of(reply)
    return f"status {reply.status}, model {reply.model}" + (f", code {code}" if code else "")


def answered(reply, model=COHERE):
    return reply.status == 200 and reply.model == model


def ms(secs):
    return f"{round(secs * 1000)} ms"


# Processes and the server.


def free_gpu_mib():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return parse_free_mib(out.stdout) if out.returncode == 0 else None


def process_stat(pid):
    """(state, parent pid, session id) of a process, or None when it is gone."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            fields = f.read().rsplit(b")", 1)[1].split()
        return fields[0].decode(), int(fields[1]), int(fields[3])
    except (OSError, IndexError, ValueError):
        return None


def runs_program(pid, program):
    """True when `program` is the command of the process, or the script its interpreter runs."""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return os.fsencode(program) in f.read().split(b"\0")[:2]
    except OSError:
        return False


def all_pids():
    return [int(name) for name in os.listdir("/proc") if name.isdigit()]


def children(parent, program):
    found = []
    for pid in all_pids():
        stat = process_stat(pid)
        if stat and stat[0] != "Z" and stat[1] == parent and runs_program(pid, program):
            found.append(pid)
    return found


def in_session(session, program):
    found = []
    for pid in all_pids():
        stat = process_stat(pid)
        if stat and stat[0] != "Z" and stat[2] == session and runs_program(pid, program):
            found.append(pid)
    return found


def wait_for(condition, secs):
    end = time.monotonic() + secs
    while not condition():
        if time.monotonic() >= end:
            return False
        time.sleep(0.01)
    return True


class Hark:
    """A hark of our own on `port`, in its own session so that stop() can account for its children."""

    def __init__(self, binary, helper, port, tmp):
        self.binary, self.helper, self.port, self.tmp = binary, helper, port, tmp
        self.log_path = os.path.join(tmp, "hark.log")
        self.process = None
        self.leftovers = []

    def start(self, config):
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", self.port))
            except OSError:
                raise RuntimeError(f"port {self.port} is in use; pick another with --port") from None
        path = os.path.join(self.tmp, "config.toml")
        with open(path, "w", encoding="utf-8") as f:
            f.write(config)
        run_dir = os.path.join(self.tmp, "run")
        os.makedirs(run_dir, mode=0o700, exist_ok=True)
        # hark's own scratch files stay inside the temporary folder.
        env = dict(os.environ, HARK_ASR_HELPER=self.helper, TMPDIR=run_dir, XDG_RUNTIME_DIR=run_dir)
        for name in ("NOTIFY_SOCKET", "RUST_LOG"):
            env.pop(name, None)
        with open(self.log_path, "ab") as log:
            self.process = subprocess.Popen(
                [self.binary, "serve", "--config", path],
                stdin=subprocess.DEVNULL, stdout=log, stderr=log, env=env, start_new_session=True,
            )
        end = time.monotonic() + 180
        while time.monotonic() < end:
            if self.process.poll() is not None:
                raise RuntimeError(f"hark exited with code {self.process.returncode}; {self.log_tail()}")
            try:
                if self.request("GET", "/health", timeout=5)[0] == 200:
                    return
            except (OSError, http.client.HTTPException):
                pass
            time.sleep(0.2)
        raise RuntimeError(f"hark was not healthy within 180 s; {self.log_tail()}")

    def log_tail(self):
        """Last log lines of a failed start; hark logs no transcript text at this level."""
        with open(self.log_path, "rb") as f:
            lines = f.read().decode(errors="replace").splitlines()
        return "log: " + " | ".join(lines[-5:])

    def stop(self):
        process = self.process
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(60)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        wait_for(lambda: not in_session(process.pid, self.helper), 5)
        self.leftovers += in_session(process.pid, self.helper)
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        self.process = None

    def request(self, method, path, body=None, headers=None, timeout=900):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            connection.request(method, path, body, headers or {})
            response = connection.getresponse()
            return response.status, response.headers, response.read()
        finally:
            connection.close()

    def reply(self, method, path, body=None, headers=None):
        started = time.monotonic()
        status, got, data = self.request(method, path, body, headers)
        secs = time.monotonic() - started
        text = data.decode(errors="replace")
        if "json" in got.get("content-type", ""):
            text = json.loads(text)
        return Reply(status, got.get("x-hark-model"), text, secs)

    def upload(self, path, pcm, fields):
        kind, body = multipart(fields, wav_bytes(pcm))
        return self.reply("POST", path, body, {"content-type": kind})

    def transcribe(self, pcm, fields):
        return self.upload("/v1/audio/transcriptions", pcm, fields)

    def status(self):
        return self.reply("GET", "/hark/v1/status").body

    def job(self, pcm, fields, result_query):
        """Submits a job and waits for it; returns its last view and the result reply, or None."""
        submitted = self.upload("/hark/v1/jobs", pcm, fields)
        if submitted.status != 202:
            return {"status": f"refused ({describe(submitted)})", "model": None}, None
        path = f"/hark/v1/jobs/{submitted.body['id']}"
        end = time.monotonic() + 900
        while True:
            view = self.reply("GET", path).body
            if view["status"] in ("succeeded", "failed", "cancelled"):
                break
            if time.monotonic() >= end:
                raise TimeoutError("job did not finish")
            time.sleep(0.2)
        result = self.reply("GET", f"{path}/result{result_query}") if view["status"] == "succeeded" else None
        return view, result


# Checks.


class Trial:
    def __init__(self, server, memo, quiet_unit, diarize):
        self.server, self.memo, self.quiet_unit, self.diarize = server, memo, quiet_unit, diarize
        self.failed = 0
        self.word = None

    def say(self, ok, name, detail):
        self.failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {detail}", flush=True)

    def clip(self, secs, start=0):
        return self.memo[start * SECOND:(start + secs) * SECOND]

    def post(self, pcm, base, **extra):
        return self.server.transcribe(pcm, {**base, **extra})

    def quiet(self):
        """Waits until the journal of --quiet-unit has been silent for 5 s."""
        while self.quiet_unit and journal_lines(self.quiet_unit):
            time.sleep(1)

    def run(self, name, check):
        try:
            self.quiet()
            check()
        except Exception as e:
            # Only the type and a missing key: other messages could quote a reply.
            detail = f" {e}" if isinstance(e, (KeyError, TimeoutError)) else ""
            self.say(False, name, f"stopped by {type(e).__name__}{detail} (line {e.__traceback__.tb_lineno})")

    def check_json_client(self):
        r = self.post(self.clip(30), JSON_CLIENT, x_priority="interactive")
        self.say(answered(r) and r.secs < 8, "a json client", f"{describe(r)}, {ms(r.secs)} (limit 8000 ms)")
        bad, slowest = [], 0.0
        for secs in range(1, 31):
            r = self.post(self.clip(secs), JSON_CLIENT, x_priority="batch")
            slowest = max(slowest, r.secs)
            if not (answered(r) and r.secs < 8):
                bad.append(f"{secs} s clip: {describe(r)}, {ms(r.secs)}")
        first = f", first: {bad[0]}" if bad else ""
        self.say(not bad, "a json previews", f"30 batch requests, slowest {ms(slowest)} (limit 8000 ms), {len(bad)} bad{first}")

    def check_midmeeting(self):
        r = self.post(self.clip(300), MIDMEETING, x_priority="batch", language="en")
        problems = shape_problems(r.body, 300) if r.status == 200 else ["no body"]
        language = r.body.get("language") if r.status == 200 else None
        count = len(r.body.get("words", [])) if r.status == 200 else 0
        self.say(answered(r) and not problems and count > 0, "b midmeeting 300 s",
                 f"{describe(r)}, {ms(r.secs)}, {count} words, problems: {', '.join(problems) or 'none'}")
        self.say(language == "english", "b language sent", f"en sent, english reported: {language == 'english'}")
        bad, slowest, unnamed = [], 0.0, 0
        for end in range(1, 61):
            if end % 10 == 0:
                self.quiet()
            start = max(0, end - 30)
            r = self.post(self.clip(end - start, start), MIDMEETING, x_priority="interactive")
            slowest = max(slowest, r.secs)
            problems = shape_problems(r.body, end - start) if r.status == 200 else ["no body"]
            unnamed += r.status == 200 and r.body.get("language") == ""
            if problems or not answered(r) or r.secs >= 10:
                bad.append(f"window ending {end} s: {describe(r)}, {ms(r.secs)}, {', '.join(problems) or 'shape ok'}")
        first = f", first: {bad[0]}" if bad else ""
        self.say(not bad, "b live windows", f"60 windows, slowest {ms(slowest)} (limit 10000 ms), {len(bad)} bad{first}")
        self.say(unnamed == 60, "b language not sent", f"empty on {unnamed} of 60 windows")

    def check_wspr(self):
        single = self.post(self.memo, WSPR)
        replies = []

        def chunk(start, end):
            r = self.post(self.memo[start * 2:end * 2], WSPR)
            replies.append((r, (end - start) / RATE))
            if r.status != 200:
                raise RuntimeError("chunk refused")
            return r.body["segments"]

        try:
            joined, chunks = resume_chunks(len(self.memo) // 2, CHUNK_SECS * RATE, chunk)
        except RuntimeError:
            self.say(False, "c wspr chunks", describe(replies[-1][0]))
        else:
            edits, total = word_edits(text_of(single), joined)
            bad = sum(not answered(r) or bool(shape_problems(r.body, secs, words=False)) for r, secs in replies)
            ok = answered(single) and not bad and total > 0 and edits * 100 <= total
            self.say(ok, "c wspr chunks", f"{chunks} chunks, {bad} bad, slowest {ms(max(r.secs for r, _ in replies))}, "
                     f"{edits} word edits of {total} against one request (limit 1 %), single: {describe(single)}")
        r = self.post(self.clip(CHUNK_SECS), WSPR, x_vad="false")
        problems = shape_problems(r.body, CHUNK_SECS, words=False) if r.status == 200 else ["no body"]
        edits, total = word_edits(text_of(self.post(self.clip(CHUNK_SECS), WSPR)), text_of(r))
        self.say(answered(r) and not problems and bool(text_of(r)), "c wspr x_vad=false",
                 f"{describe(r)}, problems: {', '.join(problems) or 'none'}, {edits} word edits of {total} against VAD on")

    def check_corrections(self):
        if self.word is None:
            self.say(False, "d corrections", "the first transcript gave no word of 4 letters or more to correct")
            return
        clip = self.clip(30)
        fmts = ["json", "text", "srt", "vtt", "verbose_json text", "verbose_json segments", "verbose_json words"]
        if self.diarize:
            fmts += ["diarized_json text", "diarized_json segments"]
        for fmt in fmts:
            name, _, part = fmt.partition(" ")
            r = self.post(clip, MIDMEETING if name == "verbose_json" else {**JSON_CLIENT, "response_format": name})
            text = text_of(r)
            if r.status == 200 and part in ("segments", "words"):
                text = " ".join(x["word" if part == "words" else "text"] for x in r.body[part])
            self.say(answered(r) and corrected(text, self.word), f"d corrections {fmt}", self.counts(r, text))
        for name in ("json", "text", "srt", "vtt", "verbose_json"):
            view, r = self.server.job(clip, JSON_CLIENT, f"?response_format={name}")
            text = text_of(r) if r else ""
            self.say(corrected(text, self.word), f"d corrections job {name}",
                     f"job {view['status']}, " + (self.counts(r, text) if r else "no result"))

    def counts(self, reply, text):
        return (f"status {reply.status}, corrected word {text.count(REPLACEMENT)} times, "
                f"original {len(whole_word(self.word).findall(text))} times")

    def check_diarize(self):
        if not self.diarize:
            self.say(True, "e diarize", f"skipped, {DIAR_FILE} is not in --models")
            return
        r = self.post(self.clip(300), MIDMEETING, x_diarize="true")
        words = r.body["words"] if r.status == 200 else []
        speakers = [w["speaker"] for w in words if w.get("speaker")]
        self.say(answered(r) and bool(speakers), "e diarize",
                 f"{describe(r)}, {len(speakers)} of {len(words)} words have a speaker, {len(set(speakers))} speakers")

    def check_job(self):
        sync = self.post(self.memo, JSON_CLIENT)
        started = time.monotonic()
        view, r = self.server.job(self.memo, JSON_CLIENT, "?response_format=json")
        edits, total = word_edits(text_of(sync), text_of(r) if r else "")
        self.say(view["status"] == "succeeded" and view["model"] == COHERE and bool(r) and bool(text_of(r)),
                 "f job of 10 minutes",
                 f"{view['status']} on {view['model']} in {time.monotonic() - started:.1f} s, "
                 f"{edits} word edits of {total} against the sync request")

    def check_languages(self):
        clip = self.clip(11)
        before = self.server.status()["cohere"]["failures"]["unsupported_language"]
        r = self.post(clip, JSON_CLIENT, language="fr")
        self.say(answered(r, COHERE), "g whisper-1 fr", f"{describe(r)} (expected {COHERE})")
        for name, model in (("g whisper-1 sv", "whisper-1"), ("g cohere-transcribe-2 sv", COHERE)):
            r = self.post(clip, JSON_CLIENT, model=model, language="sv")
            self.say(r.status == 400 and code_of(r) == "unsupported_language", name,
                     f"{describe(r)} (expected 400 unsupported_language)")
        counted = self.server.status()["cohere"]["failures"]["unsupported_language"] - before
        self.say(counted == 2, "g cohere.failures", f"unsupported_language went up by {counted} (expected 2)")
        r = self.post(clip, JSON_CLIENT, model=WHISPER)
        self.say(answered(r, WHISPER), "whisper by name", f"{describe(r)} (expected {WHISPER})")

    def check_silence(self):
        noise = random.Random(1)
        clips = (bytes(5 * SECOND),
                 struct.pack(f"<{5 * RATE}h", *(round(noise.gauss(0, 60)) for _ in range(5 * RATE))))
        sync, jobs = [], []
        for pcm in clips:
            for extra in ({}, {"x_vad": "false"}):
                r = self.post(pcm, JSON_CLIENT, **extra)
                sync.append((answered(r), len(text_of(r).strip())))
                view, r = self.server.job(pcm, {**JSON_CLIENT, **extra}, "?response_format=json")
                jobs.append((view["status"] == "succeeded" and bool(r) and r.status == 200,
                             len(text_of(r).strip()) if r else 0))
        for name, results in (("h silence sync", sync), ("h silence jobs", jobs)):
            refused = sum(not ok for ok, _ in results)
            texts = [n for _, n in results if n]
            self.say(not refused and not texts, name,
                     f"zeros and noise, VAD on and off: {len(results)} runs, {refused} failed, "
                     f"{len(texts)} with text ({sum(texts)} characters)")

    def kill_log_count(self):
        with open(self.server.log_path, "rb") as f:
            return f.read().count(KILL_LOG)

    def cohere_running(self):
        return any(r["status"] == "running" and r["model"] == COHERE for r in self.server.status()["running"])

    def helper_ready(self):
        return self.server.status()["default_model_state"]["state"] == "ready"

    def kill_helper(self, already):
        """SIGKILLs the helpers of our hark that were not killed before; True if there was one."""
        pids = [p for p in children(self.server.process.pid, self.server.helper) if p not in already]
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                continue
            already.add(pid)
        return bool(pids)

    def kill_during(self, model, kills, loading=False):
        """A 10 minute request whose helper is killed `kills` times inside a run; with `loading` each
        replacement dies as soon as it appears. Returns the reply (or None) and the kills that landed."""
        reply, landed = None, 0
        for _ in range(3):
            # The helper is up before the request, so that the first kill hits a run and not a load.
            self.post(self.clip(10), JSON_CLIENT, model=COHERE)
            replies, already, landed = [], set(), 0
            logged = self.kill_log_count()

            def send():
                try:
                    replies.append(self.post(self.memo, JSON_CLIENT, model=model))
                except (OSError, http.client.HTTPException, ValueError):
                    pass

            thread = threading.Thread(target=send, daemon=True)
            thread.start()
            while thread.is_alive() and landed < kills:
                if landed and loading:
                    landed += self.kill_helper(already)
                elif landed:
                    if self.helper_ready():
                        time.sleep(0.1)
                        # Asked again: the first answer can still be about the child just killed.
                        if self.helper_ready() and self.kill_helper(already):
                            landed += wait_for(lambda: self.kill_log_count() > logged + landed, 0.5)
                elif self.cohere_running():
                    time.sleep(0.1)
                    if self.kill_helper(already):
                        # A kill between two runs costs nothing and is tried again.
                        if not wait_for(lambda: self.kill_log_count() > logged, 0.5):
                            break
                        landed = 1
                time.sleep(0.005)
            thread.join()
            reply = replies[0] if replies else None
            if landed == kills:
                break
        return reply, landed

    def check_kill(self):
        baseline = self.post(self.memo, JSON_CLIENT)
        if not answered(baseline):
            self.say(False, "i helper killed", f"the request before any kill: {describe(baseline)}")
            return
        r, landed = self.kill_during("whisper-1", 1)
        same = bool(r) and text_of(r) == text_of(baseline)
        edits, total = word_edits(text_of(baseline), text_of(r) if r else "")
        self.say(landed == 1 and bool(r) and answered(r) and same, "i killed once",
                 f"{landed} of 1 kills, {describe(r) if r else 'no reply'}, same text: {same} "
                 f"({edits} word edits of {total})")
        for name, model in (("i killed twice, whisper-1", "whisper-1"), ("i killed twice, by name", COHERE)):
            r, landed = self.kill_during(model, 2)
            self.say(landed == 2 and bool(r) and r.status == 500 and code_of(r) == "model_crashed", name,
                     f"{landed} of 2 kills, {describe(r) if r else 'no reply'} (expected 500 model_crashed)")
        r, landed = self.kill_during("whisper-1", 2, loading=True)
        self.say(landed == 2 and bool(r) and r.status == 503 and code_of(r) == "model_unavailable",
                 "i killed, then again while loading",
                 f"{landed} of 2 kills, {describe(r) if r else 'no reply'} (expected 503 model_unavailable)")

    def check_memory(self):
        clip = self.clip(11)
        self.post(clip, JSON_CLIENT, model=WHISPER)
        self.post(clip, JSON_CLIENT, model=COHERE)
        loaded = {m["id"] for m in self.server.status()["models"]}
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30,
        )
        used = parse_process_mib(out.stdout)
        hark = used.get(self.server.process.pid)
        helper = [used[p] for p in children(self.server.process.pid, self.server.helper) if p in used]
        self.say({COHERE, WHISPER} <= loaded and hark is not None and bool(helper), "j gpu memory",
                 f"hark {hark} MiB, asr-helper {sum(helper) if helper else None} MiB, "
                 f"free {free_gpu_mib()} MiB, loaded: {', '.join(sorted(loaded))}")
        degraded = self.server.status()["degraded"]
        self.say(degraded is False, "j degraded", f"{degraded}")


def journal_lines(unit):
    out = subprocess.run(
        ["journalctl", "--user", "-u", unit, "--since", "-5 sec", "--no-pager", "-q", "-o", "cat"],
        capture_output=True, text=True, errors="replace", timeout=30,
    )
    if out.returncode != 0:
        raise RuntimeError(f"journalctl failed with code {out.returncode}")
    return out.stdout.strip()


def decode(path):
    """Up to 10 minutes of the file as 16 kHz mono s16le; empty when ffmpeg cannot read it."""
    out = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-t", str(MEMO_SECS),
         "-ar", str(RATE), "-ac", "1", "-f", "s16le", "-"],
        capture_output=True,
    )
    return out.stdout if out.returncode == 0 else b""


def load_memo(audio):
    if os.path.isdir(audio):
        paths = sorted(os.path.join(audio, n) for n in os.listdir(audio) if not n.startswith("."))
    else:
        paths = [audio]
    return join_clips((decode(p) for p in paths if os.path.isfile(p)), MEMO_SECS * SECOND)


def run_trial(args, tmp, server):
    diarize = os.path.isfile(os.path.join(args.models, DIAR_FILE))
    trial = Trial(server, load_memo(args.audio), args.quiet_unit, diarize)
    config = lambda word: config_text(args.port, tmp, args.model_dir, args.models, diarize, word)

    # Corrections are read at start: one start to learn a word, one with the rule for it.
    server.start(config(None))

    def first_transcript():
        r = trial.post(trial.clip(30), JSON_CLIENT, x_priority="interactive")
        trial.word = pick_word(text_of(r))
        trial.say(answered(r) and trial.word is not None, "first transcript", describe(r))

    trial.run("first transcript", first_transcript)
    server.stop()
    server.start(config(trial.word))

    for name, check in (
        ("a json client", trial.check_json_client),
        ("b midmeeting", trial.check_midmeeting),
        ("c wspr", trial.check_wspr),
        ("d corrections", trial.check_corrections),
        ("e diarize", trial.check_diarize),
        ("f job", trial.check_job),
        ("g languages", trial.check_languages),
        ("h silence", trial.check_silence),
        ("i helper killed", trial.check_kill),
        ("j memory", trial.check_memory),
    ):
        trial.run(name, check)
        if server.process.poll() is not None:
            trial.say(False, name, f"hark exited with code {server.process.returncode}")
            break
    server.stop()
    trial.say(not server.leftovers, "j helpers after stop", f"{len(server.leftovers)} left")
    return 1 if trial.failed else 0


def interrupt(signum, frame):
    raise KeyboardInterrupt


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hark", required=True, help="hark binary to test")
    parser.add_argument("--helper", required=True, help="asr-helper binary")
    parser.add_argument("--model-dir", required=True, help=f"folder with {COHERE_FILE}")
    parser.add_argument("--models", required=True, help="folder with the whisper and VAD models")
    parser.add_argument("--audio", required=True, help="speech file, or folder of speech files")
    parser.add_argument("--port", type=int, default=18811, help="port of the test hark (default 18811)")
    parser.add_argument("--quiet-unit", help="systemd user unit whose journal must be silent for 5 s before a heavy check")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535 or args.port == SERVICE_PORT:
        parser.error(f"--port must be 1 to 65535 and not {SERVICE_PORT}")
    for name in ("hark", "helper", "model_dir", "models", "audio"):
        setattr(args, name, os.path.abspath(getattr(args, name)))
    for path in (args.hark, args.helper):
        if not (os.path.isfile(path) and os.access(path, os.X_OK)):
            parser.error(f"not an executable file: {path}")
    for path in (os.path.join(args.model_dir, COHERE_FILE), os.path.join(args.models, WHISPER_FILE),
                 os.path.join(args.models, VAD_FILE)):
        if not os.path.isfile(path):
            parser.error(f"model file not found: {path}")
    if not os.path.exists(args.audio):
        parser.error(f"no such file or folder: {args.audio}")
    for tool in ("ffmpeg", "nvidia-smi") + (("journalctl",) if args.quiet_unit else ()):
        if not shutil.which(tool):
            parser.error(f"missing required tool: {tool}")
    return args


def main(argv=None):
    args = parse_args(argv)
    free = free_gpu_mib()
    if free is None or free < MIN_FREE_MIB:
        found = "could not be read from nvidia-smi" if free is None else f"is {free} MiB"
        print(f"not started: free GPU memory {found}, {MIN_FREE_MIB} MiB are needed", file=sys.stderr)
        return 3
    for name in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(name, interrupt)
    tmp = tempfile.mkdtemp(prefix="hark-cohere-")
    server = Hark(args.hark, args.helper, args.port, tmp)
    try:
        return run_trial(args, tmp, server)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except (RuntimeError, ValueError, OSError) as e:
        print(f"FAIL setup: {e}", flush=True)
        return 1
    finally:
        # A second Ctrl+C must not leave the server running.
        for name in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(name, signal.SIG_IGN)
        server.stop()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
