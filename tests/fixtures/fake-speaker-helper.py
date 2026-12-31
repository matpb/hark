#!/usr/bin/env python3
"""Fake speaker-helper (protocol 1) for tests; behaviour is steered by FAKE_* env vars, see the branches below (FAKE_TURNS: JSON list of offline turns)."""
import json
import os
import struct
import sys
import time

argv = sys.argv[1:]


def out(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def arg(name):
    return argv[argv.index(name) + 1] if name in argv else None


def vec(i):
    v = [0.0] * 192
    v[i % 192] = 1.0
    return v


def note(path_env, line):
    p = os.environ.get(path_env)
    if p:
        with open(p, "a") as f:
            f.write(line + "\n")


def record_argv(extra=None):
    p = os.environ.get("FAKE_ARGV_FILE")
    if p:
        with open(p, "w") as f:
            json.dump({"argv": argv, **(extra or {})}, f)


def read_exact(n):
    buf = sys.stdin.buffer.read(n)
    return buf if len(buf) == n else None


if argv and argv[0] == "embed":
    turns_path = arg("--turns")
    turns = json.load(open(turns_path))
    data = sys.stdin.buffer.read()
    record_argv({"turns": turns, "turns_path": turns_path, "samples": len(data) // 4})
    if os.environ.get("FAKE_OPEN_EXIT"):
        out({"type": "error", "code": os.environ.get("FAKE_ERR_CODE", "x"), "message": os.environ.get("FAKE_ERR_MSG", "fake embed failure")})
        sys.exit(int(os.environ["FAKE_OPEN_EXIT"]))
    out({"type": "hello", "protocol": 1, "preset": "embed", "device": "cpu", "vram_mib": 0, "embeddings": True})
    prints = {}
    for t in turns:
        prints[str(t["slot"])] = {"speech_secs": t["end"] - t["start"], "vector": vec(t["slot"])}
    out({"type": "result", "voiceprints": prints})
    sys.exit(0)

if arg("--preset") == "offline":
    dev = arg("--device") or "?"
    side = "CPU" if dev == "cpu" else "GPU"
    record_argv()
    code = os.environ.get("FAKE_EXIT_" + side)
    if code:
        note("FAKE_RUNS_FILE", json.dumps({"device": dev, "samples": 0, "exit": int(code)}))
        out({"type": "error", "code": os.environ.get("FAKE_ERR_" + side, "x"), "message": os.environ.get("FAKE_ERR_MSG", "fake " + side + " refusal")})
        sys.exit(int(code))
    prior = 0
    if os.environ.get("FAKE_RUNS_FILE") and os.path.exists(os.environ["FAKE_RUNS_FILE"]):
        prior = len(open(os.environ["FAKE_RUNS_FILE"]).read().splitlines())
    data = sys.stdin.buffer.read()
    n = len(data) // 4
    note("FAKE_RUNS_FILE", json.dumps({"device": dev, "samples": n}))
    if prior < int(os.environ.get("FAKE_FAIL_FIRST", "0")):
        sys.exit(1)
    if os.environ.get("FAKE_HANG_" + side):
        time.sleep(3600)
    out({"type": "hello", "protocol": 1, "preset": "offline", "device": "cpu" if dev == "cpu" else "gpu:" + dev, "load_secs": 0.25, "vram_mib": 0, "rss_mib": 50, "embeddings": arg("--embeddings") == "true"})
    if os.environ.get("FAKE_SLEEP"):
        time.sleep(float(os.environ["FAKE_SLEEP"]))
    if os.environ.get("FAKE_HOLD"):
        # Until the test creates `release` beside the runs file, or removes that directory.
        rig = os.path.dirname(os.environ["FAKE_RUNS_FILE"])
        while os.path.isdir(rig) and not os.path.exists(os.path.join(rig, "release")):
            time.sleep(0.01)
    if os.environ.get("FAKE_GARBAGE_" + side):
        sys.stdout.write("not json at all\n")
        sys.stdout.flush()
        sys.exit(0)
    d = n / 16000.0
    res = {"type": "result", "duration": d, "speakers": 0, "turns": []}
    if not os.environ.get("FAKE_NO_SPEECH"):
        res["speakers"] = 2
        res["turns"] = [{"slot": 1, "start": 0.0, "end": d / 2}, {"slot": 0, "start": d / 2, "end": d}]
        if os.environ.get("FAKE_TURNS"):
            res["turns"] = json.loads(os.environ["FAKE_TURNS"])
            res["speakers"] = len({t["slot"] for t in res["turns"]})
    if arg("--embeddings") == "true":
        res["voiceprints"] = {} if os.environ.get("FAKE_NO_SPEECH") else {"0": {"speech_secs": 60.0, "vector": vec(0)}, "1": {"speech_secs": 4.0, "vector": vec(1)}, "5": {"speech_secs": 9.0, "vector": vec(5)}}
    out(res)
    sys.exit(0)

record_argv()
code = os.environ.get("FAKE_OPEN_EXIT")
if code:
    out({"type": "error", "code": os.environ.get("FAKE_ERR_CODE", "no_capacity"), "message": os.environ.get("FAKE_ERR_MSG", "fake refusal")})
    sys.exit(int(code))

embeddings = arg("--embeddings") == "true"
out({"type": "hello", "protocol": 1, "preset": "streaming", "device": "gpu:" + (arg("--device") or "?"), "load_secs": 0.1, "vram_mib": 959, "rss_mib": 100, "embeddings": embeddings})
crash_after = int(os.environ["FAKE_CRASH_AFTER"]) if os.environ.get("FAKE_CRASH_AFTER") else None
frames = 0
received = 0
while True:
    head = read_exact(4)
    if head is None:
        break
    n = struct.unpack("<I", head)[0]
    if crash_after is not None and frames >= crash_after:
        sys.exit(1)
    if n == 0xFFFFFFFF:
        length = struct.unpack("<I", read_exact(4))[0]
        ctl = json.loads(read_exact(length))
        note("FAKE_FRAMES_FILE", "control")
        step = {"type": "step", "received_secs": received / 16000.0, "turns": []}
        warn = os.environ.get("FAKE_CONTROL_WARNING")
        if warn:
            step["embeddings"] = False
            step["warning"] = warn
        else:
            embeddings = bool(ctl["embeddings"])
            step["embeddings"] = embeddings
        out(step)
        continue
    read_exact(n * 4)
    frames += 1
    note("FAKE_FRAMES_FILE", "frame %d" % n)
    start = received / 16000.0
    received += n
    step = {"type": "step", "received_secs": received / 16000.0, "turns": [{"slot": (frames - 1) % 2, "start": start, "end": received / 16000.0}]}
    if embeddings:
        step["voiceprints"] = {"0": {"speech_secs": 1.0, "vector": vec(0)}}
    out(step)
final = {"type": "final", "received_secs": received / 16000.0, "turns": [{"slot": 0, "start": 0.0, "end": 0.5}]}
if embeddings:
    final["voiceprints"] = {"0": {"speech_secs": 2.0, "vector": vec(0)}, "1": {"speech_secs": 2.0, "vector": vec(1)}}
out(final)
