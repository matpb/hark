#!/usr/bin/env python3
"""Fake asr-helper (protocol 1) for tests, steered by FAKE_ASR_* env vars; FAKE_ASR_PLAN lists one behaviour per run after each child's warm-up, FAKE_ASR_HELLO_PLAN and FAKE_ASR_WARMUP one per child."""
import json
import os
import struct
import sys
import time

argv = sys.argv[1:]
state = os.environ.get("FAKE_ASR_DIR")


def arg(name):
    return argv[argv.index(name) + 1] if name in argv else None


def out(obj):
    sys.stdout.write((obj if isinstance(obj, str) else json.dumps(obj)) + "\n")
    sys.stdout.flush()


def note(name, obj):
    if state:
        with open(os.path.join(state, name), "a") as f:
            f.write(json.dumps(obj) + "\n")


def behaviour():
    plan = os.environ.get("FAKE_ASR_PLAN", "ok").split(",")
    n = 0
    if state:
        path = os.path.join(state, "count")
        if os.path.exists(path):
            with open(path) as f:
                n = int(f.read())
        with open(path, "w") as f:
            f.write(str(n + 1))
    return plan[min(n, len(plan) - 1)]


def per_child(plan):
    """The entry of a comma list for this child, by the number of starts so far."""
    kinds = plan.split(",")
    if len(kinds) == 1:
        return kinds[0]
    with open(os.path.join(state, "starts.jsonl")) as f:
        return kinds[min(len(f.readlines()), len(kinds)) - 1]


def forever():
    while True:
        time.sleep(1)


def segments(seconds):
    canned = os.environ.get("FAKE_ASR_SEGMENTS")
    if canned:
        return json.loads(canned)
    words = [
        ("Hello", 0.1, 0.5),
        ("there.", 0.5, 0.9),
        ("How", 1.2, 1.4),
        ("are", 1.4, 1.6),
        ("you?", 1.6, 1.9),
    ]
    return [
        {
            "start": 0.0,
            "end": seconds,
            "text": "Hello there. How are you?",
            "words": [{"word": w, "start": s, "end": e} for w, s, e in words],
        }
    ]


def result(run, parts, truncated=False):
    return {
        "type": "result",
        "id": run,
        "text": " ".join(p["text"] for p in parts),
        "truncated": truncated,
        "segments": parts,
        "run_ms": 1,
    }


def error(run, code, message):
    return {"type": "error", "id": run, "code": code, "message": message}


def hello():
    kind = os.environ.get("FAKE_ASR_HELLO", "ok")
    plan = os.environ.get("FAKE_ASR_HELLO_PLAN")
    if plan:
        kind = per_child(plan)
    if kind == "held":
        # Fails once the test creates the release file.
        while not os.path.exists(os.path.join(state, "release")):
            time.sleep(0.01)
        kind = "error"
    if kind == "held_ok":
        while not os.path.exists(os.path.join(state, "release")):
            time.sleep(0.01)
    if kind == "error":
        message = os.environ.get("FAKE_ASR_MESSAGE", "no such device")
        out({"type": "error", "code": "device_unavailable", "message": message})
        sys.exit(4)
    if kind == "exit":
        sys.exit(1)
    if kind == "silent":
        forever()
    if kind == "noise":
        out("loading weights...")
        return
    out(
        {
            "type": "hello",
            "protocol": 2 if kind == "protocol" else 1,
            "device": "other device" if kind == "device" else arg("--device"),
            "languages": ["en"],
            "load_ms": 1,
            "warm_ms": 1,
        }
    )


def main():
    note("starts.jsonl", {"pid": os.getpid(), "argv": argv})
    sys.stderr.write("x" * 99 + "\n")
    for _ in range(int(os.environ.get("FAKE_ASR_STDERR_BYTES", "0")) // 100):
        sys.stderr.write("y" * 99 + "\n")
    sys.stderr.flush()
    hello()
    stdin = sys.stdin.buffer
    warm_up = True
    while True:
        line = stdin.readline()
        if not line:
            break
        head = json.loads(line)
        if head["op"] != "run":
            note("ops.jsonl", {**head, "pid": os.getpid()})
            continue
        run = head["id"]
        kind = per_child(os.environ.get("FAKE_ASR_WARMUP", "ok")) if warm_up else behaviour()
        head["warmup"] = warm_up
        warm_up = False
        if kind == "no_read":
            note("ops.jsonl", {**head, "pid": os.getpid()})
            forever()
        if kind == "refuse":
            note("ops.jsonl", {**head, "pid": os.getpid()})
            out(error(run, "invalid_audio", "too long"))
            forever()
        pcm = stdin.read(head["samples"] * 4)
        first = struct.unpack("<f", pcm[:4])[0] if pcm else None
        note("ops.jsonl", {**head, "pid": os.getpid(), "bytes": len(pcm), "first": first})
        parts = segments(head["samples"] / 16000)
        if kind == "ok":
            out(result(run, parts))
        elif kind == "text_only":
            out({**result(run, []), "text": "only text"})
        elif kind == "truncated":
            out(result(run, parts, truncated=True))
        elif kind == "crash":
            os._exit(1)
        elif kind == "hang":
            forever()
        elif kind in ("cancelled", "late"):
            cancel = json.loads(stdin.readline())
            note("ops.jsonl", {**cancel, "pid": os.getpid()})
            out({"type": "cancelled", "id": run} if kind == "cancelled" else result(run, parts))
        elif kind == "unasked_cancelled":
            out({"type": "cancelled", "id": run})
        elif kind == "stale":
            out(result(run - 1, [{"start": 0.0, "end": 1.0, "text": "STALE", "words": []}]))
        elif kind == "double":
            out(result(run, parts))
            out(result(run, [{"start": 0.0, "end": 1.0, "text": "STALE", "words": []}]))
        elif kind == "noise":
            out("ggml: something on stdout")
            out(result(run, parts))
        elif kind == "failed":
            out(error(run, "failed", os.environ.get("FAKE_ASR_MESSAGE", "boom")))
        else:
            sys.exit("unknown behaviour " + kind)
    if os.environ.get("FAKE_ASR_IGNORE_EOF"):
        forever()


main()
