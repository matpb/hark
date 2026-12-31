#!/bin/sh
# The fake speaker helper with two turns, the second speaker first in slot order.
export FAKE_TURNS='[{"slot":1,"start":0.0,"end":1.0},{"slot":0,"start":1.0,"end":2.0}]'
exec python3 "$(dirname "$0")/fake-speaker-helper.py" "$@"
