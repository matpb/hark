#!/bin/sh
# Plays the decoder: an upload reading `slow` never ends, any other fails on a file of its own.
while [ "$1" != "-i" ]; do shift; done
if [ "$(cat "$2")" = slow ]; then exec sleep 60; fi
echo "cannot open /srv/My Models/x.gguf: bad magic" >&2
exit 1
