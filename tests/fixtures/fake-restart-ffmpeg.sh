#!/bin/sh
# Plays the decoder: the upload's text picks the behaviour; `signal` and `exit255` hang on their first run only.
while [ "$1" != "-i" ]; do shift; done
in=$2
ok() { head -c 64000 /dev/zero; exit 0; }
mode=$(cat "$in")
if [ "$mode" = corrupt ]; then
    echo "Invalid data found when processing input" >&2
    exit 1
fi
if [ "$mode" = model-path ]; then
    echo "cannot open /srv/My Models/x.gguf: bad magic" >&2
    exit 1
fi
[ -e "$in.seen" ] && ok
: > "$in.seen"
echo $$ > "$in.tmp" && mv "$in.tmp" "$in.pid"
case $mode in
    signal) exec sleep 60 ;;
    exit255) while [ ! -e "$in.go" ]; do sleep 0.01; done; exit 255 ;;
esac
ok
