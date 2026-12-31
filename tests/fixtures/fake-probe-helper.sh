#!/bin/sh
# Stands in for a helper under doctor's probe; the name it is started by picks the case.
case ${0##*/} in
good)
    echo '{"type":"error","code":"usage"}'
    echo oops >&2
    exit 2
    ;;
bad)
    echo 'loader broke' >&2
    exit 127
    ;;
hang) exec sleep 30 ;;
esac
