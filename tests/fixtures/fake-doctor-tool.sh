#!/bin/sh
# Stands in for a system tool under `hark doctor`; the name it is started by picks the case.
case ${0##*/} in
ffmpeg) echo 'ffmpeg version fake' ;;
*) exit 1 ;;
esac
