#!/bin/sh
# A decode that never ends; the seconds in `marker` beside this link tell the tests' children apart.
read -r seconds <"${0%/*}/marker"
exec sleep "$seconds"
