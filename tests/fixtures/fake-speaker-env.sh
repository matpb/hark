#!/bin/sh
# Starts the helper named by the data file beside this link (`<link>.env`), with the variables it sets.
. "${0%.sh}.env"
exec python3 "$FAKE_HELPER" "$@"
