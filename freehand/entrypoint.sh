#!/bin/sh
# FreeHand inside the container: the project copy is /work, `drawid` runs its source.
set -e
cd /work
exec freehand "$@"
