#!/bin/sh
# Serves this folder on localhost and opens it. Needs python3 (built into macOS with the Xcode tools).
cd "$(dirname "$0")"
PORT=8794
(sleep 1; open "http://localhost:$PORT/") &
exec python3 -m http.server "$PORT" --bind 127.0.0.1
