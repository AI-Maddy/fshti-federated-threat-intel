#!/bin/sh
# Download Monocypher 4.0.2 (BSD-2-Clause OR CC0-1.0) into mcu/third_party/ for Ed25519 verification.
# Four files, pinned to the 4.0.2 tag. Needs curl (or set FETCH="wget -qO").
set -e
cd "$(dirname "$0")"
mkdir -p third_party
for f in src/monocypher.c src/monocypher.h src/optional/monocypher-ed25519.c src/optional/monocypher-ed25519.h; do
  out=third_party/$(basename $f)
  [ -f "$out" ] && continue
  if [ -n "$FETCH" ]; then $FETCH "$out" "https://raw.githubusercontent.com/LoupVaillant/Monocypher/4.0.2/$f"
  else curl -sSfL -o "$out" "https://raw.githubusercontent.com/LoupVaillant/Monocypher/4.0.2/$f"; fi
  echo "fetched $out"
done
