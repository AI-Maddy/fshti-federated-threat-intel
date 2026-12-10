#!/bin/sh
# Step 1 on your PC (no Python, no board): build the kernel with the host C compiler and check that it
# reproduces the float reference on all 256 test windows. Prints one JSON line; "agree" must equal "n".
#   sh host_check.sh              kernel only
#   WITH_CRYPTO=1 sh host_check.sh   also checks Ed25519 accept/reject (fetches Monocypher first)
set -e
cd "$(dirname "$0")"
mkdir -p build
CC=${CC:-cc}
if [ "${WITH_CRYPTO:-0}" = 1 ]; then
  sh fetch_monocypher.sh
  $CC -O2 -DHOST -o build/fshti_host fshti_mcu.c third_party/monocypher.c third_party/monocypher-ed25519.c -lm
else
  $CC -O2 -DHOST -DNO_CRYPTO -o build/fshti_host fshti_mcu.c -lm
fi
./build/fshti_host ref_pred.txt
