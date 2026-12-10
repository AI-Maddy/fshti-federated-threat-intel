#!/bin/sh
# Paper numbers: host agreement + Cortex-M flash footprint of the device kernel (arm-none-eabi-gcc -Os).
#   sh build.sh                   kernel only (INT8 MLP + projection + signature matching), as in the paper
#   WITH_CRYPTO=1 sh build.sh     also builds/verifies Ed25519 on the host (fetches Monocypher 4.0.2)
#   EXPORT=1 sh build.sh          re-export model.h from the Python code first (needs the N-BaIoT sample;
#                                 creates a NEW Ed25519 key and bundle, so model.h changes)
# Results: ../results/mcu_host.json; object files in build/. For the board run see README.md.
set -e
cd "$(dirname "$0")"
mkdir -p build
if [ "${EXPORT:-0}" = 1 ] || [ ! -f model.h ]; then python3 export.py; fi
sh host_check.sh | tee ../results/mcu_host.json
for cpu in cortex-m0plus cortex-m4 cortex-m7; do
  arm-none-eabi-gcc -mcpu=$cpu -mthumb -Os -DNO_CRYPTO -ffunction-sections -fdata-sections -c fshti_mcu.c -o build/k_$cpu.o
  echo "== $cpu"; arm-none-eabi-size -A build/k_$cpu.o | awk '$2>0 && /^\./'
done
