#!/bin/sh
# Optional smoke test without a board: runs the board benchmark under QEMU (Cortex-M3, semihosting).
# Checks that the code runs on Arm and agrees with the float reference. QEMU does not model cycle timing,
# so the *_cyc values printed here are meaningless; use a real board for timing.
# Needs: arm-none-eabi-gcc with newlib (rdimon), qemu-system-arm.
set -e
cd "$(dirname "$0")"
mkdir -p ../build
arm-none-eabi-gcc -mcpu=cortex-m3 -mthumb -O2 --specs=rdimon.specs -T an385.ld \
  -DFSHTI_PRINTF=printf -DFSHTI_USER_CYCLES ${CFLAGS} startup.c main.c ../board/fshti_board.c \
  $(cat ../build/crypto_srcs 2>/dev/null) -lc -lrdimon -o ../build/fshti_qemu.elf
timeout 120 qemu-system-arm -M mps2-an385 -nographic -semihosting-config enable=on,target=native \
  -kernel ../build/fshti_qemu.elf
