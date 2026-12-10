# FSHTI device kernel: MCU kit

Self-contained C code for the FSHTI device-side kernel and an on-board benchmark for any Arm Cortex-M
board. It measures the numbers the paper still reports as pending: cycles per inference, cycles per
signature match, cycles per Ed25519 bundle verification, accept/reject of a genuine and a tampered bundle,
stack use and (optionally) energy.

Nothing here depends on a vendor SDK. The model, 256 test windows (128 benign, 128 attack), 32 accepted
signatures and an Ed25519-signed downlink bundle are already exported into `model.h`, so you do **not**
need Python or the dataset to run on a board.

| File | What it is |
|---|---|
| `fshti_mcu.c` | The kernel: INT8 MLP (75-32-16-1), public 75x16 projection + signature matching, Ed25519 verify |
| `model.h` | Exported model, projection, test windows, signatures, signed bundle and public key |
| `ref_pred.txt`, `board/ref_pred.h` | Float-model predictions for the 256 test windows (the board checks agreement) |
| `board/fshti_board.c`, `.h` | **The on-board benchmark.** Add this one C file to your board project |
| `board/main_example.c` | The two lines to put in your `main()` |
| `fetch_monocypher.sh` | Downloads Monocypher 4.0.2 (BSD-2-Clause / CC0) into `third_party/` for Ed25519 |
| `host_check.sh` | PC-only check that the kernel reproduces the float model (no board needed) |
| `qemu/run.sh` | Optional: runs the board benchmark under QEMU (Cortex-M3) to check it works on Arm. No timing |
| `build.sh`, `export.py` | Used for the paper: Cortex-M code size, and re-export of `model.h` from the Python code |

## 1. On your PC (2 minutes)

Needs a C compiler and `curl`.

```sh
cd mcu
sh fetch_monocypher.sh                 # puts 4 files in third_party/
WITH_CRYPTO=1 sh host_check.sh
```

Expected: `"agree": 256, "n": 256, ... "verify_ok": 1, "tamper_rejected": 1`. If `agree` is not 256 or
`verify_ok` is not 1, stop and send the output.

## 2. Add the kit to a board project

Use the IDE or SDK that came with your board and create (or open) any project that already prints to a
serial terminal (a "hello world" or UART example is ideal).

1. Copy the whole `mcu/` folder into the project.
2. Add these source files to the build, and **no other `.c` file from `mcu/`** (`fshti_board.c` includes
   `fshti_mcu.c` itself; adding both gives duplicate symbols):
   - `mcu/board/fshti_board.c`
   - `mcu/third_party/monocypher.c`
   - `mcu/third_party/monocypher-ed25519.c`
3. Add to the compiler's preprocessor defines:
   - `FSHTI_PRINTF=printf` if `printf` reaches your serial terminal (or semihosting / SWO). Leave it out if
     it does not; you can then read the results in the debugger (step 4b).
   - `FSHTI_STACK_PAINT=6144` (optional, measures stack use). Only if the project's stack is at least
     8 KB; otherwise leave it out.
4. Stack: Ed25519 verification needs about 4-6 KB of stack. Set the stack size in the linker script or
   project settings to at least 8 KB (16 KB if the board has the RAM).
5. Optimisation: use the project's Release setting (`-O2` or `-Os`). Note which one.
6. In `main()`, after the clock and UART setup that the SDK generated, add:

   ```c
   #include "fshti_board.h"
   ...
   fshti_board_run(SystemCoreClock);   /* SystemCoreClock = the core clock in Hz, from CMSIS */
   ```

   If your SDK has no `SystemCoreClock`, pass the core clock frequency in Hz as a number.

If the compiler warns "Monocypher not found ... building without Ed25519", step 1's `third_party/` folder
was not copied along; the run still works but reports `verify_ok: -1`.

## 3. Timing source (automatic)

- Cortex-M3, M4, M7, M33, M35P, M55, M85: the DWT cycle counter (`DWT->CYCCNT`) is enabled and read
  directly by `fshti_board.c`. Nothing to do.
- Cortex-M0, M0+, M23 have no cycle counter: SysTick (24 bit) is used. The kernel calls are short enough,
  but one Ed25519 verification may take longer than 2^24 cycles; the result then shows
  `"verify_wrapped": 1` and `verify_cyc` 0. In that case add the define `FSHTI_USER_CYCLES` and write
  `uint32_t fshti_user_cycles(void)` that returns a free-running 32-bit timer clocked at the core clock.

Interrupts are masked during each timed call (define `FSHTI_KEEP_IRQ` to disable this).

## 4. Run and read the result

a) **Serial terminal.** Flash, open the terminal at the project's baud rate, reset. One line appears:

```
FSHTI_RESULT {"arch": "armv7e-m", "fpu": 1, "opt": "size", "compiler": "...", "cpu_hz": 160000000, "n": 256, "agree": 256, "alerts": 92, "infer_cyc": ..., "match_cyc": ..., "verify_cyc": ..., "verify_wrapped": 0, "verify_ok": 1, "tamper_rejected": 1, "stack_used": ...}
```

b) **Debugger (no serial).** Put a breakpoint after `fshti_board_run()`, and add the global
`fshti_result` to the watch window. `magic` must be `0xF5A7C0DE`; the other fields are the same as above.

Sanity checks: `agree` = 256, `alerts` = 92, `verify_ok` = 1, `tamper_rejected` = 1.

## 5. Optional: energy

Needs a current meter or a power analyser on the board's MCU supply.
1. Replace the call in `main()` with `fshti_board_loop_infer();` (runs inference forever). Read the average
   current `I_run` and the supply voltage `V`.
2. Replace it with an idle loop (`for(;;){}`) and read `I_idle`.
3. Energy per inference = `(I_run - I_idle) * V * infer_cyc / cpu_hz`.

## 6. What to send back

Paste the `FSHTI_RESULT` line (or the watch-window values) and add:
- the Arm core type (e.g. "Cortex-M4F", "Cortex-M33") and the core clock. **No board, vendor or chip name.**
- compiler and optimisation level (if not in the line), and whether the code ran from flash with caches on;
- for energy: `I_run`, `I_idle`, `V` and the meter used.

The cycle counts go into Table IX (R2, R5) of the paper.

## Notes

- `model.h` contains a fixed test key pair's **public** key and a signed random bundle. The private key was
  thrown away after signing; re-running `export.py` (`EXPORT=1 sh build.sh`) makes a new one.
- Flash use of the full benchmark is about 25 KB, of which 19.2 KB are the test windows; the kernel itself
  is under 6 KB (see `build.sh`). Monocypher's Ed25519 adds roughly 15-20 KB of code.
- `qemu/run.sh` needs `arm-none-eabi-gcc` with newlib and `qemu-system-arm`. QEMU does not model cycles,
  so it only checks that the code runs on Arm and agrees with the float model (`PASS (agree 256/256)`).
