/* FSHTI on-board benchmark: public interface.
   Call fshti_board_run() once from your main() after clocks and (optionally) the UART are set up. */
#ifndef FSHTI_BOARD_H
#define FSHTI_BOARD_H
#include <stdint.h>

typedef struct {
    uint32_t magic;          /* 0xF5A7C0DE once the run has finished (check this in the debugger) */
    uint32_t cpu_hz;         /* core clock passed in by the caller */
    uint32_t n;              /* test windows (256) */
    uint32_t agree;          /* windows where the board's INT8 prediction equals the float reference */
    uint32_t alerts;         /* detector-or-signature alerts over the n windows (sanity value) */
    uint32_t infer_cyc;      /* mean cycles per fshti_infer() call */
    uint32_t match_cyc;      /* mean cycles per fshti_sig_match() call (32 signatures) */
    uint32_t verify_cyc;     /* mean cycles per Ed25519 bundle verification (0 if built without crypto) */
    uint32_t verify_wrapped; /* 1 = SysTick (24-bit) wrapped during verification: use FSHTI_USER_CYCLES */
    int32_t  verify_ok;      /* 1 = genuine bundle accepted, 0 = rejected, -1 = built without crypto */
    int32_t  tamper_rejected;/* 1 = bundle with one flipped bit rejected, -1 = built without crypto */
    uint32_t stack_used;     /* bytes of stack touched during the run (0 if not measured) */
} fshti_result_t;

extern volatile fshti_result_t fshti_result;

/* Runs every measurement, fills fshti_result and, if FSHTI_PRINTF is defined, prints one JSON line. */
void fshti_board_run(uint32_t cpu_hz);

/* Optional, for an energy measurement with a current meter: runs fshti_infer() on the test windows
   forever. Measure the average supply current while this runs, and once while the core idles. */
void fshti_board_loop_infer(void);

#endif
