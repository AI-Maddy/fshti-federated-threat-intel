#include <stdio.h>
#include <stdint.h>
#include "../board/fshti_board.h"
/* QEMU does not model the DWT cycle counter, so the smoke test uses a dummy counter (FSHTI_USER_CYCLES). */
uint32_t fshti_user_cycles(void) { static uint32_t c; return c++; }
int main(void) {
    fshti_board_run(25000000u);
    int ok = fshti_result.magic == 0xF5A7C0DEu && fshti_result.agree == fshti_result.n;
    printf("QEMU smoke test: %s (agree %lu/%lu)\n", ok ? "PASS" : "FAIL",
           (unsigned long)fshti_result.agree, (unsigned long)fshti_result.n);
    return ok ? 0 : 1;
}
