/* Minimal example of calling the benchmark from your board's main(). Copy the two marked lines into the
   main() that your board SDK generated; do not add this file to the project if you already have a main().

   Compile flags to add in your project (C preprocessor): FSHTI_PRINTF=printf  (only if printf reaches
   your UART / semihosting / SWO), and optionally FSHTI_STACK_PAINT=6144. Use -O2 or -Os, and report which. */
#include <stdio.h>
#include <stdint.h>
#include "fshti_board.h"

extern uint32_t SystemCoreClock;   /* CMSIS variable provided by almost every Cortex-M SDK */

int main(void) {
    /* ... your SDK's clock, GPIO and UART initialisation here ... */
    fshti_board_run(SystemCoreClock);          /* <-- line 1 */
    printf("done, magic=%08lx\r\n", (unsigned long)fshti_result.magic);   /* <-- line 2 (optional) */
    for (;;) { }
}
