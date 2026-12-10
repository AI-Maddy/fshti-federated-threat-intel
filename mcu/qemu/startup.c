/* Bare-metal start-up for the QEMU smoke test (mps2-an385, Cortex-M3). Not needed on a real board. */
#include <stdint.h>
extern uint32_t __stack_top;
extern void _start(void);          /* newlib crt0 (rdimon): sets up .data/.bss, then calls main */
extern uint32_t __etext, __data_start__, __data_end__;
void Reset_Handler(void) {
    uint32_t *src = &__etext, *dst = &__data_start__;
    while (dst < &__data_end__) *dst++ = *src++;      /* copy .data from flash to RAM */
    _start();
}
void Default_Handler(void) { for (;;) { } }
__attribute__((section(".vectors"), used)) const void *vectors[16] = {
    &__stack_top, Reset_Handler, Default_Handler, Default_Handler, Default_Handler, Default_Handler,
    Default_Handler, 0, 0, 0, 0, Default_Handler, Default_Handler, 0, Default_Handler, Default_Handler };
