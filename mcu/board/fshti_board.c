/* FSHTI on-board benchmark for Arm Cortex-M (vendor-neutral, no SDK headers needed).

   Add THIS FILE ONLY to your board project (it includes ../fshti_mcu.c and ../model.h itself), plus
   ../third_party/monocypher.c and ../third_party/monocypher-ed25519.c if you fetched Monocypher.
   Then call fshti_board_run(SystemCoreClock) from main() once clocks (and your UART) are up.

   Timing source:
     ARMv7-M / ARMv7E-M / ARMv8-M Mainline / ARMv8.1-M (Cortex-M3/M4/M7/M33/M55/M85): DWT->CYCCNT.
     ARMv6-M / ARMv8-M Baseline (Cortex-M0/M0+/M23): SysTick (24 bit). Single kernel calls fit easily;
       Ed25519 verification may exceed 2^24 cycles, which is reported as verify_wrapped = 1. In that case
       define FSHTI_USER_CYCLES and supply uint32_t fshti_user_cycles(void) from a 32-bit timer that counts
       at the core clock.

   Build options (-D...):
     FSHTI_PRINTF=printf    print one JSON result line through your retargeted printf (otherwise read the
                            fshti_result struct in the debugger)
     NO_CRYPTO              build without Ed25519 (set automatically when Monocypher is absent)
     FSHTI_KEEP_IRQ         do not mask interrupts while timing (default: masked during each timed block)
     FSHTI_STACK_PAINT=N    measure stack use by painting N bytes below the current stack pointer. Only set
                            this if at least N bytes of free stack really exist (e.g. 6144 with crypto). */
#include "../fshti_mcu.c"
#include "fshti_board.h"
#include "ref_pred.h"
#ifdef FSHTI_PRINTF
#include <stdio.h>
#endif

volatile fshti_result_t fshti_result;
static volatile int fshti_sink;

#define REG32(a) (*(volatile uint32_t *)(a))

#if defined(__ARM_ARCH_7M__) || defined(__ARM_ARCH_7EM__) || defined(__ARM_ARCH_8M_MAIN__) || defined(__ARM_ARCH_8_1M_MAIN__)
#define FSHTI_DWT 1
#define DEMCR      REG32(0xE000EDFCu)
#define DWT_CTRL   REG32(0xE0001000u)
#define DWT_CYCCNT REG32(0xE0001004u)
#define DWT_LAR    REG32(0xE0001FB0u)
#endif
#define SYST_CSR REG32(0xE000E010u)
#define SYST_RVR REG32(0xE000E014u)
#define SYST_CVR REG32(0xE000E018u)

#if defined(FSHTI_USER_CYCLES)
uint32_t fshti_user_cycles(void);
static void cyc_init(void) {}
static uint32_t cyc_now(void) { return fshti_user_cycles(); }
static __attribute__((unused)) int cyc_wrapped(void) { return 0; }
static void cyc_done(void) {}
#elif defined(FSHTI_DWT)
static void cyc_init(void) {
    DEMCR |= (1u << 24);          /* TRCENA */
    DWT_LAR = 0xC5ACCE55u;        /* unlock (needed on Cortex-M7, harmless elsewhere) */
    DWT_CYCCNT = 0;
    DWT_CTRL |= 1u;               /* CYCCNTENA */
}
static uint32_t cyc_now(void) { return DWT_CYCCNT; }
static __attribute__((unused)) int cyc_wrapped(void) { return 0; }
static void cyc_done(void) {}
#else
static uint32_t syst_csr, syst_rvr;
static void cyc_init(void) {
    syst_csr = SYST_CSR; syst_rvr = SYST_RVR;
    SYST_CSR = 0; SYST_RVR = 0x00FFFFFFu; SYST_CVR = 0;
    SYST_CSR = 0x5u;              /* core clock, no interrupt, enabled */
}
/* SysTick counts down; return an up-counting 24-bit value. Read CSR first to clear COUNTFLAG. */
static uint32_t cyc_now(void) { return 0x00FFFFFFu - SYST_CVR; }
static __attribute__((unused)) int cyc_wrapped(void) { return (SYST_CSR >> 16) & 1u; }
static void cyc_done(void) { SYST_CSR = 0; SYST_RVR = syst_rvr; SYST_CVR = 0; SYST_CSR = syst_csr; }
#endif

static uint32_t elapsed(uint32_t t0, uint32_t t1) {
#if defined(FSHTI_DWT) || defined(FSHTI_USER_CYCLES)
    return t1 - t0;
#else
    return (t1 - t0) & 0x00FFFFFFu;
#endif
}

#ifdef FSHTI_KEEP_IRQ
static uint32_t irq_off(void) { return 0; }
static void irq_restore(uint32_t p) { (void)p; }
#else
static uint32_t irq_off(void) { uint32_t p; __asm volatile("mrs %0, primask\n cpsid i" : "=r"(p) :: "memory"); return p; }
static void irq_restore(uint32_t p) { __asm volatile("msr primask, %0" :: "r"(p) : "memory"); }
#endif

#ifdef FSHTI_STACK_PAINT
#define PAINT 0xA5A5A5A5u
static uint32_t *paint_lo;
static void __attribute__((noinline)) stack_paint(void) {
    uint32_t sp; __asm volatile("mov %0, sp" : "=r"(sp));
    paint_lo = (uint32_t *)((sp - 64u - (FSHTI_STACK_PAINT)) & ~3u);
    for (uint32_t *p = paint_lo; p < (uint32_t *)(sp - 64u); p++) *p = PAINT;
}
static uint32_t stack_measure(void) {
    uint32_t *p = paint_lo;
    while (*p == PAINT) p++;
    return (uint32_t)(FSHTI_STACK_PAINT) + 64u - (uint32_t)((uint8_t *)p - (uint8_t *)paint_lo);
}
#endif

void fshti_board_run(uint32_t cpu_hz) {
    uint32_t t0, t1, pm, sum;
    int agree = 0, alerts = 0;
    memset((void *)&fshti_result, 0, sizeof fshti_result);
    fshti_result.cpu_hz = cpu_hz;
    fshti_result.n = NTEST;
#ifdef FSHTI_STACK_PAINT
    stack_paint();
#endif
    cyc_init();

    /* 1. Agreement with the float reference (not timed). */
    for (int t = 0; t < NTEST; t++) {
        int y = fshti_infer(XTEST + t * NF);
        agree += (y == REF_PRED[t]);
        alerts += y | fshti_sig_match(XTEST + t * NF, 4);
    }

    /* 2. INT8 MLP inference, one call per test window, mean cycles per call. */
    sum = 0;
    for (int t = 0; t < NTEST; t++) {
        pm = irq_off(); t0 = cyc_now();
        fshti_sink += fshti_infer(XTEST + t * NF);
        t1 = cyc_now(); irq_restore(pm);
        sum += elapsed(t0, t1);
    }
    fshti_result.infer_cyc = sum / NTEST;

    /* 3. Projection + matching against NSIG accepted signatures. */
    sum = 0;
    for (int t = 0; t < NTEST; t++) {
        pm = irq_off(); t0 = cyc_now();
        fshti_sink += fshti_sig_match(XTEST + t * NF, 4);
        t1 = cyc_now(); irq_restore(pm);
        sum += elapsed(t0, t1);
    }
    fshti_result.match_cyc = sum / NTEST;

    /* 4. Ed25519 verification of the signed downlink bundle, plus a tampered copy. */
#ifndef NO_CRYPTO
    {
        static uint8_t bad[BUNDLE_LEN];
        const int R = 4;
        int ok = 1;
        sum = 0;
        for (int k = 0; k < R; k++) {
            pm = irq_off();
            (void)cyc_wrapped();          /* clear SysTick COUNTFLAG */
            t0 = cyc_now();
            ok &= fshti_verify();
            t1 = cyc_now();
            if (cyc_wrapped()) fshti_result.verify_wrapped = 1;
            irq_restore(pm);
            sum += elapsed(t0, t1);
        }
        fshti_result.verify_cyc = fshti_result.verify_wrapped ? 0 : sum / R;
        fshti_result.verify_ok = ok;
        memcpy(bad, BUNDLE, BUNDLE_LEN); bad[3] ^= 1;
        fshti_result.tamper_rejected = crypto_ed25519_check(BSIG, CPUB, bad, BUNDLE_LEN) != 0;
    }
#else
    fshti_result.verify_ok = -1;
    fshti_result.tamper_rejected = -1;
#endif
    cyc_done();
#ifdef FSHTI_STACK_PAINT
    fshti_result.stack_used = stack_measure();
#endif
    fshti_result.agree = agree;
    fshti_result.alerts = alerts;
    fshti_result.magic = 0xF5A7C0DEu;

#ifdef FSHTI_PRINTF
    {
#if defined(__ARM_ARCH_8_1M_MAIN__)
        const char *arch = "armv8.1-m.main";
#elif defined(__ARM_ARCH_8M_MAIN__)
        const char *arch = "armv8-m.main";
#elif defined(__ARM_ARCH_8M_BASE__)
        const char *arch = "armv8-m.base";
#elif defined(__ARM_ARCH_7EM__)
        const char *arch = "armv7e-m";
#elif defined(__ARM_ARCH_7M__)
        const char *arch = "armv7-m";
#elif defined(__ARM_ARCH_6M__)
        const char *arch = "armv6-m";
#else
        const char *arch = "unknown";
#endif
#ifdef __ARM_FP
        const int fpu = 1;
#else
        const int fpu = 0;
#endif
#ifdef __OPTIMIZE_SIZE__
        const char *opt = "size";
#elif defined(__OPTIMIZE__)
        const char *opt = "speed";
#else
        const char *opt = "none";
#endif
        FSHTI_PRINTF("FSHTI_RESULT {\"arch\": \"%s\", \"fpu\": %d, \"opt\": \"%s\", \"compiler\": \"%s\", "
                     "\"cpu_hz\": %lu, \"n\": %lu, \"agree\": %lu, \"alerts\": %lu, \"infer_cyc\": %lu, "
                     "\"match_cyc\": %lu, \"verify_cyc\": %lu, \"verify_wrapped\": %lu, \"verify_ok\": %ld, "
                     "\"tamper_rejected\": %ld, \"stack_used\": %lu}\r\n",
                     arch, fpu, opt, __VERSION__,
                     (unsigned long)fshti_result.cpu_hz, (unsigned long)fshti_result.n,
                     (unsigned long)fshti_result.agree, (unsigned long)fshti_result.alerts,
                     (unsigned long)fshti_result.infer_cyc, (unsigned long)fshti_result.match_cyc,
                     (unsigned long)fshti_result.verify_cyc, (unsigned long)fshti_result.verify_wrapped,
                     (long)fshti_result.verify_ok, (long)fshti_result.tamper_rejected,
                     (unsigned long)fshti_result.stack_used);
    }
#endif
}

void fshti_board_loop_infer(void) {
    for (;;)
        for (int t = 0; t < NTEST; t++) fshti_sink += fshti_infer(XTEST + t * NF);
}
