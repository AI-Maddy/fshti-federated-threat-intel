/* FSHTI device-side kernel for MCU-class targets: INT8 MLP inference (75-32-16-1, int32 accumulation in
   the first layer), public 75x16 projection + signature matching, and Ed25519 verification of a downlink
   bundle (Monocypher 4.0.2, optional Ed25519 module).
   Host build (-DHOST) prints agreement with the float reference and host timing.
   On a board, call fshti_bench() from main and time it with the cycle counter. */
#include <stdint.h>
#include <string.h>
#include "model.h"
#if !defined(NO_CRYPTO) && defined(__has_include)
#if !__has_include("third_party/monocypher-ed25519.h")
#warning "Monocypher not found in mcu/third_party (run fetch_monocypher.sh): building without Ed25519"
#define NO_CRYPTO
#endif
#endif
#ifndef NO_CRYPTO
#include "third_party/monocypher-ed25519.h"
#endif

#define NF 75

int fshti_infer(const int8_t *x) {
    float h1[32], h2[16], o;
    for (int j = 0; j < 32; j++) {
        int32_t a = 0;
        for (int i = 0; i < NF; i++) a += (int32_t)W0[j * NF + i] * x[i];
        float v = a * WS0 * XS + B0[j];
        h1[j] = v > 0 ? v : 0;
    }
    for (int j = 0; j < 16; j++) {
        float a = B1[j];
        for (int i = 0; i < 32; i++) a += W1[j * 32 + i] * WS1 * h1[i];
        h2[j] = a > 0 ? a : 0;
    }
    o = B2[0];
    for (int i = 0; i < 16; i++) o += W2[i] * WS2 * h2[i];
    return o > 0;
}

int fshti_sig_match(const int8_t *x, uint8_t dclass) {
    float z[16];
    for (int j = 0; j < 16; j++) {
        int32_t a = 0;
        for (int i = 0; i < NF; i++) a += (int32_t)PROJ[j * NF + i] * x[i];
        z[j] = a * PS * XS;
    }
    for (int s = 0; s < NSIG; s++) {
        if (SIGCLS[s] != dclass) continue;
        float d = 0;
        for (int j = 0; j < 16; j++) { float e = z[j] - SIGC[s * 16 + j] * QSCALE; d += e * e; }
        if (d <= R0 * R0) return 1;
    }
    return 0;
}

#ifndef NO_CRYPTO
int fshti_verify(void) { return crypto_ed25519_check(BSIG, CPUB, BUNDLE, BUNDLE_LEN) == 0; }
#else
int fshti_verify(void) { return -1; }
#endif

int fshti_bench(int *alerts) {
    int pos = 0;
    for (int t = 0; t < NTEST; t++) pos += fshti_infer(XTEST + t * NF) | fshti_sig_match(XTEST + t * NF, 4);
    if (alerts) *alerts = pos;
    return fshti_verify();
}

#ifdef HOST
#include <stdio.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(int argc, char **argv) {
    FILE *f = fopen(argc > 1 ? argv[1] : "ref_pred.txt", "r");
    int agree = 0, r;
    if (!f) return 2;
    for (int t = 0; t < NTEST; t++) { if (fscanf(f, "%d", &r) != 1) return 2; agree += fshti_infer(XTEST + t * NF) == r; }
    fclose(f);
    volatile int sink = 0;
    double t0 = now();
    for (int k = 0; k < 200; k++) for (int t = 0; t < NTEST; t++) sink += fshti_infer(XTEST + t * NF);
    double ti = (now() - t0) / (200.0 * NTEST);
    t0 = now();
    for (int k = 0; k < 50; k++) for (int t = 0; t < NTEST; t++) sink += fshti_sig_match(XTEST + t * NF, 4);
    double tm = (now() - t0) / (50.0 * NTEST);
    t0 = now();
    int ok = 0;
    for (int k = 0; k < 20; k++) ok += fshti_verify();
    double tv = (now() - t0) / 20;
    int rej = -1;
#ifndef NO_CRYPTO
    uint8_t bad[BUNDLE_LEN];
    memcpy(bad, BUNDLE, BUNDLE_LEN); bad[3] ^= 1;
    rej = crypto_ed25519_check(BSIG, CPUB, bad, BUNDLE_LEN) != 0;
#endif
    printf("{\"agree\": %d, \"n\": %d, \"infer_us\": %.3f, \"match_us\": %.3f, \"nsig\": %d, \"verify_us\": %.1f, \"verify_ok\": %d, \"tamper_rejected\": %d}\n",
           agree, NTEST, ti * 1e6, tm * 1e6, NSIG, tv * 1e6, ok == 20, rej);
    return 0;
}
#endif
