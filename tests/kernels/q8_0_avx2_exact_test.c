/* Q8A (src/kernels_avx2.h): AVX2 Q8_0 GEMV and GEMM against forward.c's dot_q8, bit for bit.
 * Built with -Ofast -march=znver2 so it also runs on AVX-512 hosts. Covers GS 32 and 64, activations including -128,
 * 16/32/64-row matrices and 1..7 activation rows. `-b [k]`: single-thread ns/weight microbenchmark.
 */
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "../../src/kernels_avx2.h"

#if defined(__GNUC__) && !defined(__clang__)
#define NO_FP_CONTRACT __attribute__((optimize("fp-contract=off", "no-associative-math", "no-reciprocal-math")))
#else
#define NO_FP_CONTRACT
#endif

NO_FP_CONTRACT static float dot_ref(const int8_t *w, const float *ws, const int8_t *x, const float *xs, int k, int gs, int gemm) {
    float val = 0;
    for (int g = 0; g < k / gs; g++) {
        int32_t isum = 0;
        for (int j = 0; j < gs; j++) isum += (int32_t)w[g * gs + j] * x[g * gs + j];
        float sc = ws[g] * xs[g];
#ifdef __haswell__
        if (!gemm) { // the single-row generic dot is FMA there; dot_q8_x4 is not
            val = fmaf(sc, (float)isum, val);
            continue;
        }
#endif
        { // explicit intermediate roundings, independent of GCC's scheduling
            volatile float p = sc * (float)isum;
            volatile float v = val + p;
            val = v;
        }
    }
    return val;
}

static uint32_t rs = 12345;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static double now(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec; }

static int test(int d, int k, int gs, int extreme) {
    int ng = k / gs, nbmax = 13;
    int8_t *q = malloc((size_t)d * k), *x = malloc((size_t)nbmax * k);
    float *s = malloc(sizeof(float) * d * ng), *xs = malloc(sizeof(float) * nbmax * ng);
    for (int i = 0; i < d * k; i++) q[i] = (int8_t)(rnd() % 256 - 128);
    for (int i = 0; i < nbmax * k; i++) x[i] = extreme ? (int8_t)(rnd() & 1 ? -128 : 127) : (int8_t)(rnd() % 256 - 128);
    for (int i = 0; i < d * ng; i++) s[i] = (float)(rnd() % 10000 + 1) * 1e-5f;
    for (int i = 0; i < nbmax * ng; i++) xs[i] = (float)(rnd() % 10000 + 1) * 1e-5f;
    uint8_t *pk = aligned_alloc(64, (q8a_size(d, k, gs) + 63) / 64 * 64);
    // as the loader: one 16-row item at a time, into its place in the shared buffer (Q8A's 8-row groups)
    for (int rb = 0; rb < d / 16; rb++)
        q8a_pack_blocks(pk + (size_t)rb * ng * Q8X_BLOCK_STRIDE(gs), q + (size_t)rb * 16 * k,
                        s + (size_t)rb * 16 * ng, 1, k, gs);
    int fail = 0;
    for (int rb = 0; rb < d / 16; rb++) {
        float *out = malloc(sizeof(float) * d); // (the interface writes at the absolute row offsets)
        q8a_gemv_rows(out, x, xs, NULL, pk, k, gs, rb, rb + 1);
        for (int r = 0; r < 16; r++) {
            int row = 16 * rb + r;
            float ref = dot_ref(q + (size_t)row * k, s + (size_t)row * ng, x, xs, k, gs, 0);
            if (memcmp(&ref, out + row, 4)) {
                printf("FAIL gemv d=%d k=%d gs=%d row=%d (%a != %a)\n", d, k, gs, row, out[row], ref);
                fail = 1;
            }
        }
        free(out);
    }
    for (int nb = 1; nb <= nbmax; nb++) {
        float *out = malloc(sizeof(float) * nb * d), *ref = malloc(sizeof(float) * nb * d);
        memset(out, 0, sizeof(float) * nb * d);
        int ldx = k + 64; // the prefill's padded activation rows, and the engine's chunking
        int8_t *xp = calloc((size_t)nb * ldx, 1);
        float *xsp = calloc((size_t)nb * ldx / gs, sizeof(float));
        for (int b = 0; b < nb; b++) {
            memcpy(xp + (size_t)b * ldx, x + (size_t)b * k, k);
            memcpy(xsp + (size_t)b * ldx / gs, xs + (size_t)b * ng, sizeof(float) * ng);
        }
        int nbis[] = { nb, 4, 6, 64 };
        for (int ni = 0; ni < 4; ni++) {
            int nbi = nbis[ni], nch = (nb + nbi - 1) / nbi;
            for (int t = 0; t < (d + 31) / 32; t++)
                for (int ch = 0; ch < nch; ch++)
                    q8a_gemm_item(out, d, pk, d, t, ch, nbi, xp, xsp, ldx, nb, k, gs, NULL);
        }
        free(xp); free(xsp);
        for (int b = 0; b < nb; b++)
            for (int r = 0; r < d; r++) {
                float v = dot_ref(q + (size_t)r * k, s + (size_t)r * ng, x + (size_t)b * k, xs + (size_t)b * ng, k, gs, 1);
                if (memcmp(&v, out + b * d + r, 4)) {
                    printf("FAIL gemm d=%d k=%d gs=%d nb=%d row=%d (%a != %a)\n", d, k, gs, nb, r, out[b * d + r], v);
                    fail = 1;
                }
            }
        free(out); free(ref);
    }
    if (!fail) printf("ok   q8a gs=%d d=%d k=%d%s\n", gs, d, k, extreme ? " (-128)" : "");
    free(q); free(x); free(s); free(xs); free(pk);
    return fail;
}

static void bench(int k) {
    int d = 4096, nb = 64, ng = k / 32;
    int8_t *q = malloc((size_t)d * k), *x = malloc((size_t)nb * k);
    float *s = malloc(sizeof(float) * d * ng), *xs = malloc(sizeof(float) * nb * ng);
    for (int i = 0; i < d * k; i++) q[i] = (int8_t)(rnd() % 256 - 128);
    for (int i = 0; i < nb * k; i++) x[i] = (int8_t)(rnd() % 256 - 128);
    for (int i = 0; i < d * ng; i++) s[i] = (float)(rnd() % 10000 + 1) * 1e-5f;
    for (int i = 0; i < nb * ng; i++) xs[i] = (float)(rnd() % 10000 + 1) * 1e-5f;
    uint8_t *pk = aligned_alloc(64, (q8a_size(d, k, 32) + 63) / 64 * 64);
    float *out = malloc(sizeof(float) * nb * d);
    q8a_pack_blocks(pk, q, s, d / 16, k, 32);
    for (int mode = 0; mode < 2; mode++) {
        int reps = mode ? 1 : 5;
        double best = 1e9;
        for (int tr = 0; tr < 5; tr++) {
            double t0 = now();
            for (int r = 0; r < reps; r++)
                if (mode) q8a_gemm_item(out, d, pk, d, 0, 0, nb, x, xs, k, nb, k, 32, NULL);
                else q8a_gemv_rows(out, x, xs, NULL, pk, k, 32, 0, d / 16);
            double dt = (now() - t0) / reps;
            if (dt < best) best = dt;
        }
        double bytes = (double)d * k;
        printf("bench k=%d %s: %.1f GB/s, %.2f ns/weight\n", k, mode ? "gemm64" : "gemv", bytes / best / 1e9,
               best * 1e9 / bytes);
    }
    free(q); free(x); free(s); free(xs); free(pk); free(out);
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "-b")) { bench(argc > 2 ? atoi(argv[2]) : 4096); return 0; }
    int fail = 0;
    int ks32[] = { 32, 64, 512, 4096 }, ks64[] = { 64, 128, 512 };
    for (int d = 16; d <= 64; d += 16) {
        for (unsigned i = 0; i < sizeof(ks32) / sizeof(ks32[0]); i++) fail |= test(d, ks32[i], 32, 0);
        for (unsigned i = 0; i < sizeof(ks64) / sizeof(ks64[0]); i++) fail |= test(d, ks64[i], 64, 0);
        fail |= test(d, 512, 32, 1);
    }
    fail |= test(1024, 512, 32, 0);
    fail |= test(4096, 512, 32, 0);
    printf("%s\n", fail ? "FAIL" : "PASS");
    return fail != 0;
}
