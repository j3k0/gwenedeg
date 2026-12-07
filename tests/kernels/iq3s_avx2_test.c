// Comprehensive unit test and micro-benchmark of all AVX2 + F16C kernels (src/iquants.h, src/kquants.h, src/ink_kern.h):
//   - All 11 super-block i-quants (Q2_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ3_XXS_R, IQ3_S_R):
//     iq_rows == iq_dot and iqf_rows == iqf_dot (bit-identical)
//   - Both 64-value i-quants (IQ4_NL, Q2_0): iq_rows == iq64_dot (bit-identical)
//   - All 4 K-quants (Q3_K, Q4_K, Q5_K, Q6_K): kq_dot == q*p_dot and kqf_dot == kqf_dot_t (bit-identical)
//   - All 13 Inkling MoE formats (Q8_0, IQ4_NL, IQ4_XS, Q2_0, Q4_K, Q5_K, Q6_K, IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S)
//     + rq_dot16 + rq_dot16_bf16 (bit-identical)
// Build: make iq3s-avx2-test (compiled with -Ofast -march=znver2 so AVX2 is exercised even on AVX-512 hosts)
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { GGML_F32 = 0, GGML_Q8_0 = 8, GGML_BF16 = 30 };
#define Q8_0_BLOCK 34
static inline float bf16_f32(uint16_t h) { float f; uint32_t u = (uint32_t)h << 16; memcpy(&f, &u, 4); return f; }

#include "../../src/iquants.h"
#include "../../src/ink_kern.h"

#if !defined(GWENEDEG_IQ2) || !defined(GWENEDEG_KQ2)
#error "needs an AVX2 + F16C build without AVX-512 VNNI (e.g. -march=znver2)"
#endif

static inline int kq_type(int t) { return t == GGML_Q3_K || t == GGML_Q4_K || t == GGML_Q5_K || t == GGML_Q6_K; }
static inline const char *kq_name(int t) {
    return t == GGML_Q4_K ? "Q4_K" : t == GGML_Q5_K ? "Q5_K" : t == GGML_Q6_K ? "Q6_K" : "Q3_K";
}

static uint32_t rs = 12345;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }

static uint16_t rand_f16(void) {
    return (uint16_t)(((rnd() % 7) + 8) << 10 | (rnd() & 0x3ff) | (rnd() & 1) << 15);
}

static void rand_iq_blocks(int type, uint8_t *b, size_t nblk) {
    int base = iq_base(type), bb = iq_block_bytes(base);
    for (size_t i = 0; i < nblk * bb; i++) b[i] = (uint8_t)rnd();
    for (size_t i = 0; i < nblk; i++) {
        uint8_t *p = b + i * bb;
        uint16_t h0 = rand_f16(), h1 = rand_f16();
        if (base == GGML_Q2_K) { memcpy(p + 80, &h0, 2); memcpy(p + 82, &h1, 2); }
        else if (base == GGML_IQ1_M) {
            // top nibble of each u16 at p+48..55 carries fp16 d; force finite exponent
            uint16_t s[4]; memcpy(s, p + 48, 8);
            s[0] = (uint16_t)((s[0] & 0x0fff) | ((h0 & 0x000f) << 12));
            s[1] = (uint16_t)((s[1] & 0x0fff) | ((h0 & 0x00f0) << 8));
            s[2] = (uint16_t)((s[2] & 0x0fff) | ((h0 & 0x0f00) << 4));
            s[3] = (uint16_t)((s[3] & 0x0fff) | (h0 & 0xf000));
            memcpy(p + 48, s, 8);
        } else if (base == GGML_IQ4_NL) {
            memcpy(p, &h0, 2); memcpy(p + 18, &h1, 2);
        } else {
            memcpy(p, &h0, 2);
        }
    }
}

static void rand_kq_blocks(int type, uint8_t *b, size_t nblk) {
    int bb = kq_block_bytes(type);
    for (size_t i = 0; i < nblk * bb; i++) b[i] = (uint8_t)rnd();
    for (size_t i = 0; i < nblk; i++) {
        uint8_t *p = b + i * bb;
        uint16_t h0 = rand_f16(), h1 = rand_f16();
        if (type == GGML_Q4_K || type == GGML_Q5_K) { memcpy(p, &h0, 2); memcpy(p + 2, &h1, 2); }
        else if (type == GGML_Q6_K) memcpy(p + 208, &h0, 2);
        else memcpy(p + 108, &h0, 2); // Q3_K
    }
}

static void rand_act(int8_t *xq, float *xs, float *xf, int nb, int k, int allow_m128) {
    for (int i = 0; i < nb * k; i++) xq[i] = allow_m128 ? (int8_t)(rnd() % 256 - 128) : (int8_t)(rnd() % 255 - 127);
    for (int i = 0; i < nb * k / 32; i++) xs[i] = (float)(rnd() % 10000 + 1) * 1e-5f;
    if (xf) for (int b = 0; b < nb; b++) kq_act_prep(xf + (size_t)b * (k / 32), xq + (size_t)b * k, xs + (size_t)b * (k / 32), k);
}

static int test_iq_type(int type, int d, int k, const int *nbs, int nn) {
    int fail = 0, unit = iq_unit(type), nsb = k / unit;
    size_t nblk = (size_t)d * nsb;
    uint8_t *src = malloc(nblk * iq_block_bytes(iq_base(type)));
    uint8_t *kp = aligned_alloc(64, (iq_size(type, d, k) + 63) / 64 * 64);
    rand_iq_blocks(type, src, nblk);
    iq_pack_blocks(type, kp, src, d / KQ_ROWS, k);
    free(src);

    for (int j = 0; j < nn; j++) {
        int nb = nbs[j];
        int8_t *xq = malloc((size_t)nb * k);
        float *xs = malloc(sizeof(float) * nb * k / 32);
        float *y0 = malloc(sizeof(float) * nb * d), *y1 = malloc(sizeof(float) * nb * d);
        rand_act(xq, xs, NULL, nb, k, j & 1);

        iq_rows(type, y0, d, xq, k, xs, NULL, nb, kp, k, 0, d / KQ_ROWS);
        for (int rb = 0; rb < d / KQ_ROWS; rb++)
            for (int b = 0; b < nb; b += KQ_NC) {
                int nc = nb - b < KQ_NC ? nb - b : KQ_NC;
                const uint8_t *wb = kp + (size_t)rb * nsb * iq_sb_bytes(type);
                if (iq_is64(type)) iq64_dot(type, y1 + (size_t)b * d + rb * KQ_ROWS, d, wb, k, nc, xq + (size_t)b * k, k, xs + (size_t)b * k / 32, k / 32);
                else iq_dot(type, y1 + (size_t)b * d + rb * KQ_ROWS, d, wb, k, nc, xq + (size_t)b * k, k, xs + (size_t)b * k / 32, k / 32);
            }
        if (memcmp(y0, y1, sizeof(float) * nb * d)) {
            printf("FAIL iq_rows %-9s d=%d k=%d nb=%d\n", iq_name(type), d, k, nb);
            fail = 1;
        }
        if (!iq_is64(type)) {
            iqf_rows(type, y0, d, xq, k, xs, NULL, nb, kp, k, 0, d / KQ_ROWS);
            for (int rb = 0; rb < d / KQ_ROWS; rb++)
                for (int b = 0; b < nb; b += KQ_NC)
                    iqf_dot(type, y1 + (size_t)b * d + rb * KQ_ROWS, d,
                            kp + (size_t)rb * nsb * iq_sb_bytes(type), k,
                            nb - b < KQ_NC ? nb - b : KQ_NC, xq + (size_t)b * k, k, xs + (size_t)b * k / 32, k / 32);
            if (memcmp(y0, y1, sizeof(float) * nb * d)) {
                printf("FAIL iqf_rows %-9s d=%d k=%d nb=%d\n", iq_name(type), d, k, nb);
                fail = 1;
            }
        }
        free(xq); free(xs); free(y0); free(y1);
    }
    if (!fail) printf("ok   iq  %-9s d %3d k %4d\n", iq_name(type), d, k);
    free(kp);
    return fail;
}

KQ_EXACT static __attribute__((noinline)) void kqf_dot_ref(int type, float *out, size_t ldo, const uint8_t *wb, int k, int nc,
                                                           const int8_t *xq, size_t ldx, const float *xs, size_t ldxs) {
    if (type == GGML_Q4_K) kqf_dot_t(GGML_Q4_K, out, ldo, wb, k, nc, xq, ldx, xs, ldxs);
    else if (type == GGML_Q5_K) kqf_dot_t(GGML_Q5_K, out, ldo, wb, k, nc, xq, ldx, xs, ldxs);
    else if (type == GGML_Q6_K) kqf_dot_t(GGML_Q6_K, out, ldo, wb, k, nc, xq, ldx, xs, ldxs);
    else kqf_dot_t(GGML_Q3_K, out, ldo, wb, k, nc, xq, ldx, xs, ldxs);
}

static int test_kq_type(int type, int d, int k) {
    int fail = 0, nsb = k / QK_K, nbs[] = { 1, 3, KQ_NC };
    size_t nblk = (size_t)d * nsb;
    uint8_t *src = malloc(nblk * kq_block_bytes(type));
    uint8_t *kp = aligned_alloc(64, (kq_size(type, d, k) + 63) / 64 * 64);
    rand_kq_blocks(type, src, nblk);
    kq_pack_blocks(type, kp, src, d / KQ_ROWS, k);
    free(src);

    for (int j = 0; j < 3; j++) {
        int nb = nbs[j];
        int8_t *xq = malloc((size_t)nb * k);
        float *xs = malloc(sizeof(float) * nb * k / 32), *xf = malloc(sizeof(float) * nb * k / 32);
        float *y0 = malloc(sizeof(float) * nb * d), *y1 = malloc(sizeof(float) * nb * d);
        rand_act(xq, xs, xf, nb, k, j & 1);
        for (int rb = 0; rb < d / KQ_ROWS; rb++) {
            const uint8_t *wb = kp + (size_t)rb * nsb * kq_sb_bytes(type);
            kq_dot(type, y0 + rb * KQ_ROWS, d, wb, k, nb, xq, k, xs, k / 32, xf, k / 32);
            if (type == GGML_Q4_K) q4p_dot(y1 + rb * KQ_ROWS, d, wb, k, nb, xq, k, xs, k / 32, xf, k / 32);
            else if (type == GGML_Q5_K) q5p_dot(y1 + rb * KQ_ROWS, d, wb, k, nb, xq, k, xs, k / 32, xf, k / 32);
            else if (type == GGML_Q6_K) q6p_dot(y1 + rb * KQ_ROWS, d, wb, k, nb, xq, k, xs, k / 32);
            else q3p_dot(y1 + rb * KQ_ROWS, d, wb, k, nb, xq, k, xs, k / 32);
        }
        if (memcmp(y0, y1, sizeof(float) * nb * d)) {
            printf("FAIL kq_dot %-6s d=%d k=%d nb=%d\n", kq_name(type), d, k, nb);
            fail = 1;
        }
        for (int rb = 0; rb < d / KQ_ROWS; rb++) {
            const uint8_t *wb = kp + (size_t)rb * nsb * kq_sb_bytes(type);
            kqf_dot(type, y0 + rb * KQ_ROWS, d, wb, k, nb, xq, k, xs, k / 32);
            kqf_dot_ref(type, y1 + rb * KQ_ROWS, d, wb, k, nb, xq, k, xs, k / 32);
        }
        if (memcmp(y0, y1, sizeof(float) * nb * d)) {
            printf("FAIL kqf_dot %-6s d=%d k=%d nb=%d\n", kq_name(type), d, k, nb);
            fail = 1;
        }
        free(xq); free(xs); free(xf); free(y0); free(y1);
    }
    {   // kq2_rows (the GEMM's entry, per-32 activations): rows wider than k (ldx > k, as the prefill's xq_b rows), their
        // sums xf k / 32 apart (act_prep_row), nb past KQ2_NCW; == the reference one activation row at a time
        int nb = KQ2_NCW + 5, ldx = k + 64;
        int8_t *xq = malloc((size_t)nb * k), *xqp = calloc((size_t)nb * ldx, 1);
        float *xs = malloc(sizeof(float) * nb * k / 32), *xsp = calloc((size_t)nb * ldx / 32, sizeof(float));
        float *xf = malloc(sizeof(float) * nb * k / 32);
        float *y0 = malloc(sizeof(float) * nb * d), *y1 = malloc(sizeof(float) * nb * d);
        rand_act(xq, xs, xf, nb, k, 1);
        for (int b = 0; b < nb; b++) {
            memcpy(xqp + (size_t)b * ldx, xq + (size_t)b * k, k);
            memcpy(xsp + (size_t)b * ldx / 32, xs + (size_t)b * k / 32, sizeof(float) * k / 32);
        }
        kq2_rows(type, y0, d, xqp, ldx, xsp, xf, nb, kp, k, 0, d / KQ_ROWS);
        for (int rb = 0; rb < d / KQ_ROWS; rb++) {
            const uint8_t *wb = kp + (size_t)rb * nsb * kq_sb_bytes(type);
            for (int b = 0; b < nb; b++) {
                float *o = y1 + (size_t)b * d + rb * KQ_ROWS;
                const int8_t *x = xq + (size_t)b * k;
                const float *s = xs + (size_t)b * k / 32, *f = xf + (size_t)b * k / 32;
                if (type == GGML_Q4_K) q4p_dot(o, d, wb, k, 1, x, k, s, k / 32, f, k / 32);
                else if (type == GGML_Q5_K) q5p_dot(o, d, wb, k, 1, x, k, s, k / 32, f, k / 32);
                else if (type == GGML_Q6_K) q6p_dot(o, d, wb, k, 1, x, k, s, k / 32);
                else q3p_dot(o, d, wb, k, 1, x, k, s, k / 32);
            }
        }
        if (memcmp(y0, y1, sizeof(float) * nb * d)) {
            printf("FAIL kq2_rows %-6s d=%d k=%d nb=%d ldx=%d\n", kq_name(type), d, k, nb, ldx);
            fail = 1;
        }
        free(xq); free(xqp); free(xs); free(xsp); free(xf); free(y0); free(y1);
    }
    if (!fail) printf("ok   kq  %-9s d %3d k %4d\n", kq_name(type), d, k);
    free(kp);
    return fail;
}

static int test_ink_type(int type, const char *name, int d, int k) {
    int fail = 0;
    size_t rb;
    if (type == GGML_Q8_0) rb = (size_t)(k / 32) * Q8_0_BLOCK;
    else if (kq_type(type)) rb = (size_t)(k / QK_K) * kq_block_bytes(type);
    else if (type == GGML_IQ4_NL) rb = (size_t)(k / 32) * 18;
    else if (type == GGML_Q2_0) rb = (size_t)(k / 64) * 18;
    else rb = (size_t)(k / QK_K) * iq_block_bytes(type);

    uint8_t *wb = malloc((size_t)d * rb);
    if (type == GGML_Q8_0) {
        for (size_t i = 0; i < (size_t)d * rb; i++) wb[i] = (uint8_t)rnd();
        for (int i = 0; i < d; i++)
            for (int g = 0; g < k / 32; g++) { uint16_t h = rand_f16(); memcpy(wb + (size_t)i * rb + g * Q8_0_BLOCK, &h, 2); }
    } else if (kq_type(type)) {
        rand_kq_blocks(type, wb, (size_t)d * (k / QK_K));
    } else {
        rand_iq_blocks(type, wb, (size_t)d * (k / iq_unit(type)));
    }

    float *x = malloc(sizeof(float) * 4 * k);
    for (int i = 0; i < 4 * k; i++) x[i] = ((float)(int)(rnd() % 2001) - 1000.0f) * 1e-3f;

    float *dq_ref = malloc(sizeof(float) * d * k), *dq_avx = malloc(sizeof(float) * d * k);
    for (int i = 0; i < d; i++) {
        const uint8_t *row = wb + (size_t)i * rb;
        float *o = dq_ref + (size_t)i * k;
        if (type == GGML_Q8_0) {
            for (int g = 0; g < k / 32; g++) {
                float sc = fp16_to_f32(kq_u16(row + g * Q8_0_BLOCK));
                const int8_t *q = (const int8_t *)(row + g * Q8_0_BLOCK + 2);
                for (int j = 0; j < 32; j++) o[32 * g + j] = (float)q[j] * sc;
            }
        } else if (kq_type(type)) kq_dequant_row(type, row, k, o);
        else iq_dequant_row(type, row, k, o);
    }

    void *g1 = NULL, *g4 = NULL, *w = NULL;
    if (!inkk_fns(type, &g1, &g4, &w) || !g1 || !g4 || !w) {
        printf("FAIL inkk_fns(%s) returned 0\n", name);
        fail = 1;
    } else {
        ((InkWidenFn)w)(wb, rb, k, 0, d, dq_avx);
        if (memcmp(dq_ref, dq_avx, sizeof(float) * d * k)) {
            printf("FAIL inkk_dq_%s\n", name);
            fail = 1;
        }
        float *o1_ref = malloc(sizeof(float) * d), *o1_avx = malloc(sizeof(float) * d);
        for (int i = 0; i < d; i++) o1_ref[i] = rq_dot16_gen(dq_ref + (size_t)i * k, x, k);
        ((InkGemvFn)g1)(wb, rb, k, x, k, o1_avx, d, 0, d);
        if (memcmp(o1_ref, o1_avx, sizeof(float) * d)) {
            printf("FAIL inkk_gemv_%s_1\n", name);
            fail = 1;
        }
        float *o4_ref = malloc(sizeof(float) * 4 * d), *o4_avx = malloc(sizeof(float) * 4 * d);
        for (int t = 0; t < 4; t++)
            for (int i = 0; i < d; i++) o4_ref[t * d + i] = rq_dot16_gen(dq_ref + (size_t)i * k, x + t * k, k);
        ((InkGemvFn)g4)(wb, rb, k, x, k, o4_avx, d, 0, d);
        if (memcmp(o4_ref, o4_avx, sizeof(float) * 4 * d)) {
            printf("FAIL inkk_gemv_%s_4\n", name);
            fail = 1;
        }
        free(o1_ref); free(o1_avx); free(o4_ref); free(o4_avx);
    }
    if (!fail) printf("ok   ink %-9s d %3d k %4d\n", name, d, k);
    free(wb); free(x); free(dq_ref); free(dq_avx);
    return fail;
}

static int test_rq_dot16(void) {
    int n = 1024, fail = 0;
    float *a = malloc(sizeof(float) * n), *x = malloc(sizeof(float) * n), *bf = malloc(sizeof(float) * n);
    uint16_t *b16 = malloc(sizeof(uint16_t) * n);
    for (int i = 0; i < n; i++) {
        a[i] = ((float)(int)(rnd() % 2001) - 1000.0f) * 1e-3f;
        x[i] = ((float)(int)(rnd() % 2001) - 1000.0f) * 1e-3f;
        uint32_t u; memcpy(&u, &a[i], 4);
        b16[i] = (uint16_t)(u >> 16);
        bf[i] = bf16_f32(b16[i]);
    }
    float r0 = rq_dot16_gen(a, x, n), r1 = rq_dot16(a, x, n);
    if (memcmp(&r0, &r1, 4)) { printf("FAIL rq_dot16\n"); fail = 1; }
    float b0 = rq_dot16_gen(bf, x, n), b1 = rq_dot16_bf16(b16, x, n);
    if (memcmp(&b0, &b1, 4)) { printf("FAIL rq_dot16_bf16\n"); fail = 1; }
    if (!fail) printf("ok   rq_dot16 + rq_dot16_bf16\n");
    free(a); free(x); free(bf); free(b16);
    return fail;
}

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

static void bench_one_iq(int type, int d, int k) {
    int unit = iq_unit(type), nsb = k / unit;
    size_t nblk = (size_t)d * nsb;
    uint8_t *src = malloc(nblk * iq_block_bytes(iq_base(type)));
    uint8_t *kp = aligned_alloc(64, (iq_size(type, d, k) + 63) / 64 * 64);
    rand_iq_blocks(type, src, nblk);
    iq_pack_blocks(type, kp, src, d / KQ_ROWS, k);
    free(src);
    int8_t *xq = malloc((size_t)k); float *xs = malloc(sizeof(float) * k / 32), *y = malloc(sizeof(float) * d);
    rand_act(xq, xs, NULL, 1, k, 0);
    double b[2] = { 1e9, 1e9 };
    for (int tr = 0; tr < 3; tr++) {
        for (int m = 0; m < 2; m++) {
            int reps = 0; double t0 = now(), t;
            do {
                if (m == 0) {
                    for (int rb = 0; rb < d / KQ_ROWS; rb++) {
                        const uint8_t *wb = kp + (size_t)rb * nsb * iq_sb_bytes(type);
                        if (iq_is64(type)) iq64_dot(type, y + rb * KQ_ROWS, d, wb, k, 1, xq, k, xs, k / 32);
                        else iq_dot(type, y + rb * KQ_ROWS, d, wb, k, 1, xq, k, xs, k / 32);
                    }
                } else iq_rows(type, y, d, xq, k, xs, NULL, 1, kp, k, 0, d / KQ_ROWS);
                reps++; t = now() - t0;
            } while (t < 0.05);
            double nsw = 1e9 * t / ((double)reps * d * k);
            if (nsw < b[m]) b[m] = nsw;
        }
    }
    printf("  %-9s  generic %6.3f ns/w -> AVX2 %6.3f ns/w (%5.1fx)\n", iq_name(type), b[0], b[1], b[0] / b[1]);
    free(kp); free(xq); free(xs); free(y);
}

static void bench(void) {
    printf("1-thread decode GEMV (nb=1, 1024 x 5120):\n");
    int types[] = { GGML_IQ3_S, GGML_IQ3_S_R, GGML_IQ4_XS, GGML_IQ3_XXS, GGML_IQ3_XXS_R, GGML_IQ2_S, GGML_Q2_K, GGML_IQ4_NL, GGML_Q2_0 };
    for (size_t i = 0; i < sizeof(types) / sizeof(types[0]); i++) bench_one_iq(types[i], 1024, 5120);
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "-b")) { bench(); return 0; }
    int fail = 0;
    int nbs[] = { 1, 3, 8, 9, 32, 33 };
    int iq_types[] = { GGML_Q2_K, GGML_IQ2_XXS, GGML_IQ2_XS, GGML_IQ2_S, GGML_IQ3_XXS, GGML_IQ3_S,
                       GGML_IQ1_S, GGML_IQ1_M, GGML_IQ4_XS, GGML_IQ3_XXS_R, GGML_IQ3_S_R };
    for (size_t i = 0; i < sizeof(iq_types) / sizeof(iq_types[0]); i++)
        fail |= test_iq_type(iq_types[i], 48, 512, nbs, 6);
    fail |= test_iq_type(GGML_IQ4_NL, 48, 1152, nbs, 6);
    fail |= test_iq_type(GGML_Q2_0, 48, 1152, nbs, 6);

    int kq_types[] = { GGML_Q3_K, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K };
    for (size_t i = 0; i < sizeof(kq_types) / sizeof(kq_types[0]); i++)
        fail |= test_kq_type(kq_types[i], 48, 512);

    struct { int t; const char *n; int k; } ink_cases[] = {
        { GGML_Q8_0, "q8_0", 512 }, { GGML_IQ4_NL, "iq4_nl", 1152 }, { GGML_IQ4_XS, "iq4_xs", 512 },
        { GGML_Q2_0, "q2_0", 1152 }, { GGML_Q4_K, "q4_k", 512 }, { GGML_Q5_K, "q5_k", 512 },
        { GGML_Q6_K, "q6_k", 512 }, { GGML_IQ1_S, "iq1_s", 512 }, { GGML_IQ2_XXS, "iq2_xxs", 512 },
        { GGML_IQ2_XS, "iq2_xs", 512 }, { GGML_IQ2_S, "iq2_s", 512 }, { GGML_IQ3_XXS, "iq3_xxs", 512 },
        { GGML_IQ3_S, "iq3_s", 512 },
    };
    for (size_t i = 0; i < sizeof(ink_cases) / sizeof(ink_cases[0]); i++)
        fail |= test_ink_type(ink_cases[i].t, ink_cases[i].n, 16, ink_cases[i].k);
    fail |= test_rq_dot16();

    printf(fail ? "FAIL\n" : "PASS\n");
    return fail;
}
