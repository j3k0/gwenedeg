/* Standalone correctness + microbenchmark harness for Q3T (src/q3t_kern.h)
 * directly side-by-side against Q4T (src/q4t_kern.h) and q4e_kern.h (IQ4_XS, Q4_K).
 *
 * Build:
 *   AVX-512 VNNI: gcc -O3 -march=native -ffp-contract=off -fopenmp tests/kernels/q3t_bench.c -lm -o build/q3t_bench_avx512
 *   AVX2 + FMA:   gcc -O3 -mavx2 -mfma -mf16c -mno-avx512f -ffp-contract=off -fopenmp tests/kernels/q3t_bench.c -lm -o build/q3t_bench_avx2
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <omp.h>
#include <immintrin.h>

enum {
    GGML_F32 = 0, GGML_F16 = 1, GGML_Q4_0 = 2, GGML_Q4_1 = 3,
    GGML_Q5_0 = 6, GGML_Q5_1 = 7, GGML_Q8_0 = 8, GGML_I32 = 26, GGML_BF16 = 30
};
#define Q8_0_BLOCK 34

static inline float bf16_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

#include "../../src/kquants.h"
#include "../../src/iquants.h"
#include "../../src/q3t_kern.h"

static uint64_t rng_s = 0x9e3779b97f4a7c15ULL;
static void rng_seed(uint64_t s) { rng_s = s ? s : 1; }
static uint32_t rng_u32(void) {
    rng_s ^= rng_s << 13;
    rng_s ^= rng_s >> 7;
    rng_s ^= rng_s << 17;
    return (uint32_t)(rng_s >> 32);
}
static float rng_f32(float lo, float hi) {
    return lo + (hi - lo) * ((float)(rng_u32() & 0xffffu) / 65535.0f);
}
static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
static uint64_t fnv1a_f32(const float *p, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0; i < n * 4; i++) { h ^= b[i]; h *= 1099511628211ULL; }
    return h;
}

static uint8_t *alloc_q3t_random(int m, int k, const int8_t *lut) {
    size_t sz = q3t_tensor_bytes(m, k);
    uint8_t *buf = (uint8_t *)aligned_alloc(64, (sz + 63) & ~(size_t)63);
    q3t_init_header(buf, m, k, lut);
    uint16_t *d_f16 = (uint16_t *)malloc((size_t)(k / 32) * sizeof(uint16_t));
    uint8_t  *q3    = (uint8_t  *)malloc((size_t)k);
    for (int r = 0; r < m; r++) {
        for (int g = 0; g < k / 32; g++) d_f16[g] = q4t_f32_to_f16(rng_f32(0.005f, 0.08f));
        for (int c = 0; c < k; c++) q3[c] = (uint8_t)(rng_u32() & 7u);
        q3t_pack_row_q3(buf, r, k, d_f16, q3);
    }
    free(d_f16);
    free(q3);
    return buf;
}

static uint8_t *alloc_q4t_random(int m, int k) {
    size_t sz = q4t_tensor_bytes(m, k);
    uint8_t *buf = (uint8_t *)aligned_alloc(64, (sz + 63) & ~(size_t)63);
    q4t_init_header(buf, m, k, NULL);
    uint16_t *d_f16 = (uint16_t *)malloc((size_t)(k / 32) * sizeof(uint16_t));
    uint8_t  *q4    = (uint8_t  *)malloc((size_t)k);
    for (int r = 0; r < m; r++) {
        for (int g = 0; g < k / 32; g++) d_f16[g] = q4t_f32_to_f16(rng_f32(0.005f, 0.08f));
        for (int c = 0; c < k; c++) q4[c] = (uint8_t)(rng_u32() & 15u);
        q4t_pack_row_q4(buf, r, k, d_f16, q4);
    }
    free(d_f16);
    free(q4);
    return buf;
}

static int run_tests(void) {
    printf("=== Q3T Correctness & 0-ULP Bit-Exactness Suite [%s] ===\n", q4t_active_isa());
    int failures = 0;
    const int8_t custom_lut[8] = { -126, -82, -41, -11, 13, 44, 80, 125 };

    /* 1. Header validation tests */
    {
        uint8_t *buf = alloc_q3t_random(32, 128, custom_lut);
        int ok = q3t_header_ok(buf, 32, 128) && !q3t_header_ok(buf, 33, 128);
        Q3tHeader *H = (Q3tHeader *)buf;
        H->lut[0] = -128;
        if (q3t_header_ok(buf, 32, 128)) ok = 0;
        H->lut[0] = -126;
        H->reserved[5] = 1;
        if (q3t_header_ok(buf, 32, 128)) ok = 0;
        printf("  [1] Header validation & bounds: %s\n", ok ? "PASS" : "FAIL");
        if (!ok) failures++;
        free(buf);
    }

    /* 2. Pack/dequant roundtrip */
    {
        rng_seed(0x2222ULL);
        int m = 19, k = 128;
        size_t sz = q3t_tensor_bytes(m, k);
        uint8_t *buf = (uint8_t *)aligned_alloc(64, (sz + 63) & ~(size_t)63);
        q3t_init_header(buf, m, k, custom_lut);
        uint16_t d_f16[4];
        uint8_t q3[128];
        float got[128];
        int ok = 1;
        for (int r = 0; r < m; r++) {
            for (int g = 0; g < 4; g++) d_f16[g] = q4t_f32_to_f16(rng_f32(0.01f, 0.1f));
            for (int c = 0; c < k; c++) q3[c] = (uint8_t)(rng_u32() & 7u);
            q3t_pack_row_q3(buf, r, k, d_f16, q3);
            q3t_dequant_row(buf, r, k, got);
            for (int c = 0; c < k; c++) {
                float ref = (float)custom_lut[q3[c]] * q4t_f16_to_f32(d_f16[c / 32]);
                if (got[c] != ref) ok = 0;
            }
        }
        printf("  [2] Pack/dequant exact roundtrip: %s\n", ok ? "PASS" : "FAIL");
        if (!ok) failures++;
        free(buf);
    }

    /* 3. 0-ULP bit-exactness across shapes, all nb (1,2,3,4,5,6,7,8,9,12,16,64,120),
     *    and arbitrary row slices [i0, i1) */
    const int shapes[][2] = { {19, 128}, {64, 512}, {512, 2048} };
    const int batches[] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 64, 120 };
    uint64_t cross_isa_hash = 0;

    for (int si = 0; si < 3; si++) {
        int m = shapes[si][0], k = shapes[si][1];
        rng_seed(0x3333ULL + (uint64_t)si * 97ULL);
        uint8_t *wbuf = alloc_q3t_random(m, k, (si & 1) ? custom_lut : NULL);
        int max_nb = (si == 2) ? 120 : 64;
        float *x = (float *)malloc((size_t)max_nb * k * sizeof(float));
        for (size_t i = 0; i < (size_t)max_nb * k; i++) x[i] = rng_f32(-2.0f, 2.0f);

        float *out_nb1 = (float *)malloc((size_t)max_nb * m * sizeof(float));
        {
            Q4tAct A1;
            q4t_act_alloc(&A1, 1, k);
            for (int t = 0; t < max_nb; t++) {
                q4t_act_quantize(&A1, x + (size_t)t * k, k);
                q3t_matmul_range_lim(wbuf, &A1, out_nb1 + (size_t)t * m, m, 0, q3t_m_tiles(m), m);
            }
            q4t_act_free(&A1);
        }

        int shape_ok = 1;
        for (size_t bi = 0; bi < sizeof(batches) / sizeof(batches[0]); bi++) {
            int nb = batches[bi];
            if (nb > max_nb) continue;
            Q4tAct A;
            q4t_act_alloc(&A, nb, k);
            q4t_act_quantize(&A, x, k);

            float *out_simd   = (float *)malloc((size_t)nb * m * sizeof(float));
            float *out_scalar = (float *)malloc((size_t)nb * m * sizeof(float));
            q3t_matmul_range_lim(wbuf, &A, out_simd, m, 0, q3t_m_tiles(m), m);
            q3t_matmul_scalar_range_lim(wbuf, &A, out_scalar, m, 0, q3t_m_tiles(m), m);

            if (memcmp(out_simd, out_scalar, (size_t)nb * m * sizeof(float)) != 0) {
                printf("    FAIL: SIMD != scalar at [%d x %d] nb=%d\n", m, k, nb);
                shape_ok = 0;
            }
            if (memcmp(out_simd, out_nb1, (size_t)nb * m * sizeof(float)) != 0) {
                printf("    FAIL: nb=%d != nb=1 at [%d x %d]\n", nb, m, k);
                shape_ok = 0;
            }
            if (si == 1 && nb == 64) cross_isa_hash = fnv1a_f32(out_simd, (size_t)nb * m);

            /* Also test unaligned i0/i1 via q3t_matmul_rows_i0i1 */
            if (nb == 5 || nb == 1) {
                float *out_sub = (float *)calloc((size_t)nb * m, sizeof(float));
                int i0 = 3, i1 = m - 2;
                q3t_matmul_rows_i0i1(wbuf, k, A.qx, A.qx_stride, A.sx, A.ng_stride, A.sumx32,
                                     out_sub, m, nb, i0, i1);
                for (int t = 0; t < nb; t++) {
                    if (memcmp(out_sub + (size_t)t * m + i0, out_scalar + (size_t)t * m + i0,
                               (size_t)(i1 - i0) * sizeof(float)) != 0) {
                        printf("    FAIL: unaligned rows [%d,%d) nb=%d\n", i0, i1, nb);
                        shape_ok = 0;
                    }
                }
                free(out_sub);
            }
            free(out_simd);
            free(out_scalar);
            q4t_act_free(&A);
        }
        printf("  [3.%d] Shape [%4d x %4d] (%s LUT): %s\n",
               si + 1, m, k, (si & 1) ? "custom" : "default", shape_ok ? "PASS" : "FAIL");
        if (!shape_ok) failures++;
        free(wbuf);
        free(x);
        free(out_nb1);
    }
    printf("  Cross-ISA parity hash [64x512, nb=64]: 0x%016llx\n", (unsigned long long)cross_isa_hash);
    printf("Result: %s\n\n", failures == 0 ? "ALL PASS" : "FAILED");
    return failures;
}

static void run_bench(void) {
    printf("=== Q3T vs Q4T Microbenchmark [%s, %d threads] ===\n", q4t_active_isa(), omp_get_max_threads());
    /* Realistic Qwen4 MoE expert sweep: 64 cold experts x [512 x 2048] (~28 MB Q3T / 36 MB Q4T, > L3!) */
    const int n_exp = 64, m = 512, k = 2048;
    const int nbs[] = { 1, 5, 7, 16, 64 };
    size_t sz3 = (q3t_tensor_bytes(m, k) + 63) & ~(size_t)63;
    size_t sz4 = (q4t_tensor_bytes(m, k) + 63) & ~(size_t)63;
    uint8_t *w3 = (uint8_t *)aligned_alloc(64, sz3 * n_exp);
    uint8_t *w4 = (uint8_t *)aligned_alloc(64, sz4 * n_exp);
    rng_seed(0x7777ULL);
    for (int e = 0; e < n_exp; e++) {
        uint8_t *t3 = alloc_q3t_random(m, k, NULL);
        uint8_t *t4 = alloc_q4t_random(m, k);
        memcpy(w3 + e * sz3, t3, q3t_tensor_bytes(m, k));
        memcpy(w4 + e * sz4, t4, q4t_tensor_bytes(m, k));
        free(t3); free(t4);
    }
    float *x = (float *)malloc((size_t)64 * k * sizeof(float));
    float *out = (float *)malloc((size_t)64 * m * sizeof(float));
    for (size_t i = 0; i < (size_t)64 * k; i++) x[i] = rng_f32(-1.5f, 1.5f);

    printf("  64 cold MoE experts [512 x 2048] (Q3T=%.1f MB vs Q4T=%.1f MB):\n",
           (double)(sz3 * n_exp) / 1e6, (double)(sz4 * n_exp) / 1e6);
    printf("  %4s | %10s | %10s | %10s | %10s | %7s\n", "nb", "Q4T ms", "Q3T ms", "Q4T GOPS", "Q3T GOPS", "Speedup");
    printf("  -----+------------+------------+------------+------------+--------\n");

    for (size_t bi = 0; bi < sizeof(nbs) / sizeof(nbs[0]); bi++) {
        int nb = nbs[bi];
        Q4tAct A;
        q4t_act_alloc(&A, nb, k);
        q4t_act_quantize(&A, x, k);
        int iters = (nb == 1) ? 8 : (nb <= 7 ? 6 : 3);
        double flops = 2.0 * (double)n_exp * m * k * nb;

        double best4 = 1e9, best3 = 1e9;
        for (int it = 0; it < iters; it++) {
            double t0 = now_sec();
            #pragma omp parallel for schedule(static)
            for (int e = 0; e < n_exp; e++)
                q4t_matmul_range_lim(w4 + e * sz4, &A, out, m, 0, q4t_m_tiles(m), m);
            double dt = (now_sec() - t0) * 1e3;
            if (dt < best4) best4 = dt;
        }
        for (int it = 0; it < iters; it++) {
            double t0 = now_sec();
            #pragma omp parallel for schedule(static)
            for (int e = 0; e < n_exp; e++)
                q3t_matmul_range_lim(w3 + e * sz3, &A, out, m, 0, q3t_m_tiles(m), m);
            double dt = (now_sec() - t0) * 1e3;
            if (dt < best3) best3 = dt;
        }
        printf("  %4d | %10.2f | %10.2f | %10.1f | %10.1f | %6.2fx\n",
               nb, best4, best3, flops / (best4 * 1e6), flops / (best3 * 1e6), best4 / best3);
        q4t_act_free(&A);
    }
    free(w3); free(w4); free(x); free(out);
}

int main(int argc, char **argv) {
    int do_test = 1, do_bench = 1;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--test") == 0)  { do_test = 1; do_bench = 0; }
        if (strcmp(argv[i], "--bench") == 0) { do_test = 0; do_bench = 1; }
    }
    int fail = 0;
    if (do_test) fail = run_tests();
    if (do_bench) run_bench();
    return fail ? 1 : 0;
}
