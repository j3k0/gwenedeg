/* Standalone correctness + microbenchmark harness for Q4T (src/q4t_kern.h)
 * directly side-by-side against src/q4e_kern.h (IQ4_XS, IQ3_XXS, Q4_K, Q8_0).
 *
 * Build:
 *   AVX-512 VNNI: gcc -O3 -march=native -ffp-contract=off -fopenmp tests/kernels/q4t_bench.c -lm -o build/q4t_bench_avx512
 *   AVX2 + FMA:   gcc -O3 -mavx2 -mfma -mf16c -mno-avx512f -ffp-contract=off -fopenmp tests/kernels/q4t_bench.c -lm -o build/q4t_bench_avx2
 *
 * Usage:
 *   ./q4t_bench           # run correctness tests + full benchmark suite
 *   ./q4t_bench --test    # correctness tests only
 *   ./q4t_bench --bench   # benchmark suite only
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <omp.h>
#include <immintrin.h>

/* Minimal definitions matching internal.h so we can include kquants.h, iquants.h, q4e_kern.h standalone */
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
#include "../../src/q4e_kern.h"
#include "../../src/q4t_kern.h"

/* ---- Deterministic PRNG ---- */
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
    for (size_t i = 0; i < n * 4; i++) {
        h ^= b[i];
        h *= 1099511628211ULL;
    }
    return h;
}

/* ---- Helpers for baseline q4e formats ---- */
static size_t q4e_row_bytes(int type, int k) {
    switch (type) {
    case GGML_Q8_0:    return (size_t)(k / 32) * 34;
    case GGML_IQ4_NL:  return (size_t)(k / 32) * 18;
    case GGML_Q4_K:    return (size_t)(k / 256) * 144;
    case GGML_IQ4_XS:  return (size_t)(k / 256) * 136;
    case GGML_IQ3_XXS: return (size_t)(k / 256) * 98;
    default: return 0;
    }
}

static void fill_q4e_matrix(int type, uint8_t *wb, int m, int k) {
    size_t rb = q4e_row_bytes(type, k);
    for (int r = 0; r < m; r++) {
        uint8_t *row = wb + (size_t)r * rb;
        for (size_t i = 0; i < rb; i++) row[i] = (uint8_t)(rng_u32() & 0xffu);
        if (type == GGML_Q8_0 || type == GGML_IQ4_NL) {
            size_t bsz = rb / (size_t)(k / 32);
            for (int g = 0; g < k / 32; g++) {
                uint16_t d = q4t_f32_to_f16(rng_f32(0.01f, 0.12f));
                memcpy(row + (size_t)g * bsz, &d, 2);
            }
        } else {
            size_t bsz = rb / (size_t)(k / 256);
            for (int s = 0; s < k / 256; s++) {
                uint8_t *sb = row + (size_t)s * bsz;
                uint16_t d = q4t_f32_to_f16(rng_f32(0.01f, 0.12f));
                memcpy(sb, &d, 2);
                if (type == GGML_Q4_K) {
                    uint16_t dmin = q4t_f32_to_f16(rng_f32(0.01f, 0.08f));
                    memcpy(sb + 2, &dmin, 2);
                }
            }
        }
    }
}

static uint8_t *alloc_q4t_random(int m, int k, const int8_t *lut) {
    size_t sz = q4t_tensor_bytes(m, k);
    uint8_t *buf = (uint8_t *)aligned_alloc(64, (sz + 63) & ~(size_t)63);
    q4t_init_header(buf, m, k, lut);
    uint16_t *d_f16 = (uint16_t *)malloc((size_t)(k / 32) * sizeof(uint16_t));
    uint8_t  *q4    = (uint8_t  *)malloc((size_t)k);
    for (int r = 0; r < m; r++) {
        for (int g = 0; g < k / 32; g++) d_f16[g] = q4t_f32_to_f16(rng_f32(0.005f, 0.08f));
        for (int c = 0; c < k; c++) q4[c] = (uint8_t)(rng_u32() & 0x0fu);
        q4t_pack_row_q4(buf, r, k, d_f16, q4);
    }
    free(d_f16);
    free(q4);
    return buf;
}

/* Parallel Q4T matmul driver */
static void run_q4t_omp(const uint8_t *wbuf, const float *x, int ldx,
                        Q4tAct *A, float *out, int ldo, int m, int nb) {
    int mt_n = q4t_m_tiles(m);
    if (nb < 8) {
        for (int t = 0; t < nb; t++) {
            q4t_quant_row(x + (size_t)t * ldx, A->k,
                          A->qx + (size_t)t * A->qx_stride,
                          A->sx + (size_t)t * A->ng_stride,
                          A->sumx32 + (size_t)t * A->ng_stride);
        }
        #pragma omp parallel for schedule(static)
        for (int mt = 0; mt < mt_n; mt++) {
            q4t_matmul_range(wbuf, A, out, ldo, mt, mt + 1);
        }
        return;
    }
    #pragma omp parallel
    {
        #pragma omp for schedule(static)
        for (int t = 0; t < nb; t++) {
            q4t_quant_row(x + (size_t)t * ldx, A->k,
                          A->qx + (size_t)t * A->qx_stride,
                          A->sx + (size_t)t * A->ng_stride,
                          A->sumx32 + (size_t)t * A->ng_stride);
        }
        #pragma omp for schedule(static)
        for (int mt = 0; mt < mt_n; mt++) {
            q4t_matmul_range(wbuf, A, out, ldo, mt, mt + 1);
        }
    }
}

/* Parallel q4e_kern.h driver (matches q4e.h row-parallel dispatch) */
static void run_q4e_omp(int type, const uint8_t *wb, size_t rb, int m, int k,
                        const float *x, int ldx, float *out, int ldo, int nb) {
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();
        int i0 = (m * tid) / nth;
        int i1 = (m * (tid + 1)) / nth;
        Q4E_QINV();
        if (i0 < i1) {
            q4e_k_dispatch(type, wb, rb, k, x, ldx, out, ldo, nb, i0, i1);
        }
    }
}

/* ============================================================================
 * Correctness Verification Suite
 * ============================================================================ */
static int run_correctness_tests(void) {
    printf("=== Q4T Correctness & Bit-Exactness Suite [%s] ===\n", q4t_active_isa());
    int failures = 0;

    /* Custom asymmetric LUT in [-127, 127] (tests general per-tensor codebook) */
    const int8_t custom_lut[16] = {
        -127, -99, -76, -58, -42, -29, -17, -6,
           0,   8,  19,  33,  50,  71,  96, 127
    };

    /* 1. Test activation quantization bit-exactness (SIMD vs scalar) */
    {
        rng_seed(0x1111ULL);
        int k = 2048;
        float *x = (float *)malloc((size_t)k * sizeof(float));
        for (int i = 0; i < k; i++) x[i] = rng_f32(-3.5f, 3.5f);
        int8_t  qx_s[2048], qx_v[2048];
        float   sx_s[64],   sx_v[64];
        int32_t s3_s[64],   s3_v[64];
        q4t_quant_row_scalar(x, k, qx_s, sx_s, s3_s);
        q4t_quant_row(x, k, qx_v, sx_v, s3_v);
        int ok = (memcmp(qx_s, qx_v, 2048) == 0 &&
                  memcmp(sx_s, sx_v, 64 * sizeof(float)) == 0 &&
                  memcmp(s3_s, s3_v, 64 * sizeof(int32_t)) == 0);
        printf("  [1] Activation quant SIMD == scalar (bit-exact): %s\n", ok ? "PASS" : "FAIL");
        if (!ok) failures++;
        free(x);
    }

    /* 2. Test lossless IQ4_NL -> Q4T conversion (0.0f max diff!) */
    {
        rng_seed(0x2222ULL);
        int m = 32, k = 256;
        size_t rb = q4e_row_bytes(GGML_IQ4_NL, k);
        uint8_t *iq4nl = (uint8_t *)malloc((size_t)m * rb);
        fill_q4e_matrix(GGML_IQ4_NL, iq4nl, m, k);

        size_t q4t_sz = q4t_tensor_bytes(m, k);
        uint8_t *q4t = (uint8_t *)aligned_alloc(64, (q4t_sz + 63) & ~(size_t)63);
        q4t_init_header(q4t, m, k, NULL);
        for (int r = 0; r < m; r++)
            q4t_pack_row_from_iq4_nl(q4t, r, k, iq4nl + (size_t)r * rb);

        float ref[256], got[256];
        float max_diff = 0.0f;
        for (int r = 0; r < m; r++) {
            iq_dequant_row(GGML_IQ4_NL, iq4nl + (size_t)r * rb, k, ref);
            q4t_dequant_row(q4t, r, k, got);
            for (int c = 0; c < k; c++) {
                float d = fabsf(ref[c] - got[c]);
                if (d > max_diff) max_diff = d;
            }
        }
        int ok = (max_diff == 0.0f);
        printf("  [2] Lossless IQ4_NL -> Q4T dequant (max_diff=%.1e): %s\n", max_diff, ok ? "PASS" : "FAIL");
        if (!ok) failures++;
        free(iq4nl);
        free(q4t);
    }

    /* 3. Bit-exactness: SIMD vs Scalar across shapes and batch sizes (nb = 1..512),
     *    AND cross-batch bit-exactness (nb=1 token t == nb=N token t),
     *    AND numerical accuracy vs FP32 reference! */
    const int shapes[][2] = { {19, 128}, {64, 512}, {256, 2048} };
    const int batches[] = { 1, 2, 3, 4, 7, 12, 16, 25, 64, 512 };
    int n_shapes = (int)(sizeof(shapes) / sizeof(shapes[0]));
    int n_batches = (int)(sizeof(batches) / sizeof(batches[0]));
    uint64_t cross_isa_hash = 0;

    for (int si = 0; si < n_shapes; si++) {
        int m = shapes[si][0], k = shapes[si][1];
        rng_seed(0x3333ULL + (uint64_t)si * 97ULL);
        uint8_t *wbuf = alloc_q4t_random(m, k, (si & 1) ? custom_lut : NULL);

        int max_nb = (si == 2) ? 512 : 64;
        float *x = (float *)malloc((size_t)max_nb * k * sizeof(float));
        for (size_t i = 0; i < (size_t)max_nb * k; i++) x[i] = rng_f32(-2.0f, 2.0f);

        /* Compute nb=1 reference for every token 0..63 via scalar */
        float *out_nb1 = (float *)malloc((size_t)max_nb * m * sizeof(float));
        {
            Q4tAct A1;
            q4t_act_alloc(&A1, 1, k);
            int check_t = max_nb < 64 ? max_nb : 64;
            for (int t = 0; t < check_t; t++) {
                q4t_act_quantize(&A1, x + (size_t)t * k, k);
                q4t_matmul_range(wbuf, &A1, out_nb1 + (size_t)t * m, m, 0, q4t_m_tiles(m));
            }
            q4t_act_free(&A1);
        }

        int shape_ok = 1;
        double worst_rel = 0.0;
        for (int bi = 0; bi < n_batches; bi++) {
            int nb = batches[bi];
            if (nb > max_nb) continue;

            Q4tAct A;
            q4t_act_alloc(&A, nb, k);
            q4t_act_quantize(&A, x, k);

            float *out_simd   = (float *)malloc((size_t)nb * m * sizeof(float));
            float *out_scalar = (float *)malloc((size_t)nb * m * sizeof(float));
            q4t_matmul_range(wbuf, &A, out_simd, m, 0, q4t_m_tiles(m));
            q4t_matmul_scalar_range(wbuf, &A, out_scalar, m, 0, q4t_m_tiles(m));

            if (memcmp(out_simd, out_scalar, (size_t)nb * m * sizeof(float)) != 0) {
                printf("    FAIL: SIMD != scalar at [%d x %d] nb=%d\n", m, k, nb);
                shape_ok = 0;
            }
            int check_t = nb < 64 ? nb : 64;
            if (memcmp(out_simd, out_nb1, (size_t)check_t * m * sizeof(float)) != 0) {
                printf("    FAIL: nb=%d != nb=1 (batch invariance) at [%d x %d]\n", nb, m, k);
                shape_ok = 0;
            }
            if (si == 1 && nb == 64) {
                cross_isa_hash = fnv1a_f32(out_simd, (size_t)nb * m);
            }

            /* Check numerical accuracy vs FP32 dequant dot on first 4 tokens */
            if (bi == 0 || nb == 16) {
                float *wrow = (float *)malloc((size_t)k * sizeof(float));
                double sq_err = 0.0, sq_ref = 0.0;
                int tn = nb < 4 ? nb : 4;
                for (int r = 0; r < m; r++) {
                    q4t_dequant_row(wbuf, r, k, wrow);
                    for (int t = 0; t < tn; t++) {
                        double dot = 0.0;
                        const float *xt = x + (size_t)t * k;
                        for (int c = 0; c < k; c++) dot += (double)wrow[c] * (double)xt[c];
                        double diff = (double)out_simd[(size_t)t * m + r] - dot;
                        sq_err += diff * diff;
                        sq_ref += dot * dot;
                    }
                }
                double rel = sqrt(sq_err / (sq_ref + 1e-30));
                if (rel > worst_rel) worst_rel = rel;
                free(wrow);
            }

            free(out_simd);
            free(out_scalar);
            q4t_act_free(&A);
        }

        if (worst_rel > 0.015) shape_ok = 0;
        printf("  [3.%d] Shape [%4d x %4d] (%s LUT): bit-exact all nb & ISA, FP32 rel_rmse=%.5f: %s\n",
               si + 1, m, k, (si & 1) ? "custom" : "IQ4_NL", worst_rel, shape_ok ? "PASS" : "FAIL");
        if (!shape_ok) failures++;
        free(out_nb1);
        free(x);
        free(wbuf);
    }

    printf("  [4] Cross-ISA fingerprint ([64x512], nb=64, FNV1a-64): 0x%016llx\n",
           (unsigned long long)cross_isa_hash);
    printf("=== Correctness result: %s (%d failures) ===\n\n",
           failures == 0 ? "ALL PASS" : "FAILED", failures);
    return failures;
}

/* ============================================================================
 * Microbenchmark Suite: Q4T vs IQ4_XS vs IQ3_XXS vs Q4_K vs Q8_0
 * ============================================================================ */
typedef struct {
    const char *name;
    int type; /* -1 for Q4T, else GGML_* */
    double bpw;
} BenchFmt;

static void run_benchmarks(void) {
    const BenchFmt fmts[] = {
        { "Q4T",     -1,            4.50 },
        { "IQ4_XS",  GGML_IQ4_XS,   4.25 },
        { "IQ3_XXS", GGML_IQ3_XXS,  3.0625 },
        { "Q4_K",    GGML_Q4_K,     4.50 },
        { "Q8_0",    GGML_Q8_0,     8.50 },
    };
    const int n_fmts = (int)(sizeof(fmts) / sizeof(fmts[0]));

    const int shapes[][2] = {
        {  2048, 2048 },
        {   512, 2048 },
        {  2048,  512 },
        { 12288, 2048 },
    };
    const int n_shapes = (int)(sizeof(shapes) / sizeof(shapes[0]));
    const int batches[] = { 1, 4, 16, 64, 512 };
    const int n_batches = (int)(sizeof(batches) / sizeof(batches[0]));

    int nth = omp_get_max_threads();
    printf("=== Q4T vs q4e_kern.h Microbenchmark [%s, %d OpenMP threads] ===\n",
           q4t_active_isa(), nth);

    for (int si = 0; si < n_shapes; si++) {
        int m = shapes[si][0], k = shapes[si][1];
        printf("\n--- Matrix [%d x %d] ---\n", m, k);
        printf("%-5s | %-8s | %9s | %9s | %9s | %9s | %9s | %s\n",
               "nb", "metric", "Q4T", "IQ4_XS", "IQ3_XXS", "Q4_K", "Q8_0", "Q4T vs IQ4_XS / Q4_K / Q8_0");
        printf("------+----------+-----------+-----------+-----------+-----------+-----------+-----------------------------\n");

        /* Allocate weights for all formats */
        rng_seed(0x5555ULL + (uint64_t)si);
        uint8_t *w_q4t = alloc_q4t_random(m, k, NULL);
        uint8_t *w_q4e[5] = { NULL };
        size_t   rb_q4e[5] = { 0 };
        for (int f = 1; f < n_fmts; f++) {
            rb_q4e[f] = q4e_row_bytes(fmts[f].type, k);
            size_t sz = (size_t)m * rb_q4e[f];
            w_q4e[f] = (uint8_t *)aligned_alloc(64, (sz + 63) & ~(size_t)63);
            fill_q4e_matrix(fmts[f].type, w_q4e[f], m, k);
        }

        int max_nb = 512;
        float *x = (float *)aligned_alloc(64, (((size_t)max_nb * k * sizeof(float)) + 63) & ~(size_t)63);
        float *out = (float *)aligned_alloc(64, (((size_t)max_nb * m * sizeof(float)) + 63) & ~(size_t)63);
        for (size_t i = 0; i < (size_t)max_nb * k; i++) x[i] = rng_f32(-1.5f, 1.5f);

        for (int bi = 0; bi < n_batches; bi++) {
            int nb = batches[bi];
            Q4tAct A;
            q4t_act_alloc(&A, nb, k);

            double gops[5] = { 0 };
            double gbs[5]  = { 0 };

            /* Choose iteration count so each measurement takes ~150-300 ms */
            double flops = 2.0 * (double)m * (double)k * (double)nb;
            int reps = (nb == 1) ? (m >= 12288 ? 40 : 160)
                     : (nb <= 16) ? (m >= 12288 ? 20 : 80)
                     : (nb <= 64) ? (m >= 12288 ? 10 : 40)
                     :              (m >= 12288 ?  4 : 12);

            for (int f = 0; f < n_fmts; f++) {
                /* Warmup */
                if (f == 0) run_q4t_omp(w_q4t, x, k, &A, out, m, m, nb);
                else        run_q4e_omp(fmts[f].type, w_q4e[f], rb_q4e[f], m, k, x, k, out, m, nb);

                double best_dt = 1e30;
                for (int trial = 0; trial < 3; trial++) {
                    double t0 = now_sec();
                    for (int rep = 0; rep < reps; rep++) {
                        if (f == 0) run_q4t_omp(w_q4t, x, k, &A, out, m, m, nb);
                        else        run_q4e_omp(fmts[f].type, w_q4e[f], rb_q4e[f], m, k, x, k, out, m, nb);
                    }
                    double dt = (now_sec() - t0) / (double)reps;
                    if (dt < best_dt) best_dt = dt;
                }
                gops[f] = flops / (best_dt * 1e9);
                double wbytes = (f == 0) ? (double)q4t_tensor_bytes(m, k)
                                         : (double)m * (double)rb_q4e[f];
                gbs[f] = wbytes / (best_dt * 1e9);
            }

            if (nb == 1) {
                printf("%-5d | %-8s | %9.1f | %9.1f | %9.1f | %9.1f | %9.1f | %.2fx / %.2fx / %.2fx (GOPS)\n",
                       nb, "GB/s", gbs[0], gbs[1], gbs[2], gbs[3], gbs[4],
                       gops[0] / gops[1], gops[0] / gops[3], gops[0] / gops[4]);
                printf("%-5s | %-8s | %9.1f | %9.1f | %9.1f | %9.1f | %9.1f | vs IQ3_XXS: %.2fx\n",
                       "", "GOPS", gops[0], gops[1], gops[2], gops[3], gops[4],
                       gops[0] / gops[2]);
            } else {
                printf("%-5d | %-8s | %9.1f | %9.1f | %9.1f | %9.1f | %9.1f | %.2fx / %.2fx / %.2fx (IQ3: %.2fx)\n",
                       nb, "GOPS", gops[0], gops[1], gops[2], gops[3], gops[4],
                       gops[0] / gops[1], gops[0] / gops[3], gops[0] / gops[4], gops[0] / gops[2]);
            }

            q4t_act_free(&A);
        }

        free(x);
        free(out);
        free(w_q4t);
        for (int f = 1; f < n_fmts; f++) free(w_q4e[f]);
    }
}

int main(int argc, char **argv) {
    int do_test = 1, do_bench = 1;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--test") == 0)  { do_test = 1; do_bench = 0; }
        if (strcmp(argv[i], "--bench") == 0) { do_test = 0; do_bench = 1; }
    }
    if (do_test) {
        if (run_correctness_tests() != 0) return 1;
    }
    if (do_bench) {
        run_benchmarks();
    }
    return 0;
}
