/*
 * Unit test for src/q4f16_kern.h (native Q4_0, Q4_1, F16 standard-model kernels).
 * Verifies:
 *  1. Numerical accuracy vs exact FP32 dequant + dot reference (cos > 0.99999).
 *  2. 100% bit-exactness between matvec (nb=1) and gemm (nb=1, 3, 4, 7, 12).
 *  3. Optional binary dump (--dump <path>) to verify byte-for-byte identity across
 *     AVX-512 VNNI, AVX2+F16C, and generic scalar builds.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__clang__)
#define RQ_FP_EXACT _Pragma("clang fp contract(off) reassociate(off)")
#else
#define RQ_FP_EXACT
#endif

enum { GGML_F32 = 0, GGML_F16 = 1, GGML_Q4_0 = 2, GGML_Q4_1 = 3 };

static inline float fp16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            float v = (float)m * (1.0f / 16777216.0f);
            return s ? -v : v;
        }
    } else if (e == 31) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
}

#include "../../src/q4f16_kern.h"

static uint32_t rng_state = 0x9e3779b9u;
static uint32_t rng_u32(void) {
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return x;
}

static uint16_t f32_to_f16_simple(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000u;
    int e = (int)((x >> 23) & 0xffu) - 112;
    uint32_t m = (x >> 13) & 0x3ffu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7bffu);
    return (uint16_t)(s | ((uint32_t)e << 10) | m);
}

static void ref_dequant(int type, const uint8_t *row, int k, float *y) {
    if (type == GGML_Q4_0) {
        for (int g = 0; g < k / 32; g++) {
            const uint8_t *b = row + (size_t)g * 18;
            uint16_t hd; memcpy(&hd, b, 2);
            float d = fp16_to_f32(hd);
            for (int j = 0; j < 16; j++) {
                y[32 * g + j]      = (float)((b[2 + j] & 0x0f) - 8) * d;
                y[32 * g + 16 + j] = (float)((b[2 + j] >> 4) - 8) * d;
            }
        }
    } else if (type == GGML_Q4_1) {
        for (int g = 0; g < k / 32; g++) {
            const uint8_t *b = row + (size_t)g * 20;
            uint16_t hd, hm; memcpy(&hd, b, 2); memcpy(&hm, b + 2, 2);
            float d = fp16_to_f32(hd), m = fp16_to_f32(hm);
            for (int j = 0; j < 16; j++) {
                y[32 * g + j]      = (float)(b[4 + j] & 0x0f) * d + m;
                y[32 * g + 16 + j] = (float)(b[4 + j] >> 4) * d + m;
            }
        }
    } else {
        const uint16_t *h = (const uint16_t *)row;
        for (int j = 0; j < k; j++) y[j] = fp16_to_f32(h[j]);
    }
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off", "no-reciprocal-math")))
#endif
int main(int argc, char **argv) {
    const char *dump_path = NULL;
    if (argc == 3 && !strcmp(argv[1], "--dump")) dump_path = argv[2];
    FILE *df = dump_path ? fopen(dump_path, "wb") : NULL;
    if (dump_path && !df) { perror("fopen"); return 1; }

    const struct { int type; const char *name; size_t rb; } types[] = {
        { GGML_Q4_0, "Q4_0", (512 / 32) * 18 },
        { GGML_Q4_1, "Q4_1", (512 / 32) * 20 },
        { GGML_F16,  "F16",  512 * 2 },
    };
    const int nrows = 16, k = 512, max_nb = 12;
    const int nbs[] = { 1, 3, 4, 7, 12 };

    int8_t xq[12 * 512];
    float xs[12 * (512 / 32)];
    float xf[12 * 512];
    for (int b = 0; b < max_nb; b++) {
        for (int g = 0; g < k / 32; g++) {
            float sc = 0.005f + 0.02f * ((float)(rng_u32() & 255) / 255.0f);
            xs[b * (k / 32) + g] = sc;
            for (int j = 0; j < 32; j++) {
                int8_t q = (int8_t)((int)(rng_u32() % 255) - 127);
                xq[b * k + g * 32 + j] = q;
                xf[b * k + g * 32 + j] = (float)q * sc;
            }
        }
    }

    int fail = 0;
    for (int ti = 0; ti < 3; ti++) {
        int type = types[ti].type;
        size_t rb = types[ti].rb;
        uint8_t *w = malloc((size_t)nrows * rb);
        float *wf = malloc((size_t)nrows * k * sizeof(float));
        for (int r = 0; r < nrows; r++) {
            uint8_t *row = w + (size_t)r * rb;
            if (type == GGML_F16) {
                for (int j = 0; j < k; j++) {
                    uint16_t h = f32_to_f16_simple(-0.5f + ((float)(rng_u32() & 1023) / 1023.0f));
                    memcpy(row + (size_t)j * 2, &h, 2);
                }
            } else {
                size_t bsz = type == GGML_Q4_0 ? 18 : 20;
                for (size_t i = 0; i < rb; i++) row[i] = (uint8_t)(rng_u32() & 0xff);
                for (int g = 0; g < k / 32; g++) {
                    uint16_t d = f32_to_f16_simple(0.02f + 0.1f * ((float)(rng_u32() & 255) / 255.0f));
                    memcpy(row + (size_t)g * bsz, &d, 2);
                    if (type == GGML_Q4_1) {
                        uint16_t m = f32_to_f16_simple(-0.1f + 0.2f * ((float)(rng_u32() & 255) / 255.0f));
                        memcpy(row + (size_t)g * bsz + 2, &m, 2);
                    }
                }
            }
            ref_dequant(type, row, k, wf + (size_t)r * k);
        }

        // Reference FP32 outputs and matvec (nb=1) outputs for all 12 rows
        float out_ref[12 * 16], out_mv[12 * 16];
        for (int b = 0; b < max_nb; b++) {
            q4f16_matvec_rows(type, out_mv + b * nrows, xq + b * k, xs + b * (k / 32), w, k, 0, nrows);
            for (int r = 0; r < nrows; r++) {
                double s = 0.0;
                for (int j = 0; j < k; j++) s += (double)wf[r * k + j] * (double)xf[b * k + j];
                out_ref[b * nrows + r] = (float)s;
            }
        }
        if (df) fwrite(out_mv, sizeof(float), (size_t)max_nb * nrows, df);

        double dot = 0, na = 0, nb_norm = 0, max_rel = 0;
        for (int i = 0; i < max_nb * nrows; i++) {
            dot += (double)out_mv[i] * out_ref[i];
            na += (double)out_mv[i] * out_mv[i];
            nb_norm += (double)out_ref[i] * out_ref[i];
            double err = fabs((double)out_mv[i] - out_ref[i]);
            double denom = fabs((double)out_ref[i]) + 1e-6;
            if (err / denom > max_rel) max_rel = err / denom;
        }
        double cos_sim = dot / (sqrt(na) * sqrt(nb_norm) + 1e-30);

        int bit_exact = 1;
        for (int ni = 0; ni < 5; ni++) {
            int nb = nbs[ni];
            float out_gm[12 * 16];
            q4f16_gemm_rows(type, out_gm, nrows, xq, xs, k, w, k, nb, 0, nrows);
            if (memcmp(out_gm, out_mv, (size_t)nb * nrows * sizeof(float)) != 0) bit_exact = 0;
        }

        int ok = (cos_sim > 0.99999 && bit_exact);
        printf("  %-6s  cos=%.8f  max_rel=%.2e  bit_exact_gemm=%s  %s\n",
               types[ti].name, cos_sim, max_rel, bit_exact ? "YES" : "NO", ok ? "PASS" : "FAIL");
        if (!ok) fail++;
        free(w);
        free(wf);
    }
    if (df) fclose(df);
    return fail ? 1 : 0;
}
