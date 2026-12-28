/* Unit test for all 17 Qwen4 (qwen4exp) SIMD INT8 kernels in src/q4e_kern.h.
 * Compares q4e_k_dispatch() against exact FP32 reference (dequant + dot) for nb = 1, 3, 7, 12
 * on both AVX-512 VNNI (-march=native) and AVX2 (-mavx2 -mfma -mf16c -mno-avx512f).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <immintrin.h>

// Minimal definitions matching internal.h so we can include kquants.h, iquants.h, q4e_kern.h standalone
enum { GGML_F32 = 0, GGML_F16 = 1, GGML_Q4_0 = 2, GGML_Q4_1 = 3, GGML_Q5_0 = 6, GGML_Q5_1 = 7, GGML_Q8_0 = 8, GGML_I32 = 26, GGML_BF16 = 30 };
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
#include "../../src/q4e_repack.h"

static uint64_t rng_s = 0x123456789abcdef0ULL;
static uint32_t rng_u32(void) {
    rng_s ^= rng_s << 13;
    rng_s ^= rng_s >> 7;
    rng_s ^= rng_s << 17;
    return (uint32_t)(rng_s >> 32);
}

static uint16_t f32_to_f16_simple(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000;
    int e = (int)((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = (x >> 13) & 0x3ff;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7bff);
    return (uint16_t)(s | ((uint32_t)e << 10) | m);
}

static size_t type_row_bytes(int type, int k) {
    switch (type) {
    case GGML_F16:     return (size_t)k * 2;
    case GGML_BF16:    return (size_t)k * 2;
    case GGML_Q8_0:    return (size_t)(k / 32) * 34;
    case GGML_Q4_0:    return (size_t)(k / 32) * 18;
    case GGML_Q4_1:    return (size_t)(k / 32) * 20;
    case GGML_Q5_0:    return (size_t)(k / 32) * 22;
    case GGML_Q5_1:    return (size_t)(k / 32) * 24;
    case GGML_IQ4_NL:  return (size_t)(k / 32) * 18;
    case GGML_Q2_K:    return (size_t)(k / 256) * 84;
    case GGML_Q3_K:    return (size_t)(k / 256) * 110;
    case GGML_Q4_K:    return (size_t)(k / 256) * 144;
    case GGML_Q5_K:    return (size_t)(k / 256) * 176;
    case GGML_Q6_K:    return (size_t)(k / 256) * 210;
    case GGML_IQ1_S:   return (size_t)(k / 256) * 50;
    case GGML_IQ1_M:   return (size_t)(k / 256) * 56;
    case GGML_IQ2_XXS: return (size_t)(k / 256) * 66;
    case GGML_IQ2_XS:  return (size_t)(k / 256) * 74;
    case GGML_IQ2_S:   return (size_t)(k / 256) * 82;
    case GGML_IQ3_XXS: return (size_t)(k / 256) * 98;
    case GGML_IQ3_S:   return (size_t)(k / 256) * 110;
    case GGML_IQ4_XS:  return (size_t)(k / 256) * 136;
    default: return 0;
    }
}

static void ref_dequant_row(int type, const uint8_t *row, int k, float *y) {
    if (type == GGML_F16) {
        for (int j = 0; j < k; j++) y[j] = fp16_to_f32(kq_u16(row + (size_t)j * 2));
        return;
    }
    if (type == GGML_BF16) {
        for (int j = 0; j < k; j++) y[j] = bf16_f32(kq_u16(row + (size_t)j * 2));
        return;
    }
    if (type == GGML_Q8_0) {
        for (int g = 0; g < k / 32; g++) {
            const uint8_t *b = row + (size_t)g * 34;
            float d = fp16_to_f32(kq_u16(b));
            for (int j = 0; j < 32; j++) y[32 * g + j] = (float)(int8_t)b[2 + j] * d;
        }
        return;
    }
    if (type == GGML_Q4_0) {
        for (int g = 0; g < k / 32; g++) {
            const uint8_t *b = row + (size_t)g * 18;
            float d = fp16_to_f32(kq_u16(b));
            for (int j = 0; j < 16; j++) {
                y[32 * g + j]      = (float)((b[2 + j] & 0x0f) - 8) * d;
                y[32 * g + 16 + j] = (float)((b[2 + j] >> 4) - 8) * d;
            }
        }
        return;
    }
    if (type == GGML_Q4_1) {
        for (int g = 0; g < k / 32; g++) {
            const uint8_t *b = row + (size_t)g * 20;
            float d = fp16_to_f32(kq_u16(b)), m = fp16_to_f32(kq_u16(b + 2));
            for (int j = 0; j < 16; j++) {
                y[32 * g + j]      = (float)(b[4 + j] & 0x0f) * d + m;
                y[32 * g + 16 + j] = (float)(b[4 + j] >> 4) * d + m;
            }
        }
        return;
    }
    if (type == GGML_Q5_0) {
        for (int g = 0; g < k / 32; g++) {
            const uint8_t *b = row + (size_t)g * 22;
            float d = fp16_to_f32(kq_u16(b));
            uint32_t qh; memcpy(&qh, b + 2, 4);
            const uint8_t *qs = b + 6;
            for (int j = 0; j < 16; j++) {
                int x0 = ((qs[j] & 0x0f) | (int)(((qh >> j) & 1u) << 4)) - 16;
                int x1 = ((qs[j] >> 4)   | (int)(((qh >> (j + 16)) & 1u) << 4)) - 16;
                y[32 * g + j] = (float)x0 * d;
                y[32 * g + 16 + j] = (float)x1 * d;
            }
        }
        return;
    }
    if (type == GGML_Q5_1) {
        for (int g = 0; g < k / 32; g++) {
            const uint8_t *b = row + (size_t)g * 24;
            float d = fp16_to_f32(kq_u16(b)), m = fp16_to_f32(kq_u16(b + 2));
            uint32_t qh; memcpy(&qh, b + 4, 4);
            const uint8_t *qs = b + 8;
            for (int j = 0; j < 16; j++) {
                int x0 = (qs[j] & 0x0f) | (int)(((qh >> j) & 1u) << 4);
                int x1 = (qs[j] >> 4)   | (int)(((qh >> (j + 16)) & 1u) << 4);
                y[32 * g + j] = (float)x0 * d + m;
                y[32 * g + 16 + j] = (float)x1 * d + m;
            }
        }
        return;
    }
    if (iq_type(type)) iq_dequant_row(type, row, k, y);
    else kq_dequant_row(type, row, k, y);
}

static void fill_valid_row(int type, uint8_t *row, int k) {
    size_t rb = type_row_bytes(type, k);
    for (size_t i = 0; i < rb; i++) row[i] = (uint8_t)(rng_u32() & 0xff);
    // Replace all fp16 scale slots with clean finite scales in [-0.25, 0.25] (or positive [0.02, 0.25])
    if (type == GGML_BF16) {
        for (int j = 0; j < k; j++) {
            float f = -0.5f + ((float)(rng_u32() & 1023) / 1023.0f);
            uint32_t u; memcpy(&u, &f, 4);
            uint16_t bh = (uint16_t)(u >> 16);
            memcpy(row + (size_t)j * 2, &bh, 2);
        }
    } else if (type == GGML_F16) {
        for (int j = 0; j < k; j++) {
            uint16_t h = f32_to_f16_simple(-0.5f + ((float)(rng_u32() & 1023) / 1023.0f));
            memcpy(row + (size_t)j * 2, &h, 2);
        }
    } else if (type == GGML_Q8_0 || type == GGML_Q4_0 || type == GGML_Q4_1 || type == GGML_Q5_0 || type == GGML_Q5_1 || type == GGML_IQ4_NL) {
        size_t bsz = rb / (size_t)(k / 32);
        for (int g = 0; g < k / 32; g++) {
            uint8_t *b = row + (size_t)g * bsz;
            uint16_t d = f32_to_f16_simple(0.02f + 0.1f * ((float)(rng_u32() & 255) / 255.0f));
            memcpy(b, &d, 2);
            if (type == GGML_Q5_1 || type == GGML_Q4_1) {
                uint16_t m = f32_to_f16_simple(-0.1f + 0.2f * ((float)(rng_u32() & 255) / 255.0f));
                memcpy(b + 2, &m, 2);
            }
        }
    } else {
        size_t bsz = rb / (size_t)(k / 256);
        for (int s = 0; s < k / 256; s++) {
            uint8_t *sb = row + (size_t)s * bsz;
            uint16_t d = f32_to_f16_simple(0.02f + 0.1f * ((float)(rng_u32() & 255) / 255.0f));
            uint16_t dm = f32_to_f16_simple(0.01f + 0.05f * ((float)(rng_u32() & 255) / 255.0f));
            if (type == GGML_Q2_K) { memcpy(sb + 80, &d, 2); memcpy(sb + 82, &dm, 2); }
            else if (type == GGML_Q3_K) { memcpy(sb + 108, &d, 2); }
            else if (type == GGML_Q4_K || type == GGML_Q5_K) { memcpy(sb, &d, 2); memcpy(sb + 2, &dm, 2); }
            else if (type == GGML_Q6_K) { memcpy(sb + 208, &d, 2); }
            else if (type == GGML_IQ1_M) {
                // iq1m_d packs the 16-bit fp16 in the top 4 bits of sb[48..55]'s 4 u16s
                uint16_t sc[4];
                for (int j = 0; j < 4; j++) {
                    sc[j] = (uint16_t)((rng_u32() & 0x0fff) | (((d >> (4 * j)) & 0xf) << 12));
                }
                memcpy(sb + 48, sc, 8);
            } else {
                memcpy(sb, &d, 2);
            }
        }
    }
}

int main(void) {
    const struct { int type; const char *name; } types[] = {
        { GGML_F16, "F16" }, { GGML_BF16, "BF16" },
        { GGML_Q8_0, "Q8_0" }, { GGML_Q4_0, "Q4_0" }, { GGML_Q4_1, "Q4_1" }, { GGML_Q5_0, "Q5_0" }, { GGML_Q5_1, "Q5_1" }, { GGML_IQ4_NL, "IQ4_NL" },
        { GGML_Q2_K, "Q2_K" }, { GGML_Q3_K, "Q3_K" }, { GGML_Q4_K, "Q4_K" }, { GGML_Q5_K, "Q5_K" }, { GGML_Q6_K, "Q6_K" },
        { GGML_IQ1_S, "IQ1_S" }, { GGML_IQ1_M, "IQ1_M" },
        { GGML_IQ2_XXS, "IQ2_XXS" }, { GGML_IQ2_XS, "IQ2_XS" }, { GGML_IQ2_S, "IQ2_S" },
        { GGML_IQ3_XXS, "IQ3_XXS" }, { GGML_IQ3_S, "IQ3_S" }, { GGML_IQ4_XS, "IQ4_XS" },
    };
    const int n_types = (int)(sizeof(types) / sizeof(types[0]));
    const int nrows = 16, k = 512;
    const int nbs[] = { 1, 3, 7, 12 };
    float x[12 * 512];
    for (int i = 0; i < 12 * k; i++)
        x[i] = ((float)(int)(rng_u32() % 2001) - 1000.0f) * 0.001f;

    int fail = 0;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    const char *backend = "AVX-512 VNNI";
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    const char *backend = "AVX2 INT8";
#else
    const char *backend = "NONE";
#endif
    printf("Testing %d quant types on %s (nrows=%d, k=%d)...\n", n_types, backend, nrows, k);

    for (int ti = 0; ti < n_types; ti++) {
        int type = types[ti].type;
        size_t rb = type_row_bytes(type, k);
        uint8_t *w = malloc((size_t)nrows * rb);
        for (int r = 0; r < nrows; r++) fill_valid_row(type, w + (size_t)r * rb, k);

        float ref_w[16 * 512];
        for (int r = 0; r < nrows; r++) ref_dequant_row(type, w + (size_t)r * rb, k, ref_w + (size_t)r * k);

        double worst_cos = 1.0, worst_rel = 0.0;
        for (int ni = 0; ni < 4; ni++) {
            int nb = nbs[ni];
            float out_simd[12 * 16], out_ref[12 * 16];
            Q4E_QINV();
            int ok = q4e_k_dispatch(type, w, rb, k, x, k, out_simd, nrows, nb, 0, nrows);
            if (!ok) {
                printf("  FAIL %-8s nb=%d: q4e_k_dispatch returned 0!\n", types[ti].name, nb);
                fail++;
                continue;
            }
            for (int b = 0; b < nb; b++) {
                for (int r = 0; r < nrows; r++) {
                    double s = 0.0;
                    for (int c = 0; c < k; c++) s += (double)ref_w[(size_t)r * k + c] * (double)x[(size_t)b * k + c];
                    out_ref[(size_t)b * nrows + r] = (float)s;
                }
            }
            double dot = 0, na = 0, nb2 = 0, err2 = 0;
            for (int i = 0; i < nb * nrows; i++) {
                double a = out_ref[i], bb = out_simd[i];
                dot += a * bb; na += a * a; nb2 += bb * bb;
                err2 += (a - bb) * (a - bb);
            }
            double cos = dot / (sqrt(na * nb2) + 1e-12);
            double rel = sqrt(err2 / (na + 1e-12));
            if (cos < worst_cos) worst_cos = cos;
            if (rel > worst_rel) worst_rel = rel;
        }
        int ok_t = (worst_cos > 0.999 && worst_rel < 0.03);
        printf("  %-4s %-8s  min_cos=%.6f  max_rel_l2=%.5f\n", ok_t ? "PASS" : "FAIL", types[ti].name, worst_cos, worst_rel);
        if (!ok_t) fail++;
        free(w);
    }
    printf("Result (%s): %d/%d passed\n", backend, n_types - fail, n_types);

    // Also test VNNI-tiled repacked kernels (including partial 16-row tile nrows=20 and batch-size bit-exactness)
    const struct { int type; const char *name; } rp_types[] = {
        { GGML_Q8_0, "Q8_0/rp" }, { GGML_Q4_K, "Q4_K/rp" }, { GGML_Q5_K, "Q5_K/rp" },
        { GGML_Q6_K, "Q6_K/rp" }, { GGML_IQ1_M, "IQ1_M/rp" },
        { GGML_IQ2_XXS, "IQ2_XXS/rp" }, { GGML_IQ2_XS, "IQ2_XS/rp" }, { GGML_IQ2_S, "IQ2_S/rp" },
        { GGML_IQ3_XXS, "IQ3_XXS/rp" }, { GGML_IQ3_S, "IQ3_S/rp" }, { GGML_IQ4_XS, "IQ4_XS/rp" },
    };
    const int n_rp = (int)(sizeof(rp_types) / sizeof(rp_types[0]));
    const int rp_rows = 20;
    const int rp_nbs[] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 70 };
    const int n_rp_nbs = (int)(sizeof(rp_nbs) / sizeof(rp_nbs[0]));
    float *x_rp = malloc(70 * (size_t)k * sizeof(float));
    memcpy(x_rp, x, 12 * (size_t)k * sizeof(float));
    for (int i = 12 * k; i < 70 * k; i++)
        x_rp[i] = ((float)(int)(rng_u32() % 2001) - 1000.0f) * 0.001f;
    printf("Testing %d repacked VNNI-tiled types on %s (nrows=%d, k=%d, nb=1..70)...\n", n_rp, backend, rp_rows, k);
    for (int ti = 0; ti < n_rp; ti++) {
        int type = rp_types[ti].type;
        size_t rb = type_row_bytes(type, k);
        uint8_t *w = malloc((size_t)rp_rows * rb);
        for (int r = 0; r < rp_rows; r++) fill_valid_row(type, w + (size_t)r * rb, k);
        size_t rpb = q4e_rp_mat_bytes(type, rp_rows, k);
        uint8_t *kp = aligned_alloc(64, (rpb + 63) & ~(size_t)63);
        q4e_rp_pack_matrix(type, kp, w, rb, rp_rows, k);

        float ref_w[20 * 512];
        for (int r = 0; r < rp_rows; r++) ref_dequant_row(type, w + (size_t)r * rb, k, ref_w + (size_t)r * k);

        // Compute single-token (nb=1) reference for all 70 rows to verify 0-ULP batch invariance across nb=1..70
        float out_b1_all[70 * 20];
        for (int b = 0; b < 70; b++) {
            Q4E_QINV();
            if (!q4e_rp_dispatch(type, kp, k, x_rp + (size_t)b * k, k, out_b1_all + (size_t)b * rp_rows, rp_rows, 1, 0, rp_rows)) {
                printf("  FAIL %-10s nb=1 row=%d: q4e_rp_dispatch returned 0!\n", rp_types[ti].name, b);
                fail++;
            }
        }

        double worst_cos = 1.0, worst_rel = 0.0;
        int det_ok = 1;
        for (int ni = 0; ni < n_rp_nbs; ni++) {
            int nb = rp_nbs[ni];
            float out_simd[70 * 20], out_ref[70 * 20];
            Q4E_QINV();
            int ok = q4e_rp_dispatch(type, kp, k, x_rp, k, out_simd, rp_rows, nb, 0, rp_rows);
            if (!ok) {
                printf("  FAIL %-10s nb=%d: q4e_rp_dispatch returned 0!\n", rp_types[ti].name, nb);
                fail++;
                continue;
            }
            if (memcmp(out_b1_all, out_simd, (size_t)nb * rp_rows * sizeof(float)) != 0) det_ok = 0;
            for (int b = 0; b < nb; b++) {
                for (int r = 0; r < rp_rows; r++) {
                    double s = 0.0;
                    for (int c = 0; c < k; c++) s += (double)ref_w[(size_t)r * k + c] * (double)x_rp[(size_t)b * k + c];
                    out_ref[(size_t)b * rp_rows + r] = (float)s;
                }
            }
            double dot = 0, na = 0, nb2 = 0, err2 = 0;
            for (int i = 0; i < nb * rp_rows; i++) {
                double a = out_ref[i], bb = out_simd[i];
                dot += a * bb; na += a * a; nb2 += bb * bb;
                err2 += (a - bb) * (a - bb);
            }
            double cos = dot / (sqrt(na * nb2) + 1e-12);
            double rel = sqrt(err2 / (na + 1e-12));
            if (cos < worst_cos) worst_cos = cos;
            if (rel > worst_rel) worst_rel = rel;
        }
        int ok_t = (worst_cos > 0.999 && worst_rel < 0.03 && det_ok);
        printf("  %-4s %-10s min_cos=%.6f  max_rel_l2=%.5f  det=%s\n",
               ok_t ? "PASS" : "FAIL", rp_types[ti].name, worst_cos, worst_rel, det_ok ? "bit-exact" : "DIFF");
        if (!ok_t) fail++;
        free(kp);
        free(w);
    }
    free(x_rp);

    // Stress-test Q8_0/rp across multiple K-chunks (k=2048, ng=64 > G_BLK=32) and T-blocks (nb=1,2,3,5,35,64)
    {
        const int kl = 2048, rl = 20, max_nb = 64;
        const int test_nbs[] = { 1, 2, 3, 5, 35, 64 };
        size_t rb = type_row_bytes(GGML_Q8_0, kl);
        uint8_t *w = malloc((size_t)rl * rb);
        for (int r = 0; r < rl; r++) fill_valid_row(GGML_Q8_0, w + (size_t)r * rb, kl);
        size_t rpb = q4e_rp_mat_bytes(GGML_Q8_0, rl, kl);
        uint8_t *kp = aligned_alloc(64, (rpb + 63) & ~(size_t)63);
        q4e_rp_pack_matrix(GGML_Q8_0, kp, w, rb, rl, kl);
        float *xl = malloc((size_t)max_nb * kl * sizeof(float));
        for (int i = 0; i < max_nb * kl; i++) xl[i] = -1.5f + 3.0f * ((float)(rng_u32() & 65535) / 65535.0f);
        float *out_ref1 = malloc((size_t)max_nb * rl * sizeof(float));
        for (int b = 0; b < max_nb; b++) {
            Q4E_QINV();
            q4e_rp_dispatch(GGML_Q8_0, kp, kl, xl + (size_t)b * kl, kl, out_ref1 + (size_t)b * rl, rl, 1, 0, rl);
        }
        float *out_nb = malloc((size_t)max_nb * rl * sizeof(float));
        int ok_l = 1;
        for (size_t ni = 0; ni < sizeof(test_nbs) / sizeof(test_nbs[0]); ni++) {
            int nb = test_nbs[ni];
            Q4E_QINV();
            if (!q4e_rp_dispatch(GGML_Q8_0, kp, kl, xl, kl, out_nb, rl, nb, 0, rl) ||
                memcmp(out_nb, out_ref1, (size_t)nb * rl * sizeof(float)) != 0) {
                printf("  FAIL Q8_0/rp k=%d nb=%d differs from nb=1!\n", kl, nb);
                ok_l = 0; fail++;
            }
        }
        if (ok_l) printf("  PASS Q8_0/rp-tiled k=%d nrows=%d nb={1,2,3,5,35,64} bit-exact\n", kl, rl);
        free(out_nb); free(out_ref1); free(xl); free(kp); free(w);
    }

#if Q4E_RP_BF16_ON
    // Stress-test BF16/rp (lossless 16-row panel repack) across nb={1,2,3,4,5,15,16,35,64,200},
    // checking both standalone q4e_rp_dispatch and pre-packed q4e_rp256_bf16_xp for 0-ULP parity + accuracy!
    {
        const int kl = 768, rl = 24, max_nb = 200;
        const int test_nbs[] = { 1, 2, 3, 4, 5, 15, 16, 35, 64, 200 };
        size_t rb = type_row_bytes(GGML_BF16, kl);
        uint8_t *w = malloc((size_t)rl * rb);
        for (int r = 0; r < rl; r++) fill_valid_row(GGML_BF16, w + (size_t)r * rb, kl);
        size_t rpb = q4e_rp_mat_bytes(GGML_BF16, rl, kl);
        uint8_t *kp = aligned_alloc(64, (rpb + 63) & ~(size_t)63);
        q4e_rp_pack_matrix(GGML_BF16, kp, w, rb, rl, kl);
        float *xl = malloc((size_t)max_nb * kl * sizeof(float));
        for (int i = 0; i < max_nb * kl; i++) xl[i] = -1.5f + 3.0f * ((float)(rng_u32() & 65535) / 65535.0f);
        float *out_ref1 = malloc((size_t)max_nb * rl * sizeof(float));
        for (int b = 0; b < max_nb; b++) {
            q4e_rp_dispatch(GGML_BF16, kp, kl, xl + (size_t)b * kl, kl, out_ref1 + (size_t)b * rl, rl, 1, 0, rl);
        }
        // Check accuracy vs FP64 reference on b=0
        double err2 = 0.0, ref2 = 0.0;
        for (int r = 0; r < rl; r++) {
            float rw[768];
            ref_dequant_row(GGML_BF16, w + (size_t)r * rb, kl, rw);
            double s = 0.0;
            for (int c = 0; c < kl; c++) s += (double)rw[c] * (double)xl[c];
            double d = s - (double)out_ref1[r];
            err2 += d * d; ref2 += s * s;
        }
        double rel = sqrt(err2 / (ref2 + 1e-12));
        float *out_nb = malloc((size_t)max_nb * rl * sizeof(float));
        float *xp = aligned_alloc(64, (size_t)((kl + 255) >> 8) * (size_t)((max_nb + 5) / 6) * 256 * 6 * sizeof(float));
        int ok_bf = (rel < 1e-6);
        if (!ok_bf) { printf("  FAIL BF16/rp accuracy rel=%.3e\n", rel); fail++; }
        for (size_t ni = 0; ni < sizeof(test_nbs) / sizeof(test_nbs[0]); ni++) {
            int nb = test_nbs[ni];
            if (!q4e_rp_dispatch(GGML_BF16, kp, kl, xl, kl, out_nb, rl, nb, 0, rl) ||
                memcmp(out_nb, out_ref1, (size_t)nb * rl * sizeof(float)) != 0) {
                printf("  FAIL BF16/rp standalone k=%d nb=%d differs from nb=1!\n", kl, nb);
                ok_bf = 0; fail++;
            }
            if (nb >= 16) {
                int np = (nb + 5) / 6;
                q4e_blis_pack_x_slice_avx2(xl, kl, kl, nb, xp, 0, np);
                memset(out_nb, 0, (size_t)nb * rl * sizeof(float));
                q4e_rp256_bf16_xp(kp, kl, xp, nb, out_nb, rl, 0, rl);
                if (memcmp(out_nb, out_ref1, (size_t)nb * rl * sizeof(float)) != 0) {
                    printf("  FAIL BF16/rp xp k=%d nb=%d differs from nb=1!\n", kl, nb);
                    ok_bf = 0; fail++;
                }
            }
        }
        if (ok_bf) printf("  PASS BF16/rp k=%d nrows=%d nb={1..200} standalone+xp bit-exact (rel=%.2e)\n", kl, rl, rel);
        free(xp); free(out_nb); free(out_ref1); free(xl); free(kp); free(w);
    }
#endif
    return fail ? 1 : 0;
}
