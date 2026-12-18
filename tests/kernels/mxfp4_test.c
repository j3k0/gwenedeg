#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "../../src/internal.h"
#include "../../src/q4t_kern.h"
#include "../../src/q4e_kern.h"
#include "../../src/q4e_repack.h"

static uint32_t rng_state = 0x12345678u;
static uint32_t xorshift32(void) {
    uint32_t x = rng_state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return rng_state = x;
}
static float randf(void) {
    return ((float)(xorshift32() & 0xffffffu) / (float)0x800000u) - 1.0f;
}

static void ref_dequant_mxfp4(const uint8_t *blk, int k, float *y) {
    for (int g = 0; g < k / 32; g++) {
        const uint8_t *b = blk + (size_t)g * MXFP4_BLOCK;
        float d = mxfp4_e8m0_to_f32_half(b[0]);
        for (int j = 0; j < 16; j++) {
            y[32 * g + j]      = d * (float)kvalues_mxfp4[b[1 + j] & 0x0f];
            y[32 * g + 16 + j] = d * (float)kvalues_mxfp4[b[1 + j] >> 4];
        }
    }
}

static void ref_int8_mxfp4(const uint8_t *wb, size_t rb, int d, int k, const float *x, int ldx,
                           float *out, int ldo, int nb) {
    int ng = k / 32;
    int8_t *qx = malloc((size_t)k);
    float *sx = malloc((size_t)ng * sizeof(float));
    for (int t = 0; t < nb; t++) {
        const float *xt = x + (size_t)t * ldx;
        for (int g = 0; g < ng; g++) {
            float amax = 0.0f;
            for (int j = 0; j < 32; j++) {
                float a = fabsf(xt[g * 32 + j]);
                if (a > amax) amax = a;
            }
            float s = amax / 127.0f;
            float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
            sx[g] = s;
            for (int j = 0; j < 32; j++) {
                int q = (int)lrintf(xt[g * 32 + j] * inv);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                qx[g * 32 + j] = (int8_t)q;
            }
        }
        for (int r = 0; r < d; r++) {
            const uint8_t *row = wb + (size_t)r * rb;
            float acc = 0.0f;
            for (int g = 0; g < ng; g++) {
                const uint8_t *bl = row + (size_t)g * MXFP4_BLOCK;
                float dm = mxfp4_e8m0_to_f32_half(bl[0]);
                int32_t dot = 0;
                for (int j = 0; j < 16; j++) {
                    dot += (int32_t)kvalues_mxfp4[bl[1 + j] & 0x0f] * (int32_t)qx[g * 32 + j];
                    dot += (int32_t)kvalues_mxfp4[bl[1 + j] >> 4]   * (int32_t)qx[g * 32 + 16 + j];
                }
                acc = fmaf((float)dot, dm * sx[g], acc);
            }
            out[(size_t)t * ldo + r] = acc;
        }
    }
    free(qx); free(sx);
}

int main(void) {
    // 1. Check e8m0_to_f32_half edge values
    if (mxfp4_e8m0_to_f32_half(0) != ldexpf(1.0f, -128) ||
        mxfp4_e8m0_to_f32_half(1) != ldexpf(1.0f, -127) ||
        mxfp4_e8m0_to_f32_half(2) != ldexpf(1.0f, -126) ||
        mxfp4_e8m0_to_f32_half(127) != 0.5f ||
        mxfp4_e8m0_to_f32_half(128) != 1.0f ||
        mxfp4_e8m0_to_f32_half(130) != 4.0f) {
        fprintf(stderr, "FAIL: e8m0_to_f32_half mismatch\n");
        return 1;
    }

    const int dims_d[] = { 13, 16, 37, 64 };
    const int dims_k[] = { 32, 64, 96, 768 };
    const int nbs[]    = { 1, 2, 3, 4, 7, 8, 17 };

    for (int id = 0; id < 4; id++) {
        int d = dims_d[id], k = dims_k[id];
        size_t rb = (size_t)(k / 32) * MXFP4_BLOCK;
        uint8_t *wb = malloc((size_t)d * rb);
        for (int r = 0; r < d; r++) {
            for (int g = 0; g < k / 32; g++) {
                uint8_t *bl = wb + (size_t)r * rb + (size_t)g * MXFP4_BLOCK;
                bl[0] = (uint8_t)(122 + (xorshift32() % 11)); // exponents around 2^-6..2^4
                if (r == 0 && g == 0) bl[0] = 0;
                if (r == 1 && g == 0) bl[0] = 1;
                for (int j = 0; j < 16; j++) bl[1 + j] = (uint8_t)(xorshift32() & 0xffu);
            }
        }
        size_t rp_sz = q4e_rp_mat_bytes(GGML_MXFP4, d, k);
        uint8_t *kp = malloc(rp_sz);
        q4e_rp_pack_matrix(GGML_MXFP4, kp, wb, rb, d, k);

        for (int in = 0; in < 7; in++) {
            int nb = nbs[in];
            float *x = malloc((size_t)nb * k * sizeof(float));
            for (int i = 0; i < nb * k; i++) x[i] = randf() * 2.0f;
            float *ref_fp = calloc((size_t)nb * d, sizeof(float));
            float *ref_i8 = calloc((size_t)nb * d, sizeof(float));
            float *out_raw = calloc((size_t)nb * d, sizeof(float));
            float *out_rp  = calloc((size_t)nb * d, sizeof(float));
            float *dq = malloc((size_t)k * sizeof(float));

            for (int r = 0; r < d; r++) {
                ref_dequant_mxfp4(wb + (size_t)r * rb, k, dq);
                for (int t = 0; t < nb; t++)
                    ref_fp[(size_t)t * d + r] = rq_dot16(dq, x + (size_t)t * k, k);
            }
            ref_int8_mxfp4(wb, rb, d, k, x, k, ref_i8, d, nb);

            int ok_raw = q4e_k_dispatch(GGML_MXFP4, wb, rb, k, x, k, out_raw, d, nb, 0, d);
            int ok_rp  = q4e_rp_dispatch(GGML_MXFP4, kp, k, x, k, out_rp, d, nb, 0, d);

            double max_diff_raw_i8 = 0.0, max_diff_rp_i8 = 0.0;
            double sq_fp = 0.0, sq_err_raw = 0.0, sq_err_rp = 0.0;
            for (int i = 0; i < nb * d; i++) {
                sq_fp += (double)ref_fp[i] * (double)ref_fp[i];
                if (ok_raw) {
                    double e = (double)out_raw[i] - (double)ref_fp[i];
                    sq_err_raw += e * e;
                    double di = fabs((double)out_raw[i] - (double)ref_i8[i]);
                    if (di > max_diff_raw_i8) max_diff_raw_i8 = di;
                }
                if (ok_rp) {
                    double e = (double)out_rp[i] - (double)ref_fp[i];
                    sq_err_rp += e * e;
                    double di = fabs((double)out_rp[i] - (double)ref_i8[i]);
                    if (di > max_diff_rp_i8) max_diff_rp_i8 = di;
                }
            }
            double rms_raw = ok_raw ? sqrt(sq_err_raw / (sq_fp + 1e-12)) : 0.0;
            double rms_rp  = ok_rp  ? sqrt(sq_err_rp  / (sq_fp + 1e-12)) : 0.0;
            double scale_ref = sqrt(sq_fp / (double)(nb * d) + 1e-12);
            double raw_rel = max_diff_raw_i8 / scale_ref;
            if ((ok_raw && (rms_raw > 0.015 || raw_rel > 1e-5)) ||
                (ok_rp  && (rms_rp  > 0.015 || max_diff_rp_i8  > 0.0))) {
                fprintf(stderr, "FAIL d=%d k=%d nb=%d ok=(%d,%d) rms=(%.4g,%.4g) raw_rel=%.4g diff_rp=%.4g\n",
                        d, k, nb, ok_raw, ok_rp, rms_raw, rms_rp, raw_rel, max_diff_rp_i8);
                return 1;
            }
            free(x); free(ref_fp); free(ref_i8); free(out_raw); free(out_rp); free(dq);
        }
        free(wb); free(kp);
    }
    printf("mxfp4_test: PASS\n");
    return 0;
}
