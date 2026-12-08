/* tools/convert_q4t.c — Fast streaming multi-threaded GGUF -> native Q4T converter.
 *
 * Converts quantized 2D/3D matmul weight tensors (ne[0] % 64 == 0) in a GGUF v2/v3
 * shard into GGML_Q4T (type 200), keeping all metadata, norms, embeddings, output.weight,
 * and non-quantized tensors verbatim. Sets general.alignment = 64 for direct 64B-aligned
 * mmap streaming with zero load-time repack.
 *
 * Fast lossless/near-lossless paths (>73 dB SQNR, zero requantization loss):
 *   - IQ4_NL  -> exact 0.0 error (q4t_default_lut)
 *   - IQ4_XS  -> exact indices + FP16 group scales (q4t_default_lut)
 *   - IQ3_XXS -> exact indices + FP16 group scales (q4t_iq3xxs_lut)
 *   - IQ3_S   -> exact indices + FP16 group scales (q4t_iq3xxs_lut)
 * General path (Q4_K, Q5_K, Q6_K, Q3_K, Q2_K, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, IQ2_*, IQ1_*):
 *   - Dequantizes row to FP32 and quantizes to Q4T (per-32 optimal scale + 16-entry LUT).
 *
 * Build: make convert-q4t
 * Usage: build/convert_q4t <input.gguf> <output.q4t.gguf>
 */
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <omp.h>

#define GGUF_MAGIC 0x46554747u
enum { GV_U8, GV_I8, GV_U16, GV_I16, GV_U32, GV_I32, GV_F32, GV_BOOL, GV_STR, GV_ARR, GV_U64, GV_I64, GV_F64, GV_N };
enum {
    GGML_F32 = 0, GGML_F16 = 1, GGML_Q4_0 = 2, GGML_Q4_1 = 3,
    GGML_Q5_0 = 6, GGML_Q5_1 = 7, GGML_Q8_0 = 8, GGML_I32 = 26,
    GGML_BF16 = 30, GGML_Q4T = 200
};
#define Q8_0_BLOCK 34

static inline float bf16_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

#include "../src/kquants.h"
#include "../src/iquants.h"
#include "../src/q4t_kern.h"

static const uint8_t gv_size[GV_N] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint32_t rd_u32(const uint8_t *p, uint64_t *pos) {
    uint32_t v; memcpy(&v, p + *pos, 4); *pos += 4; return v;
}
static uint64_t rd_u64(const uint8_t *p, uint64_t *pos) {
    uint64_t v; memcpy(&v, p + *pos, 8); *pos += 8; return v;
}

static int type_row_bytes(uint32_t type, uint64_t ne0, uint64_t *rb_out) {
    static const struct { uint32_t type, blk, bytes; } tt[] = {
        { 0, 1, 4 }, { 1, 1, 2 }, { 30, 1, 2 }, { 2, 32, 18 }, { 3, 32, 20 },
        { 6, 32, 22 }, { 7, 32, 24 }, { 8, 32, 34 }, { 10, 256, 84 },
        { 11, 256, 110 }, { 12, 256, 144 }, { 13, 256, 176 }, { 14, 256, 210 },
        { 16, 256, 66 }, { 17, 256, 74 }, { 18, 256, 98 }, { 19, 256, 50 },
        { 20, 32, 18 }, { 21, 256, 110 }, { 22, 256, 82 }, { 23, 256, 136 },
        { 26, 1, 4 }, { 29, 256, 56 }, { 42, 64, 18 },
        { 44, 16, 2 }, { 45, 16, 4 }, { 46, 16, 6 }, { 47, 16, 8 }, { 48, 16, 10 }, { 49, 16, 12 }
    };
    for (size_t i = 0; i < sizeof(tt) / sizeof(tt[0]); i++) {
        if (tt[i].type == type) {
            if (ne0 % tt[i].blk) return 0;
            *rb_out = (ne0 / tt[i].blk) * tt[i].bytes;
            return 1;
        }
    }
    return 0;
}

static int should_convert(const char *name, uint64_t nlen, uint32_t n_dims,
                          const uint64_t ne[4], uint32_t type, int mode) {
    /* mode: 0 = --all, 1 = --keep-high-prec (default), 2 = --moe-only (3D MoE experts only, ideal for Q8_0 -> Q4T-v1) */
    if (mode == 2) {
        if (n_dims != 3) return 0;
    } else {
        if (n_dims != 2 && n_dims != 3) return 0;
    }
    if ((ne[0] % 64) != 0) return 0;
    /* Only convert quantized types (leave F32/F16/BF16/I32/Q4T untouched) */
    int is_q = (type == GGML_Q4_0 || type == GGML_Q4_1 || type == GGML_Q5_0 || type == GGML_Q5_1 ||
                type == GGML_Q8_0 || (type >= GGML_Q2_K && type <= GGML_Q6_K) || iq_type((int)type));
    if (!is_q) return 0;
    if (mode == 1 && (type == GGML_Q8_0 || type == GGML_Q6_K || type == GGML_Q5_K ||
                      type == GGML_Q5_0 || type == GGML_Q5_1))
        return 0;

    /* Keep embeddings and output head verbatim (row-indexed lookup / full logit precision) */
    char nbuf[256];
    size_t cl = nlen < sizeof(nbuf) - 1 ? (size_t)nlen : sizeof(nbuf) - 1;
    memcpy(nbuf, name, cl);
    nbuf[cl] = '\0';
    if (strstr(nbuf, "embd") != NULL) return 0;
    if (strcmp(nbuf, "output.weight") == 0) return 0;
    return 1;
}

static void dequant_any_row(uint32_t type, const uint8_t *row, int k, float *y) {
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
    if (iq_type((int)type)) iq_dequant_row((int)type, row, k, y);
    else kq_dequant_row((int)type, row, k, y);
}

/* Map odd signed magnitude in {-15,-13,...,-1,+1,...,+15} -> index 0..15 in q4t_iq3xxs_lut. */
static inline uint8_t iq3_val_to_idx(int mag, int neg) {
    /* mag is in {1, 3, 5, 7, 9, 11, 13, 15} */
    int k = (mag - 1) >> 1; /* 0..7 */
    if (k < 0) k = 0;
    if (k > 7) k = 7;
    return (uint8_t)(neg ? (7 - k) : (8 + k));
}

/* Quantize one FP32 row [k] into Q4T indices and FP16 group scales using sorted int8 lut[16]. */
static void quant_row_fp32_lut(const float *y, int k, const int8_t lut[16],
                               uint16_t *d_f16, uint8_t *idx) {
    float lut_f[16], mids[15];
    for (int i = 0; i < 16; i++) lut_f[i] = (float)lut[i];
    for (int i = 0; i < 15; i++) mids[i] = 0.5f * (lut_f[i] + lut_f[i + 1]);
    float max_lut = fabsf(lut_f[0]) > fabsf(lut_f[15]) ? fabsf(lut_f[0]) : fabsf(lut_f[15]);
    if (max_lut < 1.0f) max_lut = 1.0f;

    int ng = k / 32;
    for (int g = 0; g < ng; g++) {
        const float *yg = y + (size_t)g * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float a = fabsf(yg[j]);
            if (a > amax) amax = a;
        }
        if (amax == 0.0f) {
            d_f16[g] = 0;
            memset(idx + (size_t)g * 32, 8, 32);
            continue;
        }
        float d = amax / max_lut;
        /* 2 iterations of least-squares scale refinement */
        for (int it = 0; it < 2; it++) {
            float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
            float num = 0.0f, den = 0.0f;
            for (int j = 0; j < 32; j++) {
                float v = yg[j] * inv;
                int lo = 0, hi = 15;
                while (lo < hi) {
                    int mid = (lo + hi) >> 1;
                    if (v > mids[mid]) lo = mid + 1;
                    else hi = mid;
                }
                float q = lut_f[lo];
                num += yg[j] * q;
                den += q * q;
            }
            if (den > 1e-30f) {
                float nd = num / den;
                if (nd > 0.0f) d = nd;
            }
        }
        uint16_t h = q4t_f32_to_f16(d);
        d_f16[g] = h;
        float df = q4t_f16_to_f32(h);
        float inv = (df > 0.0f) ? (1.0f / df) : 0.0f;
        for (int j = 0; j < 32; j++) {
            float v = yg[j] * inv;
            int lo = 0, hi = 15;
            while (lo < hi) {
                int mid = (lo + hi) >> 1;
                if (v > mids[mid]) lo = mid + 1;
                else hi = mid;
            }
            idx[g * 32 + j] = (uint8_t)lo;
        }
    }
}

/* Fit a per-tensor optimal 16-entry int8 Lloyd-Max LUT on up to 65536 group-normalized samples. */
static void fit_lloyd_max_lut(uint32_t type, const uint8_t *src, size_t rb,
                              int d, int k, uint64_t n_slices, int8_t out_lut[16]) {
    enum { MAX_SAMPLES = 65536 };
    float *samp = (float *)malloc(MAX_SAMPLES * sizeof(float));
    float *ybuf = (float *)malloc((size_t)k * sizeof(float));
    if (!samp || !ybuf) {
        free(samp); free(ybuf);
        memcpy(out_lut, q4t_default_lut, 16);
        return;
    }
    int nsamp = 0;
    uint64_t total_rows = (uint64_t)d * n_slices;
    int ng = k / 32;
    uint64_t want_rows = (uint64_t)(MAX_SAMPLES / (k > 0 ? k : 1)) + 1;
    uint64_t step = total_rows / (want_rows > 0 ? want_rows : 1);
    if (step < 1) step = 1;
    for (uint64_t row_idx = 0; row_idx < total_rows && nsamp < MAX_SAMPLES; row_idx += step) {
        dequant_any_row(type, src + row_idx * rb, k, ybuf);
        for (int g = 0; g < ng && nsamp < MAX_SAMPLES; g++) {
            const float *yg = ybuf + (size_t)g * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; j++) {
                float a = fabsf(yg[j]);
                if (a > amax) amax = a;
            }
            if (amax <= 1e-12f) continue;
            float sc = 127.0f / amax;
            for (int j = 0; j < 32 && nsamp < MAX_SAMPLES; j++)
                samp[nsamp++] = yg[j] * sc;
        }
    }
    free(ybuf);
    if (nsamp < 256) {
        free(samp);
        memcpy(out_lut, q4t_default_lut, 16);
        return;
    }
    float c[16];
    for (int i = 0; i < 16; i++) c[i] = (float)q4t_default_lut[i];
    for (int it = 0; it < 12; it++) {
        float mids[15];
        for (int i = 0; i < 15; i++) mids[i] = 0.5f * (c[i] + c[i + 1]);
        double sum[16] = { 0 };
        int cnt[16] = { 0 };
        for (int s = 0; s < nsamp; s++) {
            float v = samp[s];
            int lo = 0, hi = 15;
            while (lo < hi) {
                int mid = (lo + hi) >> 1;
                if (v > mids[mid]) lo = mid + 1;
                else hi = mid;
            }
            sum[lo] += (double)v;
            cnt[lo]++;
        }
        for (int i = 0; i < 16; i++)
            if (cnt[i] > 0) c[i] = (float)(sum[i] / (double)cnt[i]);
    }
    free(samp);
    /* Rescale so max(|c|) == 127, round to strictly increasing int8 in [-127, 127] */
    float cm = 0.0f;
    for (int i = 0; i < 16; i++) if (fabsf(c[i]) > cm) cm = fabsf(c[i]);
    float sc = cm > 1e-6f ? (127.0f / cm) : 1.0f;
    int vals[16];
    for (int i = 0; i < 16; i++) {
        int v = (int)lroundf(c[i] * sc);
        if (v < -127) v = -127;
        if (v > 127)  v = 127;
        vals[i] = v;
    }
    for (int i = 1; i < 16; i++)
        if (vals[i] <= vals[i - 1]) vals[i] = vals[i - 1] + 1;
    if (vals[15] > 127) {
        vals[15] = 127;
        for (int i = 14; i >= 0; i--)
            if (vals[i] >= vals[i + 1]) vals[i] = vals[i + 1] - 1;
    }
    for (int i = 0; i < 16; i++) out_lut[i] = (int8_t)vals[i];
}

/* Convert one 2D slice [d, k] of `type` into a Q4T buffer `dst` (size = q4t_tensor_bytes(d, k)). */
static void convert_slice_to_q4t(uint32_t type, const uint8_t *src, size_t rb,
                                 int d, int k, const int8_t *custom_lut, uint8_t *dst) {
    const int8_t *lut = custom_lut ? custom_lut
                      : (type == GGML_IQ3_XXS || type == GGML_IQ3_S) ? q4t_iq3xxs_lut : q4t_default_lut;
    q4t_init_header(dst, d, k, lut);

    int ng = k / 32;
    #pragma omp parallel for schedule(static) if (d >= 64)
    for (int r = 0; r < d; r++) {
        const uint8_t *row = src + (size_t)r * rb;
        uint16_t d_f16[1024];
        uint8_t  idx[32768];
        float    ybuf[32768];

        if (type == GGML_IQ4_NL) {
            for (int g = 0; g < ng; g++) {
                const uint8_t *b = row + (size_t)g * 18;
                memcpy(&d_f16[g], b, 2);
                for (int j = 0; j < 16; j++) {
                    idx[g * 32 + j]      = (uint8_t)(b[2 + j] & 0x0fu);
                    idx[g * 32 + 16 + j] = (uint8_t)(b[2 + j] >> 4);
                }
            }
        } else if (type == GGML_IQ4_XS) {
            int nsb = k / 256;
            for (int s = 0; s < nsb; s++) {
                const uint8_t *b = row + (size_t)s * 136;
                float d_sb = fp16_to_f32(kq_u16(b));
                uint16_t sh = kq_u16(b + 2);
                for (int ib = 0; ib < 8; ib++) {
                    int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
                    d_f16[s * 8 + ib] = q4t_f32_to_f16(d_sb * (float)(ls - 32));
                    const uint8_t *qs = b + 8 + 16 * ib;
                    for (int j = 0; j < 16; j++) {
                        idx[s * 256 + ib * 32 + j]      = (uint8_t)(qs[j] & 0x0fu);
                        idx[s * 256 + ib * 32 + 16 + j] = (uint8_t)(qs[j] >> 4);
                    }
                }
            }
        } else if (type == GGML_IQ3_XXS) {
            int nsb = k / 256;
            for (int s = 0; s < nsb; s++) {
                const uint8_t *b = row + (size_t)s * 98;
                float d_sb = fp16_to_f32(kq_u16(b));
                for (int ib = 0; ib < 8; ib++) {
                    uint32_t a = iq_u32(b + 66 + 4 * ib);
                    float db = d_sb * (0.5f + (float)(a >> 28)) * 0.5f;
                    d_f16[s * 8 + ib] = q4t_f32_to_f16(db);
                    for (int l = 0; l < 4; l++) {
                        uint8_t sg = iq_ksigns((a >> (7 * l)) & 127);
                        uint32_t g1 = iq3xxs_grid[b[2 + 8 * ib + 2 * l]];
                        uint32_t g2 = iq3xxs_grid[b[2 + 8 * ib + 2 * l + 1]];
                        for (int j = 0; j < 4; j++) {
                            int m1 = (int)((g1 >> (8 * j)) & 255);
                            int m2 = (int)((g2 >> (8 * j)) & 255);
                            idx[s * 256 + ib * 32 + 8 * l + j]     = iq3_val_to_idx(m1, (sg >> j) & 1);
                            idx[s * 256 + ib * 32 + 8 * l + 4 + j] = iq3_val_to_idx(m2, (sg >> (4 + j)) & 1);
                        }
                    }
                }
            }
        } else if (type == GGML_IQ3_S) {
            int nsb = k / 256;
            for (int s = 0; s < nsb; s++) {
                const uint8_t *b = row + (size_t)s * 110;
                float d_sb = fp16_to_f32(kq_u16(b));
                for (int ib = 0; ib < 8; ib++) {
                    float db = d_sb * (float)(1 + 2 * ((b[106 + ib / 2] >> (4 * (ib % 2))) & 15));
                    d_f16[s * 8 + ib] = q4t_f32_to_f16(db);
                    int qh = b[66 + ib];
                    for (int l = 0; l < 4; l++) {
                        uint32_t g1 = iq3s_grid[b[2 + 8 * ib + 2 * l] | ((qh << (8 - 2 * l)) & 256)];
                        uint32_t g2 = iq3s_grid[b[2 + 8 * ib + 2 * l + 1] | ((qh << (7 - 2 * l)) & 256)];
                        uint8_t sg = b[74 + 4 * ib + l];
                        for (int j = 0; j < 4; j++) {
                            int m1 = (int)((g1 >> (8 * j)) & 255);
                            int m2 = (int)((g2 >> (8 * j)) & 255);
                            idx[s * 256 + ib * 32 + 8 * l + j]     = iq3_val_to_idx(m1, (sg >> j) & 1);
                            idx[s * 256 + ib * 32 + 8 * l + 4 + j] = iq3_val_to_idx(m2, (sg >> (4 + j)) & 1);
                        }
                    }
                }
            }
        } else {
            dequant_any_row(type, row, k, ybuf);
            quant_row_fp32_lut(ybuf, k, lut, d_f16, idx);
        }

        q4t_pack_row_q4(dst, r, k, d_f16, idx);
    }
}

typedef struct {
    const char *name;
    uint64_t name_len;
    uint32_t n_dims;
    uint64_t ne[4];
    uint32_t in_type;
    uint64_t in_off;
    uint64_t in_size;
    uint64_t in_rb;
    int      convert;
    uint32_t out_type;
    uint64_t out_off;
    uint64_t out_size;
} TensorInfo;

static void write_all(FILE *f, const void *buf, size_t n) {
    if (n == 0) return;
    if (fwrite(buf, 1, n, f) != n) {
        fprintf(stderr, "convert_q4t: write failed: %s\n", strerror(errno));
        exit(1);
    }
}

static void write_zeros(FILE *f, size_t n) {
    static const uint8_t zeros[4096] = { 0 };
    while (n > 0) {
        size_t chunk = n < sizeof(zeros) ? n : sizeof(zeros);
        write_all(f, zeros, chunk);
        n -= chunk;
    }
}

int main(int argc, char **argv) {
    int mode = 1; /* 0 = --all, 1 = --keep-high-prec, 2 = --moe-only */
    int use_lloyd = 1;
    const char *in_path = NULL, *out_path = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--all") == 0) { mode = 0; continue; }
        if (strcmp(argv[i], "--keep-high-prec") == 0) { mode = 1; continue; }
        if (strcmp(argv[i], "--moe-only") == 0) { mode = 2; continue; }
        if (strcmp(argv[i], "--no-lloyd") == 0) { use_lloyd = 0; continue; }
        if (!in_path) in_path = argv[i];
        else if (!out_path) out_path = argv[i];
    }
    if (!in_path || !out_path) {
        fprintf(stderr, "Usage: %s [--keep-high-prec|--moe-only|--all] [--no-lloyd] <input.gguf> <output.q4t.gguf>\n", argv[0]);
        return 1;
    }
    double t_start = now_sec();

    int fd = open(in_path, O_RDONLY);
    if (fd < 0) { fprintf(stderr, "open %s: %s\n", in_path, strerror(errno)); return 1; }
    struct stat st;
    if (fstat(fd, &st) != 0) { fprintf(stderr, "fstat: %s\n", strerror(errno)); return 1; }
    uint64_t fsz = (uint64_t)st.st_size;
    const uint8_t *map = (const uint8_t *)mmap(NULL, (size_t)fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) { fprintf(stderr, "mmap %s: %s\n", in_path, strerror(errno)); return 1; }

    uint64_t pos = 0;
    uint32_t magic = rd_u32(map, &pos);
    if (magic != GGUF_MAGIC) { fprintf(stderr, "%s: not a GGUF file\n", in_path); return 1; }
    uint32_t version = rd_u32(map, &pos);
    uint64_t n_t = rd_u64(map, &pos);
    uint64_t n_kv = rd_u64(map, &pos);

    /* Scan KV section, recording exact byte span and general.alignment offset if present */
    uint64_t kv_start = pos;
    uint32_t in_align = 32;
    int has_align = 0;
    uint64_t align_val_off = 0;
    for (uint64_t i = 0; i < n_kv; i++) {
        uint64_t klen = rd_u64(map, &pos);
        const char *kstr = (const char *)(map + pos);
        pos += klen;
        uint32_t ktype = rd_u32(map, &pos);
        uint32_t et = ktype;
        uint64_t cnt = 1;
        if (ktype == GV_ARR) {
            et = rd_u32(map, &pos);
            cnt = rd_u64(map, &pos);
        }
        uint64_t voff = pos;
        if (et == GV_STR) {
            for (uint64_t j = 0; j < cnt; j++) {
                uint64_t slen = rd_u64(map, &pos);
                pos += slen;
            }
        } else {
            pos += cnt * gv_size[et];
        }
        if (klen == 17 && memcmp(kstr, "general.alignment", 17) == 0 && ktype == GV_U32) {
            memcpy(&in_align, map + voff, 4);
            has_align = 1;
            align_val_off = voff;
        }
    }
    uint64_t kv_end = pos;

    /* Parse tensor table */
    TensorInfo *ts = (TensorInfo *)calloc(n_t, sizeof(TensorInfo));
    for (uint64_t i = 0; i < n_t; i++) {
        ts[i].name_len = rd_u64(map, &pos);
        ts[i].name = (const char *)(map + pos);
        pos += ts[i].name_len;
        ts[i].n_dims = rd_u32(map, &pos);
        for (uint32_t d = 0; d < 4; d++)
            ts[i].ne[d] = (d < ts[i].n_dims) ? rd_u64(map, &pos) : 1;
        ts[i].in_type = rd_u32(map, &pos);
        ts[i].in_off = rd_u64(map, &pos);

        uint64_t rb = 0;
        if (!type_row_bytes(ts[i].in_type, ts[i].ne[0], &rb)) {
            fprintf(stderr, "Unsupported input tensor type %u for %.*s\n",
                    ts[i].in_type, (int)ts[i].name_len, ts[i].name);
            return 1;
        }
        ts[i].in_rb = rb;
        ts[i].in_size = rb * ts[i].ne[1] * ts[i].ne[2] * ts[i].ne[3];
        ts[i].convert = should_convert(ts[i].name, ts[i].name_len, ts[i].n_dims, ts[i].ne, ts[i].in_type, mode);
        if (ts[i].convert) {
            ts[i].out_type = GGML_Q4T;
            uint64_t slice_sz = q4t_tensor_bytes((int)ts[i].ne[1], (int)ts[i].ne[0]);
            ts[i].out_size = slice_sz * ts[i].ne[2];
        } else {
            ts[i].out_type = ts[i].in_type;
            ts[i].out_size = ts[i].in_size;
        }
    }
    uint64_t in_data_off = pos + (in_align - pos % in_align) % in_align;

    /* Compute output offsets (64-byte aligned!) */
    uint32_t out_align = in_align >= 64 ? in_align : 64;
    uint64_t out_n_kv = has_align ? n_kv : (n_kv + 1);
    uint64_t cur_off = 0;
    uint64_t n_conv = 0;
    for (uint64_t i = 0; i < n_t; i++) {
        cur_off = (cur_off + out_align - 1) & ~(uint64_t)(out_align - 1);
        ts[i].out_off = cur_off;
        cur_off += ts[i].out_size;
        if (ts[i].convert) n_conv++;
    }

    printf("convert_q4t: %s -> %s\n", in_path, out_path);
    printf("  tensors: %llu total, %llu converting to GGML_Q4T (align=%u, threads=%d)\n",
           (unsigned long long)n_t, (unsigned long long)n_conv, out_align, omp_get_max_threads());

    FILE *out = fopen(out_path, "wb");
    if (!out) { fprintf(stderr, "open %s: %s\n", out_path, strerror(errno)); return 1; }
    static char io_buf[1 << 20];
    setvbuf(out, io_buf, _IOFBF, sizeof(io_buf));

    /* Write GGUF header */
    write_all(out, &magic, 4);
    write_all(out, &version, 4);
    write_all(out, &n_t, 8);
    write_all(out, &out_n_kv, 8);

    /* Write KV metadata (updating or appending general.alignment = out_align) */
    uint64_t kv_len = kv_end - kv_start;
    uint8_t *kv_copy = (uint8_t *)malloc((size_t)kv_len);
    memcpy(kv_copy, map + kv_start, (size_t)kv_len);
    if (has_align) {
        memcpy(kv_copy + (align_val_off - kv_start), &out_align, 4);
        write_all(out, kv_copy, (size_t)kv_len);
    } else {
        write_all(out, kv_copy, (size_t)kv_len);
        const char *akey = "general.alignment";
        uint64_t alen = 17;
        uint32_t atype = GV_U32;
        write_all(out, &alen, 8);
        write_all(out, akey, 17);
        write_all(out, &atype, 4);
        write_all(out, &out_align, 4);
    }
    free(kv_copy);

    /* Write tensor directory */
    for (uint64_t i = 0; i < n_t; i++) {
        write_all(out, &ts[i].name_len, 8);
        write_all(out, ts[i].name, (size_t)ts[i].name_len);
        write_all(out, &ts[i].n_dims, 4);
        for (uint32_t d = 0; d < ts[i].n_dims; d++)
            write_all(out, &ts[i].ne[d], 8);
        write_all(out, &ts[i].out_type, 4);
        write_all(out, &ts[i].out_off, 8);
    }

    /* Pad header to out_align */
    uint64_t hdr_pos = (uint64_t)ftello(out);
    uint64_t data_pad = (out_align - hdr_pos % out_align) % out_align;
    write_zeros(out, (size_t)data_pad);
    uint64_t out_data_start = hdr_pos + data_pad;

    /* Stream tensor data */
    size_t buf_cap = 64 * 1024 * 1024;
    uint8_t *q4t_buf = (uint8_t *)aligned_alloc(64, buf_cap);
    uint64_t written_data = 0;

    for (uint64_t i = 0; i < n_t; i++) {
        if (ts[i].out_off > written_data) {
            write_zeros(out, (size_t)(ts[i].out_off - written_data));
            written_data = ts[i].out_off;
        }
        const uint8_t *src = map + in_data_off + ts[i].in_off;
        if (!ts[i].convert) {
            write_all(out, src, (size_t)ts[i].in_size);
        } else {
            int k = (int)ts[i].ne[0];
            int d = (int)ts[i].ne[1];
            int n_exp = (int)ts[i].ne[2];
            size_t slice_in = (size_t)ts[i].in_rb * (size_t)d;
            size_t slice_out = q4t_tensor_bytes(d, k);

            int8_t fitted_lut[16];
            const int8_t *lut_ptr = NULL;
            if (use_lloyd && ts[i].in_type != GGML_IQ4_NL && ts[i].in_type != GGML_IQ4_XS &&
                ts[i].in_type != GGML_IQ3_XXS && ts[i].in_type != GGML_IQ3_S) {
                fit_lloyd_max_lut(ts[i].in_type, src, (size_t)ts[i].in_rb, d, k, (uint64_t)n_exp, fitted_lut);
                lut_ptr = fitted_lut;
            }

            if (n_exp == 1) {
                if (slice_out > buf_cap) {
                    free(q4t_buf);
                    buf_cap = (slice_out + 63) & ~(size_t)63;
                    q4t_buf = (uint8_t *)aligned_alloc(64, buf_cap);
                }
                convert_slice_to_q4t(ts[i].in_type, src, (size_t)ts[i].in_rb, d, k, lut_ptr, q4t_buf);
                write_all(out, q4t_buf, slice_out);
            } else {
                /* 3D MoE tensor: convert in chunks of up to 32 experts in parallel to bound RAM */
                int chunk = 32;
                size_t need = (size_t)chunk * slice_out;
                if (need > buf_cap) {
                    free(q4t_buf);
                    buf_cap = (need + 63) & ~(size_t)63;
                    q4t_buf = (uint8_t *)aligned_alloc(64, buf_cap);
                }
                for (int e0 = 0; e0 < n_exp; e0 += chunk) {
                    int en = (n_exp - e0 < chunk) ? (n_exp - e0) : chunk;
                    #pragma omp parallel for schedule(static)
                    for (int ei = 0; ei < en; ei++) {
                        int e = e0 + ei;
                        convert_slice_to_q4t(ts[i].in_type, src + (size_t)e * slice_in,
                                             (size_t)ts[i].in_rb, d, k, lut_ptr,
                                             q4t_buf + (size_t)ei * slice_out);
                    }
                    write_all(out, q4t_buf, (size_t)en * slice_out);
                }
            }
        }
        written_data += ts[i].out_size;
        if ((i + 1) % 64 == 0 || i + 1 == n_t) {
            printf("\r  progress: %llu / %llu tensors (%.2f GiB written)   ",
                   (unsigned long long)(i + 1), (unsigned long long)n_t,
                   (double)(out_data_start + written_data) / (1024.0 * 1024.0 * 1024.0));
            fflush(stdout);
        }
    }
    printf("\n");

    fclose(out);
    free(q4t_buf);
    free(ts);
    munmap((void *)map, (size_t)fsz);

    double dt = now_sec() - t_start;
    printf("Done in %.2f s: %.2f GiB -> %.2f GiB\n",
           dt, (double)fsz / (1024.0 * 1024.0 * 1024.0),
           (double)(out_data_start + written_data) / (1024.0 * 1024.0 * 1024.0));
    return 0;
}
