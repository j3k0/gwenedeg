/* Q4T: SIMD-Native Pre-Tiled 4-Bit Weight Format & Microkernels
 *
 * Designed for direct mmap streaming with ZERO load-time repack on both
 * AVX-512 VNNI (+BW+VL) and AVX2 (+FMA+F16C), with 100% bit-exactness across
 * AVX-512, AVX2, scalar, and all batch sizes (nb = 1, 4, 16, 64, 512, ...).
 *
 * Tile geometry: 16 rows x 64 cols = 1024 weights per tile (two 32-weight groups).
 *   - d0[16]     : 32 bytes  (FP16 scales for cols  0..31, rows 0..15)
 *   - d1[16]     : 32 bytes  (FP16 scales for cols 32..63, rows 0..15)
 *   - qs0[4][64] : 256 bytes (Group 0 nibbles, 4 x 64B cache lines)
 *   - qs1[4][64] : 256 bytes (Group 1 nibbles, 4 x 64B cache lines)
 * Total: 576 bytes = 9 x 64-byte cache lines = 4.50 bits/weight.
 *
 * Within each 64-byte sub-chunk qs_grp[sub][64] (covering 16 rows x 8 cols):
 *   byte (r * 4 + lane), for r in 0..15, lane in 0..3:
 *     low  nibble (& 0x0F) = 4-bit LUT index for weight (r, grp*32 + sub*8 + lane)
 *     high nibble (>> 4)   = 4-bit LUT index for weight (r, grp*32 + sub*8 + 4 + lane)
 *
 * This K-interleaved 4-element packing lets BOTH:
 *   - AVX-512 VNNI: 1 aligned 64B load + vpshufb + vpdpbusd (with {1to16} bcast)
 *     accumulate 16 rows directly into 16 int32 lanes with ZERO horizontal reduction.
 *   - AVX2 (+FMA): 2 aligned 32B loads + vpshufb + vpmaddubsw/vpmaddwd
 *     accumulate 8 rows directly into 8 int32 lanes with ZERO horizontal reduction.
 */
#ifndef GWENEDEG_Q4T_KERN_H
#define GWENEDEG_Q4T_KERN_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#ifndef GGML_Q4T
#define GGML_Q4T         200
#endif
#define Q4T_MAGIC_0      'Q'
#define Q4T_MAGIC_1      '4'
#define Q4T_MAGIC_2      'T'
#define Q4T_MAGIC_3      '\0'
#define Q4T_VERSION      1

#define Q4T_FLAG_CUSTOM_LUT 1u

#define Q4T_TILE_M       16
#define Q4T_TILE_K       64
#define Q4T_GROUP_K      32
#define Q4T_TILE_BYTES   576

/* Default 16-entry signed int8 codebook (matches ggml IQ4_NL / IQ4_XS exactly). */
static const int8_t q4t_default_lut[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

/* Signed 16-level codebook matching IQ3_XXS grid values {-15,-13,...,+15}. */
static const int8_t q4t_iq3xxs_lut[16] = {
    -15, -13, -11, -9, -7, -5, -3, -1,
      1,   3,   5,  7,  9, 11, 13, 15
};

typedef struct __attribute__((aligned(64))) {
    uint8_t  magic[4];
    uint16_t version;
    uint16_t flags;
    uint32_t nrows;
    uint32_t ncols;
    int8_t   lut[16];
    uint8_t  reserved[32];
} Q4tHeader;

typedef struct __attribute__((aligned(64))) {
    uint16_t d0[16];      /* offset   0.. 31: FP16 scales for group 0 (cols  0..31) */
    uint16_t d1[16];      /* offset  32.. 63: FP16 scales for group 1 (cols 32..63) */
    uint8_t  qs0[4][64];  /* offset  64..319: group 0 nibbles */
    uint8_t  qs1[4][64];  /* offset 320..575: group 1 nibbles */
} Q4tTile;

_Static_assert(sizeof(Q4tHeader) == 64, "Q4tHeader must be 64 bytes");
_Static_assert(sizeof(Q4tTile) == Q4T_TILE_BYTES, "Q4tTile must be 576 bytes");

static inline int q4t_m_tiles(int m) { return (m + Q4T_TILE_M - 1) / Q4T_TILE_M; }
static inline int q4t_k_tiles(int k) { return (k + Q4T_TILE_K - 1) / Q4T_TILE_K; }

static inline size_t q4t_tensor_bytes(int m, int k) {
    return sizeof(Q4tHeader) + (size_t)q4t_m_tiles(m) * (size_t)q4t_k_tiles(k) * sizeof(Q4tTile);
}

static inline const Q4tTile *q4t_tiles(const uint8_t *buf) {
    return (const Q4tTile *)(buf + sizeof(Q4tHeader));
}

static inline Q4tTile *q4t_tiles_mut(uint8_t *buf) {
    return (Q4tTile *)(buf + sizeof(Q4tHeader));
}

/* Portable IEEE-754 FP16 <-> FP32 conversion (bit-exact with F16C for all normal/subnormal/zero/inf). */
static inline float q4t_f16_to_f32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03ffu;
            f = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7f800000u | (mant << 13);
    } else {
        f = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
#endif
}

static inline uint16_t q4t_f32_to_f16(float f) {
#if defined(__F16C__)
    return (uint16_t)_cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT);
#else
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x007fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        int shift = 14 - exp;
        uint32_t round_bit = 1u << (shift - 1);
        uint32_t half_m = mant >> shift;
        if ((mant & (round_bit - 1)) || (half_m & 1u)) {
            if (mant & round_bit) half_m++;
        }
        return (uint16_t)(sign | half_m);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7bffu);
    uint32_t half_m = mant >> 13;
    uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_m & 1u))) {
        half_m++;
        if (half_m == 0x0400u) { half_m = 0; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7bffu); }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | half_m);
#endif
}

/* Pack a single row's pre-quantized 4-bit indices (len = k) and FP16 scales (len = k/32)
 * into a Q4T tensor buffer at row index r (0 <= r < nrows). */
static inline void q4t_pack_row_q4(uint8_t *buf, int r, int k,
                                   const uint16_t *d_f16, const uint8_t *q4_idx) {
    Q4tTile *tiles = q4t_tiles_mut(buf);
    int kt_n = q4t_k_tiles(k);
    int mt = r / Q4T_TILE_M;
    int rm = r % Q4T_TILE_M;
    for (int kt = 0; kt < kt_n; kt++) {
        Q4tTile *T = &tiles[(size_t)mt * kt_n + kt];
        int c_base = kt * Q4T_TILE_K;
        int g0 = c_base / Q4T_GROUP_K;
        T->d0[rm] = (c_base < k) ? d_f16[g0] : 0;
        T->d1[rm] = (c_base + 32 < k) ? d_f16[g0 + 1] : 0;
        for (int sub = 0; sub < 4; sub++) {
            for (int lane = 0; lane < 4; lane++) {
                int c0 = c_base + sub * 8 + lane;
                int c1 = c0 + 4;
                uint8_t lo0 = (c0 < k) ? (q4_idx[c0] & 0x0fu) : 0u;
                uint8_t hi0 = (c1 < k) ? (q4_idx[c1] & 0x0fu) : 0u;
                T->qs0[sub][rm * 4 + lane] = (uint8_t)(lo0 | (hi0 << 4));

                int c2 = c_base + 32 + sub * 8 + lane;
                int c3 = c2 + 4;
                uint8_t lo1 = (c2 < k) ? (q4_idx[c2] & 0x0fu) : 0u;
                uint8_t hi1 = (c3 < k) ? (q4_idx[c3] & 0x0fu) : 0u;
                T->qs1[sub][rm * 4 + lane] = (uint8_t)(lo1 | (hi1 << 4));
            }
        }
    }
}

/* Initialize a Q4T tensor header (zeroes tile payload). */
static inline void q4t_init_header(uint8_t *buf, int nrows, int ncols, const int8_t *lut) {
    Q4tHeader *H = (Q4tHeader *)buf;
    memset(H, 0, sizeof(Q4tHeader));
    H->magic[0] = Q4T_MAGIC_0;
    H->magic[1] = Q4T_MAGIC_1;
    H->magic[2] = Q4T_MAGIC_2;
    H->magic[3] = Q4T_MAGIC_3;
    H->version  = Q4T_VERSION;
    if (lut) {
        H->flags = Q4T_FLAG_CUSTOM_LUT;
        memcpy(H->lut, lut, 16);
    } else {
        H->flags = 0;
        memcpy(H->lut, q4t_default_lut, 16);
    }
    H->nrows = (uint32_t)nrows;
    H->ncols = (uint32_t)ncols;
    memset(buf + sizeof(Q4tHeader), 0, q4t_tensor_bytes(nrows, ncols) - sizeof(Q4tHeader));
}

/* Lossless conversion of one IQ4_NL row (18 bytes per 32 weights) into Q4T row r. */
static inline void q4t_pack_row_from_iq4_nl(uint8_t *buf, int r, int k, const uint8_t *iq4_nl_row) {
    int ng = k / 32;
    uint16_t d_f16[512];
    uint8_t  idx[16384];
    for (int g = 0; g < ng; g++) {
        const uint8_t *b = iq4_nl_row + (size_t)g * 18;
        memcpy(&d_f16[g], b, 2);
        const uint8_t *qs = b + 2;
        for (int j = 0; j < 16; j++) {
            idx[g * 32 + j]      = (uint8_t)(qs[j] & 0x0fu);
            idx[g * 32 + 16 + j] = (uint8_t)(qs[j] >> 4);
        }
    }
    q4t_pack_row_q4(buf, r, k, d_f16, idx);
}

/* Validate one tensor / expert-slice header against the model's shape. memcpy also permits an unaligned mapping. */
static inline int q4t_header_ok(const uint8_t *buf, uint32_t nrows, uint32_t ncols) {
    Q4tHeader H;
    memcpy(&H, buf, sizeof(H));
    if (H.magic[0] != Q4T_MAGIC_0 || H.magic[1] != Q4T_MAGIC_1 || H.magic[2] != Q4T_MAGIC_2 ||
        H.magic[3] != Q4T_MAGIC_3 || H.version != Q4T_VERSION || H.nrows != nrows || H.ncols != ncols ||
        (H.flags & ~Q4T_FLAG_CUSTOM_LUT)) return 0;
    for (int i = 0; i < 16; i++) if (H.lut[i] < -127) return 0;
    for (int i = 0; i < 32; i++) if (H.reserved[i]) return 0;
    return 1;
}

/* Dequantize row r to exactly the caller's k floats. k comes from the model, never from the file header. */
static inline void q4t_dequant_row(const uint8_t *buf, int r, int k, float *y) {
    const Q4tHeader *H = (const Q4tHeader *)buf;
    const Q4tTile *tiles = q4t_tiles(buf);
    int kt_n = q4t_k_tiles(k);
    int mt = r / Q4T_TILE_M;
    int rm = r % Q4T_TILE_M;
    for (int kt = 0; kt < kt_n; kt++) {
        const Q4tTile *T = &tiles[(size_t)mt * kt_n + kt];
        float d0 = q4t_f16_to_f32(T->d0[rm]);
        float d1 = q4t_f16_to_f32(T->d1[rm]);
        int c_base = kt * Q4T_TILE_K;
        for (int sub = 0; sub < 4; sub++) {
            for (int lane = 0; lane < 4; lane++) {
                uint8_t b0 = T->qs0[sub][rm * 4 + lane];
                int c0 = c_base + sub * 8 + lane;
                if (c0 < k)     y[c0]     = (float)H->lut[b0 & 0x0fu] * d0;
                if (c0 + 4 < k) y[c0 + 4] = (float)H->lut[b0 >> 4]    * d0;

                uint8_t b1 = T->qs1[sub][rm * 4 + lane];
                int c1 = c_base + 32 + sub * 8 + lane;
                if (c1 < k)     y[c1]     = (float)H->lut[b1 & 0x0fu] * d1;
                if (c1 + 4 < k) y[c1 + 4] = (float)H->lut[b1 >> 4]    * d1;
            }
        }
    }
}

/* ============================================================================
 * Quantized Activation Buffer (per-32-element symmetric int8 in [-127, 127])
 * Bit-exact across AVX-512, AVX2, and scalar.
 * ============================================================================ */

typedef struct {
    int8_t  *qx;      /* [nb, qx_stride] 64B-aligned */
    float   *sx;      /* [nb, ng_stride] */
    int32_t *sumx32;  /* [nb, ng_stride] */
    int      nb;
    int      k;
    int      qx_stride;
    int      ng_stride;
    int      fast_act; /* 1 if quantized to [-31, 31] (--fast-act AVX2 M=2 deferred vpmaddwd) */
} Q4tAct;

#if defined(__AVX2__) && defined(__F16C__) && !defined(__AVX512VNNI__) && !defined(GWENEDEG_GENERIC)
static int q4t_fast_act_flag = -1;
static inline void q4t_set_fast_act(int v) { q4t_fast_act_flag = v ? 1 : 0; }
static inline int q4t_fast_act_enabled(void) {
    if (q4t_fast_act_flag < 0) {
        const char *e = getenv("GWENEDEG_FAST_ACT");
        q4t_fast_act_flag = (e && e[0] == '1') ? 1 : 0;
    }
    return q4t_fast_act_flag;
}
#else
static inline void q4t_set_fast_act(int v) { (void)v; }
static inline int q4t_fast_act_enabled(void) { return 0; }
#endif

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("no-associative-math", "no-reciprocal-math")
#endif

static inline void q4t_quant_row_scalar(const float *x, int k, int8_t *qx, float *sx, int32_t *sumx32) {
    int ng = k / Q4T_GROUP_K;
    for (int g = 0; g < ng; g++) {
        const float *xg = x + (size_t)g * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float a = fabsf(xg[j]);
            if (a > amax) amax = a;
        }
        if (amax == 0.0f) {
            sx[g] = 0.0f;
            sumx32[g] = 0;
            memset(qx + (size_t)g * 32, 0, 32);
            continue;
        }
        float d = amax / 127.0f;
        float id = 127.0f / amax;
        sx[g] = d;
        int32_t s = 0;
        for (int j = 0; j < 32; j++) {
            int v = (int)nearbyintf(xg[j] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            qx[g * 32 + j] = (int8_t)v;
            s += v;
        }
        sumx32[g] = s;
    }
}

static inline void q4t_quant_row(const float *x, int k, int8_t *qx, float *sx, int32_t *sumx32) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && !defined(GWENEDEG_GENERIC)
    const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
    const __m512i c_min = _mm512_set1_epi32(-127);
    const __m512i c_max = _mm512_set1_epi32(127);
    const int ng = k / Q4T_GROUP_K;
    for (int g = 0; g < ng; g++) {
        const float *xg = x + (size_t)g * 32;
        __m512 v0 = _mm512_loadu_ps(xg);
        __m512 v1 = _mm512_loadu_ps(xg + 16);
        float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_and_ps(v0, abs_mask),
                                                        _mm512_and_ps(v1, abs_mask)));
        if (amax == 0.0f) {
            sx[g] = 0.0f;
            sumx32[g] = 0;
            _mm256_storeu_si256((__m256i *)(qx + (size_t)g * 32), _mm256_setzero_si256());
            continue;
        }
        sx[g] = amax / 127.0f;
        __m512 vid = _mm512_set1_ps(127.0f / amax);
        __m512i q0 = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v0, vid)), c_min), c_max);
        __m512i q1 = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v1, vid)), c_min), c_max);
        sumx32[g] = _mm512_reduce_add_epi32(_mm512_add_epi32(q0, q1));
        _mm_storeu_si128((__m128i *)(qx + (size_t)g * 32),      _mm512_cvtepi32_epi8(q0));
        _mm_storeu_si128((__m128i *)(qx + (size_t)g * 32 + 16), _mm512_cvtepi32_epi8(q1));
    }
#elif defined(__AVX2__) && !defined(GWENEDEG_GENERIC)
    const int fa = q4t_fast_act_enabled();
    const float qmf = fa ? 31.0f : 127.0f;
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256i c_min = _mm256_set1_epi32(fa ? -31 : -127);
    const __m256i c_max = _mm256_set1_epi32(fa ? 31 : 127);
    const int ng = k / Q4T_GROUP_K;
    for (int g = 0; g < ng; g++) {
        const float *xg = x + (size_t)g * 32;
        __m256 v0 = _mm256_loadu_ps(xg);
        __m256 v1 = _mm256_loadu_ps(xg + 8);
        __m256 v2 = _mm256_loadu_ps(xg + 16);
        __m256 v3 = _mm256_loadu_ps(xg + 24);
        __m256 m01 = _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask));
        __m256 m23 = _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask));
        __m256 m = _mm256_max_ps(m01, m23);
        __m128 ml = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        ml = _mm_max_ps(ml, _mm_movehl_ps(ml, ml));
        float amax = _mm_cvtss_f32(_mm_max_ss(ml, _mm_shuffle_ps(ml, ml, 1)));
        if (amax == 0.0f) {
            sx[g] = 0.0f;
            sumx32[g] = 0;
            _mm256_storeu_si256((__m256i *)(qx + (size_t)g * 32), _mm256_setzero_si256());
            continue;
        }
        sx[g] = amax / qmf;
        __m256 vid = _mm256_set1_ps(qmf / amax);
        __m256i q0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v0, vid)), c_min), c_max);
        __m256i q1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v1, vid)), c_min), c_max);
        __m256i q2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v2, vid)), c_min), c_max);
        __m256i q3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v3, vid)), c_min), c_max);
        __m256i s256 = _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3));
        __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(s256), _mm256_extracti128_si256(s256, 1));
        s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
        s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 4));
        sumx32[g] = _mm_cvtsi128_si32(s128);
        __m256i p01 = _mm256_packs_epi32(q0, q1);
        __m256i p23 = _mm256_packs_epi32(q2, q3);
        p01 = _mm256_permute4x64_epi64(p01, 0xd8);
        p23 = _mm256_permute4x64_epi64(p23, 0xd8);
        __m256i packed = _mm256_packs_epi16(p01, p23);
        packed = _mm256_permute4x64_epi64(packed, 0xd8);
        _mm256_storeu_si256((__m256i *)(qx + (size_t)g * 32), packed);
    }
#else
    q4t_quant_row_scalar(x, k, qx, sx, sumx32);
#endif
}

static inline void q4t_act_alloc(Q4tAct *A, int nb, int k) {
    A->nb = nb;
    A->k = k;
    int qxs = (k + 63) & ~63;
    if ((qxs & 511) == 0) qxs += 64; /* avoid L1d 8-way set thrashing on power-of-2 K (e.g. 2048) */
    A->qx_stride = qxs;
    A->ng_stride = ((k / Q4T_GROUP_K) + 15) & ~15;
    A->fast_act  = 0;
    size_t qx_sz = ((size_t)nb * A->qx_stride + 63) & ~(size_t)63;
    size_t sx_sz = ((size_t)nb * A->ng_stride * sizeof(float) + 63) & ~(size_t)63;
    size_t s3_sz = ((size_t)nb * A->ng_stride * sizeof(int32_t) + 63) & ~(size_t)63;
    A->qx     = (int8_t  *)aligned_alloc(64, qx_sz ? qx_sz : 64);
    A->sx     = (float   *)aligned_alloc(64, sx_sz ? sx_sz : 64);
    A->sumx32 = (int32_t *)aligned_alloc(64, s3_sz ? s3_sz : 64);
}

static inline void q4t_act_free(Q4tAct *A) {
    free(A->qx);
    free(A->sx);
    free(A->sumx32);
    A->qx = NULL; A->sx = NULL; A->sumx32 = NULL;
}

static inline void q4t_act_quantize(Q4tAct *A, const float *x, int ldx) {
    A->fast_act = q4t_fast_act_enabled();
    for (int t = 0; t < A->nb; t++) {
        q4t_quant_row(x + (size_t)t * ldx, A->k,
                      A->qx + (size_t)t * A->qx_stride,
                      A->sx + (size_t)t * A->ng_stride,
                      A->sumx32 + (size_t)t * A->ng_stride);
    }
}

/* ============================================================================
 * Scalar Reference Kernel (bit-exact definition of Q4T arithmetic)
 *
 * For each token t, output row r, group g = 0 .. K/32 - 1 in exact order:
 *   dot = sum_{j=0..31} (int32_t)lut[idx(r, 32*g + j)] * (int32_t)qx[t][32*g + j]
 *   ds  = q4t_f16_to_f32(d[g]) * sx[t][g]
 *   acc = acc + ((float)dot * ds)     // NO FMA contraction, NO reassociation
 * ============================================================================ */

static void q4t_matmul_scalar_range_lim(const uint8_t *wbuf, const Q4tAct *A,
                                        float *out, int ldo, int mt0, int mt1, int m_lim) {
    const Q4tHeader *H = (const Q4tHeader *)wbuf;
    const Q4tTile *tiles = q4t_tiles(wbuf);
    const int m = m_lim < (int)H->nrows ? m_lim : (int)H->nrows;
    const int k = (int)H->ncols;
    const int kt_n = q4t_k_tiles(k);
    const int nb = A->nb;

    for (int mt = mt0; mt < mt1; mt++) {
        int r_base = mt * Q4T_TILE_M;
        int r_lim = (r_base + Q4T_TILE_M <= m) ? Q4T_TILE_M : (m - r_base);
        const Q4tTile *row_tiles = tiles + (size_t)mt * kt_n;
        for (int t = 0; t < nb; t++) {
            const int8_t *qx = A->qx + (size_t)t * A->qx_stride;
            const float  *sx = A->sx + (size_t)t * A->ng_stride;
            float acc[16];
            for (int r = 0; r < 16; r++) acc[r] = 0.0f;

            for (int kt = 0; kt < kt_n; kt++) {
                const Q4tTile *T = &row_tiles[kt];
                int g0 = kt * 2;
                int c_base = kt * 64;

                /* Group 0 */
                {
                    float sx0 = sx[g0];
                    for (int r = 0; r < r_lim; r++) {
                        int32_t dot = 0;
                        for (int sub = 0; sub < 4; sub++) {
                            const int8_t *xs = qx + c_base + sub * 8;
                            for (int lane = 0; lane < 4; lane++) {
                                uint8_t b = T->qs0[sub][r * 4 + lane];
                                dot += (int32_t)H->lut[b & 0x0fu] * (int32_t)xs[lane];
                                dot += (int32_t)H->lut[b >> 4]    * (int32_t)xs[4 + lane];
                            }
                        }
                        float ds = q4t_f16_to_f32(T->d0[r]) * sx0;
                        float term = (float)dot * ds;
                        acc[r] = acc[r] + term;
                    }
                }
                /* Group 1 */
                {
                    float sx1 = sx[g0 + 1];
                    for (int r = 0; r < r_lim; r++) {
                        int32_t dot = 0;
                        for (int sub = 0; sub < 4; sub++) {
                            const int8_t *xs = qx + c_base + 32 + sub * 8;
                            for (int lane = 0; lane < 4; lane++) {
                                uint8_t b = T->qs1[sub][r * 4 + lane];
                                dot += (int32_t)H->lut[b & 0x0fu] * (int32_t)xs[lane];
                                dot += (int32_t)H->lut[b >> 4]    * (int32_t)xs[4 + lane];
                            }
                        }
                        float ds = q4t_f16_to_f32(T->d1[r]) * sx1;
                        float term = (float)dot * ds;
                        acc[r] = acc[r] + term;
                    }
                }
            }
            float *ot = out + (size_t)t * ldo + r_base;
            for (int r = 0; r < r_lim; r++) ot[r] = acc[r];
        }
    }
}

static void q4t_matmul_scalar_range(const uint8_t *wbuf, const Q4tAct *A,
                                    float *out, int ldo, int mt0, int mt1) {
    const Q4tHeader *H = (const Q4tHeader *)wbuf;
    q4t_matmul_scalar_range_lim(wbuf, A, out, ldo, mt0, mt1, (int)H->nrows);
}

/* ============================================================================
 * AVX-512 VNNI (+BW+VL) Microkernels
 *   - GEMV (nb = 1): 16 rows x 1 token, 1 aligned 64B load = 128 weights,
 *     1-instruction vpshufb LUT unpack, 2x vpdpbusd, ZERO horizontal reduction.
 *   - GEMM (nb >= 2): Unpack-once 16 rows x BN tokens (BN = 12, 8, 4, tail),
 *     keeps 16-row weight strip hot in L1d across all token blocks!
 * ============================================================================ */
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512VL__) && !defined(GWENEDEG_GENERIC)

static inline __attribute__((always_inline)) void q4t_avx512_gemv_strip(
    const Q4tTile *row_tiles, int kt_n, __m512i lut_u8,
    const int8_t *qx, const float *sx, const int32_t *sumx32,
    float *ot, int r_lim) {
    const __m512i m0f  = _mm512_set1_epi8(0x0f);
    const __m512i z512 = _mm512_setzero_si512();
    __m512 f_acc = _mm512_setzero_ps();

    for (int kt = 0; kt < kt_n; kt++) {
        const Q4tTile *T = &row_tiles[kt];
        if (kt + 2 < kt_n) {
            _mm_prefetch((const char *)&row_tiles[kt + 2], _MM_HINT_T0);
            _mm_prefetch((const char *)&row_tiles[kt + 2] + 256, _MM_HINT_T0);
        }
        int g0 = kt * 2;
        const int32_t *x32_0 = (const int32_t *)(qx + (size_t)kt * 64);
        const int32_t *x32_1 = x32_0 + 8;

        /* Group 0 (32 cols) */
        __m512i i0 = z512;
        for (int sub = 0; sub < 4; sub++) {
            __m512i raw = _mm512_loadu_si512((const void *)T->qs0[sub]);
            __m512i wlo = _mm512_shuffle_epi8(lut_u8, _mm512_and_si512(raw, m0f));
            __m512i whi = _mm512_shuffle_epi8(lut_u8, _mm512_and_si512(_mm512_srli_epi16(raw, 4), m0f));
            i0 = _mm512_dpbusd_epi32(i0, wlo, _mm512_set1_epi32(x32_0[2 * sub + 0]));
            i0 = _mm512_dpbusd_epi32(i0, whi, _mm512_set1_epi32(x32_0[2 * sub + 1]));
        }
        i0 = _mm512_sub_epi32(i0, _mm512_set1_epi32(sumx32[g0] * 128));
        __m512 d0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)T->d0));
        __m512 ds0 = _mm512_mul_ps(d0, _mm512_set1_ps(sx[g0]));
        f_acc = _mm512_add_ps(f_acc, _mm512_mul_ps(_mm512_cvtepi32_ps(i0), ds0));

        /* Group 1 (32 cols) */
        __m512i i1 = z512;
        for (int sub = 0; sub < 4; sub++) {
            __m512i raw = _mm512_loadu_si512((const void *)T->qs1[sub]);
            __m512i wlo = _mm512_shuffle_epi8(lut_u8, _mm512_and_si512(raw, m0f));
            __m512i whi = _mm512_shuffle_epi8(lut_u8, _mm512_and_si512(_mm512_srli_epi16(raw, 4), m0f));
            i1 = _mm512_dpbusd_epi32(i1, wlo, _mm512_set1_epi32(x32_1[2 * sub + 0]));
            i1 = _mm512_dpbusd_epi32(i1, whi, _mm512_set1_epi32(x32_1[2 * sub + 1]));
        }
        i1 = _mm512_sub_epi32(i1, _mm512_set1_epi32(sumx32[g0 + 1] * 128));
        __m512 d1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)T->d1));
        __m512 ds1 = _mm512_mul_ps(d1, _mm512_set1_ps(sx[g0 + 1]));
        f_acc = _mm512_add_ps(f_acc, _mm512_mul_ps(_mm512_cvtepi32_ps(i1), ds1));
    }

    if (r_lim == 16) {
        _mm512_storeu_ps(ot, f_acc);
    } else {
        __mmask16 mask = (uint16_t)((1u << r_lim) - 1u);
        _mm512_mask_storeu_ps(ot, mask, f_acc);
    }
}

#define Q4T_AVX512_GEMM_BLOCK(BN_VAL) \
static inline __attribute__((always_inline)) void q4t_avx512_gemm_b##BN_VAL( \
    const Q4tTile *row_tiles, int kt_n, __m512i lut_u8, \
    const Q4tAct *A, int b0, float *out, int ldo, int r_base, int r_lim) { \
    const __m512i m0f  = _mm512_set1_epi8(0x0f); \
    const __m512i z512 = _mm512_setzero_si512(); \
    const int8_t  *qxp[BN_VAL]; \
    const float   *sxp[BN_VAL]; \
    const int32_t *s32[BN_VAL]; \
    __m512 f_acc[BN_VAL]; \
    for (int t = 0; t < BN_VAL; t++) { \
        qxp[t] = A->qx     + (size_t)(b0 + t) * A->qx_stride; \
        sxp[t] = A->sx     + (size_t)(b0 + t) * A->ng_stride; \
        s32[t] = A->sumx32 + (size_t)(b0 + t) * A->ng_stride; \
        f_acc[t] = _mm512_setzero_ps(); \
    } \
    for (int kt = 0; kt < kt_n; kt++) { \
        const Q4tTile *T = &row_tiles[kt]; \
        int g0 = kt * 2; \
        size_t xoff0 = (size_t)kt * 64; \
        size_t xoff1 = xoff0 + 32; \
        /* Group 0 */ \
        { \
            __m512i ia[BN_VAL]; \
            for (int t = 0; t < BN_VAL; t++) ia[t] = z512; \
            for (int sub = 0; sub < 4; sub++) { \
                __m512i raw = _mm512_loadu_si512((const void *)T->qs0[sub]); \
                __m512i wlo = _mm512_shuffle_epi8(lut_u8, _mm512_and_si512(raw, m0f)); \
                __m512i whi = _mm512_shuffle_epi8(lut_u8, _mm512_and_si512(_mm512_srli_epi16(raw, 4), m0f)); \
                for (int t = 0; t < BN_VAL; t++) { \
                    const int32_t *xp = (const int32_t *)(qxp[t] + xoff0) + 2 * sub; \
                    ia[t] = _mm512_dpbusd_epi32(ia[t], wlo, _mm512_set1_epi32(xp[0])); \
                    ia[t] = _mm512_dpbusd_epi32(ia[t], whi, _mm512_set1_epi32(xp[1])); \
                } \
            } \
            __m512 d0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)T->d0)); \
            for (int t = 0; t < BN_VAL; t++) { \
                __m512i dot = _mm512_sub_epi32(ia[t], _mm512_set1_epi32(s32[t][g0] * 128)); \
                __m512 ds = _mm512_mul_ps(d0, _mm512_set1_ps(sxp[t][g0])); \
                f_acc[t] = _mm512_add_ps(f_acc[t], _mm512_mul_ps(_mm512_cvtepi32_ps(dot), ds)); \
            } \
        } \
        /* Group 1 */ \
        { \
            __m512i ia[BN_VAL]; \
            for (int t = 0; t < BN_VAL; t++) ia[t] = z512; \
            for (int sub = 0; sub < 4; sub++) { \
                __m512i raw = _mm512_loadu_si512((const void *)T->qs1[sub]); \
                __m512i wlo = _mm512_shuffle_epi8(lut_u8, _mm512_and_si512(raw, m0f)); \
                __m512i whi = _mm512_shuffle_epi8(lut_u8, _mm512_and_si512(_mm512_srli_epi16(raw, 4), m0f)); \
                for (int t = 0; t < BN_VAL; t++) { \
                    const int32_t *xp = (const int32_t *)(qxp[t] + xoff1) + 2 * sub; \
                    ia[t] = _mm512_dpbusd_epi32(ia[t], wlo, _mm512_set1_epi32(xp[0])); \
                    ia[t] = _mm512_dpbusd_epi32(ia[t], whi, _mm512_set1_epi32(xp[1])); \
                } \
            } \
            __m512 d1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)T->d1)); \
            for (int t = 0; t < BN_VAL; t++) { \
                __m512i dot = _mm512_sub_epi32(ia[t], _mm512_set1_epi32(s32[t][g0 + 1] * 128)); \
                __m512 ds = _mm512_mul_ps(d1, _mm512_set1_ps(sxp[t][g0 + 1])); \
                f_acc[t] = _mm512_add_ps(f_acc[t], _mm512_mul_ps(_mm512_cvtepi32_ps(dot), ds)); \
            } \
        } \
    } \
    if (r_lim == 16) { \
        for (int t = 0; t < BN_VAL; t++) \
            _mm512_storeu_ps(out + (size_t)(b0 + t) * ldo + r_base, f_acc[t]); \
    } else { \
        __mmask16 mask = (uint16_t)((1u << r_lim) - 1u); \
        for (int t = 0; t < BN_VAL; t++) \
            _mm512_mask_storeu_ps(out + (size_t)(b0 + t) * ldo + r_base, mask, f_acc[t]); \
    } \
}

Q4T_AVX512_GEMM_BLOCK(12)
Q4T_AVX512_GEMM_BLOCK(8)
Q4T_AVX512_GEMM_BLOCK(4)
Q4T_AVX512_GEMM_BLOCK(2)

static void q4t_matmul_avx512_range_lim(const uint8_t *wbuf, const Q4tAct *A,
                                        float *out, int ldo, int mt0, int mt1, int m_lim) {
    const Q4tHeader *H = (const Q4tHeader *)wbuf;
    const Q4tTile *tiles = q4t_tiles(wbuf);
    const int m = m_lim < (int)H->nrows ? m_lim : (int)H->nrows;
    const int k = (int)H->ncols;
    const int kt_n = q4t_k_tiles(k);
    const int nb = A->nb;

    /* Bias LUT by +128 (XOR 0x80) so entries are unsigned [1..255] for vpdpbusd. */
    const __m128i lut128 = _mm_xor_si128(_mm_loadu_si128((const __m128i *)H->lut),
                                         _mm_set1_epi8((char)0x80));
    const __m512i lut_u8 = _mm512_broadcast_i32x4(lut128);

    if (nb == 1) {
        for (int mt = mt0; mt < mt1; mt++) {
            int r_base = mt * Q4T_TILE_M;
            int r_lim = (r_base + Q4T_TILE_M <= m) ? Q4T_TILE_M : (m - r_base);
            q4t_avx512_gemv_strip(tiles + (size_t)mt * kt_n, kt_n, lut_u8,
                                  A->qx, A->sx, A->sumx32, out + r_base, r_lim);
        }
        return;
    }

    for (int mt = mt0; mt < mt1; mt++) {
        int r_base = mt * Q4T_TILE_M;
        int r_lim = (r_base + Q4T_TILE_M <= m) ? Q4T_TILE_M : (m - r_base);
        const Q4tTile *row_tiles = tiles + (size_t)mt * kt_n;
        int b = 0;
        for (; b + 12 <= nb; b += 12)
            q4t_avx512_gemm_b12(row_tiles, kt_n, lut_u8, A, b, out, ldo, r_base, r_lim);
        for (; b + 8 <= nb; b += 8)
            q4t_avx512_gemm_b8(row_tiles, kt_n, lut_u8, A, b, out, ldo, r_base, r_lim);
        for (; b + 4 <= nb; b += 4)
            q4t_avx512_gemm_b4(row_tiles, kt_n, lut_u8, A, b, out, ldo, r_base, r_lim);
        for (; b + 2 <= nb; b += 2)
            q4t_avx512_gemm_b2(row_tiles, kt_n, lut_u8, A, b, out, ldo, r_base, r_lim);
        if (b < nb) {
            q4t_avx512_gemv_strip(row_tiles, kt_n, lut_u8,
                                  A->qx + (size_t)b * A->qx_stride,
                                  A->sx + (size_t)b * A->ng_stride,
                                  A->sumx32 + (size_t)b * A->ng_stride,
                                  out + (size_t)b * ldo + r_base, r_lim);
        }
    }
}

#endif /* __AVX512VNNI__ */

/* ============================================================================
 * AVX2 (+FMA+F16C) Microkernels
 *   - Uses the EXACT SAME on-disk Q4tTile bytes as AVX-512 VNNI!
 *   - Processes 8 rows (half = 0: bytes 0..31, half = 1: bytes 32..63) per YMM.
 *   - Overflow-free exact int32 dot product via:
 *       vpshufb(lut_i8) + vpshufb(lut_abs) + vpsignb(x, w) + vpmaddubsw + vpmaddwd
 *     Since |w| <= 127 and |x| <= 127, 127*127*2 = 32258 <= 32767 (NEVER saturates!).
 *   - ZERO horizontal reduction! 100% bit-exact with AVX-512 and scalar!
 * ============================================================================ */
#if defined(__AVX2__) && defined(__F16C__) && !defined(GWENEDEG_GENERIC)

static inline __attribute__((always_inline)) void q4t_avx2_store_partial(
    float *dst, __m256 v, int n) {
    if (n >= 8) {
        _mm256_storeu_ps(dst, v);
    } else if (n > 0) {
        float tmp[8];
        _mm256_storeu_ps(tmp, v);
        for (int i = 0; i < n; i++) dst[i] = tmp[i];
    }
}

static void __attribute__((noinline)) q4t_avx2_gemv_16(
    const Q4tTile *row_tiles, int kt_n,
    __m256i lut_i8, __m256i lut_abs,
    const int8_t *qx, const float *sx, float *ot, int n_rows) {
    /* Single-pass 16-row decode kernel: reads each 576 B tile ONCE, shares x broadcasts across both halves! */
    const __m256i m0f    = _mm256_set1_epi8(0x0f);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i z256   = _mm256_setzero_si256();
    __m256 f0 = _mm256_setzero_ps(), f1 = _mm256_setzero_ps();

    for (int kt = 0; kt < kt_n; kt++) {
        const Q4tTile *T = &row_tiles[kt];
        if (kt + 2 < kt_n) {
            const char *pf = (const char *)&row_tiles[kt + 2];
            _mm_prefetch(pf, _MM_HINT_T0);
            _mm_prefetch(pf + 128, _MM_HINT_T0);
            _mm_prefetch(pf + 256, _MM_HINT_T0);
            _mm_prefetch(pf + 384, _MM_HINT_T0);
            _mm_prefetch(pf + 512, _MM_HINT_T0);
        }
        int g0 = kt * 2;
        const int32_t *x32_0 = (const int32_t *)(qx + (size_t)kt * 64);
        const int32_t *x32_1 = x32_0 + 8;

        /* Group 0 */
        __m256i i0_lo = z256, i0_hi = z256;
        for (int sub = 0; sub < 4; sub++) {
            __m256i x0 = _mm256_set1_epi32(x32_0[2 * sub + 0]);
            __m256i x1 = _mm256_set1_epi32(x32_0[2 * sub + 1]);
            __m256i r0 = _mm256_loadu_si256((const __m256i *)(T->qs0[sub]));
            __m256i il0 = _mm256_and_si256(r0, m0f), ih0 = _mm256_and_si256(_mm256_srli_epi16(r0, 4), m0f);
            i0_lo = _mm256_add_epi32(i0_lo, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_shuffle_epi8(lut_abs, il0), _mm256_sign_epi8(x0, _mm256_shuffle_epi8(lut_i8, il0))), ones16));
            i0_lo = _mm256_add_epi32(i0_lo, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_shuffle_epi8(lut_abs, ih0), _mm256_sign_epi8(x1, _mm256_shuffle_epi8(lut_i8, ih0))), ones16));
            __m256i r1 = _mm256_loadu_si256((const __m256i *)(T->qs0[sub] + 32));
            __m256i il1 = _mm256_and_si256(r1, m0f), ih1 = _mm256_and_si256(_mm256_srli_epi16(r1, 4), m0f);
            i0_hi = _mm256_add_epi32(i0_hi, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_shuffle_epi8(lut_abs, il1), _mm256_sign_epi8(x0, _mm256_shuffle_epi8(lut_i8, il1))), ones16));
            i0_hi = _mm256_add_epi32(i0_hi, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_shuffle_epi8(lut_abs, ih1), _mm256_sign_epi8(x1, _mm256_shuffle_epi8(lut_i8, ih1))), ones16));
        }
        __m256 sx0 = _mm256_set1_ps(sx[g0]);
        f0 = _mm256_add_ps(f0, _mm256_mul_ps(_mm256_cvtepi32_ps(i0_lo), _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(T->d0))), sx0)));
        f1 = _mm256_add_ps(f1, _mm256_mul_ps(_mm256_cvtepi32_ps(i0_hi), _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(T->d0 + 8))), sx0)));

        /* Group 1 */
        __m256i i1_lo = z256, i1_hi = z256;
        for (int sub = 0; sub < 4; sub++) {
            __m256i x0 = _mm256_set1_epi32(x32_1[2 * sub + 0]);
            __m256i x1 = _mm256_set1_epi32(x32_1[2 * sub + 1]);
            __m256i r0 = _mm256_loadu_si256((const __m256i *)(T->qs1[sub]));
            __m256i il0 = _mm256_and_si256(r0, m0f), ih0 = _mm256_and_si256(_mm256_srli_epi16(r0, 4), m0f);
            i1_lo = _mm256_add_epi32(i1_lo, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_shuffle_epi8(lut_abs, il0), _mm256_sign_epi8(x0, _mm256_shuffle_epi8(lut_i8, il0))), ones16));
            i1_lo = _mm256_add_epi32(i1_lo, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_shuffle_epi8(lut_abs, ih0), _mm256_sign_epi8(x1, _mm256_shuffle_epi8(lut_i8, ih0))), ones16));
            __m256i r1 = _mm256_loadu_si256((const __m256i *)(T->qs1[sub] + 32));
            __m256i il1 = _mm256_and_si256(r1, m0f), ih1 = _mm256_and_si256(_mm256_srli_epi16(r1, 4), m0f);
            i1_hi = _mm256_add_epi32(i1_hi, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_shuffle_epi8(lut_abs, il1), _mm256_sign_epi8(x0, _mm256_shuffle_epi8(lut_i8, il1))), ones16));
            i1_hi = _mm256_add_epi32(i1_hi, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_shuffle_epi8(lut_abs, ih1), _mm256_sign_epi8(x1, _mm256_shuffle_epi8(lut_i8, ih1))), ones16));
        }
        __m256 sx1 = _mm256_set1_ps(sx[g0 + 1]);
        f0 = _mm256_add_ps(f0, _mm256_mul_ps(_mm256_cvtepi32_ps(i1_lo), _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(T->d1))), sx1)));
        f1 = _mm256_add_ps(f1, _mm256_mul_ps(_mm256_cvtepi32_ps(i1_hi), _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(T->d1 + 8))), sx1)));
    }
    q4t_avx2_store_partial(ot, f0, n_rows > 8 ? 8 : n_rows);
    if (n_rows > 8) q4t_avx2_store_partial(ot + 8, f1, n_rows - 8);
}

/* Ultra-fast --fast-act 8x8 Q4T AVX2 microkernel (|x| <= 31):
 * lut_u8 = (uint8_t)(lut + 128) in [0, 255] -> 2*2*255*31 = 31620 <= 32767:
 * M=2 deferred vpmaddwd, ZERO vpsignb, 1 vpshufb, 8x8! Bit-exact with scalar for |x| <= 31. */
static void __attribute__((noinline)) q4t_avx2_fast_k8(
    const Q4tTile *row_tiles, int kt0, int kt1, int half,
    __m256i lut_u8, const Q4tAct *A, int b0, float acc[32][16], int a_off) {
    const __m256i m0f    = _mm256_set1_epi8(0x0f);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const int h_off = half * 32, d_off = half * 8;
    const int8_t  *qp[8];
    const float   *sp[8];
    const int32_t *s3[8];
    for (int t = 0; t < 8; t++) {
        qp[t] = A->qx     + (size_t)(b0 + t) * A->qx_stride;
        sp[t] = A->sx     + (size_t)(b0 + t) * A->ng_stride;
        s3[t] = A->sumx32 + (size_t)(b0 + t) * A->ng_stride;
    }
    for (int kt = kt0; kt < kt1; kt++) {
        const Q4tTile *T = &row_tiles[kt];
        int g0 = kt * 2;
        for (int grp = 0; grp < 2; grp++) {
            const uint8_t (*qsp)[64] = grp ? T->qs1 : T->qs0;
            size_t xoff = (size_t)kt * 64 + (size_t)grp * 32;
            int gg = g0 + grp;
            __m256i ia0 = _mm256_set1_epi32(-128 * s3[0][gg]), ia1 = _mm256_set1_epi32(-128 * s3[1][gg]);
            __m256i ia2 = _mm256_set1_epi32(-128 * s3[2][gg]), ia3 = _mm256_set1_epi32(-128 * s3[3][gg]);
            __m256i ia4 = _mm256_set1_epi32(-128 * s3[4][gg]), ia5 = _mm256_set1_epi32(-128 * s3[5][gg]);
            __m256i ia6 = _mm256_set1_epi32(-128 * s3[6][gg]), ia7 = _mm256_set1_epi32(-128 * s3[7][gg]);
#if defined(__GNUC__) && !defined(__clang__)
            #pragma GCC unroll 1
#endif
            for (int sub = 0; sub < 4; sub++) {
                __m256i raw = _mm256_loadu_si256((const __m256i *)(qsp[sub] + h_off));
                __m256i w0 = _mm256_shuffle_epi8(lut_u8, _mm256_and_si256(raw, m0f));
                __m256i w1 = _mm256_shuffle_epi8(lut_u8, _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f));
                size_t xo = xoff + (size_t)sub * 8;
                int32_t va, vb;
                memcpy(&va, qp[0]+xo, 4); memcpy(&vb, qp[0]+xo+4, 4); ia0 = _mm256_add_epi32(ia0, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, _mm256_set1_epi32(va)), _mm256_maddubs_epi16(w1, _mm256_set1_epi32(vb))), ones16));
                memcpy(&va, qp[1]+xo, 4); memcpy(&vb, qp[1]+xo+4, 4); ia1 = _mm256_add_epi32(ia1, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, _mm256_set1_epi32(va)), _mm256_maddubs_epi16(w1, _mm256_set1_epi32(vb))), ones16));
                memcpy(&va, qp[2]+xo, 4); memcpy(&vb, qp[2]+xo+4, 4); ia2 = _mm256_add_epi32(ia2, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, _mm256_set1_epi32(va)), _mm256_maddubs_epi16(w1, _mm256_set1_epi32(vb))), ones16));
                memcpy(&va, qp[3]+xo, 4); memcpy(&vb, qp[3]+xo+4, 4); ia3 = _mm256_add_epi32(ia3, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, _mm256_set1_epi32(va)), _mm256_maddubs_epi16(w1, _mm256_set1_epi32(vb))), ones16));
                memcpy(&va, qp[4]+xo, 4); memcpy(&vb, qp[4]+xo+4, 4); ia4 = _mm256_add_epi32(ia4, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, _mm256_set1_epi32(va)), _mm256_maddubs_epi16(w1, _mm256_set1_epi32(vb))), ones16));
                memcpy(&va, qp[5]+xo, 4); memcpy(&vb, qp[5]+xo+4, 4); ia5 = _mm256_add_epi32(ia5, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, _mm256_set1_epi32(va)), _mm256_maddubs_epi16(w1, _mm256_set1_epi32(vb))), ones16));
                memcpy(&va, qp[6]+xo, 4); memcpy(&vb, qp[6]+xo+4, 4); ia6 = _mm256_add_epi32(ia6, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, _mm256_set1_epi32(va)), _mm256_maddubs_epi16(w1, _mm256_set1_epi32(vb))), ones16));
                memcpy(&va, qp[7]+xo, 4); memcpy(&vb, qp[7]+xo+4, 4); ia7 = _mm256_add_epi32(ia7, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, _mm256_set1_epi32(va)), _mm256_maddubs_epi16(w1, _mm256_set1_epi32(vb))), ones16));
            }
            __m256 dv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)((grp ? T->d1 : T->d0) + d_off)));
            _mm256_storeu_ps(&acc[a_off + 0][d_off], _mm256_add_ps(_mm256_loadu_ps(&acc[a_off + 0][d_off]), _mm256_mul_ps(_mm256_cvtepi32_ps(ia0), _mm256_mul_ps(dv, _mm256_set1_ps(sp[0][gg])))));
            _mm256_storeu_ps(&acc[a_off + 1][d_off], _mm256_add_ps(_mm256_loadu_ps(&acc[a_off + 1][d_off]), _mm256_mul_ps(_mm256_cvtepi32_ps(ia1), _mm256_mul_ps(dv, _mm256_set1_ps(sp[1][gg])))));
            _mm256_storeu_ps(&acc[a_off + 2][d_off], _mm256_add_ps(_mm256_loadu_ps(&acc[a_off + 2][d_off]), _mm256_mul_ps(_mm256_cvtepi32_ps(ia2), _mm256_mul_ps(dv, _mm256_set1_ps(sp[2][gg])))));
            _mm256_storeu_ps(&acc[a_off + 3][d_off], _mm256_add_ps(_mm256_loadu_ps(&acc[a_off + 3][d_off]), _mm256_mul_ps(_mm256_cvtepi32_ps(ia3), _mm256_mul_ps(dv, _mm256_set1_ps(sp[3][gg])))));
            _mm256_storeu_ps(&acc[a_off + 4][d_off], _mm256_add_ps(_mm256_loadu_ps(&acc[a_off + 4][d_off]), _mm256_mul_ps(_mm256_cvtepi32_ps(ia4), _mm256_mul_ps(dv, _mm256_set1_ps(sp[4][gg])))));
            _mm256_storeu_ps(&acc[a_off + 5][d_off], _mm256_add_ps(_mm256_loadu_ps(&acc[a_off + 5][d_off]), _mm256_mul_ps(_mm256_cvtepi32_ps(ia5), _mm256_mul_ps(dv, _mm256_set1_ps(sp[5][gg])))));
            _mm256_storeu_ps(&acc[a_off + 6][d_off], _mm256_add_ps(_mm256_loadu_ps(&acc[a_off + 6][d_off]), _mm256_mul_ps(_mm256_cvtepi32_ps(ia6), _mm256_mul_ps(dv, _mm256_set1_ps(sp[6][gg])))));
            _mm256_storeu_ps(&acc[a_off + 7][d_off], _mm256_add_ps(_mm256_loadu_ps(&acc[a_off + 7][d_off]), _mm256_mul_ps(_mm256_cvtepi32_ps(ia7), _mm256_mul_ps(dv, _mm256_set1_ps(sp[7][gg])))));
        }
    }
}

/* Zero-spill L1d K-blocked 8x6 Q4T AVX2 microkernel: 6 ia + 4 consts + 4 w/x/tmp = 14 YMM (0 spills!).
 * Strict kt0..kt1 order keeps 0-ULP bit-exactness with AVX-512 and scalar. */
static void __attribute__((noinline)) q4t_avx2_k6(
    const Q4tTile *row_tiles, int kt0, int kt1, int half,
    __m256i lut_i8, __m256i lut_abs,
    const Q4tAct *A, int b0, float acc[32][16], int a_off) {
    const __m256i m0f    = _mm256_set1_epi8(0x0f);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i z256   = _mm256_setzero_si256();
    const int h_off = half * 32, d_off = half * 8;
    const int8_t *q0 = A->qx + (size_t)(b0 + 0) * A->qx_stride, *q1 = A->qx + (size_t)(b0 + 1) * A->qx_stride;
    const int8_t *q2 = A->qx + (size_t)(b0 + 2) * A->qx_stride, *q3 = A->qx + (size_t)(b0 + 3) * A->qx_stride;
    const int8_t *q4 = A->qx + (size_t)(b0 + 4) * A->qx_stride, *q5 = A->qx + (size_t)(b0 + 5) * A->qx_stride;
    const float *s0 = A->sx + (size_t)(b0 + 0) * A->ng_stride, *s1 = A->sx + (size_t)(b0 + 1) * A->ng_stride;
    const float *s2 = A->sx + (size_t)(b0 + 2) * A->ng_stride, *s3 = A->sx + (size_t)(b0 + 3) * A->ng_stride;
    const float *s4 = A->sx + (size_t)(b0 + 4) * A->ng_stride, *s5 = A->sx + (size_t)(b0 + 5) * A->ng_stride;
    for (int kt = kt0; kt < kt1; kt++) {
        const Q4tTile *T = &row_tiles[kt];
        int g0 = kt * 2;
        for (int grp = 0; grp < 2; grp++) {
            const uint8_t (*qsp)[64] = grp ? T->qs1 : T->qs0;
            size_t xoff = (size_t)kt * 64 + (size_t)grp * 32;
            __m256i ia0 = z256, ia1 = z256, ia2 = z256, ia3 = z256, ia4 = z256, ia5 = z256;
            for (int sub = 0; sub < 4; sub++) {
                __m256i raw = _mm256_loadu_si256((const __m256i *)(qsp[sub] + h_off));
                __m256i ilo = _mm256_and_si256(raw, m0f);
                __m256i wlo = _mm256_shuffle_epi8(lut_i8, ilo), alo = _mm256_shuffle_epi8(lut_abs, ilo);
                size_t xo = xoff + (size_t)sub * 8;
                int32_t v0, v1, v2, v3, v4, v5;
                memcpy(&v0, q0 + xo, 4); memcpy(&v1, q1 + xo, 4); memcpy(&v2, q2 + xo, 4);
                memcpy(&v3, q3 + xo, 4); memcpy(&v4, q4 + xo, 4); memcpy(&v5, q5 + xo, 4);
                ia0 = _mm256_add_epi32(ia0, _mm256_madd_epi16(_mm256_maddubs_epi16(alo, _mm256_sign_epi8(_mm256_set1_epi32(v0), wlo)), ones16));
                ia1 = _mm256_add_epi32(ia1, _mm256_madd_epi16(_mm256_maddubs_epi16(alo, _mm256_sign_epi8(_mm256_set1_epi32(v1), wlo)), ones16));
                ia2 = _mm256_add_epi32(ia2, _mm256_madd_epi16(_mm256_maddubs_epi16(alo, _mm256_sign_epi8(_mm256_set1_epi32(v2), wlo)), ones16));
                ia3 = _mm256_add_epi32(ia3, _mm256_madd_epi16(_mm256_maddubs_epi16(alo, _mm256_sign_epi8(_mm256_set1_epi32(v3), wlo)), ones16));
                ia4 = _mm256_add_epi32(ia4, _mm256_madd_epi16(_mm256_maddubs_epi16(alo, _mm256_sign_epi8(_mm256_set1_epi32(v4), wlo)), ones16));
                ia5 = _mm256_add_epi32(ia5, _mm256_madd_epi16(_mm256_maddubs_epi16(alo, _mm256_sign_epi8(_mm256_set1_epi32(v5), wlo)), ones16));

                __m256i ihi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f);
                __m256i whi = _mm256_shuffle_epi8(lut_i8, ihi), ahi = _mm256_shuffle_epi8(lut_abs, ihi);
                xo += 4;
                memcpy(&v0, q0 + xo, 4); memcpy(&v1, q1 + xo, 4); memcpy(&v2, q2 + xo, 4);
                memcpy(&v3, q3 + xo, 4); memcpy(&v4, q4 + xo, 4); memcpy(&v5, q5 + xo, 4);
                ia0 = _mm256_add_epi32(ia0, _mm256_madd_epi16(_mm256_maddubs_epi16(ahi, _mm256_sign_epi8(_mm256_set1_epi32(v0), whi)), ones16));
                ia1 = _mm256_add_epi32(ia1, _mm256_madd_epi16(_mm256_maddubs_epi16(ahi, _mm256_sign_epi8(_mm256_set1_epi32(v1), whi)), ones16));
                ia2 = _mm256_add_epi32(ia2, _mm256_madd_epi16(_mm256_maddubs_epi16(ahi, _mm256_sign_epi8(_mm256_set1_epi32(v2), whi)), ones16));
                ia3 = _mm256_add_epi32(ia3, _mm256_madd_epi16(_mm256_maddubs_epi16(ahi, _mm256_sign_epi8(_mm256_set1_epi32(v3), whi)), ones16));
                ia4 = _mm256_add_epi32(ia4, _mm256_madd_epi16(_mm256_maddubs_epi16(ahi, _mm256_sign_epi8(_mm256_set1_epi32(v4), whi)), ones16));
                ia5 = _mm256_add_epi32(ia5, _mm256_madd_epi16(_mm256_maddubs_epi16(ahi, _mm256_sign_epi8(_mm256_set1_epi32(v5), whi)), ones16));
            }
            __m256 dv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)((grp ? T->d1 : T->d0) + d_off)));
            int gg = g0 + grp;
            _mm256_storeu_ps(&acc[a_off + 0][d_off], _mm256_add_ps(_mm256_loadu_ps(&acc[a_off + 0][d_off]), _mm256_mul_ps(_mm256_cvtepi32_ps(ia0), _mm256_mul_ps(dv, _mm256_set1_ps(s0[gg])))));
            _mm256_storeu_ps(&acc[a_off + 1][d_off], _mm256_add_ps(_mm256_loadu_ps(&acc[a_off + 1][d_off]), _mm256_mul_ps(_mm256_cvtepi32_ps(ia1), _mm256_mul_ps(dv, _mm256_set1_ps(s1[gg])))));
            _mm256_storeu_ps(&acc[a_off + 2][d_off], _mm256_add_ps(_mm256_loadu_ps(&acc[a_off + 2][d_off]), _mm256_mul_ps(_mm256_cvtepi32_ps(ia2), _mm256_mul_ps(dv, _mm256_set1_ps(s2[gg])))));
            _mm256_storeu_ps(&acc[a_off + 3][d_off], _mm256_add_ps(_mm256_loadu_ps(&acc[a_off + 3][d_off]), _mm256_mul_ps(_mm256_cvtepi32_ps(ia3), _mm256_mul_ps(dv, _mm256_set1_ps(s3[gg])))));
            _mm256_storeu_ps(&acc[a_off + 4][d_off], _mm256_add_ps(_mm256_loadu_ps(&acc[a_off + 4][d_off]), _mm256_mul_ps(_mm256_cvtepi32_ps(ia4), _mm256_mul_ps(dv, _mm256_set1_ps(s4[gg])))));
            _mm256_storeu_ps(&acc[a_off + 5][d_off], _mm256_add_ps(_mm256_loadu_ps(&acc[a_off + 5][d_off]), _mm256_mul_ps(_mm256_cvtepi32_ps(ia5), _mm256_mul_ps(dv, _mm256_set1_ps(s5[gg])))));
        }
    }
}

static void __attribute__((noinline)) q4t_avx2_krem(
    const Q4tTile *row_tiles, int kt0, int kt1, int half,
    __m256i lut_i8, __m256i lut_abs,
    const Q4tAct *A, int b0, int nc, float acc[32][16], int a_off) {
    const __m256i m0f    = _mm256_set1_epi8(0x0f);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i z256   = _mm256_setzero_si256();
    const int h_off = half * 32, d_off = half * 8;
    const int8_t *qxp[7]; const float *sxp[7];
    for (int t = 0; t < nc; t++) {
        qxp[t] = A->qx + (size_t)(b0 + t) * A->qx_stride;
        sxp[t] = A->sx + (size_t)(b0 + t) * A->ng_stride;
    }
    for (int kt = kt0; kt < kt1; kt++) {
        const Q4tTile *T = &row_tiles[kt];
        int g0 = kt * 2;
        for (int grp = 0; grp < 2; grp++) {
            const uint8_t (*qsp)[64] = grp ? T->qs1 : T->qs0;
            size_t xoff = (size_t)kt * 64 + (size_t)grp * 32;
            __m256i ia[7];
            for (int t = 0; t < nc; t++) ia[t] = z256;
            for (int sub = 0; sub < 4; sub++) {
                __m256i raw = _mm256_loadu_si256((const __m256i *)(qsp[sub] + h_off));
                __m256i ilo = _mm256_and_si256(raw, m0f);
                __m256i wlo = _mm256_shuffle_epi8(lut_i8, ilo), alo = _mm256_shuffle_epi8(lut_abs, ilo);
                size_t xo = xoff + (size_t)sub * 8;
                for (int t = 0; t < nc; t++) {
                    int32_t xv; memcpy(&xv, qxp[t] + xo, 4);
                    ia[t] = _mm256_add_epi32(ia[t], _mm256_madd_epi16(_mm256_maddubs_epi16(alo, _mm256_sign_epi8(_mm256_set1_epi32(xv), wlo)), ones16));
                }
                __m256i ihi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f);
                __m256i whi = _mm256_shuffle_epi8(lut_i8, ihi), ahi = _mm256_shuffle_epi8(lut_abs, ihi);
                xo += 4;
                for (int t = 0; t < nc; t++) {
                    int32_t xv; memcpy(&xv, qxp[t] + xo, 4);
                    ia[t] = _mm256_add_epi32(ia[t], _mm256_madd_epi16(_mm256_maddubs_epi16(ahi, _mm256_sign_epi8(_mm256_set1_epi32(xv), whi)), ones16));
                }
            }
            __m256 dv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)((grp ? T->d1 : T->d0) + d_off)));
            int gg = g0 + grp;
            for (int t = 0; t < nc; t++) {
                __m256 prev = _mm256_loadu_ps(&acc[a_off + t][d_off]);
                _mm256_storeu_ps(&acc[a_off + t][d_off],
                    _mm256_add_ps(prev, _mm256_mul_ps(_mm256_cvtepi32_ps(ia[t]), _mm256_mul_ps(dv, _mm256_set1_ps(sxp[t][gg])))));
            }
        }
    }
}

static void q4t_matmul_avx2_range_lim(const uint8_t *wbuf, const Q4tAct *A,
                                      float *out, int ldo, int mt0, int mt1, int m_lim) {
    const Q4tHeader *H = (const Q4tHeader *)wbuf;
    const Q4tTile *tiles = q4t_tiles(wbuf);
    const int m = m_lim < (int)H->nrows ? m_lim : (int)H->nrows;
    const int k = (int)H->ncols;
    const int kt_n = q4t_k_tiles(k);
    const int nb = A->nb;

    const __m128i lut128 = _mm_loadu_si128((const __m128i *)H->lut);
    const __m256i lut_i8 = _mm256_broadcastsi128_si256(lut128);
    const __m256i lut_abs = _mm256_abs_epi8(lut_i8);

    if (nb == 1) {
        for (int mt = mt0; mt < mt1; mt++) {
            int r_base = mt * Q4T_TILE_M;
            int r_lim = (r_base + Q4T_TILE_M <= m) ? Q4T_TILE_M : (m - r_base);
            q4t_avx2_gemv_16(tiles + (size_t)mt * kt_n, kt_n, lut_i8, lut_abs, A->qx, A->sx, out + r_base, r_lim);
        }
        return;
    }

    /* L1d K-blocking: 24 tiles x 576 B = 13.8 KB stays 100% L1-resident across T_BLK tokens! */
    const int fa = (A->fast_act || q4t_fast_act_enabled()) && A->sumx32;
    const __m256i lut_u8 = _mm256_xor_si256(lut_i8, _mm256_set1_epi8((char)0x80));
    const int KT_BLK = 24;
    const int T_BLK = fa ? 32 : 24;
    float acc[32][16] __attribute__((aligned(32)));
    for (int mt = mt0; mt < mt1; mt++) {
        int r_base = mt * Q4T_TILE_M;
        int r_lim = (r_base + Q4T_TILE_M <= m) ? Q4T_TILE_M : (m - r_base);
        int nh = r_lim > 8 ? 2 : 1;
        const Q4tTile *row_tiles = tiles + (size_t)mt * kt_n;
        for (int b0 = 0; b0 < nb; b0 += T_BLK) {
            int bn = nb - b0 < T_BLK ? nb - b0 : T_BLK;
            memset(acc, 0, (size_t)bn * 16 * sizeof(float));
            for (int kt0 = 0; kt0 < kt_n; kt0 += KT_BLK) {
                int kt1 = kt0 + KT_BLK < kt_n ? kt0 + KT_BLK : kt_n;
                for (int half = 0; half < nh; half++) {
                    int bo = 0;
                    if (fa) {
                        for (; bo + 8 <= bn; bo += 8)
                            q4t_avx2_fast_k8(row_tiles, kt0, kt1, half, lut_u8, A, b0 + bo, acc, bo);
                    } else {
                        for (; bo + 6 <= bn; bo += 6)
                            q4t_avx2_k6(row_tiles, kt0, kt1, half, lut_i8, lut_abs, A, b0 + bo, acc, bo);
                    }
                    if (bo < bn)
                        q4t_avx2_krem(row_tiles, kt0, kt1, half, lut_i8, lut_abs, A, b0 + bo, bn - bo, acc, bo);
                }
            }
            for (int t = 0; t < bn; t++)
                memcpy(out + (size_t)(b0 + t) * ldo + r_base, acc[t], (size_t)r_lim * sizeof(float));
        }
    }
}

#endif /* __AVX2__ && __F16C__ */

/* Unified ISA dispatch for row-tile range [mt0, mt1), clamped to m_lim rows. */
static inline void q4t_matmul_range_lim(const uint8_t *wbuf, const Q4tAct *A,
                                        float *out, int ldo, int mt0, int mt1, int m_lim) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512VL__) && !defined(GWENEDEG_GENERIC)
    q4t_matmul_avx512_range_lim(wbuf, A, out, ldo, mt0, mt1, m_lim);
#elif defined(__AVX2__) && defined(__F16C__) && !defined(GWENEDEG_GENERIC)
    q4t_matmul_avx2_range_lim(wbuf, A, out, ldo, mt0, mt1, m_lim);
#else
    q4t_matmul_scalar_range_lim(wbuf, A, out, ldo, mt0, mt1, m_lim);
#endif
}

static inline void q4t_matmul_range(const uint8_t *wbuf, const Q4tAct *A,
                                    float *out, int ldo, int mt0, int mt1) {
    const Q4tHeader *H = (const Q4tHeader *)wbuf;
    q4t_matmul_range_lim(wbuf, A, out, ldo, mt0, mt1, (int)H->nrows);
}

/* Arbitrary [i0, i1) row-range dispatch on pre-quantized int8 activations (zero allocation).
 * Matches q4e_k_dispatch_qx convention: writes out[(size_t)t * ldo + r] for r in [i0, i1). */
static inline void q4t_matmul_rows_i0i1(const uint8_t *wbuf, int k,
                                        const int8_t *qx, int qx_stride,
                                        const float *sx, int sx_stride,
                                        const int32_t *sumx32,
                                        float *out, int ldo, int nb, int i0, int i1) {
    if (i0 >= i1 || nb <= 0) return;
    Q4tAct A;
    A.qx = (int8_t *)qx;
    A.sx = (float *)sx;
    A.sumx32 = (int32_t *)sumx32;
    A.nb = nb;
    A.k = k;
    A.qx_stride = qx_stride;
    A.ng_stride = sx_stride;
    A.fast_act  = q4t_fast_act_enabled();

    if ((i0 & 15) == 0) {
        int mt0 = i0 >> 4;
        int mt1 = (i1 + 15) >> 4;
        q4t_matmul_range_lim(wbuf, &A, out, ldo, mt0, mt1, i1);
        return;
    }

    /* Rare unaligned i0: handle partial first tile into stack temp, then aligned tiles */
    int mt0 = i0 >> 4;
    int r_base = mt0 << 4;
    int r_start = i0 - r_base;
    int r_end = (r_base + 16 < i1) ? 16 : (i1 - r_base);
    float tbuf[64 * 16];
    for (int b0 = 0; b0 < nb; b0 += 64) {
        int bn = nb - b0 < 64 ? nb - b0 : 64;
        Q4tAct As = A;
        As.qx = A.qx + (size_t)b0 * A.qx_stride;
        As.sx = A.sx + (size_t)b0 * A.ng_stride;
        As.sumx32 = A.sumx32 + (size_t)b0 * A.ng_stride;
        As.nb = bn;
        q4t_matmul_range_lim(wbuf, &As, tbuf - r_base, 16, mt0, mt0 + 1, r_base + 16);
        for (int t = 0; t < bn; t++) {
            float *dst = out + (size_t)(b0 + t) * ldo + r_base;
            const float *src = tbuf + (size_t)t * 16;
            for (int r = r_start; r < r_end; r++) dst[r] = src[r];
        }
    }
    int next_i0 = r_base + 16;
    if (next_i0 < i1) {
        int mt_a = next_i0 >> 4;
        int mt_b = (i1 + 15) >> 4;
        q4t_matmul_range_lim(wbuf, &A, out, ldo, mt_a, mt_b, i1);
    }
}

static inline const char *q4t_active_isa(void) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512VL__) && !defined(GWENEDEG_GENERIC)
    return "AVX-512 VNNI";
#elif defined(__AVX2__) && defined(__F16C__) && !defined(GWENEDEG_GENERIC)
    return "AVX2+F16C";
#else
    return "Scalar";
#endif
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

#endif /* GWENEDEG_Q4T_KERN_H */
