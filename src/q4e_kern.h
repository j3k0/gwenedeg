/* Qwen4 / Qwen3.8-Flash-Next (qwen4exp) SIMD INT8 GEMV/GEMM kernels directly on mmap'd GGUF shards.
 * Covers all 17 quantized matrix formats accepted by q4e_mat_opt:
 *   - 32-element blocks: Q8_0, Q5_0, Q5_1, IQ4_NL
 *   - 256-element super-blocks: Q2_K, Q3_K, Q4_K, Q5_K, Q6_K,
 *                               IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS
 *
 * Two backends (selected automatically at compile time; GWENEDEG_Q4E_FP32=1 falls back to FP32):
 *   1. AVX-512 VNNI (vpdpbusd, 512-bit, 8-token batching, per-256 int32 accumulation + qcache)
 *   2. AVX2 + FMA + F16C (vpmaddubsw + vpmaddwd, 256-bit, 8-token batching, per-256 int32 acc + qcache)
 *
 * Included by src/q4e.h (same translation unit as forward.c).
 */
#ifndef GWENEDEG_Q4E_KERN_H
#define GWENEDEG_Q4E_KERN_H

#include "q4t_kern.h"
#include "q3t_kern.h"

#ifndef MXFP4_BLOCK
enum { GGML_MXFP4 = 39 };
#define MXFP4_BLOCK 17
static inline float mxfp4_e8m0_to_f32_half(uint8_t x) {
    uint32_t bits = x < 2 ? (0x00200000u << x) : ((uint32_t)(x - 1) << 23);
    float r;
    memcpy(&r, &bits, sizeof(r));
    return r;
}
#endif

typedef struct {
    const int8_t  *qx;
    const float   *sx;
    const int32_t *sumx16;
    const int32_t *sumx32;
    int qx_stride;
    int sx_stride;
    int s16_stride;
    int s32_stride;
    int fast_act;
} Q4eQxView;

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__) && !defined(__AVX512VNNI__) && !defined(GWENEDEG_GENERIC)
static int q4e_fast_act_flag = -1;
static inline void q4e_set_fast_act(int v) { q4e_fast_act_flag = v ? 1 : 0; }
static inline int q4e_fast_act_enabled(void) {
    if (q4e_fast_act_flag < 0) {
        const char *e = getenv("GWENEDEG_FAST_ACT");
        q4e_fast_act_flag = (e && e[0] == '1') ? 1 : 0;
    }
    return q4e_fast_act_flag;
}
#else
static inline void q4e_set_fast_act(int v) { (void)v; }
static inline int q4e_fast_act_enabled(void) { return 0; }
#endif

#if (defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512VL__) && !defined(GWENEDEG_GENERIC)) || \
    (defined(__AVX2__) && defined(__FMA__) && defined(__F16C__) && !defined(GWENEDEG_GENERIC))

#define Q4E_VNNI_MAXK 16384
#define Q4E_VNNI_BN   8
#define Q4E_VNNI_CAP  64
#define Q4E_QX_PAD    64

typedef struct {
    uint64_t gen;
    const float *x;
    int ldx, k, bn, qx_stride, fast_act;
    int8_t  qx[Q4E_VNNI_CAP * (Q4E_VNNI_MAXK + Q4E_QX_PAD)];
    float   sx[Q4E_VNNI_CAP][Q4E_VNNI_MAXK / 32];
    int32_t sumx8[Q4E_VNNI_CAP][Q4E_VNNI_MAXK / 8];
    int32_t sumx16[Q4E_VNNI_CAP][Q4E_VNNI_MAXK / 16];
    int32_t sumx32[Q4E_VNNI_CAP][Q4E_VNNI_MAXK / 32];
} Q4eQxCache;

static inline const int8_t *q4e_qx_row(const Q4eQxCache *C, int t) {
    return C->qx + (size_t)t * C->qx_stride;
}

static inline Q4eQxView q4e_qx_view_from_cache(const Q4eQxCache *C) {
    Q4eQxView V;
    V.qx = C->qx;
    V.sx = &C->sx[0][0];
    V.sumx16 = &C->sumx16[0][0];
    V.sumx32 = &C->sumx32[0][0];
    V.qx_stride = C->qx_stride;
    V.sx_stride = Q4E_VNNI_MAXK / 32;
    V.s16_stride = Q4E_VNNI_MAXK / 16;
    V.s32_stride = Q4E_VNNI_MAXK / 32;
    V.fast_act = C->fast_act;
    return V;
}

static __thread uint64_t q4e_thr_qgen = 1;
static __thread Q4eQxCache *q4e_thr_qcache32 = NULL;
static __thread Q4eQxCache *q4e_thr_qcache256 = NULL;

static inline void q4e_vnni_qinv(void) { q4e_thr_qgen++; }
#define Q4E_QINV() q4e_vnni_qinv()

static int q4e_vnni_enabled(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("GWENEDEG_Q4E_FP32");
        on = (e && e[0] && e[0] != '0') ? 0 : 1;
    }
    return on;
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("no-associative-math")
#endif

static inline float q4e_k_f16(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    return fp16_to_f32(h);
#endif
}

static inline int32_t q4e_hsum8_i32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}

static inline float q4e_hsum8_f32(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
}

static inline __m256i q4e_bcast2x4_i32(int32_t s0, int32_t s1) {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi32(s0)), _mm_set1_epi32(s1), 1);
}

static inline __m256i q4e_load_g64x4(uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3) {
    return _mm256_set_epi64x((long long)g3, (long long)g2, (long long)g1, (long long)g0);
}

static inline __m256i q4e_load_g32x8(uint32_t g0, uint32_t g1, uint32_t g2, uint32_t g3,
                                     uint32_t g4, uint32_t g5, uint32_t g6, uint32_t g7) {
    return _mm256_setr_epi32((int)g0, (int)g1, (int)g2, (int)g3, (int)g4, (int)g5, (int)g6, (int)g7);
}

static inline __m256i q4e_q4_unpack32(const uint8_t *qs) {
    const __m128i m0f = _mm_set1_epi8(0x0f);
    __m128i raw = _mm_loadu_si128((const __m128i *)qs);
    __m128i lo4 = _mm_and_si128(raw, m0f);
    __m128i hi4 = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo4), hi4, 1);
}

static inline __m256i q4e_q5_unpack32(uint32_t qh, const uint8_t *qs) {
    const __m128i m0f = _mm_set1_epi8(0x0f);
    const __m128i shuf_b = _mm_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1);
    const __m128i bit_m  = _mm_setr_epi8(1,2,4,8,16,32,64,(char)128, 1,2,4,8,16,32,64,(char)128);
    const __m128i z128   = _mm_setzero_si128();
    const __m128i b16    = _mm_set1_epi8(16);
    __m128i raw = _mm_loadu_si128((const __m128i *)qs);
    __m128i lo4 = _mm_and_si128(raw, m0f);
    __m128i hi4 = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
    __m128i h0  = _mm_shuffle_epi8(_mm_cvtsi32_si128((int)(qh & 0xffffu)), shuf_b);
    __m128i h1  = _mm_shuffle_epi8(_mm_cvtsi32_si128((int)(qh >> 16)), shuf_b);
    h0 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(h0, bit_m), z128), b16);
    h1 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(h1, bit_m), z128), b16);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_or_si128(lo4, h0)), _mm_or_si128(hi4, h1), 1);
}

#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512VL__)
// ============================================================================ AVX-512 VNNI BACKEND (all 17 types)

static inline void q4e_k_quant_x32(const float *x, int k, int8_t *qx, float *sx, int32_t *sumx32) {
    const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
    const int ng = k >> 5;
    for (int g = 0; g < ng; g++) {
        __m512 v0 = _mm512_loadu_ps(x + (size_t)g * 32);
        __m512 v1 = _mm512_loadu_ps(x + (size_t)g * 32 + 16);
        float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_and_ps(v0, abs_mask), _mm512_and_ps(v1, abs_mask)));
        if (amax == 0.0f) {
            sx[g] = 0.0f;
            if (sumx32) sumx32[g] = 0;
            _mm256_storeu_si256((__m256i *)(qx + (size_t)g * 32), _mm256_setzero_si256());
            continue;
        }
        sx[g] = amax * (1.0f / 127.0f);
        __m512 inv = _mm512_set1_ps(127.0f / amax);
        __m512i i0 = _mm512_cvtps_epi32(_mm512_mul_ps(v0, inv));
        __m512i i1 = _mm512_cvtps_epi32(_mm512_mul_ps(v1, inv));
        if (sumx32) sumx32[g] = _mm512_reduce_add_epi32(i0) + _mm512_reduce_add_epi32(i1);
        _mm_storeu_si128((__m128i *)(qx + (size_t)g * 32), _mm512_cvtsepi32_epi8(i0));
        _mm_storeu_si128((__m128i *)(qx + (size_t)g * 32 + 16), _mm512_cvtsepi32_epi8(i1));
    }
}

static inline void q4e_k_quant_x256(const float *x, int k, int8_t *qx, float *sx,
                                    int32_t *sumx8, int32_t *sumx16, int32_t *sumx32) {
    const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
    const int nsb = k >> 8;
    for (int s = 0; s < nsb; s++) {
        const float *xs = x + (size_t)s * 256;
        __m512 m0 = _mm512_setzero_ps(), m1 = _mm512_setzero_ps();
        for (int j = 0; j < 16; j += 2) {
            m0 = _mm512_max_ps(m0, _mm512_and_ps(_mm512_loadu_ps(xs + j * 16), abs_mask));
            m1 = _mm512_max_ps(m1, _mm512_and_ps(_mm512_loadu_ps(xs + (j + 1) * 16), abs_mask));
        }
        float amax = _mm512_reduce_max_ps(_mm512_max_ps(m0, m1));
        if (amax == 0.0f) {
            sx[s] = 0.0f;
            memset(qx + (size_t)s * 256, 0, 256);
            if (sumx8) memset(sumx8 + (size_t)s * 32, 0, 32 * sizeof(int32_t));
            memset(sumx16 + (size_t)s * 16, 0, 16 * sizeof(int32_t));
            memset(sumx32 + (size_t)s * 8, 0, 8 * sizeof(int32_t));
            continue;
        }
        sx[s] = amax * (1.0f / 127.0f);
        __m512 inv = _mm512_set1_ps(127.0f / amax);
        for (int g = 0; g < 8; g++) {
            __m512i i0 = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(xs + g * 32), inv));
            __m512i i1 = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(xs + g * 32 + 16), inv));
            int32_t a0 = q4e_hsum8_i32(_mm512_castsi512_si256(i0));
            int32_t a1 = q4e_hsum8_i32(_mm512_extracti64x4_epi64(i0, 1));
            int32_t a2 = q4e_hsum8_i32(_mm512_castsi512_si256(i1));
            int32_t a3 = q4e_hsum8_i32(_mm512_extracti64x4_epi64(i1, 1));
            if (sumx8) {
                sumx8[s * 32 + 4 * g + 0] = a0;
                sumx8[s * 32 + 4 * g + 1] = a1;
                sumx8[s * 32 + 4 * g + 2] = a2;
                sumx8[s * 32 + 4 * g + 3] = a3;
            }
            sumx16[s * 16 + 2 * g + 0] = a0 + a1;
            sumx16[s * 16 + 2 * g + 1] = a2 + a3;
            sumx32[s * 8 + g] = a0 + a1 + a2 + a3;
            _mm_storeu_si128((__m128i *)(qx + (size_t)s * 256 + g * 32), _mm512_cvtsepi32_epi8(i0));
            _mm_storeu_si128((__m128i *)(qx + (size_t)s * 256 + g * 32 + 16), _mm512_cvtsepi32_epi8(i1));
        }
    }
}

static inline const Q4eQxCache *q4e_k_get_qx32(const float *xb, int ldx, int k, int bn) {
    Q4eQxCache *C = q4e_thr_qcache32; if (!C) C = q4e_thr_qcache32 = calloc(1, sizeof(*C));
    int eff_ldx = bn > 1 ? ldx : 0;
    if (C->gen == q4e_thr_qgen && C->x == xb && C->ldx == eff_ldx && C->k == k && C->bn == bn)
        return C;
    C->gen = q4e_thr_qgen; C->x = xb; C->ldx = eff_ldx; C->k = k; C->bn = bn; C->qx_stride = k + Q4E_QX_PAD;
    for (int t = 0; t < bn; t++)
        q4e_k_quant_x32(xb + (size_t)t * ldx, k, (C->qx + (size_t)t * C->qx_stride), C->sx[t], C->sumx32[t]);
    return C;
}

static inline const Q4eQxCache *q4e_k_get_qx256(const float *xb, int ldx, int k, int bn) {
    Q4eQxCache *C = q4e_thr_qcache256; if (!C) C = q4e_thr_qcache256 = calloc(1, sizeof(*C));
    int eff_ldx = bn > 1 ? ldx : 0;
    if (C->gen == q4e_thr_qgen && C->x == xb && C->ldx == eff_ldx && C->k == k && C->bn == bn)
        return C;
    C->gen = q4e_thr_qgen; C->x = xb; C->ldx = eff_ldx; C->k = k; C->bn = bn; C->qx_stride = k + Q4E_QX_PAD;
    for (int t = 0; t < bn; t++)
        q4e_k_quant_x256(xb + (size_t)t * ldx, k, (C->qx + (size_t)t * C->qx_stride), C->sx[t], C->sumx8[t], C->sumx16[t], C->sumx32[t]);
    return C;
}

static inline __m512i q4e_bcast4x4_i32(int32_t s0, int32_t s1, int32_t s2, int32_t s3) {
    __m128i v0 = _mm_set1_epi32(s0), v1 = _mm_set1_epi32(s1), v2 = _mm_set1_epi32(s2), v3 = _mm_set1_epi32(s3);
    __m256i lo = _mm256_inserti128_si256(_mm256_castsi128_si256(v0), v1, 1);
    __m256i hi = _mm256_inserti128_si256(_mm256_castsi128_si256(v2), v3, 1);
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

static inline __m256i q4e_v512_dp_signed32(__m256i grid_u8, const int8_t *x32, uint32_t sg32) {
    __m256i xv = _mm256_loadu_si256((const __m256i *)x32);
    __m256i sx = _mm256_mask_sub_epi8(xv, (__mmask32)sg32, _mm256_setzero_si256(), xv);
    return _mm256_dpbusd_epi32(_mm256_setzero_si256(), grid_u8, sx);
}

// ---- 1. Q8_0 (32-block)
static inline __attribute__((always_inline)) void q4e_k_q8_0_rows(
    const uint8_t *wb, size_t rb, int k, float *out, int ldo,
    const Q4eQxView *V, int t0, int b, int bn, int r0, int r1) {
    const __m512i c80 = _mm512_set1_epi8((char)0x80);
    const __m512i z512 = _mm512_setzero_si512();
    const int ng = k >> 5, np = ng >> 1;
    const int8_t *qxp[Q4E_VNNI_BN];
    const float *sxp[Q4E_VNNI_BN];
    const int32_t *sum32p[Q4E_VNNI_BN];
    for (int t = 0; t < bn; t++) {
        qxp[t] = V->qx + (size_t)(t0 + t) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + t) * V->sx_stride;
        sum32p[t] = V->sumx32 + (size_t)(t0 + t) * V->s32_stride;
    }
    int i = r0;
    if (bn == 8) {
        for (; i + 1 < r1; i += 2) {
            const uint8_t *rowA = wb + (size_t)i * rb;
            const uint8_t *rowB = rowA + rb;
            __m512 accA[8], accB[8];
            float biasA[8], biasB[8];
            for (int t = 0; t < 8; t++) {
                accA[t] = _mm512_setzero_ps(); accB[t] = _mm512_setzero_ps();
                biasA[t] = 0.0f; biasB[t] = 0.0f;
            }
            for (int p = 0; p < np; p++) {
                const uint8_t *a0 = rowA + (size_t)(2 * p) * Q8_0_BLOCK, *a1 = a0 + Q8_0_BLOCK;
                const uint8_t *b0 = rowB + (size_t)(2 * p) * Q8_0_BLOCK, *b1 = b0 + Q8_0_BLOCK;
                float dA0 = q4e_k_f16(kq_u16(a0)), dA1 = q4e_k_f16(kq_u16(a1));
                float dB0 = q4e_k_f16(kq_u16(b0)), dB1 = q4e_k_f16(kq_u16(b1));
                __m512i wuA = _mm512_xor_si512(_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)(a0 + 2))),
                                                                  _mm256_loadu_si256((const __m256i *)(a1 + 2)), 1), c80);
                __m512i wuB = _mm512_xor_si512(_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)(b0 + 2))),
                                                                  _mm256_loadu_si256((const __m256i *)(b1 + 2)), 1), c80);
                for (int t = 0; t < 8; t++) {
                    __m512i xv = _mm512_loadu_si512((const void *)(qxp[t] + (size_t)p * 64));
                    float s0 = sxp[t][2 * p], s1 = sxp[t][2 * p + 1];
                    float fA0 = dA0 * s0, fA1 = dA1 * s1, fB0 = dB0 * s0, fB1 = dB1 * s1;
                    __m512 dsA = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(fA0)), _mm256_set1_ps(fA1), 1);
                    __m512 dsB = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(fB0)), _mm256_set1_ps(fB1), 1);
                    float sum0 = (float)sum32p[t][2 * p], sum1 = (float)sum32p[t][2 * p + 1];
                    __m512i dpA = _mm512_dpbusd_epi32(z512, wuA, xv);
                    __m512i dpB = _mm512_dpbusd_epi32(z512, wuB, xv);
                    accA[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dpA), dsA, accA[t]);
                    accB[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dpB), dsB, accB[t]);
                    biasA[t] += fA0 * sum0 + fA1 * sum1;
                    biasB[t] += fB0 * sum0 + fB1 * sum1;
                }
            }
            if (ng & 1) {
                int g = ng - 1;
                const uint8_t *a0 = rowA + (size_t)g * Q8_0_BLOCK, *b0 = rowB + (size_t)g * Q8_0_BLOCK;
                float dA0 = q4e_k_f16(kq_u16(a0)), dB0 = q4e_k_f16(kq_u16(b0));
                __m256i wuA = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(a0 + 2)), _mm256_set1_epi8((char)0x80));
                __m256i wuB = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(b0 + 2)), _mm256_set1_epi8((char)0x80));
                for (int t = 0; t < 8; t++) {
                    __m256i xv = _mm256_loadu_si256((const __m256i *)(qxp[t] + (size_t)g * 32));
                    float s0 = sxp[t][g], sum0 = (float)sum32p[t][g];
                    float fA0 = dA0 * s0, fB0 = dB0 * s0;
                    __m512 dpA = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(_mm256_setzero_si256(), wuA, xv))), _mm256_setzero_ps(), 1);
                    __m512 dpB = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(_mm256_setzero_si256(), wuB, xv))), _mm256_setzero_ps(), 1);
                    accA[t] = _mm512_fmadd_ps(dpA, _mm512_set1_ps(fA0), accA[t]);
                    accB[t] = _mm512_fmadd_ps(dpB, _mm512_set1_ps(fB0), accB[t]);
                    biasA[t] += fA0 * sum0;
                    biasB[t] += fB0 * sum0;
                }
            }
            for (int t = 0; t < 8; t++) {
                out[(size_t)(b + t) * ldo + i]     = _mm512_reduce_add_ps(accA[t]) - 128.0f * biasA[t];
                out[(size_t)(b + t) * ldo + i + 1] = _mm512_reduce_add_ps(accB[t]) - 128.0f * biasB[t];
            }
        }
    }
    for (; i < r1; i++) {
        const uint8_t *row = wb + (size_t)i * rb;
        __m512 acc[Q4E_VNNI_BN];
        float bias[Q4E_VNNI_BN];
        for (int t = 0; t < bn; t++) { acc[t] = _mm512_setzero_ps(); bias[t] = 0.0f; }
        for (int p = 0; p < np; p++) {
            const uint8_t *b0 = row + (size_t)(2 * p) * Q8_0_BLOCK, *b1 = b0 + Q8_0_BLOCK;
            float d0 = q4e_k_f16(kq_u16(b0)), d1 = q4e_k_f16(kq_u16(b1));
            __m256i w0 = _mm256_loadu_si256((const __m256i *)(b0 + 2));
            __m256i w1 = _mm256_loadu_si256((const __m256i *)(b1 + 2));
            __m512i wu = _mm512_xor_si512(_mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1), c80);
            for (int t = 0; t < bn; t++) {
                float f0 = d0 * sxp[t][2 * p], f1 = d1 * sxp[t][2 * p + 1];
                __m512i dp = _mm512_dpbusd_epi32(z512, wu, _mm512_loadu_si512((const void *)(qxp[t] + (size_t)p * 64)));
                __m512 ds = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(f0)), _mm256_set1_ps(f1), 1);
                acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), ds, acc[t]);
                bias[t] += f0 * (float)sum32p[t][2 * p] + f1 * (float)sum32p[t][2 * p + 1];
            }
        }
        if (ng & 1) {
            int g = ng - 1;
            const uint8_t *b0 = row + (size_t)g * Q8_0_BLOCK;
            float d0 = q4e_k_f16(kq_u16(b0));
            __m256i wu = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(b0 + 2)), _mm256_set1_epi8((char)0x80));
            for (int t = 0; t < bn; t++) {
                float f0 = d0 * sxp[t][g];
                __m256i dp = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu, _mm256_loadu_si256((const __m256i *)(qxp[t] + (size_t)g * 32)));
                __m512 dp5 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_cvtepi32_ps(dp)), _mm256_setzero_ps(), 1);
                acc[t] = _mm512_fmadd_ps(dp5, _mm512_set1_ps(f0), acc[t]);
                bias[t] += f0 * (float)sum32p[t][g];
            }
        }
        for (int t = 0; t < bn; t++)
            out[(size_t)(b + t) * ldo + i] = _mm512_reduce_add_ps(acc[t]) - 128.0f * bias[t];
    }
}

// Fast unpack-once 4x4 AVX-512 VNNI Q8_0 batched runner (zero spills, eliminates per-chunk fp16 & xor unpack).
static void q4e_k_q8_0_batched(const uint8_t *wb, size_t rb, int k, const Q4eQxView *V,
                               float *out, int ldo, int b_off, int nb, int i0, int i1) {
    const __m512i c80 = _mm512_set1_epi8((char)0x80);
    const __m512i z512 = _mm512_setzero_si512();
    const int ng = k >> 5, np = ng >> 1;
    uint8_t wu[4][8192] __attribute__((aligned(64)));
    float dm[4][256];
    int i = i0;
    for (; i + 3 < i1; i += 4) {
        for (int r = 0; r < 4; r++) {
            const uint8_t *row = wb + (size_t)(i + r) * rb;
            for (int p = 0; p < np; p++) {
                const uint8_t *b0 = row + (size_t)(2 * p) * Q8_0_BLOCK, *b1 = b0 + Q8_0_BLOCK;
                dm[r][2 * p]     = q4e_k_f16(kq_u16(b0));
                dm[r][2 * p + 1] = q4e_k_f16(kq_u16(b1));
                __m512i w = _mm512_xor_si512(_mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)(b0 + 2))),
                    _mm256_loadu_si256((const __m256i *)(b1 + 2)), 1), c80);
                _mm512_store_si512((void *)(wu[r] + (size_t)p * 64), w);
            }
            if (ng & 1) {
                int g = ng - 1;
                const uint8_t *b0 = row + (size_t)g * Q8_0_BLOCK;
                dm[r][g] = q4e_k_f16(kq_u16(b0));
                __m256i w = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(b0 + 2)), _mm256_set1_epi8((char)0x80));
                _mm256_store_si256((__m256i *)(wu[r] + (size_t)g * 32), w);
            }
        }
        int t0 = 0;
        for (; t0 + 3 < nb; t0 += 4) {
            const int8_t *qxp[4]; const float *sxp[4]; const int32_t *sum32p[4];
            for (int t = 0; t < 4; t++) {
                qxp[t] = V->qx + (size_t)(t0 + t) * V->qx_stride;
                sxp[t] = V->sx + (size_t)(t0 + t) * V->sx_stride;
                sum32p[t] = V->sumx32 + (size_t)(t0 + t) * V->s32_stride;
            }
            __m512 acc[4][4];
            float bias[4][4];
            for (int r = 0; r < 4; r++)
                for (int t = 0; t < 4; t++) { acc[r][t] = _mm512_setzero_ps(); bias[r][t] = 0.0f; }
            for (int p = 0; p < np; p++) {
                __m512i w0 = _mm512_load_si512((const void *)(wu[0] + (size_t)p * 64));
                __m512i w1 = _mm512_load_si512((const void *)(wu[1] + (size_t)p * 64));
                __m512i w2 = _mm512_load_si512((const void *)(wu[2] + (size_t)p * 64));
                __m512i w3 = _mm512_load_si512((const void *)(wu[3] + (size_t)p * 64));
                float d00 = dm[0][2*p], d01 = dm[0][2*p+1], d10 = dm[1][2*p], d11 = dm[1][2*p+1];
                float d20 = dm[2][2*p], d21 = dm[2][2*p+1], d30 = dm[3][2*p], d31 = dm[3][2*p+1];
                __m512 dv0 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d00)), _mm256_set1_ps(d01), 1);
                __m512 dv1 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d10)), _mm256_set1_ps(d11), 1);
                __m512 dv2 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d20)), _mm256_set1_ps(d21), 1);
                __m512 dv3 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d30)), _mm256_set1_ps(d31), 1);
                for (int t = 0; t < 4; t++) {
                    __m512i xv = _mm512_loadu_si512((const void *)(qxp[t] + (size_t)p * 64));
                    float s0 = sxp[t][2 * p], s1 = sxp[t][2 * p + 1];
                    __m512 sxv = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(s0)), _mm256_set1_ps(s1), 1);
                    float sum0 = (float)sum32p[t][2 * p], sum1 = (float)sum32p[t][2 * p + 1];
                    acc[0][t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, w0, xv)), _mm512_mul_ps(dv0, sxv), acc[0][t]);
                    bias[0][t] += (d00*s0)*sum0 + (d01*s1)*sum1;
                    acc[1][t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, w1, xv)), _mm512_mul_ps(dv1, sxv), acc[1][t]);
                    bias[1][t] += (d10*s0)*sum0 + (d11*s1)*sum1;
                    acc[2][t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, w2, xv)), _mm512_mul_ps(dv2, sxv), acc[2][t]);
                    bias[2][t] += (d20*s0)*sum0 + (d21*s1)*sum1;
                    acc[3][t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, w3, xv)), _mm512_mul_ps(dv3, sxv), acc[3][t]);
                    bias[3][t] += (d30*s0)*sum0 + (d31*s1)*sum1;
                }
            }
            if (ng & 1) {
                int g = ng - 1;
                for (int r = 0; r < 4; r++) {
                    __m256i wr = _mm256_load_si256((const __m256i *)(wu[r] + (size_t)g * 32));
                    float dr = dm[r][g];
                    for (int t = 0; t < 4; t++) {
                        __m256i xv = _mm256_loadu_si256((const __m256i *)(qxp[t] + (size_t)g * 32));
                        float f0 = dr * sxp[t][g];
                        __m512 dp5 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(_mm256_setzero_si256(), wr, xv))), _mm256_setzero_ps(), 1);
                        acc[r][t] = _mm512_fmadd_ps(dp5, _mm512_set1_ps(f0), acc[r][t]);
                        bias[r][t] += f0 * (float)sum32p[t][g];
                    }
                }
            }
            for (int r = 0; r < 4; r++)
                for (int t = 0; t < 4; t++)
                    out[(size_t)(b_off + t0 + t) * ldo + i + r] = _mm512_reduce_add_ps(acc[r][t]) - 128.0f * bias[r][t];
        }
        if (t0 < nb)
            q4e_k_q8_0_rows(wb, rb, k, out, ldo, V, t0, b_off + t0, nb - t0, i, i + 4);
    }
    if (i < i1) {
        for (int t0 = 0; t0 < nb; t0 += Q4E_VNNI_BN) {
            int bn = nb - t0 < Q4E_VNNI_BN ? nb - t0 : Q4E_VNNI_BN;
            q4e_k_q8_0_rows(wb, rb, k, out, ldo, V, t0, b_off + t0, bn, i, i1);
        }
    }
}

static void q4e_k_q8_0_qx(const uint8_t *wb, size_t rb, int k, const Q4eQxView *V,
                          float *out, int ldo, int nb, int i0, int i1) {
    if (nb >= 8 && k <= 8192) {
        q4e_k_q8_0_batched(wb, rb, k, V, out, ldo, 0, nb, i0, i1);
        return;
    }
    const int rstep = k >= 4096 ? 4 : 8;
    for (int r0 = i0; r0 < i1; r0 += rstep) {
        int r1 = r0 + rstep < i1 ? r0 + rstep : i1;
        for (int t0 = 0; t0 < nb; t0 += Q4E_VNNI_BN) {
            int bn = nb - t0 < Q4E_VNNI_BN ? nb - t0 : Q4E_VNNI_BN;
            if (bn == 8) q4e_k_q8_0_rows(wb, rb, k, out, ldo, V, t0, t0, 8, r0, r1);
            else if (bn == 1) q4e_k_q8_0_rows(wb, rb, k, out, ldo, V, t0, t0, 1, r0, r1);
            else q4e_k_q8_0_rows(wb, rb, k, out, ldo, V, t0, t0, bn, r0, r1);
        }
    }
}

static void q4e_k_q8_0(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                       float *out, int ldo, int nb, int i0, int i1) {
    const int rstep = k >= 4096 ? 4 : 8;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx32(x + (size_t)p0 * ldx, ldx, k, pn);
        Q4eQxView V = q4e_qx_view_from_cache(C);
        if (pn >= 8 && k <= 8192) {
            q4e_k_q8_0_batched(wb, rb, k, &V, out, ldo, p0, pn, i0, i1);
            continue;
        }
        for (int r0 = i0; r0 < i1; r0 += rstep) {
            int r1 = r0 + rstep < i1 ? r0 + rstep : i1;
            for (int t0 = 0; t0 < pn; t0 += Q4E_VNNI_BN) {
                int bn = pn - t0 < Q4E_VNNI_BN ? pn - t0 : Q4E_VNNI_BN;
                int b = p0 + t0;
                if (bn == 8) q4e_k_q8_0_rows(wb, rb, k, out, ldo, &V, t0, b, 8, r0, r1);
                else if (bn == 1) q4e_k_q8_0_rows(wb, rb, k, out, ldo, &V, t0, b, 1, r0, r1);
                else q4e_k_q8_0_rows(wb, rb, k, out, ldo, &V, t0, b, bn, r0, r1);
            }
        }
    }
}

// ---- 1b. Q4_0 / Q4_1 (32-block, AVX-512 VNNI)
static void q4e_k_q4(int is_q4_1, const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                     float *out, int ldo, int nb, int i0, int i1) {
    const __m512i z512 = _mm512_setzero_si512();
    const int ng = k >> 5, np = ng >> 1;
    const size_t bsz = is_q4_1 ? 20 : 18;
    const size_t qoff = is_q4_1 ? 4 : 2;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx32(x + (size_t)p0 * ldx, ldx, k, pn);
        for (int r0 = i0; r0 < i1; r0 += 16) {
            int r1 = r0 + 16 < i1 ? r0 + 16 : i1;
            for (int t0 = 0; t0 < pn; t0 += Q4E_VNNI_BN) {
                int bn = pn - t0 < Q4E_VNNI_BN ? pn - t0 : Q4E_VNNI_BN;
                int b = p0 + t0;
                for (int i = r0; i < r1; i++) {
                    const uint8_t *row = wb + (size_t)i * rb;
                    __m512 acc[Q4E_VNNI_BN];
                    float bias[Q4E_VNNI_BN];
                    for (int t = 0; t < bn; t++) { acc[t] = _mm512_setzero_ps(); bias[t] = 0.0f; }
                    for (int p = 0; p < np; p++) {
                        const uint8_t *b0 = row + (size_t)(2 * p) * bsz, *b1 = b0 + bsz;
                        float d0 = q4e_k_f16(kq_u16(b0)), d1 = q4e_k_f16(kq_u16(b1));
                        float m0 = is_q4_1 ? q4e_k_f16(kq_u16(b0 + 2)) : -8.0f * d0;
                        float m1 = is_q4_1 ? q4e_k_f16(kq_u16(b1 + 2)) : -8.0f * d1;
                        __m512i wu = _mm512_inserti64x4(_mm512_castsi256_si512(q4e_q4_unpack32(b0 + qoff)),
                                                        q4e_q4_unpack32(b1 + qoff), 1);
                        for (int t = 0; t < bn; t++) {
                            float f0 = d0 * C->sx[t0 + t][2 * p], f1 = d1 * C->sx[t0 + t][2 * p + 1];
                            __m512i dp = _mm512_dpbusd_epi32(z512, wu, _mm512_loadu_si512((const void *)(q4e_qx_row(C, t0 + t) + (size_t)p * 64)));
                            __m512 ds = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(f0)), _mm256_set1_ps(f1), 1);
                            acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), ds, acc[t]);
                            bias[t] += (m0 * C->sx[t0 + t][2 * p]) * (float)C->sumx32[t0 + t][2 * p]
                                     + (m1 * C->sx[t0 + t][2 * p + 1]) * (float)C->sumx32[t0 + t][2 * p + 1];
                        }
                    }
                    if (ng & 1) {
                        int g = ng - 1;
                        const uint8_t *b0 = row + (size_t)g * bsz;
                        float d0 = q4e_k_f16(kq_u16(b0));
                        float m0 = is_q4_1 ? q4e_k_f16(kq_u16(b0 + 2)) : -8.0f * d0;
                        __m256i wu = q4e_q4_unpack32(b0 + qoff);
                        for (int t = 0; t < bn; t++) {
                            float f0 = d0 * C->sx[t0 + t][g];
                            __m256i dp = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu, _mm256_loadu_si256((const __m256i *)(q4e_qx_row(C, t0 + t) + (size_t)g * 32)));
                            __m512 dp5 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_cvtepi32_ps(dp)), _mm256_setzero_ps(), 1);
                            acc[t] = _mm512_fmadd_ps(dp5, _mm512_set1_ps(f0), acc[t]);
                            bias[t] += (m0 * C->sx[t0 + t][g]) * (float)C->sumx32[t0 + t][g];
                        }
                    }
                    for (int t = 0; t < bn; t++)
                        out[(size_t)(b + t) * ldo + i] = _mm512_reduce_add_ps(acc[t]) + bias[t];
                }
            }
        }
    }
}

// ---- 2 & 3. Q5_0 / Q5_1 (32-block)
static void q4e_k_q5(int is_q5_1, const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                     float *out, int ldo, int nb, int i0, int i1) {
    const __m512i z512 = _mm512_setzero_si512();
    const int ng = k >> 5, np = ng >> 1;
    const size_t bsz = is_q5_1 ? 24 : 22;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx32(x + (size_t)p0 * ldx, ldx, k, pn);
        for (int r0 = i0; r0 < i1; r0 += 16) {
            int r1 = r0 + 16 < i1 ? r0 + 16 : i1;
            for (int t0 = 0; t0 < pn; t0 += Q4E_VNNI_BN) {
                int bn = pn - t0 < Q4E_VNNI_BN ? pn - t0 : Q4E_VNNI_BN;
                int b = p0 + t0;
                for (int i = r0; i < r1; i++) {
            const uint8_t *row = wb + (size_t)i * rb;
            __m512 acc[Q4E_VNNI_BN];
            float bias[Q4E_VNNI_BN];
            for (int t = 0; t < bn; t++) { acc[t] = _mm512_setzero_ps(); bias[t] = 0.0f; }
            for (int p = 0; p < np; p++) {
                const uint8_t *b0 = row + (size_t)(2 * p) * bsz, *b1 = b0 + bsz;
                float d0 = q4e_k_f16(kq_u16(b0)), d1 = q4e_k_f16(kq_u16(b1));
                float m0 = is_q5_1 ? q4e_k_f16(kq_u16(b0 + 2)) : -16.0f * d0;
                float m1 = is_q5_1 ? q4e_k_f16(kq_u16(b1 + 2)) : -16.0f * d1;
                uint32_t qh0, qh1;
                memcpy(&qh0, b0 + (is_q5_1 ? 4 : 2), 4);
                memcpy(&qh1, b1 + (is_q5_1 ? 4 : 2), 4);
                __m256i u0 = q4e_q5_unpack32(qh0, b0 + (is_q5_1 ? 8 : 6));
                __m256i u1 = q4e_q5_unpack32(qh1, b1 + (is_q5_1 ? 8 : 6));
                __m512i wu = _mm512_inserti64x4(_mm512_castsi256_si512(u0), u1, 1);
                for (int t = 0; t < bn; t++) {
                    float f0 = d0 * C->sx[t0 + t][2 * p], f1 = d1 * C->sx[t0 + t][2 * p + 1];
                    __m512i dp = _mm512_dpbusd_epi32(z512, wu, _mm512_loadu_si512((const void *)(q4e_qx_row(C, t0 + t) + (size_t)p * 64)));
                    __m512 ds = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(f0)), _mm256_set1_ps(f1), 1);
                    acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), ds, acc[t]);
                    bias[t] += (m0 * C->sx[t0 + t][2 * p]) * (float)C->sumx32[t0 + t][2 * p]
                             + (m1 * C->sx[t0 + t][2 * p + 1]) * (float)C->sumx32[t0 + t][2 * p + 1];
                }
            }
            if (ng & 1) {
                int g = ng - 1;
                const uint8_t *b0 = row + (size_t)g * bsz;
                float d0 = q4e_k_f16(kq_u16(b0));
                float m0 = is_q5_1 ? q4e_k_f16(kq_u16(b0 + 2)) : -16.0f * d0;
                uint32_t qh0; memcpy(&qh0, b0 + (is_q5_1 ? 4 : 2), 4);
                __m256i wu = q4e_q5_unpack32(qh0, b0 + (is_q5_1 ? 8 : 6));
                for (int t = 0; t < bn; t++) {
                    float f0 = d0 * C->sx[t0 + t][g];
                    __m256i dp = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu, _mm256_loadu_si256((const __m256i *)(q4e_qx_row(C, t0 + t) + (size_t)g * 32)));
                    __m512 dp5 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_cvtepi32_ps(dp)), _mm256_setzero_ps(), 1);
                    acc[t] = _mm512_fmadd_ps(dp5, _mm512_set1_ps(f0), acc[t]);
                    bias[t] += (m0 * C->sx[t0 + t][g]) * (float)C->sumx32[t0 + t][g];
                }
            }
            for (int t = 0; t < bn; t++)
                out[(size_t)(b + t) * ldo + i] = _mm512_reduce_add_ps(acc[t]) + bias[t];
        }
    }
        }
    }
}

// ---- 4. IQ4_NL (32-block)
static void q4e_k_iq4_nl(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                         float *out, int ldo, int nb, int i0, int i1) {
    const __m128i m0f = _mm_set1_epi8(0x0f);
    const __m512i z512 = _mm512_setzero_si512();
    const __m128i lut128 = _mm_xor_si128(_mm_loadu_si128((const __m128i *)kvalues_iq4nl), _mm_set1_epi8((char)0x80));
    const __m512i lut = _mm512_broadcast_i32x4(lut128);
    const int ng = k >> 5, np = ng >> 1;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx32(x + (size_t)p0 * ldx, ldx, k, pn);
        for (int r0 = i0; r0 < i1; r0 += 16) {
            int r1 = r0 + 16 < i1 ? r0 + 16 : i1;
            for (int t0 = 0; t0 < pn; t0 += Q4E_VNNI_BN) {
                int bn = pn - t0 < Q4E_VNNI_BN ? pn - t0 : Q4E_VNNI_BN;
                int b = p0 + t0;
                for (int i = r0; i < r1; i++) {
            const uint8_t *row = wb + (size_t)i * rb;
            __m512 acc[Q4E_VNNI_BN];
            float bias[Q4E_VNNI_BN];
            for (int t = 0; t < bn; t++) { acc[t] = _mm512_setzero_ps(); bias[t] = 0.0f; }
            for (int p = 0; p < np; p++) {
                const uint8_t *b0 = row + (size_t)(2 * p) * 18, *b1 = b0 + 18;
                float d0 = q4e_k_f16(kq_u16(b0)), d1 = q4e_k_f16(kq_u16(b1));
                __m128i r0 = _mm_loadu_si128((const __m128i *)(b0 + 2)), r1 = _mm_loadu_si128((const __m128i *)(b1 + 2));
                __m256i v0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(r0, m0f)), _mm_and_si128(_mm_srli_epi16(r0, 4), m0f), 1);
                __m256i v1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(r1, m0f)), _mm_and_si128(_mm_srli_epi16(r1, 4), m0f), 1);
                __m512i wu = _mm512_shuffle_epi8(lut, _mm512_inserti64x4(_mm512_castsi256_si512(v0), v1, 1));
                for (int t = 0; t < bn; t++) {
                    float f0 = d0 * C->sx[t0 + t][2 * p], f1 = d1 * C->sx[t0 + t][2 * p + 1];
                    __m512i dp = _mm512_dpbusd_epi32(z512, wu, _mm512_loadu_si512((const void *)(q4e_qx_row(C, t0 + t) + (size_t)p * 64)));
                    __m512 ds = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(f0)), _mm256_set1_ps(f1), 1);
                    acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), ds, acc[t]);
                    bias[t] += f0 * (float)C->sumx32[t0 + t][2 * p] + f1 * (float)C->sumx32[t0 + t][2 * p + 1];
                }
            }
            if (ng & 1) {
                int g = ng - 1;
                const uint8_t *b0 = row + (size_t)g * 18;
                float d0 = q4e_k_f16(kq_u16(b0));
                __m128i r0 = _mm_loadu_si128((const __m128i *)(b0 + 2));
                __m256i v0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(r0, m0f)), _mm_and_si128(_mm_srli_epi16(r0, 4), m0f), 1);
                __m256i wu = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(lut128), v0);
                for (int t = 0; t < bn; t++) {
                    float f0 = d0 * C->sx[t0 + t][g];
                    __m256i dp = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu, _mm256_loadu_si256((const __m256i *)(q4e_qx_row(C, t0 + t) + (size_t)g * 32)));
                    __m512 dp5 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_cvtepi32_ps(dp)), _mm256_setzero_ps(), 1);
                    acc[t] = _mm512_fmadd_ps(dp5, _mm512_set1_ps(f0), acc[t]);
                    bias[t] += f0 * (float)C->sumx32[t0 + t][g];
                }
            }
            for (int t = 0; t < bn; t++)
                out[(size_t)(b + t) * ldo + i] = _mm512_reduce_add_ps(acc[t]) - 128.0f * bias[t];
        }
    }
        }
    }
}

// ---- 4b. MXFP4 (32-block: 1B e8m0 + 16B nibbles -> kvalues_mxfp4 + 12 in [0..24], exact VNNI)
static void q4e_k_mxfp4_qx(const uint8_t *wb, size_t rb, int k, const Q4eQxView *V,
                           float *out, int ldo, int nb, int i0, int i1) {
    const __m128i m0f = _mm_set1_epi8(0x0f);
    const __m512i z512 = _mm512_setzero_si512();
    const __m128i lut128 = _mm_add_epi8(_mm_loadu_si128((const __m128i *)kvalues_mxfp4), _mm_set1_epi8(12));
    const __m512i lut = _mm512_broadcast_i32x4(lut128);
    const int ng = k >> 5, np = ng >> 1;
    for (int r0 = i0; r0 < i1; r0 += 16) {
        int r1 = r0 + 16 < i1 ? r0 + 16 : i1;
        for (int t0 = 0; t0 < nb; t0 += Q4E_VNNI_BN) {
            int bn = nb - t0 < Q4E_VNNI_BN ? nb - t0 : Q4E_VNNI_BN;
            for (int i = r0; i < r1; i++) {
                const uint8_t *row = wb + (size_t)i * rb;
                __m512 acc[Q4E_VNNI_BN];
                float bias[Q4E_VNNI_BN];
                for (int t = 0; t < bn; t++) { acc[t] = _mm512_setzero_ps(); bias[t] = 0.0f; }
                for (int p = 0; p < np; p++) {
                    const uint8_t *b0 = row + (size_t)(2 * p) * MXFP4_BLOCK, *b1 = b0 + MXFP4_BLOCK;
                    float d0 = mxfp4_e8m0_to_f32_half(b0[0]), d1 = mxfp4_e8m0_to_f32_half(b1[0]);
                    __m128i r0v = _mm_loadu_si128((const __m128i *)(b0 + 1)), r1v = _mm_loadu_si128((const __m128i *)(b1 + 1));
                    __m256i v0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(r0v, m0f)), _mm_and_si128(_mm_srli_epi16(r0v, 4), m0f), 1);
                    __m256i v1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(r1v, m0f)), _mm_and_si128(_mm_srli_epi16(r1v, 4), m0f), 1);
                    __m512i wu = _mm512_shuffle_epi8(lut, _mm512_inserti64x4(_mm512_castsi256_si512(v0), v1, 1));
                    for (int t = 0; t < bn; t++) {
                        const float *sx = V->sx + (size_t)(t0 + t) * V->sx_stride;
                        const int32_t *s32 = V->sumx32 + (size_t)(t0 + t) * V->s32_stride;
                        const int8_t *qx = V->qx + (size_t)(t0 + t) * V->qx_stride;
                        float f0 = d0 * sx[2 * p], f1 = d1 * sx[2 * p + 1];
                        __m512i dp = _mm512_dpbusd_epi32(z512, wu, _mm512_loadu_si512((const void *)(qx + (size_t)p * 64)));
                        __m512 ds = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(f0)), _mm256_set1_ps(f1), 1);
                        acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), ds, acc[t]);
                        bias[t] += f0 * (float)s32[2 * p] + f1 * (float)s32[2 * p + 1];
                    }
                }
                if (ng & 1) {
                    int g = ng - 1;
                    const uint8_t *b0 = row + (size_t)g * MXFP4_BLOCK;
                    float d0 = mxfp4_e8m0_to_f32_half(b0[0]);
                    __m128i r0v = _mm_loadu_si128((const __m128i *)(b0 + 1));
                    __m256i v0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(r0v, m0f)), _mm_and_si128(_mm_srli_epi16(r0v, 4), m0f), 1);
                    __m256i wu = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(lut128), v0);
                    for (int t = 0; t < bn; t++) {
                        const float *sx = V->sx + (size_t)(t0 + t) * V->sx_stride;
                        const int32_t *s32 = V->sumx32 + (size_t)(t0 + t) * V->s32_stride;
                        const int8_t *qx = V->qx + (size_t)(t0 + t) * V->qx_stride;
                        float f0 = d0 * sx[g];
                        __m256i dp = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu, _mm256_loadu_si256((const __m256i *)(qx + (size_t)g * 32)));
                        __m512 dp5 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_cvtepi32_ps(dp)), _mm256_setzero_ps(), 1);
                        acc[t] = _mm512_fmadd_ps(dp5, _mm512_set1_ps(f0), acc[t]);
                        bias[t] += f0 * (float)s32[g];
                    }
                }
                for (int t = 0; t < bn; t++)
                    out[(size_t)(t0 + t) * ldo + i] = _mm512_reduce_add_ps(acc[t]) - 12.0f * bias[t];
            }
        }
    }
}

static void q4e_k_mxfp4(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                        float *out, int ldo, int nb, int i0, int i1) {
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx32(x + (size_t)p0 * ldx, ldx, k, pn);
        Q4eQxView V = q4e_qx_view_from_cache(C);
        q4e_k_mxfp4_qx(wb, rb, k, &V, out + (size_t)p0 * ldo, ldo, pn, i0, i1);
    }
}

// ---- 5. Q6_K (256-sb)
static inline __attribute__((always_inline)) void q4e_k_q6_k_rows(
    const uint8_t *wb, size_t rb, int k, float *out, int ldo,
    const Q4eQxView *V, int t0, int b, int bn, int r0, int r1) {
    const __m512i m0f = _mm512_set1_epi8(0x0f);
    const __m256i m03 = _mm256_set1_epi8(0x03), m30 = _mm256_set1_epi8(0x30);
    const __m512i z512 = _mm512_setzero_si512();
    const int nsb = k / QK_K;
    const int8_t *qxp[Q4E_VNNI_BN];
    const float *sxp[Q4E_VNNI_BN];
    const int32_t *sum16p[Q4E_VNNI_BN];
    for (int t = 0; t < bn; t++) {
        qxp[t] = V->qx + (size_t)(t0 + t) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + t) * V->sx_stride;
        sum16p[t] = V->sumx16 + (size_t)(t0 + t) * V->s16_stride;
    }
    int i = r0;
    if (bn == 8) {
        for (; i + 1 < r1; i += 2) {
            const uint8_t *rowA = wb + (size_t)i * rb, *rowB = rowA + rb;
            __m512 accA[8], accB[8];
            float biasA[8], biasB[8];
            for (int t = 0; t < 8; t++) {
                accA[t] = _mm512_setzero_ps(); accB[t] = _mm512_setzero_ps();
                biasA[t] = 0.0f; biasB[t] = 0.0f;
            }
            for (int s = 0; s < nsb; s++) {
                const uint8_t *sbA = rowA + (size_t)s * Q6_K_BLOCK, *sbB = rowB + (size_t)s * Q6_K_BLOCK;
                float dA = q4e_k_f16(kq_u16(sbA + 208)), dB = q4e_k_f16(kq_u16(sbB + 208));
                const int8_t *scA = (const int8_t *)(sbA + 192), *scB = (const int8_t *)(sbB + 192);
                __m512i iaccA[8], iaccB[8];
                int32_t ibiasA[8], ibiasB[8];
                for (int t = 0; t < 8; t++) { iaccA[t] = z512; iaccB[t] = z512; ibiasA[t] = 0; ibiasB[t] = 0; }
                for (int n = 0; n < 2; n++) {
                    __m512i qlA = _mm512_loadu_si512((const void *)(sbA + 64 * n));
                    __m256i qhA = _mm256_loadu_si256((const __m256i *)(sbA + 128 + 32 * n));
                    __m512i qA01 = _mm512_or_si512(_mm512_and_si512(qlA, m0f),
                        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_slli_epi16(_mm256_and_si256(qhA, m03), 4)),
                                           _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhA, 2), m03), 4), 1));
                    __m512i qA23 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(qlA, 4), m0f),
                        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(qhA, m30)),
                                           _mm256_and_si256(_mm256_srli_epi16(qhA, 2), m30), 1));

                    __m512i qlB = _mm512_loadu_si512((const void *)(sbB + 64 * n));
                    __m256i qhB = _mm256_loadu_si256((const __m256i *)(sbB + 128 + 32 * n));
                    __m512i qB01 = _mm512_or_si512(_mm512_and_si512(qlB, m0f),
                        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_slli_epi16(_mm256_and_si256(qhB, m03), 4)),
                                           _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhB, 2), m03), 4), 1));
                    __m512i qB23 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(qlB, 4), m0f),
                        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(qhB, m30)),
                                           _mm256_and_si256(_mm256_srli_epi16(qhB, 2), m30), 1));

                    int s0 = n * 8;
                    int32_t a0=scA[s0+0], a1=scA[s0+1], a2=scA[s0+2], a3=scA[s0+3], a4=scA[s0+4], a5=scA[s0+5], a6=scA[s0+6], a7=scA[s0+7];
                    int32_t b0=scB[s0+0], b1=scB[s0+1], b2=scB[s0+2], b3=scB[s0+3], b4=scB[s0+4], b5=scB[s0+5], b6=scB[s0+6], b7=scB[s0+7];
                    __m512i svA0 = q4e_bcast4x4_i32(a0,a1,a2,a3), svA1 = q4e_bcast4x4_i32(a4,a5,a6,a7);
                    __m512i svB0 = q4e_bcast4x4_i32(b0,b1,b2,b3), svB1 = q4e_bcast4x4_i32(b4,b5,b6,b7);
                    int xoff = s * 256 + n * 128, soff = s * 16 + n * 8;
                    for (int t = 0; t < 8; t++) {
                        const int8_t *xt = qxp[t] + xoff;
                        const int32_t *st16 = sum16p[t] + soff;
                        __m512i x0 = _mm512_loadu_si512((const void *)xt);
                        __m512i x1 = _mm512_loadu_si512((const void *)(xt + 64));
                        iaccA[t] = _mm512_add_epi32(iaccA[t], _mm512_add_epi32(_mm512_mullo_epi32(_mm512_dpbusd_epi32(z512, qA01, x0), svA0),
                                                                               _mm512_mullo_epi32(_mm512_dpbusd_epi32(z512, qA23, x1), svA1)));
                        iaccB[t] = _mm512_add_epi32(iaccB[t], _mm512_add_epi32(_mm512_mullo_epi32(_mm512_dpbusd_epi32(z512, qB01, x0), svB0),
                                                                               _mm512_mullo_epi32(_mm512_dpbusd_epi32(z512, qB23, x1), svB1)));
                        ibiasA[t] += a0*st16[0] + a1*st16[1] + a2*st16[2] + a3*st16[3] + a4*st16[4] + a5*st16[5] + a6*st16[6] + a7*st16[7];
                        ibiasB[t] += b0*st16[0] + b1*st16[1] + b2*st16[2] + b3*st16[3] + b4*st16[4] + b5*st16[5] + b6*st16[6] + b7*st16[7];
                    }
                }
                for (int t = 0; t < 8; t++) {
                    float sxs = sxp[t][s];
                    float dsA = dA * sxs, dsB = dB * sxs;
                    accA[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iaccA[t]), _mm512_set1_ps(dsA), accA[t]);
                    accB[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iaccB[t]), _mm512_set1_ps(dsB), accB[t]);
                    biasA[t] += dsA * (float)ibiasA[t];
                    biasB[t] += dsB * (float)ibiasB[t];
                }
            }
            for (int t = 0; t < 8; t++) {
                out[(size_t)(b + t) * ldo + i]     = _mm512_reduce_add_ps(accA[t]) - 32.0f * biasA[t];
                out[(size_t)(b + t) * ldo + i + 1] = _mm512_reduce_add_ps(accB[t]) - 32.0f * biasB[t];
            }
        }
    }
    for (; i < r1; i++) {
        const uint8_t *row = wb + (size_t)i * rb;
        __m512 acc[Q4E_VNNI_BN];
        float bias[Q4E_VNNI_BN];
        for (int t = 0; t < bn; t++) { acc[t] = _mm512_setzero_ps(); bias[t] = 0.0f; }
        for (int s = 0; s < nsb; s++) {
            const uint8_t *sb = row + (size_t)s * Q6_K_BLOCK;
            float d = q4e_k_f16(kq_u16(sb + 208));
            const int8_t *sc = (const int8_t *)(sb + 192);
            __m512i iacc[Q4E_VNNI_BN];
            int32_t ibias[Q4E_VNNI_BN];
            for (int t = 0; t < bn; t++) { iacc[t] = z512; ibias[t] = 0; }
            for (int n = 0; n < 2; n++) {
                __m512i ql64 = _mm512_loadu_si512((const void *)(sb + 64 * n));
                __m256i qh32 = _mm256_loadu_si256((const __m256i *)(sb + 128 + 32 * n));
                __m512i ql_lo = _mm512_and_si512(ql64, m0f);
                __m512i ql_hi = _mm512_and_si512(_mm512_srli_epi16(ql64, 4), m0f);
                __m256i qh0 = _mm256_slli_epi16(_mm256_and_si256(qh32, m03), 4);
                __m256i qh1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh32, 2), m03), 4);
                __m256i qh2 = _mm256_and_si256(qh32, m30);
                __m256i qh3 = _mm256_and_si256(_mm256_srli_epi16(qh32, 2), m30);
                __m512i q01 = _mm512_or_si512(ql_lo, _mm512_inserti64x4(_mm512_castsi256_si512(qh0), qh1, 1));
                __m512i q23 = _mm512_or_si512(ql_hi, _mm512_inserti64x4(_mm512_castsi256_si512(qh2), qh3, 1));
                int s0 = n * 8;
                int32_t c0 = sc[s0+0], c1 = sc[s0+1], c2 = sc[s0+2], c3 = sc[s0+3];
                int32_t c4 = sc[s0+4], c5 = sc[s0+5], c6 = sc[s0+6], c7 = sc[s0+7];
                __m512i sv0 = q4e_bcast4x4_i32(c0, c1, c2, c3), sv1 = q4e_bcast4x4_i32(c4, c5, c6, c7);
                int xoff = s * 256 + n * 128, soff = s * 16 + n * 8;
                for (int t = 0; t < bn; t++) {
                    const int8_t *xt = qxp[t] + xoff;
                    const int32_t *st16 = sum16p[t] + soff;
                    __m512i dp0 = _mm512_dpbusd_epi32(z512, q01, _mm512_loadu_si512((const void *)xt));
                    __m512i dp1 = _mm512_dpbusd_epi32(z512, q23, _mm512_loadu_si512((const void *)(xt + 64)));
                    iacc[t] = _mm512_add_epi32(iacc[t], _mm512_add_epi32(_mm512_mullo_epi32(dp0, sv0), _mm512_mullo_epi32(dp1, sv1)));
                    ibias[t] += c0*st16[0] + c1*st16[1] + c2*st16[2] + c3*st16[3]
                              + c4*st16[4] + c5*st16[5] + c6*st16[6] + c7*st16[7];
                }
            }
            for (int t = 0; t < bn; t++) {
                float ds = d * sxp[t][s];
                acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iacc[t]), _mm512_set1_ps(ds), acc[t]);
                bias[t] += ds * (float)ibias[t];
            }
        }
        for (int t = 0; t < bn; t++)
            out[(size_t)(b + t) * ldo + i] = _mm512_reduce_add_ps(acc[t]) - 32.0f * bias[t];
    }
}

static void q4e_k_q6_k_qx(const uint8_t *wb, size_t rb, int k, const Q4eQxView *V,
                          float *out, int ldo, int nb, int i0, int i1) {
    if (nb >= 4 && k <= 4096) {
        const __m512i z512 = _mm512_setzero_si512();
        const __m512i m0f = _mm512_set1_epi8(0x0f);
        const __m256i m03 = _mm256_set1_epi8(0x03), m30 = _mm256_set1_epi8(0x30);
        const int nsb = k / QK_K;
        uint8_t wu[4][4096] __attribute__((aligned(64)));
        int32_t sc[4][256];
        float dm[4][16];
        int i = i0;
        for (; i + 3 < i1; i += 4) {
            for (int r = 0; r < 4; r++) {
                const uint8_t *row = wb + (size_t)(i + r) * rb;
                for (int s = 0; s < nsb; s++) {
                    const uint8_t *sb = row + (size_t)s * Q6_K_BLOCK;
                    dm[r][s] = q4e_k_f16(kq_u16(sb + 208));
                    const int8_t *scp = (const int8_t *)(sb + 192);
                    for (int j = 0; j < 16; j++) sc[r][s * 16 + j] = scp[j];
                    for (int n = 0; n < 2; n++) {
                        __m512i ql64 = _mm512_loadu_si512((const void *)(sb + 64 * n));
                        __m256i qh32 = _mm256_loadu_si256((const __m256i *)(sb + 128 + 32 * n));
                        __m512i ql_lo = _mm512_and_si512(ql64, m0f);
                        __m512i ql_hi = _mm512_and_si512(_mm512_srli_epi16(ql64, 4), m0f);
                        __m256i qh0 = _mm256_slli_epi16(_mm256_and_si256(qh32, m03), 4);
                        __m256i qh1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh32, 2), m03), 4);
                        __m256i qh2 = _mm256_and_si256(qh32, m30);
                        __m256i qh3 = _mm256_and_si256(_mm256_srli_epi16(qh32, 2), m30);
                        __m512i q01 = _mm512_or_si512(ql_lo, _mm512_inserti64x4(_mm512_castsi256_si512(qh0), qh1, 1));
                        __m512i q23 = _mm512_or_si512(ql_hi, _mm512_inserti64x4(_mm512_castsi256_si512(qh2), qh3, 1));
                        _mm512_store_si512((void *)(wu[r] + (size_t)s * 256 + n * 128), q01);
                        _mm512_store_si512((void *)(wu[r] + (size_t)s * 256 + n * 128 + 64), q23);
                    }
                }
            }
            int t0 = 0;
            for (; t0 + 3 < nb; t0 += 4) {
                const int8_t *qxp[4]; const float *sxp[4]; const int32_t *sum16p[4];
                for (int t = 0; t < 4; t++) {
                    qxp[t] = V->qx + (size_t)(t0 + t) * V->qx_stride;
                    sxp[t] = V->sx + (size_t)(t0 + t) * V->sx_stride;
                    sum16p[t] = V->sumx16 + (size_t)(t0 + t) * V->s16_stride;
                }
                float acc_s[4][4][16] __attribute__((aligned(64)));
                float bias[4][4];
                memset(acc_s, 0, sizeof(acc_s));
                memset(bias, 0, sizeof(bias));
                for (int s = 0; s < nsb; s++) {
                    __m512i iacc[4][4];
                    int32_t ibias[4][4];
                    for (int r = 0; r < 4; r++)
                        for (int t = 0; t < 4; t++) { iacc[r][t] = z512; ibias[r][t] = 0; }
                    for (int n = 0; n < 2; n++) {
                        int xoff = s * 256 + n * 128, soff = s * 16 + n * 8;
                        __m512i xv0[4], xv1[4];
                        for (int t = 0; t < 4; t++) {
                            xv0[t] = _mm512_loadu_si512((const void *)(qxp[t] + xoff));
                            xv1[t] = _mm512_loadu_si512((const void *)(qxp[t] + xoff + 64));
                        }
                        for (int r = 0; r < 4; r++) {
                            const int32_t *cr = sc[r] + soff;
                            __m512i sv0 = q4e_bcast4x4_i32(cr[0], cr[1], cr[2], cr[3]);
                            __m512i sv1 = q4e_bcast4x4_i32(cr[4], cr[5], cr[6], cr[7]);
                            __m512i q01 = _mm512_load_si512((const void *)(wu[r] + xoff));
                            __m512i q23 = _mm512_load_si512((const void *)(wu[r] + xoff + 64));
                            for (int t = 0; t < 4; t++) {
                                const int32_t *st16 = sum16p[t] + soff;
                                __m512i dp0 = _mm512_dpbusd_epi32(z512, q01, xv0[t]);
                                __m512i dp1 = _mm512_dpbusd_epi32(z512, q23, xv1[t]);
                                iacc[r][t] = _mm512_add_epi32(iacc[r][t], _mm512_add_epi32(_mm512_mullo_epi32(dp0, sv0), _mm512_mullo_epi32(dp1, sv1)));
                                ibias[r][t] += cr[0]*st16[0] + cr[1]*st16[1] + cr[2]*st16[2] + cr[3]*st16[3]
                                             + cr[4]*st16[4] + cr[5]*st16[5] + cr[6]*st16[6] + cr[7]*st16[7];
                            }
                        }
                    }
                    for (int r = 0; r < 4; r++) {
                        float dr = dm[r][s];
                        for (int t = 0; t < 4; t++) {
                            float ds = dr * sxp[t][s];
                            __m512 a = _mm512_load_ps(acc_s[r][t]);
                            a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iacc[r][t]), _mm512_set1_ps(ds), a);
                            _mm512_store_ps(acc_s[r][t], a);
                            bias[r][t] += ds * (float)ibias[r][t];
                        }
                    }
                }
                for (int r = 0; r < 4; r++)
                    for (int t = 0; t < 4; t++)
                        out[(size_t)(t0 + t) * ldo + i + r] = _mm512_reduce_add_ps(_mm512_load_ps(acc_s[r][t])) - 32.0f * bias[r][t];
            }
            if (t0 < nb)
                q4e_k_q6_k_rows(wb, rb, k, out, ldo, V, t0, t0, nb - t0, i, i + 4);
        }
        if (i < i1) {
            for (int t0 = 0; t0 < nb; t0 += Q4E_VNNI_BN) {
                int bn = nb - t0 < Q4E_VNNI_BN ? nb - t0 : Q4E_VNNI_BN;
                q4e_k_q6_k_rows(wb, rb, k, out, ldo, V, t0, t0, bn, i, i1);
            }
        }
        return;
    }
    const int rstep = k >= 4096 ? 4 : 8;
    for (int r0 = i0; r0 < i1; r0 += rstep) {
        int r1 = r0 + rstep < i1 ? r0 + rstep : i1;
        for (int t0 = 0; t0 < nb; t0 += Q4E_VNNI_BN) {
            int bn = nb - t0 < Q4E_VNNI_BN ? nb - t0 : Q4E_VNNI_BN;
            if (bn == 8) q4e_k_q6_k_rows(wb, rb, k, out, ldo, V, t0, t0, 8, r0, r1);
            else if (bn == 1) q4e_k_q6_k_rows(wb, rb, k, out, ldo, V, t0, t0, 1, r0, r1);
            else q4e_k_q6_k_rows(wb, rb, k, out, ldo, V, t0, t0, bn, r0, r1);
        }
    }
}

static void q4e_k_q6_k(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                       float *out, int ldo, int nb, int i0, int i1) {
    const int rstep = k >= 4096 ? 4 : 8;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx256(x + (size_t)p0 * ldx, ldx, k, pn);
        Q4eQxView V = q4e_qx_view_from_cache(C);
        if (pn >= 4 && k <= 4096) {
            q4e_k_q6_k_qx(wb, rb, k, &V, out + (size_t)p0 * ldo, ldo, pn, i0, i1);
            continue;
        }
        for (int r0 = i0; r0 < i1; r0 += rstep) {
            int r1 = r0 + rstep < i1 ? r0 + rstep : i1;
            for (int t0 = 0; t0 < pn; t0 += Q4E_VNNI_BN) {
                int bn = pn - t0 < Q4E_VNNI_BN ? pn - t0 : Q4E_VNNI_BN;
                int b = p0 + t0;
                if (bn == 8) q4e_k_q6_k_rows(wb, rb, k, out, ldo, &V, t0, b, 8, r0, r1);
                else if (bn == 1) q4e_k_q6_k_rows(wb, rb, k, out, ldo, &V, t0, b, 1, r0, r1);
                else q4e_k_q6_k_rows(wb, rb, k, out, ldo, &V, t0, b, bn, r0, r1);
            }
        }
    }
}

// ---- 6. Q5_K (256-sb)
static inline __attribute__((always_inline)) void q4e_k_q5_k_rows(
    const uint8_t *wb, size_t rb, int k, float *out, int ldo,
    const Q4eQxView *V, int t0, int b, int bn, int r0, int r1) {
    const __m256i m0f = _mm256_set1_epi8(0x0f), b16 = _mm256_set1_epi8(16);
    const __m512i z512 = _mm512_setzero_si512();
    const int nsb = k / QK_K;
    const int8_t *qxp[Q4E_VNNI_BN];
    const float *sxp[Q4E_VNNI_BN];
    const int32_t *sum32p[Q4E_VNNI_BN];
    for (int t = 0; t < bn; t++) {
        qxp[t] = V->qx + (size_t)(t0 + t) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + t) * V->sx_stride;
        sum32p[t] = V->sumx32 + (size_t)(t0 + t) * V->s32_stride;
    }
    int i = r0;
    if (bn == 8) {
        for (; i + 1 < r1; i += 2) {
            const uint8_t *rowA = wb + (size_t)i * rb, *rowB = rowA + rb;
            __m512 accA[8], accB[8];
            float mbiasA[8], mbiasB[8];
            for (int t = 0; t < 8; t++) {
                accA[t] = _mm512_setzero_ps(); accB[t] = _mm512_setzero_ps();
                mbiasA[t] = 0.0f; mbiasB[t] = 0.0f;
            }
            for (int s = 0; s < nsb; s++) {
                const uint8_t *sbA = rowA + (size_t)s * Q5_K_BLOCK, *sbB = rowB + (size_t)s * Q5_K_BLOCK;
                float dA = q4e_k_f16(kq_u16(sbA)), dminA = q4e_k_f16(kq_u16(sbA + 2));
                float dB = q4e_k_f16(kq_u16(sbB)), dminB = q4e_k_f16(kq_u16(sbB + 2));
                __m256i qhA = _mm256_loadu_si256((const __m256i *)(sbA + 16));
                __m256i qhB = _mm256_loadu_si256((const __m256i *)(sbB + 16));
                __m512i iaccA[8], iaccB[8];
                int32_t iminA[8], iminB[8];
                for (int t = 0; t < 8; t++) { iaccA[t] = z512; iaccB[t] = z512; iminA[t] = 0; iminB[t] = 0; }
                for (int pair = 0; pair < 4; pair++) {
                    int scA0, mA0, scA1, mA1, scB0, mB0, scB1, mB1;
                    q4k_scale_min(sbA + 4, 2 * pair, &scA0, &mA0);
                    q4k_scale_min(sbA + 4, 2 * pair + 1, &scA1, &mA1);
                    q4k_scale_min(sbB + 4, 2 * pair, &scB0, &mB0);
                    q4k_scale_min(sbB + 4, 2 * pair + 1, &scB1, &mB1);
                    __m512i svA = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(scA0)), _mm256_set1_epi32(scA1), 1);
                    __m512i svB = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(scB0)), _mm256_set1_epi32(scB1), 1);
                    __m256i bm0 = _mm256_set1_epi8((char)(1u << (2 * pair)));
                    __m256i bm1 = _mm256_set1_epi8((char)(1u << (2 * pair + 1)));
                    __m256i qsA = _mm256_loadu_si256((const __m256i *)(sbA + 48 + 32 * pair));
                    __m256i loA = _mm256_and_si256(qsA, m0f);
                    __m256i hiA = _mm256_and_si256(_mm256_srli_epi16(qsA, 4), m0f);
                    loA = _mm256_mask_add_epi8(loA, _mm256_test_epi8_mask(qhA, bm0), loA, b16);
                    hiA = _mm256_mask_add_epi8(hiA, _mm256_test_epi8_mask(qhA, bm1), hiA, b16);
                    __m512i q64A = _mm512_inserti64x4(_mm512_castsi256_si512(loA), hiA, 1);

                    __m256i qsB = _mm256_loadu_si256((const __m256i *)(sbB + 48 + 32 * pair));
                    __m256i loB = _mm256_and_si256(qsB, m0f);
                    __m256i hiB = _mm256_and_si256(_mm256_srli_epi16(qsB, 4), m0f);
                    loB = _mm256_mask_add_epi8(loB, _mm256_test_epi8_mask(qhB, bm0), loB, b16);
                    hiB = _mm256_mask_add_epi8(hiB, _mm256_test_epi8_mask(qhB, bm1), hiB, b16);
                    __m512i q64B = _mm512_inserti64x4(_mm512_castsi256_si512(loB), hiB, 1);

                    int g0 = s * 8 + 2 * pair;
                    for (int t = 0; t < 8; t++) {
                        __m512i xv = _mm512_loadu_si512((const void *)(qxp[t] + (size_t)g0 * 32));
                        int32_t s0 = sum32p[t][g0], s1 = sum32p[t][g0 + 1];
                        iaccA[t] = _mm512_add_epi32(iaccA[t], _mm512_mullo_epi32(_mm512_dpbusd_epi32(z512, q64A, xv), svA));
                        iaccB[t] = _mm512_add_epi32(iaccB[t], _mm512_mullo_epi32(_mm512_dpbusd_epi32(z512, q64B, xv), svB));
                        iminA[t] += mA0 * s0 + mA1 * s1;
                        iminB[t] += mB0 * s0 + mB1 * s1;
                    }
                }
                for (int t = 0; t < 8; t++) {
                    float sxs = sxp[t][s];
                    accA[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iaccA[t]), _mm512_set1_ps(dA * sxs), accA[t]);
                    accB[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iaccB[t]), _mm512_set1_ps(dB * sxs), accB[t]);
                    mbiasA[t] += (dminA * sxs) * (float)iminA[t];
                    mbiasB[t] += (dminB * sxs) * (float)iminB[t];
                }
            }
            for (int t = 0; t < 8; t++) {
                out[(size_t)(b + t) * ldo + i]     = _mm512_reduce_add_ps(accA[t]) - mbiasA[t];
                out[(size_t)(b + t) * ldo + i + 1] = _mm512_reduce_add_ps(accB[t]) - mbiasB[t];
            }
        }
    }
    for (; i < r1; i++) {
        const uint8_t *row = wb + (size_t)i * rb;
        __m512 acc[Q4E_VNNI_BN];
        float mbias[Q4E_VNNI_BN];
        for (int t = 0; t < bn; t++) { acc[t] = _mm512_setzero_ps(); mbias[t] = 0.0f; }
        for (int s = 0; s < nsb; s++) {
            const uint8_t *sb = row + (size_t)s * Q5_K_BLOCK;
            float d = q4e_k_f16(kq_u16(sb)), dmin = q4e_k_f16(kq_u16(sb + 2));
            __m256i qh = _mm256_loadu_si256((const __m256i *)(sb + 16));
            __m512i iacc[Q4E_VNNI_BN];
            int32_t imin[Q4E_VNNI_BN];
            for (int t = 0; t < bn; t++) { iacc[t] = z512; imin[t] = 0; }
            for (int pair = 0; pair < 4; pair++) {
                int sc0, m0, sc1, m1;
                q4k_scale_min(sb + 4, 2 * pair, &sc0, &m0);
                q4k_scale_min(sb + 4, 2 * pair + 1, &sc1, &m1);
                __m512i sv = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc0)), _mm256_set1_epi32(sc1), 1);
                __m256i qs = _mm256_loadu_si256((const __m256i *)(sb + 48 + 32 * pair));
                __m256i q0 = _mm256_and_si256(qs, m0f);
                __m256i q1 = _mm256_and_si256(_mm256_srli_epi16(qs, 4), m0f);
                q0 = _mm256_mask_add_epi8(q0, _mm256_test_epi8_mask(qh, _mm256_set1_epi8((char)(1u << (2 * pair)))), q0, b16);
                q1 = _mm256_mask_add_epi8(q1, _mm256_test_epi8_mask(qh, _mm256_set1_epi8((char)(1u << (2 * pair + 1)))), q1, b16);
                __m512i q64 = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
                int g0 = s * 8 + 2 * pair;
                for (int t = 0; t < bn; t++) {
                    __m512i dp = _mm512_dpbusd_epi32(z512, q64, _mm512_loadu_si512((const void *)(qxp[t] + (size_t)g0 * 32)));
                    iacc[t] = _mm512_add_epi32(iacc[t], _mm512_mullo_epi32(dp, sv));
                    imin[t] += m0 * sum32p[t][g0] + m1 * sum32p[t][g0 + 1];
                }
            }
            for (int t = 0; t < bn; t++) {
                float sxs = sxp[t][s];
                acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iacc[t]), _mm512_set1_ps(d * sxs), acc[t]);
                mbias[t] += (dmin * sxs) * (float)imin[t];
            }
        }
        for (int t = 0; t < bn; t++)
            out[(size_t)(b + t) * ldo + i] = _mm512_reduce_add_ps(acc[t]) - mbias[t];
    }
}

// Shared zero-spill 2-row x 4-token AVX-512 VNNI runner for unpacked 256-superblock quants (IQ4_XS, Q4_K, Q5_K).
static inline void q4e_k_sb256_sweep2(
    const uint8_t wuA[4096], const uint8_t wuB[4096],
    const float *dA, const float *dB, const float *dmA, const float *dmB,
    const int32_t *scA, const int32_t *scB, const int32_t *mnA, const int32_t *mnB,
    int nsb, float bias_mul, const Q4eQxView *V, float *out, int ldo, int nb, int row_i) {
    const __m512i z512 = _mm512_setzero_si512();
    int t0 = 0;
    for (; t0 + 3 < nb; t0 += 4) {
        const int8_t *qxp[4]; const float *sxp[4]; const int32_t *sum32p[4];
        for (int t = 0; t < 4; t++) {
            qxp[t] = V->qx + (size_t)(t0 + t) * V->qx_stride;
            sxp[t] = V->sx + (size_t)(t0 + t) * V->sx_stride;
            sum32p[t] = V->sumx32 + (size_t)(t0 + t) * V->s32_stride;
        }
        __m512 accA[4], accB[4];
        float biasA[4], biasB[4];
        for (int t = 0; t < 4; t++) {
            accA[t] = _mm512_setzero_ps(); accB[t] = _mm512_setzero_ps();
            biasA[t] = 0.0f; biasB[t] = 0.0f;
        }
        for (int s = 0; s < nsb; s++) {
            __m512i iaccA[4], iaccB[4];
            int32_t ibiasA[4], ibiasB[4];
            for (int t = 0; t < 4; t++) { iaccA[t] = z512; iaccB[t] = z512; ibiasA[t] = 0; ibiasB[t] = 0; }
            for (int pair = 0; pair < 4; pair++) {
                int g0 = s * 8 + 2 * pair;
                __m512i wuAv = _mm512_load_si512((const void *)(wuA + (size_t)g0 * 32));
                __m512i wuBv = _mm512_load_si512((const void *)(wuB + (size_t)g0 * 32));
                __m512i svA = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(scA[g0])), _mm256_set1_epi32(scA[g0 + 1]), 1);
                __m512i svB = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(scB[g0])), _mm256_set1_epi32(scB[g0 + 1]), 1);
                int32_t mA0 = mnA[g0], mA1 = mnA[g0 + 1], mB0 = mnB[g0], mB1 = mnB[g0 + 1];
                for (int t = 0; t < 4; t++) {
                    __m512i xv = _mm512_loadu_si512((const void *)(qxp[t] + (size_t)g0 * 32));
                    int32_t s0 = sum32p[t][g0], s1 = sum32p[t][g0 + 1];
                    iaccA[t] = _mm512_add_epi32(iaccA[t], _mm512_mullo_epi32(_mm512_dpbusd_epi32(z512, wuAv, xv), svA));
                    iaccB[t] = _mm512_add_epi32(iaccB[t], _mm512_mullo_epi32(_mm512_dpbusd_epi32(z512, wuBv, xv), svB));
                    ibiasA[t] += mA0 * s0 + mA1 * s1;
                    ibiasB[t] += mB0 * s0 + mB1 * s1;
                }
            }
            float da = dA[s], db = dB[s], dma = dmA[s], dmb = dmB[s];
            for (int t = 0; t < 4; t++) {
                float sxs = sxp[t][s];
                accA[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iaccA[t]), _mm512_set1_ps(da * sxs), accA[t]);
                accB[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iaccB[t]), _mm512_set1_ps(db * sxs), accB[t]);
                biasA[t] += (dma * sxs) * (float)ibiasA[t];
                biasB[t] += (dmb * sxs) * (float)ibiasB[t];
            }
        }
        for (int t = 0; t < 4; t++) {
            out[(size_t)(t0 + t) * ldo + row_i]     = _mm512_reduce_add_ps(accA[t]) - bias_mul * biasA[t];
            out[(size_t)(t0 + t) * ldo + row_i + 1] = _mm512_reduce_add_ps(accB[t]) - bias_mul * biasB[t];
        }
    }
    if (t0 < nb) {
        int bn = nb - t0;
        const int8_t *qxp[4]; const float *sxp[4]; const int32_t *sum32p[4];
        for (int t = 0; t < bn; t++) {
            qxp[t] = V->qx + (size_t)(t0 + t) * V->qx_stride;
            sxp[t] = V->sx + (size_t)(t0 + t) * V->sx_stride;
            sum32p[t] = V->sumx32 + (size_t)(t0 + t) * V->s32_stride;
        }
        __m512 accA[4], accB[4];
        float biasA[4], biasB[4];
        for (int t = 0; t < bn; t++) {
            accA[t] = _mm512_setzero_ps(); accB[t] = _mm512_setzero_ps();
            biasA[t] = 0.0f; biasB[t] = 0.0f;
        }
        for (int s = 0; s < nsb; s++) {
            __m512i iaccA[4], iaccB[4];
            int32_t ibiasA[4], ibiasB[4];
            for (int t = 0; t < bn; t++) { iaccA[t] = z512; iaccB[t] = z512; ibiasA[t] = 0; ibiasB[t] = 0; }
            for (int pair = 0; pair < 4; pair++) {
                int g0 = s * 8 + 2 * pair;
                __m512i wuAv = _mm512_load_si512((const void *)(wuA + (size_t)g0 * 32));
                __m512i wuBv = _mm512_load_si512((const void *)(wuB + (size_t)g0 * 32));
                __m512i svA = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(scA[g0])), _mm256_set1_epi32(scA[g0 + 1]), 1);
                __m512i svB = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(scB[g0])), _mm256_set1_epi32(scB[g0 + 1]), 1);
                int32_t mA0 = mnA[g0], mA1 = mnA[g0 + 1], mB0 = mnB[g0], mB1 = mnB[g0 + 1];
                for (int t = 0; t < bn; t++) {
                    __m512i xv = _mm512_loadu_si512((const void *)(qxp[t] + (size_t)g0 * 32));
                    int32_t s0 = sum32p[t][g0], s1 = sum32p[t][g0 + 1];
                    iaccA[t] = _mm512_add_epi32(iaccA[t], _mm512_mullo_epi32(_mm512_dpbusd_epi32(z512, wuAv, xv), svA));
                    iaccB[t] = _mm512_add_epi32(iaccB[t], _mm512_mullo_epi32(_mm512_dpbusd_epi32(z512, wuBv, xv), svB));
                    ibiasA[t] += mA0 * s0 + mA1 * s1;
                    ibiasB[t] += mB0 * s0 + mB1 * s1;
                }
            }
            float da = dA[s], db = dB[s], dma = dmA[s], dmb = dmB[s];
            for (int t = 0; t < bn; t++) {
                float sxs = sxp[t][s];
                accA[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iaccA[t]), _mm512_set1_ps(da * sxs), accA[t]);
                accB[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iaccB[t]), _mm512_set1_ps(db * sxs), accB[t]);
                biasA[t] += (dma * sxs) * (float)ibiasA[t];
                biasB[t] += (dmb * sxs) * (float)ibiasB[t];
            }
        }
        for (int t = 0; t < bn; t++) {
            out[(size_t)(t0 + t) * ldo + row_i]     = _mm512_reduce_add_ps(accA[t]) - bias_mul * biasA[t];
            out[(size_t)(t0 + t) * ldo + row_i + 1] = _mm512_reduce_add_ps(accB[t]) - bias_mul * biasB[t];
        }
    }
}

// Shared zero-spill 4-row x 4-token AVX-512 VNNI runner for unpacked 256-superblock quants (IQ4_XS, Q4_K, Q5_K).
static inline void q4e_k_sb256_sweep4(
    const uint8_t wu[4][4096],
    const float dm_d[4][16], const float dm_min[4][16],
    const int32_t sc[4][128], const int32_t mn[4][128],
    int nsb, float bias_mul, const Q4eQxView *V, float *out, int ldo, int nb, int row_i) {
    const __m512i z512 = _mm512_setzero_si512();
    int t0 = 0;
    for (; t0 + 3 < nb; t0 += 4) {
        const int8_t *qxp[4]; const float *sxp[4]; const int32_t *sum32p[4];
        for (int t = 0; t < 4; t++) {
            qxp[t] = V->qx + (size_t)(t0 + t) * V->qx_stride;
            sxp[t] = V->sx + (size_t)(t0 + t) * V->sx_stride;
            sum32p[t] = V->sumx32 + (size_t)(t0 + t) * V->s32_stride;
        }
        float acc_s[4][4][16] __attribute__((aligned(64)));
        float bias[4][4];
        memset(acc_s, 0, sizeof(acc_s));
        memset(bias, 0, sizeof(bias));
        for (int s = 0; s < nsb; s++) {
            __m512i iacc[4][4];
            int32_t ibias[4][4];
            for (int r = 0; r < 4; r++)
                for (int t = 0; t < 4; t++) { iacc[r][t] = z512; ibias[r][t] = 0; }
            for (int pair = 0; pair < 4; pair++) {
                int g0 = s * 8 + 2 * pair;
                __m512i xv[4];
                int32_t s0[4], s1[4];
                for (int t = 0; t < 4; t++) {
                    xv[t] = _mm512_loadu_si512((const void *)(qxp[t] + (size_t)g0 * 32));
                    s0[t] = sum32p[t][g0]; s1[t] = sum32p[t][g0 + 1];
                }
                for (int r = 0; r < 4; r++) {
                    __m512i wr = _mm512_load_si512((const void *)(wu[r] + (size_t)g0 * 32));
                    __m512i sv = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc[r][g0])), _mm256_set1_epi32(sc[r][g0 + 1]), 1);
                    int32_t m0 = mn[r][g0], m1 = mn[r][g0 + 1];
                    for (int t = 0; t < 4; t++) {
                        iacc[r][t] = _mm512_add_epi32(iacc[r][t], _mm512_mullo_epi32(_mm512_dpbusd_epi32(z512, wr, xv[t]), sv));
                        ibias[r][t] += m0 * s0[t] + m1 * s1[t];
                    }
                }
            }
            for (int r = 0; r < 4; r++) {
                float dr = dm_d[r][s], dmr = dm_min[r][s];
                for (int t = 0; t < 4; t++) {
                    float sxs = sxp[t][s];
                    __m512 a = _mm512_load_ps(acc_s[r][t]);
                    a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iacc[r][t]), _mm512_set1_ps(dr * sxs), a);
                    _mm512_store_ps(acc_s[r][t], a);
                    bias[r][t] += (dmr * sxs) * (float)ibias[r][t];
                }
            }
        }
        for (int r = 0; r < 4; r++)
            for (int t = 0; t < 4; t++)
                out[(size_t)(t0 + t) * ldo + row_i + r] = _mm512_reduce_add_ps(_mm512_load_ps(acc_s[r][t])) - bias_mul * bias[r][t];
    }
    if (t0 < nb) {
        int bn = nb - t0;
        for (int r = 0; r < 4; r += 2) {
            q4e_k_sb256_sweep2(wu[r], wu[r + 1], dm_d[r], dm_d[r + 1], dm_min[r], dm_min[r + 1],
                               sc[r], sc[r + 1], mn[r], mn[r + 1], nsb, bias_mul,
                               &(Q4eQxView){ V->qx + (size_t)t0 * V->qx_stride, V->sx + (size_t)t0 * V->sx_stride,
                                             V->sumx16, V->sumx32 + (size_t)t0 * V->s32_stride,
                                             V->qx_stride, V->sx_stride, V->s16_stride, V->s32_stride },
                               out + (size_t)t0 * ldo, ldo, bn, row_i + r);
        }
    }
}

static void q4e_k_q5_k_qx(const uint8_t *wb, size_t rb, int k, const Q4eQxView *V,
                          float *out, int ldo, int nb, int i0, int i1) {
    if (nb >= 4 && k <= 4096) {
        const __m256i m0f = _mm256_set1_epi8(0x0f), b16 = _mm256_set1_epi8(16);
        const int nsb = k / QK_K;
        uint8_t wu[4][4096] __attribute__((aligned(64)));
        float dm_d[4][16], dm_min[4][16];
        int32_t sc[4][128], mn[4][128];
        int i = i0;
        for (; i + 3 < i1; i += 4) {
            for (int r = 0; r < 4; r++) {
                const uint8_t *row = wb + (size_t)(i + r) * rb;
                for (int s = 0; s < nsb; s++) {
                    const uint8_t *sb = row + (size_t)s * Q5_K_BLOCK;
                    dm_d[r][s] = q4e_k_f16(kq_u16(sb)); dm_min[r][s] = q4e_k_f16(kq_u16(sb + 2));
                    __m256i qh = _mm256_loadu_si256((const __m256i *)(sb + 16));
                    for (int pair = 0; pair < 4; pair++) {
                        int g0 = s * 8 + 2 * pair;
                        q4k_scale_min(sb + 4, 2 * pair, &sc[r][g0], &mn[r][g0]);
                        q4k_scale_min(sb + 4, 2 * pair + 1, &sc[r][g0 + 1], &mn[r][g0 + 1]);
                        __m256i qs = _mm256_loadu_si256((const __m256i *)(sb + 48 + 32 * pair));
                        __m256i q0 = _mm256_and_si256(qs, m0f), q1 = _mm256_and_si256(_mm256_srli_epi16(qs, 4), m0f);
                        q0 = _mm256_mask_add_epi8(q0, _mm256_test_epi8_mask(qh, _mm256_set1_epi8((char)(1u << (2 * pair)))), q0, b16);
                        q1 = _mm256_mask_add_epi8(q1, _mm256_test_epi8_mask(qh, _mm256_set1_epi8((char)(1u << (2 * pair + 1)))), q1, b16);
                        _mm512_store_si512((void *)(wu[r] + (size_t)g0 * 32), _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1));
                    }
                }
            }
            q4e_k_sb256_sweep4(wu, dm_d, dm_min, sc, mn, nsb, 1.0f, V, out, ldo, nb, i);
        }
        if (i < i1) {
            for (int t0 = 0; t0 < nb; t0 += Q4E_VNNI_BN) {
                int bn = nb - t0 < Q4E_VNNI_BN ? nb - t0 : Q4E_VNNI_BN;
                q4e_k_q5_k_rows(wb, rb, k, out, ldo, V, t0, t0, bn, i, i1);
            }
        }
        return;
    }
    const int rstep = k >= 4096 ? 4 : 8;
    for (int r0 = i0; r0 < i1; r0 += rstep) {
        int r1 = r0 + rstep < i1 ? r0 + rstep : i1;
        for (int t0 = 0; t0 < nb; t0 += Q4E_VNNI_BN) {
            int bn = nb - t0 < Q4E_VNNI_BN ? nb - t0 : Q4E_VNNI_BN;
            if (bn == 8) q4e_k_q5_k_rows(wb, rb, k, out, ldo, V, t0, t0, 8, r0, r1);
            else if (bn == 1) q4e_k_q5_k_rows(wb, rb, k, out, ldo, V, t0, t0, 1, r0, r1);
            else q4e_k_q5_k_rows(wb, rb, k, out, ldo, V, t0, t0, bn, r0, r1);
        }
    }
}

static void q4e_k_q5_k(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                       float *out, int ldo, int nb, int i0, int i1) {
    const int rstep = k >= 4096 ? 4 : 8;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx256(x + (size_t)p0 * ldx, ldx, k, pn);
        Q4eQxView V = q4e_qx_view_from_cache(C);
        for (int r0 = i0; r0 < i1; r0 += rstep) {
            int r1 = r0 + rstep < i1 ? r0 + rstep : i1;
            for (int t0 = 0; t0 < pn; t0 += Q4E_VNNI_BN) {
                int bn = pn - t0 < Q4E_VNNI_BN ? pn - t0 : Q4E_VNNI_BN;
                int b = p0 + t0;
                if (bn == 8) q4e_k_q5_k_rows(wb, rb, k, out, ldo, &V, t0, b, 8, r0, r1);
                else if (bn == 1) q4e_k_q5_k_rows(wb, rb, k, out, ldo, &V, t0, b, 1, r0, r1);
                else q4e_k_q5_k_rows(wb, rb, k, out, ldo, &V, t0, b, bn, r0, r1);
            }
        }
    }
}

// ---- 7. Q4_K (256-sb)
static inline __attribute__((always_inline)) void q4e_k_q4_k_rows(
    const uint8_t *wb, size_t rb, int k, float *out, int ldo,
    const Q4eQxView *V, int t0, int b, int bn, int r0, int r1) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m512i z512 = _mm512_setzero_si512();
    const int nsb = k / QK_K;
    const int8_t *qxp[Q4E_VNNI_BN];
    const float *sxp[Q4E_VNNI_BN];
    const int32_t *sum32p[Q4E_VNNI_BN];
    for (int t = 0; t < bn; t++) {
        qxp[t] = V->qx + (size_t)(t0 + t) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + t) * V->sx_stride;
        sum32p[t] = V->sumx32 + (size_t)(t0 + t) * V->s32_stride;
    }
    int i = r0;
    if (bn == 8) {
        for (; i + 1 < r1; i += 2) {
            const uint8_t *rowA = wb + (size_t)i * rb, *rowB = rowA + rb;
            __m512 accA[8], accB[8];
            float mbiasA[8], mbiasB[8];
            for (int t = 0; t < 8; t++) {
                accA[t] = _mm512_setzero_ps(); accB[t] = _mm512_setzero_ps();
                mbiasA[t] = 0.0f; mbiasB[t] = 0.0f;
            }
            for (int s = 0; s < nsb; s++) {
                const uint8_t *sbA = rowA + (size_t)s * Q4_K_BLOCK, *sbB = rowB + (size_t)s * Q4_K_BLOCK;
                float dA = q4e_k_f16(kq_u16(sbA)), dminA = q4e_k_f16(kq_u16(sbA + 2));
                float dB = q4e_k_f16(kq_u16(sbB)), dminB = q4e_k_f16(kq_u16(sbB + 2));
                __m512i iaccA[8], iaccB[8];
                int32_t iminA[8], iminB[8];
                for (int t = 0; t < 8; t++) { iaccA[t] = z512; iaccB[t] = z512; iminA[t] = 0; iminB[t] = 0; }
                for (int pair = 0; pair < 4; pair++) {
                    int scA0, mA0, scA1, mA1, scB0, mB0, scB1, mB1;
                    q4k_scale_min(sbA + 4, 2 * pair, &scA0, &mA0);
                    q4k_scale_min(sbA + 4, 2 * pair + 1, &scA1, &mA1);
                    q4k_scale_min(sbB + 4, 2 * pair, &scB0, &mB0);
                    q4k_scale_min(sbB + 4, 2 * pair + 1, &scB1, &mB1);
                    __m512i svA = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(scA0)), _mm256_set1_epi32(scA1), 1);
                    __m512i svB = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(scB0)), _mm256_set1_epi32(scB1), 1);
                    __m256i qsA = _mm256_loadu_si256((const __m256i *)(sbA + 16 + 32 * pair));
                    __m512i q64A = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(qsA, m0f)),
                                                      _mm256_and_si256(_mm256_srli_epi16(qsA, 4), m0f), 1);
                    __m256i qsB = _mm256_loadu_si256((const __m256i *)(sbB + 16 + 32 * pair));
                    __m512i q64B = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(qsB, m0f)),
                                                      _mm256_and_si256(_mm256_srli_epi16(qsB, 4), m0f), 1);
                    int g0 = s * 8 + 2 * pair;
                    for (int t = 0; t < 8; t++) {
                        __m512i xv = _mm512_loadu_si512((const void *)(qxp[t] + (size_t)g0 * 32));
                        int32_t s0 = sum32p[t][g0], s1 = sum32p[t][g0 + 1];
                        iaccA[t] = _mm512_add_epi32(iaccA[t], _mm512_mullo_epi32(_mm512_dpbusd_epi32(z512, q64A, xv), svA));
                        iaccB[t] = _mm512_add_epi32(iaccB[t], _mm512_mullo_epi32(_mm512_dpbusd_epi32(z512, q64B, xv), svB));
                        iminA[t] += mA0 * s0 + mA1 * s1;
                        iminB[t] += mB0 * s0 + mB1 * s1;
                    }
                }
                for (int t = 0; t < 8; t++) {
                    float sxs = sxp[t][s];
                    accA[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iaccA[t]), _mm512_set1_ps(dA * sxs), accA[t]);
                    accB[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iaccB[t]), _mm512_set1_ps(dB * sxs), accB[t]);
                    mbiasA[t] += (dminA * sxs) * (float)iminA[t];
                    mbiasB[t] += (dminB * sxs) * (float)iminB[t];
                }
            }
            for (int t = 0; t < 8; t++) {
                out[(size_t)(b + t) * ldo + i]     = _mm512_reduce_add_ps(accA[t]) - mbiasA[t];
                out[(size_t)(b + t) * ldo + i + 1] = _mm512_reduce_add_ps(accB[t]) - mbiasB[t];
            }
        }
    }
    for (; i < r1; i++) {
        const uint8_t *row = wb + (size_t)i * rb;
        __m512 acc[Q4E_VNNI_BN];
        float mbias[Q4E_VNNI_BN];
        for (int t = 0; t < bn; t++) { acc[t] = _mm512_setzero_ps(); mbias[t] = 0.0f; }
        for (int s = 0; s < nsb; s++) {
            const uint8_t *sb = row + (size_t)s * Q4_K_BLOCK;
            float d = q4e_k_f16(kq_u16(sb)), dmin = q4e_k_f16(kq_u16(sb + 2));
            __m512i iacc[Q4E_VNNI_BN];
            int32_t imin[Q4E_VNNI_BN];
            for (int t = 0; t < bn; t++) { iacc[t] = z512; imin[t] = 0; }
            for (int pair = 0; pair < 4; pair++) {
                int sc0, m0, sc1, m1;
                q4k_scale_min(sb + 4, 2 * pair, &sc0, &m0);
                q4k_scale_min(sb + 4, 2 * pair + 1, &sc1, &m1);
                __m512i sv = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc0)), _mm256_set1_epi32(sc1), 1);
                __m256i qs = _mm256_loadu_si256((const __m256i *)(sb + 16 + 32 * pair));
                __m256i q0 = _mm256_and_si256(qs, m0f);
                __m256i q1 = _mm256_and_si256(_mm256_srli_epi16(qs, 4), m0f);
                __m512i q64 = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
                int g0 = s * 8 + 2 * pair;
                for (int t = 0; t < bn; t++) {
                    __m512i dp = _mm512_dpbusd_epi32(z512, q64, _mm512_loadu_si512((const void *)(qxp[t] + (size_t)g0 * 32)));
                    iacc[t] = _mm512_add_epi32(iacc[t], _mm512_mullo_epi32(dp, sv));
                    imin[t] += m0 * sum32p[t][g0] + m1 * sum32p[t][g0 + 1];
                }
            }
            for (int t = 0; t < bn; t++) {
                float sxs = sxp[t][s];
                acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iacc[t]), _mm512_set1_ps(d * sxs), acc[t]);
                mbias[t] += (dmin * sxs) * (float)imin[t];
            }
        }
        for (int t = 0; t < bn; t++)
            out[(size_t)(b + t) * ldo + i] = _mm512_reduce_add_ps(acc[t]) - mbias[t];
    }
}

static void q4e_k_q4_k_qx(const uint8_t *wb, size_t rb, int k, const Q4eQxView *V,
                          float *out, int ldo, int nb, int i0, int i1) {
    if (nb >= 4 && k <= 4096) {
        const __m256i m0f = _mm256_set1_epi8(0x0f);
        const int nsb = k / QK_K;
        uint8_t wu[4][4096] __attribute__((aligned(64)));
        float dm_d[4][16], dm_min[4][16];
        int32_t sc[4][128], mn[4][128];
        int i = i0;
        for (; i + 3 < i1; i += 4) {
            for (int r = 0; r < 4; r++) {
                const uint8_t *row = wb + (size_t)(i + r) * rb;
                for (int s = 0; s < nsb; s++) {
                    const uint8_t *sb = row + (size_t)s * Q4_K_BLOCK;
                    dm_d[r][s] = q4e_k_f16(kq_u16(sb)); dm_min[r][s] = q4e_k_f16(kq_u16(sb + 2));
                    for (int pair = 0; pair < 4; pair++) {
                        int g0 = s * 8 + 2 * pair;
                        q4k_scale_min(sb + 4, 2 * pair, &sc[r][g0], &mn[r][g0]);
                        q4k_scale_min(sb + 4, 2 * pair + 1, &sc[r][g0 + 1], &mn[r][g0 + 1]);
                        __m256i qs = _mm256_loadu_si256((const __m256i *)(sb + 16 + 32 * pair));
                        _mm512_store_si512((void *)(wu[r] + (size_t)g0 * 32), _mm512_inserti64x4(
                            _mm512_castsi256_si512(_mm256_and_si256(qs, m0f)), _mm256_and_si256(_mm256_srli_epi16(qs, 4), m0f), 1));
                    }
                }
            }
            q4e_k_sb256_sweep4(wu, dm_d, dm_min, sc, mn, nsb, 1.0f, V, out, ldo, nb, i);
        }
        if (i < i1) {
            for (int t0 = 0; t0 < nb; t0 += Q4E_VNNI_BN) {
                int bn = nb - t0 < Q4E_VNNI_BN ? nb - t0 : Q4E_VNNI_BN;
                q4e_k_q4_k_rows(wb, rb, k, out, ldo, V, t0, t0, bn, i, i1);
            }
        }
        return;
    }
    const int rstep = k >= 4096 ? 4 : 8;
    for (int r0 = i0; r0 < i1; r0 += rstep) {
        int r1 = r0 + rstep < i1 ? r0 + rstep : i1;
        for (int t0 = 0; t0 < nb; t0 += Q4E_VNNI_BN) {
            int bn = nb - t0 < Q4E_VNNI_BN ? nb - t0 : Q4E_VNNI_BN;
            if (bn == 8) q4e_k_q4_k_rows(wb, rb, k, out, ldo, V, t0, t0, 8, r0, r1);
            else if (bn == 1) q4e_k_q4_k_rows(wb, rb, k, out, ldo, V, t0, t0, 1, r0, r1);
            else q4e_k_q4_k_rows(wb, rb, k, out, ldo, V, t0, t0, bn, r0, r1);
        }
    }
}

static void q4e_k_q4_k(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                       float *out, int ldo, int nb, int i0, int i1) {
    const int rstep = k >= 4096 ? 4 : 8;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx256(x + (size_t)p0 * ldx, ldx, k, pn);
        Q4eQxView V = q4e_qx_view_from_cache(C);
        for (int r0 = i0; r0 < i1; r0 += rstep) {
            int r1 = r0 + rstep < i1 ? r0 + rstep : i1;
            for (int t0 = 0; t0 < pn; t0 += Q4E_VNNI_BN) {
                int bn = pn - t0 < Q4E_VNNI_BN ? pn - t0 : Q4E_VNNI_BN;
                int b = p0 + t0;
                if (bn == 8) q4e_k_q4_k_rows(wb, rb, k, out, ldo, &V, t0, b, 8, r0, r1);
                else if (bn == 1) q4e_k_q4_k_rows(wb, rb, k, out, ldo, &V, t0, b, 1, r0, r1);
                else q4e_k_q4_k_rows(wb, rb, k, out, ldo, &V, t0, b, bn, r0, r1);
            }
        }
    }
}

// ---- 8. Q3_K (256-sb)
static void q4e_k_q3_k(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                       float *out, int ldo, int nb, int i0, int i1) {
    const __m256i m03 = _mm256_set1_epi8(0x03), z256 = _mm256_setzero_si256(), b4 = _mm256_set1_epi8(4);
    const __m512i z512 = _mm512_setzero_si512();
    const int nsb = k / QK_K;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx256(x + (size_t)p0 * ldx, ldx, k, pn);
        for (int r0 = i0; r0 < i1; r0 += 16) {
            int r1 = r0 + 16 < i1 ? r0 + 16 : i1;
            for (int t0 = 0; t0 < pn; t0 += Q4E_VNNI_BN) {
                int bn = pn - t0 < Q4E_VNNI_BN ? pn - t0 : Q4E_VNNI_BN;
                int b = p0 + t0;
                for (int i = r0; i < r1; i++) {
            const uint8_t *row = wb + (size_t)i * rb;
            __m512 acc[Q4E_VNNI_BN];
            float bias[Q4E_VNNI_BN];
            for (int t = 0; t < bn; t++) { acc[t] = _mm512_setzero_ps(); bias[t] = 0.0f; }
            for (int s = 0; s < nsb; s++) {
                const uint8_t *sb = row + (size_t)s * Q3_K_BLOCK;
                float d = q4e_k_f16(kq_u16(sb + 108));
                __m256i hm = _mm256_loadu_si256((const __m256i *)sb);
                __m512i iacc[Q4E_VNNI_BN];
                int32_t ibias[Q4E_VNNI_BN];
                for (int t = 0; t < bn; t++) { iacc[t] = z512; ibias[t] = 0; }
                for (int n = 0; n < 2; n++) {
                    __m256i qs = _mm256_loadu_si256((const __m256i *)(sb + 32 + 32 * n));
                    for (int hp = 0; hp < 2; hp++) {
                        int j0 = 4 * n + 2 * hp, j1 = j0 + 1;
                        __m256i l0 = _mm256_and_si256(_mm256_srli_epi16(qs, 4 * hp), m03);
                        __m256i l1 = _mm256_and_si256(_mm256_srli_epi16(qs, 4 * hp + 2), m03);
                        __m256i h0 = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm, _mm256_set1_epi8((char)(1u << j0))), z256), b4);
                        __m256i h1 = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm, _mm256_set1_epi8((char)(1u << j1))), z256), b4);
                        __m512i q64 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_or_si256(l0, h0)), _mm256_or_si256(l1, h1), 1);
                        int32_t c0 = q3k_scale(sb, 2*j0+0) - 32, c1 = q3k_scale(sb, 2*j0+1) - 32;
                        int32_t c2 = q3k_scale(sb, 2*j1+0) - 32, c3 = q3k_scale(sb, 2*j1+1) - 32;
                        __m512i sv = q4e_bcast4x4_i32(c0, c1, c2, c3);
                        int xoff = s * 256 + j0 * 32, soff = s * 16 + 2 * j0;
                        for (int t = 0; t < bn; t++) {
                            __m512i dp = _mm512_dpbusd_epi32(z512, q64, _mm512_loadu_si512((const void *)(q4e_qx_row(C, t0 + t) + xoff)));
                            iacc[t] = _mm512_add_epi32(iacc[t], _mm512_mullo_epi32(dp, sv));
                            const int32_t *st16 = C->sumx16[t0 + t] + soff;
                            ibias[t] += c0*st16[0] + c1*st16[1] + c2*st16[2] + c3*st16[3];
                        }
                    }
                }
                for (int t = 0; t < bn; t++) {
                    float ds = d * C->sx[t0 + t][s];
                    acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iacc[t]), _mm512_set1_ps(ds), acc[t]);
                    bias[t] += ds * (float)ibias[t];
                }
            }
            for (int t = 0; t < bn; t++)
                out[(size_t)(b + t) * ldo + i] = _mm512_reduce_add_ps(acc[t]) - 4.0f * bias[t];
        }
    }
        }
    }
}

// ---- 9. Q2_K (256-sb)
static void q4e_k_q2_k(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                       float *out, int ldo, int nb, int i0, int i1) {
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m512i z512 = _mm512_setzero_si512();
    const int nsb = k / QK_K;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx256(x + (size_t)p0 * ldx, ldx, k, pn);
        for (int r0 = i0; r0 < i1; r0 += 16) {
            int r1 = r0 + 16 < i1 ? r0 + 16 : i1;
            for (int t0 = 0; t0 < pn; t0 += Q4E_VNNI_BN) {
                int bn = pn - t0 < Q4E_VNNI_BN ? pn - t0 : Q4E_VNNI_BN;
                int b = p0 + t0;
                for (int i = r0; i < r1; i++) {
            const uint8_t *row = wb + (size_t)i * rb;
            __m512 acc[Q4E_VNNI_BN];
            float mbias[Q4E_VNNI_BN];
            for (int t = 0; t < bn; t++) { acc[t] = _mm512_setzero_ps(); mbias[t] = 0.0f; }
            for (int s = 0; s < nsb; s++) {
                const uint8_t *sb = row + (size_t)s * 84;
                float d = q4e_k_f16(kq_u16(sb + 80)), dmin = q4e_k_f16(kq_u16(sb + 82));
                __m512i iacc[Q4E_VNNI_BN];
                int32_t imin[Q4E_VNNI_BN];
                for (int t = 0; t < bn; t++) { iacc[t] = z512; imin[t] = 0; }
                for (int n = 0; n < 2; n++) {
                    __m256i qs = _mm256_loadu_si256((const __m256i *)(sb + 16 + 32 * n));
                    for (int hp = 0; hp < 2; hp++) {
                        int j0 = 4 * n + 2 * hp, j1 = j0 + 1;
                        __m256i q0 = _mm256_and_si256(_mm256_srli_epi16(qs, 4 * hp), m03);
                        __m256i q1 = _mm256_and_si256(_mm256_srli_epi16(qs, 4 * hp + 2), m03);
                        __m512i q64 = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
                        int32_t c0 = sb[2*j0+0] & 15, c1 = sb[2*j0+1] & 15, c2 = sb[2*j1+0] & 15, c3 = sb[2*j1+1] & 15;
                        int32_t m0 = sb[2*j0+0] >> 4, m1 = sb[2*j0+1] >> 4, m2 = sb[2*j1+0] >> 4, m3 = sb[2*j1+1] >> 4;
                        __m512i sv = q4e_bcast4x4_i32(c0, c1, c2, c3);
                        int xoff = s * 256 + j0 * 32, soff = s * 16 + 2 * j0;
                        for (int t = 0; t < bn; t++) {
                            __m512i dp = _mm512_dpbusd_epi32(z512, q64, _mm512_loadu_si512((const void *)(q4e_qx_row(C, t0 + t) + xoff)));
                            iacc[t] = _mm512_add_epi32(iacc[t], _mm512_mullo_epi32(dp, sv));
                            const int32_t *st16 = C->sumx16[t0 + t] + soff;
                            imin[t] += m0*st16[0] + m1*st16[1] + m2*st16[2] + m3*st16[3];
                        }
                    }
                }
                for (int t = 0; t < bn; t++) {
                    float sxs = C->sx[t0 + t][s];
                    acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iacc[t]), _mm512_set1_ps(d * sxs), acc[t]);
                    mbias[t] += (dmin * sxs) * (float)imin[t];
                }
            }
            for (int t = 0; t < bn; t++)
                out[(size_t)(b + t) * ldo + i] = _mm512_reduce_add_ps(acc[t]) - mbias[t];
        }
    }
        }
    }
}

// ---- 10. IQ4_XS (256-sb)
static inline __attribute__((always_inline)) void q4e_k_iq4_xs_rows(
    const uint8_t *wb, size_t rb, int k, float *out, int ldo,
    const Q4eQxView *V, int t0, int b, int bn, int r0, int r1) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m512i z512 = _mm512_setzero_si512();
    const __m128i lut128 = _mm_xor_si128(_mm_loadu_si128((const __m128i *)kvalues_iq4nl), _mm_set1_epi8((char)0x80));
    const __m512i lut = _mm512_broadcast_i32x4(lut128);
    const int nsb = k / QK_K;
    const int8_t *qxp[Q4E_VNNI_BN];
    const float *sxp[Q4E_VNNI_BN];
    const int32_t *sum32p[Q4E_VNNI_BN];
    for (int t = 0; t < bn; t++) {
        qxp[t] = V->qx + (size_t)(t0 + t) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + t) * V->sx_stride;
        sum32p[t] = V->sumx32 + (size_t)(t0 + t) * V->s32_stride;
    }
    int i = r0;
    if (bn == 8) {
        for (; i + 1 < r1; i += 2) {
            const uint8_t *rowA = wb + (size_t)i * rb, *rowB = rowA + rb;
            __m512 accA[8], accB[8];
            float biasA[8], biasB[8];
            for (int t = 0; t < 8; t++) {
                accA[t] = _mm512_setzero_ps(); accB[t] = _mm512_setzero_ps();
                biasA[t] = 0.0f; biasB[t] = 0.0f;
            }
            for (int s = 0; s < nsb; s++) {
                const uint8_t *sbA = rowA + (size_t)s * 136, *sbB = rowB + (size_t)s * 136;
                float dA = q4e_k_f16(kq_u16(sbA)), dB = q4e_k_f16(kq_u16(sbB));
                uint16_t shA = kq_u16(sbA + 2), shB = kq_u16(sbB + 2);
                __m512i iaccA[8], iaccB[8];
                int32_t ibiasA[8], ibiasB[8];
                for (int t = 0; t < 8; t++) { iaccA[t] = z512; iaccB[t] = z512; ibiasA[t] = 0; ibiasB[t] = 0; }
                for (int pair = 0; pair < 4; pair++) {
                    int ib0 = 2 * pair, ib1 = ib0 + 1;
                    int lsA0 = ((sbA[4 + pair] & 15) | (((shA >> (2 * ib0)) & 3) << 4)) - 32;
                    int lsA1 = ((sbA[4 + pair] >> 4) | (((shA >> (2 * ib1)) & 3) << 4)) - 32;
                    int lsB0 = ((sbB[4 + pair] & 15) | (((shB >> (2 * ib0)) & 3) << 4)) - 32;
                    int lsB1 = ((sbB[4 + pair] >> 4) | (((shB >> (2 * ib1)) & 3) << 4)) - 32;
                    __m512i svA = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(lsA0)), _mm256_set1_epi32(lsA1), 1);
                    __m512i svB = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(lsB0)), _mm256_set1_epi32(lsB1), 1);
                    __m256i rawA = _mm256_loadu_si256((const __m256i *)(sbA + 8 + 32 * pair));
                    __m256i loA = _mm256_and_si256(rawA, m0f), hiA = _mm256_and_si256(_mm256_srli_epi16(rawA, 4), m0f);
                    __m512i wuA = _mm512_shuffle_epi8(lut, _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_permute2x128_si256(loA, hiA, 0x20)),
                                                                              _mm256_permute2x128_si256(loA, hiA, 0x31), 1));
                    __m256i rawB = _mm256_loadu_si256((const __m256i *)(sbB + 8 + 32 * pair));
                    __m256i loB = _mm256_and_si256(rawB, m0f), hiB = _mm256_and_si256(_mm256_srli_epi16(rawB, 4), m0f);
                    __m512i wuB = _mm512_shuffle_epi8(lut, _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_permute2x128_si256(loB, hiB, 0x20)),
                                                                              _mm256_permute2x128_si256(loB, hiB, 0x31), 1));
                    int g0 = s * 8 + ib0;
                    for (int t = 0; t < 8; t++) {
                        __m512i xv = _mm512_loadu_si512((const void *)(qxp[t] + (size_t)g0 * 32));
                        int32_t s0 = sum32p[t][g0], s1 = sum32p[t][g0 + 1];
                        iaccA[t] = _mm512_add_epi32(iaccA[t], _mm512_mullo_epi32(_mm512_dpbusd_epi32(z512, wuA, xv), svA));
                        iaccB[t] = _mm512_add_epi32(iaccB[t], _mm512_mullo_epi32(_mm512_dpbusd_epi32(z512, wuB, xv), svB));
                        ibiasA[t] += lsA0 * s0 + lsA1 * s1;
                        ibiasB[t] += lsB0 * s0 + lsB1 * s1;
                    }
                }
                for (int t = 0; t < 8; t++) {
                    float sxs = sxp[t][s];
                    float dsA = dA * sxs, dsB = dB * sxs;
                    accA[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iaccA[t]), _mm512_set1_ps(dsA), accA[t]);
                    accB[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iaccB[t]), _mm512_set1_ps(dsB), accB[t]);
                    biasA[t] += dsA * (float)ibiasA[t];
                    biasB[t] += dsB * (float)ibiasB[t];
                }
            }
            for (int t = 0; t < 8; t++) {
                out[(size_t)(b + t) * ldo + i]     = _mm512_reduce_add_ps(accA[t]) - 128.0f * biasA[t];
                out[(size_t)(b + t) * ldo + i + 1] = _mm512_reduce_add_ps(accB[t]) - 128.0f * biasB[t];
            }
        }
    }
    for (; i < r1; i++) {
        const uint8_t *row = wb + (size_t)i * rb;
        __m512 acc[Q4E_VNNI_BN];
        float bias[Q4E_VNNI_BN];
        for (int t = 0; t < bn; t++) { acc[t] = _mm512_setzero_ps(); bias[t] = 0.0f; }
        for (int s = 0; s < nsb; s++) {
            const uint8_t *sb = row + (size_t)s * 136;
            float d = q4e_k_f16(kq_u16(sb));
            uint16_t sh = kq_u16(sb + 2);
            __m512i iacc[Q4E_VNNI_BN];
            int32_t ibias[Q4E_VNNI_BN];
            for (int t = 0; t < bn; t++) { iacc[t] = z512; ibias[t] = 0; }
            for (int pair = 0; pair < 4; pair++) {
                int ib0 = 2 * pair, ib1 = ib0 + 1;
                int ls0 = ((sb[4 + pair] & 15) | (((sh >> (2 * ib0)) & 3) << 4)) - 32;
                int ls1 = ((sb[4 + pair] >> 4) | (((sh >> (2 * ib1)) & 3) << 4)) - 32;
                __m512i sv = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(ls0)), _mm256_set1_epi32(ls1), 1);
                __m256i raw = _mm256_loadu_si256((const __m256i *)(sb + 8 + 32 * pair));
                __m256i lo = _mm256_and_si256(raw, m0f), hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f);
                __m256i v0 = _mm256_permute2x128_si256(lo, hi, 0x20), v1 = _mm256_permute2x128_si256(lo, hi, 0x31);
                __m512i wu = _mm512_shuffle_epi8(lut, _mm512_inserti64x4(_mm512_castsi256_si512(v0), v1, 1));
                int g0 = s * 8 + ib0;
                for (int t = 0; t < bn; t++) {
                    __m512i dp = _mm512_dpbusd_epi32(z512, wu, _mm512_loadu_si512((const void *)(qxp[t] + (size_t)g0 * 32)));
                    iacc[t] = _mm512_add_epi32(iacc[t], _mm512_mullo_epi32(dp, sv));
                    ibias[t] += ls0 * sum32p[t][g0] + ls1 * sum32p[t][g0 + 1];
                }
            }
            for (int t = 0; t < bn; t++) {
                float ds = d * sxp[t][s];
                acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iacc[t]), _mm512_set1_ps(ds), acc[t]);
                bias[t] += ds * (float)ibias[t];
            }
        }
        for (int t = 0; t < bn; t++)
            out[(size_t)(b + t) * ldo + i] = _mm512_reduce_add_ps(acc[t]) - 128.0f * bias[t];
    }
}

static void q4e_k_iq4_xs_qx(const uint8_t *wb, size_t rb, int k, const Q4eQxView *V,
                            float *out, int ldo, int nb, int i0, int i1) {
    if (nb >= 4 && k <= 4096) {
        const __m256i m0f = _mm256_set1_epi8(0x0f);
        const __m128i lut128 = _mm_xor_si128(_mm_loadu_si128((const __m128i *)kvalues_iq4nl), _mm_set1_epi8((char)0x80));
        const __m512i lut = _mm512_broadcast_i32x4(lut128);
        const int nsb = k / QK_K;
        uint8_t wu[4][4096] __attribute__((aligned(64)));
        float dm_d[4][16];
        int32_t sc[4][128];
        int i = i0;
        for (; i + 3 < i1; i += 4) {
            for (int r = 0; r < 4; r++) {
                const uint8_t *row = wb + (size_t)(i + r) * rb;
                for (int s = 0; s < nsb; s++) {
                    const uint8_t *sb = row + (size_t)s * 136;
                    dm_d[r][s] = q4e_k_f16(kq_u16(sb));
                    uint16_t sh = kq_u16(sb + 2);
                    for (int pair = 0; pair < 4; pair++) {
                        int ib0 = 2 * pair, ib1 = ib0 + 1, g0 = s * 8 + ib0;
                        sc[r][g0]     = ((sb[4 + pair] & 15) | (((sh >> (2 * ib0)) & 3) << 4)) - 32;
                        sc[r][g0 + 1] = ((sb[4 + pair] >> 4) | (((sh >> (2 * ib1)) & 3) << 4)) - 32;
                        __m256i raw = _mm256_loadu_si256((const __m256i *)(sb + 8 + 32 * pair));
                        __m256i lo = _mm256_and_si256(raw, m0f), hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f);
                        _mm512_store_si512((void *)(wu[r] + (size_t)g0 * 32), _mm512_shuffle_epi8(lut, _mm512_inserti64x4(
                            _mm512_castsi256_si512(_mm256_permute2x128_si256(lo, hi, 0x20)),
                            _mm256_permute2x128_si256(lo, hi, 0x31), 1)));
                    }
                }
            }
            q4e_k_sb256_sweep4(wu, dm_d, dm_d, sc, sc, nsb, 128.0f, V, out, ldo, nb, i);
        }
        if (i < i1) {
            for (int t0 = 0; t0 < nb; t0 += Q4E_VNNI_BN) {
                int bn = nb - t0 < Q4E_VNNI_BN ? nb - t0 : Q4E_VNNI_BN;
                q4e_k_iq4_xs_rows(wb, rb, k, out, ldo, V, t0, t0, bn, i, i1);
            }
        }
        return;
    }
    const int rstep = k >= 4096 ? 4 : 8;
    for (int r0 = i0; r0 < i1; r0 += rstep) {
        int r1 = r0 + rstep < i1 ? r0 + rstep : i1;
        for (int t0 = 0; t0 < nb; t0 += Q4E_VNNI_BN) {
            int bn = nb - t0 < Q4E_VNNI_BN ? nb - t0 : Q4E_VNNI_BN;
            if (bn == 8) q4e_k_iq4_xs_rows(wb, rb, k, out, ldo, V, t0, t0, 8, r0, r1);
            else if (bn == 1) q4e_k_iq4_xs_rows(wb, rb, k, out, ldo, V, t0, t0, 1, r0, r1);
            else q4e_k_iq4_xs_rows(wb, rb, k, out, ldo, V, t0, t0, bn, r0, r1);
        }
    }
}

static void q4e_k_iq4_xs(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                         float *out, int ldo, int nb, int i0, int i1) {
    const int rstep = k >= 4096 ? 4 : 8;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx256(x + (size_t)p0 * ldx, ldx, k, pn);
        Q4eQxView V = q4e_qx_view_from_cache(C);
        for (int r0 = i0; r0 < i1; r0 += rstep) {
            int r1 = r0 + rstep < i1 ? r0 + rstep : i1;
            for (int t0 = 0; t0 < pn; t0 += Q4E_VNNI_BN) {
                int bn = pn - t0 < Q4E_VNNI_BN ? pn - t0 : Q4E_VNNI_BN;
                int b = p0 + t0;
                if (bn == 8) q4e_k_iq4_xs_rows(wb, rb, k, out, ldo, &V, t0, b, 8, r0, r1);
                else if (bn == 1) q4e_k_iq4_xs_rows(wb, rb, k, out, ldo, &V, t0, b, 1, r0, r1);
                else q4e_k_iq4_xs_rows(wb, rb, k, out, ldo, &V, t0, b, bn, r0, r1);
            }
        }
    }
}

// ---- 11. IQ3_XXS (256-sb)
static void q4e_k_iq3_xxs(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                          float *out, int ldo, int nb, int i0, int i1) {
    const int nsb = k / QK_K;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx256(x + (size_t)p0 * ldx, ldx, k, pn);
        for (int r0 = i0; r0 < i1; r0 += 16) {
            int r1 = r0 + 16 < i1 ? r0 + 16 : i1;
            for (int t0 = 0; t0 < pn; t0 += Q4E_VNNI_BN) {
                int bn = pn - t0 < Q4E_VNNI_BN ? pn - t0 : Q4E_VNNI_BN;
                int b = p0 + t0;
                for (int i = r0; i < r1; i++) {
            const uint8_t *row = wb + (size_t)i * rb;
            __m256 acc[Q4E_VNNI_BN];
            for (int t = 0; t < bn; t++) acc[t] = _mm256_setzero_ps();
            for (int s = 0; s < nsb; s++) {
                const uint8_t *sb = row + (size_t)s * 98;
                float d = q4e_k_f16(kq_u16(sb)) * 0.25f;
                __m256i iacc[Q4E_VNNI_BN];
                for (int t = 0; t < bn; t++) iacc[t] = _mm256_setzero_si256();
                for (int ib = 0; ib < 8; ib++) {
                    uint32_t a = iq_u32(sb + 66 + 4 * ib);
                    __m256i sv = _mm256_set1_epi32((int32_t)(2 * (a >> 28) + 1));
                    const uint8_t *g = sb + 2 + 8 * ib;
                    __m256i gr = q4e_load_g32x8(iq3xxs_grid[g[0]], iq3xxs_grid[g[1]], iq3xxs_grid[g[2]], iq3xxs_grid[g[3]],
                                                iq3xxs_grid[g[4]], iq3xxs_grid[g[5]], iq3xxs_grid[g[6]], iq3xxs_grid[g[7]]);
                    uint32_t sg = (uint32_t)iq_ksigns(a & 127) | ((uint32_t)iq_ksigns((a >> 7) & 127) << 8)
                                | ((uint32_t)iq_ksigns((a >> 14) & 127) << 16) | ((uint32_t)iq_ksigns((a >> 21) & 127) << 24);
                    int xoff = s * 256 + ib * 32;
                    for (int t = 0; t < bn; t++)
                        iacc[t] = _mm256_add_epi32(iacc[t], _mm256_mullo_epi32(q4e_v512_dp_signed32(gr, q4e_qx_row(C, t0 + t) + xoff, sg), sv));
                }
                for (int t = 0; t < bn; t++)
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[t]), _mm256_set1_ps(d * C->sx[t0 + t][s]), acc[t]);
            }
            for (int t = 0; t < bn; t++)
                out[(size_t)(b + t) * ldo + i] = q4e_hsum8_f32(acc[t]);
        }
    }
        }
    }
}

// ---- 12. IQ3_S (256-sb)
static void q4e_k_iq3_s(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                        float *out, int ldo, int nb, int i0, int i1) {
    const __m256i sh8 = _mm256_set_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    const __m256i one32 = _mm256_set1_epi32(1);
    const int nsb = k / QK_K;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx256(x + (size_t)p0 * ldx, ldx, k, pn);
        for (int r0 = i0; r0 < i1; r0 += 16) {
            int r1 = r0 + 16 < i1 ? r0 + 16 : i1;
            for (int t0 = 0; t0 < pn; t0 += Q4E_VNNI_BN) {
                int bn = pn - t0 < Q4E_VNNI_BN ? pn - t0 : Q4E_VNNI_BN;
                int b = p0 + t0;
                for (int i = r0; i < r1; i++) {
            const uint8_t *row = wb + (size_t)i * rb;
            __m256 acc[Q4E_VNNI_BN];
            for (int t = 0; t < bn; t++) acc[t] = _mm256_setzero_ps();
            for (int s = 0; s < nsb; s++) {
                const uint8_t *sb = row + (size_t)s * 110;
                float d = q4e_k_f16(kq_u16(sb));
                __m256i iacc[Q4E_VNNI_BN];
                for (int t = 0; t < bn; t++) iacc[t] = _mm256_setzero_si256();
                for (int ib = 0; ib < 8; ib++) {
                    int32_t ls = 1 + 2 * ((sb[106 + ib / 2] >> (4 * (ib % 2))) & 15);
                    __m256i sv = _mm256_set1_epi32(ls);
                    __m256i ix = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(sb + 2 + 8 * ib)));
                    ix = _mm256_or_si256(ix, _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(sb[66 + ib]), sh8), one32), 8));
                    __m256i gr = _mm256_i32gather_epi32((const int *)iq3s_grid, ix, 4);
                    uint32_t sg = iq_u32(sb + 74 + 4 * ib);
                    int xoff = s * 256 + ib * 32;
                    for (int t = 0; t < bn; t++)
                        iacc[t] = _mm256_add_epi32(iacc[t], _mm256_mullo_epi32(q4e_v512_dp_signed32(gr, q4e_qx_row(C, t0 + t) + xoff, sg), sv));
                }
                for (int t = 0; t < bn; t++)
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[t]), _mm256_set1_ps(d * C->sx[t0 + t][s]), acc[t]);
            }
            for (int t = 0; t < bn; t++)
                out[(size_t)(b + t) * ldo + i] = q4e_hsum8_f32(acc[t]);
        }
    }
        }
    }
}

// ---- 13. IQ2_XXS (256-sb)
static void q4e_k_iq2_xxs(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                          float *out, int ldo, int nb, int i0, int i1) {
    const int nsb = k / QK_K;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx256(x + (size_t)p0 * ldx, ldx, k, pn);
        for (int r0 = i0; r0 < i1; r0 += 16) {
            int r1 = r0 + 16 < i1 ? r0 + 16 : i1;
            for (int t0 = 0; t0 < pn; t0 += Q4E_VNNI_BN) {
                int bn = pn - t0 < Q4E_VNNI_BN ? pn - t0 : Q4E_VNNI_BN;
                int b = p0 + t0;
                for (int i = r0; i < r1; i++) {
            const uint8_t *row = wb + (size_t)i * rb;
            __m256 acc[Q4E_VNNI_BN];
            for (int t = 0; t < bn; t++) acc[t] = _mm256_setzero_ps();
            for (int s = 0; s < nsb; s++) {
                const uint8_t *sb = row + (size_t)s * 66;
                float d = q4e_k_f16(kq_u16(sb)) * 0.125f;
                __m256i iacc[Q4E_VNNI_BN];
                for (int t = 0; t < bn; t++) iacc[t] = _mm256_setzero_si256();
                for (int ib = 0; ib < 8; ib++) {
                    uint32_t a0 = iq_u32(sb + 2 + 8 * ib), a1 = iq_u32(sb + 6 + 8 * ib);
                    __m256i sv = _mm256_set1_epi32((int32_t)(2 * (a1 >> 28) + 1));
                    __m256i gr = q4e_load_g64x4(iq2xxs_grid[a0 & 255], iq2xxs_grid[(a0 >> 8) & 255],
                                                iq2xxs_grid[(a0 >> 16) & 255], iq2xxs_grid[(a0 >> 24) & 255]);
                    uint32_t sg = (uint32_t)iq_ksigns(a1 & 127) | ((uint32_t)iq_ksigns((a1 >> 7) & 127) << 8)
                                | ((uint32_t)iq_ksigns((a1 >> 14) & 127) << 16) | ((uint32_t)iq_ksigns((a1 >> 21) & 127) << 24);
                    int xoff = s * 256 + ib * 32;
                    for (int t = 0; t < bn; t++)
                        iacc[t] = _mm256_add_epi32(iacc[t], _mm256_mullo_epi32(q4e_v512_dp_signed32(gr, q4e_qx_row(C, t0 + t) + xoff, sg), sv));
                }
                for (int t = 0; t < bn; t++)
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[t]), _mm256_set1_ps(d * C->sx[t0 + t][s]), acc[t]);
            }
            for (int t = 0; t < bn; t++)
                out[(size_t)(b + t) * ldo + i] = q4e_hsum8_f32(acc[t]);
        }
    }
        }
    }
}

// ---- 14. IQ2_XS (256-sb)
static void q4e_k_iq2_xs(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                         float *out, int ldo, int nb, int i0, int i1) {
    const int nsb = k / QK_K;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx256(x + (size_t)p0 * ldx, ldx, k, pn);
        for (int r0 = i0; r0 < i1; r0 += 16) {
            int r1 = r0 + 16 < i1 ? r0 + 16 : i1;
            for (int t0 = 0; t0 < pn; t0 += Q4E_VNNI_BN) {
                int bn = pn - t0 < Q4E_VNNI_BN ? pn - t0 : Q4E_VNNI_BN;
                int b = p0 + t0;
                for (int i = r0; i < r1; i++) {
            const uint8_t *row = wb + (size_t)i * rb;
            __m256 acc[Q4E_VNNI_BN];
            for (int t = 0; t < bn; t++) acc[t] = _mm256_setzero_ps();
            for (int s = 0; s < nsb; s++) {
                const uint8_t *sb = row + (size_t)s * 74;
                float d = q4e_k_f16(kq_u16(sb)) * 0.125f;
                __m256i iacc[Q4E_VNNI_BN];
                for (int t = 0; t < bn; t++) iacc[t] = _mm256_setzero_si256();
                for (int ib = 0; ib < 8; ib++) {
                    int32_t ls0 = 2 * (sb[66 + ib] & 15) + 1, ls1 = 2 * ((sb[66 + ib] >> 4) & 15) + 1;
                    __m256i sv = q4e_bcast2x4_i32(ls0, ls1);
                    uint16_t q0 = kq_u16(sb + 2 + 8*ib + 0), q1 = kq_u16(sb + 2 + 8*ib + 2);
                    uint16_t q2 = kq_u16(sb + 2 + 8*ib + 4), q3 = kq_u16(sb + 2 + 8*ib + 6);
                    __m256i gr = q4e_load_g64x4(iq2xs_grid[q0 & 511], iq2xs_grid[q1 & 511],
                                                iq2xs_grid[q2 & 511], iq2xs_grid[q3 & 511]);
                    uint32_t sg = (uint32_t)iq_ksigns(q0 >> 9) | ((uint32_t)iq_ksigns(q1 >> 9) << 8)
                                | ((uint32_t)iq_ksigns(q2 >> 9) << 16) | ((uint32_t)iq_ksigns(q3 >> 9) << 24);
                    int xoff = s * 256 + ib * 32;
                    for (int t = 0; t < bn; t++)
                        iacc[t] = _mm256_add_epi32(iacc[t], _mm256_mullo_epi32(q4e_v512_dp_signed32(gr, q4e_qx_row(C, t0 + t) + xoff, sg), sv));
                }
                for (int t = 0; t < bn; t++)
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[t]), _mm256_set1_ps(d * C->sx[t0 + t][s]), acc[t]);
            }
            for (int t = 0; t < bn; t++)
                out[(size_t)(b + t) * ldo + i] = q4e_hsum8_f32(acc[t]);
        }
    }
        }
    }
}

// ---- 15. IQ2_S (256-sb)
static void q4e_k_iq2_s(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                        float *out, int ldo, int nb, int i0, int i1) {
    const int nsb = k / QK_K;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx256(x + (size_t)p0 * ldx, ldx, k, pn);
        for (int r0 = i0; r0 < i1; r0 += 16) {
            int r1 = r0 + 16 < i1 ? r0 + 16 : i1;
            for (int t0 = 0; t0 < pn; t0 += Q4E_VNNI_BN) {
                int bn = pn - t0 < Q4E_VNNI_BN ? pn - t0 : Q4E_VNNI_BN;
                int b = p0 + t0;
                for (int i = r0; i < r1; i++) {
            const uint8_t *row = wb + (size_t)i * rb;
            __m256 acc[Q4E_VNNI_BN];
            for (int t = 0; t < bn; t++) acc[t] = _mm256_setzero_ps();
            for (int s = 0; s < nsb; s++) {
                const uint8_t *sb = row + (size_t)s * 82;
                float d = q4e_k_f16(kq_u16(sb)) * 0.125f;
                __m256i iacc[Q4E_VNNI_BN];
                for (int t = 0; t < bn; t++) iacc[t] = _mm256_setzero_si256();
                for (int ib = 0; ib < 8; ib++) {
                    int32_t ls0 = 2 * (sb[74 + ib] & 15) + 1, ls1 = 2 * ((sb[74 + ib] >> 4) & 15) + 1;
                    __m256i sv = q4e_bcast2x4_i32(ls0, ls1);
                    int hb = sb[66 + ib], b0 = 2 + 4 * ib;
                    __m256i gr = q4e_load_g64x4(iq2s_grid[sb[b0 + 0] | ((hb << 8) & 0x300)],
                                                iq2s_grid[sb[b0 + 1] | ((hb << 6) & 0x300)],
                                                iq2s_grid[sb[b0 + 2] | ((hb << 4) & 0x300)],
                                                iq2s_grid[sb[b0 + 3] | ((hb << 2) & 0x300)]);
                    uint32_t sg = iq_u32(sb + 34 + 4 * ib);
                    int xoff = s * 256 + ib * 32;
                    for (int t = 0; t < bn; t++)
                        iacc[t] = _mm256_add_epi32(iacc[t], _mm256_mullo_epi32(q4e_v512_dp_signed32(gr, q4e_qx_row(C, t0 + t) + xoff, sg), sv));
                }
                for (int t = 0; t < bn; t++)
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[t]), _mm256_set1_ps(d * C->sx[t0 + t][s]), acc[t]);
            }
            for (int t = 0; t < bn; t++)
                out[(size_t)(b + t) * ldo + i] = q4e_hsum8_f32(acc[t]);
        }
    }
        }
    }
}

// ---- 16. IQ1_S (256-sb)
static void q4e_k_iq1_s(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                        float *out, int ldo, int nb, int i0, int i1) {
    const __m256i c2 = _mm256_set1_epi8(2), z256 = _mm256_setzero_si256();
    const int nsb = k / QK_K;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx256(x + (size_t)p0 * ldx, ldx, k, pn);
        for (int r0 = i0; r0 < i1; r0 += 16) {
            int r1 = r0 + 16 < i1 ? r0 + 16 : i1;
            for (int t0 = 0; t0 < pn; t0 += Q4E_VNNI_BN) {
                int bn = pn - t0 < Q4E_VNNI_BN ? pn - t0 : Q4E_VNNI_BN;
                int b = p0 + t0;
                for (int i = r0; i < r1; i++) {
            const uint8_t *row = wb + (size_t)i * rb;
            __m256 acc[Q4E_VNNI_BN];
            float bias[Q4E_VNNI_BN];
            for (int t = 0; t < bn; t++) { acc[t] = _mm256_setzero_ps(); bias[t] = 0.0f; }
            for (int s = 0; s < nsb; s++) {
                const uint8_t *sb = row + (size_t)s * 50;
                float d = q4e_k_f16(kq_u16(sb)) * 0.125f;
                __m256i iacc[Q4E_VNNI_BN];
                int32_t ibias[Q4E_VNNI_BN];
                for (int t = 0; t < bn; t++) { iacc[t] = z256; ibias[t] = 0; }
                for (int ib = 0; ib < 8; ib++) {
                    int qh = kq_u16(sb + 34 + 2 * ib);
                    int32_t ls = 2 * ((qh >> 12) & 7) + 1;
                    int32_t dt_adj = ls * ((qh & 0x8000) ? -17 : -15); // ls * (-16 + +-1)
                    __m256i sv = _mm256_set1_epi32(ls * 8);
                    const uint8_t *g = sb + 2 + 4 * ib;
                    __m256i gu = _mm256_add_epi8(q4e_load_g64x4(
                        iq1s_grid[g[0] | (((qh >> 0) & 7) << 8)], iq1s_grid[g[1] | (((qh >> 3) & 7) << 8)],
                        iq1s_grid[g[2] | (((qh >> 6) & 7) << 8)], iq1s_grid[g[3] | (((qh >> 9) & 7) << 8)]), c2);
                    int xoff = s * 256 + ib * 32, g0 = s * 8 + ib;
                    for (int t = 0; t < bn; t++) {
                        __m256i dp = _mm256_dpbusd_epi32(z256, gu, _mm256_loadu_si256((const __m256i *)(q4e_qx_row(C, t0 + t) + xoff)));
                        iacc[t] = _mm256_add_epi32(iacc[t], _mm256_mullo_epi32(dp, sv));
                        ibias[t] += dt_adj * C->sumx32[t0 + t][g0];
                    }
                }
                for (int t = 0; t < bn; t++) {
                    float ds = d * C->sx[t0 + t][s];
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[t]), _mm256_set1_ps(ds), acc[t]);
                    bias[t] += ds * (float)ibias[t];
                }
            }
            for (int t = 0; t < bn; t++)
                out[(size_t)(b + t) * ldo + i] = q4e_hsum8_f32(acc[t]) + bias[t];
        }
    }
        }
    }
}

// ---- 17. IQ1_M (256-sb)
static void q4e_k_iq1_m(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                        float *out, int ldo, int nb, int i0, int i1) {
    const __m256i c2 = _mm256_set1_epi8(2), z256 = _mm256_setzero_si256();
    const int nsb = k / QK_K;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx256(x + (size_t)p0 * ldx, ldx, k, pn);
        for (int r0 = i0; r0 < i1; r0 += 16) {
            int r1 = r0 + 16 < i1 ? r0 + 16 : i1;
            for (int t0 = 0; t0 < pn; t0 += Q4E_VNNI_BN) {
                int bn = pn - t0 < Q4E_VNNI_BN ? pn - t0 : Q4E_VNNI_BN;
                int b = p0 + t0;
                for (int i = r0; i < r1; i++) {
            const uint8_t *row = wb + (size_t)i * rb;
            __m256 acc[Q4E_VNNI_BN];
            float bias[Q4E_VNNI_BN];
            for (int t = 0; t < bn; t++) { acc[t] = _mm256_setzero_ps(); bias[t] = 0.0f; }
            for (int s = 0; s < nsb; s++) {
                const uint8_t *sb = row + (size_t)s * 56;
                float d = q4e_k_f16(iq1m_d(sb)) * 0.125f;
                __m256i iacc[Q4E_VNNI_BN];
                int32_t ibias[Q4E_VNNI_BN];
                for (int t = 0; t < bn; t++) { iacc[t] = z256; ibias[t] = 0; }
                for (int ib = 0; ib < 8; ib++) {
                    int sc = kq_u16(sb + 48 + 2 * (ib / 2));
                    int32_t ls0 = 2 * ((sc >> (6 * (ib % 2) + 0)) & 7) + 1;
                    int32_t ls1 = 2 * ((sc >> (6 * (ib % 2) + 3)) & 7) + 1;
                    __m256i sv = q4e_bcast2x4_i32(ls0 * 8, ls1 * 8);
                    int q0 = sb[32 + 2 * ib + 0] & 15, q1 = sb[32 + 2 * ib + 0] >> 4;
                    int q2 = sb[32 + 2 * ib + 1] & 15, q3 = sb[32 + 2 * ib + 1] >> 4;
                    int32_t a0 = ls0 * ((q0 & 8) ? -17 : -15), a1 = ls0 * ((q1 & 8) ? -17 : -15);
                    int32_t a2 = ls1 * ((q2 & 8) ? -17 : -15), a3 = ls1 * ((q3 & 8) ? -17 : -15);
                    __m256i gu = _mm256_add_epi8(q4e_load_g64x4(
                        iq1s_grid[sb[4*ib+0] | ((q0 & 7) << 8)], iq1s_grid[sb[4*ib+1] | ((q1 & 7) << 8)],
                        iq1s_grid[sb[4*ib+2] | ((q2 & 7) << 8)], iq1s_grid[sb[4*ib+3] | ((q3 & 7) << 8)]), c2);
                    int xoff = s * 256 + ib * 32, s8off = s * 32 + ib * 4;
                    for (int t = 0; t < bn; t++) {
                        __m256i dp = _mm256_dpbusd_epi32(z256, gu, _mm256_loadu_si256((const __m256i *)(q4e_qx_row(C, t0 + t) + xoff)));
                        iacc[t] = _mm256_add_epi32(iacc[t], _mm256_mullo_epi32(dp, sv));
                        const int32_t *st8 = C->sumx8[t0 + t] + s8off;
                        ibias[t] += a0 * st8[0] + a1 * st8[1] + a2 * st8[2] + a3 * st8[3];
                    }
                }
                for (int t = 0; t < bn; t++) {
                    float ds = d * C->sx[t0 + t][s];
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[t]), _mm256_set1_ps(ds), acc[t]);
                    bias[t] += ds * (float)ibias[t];
                }
            }
            for (int t = 0; t < bn; t++)
                out[(size_t)(b + t) * ldo + i] = q4e_hsum8_f32(acc[t]) + bias[t];
        }
    }
        }
    }
}

#else
// ============================================================================ AVX2 INT8 BACKEND (all 17 types)

static inline float q4e_hmax8_f32(__m256 v) {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    return _mm_cvtss_f32(_mm_max_ss(m, _mm_shuffle_ps(m, m, 1)));
}

static inline __m128i q4e_pack16_i32_to_i8(__m256i i0, __m256i i1) {
    // pack 16 int32s (i0[0..7], i1[0..7]) -> 16 int8s in order
    __m128i a0 = _mm256_castsi256_si128(i0), a1 = _mm256_extracti128_si256(i0, 1);
    __m128i b0 = _mm256_castsi256_si128(i1), b1 = _mm256_extracti128_si256(i1, 1);
    __m128i p0 = _mm_packs_epi32(a0, a1); // 8 x i16 (0..7)
    __m128i p1 = _mm_packs_epi32(b0, b1); // 8 x i16 (8..15)
    return _mm_packs_epi16(p0, p1);       // 16 x i8 (0..15)
}

static inline void q4e_k_quant_x32(const float *x, int k, int8_t *qx, float *sx, int32_t *sumx32) {
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const int fa = q4e_fast_act_enabled();
    const float qmf = fa ? 31.0f : 127.0f;
    const float inv_qmf = fa ? (1.0f / 31.0f) : (1.0f / 127.0f);
    const __m256i cmin = _mm256_set1_epi32(fa ? -31 : -127);
    const __m256i cmax = _mm256_set1_epi32(fa ? 31 : 127);
    const int ng = k >> 5;
    for (int g = 0; g < ng; g++) {
        const float *xg = x + (size_t)g * 32;
        __m256 v0 = _mm256_loadu_ps(xg), v1 = _mm256_loadu_ps(xg + 8);
        __m256 v2 = _mm256_loadu_ps(xg + 16), v3 = _mm256_loadu_ps(xg + 24);
        __m256 m0 = _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask));
        __m256 m1 = _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask));
        float amax = q4e_hmax8_f32(_mm256_max_ps(m0, m1));
        if (amax == 0.0f) {
            sx[g] = 0.0f; if (sumx32) sumx32[g] = 0;
            _mm256_storeu_si256((__m256i *)(qx + (size_t)g * 32), _mm256_setzero_si256());
            continue;
        }
        sx[g] = amax * inv_qmf;
        __m256 inv = _mm256_set1_ps(qmf / amax);
        __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, inv));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, inv));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, inv));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, inv));
        if (fa) {
            i0 = _mm256_min_epi32(_mm256_max_epi32(i0, cmin), cmax);
            i1 = _mm256_min_epi32(_mm256_max_epi32(i1, cmin), cmax);
            i2 = _mm256_min_epi32(_mm256_max_epi32(i2, cmin), cmax);
            i3 = _mm256_min_epi32(_mm256_max_epi32(i3, cmin), cmax);
        }
        if (sumx32) sumx32[g] = q4e_hsum8_i32(_mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3)));
        _mm_storeu_si128((__m128i *)(qx + (size_t)g * 32), q4e_pack16_i32_to_i8(i0, i1));
        _mm_storeu_si128((__m128i *)(qx + (size_t)g * 32 + 16), q4e_pack16_i32_to_i8(i2, i3));
    }
}

static inline void q4e_k_quant_x256(const float *x, int k, int8_t *qx, float *sx,
                                    int32_t *sumx8, int32_t *sumx16, int32_t *sumx32) {
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const int fa = q4e_fast_act_enabled();
    const float qmf = fa ? 34.0f : 127.0f;
    const float inv_qmf = fa ? (1.0f / 34.0f) : (1.0f / 127.0f);
    const __m256i cmin = _mm256_set1_epi32(fa ? -34 : -127);
    const __m256i cmax = _mm256_set1_epi32(fa ? 34 : 127);
    const int nsb = k >> 8;
    for (int s = 0; s < nsb; s++) {
        const float *xs = x + (size_t)s * 256;
        __m256 m0 = _mm256_setzero_ps(), m1 = _mm256_setzero_ps();
        for (int j = 0; j < 32; j += 2) {
            m0 = _mm256_max_ps(m0, _mm256_and_ps(_mm256_loadu_ps(xs + j * 8), abs_mask));
            m1 = _mm256_max_ps(m1, _mm256_and_ps(_mm256_loadu_ps(xs + (j + 1) * 8), abs_mask));
        }
        float amax = q4e_hmax8_f32(_mm256_max_ps(m0, m1));
        if (amax == 0.0f) {
            sx[s] = 0.0f;
            memset(qx + (size_t)s * 256, 0, 256);
            if (sumx8) memset(sumx8 + (size_t)s * 32, 0, 32 * sizeof(int32_t));
            memset(sumx16 + (size_t)s * 16, 0, 16 * sizeof(int32_t));
            memset(sumx32 + (size_t)s * 8, 0, 8 * sizeof(int32_t));
            continue;
        }
        sx[s] = amax * inv_qmf;
        __m256 inv = _mm256_set1_ps(qmf / amax);
        for (int g = 0; g < 8; g++) {
            const float *xg = xs + g * 32;
            __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xg), inv));
            __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xg + 8), inv));
            __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xg + 16), inv));
            __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xg + 24), inv));
            if (fa) {
                i0 = _mm256_min_epi32(_mm256_max_epi32(i0, cmin), cmax);
                i1 = _mm256_min_epi32(_mm256_max_epi32(i1, cmin), cmax);
                i2 = _mm256_min_epi32(_mm256_max_epi32(i2, cmin), cmax);
                i3 = _mm256_min_epi32(_mm256_max_epi32(i3, cmin), cmax);
            }
            int32_t a0 = q4e_hsum8_i32(i0), a1 = q4e_hsum8_i32(i1), a2 = q4e_hsum8_i32(i2), a3 = q4e_hsum8_i32(i3);
            if (sumx8) {
                sumx8[s * 32 + 4 * g + 0] = a0; sumx8[s * 32 + 4 * g + 1] = a1;
                sumx8[s * 32 + 4 * g + 2] = a2; sumx8[s * 32 + 4 * g + 3] = a3;
            }
            sumx16[s * 16 + 2 * g + 0] = a0 + a1; sumx16[s * 16 + 2 * g + 1] = a2 + a3;
            sumx32[s * 8 + g] = a0 + a1 + a2 + a3;
            _mm_storeu_si128((__m128i *)(qx + (size_t)s * 256 + g * 32), q4e_pack16_i32_to_i8(i0, i1));
            _mm_storeu_si128((__m128i *)(qx + (size_t)s * 256 + g * 32 + 16), q4e_pack16_i32_to_i8(i2, i3));
        }
    }
}

static inline const Q4eQxCache *q4e_k_get_qx32(const float *xb, int ldx, int k, int bn) {
    Q4eQxCache *C = q4e_thr_qcache32; if (!C) C = q4e_thr_qcache32 = calloc(1, sizeof(*C));
    int eff_ldx = bn > 1 ? ldx : 0;
    int fa = q4e_fast_act_enabled();
    if (C->gen == q4e_thr_qgen && C->x == xb && C->ldx == eff_ldx && C->k == k && C->bn == bn && C->fast_act == fa) return C;
    C->gen = q4e_thr_qgen; C->x = xb; C->ldx = eff_ldx; C->k = k; C->bn = bn; C->qx_stride = k + Q4E_QX_PAD; C->fast_act = fa;
    for (int t = 0; t < bn; t++)
        q4e_k_quant_x32(xb + (size_t)t * ldx, k, (C->qx + (size_t)t * C->qx_stride), C->sx[t], C->sumx32[t]);
    return C;
}

static inline const Q4eQxCache *q4e_k_get_qx256(const float *xb, int ldx, int k, int bn) {
    Q4eQxCache *C = q4e_thr_qcache256; if (!C) C = q4e_thr_qcache256 = calloc(1, sizeof(*C));
    int eff_ldx = bn > 1 ? ldx : 0;
    int fa = q4e_fast_act_enabled();
    if (C->gen == q4e_thr_qgen && C->x == xb && C->ldx == eff_ldx && C->k == k && C->bn == bn && C->fast_act == fa) return C;
    C->gen = q4e_thr_qgen; C->x = xb; C->ldx = eff_ldx; C->k = k; C->bn = bn; C->qx_stride = k + Q4E_QX_PAD; C->fast_act = fa;
    for (int t = 0; t < bn; t++)
        q4e_k_quant_x256(xb + (size_t)t * ldx, k, (C->qx + (size_t)t * C->qx_stride), C->sx[t], C->sumx8[t], C->sumx16[t], C->sumx32[t]);
    return C;
}

static inline __m256i q4e_avx2_dp_u8s8(__m256i wu, __m256i xs) {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(wu, xs), _mm256_set1_epi16(1));
}

static inline __m256i q4e_avx2_dp_s8s8(__m256i ws, __m256i xs) {
    return q4e_avx2_dp_u8s8(_mm256_abs_epi8(ws), _mm256_sign_epi8(xs, ws));
}

static inline __m256i q4e_avx2_dp_signed32(__m256i grid_u8, const int8_t *x32, uint32_t sg32) {
    const __m256i shuf = _mm256_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i bitm = _mm256_setr_epi8(1,2,4,8,16,32,64,(char)128, 1,2,4,8,16,32,64,(char)128,
                                          1,2,4,8,16,32,64,(char)128, 1,2,4,8,16,32,64,(char)128);
    __m256i m = _mm256_shuffle_epi8(_mm256_set1_epi32((int)sg32), shuf);
    m = _mm256_cmpeq_epi8(_mm256_and_si256(m, bitm), bitm);
    __m256i xv = _mm256_loadu_si256((const __m256i *)x32);
    __m256i sx = _mm256_sub_epi8(_mm256_xor_si256(xv, m), m);
    return q4e_avx2_dp_u8s8(grid_u8, sx);
}

// ---- 1. Q8_0 (AVX2 INT8: zero saturation, zero bias, 2x4 register-blocked)
static inline __attribute__((always_inline)) void q4e_k_q8_0_rows(
    const uint8_t *wb, size_t rb, int k, float *out, int ldo,
    const Q4eQxView *V, int t0, int b, int bn, int r0, int r1) {
    const int ng = k >> 5;
    const int8_t *qxp[4];
    const float *sxp[4];
    for (int t = 0; t < bn; t++) {
        qxp[t] = V->qx + (size_t)(t0 + t) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + t) * V->sx_stride;
    }
    int i = r0;
    if (bn == 4) {
        for (; i + 1 < r1; i += 2) {
            const uint8_t *rowA = wb + (size_t)i * rb, *rowB = rowA + rb;
            __m256 accA[4], accB[4];
            for (int t = 0; t < 4; t++) { accA[t] = _mm256_setzero_ps(); accB[t] = _mm256_setzero_ps(); }
            for (int g = 0; g < ng; g++) {
                const uint8_t *blA = rowA + (size_t)g * Q8_0_BLOCK, *blB = rowB + (size_t)g * Q8_0_BLOCK;
                float dA = q4e_k_f16(kq_u16(blA)), dB = q4e_k_f16(kq_u16(blB));
                __m256i wsA = _mm256_loadu_si256((const __m256i *)(blA + 2));
                __m256i wsB = _mm256_loadu_si256((const __m256i *)(blB + 2));
                __m256i awA = _mm256_abs_epi8(wsA), awB = _mm256_abs_epi8(wsB);
                for (int t = 0; t < 4; t++) {
                    __m256i xv = _mm256_loadu_si256((const __m256i *)(qxp[t] + (size_t)g * 32));
                    float sx = sxp[t][g];
                    __m256i dpA = q4e_avx2_dp_u8s8(awA, _mm256_sign_epi8(xv, wsA));
                    __m256i dpB = q4e_avx2_dp_u8s8(awB, _mm256_sign_epi8(xv, wsB));
                    accA[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dpA), _mm256_set1_ps(dA * sx), accA[t]);
                    accB[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dpB), _mm256_set1_ps(dB * sx), accB[t]);
                }
            }
            for (int t = 0; t < 4; t++) {
                out[(size_t)(b + t) * ldo + i]     = q4e_hsum8_f32(accA[t]);
                out[(size_t)(b + t) * ldo + i + 1] = q4e_hsum8_f32(accB[t]);
            }
        }
    }
    for (; i < r1; i++) {
        const uint8_t *row = wb + (size_t)i * rb;
        __m256 acc[4];
        for (int t = 0; t < bn; t++) acc[t] = _mm256_setzero_ps();
        for (int g = 0; g < ng; g++) {
            const uint8_t *bl = row + (size_t)g * Q8_0_BLOCK;
            float d = q4e_k_f16(kq_u16(bl));
            __m256i ws = _mm256_loadu_si256((const __m256i *)(bl + 2));
            for (int t = 0; t < bn; t++) {
                __m256i dp = q4e_avx2_dp_s8s8(ws, _mm256_loadu_si256((const __m256i *)(qxp[t] + (size_t)g * 32)));
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(d * sxp[t][g]), acc[t]);
            }
        }
        for (int t = 0; t < bn; t++)
            out[(size_t)(b + t) * ldo + i] = q4e_hsum8_f32(acc[t]);
    }
}

static void q4e_k_q8_0_qx(const uint8_t *wb, size_t rb, int k, const Q4eQxView *V,
                          float *out, int ldo, int nb, int i0, int i1) {
    const int rstep = k >= 4096 ? 4 : 8;
    for (int r0 = i0; r0 < i1; r0 += rstep) {
        int r1 = r0 + rstep < i1 ? r0 + rstep : i1;
        for (int t0 = 0; t0 < nb; t0 += 4) {
            int bn = nb - t0 < 4 ? nb - t0 : 4;
            if (bn == 4) q4e_k_q8_0_rows(wb, rb, k, out, ldo, V, t0, t0, 4, r0, r1);
            else if (bn == 1) q4e_k_q8_0_rows(wb, rb, k, out, ldo, V, t0, t0, 1, r0, r1);
            else q4e_k_q8_0_rows(wb, rb, k, out, ldo, V, t0, t0, bn, r0, r1);
        }
    }
}

static void q4e_k_q8_0(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                       float *out, int ldo, int nb, int i0, int i1) {
    const int rstep = k >= 4096 ? 4 : 8;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx32(x + (size_t)p0 * ldx, ldx, k, pn);
        Q4eQxView V = q4e_qx_view_from_cache(C);
        for (int r0 = i0; r0 < i1; r0 += rstep) {
            int r1 = r0 + rstep < i1 ? r0 + rstep : i1;
            for (int t0 = 0; t0 < pn; t0 += 4) {
                int bn = pn - t0 < 4 ? pn - t0 : 4;
                int b = p0 + t0;
                if (bn == 4) q4e_k_q8_0_rows(wb, rb, k, out, ldo, &V, t0, b, 4, r0, r1);
                else if (bn == 1) q4e_k_q8_0_rows(wb, rb, k, out, ldo, &V, t0, b, 1, r0, r1);
                else q4e_k_q8_0_rows(wb, rb, k, out, ldo, &V, t0, b, bn, r0, r1);
            }
        }
    }
}

// ---- 1b. Q4_0 / Q4_1 (AVX2 INT8)
static void q4e_k_q4(int is_q4_1, const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                     float *out, int ldo, int nb, int i0, int i1) {
    const int ng = k >> 5;
    const size_t bsz = is_q4_1 ? 20 : 18;
    const size_t qoff = is_q4_1 ? 4 : 2;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx32(x + (size_t)p0 * ldx, ldx, k, pn);
        for (int r0 = i0; r0 < i1; r0 += 16) {
            int r1 = r0 + 16 < i1 ? r0 + 16 : i1;
            for (int t0 = 0; t0 < pn; t0 += Q4E_VNNI_BN) {
                int bn = pn - t0 < Q4E_VNNI_BN ? pn - t0 : Q4E_VNNI_BN;
                int b = p0 + t0;
                for (int i = r0; i < r1; i++) {
                    const uint8_t *row = wb + (size_t)i * rb;
                    __m256 acc[Q4E_VNNI_BN];
                    float bias[Q4E_VNNI_BN];
                    for (int t = 0; t < bn; t++) { acc[t] = _mm256_setzero_ps(); bias[t] = 0.0f; }
                    for (int g = 0; g < ng; g++) {
                        const uint8_t *bl = row + (size_t)g * bsz;
                        float d = q4e_k_f16(kq_u16(bl));
                        float m = is_q4_1 ? q4e_k_f16(kq_u16(bl + 2)) : -8.0f * d;
                        __m256i wu = q4e_q4_unpack32(bl + qoff);
                        for (int t = 0; t < bn; t++) {
                            __m256i dp = q4e_avx2_dp_u8s8(wu, _mm256_loadu_si256((const __m256i *)(q4e_qx_row(C, t0 + t) + (size_t)g * 32)));
                            acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(d * C->sx[t0 + t][g]), acc[t]);
                            bias[t] += (m * C->sx[t0 + t][g]) * (float)C->sumx32[t0 + t][g];
                        }
                    }
                    for (int t = 0; t < bn; t++)
                        out[(size_t)(b + t) * ldo + i] = q4e_hsum8_f32(acc[t]) + bias[t];
                }
            }
        }
    }
}

// ---- 2 & 3. Q5_0 / Q5_1 (AVX2 INT8)
static void q4e_k_q5(int is_q5_1, const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                     float *out, int ldo, int nb, int i0, int i1) {
    const int ng = k >> 5;
    const size_t bsz = is_q5_1 ? 24 : 22;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx32(x + (size_t)p0 * ldx, ldx, k, pn);
        for (int r0 = i0; r0 < i1; r0 += 16) {
            int r1 = r0 + 16 < i1 ? r0 + 16 : i1;
            for (int t0 = 0; t0 < pn; t0 += Q4E_VNNI_BN) {
                int bn = pn - t0 < Q4E_VNNI_BN ? pn - t0 : Q4E_VNNI_BN;
                int b = p0 + t0;
                for (int i = r0; i < r1; i++) {
            const uint8_t *row = wb + (size_t)i * rb;
            __m256 acc[Q4E_VNNI_BN];
            float bias[Q4E_VNNI_BN];
            for (int t = 0; t < bn; t++) { acc[t] = _mm256_setzero_ps(); bias[t] = 0.0f; }
            for (int g = 0; g < ng; g++) {
                const uint8_t *bl = row + (size_t)g * bsz;
                float d = q4e_k_f16(kq_u16(bl));
                float m = is_q5_1 ? q4e_k_f16(kq_u16(bl + 2)) : -16.0f * d;
                uint32_t qh; memcpy(&qh, bl + (is_q5_1 ? 4 : 2), 4);
                __m256i wu = q4e_q5_unpack32(qh, bl + (is_q5_1 ? 8 : 6));
                for (int t = 0; t < bn; t++) {
                    __m256i dp = q4e_avx2_dp_u8s8(wu, _mm256_loadu_si256((const __m256i *)(q4e_qx_row(C, t0 + t) + (size_t)g * 32)));
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(d * C->sx[t0 + t][g]), acc[t]);
                    bias[t] += (m * C->sx[t0 + t][g]) * (float)C->sumx32[t0 + t][g];
                }
            }
            for (int t = 0; t < bn; t++)
                out[(size_t)(b + t) * ldo + i] = q4e_hsum8_f32(acc[t]) + bias[t];
        }
    }
        }
    }
}

// ---- 4. IQ4_NL (AVX2 INT8: zero saturation, zero bias)
static void q4e_k_iq4_nl(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                         float *out, int ldo, int nb, int i0, int i1) {
    const __m128i m0f = _mm_set1_epi8(0x0f);
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)kvalues_iq4nl));
    const int ng = k >> 5;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx32(x + (size_t)p0 * ldx, ldx, k, pn);
        for (int r0 = i0; r0 < i1; r0 += 16) {
            int r1 = r0 + 16 < i1 ? r0 + 16 : i1;
            for (int t0 = 0; t0 < pn; t0 += Q4E_VNNI_BN) {
                int bn = pn - t0 < Q4E_VNNI_BN ? pn - t0 : Q4E_VNNI_BN;
                int b = p0 + t0;
                for (int i = r0; i < r1; i++) {
            const uint8_t *row = wb + (size_t)i * rb;
            __m256 acc[Q4E_VNNI_BN];
            for (int t = 0; t < bn; t++) acc[t] = _mm256_setzero_ps();
            for (int g = 0; g < ng; g++) {
                const uint8_t *bl = row + (size_t)g * 18;
                float d = q4e_k_f16(kq_u16(bl));
                __m128i r = _mm_loadu_si128((const __m128i *)(bl + 2));
                __m256i idx = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(r, m0f)), _mm_and_si128(_mm_srli_epi16(r, 4), m0f), 1);
                __m256i ws = _mm256_shuffle_epi8(lut, idx);
                for (int t = 0; t < bn; t++) {
                    __m256i dp = q4e_avx2_dp_s8s8(ws, _mm256_loadu_si256((const __m256i *)(q4e_qx_row(C, t0 + t) + (size_t)g * 32)));
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(d * C->sx[t0 + t][g]), acc[t]);
                }
            }
            for (int t = 0; t < bn; t++)
                out[(size_t)(b + t) * ldo + i] = q4e_hsum8_f32(acc[t]);
        }
    }
        }
    }
}

// ---- 4b. MXFP4 (AVX2 INT8: kvalues_mxfp4 + 12 in [0..24], maddubs never saturates since 24*127*2 = 6096 < 32767)
static void q4e_k_mxfp4_qx(const uint8_t *wb, size_t rb, int k, const Q4eQxView *V,
                           float *out, int ldo, int nb, int i0, int i1) {
    const __m128i m0f = _mm_set1_epi8(0x0f);
    const __m128i lut128 = _mm_add_epi8(_mm_loadu_si128((const __m128i *)kvalues_mxfp4), _mm_set1_epi8(12));
    const __m256i lut = _mm256_broadcastsi128_si256(lut128);
    const __m256i ones = _mm256_set1_epi16(1);
    const int ng = k >> 5;
    for (int r0 = i0; r0 < i1; r0 += 16) {
        int r1 = r0 + 16 < i1 ? r0 + 16 : i1;
        for (int t0 = 0; t0 < nb; t0 += Q4E_VNNI_BN) {
            int bn = nb - t0 < Q4E_VNNI_BN ? nb - t0 : Q4E_VNNI_BN;
            for (int i = r0; i < r1; i++) {
                const uint8_t *row = wb + (size_t)i * rb;
                __m256 acc[Q4E_VNNI_BN];
                float bias[Q4E_VNNI_BN];
                for (int t = 0; t < bn; t++) { acc[t] = _mm256_setzero_ps(); bias[t] = 0.0f; }
                for (int g = 0; g < ng; g++) {
                    const uint8_t *bl = row + (size_t)g * MXFP4_BLOCK;
                    float d = mxfp4_e8m0_to_f32_half(bl[0]);
                    __m128i r = _mm_loadu_si128((const __m128i *)(bl + 1));
                    __m256i idx = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(r, m0f)), _mm_and_si128(_mm_srli_epi16(r, 4), m0f), 1);
                    __m256i wu = _mm256_shuffle_epi8(lut, idx);
                    for (int t = 0; t < bn; t++) {
                        const float *sx = V->sx + (size_t)(t0 + t) * V->sx_stride;
                        const int32_t *s32 = V->sumx32 + (size_t)(t0 + t) * V->s32_stride;
                        const int8_t *qx = V->qx + (size_t)(t0 + t) * V->qx_stride;
                        float f = d * sx[g];
                        __m256i p16 = _mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(qx + (size_t)g * 32)));
                        __m256i dp = _mm256_madd_epi16(p16, ones);
                        acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(f), acc[t]);
                        bias[t] += f * (float)s32[g];
                    }
                }
                for (int t = 0; t < bn; t++)
                    out[(size_t)(t0 + t) * ldo + i] = q4e_hsum8_f32(acc[t]) - 12.0f * bias[t];
            }
        }
    }
}

static void q4e_k_mxfp4(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                        float *out, int ldo, int nb, int i0, int i1) {
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx32(x + (size_t)p0 * ldx, ldx, k, pn);
        Q4eQxView V = q4e_qx_view_from_cache(C);
        q4e_k_mxfp4_qx(wb, rb, k, &V, out + (size_t)p0 * ldo, ldo, pn, i0, i1);
    }
}

// ---- 5. Q6_K (AVX2 INT8, act256, 2x4 register-blocked)
static inline __attribute__((always_inline)) void q4e_k_q6_k_rows(
    const uint8_t *wb, size_t rb, int k, float *out, int ldo,
    const Q4eQxView *V, int t0, int b, int bn, int r0, int r1) {
    const __m256i m0f = _mm256_set1_epi8(0x0f), m03 = _mm256_set1_epi8(0x03), m30 = _mm256_set1_epi8(0x30);
    const int nsb = k / QK_K;
    const int8_t *qxp[4];
    const float *sxp[4];
    const int32_t *sum16p[4];
    for (int t = 0; t < bn; t++) {
        qxp[t] = V->qx + (size_t)(t0 + t) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + t) * V->sx_stride;
        sum16p[t] = V->sumx16 + (size_t)(t0 + t) * V->s16_stride;
    }
    int i = r0;
    if (bn == 4) {
        for (; i + 1 < r1; i += 2) {
            const uint8_t *rowA = wb + (size_t)i * rb, *rowB = rowA + rb;
            __m256 accA[4], accB[4];
            float biasA[4], biasB[4];
            for (int t = 0; t < 4; t++) { accA[t] = _mm256_setzero_ps(); accB[t] = _mm256_setzero_ps(); biasA[t] = 0.0f; biasB[t] = 0.0f; }
            for (int s = 0; s < nsb; s++) {
                const uint8_t *sbA = rowA + (size_t)s * Q6_K_BLOCK, *sbB = rowB + (size_t)s * Q6_K_BLOCK;
                float dA = q4e_k_f16(kq_u16(sbA + 208)), dB = q4e_k_f16(kq_u16(sbB + 208));
                const int8_t *scA = (const int8_t *)(sbA + 192), *scB = (const int8_t *)(sbB + 192);
                __m256i iaccA[4], iaccB[4];
                int32_t ibiasA[4], ibiasB[4];
                for (int t = 0; t < 4; t++) { iaccA[t] = _mm256_setzero_si256(); iaccB[t] = _mm256_setzero_si256(); ibiasA[t] = 0; ibiasB[t] = 0; }
                for (int n = 0; n < 2; n++) {
                    __m256i qlA0 = _mm256_loadu_si256((const __m256i *)(sbA + 64 * n)), qlA1 = _mm256_loadu_si256((const __m256i *)(sbA + 64 * n + 32));
                    __m256i qhA = _mm256_loadu_si256((const __m256i *)(sbA + 128 + 32 * n));
                    __m256i qA0 = _mm256_or_si256(_mm256_and_si256(qlA0, m0f), _mm256_slli_epi16(_mm256_and_si256(qhA, m03), 4));
                    __m256i qA1 = _mm256_or_si256(_mm256_and_si256(qlA1, m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhA, 2), m03), 4));
                    __m256i qA2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qlA0, 4), m0f), _mm256_and_si256(qhA, m30));
                    __m256i qA3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qlA1, 4), m0f), _mm256_and_si256(_mm256_srli_epi16(qhA, 2), m30));

                    __m256i qlB0 = _mm256_loadu_si256((const __m256i *)(sbB + 64 * n)), qlB1 = _mm256_loadu_si256((const __m256i *)(sbB + 64 * n + 32));
                    __m256i qhB = _mm256_loadu_si256((const __m256i *)(sbB + 128 + 32 * n));
                    __m256i qB0 = _mm256_or_si256(_mm256_and_si256(qlB0, m0f), _mm256_slli_epi16(_mm256_and_si256(qhB, m03), 4));
                    __m256i qB1 = _mm256_or_si256(_mm256_and_si256(qlB1, m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhB, 2), m03), 4));
                    __m256i qB2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qlB0, 4), m0f), _mm256_and_si256(qhB, m30));
                    __m256i qB3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qlB1, 4), m0f), _mm256_and_si256(_mm256_srli_epi16(qhB, 2), m30));

                    int s0 = n * 8;
                    int32_t a0=scA[s0+0],a1=scA[s0+1],a2=scA[s0+2],a3=scA[s0+3],a4=scA[s0+4],a5=scA[s0+5],a6=scA[s0+6],a7=scA[s0+7];
                    int32_t b0=scB[s0+0],b1=scB[s0+1],b2=scB[s0+2],b3=scB[s0+3],b4=scB[s0+4],b5=scB[s0+5],b6=scB[s0+6],b7=scB[s0+7];
                    __m256i svA0 = q4e_bcast2x4_i32(a0,a1), svA1 = q4e_bcast2x4_i32(a2,a3), svA2 = q4e_bcast2x4_i32(a4,a5), svA3 = q4e_bcast2x4_i32(a6,a7);
                    __m256i svB0 = q4e_bcast2x4_i32(b0,b1), svB1 = q4e_bcast2x4_i32(b2,b3), svB2 = q4e_bcast2x4_i32(b4,b5), svB3 = q4e_bcast2x4_i32(b6,b7);
                    int xoff = s * 256 + n * 128, soff = s * 16 + n * 8;
                    for (int t = 0; t < 4; t++) {
                        const int8_t *xt = qxp[t] + xoff;
                        const int32_t *st16 = sum16p[t] + soff;
                        __m256i x0 = _mm256_loadu_si256((const __m256i *)(xt + 0));
                        __m256i x1 = _mm256_loadu_si256((const __m256i *)(xt + 32));
                        __m256i x2 = _mm256_loadu_si256((const __m256i *)(xt + 64));
                        __m256i x3 = _mm256_loadu_si256((const __m256i *)(xt + 96));
                        iaccA[t] = _mm256_add_epi32(iaccA[t], _mm256_add_epi32(
                            _mm256_add_epi32(_mm256_mullo_epi32(q4e_avx2_dp_u8s8(qA0, x0), svA0), _mm256_mullo_epi32(q4e_avx2_dp_u8s8(qA1, x1), svA1)),
                            _mm256_add_epi32(_mm256_mullo_epi32(q4e_avx2_dp_u8s8(qA2, x2), svA2), _mm256_mullo_epi32(q4e_avx2_dp_u8s8(qA3, x3), svA3))));
                        iaccB[t] = _mm256_add_epi32(iaccB[t], _mm256_add_epi32(
                            _mm256_add_epi32(_mm256_mullo_epi32(q4e_avx2_dp_u8s8(qB0, x0), svB0), _mm256_mullo_epi32(q4e_avx2_dp_u8s8(qB1, x1), svB1)),
                            _mm256_add_epi32(_mm256_mullo_epi32(q4e_avx2_dp_u8s8(qB2, x2), svB2), _mm256_mullo_epi32(q4e_avx2_dp_u8s8(qB3, x3), svB3))));
                        ibiasA[t] += a0*st16[0]+a1*st16[1]+a2*st16[2]+a3*st16[3]+a4*st16[4]+a5*st16[5]+a6*st16[6]+a7*st16[7];
                        ibiasB[t] += b0*st16[0]+b1*st16[1]+b2*st16[2]+b3*st16[3]+b4*st16[4]+b5*st16[5]+b6*st16[6]+b7*st16[7];
                    }
                }
                for (int t = 0; t < 4; t++) {
                    float sxs = sxp[t][s];
                    float dsA = dA * sxs, dsB = dB * sxs;
                    accA[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iaccA[t]), _mm256_set1_ps(dsA), accA[t]);
                    accB[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iaccB[t]), _mm256_set1_ps(dsB), accB[t]);
                    biasA[t] += dsA * (float)ibiasA[t];
                    biasB[t] += dsB * (float)ibiasB[t];
                }
            }
            for (int t = 0; t < 4; t++) {
                out[(size_t)(b + t) * ldo + i]     = q4e_hsum8_f32(accA[t]) - 32.0f * biasA[t];
                out[(size_t)(b + t) * ldo + i + 1] = q4e_hsum8_f32(accB[t]) - 32.0f * biasB[t];
            }
        }
    }
    for (; i < r1; i++) {
        const uint8_t *row = wb + (size_t)i * rb;
        __m256 acc[4];
        float bias[4];
        for (int t = 0; t < bn; t++) { acc[t] = _mm256_setzero_ps(); bias[t] = 0.0f; }
        for (int s = 0; s < nsb; s++) {
            const uint8_t *sb = row + (size_t)s * Q6_K_BLOCK;
            float d = q4e_k_f16(kq_u16(sb + 208));
            const int8_t *sc = (const int8_t *)(sb + 192);
            __m256i iacc[4];
            int32_t ibias[4];
            for (int t = 0; t < bn; t++) { iacc[t] = _mm256_setzero_si256(); ibias[t] = 0; }
            for (int n = 0; n < 2; n++) {
                __m256i ql0 = _mm256_loadu_si256((const __m256i *)(sb + 64 * n));
                __m256i ql1 = _mm256_loadu_si256((const __m256i *)(sb + 64 * n + 32));
                __m256i qh = _mm256_loadu_si256((const __m256i *)(sb + 128 + 32 * n));
                __m256i q0 = _mm256_or_si256(_mm256_and_si256(ql0, m0f), _mm256_slli_epi16(_mm256_and_si256(qh, m03), 4));
                __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql1, m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), m03), 4));
                __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m0f), _mm256_and_si256(qh, m30));
                __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m0f), _mm256_and_si256(_mm256_srli_epi16(qh, 2), m30));
                int s0 = n * 8;
                int32_t c0 = sc[s0+0], c1 = sc[s0+1], c2 = sc[s0+2], c3 = sc[s0+3];
                int32_t c4 = sc[s0+4], c5 = sc[s0+5], c6 = sc[s0+6], c7 = sc[s0+7];
                __m256i sv0 = q4e_bcast2x4_i32(c0, c1), sv1 = q4e_bcast2x4_i32(c2, c3);
                __m256i sv2 = q4e_bcast2x4_i32(c4, c5), sv3 = q4e_bcast2x4_i32(c6, c7);
                int xoff = s * 256 + n * 128, soff = s * 16 + n * 8;
                for (int t = 0; t < bn; t++) {
                    const int8_t *xt = qxp[t] + xoff;
                    const int32_t *st16 = sum16p[t] + soff;
                    __m256i p0 = _mm256_mullo_epi32(q4e_avx2_dp_u8s8(q0, _mm256_loadu_si256((const __m256i *)(xt + 0))), sv0);
                    __m256i p1 = _mm256_mullo_epi32(q4e_avx2_dp_u8s8(q1, _mm256_loadu_si256((const __m256i *)(xt + 32))), sv1);
                    __m256i p2 = _mm256_mullo_epi32(q4e_avx2_dp_u8s8(q2, _mm256_loadu_si256((const __m256i *)(xt + 64))), sv2);
                    __m256i p3 = _mm256_mullo_epi32(q4e_avx2_dp_u8s8(q3, _mm256_loadu_si256((const __m256i *)(xt + 96))), sv3);
                    iacc[t] = _mm256_add_epi32(iacc[t], _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3)));
                    ibias[t] += c0*st16[0] + c1*st16[1] + c2*st16[2] + c3*st16[3]
                              + c4*st16[4] + c5*st16[5] + c6*st16[6] + c7*st16[7];
                }
            }
            for (int t = 0; t < bn; t++) {
                float ds = d * sxp[t][s];
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[t]), _mm256_set1_ps(ds), acc[t]);
                bias[t] += ds * (float)ibias[t];
            }
        }
        for (int t = 0; t < bn; t++)
            out[(size_t)(b + t) * ldo + i] = q4e_hsum8_f32(acc[t]) - 32.0f * bias[t];
    }
}

static void q4e_k_q6_k_qx(const uint8_t *wb, size_t rb, int k, const Q4eQxView *V,
                          float *out, int ldo, int nb, int i0, int i1) {
    const int rstep = k >= 4096 ? 4 : 8;
    for (int r0 = i0; r0 < i1; r0 += rstep) {
        int r1 = r0 + rstep < i1 ? r0 + rstep : i1;
        for (int t0 = 0; t0 < nb; t0 += 4) {
            int bn = nb - t0 < 4 ? nb - t0 : 4;
            if (bn == 4) q4e_k_q6_k_rows(wb, rb, k, out, ldo, V, t0, t0, 4, r0, r1);
            else if (bn == 1) q4e_k_q6_k_rows(wb, rb, k, out, ldo, V, t0, t0, 1, r0, r1);
            else q4e_k_q6_k_rows(wb, rb, k, out, ldo, V, t0, t0, bn, r0, r1);
        }
    }
}

static void q4e_k_q6_k(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                       float *out, int ldo, int nb, int i0, int i1) {
    const int rstep = k >= 4096 ? 4 : 8;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx256(x + (size_t)p0 * ldx, ldx, k, pn);
        Q4eQxView V = q4e_qx_view_from_cache(C);
        for (int r0 = i0; r0 < i1; r0 += rstep) {
            int r1 = r0 + rstep < i1 ? r0 + rstep : i1;
            for (int t0 = 0; t0 < pn; t0 += 4) {
                int bn = pn - t0 < 4 ? pn - t0 : 4;
                int b = p0 + t0;
                if (bn == 4) q4e_k_q6_k_rows(wb, rb, k, out, ldo, &V, t0, b, 4, r0, r1);
                else if (bn == 1) q4e_k_q6_k_rows(wb, rb, k, out, ldo, &V, t0, b, 1, r0, r1);
                else q4e_k_q6_k_rows(wb, rb, k, out, ldo, &V, t0, b, bn, r0, r1);
            }
        }
    }
}

// ---- 6. Q5_K (AVX2 INT8, act256, 2x4 register-blocked)
static inline __attribute__((always_inline)) void q4e_k_q5_k_rows(
    const uint8_t *wb, size_t rb, int k, float *out, int ldo,
    const Q4eQxView *V, int t0, int b, int bn, int r0, int r1) {
    const __m256i m0f = _mm256_set1_epi8(0x0f), z256 = _mm256_setzero_si256(), b16 = _mm256_set1_epi8(16);
    const int nsb = k / QK_K;
    const int8_t *qxp[4];
    const float *sxp[4];
    const int32_t *sum32p[4];
    for (int t = 0; t < bn; t++) {
        qxp[t] = V->qx + (size_t)(t0 + t) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + t) * V->sx_stride;
        sum32p[t] = V->sumx32 + (size_t)(t0 + t) * V->s32_stride;
    }
    int i = r0;
    if (bn == 4) {
        for (; i + 1 < r1; i += 2) {
            const uint8_t *rowA = wb + (size_t)i * rb, *rowB = rowA + rb;
            __m256 accA[4], accB[4];
            float mbiasA[4], mbiasB[4];
            for (int t = 0; t < 4; t++) { accA[t] = _mm256_setzero_ps(); accB[t] = _mm256_setzero_ps(); mbiasA[t] = 0.0f; mbiasB[t] = 0.0f; }
            for (int s = 0; s < nsb; s++) {
                const uint8_t *sbA = rowA + (size_t)s * Q5_K_BLOCK, *sbB = rowB + (size_t)s * Q5_K_BLOCK;
                float dA = q4e_k_f16(kq_u16(sbA)), dminA = q4e_k_f16(kq_u16(sbA + 2));
                float dB = q4e_k_f16(kq_u16(sbB)), dminB = q4e_k_f16(kq_u16(sbB + 2));
                __m256i qhA = _mm256_loadu_si256((const __m256i *)(sbA + 16));
                __m256i qhB = _mm256_loadu_si256((const __m256i *)(sbB + 16));
                __m256i iaccA[4], iaccB[4];
                int32_t iminA[4], iminB[4];
                for (int t = 0; t < 4; t++) { iaccA[t] = z256; iaccB[t] = z256; iminA[t] = 0; iminB[t] = 0; }
                for (int pair = 0; pair < 4; pair++) {
                    int scA0, mA0, scA1, mA1, scB0, mB0, scB1, mB1;
                    q4k_scale_min(sbA + 4, 2 * pair, &scA0, &mA0); q4k_scale_min(sbA + 4, 2 * pair + 1, &scA1, &mA1);
                    q4k_scale_min(sbB + 4, 2 * pair, &scB0, &mB0); q4k_scale_min(sbB + 4, 2 * pair + 1, &scB1, &mB1);
                    __m256i svA0 = _mm256_set1_epi32(scA0), svA1 = _mm256_set1_epi32(scA1);
                    __m256i svB0 = _mm256_set1_epi32(scB0), svB1 = _mm256_set1_epi32(scB1);
                    __m256i bm0 = _mm256_set1_epi8((char)(1u << (2 * pair))), bm1 = _mm256_set1_epi8((char)(1u << (2 * pair + 1)));
                    __m256i qsA = _mm256_loadu_si256((const __m256i *)(sbA + 48 + 32 * pair));
                    __m256i qA0 = _mm256_or_si256(_mm256_and_si256(qsA, m0f), _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qhA, bm0), z256), b16));
                    __m256i qA1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qsA, 4), m0f), _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qhA, bm1), z256), b16));
                    __m256i qsB = _mm256_loadu_si256((const __m256i *)(sbB + 48 + 32 * pair));
                    __m256i qB0 = _mm256_or_si256(_mm256_and_si256(qsB, m0f), _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qhB, bm0), z256), b16));
                    __m256i qB1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qsB, 4), m0f), _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qhB, bm1), z256), b16));
                    int g0 = s * 8 + 2 * pair;
                    for (int t = 0; t < 4; t++) {
                        const int8_t *xt = qxp[t] + (size_t)g0 * 32;
                        __m256i x0 = _mm256_loadu_si256((const __m256i *)xt), x1 = _mm256_loadu_si256((const __m256i *)(xt + 32));
                        int32_t s0 = sum32p[t][g0], s1 = sum32p[t][g0 + 1];
                        iaccA[t] = _mm256_add_epi32(iaccA[t], _mm256_add_epi32(_mm256_mullo_epi32(q4e_avx2_dp_u8s8(qA0, x0), svA0), _mm256_mullo_epi32(q4e_avx2_dp_u8s8(qA1, x1), svA1)));
                        iaccB[t] = _mm256_add_epi32(iaccB[t], _mm256_add_epi32(_mm256_mullo_epi32(q4e_avx2_dp_u8s8(qB0, x0), svB0), _mm256_mullo_epi32(q4e_avx2_dp_u8s8(qB1, x1), svB1)));
                        iminA[t] += mA0 * s0 + mA1 * s1;
                        iminB[t] += mB0 * s0 + mB1 * s1;
                    }
                }
                for (int t = 0; t < 4; t++) {
                    float sxs = sxp[t][s];
                    accA[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iaccA[t]), _mm256_set1_ps(dA * sxs), accA[t]);
                    accB[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iaccB[t]), _mm256_set1_ps(dB * sxs), accB[t]);
                    mbiasA[t] += (dminA * sxs) * (float)iminA[t];
                    mbiasB[t] += (dminB * sxs) * (float)iminB[t];
                }
            }
            for (int t = 0; t < 4; t++) {
                out[(size_t)(b + t) * ldo + i]     = q4e_hsum8_f32(accA[t]) - mbiasA[t];
                out[(size_t)(b + t) * ldo + i + 1] = q4e_hsum8_f32(accB[t]) - mbiasB[t];
            }
        }
    }
    for (; i < r1; i++) {
        const uint8_t *row = wb + (size_t)i * rb;
        __m256 acc[4];
        float mbias[4];
        for (int t = 0; t < bn; t++) { acc[t] = _mm256_setzero_ps(); mbias[t] = 0.0f; }
        for (int s = 0; s < nsb; s++) {
            const uint8_t *sb = row + (size_t)s * Q5_K_BLOCK;
            float d = q4e_k_f16(kq_u16(sb)), dmin = q4e_k_f16(kq_u16(sb + 2));
            __m256i qh = _mm256_loadu_si256((const __m256i *)(sb + 16));
            __m256i iacc[4];
            int32_t imin[4];
            for (int t = 0; t < bn; t++) { iacc[t] = z256; imin[t] = 0; }
            for (int pair = 0; pair < 4; pair++) {
                int sc0, m0, sc1, m1;
                q4k_scale_min(sb + 4, 2 * pair, &sc0, &m0);
                q4k_scale_min(sb + 4, 2 * pair + 1, &sc1, &m1);
                __m256i sv0 = _mm256_set1_epi32(sc0), sv1 = _mm256_set1_epi32(sc1);
                __m256i qs = _mm256_loadu_si256((const __m256i *)(sb + 48 + 32 * pair));
                __m256i h0 = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, _mm256_set1_epi8((char)(1u << (2 * pair)))), z256), b16);
                __m256i h1 = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, _mm256_set1_epi8((char)(1u << (2 * pair + 1)))), z256), b16);
                __m256i q0 = _mm256_or_si256(_mm256_and_si256(qs, m0f), h0);
                __m256i q1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qs, 4), m0f), h1);
                int g0 = s * 8 + 2 * pair;
                for (int t = 0; t < bn; t++) {
                    const int8_t *xt = qxp[t] + (size_t)g0 * 32;
                    __m256i p0 = _mm256_mullo_epi32(q4e_avx2_dp_u8s8(q0, _mm256_loadu_si256((const __m256i *)xt)), sv0);
                    __m256i p1 = _mm256_mullo_epi32(q4e_avx2_dp_u8s8(q1, _mm256_loadu_si256((const __m256i *)(xt + 32))), sv1);
                    iacc[t] = _mm256_add_epi32(iacc[t], _mm256_add_epi32(p0, p1));
                    imin[t] += m0 * sum32p[t][g0] + m1 * sum32p[t][g0 + 1];
                }
            }
            for (int t = 0; t < bn; t++) {
                float sxs = sxp[t][s];
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[t]), _mm256_set1_ps(d * sxs), acc[t]);
                mbias[t] += (dmin * sxs) * (float)imin[t];
            }
        }
        for (int t = 0; t < bn; t++)
            out[(size_t)(b + t) * ldo + i] = q4e_hsum8_f32(acc[t]) - mbias[t];
    }
}

static void q4e_k_q5_k_qx(const uint8_t *wb, size_t rb, int k, const Q4eQxView *V,
                          float *out, int ldo, int nb, int i0, int i1) {
    const int rstep = k >= 4096 ? 4 : 8;
    for (int r0 = i0; r0 < i1; r0 += rstep) {
        int r1 = r0 + rstep < i1 ? r0 + rstep : i1;
        for (int t0 = 0; t0 < nb; t0 += 4) {
            int bn = nb - t0 < 4 ? nb - t0 : 4;
            if (bn == 4) q4e_k_q5_k_rows(wb, rb, k, out, ldo, V, t0, t0, 4, r0, r1);
            else if (bn == 1) q4e_k_q5_k_rows(wb, rb, k, out, ldo, V, t0, t0, 1, r0, r1);
            else q4e_k_q5_k_rows(wb, rb, k, out, ldo, V, t0, t0, bn, r0, r1);
        }
    }
}

static void q4e_k_q5_k(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                       float *out, int ldo, int nb, int i0, int i1) {
    const int rstep = k >= 4096 ? 4 : 8;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx256(x + (size_t)p0 * ldx, ldx, k, pn);
        Q4eQxView V = q4e_qx_view_from_cache(C);
        for (int r0 = i0; r0 < i1; r0 += rstep) {
            int r1 = r0 + rstep < i1 ? r0 + rstep : i1;
            for (int t0 = 0; t0 < pn; t0 += 4) {
                int bn = pn - t0 < 4 ? pn - t0 : 4;
                int b = p0 + t0;
                if (bn == 4) q4e_k_q5_k_rows(wb, rb, k, out, ldo, &V, t0, b, 4, r0, r1);
                else if (bn == 1) q4e_k_q5_k_rows(wb, rb, k, out, ldo, &V, t0, b, 1, r0, r1);
                else q4e_k_q5_k_rows(wb, rb, k, out, ldo, &V, t0, b, bn, r0, r1);
            }
        }
    }
}

// ---- 7. Q4_K (AVX2 INT8, act256, 2x4 register-blocked)
static inline __attribute__((always_inline)) void q4e_k_q4_k_rows(
    const uint8_t *wb, size_t rb, int k, float *out, int ldo,
    const Q4eQxView *V, int t0, int b, int bn, int r0, int r1) {
    const __m256i m0f = _mm256_set1_epi8(0x0f), z256 = _mm256_setzero_si256();
    const int nsb = k / QK_K;
    const int8_t *qxp[4];
    const float *sxp[4];
    const int32_t *sum32p[4];
    for (int t = 0; t < bn; t++) {
        qxp[t] = V->qx + (size_t)(t0 + t) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + t) * V->sx_stride;
        sum32p[t] = V->sumx32 + (size_t)(t0 + t) * V->s32_stride;
    }
    int i = r0;
    if (bn == 4) {
        for (; i + 1 < r1; i += 2) {
            const uint8_t *rowA = wb + (size_t)i * rb, *rowB = rowA + rb;
            __m256 accA[4], accB[4];
            float mbiasA[4], mbiasB[4];
            for (int t = 0; t < 4; t++) { accA[t] = _mm256_setzero_ps(); accB[t] = _mm256_setzero_ps(); mbiasA[t] = 0.0f; mbiasB[t] = 0.0f; }
            for (int s = 0; s < nsb; s++) {
                const uint8_t *sbA = rowA + (size_t)s * Q4_K_BLOCK, *sbB = rowB + (size_t)s * Q4_K_BLOCK;
                float dA = q4e_k_f16(kq_u16(sbA)), dminA = q4e_k_f16(kq_u16(sbA + 2));
                float dB = q4e_k_f16(kq_u16(sbB)), dminB = q4e_k_f16(kq_u16(sbB + 2));
                __m256i iaccA[4], iaccB[4];
                int32_t iminA[4], iminB[4];
                for (int t = 0; t < 4; t++) { iaccA[t] = z256; iaccB[t] = z256; iminA[t] = 0; iminB[t] = 0; }
                for (int pair = 0; pair < 4; pair++) {
                    int scA0, mA0, scA1, mA1, scB0, mB0, scB1, mB1;
                    q4k_scale_min(sbA + 4, 2 * pair, &scA0, &mA0); q4k_scale_min(sbA + 4, 2 * pair + 1, &scA1, &mA1);
                    q4k_scale_min(sbB + 4, 2 * pair, &scB0, &mB0); q4k_scale_min(sbB + 4, 2 * pair + 1, &scB1, &mB1);
                    __m256i svA0 = _mm256_set1_epi32(scA0), svA1 = _mm256_set1_epi32(scA1);
                    __m256i svB0 = _mm256_set1_epi32(scB0), svB1 = _mm256_set1_epi32(scB1);
                    __m256i qsA = _mm256_loadu_si256((const __m256i *)(sbA + 16 + 32 * pair));
                    __m256i qA0 = _mm256_and_si256(qsA, m0f), qA1 = _mm256_and_si256(_mm256_srli_epi16(qsA, 4), m0f);
                    __m256i qsB = _mm256_loadu_si256((const __m256i *)(sbB + 16 + 32 * pair));
                    __m256i qB0 = _mm256_and_si256(qsB, m0f), qB1 = _mm256_and_si256(_mm256_srli_epi16(qsB, 4), m0f);
                    int g0 = s * 8 + 2 * pair;
                    for (int t = 0; t < 4; t++) {
                        const int8_t *xt = qxp[t] + (size_t)g0 * 32;
                        __m256i x0 = _mm256_loadu_si256((const __m256i *)xt), x1 = _mm256_loadu_si256((const __m256i *)(xt + 32));
                        int32_t s0 = sum32p[t][g0], s1 = sum32p[t][g0 + 1];
                        iaccA[t] = _mm256_add_epi32(iaccA[t], _mm256_add_epi32(_mm256_mullo_epi32(q4e_avx2_dp_u8s8(qA0, x0), svA0), _mm256_mullo_epi32(q4e_avx2_dp_u8s8(qA1, x1), svA1)));
                        iaccB[t] = _mm256_add_epi32(iaccB[t], _mm256_add_epi32(_mm256_mullo_epi32(q4e_avx2_dp_u8s8(qB0, x0), svB0), _mm256_mullo_epi32(q4e_avx2_dp_u8s8(qB1, x1), svB1)));
                        iminA[t] += mA0 * s0 + mA1 * s1;
                        iminB[t] += mB0 * s0 + mB1 * s1;
                    }
                }
                for (int t = 0; t < 4; t++) {
                    float sxs = sxp[t][s];
                    accA[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iaccA[t]), _mm256_set1_ps(dA * sxs), accA[t]);
                    accB[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iaccB[t]), _mm256_set1_ps(dB * sxs), accB[t]);
                    mbiasA[t] += (dminA * sxs) * (float)iminA[t];
                    mbiasB[t] += (dminB * sxs) * (float)iminB[t];
                }
            }
            for (int t = 0; t < 4; t++) {
                out[(size_t)(b + t) * ldo + i]     = q4e_hsum8_f32(accA[t]) - mbiasA[t];
                out[(size_t)(b + t) * ldo + i + 1] = q4e_hsum8_f32(accB[t]) - mbiasB[t];
            }
        }
    }
    for (; i < r1; i++) {
        const uint8_t *row = wb + (size_t)i * rb;
        __m256 acc[4];
        float mbias[4];
        for (int t = 0; t < bn; t++) { acc[t] = _mm256_setzero_ps(); mbias[t] = 0.0f; }
        for (int s = 0; s < nsb; s++) {
            const uint8_t *sb = row + (size_t)s * Q4_K_BLOCK;
            float d = q4e_k_f16(kq_u16(sb)), dmin = q4e_k_f16(kq_u16(sb + 2));
            __m256i iacc[4];
            int32_t imin[4];
            for (int t = 0; t < bn; t++) { iacc[t] = z256; imin[t] = 0; }
            for (int pair = 0; pair < 4; pair++) {
                int sc0, m0, sc1, m1;
                q4k_scale_min(sb + 4, 2 * pair, &sc0, &m0);
                q4k_scale_min(sb + 4, 2 * pair + 1, &sc1, &m1);
                __m256i sv0 = _mm256_set1_epi32(sc0), sv1 = _mm256_set1_epi32(sc1);
                __m256i qs = _mm256_loadu_si256((const __m256i *)(sb + 16 + 32 * pair));
                __m256i q0 = _mm256_and_si256(qs, m0f);
                __m256i q1 = _mm256_and_si256(_mm256_srli_epi16(qs, 4), m0f);
                int g0 = s * 8 + 2 * pair;
                for (int t = 0; t < bn; t++) {
                    const int8_t *xt = qxp[t] + (size_t)g0 * 32;
                    __m256i p0 = _mm256_mullo_epi32(q4e_avx2_dp_u8s8(q0, _mm256_loadu_si256((const __m256i *)xt)), sv0);
                    __m256i p1 = _mm256_mullo_epi32(q4e_avx2_dp_u8s8(q1, _mm256_loadu_si256((const __m256i *)(xt + 32))), sv1);
                    iacc[t] = _mm256_add_epi32(iacc[t], _mm256_add_epi32(p0, p1));
                    imin[t] += m0 * sum32p[t][g0] + m1 * sum32p[t][g0 + 1];
                }
            }
            for (int t = 0; t < bn; t++) {
                float sxs = sxp[t][s];
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[t]), _mm256_set1_ps(d * sxs), acc[t]);
                mbias[t] += (dmin * sxs) * (float)imin[t];
            }
        }
        for (int t = 0; t < bn; t++)
            out[(size_t)(b + t) * ldo + i] = q4e_hsum8_f32(acc[t]) - mbias[t];
    }
}

static void q4e_k_q4_k_qx(const uint8_t *wb, size_t rb, int k, const Q4eQxView *V,
                          float *out, int ldo, int nb, int i0, int i1) {
    const int rstep = k >= 4096 ? 4 : 8;
    for (int r0 = i0; r0 < i1; r0 += rstep) {
        int r1 = r0 + rstep < i1 ? r0 + rstep : i1;
        for (int t0 = 0; t0 < nb; t0 += 4) {
            int bn = nb - t0 < 4 ? nb - t0 : 4;
            if (bn == 4) q4e_k_q4_k_rows(wb, rb, k, out, ldo, V, t0, t0, 4, r0, r1);
            else if (bn == 1) q4e_k_q4_k_rows(wb, rb, k, out, ldo, V, t0, t0, 1, r0, r1);
            else q4e_k_q4_k_rows(wb, rb, k, out, ldo, V, t0, t0, bn, r0, r1);
        }
    }
}

static void q4e_k_q4_k(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                       float *out, int ldo, int nb, int i0, int i1) {
    const int rstep = k >= 4096 ? 4 : 8;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx256(x + (size_t)p0 * ldx, ldx, k, pn);
        Q4eQxView V = q4e_qx_view_from_cache(C);
        for (int r0 = i0; r0 < i1; r0 += rstep) {
            int r1 = r0 + rstep < i1 ? r0 + rstep : i1;
            for (int t0 = 0; t0 < pn; t0 += 4) {
                int bn = pn - t0 < 4 ? pn - t0 : 4;
                int b = p0 + t0;
                if (bn == 4) q4e_k_q4_k_rows(wb, rb, k, out, ldo, &V, t0, b, 4, r0, r1);
                else if (bn == 1) q4e_k_q4_k_rows(wb, rb, k, out, ldo, &V, t0, b, 1, r0, r1);
                else q4e_k_q4_k_rows(wb, rb, k, out, ldo, &V, t0, b, bn, r0, r1);
            }
        }
    }
}

// ---- 8. Q3_K (AVX2 INT8, act256)
static void q4e_k_q3_k(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                       float *out, int ldo, int nb, int i0, int i1) {
    const __m256i m03 = _mm256_set1_epi8(0x03), z256 = _mm256_setzero_si256(), b4 = _mm256_set1_epi8(4);
    const int nsb = k / QK_K;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx256(x + (size_t)p0 * ldx, ldx, k, pn);
        for (int r0 = i0; r0 < i1; r0 += 16) {
            int r1 = r0 + 16 < i1 ? r0 + 16 : i1;
            for (int t0 = 0; t0 < pn; t0 += Q4E_VNNI_BN) {
                int bn = pn - t0 < Q4E_VNNI_BN ? pn - t0 : Q4E_VNNI_BN;
                int b = p0 + t0;
                for (int i = r0; i < r1; i++) {
            const uint8_t *row = wb + (size_t)i * rb;
            __m256 acc[Q4E_VNNI_BN];
            float bias[Q4E_VNNI_BN];
            for (int t = 0; t < bn; t++) { acc[t] = _mm256_setzero_ps(); bias[t] = 0.0f; }
            for (int s = 0; s < nsb; s++) {
                const uint8_t *sb = row + (size_t)s * Q3_K_BLOCK;
                float d = q4e_k_f16(kq_u16(sb + 108));
                __m256i hm = _mm256_loadu_si256((const __m256i *)sb);
                __m256i iacc[Q4E_VNNI_BN];
                int32_t ibias[Q4E_VNNI_BN];
                for (int t = 0; t < bn; t++) { iacc[t] = z256; ibias[t] = 0; }
                for (int n = 0; n < 2; n++) {
                    __m256i qs = _mm256_loadu_si256((const __m256i *)(sb + 32 + 32 * n));
                    for (int p = 0; p < 4; p++) {
                        int j = 4 * n + p;
                        __m256i l = _mm256_and_si256(_mm256_srli_epi16(qs, 2 * p), m03);
                        __m256i h = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm, _mm256_set1_epi8((char)(1u << j))), z256), b4);
                        __m256i q = _mm256_or_si256(l, h);
                        int32_t c0 = q3k_scale(sb, 2 * j) - 32, c1 = q3k_scale(sb, 2 * j + 1) - 32;
                        __m256i sv = q4e_bcast2x4_i32(c0, c1);
                        int xoff = s * 256 + j * 32, soff = s * 16 + 2 * j;
                        for (int t = 0; t < bn; t++) {
                            __m256i dp = q4e_avx2_dp_u8s8(q, _mm256_loadu_si256((const __m256i *)(q4e_qx_row(C, t0 + t) + xoff)));
                            iacc[t] = _mm256_add_epi32(iacc[t], _mm256_mullo_epi32(dp, sv));
                            ibias[t] += c0 * C->sumx16[t0 + t][soff] + c1 * C->sumx16[t0 + t][soff + 1];
                        }
                    }
                }
                for (int t = 0; t < bn; t++) {
                    float ds = d * C->sx[t0 + t][s];
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[t]), _mm256_set1_ps(ds), acc[t]);
                    bias[t] += ds * (float)ibias[t];
                }
            }
            for (int t = 0; t < bn; t++)
                out[(size_t)(b + t) * ldo + i] = q4e_hsum8_f32(acc[t]) - 4.0f * bias[t];
        }
    }
        }
    }
}

// ---- 9. Q2_K (AVX2 INT8, act256)
static void q4e_k_q2_k(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                       float *out, int ldo, int nb, int i0, int i1) {
    const __m256i m03 = _mm256_set1_epi8(0x03), z256 = _mm256_setzero_si256();
    const int nsb = k / QK_K;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx256(x + (size_t)p0 * ldx, ldx, k, pn);
        for (int r0 = i0; r0 < i1; r0 += 16) {
            int r1 = r0 + 16 < i1 ? r0 + 16 : i1;
            for (int t0 = 0; t0 < pn; t0 += Q4E_VNNI_BN) {
                int bn = pn - t0 < Q4E_VNNI_BN ? pn - t0 : Q4E_VNNI_BN;
                int b = p0 + t0;
                for (int i = r0; i < r1; i++) {
            const uint8_t *row = wb + (size_t)i * rb;
            __m256 acc[Q4E_VNNI_BN];
            float mbias[Q4E_VNNI_BN];
            for (int t = 0; t < bn; t++) { acc[t] = _mm256_setzero_ps(); mbias[t] = 0.0f; }
            for (int s = 0; s < nsb; s++) {
                const uint8_t *sb = row + (size_t)s * 84;
                float d = q4e_k_f16(kq_u16(sb + 80)), dmin = q4e_k_f16(kq_u16(sb + 82));
                __m256i iacc[Q4E_VNNI_BN];
                int32_t imin[Q4E_VNNI_BN];
                for (int t = 0; t < bn; t++) { iacc[t] = z256; imin[t] = 0; }
                for (int n = 0; n < 2; n++) {
                    __m256i qs = _mm256_loadu_si256((const __m256i *)(sb + 16 + 32 * n));
                    for (int p = 0; p < 4; p++) {
                        int j = 4 * n + p;
                        __m256i q = _mm256_and_si256(_mm256_srli_epi16(qs, 2 * p), m03);
                        int32_t c0 = sb[2 * j] & 15, c1 = sb[2 * j + 1] & 15;
                        int32_t m0 = sb[2 * j] >> 4, m1 = sb[2 * j + 1] >> 4;
                        __m256i sv = q4e_bcast2x4_i32(c0, c1);
                        int xoff = s * 256 + j * 32, soff = s * 16 + 2 * j;
                        for (int t = 0; t < bn; t++) {
                            __m256i dp = q4e_avx2_dp_u8s8(q, _mm256_loadu_si256((const __m256i *)(q4e_qx_row(C, t0 + t) + xoff)));
                            iacc[t] = _mm256_add_epi32(iacc[t], _mm256_mullo_epi32(dp, sv));
                            imin[t] += m0 * C->sumx16[t0 + t][soff] + m1 * C->sumx16[t0 + t][soff + 1];
                        }
                    }
                }
                for (int t = 0; t < bn; t++) {
                    float sxs = C->sx[t0 + t][s];
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[t]), _mm256_set1_ps(d * sxs), acc[t]);
                    mbias[t] += (dmin * sxs) * (float)imin[t];
                }
            }
            for (int t = 0; t < bn; t++)
                out[(size_t)(b + t) * ldo + i] = q4e_hsum8_f32(acc[t]) - mbias[t];
        }
    }
        }
    }
}

// ---- 10. IQ4_XS (AVX2 INT8, act256: zero saturation, zero bias, 2x4 register-blocked)
static inline __attribute__((always_inline)) void q4e_k_iq4_xs_rows(
    const uint8_t *wb, size_t rb, int k, float *out, int ldo,
    const Q4eQxView *V, int t0, int b, int bn, int r0, int r1) {
    const __m128i m0f = _mm_set1_epi8(0x0f);
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)kvalues_iq4nl));
    const int nsb = k / QK_K;
    const int8_t *qxp[4];
    const float *sxp[4];
    for (int t = 0; t < bn; t++) {
        qxp[t] = V->qx + (size_t)(t0 + t) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + t) * V->sx_stride;
    }
    int i = r0;
    if (bn == 4) {
        for (; i + 1 < r1; i += 2) {
            const uint8_t *rowA = wb + (size_t)i * rb, *rowB = rowA + rb;
            __m256 accA[4], accB[4];
            for (int t = 0; t < 4; t++) { accA[t] = _mm256_setzero_ps(); accB[t] = _mm256_setzero_ps(); }
            for (int s = 0; s < nsb; s++) {
                const uint8_t *sbA = rowA + (size_t)s * 136, *sbB = rowB + (size_t)s * 136;
                float dA = q4e_k_f16(kq_u16(sbA)), dB = q4e_k_f16(kq_u16(sbB));
                uint16_t shA = kq_u16(sbA + 2), shB = kq_u16(sbB + 2);
                __m256i iaccA[4], iaccB[4];
                for (int t = 0; t < 4; t++) { iaccA[t] = _mm256_setzero_si256(); iaccB[t] = _mm256_setzero_si256(); }
                for (int ib = 0; ib < 8; ib++) {
                    int lsA = (((sbA[4 + ib / 2] >> (4 * (ib % 2))) & 15) | (((shA >> (2 * ib)) & 3) << 4)) - 32;
                    int lsB = (((sbB[4 + ib / 2] >> (4 * (ib % 2))) & 15) | (((shB >> (2 * ib)) & 3) << 4)) - 32;
                    __m256i svA = _mm256_set1_epi32(lsA), svB = _mm256_set1_epi32(lsB);
                    __m128i rA = _mm_loadu_si128((const __m128i *)(sbA + 8 + 16 * ib));
                    __m256i wsA = _mm256_shuffle_epi8(lut, _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(rA, m0f)), _mm_and_si128(_mm_srli_epi16(rA, 4), m0f), 1));
                    __m128i rB = _mm_loadu_si128((const __m128i *)(sbB + 8 + 16 * ib));
                    __m256i wsB = _mm256_shuffle_epi8(lut, _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(rB, m0f)), _mm_and_si128(_mm_srli_epi16(rB, 4), m0f), 1));
                    int xoff = s * 256 + ib * 32;
                    for (int t = 0; t < 4; t++) {
                        __m256i xv = _mm256_loadu_si256((const __m256i *)(qxp[t] + xoff));
                        iaccA[t] = _mm256_add_epi32(iaccA[t], _mm256_mullo_epi32(q4e_avx2_dp_s8s8(wsA, xv), svA));
                        iaccB[t] = _mm256_add_epi32(iaccB[t], _mm256_mullo_epi32(q4e_avx2_dp_s8s8(wsB, xv), svB));
                    }
                }
                for (int t = 0; t < 4; t++) {
                    float sxs = sxp[t][s];
                    accA[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iaccA[t]), _mm256_set1_ps(dA * sxs), accA[t]);
                    accB[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iaccB[t]), _mm256_set1_ps(dB * sxs), accB[t]);
                }
            }
            for (int t = 0; t < 4; t++) {
                out[(size_t)(b + t) * ldo + i]     = q4e_hsum8_f32(accA[t]);
                out[(size_t)(b + t) * ldo + i + 1] = q4e_hsum8_f32(accB[t]);
            }
        }
    }
    for (; i < r1; i++) {
        const uint8_t *row = wb + (size_t)i * rb;
        __m256 acc[4];
        for (int t = 0; t < bn; t++) acc[t] = _mm256_setzero_ps();
        for (int s = 0; s < nsb; s++) {
            const uint8_t *sb = row + (size_t)s * 136;
            float d = q4e_k_f16(kq_u16(sb));
            uint16_t sh = kq_u16(sb + 2);
            __m256i iacc[4];
            for (int t = 0; t < bn; t++) iacc[t] = _mm256_setzero_si256();
            for (int ib = 0; ib < 8; ib++) {
                int ls = (((sb[4 + ib / 2] >> (4 * (ib % 2))) & 15) | (((sh >> (2 * ib)) & 3) << 4)) - 32;
                __m256i sv = _mm256_set1_epi32(ls);
                __m128i r = _mm_loadu_si128((const __m128i *)(sb + 8 + 16 * ib));
                __m256i idx = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(r, m0f)), _mm_and_si128(_mm_srli_epi16(r, 4), m0f), 1);
                __m256i ws = _mm256_shuffle_epi8(lut, idx);
                int xoff = s * 256 + ib * 32;
                for (int t = 0; t < bn; t++) {
                    __m256i dp = q4e_avx2_dp_s8s8(ws, _mm256_loadu_si256((const __m256i *)(qxp[t] + xoff)));
                    iacc[t] = _mm256_add_epi32(iacc[t], _mm256_mullo_epi32(dp, sv));
                }
            }
            for (int t = 0; t < bn; t++)
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[t]), _mm256_set1_ps(d * sxp[t][s]), acc[t]);
        }
        for (int t = 0; t < bn; t++)
            out[(size_t)(b + t) * ldo + i] = q4e_hsum8_f32(acc[t]);
    }
}

static void q4e_k_iq4_xs_qx(const uint8_t *wb, size_t rb, int k, const Q4eQxView *V,
                            float *out, int ldo, int nb, int i0, int i1) {
    const int rstep = k >= 4096 ? 4 : 8;
    for (int r0 = i0; r0 < i1; r0 += rstep) {
        int r1 = r0 + rstep < i1 ? r0 + rstep : i1;
        for (int t0 = 0; t0 < nb; t0 += 4) {
            int bn = nb - t0 < 4 ? nb - t0 : 4;
            if (bn == 4) q4e_k_iq4_xs_rows(wb, rb, k, out, ldo, V, t0, t0, 4, r0, r1);
            else if (bn == 1) q4e_k_iq4_xs_rows(wb, rb, k, out, ldo, V, t0, t0, 1, r0, r1);
            else q4e_k_iq4_xs_rows(wb, rb, k, out, ldo, V, t0, t0, bn, r0, r1);
        }
    }
}

static void q4e_k_iq4_xs(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                         float *out, int ldo, int nb, int i0, int i1) {
    const int rstep = k >= 4096 ? 4 : 8;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx256(x + (size_t)p0 * ldx, ldx, k, pn);
        Q4eQxView V = q4e_qx_view_from_cache(C);
        for (int r0 = i0; r0 < i1; r0 += rstep) {
            int r1 = r0 + rstep < i1 ? r0 + rstep : i1;
            for (int t0 = 0; t0 < pn; t0 += 4) {
                int bn = pn - t0 < 4 ? pn - t0 : 4;
                int b = p0 + t0;
                if (bn == 4) q4e_k_iq4_xs_rows(wb, rb, k, out, ldo, &V, t0, b, 4, r0, r1);
                else if (bn == 1) q4e_k_iq4_xs_rows(wb, rb, k, out, ldo, &V, t0, b, 1, r0, r1);
                else q4e_k_iq4_xs_rows(wb, rb, k, out, ldo, &V, t0, b, bn, r0, r1);
            }
        }
    }
}

// ---- 11. IQ3_XXS (AVX2 INT8, act256)
static void q4e_k_iq3_xxs(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                          float *out, int ldo, int nb, int i0, int i1) {
    const int nsb = k / QK_K;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx256(x + (size_t)p0 * ldx, ldx, k, pn);
        for (int r0 = i0; r0 < i1; r0 += 16) {
            int r1 = r0 + 16 < i1 ? r0 + 16 : i1;
            for (int t0 = 0; t0 < pn; t0 += Q4E_VNNI_BN) {
                int bn = pn - t0 < Q4E_VNNI_BN ? pn - t0 : Q4E_VNNI_BN;
                int b = p0 + t0;
                for (int i = r0; i < r1; i++) {
            const uint8_t *row = wb + (size_t)i * rb;
            __m256 acc[Q4E_VNNI_BN];
            for (int t = 0; t < bn; t++) acc[t] = _mm256_setzero_ps();
            for (int s = 0; s < nsb; s++) {
                const uint8_t *sb = row + (size_t)s * 98;
                float d = q4e_k_f16(kq_u16(sb)) * 0.25f;
                __m256i iacc[Q4E_VNNI_BN];
                for (int t = 0; t < bn; t++) iacc[t] = _mm256_setzero_si256();
                for (int ib = 0; ib < 8; ib++) {
                    uint32_t a = iq_u32(sb + 66 + 4 * ib);
                    __m256i sv = _mm256_set1_epi32((int32_t)(2 * (a >> 28) + 1));
                    const uint8_t *g = sb + 2 + 8 * ib;
                    __m256i gr = q4e_load_g32x8(iq3xxs_grid[g[0]], iq3xxs_grid[g[1]], iq3xxs_grid[g[2]], iq3xxs_grid[g[3]],
                                                iq3xxs_grid[g[4]], iq3xxs_grid[g[5]], iq3xxs_grid[g[6]], iq3xxs_grid[g[7]]);
                    uint32_t sg = (uint32_t)iq_ksigns(a & 127) | ((uint32_t)iq_ksigns((a >> 7) & 127) << 8)
                                | ((uint32_t)iq_ksigns((a >> 14) & 127) << 16) | ((uint32_t)iq_ksigns((a >> 21) & 127) << 24);
                    int xoff = s * 256 + ib * 32;
                    for (int t = 0; t < bn; t++)
                        iacc[t] = _mm256_add_epi32(iacc[t], _mm256_mullo_epi32(q4e_avx2_dp_signed32(gr, q4e_qx_row(C, t0 + t) + xoff, sg), sv));
                }
                for (int t = 0; t < bn; t++)
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[t]), _mm256_set1_ps(d * C->sx[t0 + t][s]), acc[t]);
            }
            for (int t = 0; t < bn; t++)
                out[(size_t)(b + t) * ldo + i] = q4e_hsum8_f32(acc[t]);
        }
    }
        }
    }
}

// ---- 12. IQ3_S (AVX2 INT8, act256)
static void q4e_k_iq3_s(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                        float *out, int ldo, int nb, int i0, int i1) {
    const __m256i sh8 = _mm256_set_epi32(7, 6, 5, 4, 3, 2, 1, 0), one32 = _mm256_set1_epi32(1);
    const int nsb = k / QK_K;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx256(x + (size_t)p0 * ldx, ldx, k, pn);
        for (int r0 = i0; r0 < i1; r0 += 16) {
            int r1 = r0 + 16 < i1 ? r0 + 16 : i1;
            for (int t0 = 0; t0 < pn; t0 += Q4E_VNNI_BN) {
                int bn = pn - t0 < Q4E_VNNI_BN ? pn - t0 : Q4E_VNNI_BN;
                int b = p0 + t0;
                for (int i = r0; i < r1; i++) {
            const uint8_t *row = wb + (size_t)i * rb;
            __m256 acc[Q4E_VNNI_BN];
            for (int t = 0; t < bn; t++) acc[t] = _mm256_setzero_ps();
            for (int s = 0; s < nsb; s++) {
                const uint8_t *sb = row + (size_t)s * 110;
                float d = q4e_k_f16(kq_u16(sb));
                __m256i iacc[Q4E_VNNI_BN];
                for (int t = 0; t < bn; t++) iacc[t] = _mm256_setzero_si256();
                for (int ib = 0; ib < 8; ib++) {
                    __m256i sv = _mm256_set1_epi32(1 + 2 * ((sb[106 + ib / 2] >> (4 * (ib % 2))) & 15));
                    __m256i ix = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(sb + 2 + 8 * ib)));
                    ix = _mm256_or_si256(ix, _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(sb[66 + ib]), sh8), one32), 8));
                    __m256i gr = _mm256_i32gather_epi32((const int *)iq3s_grid, ix, 4);
                    uint32_t sg = iq_u32(sb + 74 + 4 * ib);
                    int xoff = s * 256 + ib * 32;
                    for (int t = 0; t < bn; t++)
                        iacc[t] = _mm256_add_epi32(iacc[t], _mm256_mullo_epi32(q4e_avx2_dp_signed32(gr, q4e_qx_row(C, t0 + t) + xoff, sg), sv));
                }
                for (int t = 0; t < bn; t++)
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[t]), _mm256_set1_ps(d * C->sx[t0 + t][s]), acc[t]);
            }
            for (int t = 0; t < bn; t++)
                out[(size_t)(b + t) * ldo + i] = q4e_hsum8_f32(acc[t]);
        }
    }
        }
    }
}

// ---- 13. IQ2_XXS (AVX2 INT8, act256)
static void q4e_k_iq2_xxs(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                          float *out, int ldo, int nb, int i0, int i1) {
    const int nsb = k / QK_K;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx256(x + (size_t)p0 * ldx, ldx, k, pn);
        for (int r0 = i0; r0 < i1; r0 += 16) {
            int r1 = r0 + 16 < i1 ? r0 + 16 : i1;
            for (int t0 = 0; t0 < pn; t0 += Q4E_VNNI_BN) {
                int bn = pn - t0 < Q4E_VNNI_BN ? pn - t0 : Q4E_VNNI_BN;
                int b = p0 + t0;
                for (int i = r0; i < r1; i++) {
            const uint8_t *row = wb + (size_t)i * rb;
            __m256 acc[Q4E_VNNI_BN];
            for (int t = 0; t < bn; t++) acc[t] = _mm256_setzero_ps();
            for (int s = 0; s < nsb; s++) {
                const uint8_t *sb = row + (size_t)s * 66;
                float d = q4e_k_f16(kq_u16(sb)) * 0.125f;
                __m256i iacc[Q4E_VNNI_BN];
                for (int t = 0; t < bn; t++) iacc[t] = _mm256_setzero_si256();
                for (int ib = 0; ib < 8; ib++) {
                    uint32_t a0 = iq_u32(sb + 2 + 8 * ib), a1 = iq_u32(sb + 6 + 8 * ib);
                    __m256i sv = _mm256_set1_epi32((int32_t)(2 * (a1 >> 28) + 1));
                    __m256i gr = q4e_load_g64x4(iq2xxs_grid[a0 & 255], iq2xxs_grid[(a0 >> 8) & 255],
                                                iq2xxs_grid[(a0 >> 16) & 255], iq2xxs_grid[(a0 >> 24) & 255]);
                    uint32_t sg = (uint32_t)iq_ksigns(a1 & 127) | ((uint32_t)iq_ksigns((a1 >> 7) & 127) << 8)
                                | ((uint32_t)iq_ksigns((a1 >> 14) & 127) << 16) | ((uint32_t)iq_ksigns((a1 >> 21) & 127) << 24);
                    int xoff = s * 256 + ib * 32;
                    for (int t = 0; t < bn; t++)
                        iacc[t] = _mm256_add_epi32(iacc[t], _mm256_mullo_epi32(q4e_avx2_dp_signed32(gr, q4e_qx_row(C, t0 + t) + xoff, sg), sv));
                }
                for (int t = 0; t < bn; t++)
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[t]), _mm256_set1_ps(d * C->sx[t0 + t][s]), acc[t]);
            }
            for (int t = 0; t < bn; t++)
                out[(size_t)(b + t) * ldo + i] = q4e_hsum8_f32(acc[t]);
        }
    }
        }
    }
}

// ---- 14. IQ2_XS (AVX2 INT8, act256)
static void q4e_k_iq2_xs(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                         float *out, int ldo, int nb, int i0, int i1) {
    const int nsb = k / QK_K;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx256(x + (size_t)p0 * ldx, ldx, k, pn);
        for (int r0 = i0; r0 < i1; r0 += 16) {
            int r1 = r0 + 16 < i1 ? r0 + 16 : i1;
            for (int t0 = 0; t0 < pn; t0 += Q4E_VNNI_BN) {
                int bn = pn - t0 < Q4E_VNNI_BN ? pn - t0 : Q4E_VNNI_BN;
                int b = p0 + t0;
                for (int i = r0; i < r1; i++) {
            const uint8_t *row = wb + (size_t)i * rb;
            __m256 acc[Q4E_VNNI_BN];
            for (int t = 0; t < bn; t++) acc[t] = _mm256_setzero_ps();
            for (int s = 0; s < nsb; s++) {
                const uint8_t *sb = row + (size_t)s * 74;
                float d = q4e_k_f16(kq_u16(sb)) * 0.125f;
                __m256i iacc[Q4E_VNNI_BN];
                for (int t = 0; t < bn; t++) iacc[t] = _mm256_setzero_si256();
                for (int ib = 0; ib < 8; ib++) {
                    int32_t ls0 = 2 * (sb[66 + ib] & 15) + 1, ls1 = 2 * ((sb[66 + ib] >> 4) & 15) + 1;
                    __m256i sv = q4e_bcast2x4_i32(ls0, ls1);
                    uint16_t q0 = kq_u16(sb + 2 + 8*ib + 0), q1 = kq_u16(sb + 2 + 8*ib + 2);
                    uint16_t q2 = kq_u16(sb + 2 + 8*ib + 4), q3 = kq_u16(sb + 2 + 8*ib + 6);
                    __m256i gr = q4e_load_g64x4(iq2xs_grid[q0 & 511], iq2xs_grid[q1 & 511],
                                                iq2xs_grid[q2 & 511], iq2xs_grid[q3 & 511]);
                    uint32_t sg = (uint32_t)iq_ksigns(q0 >> 9) | ((uint32_t)iq_ksigns(q1 >> 9) << 8)
                                | ((uint32_t)iq_ksigns(q2 >> 9) << 16) | ((uint32_t)iq_ksigns(q3 >> 9) << 24);
                    int xoff = s * 256 + ib * 32;
                    for (int t = 0; t < bn; t++)
                        iacc[t] = _mm256_add_epi32(iacc[t], _mm256_mullo_epi32(q4e_avx2_dp_signed32(gr, q4e_qx_row(C, t0 + t) + xoff, sg), sv));
                }
                for (int t = 0; t < bn; t++)
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[t]), _mm256_set1_ps(d * C->sx[t0 + t][s]), acc[t]);
            }
            for (int t = 0; t < bn; t++)
                out[(size_t)(b + t) * ldo + i] = q4e_hsum8_f32(acc[t]);
        }
    }
        }
    }
}

// ---- 15. IQ2_S (AVX2 INT8, act256)
static void q4e_k_iq2_s(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                        float *out, int ldo, int nb, int i0, int i1) {
    const int nsb = k / QK_K;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx256(x + (size_t)p0 * ldx, ldx, k, pn);
        for (int r0 = i0; r0 < i1; r0 += 16) {
            int r1 = r0 + 16 < i1 ? r0 + 16 : i1;
            for (int t0 = 0; t0 < pn; t0 += Q4E_VNNI_BN) {
                int bn = pn - t0 < Q4E_VNNI_BN ? pn - t0 : Q4E_VNNI_BN;
                int b = p0 + t0;
                for (int i = r0; i < r1; i++) {
            const uint8_t *row = wb + (size_t)i * rb;
            __m256 acc[Q4E_VNNI_BN];
            for (int t = 0; t < bn; t++) acc[t] = _mm256_setzero_ps();
            for (int s = 0; s < nsb; s++) {
                const uint8_t *sb = row + (size_t)s * 82;
                float d = q4e_k_f16(kq_u16(sb)) * 0.125f;
                __m256i iacc[Q4E_VNNI_BN];
                for (int t = 0; t < bn; t++) iacc[t] = _mm256_setzero_si256();
                for (int ib = 0; ib < 8; ib++) {
                    int32_t ls0 = 2 * (sb[74 + ib] & 15) + 1, ls1 = 2 * ((sb[74 + ib] >> 4) & 15) + 1;
                    __m256i sv = q4e_bcast2x4_i32(ls0, ls1);
                    int hb = sb[66 + ib], b0 = 2 + 4 * ib;
                    __m256i gr = q4e_load_g64x4(iq2s_grid[sb[b0 + 0] | ((hb << 8) & 0x300)],
                                                iq2s_grid[sb[b0 + 1] | ((hb << 6) & 0x300)],
                                                iq2s_grid[sb[b0 + 2] | ((hb << 4) & 0x300)],
                                                iq2s_grid[sb[b0 + 3] | ((hb << 2) & 0x300)]);
                    uint32_t sg = iq_u32(sb + 34 + 4 * ib);
                    int xoff = s * 256 + ib * 32;
                    for (int t = 0; t < bn; t++)
                        iacc[t] = _mm256_add_epi32(iacc[t], _mm256_mullo_epi32(q4e_avx2_dp_signed32(gr, q4e_qx_row(C, t0 + t) + xoff, sg), sv));
                }
                for (int t = 0; t < bn; t++)
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[t]), _mm256_set1_ps(d * C->sx[t0 + t][s]), acc[t]);
            }
            for (int t = 0; t < bn; t++)
                out[(size_t)(b + t) * ldo + i] = q4e_hsum8_f32(acc[t]);
        }
    }
        }
    }
}

// ---- 16. IQ1_S (AVX2 INT8, act256)
static void q4e_k_iq1_s(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                        float *out, int ldo, int nb, int i0, int i1) {
    const __m256i c2 = _mm256_set1_epi8(2), z256 = _mm256_setzero_si256();
    const int nsb = k / QK_K;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx256(x + (size_t)p0 * ldx, ldx, k, pn);
        for (int r0 = i0; r0 < i1; r0 += 16) {
            int r1 = r0 + 16 < i1 ? r0 + 16 : i1;
            for (int t0 = 0; t0 < pn; t0 += Q4E_VNNI_BN) {
                int bn = pn - t0 < Q4E_VNNI_BN ? pn - t0 : Q4E_VNNI_BN;
                int b = p0 + t0;
                for (int i = r0; i < r1; i++) {
            const uint8_t *row = wb + (size_t)i * rb;
            __m256 acc[Q4E_VNNI_BN];
            float bias[Q4E_VNNI_BN];
            for (int t = 0; t < bn; t++) { acc[t] = _mm256_setzero_ps(); bias[t] = 0.0f; }
            for (int s = 0; s < nsb; s++) {
                const uint8_t *sb = row + (size_t)s * 50;
                float d = q4e_k_f16(kq_u16(sb)) * 0.125f;
                __m256i iacc[Q4E_VNNI_BN];
                int32_t ibias[Q4E_VNNI_BN];
                for (int t = 0; t < bn; t++) { iacc[t] = z256; ibias[t] = 0; }
                for (int ib = 0; ib < 8; ib++) {
                    int qh = kq_u16(sb + 34 + 2 * ib);
                    int32_t ls = 2 * ((qh >> 12) & 7) + 1;
                    int32_t dt_adj = ls * ((qh & 0x8000) ? -17 : -15);
                    __m256i sv = _mm256_set1_epi32(ls * 8);
                    const uint8_t *g = sb + 2 + 4 * ib;
                    __m256i gu = _mm256_add_epi8(q4e_load_g64x4(
                        iq1s_grid[g[0] | (((qh >> 0) & 7) << 8)], iq1s_grid[g[1] | (((qh >> 3) & 7) << 8)],
                        iq1s_grid[g[2] | (((qh >> 6) & 7) << 8)], iq1s_grid[g[3] | (((qh >> 9) & 7) << 8)]), c2);
                    int xoff = s * 256 + ib * 32, g0 = s * 8 + ib;
                    for (int t = 0; t < bn; t++) {
                        __m256i dp = q4e_avx2_dp_u8s8(gu, _mm256_loadu_si256((const __m256i *)(q4e_qx_row(C, t0 + t) + xoff)));
                        iacc[t] = _mm256_add_epi32(iacc[t], _mm256_mullo_epi32(dp, sv));
                        ibias[t] += dt_adj * C->sumx32[t0 + t][g0];
                    }
                }
                for (int t = 0; t < bn; t++) {
                    float ds = d * C->sx[t0 + t][s];
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[t]), _mm256_set1_ps(ds), acc[t]);
                    bias[t] += ds * (float)ibias[t];
                }
            }
            for (int t = 0; t < bn; t++)
                out[(size_t)(b + t) * ldo + i] = q4e_hsum8_f32(acc[t]) + bias[t];
        }
    }
        }
    }
}

// ---- 17. IQ1_M (AVX2 INT8, act256)
static void q4e_k_iq1_m(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                        float *out, int ldo, int nb, int i0, int i1) {
    const __m256i c2 = _mm256_set1_epi8(2), z256 = _mm256_setzero_si256();
    const int nsb = k / QK_K;
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx256(x + (size_t)p0 * ldx, ldx, k, pn);
        for (int r0 = i0; r0 < i1; r0 += 16) {
            int r1 = r0 + 16 < i1 ? r0 + 16 : i1;
            for (int t0 = 0; t0 < pn; t0 += Q4E_VNNI_BN) {
                int bn = pn - t0 < Q4E_VNNI_BN ? pn - t0 : Q4E_VNNI_BN;
                int b = p0 + t0;
                for (int i = r0; i < r1; i++) {
            const uint8_t *row = wb + (size_t)i * rb;
            __m256 acc[Q4E_VNNI_BN];
            float bias[Q4E_VNNI_BN];
            for (int t = 0; t < bn; t++) { acc[t] = _mm256_setzero_ps(); bias[t] = 0.0f; }
            for (int s = 0; s < nsb; s++) {
                const uint8_t *sb = row + (size_t)s * 56;
                float d = q4e_k_f16(iq1m_d(sb)) * 0.125f;
                __m256i iacc[Q4E_VNNI_BN];
                int32_t ibias[Q4E_VNNI_BN];
                for (int t = 0; t < bn; t++) { iacc[t] = z256; ibias[t] = 0; }
                for (int ib = 0; ib < 8; ib++) {
                    int sc = kq_u16(sb + 48 + 2 * (ib / 2));
                    int32_t ls0 = 2 * ((sc >> (6 * (ib % 2) + 0)) & 7) + 1;
                    int32_t ls1 = 2 * ((sc >> (6 * (ib % 2) + 3)) & 7) + 1;
                    __m256i sv = q4e_bcast2x4_i32(ls0 * 8, ls1 * 8);
                    int q0 = sb[32 + 2 * ib + 0] & 15, q1 = sb[32 + 2 * ib + 0] >> 4;
                    int q2 = sb[32 + 2 * ib + 1] & 15, q3 = sb[32 + 2 * ib + 1] >> 4;
                    int32_t a0 = ls0 * ((q0 & 8) ? -17 : -15), a1 = ls0 * ((q1 & 8) ? -17 : -15);
                    int32_t a2 = ls1 * ((q2 & 8) ? -17 : -15), a3 = ls1 * ((q3 & 8) ? -17 : -15);
                    __m256i gu = _mm256_add_epi8(q4e_load_g64x4(
                        iq1s_grid[sb[4*ib+0] | ((q0 & 7) << 8)], iq1s_grid[sb[4*ib+1] | ((q1 & 7) << 8)],
                        iq1s_grid[sb[4*ib+2] | ((q2 & 7) << 8)], iq1s_grid[sb[4*ib+3] | ((q3 & 7) << 8)]), c2);
                    int xoff = s * 256 + ib * 32, s8off = s * 32 + ib * 4;
                    for (int t = 0; t < bn; t++) {
                        __m256i dp = q4e_avx2_dp_u8s8(gu, _mm256_loadu_si256((const __m256i *)(q4e_qx_row(C, t0 + t) + xoff)));
                        iacc[t] = _mm256_add_epi32(iacc[t], _mm256_mullo_epi32(dp, sv));
                        const int32_t *st8 = C->sumx8[t0 + t] + s8off;
                        ibias[t] += a0 * st8[0] + a1 * st8[1] + a2 * st8[2] + a3 * st8[3];
                    }
                }
                for (int t = 0; t < bn; t++) {
                    float ds = d * C->sx[t0 + t][s];
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[t]), _mm256_set1_ps(ds), acc[t]);
                    bias[t] += ds * (float)ibias[t];
                }
            }
            for (int t = 0; t < bn; t++)
                out[(size_t)(b + t) * ldo + i] = q4e_hsum8_f32(acc[t]) + bias[t];
        }
    }
        }
    }
}
#endif

static inline int q4e_k_qx_mode(int type, int k) {
    if (!q4e_vnni_enabled() || k > Q4E_VNNI_MAXK) return 0;
    if (((type == GGML_Q8_0 || type == GGML_MXFP4) && (k & 31) == 0) ||
        ((type == GGML_Q4T || type == GGML_Q3T) && (k & 63) == 0)) return 32;
    if ((k & 255) == 0 && (type == GGML_Q6_K || type == GGML_Q5_K || type == GGML_Q4_K || type == GGML_IQ4_XS)) return 256;
    return 0;
}

static inline void q4e_k_prequant32(const float *x, int ldx, int k, int lo, int hi,
                                    int8_t *qx, int qx_stride, float *sx, int sx_stride,
                                    int32_t *sumx32, int s32_stride) {
    for (int t = lo; t < hi; t++)
        q4e_k_quant_x32(x + (size_t)t * ldx, k,
                        qx + (size_t)t * qx_stride,
                        sx + (size_t)t * sx_stride,
                        sumx32 ? (sumx32 + (size_t)t * s32_stride) : NULL);
}

static inline void q4e_k_prequant256(const float *x, int ldx, int k, int lo, int hi,
                                     int8_t *qx, int qx_stride, float *sx, int sx_stride,
                                     int32_t *sumx8, int s8_stride,
                                     int32_t *sumx16, int s16_stride,
                                     int32_t *sumx32, int s32_stride) {
    for (int t = lo; t < hi; t++)
        q4e_k_quant_x256(x + (size_t)t * ldx, k,
                         qx + (size_t)t * qx_stride,
                         sx + (size_t)t * sx_stride,
                         sumx8 ? sumx8 + (size_t)t * s8_stride : NULL,
                         sumx16 + (size_t)t * s16_stride,
                         sumx32 + (size_t)t * s32_stride);
}

static void q4e_k_q4t(const uint8_t *wb, int k, const float *x, int ldx,
                      float *out, int ldo, int nb, int i0, int i1) {
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx32(x + (size_t)p0 * ldx, ldx, k, pn);
        Q4eQxView V = q4e_qx_view_from_cache(C);
        q4t_matmul_rows_i0i1(wb, k, V.qx, V.qx_stride, V.sx, V.sx_stride, V.sumx32,
                             out + (size_t)p0 * ldo, ldo, pn, i0, i1);
    }
}

static void q4e_k_q3t(const uint8_t *wb, int k, const float *x, int ldx,
                      float *out, int ldo, int nb, int i0, int i1) {
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = q4e_k_get_qx32(x + (size_t)p0 * ldx, ldx, k, pn);
        Q4eQxView V = q4e_qx_view_from_cache(C);
        q3t_matmul_rows_i0i1(wb, k, V.qx, V.qx_stride, V.sx, V.sx_stride, V.sumx32,
                             out + (size_t)p0 * ldo, ldo, pn, i0, i1);
    }
}

static inline int q4e_k_dispatch_qx(int type, const uint8_t *wb, size_t rb, int k,
                                    const Q4eQxView *V, float *out, int ldo, int nb, int i0, int i1) {
    if (!q4e_vnni_enabled() || k > Q4E_VNNI_MAXK) return 0;
    if (type == GGML_Q4T && (k & 63) == 0) {
        q4t_matmul_rows_i0i1(wb, k, V->qx, V->qx_stride, V->sx, V->sx_stride, V->sumx32,
                             out, ldo, nb, i0, i1);
        return 1;
    }
    if (type == GGML_Q3T && (k & 63) == 0) {
        q3t_matmul_rows_i0i1(wb, k, V->qx, V->qx_stride, V->sx, V->sx_stride, V->sumx32,
                             out, ldo, nb, i0, i1);
        return 1;
    }
    if (type == GGML_Q8_0 && (k & 31) == 0) { q4e_k_q8_0_qx(wb, rb, k, V, out, ldo, nb, i0, i1); return 1; }
    if (type == GGML_MXFP4 && (k & 31) == 0) { q4e_k_mxfp4_qx(wb, rb, k, V, out, ldo, nb, i0, i1); return 1; }
    if ((k & 255) == 0) {
        switch (type) {
        case GGML_Q6_K:   q4e_k_q6_k_qx(wb, rb, k, V, out, ldo, nb, i0, i1); return 1;
        case GGML_Q5_K:   q4e_k_q5_k_qx(wb, rb, k, V, out, ldo, nb, i0, i1); return 1;
        case GGML_Q4_K:   q4e_k_q4_k_qx(wb, rb, k, V, out, ldo, nb, i0, i1); return 1;
        case GGML_IQ4_XS: q4e_k_iq4_xs_qx(wb, rb, k, V, out, ldo, nb, i0, i1); return 1;
        default: break;
        }
    }
    return 0;
}

static inline void q4e_k_mat_f16(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                             float *out, int ldo, int nb, int i0, int i1) {
#if defined(__AVX512F__)
    for (int r = i0; r < i1; r++) {
        const uint16_t *wh = (const uint16_t *)(wb + (size_t)r * rb);
        int b = 0;
        for (; b + 4 <= nb; b += 4) {
            const float *x0 = x + (size_t)b * ldx, *x1 = x0 + ldx, *x2 = x1 + ldx, *x3 = x2 + ldx;
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            for (int c = 0; c < k; c += 16) {
                __m512 wv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(wh + c)));
                a0 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x0 + c), a0);
                a1 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x1 + c), a1);
                a2 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x2 + c), a2);
                a3 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x3 + c), a3);
            }
            out[(size_t)b * ldo + r]       = _mm512_reduce_add_ps(a0);
            out[(size_t)(b + 1) * ldo + r] = _mm512_reduce_add_ps(a1);
            out[(size_t)(b + 2) * ldo + r] = _mm512_reduce_add_ps(a2);
            out[(size_t)(b + 3) * ldo + r] = _mm512_reduce_add_ps(a3);
        }
        for (; b < nb; b++) {
            const float *xb = x + (size_t)b * ldx;
            __m512 a0 = _mm512_setzero_ps();
            for (int c = 0; c < k; c += 16) {
                __m512 wv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(wh + c)));
                a0 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(xb + c), a0);
            }
            out[(size_t)b * ldo + r] = _mm512_reduce_add_ps(a0);
        }
    }
#else
    for (int r = i0; r < i1; r++) {
        const uint16_t *wh = (const uint16_t *)(wb + (size_t)r * rb);
        int b = 0;
        for (; b + 4 <= nb; b += 4) {
            const float *x0 = x + (size_t)b * ldx, *x1 = x0 + ldx, *x2 = x1 + ldx, *x3 = x2 + ldx;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (int c = 0; c < k; c += 8) {
                __m256 wv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wh + c)));
                a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x0 + c), a0);
                a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x1 + c), a1);
                a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x2 + c), a2);
                a3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x3 + c), a3);
            }
            #define Q4E_HSUM8(V) ({ __m128 _s = _mm_add_ps(_mm256_castps256_ps128(V), _mm256_extractf128_ps((V), 1)); \
                _s = _mm_add_ps(_s, _mm_movehl_ps(_s, _s)); _mm_cvtss_f32(_mm_add_ss(_s, _mm_shuffle_ps(_s, _s, 1))); })
            out[(size_t)b * ldo + r]       = Q4E_HSUM8(a0);
            out[(size_t)(b + 1) * ldo + r] = Q4E_HSUM8(a1);
            out[(size_t)(b + 2) * ldo + r] = Q4E_HSUM8(a2);
            out[(size_t)(b + 3) * ldo + r] = Q4E_HSUM8(a3);
        }
        for (; b < nb; b++) {
            const float *xb = x + (size_t)b * ldx;
            __m256 a0 = _mm256_setzero_ps();
            for (int c = 0; c < k; c += 8) {
                __m256 wv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wh + c)));
                a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(xb + c), a0);
            }
            out[(size_t)b * ldo + r] = Q4E_HSUM8(a0);
        }
        #undef Q4E_HSUM8
    }
#endif
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("no-associative-math")
#endif

#if !defined(__AVX512F__)
static inline void q4e_avx2_tr8x8_store(float *dst,
                                        __m256 r0, __m256 r1, __m256 r2, __m256 r3,
                                        __m256 r4, __m256 r5, __m256 r6, __m256 r7) {
    __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1);
    __m256 t2 = _mm256_unpacklo_ps(r2, r3), t3 = _mm256_unpackhi_ps(r2, r3);
    __m256 t4 = _mm256_unpacklo_ps(r4, r5), t5 = _mm256_unpackhi_ps(r4, r5);
    __m256 t6 = _mm256_unpacklo_ps(r6, r7), t7 = _mm256_unpackhi_ps(r6, r7);
    __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44), s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
    __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44), s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
    __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44), s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
    __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44), s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
    _mm256_store_ps(dst + 0 * 16, _mm256_permute2f128_ps(s0, s4, 0x20));
    _mm256_store_ps(dst + 1 * 16, _mm256_permute2f128_ps(s1, s5, 0x20));
    _mm256_store_ps(dst + 2 * 16, _mm256_permute2f128_ps(s2, s6, 0x20));
    _mm256_store_ps(dst + 3 * 16, _mm256_permute2f128_ps(s3, s7, 0x20));
    _mm256_store_ps(dst + 4 * 16, _mm256_permute2f128_ps(s0, s4, 0x31));
    _mm256_store_ps(dst + 5 * 16, _mm256_permute2f128_ps(s1, s5, 0x31));
    _mm256_store_ps(dst + 6 * 16, _mm256_permute2f128_ps(s2, s6, 0x31));
    _mm256_store_ps(dst + 7 * 16, _mm256_permute2f128_ps(s3, s7, 0x31));
}

static inline __m256 q4e_avx2_load8_bf16_or_f32(int is_bf16, const uint8_t *row, int kc_c) {
    if (is_bf16) {
        const uint16_t *wh = (const uint16_t *)row + kc_c;
        return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)wh)), 16));
    }
    return _mm256_loadu_ps((const float *)row + kc_c);
}

static __attribute__((noinline)) void q4e_k_blis_6x16_avx2_xp(int is_bf16, const uint8_t *wb, size_t rb, int k,
                                    const float *xp, float *out, int ldo,
                                    int nb, int i0, int i1) {
    const int np_tot = (nb + 5) / 6;
    const int nkc = (k + 255) >> 8;
    float wp_buf[256 * 16] __attribute__((aligned(32)));
    float c_tile[32][6 * 16] __attribute__((aligned(32)));

    for (int r = i0; r < i1; r += 16) {
        const int nr = i1 - r < 16 ? i1 - r : 16;
        for (int p0 = 0; p0 < np_tot; p0 += 32) {
            const int np = np_tot - p0 < 32 ? np_tot - p0 : 32;
            memset(c_tile, 0, (size_t)np * 96 * sizeof(float));
            for (int ik = 0; ik < nkc; ik++) {
                const int kc = ik * 256;
                const int kl = k - kc < 256 ? k - kc : 256;
                for (int h = 0; h < 2; h++) {
                    int hr = nr - h * 8;
                    if (hr <= 0) {
                        for (int c = 0; c < kl; c++)
                            _mm256_store_ps(wp_buf + (size_t)c * 16 + h * 8, _mm256_setzero_ps());
                        continue;
                    }
                    const uint8_t *rp[8];
                    for (int j = 0; j < 8; j++)
                        rp[j] = (j < hr) ? (wb + (size_t)(r + h * 8 + j) * rb) : NULL;
                    for (int c = 0; c < kl; c += 8) {
                        __m256 v0 = rp[0] ? q4e_avx2_load8_bf16_or_f32(is_bf16, rp[0], kc + c) : _mm256_setzero_ps();
                        __m256 v1 = rp[1] ? q4e_avx2_load8_bf16_or_f32(is_bf16, rp[1], kc + c) : _mm256_setzero_ps();
                        __m256 v2 = rp[2] ? q4e_avx2_load8_bf16_or_f32(is_bf16, rp[2], kc + c) : _mm256_setzero_ps();
                        __m256 v3 = rp[3] ? q4e_avx2_load8_bf16_or_f32(is_bf16, rp[3], kc + c) : _mm256_setzero_ps();
                        __m256 v4 = rp[4] ? q4e_avx2_load8_bf16_or_f32(is_bf16, rp[4], kc + c) : _mm256_setzero_ps();
                        __m256 v5 = rp[5] ? q4e_avx2_load8_bf16_or_f32(is_bf16, rp[5], kc + c) : _mm256_setzero_ps();
                        __m256 v6 = rp[6] ? q4e_avx2_load8_bf16_or_f32(is_bf16, rp[6], kc + c) : _mm256_setzero_ps();
                        __m256 v7 = rp[7] ? q4e_avx2_load8_bf16_or_f32(is_bf16, rp[7], kc + c) : _mm256_setzero_ps();
                        q4e_avx2_tr8x8_store(wp_buf + (size_t)c * 16 + h * 8, v0, v1, v2, v3, v4, v5, v6, v7);
                    }
                }
                const float *xp_base = xp + ((size_t)ik * np_tot + p0) * (256 * 6);
                for (int pi = 0; pi < np; pi++) {
                    float *ct = c_tile[pi];
                    __m256 c00 = _mm256_load_ps(ct +  0), c01 = _mm256_load_ps(ct +  8);
                    __m256 c10 = _mm256_load_ps(ct + 16), c11 = _mm256_load_ps(ct + 24);
                    __m256 c20 = _mm256_load_ps(ct + 32), c21 = _mm256_load_ps(ct + 40);
                    __m256 c30 = _mm256_load_ps(ct + 48), c31 = _mm256_load_ps(ct + 56);
                    __m256 c40 = _mm256_load_ps(ct + 64), c41 = _mm256_load_ps(ct + 72);
                    __m256 c50 = _mm256_load_ps(ct + 80), c51 = _mm256_load_ps(ct + 88);
                    const float *wp = wp_buf, *xptr = xp_base + (size_t)pi * (256 * 6);
                    for (int c = 0; c < kl; c += 2, wp += 32, xptr += 12) {
                        __m256 w0 = _mm256_load_ps(wp + 0), w1 = _mm256_load_ps(wp + 8);
                        __m256 xv;
                        xv = _mm256_broadcast_ss(xptr + 0); c00 = _mm256_fmadd_ps(w0, xv, c00); c01 = _mm256_fmadd_ps(w1, xv, c01);
                        xv = _mm256_broadcast_ss(xptr + 1); c10 = _mm256_fmadd_ps(w0, xv, c10); c11 = _mm256_fmadd_ps(w1, xv, c11);
                        xv = _mm256_broadcast_ss(xptr + 2); c20 = _mm256_fmadd_ps(w0, xv, c20); c21 = _mm256_fmadd_ps(w1, xv, c21);
                        xv = _mm256_broadcast_ss(xptr + 3); c30 = _mm256_fmadd_ps(w0, xv, c30); c31 = _mm256_fmadd_ps(w1, xv, c31);
                        xv = _mm256_broadcast_ss(xptr + 4); c40 = _mm256_fmadd_ps(w0, xv, c40); c41 = _mm256_fmadd_ps(w1, xv, c41);
                        xv = _mm256_broadcast_ss(xptr + 5); c50 = _mm256_fmadd_ps(w0, xv, c50); c51 = _mm256_fmadd_ps(w1, xv, c51);
                        w0 = _mm256_load_ps(wp + 16); w1 = _mm256_load_ps(wp + 24);
                        xv = _mm256_broadcast_ss(xptr + 6);  c00 = _mm256_fmadd_ps(w0, xv, c00); c01 = _mm256_fmadd_ps(w1, xv, c01);
                        xv = _mm256_broadcast_ss(xptr + 7);  c10 = _mm256_fmadd_ps(w0, xv, c10); c11 = _mm256_fmadd_ps(w1, xv, c11);
                        xv = _mm256_broadcast_ss(xptr + 8);  c20 = _mm256_fmadd_ps(w0, xv, c20); c21 = _mm256_fmadd_ps(w1, xv, c21);
                        xv = _mm256_broadcast_ss(xptr + 9);  c30 = _mm256_fmadd_ps(w0, xv, c30); c31 = _mm256_fmadd_ps(w1, xv, c31);
                        xv = _mm256_broadcast_ss(xptr + 10); c40 = _mm256_fmadd_ps(w0, xv, c40); c41 = _mm256_fmadd_ps(w1, xv, c41);
                        xv = _mm256_broadcast_ss(xptr + 11); c50 = _mm256_fmadd_ps(w0, xv, c50); c51 = _mm256_fmadd_ps(w1, xv, c51);
                    }
                    _mm256_store_ps(ct +  0, c00); _mm256_store_ps(ct +  8, c01);
                    _mm256_store_ps(ct + 16, c10); _mm256_store_ps(ct + 24, c11);
                    _mm256_store_ps(ct + 32, c20); _mm256_store_ps(ct + 40, c21);
                    _mm256_store_ps(ct + 48, c30); _mm256_store_ps(ct + 56, c31);
                    _mm256_store_ps(ct + 64, c40); _mm256_store_ps(ct + 72, c41);
                    _mm256_store_ps(ct + 80, c50); _mm256_store_ps(ct + 88, c51);
                }
            }
            for (int pi = 0; pi < np; pi++) {
                int b0 = (p0 + pi) * 6;
                int bn = nb - b0 < 6 ? nb - b0 : 6;
                const float *ct = c_tile[pi];
                if (nr == 16) {
                    for (int bi = 0; bi < bn; bi++) {
                        float *od = out + (size_t)(b0 + bi) * ldo + r;
                        _mm256_storeu_ps(od + 0, _mm256_load_ps(ct + bi * 16 + 0));
                        _mm256_storeu_ps(od + 8, _mm256_load_ps(ct + bi * 16 + 8));
                    }
                } else {
                    for (int bi = 0; bi < bn; bi++)
                        memcpy(out + (size_t)(b0 + bi) * ldo + r, ct + bi * 16, (size_t)nr * sizeof(float));
                }
            }
        }
    }
}

static __attribute__((noinline)) void q4e_k_blis_6x16_avx2(int is_bf16, const uint8_t *wb, size_t rb, int k,
                                 const float *x, int ldx, float *out, int ldo,
                                 int nb, int i0, int i1) {
    // MC=16 (16 KiB wp_buf in L1d), NP_BLK=16 (96 tokens, 6 KiB c_tile in L1d), KC=256.
    // Loop order r -> p0 -> kc eliminates 12x strided RMW on out (writes out ONCE!).
    const int np_tot = (nb + 5) / 6;
    const int nkc = (k + 255) >> 8;
    float wp_buf[256 * 16] __attribute__((aligned(32)));
    float xp_buf[16][256 * 6] __attribute__((aligned(32)));
    float c_tile[16][6 * 16] __attribute__((aligned(32)));

    for (int r = i0; r < i1; r += 16) {
        const int nr = i1 - r < 16 ? i1 - r : 16;
        for (int p0 = 0; p0 < np_tot; p0 += 16) {
            const int np = np_tot - p0 < 16 ? np_tot - p0 : 16;
            memset(c_tile, 0, (size_t)np * 96 * sizeof(float));
            for (int ik = 0; ik < nkc; ik++) {
                const int kc = ik * 256;
                const int kl = k - kc < 256 ? k - kc : 256;
                for (int h = 0; h < 2; h++) {
                    int hr = nr - h * 8;
                    if (hr <= 0) {
                        for (int c = 0; c < kl; c++)
                            _mm256_store_ps(wp_buf + (size_t)c * 16 + h * 8, _mm256_setzero_ps());
                        continue;
                    }
                    const uint8_t *rp[8];
                    for (int j = 0; j < 8; j++)
                        rp[j] = (j < hr) ? (wb + (size_t)(r + h * 8 + j) * rb) : NULL;
                    for (int c = 0; c < kl; c += 8) {
                        __m256 v0 = rp[0] ? q4e_avx2_load8_bf16_or_f32(is_bf16, rp[0], kc + c) : _mm256_setzero_ps();
                        __m256 v1 = rp[1] ? q4e_avx2_load8_bf16_or_f32(is_bf16, rp[1], kc + c) : _mm256_setzero_ps();
                        __m256 v2 = rp[2] ? q4e_avx2_load8_bf16_or_f32(is_bf16, rp[2], kc + c) : _mm256_setzero_ps();
                        __m256 v3 = rp[3] ? q4e_avx2_load8_bf16_or_f32(is_bf16, rp[3], kc + c) : _mm256_setzero_ps();
                        __m256 v4 = rp[4] ? q4e_avx2_load8_bf16_or_f32(is_bf16, rp[4], kc + c) : _mm256_setzero_ps();
                        __m256 v5 = rp[5] ? q4e_avx2_load8_bf16_or_f32(is_bf16, rp[5], kc + c) : _mm256_setzero_ps();
                        __m256 v6 = rp[6] ? q4e_avx2_load8_bf16_or_f32(is_bf16, rp[6], kc + c) : _mm256_setzero_ps();
                        __m256 v7 = rp[7] ? q4e_avx2_load8_bf16_or_f32(is_bf16, rp[7], kc + c) : _mm256_setzero_ps();
                        q4e_avx2_tr8x8_store(wp_buf + (size_t)c * 16 + h * 8, v0, v1, v2, v3, v4, v5, v6, v7);
                    }
                }
                for (int pi = 0; pi < np; pi++) {
                    const int b0 = (p0 + pi) * 6;
                    const int bn = nb - b0 < 6 ? nb - b0 : 6;
                    float *xd = xp_buf[pi];
                    if (bn == 6) {
                        const float *x0 = x + (size_t)(b0 + 0) * ldx + kc;
                        const float *x1 = x + (size_t)(b0 + 1) * ldx + kc;
                        const float *x2 = x + (size_t)(b0 + 2) * ldx + kc;
                        const float *x3 = x + (size_t)(b0 + 3) * ldx + kc;
                        const float *x4 = x + (size_t)(b0 + 4) * ldx + kc;
                        const float *x5 = x + (size_t)(b0 + 5) * ldx + kc;
                        for (int c = 0; c < kl; c += 4) {
                            __m128 r0 = _mm_loadu_ps(x0 + c), r1 = _mm_loadu_ps(x1 + c);
                            __m128 r2 = _mm_loadu_ps(x2 + c), r3 = _mm_loadu_ps(x3 + c);
                            __m128 r4 = _mm_loadu_ps(x4 + c), r5 = _mm_loadu_ps(x5 + c);
                            __m128 t0 = _mm_unpacklo_ps(r0, r1), t1 = _mm_unpackhi_ps(r0, r1);
                            __m128 t2 = _mm_unpacklo_ps(r2, r3), t3 = _mm_unpackhi_ps(r2, r3);
                            __m128 t4 = _mm_unpacklo_ps(r4, r5), t5 = _mm_unpackhi_ps(r4, r5);
                            _mm_storeu_ps(xd + (c + 0) * 6, _mm_movelh_ps(t0, t2)); _mm_storel_pi((__m64 *)(xd + (c + 0) * 6 + 4), t4);
                            _mm_storeu_ps(xd + (c + 1) * 6, _mm_movehl_ps(t2, t0)); _mm_storeh_pi((__m64 *)(xd + (c + 1) * 6 + 4), t4);
                            _mm_storeu_ps(xd + (c + 2) * 6, _mm_movelh_ps(t1, t3)); _mm_storel_pi((__m64 *)(xd + (c + 2) * 6 + 4), t5);
                            _mm_storeu_ps(xd + (c + 3) * 6, _mm_movehl_ps(t3, t1)); _mm_storeh_pi((__m64 *)(xd + (c + 3) * 6 + 4), t5);
                        }
                    } else {
                        for (int c = 0; c < kl; c++) {
                            for (int t = 0; t < bn; t++) xd[c * 6 + t] = x[(size_t)(b0 + t) * ldx + kc + c];
                            for (int t = bn; t < 6; t++) xd[c * 6 + t] = 0.0f;
                        }
                    }
                    float *ct = c_tile[pi];
                    __m256 c00 = _mm256_load_ps(ct +  0), c01 = _mm256_load_ps(ct +  8);
                    __m256 c10 = _mm256_load_ps(ct + 16), c11 = _mm256_load_ps(ct + 24);
                    __m256 c20 = _mm256_load_ps(ct + 32), c21 = _mm256_load_ps(ct + 40);
                    __m256 c30 = _mm256_load_ps(ct + 48), c31 = _mm256_load_ps(ct + 56);
                    __m256 c40 = _mm256_load_ps(ct + 64), c41 = _mm256_load_ps(ct + 72);
                    __m256 c50 = _mm256_load_ps(ct + 80), c51 = _mm256_load_ps(ct + 88);
                    const float *wp = wp_buf, *xptr = xd;
                    for (int c = 0; c < kl; c += 2, wp += 32, xptr += 12) {
                        __m256 w0 = _mm256_load_ps(wp + 0), w1 = _mm256_load_ps(wp + 8);
                        __m256 xv;
                        xv = _mm256_broadcast_ss(xptr + 0); c00 = _mm256_fmadd_ps(w0, xv, c00); c01 = _mm256_fmadd_ps(w1, xv, c01);
                        xv = _mm256_broadcast_ss(xptr + 1); c10 = _mm256_fmadd_ps(w0, xv, c10); c11 = _mm256_fmadd_ps(w1, xv, c11);
                        xv = _mm256_broadcast_ss(xptr + 2); c20 = _mm256_fmadd_ps(w0, xv, c20); c21 = _mm256_fmadd_ps(w1, xv, c21);
                        xv = _mm256_broadcast_ss(xptr + 3); c30 = _mm256_fmadd_ps(w0, xv, c30); c31 = _mm256_fmadd_ps(w1, xv, c31);
                        xv = _mm256_broadcast_ss(xptr + 4); c40 = _mm256_fmadd_ps(w0, xv, c40); c41 = _mm256_fmadd_ps(w1, xv, c41);
                        xv = _mm256_broadcast_ss(xptr + 5); c50 = _mm256_fmadd_ps(w0, xv, c50); c51 = _mm256_fmadd_ps(w1, xv, c51);
                        w0 = _mm256_load_ps(wp + 16); w1 = _mm256_load_ps(wp + 24);
                        xv = _mm256_broadcast_ss(xptr + 6);  c00 = _mm256_fmadd_ps(w0, xv, c00); c01 = _mm256_fmadd_ps(w1, xv, c01);
                        xv = _mm256_broadcast_ss(xptr + 7);  c10 = _mm256_fmadd_ps(w0, xv, c10); c11 = _mm256_fmadd_ps(w1, xv, c11);
                        xv = _mm256_broadcast_ss(xptr + 8);  c20 = _mm256_fmadd_ps(w0, xv, c20); c21 = _mm256_fmadd_ps(w1, xv, c21);
                        xv = _mm256_broadcast_ss(xptr + 9);  c30 = _mm256_fmadd_ps(w0, xv, c30); c31 = _mm256_fmadd_ps(w1, xv, c31);
                        xv = _mm256_broadcast_ss(xptr + 10); c40 = _mm256_fmadd_ps(w0, xv, c40); c41 = _mm256_fmadd_ps(w1, xv, c41);
                        xv = _mm256_broadcast_ss(xptr + 11); c50 = _mm256_fmadd_ps(w0, xv, c50); c51 = _mm256_fmadd_ps(w1, xv, c51);
                    }
                    _mm256_store_ps(ct +  0, c00); _mm256_store_ps(ct +  8, c01);
                    _mm256_store_ps(ct + 16, c10); _mm256_store_ps(ct + 24, c11);
                    _mm256_store_ps(ct + 32, c20); _mm256_store_ps(ct + 40, c21);
                    _mm256_store_ps(ct + 48, c30); _mm256_store_ps(ct + 56, c31);
                    _mm256_store_ps(ct + 64, c40); _mm256_store_ps(ct + 72, c41);
                    _mm256_store_ps(ct + 80, c50); _mm256_store_ps(ct + 88, c51);
                }
            }
            for (int pi = 0; pi < np; pi++) {
                int b0 = (p0 + pi) * 6;
                int bn = nb - b0 < 6 ? nb - b0 : 6;
                const float *ct = c_tile[pi];
                if (nr == 16) {
                    for (int bi = 0; bi < bn; bi++) {
                        float *od = out + (size_t)(b0 + bi) * ldo + r;
                        _mm256_storeu_ps(od + 0, _mm256_load_ps(ct + bi * 16 + 0));
                        _mm256_storeu_ps(od + 8, _mm256_load_ps(ct + bi * 16 + 8));
                    }
                } else {
                    for (int bi = 0; bi < bn; bi++)
                        memcpy(out + (size_t)(b0 + bi) * ldo + r, ct + bi * 16, (size_t)nr * sizeof(float));
                }
            }
        }
    }
}
#endif

static inline void q4e_k_mat_bf16(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                                  float *out, int ldo, int nb, int i0, int i1) {
    if (nb <= 0 || k <= 0 || i0 >= i1) return;
#if defined(__AVX512BF16__) && defined(__AVX512F__)
    // L2-tiled AVX-512 BF16 GEMM:
    // - nb == 1: 8-row GEMV stream with software prefetch (saturates DRAM bandwidth)
    // - nb >= 6: TB=32 (k<=4096) / TB=16 (k>4096) L2-resident BF16 X tile + 4x6 (24 ZMM) microkernel (+50% weight reuse!)
    if (nb == 1) {
        uint16_t xbf_s[16384] __attribute__((aligned(64)));
        uint16_t *xbf_h = (k > 16384) ? (uint16_t *)aligned_alloc(64, (size_t)k * sizeof(uint16_t)) : NULL;
        uint16_t *xb0 = xbf_h ? xbf_h : xbf_s;
        for (int c = 0; c < k; c += 32) {
            __m512 v0 = _mm512_loadu_ps(x + c);
            __m512 v1 = _mm512_loadu_ps(x + c + 16);
            _mm512_store_si512((void *)(xb0 + c), (__m512i)_mm512_cvtne2ps_pbh(v1, v0));
        }
        int r = i0;
        for (; r + 8 <= i1; r += 8) {
            const uint16_t *w0 = (const uint16_t *)(wb + (size_t)(r + 0) * rb);
            const uint16_t *w1 = (const uint16_t *)(wb + (size_t)(r + 1) * rb);
            const uint16_t *w2 = (const uint16_t *)(wb + (size_t)(r + 2) * rb);
            const uint16_t *w3 = (const uint16_t *)(wb + (size_t)(r + 3) * rb);
            const uint16_t *w4 = (const uint16_t *)(wb + (size_t)(r + 4) * rb);
            const uint16_t *w5 = (const uint16_t *)(wb + (size_t)(r + 5) * rb);
            const uint16_t *w6 = (const uint16_t *)(wb + (size_t)(r + 6) * rb);
            const uint16_t *w7 = (const uint16_t *)(wb + (size_t)(r + 7) * rb);
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            __m512 a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps(), a6 = _mm512_setzero_ps(), a7 = _mm512_setzero_ps();
            for (int c = 0; c < k; c += 32) {
                __m512bh x0 = (__m512bh)_mm512_load_si512((const void *)(xb0 + c));
                a0 = _mm512_dpbf16_ps(a0, (__m512bh)_mm512_loadu_si512((const void *)(w0 + c)), x0);
                a1 = _mm512_dpbf16_ps(a1, (__m512bh)_mm512_loadu_si512((const void *)(w1 + c)), x0);
                a2 = _mm512_dpbf16_ps(a2, (__m512bh)_mm512_loadu_si512((const void *)(w2 + c)), x0);
                a3 = _mm512_dpbf16_ps(a3, (__m512bh)_mm512_loadu_si512((const void *)(w3 + c)), x0);
                a4 = _mm512_dpbf16_ps(a4, (__m512bh)_mm512_loadu_si512((const void *)(w4 + c)), x0);
                a5 = _mm512_dpbf16_ps(a5, (__m512bh)_mm512_loadu_si512((const void *)(w5 + c)), x0);
                a6 = _mm512_dpbf16_ps(a6, (__m512bh)_mm512_loadu_si512((const void *)(w6 + c)), x0);
                a7 = _mm512_dpbf16_ps(a7, (__m512bh)_mm512_loadu_si512((const void *)(w7 + c)), x0);
            }
            out[r + 0] = _mm512_reduce_add_ps(a0); out[r + 1] = _mm512_reduce_add_ps(a1);
            out[r + 2] = _mm512_reduce_add_ps(a2); out[r + 3] = _mm512_reduce_add_ps(a3);
            out[r + 4] = _mm512_reduce_add_ps(a4); out[r + 5] = _mm512_reduce_add_ps(a5);
            out[r + 6] = _mm512_reduce_add_ps(a6); out[r + 7] = _mm512_reduce_add_ps(a7);
        }
        for (; r < i1; r++) {
            const uint16_t *wr = (const uint16_t *)(wb + (size_t)r * rb);
            __m512 a0 = _mm512_setzero_ps();
            for (int c = 0; c < k; c += 32)
                a0 = _mm512_dpbf16_ps(a0, (__m512bh)_mm512_loadu_si512((const void *)(wr + c)),
                                      (__m512bh)_mm512_load_si512((const void *)(xb0 + c)));
            out[r] = _mm512_reduce_add_ps(a0);
        }
        free(xbf_h);
        return;
    }
    const int TB = (nb >= 6) ? (k <= 4096 ? 32 : 16) : nb;
    uint16_t xbf_s[32 * 4096] __attribute__((aligned(64)));
    uint16_t *xbf_h = ((size_t)TB * k > 32u * 4096u) ? (uint16_t *)aligned_alloc(64, (size_t)TB * k * sizeof(uint16_t)) : NULL;
    uint16_t *xbf = xbf_h ? xbf_h : xbf_s;
    for (int b0 = 0; b0 < nb; b0 += TB) {
        int bn = nb - b0 < TB ? nb - b0 : TB;
        for (int t = 0; t < bn; t++) {
            uint16_t *xt = xbf + (size_t)t * k;
            const float *xs = x + (size_t)(b0 + t) * ldx;
            for (int c = 0; c < k; c += 32) {
                __m512 v0 = _mm512_loadu_ps(xs + c);
                __m512 v1 = _mm512_loadu_ps(xs + c + 16);
                __m512bh bh = _mm512_cvtne2ps_pbh(v1, v0);
                _mm512_store_si512((void *)(xt + c), (__m512i)bh);
            }
        }
        int r = i0;
        for (; r + 4 <= i1; r += 4) {
            const uint16_t *w0 = (const uint16_t *)(wb + (size_t)(r + 0) * rb);
            const uint16_t *w1 = (const uint16_t *)(wb + (size_t)(r + 1) * rb);
            const uint16_t *w2 = (const uint16_t *)(wb + (size_t)(r + 2) * rb);
            const uint16_t *w3 = (const uint16_t *)(wb + (size_t)(r + 3) * rb);
            int bt = 0;
            for (; bt + 6 <= bn; bt += 6) {
                const uint16_t *xb0 = xbf + (size_t)(bt + 0) * k;
                const uint16_t *xb1 = xbf + (size_t)(bt + 1) * k;
                const uint16_t *xb2 = xbf + (size_t)(bt + 2) * k;
                const uint16_t *xb3 = xbf + (size_t)(bt + 3) * k;
                const uint16_t *xb4 = xbf + (size_t)(bt + 4) * k;
                const uint16_t *xb5 = xbf + (size_t)(bt + 5) * k;
                __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps();
                __m512 a03 = _mm512_setzero_ps(), a04 = _mm512_setzero_ps(), a05 = _mm512_setzero_ps();
                __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps();
                __m512 a13 = _mm512_setzero_ps(), a14 = _mm512_setzero_ps(), a15 = _mm512_setzero_ps();
                __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps(), a22 = _mm512_setzero_ps();
                __m512 a23 = _mm512_setzero_ps(), a24 = _mm512_setzero_ps(), a25 = _mm512_setzero_ps();
                __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps(), a32 = _mm512_setzero_ps();
                __m512 a33 = _mm512_setzero_ps(), a34 = _mm512_setzero_ps(), a35 = _mm512_setzero_ps();
                for (int c = 0; c < k; c += 32) {
                    __m512bh x0 = (__m512bh)_mm512_load_si512((const void *)(xb0 + c));
                    __m512bh x1 = (__m512bh)_mm512_load_si512((const void *)(xb1 + c));
                    __m512bh x2 = (__m512bh)_mm512_load_si512((const void *)(xb2 + c));
                    __m512bh x3 = (__m512bh)_mm512_load_si512((const void *)(xb3 + c));
                    __m512bh x4 = (__m512bh)_mm512_load_si512((const void *)(xb4 + c));
                    __m512bh x5 = (__m512bh)_mm512_load_si512((const void *)(xb5 + c));
                    __m512bh v0 = (__m512bh)_mm512_loadu_si512((const void *)(w0 + c));
                    a00 = _mm512_dpbf16_ps(a00, v0, x0); a01 = _mm512_dpbf16_ps(a01, v0, x1);
                    a02 = _mm512_dpbf16_ps(a02, v0, x2); a03 = _mm512_dpbf16_ps(a03, v0, x3);
                    a04 = _mm512_dpbf16_ps(a04, v0, x4); a05 = _mm512_dpbf16_ps(a05, v0, x5);
                    __m512bh v1 = (__m512bh)_mm512_loadu_si512((const void *)(w1 + c));
                    a10 = _mm512_dpbf16_ps(a10, v1, x0); a11 = _mm512_dpbf16_ps(a11, v1, x1);
                    a12 = _mm512_dpbf16_ps(a12, v1, x2); a13 = _mm512_dpbf16_ps(a13, v1, x3);
                    a14 = _mm512_dpbf16_ps(a14, v1, x4); a15 = _mm512_dpbf16_ps(a15, v1, x5);
                    __m512bh v2 = (__m512bh)_mm512_loadu_si512((const void *)(w2 + c));
                    a20 = _mm512_dpbf16_ps(a20, v2, x0); a21 = _mm512_dpbf16_ps(a21, v2, x1);
                    a22 = _mm512_dpbf16_ps(a22, v2, x2); a23 = _mm512_dpbf16_ps(a23, v2, x3);
                    a24 = _mm512_dpbf16_ps(a24, v2, x4); a25 = _mm512_dpbf16_ps(a25, v2, x5);
                    __m512bh v3 = (__m512bh)_mm512_loadu_si512((const void *)(w3 + c));
                    a30 = _mm512_dpbf16_ps(a30, v3, x0); a31 = _mm512_dpbf16_ps(a31, v3, x1);
                    a32 = _mm512_dpbf16_ps(a32, v3, x2); a33 = _mm512_dpbf16_ps(a33, v3, x3);
                    a34 = _mm512_dpbf16_ps(a34, v3, x4); a35 = _mm512_dpbf16_ps(a35, v3, x5);
                }
                int bb = b0 + bt;
                out[(size_t)(bb + 0) * ldo + r + 0] = _mm512_reduce_add_ps(a00);
                out[(size_t)(bb + 1) * ldo + r + 0] = _mm512_reduce_add_ps(a01);
                out[(size_t)(bb + 2) * ldo + r + 0] = _mm512_reduce_add_ps(a02);
                out[(size_t)(bb + 3) * ldo + r + 0] = _mm512_reduce_add_ps(a03);
                out[(size_t)(bb + 4) * ldo + r + 0] = _mm512_reduce_add_ps(a04);
                out[(size_t)(bb + 5) * ldo + r + 0] = _mm512_reduce_add_ps(a05);
                out[(size_t)(bb + 0) * ldo + r + 1] = _mm512_reduce_add_ps(a10);
                out[(size_t)(bb + 1) * ldo + r + 1] = _mm512_reduce_add_ps(a11);
                out[(size_t)(bb + 2) * ldo + r + 1] = _mm512_reduce_add_ps(a12);
                out[(size_t)(bb + 3) * ldo + r + 1] = _mm512_reduce_add_ps(a13);
                out[(size_t)(bb + 4) * ldo + r + 1] = _mm512_reduce_add_ps(a14);
                out[(size_t)(bb + 5) * ldo + r + 1] = _mm512_reduce_add_ps(a15);
                out[(size_t)(bb + 0) * ldo + r + 2] = _mm512_reduce_add_ps(a20);
                out[(size_t)(bb + 1) * ldo + r + 2] = _mm512_reduce_add_ps(a21);
                out[(size_t)(bb + 2) * ldo + r + 2] = _mm512_reduce_add_ps(a22);
                out[(size_t)(bb + 3) * ldo + r + 2] = _mm512_reduce_add_ps(a23);
                out[(size_t)(bb + 4) * ldo + r + 2] = _mm512_reduce_add_ps(a24);
                out[(size_t)(bb + 5) * ldo + r + 2] = _mm512_reduce_add_ps(a25);
                out[(size_t)(bb + 0) * ldo + r + 3] = _mm512_reduce_add_ps(a30);
                out[(size_t)(bb + 1) * ldo + r + 3] = _mm512_reduce_add_ps(a31);
                out[(size_t)(bb + 2) * ldo + r + 3] = _mm512_reduce_add_ps(a32);
                out[(size_t)(bb + 3) * ldo + r + 3] = _mm512_reduce_add_ps(a33);
                out[(size_t)(bb + 4) * ldo + r + 3] = _mm512_reduce_add_ps(a34);
                out[(size_t)(bb + 5) * ldo + r + 3] = _mm512_reduce_add_ps(a35);
            }
            for (; bt + 4 <= bn; bt += 4) {
                const uint16_t *xb0 = xbf + (size_t)(bt + 0) * k;
                const uint16_t *xb1 = xbf + (size_t)(bt + 1) * k;
                const uint16_t *xb2 = xbf + (size_t)(bt + 2) * k;
                const uint16_t *xb3 = xbf + (size_t)(bt + 3) * k;
                __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
                __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
                __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps(), a22 = _mm512_setzero_ps(), a23 = _mm512_setzero_ps();
                __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps(), a32 = _mm512_setzero_ps(), a33 = _mm512_setzero_ps();
                for (int c = 0; c < k; c += 32) {
                    __m512bh x0 = (__m512bh)_mm512_load_si512((const void *)(xb0 + c));
                    __m512bh x1 = (__m512bh)_mm512_load_si512((const void *)(xb1 + c));
                    __m512bh x2 = (__m512bh)_mm512_load_si512((const void *)(xb2 + c));
                    __m512bh x3 = (__m512bh)_mm512_load_si512((const void *)(xb3 + c));
                    __m512bh v0 = (__m512bh)_mm512_loadu_si512((const void *)(w0 + c));
                    a00 = _mm512_dpbf16_ps(a00, v0, x0); a01 = _mm512_dpbf16_ps(a01, v0, x1);
                    a02 = _mm512_dpbf16_ps(a02, v0, x2); a03 = _mm512_dpbf16_ps(a03, v0, x3);
                    __m512bh v1 = (__m512bh)_mm512_loadu_si512((const void *)(w1 + c));
                    a10 = _mm512_dpbf16_ps(a10, v1, x0); a11 = _mm512_dpbf16_ps(a11, v1, x1);
                    a12 = _mm512_dpbf16_ps(a12, v1, x2); a13 = _mm512_dpbf16_ps(a13, v1, x3);
                    __m512bh v2 = (__m512bh)_mm512_loadu_si512((const void *)(w2 + c));
                    a20 = _mm512_dpbf16_ps(a20, v2, x0); a21 = _mm512_dpbf16_ps(a21, v2, x1);
                    a22 = _mm512_dpbf16_ps(a22, v2, x2); a23 = _mm512_dpbf16_ps(a23, v2, x3);
                    __m512bh v3 = (__m512bh)_mm512_loadu_si512((const void *)(w3 + c));
                    a30 = _mm512_dpbf16_ps(a30, v3, x0); a31 = _mm512_dpbf16_ps(a31, v3, x1);
                    a32 = _mm512_dpbf16_ps(a32, v3, x2); a33 = _mm512_dpbf16_ps(a33, v3, x3);
                }
                int bb = b0 + bt;
                out[(size_t)(bb + 0) * ldo + r + 0] = _mm512_reduce_add_ps(a00);
                out[(size_t)(bb + 1) * ldo + r + 0] = _mm512_reduce_add_ps(a01);
                out[(size_t)(bb + 2) * ldo + r + 0] = _mm512_reduce_add_ps(a02);
                out[(size_t)(bb + 3) * ldo + r + 0] = _mm512_reduce_add_ps(a03);
                out[(size_t)(bb + 0) * ldo + r + 1] = _mm512_reduce_add_ps(a10);
                out[(size_t)(bb + 1) * ldo + r + 1] = _mm512_reduce_add_ps(a11);
                out[(size_t)(bb + 2) * ldo + r + 1] = _mm512_reduce_add_ps(a12);
                out[(size_t)(bb + 3) * ldo + r + 1] = _mm512_reduce_add_ps(a13);
                out[(size_t)(bb + 0) * ldo + r + 2] = _mm512_reduce_add_ps(a20);
                out[(size_t)(bb + 1) * ldo + r + 2] = _mm512_reduce_add_ps(a21);
                out[(size_t)(bb + 2) * ldo + r + 2] = _mm512_reduce_add_ps(a22);
                out[(size_t)(bb + 3) * ldo + r + 2] = _mm512_reduce_add_ps(a23);
                out[(size_t)(bb + 0) * ldo + r + 3] = _mm512_reduce_add_ps(a30);
                out[(size_t)(bb + 1) * ldo + r + 3] = _mm512_reduce_add_ps(a31);
                out[(size_t)(bb + 2) * ldo + r + 3] = _mm512_reduce_add_ps(a32);
                out[(size_t)(bb + 3) * ldo + r + 3] = _mm512_reduce_add_ps(a33);
            }
            for (; bt < bn; bt++) {
                const uint16_t *xb0 = xbf + (size_t)bt * k;
                __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
                __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
                for (int c = 0; c < k; c += 32) {
                    __m512bh x0 = (__m512bh)_mm512_load_si512((const void *)(xb0 + c));
                    a0 = _mm512_dpbf16_ps(a0, (__m512bh)_mm512_loadu_si512((const void *)(w0 + c)), x0);
                    a1 = _mm512_dpbf16_ps(a1, (__m512bh)_mm512_loadu_si512((const void *)(w1 + c)), x0);
                    a2 = _mm512_dpbf16_ps(a2, (__m512bh)_mm512_loadu_si512((const void *)(w2 + c)), x0);
                    a3 = _mm512_dpbf16_ps(a3, (__m512bh)_mm512_loadu_si512((const void *)(w3 + c)), x0);
                }
                int bb = b0 + bt;
                out[(size_t)bb * ldo + r + 0] = _mm512_reduce_add_ps(a0);
                out[(size_t)bb * ldo + r + 1] = _mm512_reduce_add_ps(a1);
                out[(size_t)bb * ldo + r + 2] = _mm512_reduce_add_ps(a2);
                out[(size_t)bb * ldo + r + 3] = _mm512_reduce_add_ps(a3);
            }
        }
        for (; r < i1; r++) {
            const uint16_t *wr = (const uint16_t *)(wb + (size_t)r * rb);
            int bt = 0;
            for (; bt + 4 <= bn; bt += 4) {
                const uint16_t *xb0 = xbf + (size_t)(bt + 0) * k;
                const uint16_t *xb1 = xbf + (size_t)(bt + 1) * k;
                const uint16_t *xb2 = xbf + (size_t)(bt + 2) * k;
                const uint16_t *xb3 = xbf + (size_t)(bt + 3) * k;
                __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
                for (int c = 0; c < k; c += 32) {
                    __m512bh v = (__m512bh)_mm512_loadu_si512((const void *)(wr + c));
                    a0 = _mm512_dpbf16_ps(a0, v, (__m512bh)_mm512_load_si512((const void *)(xb0 + c)));
                    a1 = _mm512_dpbf16_ps(a1, v, (__m512bh)_mm512_load_si512((const void *)(xb1 + c)));
                    a2 = _mm512_dpbf16_ps(a2, v, (__m512bh)_mm512_load_si512((const void *)(xb2 + c)));
                    a3 = _mm512_dpbf16_ps(a3, v, (__m512bh)_mm512_load_si512((const void *)(xb3 + c)));
                }
                int bb = b0 + bt;
                out[(size_t)(bb + 0) * ldo + r] = _mm512_reduce_add_ps(a0);
                out[(size_t)(bb + 1) * ldo + r] = _mm512_reduce_add_ps(a1);
                out[(size_t)(bb + 2) * ldo + r] = _mm512_reduce_add_ps(a2);
                out[(size_t)(bb + 3) * ldo + r] = _mm512_reduce_add_ps(a3);
            }
            for (; bt < bn; bt++) {
                const uint16_t *xb0 = xbf + (size_t)bt * k;
                __m512 a0 = _mm512_setzero_ps();
                for (int c = 0; c < k; c += 32)
                    a0 = _mm512_dpbf16_ps(a0, (__m512bh)_mm512_loadu_si512((const void *)(wr + c)),
                                          (__m512bh)_mm512_load_si512((const void *)(xb0 + c)));
                out[(size_t)(b0 + bt) * ldo + r] = _mm512_reduce_add_ps(a0);
            }
        }
    }
    free(xbf_h);
#elif defined(__AVX512F__)
    // L2-tiled 4x4 AVX-512F BF16 GEMM (Ice Lake / Cascade Lake / v4-vnni without AVX512_BF16)
    const int TB = (nb >= 8) ? 32 : nb;
    for (int b0 = 0; b0 < nb; b0 += TB) {
        int bn = nb - b0 < TB ? nb - b0 : TB;
        int r = i0;
        for (; r + 4 <= i1; r += 4) {
            const uint16_t *w0 = (const uint16_t *)(wb + (size_t)(r + 0) * rb);
            const uint16_t *w1 = (const uint16_t *)(wb + (size_t)(r + 1) * rb);
            const uint16_t *w2 = (const uint16_t *)(wb + (size_t)(r + 2) * rb);
            const uint16_t *w3 = (const uint16_t *)(wb + (size_t)(r + 3) * rb);
            int bt = 0;
            for (; bt + 4 <= bn; bt += 4) {
                const float *x0 = x + (size_t)(b0 + bt + 0) * ldx;
                const float *x1 = x + (size_t)(b0 + bt + 1) * ldx;
                const float *x2 = x + (size_t)(b0 + bt + 2) * ldx;
                const float *x3 = x + (size_t)(b0 + bt + 3) * ldx;
                __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
                __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
                __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps(), a22 = _mm512_setzero_ps(), a23 = _mm512_setzero_ps();
                __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps(), a32 = _mm512_setzero_ps(), a33 = _mm512_setzero_ps();
                for (int c = 0; c < k; c += 16) {
                    __m512 xv0 = _mm512_loadu_ps(x0 + c), xv1 = _mm512_loadu_ps(x1 + c);
                    __m512 xv2 = _mm512_loadu_ps(x2 + c), xv3 = _mm512_loadu_ps(x3 + c);
                    __m512 v0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(w0 + c))), 16));
                    a00 = _mm512_fmadd_ps(v0, xv0, a00); a01 = _mm512_fmadd_ps(v0, xv1, a01);
                    a02 = _mm512_fmadd_ps(v0, xv2, a02); a03 = _mm512_fmadd_ps(v0, xv3, a03);
                    __m512 v1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(w1 + c))), 16));
                    a10 = _mm512_fmadd_ps(v1, xv0, a10); a11 = _mm512_fmadd_ps(v1, xv1, a11);
                    a12 = _mm512_fmadd_ps(v1, xv2, a12); a13 = _mm512_fmadd_ps(v1, xv3, a13);
                    __m512 v2 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(w2 + c))), 16));
                    a20 = _mm512_fmadd_ps(v2, xv0, a20); a21 = _mm512_fmadd_ps(v2, xv1, a21);
                    a22 = _mm512_fmadd_ps(v2, xv2, a22); a23 = _mm512_fmadd_ps(v2, xv3, a23);
                    __m512 v3 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(w3 + c))), 16));
                    a30 = _mm512_fmadd_ps(v3, xv0, a30); a31 = _mm512_fmadd_ps(v3, xv1, a31);
                    a32 = _mm512_fmadd_ps(v3, xv2, a32); a33 = _mm512_fmadd_ps(v3, xv3, a33);
                }
                int bb = b0 + bt;
                out[(size_t)(bb + 0) * ldo + r + 0] = _mm512_reduce_add_ps(a00); out[(size_t)(bb + 1) * ldo + r + 0] = _mm512_reduce_add_ps(a01);
                out[(size_t)(bb + 2) * ldo + r + 0] = _mm512_reduce_add_ps(a02); out[(size_t)(bb + 3) * ldo + r + 0] = _mm512_reduce_add_ps(a03);
                out[(size_t)(bb + 0) * ldo + r + 1] = _mm512_reduce_add_ps(a10); out[(size_t)(bb + 1) * ldo + r + 1] = _mm512_reduce_add_ps(a11);
                out[(size_t)(bb + 2) * ldo + r + 1] = _mm512_reduce_add_ps(a12); out[(size_t)(bb + 3) * ldo + r + 1] = _mm512_reduce_add_ps(a13);
                out[(size_t)(bb + 0) * ldo + r + 2] = _mm512_reduce_add_ps(a20); out[(size_t)(bb + 1) * ldo + r + 2] = _mm512_reduce_add_ps(a21);
                out[(size_t)(bb + 2) * ldo + r + 2] = _mm512_reduce_add_ps(a22); out[(size_t)(bb + 3) * ldo + r + 2] = _mm512_reduce_add_ps(a23);
                out[(size_t)(bb + 0) * ldo + r + 3] = _mm512_reduce_add_ps(a30); out[(size_t)(bb + 1) * ldo + r + 3] = _mm512_reduce_add_ps(a31);
                out[(size_t)(bb + 2) * ldo + r + 3] = _mm512_reduce_add_ps(a32); out[(size_t)(bb + 3) * ldo + r + 3] = _mm512_reduce_add_ps(a33);
            }
            for (; bt < bn; bt++) {
                const float *xb = x + (size_t)(b0 + bt) * ldx;
                __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
                for (int c = 0; c < k; c += 16) {
                    __m512 xv = _mm512_loadu_ps(xb + c);
                    a0 = _mm512_fmadd_ps(_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(w0 + c))), 16)), xv, a0);
                    a1 = _mm512_fmadd_ps(_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(w1 + c))), 16)), xv, a1);
                    a2 = _mm512_fmadd_ps(_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(w2 + c))), 16)), xv, a2);
                    a3 = _mm512_fmadd_ps(_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(w3 + c))), 16)), xv, a3);
                }
                int bb = b0 + bt;
                out[(size_t)bb * ldo + r + 0] = _mm512_reduce_add_ps(a0);
                out[(size_t)bb * ldo + r + 1] = _mm512_reduce_add_ps(a1);
                out[(size_t)bb * ldo + r + 2] = _mm512_reduce_add_ps(a2);
                out[(size_t)bb * ldo + r + 3] = _mm512_reduce_add_ps(a3);
            }
        }
        for (; r < i1; r++) {
            const uint16_t *wh = (const uint16_t *)(wb + (size_t)r * rb);
            int bt = 0;
            for (; bt + 4 <= bn; bt += 4) {
                const float *x0 = x + (size_t)(b0 + bt + 0) * ldx;
                const float *x1 = x + (size_t)(b0 + bt + 1) * ldx;
                const float *x2 = x + (size_t)(b0 + bt + 2) * ldx;
                const float *x3 = x + (size_t)(b0 + bt + 3) * ldx;
                __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
                for (int c = 0; c < k; c += 16) {
                    __m512 wv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(wh + c))), 16));
                    a0 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x0 + c), a0);
                    a1 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x1 + c), a1);
                    a2 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x2 + c), a2);
                    a3 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x3 + c), a3);
                }
                int bb = b0 + bt;
                out[(size_t)(bb + 0) * ldo + r] = _mm512_reduce_add_ps(a0);
                out[(size_t)(bb + 1) * ldo + r] = _mm512_reduce_add_ps(a1);
                out[(size_t)(bb + 2) * ldo + r] = _mm512_reduce_add_ps(a2);
                out[(size_t)(bb + 3) * ldo + r] = _mm512_reduce_add_ps(a3);
            }
            for (; bt < bn; bt++) {
                const float *xb = x + (size_t)(b0 + bt) * ldx;
                __m512 a0 = _mm512_setzero_ps();
                for (int c = 0; c < k; c += 16) {
                    __m512 wv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(wh + c))), 16));
                    a0 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(xb + c), a0);
                }
                out[(size_t)(b0 + bt) * ldo + r] = _mm512_reduce_add_ps(a0);
            }
        }
    }
#else
    // AVX2+FMA BLIS 6x16 outer-product GEMM for nb >= 16 (shared by BF16 and F32):
    // - MC=64 (4 x 16-row panels = 64 KB in L2, 16 KB/panel in L1D), NC=48 (8 x 6-token panels = 48 KB in L2,
    //   6 KB/panel in L1D), KC=256.
    // - Inner 6x16 loop: 2 vmovaps (W) + 6 vbroadcastss (X, cannot fold on AVX2) + 12 reg-reg vfmadd231ps
    //   = 15 YMMs (0 spills), 8 loads / 12 FMAs = 100% Zen 2 FMA peak, 0 horizontal sums, 0 4K-aliasing!
    if (nb >= 16) {
        q4e_k_blis_6x16_avx2(1, wb, rb, k, x, ldx, out, ldo, nb, i0, i1);
        return;
    }
    int b = 0;
    for (; b + 4 <= nb; b += 4) {
        const float *x0 = x + (size_t)b * ldx, *x1 = x0 + ldx, *x2 = x1 + ldx, *x3 = x2 + ldx;
        int r = i0;
        for (; r + 2 <= i1; r += 2) {
            const uint16_t *w0 = (const uint16_t *)(wb + (size_t)(r + 0) * rb);
            const uint16_t *w1 = (const uint16_t *)(wb + (size_t)(r + 1) * rb);
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
            for (int c = 0; c < k; c += 8) {
                __m256 v0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w0 + c))), 16));
                __m256 v1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w1 + c))), 16));
                __m256 xv;
                xv = _mm256_loadu_ps(x0 + c); a00 = _mm256_fmadd_ps(v0, xv, a00); a10 = _mm256_fmadd_ps(v1, xv, a10);
                xv = _mm256_loadu_ps(x1 + c); a01 = _mm256_fmadd_ps(v0, xv, a01); a11 = _mm256_fmadd_ps(v1, xv, a11);
                xv = _mm256_loadu_ps(x2 + c); a02 = _mm256_fmadd_ps(v0, xv, a02); a12 = _mm256_fmadd_ps(v1, xv, a12);
                xv = _mm256_loadu_ps(x3 + c); a03 = _mm256_fmadd_ps(v0, xv, a03); a13 = _mm256_fmadd_ps(v1, xv, a13);
            }
            out[(size_t)(b + 0) * ldo + r + 0] = q4e_hsum8_f32(a00); out[(size_t)(b + 0) * ldo + r + 1] = q4e_hsum8_f32(a10);
            out[(size_t)(b + 1) * ldo + r + 0] = q4e_hsum8_f32(a01); out[(size_t)(b + 1) * ldo + r + 1] = q4e_hsum8_f32(a11);
            out[(size_t)(b + 2) * ldo + r + 0] = q4e_hsum8_f32(a02); out[(size_t)(b + 2) * ldo + r + 1] = q4e_hsum8_f32(a12);
            out[(size_t)(b + 3) * ldo + r + 0] = q4e_hsum8_f32(a03); out[(size_t)(b + 3) * ldo + r + 1] = q4e_hsum8_f32(a13);
        }
        for (; r < i1; r++) {
            const uint16_t *wh = (const uint16_t *)(wb + (size_t)r * rb);
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (int c = 0; c < k; c += 8) {
                __m256 wv = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(wh + c))), 16));
                a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x0 + c), a0);
                a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x1 + c), a1);
                a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x2 + c), a2);
                a3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x3 + c), a3);
            }
            out[(size_t)(b + 0) * ldo + r] = q4e_hsum8_f32(a0);
            out[(size_t)(b + 1) * ldo + r] = q4e_hsum8_f32(a1);
            out[(size_t)(b + 2) * ldo + r] = q4e_hsum8_f32(a2);
            out[(size_t)(b + 3) * ldo + r] = q4e_hsum8_f32(a3);
        }
    }
    for (; b < nb; b++) {
        const float *xb = x + (size_t)b * ldx;
        int r = i0;
        for (; r + 4 <= i1; r += 4) {
            const uint16_t *w0 = (const uint16_t *)(wb + (size_t)(r + 0) * rb);
            const uint16_t *w1 = (const uint16_t *)(wb + (size_t)(r + 1) * rb);
            const uint16_t *w2 = (const uint16_t *)(wb + (size_t)(r + 2) * rb);
            const uint16_t *w3 = (const uint16_t *)(wb + (size_t)(r + 3) * rb);
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (int c = 0; c < k; c += 8) {
                __m256 xv = _mm256_loadu_ps(xb + c);
                a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w0 + c))), 16)), xv, a0);
                a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w1 + c))), 16)), xv, a1);
                a2 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w2 + c))), 16)), xv, a2);
                a3 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w3 + c))), 16)), xv, a3);
            }
            out[(size_t)b * ldo + r + 0] = q4e_hsum8_f32(a0);
            out[(size_t)b * ldo + r + 1] = q4e_hsum8_f32(a1);
            out[(size_t)b * ldo + r + 2] = q4e_hsum8_f32(a2);
            out[(size_t)b * ldo + r + 3] = q4e_hsum8_f32(a3);
        }
        for (; r < i1; r++) {
            const uint16_t *wh = (const uint16_t *)(wb + (size_t)r * rb);
            __m256 a0 = _mm256_setzero_ps();
            for (int c = 0; c < k; c += 8) {
                __m256 wv = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(wh + c))), 16));
                a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(xb + c), a0);
            }
            out[(size_t)b * ldo + r] = q4e_hsum8_f32(a0);
        }
    }
#endif
}

static inline void q4e_k_mat_f32(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                                 float *out, int ldo, int nb, int i0, int i1) {
#if defined(__AVX512F__)
    int b = 0;
    for (; b + 4 <= nb; b += 4) {
        const float *x0 = x + (size_t)b * ldx, *x1 = x0 + ldx, *x2 = x1 + ldx, *x3 = x2 + ldx;
        int r = i0;
        for (; r + 4 <= i1; r += 4) {
            const float *w0 = (const float *)(wb + (size_t)(r + 0) * rb);
            const float *w1 = (const float *)(wb + (size_t)(r + 1) * rb);
            const float *w2 = (const float *)(wb + (size_t)(r + 2) * rb);
            const float *w3 = (const float *)(wb + (size_t)(r + 3) * rb);
            __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
            __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
            __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps(), a22 = _mm512_setzero_ps(), a23 = _mm512_setzero_ps();
            __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps(), a32 = _mm512_setzero_ps(), a33 = _mm512_setzero_ps();
            for (int c = 0; c < k; c += 16) {
                __m512 xv0 = _mm512_loadu_ps(x0 + c), xv1 = _mm512_loadu_ps(x1 + c);
                __m512 xv2 = _mm512_loadu_ps(x2 + c), xv3 = _mm512_loadu_ps(x3 + c);
                __m512 v0 = _mm512_loadu_ps(w0 + c);
                a00 = _mm512_fmadd_ps(v0, xv0, a00); a01 = _mm512_fmadd_ps(v0, xv1, a01);
                a02 = _mm512_fmadd_ps(v0, xv2, a02); a03 = _mm512_fmadd_ps(v0, xv3, a03);
                __m512 v1 = _mm512_loadu_ps(w1 + c);
                a10 = _mm512_fmadd_ps(v1, xv0, a10); a11 = _mm512_fmadd_ps(v1, xv1, a11);
                a12 = _mm512_fmadd_ps(v1, xv2, a12); a13 = _mm512_fmadd_ps(v1, xv3, a13);
                __m512 v2 = _mm512_loadu_ps(w2 + c);
                a20 = _mm512_fmadd_ps(v2, xv0, a20); a21 = _mm512_fmadd_ps(v2, xv1, a21);
                a22 = _mm512_fmadd_ps(v2, xv2, a22); a23 = _mm512_fmadd_ps(v2, xv3, a23);
                __m512 v3 = _mm512_loadu_ps(w3 + c);
                a30 = _mm512_fmadd_ps(v3, xv0, a30); a31 = _mm512_fmadd_ps(v3, xv1, a31);
                a32 = _mm512_fmadd_ps(v3, xv2, a32); a33 = _mm512_fmadd_ps(v3, xv3, a33);
            }
            out[(size_t)(b + 0) * ldo + r + 0] = _mm512_reduce_add_ps(a00); out[(size_t)(b + 1) * ldo + r + 0] = _mm512_reduce_add_ps(a01);
            out[(size_t)(b + 2) * ldo + r + 0] = _mm512_reduce_add_ps(a02); out[(size_t)(b + 3) * ldo + r + 0] = _mm512_reduce_add_ps(a03);
            out[(size_t)(b + 0) * ldo + r + 1] = _mm512_reduce_add_ps(a10); out[(size_t)(b + 1) * ldo + r + 1] = _mm512_reduce_add_ps(a11);
            out[(size_t)(b + 2) * ldo + r + 1] = _mm512_reduce_add_ps(a12); out[(size_t)(b + 3) * ldo + r + 1] = _mm512_reduce_add_ps(a13);
            out[(size_t)(b + 0) * ldo + r + 2] = _mm512_reduce_add_ps(a20); out[(size_t)(b + 1) * ldo + r + 2] = _mm512_reduce_add_ps(a21);
            out[(size_t)(b + 2) * ldo + r + 2] = _mm512_reduce_add_ps(a22); out[(size_t)(b + 3) * ldo + r + 2] = _mm512_reduce_add_ps(a23);
            out[(size_t)(b + 0) * ldo + r + 3] = _mm512_reduce_add_ps(a30); out[(size_t)(b + 1) * ldo + r + 3] = _mm512_reduce_add_ps(a31);
            out[(size_t)(b + 2) * ldo + r + 3] = _mm512_reduce_add_ps(a32); out[(size_t)(b + 3) * ldo + r + 3] = _mm512_reduce_add_ps(a33);
        }
        for (; r < i1; r++) {
            const float *wr = (const float *)(wb + (size_t)r * rb);
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            for (int c = 0; c < k; c += 16) {
                __m512 v = _mm512_loadu_ps(wr + c);
                a0 = _mm512_fmadd_ps(v, _mm512_loadu_ps(x0 + c), a0);
                a1 = _mm512_fmadd_ps(v, _mm512_loadu_ps(x1 + c), a1);
                a2 = _mm512_fmadd_ps(v, _mm512_loadu_ps(x2 + c), a2);
                a3 = _mm512_fmadd_ps(v, _mm512_loadu_ps(x3 + c), a3);
            }
            out[(size_t)(b + 0) * ldo + r] = _mm512_reduce_add_ps(a0); out[(size_t)(b + 1) * ldo + r] = _mm512_reduce_add_ps(a1);
            out[(size_t)(b + 2) * ldo + r] = _mm512_reduce_add_ps(a2); out[(size_t)(b + 3) * ldo + r] = _mm512_reduce_add_ps(a3);
        }
    }
    for (; b < nb; b++) {
        const float *xb = x + (size_t)b * ldx;
        int r = i0;
        for (; r + 4 <= i1; r += 4) {
            const float *w0 = (const float *)(wb + (size_t)(r + 0) * rb);
            const float *w1 = (const float *)(wb + (size_t)(r + 1) * rb);
            const float *w2 = (const float *)(wb + (size_t)(r + 2) * rb);
            const float *w3 = (const float *)(wb + (size_t)(r + 3) * rb);
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            for (int c = 0; c < k; c += 16) {
                __m512 xv = _mm512_loadu_ps(xb + c);
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w0 + c), xv, a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(w1 + c), xv, a1);
                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(w2 + c), xv, a2);
                a3 = _mm512_fmadd_ps(_mm512_loadu_ps(w3 + c), xv, a3);
            }
            out[(size_t)b * ldo + r + 0] = _mm512_reduce_add_ps(a0); out[(size_t)b * ldo + r + 1] = _mm512_reduce_add_ps(a1);
            out[(size_t)b * ldo + r + 2] = _mm512_reduce_add_ps(a2); out[(size_t)b * ldo + r + 3] = _mm512_reduce_add_ps(a3);
        }
        for (; r < i1; r++) {
            const float *wr = (const float *)(wb + (size_t)r * rb);
            __m512 a0 = _mm512_setzero_ps();
            for (int c = 0; c < k; c += 16) a0 = _mm512_fmadd_ps(_mm512_loadu_ps(wr + c), _mm512_loadu_ps(xb + c), a0);
            out[(size_t)b * ldo + r] = _mm512_reduce_add_ps(a0);
        }
    }
#else
    if (nb >= 16) {
        q4e_k_blis_6x16_avx2(0, wb, rb, k, x, ldx, out, ldo, nb, i0, i1);
        return;
    }
    int b = 0;
    for (; b + 4 <= nb; b += 4) {
        const float *x0 = x + (size_t)b * ldx, *x1 = x0 + ldx, *x2 = x1 + ldx, *x3 = x2 + ldx;
        int r = i0;
        for (; r + 2 <= i1; r += 2) {
            const float *w0 = (const float *)(wb + (size_t)(r + 0) * rb);
            const float *w1 = (const float *)(wb + (size_t)(r + 1) * rb);
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
            for (int c = 0; c < k; c += 8) {
                __m256 v0 = _mm256_loadu_ps(w0 + c), v1 = _mm256_loadu_ps(w1 + c);
                __m256 xv;
                xv = _mm256_loadu_ps(x0 + c); a00 = _mm256_fmadd_ps(v0, xv, a00); a10 = _mm256_fmadd_ps(v1, xv, a10);
                xv = _mm256_loadu_ps(x1 + c); a01 = _mm256_fmadd_ps(v0, xv, a01); a11 = _mm256_fmadd_ps(v1, xv, a11);
                xv = _mm256_loadu_ps(x2 + c); a02 = _mm256_fmadd_ps(v0, xv, a02); a12 = _mm256_fmadd_ps(v1, xv, a12);
                xv = _mm256_loadu_ps(x3 + c); a03 = _mm256_fmadd_ps(v0, xv, a03); a13 = _mm256_fmadd_ps(v1, xv, a13);
            }
            out[(size_t)(b + 0) * ldo + r + 0] = q4e_hsum8_f32(a00); out[(size_t)(b + 0) * ldo + r + 1] = q4e_hsum8_f32(a10);
            out[(size_t)(b + 1) * ldo + r + 0] = q4e_hsum8_f32(a01); out[(size_t)(b + 1) * ldo + r + 1] = q4e_hsum8_f32(a11);
            out[(size_t)(b + 2) * ldo + r + 0] = q4e_hsum8_f32(a02); out[(size_t)(b + 2) * ldo + r + 1] = q4e_hsum8_f32(a12);
            out[(size_t)(b + 3) * ldo + r + 0] = q4e_hsum8_f32(a03); out[(size_t)(b + 3) * ldo + r + 1] = q4e_hsum8_f32(a13);
        }
        for (; r < i1; r++) {
            const float *wr = (const float *)(wb + (size_t)r * rb);
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (int c = 0; c < k; c += 8) {
                __m256 v = _mm256_loadu_ps(wr + c);
                a0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(x0 + c), a0);
                a1 = _mm256_fmadd_ps(v, _mm256_loadu_ps(x1 + c), a1);
                a2 = _mm256_fmadd_ps(v, _mm256_loadu_ps(x2 + c), a2);
                a3 = _mm256_fmadd_ps(v, _mm256_loadu_ps(x3 + c), a3);
            }
            out[(size_t)(b + 0) * ldo + r] = q4e_hsum8_f32(a0); out[(size_t)(b + 1) * ldo + r] = q4e_hsum8_f32(a1);
            out[(size_t)(b + 2) * ldo + r] = q4e_hsum8_f32(a2); out[(size_t)(b + 3) * ldo + r] = q4e_hsum8_f32(a3);
        }
    }
    for (; b < nb; b++) {
        const float *xb = x + (size_t)b * ldx;
        int r = i0;
        for (; r + 4 <= i1; r += 4) {
            const float *w0 = (const float *)(wb + (size_t)(r + 0) * rb);
            const float *w1 = (const float *)(wb + (size_t)(r + 1) * rb);
            const float *w2 = (const float *)(wb + (size_t)(r + 2) * rb);
            const float *w3 = (const float *)(wb + (size_t)(r + 3) * rb);
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (int c = 0; c < k; c += 8) {
                __m256 xv = _mm256_loadu_ps(xb + c);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + c), xv, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + c), xv, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + c), xv, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + c), xv, a3);
            }
            out[(size_t)b * ldo + r + 0] = q4e_hsum8_f32(a0); out[(size_t)b * ldo + r + 1] = q4e_hsum8_f32(a1);
            out[(size_t)b * ldo + r + 2] = q4e_hsum8_f32(a2); out[(size_t)b * ldo + r + 3] = q4e_hsum8_f32(a3);
        }
        for (; r < i1; r++) {
            const float *wr = (const float *)(wb + (size_t)r * rb);
            __m256 a0 = _mm256_setzero_ps();
            for (int c = 0; c < k; c += 8) a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + c), _mm256_loadu_ps(xb + c), a0);
            out[(size_t)b * ldo + r] = q4e_hsum8_f32(a0);
        }
    }
#endif
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

static inline int q4e_k_dispatch(int type, const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                                 float *out, int ldo, int nb, int i0, int i1) {
    if (!q4e_vnni_enabled()) return 0;
    if (type == GGML_F32 && (k & 31) == 0) { q4e_k_mat_f32(wb, rb, k, x, ldx, out, ldo, nb, i0, i1); return 1; }
    if (type == GGML_F16 && (k & 15) == 0) { q4e_k_mat_f16(wb, rb, k, x, ldx, out, ldo, nb, i0, i1); return 1; }
    if (type == GGML_BF16 && (k & 31) == 0) { q4e_k_mat_bf16(wb, rb, k, x, ldx, out, ldo, nb, i0, i1); return 1; }
    if (k > Q4E_VNNI_MAXK) return 0;
    if (type == GGML_Q4T && (k & 63) == 0) { q4e_k_q4t(wb, k, x, ldx, out, ldo, nb, i0, i1); return 1; }
    if (type == GGML_Q3T && (k & 63) == 0) { q4e_k_q3t(wb, k, x, ldx, out, ldo, nb, i0, i1); return 1; }
    if ((k & 31) == 0) {
        if (type == GGML_Q8_0)   { q4e_k_q8_0(wb, rb, k, x, ldx, out, ldo, nb, i0, i1); return 1; }
        if (type == GGML_Q4_0)   { q4e_k_q4(0, wb, rb, k, x, ldx, out, ldo, nb, i0, i1); return 1; }
        if (type == GGML_Q4_1)   { q4e_k_q4(1, wb, rb, k, x, ldx, out, ldo, nb, i0, i1); return 1; }
        if (type == GGML_Q5_0)   { q4e_k_q5(0, wb, rb, k, x, ldx, out, ldo, nb, i0, i1); return 1; }
        if (type == GGML_Q5_1)   { q4e_k_q5(1, wb, rb, k, x, ldx, out, ldo, nb, i0, i1); return 1; }
        if (type == GGML_IQ4_NL) { q4e_k_iq4_nl(wb, rb, k, x, ldx, out, ldo, nb, i0, i1); return 1; }
        if (type == GGML_MXFP4)  { q4e_k_mxfp4(wb, rb, k, x, ldx, out, ldo, nb, i0, i1); return 1; }
    }
    if ((k & 255) == 0) {
        switch (type) {
        case GGML_Q6_K:    q4e_k_q6_k(wb, rb, k, x, ldx, out, ldo, nb, i0, i1); return 1;
        case GGML_Q5_K:    q4e_k_q5_k(wb, rb, k, x, ldx, out, ldo, nb, i0, i1); return 1;
        case GGML_Q4_K:    q4e_k_q4_k(wb, rb, k, x, ldx, out, ldo, nb, i0, i1); return 1;
        case GGML_Q3_K:    q4e_k_q3_k(wb, rb, k, x, ldx, out, ldo, nb, i0, i1); return 1;
        case GGML_Q2_K:    q4e_k_q2_k(wb, rb, k, x, ldx, out, ldo, nb, i0, i1); return 1;
        case GGML_IQ4_XS:  q4e_k_iq4_xs(wb, rb, k, x, ldx, out, ldo, nb, i0, i1); return 1;
        case GGML_IQ3_XXS: q4e_k_iq3_xxs(wb, rb, k, x, ldx, out, ldo, nb, i0, i1); return 1;
        case GGML_IQ3_S:   q4e_k_iq3_s(wb, rb, k, x, ldx, out, ldo, nb, i0, i1); return 1;
        case GGML_IQ2_XXS: q4e_k_iq2_xxs(wb, rb, k, x, ldx, out, ldo, nb, i0, i1); return 1;
        case GGML_IQ2_XS:  q4e_k_iq2_xs(wb, rb, k, x, ldx, out, ldo, nb, i0, i1); return 1;
        case GGML_IQ2_S:   q4e_k_iq2_s(wb, rb, k, x, ldx, out, ldo, nb, i0, i1); return 1;
        case GGML_IQ1_S:   q4e_k_iq1_s(wb, rb, k, x, ldx, out, ldo, nb, i0, i1); return 1;
        case GGML_IQ1_M:   q4e_k_iq1_m(wb, rb, k, x, ldx, out, ldo, nb, i0, i1); return 1;
        default: break;
        }
    }
    return 0;
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

#else
#define Q4E_QINV() ((void)0)
static inline int q4e_k_qx_mode(int type, int k) { (void)type; (void)k; return 0; }
static inline void q4e_k_prequant32(const float *x, int ldx, int k, int lo, int hi,
                                    int8_t *qx, int qx_stride, float *sx, int sx_stride,
                                    int32_t *sumx32, int s32_stride) {
    (void)x; (void)ldx; (void)k; (void)lo; (void)hi;
    (void)qx; (void)qx_stride; (void)sx; (void)sx_stride; (void)sumx32; (void)s32_stride;
}
static inline void q4e_k_prequant256(const float *x, int ldx, int k, int lo, int hi,
                                     int8_t *qx, int qx_stride, float *sx, int sx_stride,
                                     int32_t *sumx8, int s8_stride,
                                     int32_t *sumx16, int s16_stride,
                                     int32_t *sumx32, int s32_stride) {
    (void)x; (void)ldx; (void)k; (void)lo; (void)hi;
    (void)qx; (void)qx_stride; (void)sx; (void)sx_stride;
    (void)sumx8; (void)s8_stride; (void)sumx16; (void)s16_stride; (void)sumx32; (void)s32_stride;
}
static inline int q4e_k_dispatch_qx(int type, const uint8_t *wb, size_t rb, int k,
                                    const Q4eQxView *V, float *out, int ldo, int nb, int i0, int i1) {
    (void)type; (void)wb; (void)rb; (void)k; (void)V; (void)out; (void)ldo; (void)nb; (void)i0; (void)i1;
    return 0;
}
static inline int q4e_k_dispatch(int type, const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                                 float *out, int ldo, int nb, int i0, int i1) {
    (void)rb;
    if ((type == GGML_Q4T || type == GGML_Q3T) && (k & 63) == 0) {
        Q4tAct A;
        q4t_act_alloc(&A, nb, k);
        for (int t = 0; t < nb; t++)
            q4t_quant_row_scalar(x + (size_t)t * ldx, k,
                                 A.qx + (size_t)t * A.qx_stride,
                                 A.sx + (size_t)t * A.ng_stride,
                                 A.sumx32 + (size_t)t * A.ng_stride);
        if (type == GGML_Q4T)
            q4t_matmul_rows_i0i1(wb, k, A.qx, A.qx_stride, A.sx, A.ng_stride, A.sumx32,
                                 out, ldo, nb, i0, i1);
        else
            q3t_matmul_rows_i0i1(wb, k, A.qx, A.qx_stride, A.sx, A.ng_stride, A.sumx32,
                                 out, ldo, nb, i0, i1);
        q4t_act_free(&A);
        return 1;
    }
    return 0;
}
#endif

#endif // GWENEDEG_Q4E_KERN_H
