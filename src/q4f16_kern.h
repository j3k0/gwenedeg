/*
 * Native matmul kernels for standard-model GGML_Q4_0, GGML_Q4_1, and GGML_F16 weights.
 *
 * Weights stay in their compact on-disk representation inside TransformerWeights.packed
 * (1x file RAM: 18 B/32 for Q4_0, 20 B/32 for Q4_1, 2 B/elem for F16) and are dotted
 * directly against per-32 quantized activations (x->q, x->s).
 *
 * Arithmetic order is fixed across AVX-512 VNNI, AVX2(+F16C), scalar, decode (nb=1),
 * and prefill (nb>1), with fp-contract=off and no-associative-math so every build and
 * batch shape produces bit-identical results.
 */
#ifndef GWENEDEG_Q4F16_KERN_H
#define GWENEDEG_Q4F16_KERN_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#if !defined(GWENEDEG_GENERIC) && (defined(__AVX512F__) || defined(__AVX2__))
#include <immintrin.h>
#endif

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("no-associative-math", "fp-contract=off")
#define Q4F16_EXACT __attribute__((optimize("fp-contract=off", "no-associative-math")))
#else
#define Q4F16_EXACT
#endif

#if !defined(GWENEDEG_GENERIC) && defined(__AVX2__)
static inline int32_t q4f16_hsum8_i32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s4 = _mm_add_epi32(lo, hi);
    __m128i s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
    __m128i s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s1);
}

static inline void q4f16_dot_u4_s8(__m256i u32, const int8_t *xq, int32_t *out_dot, int32_t *out_xsum) {
    const __m256i ones = _mm256_set1_epi8(1);
    __m256i xv = _mm256_loadu_si256((const __m256i *)xq);
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    __m256i p  = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u32, xv);
    __m256i sx = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ones, xv);
#else
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i p  = _mm256_madd_epi16(_mm256_maddubs_epi16(u32, xv), ones16);
    __m256i sx = _mm256_madd_epi16(_mm256_maddubs_epi16(ones, xv), ones16);
#endif
    *out_dot  = q4f16_hsum8_i32(p);
    *out_xsum = q4f16_hsum8_i32(sx);
}

static inline __m256i q4f16_unpack_nibbles(const uint8_t *qs) {
    const __m128i m = _mm_set1_epi8(0x0f);
    __m128i q16 = _mm_loadu_si128((const __m128i *)qs);
    __m128i lo  = _mm_and_si128(q16, m);
    __m128i hi  = _mm_and_si128(_mm_srli_epi16(q16, 4), m);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}
#endif

// ---------------------------------------------------------------------------- Q4_0

static Q4F16_EXACT inline float q4f16_dot_q4_0_row(const uint8_t *row, const int8_t *xq, const float *xs, int k) { RQ_FP_EXACT
    int ng = k / 32;
    float val = 0.0f;
    for (int g = 0; g < ng; g++) {
        const uint8_t *blk = row + (size_t)g * 18;
        uint16_t hd;
        memcpy(&hd, blk, 2);
        float d = fp16_to_f32(hd);
        int32_t ival;
#if !defined(GWENEDEG_GENERIC) && defined(__AVX2__)
        int32_t dot_u, xsum;
        q4f16_dot_u4_s8(q4f16_unpack_nibbles(blk + 2), xq + (size_t)g * 32, &dot_u, &xsum);
        ival = dot_u - 8 * xsum;
#else
        const int8_t *xg = xq + (size_t)g * 32;
        int32_t s = 0;
        for (int j = 0; j < 16; j++) {
            uint8_t b = blk[2 + j];
            s += ((int32_t)(b & 0x0f) - 8) * (int32_t)xg[j];
            s += ((int32_t)(b >> 4)   - 8) * (int32_t)xg[16 + j];
        }
        ival = s;
#endif
        val = val + ((float)ival) * (d * xs[g]);
    }
    return val;
}

static Q4F16_EXACT inline void q4f16_q4_0_row_x4(const uint8_t *row, const int8_t *xq, const float *xs, int ldx, int k,
                                     float *o0, float *o1, float *o2, float *o3) { RQ_FP_EXACT
    int ng = k / 32, ldxs = ldx / 32;
    const int8_t *x0 = xq, *x1 = xq + ldx, *x2 = xq + (size_t)2 * ldx, *x3 = xq + (size_t)3 * ldx;
    const float *s0 = xs, *s1 = xs + ldxs, *s2 = xs + (size_t)2 * ldxs, *s3 = xs + (size_t)3 * ldxs;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    for (int g = 0; g < ng; g++) {
        const uint8_t *blk = row + (size_t)g * 18;
        uint16_t hd;
        memcpy(&hd, blk, 2);
        float d = fp16_to_f32(hd);
        int32_t i0, i1, i2, i3;
#if !defined(GWENEDEG_GENERIC) && defined(__AVX2__)
        __m256i u32 = q4f16_unpack_nibbles(blk + 2);
        int32_t d0, d1, d2, d3, sx0, sx1, sx2, sx3;
        q4f16_dot_u4_s8(u32, x0 + (size_t)g * 32, &d0, &sx0);
        q4f16_dot_u4_s8(u32, x1 + (size_t)g * 32, &d1, &sx1);
        q4f16_dot_u4_s8(u32, x2 + (size_t)g * 32, &d2, &sx2);
        q4f16_dot_u4_s8(u32, x3 + (size_t)g * 32, &d3, &sx3);
        i0 = d0 - 8 * sx0;
        i1 = d1 - 8 * sx1;
        i2 = d2 - 8 * sx2;
        i3 = d3 - 8 * sx3;
#else
        i0 = 0; i1 = 0; i2 = 0; i3 = 0;
        size_t off = (size_t)g * 32;
        for (int j = 0; j < 16; j++) {
            uint8_t b = blk[2 + j];
            int32_t ql = (int32_t)(b & 0x0f) - 8;
            int32_t qh = (int32_t)(b >> 4)   - 8;
            i0 += ql * (int32_t)x0[off + j] + qh * (int32_t)x0[off + 16 + j];
            i1 += ql * (int32_t)x1[off + j] + qh * (int32_t)x1[off + 16 + j];
            i2 += ql * (int32_t)x2[off + j] + qh * (int32_t)x2[off + 16 + j];
            i3 += ql * (int32_t)x3[off + j] + qh * (int32_t)x3[off + 16 + j];
        }
#endif
        v0 = v0 + ((float)i0) * (d * s0[g]);
        v1 = v1 + ((float)i1) * (d * s1[g]);
        v2 = v2 + ((float)i2) * (d * s2[g]);
        v3 = v3 + ((float)i3) * (d * s3[g]);
    }
    *o0 = v0; *o1 = v1; *o2 = v2; *o3 = v3;
}

// ---------------------------------------------------------------------------- Q4_1

static Q4F16_EXACT inline float q4f16_dot_q4_1_row(const uint8_t *row, const int8_t *xq, const float *xs, int k) { RQ_FP_EXACT
    int ng = k / 32;
    float val = 0.0f;
    for (int g = 0; g < ng; g++) {
        const uint8_t *blk = row + (size_t)g * 20;
        uint16_t hd, hm;
        memcpy(&hd, blk, 2);
        memcpy(&hm, blk + 2, 2);
        float d = fp16_to_f32(hd), m = fp16_to_f32(hm);
        int32_t dot_u, xsum;
#if !defined(GWENEDEG_GENERIC) && defined(__AVX2__)
        q4f16_dot_u4_s8(q4f16_unpack_nibbles(blk + 4), xq + (size_t)g * 32, &dot_u, &xsum);
#else
        const int8_t *xg = xq + (size_t)g * 32;
        dot_u = 0; xsum = 0;
        for (int j = 0; j < 16; j++) {
            uint8_t b = blk[4 + j];
            int32_t xl = (int32_t)xg[j], xh = (int32_t)xg[16 + j];
            dot_u += (int32_t)(b & 0x0f) * xl + (int32_t)(b >> 4) * xh;
            xsum  += xl + xh;
        }
#endif
        val = val + (((float)dot_u * d) + ((float)xsum * m)) * xs[g];
    }
    return val;
}

static Q4F16_EXACT inline void q4f16_q4_1_row_x4(const uint8_t *row, const int8_t *xq, const float *xs, int ldx, int k,
                                     float *o0, float *o1, float *o2, float *o3) { RQ_FP_EXACT
    int ng = k / 32, ldxs = ldx / 32;
    const int8_t *x0 = xq, *x1 = xq + ldx, *x2 = xq + (size_t)2 * ldx, *x3 = xq + (size_t)3 * ldx;
    const float *s0 = xs, *s1 = xs + ldxs, *s2 = xs + (size_t)2 * ldxs, *s3 = xs + (size_t)3 * ldxs;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    for (int g = 0; g < ng; g++) {
        const uint8_t *blk = row + (size_t)g * 20;
        uint16_t hd, hm;
        memcpy(&hd, blk, 2);
        memcpy(&hm, blk + 2, 2);
        float d = fp16_to_f32(hd), m = fp16_to_f32(hm);
        int32_t d0, d1, d2, d3, sx0, sx1, sx2, sx3;
#if !defined(GWENEDEG_GENERIC) && defined(__AVX2__)
        __m256i u32 = q4f16_unpack_nibbles(blk + 4);
        q4f16_dot_u4_s8(u32, x0 + (size_t)g * 32, &d0, &sx0);
        q4f16_dot_u4_s8(u32, x1 + (size_t)g * 32, &d1, &sx1);
        q4f16_dot_u4_s8(u32, x2 + (size_t)g * 32, &d2, &sx2);
        q4f16_dot_u4_s8(u32, x3 + (size_t)g * 32, &d3, &sx3);
#else
        d0 = 0; d1 = 0; d2 = 0; d3 = 0;
        sx0 = 0; sx1 = 0; sx2 = 0; sx3 = 0;
        size_t off = (size_t)g * 32;
        for (int j = 0; j < 16; j++) {
            uint8_t b = blk[4 + j];
            int32_t ql = (int32_t)(b & 0x0f), qh = (int32_t)(b >> 4);
            int32_t l0 = x0[off + j], h0 = x0[off + 16 + j];
            int32_t l1 = x1[off + j], h1 = x1[off + 16 + j];
            int32_t l2 = x2[off + j], h2 = x2[off + 16 + j];
            int32_t l3 = x3[off + j], h3 = x3[off + 16 + j];
            d0 += ql * l0 + qh * h0; sx0 += l0 + h0;
            d1 += ql * l1 + qh * h1; sx1 += l1 + h1;
            d2 += ql * l2 + qh * h2; sx2 += l2 + h2;
            d3 += ql * l3 + qh * h3; sx3 += l3 + h3;
        }
#endif
        v0 = v0 + (((float)d0 * d) + ((float)sx0 * m)) * s0[g];
        v1 = v1 + (((float)d1 * d) + ((float)sx1 * m)) * s1[g];
        v2 = v2 + (((float)d2 * d) + ((float)sx2 * m)) * s2[g];
        v3 = v3 + (((float)d3 * d) + ((float)sx3 * m)) * s3[g];
    }
    *o0 = v0; *o1 = v1; *o2 = v2; *o3 = v3;
}

// ---------------------------------------------------------------------------- F16

#if !defined(GWENEDEG_GENERIC) && defined(__AVX512F__)
static inline float q4f16_tree16_512(__m512 p) {
    __m256 s8 = _mm256_add_ps(_mm512_castps512_ps256(p), _mm512_extractf32x8_ps(p, 1));
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    return _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
}
#elif !defined(GWENEDEG_GENERIC) && defined(__AVX2__) && defined(__F16C__)
static inline float q4f16_tree16_256(__m256 p0, __m256 p1) {
    __m256 s8 = _mm256_add_ps(p0, p1);
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    return _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
}
#endif

static Q4F16_EXACT inline float q4f16_dot_f16_row(const uint16_t *wh, const int8_t *xq, const float *xs, int k) { RQ_FP_EXACT
    int ng = k / 32;
    float val = 0.0f;
    for (int g = 0; g < ng; g++) {
        const uint16_t *wg = wh + (size_t)g * 32;
        const int8_t *xg = xq + (size_t)g * 32;
        float gsum;
#if !defined(GWENEDEG_GENERIC) && defined(__AVX512F__)
        __m512 w0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)wg));
        __m512 w1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(wg + 16)));
        __m512 x0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)xg)));
        __m512 x1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(xg + 16))));
        gsum = q4f16_tree16_512(_mm512_add_ps(_mm512_mul_ps(w0, x0), _mm512_mul_ps(w1, x1)));
#elif !defined(GWENEDEG_GENERIC) && defined(__AVX2__) && defined(__F16C__)
        __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)wg));
        __m256 w1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wg + 8)));
        __m256 w2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wg + 16)));
        __m256 w3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wg + 24)));
        __m256 x0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)xg)));
        __m256 x1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(xg + 8))));
        __m256 x2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(xg + 16))));
        __m256 x3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(xg + 24))));
        __m256 p0 = _mm256_add_ps(_mm256_mul_ps(w0, x0), _mm256_mul_ps(w2, x2));
        __m256 p1 = _mm256_add_ps(_mm256_mul_ps(w1, x1), _mm256_mul_ps(w3, x3));
        gsum = q4f16_tree16_256(p0, p1);
#else
        float p[16];
        for (int j = 0; j < 16; j++)
            p[j] = fp16_to_f32(wg[j]) * (float)xg[j] + fp16_to_f32(wg[16 + j]) * (float)xg[16 + j];
        for (int h = 8; h >= 1; h /= 2)
            for (int j = 0; j < h; j++)
                p[j] = p[j] + p[j + h];
        gsum = p[0];
#endif
        val = val + gsum * xs[g];
    }
    return val;
}

static Q4F16_EXACT inline void q4f16_f16_row_x4(const uint16_t *wh, const int8_t *xq, const float *xs, int ldx, int k,
                                    float *o0, float *o1, float *o2, float *o3) { RQ_FP_EXACT
    int ng = k / 32, ldxs = ldx / 32;
    const int8_t *x0 = xq, *x1 = xq + ldx, *x2 = xq + (size_t)2 * ldx, *x3 = xq + (size_t)3 * ldx;
    const float *s0 = xs, *s1 = xs + ldxs, *s2 = xs + (size_t)2 * ldxs, *s3 = xs + (size_t)3 * ldxs;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    for (int g = 0; g < ng; g++) {
        const uint16_t *wg = wh + (size_t)g * 32;
        size_t off = (size_t)g * 32;
        float g0, g1, g2, g3;
#if !defined(GWENEDEG_GENERIC) && defined(__AVX512F__)
        __m512 w0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)wg));
        __m512 w1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(wg + 16)));
        __m512 a0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(x0 + off))));
        __m512 b0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(x0 + off + 16))));
        g0 = q4f16_tree16_512(_mm512_add_ps(_mm512_mul_ps(w0, a0), _mm512_mul_ps(w1, b0)));
        __m512 a1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(x1 + off))));
        __m512 b1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(x1 + off + 16))));
        g1 = q4f16_tree16_512(_mm512_add_ps(_mm512_mul_ps(w0, a1), _mm512_mul_ps(w1, b1)));
        __m512 a2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(x2 + off))));
        __m512 b2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(x2 + off + 16))));
        g2 = q4f16_tree16_512(_mm512_add_ps(_mm512_mul_ps(w0, a2), _mm512_mul_ps(w1, b2)));
        __m512 a3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(x3 + off))));
        __m512 b3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(x3 + off + 16))));
        g3 = q4f16_tree16_512(_mm512_add_ps(_mm512_mul_ps(w0, a3), _mm512_mul_ps(w1, b3)));
#elif !defined(GWENEDEG_GENERIC) && defined(__AVX2__) && defined(__F16C__)
        __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)wg));
        __m256 w1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wg + 8)));
        __m256 w2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wg + 16)));
        __m256 w3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wg + 24)));
        #define Q4F16_F16_X1(X, G) do { \
            __m256 a0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)((X) + off)))); \
            __m256 a1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)((X) + off + 8)))); \
            __m256 a2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)((X) + off + 16)))); \
            __m256 a3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)((X) + off + 24)))); \
            (G) = q4f16_tree16_256(_mm256_add_ps(_mm256_mul_ps(w0, a0), _mm256_mul_ps(w2, a2)), \
                                   _mm256_add_ps(_mm256_mul_ps(w1, a1), _mm256_mul_ps(w3, a3))); \
        } while (0)
        Q4F16_F16_X1(x0, g0);
        Q4F16_F16_X1(x1, g1);
        Q4F16_F16_X1(x2, g2);
        Q4F16_F16_X1(x3, g3);
        #undef Q4F16_F16_X1
#else
        float p0[16], p1[16], p2[16], p3[16];
        for (int j = 0; j < 16; j++) {
            float wl = fp16_to_f32(wg[j]), whv = fp16_to_f32(wg[16 + j]);
            p0[j] = wl * (float)x0[off + j] + whv * (float)x0[off + 16 + j];
            p1[j] = wl * (float)x1[off + j] + whv * (float)x1[off + 16 + j];
            p2[j] = wl * (float)x2[off + j] + whv * (float)x2[off + 16 + j];
            p3[j] = wl * (float)x3[off + j] + whv * (float)x3[off + 16 + j];
        }
        for (int h = 8; h >= 1; h /= 2)
            for (int j = 0; j < h; j++) {
                p0[j] = p0[j] + p0[j + h];
                p1[j] = p1[j] + p1[j + h];
                p2[j] = p2[j] + p2[j + h];
                p3[j] = p3[j] + p3[j + h];
            }
        g0 = p0[0]; g1 = p1[0]; g2 = p2[0]; g3 = p3[0];
#endif
        v0 = v0 + g0 * s0[g];
        v1 = v1 + g1 * s1[g];
        v2 = v2 + g2 * s2[g];
        v3 = v3 + g3 * s3[g];
    }
    *o0 = v0; *o1 = v1; *o2 = v2; *o3 = v3;
}

// ---------------------------------------------------------------------------- Dispatch

static Q4F16_EXACT void q4f16_matvec_rows(int type, float *xout, const int8_t *xq, const float *xs,
                                          const uint8_t *raw, int k, int i0, int i1) { RQ_FP_EXACT
    if (type == GGML_Q4_0) {
        size_t rb = (size_t)(k / 32) * 18;
        for (int i = i0; i < i1; i++)
            xout[i] = q4f16_dot_q4_0_row(raw + (size_t)i * rb, xq, xs, k);
    } else if (type == GGML_Q4_1) {
        size_t rb = (size_t)(k / 32) * 20;
        for (int i = i0; i < i1; i++)
            xout[i] = q4f16_dot_q4_1_row(raw + (size_t)i * rb, xq, xs, k);
    } else { // GGML_F16
        const uint16_t *wh = (const uint16_t *)raw;
        for (int i = i0; i < i1; i++)
            xout[i] = q4f16_dot_f16_row(wh + (size_t)i * k, xq, xs, k);
    }
}

static Q4F16_EXACT void q4f16_gemm_rows(int type, float *out, int ldo, const int8_t *xq, const float *xs, int ldx,
                                        const uint8_t *raw, int k, int nb, int i0, int i1) { RQ_FP_EXACT
    int ldxs = ldx / 32;
    if (type == GGML_Q4_0) {
        size_t rb = (size_t)(k / 32) * 18;
        for (int r = i0; r < i1; r++) {
            const uint8_t *row = raw + (size_t)r * rb;
            int b = 0;
            for (; b + 4 <= nb; b += 4)
                q4f16_q4_0_row_x4(row, xq + (size_t)b * ldx, xs + (size_t)b * ldxs, ldx, k,
                                  out + (size_t)b * ldo + r, out + (size_t)(b + 1) * ldo + r,
                                  out + (size_t)(b + 2) * ldo + r, out + (size_t)(b + 3) * ldo + r);
            for (; b < nb; b++)
                out[(size_t)b * ldo + r] = q4f16_dot_q4_0_row(row, xq + (size_t)b * ldx, xs + (size_t)b * ldxs, k);
        }
    } else if (type == GGML_Q4_1) {
        size_t rb = (size_t)(k / 32) * 20;
        for (int r = i0; r < i1; r++) {
            const uint8_t *row = raw + (size_t)r * rb;
            int b = 0;
            for (; b + 4 <= nb; b += 4)
                q4f16_q4_1_row_x4(row, xq + (size_t)b * ldx, xs + (size_t)b * ldxs, ldx, k,
                                  out + (size_t)b * ldo + r, out + (size_t)(b + 1) * ldo + r,
                                  out + (size_t)(b + 2) * ldo + r, out + (size_t)(b + 3) * ldo + r);
            for (; b < nb; b++)
                out[(size_t)b * ldo + r] = q4f16_dot_q4_1_row(row, xq + (size_t)b * ldx, xs + (size_t)b * ldxs, k);
        }
    } else { // GGML_F16
        const uint16_t *wh = (const uint16_t *)raw;
        for (int r = i0; r < i1; r++) {
            const uint16_t *row = wh + (size_t)r * k;
            int b = 0;
            for (; b + 4 <= nb; b += 4)
                q4f16_f16_row_x4(row, xq + (size_t)b * ldx, xs + (size_t)b * ldxs, ldx, k,
                                 out + (size_t)b * ldo + r, out + (size_t)(b + 1) * ldo + r,
                                 out + (size_t)(b + 2) * ldo + r, out + (size_t)(b + 3) * ldo + r);
            for (; b < nb; b++)
                out[(size_t)b * ldo + r] = q4f16_dot_f16_row(row, xq + (size_t)b * ldx, xs + (size_t)b * ldxs, k);
        }
    }
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

#endif // GWENEDEG_Q4F16_KERN_H
