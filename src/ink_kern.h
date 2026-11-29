/* The exact fp32 dot and the dequantizing GEMV of the file's block formats (INK.4): the kernels behind inkling.h's
 * ink_dot / ink_rows / ink_dq_row and moe.h's f32_rows, so that an Inkling row is dequantized and dotted at the speed
 * of the engine's int8 kernels while every bit stays the reference's.
 *
 * Two definitions, and the reason nothing else may differ:
 *   1. the dot of a row against an activation is inkling.h's ink_dot: 16 partial sums (column mod 16, in increasing
 *      column order) and the tree s[j] += s[j + h], h = 8, 4, 2, 1. rq_dot16 keeps that order exactly in one zmm (lane
 *      j = residue j) and reduces with the same tree, so an AVX-512 build and a generic one agree bit for bit.
 *      The term is one FMA, which is what the generic loop's `s[j] = s[j] + a*b` is in the engine's -Ofast builds
 *      (gcc's fp-contract=fast is a backend option that the exact functions' attributes cannot turn off: docs/DEVELOPMENT.md,
 *      Makefile). A build that does not contract would need this kernel's scalar twin to call fmaf().
 *   2. a dequantized value is one rounding of ggml's expression (iquants.h / kquants.h): each one is exact in fp32, so
 *      a vectorized version of the same expression is the same float.
 * The GEMV fuses them: a group of 32 values is dequantized into two zmm and multiplied into the row's accumulators,
 * never written to memory (widening every weight row to a scratch row cost more than reading the weights).
 *
 * Included at the end of iquants.h (so forward.c, moe.h and tests/moe_test.c all have it); needs kquants.h's
 * fp16_to_f32 / kq_u16 / the block layouts and iquants.h's iq_dequant_row as the fallback.
 */
#ifndef GWENEDEG_INK_KERN_H
#define GWENEDEG_INK_KERN_H

#ifndef INKK_EXACT
#define INKK_EXACT KQ_EXACT
#endif

static inline int inkk_fp(int type) { return type == GGML_F32 || type == GGML_BF16; }

// ------------------------------------------------------------------------------------- the exact dot (ink_dot)

static inline float rq_dot16_gen(const float *a, const float *x, int n) {
    // ink_dot's arithmetic, fixed so that no optimizer can reassociate it: 16 named accumulators (column mod 16, in
    // increasing column order), one fmaf each (the term is one rounding, as the -Ofast build's FMA of `s + a * b`),
    // then the tree s[j] += s[j + h], h = 8, 4, 2, 1. The AVX-512 rq_dot16 below is the same order in one zmm.
    if ((n & 15) == 0) {
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0, s8 = 0, s9 = 0, s10 = 0, s11 = 0, s12 = 0,
              s13 = 0, s14 = 0, s15 = 0;
        for (int c = 0; c < n; c += 16) {
            s0 = fmaf(a[c], x[c], s0);
            s1 = fmaf(a[c + 1], x[c + 1], s1);
            s2 = fmaf(a[c + 2], x[c + 2], s2);
            s3 = fmaf(a[c + 3], x[c + 3], s3);
            s4 = fmaf(a[c + 4], x[c + 4], s4);
            s5 = fmaf(a[c + 5], x[c + 5], s5);
            s6 = fmaf(a[c + 6], x[c + 6], s6);
            s7 = fmaf(a[c + 7], x[c + 7], s7);
            s8 = fmaf(a[c + 8], x[c + 8], s8);
            s9 = fmaf(a[c + 9], x[c + 9], s9);
            s10 = fmaf(a[c + 10], x[c + 10], s10);
            s11 = fmaf(a[c + 11], x[c + 11], s11);
            s12 = fmaf(a[c + 12], x[c + 12], s12);
            s13 = fmaf(a[c + 13], x[c + 13], s13);
            s14 = fmaf(a[c + 14], x[c + 14], s14);
            s15 = fmaf(a[c + 15], x[c + 15], s15);
        }
        s0 = s0 + s8;
        s1 = s1 + s9;
        s2 = s2 + s10;
        s3 = s3 + s11;
        s4 = s4 + s12;
        s5 = s5 + s13;
        s6 = s6 + s14;
        s7 = s7 + s15;
        s0 = s0 + s4;
        s1 = s1 + s5;
        s2 = s2 + s6;
        s3 = s3 + s7;
        s0 = s0 + s2;
        s1 = s1 + s3;
        return s0 + s1;
    }
    float s = 0;
    for (int i = 0; i < n; i++)
        s = fmaf(a[i], x[i], s);
    return s;
}

#ifdef __AVX512F__
static inline float inkk_red(__m512 acc) {
    // the tree over the 16 lanes: s[j] += s[j + 8], s[j] += s[j + 4], s[j] += s[j + 2], s[0] += s[1]
    __m256 s8 = _mm256_add_ps(_mm512_castps512_ps256(acc), _mm512_extractf32x8_ps(acc, 1));
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    return _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
}

static inline __m512 inkk_bf16x16(const uint16_t *h) {
    // 16 bf16 values, widened exactly (the float is the u16 in the high half)
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)h)), 16));
}

static inline float rq_dot16(const float *a, const float *x, int n) {
    if (n & 15) return rq_dot16_gen(a, x, n);
    __m512 acc = _mm512_setzero_ps();
    for (int c = 0; c < n; c += 16)
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + c), _mm512_loadu_ps(x + c), acc);
    return inkk_red(acc);
}

static inline float rq_dot16_bf16(const uint16_t *a, const float *x, int n) {
    if (n & 15) {
        float s = 0;
        for (int i = 0; i < n; i++)
            s = s + bf16_f32(a[i]) * x[i];
        return s;
    }
    __m512 acc = _mm512_setzero_ps();
    for (int c = 0; c < n; c += 16)
        acc = _mm512_fmadd_ps(inkk_bf16x16(a + c), _mm512_loadu_ps(x + c), acc);
    return inkk_red(acc);
}
#else
static inline float rq_dot16(const float *a, const float *x, int n) { return rq_dot16_gen(a, x, n); }

static inline float rq_dot16_bf16(const uint16_t *a, const float *x, int n) {
    // the same dot over exactly widened bf16 values
    if ((n & 15) == 0) {
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0, s8 = 0, s9 = 0, s10 = 0, s11 = 0, s12 = 0,
              s13 = 0, s14 = 0, s15 = 0;
        for (int c = 0; c < n; c += 16) {
            s0 = fmaf(bf16_f32(a[c]), x[c], s0);
            s1 = fmaf(bf16_f32(a[c + 1]), x[c + 1], s1);
            s2 = fmaf(bf16_f32(a[c + 2]), x[c + 2], s2);
            s3 = fmaf(bf16_f32(a[c + 3]), x[c + 3], s3);
            s4 = fmaf(bf16_f32(a[c + 4]), x[c + 4], s4);
            s5 = fmaf(bf16_f32(a[c + 5]), x[c + 5], s5);
            s6 = fmaf(bf16_f32(a[c + 6]), x[c + 6], s6);
            s7 = fmaf(bf16_f32(a[c + 7]), x[c + 7], s7);
            s8 = fmaf(bf16_f32(a[c + 8]), x[c + 8], s8);
            s9 = fmaf(bf16_f32(a[c + 9]), x[c + 9], s9);
            s10 = fmaf(bf16_f32(a[c + 10]), x[c + 10], s10);
            s11 = fmaf(bf16_f32(a[c + 11]), x[c + 11], s11);
            s12 = fmaf(bf16_f32(a[c + 12]), x[c + 12], s12);
            s13 = fmaf(bf16_f32(a[c + 13]), x[c + 13], s13);
            s14 = fmaf(bf16_f32(a[c + 14]), x[c + 14], s14);
            s15 = fmaf(bf16_f32(a[c + 15]), x[c + 15], s15);
        }
        s0 = s0 + s8;
        s1 = s1 + s9;
        s2 = s2 + s10;
        s3 = s3 + s11;
        s4 = s4 + s12;
        s5 = s5 + s13;
        s6 = s6 + s14;
        s7 = s7 + s15;
        s0 = s0 + s4;
        s1 = s1 + s5;
        s2 = s2 + s6;
        s3 = s3 + s7;
        s0 = s0 + s2;
        s1 = s1 + s3;
        return s0 + s1;
    }
    float s = 0;
    for (int i = 0; i < n; i++)
        s = fmaf(bf16_f32(a[i]), x[i], s);
    return s;
}
#endif

static inline float inkk_f16(uint16_t h) {
    // fp16 -> f32 in one instruction (F16C is exact for every half, like fp16_to_f32: this is the dequantization's
    // per-block scale, and the branchy conversion cost 0.1-0.16 cycles/weight)
#ifdef __F16C__
    return _cvtsh_ss(h);
#else
    return fp16_to_f32(h);
#endif
}

// -------------------------------------------------------- the 32-value groups of the file's formats (AVX-512 only)

#ifdef __AVX512F__
static inline __m512i inkk_u8x16(const uint8_t *p) { return _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)p)); }
static inline __m512i inkk_u8x8(const uint8_t *p) { return _mm512_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)p)); }

// one group of 32 values at row + c (c a multiple of 32) into v0 (its first 16) and v1 (the second 16)
#define INKK_GRP_Q8_0(row, c, v0, v1)                                                                    \
    do {                                                                                                 \
        const uint8_t *b_ = (row) + (size_t)((c) >> 5) * Q8_0_BLOCK;                                      \
        __m512 dv_ = _mm512_set1_ps(inkk_f16(kq_u16(b_)));                                             \
        (v0) = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(b_ + 2)))), dv_); \
        (v1) = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(b_ + 18)))), dv_); \
    } while (0)

// IQ4_NL's layout (16 bytes of nibbles, d in the block's first two bytes) at p
#define INKK_NIB(p, v0, v1, dv)                                                                          \
    do {                                                                                                 \
        __m128i t_ = _mm_loadu_si128((const __m128i *)((p) + 2));                                         \
        __m128i tab_ = _mm_loadu_si128((const __m128i *)kvalues_iq4nl);                                   \
        __m128i lo_ = _mm_and_si128(t_, _mm_set1_epi8(15));                                               \
        __m128i hi_ = _mm_and_si128(_mm_srli_epi16(t_, 4), _mm_set1_epi8(15));                            \
        (v0) = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(tab_, lo_))), (dv)); \
        (v1) = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(tab_, hi_))), (dv)); \
    } while (0)

#define INKK_GRP_IQ4_NL(row, c, v0, v1)                                                                  \
    do {                                                                                                 \
        const uint8_t *b_ = (row) + (size_t)((c) >> 5) * 18;                                              \
        __m512 dv_ = _mm512_set1_ps(inkk_f16(kq_u16(b_)));                                             \
        INKK_NIB(b_, v0, v1, dv_);                                                                        \
    } while (0)

#define INKK_GRP_IQ4_XS(row, c, v0, v1)                                                                  \
    do {                                                                                                 \
        const uint8_t *sb_ = (row) + (size_t)((c) / QK_K) * 136;                                           \
        int ib_ = ((c) >> 5) % 8;                                                                         \
        int ls_ = ((sb_[4 + ib_ / 2] >> (4 * (ib_ % 2))) & 15) | ((kq_u16(sb_ + 2) >> (2 * ib_)) & 3) << 4; \
        __m512 dv_ = _mm512_set1_ps(inkk_f16(kq_u16(sb_)) * (float)(ls_ - 32));                          \
        INKK_NIB(sb_ + 8 + 16 * ib_ - 2, v0, v1, dv_);                                                     \
    } while (0) /* (INKK_NIB reads p + 2: the group's nibbles start at 8 + 16 ib, so p = that - 2) */

#define INKK_GRP_Q2_0(row, c, v0, v1)                                                                    \
    do {                                                                                                 \
        const uint8_t *b_ = (row) + (size_t)((c) / 64) * 18;                                              \
        __m512 dv_ = _mm512_set1_ps(inkk_f16(kq_u16(b_)));                                             \
        __m512i xb_ = inkk_u8x8(b_ + 2 + 8 * (((c) % 64) / 32));                                          \
        const __m512i sh_ = _mm512_set_epi32(6, 4, 2, 0, 6, 4, 2, 0, 6, 4, 2, 0, 6, 4, 2, 0);             \
        const __m512i three_ = _mm512_set1_epi32(3), one_ = _mm512_set1_epi32(1);                          \
        __m512i i0_ = _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);                    \
        __m512i i1_ = _mm512_add_epi32(i0_, _mm512_set1_epi32(4));                                        \
        __m512i q0_ = _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi32(i0_, xb_), sh_), three_); \
        __m512i q1_ = _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi32(i1_, xb_), sh_), three_); \
        (v0) = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(q0_, one_)), dv_);                       \
        (v1) = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(q1_, one_)), dv_);                       \
    } while (0)

// Q4_K / Q5_K: sub-block j = (c / 32) % 8 of the 256-value super-block, its 32 values l = 0..31
#define INKK_K45(row, c, v0, v1, q5)                                                                     \
    do {                                                                                                 \
        const uint8_t *sb_ = (row) + (size_t)((c) / QK_K) * ((q5) ? Q5_K_BLOCK : Q4_K_BLOCK);             \
        int j_ = ((c) >> 5) % 8, sc_, m_;                                                                 \
        q4k_scale_min(sb_ + 4, j_, &sc_, &m_);                                                            \
        __m512 dv_ = _mm512_set1_ps(inkk_f16(kq_u16(sb_)) * (float)sc_);                               \
        __m512 mv_ = _mm512_set1_ps(inkk_f16(kq_u16(sb_ + 2)) * (float)m_);                            \
        const uint8_t *qs_ = sb_ + ((q5) ? 48 : 16) + 32 * (j_ / 2);                                      \
        __m512i a0_ = inkk_u8x16(qs_), a1_ = inkk_u8x16(qs_ + 16);                                        \
        if (j_ & 1) {                                                                                     \
            a0_ = _mm512_srli_epi32(a0_, 4);                                                              \
            a1_ = _mm512_srli_epi32(a1_, 4);                                                              \
        }                                                                                                 \
        a0_ = _mm512_and_si512(a0_, _mm512_set1_epi32(15));                                               \
        a1_ = _mm512_and_si512(a1_, _mm512_set1_epi32(15));                                               \
        if (q5) {                                                                                         \
            __m512i h0_ = _mm512_and_si512(_mm512_srli_epi32(inkk_u8x16(sb_ + 16), j_), _mm512_set1_epi32(1)); \
            __m512i h1_ = _mm512_and_si512(_mm512_srli_epi32(inkk_u8x16(sb_ + 32), j_), _mm512_set1_epi32(1)); \
            a0_ = _mm512_or_si512(a0_, _mm512_slli_epi32(h0_, 4));                                        \
            a1_ = _mm512_or_si512(a1_, _mm512_slli_epi32(h1_, 4));                                        \
        }                                                                                                 \
        (v0) = _mm512_sub_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(a0_), dv_), mv_);                           \
        (v1) = _mm512_sub_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(a1_), dv_), mv_);                           \
    } while (0)

#define INKK_GRP_Q4_K(row, c, v0, v1) INKK_K45(row, c, v0, v1, 0)
#define INKK_GRP_Q5_K(row, c, v0, v1) INKK_K45(row, c, v0, v1, 1)

// Q6_K: sub-block j = (c / 32) % 8; value 32 j + l, its scale is sb[192 + 2 j + l / 16]
#define INKK_GRP_Q6_K(row, c, v0, v1)                                                                    \
    do {                                                                                                 \
        const uint8_t *sb_ = (row) + (size_t)((c) / QK_K) * Q6_K_BLOCK;                                   \
        int j_ = ((c) >> 5) % 8, n_ = j_ / 4, p_ = j_ % 4;                                                \
        const uint8_t *ql_ = sb_ + 64 * n_ + 32 * (p_ & 1);                                               \
        __m512i lo0_ = inkk_u8x16(ql_), lo1_ = inkk_u8x16(ql_ + 16);                                      \
        if (p_ >> 1) {                                                                                    \
            lo0_ = _mm512_srli_epi32(lo0_, 4);                                                            \
            lo1_ = _mm512_srli_epi32(lo1_, 4);                                                            \
        }                                                                                                 \
        lo0_ = _mm512_and_si512(lo0_, _mm512_set1_epi32(15));                                             \
        lo1_ = _mm512_and_si512(lo1_, _mm512_set1_epi32(15));                                             \
        __m512i hi0_ = _mm512_and_si512(_mm512_srli_epi32(inkk_u8x16(sb_ + 128 + 32 * n_), 2 * p_),       \
                                       _mm512_set1_epi32(3));                                             \
        __m512i hi1_ = _mm512_and_si512(_mm512_srli_epi32(inkk_u8x16(sb_ + 144 + 32 * n_), 2 * p_),       \
                                       _mm512_set1_epi32(3));                                             \
        __m512i q0_ = _mm512_or_si512(lo0_, _mm512_slli_epi32(hi0_, 4));                                  \
        __m512i q1_ = _mm512_or_si512(lo1_, _mm512_slli_epi32(hi1_, 4));                                  \
        __m512 d_ = _mm512_set1_ps(inkk_f16(kq_u16(sb_ + 208)));                                       \
        __m512 s0_ = _mm512_mul_ps(d_, _mm512_set1_ps((float)(int8_t)sb_[192 + 2 * j_]));                  \
        __m512 s1_ = _mm512_mul_ps(d_, _mm512_set1_ps((float)(int8_t)sb_[192 + 2 * j_ + 1]));              \
        (v0) = _mm512_mul_ps(s0_, _mm512_cvtepi32_ps(_mm512_sub_epi32(q0_, _mm512_set1_epi32(32))));      \
        (v1) = _mm512_mul_ps(s1_, _mm512_cvtepi32_ps(_mm512_sub_epi32(q1_, _mm512_set1_epi32(32))));      \
    } while (0)


static inline __m512 inkk_sign16(__m512 v, unsigned m) {
    // v * (-1) on the lanes of the 16-bit mask m (the reference's * (sg ? -1 : 1): a sign flip)
    return _mm512_mask_xor_ps(v, (__mmask16)m, v, _mm512_set1_ps(-0.0f));
}

static inline __m512 inkk_g8x2(uint64_t g0, uint64_t g1, float dv, unsigned m) {
    // 16 values from two 8-byte grid entries (8 unsigned bytes each), scaled by dv, negated by the mask
    __m128i g = _mm_unpacklo_epi64(_mm_cvtsi64_si128((long long)g0), _mm_cvtsi64_si128((long long)g1));
    return inkk_sign16(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(g)), _mm512_set1_ps(dv)), m);
}

static inline __m512 inkk_g44x2(uint64_t a1, uint64_t a2, uint64_t b1, uint64_t b2, float dv, unsigned m) {
    // the 3-bit grids' layout: values 8 l + j = g1[j] (j < 4) and 8 l + 4 + j = g2[j]; two l's per vector
    uint64_t lo = (a1 & 0xffffffffu) | (a2 << 32), hi = (b1 & 0xffffffffu) | (b2 << 32);
    __m128i g = _mm_set_epi64x((long long)hi, (long long)lo);
    return inkk_sign16(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(g)), _mm512_set1_ps(dv)), m);
}

static inline __m512 inkk_s8x2(uint64_t g0, uint64_t g1, float dl, float delta) {
    // IQ1_S: dl * ((float)(int8_t) grid + delta)
    __m128i g = _mm_unpacklo_epi64(_mm_cvtsi64_si128((long long)g0), _mm_cvtsi64_si128((long long)g1));
    return _mm512_mul_ps(_mm512_add_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(g)), _mm512_set1_ps(delta)),
                         _mm512_set1_ps(dl));
}

// the 256-value super-blocks of the experts' formats: sub-block ib = (c / 32) % 8, 32 values each
#define INKK_GRP_IQ2_XXS(row, c, v0, v1)                                                                 \
    do {                                                                                                 \
        const uint8_t *sb_ = (row) + (size_t)((c) / QK_K) * 66;                                           \
        int ib_ = ((c) >> 5) % 8;                                                                         \
        uint32_t a0_ = iq_u32(sb_ + 2 + 8 * ib_), a1_ = iq_u32(sb_ + 6 + 8 * ib_);                         \
        float db_ = inkk_f16(kq_u16(sb_)) * (0.5f + (float)(a1_ >> 28)) * 0.25f;                        \
        (v0) = inkk_g8x2(iq2xxs_grid[a0_ & 255], iq2xxs_grid[(a0_ >> 8) & 255], db_,                        \
                         (unsigned)iq_ksigns(a1_ & 127) | (unsigned)iq_ksigns((a1_ >> 7) & 127) << 8);       \
        (v1) = inkk_g8x2(iq2xxs_grid[(a0_ >> 16) & 255], iq2xxs_grid[(a0_ >> 24) & 255], db_,               \
                         (unsigned)iq_ksigns((a1_ >> 14) & 127) | (unsigned)iq_ksigns((a1_ >> 21) & 127) << 8); \
    } while (0)

#define INKK_GRP_IQ2_XS(row, c, v0, v1)                                                                  \
    do {                                                                                                 \
        const uint8_t *sb_ = (row) + (size_t)((c) / QK_K) * 74;                                           \
        int ib_ = ((c) >> 5) % 8;                                                                         \
        float d_ = inkk_f16(kq_u16(sb_));                                                              \
        float dl0_ = d_ * (0.5f + (float)(sb_[66 + ib_] & 15)) * 0.25f;                                    \
        float dl1_ = d_ * (0.5f + (float)((sb_[66 + ib_] >> 4) & 15)) * 0.25f;                             \
        uint16_t q0_ = kq_u16(sb_ + 2 + 2 * (4 * ib_ + 0)), q1_ = kq_u16(sb_ + 2 + 2 * (4 * ib_ + 1));     \
        uint16_t q2_ = kq_u16(sb_ + 2 + 2 * (4 * ib_ + 2)), q3_ = kq_u16(sb_ + 2 + 2 * (4 * ib_ + 3));     \
        (v0) = inkk_g8x2(iq2xs_grid[q0_ & 511], iq2xs_grid[q1_ & 511], dl0_,                               \
                         (unsigned)iq_ksigns(q0_ >> 9) | (unsigned)iq_ksigns(q1_ >> 9) << 8);              \
        (v1) = inkk_g8x2(iq2xs_grid[q2_ & 511], iq2xs_grid[q3_ & 511], dl1_,                               \
                         (unsigned)iq_ksigns(q2_ >> 9) | (unsigned)iq_ksigns(q3_ >> 9) << 8);              \
    } while (0)

#define INKK_GRP_IQ2_S(row, c, v0, v1)                                                                   \
    do {                                                                                                 \
        const uint8_t *sb_ = (row) + (size_t)((c) / QK_K) * 82;                                           \
        int ib_ = ((c) >> 5) % 8;                                                                         \
        float d_ = inkk_f16(kq_u16(sb_));                                                              \
        float dl0_ = d_ * (0.5f + (float)(sb_[74 + ib_] & 15)) * 0.25f;                                    \
        float dl1_ = d_ * (0.5f + (float)((sb_[74 + ib_] >> 4) & 15)) * 0.25f;                             \
        int hb_ = sb_[66 + ib_], b0_ = 2 + 4 * ib_;                                                       \
        (v0) = inkk_g8x2(iq2s_grid[sb_[b0_ + 0] | ((hb_ << 8) & 0x300)],                                   \
                         iq2s_grid[sb_[b0_ + 1] | ((hb_ << 6) & 0x300)], dl0_,                             \
                         (unsigned)sb_[34 + 4 * ib_ + 0] | (unsigned)sb_[34 + 4 * ib_ + 1] << 8);          \
        (v1) = inkk_g8x2(iq2s_grid[sb_[b0_ + 2] | ((hb_ << 4) & 0x300)],                                   \
                         iq2s_grid[sb_[b0_ + 3] | ((hb_ << 2) & 0x300)], dl1_,                             \
                         (unsigned)sb_[34 + 4 * ib_ + 2] | (unsigned)sb_[34 + 4 * ib_ + 3] << 8);          \
    } while (0)

// The 3-bit grids: a 32-value group is 8 four-byte grid entries, so 8 indices in one ymm and one 32-byte gather give
// the group already in the values' order (entry 2l holds values 8l..8l+3, entry 2l+1 holds 8l+4..8l+7). IQ3_S's index
// is the block's byte plus a high bit from qh: one per-lane shift of qh, no table.
#define INKK_GRP_IQ3_XXS(row, c, v0, v1)                                                                 \
    do {                                                                                                 \
        const uint8_t *sb_ = (row) + (size_t)((c) / QK_K) * 98;                                           \
        int ib_ = ((c) >> 5) % 8;                                                                         \
        uint32_t a_ = iq_u32(sb_ + 66 + 4 * ib_);                                                         \
        float db_ = inkk_f16(kq_u16(sb_)) * (0.5f + (float)(a_ >> 28)) * 0.5f;                          \
        const uint8_t *g_ = sb_ + 2 + 8 * ib_;                                                            \
        (v0) = inkk_g44x2(iq3xxs_grid[g_[0]], iq3xxs_grid[g_[1]], iq3xxs_grid[g_[2]], iq3xxs_grid[g_[3]],  \
                          db_, (unsigned)iq_ksigns(a_ & 127) | (unsigned)iq_ksigns((a_ >> 7) & 127) << 8); \
        (v1) = inkk_g44x2(iq3xxs_grid[g_[4]], iq3xxs_grid[g_[5]], iq3xxs_grid[g_[6]], iq3xxs_grid[g_[7]],  \
                          db_, (unsigned)iq_ksigns((a_ >> 14) & 127) | (unsigned)iq_ksigns((a_ >> 21) & 127) << 8); \
    } while (0)

#define INKK_GRP_IQ3_S(row, c, v0, v1)                                                                    \
    do {                                                                                                  \
        const uint8_t *sb_ = (row) + (size_t)((c) / QK_K) * 110;                                           \
        int ib_ = ((c) >> 5) % 8;                                                                          \
        float db_ = inkk_f16(kq_u16(sb_)) *                                                              \
                    (1.0f + 2.0f * (float)((sb_[106 + ib_ / 2] >> (4 * (ib_ % 2))) & 15));                    \
        const __m256i sh_ = _mm256_set_epi32(7, 6, 5, 4, 3, 2, 1, 0);                                       \
        __m256i ix_ = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(sb_ + 2 + 8 * ib_)));          \
        ix_ = _mm256_or_si256(ix_, _mm256_slli_epi32(                                                       \
                  _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(sb_[66 + ib_]), sh_),               \
                                   _mm256_set1_epi32(1)), 8));                                              \
        __m256i gv_ = _mm256_i32gather_epi32((const int *)iq3s_grid, ix_, 4);                               \
        unsigned sg_ = iq_u32(sb_ + 74 + 4 * ib_);                                                          \
        (v0) = inkk_sign16(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(gv_))), \
                                         _mm512_set1_ps(db_)), sg_ & 0xffff);                               \
        (v1) = inkk_sign16(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(gv_, 1))), \
                                         _mm512_set1_ps(db_)), sg_ >> 16);                                  \
    } while (0)

#define INKK_GRP_IQ1_S(row, c, v0, v1)                                                                   \
    do {                                                                                                 \
        const uint8_t *sb_ = (row) + (size_t)((c) / QK_K) * 50;                                           \
        int ib_ = ((c) >> 5) % 8;                                                                         \
        int qh_ = kq_u16(sb_ + 34 + 2 * ib_);                                                             \
        float dl_ = inkk_f16(kq_u16(sb_)) * (2.0f * (float)((qh_ >> 12) & 7) + 1.0f);                   \
        float dt_ = (qh_ & 0x8000) ? -0.125f : 0.125f;                                                    \
        const uint8_t *g_ = sb_ + 2 + 4 * ib_;                                                            \
        (v0) = inkk_s8x2(iq1s_grid[g_[0] | (((qh_ >> 0) & 7) << 8)], iq1s_grid[g_[1] | (((qh_ >> 3) & 7) << 8)], \
                         dl_, dt_);                                                                       \
        (v1) = inkk_s8x2(iq1s_grid[g_[2] | (((qh_ >> 6) & 7) << 8)], iq1s_grid[g_[3] | (((qh_ >> 9) & 7) << 8)], \
                         dl_, dt_);                                                                       \
    } while (0)

// ------------------------------------------------------------------------------------ the GEMV and the widening

// one row, one activation row
#define INKK_GEMV1(NAME, GRP)                                                                             \
    static void inkk_gemv_##NAME##_1(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,         \
                                     float *out, int ldo, int i0, int i1) {                               \
        (void)ldx;                                                                                        \
        (void)ldo;                                                                                        \
        for (int i = i0; i < i1; i++) {                                                                    \
            const uint8_t *row = wb + (size_t)i * rb;                                                      \
            __builtin_prefetch(row + rb, 0, 3); /* (a block's rows come from DRAM: start the next one) */  \
            __m512 acc = _mm512_setzero_ps();                                                              \
            for (int c = 0; c < k; c += 32) {                                                              \
                __m512 v0, v1;                                                                             \
                GRP(row, c, v0, v1);                                                                       \
                acc = _mm512_fmadd_ps(v0, _mm512_loadu_ps(x + c), acc);                                    \
                acc = _mm512_fmadd_ps(v1, _mm512_loadu_ps(x + c + 16), acc);                               \
            }                                                                                              \
            out[i] = inkk_red(acc);                                                                        \
        }                                                                                                  \
    }

// One activation row, two weight rows per pass, in windows of 512 columns: the 3-, 2- and 1-bit grids' dependent chains
// (a table load per 8 values, a sign mask, a pack) want the second chain, and the two rows' bytes stay together in the
// caches. The cheap formats lose ~60% to a second stream, so only the grid formats use this.
#define INKK_GEMV1_P(NAME, GRP)                                                                           \
    static void inkk_gemvP_##NAME##_1(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,        \
                                      float *out, int ldo, int i0, int i1) {                              \
        (void)ldx;                                                                                        \
        (void)ldo;                                                                                        \
        int i = i0;                                                                                       \
        for (; i + 2 <= i1; i += 2) {                                                                     \
            const uint8_t *rowA = wb + (size_t)i * rb, *rowB = rowA + rb;                                 \
            __m512 aA = _mm512_setzero_ps(), aB = _mm512_setzero_ps();                                    \
            for (int cb = 0; cb < k; cb += 512) {                                                         \
                int c1_ = cb + 512 < k ? cb + 512 : k;                                                    \
                for (int c = cb; c < c1_; c += 32) {                                                      \
                    __m512 x0 = _mm512_loadu_ps(x + c), x1 = _mm512_loadu_ps(x + c + 16);                 \
                    {                                                                                     \
                        __m512 v0, v1;                                                                    \
                        GRP(rowA, c, v0, v1);                                                             \
                        aA = _mm512_fmadd_ps(v0, x0, aA);                                                 \
                        aA = _mm512_fmadd_ps(v1, x1, aA);                                                 \
                    }                                                                                     \
                    {                                                                                     \
                        __m512 v0, v1;                                                                    \
                        GRP(rowB, c, v0, v1);                                                             \
                        aB = _mm512_fmadd_ps(v0, x0, aB);                                                 \
                        aB = _mm512_fmadd_ps(v1, x1, aB);                                                 \
                    }                                                                                     \
                }                                                                                         \
            }                                                                                             \
            out[i] = inkk_red(aA);                                                                        \
            out[i + 1] = inkk_red(aB);                                                                    \
        }                                                                                                 \
        for (; i < i1; i++) {                                                                             \
            const uint8_t *row = wb + (size_t)i * rb;                                                     \
            __m512 acc = _mm512_setzero_ps();                                                             \
            for (int c = 0; c < k; c += 32) {                                                             \
                __m512 v0, v1;                                                                            \
                GRP(row, c, v0, v1);                                                                      \
                acc = _mm512_fmadd_ps(v0, _mm512_loadu_ps(x + c), acc);                                   \
                acc = _mm512_fmadd_ps(v1, _mm512_loadu_ps(x + c + 16), acc);                              \
            }                                                                                             \
            out[i] = inkk_red(acc);                                                                       \
        }                                                                                                 \
    }

// one row, four activation rows (the weight row dequantized once for the four: out[t * ldo + i])
#define INKK_GEMV4(NAME, GRP)                                                                             \
    static void inkk_gemv_##NAME##_4(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,         \
                                     float *out, int ldo, int i0, int i1) {                               \
        for (int i = i0; i < i1; i++) {                                                                    \
            const uint8_t *row = wb + (size_t)i * rb;                                                      \
            __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;                                    \
            for (int c = 0; c < k; c += 32) {                                                              \
                __m512 v0, v1;                                                                             \
                GRP(row, c, v0, v1);                                                                       \
                const float *x0 = x + c, *x1 = x0 + ldx, *x2 = x1 + ldx, *x3 = x2 + ldx;                   \
                a0 = _mm512_fmadd_ps(v0, _mm512_loadu_ps(x0), a0);                                         \
                a1 = _mm512_fmadd_ps(v0, _mm512_loadu_ps(x1), a1);                                         \
                a2 = _mm512_fmadd_ps(v0, _mm512_loadu_ps(x2), a2);                                         \
                a3 = _mm512_fmadd_ps(v0, _mm512_loadu_ps(x3), a3);                                         \
                a0 = _mm512_fmadd_ps(v1, _mm512_loadu_ps(x0 + 16), a0);                                    \
                a1 = _mm512_fmadd_ps(v1, _mm512_loadu_ps(x1 + 16), a1);                                    \
                a2 = _mm512_fmadd_ps(v1, _mm512_loadu_ps(x2 + 16), a2);                                    \
                a3 = _mm512_fmadd_ps(v1, _mm512_loadu_ps(x3 + 16), a3);                                    \
            }                                                                                              \
            out[i] = inkk_red(a0);                                                                         \
            out[(size_t)ldo + i] = inkk_red(a1);                                                           \
            out[(size_t)2 * ldo + i] = inkk_red(a2);                                                       \
            out[(size_t)3 * ldo + i] = inkk_red(a3);                                                       \
        }                                                                                                  \
    }

// rows i0 .. i1 of a matrix widened to y (the dequantization alone: moe.h's prepared blocks)
#define INKK_WIDEN(NAME, GRP)                                                                              \
    static void inkk_dq_##NAME(const uint8_t *wb, size_t rb, int k, int i0, int i1, float *y) {             \
        for (int i = i0; i < i1; i++) {                                                                     \
            const uint8_t *row = wb + (size_t)i * rb;                                                       \
            float *o = y + (size_t)(i - i0) * k;                                                            \
            for (int c = 0; c < k; c += 32) {                                                               \
                __m512 v0, v1;                                                                              \
                GRP(row, c, v0, v1);                                                                        \
                _mm512_storeu_ps(o + c, v0);                                                                \
                _mm512_storeu_ps(o + c + 16, v1);                                                           \
            }                                                                                               \
        }                                                                                                   \
    }

#define INKK_ALL(NAME, GRP)                                                                                 \
    INKK_GEMV1(NAME, GRP)                                                                                    \
    INKK_GEMV4(NAME, GRP)                                                                                    \
    INKK_WIDEN(NAME, GRP)

#define INKK_ALL_P(NAME, GRP)                                                                                \
    INKK_GEMV1_P(NAME, GRP)                                                                                  \
    INKK_GEMV4(NAME, GRP)                                                                                    \
    INKK_WIDEN(NAME, GRP)

// both one-row kernels of a format, to A/B them in one binary (the type table picks one)
#define INKK_ALL_BOTH(NAME, GRP)                                                                             \
    INKK_GEMV1(NAME, GRP)                                                                                    \
    INKK_GEMV1_P(NAME, GRP)                                                                                  \
    INKK_GEMV4(NAME, GRP)                                                                                    \
    INKK_WIDEN(NAME, GRP)

INKK_ALL_BOTH(q8_0, INKK_GRP_Q8_0)
INKK_ALL_BOTH(iq4_nl, INKK_GRP_IQ4_NL)
INKK_ALL_BOTH(iq4_xs, INKK_GRP_IQ4_XS)
INKK_ALL_BOTH(q2_0, INKK_GRP_Q2_0)
INKK_ALL_BOTH(q4_k, INKK_GRP_Q4_K)
INKK_ALL_BOTH(q5_k, INKK_GRP_Q5_K)
INKK_ALL_BOTH(q6_k, INKK_GRP_Q6_K)
INKK_ALL_BOTH(iq1_s, INKK_GRP_IQ1_S)
INKK_ALL_BOTH(iq2_xxs, INKK_GRP_IQ2_XXS)
INKK_ALL_BOTH(iq2_xs, INKK_GRP_IQ2_XS)
INKK_ALL_BOTH(iq2_s, INKK_GRP_IQ2_S)
INKK_ALL_BOTH(iq3_xxs, INKK_GRP_IQ3_XXS)
INKK_ALL_BOTH(iq3_s, INKK_GRP_IQ3_S)
#endif // __AVX512F__

typedef void (*InkGemvFn)(const uint8_t *, size_t, int, const float *, int, float *, int, int, int);
typedef void (*InkWidenFn)(const uint8_t *, size_t, int, int, int, float *);

static int inkk_mask = -1; // (ink_kern_init: set once, serially, before any job)

static void ink_kern_init(void) {
    // the kernels of a type can be turned off by name for an A/B against the generic path
    // (GWENEDEG_INK_KERN="q8_0,iq4_nl,iq4_xs,q2_0,q4_k,q5_k,q6_k": only the listed ones; "" : none)
    if (inkk_mask >= 0)
        return;
    {
        const char *e = getenv("GWENEDEG_INK_KERN");
        int mask = 0;
        if (!e)
            mask = 0x7fff;
        else {
            if (strstr(e, "q8_0")) mask |= 1;
            if (strstr(e, "iq4_nl")) mask |= 2;
            if (strstr(e, "iq4_xs")) mask |= 4;
            if (strstr(e, "q2_0")) mask |= 8;
            if (strstr(e, "q4_k")) mask |= 16;
            if (strstr(e, "q5_k")) mask |= 32;
            if (strstr(e, "q6_k")) mask |= 64;
            if (strstr(e, "iq1_s")) mask |= 128;
            if (strstr(e, "iq2_xxs")) mask |= 256;
            if (strstr(e, "iq2_xs")) mask |= 512;
            if (strstr(e, "iq2_s")) mask |= 1024;
            if (strstr(e, "iq3_xxs")) mask |= 2048;
            if (strstr(e, "iq3_s")) mask |= 4096;
        }
        inkk_mask = mask;
    }
}

static inline int inkk_on(int type) {
    (void)type;
    return inkk_mask < 0 ? 0x7fff : inkk_mask;
}

static int inkk_fns(int type, void **g1, void **g4, void **w) {
    // the three kernels of a type (0: none, the caller falls back); w's own i0 / i1 are its rows
    *g1 = *g4 = *w = NULL;
    int m = inkk_on(type);
#ifdef __AVX512F__
    switch (type) {
    case GGML_Q8_0: if (!(m & 1)) return 0; *g1 = (void *)inkk_gemv_q8_0_1; *g4 = (void *)inkk_gemv_q8_0_4; *w = (void *)inkk_dq_q8_0; return 1;
    case GGML_IQ4_NL: if (!(m & 2)) return 0; *g1 = (void *)inkk_gemv_iq4_nl_1; *g4 = (void *)inkk_gemv_iq4_nl_4; *w = (void *)inkk_dq_iq4_nl; return 1;
    case GGML_IQ4_XS: if (!(m & 4)) return 0; *g1 = (void *)inkk_gemv_iq4_xs_1; *g4 = (void *)inkk_gemv_iq4_xs_4; *w = (void *)inkk_dq_iq4_xs; return 1;
    case GGML_Q2_0: if (!(m & 8)) return 0; *g1 = (void *)inkk_gemvP_q2_0_1; *g4 = (void *)inkk_gemv_q2_0_4; *w = (void *)inkk_dq_q2_0; return 1;
    case GGML_Q4_K: if (!(m & 16)) return 0; *g1 = (void *)inkk_gemv_q4_k_1; *g4 = (void *)inkk_gemv_q4_k_4; *w = (void *)inkk_dq_q4_k; return 1;
    case GGML_Q5_K: if (!(m & 32)) return 0; *g1 = (void *)inkk_gemv_q5_k_1; *g4 = (void *)inkk_gemv_q5_k_4; *w = (void *)inkk_dq_q5_k; return 1;
    case GGML_Q6_K: if (!(m & 64)) return 0; *g1 = (void *)inkk_gemv_q6_k_1; *g4 = (void *)inkk_gemv_q6_k_4; *w = (void *)inkk_dq_q6_k; return 1;
    case GGML_IQ1_S: if (!(m & 128)) return 0; *g1 = (void *)inkk_gemvP_iq1_s_1; *g4 = (void *)inkk_gemv_iq1_s_4; *w = (void *)inkk_dq_iq1_s; return 1;
    case GGML_IQ2_XXS: if (!(m & 256)) return 0; *g1 = (void *)inkk_gemvP_iq2_xxs_1; *g4 = (void *)inkk_gemv_iq2_xxs_4; *w = (void *)inkk_dq_iq2_xxs; return 1;
    case GGML_IQ2_XS: if (!(m & 512)) return 0; *g1 = (void *)inkk_gemvP_iq2_xs_1; *g4 = (void *)inkk_gemv_iq2_xs_4; *w = (void *)inkk_dq_iq2_xs; return 1;
    case GGML_IQ2_S: if (!(m & 1024)) return 0; *g1 = (void *)inkk_gemvP_iq2_s_1; *g4 = (void *)inkk_gemv_iq2_s_4; *w = (void *)inkk_dq_iq2_s; return 1;
    case GGML_IQ3_XXS: if (!(m & 2048)) return 0; *g1 = (void *)inkk_gemvP_iq3_xxs_1; *g4 = (void *)inkk_gemv_iq3_xxs_4; *w = (void *)inkk_dq_iq3_xxs; return 1;
    case GGML_IQ3_S: if (!(m & 4096)) return 0; *g1 = (void *)inkk_gemv_iq3_s_1; *g4 = (void *)inkk_gemv_iq3_s_4; *w = (void *)inkk_dq_iq3_s; return 1;
    default: return 0;
    }
#else
    (void)type;
    (void)m;
    return 0;
#endif
}

// ---------------------------------------------------------------------------------------------------- the interface

static void ink_dq_rows_fast(int type, const uint8_t *blk, size_t rb, int nrows, int k, float *y) {
    // nrows rows of k values widened to y (row i at y + i * k): the vectorized dequantization of the file's blocks,
    // else ggml's expression (iq_dequant_row / kq_dequant_row) row by row
    void *g1, *g4, *w;
    if (inkk_fns(type, &g1, &g4, &w) && w) {
        ((InkWidenFn)w)(blk, rb, k, 0, nrows, y);
        return;
    }
    for (int i = 0; i < nrows; i++) {
        const uint8_t *row = blk + (size_t)i * rb;
        float *o = y + (size_t)i * k;
        if (type == GGML_F32) {
            memcpy(o, row, (size_t)k * sizeof(float));
            continue;
        }
        if (type == GGML_BF16) {
            for (int j = 0; j < k; j++)
                o[j] = bf16_f32(((const uint16_t *)row)[j]);
            continue;
        }
        if (type == GGML_Q8_0) {
            for (int g = 0; g < k / 32; g++) {
                float d = inkk_f16(kq_u16(row + (size_t)g * Q8_0_BLOCK));
                for (int j = 0; j < 32; j++)
                    o[32 * g + j] = (int8_t)row[(size_t)g * Q8_0_BLOCK + 2 + j] * d;
            }
            continue;
        }
        if (iq_type(type)) iq_dequant_row(type, row, k, o);
        else kq_dequant_row(type, row, k, o);
    }
}

static void ink_gemv_exact(int type, const uint8_t *wb, size_t rb, int k, const float *x, int ldx, float *out, int ldo,
                           int nb, int i0, int i1, float *tmp) {
    // out[t * ldo + i] = W row i . x row t (i0 <= i < i1, t < nb): the file's blocks dequantized and dotted in
    // ink_dot's order. `tmp`: k floats of scratch for the types without a kernel
    void *g1, *g4, *w;
    if (inkk_fns(type, &g1, &g4, &w) && k % 32 == 0) {
        if (nb == 1) {
            ((InkGemvFn)g1)(wb, rb, k, x, ldx, out, ldo, i0, i1);
            return;
        }
        for (int b = 0; b < nb; b += 4) {
            int n = nb - b < 4 ? nb - b : 4;
            if (n == 4) {
                ((InkGemvFn)g4)(wb, rb, k, x + (size_t)b * ldx, ldx, out + (size_t)b * ldo, ldo, i0, i1);
                continue;
            }
            for (int t = 0; t < n; t++)
                ((InkGemvFn)g1)(wb, rb, k, x + (size_t)(b + t) * ldx, ldx, out + (size_t)(b + t) * ldo, ldo, i0, i1);
        }
        return;
    }
    for (int i = i0; i < i1; i++) {
        ink_dq_rows_fast(type, wb + (size_t)i * rb, rb, 1, k, tmp);
        for (int t = 0; t < nb; t++)
            out[(size_t)t * ldo + i] = rq_dot16(tmp, x + (size_t)t * ldx, k);
    }
}

#endif // GWENEDEG_INK_KERN_H
