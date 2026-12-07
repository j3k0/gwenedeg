/* AVX2 + FMA Q8_0 kernels: the AVX-512 VNNI Q8P interface of forward.c on CPUs without AVX-512.
 *
 * Weights are repacked once at load ("Q8A"): a group of 8 rows (one YMM lane per row), per activation group:
 *   gs/4 steps of 32 bytes: lane r, byte j = W[8*rg + r][gs*g + 4*st + j] (signed int8)
 *   then 8 fp32 scales, one per row
 * No horizontal sums, and no weight offset / activation correction. AVX2 has no vpdpbusd: each 4-column step sign-extends
 * w and x to int16 and uses vpmaddwd, so the pair products and their sums are exact (|w*x| <= 16,384; -128 * -128
 * included). Do not replace that with vpmaddubsw's abs(w) / sign(x, w) trick: negating an x of -128 wraps it, and
 * vpmaddubsw saturates its int16 pair sums.
 *
 * The float fold is q8p_fold's (and dot_q8's compiled form), group by group in order, each operation explicitly rounded:
 * val = val + ((ws * xs) * (float) isum), so decode and batched passes agree bit for bit.
 */
#ifndef GWENEDEG_KERNELS_AVX2_H
#define GWENEDEG_KERNELS_AVX2_H

#if defined(__AVX2__) && !defined(GWENEDEG_GENERIC) && !defined(GWENEDEG_Q8X)
#include <immintrin.h>
#include <stdint.h>
#include <string.h>

#if defined(__GNUC__) && !defined(__clang__)
#define Q8A_EXACT __attribute__((optimize("fp-contract=off", "no-associative-math", "no-reciprocal-math")))
#else
#define Q8A_EXACT
#endif
#define GWENEDEG_Q8X 1
#define GWENEDEG_Q8A 1
#define Q8A_ROWS 8
#define Q8A_GROUP(gs) (Q8A_ROWS * (gs) + Q8A_ROWS * 4) // bytes per (8-row group, activation group)
#define Q8A_C 6       // activation rows per inner tile
#define Q8A_NB 64     // activation rows per work item (weight tile reuse)

#define Q8X_GROUP Q8A_GROUP
#define Q8X_BLOCK_STRIDE(gs) (2 * Q8A_GROUP(gs)) // bytes per 16-row loader block: two Q8A groups
#define q8x_size q8a_size
#define q8x_ok q8a_ok
#define q8x_pack_blocks q8a_pack_blocks
#define q8x_gemv_corr q8a_gemv_corr
#define q8x_gemv_rows q8a_gemv_rows
#define q8x_gemm_item q8a_gemm_item
#define kqx_nb q8a_nb

static inline size_t q8a_size(int d, int k, int gs) { return (size_t)(d / Q8A_ROWS) * (k / gs) * Q8A_GROUP(gs); }
static inline int q8a_ok(int d, int k, int gs) {
    return (gs == 32 || gs == 64) && d > 0 && k > 0 && d % 16 == 0 && k % gs == 0;
}

static void q8a_pack_blocks(uint8_t *pk, const int8_t *q, const float *s, int nblk, int k, int gs) {
    // nblk 16-row blocks (the loader's split): two 8-row groups each. The same bytes as q / s, only interleaved
    int ng = k / gs;
    for (int rb = 0; rb < nblk; rb++)
        for (int half = 0; half < 2; half++) {
            int rg = 2 * rb + half;
            for (int g = 0; g < ng; g++) {
                uint8_t *o = pk + ((size_t)rg * ng + g) * Q8A_GROUP(gs);
                for (int st = 0; st < gs / 4; st++)
                    for (int r = 0; r < Q8A_ROWS; r++)
                        memcpy(o + st * 32 + r * 4, q + (size_t)(Q8A_ROWS * rg + r) * k + g * gs + 4 * st, 4);
                for (int r = 0; r < Q8A_ROWS; r++)
                    memcpy(o + Q8A_ROWS * gs + 4 * r, s + (size_t)(Q8A_ROWS * rg + r) * ng + g, 4);
            }
        }
}

static inline __m256i q8a_step(__m256i w, const int8_t *x) {
    // exact signed 4-column step, broadcast over the 8 weight-row lanes. Sign-extend to int16 and use
    // vpmaddwd: |w * x| <= 16,384 fits, and -128 * -128 is positive (a vpmaddubsw abs/sign trick loses
    // that case, since -x wraps to -128). Each row's two pair sums are joined in natural row order.
    int32_t v;
    memcpy(&v, x, 4);
    __m256i xv = _mm256_set1_epi32(v);
    __m128i xl = _mm256_castsi256_si128(xv), xh = _mm256_extracti128_si256(xv, 1);
    __m256i p0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(w)), _mm256_cvtepi8_epi16(xl));
    __m256i p1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(w, 1)), _mm256_cvtepi8_epi16(xh));
    __m256i h = _mm256_hadd_epi32(p0, p1); // [r0 r1 r4 r5 | r2 r3 r6 r7]
    return _mm256_permutevar8x32_epi32(h, _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7));
}

Q8A_EXACT static inline __m256 q8a_fold(__m256 acc, __m256 ws, float xs, __m256i isum) {
    // q8p_fold's chain, no FMA: the generic batched (dot_q8_x4) fold.
    __m256 sc = _mm256_mul_ps(ws, _mm256_set1_ps(xs));
    __m256 p = _mm256_mul_ps(sc, _mm256_cvtepi32_ps(isum));
    return _mm256_add_ps(acc, p);
}

Q8A_EXACT static inline __m256 q8a_fold_gv(__m256 acc, __m256 ws, float xs, __m256i isum) {
    // GCC contracts the single-row generic dot on Haswell, but not dot_q8_x4 or on znver2/3.
#ifdef __haswell__
    __m256 sc = _mm256_mul_ps(ws, _mm256_set1_ps(xs));
    return _mm256_fmadd_ps(sc, _mm256_cvtepi32_ps(isum), acc);
#else
    return q8a_fold(acc, ws, xs, isum);
#endif
}

static inline __attribute__((always_inline)) void q8a_tile(const int RB, const int C, const int GSZ,
                                                          const uint8_t *wp, size_t bstride, int ng,
                                                          const int8_t *x, size_t ldx, const float *xs, size_t ldxs,
                                                          float *out, size_t ldo) {
    // out[c * ldo + 8*r + lane] for RB 8-row groups and C activation rows; no horizontal operations
    __m256 f[2][Q8A_C];
    for (int r = 0; r < RB; r++)
        for (int c = 0; c < C; c++) f[r][c] = _mm256_setzero_ps();
    for (int g = 0; g < ng; g++) {
        const uint8_t *wg = wp + (size_t)g * Q8A_GROUP(GSZ);
        __m256i acc[2][Q8A_C];
        for (int r = 0; r < RB; r++)
            for (int c = 0; c < C; c++) acc[r][c] = _mm256_setzero_si256();
        #pragma GCC unroll 16
        for (int st = 0; st < GSZ / 4; st++) {
            __m256i w[2];
            for (int r = 0; r < RB; r++) w[r] = _mm256_loadu_si256((const __m256i *)(wg + r * bstride + st * 32));
            for (int c = 0; c < C; c++)
                for (int r = 0; r < RB; r++)
                    acc[r][c] = _mm256_add_epi32(acc[r][c], q8a_step(w[r], x + (size_t)c * ldx + g * GSZ + 4 * st));
        }
        for (int r = 0; r < RB; r++) {
            __m256 ws = _mm256_load_ps((const float *)(wg + r * bstride + Q8A_ROWS * GSZ));
            for (int c = 0; c < C; c++) f[r][c] = q8a_fold(f[r][c], ws, xs[(size_t)c * ldxs + g], acc[r][c]);
        }
    }
    for (int r = 0; r < RB; r++)
        for (int c = 0; c < C; c++) _mm256_storeu_ps(out + (size_t)c * ldo + r * Q8A_ROWS, f[r][c]);
}

static void q8a_tile_any(int rb, int c, int gs, const uint8_t *wp, size_t bstride, int ng, const int8_t *x,
                         size_t ldx, const float *xs, size_t ldxs, float *out, size_t ldo) {
    // compile-time group size, row groups (1..2) and activation rows (1..Q8A_C): no spills on the full tile
    #define Q8A_CASE(G, R, CC) case ((G) == 32) * 256 + (R) * 16 + (CC): \
        q8a_tile(R, CC, G, wp, bstride, ng, x, ldx, xs, ldxs, out, ldo); break;
    #define Q8A_CASES(G) \
        Q8A_CASE(G, 1, 1) Q8A_CASE(G, 1, 2) Q8A_CASE(G, 1, 3) Q8A_CASE(G, 1, 4) Q8A_CASE(G, 1, 5) Q8A_CASE(G, 1, 6) \
        Q8A_CASE(G, 2, 1) Q8A_CASE(G, 2, 2) Q8A_CASE(G, 2, 3) Q8A_CASE(G, 2, 4) Q8A_CASE(G, 2, 5) Q8A_CASE(G, 2, 6)
    switch ((gs == 32) * 256 + rb * 16 + c) {
        Q8A_CASES(64)
        Q8A_CASES(32)
        default: break;
    }
    #undef Q8A_CASES
    #undef Q8A_CASE
}

static int q8a_nb(int nb, int ntile, int nt) {
    int nbi = Q8A_NB;
    while (nbi > 4 * Q8A_C && (long)ntile * ((nb + nbi - 1) / nbi) < 6L * nt)
        nbi /= 2;
    return nbi;
}

static void q8a_gemm_item(float *out, int ldo, const uint8_t *wp, int d, int t, int ch, int nbi, const int8_t *xq,
                          const float *xs, int ldx, int nb, int k, int gs, const int32_t *corr) {
    // one 32-row work item of the shared GEMM plan, as two 16-row tiles (Q8A's YMM register budget)
    (void)corr;
    int ng = k / gs, nblk = d / Q8A_ROWS;
    size_t bstride = (size_t)ng * Q8A_GROUP(gs), ldxs = (size_t)ldx / gs;
    int rb0 = t * 4, rb = nblk - rb0 < 4 ? nblk - rb0 : 4;
    int b1 = (ch + 1) * nbi < nb ? (ch + 1) * nbi : nb;
    for (int r0 = 0; r0 < rb; r0 += 2) {
        int nr = rb - r0 < 2 ? rb - r0 : 2;
        const uint8_t *wt = wp + (size_t)(rb0 + r0) * bstride;
        for (int b = ch * nbi; b < b1; b += Q8A_C) {
            int c = b1 - b < Q8A_C ? b1 - b : Q8A_C;
            q8a_tile_any(nr, c, gs, wt, bstride, ng, xq + (size_t)b * ldx, ldx, xs + (size_t)b * ldxs, ldxs,
                         out + (size_t)b * ldo + (size_t)(rb0 + r0) * Q8A_ROWS, ldo);
        }
    }
}

static inline __attribute__((always_inline)) void q8a_gemv_blocks(const int GSZ, float *out, const int8_t *xq,
                                                                const float *xs, const uint8_t *wp, int k,
                                                                int rb0, int rb1) {
    int ng = k / GSZ;
    size_t bstride = (size_t)ng * Q8A_GROUP(GSZ);
    for (int rb = rb0; rb < rb1; rb++) {
        const uint8_t *wb = wp + (size_t)rb * bstride;
        __m256 f = _mm256_setzero_ps();
        for (int g = 0; g < ng; g++) {
            const uint8_t *wg = wb + (size_t)g * Q8A_GROUP(GSZ);
            __m256i a = _mm256_setzero_si256();
            #pragma GCC unroll 8
            for (int st = 0; st < GSZ / 4; st++)
                a = _mm256_add_epi32(a, q8a_step(_mm256_loadu_si256((const __m256i *)(wg + st * 32)),
                                                  xq + (size_t)g * GSZ + 4 * st));
            __m256 ws = _mm256_load_ps((const float *)(wg + Q8A_ROWS * GSZ));
            f = q8a_fold_gv(f, ws, xs[g], a);
        }
        _mm256_storeu_ps(out + (size_t)rb * Q8A_ROWS, f);
    }
}

static void q8a_gemv_rows(float *out, const int8_t *xq, const float *xs, const int32_t *corr, const uint8_t *wp,
                          int k, int gs, int rb0, int rb1) {
    // rb0/rb1 are the shared interface's 16-row blocks; Q8A groups are 8 rows
    (void)corr;
    if (gs == 64) q8a_gemv_blocks(64, out, xq, xs, wp, k, 2 * rb0, 2 * rb1);
    else q8a_gemv_blocks(32, out, xq, xs, wp, k, 2 * rb0, 2 * rb1);
}

static void q8a_gemv_corr(int32_t *corr, const int8_t *xq, int k, int gs) {
    // no +128 offset in Q8A: nothing to precompute
    (void)corr; (void)xq; (void)k; (void)gs;
}

#endif // AVX2, not generic, no AVX-512 Q8X
#endif // GWENEDEG_KERNELS_AVX2_H
