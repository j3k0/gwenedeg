/* AVX2 + FMA Q8_0 kernels: the AVX-512 VNNI Q8P interface of forward.c on CPUs without AVX-512.
 *
 * Weights are repacked once at load ("Q8A"): a group of 8 rows (one YMM lane per row), per activation group:
 *   gs/4 steps of 32 bytes: lane r, byte j = W[8*rg + r][gs*g + 4*st + j] (signed int8)
 *   then 8 fp32 scales, one per row
 * No horizontal sums, and no weight offset / activation correction.
 *
 * Fast path (all real inference: quantize() emits x in [-127, 127], never -128):
 *   vpabsb(w) in [0, 128] x vpsignb(x, w) in [-127, 127] -> max pair sum 2*128*127 = 32,512 <= 32,767
 *   (exact, zero saturation, zero wrap even for w = -128!).
 *   Zero-spill L1d K-blocked 8x8 GEMM microkernel (f[] in L1 stack, acc[8] in YMMs -> 0 spills) and
 *   dual-row-group 16-row GEMV decode (shares x broadcast across 16 rows + software prefetch).
 * Exact fallback (synthetic tests feeding x = -128): sign-extends w and x to int16 and uses vpmaddwd.
 *
 * The entire kernel section shares the same pragma optimize options (fp-contract=off, no-associative-math,
 * no-reciprocal-math) so q8a_fold inlines cleanly with 0 function calls and agrees bit for bit with dot_q8.
 */
#ifndef GWENEDEG_KERNELS_AVX2_H
#define GWENEDEG_KERNELS_AVX2_H

#if defined(__AVX2__) && !defined(GWENEDEG_GENERIC) && !defined(GWENEDEG_Q8X)
#include <immintrin.h>
#include <stdint.h>
#include <string.h>

#define GWENEDEG_Q8X 1
#define GWENEDEG_Q8A 1
#define Q8A_ROWS 8
#define Q8A_GROUP(gs) (Q8A_ROWS * (gs) + Q8A_ROWS * 4) // bytes per (8-row group, activation group)
#define Q8A_C 6       // activation rows per inner tile (6 acc + w + aw + ones + x + tmp = 11 YMM, 0 spills)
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

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off", "no-associative-math", "no-reciprocal-math")
#endif

static inline __m256i q8a_bc4(const int8_t *p) {
    int32_t v;
    memcpy(&v, p, 4);
    return _mm256_set1_epi32(v);
}

static inline int q8a_has_m128(const int8_t *x, int n) {
    const __m256i m128 = _mm256_set1_epi8((char)-128);
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(x + i)), m128)))
            return 1;
    }
    for (; i < n; i++) if (x[i] == -128) return 1;
    return 0;
}

static inline int q8a_all_le31(const int8_t *x, int n) {
    const __m256i p31 = _mm256_set1_epi8(31);
    const __m256i m31 = _mm256_set1_epi8(-31);
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(x + i));
        __m256i c = _mm256_max_epi8(_mm256_min_epi8(v, p31), m31);
        if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, c)) != -1) return 0;
    }
    for (; i < n; i++) if (x[i] > 31 || x[i] < -31) return 0;
    return 1;
}

static inline int32_t q8a_sumx_group(const int8_t *x, int gsz) {
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i s = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, _mm256_loadu_si256((const __m256i *)x)), ones16);
    if (gsz == 64)
        s = _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, _mm256_loadu_si256((const __m256i *)(x + 32))), ones16));
    __m128i lo = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    lo = _mm_add_epi32(lo, _mm_srli_si128(lo, 8));
    lo = _mm_add_epi32(lo, _mm_srli_si128(lo, 4));
    return _mm_cvtsi128_si32(lo);
}

static inline __m256i q8a_dp_fast(__m256i acc, __m256i aw, __m256i w, __m256i xv, __m256i ones) {
    return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, w)), ones));
}

static inline __m256i q8a_step_safe(__m256i w, const int8_t *x) {
    int32_t v;
    memcpy(&v, x, 4);
    __m128i x16 = _mm_cvtepi8_epi16(_mm_set1_epi32(v));
    __m256i xv = _mm256_broadcastsi128_si256(x16);
    __m256i p0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(w)), xv);
    __m256i p1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(w, 1)), xv);
    __m256i h = _mm256_hadd_epi32(p0, p1);
    return _mm256_permutevar8x32_epi32(h, _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7));
}

static inline __attribute__((always_inline)) __m256 q8a_fold(__m256 acc, __m256 ws, float xs, __m256i isum) {
    __m256 sc = _mm256_mul_ps(ws, _mm256_set1_ps(xs));
    __m256 p = _mm256_mul_ps(sc, _mm256_cvtepi32_ps(isum));
    return _mm256_add_ps(acc, p);
}

// Ultra-fast zero-spill 8x8 M=2 deferred-vpmaddwd K-chunk microkernel for |x| <= 31 (--fast-act):
// w_u = w ^ 0x80 in [0, 255], 2*2*255*31 = 31620 <= 32767 (ZERO vpabsb, ZERO vpsignb, 2x fewer vpmaddwd!).
// 0-ULP bit-exact with dot_q8 for all |x| <= 31.
static void __attribute__((noinline)) q8a_kchunk_u8_m2_8(
    const uint8_t *wp, int g0, int g1, int gsz,
    const int8_t *x, size_t ldx, const float *xs, size_t ldxs,
    const int32_t sumx[32][48], float acc[32][8], int a_off) {
    const __m256i x80 = _mm256_set1_epi8((char)0x80);
    const __m256i ones = _mm256_set1_epi16(1);
    const int nst = gsz >> 2;
    const size_t gbytes = (size_t)Q8A_GROUP(gsz);
    const int8_t *xp[8];
    const float *sp[8];
    for (int c = 0; c < 8; c++) {
        xp[c] = x + (size_t)c * ldx;
        sp[c] = xs + (size_t)c * ldxs;
    }
    for (int g = g0; g < g1; g++) {
        const uint8_t *wg = wp + (size_t)g * gbytes;
        size_t xbase = (size_t)g * (size_t)gsz;
        int gl = g - g0;
        __m256i a0 = _mm256_set1_epi32(sumx[a_off + 0][gl]), a1 = _mm256_set1_epi32(sumx[a_off + 1][gl]);
        __m256i a2 = _mm256_set1_epi32(sumx[a_off + 2][gl]), a3 = _mm256_set1_epi32(sumx[a_off + 3][gl]);
        __m256i a4 = _mm256_set1_epi32(sumx[a_off + 4][gl]), a5 = _mm256_set1_epi32(sumx[a_off + 5][gl]);
        __m256i a6 = _mm256_set1_epi32(sumx[a_off + 6][gl]), a7 = _mm256_set1_epi32(sumx[a_off + 7][gl]);
#if defined(__GNUC__) && !defined(__clang__)
        #pragma GCC unroll 1
#endif
        for (int st = 0; st < nst; st += 2) {
            __m256i w0 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(wg + (size_t)st * 32)), x80);
            __m256i w1 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(wg + (size_t)(st + 1) * 32)), x80);
            size_t xo = xbase + (size_t)st * 4;
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q8a_bc4(xp[0] + xo)), _mm256_maddubs_epi16(w1, q8a_bc4(xp[0] + xo + 4))), ones));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q8a_bc4(xp[1] + xo)), _mm256_maddubs_epi16(w1, q8a_bc4(xp[1] + xo + 4))), ones));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q8a_bc4(xp[2] + xo)), _mm256_maddubs_epi16(w1, q8a_bc4(xp[2] + xo + 4))), ones));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q8a_bc4(xp[3] + xo)), _mm256_maddubs_epi16(w1, q8a_bc4(xp[3] + xo + 4))), ones));
            a4 = _mm256_add_epi32(a4, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q8a_bc4(xp[4] + xo)), _mm256_maddubs_epi16(w1, q8a_bc4(xp[4] + xo + 4))), ones));
            a5 = _mm256_add_epi32(a5, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q8a_bc4(xp[5] + xo)), _mm256_maddubs_epi16(w1, q8a_bc4(xp[5] + xo + 4))), ones));
            a6 = _mm256_add_epi32(a6, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q8a_bc4(xp[6] + xo)), _mm256_maddubs_epi16(w1, q8a_bc4(xp[6] + xo + 4))), ones));
            a7 = _mm256_add_epi32(a7, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q8a_bc4(xp[7] + xo)), _mm256_maddubs_epi16(w1, q8a_bc4(xp[7] + xo + 4))), ones));
        }
        __m256 ws = _mm256_loadu_ps((const float *)(wg + (size_t)Q8A_ROWS * (size_t)gsz));
        _mm256_storeu_ps(acc[a_off + 0], q8a_fold(_mm256_loadu_ps(acc[a_off + 0]), ws, sp[0][g], a0));
        _mm256_storeu_ps(acc[a_off + 1], q8a_fold(_mm256_loadu_ps(acc[a_off + 1]), ws, sp[1][g], a1));
        _mm256_storeu_ps(acc[a_off + 2], q8a_fold(_mm256_loadu_ps(acc[a_off + 2]), ws, sp[2][g], a2));
        _mm256_storeu_ps(acc[a_off + 3], q8a_fold(_mm256_loadu_ps(acc[a_off + 3]), ws, sp[3][g], a3));
        _mm256_storeu_ps(acc[a_off + 4], q8a_fold(_mm256_loadu_ps(acc[a_off + 4]), ws, sp[4][g], a4));
        _mm256_storeu_ps(acc[a_off + 5], q8a_fold(_mm256_loadu_ps(acc[a_off + 5]), ws, sp[5][g], a5));
        _mm256_storeu_ps(acc[a_off + 6], q8a_fold(_mm256_loadu_ps(acc[a_off + 6]), ws, sp[6][g], a6));
        _mm256_storeu_ps(acc[a_off + 7], q8a_fold(_mm256_loadu_ps(acc[a_off + 7]), ws, sp[7][g], a7));
    }
}

// Fast zero-spill 8x6 K-chunk microkernel (for x in [-127, 127]): 6 acc + w + aw + ones + x + tmp = 11 YMM!
// Strict g0..g1 order guarantees 0-ULP bit-exactness with dot_q8.
static void __attribute__((noinline)) q8a_kchunk_fast_6(
    const uint8_t *wp, int g0, int g1, int gsz,
    const int8_t *x, size_t ldx, const float *xs, size_t ldxs,
    float acc[32][8], int a_off) {
    const __m256i ones = _mm256_set1_epi16(1);
    const int nst = gsz >> 2;
    const size_t gbytes = (size_t)Q8A_GROUP(gsz);
    const int8_t *xp0 = x + (size_t)0 * ldx, *xp1 = x + (size_t)1 * ldx;
    const int8_t *xp2 = x + (size_t)2 * ldx, *xp3 = x + (size_t)3 * ldx;
    const int8_t *xp4 = x + (size_t)4 * ldx, *xp5 = x + (size_t)5 * ldx;
    const float *sp0 = xs + (size_t)0 * ldxs, *sp1 = xs + (size_t)1 * ldxs;
    const float *sp2 = xs + (size_t)2 * ldxs, *sp3 = xs + (size_t)3 * ldxs;
    const float *sp4 = xs + (size_t)4 * ldxs, *sp5 = xs + (size_t)5 * ldxs;
    for (int g = g0; g < g1; g++) {
        const uint8_t *wg = wp + (size_t)g * gbytes;
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
        __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256();
        size_t xbase = (size_t)g * (size_t)gsz;
        for (int st = 0; st < nst; st++) {
            __m256i w = _mm256_loadu_si256((const __m256i *)(wg + (size_t)st * 32));
            __m256i aw = _mm256_abs_epi8(w);
            size_t xo = xbase + (size_t)st * 4;
            a0 = q8a_dp_fast(a0, aw, w, q8a_bc4(xp0 + xo), ones);
            a1 = q8a_dp_fast(a1, aw, w, q8a_bc4(xp1 + xo), ones);
            a2 = q8a_dp_fast(a2, aw, w, q8a_bc4(xp2 + xo), ones);
            a3 = q8a_dp_fast(a3, aw, w, q8a_bc4(xp3 + xo), ones);
            a4 = q8a_dp_fast(a4, aw, w, q8a_bc4(xp4 + xo), ones);
            a5 = q8a_dp_fast(a5, aw, w, q8a_bc4(xp5 + xo), ones);
        }
        __m256 ws = _mm256_loadu_ps((const float *)(wg + (size_t)Q8A_ROWS * (size_t)gsz));
        _mm256_storeu_ps(acc[a_off + 0], q8a_fold(_mm256_loadu_ps(acc[a_off + 0]), ws, sp0[g], a0));
        _mm256_storeu_ps(acc[a_off + 1], q8a_fold(_mm256_loadu_ps(acc[a_off + 1]), ws, sp1[g], a1));
        _mm256_storeu_ps(acc[a_off + 2], q8a_fold(_mm256_loadu_ps(acc[a_off + 2]), ws, sp2[g], a2));
        _mm256_storeu_ps(acc[a_off + 3], q8a_fold(_mm256_loadu_ps(acc[a_off + 3]), ws, sp3[g], a3));
        _mm256_storeu_ps(acc[a_off + 4], q8a_fold(_mm256_loadu_ps(acc[a_off + 4]), ws, sp4[g], a4));
        _mm256_storeu_ps(acc[a_off + 5], q8a_fold(_mm256_loadu_ps(acc[a_off + 5]), ws, sp5[g], a5));
    }
}

static void __attribute__((noinline)) q8a_kchunk_fast_rem(
    const uint8_t *wp, int g0, int g1, int gsz, int nc,
    const int8_t *x, size_t ldx, const float *xs, size_t ldxs,
    float acc[32][8], int a_off) {
    const __m256i ones = _mm256_set1_epi16(1);
    const int nst = gsz >> 2;
    const size_t gbytes = (size_t)Q8A_GROUP(gsz);
    for (int g = g0; g < g1; g++) {
        const uint8_t *wg = wp + (size_t)g * gbytes;
        __m256i a[7];
        for (int c = 0; c < nc; c++) a[c] = _mm256_setzero_si256();
        size_t xbase = (size_t)g * (size_t)gsz;
        for (int st = 0; st < nst; st++) {
            __m256i w = _mm256_loadu_si256((const __m256i *)(wg + (size_t)st * 32));
            __m256i aw = _mm256_abs_epi8(w);
            size_t xo = xbase + (size_t)st * 4;
            for (int c = 0; c < nc; c++)
                a[c] = q8a_dp_fast(a[c], aw, w, q8a_bc4(x + (size_t)c * ldx + xo), ones);
        }
        __m256 ws = _mm256_loadu_ps((const float *)(wg + (size_t)Q8A_ROWS * (size_t)gsz));
        for (int c = 0; c < nc; c++)
            _mm256_storeu_ps(acc[a_off + c], q8a_fold(_mm256_loadu_ps(acc[a_off + c]), ws, xs[(size_t)c * ldxs + g], a[c]));
    }
}

static void __attribute__((noinline)) q8a_kchunk_safe_rem(
    const uint8_t *wp, int g0, int g1, int gsz, int nc,
    const int8_t *x, size_t ldx, const float *xs, size_t ldxs,
    float acc[32][8], int a_off) {
    const int nst = gsz >> 2;
    const size_t gbytes = (size_t)Q8A_GROUP(gsz);
    for (int g = g0; g < g1; g++) {
        const uint8_t *wg = wp + (size_t)g * gbytes;
        __m256i a[8];
        for (int c = 0; c < nc; c++) a[c] = _mm256_setzero_si256();
        size_t xbase = (size_t)g * (size_t)gsz;
        for (int st = 0; st < nst; st++) {
            __m256i w = _mm256_loadu_si256((const __m256i *)(wg + (size_t)st * 32));
            size_t xo = xbase + (size_t)st * 4;
            for (int c = 0; c < nc; c++)
                a[c] = _mm256_add_epi32(a[c], q8a_step_safe(w, x + (size_t)c * ldx + xo));
        }
        __m256 ws = _mm256_loadu_ps((const float *)(wg + (size_t)Q8A_ROWS * (size_t)gsz));
        for (int c = 0; c < nc; c++)
            _mm256_storeu_ps(acc[a_off + c], q8a_fold(_mm256_loadu_ps(acc[a_off + c]), ws, xs[(size_t)c * ldxs + g], a[c]));
    }
}

static int q8a_nb(int nb, int ntile, int nt) {
    int nbi = Q8A_NB;
    while (nbi > 4 * Q8A_C && (long)ntile * ((nb + nbi - 1) / nbi) < 6L * nt)
        nbi /= 2;
    return nbi;
}

static void q8a_gemm_item(float *out, int ldo, const uint8_t *wp, int d, int t, int ch, int nbi, const int8_t *xq,
                          const float *xs, int ldx, int nb, int k, int gs, const int32_t *corr) {
    // one 32-row work item of the shared GEMM plan, processed as 4 L1d K-blocked 8-row groups
    (void)corr;
    int ng = k / gs, nblk = d / Q8A_ROWS;
    size_t bstride = (size_t)ng * Q8A_GROUP(gs), ldxs = (size_t)ldx / gs;
    int rb0 = t * 4, rb = nblk - rb0 < 4 ? nblk - rb0 : 4;
    int b0 = ch * nbi;
    int b1 = b0 + nbi < nb ? b0 + nbi : nb;
    int m128 = 0, le31 = 1;
    for (int b = b0; b < b1; b++) {
        const int8_t *xb = xq + (size_t)b * ldx;
        if (le31 && !q8a_all_le31(xb, k)) le31 = 0;
        if (!le31 && !m128 && q8a_has_m128(xb, k)) { m128 = 1; break; }
    }
    // L1d K-blocking: G_BLK * Q8A_GROUP(gs) ~ 14 KB (100% L1-resident across T_BLK tokens!)
    const int G_BLK = (gs == 32) ? 48 : 24;
    const int T_BLK = le31 ? 32 : 24;
    float acc[32][8] __attribute__((aligned(32)));
    int32_t sumx[32][48];
    if (le31) {
        // Compute -128 * sum(x) once per (tb, g0) block across all rb=4 row-groups!
        for (int tb = b0; tb < b1; tb += T_BLK) {
            int tbn = b1 - tb < T_BLK ? b1 - tb : T_BLK;
            float acc4[4][32][8] __attribute__((aligned(32)));
            for (int r0 = 0; r0 < rb; r0++) memset(acc4[r0], 0, (size_t)tbn * 8 * sizeof(float));
            for (int g0 = 0; g0 < ng; g0 += G_BLK) {
                int g1 = g0 + G_BLK < ng ? g0 + G_BLK : ng;
                int n8 = tbn & ~7;
                for (int c = 0; c < n8; c++) {
                    const int8_t *xc = xq + (size_t)(tb + c) * ldx;
                    for (int g = g0; g < g1; g++)
                        sumx[c][g - g0] = -128 * q8a_sumx_group(xc + (size_t)g * (size_t)gs, gs);
                }
                for (int r0 = 0; r0 < rb; r0++) {
                    const uint8_t *wt = wp + (size_t)(rb0 + r0) * bstride;
                    int to = 0;
                    for (; to + 8 <= tbn; to += 8)
                        q8a_kchunk_u8_m2_8(wt, g0, g1, gs, xq + (size_t)(tb + to) * ldx, ldx,
                                           xs + (size_t)(tb + to) * ldxs, ldxs, sumx, acc4[r0], to);
                    if (to < tbn)
                        q8a_kchunk_fast_rem(wt, g0, g1, gs, tbn - to, xq + (size_t)(tb + to) * ldx, ldx,
                                            xs + (size_t)(tb + to) * ldxs, ldxs, acc4[r0], to);
                }
            }
            for (int r0 = 0; r0 < rb; r0++) {
                float *ob_row = out + (size_t)(rb0 + r0) * Q8A_ROWS;
                for (int c = 0; c < tbn; c++)
                    _mm256_storeu_ps(ob_row + (size_t)(tb + c) * ldo, _mm256_load_ps(acc4[r0][c]));
            }
        }
        return;
    }
    for (int r0 = 0; r0 < rb; r0++) {
        const uint8_t *wt = wp + (size_t)(rb0 + r0) * bstride;
        float *ob_row = out + (size_t)(rb0 + r0) * Q8A_ROWS;
        for (int tb = b0; tb < b1; tb += T_BLK) {
            int tbn = b1 - tb < T_BLK ? b1 - tb : T_BLK;
            memset(acc, 0, (size_t)tbn * 8 * sizeof(float));
            for (int g0 = 0; g0 < ng; g0 += G_BLK) {
                int g1 = g0 + G_BLK < ng ? g0 + G_BLK : ng;
                int to = 0;
                if (!m128) {
                    for (; to + 6 <= tbn; to += 6)
                        q8a_kchunk_fast_6(wt, g0, g1, gs, xq + (size_t)(tb + to) * ldx, ldx,
                                          xs + (size_t)(tb + to) * ldxs, ldxs, acc, to);
                    if (to < tbn)
                        q8a_kchunk_fast_rem(wt, g0, g1, gs, tbn - to, xq + (size_t)(tb + to) * ldx, ldx,
                                            xs + (size_t)(tb + to) * ldxs, ldxs, acc, to);
                } else {
                    for (; to < tbn; to += 8) {
                        int nc = tbn - to < 8 ? tbn - to : 8;
                        q8a_kchunk_safe_rem(wt, g0, g1, gs, nc, xq + (size_t)(tb + to) * ldx, ldx,
                                            xs + (size_t)(tb + to) * ldxs, ldxs, acc, to);
                    }
                }
            }
            for (int c = 0; c < tbn; c++)
                _mm256_storeu_ps(ob_row + (size_t)(tb + c) * ldo, _mm256_load_ps(acc[c]));
        }
    }
}

static void __attribute__((noinline)) q8a_gemv_fast_16(
    float *out, const int8_t *xq, const float *xs, const uint8_t *wp, int k, int gs, int rb0, int rb1) {
    // Process 2 8-row groups (16 rows) in lockstep: halves x vpbroadcastd loads and prefetches ahead!
    const __m256i ones = _mm256_set1_epi16(1);
    const int ng = k / gs, nst = gs >> 2;
    const size_t gbytes = (size_t)Q8A_GROUP(gs);
    const size_t bstride = (size_t)ng * gbytes;
    int rb = rb0;
    for (; rb + 2 <= rb1; rb += 2) {
        const uint8_t *wb0 = wp + (size_t)rb * bstride;
        const uint8_t *wb1 = wb0 + bstride;
        __m256 f0 = _mm256_setzero_ps(), f1 = _mm256_setzero_ps();
        for (int g = 0; g < ng; g++) {
            const uint8_t *wg0 = wb0 + (size_t)g * gbytes;
            const uint8_t *wg1 = wb1 + (size_t)g * gbytes;
            if (g + 2 < ng) {
                _mm_prefetch((const char *)(wg0 + 2 * gbytes), _MM_HINT_T0);
                _mm_prefetch((const char *)(wg0 + 2 * gbytes + 128), _MM_HINT_T0);
                _mm_prefetch((const char *)(wg1 + 2 * gbytes), _MM_HINT_T0);
                _mm_prefetch((const char *)(wg1 + 2 * gbytes + 128), _MM_HINT_T0);
            }
            const int8_t *xg = xq + (size_t)g * (size_t)gs;
            __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
            for (int st = 0; st < nst; st++) {
                __m256i xv = q8a_bc4(xg + st * 4);
                __m256i w0 = _mm256_loadu_si256((const __m256i *)(wg0 + (size_t)st * 32));
                __m256i w1 = _mm256_loadu_si256((const __m256i *)(wg1 + (size_t)st * 32));
                a0 = q8a_dp_fast(a0, _mm256_abs_epi8(w0), w0, xv, ones);
                a1 = q8a_dp_fast(a1, _mm256_abs_epi8(w1), w1, xv, ones);
            }
            __m256 ws0 = _mm256_loadu_ps((const float *)(wg0 + (size_t)Q8A_ROWS * (size_t)gs));
            __m256 ws1 = _mm256_loadu_ps((const float *)(wg1 + (size_t)Q8A_ROWS * (size_t)gs));
            f0 = q8a_fold(f0, ws0, xs[g], a0);
            f1 = q8a_fold(f1, ws1, xs[g], a1);
        }
        _mm256_storeu_ps(out + (size_t)rb * Q8A_ROWS, f0);
        _mm256_storeu_ps(out + (size_t)(rb + 1) * Q8A_ROWS, f1);
    }
    for (; rb < rb1; rb++) {
        const uint8_t *wb = wp + (size_t)rb * bstride;
        __m256 f = _mm256_setzero_ps();
        for (int g = 0; g < ng; g++) {
            const uint8_t *wg = wb + (size_t)g * gbytes;
            const int8_t *xg = xq + (size_t)g * (size_t)gs;
            __m256i a = _mm256_setzero_si256();
            for (int st = 0; st < nst; st++) {
                __m256i w = _mm256_loadu_si256((const __m256i *)(wg + (size_t)st * 32));
                a = q8a_dp_fast(a, _mm256_abs_epi8(w), w, q8a_bc4(xg + st * 4), ones);
            }
            __m256 ws = _mm256_loadu_ps((const float *)(wg + (size_t)Q8A_ROWS * (size_t)gs));
            f = q8a_fold(f, ws, xs[g], a);
        }
        _mm256_storeu_ps(out + (size_t)rb * Q8A_ROWS, f);
    }
}

static void __attribute__((noinline)) q8a_gemv_safe(
    float *out, const int8_t *xq, const float *xs, const uint8_t *wp, int k, int gs, int rb0, int rb1) {
    const int ng = k / gs, nst = gs >> 2;
    const size_t gbytes = (size_t)Q8A_GROUP(gs);
    const size_t bstride = (size_t)ng * gbytes;
    for (int rb = rb0; rb < rb1; rb++) {
        const uint8_t *wb = wp + (size_t)rb * bstride;
        __m256 f = _mm256_setzero_ps();
        for (int g = 0; g < ng; g++) {
            const uint8_t *wg = wb + (size_t)g * gbytes;
            __m256i a = _mm256_setzero_si256();
            for (int st = 0; st < nst; st++)
                a = _mm256_add_epi32(a, q8a_step_safe(_mm256_loadu_si256((const __m256i *)(wg + (size_t)st * 32)),
                                                      xq + (size_t)g * (size_t)gs + 4 * st));
            __m256 ws = _mm256_loadu_ps((const float *)(wg + (size_t)Q8A_ROWS * (size_t)gs));
            f = q8a_fold(f, ws, xs[g], a);
        }
        _mm256_storeu_ps(out + (size_t)rb * Q8A_ROWS, f);
    }
}

static void q8a_gemv_rows(float *out, const int8_t *xq, const float *xs, const int32_t *corr, const uint8_t *wp,
                          int k, int gs, int rb0, int rb1) {
    // rb0/rb1 are the shared interface's 16-row blocks; Q8A groups are 8 rows
    (void)corr;
    if (!q8a_has_m128(xq, k)) q8a_gemv_fast_16(out, xq, xs, wp, k, gs, 2 * rb0, 2 * rb1);
    else                      q8a_gemv_safe(out, xq, xs, wp, k, gs, 2 * rb0, 2 * rb1);
}

static void q8a_gemv_corr(int32_t *corr, const int8_t *xq, int k, int gs) {
    // no +128 offset in Q8A: nothing to precompute
    (void)corr; (void)xq; (void)k; (void)gs;
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

/* ---------------------------------------------------------------------------------------------
 * fp32 / bf16 / f16 multi-query attention (AVX2 + FMA + F16C), 0-ULP bit-identical to att512_kv
 * and forward.c's attention_vec. Eliminates scalar kv_block_f32 conversion copies and shares K/V
 * loads across up to ATT256_G = 4 query vectors per group with zero YMM stack spills.
 */
#if defined(ATT_T) && defined(__FMA__) && defined(__F16C__) && !defined(GWENEDEG_ATT512) && !defined(GWENEDEG_ATT256)
#define GWENEDEG_ATT256 1
#include <float.h>

#define ATT256_NV 4     // max query vectors per group (4 x 2 YMM = 8 accs -> 0 spills!)
#define ATT256_HDMAX 256
#ifndef ATT256_BC
#define ATT256_BC 2     // blocks per step of a long range's sweep
#endif
#ifndef ATT256_G
#define ATT256_G 4
#endif

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off", "no-associative-math", "no-reciprocal-math")
#endif

static inline __m256 att256_exp(__m256 x) {
    x = _mm256_max_ps(x, _mm256_set1_ps(ATT_EXP_MIN));
    __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(ATT_LOG2E)),
                               _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fmadd_ps(n, _mm256_set1_ps(-ATT_LN2_HI), x);
    r = _mm256_fmadd_ps(n, _mm256_set1_ps(-ATT_LN2_LO), r);
    __m256 z = _mm256_mul_ps(r, r);
    __m256 y = _mm256_set1_ps(ATT_P0);
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(ATT_P1));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(ATT_P2));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(ATT_P3));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(ATT_P4));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(ATT_P5));
    y = _mm256_fmadd_ps(y, z, r);
    y = _mm256_add_ps(y, _mm256_set1_ps(1.0f));
    __m256i e = _mm256_slli_epi32(_mm256_cvtps_epi32(n), 23);
    return _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(y), e));
}

static inline float att256_sum16(__m256 lo, __m256 hi) {
    // exact binary reduction tree matching att512_sum16 and attention_vec: +8, +4, +2, +1
    __m256 s8 = _mm256_add_ps(lo, hi);
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    return _mm_cvtss_f32(s1);
}

static inline float att256_max8(__m256 v) {
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    __m128 m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    __m128 m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1));
    return _mm_cvtss_f32(m1);
}

static inline __m256 att256_bf_lo(__m256i v) { return _mm256_castsi256_ps(_mm256_slli_epi32(v, 16)); }
static inline __m256 att256_bf_hi(__m256i v) {
    return _mm256_castsi256_ps(_mm256_and_si256(v, _mm256_set1_epi32((int)0xffff0000u)));
}

static inline void att256_ld16(const int KT, const void *p, size_t idx, __m256 *lo, __m256 *hi) {
    if (KT == 2) {
        const uint16_t *hp = (const uint16_t *)p + idx;
        *lo = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)hp));
        *hi = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(hp + 8)));
    } else {
        const float *fp = (const float *)p + idx;
        *lo = _mm256_loadu_ps(fp);
        *hi = _mm256_loadu_ps(fp + 8);
    }
}

static inline __attribute__((always_inline))
void att256_qk_tile(const int NV, const int KT, const float *qt, const void *kt, int hd, __m256 scale, float *s) {
    // 1 tile (16 positions = 2 YMMs) x NV <= 4 queries = 2*NV <= 8 YMM accs (0 spills!).
    for (int i0 = 0; i0 < hd; i0 += ATT_DC) {
        __m256 alo[ATT256_NV], ahi[ATT256_NV];
        for (int r = 0; r < NV; r++) { alo[r] = _mm256_setzero_ps(); ahi[r] = _mm256_setzero_ps(); }
        if (KT == 1) {
            const uint16_t *kb = (const uint16_t *)kt;
            for (int i = i0; i < i0 + ATT_DC; i += 2) {
                const uint16_t *kp = kb + (size_t)i * ATT_T;
                __m256i v0 = _mm256_loadu_si256((const __m256i *)kp);
                __m256i v1 = _mm256_loadu_si256((const __m256i *)(kp + 16));
                __m256 klo0 = att256_bf_lo(v0), khi0 = att256_bf_lo(v1);
                for (int r = 0; r < NV; r++) {
                    __m256 qb = _mm256_set1_ps(qt[i * NV + r]);
                    alo[r] = _mm256_fmadd_ps(klo0, qb, alo[r]);
                    ahi[r] = _mm256_fmadd_ps(khi0, qb, ahi[r]);
                }
                __m256 klo1 = att256_bf_hi(v0), khi1 = att256_bf_hi(v1);
                for (int r = 0; r < NV; r++) {
                    __m256 qb = _mm256_set1_ps(qt[(i + 1) * NV + r]);
                    alo[r] = _mm256_fmadd_ps(klo1, qb, alo[r]);
                    ahi[r] = _mm256_fmadd_ps(khi1, qb, ahi[r]);
                }
            }
        } else {
            for (int i = i0; i < i0 + ATT_DC; i++) {
                __m256 klo, khi;
                att256_ld16(KT, kt, (size_t)i * ATT_T, &klo, &khi);
                for (int r = 0; r < NV; r++) {
                    __m256 qb = _mm256_set1_ps(qt[i * NV + r]);
                    alo[r] = _mm256_fmadd_ps(klo, qb, alo[r]);
                    ahi[r] = _mm256_fmadd_ps(khi, qb, ahi[r]);
                }
            }
        }
        for (int r = 0; r < NV; r++) {
            float *o = s + r * ATT_T;
            __m256 lo = alo[r], hi = ahi[r];
            if (i0 > 0) {
                lo = _mm256_add_ps(_mm256_loadu_ps(o), lo);
                hi = _mm256_add_ps(_mm256_loadu_ps(o + 8), hi);
            }
            if (i0 + ATT_DC == hd) {
                lo = _mm256_mul_ps(lo, scale);
                hi = _mm256_mul_ps(hi, scale);
            }
            _mm256_storeu_ps(o, lo);
            _mm256_storeu_ps(o + 8, hi);
        }
    }
}

#define ATT256_PV_STEP(COND, HALF_BF) do { \
        const float *p_ = s + (size_t)(t >> 4) * NV * ATT_T + (t & 15); \
        size_t vo_ = (size_t)(t / ATT_P) * bs + (size_t)((t % ATT_P) >> 4) * ts + (size_t)(t & 15) * hd + d0; \
        __m256 vv[4]; \
        if (KT == 1) { \
            const uint16_t *vp_ = (const uint16_t *)vt + vo_; \
            if (DW == 4) { \
                __m256i w0_ = _mm256_loadu_si256((const __m256i *)vp_); \
                __m256i w1_ = _mm256_loadu_si256((const __m256i *)(vp_ + 16)); \
                vv[0] = att256_bf_lo(w0_); vv[1] = att256_bf_lo(w1_); \
                vv[2] = att256_bf_hi(w0_); vv[3] = att256_bf_hi(w1_); \
            } else { \
                __m256i w0_ = _mm256_loadu_si256((const __m256i *)(vp_ - (HALF_BF ? 16 : 0))); \
                __m256i w1_ = _mm256_loadu_si256((const __m256i *)(vp_ - (HALF_BF ? 16 : 0) + 16)); \
                vv[0] = (HALF_BF) ? att256_bf_hi(w0_) : att256_bf_lo(w0_); \
                vv[1] = (HALF_BF) ? att256_bf_hi(w1_) : att256_bf_lo(w1_); \
            } \
        } else { \
            for (int u = 0; u < DW; u++) { \
                if (KT == 2) vv[u] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)((const uint16_t *)vt + vo_ + u * 8))); \
                else         vv[u] = _mm256_loadu_ps((const float *)vt + vo_ + u * 8); \
            } \
        } \
        for (int r = 0; r < NV; r++) \
            if (COND) { \
                __m256 pb = _mm256_set1_ps(p_[r * ATT_T]); \
                for (int u = 0; u < DW; u++) \
                    acc[r][u] = _mm256_fmadd_ps(vv[u], pb, acc[r][u]); \
            } \
    } while (0)

static inline __attribute__((always_inline))
void att256_pv(const int NV, const int DW, const int KT, const float *s, int nbk, const int *np, const void *vt, size_t ts,
               size_t bs, int hd, const float *inv, float *const *out, int ob, size_t pst) {
    for (int d0 = 0; d0 < hd; d0 += DW * 8) {
        int half_bf = (KT == 1 && DW == 2) ? ((d0 >> 4) & 1) : 0;
        for (int j = 0; j < nbk; j++) {
            int tb = j * ATT_P, nmin = tb + ATT_P, nmax = tb;
            for (int r = 0; r < NV; r++) {
                int e = np[r] < tb + ATT_P ? np[r] : tb + ATT_P;
                nmin = e < nmin ? e : nmin;
                nmax = e > nmax ? e : nmax;
            }
            if (inv) { nmin = np[0]; nmax = np[0]; for (int r = 1; r < NV; r++) { nmin = np[r] < nmin ? np[r] : nmin; nmax = np[r] > nmax ? np[r] : nmax; } }
            __m256 acc[ATT256_NV][4];
            for (int r = 0; r < NV; r++)
                for (int u = 0; u < DW; u++)
                    acc[r][u] = _mm256_setzero_ps();
            int t = tb;
            if (!half_bf) {
                for (; t < nmin; t++) ATT256_PV_STEP(1, 0);
                for (; t < nmax; t++) ATT256_PV_STEP(t < np[r], 0);
            } else {
                for (; t < nmin; t++) ATT256_PV_STEP(1, 1);
                for (; t < nmax; t++) ATT256_PV_STEP(t < np[r], 1);
            }
            for (int r = 0; r < NV; r++) {
                if (!inv) {
                    if (np[r] > tb)
                        for (int u = 0; u < DW; u++)
                            _mm256_storeu_ps(out[r] + (size_t)(ob + j) * pst + d0 + u * 8, acc[r][u]);
                    continue;
                }
                __m256 iv = _mm256_set1_ps(inv[r]);
                for (int u = 0; u < DW; u++)
                    _mm256_storeu_ps(out[r] + d0 + u * 8, _mm256_mul_ps(acc[r][u], iv));
            }
        }
    }
}
#undef ATT256_PV_STEP

static inline __attribute__((always_inline))
void att256_group_t(const int KT, int nv, const float *const *q, float *const *out, float *const *part, const int *np,
                    int b0, int b1, const void *kt0, const void *vt0, size_t bs, int hd, float scale, float *s) {
    size_t pst = ATT_PSTRIDE(hd), ts = (size_t)ATT_T * hd, o0 = (size_t)b0 * bs, esz = KT ? 2 : 4;
    int npr[ATT256_NV], nmax = 0;
    for (int r = 0; r < nv; r++) {
        int n = np[r] - b0 * ATT_P, e = (b1 - b0) * ATT_P;
        npr[r] = n < 0 ? 0 : n < e ? n : e;
        nmax = npr[r] > nmax ? npr[r] : nmax;
    }
    const char *kt = (const char *)kt0 + o0 * esz, *vt = (const char *)vt0 + o0 * esz;
    int ntl = (nmax + ATT_T - 1) / ATT_T, nbk = part ? (nmax + ATT_P - 1) / ATT_P : 1;
    float qt[ATT256_HDMAX * ATT256_NV] __attribute__((aligned(32)));
    for (int i = 0; i < hd; i++)
        for (int r = 0; r < nv; r++)
            qt[i * nv + r] = q[r][i];
    __m256 sc = _mm256_set1_ps(scale);

    // scores
    for (int tb = 0; tb < ntl; tb++) {
        const void *kt_tb = kt + ((size_t)(tb / ATT_PT) * bs + (size_t)(tb % ATT_PT) * ts) * esz;
        float *s_tb = s + (size_t)tb * nv * ATT_T;
        switch (nv) {
        case 1: att256_qk_tile(1, KT, qt, kt_tb, hd, sc, s_tb); break;
        case 2: att256_qk_tile(2, KT, qt, kt_tb, hd, sc, s_tb); break;
        case 3: att256_qk_tile(3, KT, qt, kt_tb, hd, sc, s_tb); break;
        case 4: att256_qk_tile(4, KT, qt, kt_tb, hd, sc, s_tb); break;
        default: break;
        }
    }

    // softmax per vector and block
    float inv[ATT256_NV];
    size_t st = (size_t)nv * ATT_T;
    const __m256i idx_lo = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i idx_hi = _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15);
    const __m256 neg_max = _mm256_set1_ps(-FLT_MAX);
    for (int r = 0; r < nv; r++)
        for (int j = 0; j < nbk; j++) {
            int n = npr[r] - j * ATT_P;
            if (n <= 0) break;
            n = n < ATT_P || !part ? n : ATT_P;
            int nt = (n + ATT_T - 1) / ATT_T;
            int rem = n - (nt - 1) * ATT_T;
            float *sr = s + r * ATT_T + (size_t)j * (ATT_P / ATT_T) * st;
            __m256i vrem = _mm256_set1_epi32(rem);
            __m256 mlo = _mm256_castsi256_ps(_mm256_cmpgt_epi32(vrem, idx_lo));
            __m256 mhi = _mm256_castsi256_ps(_mm256_cmpgt_epi32(vrem, idx_hi));
            __m256 mx0 = neg_max, mx1 = neg_max;
            for (int tb = 0; tb < nt - 1; tb++) {
                mx0 = _mm256_max_ps(mx0, _mm256_loadu_ps(sr + tb * st));
                mx1 = _mm256_max_ps(mx1, _mm256_loadu_ps(sr + tb * st + 8));
            }
            mx0 = _mm256_max_ps(mx0, _mm256_blendv_ps(neg_max, _mm256_loadu_ps(sr + (nt - 1) * st), mlo));
            mx1 = _mm256_max_ps(mx1, _mm256_blendv_ps(neg_max, _mm256_loadu_ps(sr + (nt - 1) * st + 8), mhi));
            float mv = att256_max8(_mm256_max_ps(mx0, mx1));
            __m256 m = _mm256_set1_ps(mv);
            __m256 slo = _mm256_setzero_ps(), shi = _mm256_setzero_ps();
            for (int tb = 0; tb < nt; tb++) {
                __m256 elo = att256_exp(_mm256_sub_ps(_mm256_loadu_ps(sr + tb * st), m));
                __m256 ehi = att256_exp(_mm256_sub_ps(_mm256_loadu_ps(sr + tb * st + 8), m));
                if (tb == nt - 1) {
                    elo = _mm256_and_ps(elo, mlo);
                    ehi = _mm256_and_ps(ehi, mhi);
                }
                _mm256_storeu_ps(sr + tb * st, elo);
                _mm256_storeu_ps(sr + tb * st + 8, ehi);
                slo = _mm256_add_ps(slo, elo);
                shi = _mm256_add_ps(shi, ehi);
            }
            float tot = att256_sum16(slo, shi);
            if (part) {
                float *ml = part[r] + (size_t)(b0 + j) * pst + hd;
                ml[0] = mv;
                ml[1] = tot;
            } else {
                inv[r] = 1.0f / tot;
            }
        }

    // weighted sum of V
    switch (nv) {
    case 1: att256_pv(1, 4, KT, s, nbk, npr, vt, ts, bs, hd, part ? NULL : inv, part ? part : out, b0, pst); break;
    case 2: att256_pv(2, 4, KT, s, nbk, npr, vt, ts, bs, hd, part ? NULL : inv, part ? part : out, b0, pst); break;
    case 3: att256_pv(3, 2, KT, s, nbk, npr, vt, ts, bs, hd, part ? NULL : inv, part ? part : out, b0, pst); break;
    case 4: att256_pv(4, 2, KT, s, nbk, npr, vt, ts, bs, hd, part ? NULL : inv, part ? part : out, b0, pst); break;
    default: break;
    }
}

static void __attribute__((noinline)) att256_group_f32(
    int nv, const float *const *q, float *const *out, float *const *part, const int *np, int b0,
    int b1, const void *kt, const void *vt, size_t bs, int hd, float scale, float *s) {
    att256_group_t(0, nv, q, out, part, np, b0, b1, kt, vt, bs, hd, scale, s);
}

static void __attribute__((noinline)) att256_group_bf16(
    int nv, const float *const *q, float *const *out, float *const *part, const int *np, int b0,
    int b1, const void *kt, const void *vt, size_t bs, int hd, float scale, float *s) {
    att256_group_t(1, nv, q, out, part, np, b0, b1, kt, vt, bs, hd, scale, s);
}

static void __attribute__((noinline)) att256_group_f16(
    int nv, const float *const *q, float *const *out, float *const *part, const int *np, int b0,
    int b1, const void *kt, const void *vt, size_t bs, int hd, float scale, float *s) {
    att256_group_t(2, nv, q, out, part, np, b0, b1, kt, vt, bs, hd, scale, s);
}

static inline int att256_ok(int hd) { return hd > 0 && hd % 32 == 0 && hd <= ATT256_HDMAX; }

static void att256_kv(int kvt, int nv, const float *const *q, float *const *out, float *const *part, const int *np, int b0,
                      int b1, const void *kt, const void *vt, size_t bs, int hd, float scale, float *s) {
    if (part && b1 - b0 > ATT256_BC) {
        for (int c0 = b0; c0 < b1; c0 += ATT256_BC)
            att256_kv(kvt, nv, q, out, part, np, c0, c0 + ATT256_BC < b1 ? c0 + ATT256_BC : b1, kt, vt, bs, hd, scale, s);
        return;
    }
    int ng = (nv + ATT256_G - 1) / ATT256_G;
    for (int g = 0, r0 = 0; g < ng; g++) {
        int n = (nv - r0 + ng - g - 1) / (ng - g);
        if (kvt == KV_BF16)
            att256_group_bf16(n, q + r0, out ? out + r0 : NULL, part ? part + r0 : NULL, np + r0, b0, b1, kt, vt, bs, hd, scale, s);
        else if (kvt == KV_F16)
            att256_group_f16(n, q + r0, out ? out + r0 : NULL, part ? part + r0 : NULL, np + r0, b0, b1, kt, vt, bs, hd, scale, s);
        else
            att256_group_f32(n, q + r0, out ? out + r0 : NULL, part ? part + r0 : NULL, np + r0, b0, b1, kt, vt, bs, hd, scale, s);
        r0 += n;
    }
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
#endif // ATT_T && __FMA__ && __F16C__ && !GWENEDEG_ATT512

#endif // AVX2, not generic, no AVX-512 Q8X
#endif // GWENEDEG_KERNELS_AVX2_H
