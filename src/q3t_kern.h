/* Q3T: SIMD-Native Pre-Tiled 3-Bit Weight Format & Microkernels
 *
 * Designed for direct mmap streaming with ZERO load-time repack on both
 * AVX-512 VNNI (+BW+VL) and AVX2 (+FMA+F16C), with 100% 0-ULP bit-exactness
 * across AVX-512, AVX2, scalar, and all batch sizes (nb = 1, 2, 3, ..., 512+).
 *
 * Tile geometry: 16 rows x 64 cols = 1024 weights per tile (two 32-weight groups).
 *   - d0[16]     :  32 bytes (FP16 scales for cols  0..31, rows 0..15)
 *   - d1[16]     :  32 bytes (FP16 scales for cols 32..63, rows 0..15)
 *   - ql0[2][64] : 128 bytes (Group 0 low  2 bits; p=0 cols 0..15, p=1 cols 16..31)
 *   - qh0[64]    :  64 bytes (Group 0 high 1 bit;  bit s = col 4*s + lane, s=0..7)
 *   - ql1[2][64] : 128 bytes (Group 1 low  2 bits; p=0 cols 32..47, p=1 cols 48..63)
 *   - qh1[64]    :  64 bytes (Group 1 high 1 bit;  bit s = col 32+4*s + lane, s=0..7)
 * Total: 448 bytes = 7 x 64-byte cache lines = 3.50 bits/weight.
 *
 * Dual-LUT vpshufb bit-unpacking (zero mask registers, zero horizontal reduction):
 *   Each byte idx64 = rm*4 + lane (rm=0..15, lane=0..3) stores:
 *     - ql[s>>2][idx64] bits [2*(s&3)+1 : 2*(s&3)] = low 2 bits of weight (rm, grp*32 + 4*s + lane)
 *     - qh[idx64] bit s                            = high 1 bit of weight (rm, grp*32 + 4*s + lane)
 *   Extracting a 2-bit pair from qh into bits [3:2] (hp = (qh >> shift) & 0x0C) serves TWO
 *   consecutive sub-chunks (s = 2k and s = 2k+1):
 *     - lut_b2[16] indexes using bit 2 as MSB and ignores bit 3
 *     - lut_b3[16] indexes using bit 3 as MSB and ignores bit 2
 *   On AVX-512 VNNI, vpternlogd(raw_s, 0x03, hp, 0xEA) + vpshufb(lut_b2/b3, idx) unpacks
 *   64 weights in 2 vector instructions with only 3 cache-line loads per 512 weights!
 */
#ifndef GWENEDEG_Q3T_KERN_H
#define GWENEDEG_Q3T_KERN_H

#include "q4t_kern.h"

#ifndef GGML_Q3T
#define GGML_Q3T         201
#endif
#define Q3T_MAGIC_0      'Q'
#define Q3T_MAGIC_1      '3'
#define Q3T_MAGIC_2      'T'
#define Q3T_MAGIC_3      '\0'
#define Q3T_VERSION      1

#define Q3T_FLAG_CUSTOM_LUT 1u

#define Q3T_TILE_M       16
#define Q3T_TILE_K       64
#define Q3T_GROUP_K      32
#define Q3T_TILE_BYTES   448

/* Default 8-entry signed int8 codebook: optimal 3-bit Gaussian Lloyd-Max centroids
 * (+/-0.2451, +/-0.7560, +/-1.3440, +/-2.1520) scaled to [-127, +127]. */
static const int8_t q3t_default_lut[8] = {
    -127, -79, -45, -14, 14, 45, 79, 127
};

typedef struct __attribute__((aligned(64))) {
    uint8_t  magic[4];
    uint16_t version;
    uint16_t flags;
    uint32_t nrows;
    uint32_t ncols;
    int8_t   lut[8];
    uint8_t  reserved[40];
} Q3tHeader;

typedef struct __attribute__((aligned(64))) {
    uint16_t d0[16];      /* offset   0.. 31: FP16 scales for group 0 (cols  0..31) */
    uint16_t d1[16];      /* offset  32.. 63: FP16 scales for group 1 (cols 32..63) */
    uint8_t  ql0[2][64];  /* offset  64..191: group 0 low 2 bits */
    uint8_t  qh0[64];     /* offset 192..255: group 0 high 1 bit */
    uint8_t  ql1[2][64];  /* offset 256..383: group 1 low 2 bits */
    uint8_t  qh1[64];     /* offset 384..447: group 1 high 1 bit */
} Q3tTile;

_Static_assert(sizeof(Q3tHeader) == 64, "Q3tHeader must be 64 bytes");
_Static_assert(sizeof(Q3tTile) == Q3T_TILE_BYTES, "Q3tTile must be 448 bytes");

static inline int q3t_m_tiles(int m) { return (m + Q3T_TILE_M - 1) / Q3T_TILE_M; }
static inline int q3t_k_tiles(int k) { return (k + Q3T_TILE_K - 1) / Q3T_TILE_K; }

static inline size_t q3t_tensor_bytes(int m, int k) {
    return sizeof(Q3tHeader) + (size_t)q3t_m_tiles(m) * (size_t)q3t_k_tiles(k) * sizeof(Q3tTile);
}

static inline const Q3tTile *q3t_tiles(const uint8_t *buf) {
    return (const Q3tTile *)(buf + sizeof(Q3tHeader));
}

static inline Q3tTile *q3t_tiles_mut(uint8_t *buf) {
    return (Q3tTile *)(buf + sizeof(Q3tHeader));
}

/* Initialize a Q3T tensor header (zeroes tile payload). */
static inline void q3t_init_header(uint8_t *buf, int nrows, int ncols, const int8_t *lut) {
    Q3tHeader *H = (Q3tHeader *)buf;
    memset(H, 0, sizeof(Q3tHeader));
    H->magic[0] = Q3T_MAGIC_0;
    H->magic[1] = Q3T_MAGIC_1;
    H->magic[2] = Q3T_MAGIC_2;
    H->magic[3] = Q3T_MAGIC_3;
    H->version  = Q3T_VERSION;
    if (lut) {
        H->flags = Q3T_FLAG_CUSTOM_LUT;
        memcpy(H->lut, lut, 8);
    } else {
        H->flags = 0;
        memcpy(H->lut, q3t_default_lut, 8);
    }
    H->nrows = (uint32_t)nrows;
    H->ncols = (uint32_t)ncols;
    memset(buf + sizeof(Q3tHeader), 0, q3t_tensor_bytes(nrows, ncols) - sizeof(Q3tHeader));
}

/* Pack one row's pre-quantized 3-bit indices (0..7, len = k) and FP16 scales (len = k/32). */
static inline void q3t_pack_row_q3(uint8_t *buf, int r, int k,
                                   const uint16_t *d_f16, const uint8_t *q3_idx) {
    Q3tTile *tiles = q3t_tiles_mut(buf);
    int kt_n = q3t_k_tiles(k);
    int mt = r / Q3T_TILE_M;
    int rm = r % Q3T_TILE_M;
    for (int kt = 0; kt < kt_n; kt++) {
        Q3tTile *T = &tiles[(size_t)mt * kt_n + kt];
        int c_base = kt * Q3T_TILE_K;
        int g0 = c_base / Q3T_GROUP_K;
        T->d0[rm] = (c_base < k) ? d_f16[g0] : 0;
        T->d1[rm] = (c_base + 32 < k) ? d_f16[g0 + 1] : 0;
        for (int lane = 0; lane < 4; lane++) {
            int pos = rm * 4 + lane;
            uint8_t ql0_0 = 0, ql0_1 = 0, qh0 = 0;
            uint8_t ql1_0 = 0, ql1_1 = 0, qh1 = 0;
            for (int s = 0; s < 8; s++) {
                int c0 = c_base + 4 * s + lane;
                uint8_t v0 = (c0 < k) ? (q3_idx[c0] & 7u) : 0u;
                if (s < 4) ql0_0 |= (uint8_t)((v0 & 3u) << (2 * s));
                else       ql0_1 |= (uint8_t)((v0 & 3u) << (2 * (s - 4)));
                qh0 |= (uint8_t)(((v0 >> 2) & 1u) << s);

                int c1 = c_base + 32 + 4 * s + lane;
                uint8_t v1 = (c1 < k) ? (q3_idx[c1] & 7u) : 0u;
                if (s < 4) ql1_0 |= (uint8_t)((v1 & 3u) << (2 * s));
                else       ql1_1 |= (uint8_t)((v1 & 3u) << (2 * (s - 4)));
                qh1 |= (uint8_t)(((v1 >> 2) & 1u) << s);
            }
            T->ql0[0][pos] = ql0_0;
            T->ql0[1][pos] = ql0_1;
            T->qh0[pos]    = qh0;
            T->ql1[0][pos] = ql1_0;
            T->ql1[1][pos] = ql1_1;
            T->qh1[pos]    = qh1;
        }
    }
}

/* Validate one tensor / expert-slice header against the model's shape. */
static inline int q3t_header_ok(const uint8_t *buf, uint32_t nrows, uint32_t ncols) {
    Q3tHeader H;
    memcpy(&H, buf, sizeof(H));
    if (H.magic[0] != Q3T_MAGIC_0 || H.magic[1] != Q3T_MAGIC_1 || H.magic[2] != Q3T_MAGIC_2 ||
        H.magic[3] != Q3T_MAGIC_3 || H.version != Q3T_VERSION || H.nrows != nrows || H.ncols != ncols ||
        (H.flags & ~Q3T_FLAG_CUSTOM_LUT)) return 0;
    for (int i = 0; i < 8; i++) if (H.lut[i] < -127) return 0;
    for (int i = 0; i < 40; i++) if (H.reserved[i]) return 0;
    return 1;
}

/* Dequantize row r to exactly the caller's k floats. */
static inline void q3t_dequant_row(const uint8_t *buf, int r, int k, float *y) {
    const Q3tHeader *H = (const Q3tHeader *)buf;
    const Q3tTile *tiles = q3t_tiles(buf);
    int kt_n = q3t_k_tiles(k);
    int mt = r / Q3T_TILE_M;
    int rm = r % Q3T_TILE_M;
    for (int kt = 0; kt < kt_n; kt++) {
        const Q3tTile *T = &tiles[(size_t)mt * kt_n + kt];
        float d0 = q4t_f16_to_f32(T->d0[rm]);
        float d1 = q4t_f16_to_f32(T->d1[rm]);
        int c_base = kt * Q3T_TILE_K;
        for (int lane = 0; lane < 4; lane++) {
            int pos = rm * 4 + lane;
            uint8_t ql0_0 = T->ql0[0][pos], ql0_1 = T->ql0[1][pos], qh0 = T->qh0[pos];
            uint8_t ql1_0 = T->ql1[0][pos], ql1_1 = T->ql1[1][pos], qh1 = T->qh1[pos];
            for (int s = 0; s < 8; s++) {
                int c0 = c_base + 4 * s + lane;
                if (c0 < k) {
                    uint8_t lo = (s < 4) ? ((ql0_0 >> (2 * s)) & 3u) : ((ql0_1 >> (2 * (s - 4))) & 3u);
                    uint8_t hi = (qh0 >> s) & 1u;
                    y[c0] = (float)H->lut[lo | (hi << 2)] * d0;
                }
                int c1 = c_base + 32 + 4 * s + lane;
                if (c1 < k) {
                    uint8_t lo = (s < 4) ? ((ql1_0 >> (2 * s)) & 3u) : ((ql1_1 >> (2 * (s - 4))) & 3u);
                    uint8_t hi = (qh1 >> s) & 1u;
                    y[c1] = (float)H->lut[lo | (hi << 2)] * d1;
                }
            }
        }
    }
}

/* ============================================================================
 * Scalar Reference Kernel (bit-exact definition of Q3T arithmetic)
 *
 * For each token t, output row r, group g = 0 .. K/32 - 1 in exact order:
 *   dot = sum_{j=0..31} (int32_t)lut[idx(r, 32*g + j)] * (int32_t)qx[t][32*g + j]
 *   ds  = q4t_f16_to_f32(d[g]) * sx[t][g]
 *   acc = acc + ((float)dot * ds)     // NO FMA contraction, NO reassociation
 * ============================================================================ */

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("no-associative-math", "no-reciprocal-math")
#endif

static void q3t_matmul_scalar_range_lim(const uint8_t *wbuf, const Q4tAct *A,
                                        float *out, int ldo, int mt0, int mt1, int m_lim) {
    const Q3tHeader *H = (const Q3tHeader *)wbuf;
    const Q3tTile *tiles = q3t_tiles(wbuf);
    const int m = m_lim < (int)H->nrows ? m_lim : (int)H->nrows;
    const int k = (int)H->ncols;
    const int kt_n = q3t_k_tiles(k);
    const int nb = A->nb;

    for (int mt = mt0; mt < mt1; mt++) {
        int r_base = mt * Q3T_TILE_M;
        int r_lim = (r_base + Q3T_TILE_M <= m) ? Q3T_TILE_M : (m - r_base);
        const Q3tTile *row_tiles = tiles + (size_t)mt * kt_n;
        for (int t = 0; t < nb; t++) {
            const int8_t *qx = A->qx + (size_t)t * A->qx_stride;
            const float  *sx = A->sx + (size_t)t * A->ng_stride;
            float acc[16];
            for (int r = 0; r < 16; r++) acc[r] = 0.0f;

            for (int kt = 0; kt < kt_n; kt++) {
                const Q3tTile *T = &row_tiles[kt];
                int g0 = kt * 2;
                int c_base = kt * 64;

                /* Group 0 */
                {
                    float sx0 = sx[g0];
                    for (int r = 0; r < r_lim; r++) {
                        int32_t dot = 0;
                        for (int lane = 0; lane < 4; lane++) {
                            int pos = r * 4 + lane;
                            uint8_t ql_0 = T->ql0[0][pos], ql_1 = T->ql0[1][pos], qh = T->qh0[pos];
                            for (int s = 0; s < 8; s++) {
                                uint8_t lo = (s < 4) ? ((ql_0 >> (2 * s)) & 3u) : ((ql_1 >> (2 * (s - 4))) & 3u);
                                uint8_t hi = (qh >> s) & 1u;
                                dot += (int32_t)H->lut[lo | (hi << 2)] * (int32_t)qx[c_base + 4 * s + lane];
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
                        for (int lane = 0; lane < 4; lane++) {
                            int pos = r * 4 + lane;
                            uint8_t ql_0 = T->ql1[0][pos], ql_1 = T->ql1[1][pos], qh = T->qh1[pos];
                            for (int s = 0; s < 8; s++) {
                                uint8_t lo = (s < 4) ? ((ql_0 >> (2 * s)) & 3u) : ((ql_1 >> (2 * (s - 4))) & 3u);
                                uint8_t hi = (qh >> s) & 1u;
                                dot += (int32_t)H->lut[lo | (hi << 2)] * (int32_t)qx[c_base + 32 + 4 * s + lane];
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

/* ============================================================================
 * AVX-512 VNNI (+BW+VL) Microkernels
 *   - Dual-LUT vpshufb + vpternlogd(0xEA): 3 loads / 512 weights (25% less DRAM
 *     than Q4T, ~30% less than repacked IQ4_XS/Q4_K), 0 mask regs, 0 hadd.
 *   - GEMV (nb = 1): 2-accumulator (ia + ib) hides vpdpbusd 5-cycle latency.
 *   - GEMM (nb >= 2):
 *       * BN = 8 loop for full blocks AND single-pass rem = 2..7 (eliminates
 *         double/triple weight reads on MTP -G 4 (nb=5) and -G 6 (nb=7) with
 *         tiny L1i footprint!).
 * ============================================================================ */
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512VL__) && !defined(GWENEDEG_GENERIC)

static inline __attribute__((always_inline)) void q3t_build_luts_avx512(
    const int8_t lut[8], __m512i *lut_b2_out, __m512i *lut_b3_out) {
    uint8_t u[8];
    for (int i = 0; i < 8; i++) u[i] = (uint8_t)((uint8_t)lut[i] ^ 0x80u);
    uint8_t b2[16] = {
        u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7],
        u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7]
    };
    uint8_t b3[16] = {
        u[0], u[1], u[2], u[3], u[0], u[1], u[2], u[3],
        u[4], u[5], u[6], u[7], u[4], u[5], u[6], u[7]
    };
    *lut_b2_out = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)b2));
    *lut_b3_out = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)b3));
}

#define Q3T_UNPACK_GROUP_AVX512(QL0, QL1, QH, W0, W1, W2, W3, W4, W5, W6, W7) do { \
    __m512i _qh  = _mm512_loadu_si512((const void *)(QH)); \
    __m512i _hp0 = _mm512_and_si512(_mm512_slli_epi16(_qh, 2), m0c); \
    __m512i _hp1 = _mm512_and_si512(_qh, m0c); \
    __m512i _hp2 = _mm512_and_si512(_mm512_srli_epi16(_qh, 2), m0c); \
    __m512i _hp3 = _mm512_and_si512(_mm512_srli_epi16(_qh, 4), m0c); \
    __m512i _r0  = _mm512_loadu_si512((const void *)(QL0)); \
    (W0) = _mm512_shuffle_epi8(lut_b2, _mm512_ternarylogic_epi32(_r0, m03, _hp0, 0xEA)); \
    (W1) = _mm512_shuffle_epi8(lut_b3, _mm512_ternarylogic_epi32(_mm512_srli_epi16(_r0, 2), m03, _hp0, 0xEA)); \
    (W2) = _mm512_shuffle_epi8(lut_b2, _mm512_ternarylogic_epi32(_mm512_srli_epi16(_r0, 4), m03, _hp1, 0xEA)); \
    (W3) = _mm512_shuffle_epi8(lut_b3, _mm512_ternarylogic_epi32(_mm512_srli_epi16(_r0, 6), m03, _hp1, 0xEA)); \
    __m512i _r1  = _mm512_loadu_si512((const void *)(QL1)); \
    (W4) = _mm512_shuffle_epi8(lut_b2, _mm512_ternarylogic_epi32(_r1, m03, _hp2, 0xEA)); \
    (W5) = _mm512_shuffle_epi8(lut_b3, _mm512_ternarylogic_epi32(_mm512_srli_epi16(_r1, 2), m03, _hp2, 0xEA)); \
    (W6) = _mm512_shuffle_epi8(lut_b2, _mm512_ternarylogic_epi32(_mm512_srli_epi16(_r1, 4), m03, _hp3, 0xEA)); \
    (W7) = _mm512_shuffle_epi8(lut_b3, _mm512_ternarylogic_epi32(_mm512_srli_epi16(_r1, 6), m03, _hp3, 0xEA)); \
} while (0)

static void __attribute__((noinline)) q3t_avx512_gemv_strip(
    const Q3tTile *row_tiles, int kt_n, __m512i lut_b2, __m512i lut_b3,
    const int8_t *qx, const float *sx, const int32_t *sumx32,
    float *ot, int r_lim) {
    const __m512i m03  = _mm512_set1_epi8(0x03);
    const __m512i m0c  = _mm512_set1_epi8(0x0c);
    const __m512i z512 = _mm512_setzero_si512();
    __m512 f_acc = _mm512_setzero_ps();

    for (int kt = 0; kt < kt_n; kt++) {
        const Q3tTile *T = &row_tiles[kt];
        if (kt + 2 < kt_n) {
            const char *pf = (const char *)&row_tiles[kt + 2];
            _mm_prefetch(pf, _MM_HINT_T0);
            _mm_prefetch(pf + 192, _MM_HINT_T0);
            _mm_prefetch(pf + 384, _MM_HINT_T0);
        }
        int g0 = kt * 2;
        const int32_t *x32_0 = (const int32_t *)(qx + (size_t)kt * 64);
        const int32_t *x32_1 = x32_0 + 8;

        /* Group 0 (32 cols, 2-accumulator DPBUSD) */
        {
            __m512i w0, w1, w2, w3, w4, w5, w6, w7;
            Q3T_UNPACK_GROUP_AVX512(T->ql0[0], T->ql0[1], T->qh0, w0, w1, w2, w3, w4, w5, w6, w7);
            __m512i pa = _mm512_dpbusd_epi32(z512, w0, _mm512_set1_epi32(x32_0[0]));
            __m512i pb = _mm512_dpbusd_epi32(z512, w1, _mm512_set1_epi32(x32_0[1]));
            pa = _mm512_dpbusd_epi32(pa, w2, _mm512_set1_epi32(x32_0[2]));
            pb = _mm512_dpbusd_epi32(pb, w3, _mm512_set1_epi32(x32_0[3]));
            pa = _mm512_dpbusd_epi32(pa, w4, _mm512_set1_epi32(x32_0[4]));
            pb = _mm512_dpbusd_epi32(pb, w5, _mm512_set1_epi32(x32_0[5]));
            pa = _mm512_dpbusd_epi32(pa, w6, _mm512_set1_epi32(x32_0[6]));
            pb = _mm512_dpbusd_epi32(pb, w7, _mm512_set1_epi32(x32_0[7]));
            __m512i i0 = _mm512_sub_epi32(_mm512_add_epi32(pa, pb), _mm512_set1_epi32(sumx32[g0] * 128));
            __m512 d0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)T->d0));
            __m512 ds0 = _mm512_mul_ps(d0, _mm512_set1_ps(sx[g0]));
            f_acc = _mm512_add_ps(f_acc, _mm512_mul_ps(_mm512_cvtepi32_ps(i0), ds0));
        }

        /* Group 1 (32 cols, 2-accumulator DPBUSD) */
        {
            __m512i w0, w1, w2, w3, w4, w5, w6, w7;
            Q3T_UNPACK_GROUP_AVX512(T->ql1[0], T->ql1[1], T->qh1, w0, w1, w2, w3, w4, w5, w6, w7);
            __m512i pa = _mm512_dpbusd_epi32(z512, w0, _mm512_set1_epi32(x32_1[0]));
            __m512i pb = _mm512_dpbusd_epi32(z512, w1, _mm512_set1_epi32(x32_1[1]));
            pa = _mm512_dpbusd_epi32(pa, w2, _mm512_set1_epi32(x32_1[2]));
            pb = _mm512_dpbusd_epi32(pb, w3, _mm512_set1_epi32(x32_1[3]));
            pa = _mm512_dpbusd_epi32(pa, w4, _mm512_set1_epi32(x32_1[4]));
            pb = _mm512_dpbusd_epi32(pb, w5, _mm512_set1_epi32(x32_1[5]));
            pa = _mm512_dpbusd_epi32(pa, w6, _mm512_set1_epi32(x32_1[6]));
            pb = _mm512_dpbusd_epi32(pb, w7, _mm512_set1_epi32(x32_1[7]));
            __m512i i1 = _mm512_sub_epi32(_mm512_add_epi32(pa, pb), _mm512_set1_epi32(sumx32[g0 + 1] * 128));
            __m512 d1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)T->d1));
            __m512 ds1 = _mm512_mul_ps(d1, _mm512_set1_ps(sx[g0 + 1]));
            f_acc = _mm512_add_ps(f_acc, _mm512_mul_ps(_mm512_cvtepi32_ps(i1), ds1));
        }
    }

    if (r_lim == 16) {
        _mm512_storeu_ps(ot, f_acc);
    } else {
        __mmask16 mask = (uint16_t)((1u << r_lim) - 1u);
        _mm512_mask_storeu_ps(ot, mask, f_acc);
    }
}

/* Zero-spill compile-time-unrolled multi-token AVX-512 VNNI kernel for BN = 4 (rem 2..4)
 * and BN = 8 (full 8 + rem 5..7). Unused lanes (t >= bn) alias lane 0 so all ia[]/f_acc[]
 * stay 100% in ZMM registers with zero stack spills and zero L1i code bloat! */
#define Q3T_AVX512_GEMM_FIXED(BN_VAL, FN_NAME) \
static void __attribute__((noinline)) FN_NAME( \
    const Q3tTile *row_tiles, int kt_n, __m512i lut_b2, __m512i lut_b3, \
    const Q4tAct *A, int b0, int bn, float *out, int ldo, int r_base, int r_lim) { \
    const __m512i m03  = _mm512_set1_epi8(0x03); \
    const __m512i m0c  = _mm512_set1_epi8(0x0c); \
    const __m512i z512 = _mm512_setzero_si512(); \
    const int8_t  *qxp[BN_VAL]; \
    const float   *sxp[BN_VAL]; \
    const int32_t *s32[BN_VAL]; \
    __m512 f_acc[BN_VAL]; \
    for (int t = 0; t < BN_VAL; t++) { \
        int bi = b0 + (t < bn ? t : 0); \
        qxp[t] = A->qx     + (size_t)bi * A->qx_stride; \
        sxp[t] = A->sx     + (size_t)bi * A->ng_stride; \
        s32[t] = A->sumx32 + (size_t)bi * A->ng_stride; \
        f_acc[t] = _mm512_setzero_ps(); \
    } \
    for (int kt = 0; kt < kt_n; kt++) { \
        const Q3tTile *T = &row_tiles[kt]; \
        int g0 = kt * 2; \
        size_t xoff0 = (size_t)kt * 64; \
        size_t xoff1 = xoff0 + 32; \
        for (int grp = 0; grp < 2; grp++) { \
            __m512i ia[BN_VAL]; \
            for (int t = 0; t < BN_VAL; t++) ia[t] = z512; \
            const uint8_t *ql0 = grp ? T->ql1[0] : T->ql0[0]; \
            const uint8_t *ql1 = grp ? T->ql1[1] : T->ql0[1]; \
            const uint8_t *qhp = grp ? T->qh1    : T->qh0; \
            const uint16_t *dp = grp ? T->d1     : T->d0; \
            size_t xoff = grp ? xoff1 : xoff0; \
            int gg = g0 + grp; \
            __m512i qh = _mm512_loadu_si512((const void *)qhp); \
            __m512i r0 = _mm512_loadu_si512((const void *)ql0); \
            __m512i hp0 = _mm512_and_si512(_mm512_slli_epi16(qh, 2), m0c); \
            __m512i wa = _mm512_shuffle_epi8(lut_b2, _mm512_ternarylogic_epi32(r0, m03, hp0, 0xEA)); \
            __m512i wb = _mm512_shuffle_epi8(lut_b3, _mm512_ternarylogic_epi32(_mm512_srli_epi16(r0, 2), m03, hp0, 0xEA)); \
            for (int t = 0; t < BN_VAL; t++) { \
                const int32_t *xp = (const int32_t *)(qxp[t] + xoff); \
                ia[t] = _mm512_dpbusd_epi32(ia[t], wa, _mm512_set1_epi32(xp[0])); \
                ia[t] = _mm512_dpbusd_epi32(ia[t], wb, _mm512_set1_epi32(xp[1])); \
            } \
            __m512i hp1 = _mm512_and_si512(qh, m0c); \
            wa = _mm512_shuffle_epi8(lut_b2, _mm512_ternarylogic_epi32(_mm512_srli_epi16(r0, 4), m03, hp1, 0xEA)); \
            wb = _mm512_shuffle_epi8(lut_b3, _mm512_ternarylogic_epi32(_mm512_srli_epi16(r0, 6), m03, hp1, 0xEA)); \
            for (int t = 0; t < BN_VAL; t++) { \
                const int32_t *xp = (const int32_t *)(qxp[t] + xoff); \
                ia[t] = _mm512_dpbusd_epi32(ia[t], wa, _mm512_set1_epi32(xp[2])); \
                ia[t] = _mm512_dpbusd_epi32(ia[t], wb, _mm512_set1_epi32(xp[3])); \
            } \
            __m512i r1 = _mm512_loadu_si512((const void *)ql1); \
            __m512i hp2 = _mm512_and_si512(_mm512_srli_epi16(qh, 2), m0c); \
            wa = _mm512_shuffle_epi8(lut_b2, _mm512_ternarylogic_epi32(r1, m03, hp2, 0xEA)); \
            wb = _mm512_shuffle_epi8(lut_b3, _mm512_ternarylogic_epi32(_mm512_srli_epi16(r1, 2), m03, hp2, 0xEA)); \
            for (int t = 0; t < BN_VAL; t++) { \
                const int32_t *xp = (const int32_t *)(qxp[t] + xoff); \
                ia[t] = _mm512_dpbusd_epi32(ia[t], wa, _mm512_set1_epi32(xp[4])); \
                ia[t] = _mm512_dpbusd_epi32(ia[t], wb, _mm512_set1_epi32(xp[5])); \
            } \
            __m512i hp3 = _mm512_and_si512(_mm512_srli_epi16(qh, 4), m0c); \
            wa = _mm512_shuffle_epi8(lut_b2, _mm512_ternarylogic_epi32(_mm512_srli_epi16(r1, 4), m03, hp3, 0xEA)); \
            wb = _mm512_shuffle_epi8(lut_b3, _mm512_ternarylogic_epi32(_mm512_srli_epi16(r1, 6), m03, hp3, 0xEA)); \
            for (int t = 0; t < BN_VAL; t++) { \
                const int32_t *xp = (const int32_t *)(qxp[t] + xoff); \
                ia[t] = _mm512_dpbusd_epi32(ia[t], wa, _mm512_set1_epi32(xp[6])); \
                ia[t] = _mm512_dpbusd_epi32(ia[t], wb, _mm512_set1_epi32(xp[7])); \
            } \
            __m512 dv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)dp)); \
            for (int t = 0; t < BN_VAL; t++) { \
                __m512i dot = _mm512_sub_epi32(ia[t], _mm512_set1_epi32(s32[t][gg] * 128)); \
                __m512 ds = _mm512_mul_ps(dv, _mm512_set1_ps(sxp[t][gg])); \
                f_acc[t] = _mm512_add_ps(f_acc[t], _mm512_mul_ps(_mm512_cvtepi32_ps(dot), ds)); \
            } \
        } \
    } \
    if (r_lim == 16) { \
        for (int t = 0; t < bn; t++) \
            _mm512_storeu_ps(out + (size_t)(b0 + t) * ldo + r_base, f_acc[t]); \
    } else { \
        __mmask16 mask = (uint16_t)((1u << r_lim) - 1u); \
        for (int t = 0; t < bn; t++) \
            _mm512_mask_storeu_ps(out + (size_t)(b0 + t) * ldo + r_base, mask, f_acc[t]); \
    } \
}

Q3T_AVX512_GEMM_FIXED(4, q3t_avx512_gemm_b4)
Q3T_AVX512_GEMM_FIXED(8, q3t_avx512_gemm_b8)

static void q3t_matmul_avx512_range_lim(const uint8_t *wbuf, const Q4tAct *A,
                                        float *out, int ldo, int mt0, int mt1, int m_lim) {
    const Q3tHeader *H = (const Q3tHeader *)wbuf;
    const Q3tTile *tiles = q3t_tiles(wbuf);
    const int m = m_lim < (int)H->nrows ? m_lim : (int)H->nrows;
    const int k = (int)H->ncols;
    const int kt_n = q3t_k_tiles(k);
    const int nb = A->nb;

    __m512i lut_b2, lut_b3;
    q3t_build_luts_avx512(H->lut, &lut_b2, &lut_b3);

    if (nb == 1) {
        for (int mt = mt0; mt < mt1; mt++) {
            int r_base = mt * Q3T_TILE_M;
            int r_lim = (r_base + Q3T_TILE_M <= m) ? Q3T_TILE_M : (m - r_base);
            q3t_avx512_gemv_strip(tiles + (size_t)mt * kt_n, kt_n, lut_b2, lut_b3,
                                  A->qx, A->sx, A->sumx32, out + r_base, r_lim);
        }
        return;
    }

    size_t wbytes = (size_t)(mt1 - mt0) * (size_t)kt_n * sizeof(Q3tTile);
    int tb = (wbytes <= 262144u) ? 64 : 512;
    for (int b_blk = 0; b_blk < nb; b_blk += tb) {
        int b_end = b_blk + tb < nb ? b_blk + tb : nb;
        for (int mt = mt0; mt < mt1; mt++) {
            int r_base = mt * Q3T_TILE_M;
            int r_lim = (r_base + Q3T_TILE_M <= m) ? Q3T_TILE_M : (m - r_base);
            const Q3tTile *row_tiles = tiles + (size_t)mt * kt_n;
            int b = b_blk;
            for (; b + 8 <= b_end; b += 8)
                q3t_avx512_gemm_b8(row_tiles, kt_n, lut_b2, lut_b3, A, b, 8, out, ldo, r_base, r_lim);
            int rem = b_end - b;
            if (rem >= 5) {
                q3t_avx512_gemm_b8(row_tiles, kt_n, lut_b2, lut_b3, A, b, rem, out, ldo, r_base, r_lim);
            } else if (rem >= 2) {
                q3t_avx512_gemm_b4(row_tiles, kt_n, lut_b2, lut_b3, A, b, rem, out, ldo, r_base, r_lim);
            } else if (rem == 1) {
                q3t_avx512_gemv_strip(row_tiles, kt_n, lut_b2, lut_b3,
                                      A->qx + (size_t)b * A->qx_stride,
                                      A->sx + (size_t)b * A->ng_stride,
                                      A->sumx32 + (size_t)b * A->ng_stride,
                                      out + (size_t)b * ldo + r_base, r_lim);
            }
        }
    }
}

#endif /* __AVX512VNNI__ */

/* ============================================================================
 * AVX2 (+FMA+F16C) Microkernels
 *   - Uses the EXACT SAME on-disk Q3tTile bytes as AVX-512 VNNI!
 *   - Dual-LUT vpshufb + overflow-free exact int32 dot product:
 *       vpmaddubsw(|w|, sign(x, w)) -> vpmaddwd(..., 1)
 *   - 100% 0-ULP bit-exact with AVX-512 and scalar!
 * ============================================================================ */
#if defined(__AVX2__) && defined(__F16C__) && !defined(GWENEDEG_GENERIC)

static inline __attribute__((always_inline)) void q3t_build_luts_avx2(
    const int8_t lut[8],
    __m256i *li8_b2, __m256i *li8_b3, __m256i *labs_b2, __m256i *labs_b3) {
    int8_t s2[16] = {
        lut[0], lut[1], lut[2], lut[3], lut[4], lut[5], lut[6], lut[7],
        lut[0], lut[1], lut[2], lut[3], lut[4], lut[5], lut[6], lut[7]
    };
    int8_t s3[16] = {
        lut[0], lut[1], lut[2], lut[3], lut[0], lut[1], lut[2], lut[3],
        lut[4], lut[5], lut[6], lut[7], lut[4], lut[5], lut[6], lut[7]
    };
    uint8_t a2[16], a3[16];
    for (int i = 0; i < 16; i++) {
        a2[i] = (uint8_t)(s2[i] < 0 ? -s2[i] : s2[i]);
        a3[i] = (uint8_t)(s3[i] < 0 ? -s3[i] : s3[i]);
    }
    *li8_b2  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)s2));
    *li8_b3  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)s3));
    *labs_b2 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)a2));
    *labs_b3 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)a3));
}

#define Q3T_AVX2_ACC(ACC, IX, LI8, LABS, XV) do { \
    __m256i _wi = _mm256_shuffle_epi8((LI8), (IX)); \
    __m256i _wa = _mm256_shuffle_epi8((LABS), (IX)); \
    (ACC) = _mm256_add_epi32((ACC), _mm256_madd_epi16(_mm256_maddubs_epi16(_wa, _mm256_sign_epi8((XV), _wi)), ones16)); \
} while (0)

static void __attribute__((noinline)) q3t_avx2_gemv_16(
    const Q3tTile *row_tiles, int kt_n,
    __m256i li8_b2, __m256i li8_b3, __m256i labs_b2, __m256i labs_b3,
    const int8_t *qx, const float *sx, float *ot, int n_rows) {
    const __m256i m03    = _mm256_set1_epi8(0x03);
    const __m256i m0c    = _mm256_set1_epi8(0x0c);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i z256   = _mm256_setzero_si256();
    __m256 f0 = _mm256_setzero_ps(), f1 = _mm256_setzero_ps();

    for (int kt = 0; kt < kt_n; kt++) {
        const Q3tTile *T = &row_tiles[kt];
        if (kt + 2 < kt_n) {
            const char *pf = (const char *)&row_tiles[kt + 2];
            _mm_prefetch(pf, _MM_HINT_T0);
            _mm_prefetch(pf + 192, _MM_HINT_T0);
            _mm_prefetch(pf + 384, _MM_HINT_T0);
        }
        int g0 = kt * 2;
        for (int grp = 0; grp < 2; grp++) {
            const int32_t *x32 = (const int32_t *)(qx + (size_t)kt * 64 + (size_t)grp * 32);
            const uint8_t *ql0 = grp ? T->ql1[0] : T->ql0[0];
            const uint8_t *ql1 = grp ? T->ql1[1] : T->ql0[1];
            const uint8_t *qhp = grp ? T->qh1    : T->qh0;
            const uint16_t *dp = grp ? T->d1     : T->d0;
            __m256i xv[8];
            for (int s = 0; s < 8; s++) xv[s] = _mm256_set1_epi32(x32[s]);

            __m256i acc_h[2] = { z256, z256 };
            for (int half = 0; half < 2; half++) {
                int off = half * 32;
                __m256i qh  = _mm256_loadu_si256((const __m256i *)(qhp + off));
                __m256i r0  = _mm256_loadu_si256((const __m256i *)(ql0 + off));
                __m256i r1  = _mm256_loadu_si256((const __m256i *)(ql1 + off));
                __m256i hp0 = _mm256_and_si256(_mm256_slli_epi16(qh, 2), m0c);
                __m256i hp1 = _mm256_and_si256(qh, m0c);
                __m256i hp2 = _mm256_and_si256(_mm256_srli_epi16(qh, 2), m0c);
                __m256i hp3 = _mm256_and_si256(_mm256_srli_epi16(qh, 4), m0c);
                __m256i a   = z256;
                Q3T_AVX2_ACC(a, _mm256_or_si256(_mm256_and_si256(r0, m03), hp0), li8_b2, labs_b2, xv[0]);
                Q3T_AVX2_ACC(a, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(r0, 2), m03), hp0), li8_b3, labs_b3, xv[1]);
                Q3T_AVX2_ACC(a, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(r0, 4), m03), hp1), li8_b2, labs_b2, xv[2]);
                Q3T_AVX2_ACC(a, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(r0, 6), m03), hp1), li8_b3, labs_b3, xv[3]);
                Q3T_AVX2_ACC(a, _mm256_or_si256(_mm256_and_si256(r1, m03), hp2), li8_b2, labs_b2, xv[4]);
                Q3T_AVX2_ACC(a, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(r1, 2), m03), hp2), li8_b3, labs_b3, xv[5]);
                Q3T_AVX2_ACC(a, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(r1, 4), m03), hp3), li8_b2, labs_b2, xv[6]);
                Q3T_AVX2_ACC(a, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(r1, 6), m03), hp3), li8_b3, labs_b3, xv[7]);
                acc_h[half] = a;
            }
            __m256 sxv = _mm256_set1_ps(sx[g0 + grp]);
            f0 = _mm256_add_ps(f0, _mm256_mul_ps(_mm256_cvtepi32_ps(acc_h[0]), _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)dp)), sxv)));
            f1 = _mm256_add_ps(f1, _mm256_mul_ps(_mm256_cvtepi32_ps(acc_h[1]), _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(dp + 8))), sxv)));
        }
    }
    q4t_avx2_store_partial(ot, f0, n_rows > 8 ? 8 : n_rows);
    if (n_rows > 8) q4t_avx2_store_partial(ot + 8, f1, n_rows - 8);
}

static void __attribute__((noinline)) q3t_avx2_gemm_half(
    const Q3tTile *row_tiles, int kt_n, int half,
    __m256i li8_b2, __m256i li8_b3, __m256i labs_b2, __m256i labs_b3,
    const Q4tAct *A, int b0, int bn, float *out, int ldo, int r_base, int n_rows) {
    const __m256i m03    = _mm256_set1_epi8(0x03);
    const __m256i m0c    = _mm256_set1_epi8(0x0c);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i z256   = _mm256_setzero_si256();
    const int off = half * 32;
    const int8_t *qxp[6];
    const float  *sxp[6];
    __m256 f_acc[6];
    for (int t = 0; t < bn; t++) {
        qxp[t] = A->qx + (size_t)(b0 + t) * A->qx_stride;
        sxp[t] = A->sx + (size_t)(b0 + t) * A->ng_stride;
        f_acc[t] = _mm256_setzero_ps();
    }
    for (int kt = 0; kt < kt_n; kt++) {
        const Q3tTile *T = &row_tiles[kt];
        int g0 = kt * 2;
        for (int grp = 0; grp < 2; grp++) {
            const uint8_t *ql0 = grp ? T->ql1[0] : T->ql0[0];
            const uint8_t *ql1 = grp ? T->ql1[1] : T->ql0[1];
            const uint8_t *qhp = grp ? T->qh1    : T->qh0;
            const uint16_t *dp = (grp ? T->d1 : T->d0) + half * 8;
            size_t xoff = (size_t)kt * 64 + (size_t)grp * 32;
            __m256i ia[6];
            for (int t = 0; t < bn; t++) ia[t] = z256;

            __m256i qh  = _mm256_loadu_si256((const __m256i *)(qhp + off));
            __m256i r0  = _mm256_loadu_si256((const __m256i *)(ql0 + off));
            __m256i r1  = _mm256_loadu_si256((const __m256i *)(ql1 + off));
            __m256i hp0 = _mm256_and_si256(_mm256_slli_epi16(qh, 2), m0c);
            __m256i hp1 = _mm256_and_si256(qh, m0c);
            __m256i hp2 = _mm256_and_si256(_mm256_srli_epi16(qh, 2), m0c);
            __m256i hp3 = _mm256_and_si256(_mm256_srli_epi16(qh, 4), m0c);

            __m256i ix[8];
            ix[0] = _mm256_or_si256(_mm256_and_si256(r0, m03), hp0);
            ix[1] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(r0, 2), m03), hp0);
            ix[2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(r0, 4), m03), hp1);
            ix[3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(r0, 6), m03), hp1);
            ix[4] = _mm256_or_si256(_mm256_and_si256(r1, m03), hp2);
            ix[5] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(r1, 2), m03), hp2);
            ix[6] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(r1, 4), m03), hp3);
            ix[7] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(r1, 6), m03), hp3);

            for (int s = 0; s < 8; s++) {
                __m256i wi = _mm256_shuffle_epi8((s & 1) ? li8_b3  : li8_b2,  ix[s]);
                __m256i wa = _mm256_shuffle_epi8((s & 1) ? labs_b3 : labs_b2, ix[s]);
                for (int t = 0; t < bn; t++) {
                    const int32_t *xp = (const int32_t *)(qxp[t] + xoff);
                    __m256i xv = _mm256_set1_epi32(xp[s]);
                    ia[t] = _mm256_add_epi32(ia[t], _mm256_madd_epi16(_mm256_maddubs_epi16(wa, _mm256_sign_epi8(xv, wi)), ones16));
                }
            }
            __m256 dv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)dp));
            for (int t = 0; t < bn; t++) {
                __m256 ds = _mm256_mul_ps(dv, _mm256_set1_ps(sxp[t][g0 + grp]));
                f_acc[t] = _mm256_add_ps(f_acc[t], _mm256_mul_ps(_mm256_cvtepi32_ps(ia[t]), ds));
            }
        }
    }
    for (int t = 0; t < bn; t++)
        q4t_avx2_store_partial(out + (size_t)(b0 + t) * ldo + r_base + half * 8, f_acc[t], n_rows);
}

static void q3t_matmul_avx2_range_lim(const uint8_t *wbuf, const Q4tAct *A,
                                      float *out, int ldo, int mt0, int mt1, int m_lim) {
    const Q3tHeader *H = (const Q3tHeader *)wbuf;
    const Q3tTile *tiles = q3t_tiles(wbuf);
    const int m = m_lim < (int)H->nrows ? m_lim : (int)H->nrows;
    const int k = (int)H->ncols;
    const int kt_n = q3t_k_tiles(k);
    const int nb = A->nb;

    __m256i li8_b2, li8_b3, labs_b2, labs_b3;
    q3t_build_luts_avx2(H->lut, &li8_b2, &li8_b3, &labs_b2, &labs_b3);

    if (nb == 1) {
        for (int mt = mt0; mt < mt1; mt++) {
            int r_base = mt * Q3T_TILE_M;
            int r_lim = (r_base + Q3T_TILE_M <= m) ? Q3T_TILE_M : (m - r_base);
            q3t_avx2_gemv_16(tiles + (size_t)mt * kt_n, kt_n,
                             li8_b2, li8_b3, labs_b2, labs_b3,
                             A->qx, A->sx, out + r_base, r_lim);
        }
        return;
    }

    for (int mt = mt0; mt < mt1; mt++) {
        int r_base = mt * Q3T_TILE_M;
        int r_lim = (r_base + Q3T_TILE_M <= m) ? Q3T_TILE_M : (m - r_base);
        const Q3tTile *row_tiles = tiles + (size_t)mt * kt_n;
        for (int b = 0; b < nb; b += 6) {
            int bn = (nb - b < 6) ? (nb - b) : 6;
            q3t_avx2_gemm_half(row_tiles, kt_n, 0, li8_b2, li8_b3, labs_b2, labs_b3,
                               A, b, bn, out, ldo, r_base, r_lim > 8 ? 8 : r_lim);
            if (r_lim > 8)
                q3t_avx2_gemm_half(row_tiles, kt_n, 1, li8_b2, li8_b3, labs_b2, labs_b3,
                                   A, b, bn, out, ldo, r_base, r_lim - 8);
        }
    }
}

#endif /* __AVX2__ && __F16C__ */

/* ============================================================================
 * Unified Dispatch + Engine Integration Adapter (mirrors q4t_matmul_rows_i0i1)
 * ============================================================================ */

static inline void q3t_matmul_range_lim(const uint8_t *wbuf, const Q4tAct *A,
                                        float *out, int ldo, int mt0, int mt1, int m_lim) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512VL__) && !defined(GWENEDEG_GENERIC)
    q3t_matmul_avx512_range_lim(wbuf, A, out, ldo, mt0, mt1, m_lim);
#elif defined(__AVX2__) && defined(__F16C__) && !defined(GWENEDEG_GENERIC)
    q3t_matmul_avx2_range_lim(wbuf, A, out, ldo, mt0, mt1, m_lim);
#else
    q3t_matmul_scalar_range_lim(wbuf, A, out, ldo, mt0, mt1, m_lim);
#endif
}

static inline void q3t_matmul_rows_i0i1(const uint8_t *wbuf, int k,
                                        const int8_t *qx, int qx_stride,
                                        const float *sx, int sx_stride,
                                        const int32_t *sumx32,
                                        float *out, int ldo, int nb, int i0, int i1) {
    if (i0 >= i1 || nb <= 0) return;
    Q4tAct A;
    A.qx        = (int8_t  *)qx;
    A.sx        = (float   *)sx;
    A.sumx32    = (int32_t *)sumx32;
    A.nb        = nb;
    A.k         = k;
    A.qx_stride = qx_stride;
    A.ng_stride = sx_stride;
    A.fast_act  = 0;

    int mt0 = i0 / Q3T_TILE_M;
    int mt1 = (i1 + Q3T_TILE_M - 1) / Q3T_TILE_M;
    if ((i0 & (Q3T_TILE_M - 1)) == 0) {
        q3t_matmul_range_lim(wbuf, &A, out, ldo, mt0, mt1, i1);
        return;
    }

    int r_base = mt0 * Q3T_TILE_M;
    int skip   = i0 - r_base;
    int take   = Q3T_TILE_M - skip;
    if (i0 + take > i1) take = i1 - i0;
    float tbuf[Q3T_TILE_M];
    for (int t = 0; t < nb; t++) {
        Q4tAct As = A;
        As.qx     = (int8_t  *)(qx + (size_t)t * qx_stride);
        As.sx     = (float   *)(sx + (size_t)t * sx_stride);
        As.sumx32 = (int32_t *)(sumx32 + (size_t)t * sx_stride);
        As.nb     = 1;
        q3t_matmul_range_lim(wbuf, &As, tbuf - r_base, 16, mt0, mt0 + 1, r_base + 16);
        memcpy(out + (size_t)t * ldo + i0, tbuf + skip, (size_t)take * sizeof(float));
    }
    int mt_a = mt0 + 1;
    if (mt_a < mt1)
        q3t_matmul_range_lim(wbuf, &A, out, ldo, mt_a, mt1, i1);
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

#endif /* GWENEDEG_Q3T_KERN_H */
