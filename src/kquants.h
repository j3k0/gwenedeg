/* K-quants (GGUF Q3_K, Q4_K, Q5_K and Q6_K, as in llama.cpp's Q3_K_M / Q4_K_M / Q5_K_M files) for the forward
 * passes (forward.c): the block formats, their dequantization, the repacked layouts (Q3P, Q4P, Q5P, Q6P) the
 * matmul kernels read, and the generic C kernels. The arithmetic of a matmul output is defined here (below);
 * the generic kernels follow it, and so do the AVX-512 ones (kernels_avx512.h: kq3_gemv_rows / kq4_gemv_rows /
 * kq5_gemv_rows / kq6_gemv_rows, kq512_gemm_item, the small-batch kernels) and the NEON ones (kernels_neon.h),
 * so that every build gives bit-identical logits (checked by make test's q4_kernels group and the kernels /
 * api_digest_generic checks of the Q5_K and Q3_K files).
 *
 * Block formats (ggml-common.h, ggml-quants.c; super-blocks of QK_K = 256 values of one row):
 *   Q3_K, 110 bytes: hmask[32], qs[64], scales[12], fp16 d. 16 sub-blocks j of 16 values, a 6-bit scale
 *     sc_j each, packed in scales[] (s): low 4 bits = j < 8 ? s[j] & 15 : s[j - 8] >> 4, high 2 bits =
 *     (s[8 + j % 4] >> 2 (j / 4)) & 3 (ggml's kmask shuffle). Value i = 128 n + 32 p + l (n < 2, p < 4,
 *     l < 32): j = i / 16, low 2 bits q2 = (qs[32 n + l] >> 2 p) & 3, high bit h = bit i / 32 of hmask[l];
 *     q = q2 - (h ? 0 : 4) in -4..3 (stored below as q' = q2 | h << 2 = q + 4, 0..7).
 *     w = (d * (sc_j - 32)) * q
 *   Q4_K, 144 bytes: fp16 d, fp16 dmin, scales[12], qs[128]. 8 sub-blocks j of 32 values, a 6-bit
 *     scale sc_j and min m_j each, packed in scales[] (get_scale_min_k4: j < 4: sc = s[j] & 63,
 *     m = s[j + 4] & 63; else sc = (s[j + 4] & 15) | (s[j - 4] >> 6) << 4, m = (s[j + 4] >> 4) |
 *     (s[j] >> 6) << 4). Value i = 64 c + 32 h + l (c < 4, h < 2, l < 32): sub-block j = 2 c + h,
 *     q = (qs[32 c + l] >> 4 h) & 15 (per 64 values: the low nibbles hold the first 32, the high
 *     nibbles the next 32). w = (d * sc_j) * q - dmin * m_j
 *   Q5_K, 176 bytes: fp16 d, fp16 dmin, scales[12], qh[32], qs[128]: as Q4_K with one more bit per
 *     value (q in 0..31): bit j of qh[l] is bit 4 of the q of value 64 c + 32 h + l with j = 2 c + h,
 *     i.e. of sub-block j's l-th value. w = (d * sc_j) * q - dmin * m_j
 *   Q6_K, 210 bytes: ql[128], qh[64], int8 scales[16], fp16 d. 16 sub-blocks j of 16 values.
 *     Value i = 128 n + 32 p + l (n < 2, p < 4, l < 32): j = i / 16,
 *     q = ((ql[64 n + 32 (p & 1) + l] >> 4 (p >> 1)) & 15) | ((qh[32 n + l] >> 2 p) & 3) << 4,
 *     0..63. w = (d * scales[j]) * (q - 32)
 * Dequantization (kq_dequant_row: embedding rows, the -m dequant test hook) uses exactly these
 * fp32 expressions, i.e. ggml's dequantize_row_q3_K / _q4_K / _q5_K / _q6_K (and gguf-py's numpy version):
 * d * sc, dmin * m and (d * sc) * q are exact in fp32 (11 + 6 + 5 bits; 11 + 8 + 6; Q3_K 11 + 6 + 3: the
 * value itself is exact), so each value is one rounding of an exact expression, whatever FP contraction
 * or reassociation the compiler applies.
 *
 * Repacked layouts, for (d, k) matrices with d % 16 == 0, k % 256 == 0: block rb = rows 16 rb ..
 * 16 rb + 15, super-block s = columns 256 s .. 256 s + 255, at kp + (rb * k / 256 + s) * SB (one
 * block contiguous over all k, like Q8P). Within, "lane r, byte b" = byte 4 r + b of a 64-byte
 * chunk: a zmm's dword lane r holds 4 consecutive values of row 16 rb + r, the u8 operand of
 * vpdpbusd once unpacked. The 3- to 6-bit data stays packed (decode is bandwidth-bound).
 *   Q3P, SB = 1792 bytes (28 x 64): 112 bytes per row and super-block (file: 110, +1.8%; the 6-bit
 *     scales stay packed: as int8 they would make it 1856, +5.5%)
 *     +0    float d[16]       d of row r as fp32 (exact)
 *     +64   uint8 scl[8][16]  at 16 p + r: low nibble = low 4 bits of sc_2p of row r, high nibble = of sc_2p+1
 *     +192  uint8 sch[4][16]  at 16 u + r: bits 2 v, 2 v + 1 = high 2 bits of sc_4u+v of row r
 *     +256  per group g (columns 32 g .. 32 g + 31 = sub-blocks 2 g, 2 g + 1) 192 bytes at 256 + 192 g:
 *       +0, +64   chunk h (sub-block 2 g + h): lane r, byte b, bits 2 t, 2 t + 1 = q2 of column
 *                 32 g + 16 h + 4 t + b (t < 4: the 4 steps of the sub-block)
 *       +128      8 masks of 8 bytes: bit 4 r + b of mask t (t < 8: the group's steps) = h (bit 2 of q')
 *                 of column 32 g + 4 t + b of row r (as Q5P's masks)
 *           (q' of step t = ((chunk >> 2 t) & 3) | mask bit << 2: AVX-512 a masked add of 4 (kmovq), NEON a
 *           shift-insert of the expanded bit)
 *   Q4P, SB = 2368 bytes (37 x 64): 148 bytes per row and super-block (file: 144, +2.8%)
 *     +0    uint16 d[16]      fp16 d of row r (as in the file)
 *     +32   uint16 dmin[16]   fp16 dmin of row r
 *     +64   uint8 sc[8][16]   sc_j of row r at 16 j + r (6-bit, unpacked from scales[])
 *     +192  uint8 m[8][16]    m_j of row r
 *     +320  qs: per sub-block j 4 chunks c of 64 bytes (at 320 + 256 j + 64 c): lane r, byte b:
 *           low nibble = q of column 32 j + 8 c + b, high nibble = column 32 j + 8 c + 4 + b
 *           (one 64-byte load = 2 vpdpbusd steps of 4 columns: and 15, and shift right 4)
 *   Q5P, SB = 2880 bytes (45 x 64): 180 bytes per row and super-block (file: 176, +2.3%): Q4P's
 *     header and nibbles, with the 5th bit of each value as a bit mask (1 bit per value, 32 bytes per
 *     row and super-block, the same size as the file's qh): per sub-block j 320 bytes at 320 + 320 j,
 *     the 4 chunks of 64 bytes of qs at +0, +64, +128, +192 (Q4P's layout), then 8 masks of 8 bytes at
 *     +256: bit 4 r + b of mask t = bit 4 of the q of column 32 j + 4 t + b of row r. One step (4
 *     columns) is then the nibbles or'ed with 0x10 where the mask bit is set: AVX-512 maskz_mov_epi8
 *     from a kmovq, NEON a shift-insert of the expanded bit (kernels_neon.h)
 *   Q6P, SB = 3392 bytes (53 x 64): 212 bytes per row and super-block (file: 210, +1.0%)
 *     +0    float d[16]       d of row r as fp32 (exact; fp16 + 32 bytes of padding is no smaller)
 *     +64   int8 sc[16][16]   scales[j] of row r at 16 j + r
 *     +320  per sub-block j 192 bytes (at 320 + 192 j), in reading order (one sequential stream:
 *           with the qh chunks in a separate region after all ql chunks, the GEMV got 13 instead
 *           of ~31 GB/s on one thread, the hardware prefetchers lose track of two interleaved streams):
 *       +0, +64   ql: 2 chunks c of 64 bytes: lane r, byte b: low nibble = low 4 bits of q of
 *                 column 16 j + 8 c + b, high nibble = column + 4
 *       +128      qh: 64 bytes: lane r, byte b, bits 2 t, 2 t + 1 = high 2 bits of q of column
 *                 16 j + 4 t + b (t < 4: the 4 steps of the sub-block)
 *           (q of step t = low nibble | ((qh << 4 >> 2 t) & 0x30), shifts on 16-bit lanes)
 *
 * Activations: int8 xq, quantized in groups of 32 (GS = 32 for GGUF, as for Q8_0) with fp32 scales
 * xs, the same quantized row for every matrix it feeds (q / k / v may mix Q3_K .. Q6_K). Q3_K's and Q6_K's
 * sub-blocks of 16 use the same groups of 32: two weight scales per activation group, combined in
 * int32 (exact; groups of 16 would need a second quantization of the same row for a fused q / k / v
 * with mixed types, and twice the float folds). Per activation row and group g, kq_act_prep:
 *   xf[g] = xs[g] * (float) (sum of the 32 xq of group g)       (one rounding)
 *
 * Arithmetic of output row r (W row r . x), the definition. Every operation is an fp32 operation
 * rounded to nearest, no FMA contraction, no reassociation; groups g = 0 .. k/32 - 1 in order,
 * val = 0 at the start; super-block s = g / 8 of the row, d, dmin, sc, m of that super-block:
 *   Q4_K, sub-block j = g % 8 (= the activation group):
 *     isum = sum over the 32 values of q * xq                   (int32, exact: |isum| <= 60,960)
 *     ds = d * (float) sc_j, dm = dmin * (float) m_j            (exact)
 *     a = (ds * xs[g]) * (float) isum                           (float of isum exact)
 *     b = dm * xf[g]
 *     val = val + (a - b)
 *   Q5_K: exactly Q4_K's fold with its 5-bit q (|isum| <= 31 * 127 * 32 = 125,984; same ds, dm, a, b)
 *   Q6_K, sub-blocks j0 = 2 (g % 8), j0 + 1 (16 values each):
 *     t_j = sum over the 16 values of q * xq - 32 * (sum of their 16 xq)    (int32, exact, = the
 *           sum of (q - 32) * xq: |t_j| <= 32 * 127 * 16 = 65,024)
 *     I = sc_j0 * t_j0 + sc_j0+1 * t_j0+1                       (int32, exact, |I| < 2^24)
 *     val = val + (d * xs[g]) * (float) I                       (d: fp32 of the fp16, exact)
 *   Q3_K: exactly Q6_K's fold with its 3-bit q and signed scales: t_j = sum over the 16 values of q' * xq
 *     - 4 * (sum of their 16 xq) (= the sum of q * xq, |t_j| <= 4 * 128 * 16 = 8,192), I = (sc_j0 - 32) *
 *     t_j0 + (sc_j0+1 - 32) * t_j0+1 (|I| <= 2 * 32 * 8,192 = 524,288), val = val + (d * xs[g]) * (float) I
 * The integer parts may be computed in any order (vpdpbusd: q as u8 x xq as s8; Q4_K's mins and
 * Q3_K's -4 / Q6_K's -32 go through the activation sums); the float part per row only depends on per-row
 * values and per-group activation values, so 16 rows vectorize across the 16 lanes of a zmm (d, dmin,
 * ds, dm per lane; xs, xf broadcast) with no horizontal operation. 6 float ops per 32 values for
 * Q4_K / Q5_K (ds * xs, cvt, mul, dm * xf, sub, add; ds, dm once per 16-row block and group), 4 for Q3_K / Q6_K.
 */
#ifndef GWENEDEG_KQUANTS_H
#define GWENEDEG_KQUANTS_H

#include <stdint.h>
#include <string.h>

// clang has no per-function optimize attribute: the exact functions (the generic kernels here, the
// attention and Q8_0 dot products in forward.c, the NEON kernels) start their body with RQ_FP_EXACT, which
// turns off FP contraction and reassociation for that body (-ffast-math otherwise fuses a * b + c into
// an FMA and vectorizes the in-order float folds). gcc: the KQ_EXACT / ATT_EXACT / NO_FP_CONTRACT
// attributes do this
#ifndef RQ_FP_EXACT
#if defined(__clang__)
    #define RQ_FP_EXACT _Pragma("clang fp contract(off) reassociate(off)")
#else
    #define RQ_FP_EXACT
#endif
#endif

#define QK_K 256
#define Q3_K_BLOCK 110
#define Q4_K_BLOCK 144
#define Q5_K_BLOCK 176
#define Q6_K_BLOCK 210
#define KQ_ROWS 16
#define Q3P_SB 1792
#define Q4P_SB 2368
#define Q5P_SB 2880
#define Q6P_SB 3392
#define KQ_NC 4          // activation rows per generic kernel call (weights unpacked once for these)

enum { GGML_Q3_K = 11, GGML_Q4_K = 12, GGML_Q5_K = 13, GGML_Q6_K = 14 }; // ggml type numbers

static float fp16_to_f32(uint16_t h) {
    // IEEE half -> float, exact (every half value is a float)
    uint32_t sign = (uint32_t)(h & 0x8000) << 16, e = h >> 10 & 0x1f, m = h & 0x3ff, bits;
    if (e == 0x1f) bits = sign | 0x7f800000u | m << 13; // inf / NaN
    else if (e) bits = sign | (e + 112) << 23 | m << 13; // normal: exponent bias 15 -> 127
    else if (m) { // subnormal: m * 2^-24, exact as a float
        float f = (float)m * 5.9604644775390625e-8f;
        memcpy(&bits, &f, 4);
        bits |= sign;
    } else bits = sign; // +-0
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static inline uint16_t kq_u16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }
static inline uint64_t kq_u64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }

static inline int kq_block_bytes(int type) {
    return type == GGML_Q4_K ? Q4_K_BLOCK : type == GGML_Q5_K ? Q5_K_BLOCK : type == GGML_Q3_K ? Q3_K_BLOCK : Q6_K_BLOCK;
}
static inline int kq_sb_bytes(int type) {
    return type == GGML_Q4_K ? Q4P_SB : type == GGML_Q5_K ? Q5P_SB : type == GGML_Q3_K ? Q3P_SB : Q6P_SB;
}
static inline size_t kq_size(int type, int d, int k) { return (size_t)(d / KQ_ROWS) * (k / QK_K) * kq_sb_bytes(type); }

static inline void q4k_scale_min(const uint8_t *s, int j, int *sc, int *m) {
    // ggml's get_scale_min_k4: 6-bit scale and min of sub-block j from the 12 packed bytes
    if (j < 4) {
        *sc = s[j] & 63;
        *m = s[j + 4] & 63;
    } else {
        *sc = (s[j + 4] & 15) | (s[j - 4] >> 6) << 4;
        *m = (s[j + 4] >> 4) | (s[j] >> 6) << 4;
    }
}

static inline int q4k_q(const uint8_t *blk, int i) {
    // 4-bit quant of value i (0..255) of a Q4_K block
    return (blk[16 + 32 * (i / 64) + i % 32] >> (4 * (i / 32 % 2))) & 15;
}

static inline int q5k_q(const uint8_t *blk, int i) {
    // 5-bit quant (0..31) of value i (0..255) of a Q5_K block: the Q4_K nibble (qs at +48) plus bit 4
    // from qh[l] (+16), bit j = the sub-block (see the header comment)
    int j = i / 32, l = i % 32;
    return (blk[48 + 32 * (j / 2) + l] >> (4 * (j % 2))) & 15 | (blk[16 + l] >> j & 1) << 4;
}

static inline int q6k_q(const uint8_t *blk, int i) {
    // 6-bit quant (0..63, before the -32) of value i of a Q6_K block
    int n = i / 128, p = i / 32 % 4, l = i % 32;
    int lo = (blk[64 * n + 32 * (p & 1) + l] >> (4 * (p >> 1))) & 15;
    int hi = (blk[128 + 32 * n + l] >> (2 * p)) & 3;
    return lo | hi << 4;
}

static inline int q3k_q(const uint8_t *blk, int i) {
    // 3-bit quant q' = q + 4 (0..7) of value i (0..255) of a Q3_K block: low 2 bits from qs (+32), bit 2 =
    // the hmask bit (set: q = q2, clear: q = q2 - 4; see the header comment)
    int n = i / 128, p = i / 32 % 4, l = i % 32;
    return (blk[32 + 32 * n + l] >> (2 * p) & 3) | (blk[l] >> (i / 32) & 1) << 2;
}

static inline int q3k_scale(const uint8_t *blk, int j) {
    // 6-bit scale (0..63, before the -32) of sub-block j (0..15) of a Q3_K block (scales at +96)
    const uint8_t *s = blk + 96;
    return (j < 8 ? s[j] & 15 : s[j - 8] >> 4) | (s[8 + j % 4] >> (2 * (j / 4)) & 3) << 4;
}

static int kq_block_ok(int type, const uint8_t *blk) {
    // the fp16 scales are finite (Q4_K / Q5_K: d and dmin; Q3_K, Q6_K: d); 0 for a corrupt block
    if (type == GGML_Q4_K || type == GGML_Q5_K)
        return (kq_u16(blk) & 0x7c00) != 0x7c00 && (kq_u16(blk + 2) & 0x7c00) != 0x7c00;
    if (type == GGML_Q3_K)
        return (kq_u16(blk + 108) & 0x7c00) != 0x7c00;
    return (kq_u16(blk + 208) & 0x7c00) != 0x7c00;
}

static void kq_dequant_row(int type, const uint8_t *blk, int n, float *y) {
    // n values (n % 256 == 0) from their blocks, ggml's expressions (see the header comment)
    for (int s = 0; s < n / QK_K; s++, y += QK_K) {
        if (type == GGML_Q4_K || type == GGML_Q5_K) {
            int q5 = type == GGML_Q5_K;
            const uint8_t *b = blk + (size_t)s * (q5 ? Q5_K_BLOCK : Q4_K_BLOCK);
            float d = fp16_to_f32(kq_u16(b)), dmin = fp16_to_f32(kq_u16(b + 2));
            for (int j = 0; j < 8; j++) {
                int sc, m;
                q4k_scale_min(b + 4, j, &sc, &m);
                float d1 = d * sc, m1 = dmin * m;
                for (int l = 0; l < 32; l++)
                    y[32 * j + l] = d1 * (q5 ? q5k_q(b, 32 * j + l) : q4k_q(b, 32 * j + l)) - m1;
            }
        } else if (type == GGML_Q3_K) { // ggml: dl = d * (sc - 32), y = dl * q (both exact)
            const uint8_t *b = blk + (size_t)s * Q3_K_BLOCK;
            float d = fp16_to_f32(kq_u16(b + 108));
            for (int j = 0; j < 16; j++) {
                float dl = d * (q3k_scale(b, j) - 32);
                for (int l = 0; l < 16; l++)
                    y[16 * j + l] = dl * (q3k_q(b, 16 * j + l) - 4);
            }
        } else {
            const uint8_t *b = blk + (size_t)s * Q6_K_BLOCK;
            float d = fp16_to_f32(kq_u16(b + 208));
            for (int i = 0; i < QK_K; i++)
                y[i] = d * (int8_t)b[192 + i / 16] * (q6k_q(b, i) - 32);
        }
    }
}

static void kq_pack_blocks(int type, uint8_t *kp, const uint8_t *src, int nblk, int k) {
    // nblk blocks of 16 rows (k values each, row-major GGUF blocks at src) -> the Q4P / Q5P / Q6P
    // layout at kp (block 0 of the run). Serial (the caller splits the work). Every output byte is
    // written once, built from the file's bytes (the header comment's index formulas)
    int nsb = k / QK_K, bb = kq_block_bytes(type), sbb = kq_sb_bytes(type);
    for (int rb = 0; rb < nblk; rb++)
        for (int s = 0; s < nsb; s++) {
            uint8_t *o = kp + ((size_t)rb * nsb + s) * sbb;
            uint64_t q5m[8][8]; // Q5_K: mask t of sub-block j, over the block's 16 rows (one byte per row); Q3_K: of group j
            if (type == GGML_Q5_K || type == GGML_Q3_K) memset(q5m, 0, sizeof(q5m));
            for (int r = 0; r < KQ_ROWS; r++) {
                const uint8_t *b = src + ((size_t)(rb * KQ_ROWS + r) * nsb + s) * bb;
                if (type == GGML_Q3_K) {
                    float d = fp16_to_f32(kq_u16(b + 108));
                    memcpy(o + 4 * r, &d, 4);
                    int sc[16];
                    for (int j = 0; j < 16; j++)
                        sc[j] = q3k_scale(b, j);
                    for (int p = 0; p < 8; p++)
                        o[64 + 16 * p + r] = (uint8_t)((sc[2 * p] & 15) | (sc[2 * p + 1] & 15) << 4);
                    for (int u = 0; u < 4; u++)
                        o[192 + 16 * u + r] = (uint8_t)((sc[4 * u] >> 4) | (sc[4 * u + 1] >> 4) << 2 |
                                                        (sc[4 * u + 2] >> 4) << 4 | (sc[4 * u + 3] >> 4) << 6);
                    uint8_t q[QK_K]; // the q' values (q3k_q, in ggml's loop order: n, p, l)
                    for (int n = 0; n < 2; n++)
                        for (int p = 0; p < 4; p++)
                            for (int l = 0; l < 32; l++)
                                q[128 * n + 32 * p + l] = (uint8_t)((b[32 + 32 * n + l] >> (2 * p) & 3) |
                                                                    (b[l] >> (4 * n + p) & 1) << 2);
                    for (int g = 0; g < 8; g++) {
                        const uint8_t *qg = q + 32 * g;
                        for (int h = 0; h < 2; h++)
                            for (int e = 0; e < 4; e++)
                                o[256 + 192 * g + 64 * h + 4 * r + e] =
                                    (uint8_t)((qg[16 * h + e] & 3) | (qg[16 * h + 4 + e] & 3) << 2 |
                                              (qg[16 * h + 8 + e] & 3) << 4 | (qg[16 * h + 12 + e] & 3) << 6);
                        for (int t = 0; t < 8; t++)
                            for (int e = 0; e < 4; e++)
                                q5m[g][t] |= (uint64_t)(qg[4 * t + e] >> 2) << (4 * r + e);
                    }
                } else if (type == GGML_Q4_K || type == GGML_Q5_K) {
                    int q5 = type == GGML_Q5_K;
                    memcpy(o + 2 * r, b, 2);
                    memcpy(o + 32 + 2 * r, b + 2, 2);
                    for (int j = 0; j < 8; j++) {
                        int sc, m;
                        q4k_scale_min(b + 4, j, &sc, &m);
                        o[64 + 16 * j + r] = (uint8_t)sc;
                        o[192 + 16 * j + r] = (uint8_t)m;
                        // sub-block j = nibble j % 2 of qs[32 (j / 2) + 0..31]
                        const uint8_t *qs = b + (q5 ? 48 : 16) + 32 * (j / 2);
                        int sh = 4 * (j % 2);
                        for (int c = 0; c < 4; c++)
                            for (int e = 0; e < 4; e++)
                                o[320 + (q5 ? 320 : 256) * j + 64 * c + 4 * r + e] =
                                    (uint8_t)((qs[8 * c + e] >> sh & 15) | (qs[8 * c + 4 + e] >> sh & 15) << 4);
                        if (q5) // the 5th bit of the 32 values, as 8 masks of 8 bytes (header comment)
                            for (int t = 0; t < 8; t++)
                                for (int e = 0; e < 4; e++)
                                    q5m[j][t] |= (uint64_t)(b[16 + 4 * t + e] >> j & 1) << (4 * r + e);
                    }
                } else {
                    float d = fp16_to_f32(kq_u16(b + 208));
                    memcpy(o + 4 * r, &d, 4);
                    uint8_t q[QK_K]; // the 6-bit values (ggml's loop order: n, l, p)
                    for (int n = 0; n < 2; n++)
                        for (int l = 0; l < 32; l++) {
                            uint8_t ql0 = b[64 * n + l], ql1 = b[64 * n + 32 + l], qh = b[128 + 32 * n + l];
                            q[128 * n + l] = (uint8_t)((ql0 & 15) | (qh & 3) << 4);
                            q[128 * n + 32 + l] = (uint8_t)((ql1 & 15) | (qh >> 2 & 3) << 4);
                            q[128 * n + 64 + l] = (uint8_t)((ql0 >> 4) | (qh >> 4 & 3) << 4);
                            q[128 * n + 96 + l] = (uint8_t)((ql1 >> 4) | (qh >> 6 & 3) << 4);
                        }
                    for (int j = 0; j < 16; j++) {
                        o[64 + 16 * j + r] = b[192 + j];
                        const uint8_t *qj = q + 16 * j;
                        for (int c = 0; c < 2; c++)
                            for (int e = 0; e < 4; e++)
                                o[320 + 192 * j + 64 * c + 4 * r + e] = (uint8_t)((qj[8 * c + e] & 15) | (qj[8 * c + 4 + e] & 15) << 4);
                        for (int e = 0; e < 4; e++)
                            o[448 + 192 * j + 4 * r + e] = (uint8_t)((qj[e] >> 4) | (qj[4 + e] >> 4) << 2 |
                                                                     (qj[8 + e] >> 4) << 4 | (qj[12 + e] >> 4) << 6);
                    }
                }
            }
            if (type == GGML_Q5_K)
                for (int j = 0; j < 8; j++)
                    memcpy(o + 320 + 320 * j + 256, q5m[j], sizeof(q5m[j]));
            if (type == GGML_Q3_K)
                for (int g = 0; g < 8; g++)
                    memcpy(o + 256 + 192 * g + 128, q5m[g], sizeof(q5m[g]));
        }
}

static void kq_packed_row(int type, const uint8_t *kp, int row, int k, float *y) {
    // row `row` of a repacked matrix, dequantized with the same expressions as kq_dequant_row
    // (test hook: checks the repacking against the file's blocks)
    int nsb = k / QK_K, sbb = kq_sb_bytes(type), r = row % KQ_ROWS;
    for (int s = 0; s < nsb; s++, y += QK_K) {
        const uint8_t *o = kp + ((size_t)(row / KQ_ROWS) * nsb + s) * sbb;
        if (type == GGML_Q4_K || type == GGML_Q5_K) {
            int q5 = type == GGML_Q5_K;
            float d = fp16_to_f32(kq_u16(o + 2 * r)), dmin = fp16_to_f32(kq_u16(o + 32 + 2 * r));
            for (int j = 0; j < 8; j++) {
                float d1 = d * o[64 + 16 * j + r], m1 = dmin * o[192 + 16 * j + r];
                for (int w = 0; w < 32; w++) {
                    int q = (o[320 + (q5 ? 320 : 256) * j + 64 * (w / 8) + 4 * r + w % 4] >> (4 * (w % 8 / 4))) & 15;
                    if (q5) {
                        uint64_t mask;
                        memcpy(&mask, o + 320 + 320 * j + 256 + 8 * (w / 4), 8);
                        q |= (int)(mask >> (4 * r + w % 4) & 1) << 4;
                    }
                    y[32 * j + w] = d1 * q - m1;
                }
            }
        } else if (type == GGML_Q3_K) {
            float d;
            memcpy(&d, o + 4 * r, 4);
            for (int i = 0; i < QK_K; i++) {
                int j = i / 16, g = i / 32, h = i / 16 % 2, t = i % 16 / 4, c = i % 32 / 4, b = i % 4;
                int sc = (o[64 + 16 * (j / 2) + r] >> (4 * (j % 2)) & 15) | (o[192 + 16 * (j / 4) + r] >> (2 * (j % 4)) & 3) << 4;
                uint64_t mask;
                memcpy(&mask, o + 256 + 192 * g + 128 + 8 * c, 8);
                int q = (o[256 + 192 * g + 64 * h + 4 * r + b] >> (2 * t) & 3) | (int)(mask >> (4 * r + b) & 1) << 2;
                y[i] = d * (sc - 32) * (q - 4);
            }
        } else {
            float d;
            memcpy(&d, o + 4 * r, 4);
            for (int i = 0; i < QK_K; i++) {
                int j = i / 16, w = i % 16;
                int lo = (o[320 + 192 * j + 64 * (w / 8) + 4 * r + w % 4] >> (4 * (w % 8 / 4))) & 15;
                int hi = (o[448 + 192 * j + 4 * r + w % 4] >> (2 * (w / 4))) & 3;
                y[i] = d * (int8_t)o[64 + 16 * j + r] * ((lo | hi << 4) - 32);
            }
        }
    }
}

static void kq_act_prep(float *xf, const int8_t *xq, const float *xs, int n) {
    // xf[g] = xs[g] * (float) (sum of the 32 xq of group g), g < n / 32 (see the definition)
    for (int g = 0; g < n / 32; g++) {
        int32_t sum = 0;
        for (int i = 0; i < 32; i++)
            sum += xq[32 * g + i];
        xf[g] = xs[g] * (float)sum;
    }
}

// The generic kernels: exactly the operations of the definition (gcc: no contraction, no
// reassociation in these functions, whatever the global flags)
#if defined(__GNUC__) && !defined(__clang__)
    #define KQ_EXACT __attribute__((optimize("fp-contract=off", "no-associative-math", "no-reciprocal-math")))
#else
    #define KQ_EXACT
#endif

KQ_EXACT static void q4p_dot(float *out, size_t ldo, const uint8_t *wb, int k, int nc, const int8_t *xq, size_t ldx,
                             const float *xs, size_t ldxs, const float *xf, size_t ldxf) { RQ_FP_EXACT
    // out[c * ldo + r] = row r of the 16-row Q4P block wb . activation row c (c < nc <= KQ_NC; row c
    // at xq + c * ldx, its group scales at xs + c * ldxs, its group sums at xf + c * ldxf)
    float val[KQ_NC][KQ_ROWS];
    memset(val, 0, sizeof(val));
    for (int s = 0; s < k / QK_K; s++) {
        const uint8_t *o = wb + (size_t)s * Q4P_SB;
        float d[KQ_ROWS], dmin[KQ_ROWS];
        for (int r = 0; r < KQ_ROWS; r++) {
            d[r] = fp16_to_f32(kq_u16(o + 2 * r));
            dmin[r] = fp16_to_f32(kq_u16(o + 32 + 2 * r));
        }
        for (int j = 0; j < 8; j++) {
            int g = 8 * s + j;
            const uint8_t *qs = o + 320 + 256 * j;
            uint8_t w[KQ_ROWS][32]; // the sub-block unpacked, row-major
            for (int c = 0; c < 4; c++)
                for (int r = 0; r < KQ_ROWS; r++)
                    for (int b = 0; b < 4; b++) {
                        uint8_t v = qs[64 * c + 4 * r + b];
                        w[r][8 * c + b] = v & 15;
                        w[r][8 * c + 4 + b] = v >> 4;
                    }
            float ds[KQ_ROWS], dm[KQ_ROWS];
            for (int r = 0; r < KQ_ROWS; r++) {
                ds[r] = d[r] * (float)o[64 + 16 * j + r];
                dm[r] = dmin[r] * (float)o[192 + 16 * j + r];
            }
            for (int c = 0; c < nc; c++) {
                const int8_t *x = xq + c * ldx + 32 * g;
                float xsg = xs[c * ldxs + g], xfg = xf[c * ldxf + g];
                for (int r = 0; r < KQ_ROWS; r++) {
                    int32_t isum = 0;
                    for (int i = 0; i < 32; i++)
                        isum += w[r][i] * x[i];
                    float a = (ds[r] * xsg) * (float)isum;
                    float b = dm[r] * xfg;
                    val[c][r] = val[c][r] + (a - b);
                }
            }
        }
    }
    for (int c = 0; c < nc; c++)
        memcpy(out + c * ldo, val[c], sizeof(val[c]));
}

KQ_EXACT static void q5p_dot(float *out, size_t ldo, const uint8_t *wb, int k, int nc, const int8_t *xq, size_t ldx,
                             const float *xs, size_t ldxs, const float *xf, size_t ldxf) { RQ_FP_EXACT
    // q4p_dot for a Q5P block: the same fold, on the 5-bit values (nibbles or'ed with the mask bit << 4)
    float val[KQ_NC][KQ_ROWS];
    memset(val, 0, sizeof(val));
    for (int s = 0; s < k / QK_K; s++) {
        const uint8_t *o = wb + (size_t)s * Q5P_SB;
        float d[KQ_ROWS], dmin[KQ_ROWS];
        for (int r = 0; r < KQ_ROWS; r++) {
            d[r] = fp16_to_f32(kq_u16(o + 2 * r));
            dmin[r] = fp16_to_f32(kq_u16(o + 32 + 2 * r));
        }
        for (int j = 0; j < 8; j++) {
            int g = 8 * s + j;
            const uint8_t *qs = o + 320 + 320 * j;
            uint64_t mask[8];
            memcpy(mask, qs + 256, sizeof(mask));
            uint8_t w[KQ_ROWS][32]; // the sub-block unpacked, row-major
            for (int c = 0; c < 4; c++)
                for (int r = 0; r < KQ_ROWS; r++)
                    for (int b = 0; b < 4; b++) {
                        uint8_t v = qs[64 * c + 4 * r + b];
                        w[r][8 * c + b] = (uint8_t)((v & 15) | (mask[2 * c] >> (4 * r + b) & 1) << 4);
                        w[r][8 * c + 4 + b] = (uint8_t)((v >> 4) | (mask[2 * c + 1] >> (4 * r + b) & 1) << 4);
                    }
            float ds[KQ_ROWS], dm[KQ_ROWS];
            for (int r = 0; r < KQ_ROWS; r++) {
                ds[r] = d[r] * (float)o[64 + 16 * j + r];
                dm[r] = dmin[r] * (float)o[192 + 16 * j + r];
            }
            for (int c = 0; c < nc; c++) {
                const int8_t *x = xq + c * ldx + 32 * g;
                float xsg = xs[c * ldxs + g], xfg = xf[c * ldxf + g];
                for (int r = 0; r < KQ_ROWS; r++) {
                    int32_t isum = 0;
                    for (int i = 0; i < 32; i++)
                        isum += w[r][i] * x[i];
                    float a = (ds[r] * xsg) * (float)isum;
                    float b = dm[r] * xfg;
                    val[c][r] = val[c][r] + (a - b);
                }
            }
        }
    }
    for (int c = 0; c < nc; c++)
        memcpy(out + c * ldo, val[c], sizeof(val[c]));
}

KQ_EXACT static void q6p_dot(float *out, size_t ldo, const uint8_t *wb, int k, int nc, const int8_t *xq, size_t ldx,
                             const float *xs, size_t ldxs) { RQ_FP_EXACT
    // the same for a Q6P block (no xf: the -32 is applied in int32)
    float val[KQ_NC][KQ_ROWS];
    memset(val, 0, sizeof(val));
    for (int s = 0; s < k / QK_K; s++) {
        const uint8_t *o = wb + (size_t)s * Q6P_SB;
        float d[KQ_ROWS];
        memcpy(d, o, sizeof(d));
        for (int g8 = 0; g8 < 8; g8++) {
            int g = 8 * s + g8;
            uint8_t w[2][KQ_ROWS][16]; // the two sub-blocks unpacked, row-major
            int32_t sc[2][KQ_ROWS];
            for (int h = 0; h < 2; h++) {
                int j = 2 * g8 + h;
                const uint8_t *ql = o + 320 + 192 * j, *qh = ql + 128;
                for (int r = 0; r < KQ_ROWS; r++) {
                    sc[h][r] = (int8_t)o[64 + 16 * j + r];
                    for (int t = 0; t < 4; t++)
                        for (int b = 0; b < 4; b++) {
                            int lo = (ql[64 * (t >> 1) + 4 * r + b] >> (4 * (t & 1))) & 15;
                            int hi = (qh[4 * r + b] >> (2 * t)) & 3;
                            w[h][r][4 * t + b] = (uint8_t)(lo | hi << 4);
                        }
                }
            }
            for (int c = 0; c < nc; c++) {
                const int8_t *x = xq + c * ldx + 32 * g;
                float xsg = xs[c * ldxs + g];
                int32_t xsum[2] = { 0, 0 };
                for (int i = 0; i < 16; i++) {
                    xsum[0] += x[i];
                    xsum[1] += x[16 + i];
                }
                for (int r = 0; r < KQ_ROWS; r++) {
                    int32_t I = 0;
                    for (int h = 0; h < 2; h++) {
                        int32_t t = 0;
                        for (int i = 0; i < 16; i++)
                            t += w[h][r][i] * x[16 * h + i];
                        I += sc[h][r] * (t - 32 * xsum[h]);
                    }
                    val[c][r] = val[c][r] + (d[r] * xsg) * (float)I;
                }
            }
        }
    }
    for (int c = 0; c < nc; c++)
        memcpy(out + c * ldo, val[c], sizeof(val[c]));
}

KQ_EXACT static void q3p_dot(float *out, size_t ldo, const uint8_t *wb, int k, int nc, const int8_t *xq, size_t ldx,
                             const float *xs, size_t ldxs) { RQ_FP_EXACT
    // q6p_dot for a Q3P block: the same fold, on q' = q + 4 (0..7) with the -4 applied in int32 and the scales
    // sc - 32 (-32..31)
    float val[KQ_NC][KQ_ROWS];
    memset(val, 0, sizeof(val));
    for (int s = 0; s < k / QK_K; s++) {
        const uint8_t *o = wb + (size_t)s * Q3P_SB;
        float d[KQ_ROWS];
        memcpy(d, o, sizeof(d));
        for (int g8 = 0; g8 < 8; g8++) {
            int g = 8 * s + g8;
            const uint8_t *qg = o + 256 + 192 * g8;
            uint64_t mask[8];
            memcpy(mask, qg + 128, sizeof(mask));
            uint8_t w[2][KQ_ROWS][16]; // the two sub-blocks unpacked (q'), row-major
            int32_t sc[2][KQ_ROWS];
            for (int h = 0; h < 2; h++) {
                int j = 2 * g8 + h;
                for (int r = 0; r < KQ_ROWS; r++) {
                    sc[h][r] = ((o[64 + 16 * g8 + r] >> (4 * h) & 15) | (o[192 + 16 * (j / 4) + r] >> (2 * (j % 4)) & 3) << 4) - 32;
                    for (int t = 0; t < 4; t++)
                        for (int b = 0; b < 4; b++)
                            w[h][r][4 * t + b] = (uint8_t)((qg[64 * h + 4 * r + b] >> (2 * t) & 3) |
                                                           (mask[4 * h + t] >> (4 * r + b) & 1) << 2);
                }
            }
            for (int c = 0; c < nc; c++) {
                const int8_t *x = xq + c * ldx + 32 * g;
                float xsg = xs[c * ldxs + g];
                int32_t xsum[2] = { 0, 0 };
                for (int i = 0; i < 16; i++) {
                    xsum[0] += x[i];
                    xsum[1] += x[16 + i];
                }
                for (int r = 0; r < KQ_ROWS; r++) {
                    int32_t I = 0;
                    for (int h = 0; h < 2; h++) {
                        int32_t t = 0;
                        for (int i = 0; i < 16; i++)
                            t += w[h][r][i] * x[16 * h + i];
                        I += sc[h][r] * (t - 4 * xsum[h]);
                    }
                    val[c][r] = val[c][r] + (d[r] * xsg) * (float)I;
                }
            }
        }
    }
    for (int c = 0; c < nc; c++)
        memcpy(out + c * ldo, val[c], sizeof(val[c]));
}

// (GWENEDEG_VNNI, not GWENEDEG_KQX: kernels_avx512.h includes this file before it defines GWENEDEG_KQX, and its
// --repack K-quant layout is not the one kq2_rows reads)
#if defined(__AVX2__) && defined(__F16C__) && !defined(GWENEDEG_VNNI) && !defined(GWENEDEG_KQX) && !defined(GWENEDEG_GENERIC)
#define GWENEDEG_KQ2 1
#include <immintrin.h>
// AVX2 + F16C kernels for Q3_K, Q4_K, Q5_K and Q6_K (standard kq_dot and --act256 kqf_dot): 16-row blocks as two
// 8-row halves (h = 0, 1). Exact int16/int32 accumulation (no saturation for any int8_t in [-128..127]):
//   Q4_K (q <= 15): 8 steps summed in int16_t (max 30,720 < 32,767) -> 1 vpmaddwd per 32 values
//   Q5_K (q <= 31): 4 steps summed in int16_t (max 31,744 < 32,767) -> 2 vpmaddwd per 32 values
//   Q3_K (q' <= 7): 4 steps summed in int16_t (max  7,168 < 32,767) -> 1 vpmaddwd per 16 values
//   Q6_K (q <= 63): 2 steps summed in int16_t (max 32,256 < 32,767) -> 2 vpmaddwd per 16 values
// KQ_EXACT / RQ_FP_EXACT keeps every fp32 fold unfused and in-order, bit-identical to q*p_dot / kqf_dot.

static inline __m256i kq2_bc4(const int8_t *p) {
    int32_t v;
    memcpy(&v, p, 4);
    return _mm256_set1_epi32(v);
}

static inline int32_t kq2_xsum16(const int8_t *x) {
    __m128i v = _mm_xor_si128(_mm_loadu_si128((const __m128i *)x), _mm_set1_epi8((char)0x80));
    __m128i sad = _mm_sad_epu8(v, _mm_setzero_si128());
    return _mm_cvtsi128_si32(_mm_add_epi64(sad, _mm_unpackhi_epi64(sad, sad))) - 2048;
}

static inline __m256i kq2_bitmask(const uint8_t *sp, uint8_t bitval) {
    // 4-byte bitmask (32 bits) -> 32 bytes: bitval where bit=1, 0 where bit=0
    uint32_t sm;
    memcpy(&sm, sp, 4);
    const __m256i shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bits = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, (char)128, 1, 2, 4, 8, 16, 32, 64, (char)128,
        1, 2, 4, 8, 16, 32, 64, (char)128, 1, 2, 4, 8, 16, 32, 64, (char)128);
    __m256i v = _mm256_shuffle_epi8(_mm256_set1_epi32((int)sm), shuf);
    __m256i m = _mm256_cmpeq_epi8(_mm256_and_si256(v, bits), bits);
    return _mm256_and_si256(m, _mm256_set1_epi8((char)bitval));
}

static inline __attribute__((always_inline)) __m256i kq2_dot16_u4(const __m256i w[4], const int8_t *x) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i s = _mm256_maddubs_epi16(w[0], kq2_bc4(x));
    s = _mm256_add_epi16(s, _mm256_maddubs_epi16(w[1], kq2_bc4(x + 4)));
    s = _mm256_add_epi16(s, _mm256_maddubs_epi16(w[2], kq2_bc4(x + 8)));
    s = _mm256_add_epi16(s, _mm256_maddubs_epi16(w[3], kq2_bc4(x + 12)));
    return _mm256_madd_epi16(s, ones16);
}

static inline __attribute__((always_inline)) __m256i kq2_dot16_u2(const __m256i w[4], const int8_t *x) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i s0 = _mm256_add_epi16(_mm256_maddubs_epi16(w[0], kq2_bc4(x)),
                                  _mm256_maddubs_epi16(w[1], kq2_bc4(x + 4)));
    __m256i s1 = _mm256_add_epi16(_mm256_maddubs_epi16(w[2], kq2_bc4(x + 8)),
                                  _mm256_maddubs_epi16(w[3], kq2_bc4(x + 12)));
    return _mm256_add_epi32(_mm256_madd_epi16(s0, ones16), _mm256_madd_epi16(s1, ones16));
}

static inline __attribute__((always_inline)) void kq2_unpack_group(const int type, const uint8_t *o, int g8, int h,
                                                                   __m256i w[8], __m256i *S0, __m256i *S1, __m256i *M) {
    if (type == GGML_Q4_K || type == GGML_Q5_K) {
        *S0 = *S1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(o + 64 + 16 * g8 + 8 * h)));
        *M = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(o + 192 + 16 * g8 + 8 * h)));
        const uint8_t *qj = o + 320 + (type == GGML_Q5_K ? 320 : 256) * g8;
        const __m256i m4 = _mm256_set1_epi8(15);
        for (int c = 0; c < 4; c++) {
            __m256i q = _mm256_loadu_si256((const __m256i *)(qj + 64 * c + 32 * h));
            w[2 * c] = _mm256_and_si256(q, m4);
            w[2 * c + 1] = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
        }
        if (type == GGML_Q5_K) {
            for (int t = 0; t < 8; t++)
                w[t] = _mm256_or_si256(w[t], kq2_bitmask(qj + 256 + 8 * t + 4 * h, 0x10));
        }
    } else if (type == GGML_Q6_K) {
        *S0 = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(o + 64 + 16 * (2 * g8) + 8 * h)));
        *S1 = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(o + 64 + 16 * (2 * g8 + 1) + 8 * h)));
        const __m256i m4 = _mm256_set1_epi8(15), m30 = _mm256_set1_epi8(0x30);
        for (int p = 0; p < 2; p++) {
            const uint8_t *qj = o + 320 + 192 * (2 * g8 + p);
            __m256i ql0 = _mm256_loadu_si256((const __m256i *)(qj + 32 * h));
            __m256i ql1 = _mm256_loadu_si256((const __m256i *)(qj + 64 + 32 * h));
            __m256i qh = _mm256_loadu_si256((const __m256i *)(qj + 128 + 32 * h));
            w[4 * p + 0] = _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_and_si256(_mm256_slli_epi16(qh, 4), m30));
            w[4 * p + 1] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4), _mm256_and_si256(_mm256_slli_epi16(qh, 2), m30));
            w[4 * p + 2] = _mm256_or_si256(_mm256_and_si256(ql1, m4), _mm256_and_si256(qh, m30));
            w[4 * p + 3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4), _mm256_and_si256(_mm256_srli_epi16(qh, 2), m30));
        }
    } else { // GGML_Q3_K
        __m256i scl = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(o + 64 + 16 * g8 + 8 * h)));
        __m256i sch = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(o + 192 + 16 * (g8 / 2) + 8 * h)));
        const __m256i n15 = _mm256_set1_epi32(15), n3 = _mm256_set1_epi32(3), c32 = _mm256_set1_epi32(32);
        int sh0 = 2 * ((2 * g8) % 4), sh1 = sh0 + 2;
        *S0 = _mm256_sub_epi32(_mm256_or_si256(_mm256_and_si256(scl, n15),
                                               _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(sch, sh0), n3), 4)), c32);
        *S1 = _mm256_sub_epi32(_mm256_or_si256(_mm256_srli_epi32(scl, 4),
                                               _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(sch, sh1), n3), 4)), c32);
        const uint8_t *qg = o + 256 + 192 * g8;
        const __m256i m3 = _mm256_set1_epi8(3);
        for (int p = 0; p < 2; p++) {
            __m256i q = _mm256_loadu_si256((const __m256i *)(qg + 64 * p + 32 * h));
            w[4 * p + 0] = _mm256_or_si256(_mm256_and_si256(q, m3), kq2_bitmask(qg + 128 + 8 * (4 * p + 0) + 4 * h, 4));
            w[4 * p + 1] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 2), m3), kq2_bitmask(qg + 128 + 8 * (4 * p + 1) + 4 * h, 4));
            w[4 * p + 2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 4), m3), kq2_bitmask(qg + 128 + 8 * (4 * p + 2) + 4 * h, 4));
            w[4 * p + 3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 6), m3), kq2_bitmask(qg + 128 + 8 * (4 * p + 3) + 4 * h, 4));
        }
    }
}

KQ_EXACT static inline __attribute__((always_inline)) void kq2_blk(const int type, const int NC, float *out, size_t ldo,
                                                                   const uint8_t *wb, int k, int nc, const int8_t *xq,
                                                                   size_t ldx, const float *xs, size_t ldxs,
                                                                   const float *xf, size_t ldxf) { RQ_FP_EXACT
    const int sbb = kq_sb_bytes(type), mins = type == GGML_Q4_K || type == GGML_Q5_K;
    __m256 val[NC][2];
    for (int c = 0; c < NC; c++) val[c][0] = val[c][1] = _mm256_setzero_ps();
    for (int s = 0; s < k / QK_K; s++) {
        const uint8_t *o = wb + (size_t)s * sbb;
        __m256 D[2], Dm[2];
        if (mins) {
            D[0] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)o));
            D[1] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(o + 16)));
            Dm[0] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(o + 32)));
            Dm[1] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(o + 48)));
        } else {
            D[0] = _mm256_loadu_ps((const float *)o);
            D[1] = _mm256_loadu_ps((const float *)(o + 32));
            Dm[0] = Dm[1] = _mm256_setzero_ps();
        }
        for (int g8 = 0; g8 < 8; g8++) {
            int g = 8 * s + g8;
            int32_t X0[NC], X1[NC];
            if (!mins) {
                for (int c = 0; c < NC; c++) {
                    if (c >= nc) break;
                    const int8_t *x = xq + c * ldx + 32 * g;
                    X0[c] = kq2_xsum16(x);
                    X1[c] = kq2_xsum16(x + 16);
                }
            }
            for (int h = 0; h < 2; h++) {
                __m256i w[8], S0, S1, M = _mm256_setzero_si256();
                kq2_unpack_group(type, o, g8, h, w, &S0, &S1, &M);
                if (mins) {
                    __m256 ds = _mm256_mul_ps(D[h], _mm256_cvtepi32_ps(S0));
                    __m256 dm = _mm256_mul_ps(Dm[h], _mm256_cvtepi32_ps(M));
                    for (int c = 0; c < NC; c++) {
                        if (c >= nc) break;
                        const int8_t *x = xq + c * ldx + 32 * g;
                        __m256i isum;
                        if (type == GGML_Q4_K) {
                            const __m256i ones16 = _mm256_set1_epi16(1);
                            __m256i s0 = _mm256_maddubs_epi16(w[0], kq2_bc4(x));
                            s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(w[1], kq2_bc4(x + 4)));
                            s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(w[2], kq2_bc4(x + 8)));
                            s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(w[3], kq2_bc4(x + 12)));
                            s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(w[4], kq2_bc4(x + 16)));
                            s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(w[5], kq2_bc4(x + 20)));
                            s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(w[6], kq2_bc4(x + 24)));
                            s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(w[7], kq2_bc4(x + 28)));
                            isum = _mm256_madd_epi16(s0, ones16);
                        } else {
                            isum = _mm256_add_epi32(kq2_dot16_u4(w, x), kq2_dot16_u4(w + 4, x + 16));
                        }
                        __m256 a = _mm256_mul_ps(_mm256_mul_ps(ds, _mm256_set1_ps(xs[c * ldxs + g])), _mm256_cvtepi32_ps(isum));
                        __m256 b = _mm256_mul_ps(dm, _mm256_set1_ps(xf[c * ldxf + g]));
                        val[c][h] = _mm256_add_ps(val[c][h], _mm256_sub_ps(a, b));
                    }
                } else {
                    const int sh = type == GGML_Q6_K ? 5 : 2; // 32 * X or 4 * X
                    for (int c = 0; c < NC; c++) {
                        if (c >= nc) break;
                        const int8_t *x = xq + c * ldx + 32 * g;
                        __m256i t0 = _mm256_sub_epi32(type == GGML_Q6_K ? kq2_dot16_u2(w, x) : kq2_dot16_u4(w, x),
                                                      _mm256_set1_epi32(X0[c] << sh));
                        __m256i t1 = _mm256_sub_epi32(type == GGML_Q6_K ? kq2_dot16_u2(w + 4, x + 16) : kq2_dot16_u4(w + 4, x + 16),
                                                      _mm256_set1_epi32(X1[c] << sh));
                        __m256i I = _mm256_add_epi32(_mm256_mullo_epi32(S0, t0), _mm256_mullo_epi32(S1, t1));
                        __m256 dx = _mm256_mul_ps(D[h], _mm256_set1_ps(xs[c * ldxs + g]));
                        val[c][h] = _mm256_add_ps(val[c][h], _mm256_mul_ps(dx, _mm256_cvtepi32_ps(I)));
                    }
                }
            }
        }
    }
    for (int c = 0; c < NC; c++) {
        if (c >= nc) break;
        _mm256_storeu_ps(out + c * ldo, val[c][0]);
        _mm256_storeu_ps(out + c * ldo + 8, val[c][1]);
    }
}

KQ_EXACT static inline __attribute__((always_inline)) void kq2f_blk(const int type, const int NC, float *out, size_t ldo,
                                                                    const uint8_t *wb, int k, int nc, const int8_t *xq,
                                                                    size_t ldx, const float *xs, size_t ldxs) { RQ_FP_EXACT
    const int sbb = kq_sb_bytes(type), mins = type == GGML_Q4_K || type == GGML_Q5_K;
    __m256 val[NC][2];
    for (int c = 0; c < NC; c++) val[c][0] = val[c][1] = _mm256_setzero_ps();
    for (int s = 0; s < k / QK_K; s++) {
        const uint8_t *o = wb + (size_t)s * sbb;
        __m256 D[2], Dm[2];
        if (mins) {
            D[0] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)o));
            D[1] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(o + 16)));
            Dm[0] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(o + 32)));
            Dm[1] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(o + 48)));
        } else {
            D[0] = _mm256_loadu_ps((const float *)o);
            D[1] = _mm256_loadu_ps((const float *)(o + 32));
            Dm[0] = Dm[1] = _mm256_setzero_ps();
        }
        __m256i Isb[NC][2], Msb[NC][2];
        for (int c = 0; c < NC; c++) {
            Isb[c][0] = Isb[c][1] = _mm256_setzero_si256();
            if (mins) Msb[c][0] = Msb[c][1] = _mm256_setzero_si256();
        }
        for (int g8 = 0; g8 < 8; g8++) {
            int g = 8 * s + g8;
            int8_t xp[NC][32];
            int32_t X0[NC], X1[NC];
            const __m256i m128 = _mm256_set1_epi8((char)-128);
            for (int c = 0; c < NC; c++) {
                if (c >= nc) break;
                __m256i v = _mm256_loadu_si256((const __m256i *)(xq + c * ldx + 32 * g));
                _mm256_storeu_si256((__m256i *)xp[c], v);
                __m256i sad = _mm256_sad_epu8(_mm256_xor_si256(v, m128), _mm256_setzero_si256());
                __m128i lo = _mm256_castsi256_si128(sad), hi = _mm256_extracti128_si256(sad, 1);
                X0[c] = _mm_cvtsi128_si32(_mm_add_epi64(lo, _mm_unpackhi_epi64(lo, lo))) - 2048;
                X1[c] = _mm_cvtsi128_si32(_mm_add_epi64(hi, _mm_unpackhi_epi64(hi, hi))) - 2048;
            }
            for (int h = 0; h < 2; h++) {
                __m256i w[8], S0, S1, M = _mm256_setzero_si256();
                kq2_unpack_group(type, o, g8, h, w, &S0, &S1, &M);
                if (mins) {
                    int c = 0;
                    if (type == GGML_Q4_K && NC >= 4) {
                        const __m256i ones16 = _mm256_set1_epi16(1);
                        for (; c + 4 <= nc; c += 4) {
                            const int8_t *x0 = xp[c + 0], *x1 = xp[c + 1], *x2 = xp[c + 2], *x3 = xp[c + 3];
                            __m256i s0 = _mm256_maddubs_epi16(w[0], kq2_bc4(x0));
                            __m256i s1 = _mm256_maddubs_epi16(w[0], kq2_bc4(x1));
                            __m256i s2 = _mm256_maddubs_epi16(w[0], kq2_bc4(x2));
                            __m256i s3 = _mm256_maddubs_epi16(w[0], kq2_bc4(x3));
                            for (int t = 1; t < 8; t++) {
                                __m256i wt = w[t];
                                s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(wt, kq2_bc4(x0 + 4 * t)));
                                s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(wt, kq2_bc4(x1 + 4 * t)));
                                s2 = _mm256_add_epi16(s2, _mm256_maddubs_epi16(wt, kq2_bc4(x2 + 4 * t)));
                                s3 = _mm256_add_epi16(s3, _mm256_maddubs_epi16(wt, kq2_bc4(x3 + 4 * t)));
                            }
                            Isb[c + 0][h] = _mm256_add_epi32(Isb[c + 0][h], _mm256_mullo_epi32(S0, _mm256_madd_epi16(s0, ones16)));
                            Isb[c + 1][h] = _mm256_add_epi32(Isb[c + 1][h], _mm256_mullo_epi32(S0, _mm256_madd_epi16(s1, ones16)));
                            Isb[c + 2][h] = _mm256_add_epi32(Isb[c + 2][h], _mm256_mullo_epi32(S0, _mm256_madd_epi16(s2, ones16)));
                            Isb[c + 3][h] = _mm256_add_epi32(Isb[c + 3][h], _mm256_mullo_epi32(S0, _mm256_madd_epi16(s3, ones16)));
                            Msb[c + 0][h] = _mm256_add_epi32(Msb[c + 0][h], _mm256_mullo_epi32(M, _mm256_set1_epi32(X0[c + 0] + X1[c + 0])));
                            Msb[c + 1][h] = _mm256_add_epi32(Msb[c + 1][h], _mm256_mullo_epi32(M, _mm256_set1_epi32(X0[c + 1] + X1[c + 1])));
                            Msb[c + 2][h] = _mm256_add_epi32(Msb[c + 2][h], _mm256_mullo_epi32(M, _mm256_set1_epi32(X0[c + 2] + X1[c + 2])));
                            Msb[c + 3][h] = _mm256_add_epi32(Msb[c + 3][h], _mm256_mullo_epi32(M, _mm256_set1_epi32(X0[c + 3] + X1[c + 3])));
                        }
                    }
                    for (; c < NC && c < nc; c++) {
                        const int8_t *x = xp[c];
                        __m256i isum;
                        if (type == GGML_Q4_K) {
                            const __m256i ones16 = _mm256_set1_epi16(1);
                            __m256i s0 = _mm256_maddubs_epi16(w[0], kq2_bc4(x));
                            s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(w[1], kq2_bc4(x + 4)));
                            s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(w[2], kq2_bc4(x + 8)));
                            s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(w[3], kq2_bc4(x + 12)));
                            s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(w[4], kq2_bc4(x + 16)));
                            s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(w[5], kq2_bc4(x + 20)));
                            s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(w[6], kq2_bc4(x + 24)));
                            s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(w[7], kq2_bc4(x + 28)));
                            isum = _mm256_madd_epi16(s0, ones16);
                        } else {
                            isum = _mm256_add_epi32(kq2_dot16_u4(w, x), kq2_dot16_u4(w + 4, x + 16));
                        }
                        Isb[c][h] = _mm256_add_epi32(Isb[c][h], _mm256_mullo_epi32(S0, isum));
                        Msb[c][h] = _mm256_add_epi32(Msb[c][h], _mm256_mullo_epi32(M, _mm256_set1_epi32(X0[c] + X1[c])));
                    }
                } else {
                    const int sh = type == GGML_Q6_K ? 5 : 2;
                    for (int c = 0; c < NC; c++) {
                        if (c >= nc) break;
                        const int8_t *x = xp[c];
                        __m256i t0 = _mm256_sub_epi32(type == GGML_Q6_K ? kq2_dot16_u2(w, x) : kq2_dot16_u4(w, x),
                                                      _mm256_set1_epi32(X0[c] << sh));
                        __m256i t1 = _mm256_sub_epi32(type == GGML_Q6_K ? kq2_dot16_u2(w + 4, x + 16) : kq2_dot16_u4(w + 4, x + 16),
                                                      _mm256_set1_epi32(X1[c] << sh));
                        Isb[c][h] = _mm256_add_epi32(Isb[c][h],
                                                     _mm256_add_epi32(_mm256_mullo_epi32(S0, t0), _mm256_mullo_epi32(S1, t1)));
                    }
                }
            }
        }
        for (int c = 0; c < NC; c++) {
            if (c >= nc) break;
            __m256 a = _mm256_set1_ps(xs[c * ldxs + 8 * s]);
            for (int h = 0; h < 2; h++) {
                __m256 t = _mm256_mul_ps(_mm256_mul_ps(D[h], a), _mm256_cvtepi32_ps(Isb[c][h]));
                if (mins) t = _mm256_sub_ps(t, _mm256_mul_ps(_mm256_mul_ps(Dm[h], a), _mm256_cvtepi32_ps(Msb[c][h])));
                val[c][h] = _mm256_add_ps(val[c][h], t);
            }
        }
    }
    for (int c = 0; c < NC; c++) {
        if (c >= nc) break;
        _mm256_storeu_ps(out + c * ldo, val[c][0]);
        _mm256_storeu_ps(out + c * ldo + 8, val[c][1]);
    }
}

#ifndef KQ2_NC
#define KQ2_NC 8
#endif
#ifndef KQ2_NCW
#define KQ2_NCW 32
#endif

#define KQ2_INST(NAME, TYPE) \
    KQ_EXACT static void NAME##_1(float *out, size_t ldo, const uint8_t *wb, int k, int nc, const int8_t *xq, size_t ldx, \
                                  const float *xs, size_t ldxs, const float *xf, size_t ldxf) { \
        kq2_blk(TYPE, 1, out, ldo, wb, k, nc, xq, ldx, xs, ldxs, xf, ldxf); \
    } \
    KQ_EXACT static void NAME##_8(float *out, size_t ldo, const uint8_t *wb, int k, int nc, const int8_t *xq, size_t ldx, \
                                  const float *xs, size_t ldxs, const float *xf, size_t ldxf) { \
        kq2_blk(TYPE, KQ2_NC, out, ldo, wb, k, nc, xq, ldx, xs, ldxs, xf, ldxf); \
    } \
    KQ_EXACT static void NAME##_w(float *out, size_t ldo, const uint8_t *wb, int k, int nc, const int8_t *xq, size_t ldx, \
                                  const float *xs, size_t ldxs, const float *xf, size_t ldxf) { \
        kq2_blk(TYPE, KQ2_NCW, out, ldo, wb, k, nc, xq, ldx, xs, ldxs, xf, ldxf); \
    } \
    KQ_EXACT static void NAME##f_1(float *out, size_t ldo, const uint8_t *wb, int k, int nc, const int8_t *xq, size_t ldx, \
                                   const float *xs, size_t ldxs) { \
        kq2f_blk(TYPE, 1, out, ldo, wb, k, nc, xq, ldx, xs, ldxs); \
    } \
    KQ_EXACT static void NAME##f_8(float *out, size_t ldo, const uint8_t *wb, int k, int nc, const int8_t *xq, size_t ldx, \
                                   const float *xs, size_t ldxs) { \
        kq2f_blk(TYPE, KQ2_NC, out, ldo, wb, k, nc, xq, ldx, xs, ldxs); \
    } \
    KQ_EXACT static void NAME##f_w(float *out, size_t ldo, const uint8_t *wb, int k, int nc, const int8_t *xq, size_t ldx, \
                                   const float *xs, size_t ldxs) { \
        kq2f_blk(TYPE, KQ2_NCW, out, ldo, wb, k, nc, xq, ldx, xs, ldxs); \
    }
KQ2_INST(kq2_q4, GGML_Q4_K)
KQ2_INST(kq2_q5, GGML_Q5_K)
KQ2_INST(kq2_q6, GGML_Q6_K)
KQ2_INST(kq2_q3, GGML_Q3_K)

typedef void (*Kq2Fn)(float *, size_t, const uint8_t *, int, int, const int8_t *, size_t, const float *, size_t, const float *, size_t);
typedef void (*Kq2fFn)(float *, size_t, const uint8_t *, int, int, const int8_t *, size_t, const float *, size_t);

static inline void kq2_rows(int type, float *out, size_t ldo, const int8_t *xq, size_t ldx, const float *xs, const float *xf,
                            int nb, const uint8_t *kp, int k, int rb0, int rb1) {
    // (xf: k / 32 sums per activation row (act_prep_row, matvec_prep), not the row stride of xq / xs: ldx can be larger)
    size_t bstride = (size_t)(k / QK_K) * kq_sb_bytes(type), ldxs = ldx / 32, ldxf = (size_t)k / 32;
    Kq2Fn f1 = type == GGML_Q4_K ? kq2_q4_1 : type == GGML_Q5_K ? kq2_q5_1 : type == GGML_Q3_K ? kq2_q3_1 : kq2_q6_1;
    Kq2Fn f8 = type == GGML_Q4_K ? kq2_q4_8 : type == GGML_Q5_K ? kq2_q5_8 : type == GGML_Q3_K ? kq2_q3_8 : kq2_q6_8;
    Kq2Fn fw = type == GGML_Q4_K ? kq2_q4_w : type == GGML_Q5_K ? kq2_q5_w : type == GGML_Q3_K ? kq2_q3_w : kq2_q6_w;
    for (int rb = rb0; rb < rb1; rb++) {
        const uint8_t *wb = kp + (size_t)rb * bstride;
        if (nb == 1) { f1(out + (size_t)rb * KQ_ROWS, ldo, wb, k, 1, xq, ldx, xs, ldxs, xf, ldxf); continue; }
        for (int b = 0, n; b < nb; b += n) {
            n = nb - b < KQ2_NCW ? nb - b : KQ2_NCW;
            (n <= KQ2_NC ? f8 : fw)(out + (size_t)b * ldo + (size_t)rb * KQ_ROWS, ldo, wb, k, n, xq + (size_t)b * ldx, ldx,
                                    xs + (size_t)b * ldxs, ldxs, xf ? xf + (size_t)b * ldxf : NULL, ldxf);
        }
    }
}

static inline void kq2f_rows(int type, float *out, size_t ldo, const int8_t *xq, size_t ldx, const float *xs,
                             int nb, const uint8_t *kp, int k, int rb0, int rb1) {
    size_t bstride = (size_t)(k / QK_K) * kq_sb_bytes(type), ldxs = ldx / 32;
    Kq2fFn f1 = type == GGML_Q4_K ? kq2_q4f_1 : type == GGML_Q5_K ? kq2_q5f_1 : type == GGML_Q3_K ? kq2_q3f_1 : kq2_q6f_1;
    Kq2fFn f8 = type == GGML_Q4_K ? kq2_q4f_8 : type == GGML_Q5_K ? kq2_q5f_8 : type == GGML_Q3_K ? kq2_q3f_8 : kq2_q6f_8;
    Kq2fFn fw = type == GGML_Q4_K ? kq2_q4f_w : type == GGML_Q5_K ? kq2_q5f_w : type == GGML_Q3_K ? kq2_q3f_w : kq2_q6f_w;
    for (int rb = rb0; rb < rb1; rb++) {
        const uint8_t *wb = kp + (size_t)rb * bstride;
        if (nb == 1) { f1(out + (size_t)rb * KQ_ROWS, ldo, wb, k, 1, xq, ldx, xs, ldxs); continue; }
        for (int b = 0, n; b < nb; b += n) {
            n = nb - b < KQ2_NCW ? nb - b : KQ2_NCW;
            (n <= KQ2_NC ? f8 : fw)(out + (size_t)b * ldo + (size_t)rb * KQ_ROWS, ldo, wb, k, n, xq + (size_t)b * ldx, ldx,
                                    xs + (size_t)b * ldxs, ldxs);
        }
    }
}
#endif // GWENEDEG_KQ2

static inline void kq_dot(int type, float *out, size_t ldo, const uint8_t *wb, int k, int nc, const int8_t *xq, size_t ldx,
                   const float *xs, size_t ldxs, const float *xf, size_t ldxf) {
    // one 16-row block of a K-quant matrix times nc <= KQ_NC activation rows
#ifdef GWENEDEG_KQ2
    if (nc == 1) {
        if (type == GGML_Q4_K) kq2_q4_1(out, ldo, wb, k, 1, xq, ldx, xs, ldxs, xf, ldxf);
        else if (type == GGML_Q5_K) kq2_q5_1(out, ldo, wb, k, 1, xq, ldx, xs, ldxs, xf, ldxf);
        else if (type == GGML_Q3_K) kq2_q3_1(out, ldo, wb, k, 1, xq, ldx, xs, ldxs, xf, ldxf);
        else kq2_q6_1(out, ldo, wb, k, 1, xq, ldx, xs, ldxs, xf, ldxf);
    } else {
        if (type == GGML_Q4_K) kq2_q4_8(out, ldo, wb, k, nc, xq, ldx, xs, ldxs, xf, ldxf);
        else if (type == GGML_Q5_K) kq2_q5_8(out, ldo, wb, k, nc, xq, ldx, xs, ldxs, xf, ldxf);
        else if (type == GGML_Q3_K) kq2_q3_8(out, ldo, wb, k, nc, xq, ldx, xs, ldxs, xf, ldxf);
        else kq2_q6_8(out, ldo, wb, k, nc, xq, ldx, xs, ldxs, xf, ldxf);
    }
    return;
#endif
    if (type == GGML_Q4_K)
        q4p_dot(out, ldo, wb, k, nc, xq, ldx, xs, ldxs, xf, ldxf);
    else if (type == GGML_Q5_K)
        q5p_dot(out, ldo, wb, k, nc, xq, ldx, xs, ldxs, xf, ldxf);
    else if (type == GGML_Q3_K)
        q3p_dot(out, ldo, wb, k, nc, xq, ldx, xs, ldxs);
    else
        q6p_dot(out, ldo, wb, k, nc, xq, ldx, xs, ldxs);
}

/* ---------------------------------------------------------------------------------------------
 * --act256 (RqModelOpts.act256; docs/v4h.md sections 11-12): one activation scale A per 256 values (forward.c quantize256
 * writes it to each of the super-block's 8 xs[g]). The K-quant matrices then use this definition instead of the one above:
 * the same integer sums, one fold per super-block s (A = xs[8 s]), each fp32 operation rounded, super-blocks in order:
 *   Q4_K / Q5_K (sub-blocks j of 32, X_j = the sum of the 32 activations of sub-block j):
 *     I = sum over j of sc_j * (sum of q * xq)        int32, exact: |I| <= 8 * 63 * 15 * 127 * 32 = 30.7M (Q5_K: 63.5M)
 *     M = sum over j of m_j * X_j                     int32, exact: |M| <= 8 * 63 * 4064 = 2.05M
 *     val = val + ((d * A) * (float) I - (dmin * A) * (float) M)
 *   Q6_K / Q3_K: the 16 sub-blocks' sc_j * t_j of the definition above summed over the super-block (int32, exact: Q6_K
 *     |I| <= 16 * 128 * 32 * 127 * 16 = 133.2M, Q3_K <= 16 * 32 * 4 * 127 * 16 = 4.2M), val = val + (d * A) * (float) I
 * (xf is not used.) kqf_dot is the definition (the generic and NEON builds' kernel); the AVX-512 rows (kqf512_rows) and
 * tiled (kqf512_gemm_item) kernels are bit-identical to it (tests/kernels/flat_bench.c).
 */
KQ_EXACT static inline __attribute__((always_inline))
void kqf_unpack(const int type, const uint8_t *o, int g8, uint8_t w[KQ_ROWS][32], uint8_t wh[2][KQ_ROWS][16],
                int32_t S[KQ_ROWS][2], int32_t Mn[KQ_ROWS]) {
    // group g8 of a repacked super-block o (Q3P .. Q6P): the codes as stored, unsigned (Q4_K / Q5_K: q, in w; Q6_K: q + 32,
    // Q3_K: q + 4, the halves in wh: kqf_dot takes the offset off with the activation sums, as q6p_dot / q3p_dot), the
    // scale of each half S
    // (Q4_K / Q5_K: sc_j twice; Q3_K: sc - 32), the min Mn (Q4_K / Q5_K); the loops of q4p_dot .. q3p_dot
    if (type == GGML_Q4_K || type == GGML_Q5_K) {
        const int q5 = type == GGML_Q5_K;
        const uint8_t *qs = o + 320 + (q5 ? 320 : 256) * g8;
        uint64_t mask[8] = { 0 };
        if (q5) memcpy(mask, qs + 256, sizeof(mask));
        for (int c = 0; c < 4; c++)
            for (int r = 0; r < KQ_ROWS; r++)
                for (int b = 0; b < 4; b++) {
                    uint8_t v = qs[64 * c + 4 * r + b];
                    w[r][8 * c + b] = (uint8_t)((v & 15) | (mask[2 * c] >> (4 * r + b) & 1) << 4);
                    w[r][8 * c + 4 + b] = (uint8_t)((v >> 4) | (mask[2 * c + 1] >> (4 * r + b) & 1) << 4);
                }
        for (int r = 0; r < KQ_ROWS; r++) {
            S[r][0] = S[r][1] = o[64 + 16 * g8 + r];
            Mn[r] = o[192 + 16 * g8 + r];
        }
    } else if (type == GGML_Q6_K) {
        for (int h = 0; h < 2; h++) {
            int j = 2 * g8 + h;
            const uint8_t *ql = o + 320 + 192 * j, *qh = ql + 128;
            for (int r = 0; r < KQ_ROWS; r++) {
                S[r][h] = (int8_t)o[64 + 16 * j + r];
                for (int t = 0; t < 4; t++)
                    for (int b = 0; b < 4; b++)
                        wh[h][r][4 * t + b] = (uint8_t)((ql[64 * (t >> 1) + 4 * r + b] >> (4 * (t & 1)) & 15) |
                                                             (qh[4 * r + b] >> (2 * t) & 3) << 4);
            }
        }
    } else {
        const uint8_t *qg = o + 256 + 192 * g8;
        uint64_t mask[8];
        memcpy(mask, qg + 128, sizeof(mask));
        for (int h = 0; h < 2; h++) {
            int j = 2 * g8 + h;
            for (int r = 0; r < KQ_ROWS; r++) {
                S[r][h] = ((o[64 + 16 * g8 + r] >> (4 * h) & 15) | (o[192 + 16 * (j / 4) + r] >> (2 * (j % 4)) & 3) << 4) - 32;
                for (int t = 0; t < 4; t++)
                    for (int b = 0; b < 4; b++)
                        wh[h][r][4 * t + b] = (uint8_t)((qg[64 * h + 4 * r + b] >> (2 * t) & 3) |
                                                             (int)(mask[4 * h + t] >> (4 * r + b) & 1) << 2);
            }
        }
    }
}

KQ_EXACT static inline __attribute__((always_inline))
void kqf_dot_t(const int type, float *out, size_t ldo, const uint8_t *wb, int k, int nc, const int8_t *xq, size_t ldx,
               const float *xs, size_t ldxs) { RQ_FP_EXACT
    // kqf_dot for one type (a compile-time constant: the loops specialized)
    const int mins = type == GGML_Q4_K || type == GGML_Q5_K, B = type == GGML_Q6_K ? 32 : type == GGML_Q3_K ? 4 : 0;
    const int sbb = kq_sb_bytes(type);
    float val[KQ_NC][KQ_ROWS];
    memset(val, 0, sizeof(val));
    for (int s = 0; s < k / QK_K; s++) {
        const uint8_t *o = wb + (size_t)s * sbb;
        float d[KQ_ROWS], dmin[KQ_ROWS];
        int32_t I[KQ_NC][KQ_ROWS], M[KQ_NC][KQ_ROWS];
        memset(I, 0, sizeof(I));
        memset(M, 0, sizeof(M));
        for (int r = 0; r < KQ_ROWS; r++) {
            if (mins) {
                d[r] = fp16_to_f32(kq_u16(o + 2 * r));
                dmin[r] = fp16_to_f32(kq_u16(o + 32 + 2 * r));
            } else {
                memcpy(&d[r], o + 4 * r, 4);
                dmin[r] = 0.0f;
            }
        }
        for (int g8 = 0; g8 < 8; g8++) {
            uint8_t w[KQ_ROWS][32], wh[2][KQ_ROWS][16]; // (Q4_K / Q5_K: w; Q6_K / Q3_K: the two halves, wh)
            int32_t S[KQ_ROWS][2], Mn[KQ_ROWS];
            kqf_unpack(type, o, g8, w, wh, S, Mn);
            for (int c = 0; c < nc; c++) {
                const int8_t *x = xq + c * ldx + 32 * (8 * s + g8);
                int32_t X0 = 0, X1 = 0;
                for (int i = 0; i < 16; i++) {
                    X0 += x[i];
                    X1 += x[16 + i];
                }
                for (int r = 0; r < KQ_ROWS; r++) {
                    if (mins) { // (one scale per 32: the sum over the group, as q4p_dot)
                        int32_t t = 0;
                        for (int i = 0; i < 32; i++)
                            t += w[r][i] * x[i];
                        I[c][r] += S[r][0] * t;
                        M[c][r] += Mn[r] * (X0 + X1);
                    } else { // (sub-blocks of 16: the codes' offset B through the sums, as q6p_dot / q3p_dot)
                        int32_t t[2];
                        for (int h = 0; h < 2; h++) {
                            int32_t th = 0;
                            for (int i = 0; i < 16; i++)
                                th += wh[h][r][i] * x[16 * h + i];
                            t[h] = th;
                        }
                        I[c][r] += S[r][0] * (t[0] - B * X0) + S[r][1] * (t[1] - B * X1);
                    }
                }
            }
        }
        for (int c = 0; c < nc; c++) {
            float a = xs[c * ldxs + 8 * s];
            for (int r = 0; r < KQ_ROWS; r++) {
                if (mins) val[c][r] = val[c][r] + ((d[r] * a) * (float)I[c][r] - (dmin[r] * a) * (float)M[c][r]);
                else val[c][r] = val[c][r] + (d[r] * a) * (float)I[c][r];
            }
        }
    }
    for (int c = 0; c < nc; c++)
        memcpy(out + c * ldo, val[c], sizeof(val[c]));
}

KQ_EXACT static void kqf_dot(int type, float *out, size_t ldo, const uint8_t *wb, int k, int nc, const int8_t *xq, size_t ldx,
                             const float *xs, size_t ldxs) {
    // kq_dot under --act256 (the definition above; no xf): xs[c * ldxs + 8 s] is row c's scale of super-block s
#ifdef GWENEDEG_KQ2
    if (nc == 1) {
        switch (type) {
        case GGML_Q4_K: kq2_q4f_1(out, ldo, wb, k, 1, xq, ldx, xs, ldxs); return;
        case GGML_Q5_K: kq2_q5f_1(out, ldo, wb, k, 1, xq, ldx, xs, ldxs); return;
        case GGML_Q6_K: kq2_q6f_1(out, ldo, wb, k, 1, xq, ldx, xs, ldxs); return;
        default: kq2_q3f_1(out, ldo, wb, k, 1, xq, ldx, xs, ldxs); return;
        }
    }
    switch (type) {
    case GGML_Q4_K: kq2_q4f_8(out, ldo, wb, k, nc, xq, ldx, xs, ldxs); return;
    case GGML_Q5_K: kq2_q5f_8(out, ldo, wb, k, nc, xq, ldx, xs, ldxs); return;
    case GGML_Q6_K: kq2_q6f_8(out, ldo, wb, k, nc, xq, ldx, xs, ldxs); return;
    default: kq2_q3f_8(out, ldo, wb, k, nc, xq, ldx, xs, ldxs); return;
    }
#endif
    switch (type) {
    case GGML_Q4_K: kqf_dot_t(GGML_Q4_K, out, ldo, wb, k, nc, xq, ldx, xs, ldxs); break;
    case GGML_Q5_K: kqf_dot_t(GGML_Q5_K, out, ldo, wb, k, nc, xq, ldx, xs, ldxs); break;
    case GGML_Q6_K: kqf_dot_t(GGML_Q6_K, out, ldo, wb, k, nc, xq, ldx, xs, ldxs); break;
    default: kqf_dot_t(GGML_Q3_K, out, ldo, wb, k, nc, xq, ldx, xs, ldxs); break;
    }
}

#endif // GWENEDEG_KQUANTS_H
