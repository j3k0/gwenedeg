/* Low-bit GGUF quants: Q2_K and ggml's i-quants IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS (as in
 * llama.cpp's IQ2_M / IQ3_M / "IQ2-mix" files, e.g. Underdog Saluki 27B 1.0): the block formats, their dequantization,
 * the repacked layouts the matmul kernels read, the arithmetic of a matmul output (the definition below), the generic
 * C kernel, the AVX-512 VNNI one and the NEON one (any build: the generic one; GWENEDEG_VNNI: iq512_*; NEON: iqn_*). Like
 * kquants.h for Q3_K .. Q6_K, and on the same activations (int8 xq in groups of 32 with fp32 scales xs), so a matrix
 * of any of these types can sit next to K-quant and Q8_0 ones (a fused q / k / v or gate / up phase mixes them).
 *
 * Block formats (ggml-common.h, ggml-quants.c dequantize_row_*; super-blocks of QK_K = 256 values of one row; the
 * codebooks are in iq_grids.h; ksigns(s) = s | (popcount(s) & 1) << 7 completes 7 stored sign bits of 8 values):
 *   Q2_K, 84 bytes: scales[16], qs[64], fp16 d, fp16 dmin. Value i: q = (qs[32 (i / 128) + i % 32] >> 2 (i / 32 % 4))
 *     & 3, sub-block j = i / 16 with sc = scales[j] & 15, m = scales[j] >> 4. w = (d * sc) * q - dmin * m
 *   IQ2_XXS, 66 bytes: fp16 d, then per group ib (32 values) two u32 a0, a1: byte l of a0 = grid index of values 8 l ..
 *     8 l + 7 (iq2xxs_grid), signs ksigns(a1 >> 7 l & 127), ls = a1 >> 28. w = (d * (0.5 + ls) * 0.25) * grid * sign
 *   IQ2_XS, 74 bytes: fp16 d, u16 qs[32] (qs[4 ib + l]: 9-bit index into iq2xs_grid, signs ksigns(qs >> 9)),
 *     scales[8] (scales[ib]: low nibble the first 16 values, high nibble the second). w = (d * (0.5 + sc) * 0.25) * grid * sign
 *   IQ2_S, 82 bytes: fp16 d, qs[32] (low 8 bits of the index of chunk 4 ib + l), signs[32] (raw: bit j = value j of the
 *     chunk), qh[8] (bits 2 l, 2 l + 1 of qh[ib]: index bits 8, 9; iq2s_grid), scales[8] (as IQ2_XS)
 *   IQ3_XXS, 98 bytes: fp16 d, qs[64] (qs[8 ib + t]: index into iq3xxs_grid of values 4 t .. 4 t + 3), then per group a
 *     u32 a: signs ksigns(a >> 7 l & 127) of chunk l (8 values), ls = a >> 28. w = (d * (0.5 + ls) * 0.5) * grid * sign
 *   IQ3_S, 110 bytes: fp16 d, qs[64] (qs[8 ib + t]: low 8 bits of step t's index), qh[8] (bit t of qh[ib]: bit 8),
 *     signs[32] (raw, chunk 4 ib + l), scales[4] (nibble ib % 2 of scales[ib / 2]; iq3s_grid). w = (d * (1 + 2 sc)) * grid * sign
 *   IQ1_S, 50 bytes: fp16 d, qs[32] (low 8 bits of chunk 4 ib + l's index into iq1s_grid: int8 -1 / 0 / 1), u16 qh[8]:
 *     qh[ib] bits 3 l .. 3 l + 2 = index bits 8..10 of chunk l, bits 12..14 the scale s, bit 15 the sign of delta.
 *     w = (d * (2 s + 1)) * (grid + delta), delta = +-0.125
 *   IQ1_M, 56 bytes: qs[32] (as IQ1_S), qh[16] (nibble l % 2 of qh[2 ib + l / 2]: index bits 8..10 of chunk l, bit 3 its
 *     delta sign), u16 sc[4]: the 3-bit scales of the 16 sub-blocks of 16 (bits 6 (ib % 2) and + 3 of sc[ib / 2]), the
 *     fp16 d in their top nibbles (sc[0] >> 12 | (sc[1] >> 8 & 0xf0) | (sc[2] >> 4 & 0xf00) | (sc[3] & 0xf000))
 *   IQ4_XS, 136 bytes: fp16 d, u16 scales_h, scales_l[4], qs[128]: ls = (nibble ib % 2 of scales_l[ib / 2]) | (bits
 *     2 ib, 2 ib + 1 of scales_h) << 4; qs[16 ib + j] low nibble = value j, high nibble = value 16 + j (kvalues_iq4nl).
 *     w = (d * (ls - 32)) * kvalues_iq4nl[q]
 * Dequantization (iq_dequant_row: embedding rows, the -m dequant hook) uses ggml's expressions. Every one of them is
 * exact in fp32 except Q2_K's final subtraction (d has 11 significant bits, the scale factor <= 5, the value <= 7:
 * IQ4_XS 11 + 5 + 7 = 23 bits; delta = 1 / 8), so the value does not depend on how the product is grouped:
 * w = (D * S) * v below gives the same float, sign of zero included.
 *
 * Integer form: every type is w = D * S * v with D per row and super-block (fp32, exact), S an integer per sub-block of
 * 16 values and v a small integer per value:
 *   type      D           S (per 16; = per 32 where marked)   v                           bias B (AVX-512)
 *   Q2_K      d           sc (and the min m: dmin)            q 0..3                      0
 *   IQ2_XXS   d / 8       2 ls + 1 (32)                       +-{8, 25, 43}               43
 *   IQ2_XS    d / 8       2 sc + 1                            +-{8, 25, 43}               43
 *   IQ2_S     d / 8       2 sc + 1                            +-{8, 25, 43}               43
 *   IQ3_XXS   d / 4       2 ls + 1 (32)                       +-{4 .. 62}                 62
 *   IQ3_S     d           2 sc + 1 (32)                       +-{1 .. 15}                 15
 *   IQ1_S     d / 8       2 s + 1 (32)                        8 grid + (delta < 0 ? -1 : 1)   9
 *   IQ1_M     d / 8       2 s + 1                             8 grid +- 1 (delta per 8)   9
 *   IQ4_XS    d           ls - 32 (32)                        kvalues_iq4nl -127..113     128
 *
 * Arithmetic of output row r (W row r . x), the definition. Every operation is an fp32 operation rounded to nearest,
 * no FMA contraction, no reassociation; groups g = 0 .. k/32 - 1 in order, val = 0 at the start; super-block s = g / 8
 * of the row, sub-blocks h = 0, 1 (the 2 x 16 values of group g):
 *   T_h = sum over the 16 values of v * xq                    (int32, exact)
 *   I = S_0 * T_0 + S_1 * T_1                                (int32, exact: |I| <= 31 * 62 * 127 * 32 < 2^23,
 *                                                              IQ4_XS 32 * 127 * 127 * 32 < 2^24)
 *   val = val + (D * xs[g]) * (float) I
 *   Q2_K: also M = m_0 * X_0 + m_1 * X_1 (X_h: the sum of the 16 xq of sub-block h), and
 *   val = val + ((d * xs[g]) * (float) I - (dmin * xs[g]) * (float) M)
 * The integer parts may be computed in any order. AVX-512 (vpdpbusd: u8 x s8) takes the codes as u8 v + B and removes
 * the bias with the activation sums of 16 (c16 of kquants.h, -32 X): T_h = sum (v + B) xq + B (c16 >> 5).
 *
 * Repacked layouts, for (d, k) matrices with d % 16 == 0, k % 256 == 0: as kquants.h, block rb = rows 16 rb .. 16 rb +
 * 15, super-block s at kp + (rb * k / 256 + s) * SB (one block contiguous over all k). The file's fields stay as they
 * are (IQ1: its grid indices replaced by their codes), transposed over the block's 16 rows so that a field of the 16
 * rows is one load ("lane r" = dword lane r = row r): per group g the grid indices lane-major (byte 4 r + l = chunk l of
 * row r), the sign bits as one 64-bit mask per step of 4 columns t (bit 4 r + b = value 4 t + b of row r is negative),
 * the scales as nibbles in one dword per row. Sizes per row and super-block (file: ...): SB / 16.
 *   common  +0  uint16 d[16]   the fp16 d of row r (IQ1_M: the assembled one; Q2_K: then uint16 dmin[16] at +32)
 *   Q2P     SB 1344 (84 = file). +64 uint8 scm[16][16] at 16 j + r: scales[j] of row r. +320 + 128 g + 64 h: lane r,
 *           byte b, bits 2 t, 2 t + 1 = q of column 32 g + 16 h + 4 t + b (t < 4)
 *   I2XXS   SB 1120 (70; file 66). +32 uint32 sc[16]: nibble g = ls of group g. +96 + 128 g: idx[16][4] (byte 4 r + l:
 *           the grid index of chunk l of row r: lane-major, so one table lookup of the 64 bytes gives every step's
 *           codes in its lane), +64 sgn[8] (uint64, step t of the group)
 *   I2XS,   SB 1312 (82; IQ2_XS file 74, IQ2_S 82). +32 uint32 sc[2][16]: at 64 p + 4 r nibble 2 (g % 4) + h = the scale
 *   I2S     of sub-block h of group g = 4 p + g % 4. +160 + 144 g: idx[16][4] (low 8 bits, lane-major), +64 hi[16] (bits
 *           2 l, 2 l + 1: index bits 8, 9 of chunk l; IQ2_XS: bit 2 l only), +80 sgn[8]
 *   I3XXS   SB 1632 (102; file 98). +32 uint32 sc[16] (nibble g). +96 + 192 g: idx[2][16][4] (byte 64 h + 4 r + j: the
 *           index of step 4 h + j of row r, lane-major), +128 sgn[8]
 *   I3S     SB 1760 (110 = file). +32 uint32 sc[16] (nibble g). +96 + 208 g: idx[2][16][4] (low 8 bits), +128 hi[16] (bit t:
 *           index bit 8 of step t: the file's qh[g]), +144 sgn[8]
 *   I1S     SB 1136 (71; file 50). +32 uint32 sc[16] (nibble g: the 3-bit scale of group g). +96 uint16 dm[8] (bit r
 *           of dm[g]: the delta of group g of row r is negative). +112 + 128 g: clo[16][4], +64 chi[16][4] (byte 4 r +
 *           l: the low / high byte of iq1s_code[the index of chunk l of row r]: the 2048-entry codebook is looked up at
 *           load, which takes 0.6 more bits per weight; the kernels' gathers of it were 3x slower than the rest)
 *   I1M     SB 1248 (78; file 56). +32 uint32 sc[2][16] (as I2XS, 3-bit scales). +160 + 136 g: clo[16][4], +64 chi[16][4]
 *           (as I1S), +128 uint64 dm (bit 4 r + l: the delta of chunk l of row r is negative)
 *   I4XS    SB 2240 (140; file 136). +32 int8 sc[8][16] (16 g + r: ls - 32). +192 + 256 g: 4 chunks c of 64 bytes: lane
 *           r, byte b: low nibble = q of column 32 g + 8 c + b, high nibble = of column + 4 (Q4P's nibble order)
 *
 * IQ4_NL and Q2_0 (ggml-common.h block_iq4_nl, block_q2_0; INK.2: the Inkling-2-Mini file's ffn_down_exps, k = 1152) are
 * block formats of 32 / 64 values with one fp16 d per block and no super-block, so their "super-block" here is 64 values
 * (iq_unit; the matrix needs k % 64 == 0 instead of k % 256 == 0, d % 16 == 0 as before) and every function above that
 * counts super-blocks of QK_K takes iq_unit(type) for them (lq_unit for any matmul type):
 *   IQ4_NL, 18 bytes per 32 (the file's unit here: 2 blocks, 36 bytes): fp16 d, qs[16]: qs[j] low nibble = value j, high
 *     nibble = value 16 + j (kvalues_iq4nl: IQ4_XS's codebook). w = d * kvalues_iq4nl[q]
 *   Q2_0, 18 bytes per 64: fp16 d, qs[16]: value j = (qs[j / 4] >> 2 (j % 4)) & 3, w = ((int) q - 1) * d (-1, 0, +1, +2:
 *     ggml's dequantize_row_q2_0; GGML_TYPE_Q2_0 = 42)
 * Integer form: per group of 32 w = D_g * v, D_g = the block's d (fp32, exact), v = kvalues_iq4nl (B = 128) or q - 1 (B = 1,
 * the codes are the raw 2-bit values). The arithmetic is Q8_0's (ggml's IQ4_NL dot is the same shape): per group g in
 * order, T = sum over its 32 values of v * xq (int32, exact), val = val + (D_g * xs[g]) * (float) T (every fp32 operation
 * rounded). --act256's per-256 fold does not apply (k = 1152 is no multiple of 256): under act256 they use this too.
 *   I4NL    SB 576 (36 = file). +0 uint16 d[2][16] (group g at + 32 g, row r at + 2 r). +64 + 256 g: as I4XS's codes
 *   Q20     SB 288 (18 = file). +0 uint16 d[16]. +32 + 128 g + 64 h: lane r = dword r: Z_h of columns 32 g + 16 h .. + 15, byte b
 *           = the 2-bit codes of columns 4 t + b (t < 4) at bits 2 t, 2 t + 1: step t's four codes = (Z >> 2 t) & 0x03030303
 */
#ifndef GWENEDEG_IQUANTS_H
#define GWENEDEG_IQUANTS_H

#include <stdint.h>
#include <string.h>

#include "iq_grids.h"
#include "kquants.h"

enum { GGML_Q2_K = 10, GGML_IQ2_XXS = 16, GGML_IQ2_XS = 17, GGML_IQ3_XXS = 18, GGML_IQ1_S = 19, GGML_IQ4_NL = 20,
       GGML_IQ3_S = 21, GGML_IQ2_S = 22, GGML_IQ4_XS = 23, GGML_IQ1_M = 29, GGML_Q2_0 = 42 }; // ggml type numbers

// gwenedeg-internal types (never in a file): IQ3_XXS / IQ3_S matmul weights repacked at load as 4-bit codes (RqModelOpts.repack,
// --repack; docs/iquants.md). Each value v is stored as n = e | (v < 0) << 3, e its magnitude's index (IQ3_S: |v| = 2 e + 1;
// IQ3_XXS: |v| = 4, 12, .. 52, 62 = e << 3 | 4, but 62 for e 7), in IQ4_XS's nibble layout; the D and the scales as the
// base type's. The same v, S and D: bit-identical results; the kernels decode a nibble with one vpshufb instead of the
// codebook lookup (~3.7x faster single-thread GEMV on Zen 4), at 2144 bytes per 16 x 256 values (4.19 bits per weight
// instead of 3.44 / 3.19). iq_base: the file's type. Only the AVX-512 builds make them (iq_repack_type)
enum { IQ_R = 0x100, GGML_IQ3_XXS_R = IQ_R | GGML_IQ3_XXS, GGML_IQ3_S_R = IQ_R | GGML_IQ3_S };
static inline int iq_base(int type) { return type & ~IQ_R; }
static inline int iq_r_value(int type, int n) {
    // the value of 4-bit code n of a *_R type
    static const int8_t xxs[8] = { 4, 12, 20, 28, 36, 44, 52, 62 };
    int m = type == GGML_IQ3_S_R ? 2 * (n & 7) + 1 : xxs[n & 7];
    return n & 8 ? -m : m;
}

static inline int iq_is64(int type) { return type == GGML_IQ4_NL || type == GGML_Q2_0; } // (the block formats: 64-value units)
static inline int iq_unit(int type) { return iq_is64(type) ? 64 : QK_K; } // values per super-block of the file and the layouts

static inline int iq_type(int type) {
    // 1 for the types of this header
    return type == GGML_IQ4_NL || type == GGML_Q2_0 || type == GGML_Q2_K || type == GGML_IQ2_XXS || type == GGML_IQ2_XS || type == GGML_IQ3_XXS || type == GGML_IQ1_S ||
           type == GGML_IQ3_S || type == GGML_IQ2_S || type == GGML_IQ4_XS || type == GGML_IQ1_M || type == GGML_IQ3_XXS_R ||
           type == GGML_IQ3_S_R;
}

static inline const char *iq_name(int type) {
    switch (type) {
    case GGML_Q2_K: return "Q2_K";
    case GGML_IQ2_XXS: return "IQ2_XXS";
    case GGML_IQ2_XS: return "IQ2_XS";
    case GGML_IQ3_XXS: return "IQ3_XXS";
    case GGML_IQ1_S: return "IQ1_S";
    case GGML_IQ3_S: return "IQ3_S";
    case GGML_IQ2_S: return "IQ2_S";
    case GGML_IQ4_XS: return "IQ4_XS";
    case GGML_IQ4_NL: return "IQ4_NL";
    case GGML_Q2_0: return "Q2_0";
    case GGML_IQ1_M: return "IQ1_M";
    case GGML_IQ3_XXS_R: return "IQ3_XXS/r";
    case GGML_IQ3_S_R: return "IQ3_S/r";
    }
    return "?";
}

static inline int iq_block_bytes(int type) {
    // a block of the file (*_R: of the base type)
    switch (iq_base(type)) {
    case GGML_Q2_K: return 84;
    case GGML_IQ2_XXS: return 66;
    case GGML_IQ2_XS: return 74;
    case GGML_IQ3_XXS: return 98;
    case GGML_IQ1_S: return 50;
    case GGML_IQ3_S: return 110;
    case GGML_IQ2_S: return 82;
    case GGML_IQ4_XS: return 136;
    case GGML_IQ1_M: return 56;
    case GGML_IQ4_NL: return 36; // (2 blocks of 18: iq_unit 64)
    case GGML_Q2_0: return 18;
    }
    return 0;
}

static inline int iq_sb_bytes(int type) {
    switch (type) {
    case GGML_Q2_K: return 1344;
    case GGML_IQ2_XXS: return 1120;
    case GGML_IQ2_XS: case GGML_IQ2_S: return 1312;
    case GGML_IQ3_XXS: return 1632;
    case GGML_IQ1_S: return 1136;
    case GGML_IQ3_S: return 1760;
    case GGML_IQ4_XS: return 2240;
    case GGML_IQ4_NL: return 576;
    case GGML_Q2_0: return 288;
    case GGML_IQ1_M: return 1248;
    case GGML_IQ3_XXS_R: case GGML_IQ3_S_R: return 2144; // (32 D + 64 scales + 8 groups x 256 nibble bytes)
    }
    return 0;
}

static inline size_t iq_size(int type, int d, int k) { return (size_t)(d / KQ_ROWS) * (k / iq_unit(type)) * iq_sb_bytes(type); }
static inline int lq_unit(int type) { return iq_type(type) ? iq_unit(type) : QK_K; } // columns per (super-)block of any matmul type

// any GGUF matmul type with a repacked layout (kp): Q3_K .. Q6_K (kquants.h) or the types here
static inline int lq_block_bytes(int type) { return iq_type(type) ? iq_block_bytes(type) : kq_block_bytes(type); }
static inline int lq_sb_bytes(int type) { return iq_type(type) ? iq_sb_bytes(type) : kq_sb_bytes(type); }
static inline size_t lq_size(int type, int d, int k) { return iq_type(type) ? iq_size(type, d, k) : kq_size(type, d, k); }

static inline float iq_dmul(int type) {
    // D = fp32 d * this (exact): the constant factors of the scales (see the table above)
    type = iq_base(type);
    return type == GGML_IQ3_XXS ? 0.25f : type == GGML_IQ2_XXS || type == GGML_IQ2_XS || type == GGML_IQ2_S ||
           type == GGML_IQ1_S || type == GGML_IQ1_M ? 0.125f : 1.0f;
}

static inline int iq_bias(int type) {
    // the AVX-512 kernels' code bias B (v + B in 0..255)
    switch (iq_base(type)) {
    case GGML_IQ2_XXS: case GGML_IQ2_XS: case GGML_IQ2_S: return 43;
    case GGML_IQ3_XXS: return 62;
    case GGML_IQ3_S: return 15;
    case GGML_IQ1_S: case GGML_IQ1_M: return 9;
    case GGML_IQ4_XS: case GGML_IQ4_NL: return 128;
    case GGML_Q2_0: return 1;
    }
    return 0;
}

static inline uint8_t iq_ksigns(unsigned s) { return (uint8_t)(s | (__builtin_popcount(s) & 1) << 7); }
static inline uint32_t iq_u32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }

static inline uint16_t iq1m_d(const uint8_t *blk) {
    // the fp16 d of an IQ1_M block (the top nibbles of its 4 scale words at +48)
    uint16_t sc[4];
    memcpy(sc, blk + 48, 8);
    return (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
}

static int iq_block_ok(int type, const uint8_t *blk) {
    // the fp16 scales are finite; 0 for a corrupt block
    type = iq_base(type);
    if (type == GGML_Q2_K) return (kq_u16(blk + 80) & 0x7c00) != 0x7c00 && (kq_u16(blk + 82) & 0x7c00) != 0x7c00;
    if (type == GGML_IQ1_M) return (iq1m_d(blk) & 0x7c00) != 0x7c00;
    if (type == GGML_IQ4_NL) return (kq_u16(blk) & 0x7c00) != 0x7c00 && (kq_u16(blk + 18) & 0x7c00) != 0x7c00;
    return (kq_u16(blk) & 0x7c00) != 0x7c00;
}

// ---------------------------------------------------------------------------- dequantization (ggml's expressions)

static void iq_dequant_row(int type, const uint8_t *blk, int n, float *y) {
    // n values (n % 256 == 0; IQ4_NL, Q2_0: n % 64) from their blocks: ggml's dequantize_row_* (see the header comment)
    int bb = iq_block_bytes(type);
    type = iq_base(type); // (*_R: the file's blocks are the base type's)
    if (iq_is64(type)) {
        for (int s = 0; s < n / 64; s++, y += 64) {
            const uint8_t *b = blk + (size_t)s * bb;
            if (type == GGML_IQ4_NL)
                for (int h = 0; h < 2; h++) { // dequantize_row_iq4_nl: d * kvalues_iq4nl[q]
                    float d = fp16_to_f32(kq_u16(b + 18 * h));
                    for (int j = 0; j < 16; j++) {
                        y[32 * h + j] = d * (float)kvalues_iq4nl[b[18 * h + 2 + j] & 15];
                        y[32 * h + 16 + j] = d * (float)kvalues_iq4nl[b[18 * h + 2 + j] >> 4];
                    }
                }
            else { // dequantize_row_q2_0: ((int) q - 1) * d
                float d = fp16_to_f32(kq_u16(b));
                for (int j = 0; j < 64; j++)
                    y[j] = (float)((b[2 + j / 4] >> 2 * (j % 4) & 3) - 1) * d;
            }
        }
        return;
    }
    for (int s = 0; s < n / QK_K; s++, y += QK_K) {
        const uint8_t *b = blk + (size_t)s * bb;
        switch (type) {
        case GGML_Q2_K: {
            float d = fp16_to_f32(kq_u16(b + 80)), dmin = fp16_to_f32(kq_u16(b + 82));
            for (int i = 0; i < QK_K; i++) {
                int sc = b[i / 16];
                float dl = d * (sc & 15), ml = dmin * (sc >> 4);
                y[i] = dl * ((b[16 + 32 * (i / 128) + i % 32] >> (2 * (i / 32 % 4))) & 3) - ml;
            }
            break;
        }
        case GGML_IQ2_XXS: {
            float d = fp16_to_f32(kq_u16(b));
            for (int ib = 0; ib < 8; ib++) {
                uint32_t a0 = iq_u32(b + 2 + 8 * ib), a1 = iq_u32(b + 6 + 8 * ib);
                float db = d * (0.5f + (a1 >> 28)) * 0.25f;
                for (int l = 0; l < 4; l++) {
                    uint64_t gr = iq2xxs_grid[a0 >> 8 * l & 255];
                    uint8_t sg = iq_ksigns(a1 >> 7 * l & 127);
                    for (int j = 0; j < 8; j++)
                        y[32 * ib + 8 * l + j] = db * (float)(gr >> 8 * j & 255) * (sg >> j & 1 ? -1.f : 1.f);
                }
            }
            break;
        }
        case GGML_IQ2_XS: case GGML_IQ2_S: {
            int xs = type == GGML_IQ2_XS;
            float d = fp16_to_f32(kq_u16(b));
            const uint8_t *sc = b + (xs ? 66 : 74);
            for (int ib = 0; ib < 8; ib++)
                for (int l = 0; l < 4; l++) {
                    float dl = d * (0.5f + (sc[ib] >> 4 * (l / 2) & 15)) * 0.25f;
                    uint64_t gr;
                    uint8_t sg;
                    if (xs) {
                        int q = kq_u16(b + 2 + 2 * (4 * ib + l));
                        gr = iq2xs_grid[q & 511];
                        sg = iq_ksigns(q >> 9);
                    } else {
                        gr = iq2s_grid[b[2 + 4 * ib + l] | (b[66 + ib] << (8 - 2 * l) & 0x300)];
                        sg = b[34 + 4 * ib + l];
                    }
                    for (int j = 0; j < 8; j++)
                        y[32 * ib + 8 * l + j] = dl * (float)(gr >> 8 * j & 255) * (sg >> j & 1 ? -1.f : 1.f);
                }
            break;
        }
        case GGML_IQ3_XXS: {
            float d = fp16_to_f32(kq_u16(b));
            for (int ib = 0; ib < 8; ib++) {
                uint32_t a = iq_u32(b + 66 + 4 * ib);
                float db = d * (0.5f + (a >> 28)) * 0.5f;
                for (int l = 0; l < 4; l++) {
                    uint8_t sg = iq_ksigns(a >> 7 * l & 127);
                    uint32_t g1 = iq3xxs_grid[b[2 + 8 * ib + 2 * l]], g2 = iq3xxs_grid[b[2 + 8 * ib + 2 * l + 1]];
                    for (int j = 0; j < 4; j++) {
                        y[32 * ib + 8 * l + j] = db * (float)(g1 >> 8 * j & 255) * (sg >> j & 1 ? -1.f : 1.f);
                        y[32 * ib + 8 * l + 4 + j] = db * (float)(g2 >> 8 * j & 255) * (sg >> (4 + j) & 1 ? -1.f : 1.f);
                    }
                }
            }
            break;
        }
        case GGML_IQ3_S: {
            float d = fp16_to_f32(kq_u16(b));
            for (int ib = 0; ib < 8; ib++) {
                float db = d * (1 + 2 * (b[106 + ib / 2] >> 4 * (ib % 2) & 15));
                int qh = b[66 + ib];
                for (int l = 0; l < 4; l++) {
                    uint32_t g1 = iq3s_grid[b[2 + 8 * ib + 2 * l] | (qh << (8 - 2 * l) & 256)];
                    uint32_t g2 = iq3s_grid[b[2 + 8 * ib + 2 * l + 1] | (qh << (7 - 2 * l) & 256)];
                    uint8_t sg = b[74 + 4 * ib + l];
                    for (int j = 0; j < 4; j++) {
                        y[32 * ib + 8 * l + j] = db * (float)(g1 >> 8 * j & 255) * (sg >> j & 1 ? -1.f : 1.f);
                        y[32 * ib + 8 * l + 4 + j] = db * (float)(g2 >> 8 * j & 255) * (sg >> (4 + j) & 1 ? -1.f : 1.f);
                    }
                }
            }
            break;
        }
        case GGML_IQ1_S: {
            float d = fp16_to_f32(kq_u16(b));
            for (int ib = 0; ib < 8; ib++) {
                int qh = kq_u16(b + 34 + 2 * ib);
                float dl = d * (2 * (qh >> 12 & 7) + 1), delta = qh & 0x8000 ? -0.125f : 0.125f;
                for (int l = 0; l < 4; l++) {
                    uint64_t gr = iq1s_grid[b[2 + 4 * ib + l] | (qh >> 3 * l & 7) << 8];
                    for (int j = 0; j < 8; j++)
                        y[32 * ib + 8 * l + j] = dl * ((float)(int8_t)(gr >> 8 * j) + delta);
                }
            }
            break;
        }
        case GGML_IQ1_M: {
            float d = fp16_to_f32(iq1m_d(b));
            for (int ib = 0; ib < 8; ib++) {
                int sc = kq_u16(b + 48 + 2 * (ib / 2));
                for (int l = 0; l < 4; l++) {
                    float dl = d * (2 * (sc >> (6 * (ib % 2) + 3 * (l / 2)) & 7) + 1);
                    int q = b[32 + 2 * ib + l / 2] >> 4 * (l % 2);
                    float delta = q & 8 ? -0.125f : 0.125f;
                    uint64_t gr = iq1s_grid[b[4 * ib + l] | (q & 7) << 8];
                    for (int j = 0; j < 8; j++)
                        y[32 * ib + 8 * l + j] = dl * ((float)(int8_t)(gr >> 8 * j) + delta);
                }
            }
            break;
        }
        case GGML_IQ4_XS: {
            float d = fp16_to_f32(kq_u16(b));
            int sh = kq_u16(b + 2);
            for (int ib = 0; ib < 8; ib++) {
                int ls = (b[4 + ib / 2] >> 4 * (ib % 2) & 15) | (sh >> 2 * ib & 3) << 4;
                float dl = d * (ls - 32);
                for (int j = 0; j < 16; j++) {
                    y[32 * ib + j] = dl * kvalues_iq4nl[b[8 + 16 * ib + j] & 15];
                    y[32 * ib + 16 + j] = dl * kvalues_iq4nl[b[8 + 16 * ib + j] >> 4];
                }
            }
            break;
        }
        }
    }
}

// ---------------------------------------------------------------------------- repacking

static inline void iq_or64(uint8_t *p, uint64_t v) {
    uint64_t u;
    memcpy(&u, p, 8);
    u |= v;
    memcpy(p, &u, 8);
}
static inline void iq_or32(uint8_t *p, uint32_t v) {
    uint32_t u;
    memcpy(&u, p, 4);
    u |= v;
    memcpy(p, &u, 4);
}
static inline void iq_signs8(uint8_t *sgn, int r, int l, unsigned s8) {
    // the 8 sign bits s8 of chunk l (values 8 l .. 8 l + 7 of a group) of row r into the step masks sgn[8]
    iq_or64(sgn + 8 * (2 * l), (uint64_t)(s8 & 15) << 4 * r);
    iq_or64(sgn + 8 * (2 * l + 1), (uint64_t)(s8 >> 4 & 15) << 4 * r);
}
static inline void iq_signs4(uint8_t *sgn, int r, int t, unsigned s4) {
    // the 4 sign bits of step t of row r
    iq_or64(sgn + 8 * t, (uint64_t)(s4 & 15) << 4 * r);
}

static void iq_pack_sb(int type, uint8_t *o, const uint8_t *src, int rb, int s, int nsb) {
    // super-block s of 16-row block rb (row-major GGUF blocks at src, nsb per row) in the repacked layout of type at o.
    // Every output byte is built from the file's bytes (the header comment)
    int bb = iq_block_bytes(type);
    memset(o, 0, iq_sb_bytes(type));
    for (int r = 0; r < KQ_ROWS; r++) {
        const uint8_t *b = src + ((size_t)(rb * KQ_ROWS + r) * nsb + s) * bb;
        switch (type) {
        case GGML_Q2_K:
            memcpy(o + 2 * r, b + 80, 2);
            memcpy(o + 32 + 2 * r, b + 82, 2);
            for (int j = 0; j < 16; j++)
                o[64 + 16 * j + r] = b[j];
            for (int i = 0; i < QK_K; i++) {
                int q = (b[16 + 32 * (i / 128) + i % 32] >> (2 * (i / 32 % 4))) & 3;
                int g = i / 32, h = i / 16 % 2, t = i % 16 / 4, c = i % 4;
                o[320 + 128 * g + 64 * h + 4 * r + c] |= (uint8_t)(q << 2 * t);
            }
            break;
        case GGML_IQ2_XXS:
            memcpy(o + 2 * r, b, 2);
            for (int g = 0; g < 8; g++) {
                uint32_t a0 = iq_u32(b + 2 + 8 * g), a1 = iq_u32(b + 6 + 8 * g);
                uint8_t *gp = o + 96 + 128 * g;
                iq_or32(o + 32 + 4 * r, (a1 >> 28) << 4 * g);
                for (int l = 0; l < 4; l++) {
                    gp[4 * r + l] = (uint8_t)(a0 >> 8 * l);
                    iq_signs8(gp + 64, r, l, iq_ksigns(a1 >> 7 * l & 127));
                }
            }
            break;
        case GGML_IQ2_XS: case GGML_IQ2_S: {
            int xs = type == GGML_IQ2_XS;
            memcpy(o + 2 * r, b, 2);
            const uint8_t *sc = b + (xs ? 66 : 74);
            for (int g = 0; g < 8; g++) {
                uint8_t *gp = o + 160 + 144 * g;
                iq_or32(o + 32 + 64 * (g / 4) + 4 * r, (uint32_t)sc[g] << 8 * (g % 4));
                for (int l = 0; l < 4; l++) {
                    if (xs) {
                        int q = kq_u16(b + 2 + 2 * (4 * g + l));
                        gp[4 * r + l] = (uint8_t)q;
                        gp[64 + r] |= (uint8_t)((q >> 8 & 1) << 2 * l);
                        iq_signs8(gp + 80, r, l, iq_ksigns(q >> 9));
                    } else {
                        gp[4 * r + l] = b[2 + 4 * g + l];
                        iq_signs8(gp + 80, r, l, b[34 + 4 * g + l]);
                    }
                }
                if (!xs) gp[64 + r] = b[66 + g];
            }
            break;
        }
        case GGML_IQ3_XXS:
            memcpy(o + 2 * r, b, 2);
            for (int g = 0; g < 8; g++) {
                uint32_t a = iq_u32(b + 66 + 4 * g);
                uint8_t *gp = o + 96 + 192 * g;
                iq_or32(o + 32 + 4 * r, (a >> 28) << 4 * g);
                for (int t = 0; t < 8; t++)
                    gp[64 * (t / 4) + 4 * r + t % 4] = b[2 + 8 * g + t];
                for (int l = 0; l < 4; l++)
                    iq_signs8(gp + 128, r, l, iq_ksigns(a >> 7 * l & 127));
            }
            break;
        case GGML_IQ3_S:
            memcpy(o + 2 * r, b, 2);
            for (int g = 0; g < 8; g++) {
                uint8_t *gp = o + 96 + 208 * g;
                iq_or32(o + 32 + 4 * r, (uint32_t)(b[106 + g / 2] >> 4 * (g % 2) & 15) << 4 * g);
                for (int t = 0; t < 8; t++)
                    gp[64 * (t / 4) + 4 * r + t % 4] = b[2 + 8 * g + t];
                gp[128 + r] = b[66 + g];
                for (int l = 0; l < 4; l++)
                    iq_signs8(gp + 144, r, l, b[74 + 4 * g + l]);
            }
            break;
        case GGML_IQ1_S:
            memcpy(o + 2 * r, b, 2);
            for (int g = 0; g < 8; g++) {
                uint8_t *gp = o + 112 + 128 * g;
                int qh = kq_u16(b + 34 + 2 * g);
                iq_or32(o + 32 + 4 * r, (uint32_t)(qh >> 12 & 7) << 4 * g);
                if (qh & 0x8000) o[96 + 2 * g + r / 8] |= (uint8_t)(1 << r % 8);
                for (int l = 0; l < 4; l++) {
                    int c = iq1s_code[b[2 + 4 * g + l] | (qh >> 3 * l & 7) << 8];
                    gp[4 * r + l] = (uint8_t)c;
                    gp[64 + 4 * r + l] = (uint8_t)(c >> 8);
                }
            }
            break;
        case GGML_IQ1_M: {
            uint16_t d = iq1m_d(b);
            memcpy(o + 2 * r, &d, 2);
            for (int g = 0; g < 8; g++) {
                uint8_t *gp = o + 160 + 136 * g;
                int sc = kq_u16(b + 48 + 2 * (g / 2)) >> 6 * (g % 2);
                iq_or32(o + 32 + 64 * (g / 4) + 4 * r, (uint32_t)((sc & 7) | (sc >> 3 & 7) << 4) << 8 * (g % 4));
                for (int l = 0; l < 4; l++) {
                    int q = b[32 + 2 * g + l / 2] >> 4 * (l % 2);
                    int c = iq1s_code[b[4 * g + l] | (q & 7) << 8];
                    gp[4 * r + l] = (uint8_t)c;
                    gp[64 + 4 * r + l] = (uint8_t)(c >> 8);
                    if (q & 8) iq_or64(gp + 128, 1ull << (4 * r + l));
                }
            }
            break;
        }
        case GGML_IQ4_XS: {
            memcpy(o + 2 * r, b, 2);
            int sh = kq_u16(b + 2);
            for (int g = 0; g < 8; g++) {
                int ls = (b[4 + g / 2] >> 4 * (g % 2) & 15) | (sh >> 2 * g & 3) << 4;
                o[32 + 16 * g + r] = (uint8_t)(int8_t)(ls - 32);
                const uint8_t *qs = b + 8 + 16 * g;
                uint8_t q[32];
                for (int j = 0; j < 16; j++) {
                    q[j] = qs[j] & 15;
                    q[16 + j] = qs[j] >> 4;
                }
                for (int c = 0; c < 4; c++)
                    for (int e = 0; e < 4; e++)
                        o[192 + 256 * g + 64 * c + 4 * r + e] = (uint8_t)(q[8 * c + e] | q[8 * c + 4 + e] << 4);
            }
            break;
        }
        }
    }
}

static void iq64_pack_sb(int type, uint8_t *o, const uint8_t *src, int rb, int s, int nsb) {
    // super-block s (64 values) of 16-row block rb of an IQ4_NL / Q2_0 matrix (row-major file blocks at src, nsb per row)
    // in the layout of the header comment; every byte of it is written
    for (int r = 0; r < KQ_ROWS; r++) {
        const uint8_t *b = src + ((size_t)(16 * rb + r) * nsb + s) * iq_block_bytes(type);
        if (type == GGML_IQ4_NL) {
            for (int h = 0; h < 2; h++) {
                const uint8_t *qs = b + 18 * h + 2;
                memcpy(o + 32 * h + 2 * r, b + 18 * h, 2);
                uint8_t q[32];
                for (int j = 0; j < 16; j++) {
                    q[j] = qs[j] & 15;
                    q[16 + j] = qs[j] >> 4;
                }
                for (int c = 0; c < 4; c++)
                    for (int e = 0; e < 4; e++)
                        o[64 + 256 * h + 64 * c + 4 * r + e] = (uint8_t)(q[8 * c + e] | q[8 * c + 4 + e] << 4);
            }
        } else {
            memcpy(o + 2 * r, b, 2);
            for (int g = 0; g < 2; g++)
                for (int h = 0; h < 2; h++)
                    for (int e = 0; e < 4; e++) { // byte e of lane r's dword Z_h: the codes of columns 4 t + e, t < 4
                        int v = 0;
                        for (int t = 0; t < 4; t++) {
                            int j = 32 * g + 16 * h + 4 * t + e;
                            v |= (b[2 + j / 4] >> 2 * (j % 4) & 3) << 2 * t;
                        }
                        o[32 + 128 * g + 64 * h + 4 * r + e] = (uint8_t)v;
                    }
        }
    }
}

static void iq_r_convert(int type, uint8_t *o, const uint8_t *sb); // (a *_R super-block from the base layout's: below)

static void iq_pack_blocks(int type, uint8_t *kp, const uint8_t *src, int nblk, int k) {
    // nblk blocks of 16 rows (k values each, row-major GGUF blocks at src) -> the repacked layout at kp (block 0 of the
    // run); serial (the caller splits the work). *_R: each super-block in the base type's layout, then its 4-bit codes
    int nsb = k / iq_unit(type), sbb = iq_sb_bytes(type), base = iq_base(type);
    uint8_t tmp[1760]; // (the largest base super-block: IQ3_S)
    for (int rb = 0; rb < nblk; rb++)
        for (int s = 0; s < nsb; s++) {
            uint8_t *o = kp + ((size_t)rb * nsb + s) * sbb;
            if (iq_is64(type))
                iq64_pack_sb(type, o, src, rb, s, nsb);
            else if (base == type)
                iq_pack_sb(type, o, src, rb, s, nsb);
            else {
                iq_pack_sb(base, tmp, src, rb, s, nsb);
                iq_r_convert(type, o, tmp);
            }
        }
}

// ---------------------------------------------------------------------------- the repacked layouts, scalar

static inline void iq_sb_d(int type, const uint8_t *o, float D[KQ_ROWS], float Dm[KQ_ROWS]) {
    // D (and Q2_K's dmin) of the 16 rows of a repacked super-block
    float cm = iq_dmul(type);
    for (int r = 0; r < KQ_ROWS; r++) {
        D[r] = fp16_to_f32(kq_u16(o + 2 * r)) * cm;
        Dm[r] = type == GGML_Q2_K ? fp16_to_f32(kq_u16(o + 32 + 2 * r)) : 0.0f;
    }
}

static inline int iq_sgn(const uint8_t *sgn, int r, int i) {
    // the sign bit of value i (< 32) of row r from a group's step masks
    return (int)(kq_u64(sgn + 8 * (i / 4)) >> (4 * r + i % 4) & 1);
}

static void iq_unpack_group(int type, const uint8_t *o, int g, int8_t v[KQ_ROWS][32], int32_t S[KQ_ROWS][2],
                            int32_t M[KQ_ROWS][2]) {
    // group g of a repacked super-block: the codes v, the sub-block scales S (and Q2_K's mins M) of the 16 rows
    for (int r = 0; r < KQ_ROWS; r++) {
        M[r][0] = M[r][1] = 0;
        switch (type) {
        case GGML_Q2_K: {
            const uint8_t *gp = o + 320 + 128 * g;
            for (int h = 0; h < 2; h++) {
                int scm = o[64 + 16 * (2 * g + h) + r];
                S[r][h] = scm & 15;
                M[r][h] = scm >> 4;
                for (int i = 0; i < 16; i++)
                    v[r][16 * h + i] = (int8_t)(gp[64 * h + 4 * r + i % 4] >> 2 * (i / 4) & 3);
            }
            break;
        }
        case GGML_IQ2_XXS: {
            const uint8_t *gp = o + 96 + 128 * g;
            S[r][0] = S[r][1] = 2 * (int)(iq_u32(o + 32 + 4 * r) >> 4 * g & 15) + 1;
            for (int i = 0; i < 32; i++) {
                int m = (int)(iq2xxs_grid[gp[4 * r + i / 8]] >> 8 * (i % 8) & 255);
                v[r][i] = (int8_t)(iq_sgn(gp + 64, r, i) ? -m : m);
            }
            break;
        }
        case GGML_IQ2_XS: case GGML_IQ2_S: {
            const uint8_t *gp = o + 160 + 144 * g;
            uint32_t sc = iq_u32(o + 32 + 64 * (g / 4) + 4 * r) >> 8 * (g % 4);
            S[r][0] = 2 * (int)(sc & 15) + 1;
            S[r][1] = 2 * (int)(sc >> 4 & 15) + 1;
            for (int i = 0; i < 32; i++) {
                int l = i / 8, idx = gp[4 * r + l] | (gp[64 + r] >> 2 * l & 3) << 8;
                int m = (int)((type == GGML_IQ2_XS ? iq2xs_grid[idx] : iq2s_grid[idx]) >> 8 * (i % 8) & 255);
                v[r][i] = (int8_t)(iq_sgn(gp + 80, r, i) ? -m : m);
            }
            break;
        }
        case GGML_IQ3_XXS: {
            const uint8_t *gp = o + 96 + 192 * g;
            S[r][0] = S[r][1] = 2 * (int)(iq_u32(o + 32 + 4 * r) >> 4 * g & 15) + 1;
            for (int i = 0; i < 32; i++) {
                int t = i / 4, m = (int)(iq3xxs_grid[gp[64 * (t / 4) + 4 * r + t % 4]] >> 8 * (i % 4) & 255);
                v[r][i] = (int8_t)(iq_sgn(gp + 128, r, i) ? -m : m);
            }
            break;
        }
        case GGML_IQ3_S: {
            const uint8_t *gp = o + 96 + 208 * g;
            S[r][0] = S[r][1] = 2 * (int)(iq_u32(o + 32 + 4 * r) >> 4 * g & 15) + 1;
            for (int i = 0; i < 32; i++) {
                int t = i / 4, idx = gp[64 * (t / 4) + 4 * r + t % 4] | (gp[128 + r] >> t & 1) << 8;
                int m = (int)(iq3s_grid[idx] >> 8 * (i % 4) & 255);
                v[r][i] = (int8_t)(iq_sgn(gp + 144, r, i) ? -m : m);
            }
            break;
        }
        case GGML_IQ1_S: case GGML_IQ1_M: {
            // value i = 8 l + j: code (2 bits j of the chunk's code) - 1 = the grid value, v = 8 grid +- 1
            int m = type == GGML_IQ1_M;
            const uint8_t *gp = o + (m ? 160 + 136 * g : 112 + 128 * g);
            if (m) {
                uint32_t sc = iq_u32(o + 32 + 64 * (g / 4) + 4 * r) >> 8 * (g % 4);
                S[r][0] = 2 * (int)(sc & 7) + 1;
                S[r][1] = 2 * (int)(sc >> 4 & 7) + 1;
            } else
                S[r][0] = S[r][1] = 2 * (int)(iq_u32(o + 32 + 4 * r) >> 4 * g & 7) + 1;
            for (int i = 0; i < 32; i++) {
                int l = i / 8, c = gp[4 * r + l] | gp[64 + 4 * r + l] << 8;
                int neg = m ? (int)(kq_u64(gp + 128) >> (4 * r + l) & 1) : o[96 + 2 * g + r / 8] >> r % 8 & 1;
                v[r][i] = (int8_t)(8 * ((c >> 2 * (i % 8) & 3) - 1) + (neg ? -1 : 1));
            }
            break;
        }
        case GGML_IQ3_XXS_R: case GGML_IQ3_S_R: { // (the 4-bit codes in IQ4_XS's nibble layout, the scales as the base's)
            const uint8_t *gp = o + 96 + 256 * g;
            S[r][0] = S[r][1] = 2 * (int)(iq_u32(o + 32 + 4 * r) >> 4 * g & 15) + 1;
            for (int i = 0; i < 32; i++)
                v[r][i] = (int8_t)iq_r_value(type, gp[64 * (i / 8) + 4 * r + i % 4] >> 4 * (i % 8 / 4) & 15);
            break;
        }
        case GGML_IQ4_XS: {
            const uint8_t *gp = o + 192 + 256 * g;
            S[r][0] = S[r][1] = (int8_t)o[32 + 16 * g + r];
            for (int i = 0; i < 32; i++)
                v[r][i] = kvalues_iq4nl[gp[64 * (i / 8) + 4 * r + i % 4] >> 4 * (i % 8 / 4) & 15];
            break;
        }
        }
    }
}

static void iq64_unpack_group(int type, const uint8_t *o, int g, int8_t v[KQ_ROWS][32], float D[KQ_ROWS]) {
    // group g (0, 1) of a repacked IQ4_NL / Q2_0 super-block: the codes v and the fp32 scale D of the 16 rows
    for (int r = 0; r < KQ_ROWS; r++) {
        if (type == GGML_IQ4_NL) {
            const uint8_t *gp = o + 64 + 256 * g;
            D[r] = fp16_to_f32(kq_u16(o + 32 * g + 2 * r));
            for (int i = 0; i < 32; i++)
                v[r][i] = kvalues_iq4nl[gp[64 * (i / 8) + 4 * r + i % 4] >> 4 * (i % 8 / 4) & 15];
        } else {
            D[r] = fp16_to_f32(kq_u16(o + 2 * r));
            for (int i = 0; i < 32; i++) { // column i = 16 h + 4 t + e: byte e of Z_h, bits 2 t
                int h = i / 16, t = i % 16 / 4, e = i % 4;
                v[r][i] = (int8_t)((o[32 + 128 * g + 64 * h + 4 * r + e] >> 2 * t & 3) - 1);
            }
        }
    }
}

static void iq_packed_row(int type, const uint8_t *kp, int row, int k, float *y) {
    // row `row` of a repacked matrix, dequantized as (D * S) * v (Q2_K: ggml's (d * sc) * q - dmin * m): the same floats
    // as iq_dequant_row (test hook: checks the repacking against the file's blocks)
    if (iq_is64(type)) {
        int nsb = k / 64, r = row % KQ_ROWS;
        for (int s = 0; s < nsb; s++, y += 64) {
            const uint8_t *o = kp + ((size_t)(row / KQ_ROWS) * nsb + s) * iq_sb_bytes(type);
            for (int g = 0; g < 2; g++) {
                int8_t v[KQ_ROWS][32];
                float D[KQ_ROWS];
                iq64_unpack_group(type, o, g, v, D);
                for (int i = 0; i < 32; i++)
                    y[32 * g + i] = D[r] * (float)v[r][i];
            }
        }
        return;
    }
    int nsb = k / QK_K, sbb = iq_sb_bytes(type), r = row % KQ_ROWS;
    for (int s = 0; s < nsb; s++, y += QK_K) {
        const uint8_t *o = kp + ((size_t)(row / KQ_ROWS) * nsb + s) * sbb;
        float D[KQ_ROWS], Dm[KQ_ROWS];
        iq_sb_d(type, o, D, Dm);
        for (int g = 0; g < 8; g++) {
            int8_t v[KQ_ROWS][32];
            int32_t S[KQ_ROWS][2], M[KQ_ROWS][2];
            iq_unpack_group(type, o, g, v, S, M);
            for (int i = 0; i < 32; i++) {
                int h = i / 16;
                if (type == GGML_Q2_K)
                    y[32 * g + i] = D[r] * S[r][h] * v[r][i] - Dm[r] * M[r][h];
                else
                    y[32 * g + i] = (D[r] * S[r][h]) * v[r][i];
            }
        }
    }
}

// ---------------------------------------------------------------------------- the generic kernel (the definition)

KQ_EXACT static void iq64_dot(int type, float *out, size_t ldo, const uint8_t *wb, int k, int nc, const int8_t *xq, size_t ldx,
                              const float *xs, size_t ldxs) { RQ_FP_EXACT
    // iq_dot for IQ4_NL / Q2_0 (the header comment's arithmetic): per group g, T = sum v xq (int32), val = val + (D_g xs_g) T
    float val[KQ_NC][KQ_ROWS];
    memset(val, 0, sizeof(val));
    int sbb = iq_sb_bytes(type);
    for (int s = 0; s < k / 64; s++) {
        const uint8_t *o = wb + (size_t)s * sbb;
        for (int g2 = 0; g2 < 2; g2++) {
            int g = 2 * s + g2;
            int8_t v[KQ_ROWS][32];
            float D[KQ_ROWS];
            iq64_unpack_group(type, o, g2, v, D);
            for (int c = 0; c < nc; c++) {
                const int8_t *x = xq + c * ldx + 32 * g;
                float xsg = xs[c * ldxs + g];
                for (int r = 0; r < KQ_ROWS; r++) {
                    int32_t T = 0;
                    for (int i = 0; i < 32; i++)
                        T += v[r][i] * x[i];
                    val[c][r] = val[c][r] + (D[r] * xsg) * (float)T;
                }
            }
        }
    }
    for (int c = 0; c < nc; c++)
        memcpy(out + c * ldo, val[c], sizeof(val[c]));
}

KQ_EXACT static void iq_dot(int type, float *out, size_t ldo, const uint8_t *wb, int k, int nc, const int8_t *xq, size_t ldx,
                            const float *xs, size_t ldxs) { RQ_FP_EXACT
    // out[c * ldo + r] = row r of the 16-row block wb . activation row c (c < nc <= KQ_NC; row c at xq + c * ldx, its
    // group scales at xs + c * ldxs): exactly the operations of the definition
    if (iq_is64(type)) {
        iq64_dot(type, out, ldo, wb, k, nc, xq, ldx, xs, ldxs);
        return;
    }
    float val[KQ_NC][KQ_ROWS];
    memset(val, 0, sizeof(val));
    int sbb = iq_sb_bytes(type), q2 = type == GGML_Q2_K;
    for (int s = 0; s < k / QK_K; s++) {
        const uint8_t *o = wb + (size_t)s * sbb;
        float D[KQ_ROWS], Dm[KQ_ROWS];
        iq_sb_d(type, o, D, Dm);
        for (int g8 = 0; g8 < 8; g8++) {
            int g = 8 * s + g8;
            int8_t v[KQ_ROWS][32];
            int32_t S[KQ_ROWS][2], M[KQ_ROWS][2];
            iq_unpack_group(type, o, g8, v, S, M);
            for (int c = 0; c < nc; c++) {
                const int8_t *x = xq + c * ldx + 32 * g;
                float xsg = xs[c * ldxs + g];
                int32_t X[2] = { 0, 0 };
                for (int i = 0; i < 16; i++) {
                    X[0] += x[i];
                    X[1] += x[16 + i];
                }
                for (int r = 0; r < KQ_ROWS; r++) {
                    int32_t I = 0;
                    for (int h = 0; h < 2; h++) {
                        int32_t t = 0;
                        for (int i = 0; i < 16; i++)
                            t += v[r][16 * h + i] * x[16 * h + i];
                        I += S[r][h] * t;
                    }
                    if (q2) {
                        int32_t Mi = M[r][0] * X[0] + M[r][1] * X[1];
                        val[c][r] = val[c][r] + ((D[r] * xsg) * (float)I - (Dm[r] * xsg) * (float)Mi);
                    } else
                        val[c][r] = val[c][r] + (D[r] * xsg) * (float)I;
                }
            }
        }
    }
    for (int c = 0; c < nc; c++)
        memcpy(out + c * ldo, val[c], sizeof(val[c]));
}

/* ---------------------------------------------------------------------------------------------
 * --act256 (RqModelOpts.act256; docs/v4h.md sections 9-10): one activation scale per 256 values. forward.c quantizes
 * the matmul activations with one scale A per 256 (quantize256) and writes it to each of the super-block's 8 xs[g], so
 * every kernel still reads per-32 scales; the Q2_K / i-quant matrices then use this definition instead of iq_dot's,
 * one fold per super-block s (A = xs[8 s]):
 *   I = sum over its 8 groups of (S_0 T_0 + S_1 T_1)             (int32, exact: |I_g| < 2^23, IQ4_XS < 2^24: |I| < 2^27)
 *   val = val + (D * A) * (float) I
 *   Q2_K: M = sum over its groups of (m_0 X_0 + m_1 X_1),  val = val + ((d * A) * (float) I - (dmin * A) * (float) M)
 * each fp32 operation rounded, super-blocks in order. iqf_dot is the definition (the generic and NEON builds' kernel);
 * the AVX-512 rows (iqf_blk) and tiled (iqf_tile) kernels are bit-identical to it (tests/kernels/flat_bench.c).
 */
KQ_EXACT static void iqf_dot(int type, float *out, size_t ldo, const uint8_t *wb, int k, int nc, const int8_t *xq, size_t ldx,
                             const float *xs, size_t ldxs) { RQ_FP_EXACT
    // iq_dot's arguments; xs[c * ldxs + 8 s] is row c's scale of super-block s (IQ4_NL / Q2_0: iq_dot's: the header comment)
    if (iq_is64(type)) {
        iq64_dot(type, out, ldo, wb, k, nc, xq, ldx, xs, ldxs);
        return;
    }
    float val[KQ_NC][KQ_ROWS];
    memset(val, 0, sizeof(val));
    int sbb = iq_sb_bytes(type), q2 = type == GGML_Q2_K;
    for (int s = 0; s < k / QK_K; s++) {
        const uint8_t *o = wb + (size_t)s * sbb;
        float D[KQ_ROWS], Dm[KQ_ROWS];
        int32_t I[KQ_NC][KQ_ROWS], M[KQ_NC][KQ_ROWS];
        memset(I, 0, sizeof(I));
        memset(M, 0, sizeof(M));
        iq_sb_d(type, o, D, Dm);
        for (int g8 = 0; g8 < 8; g8++) {
            int g = 8 * s + g8;
            int8_t v[KQ_ROWS][32];
            int32_t S[KQ_ROWS][2], Mm[KQ_ROWS][2];
            iq_unpack_group(type, o, g8, v, S, Mm);
            for (int c = 0; c < nc; c++) {
                const int8_t *x = xq + c * ldx + 32 * g;
                int32_t X[2] = { 0, 0 };
                for (int i = 0; i < 16; i++) {
                    X[0] += x[i];
                    X[1] += x[16 + i];
                }
                for (int r = 0; r < KQ_ROWS; r++) {
                    for (int h = 0; h < 2; h++) {
                        int32_t t = 0;
                        for (int i = 0; i < 16; i++)
                            t += v[r][16 * h + i] * x[16 * h + i];
                        I[c][r] += S[r][h] * t;
                    }
                    M[c][r] += Mm[r][0] * X[0] + Mm[r][1] * X[1];
                }
            }
        }
        for (int c = 0; c < nc; c++) {
            float a = xs[c * ldxs + 8 * s];
            for (int r = 0; r < KQ_ROWS; r++) {
                if (q2) val[c][r] = val[c][r] + ((D[r] * a) * (float)I[c][r] - (Dm[r] * a) * (float)M[c][r]);
                else val[c][r] = val[c][r] + (D[r] * a) * (float)I[c][r];
            }
        }
    }
    for (int c = 0; c < nc; c++)
        memcpy(out + c * ldo, val[c], sizeof(val[c]));
}

// ---------------------------------------------------------------------------- AVX-512 VNNI

#ifdef GWENEDEG_VNNI
#define GWENEDEG_IQX 1

static inline __m512i iq512_u8(const uint8_t *p) { return _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)p)); }
static inline __m512i iq512_bc4(const int8_t *p) { int32_t v; memcpy(&v, p, 4); return _mm512_set1_epi32(v); }
static inline __m512i iq512_s21(__m512i n) { return _mm512_or_si512(_mm512_slli_epi32(n, 1), _mm512_set1_epi32(1)); }

static inline __attribute__((always_inline)) void iq512_g64(const uint64_t *grid, __m512i idx, __m512i *m0, __m512i *m1) {
    // the 8-value grid entries of the 16 lanes' indices -> step 0 (values 0..3, the low dwords) and step 1
    const __m512i ev = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i od = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    __m512i a = _mm512_i32gather_epi64(_mm512_castsi512_si256(idx), (const void *)grid, 8);
    __m512i b = _mm512_i32gather_epi64(_mm512_extracti64x4_epi64(idx, 1), (const void *)grid, 8);
    *m0 = _mm512_permutex2var_epi32(a, ev, b);
    *m1 = _mm512_permutex2var_epi32(a, od, b);
}

static inline __m512i iq512_sgn(__m512i m, const uint8_t *mp, __m512i B) {
    // B + m, or B - m where the step's sign mask is set
    uint64_t k;
    memcpy(&k, mp, 8);
    return _mm512_mask_sub_epi8(_mm512_add_epi8(B, m), _cvtu64_mask64(k), B, m);
}

// AVX512-VBMI decode (Zen 4, Ice Lake and later; GWENEDEG_IQ_GATHER: the gathers below instead). The 64 lane-major grid
// indices of a group are looked up in the byte tables of iq_grids.h (the codes of each grid entry, 2 or 3 bits per
// value: iq2*_clo / _chi, iq3*_ca / _cb) with vpermi2b over 128 entries and a blend tree on the higher index bits (k8, k9
// by pext from the hi bytes), 64 lookups per instruction; IQ1's codes are stored (no lookup). Each step's codes are then
// cut out of its lane (vpmultishiftqb; IQ3: a two-source vpermi2b) and mapped to v + B by vpermb on a 64-byte table that
// only depends on the code bits, the negative values by a second, masked vpermb on the table of B - |v| (IQ1: of delta
// -1; IQ3: 2 B - (B + |v|)). The same integers as the gathers' and iq_unpack_group's. 2.6-3.3x the gathers' speed on
// Zen 4 (~2.5 gathered elements / ns per core; docs/iquants.md)
#if defined(__AVX512VBMI__) && defined(__BMI2__) && !defined(GWENEDEG_IQ_GATHER)
#define GWENEDEG_IQ_VBMI 1
// GWENEDEG_IQ_GATHER=1 in the environment (read by rq_ctx_new: smb_config) selects the gather decode below at run time: the
// test suite checks that both give the same logits (the gather decode is what AVX-512 CPUs without VBMI run)
extern int rq_iq_gather;

static inline __m512i iq512_rep4(int a, int b, int c, int d) {
    // a 64-byte vpermb table whose entry i only depends on i % 4
    return _mm512_set1_epi32((int)((uint32_t)a | (uint32_t)b << 8 | (uint32_t)c << 16 | (uint32_t)d << 24));
}
static inline __m512i iq512_rep8(int a, int b, int c, int d, int e, int f, int g, int h) {
    // the same for i % 8
    return _mm512_set1_epi64((long long)((uint64_t)a | (uint64_t)b << 8 | (uint64_t)c << 16 | (uint64_t)d << 24 |
                                         (uint64_t)e << 32 | (uint64_t)f << 40 | (uint64_t)g << 48 | (uint64_t)h << 56));
}

static inline __attribute__((always_inline)) __m512i iq512_lutb(const uint8_t *tab, const int n, __m512i idx, __mmask64 k7,
                                                                __mmask64 k8, __mmask64 k9) {
    // tab[i] for the 64 byte lanes, i = the lane's idx byte | its k8 bit << 8 | k9 bit << 9 (n = 256, 512 or 1024 entries;
    // k7: the idx bytes' bit 7)
    __m512i r[8];
    for (int p = 0; p < n / 128; p++)
        r[p] = _mm512_permutex2var_epi8(_mm512_load_si512((const void *)(tab + 128 * p)), idx,
                                        _mm512_load_si512((const void *)(tab + 128 * p + 64)));
    const __mmask64 k[3] = { k7, k8, k9 };
    for (int lv = 0, m = n / 128; m > 1; lv++, m /= 2)
        for (int q = 0; q < m / 2; q++)
            r[q] = _mm512_mask_blend_epi8(k[lv], r[2 * q], r[2 * q + 1]);
    return r[0];
}

// vpmultishiftqb controls: byte b of an even lane at bit offset o_b of the qword, of an odd lane at 32 + o_b: the 2-bit
// codes of step 2 l + p are byte l of the lane in the code bytes p: o_b = 8 l + 2 b (0x2624222006040200 + l 0x0808080808080808)

static inline __m512i iq512_vb(__m512i ms, __m512i lp, __m512i lm, uint64_t k) {
    // lp[code], or lm[code] where k is set (the step's sign / delta bits)
    return _mm512_mask_permutexvar_epi8(_mm512_permutexvar_epi8(ms, lp), _cvtu64_mask64(k), ms, lm);
}

static inline __attribute__((always_inline)) int iq512_group_vbmi(const int type, const uint8_t *o, int g, __m512i w[8],
                                                                  __m512i *S0, __m512i *S1) {
    // iq512_group's codes for the IQ2 / IQ3 / IQ1 types (1), else 0 (Q2_K, IQ4_XS: no tables)
    const __m512i n15 = _mm512_set1_epi32(15);
    switch (type) {
    case GGML_IQ2_XXS: case GGML_IQ2_XS: case GGML_IQ2_S: {
        // the 64 lane-major indices of the group in one vector: the byte tables of the codes of values 0..3 / 4..7
        // (vpermi2b over 128 entries; the blend tree on index bits 7 (the byte's sign bit), 8, 9 (hi, by pext))
        int xxs = type == GGML_IQ2_XXS;
        const uint8_t *gp = o + (xxs ? 96 + 128 * g : 160 + 144 * g), *sgn = gp + (xxs ? 64 : 80);
        const uint8_t *clo = xxs ? iq2xxs_clo : type == GGML_IQ2_XS ? iq2xs_clo : iq2s_clo;
        const uint8_t *chi = xxs ? iq2xxs_chi : type == GGML_IQ2_XS ? iq2xs_chi : iq2s_chi;
        const int n = xxs ? 256 : type == GGML_IQ2_XS ? 512 : 1024;
        if (xxs)
            *S0 = *S1 = iq512_s21(_mm512_and_si512(_mm512_srli_epi32(_mm512_loadu_si512((const void *)(o + 32)), 4 * g), n15));
        else {
            __m512i sc = _mm512_srli_epi32(_mm512_loadu_si512((const void *)(o + 32 + 64 * (g / 4))), 8 * (g % 4));
            *S0 = iq512_s21(_mm512_and_si512(sc, n15));
            *S1 = iq512_s21(_mm512_and_si512(_mm512_srli_epi32(sc, 4), n15));
        }
        __m512i idx = _mm512_loadu_si512((const void *)gp);
        __mmask64 k7 = _mm512_movepi8_mask(idx), k8 = 0, k9 = 0;
        if (!xxs) { // bit 2 l (+1) of hi[r] -> bit 4 r + l
            uint64_t h0 = kq_u64(gp + 64), h1 = kq_u64(gp + 72);
            k8 = _cvtu64_mask64(_pext_u64(h0, 0x5555555555555555ull) | _pext_u64(h1, 0x5555555555555555ull) << 32);
            k9 = _cvtu64_mask64(_pext_u64(h0, 0xaaaaaaaaaaaaaaaaull) | _pext_u64(h1, 0xaaaaaaaaaaaaaaaaull) << 32);
        }
        __m512i c[2] = { iq512_lutb(clo, n, idx, k7, k8, k9), iq512_lutb(chi, n, idx, k7, k8, k9) };
        const __m512i lp = iq512_rep4(51, 68, 86, 43), lm = iq512_rep4(35, 18, 0, 43);
        for (int l = 0; l < 4; l++) {
            const __m512i ms = _mm512_set1_epi64((long long)(0x2624222006040200ull + 0x0808080808080808ull * l));
            w[2 * l] = iq512_vb(_mm512_multishift_epi64_epi8(ms, c[0]), lp, lm, kq_u64(sgn + 16 * l));
            w[2 * l + 1] = iq512_vb(_mm512_multishift_epi64_epi8(ms, c[1]), lp, lm, kq_u64(sgn + 16 * l + 8));
        }
        return 1;
    }
    case GGML_IQ3_XXS: case GGML_IQ3_S: {
        // per half h the 64 lane-major indices of steps 4 h .. 4 h + 3: byte tables ca (codes of values 0, 1: 6 bits) and
        // cb (values 2, 3); step 4 h + j = bytes j of ca, ca, cb, cb of the lane (vpermi2b), then B + |v| of the even
        // bytes' low 3 bits and the odd bytes' high 3 (vpermb, a masked vpermb), the negative ones as 2 B - (B + |v|)
        int xxs = type == GGML_IQ3_XXS;
        const uint8_t *gp = o + 96 + (xxs ? 192 : 208) * g, *sgn = gp + (xxs ? 128 : 144);
        const uint8_t *ca = xxs ? iq3xxs_ca : iq3s_ca, *cb = xxs ? iq3xxs_cb : iq3s_cb;
        const int n = xxs ? 256 : 512;
        *S0 = *S1 = iq512_s21(_mm512_and_si512(_mm512_srli_epi32(_mm512_loadu_si512((const void *)(o + 32)), 4 * g), n15));
        static const int8_t m3x[8] = { 4, 12, 20, 28, 36, 44, 52, 62 };
        const int Bq = xxs ? 62 : 15;
        long long od[8];
        for (int e = 0; e < 8; e++)
            od[e] = (long long)(0x0101010101010101ull * (uint64_t)(Bq + (xxs ? m3x[e] : 2 * e + 1)));
        const __m512i lev = xxs ? iq512_rep8(66, 74, 82, 90, 98, 106, 114, 124) : iq512_rep8(16, 18, 20, 22, 24, 26, 28, 30);
        const __m512i lod = _mm512_setr_epi64(od[0], od[1], od[2], od[3], od[4], od[5], od[6], od[7]);
        const __m512i b2 = _mm512_set1_epi8((char)(2 * Bq));
        const __m512i rb = _mm512_setr_epi32(0x40400000, 0x44440404, 0x48480808, 0x4c4c0c0c, 0x50501010, 0x54541414, 0x58581818,
                                             0x5c5c1c1c, 0x60602020, 0x64642424, 0x68682828, 0x6c6c2c2c, 0x70703030, 0x74743434,
                                             0x78783838, 0x7c7c3c3c); // byte 4 r + b: 4 r (+ 64 for b >= 2: cb)
        uint64_t h0 = xxs ? 0 : kq_u64(gp + 128), h1 = xxs ? 0 : kq_u64(gp + 136);
        for (int h = 0; h < 2; h++) {
            __m512i idx = _mm512_loadu_si512((const void *)(gp + 64 * h));
            __mmask64 k7 = _mm512_movepi8_mask(idx), k8 = 0;
            if (!xxs) { // bit 4 h + j of hi[r] -> bit 4 r + j
                uint64_t m = 0x0f0f0f0f0f0f0f0full << 4 * h;
                k8 = _cvtu64_mask64(_pext_u64(h0, m) | _pext_u64(h1, m) << 32);
            }
            __m512i A = iq512_lutb(ca, n, idx, k7, k8, 0), Bv = iq512_lutb(cb, n, idx, k7, k8, 0);
            for (int j = 0; j < 4; j++) {
                __m512i x = _mm512_permutex2var_epi8(A, _mm512_add_epi8(rb, _mm512_set1_epi8((char)j)), Bv);
                __m512i v = _mm512_mask_permutexvar_epi8(_mm512_permutexvar_epi8(x, lev), _cvtu64_mask64(0xaaaaaaaaaaaaaaaaull), x, lod);
                w[4 * h + j] = _mm512_mask_sub_epi8(v, _cvtu64_mask64(kq_u64(sgn + 8 * (4 * h + j))), b2, v);
            }
        }
        return 1;
    }
    case GGML_IQ1_S: case GGML_IQ1_M: {
        // the codes as IQ2's after its lookup; the delta's sign selects the table (B + 8 grid + 1, or - 1)
        int m = type == GGML_IQ1_M;
        const uint8_t *gp = o + (m ? 160 + 136 * g : 112 + 128 * g);
        const __m512i lp = iq512_rep4(2, 10, 18, 9), lm = iq512_rep4(0, 8, 16, 9), m7 = _mm512_set1_epi32(7);
        if (m) {
            __m512i sc = _mm512_srli_epi32(_mm512_loadu_si512((const void *)(o + 32 + 64 * (g / 4))), 8 * (g % 4));
            *S0 = iq512_s21(_mm512_and_si512(sc, m7));
            *S1 = iq512_s21(_mm512_and_si512(_mm512_srli_epi32(sc, 4), m7));
        } else
            *S0 = *S1 = iq512_s21(_mm512_and_si512(_mm512_srli_epi32(_mm512_loadu_si512((const void *)(o + 32)), 4 * g), m7));
        __m512i c0 = _mm512_loadu_si512((const void *)gp), c1 = _mm512_loadu_si512((const void *)(gp + 64));
        uint64_t dm = m ? kq_u64(gp + 128) : 0, kd = m ? 0 : _pdep_u64(kq_u16(o + 96 + 2 * g), 0x1111111111111111ull) * 15;
        for (int l = 0; l < 4; l++) {
            if (m) kd = _pdep_u64(_pext_u64(dm, 0x1111111111111111ull << l), 0x1111111111111111ull) * 15;
            const __m512i ms = _mm512_set1_epi64((long long)(0x2624222006040200ull + 0x0808080808080808ull * l));
            w[2 * l] = iq512_vb(_mm512_multishift_epi64_epi8(ms, c0), lp, lm, kd);
            w[2 * l + 1] = iq512_vb(_mm512_multishift_epi64_epi8(ms, c1), lp, lm, kd);
        }
        return 1;
    }
    }
    return 0;
}
#endif // AVX512-VBMI

static inline __attribute__((always_inline)) void iq512_group(const int type, const uint8_t *o, int g, __m512i w[8],
                                                              __m512i *S0, __m512i *S1, __m512i *M0, __m512i *M1) {
    // group g of a repacked super-block: the 8 steps of biased codes v + B (u8), the sub-block scales (Q2_K: the mins)
#ifdef GWENEDEG_IQ_VBMI
    if (!rq_iq_gather && iq512_group_vbmi(type, o, g, w, S0, S1)) return;
#endif
    const __m512i B = _mm512_set1_epi8((char)iq_bias(type)), n15 = _mm512_set1_epi32(15);
    switch (type) {
    case GGML_Q2_K: {
        const uint8_t *gp = o + 320 + 128 * g;
        __m512i s0 = iq512_u8(o + 64 + 32 * g), s1 = iq512_u8(o + 80 + 32 * g);
        *S0 = _mm512_and_si512(s0, n15);
        *S1 = _mm512_and_si512(s1, n15);
        *M0 = _mm512_srli_epi32(s0, 4);
        *M1 = _mm512_srli_epi32(s1, 4);
        const __m512i m3 = _mm512_set1_epi8(3);
        for (int h = 0; h < 2; h++) {
            __m512i q = _mm512_loadu_si512((const void *)(gp + 64 * h));
            w[4 * h] = _mm512_and_si512(q, m3);
            w[4 * h + 1] = _mm512_and_si512(_mm512_srli_epi16(q, 2), m3);
            w[4 * h + 2] = _mm512_and_si512(_mm512_srli_epi16(q, 4), m3);
            w[4 * h + 3] = _mm512_and_si512(_mm512_srli_epi16(q, 6), m3);
        }
        break;
    }
    case GGML_IQ2_XXS: {
        const uint8_t *gp = o + 96 + 128 * g;
        *S0 = *S1 = iq512_s21(_mm512_and_si512(_mm512_srli_epi32(_mm512_loadu_si512((const void *)(o + 32)), 4 * g), n15));
        __m512i ib = _mm512_loadu_si512((const void *)gp);
        for (int l = 0; l < 4; l++) {
            __m512i m0, m1;
            iq512_g64(iq2xxs_grid, _mm512_and_si512(_mm512_srli_epi32(ib, 8 * l), _mm512_set1_epi32(255)), &m0, &m1);
            w[2 * l] = iq512_sgn(m0, gp + 64 + 16 * l, B);
            w[2 * l + 1] = iq512_sgn(m1, gp + 72 + 16 * l, B);
        }
        break;
    }
    case GGML_IQ2_XS: case GGML_IQ2_S: {
        const uint8_t *gp = o + 160 + 144 * g;
        const uint64_t *grid = type == GGML_IQ2_XS ? iq2xs_grid : iq2s_grid;
        __m512i sc = _mm512_srli_epi32(_mm512_loadu_si512((const void *)(o + 32 + 64 * (g / 4))), 8 * (g % 4));
        *S0 = iq512_s21(_mm512_and_si512(sc, n15));
        *S1 = iq512_s21(_mm512_and_si512(_mm512_srli_epi32(sc, 4), n15));
        __m512i hi = iq512_u8(gp + 64), ib = _mm512_loadu_si512((const void *)gp);
        for (int l = 0; l < 4; l++) {
            __m512i idx = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi32(ib, 8 * l), _mm512_set1_epi32(255)),
                                          _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(hi, 2 * l), _mm512_set1_epi32(3)), 8));
            __m512i m0, m1;
            iq512_g64(grid, idx, &m0, &m1);
            w[2 * l] = iq512_sgn(m0, gp + 80 + 16 * l, B);
            w[2 * l + 1] = iq512_sgn(m1, gp + 88 + 16 * l, B);
        }
        break;
    }
    case GGML_IQ3_XXS: {
        const uint8_t *gp = o + 96 + 192 * g;
        *S0 = *S1 = iq512_s21(_mm512_and_si512(_mm512_srli_epi32(_mm512_loadu_si512((const void *)(o + 32)), 4 * g), n15));
        for (int t = 0; t < 8; t++) {
            __m512i idx = _mm512_and_si512(_mm512_srli_epi32(_mm512_loadu_si512((const void *)(gp + 64 * (t / 4))), 8 * (t % 4)),
                                           _mm512_set1_epi32(255));
            w[t] = iq512_sgn(_mm512_i32gather_epi32(idx, (const void *)iq3xxs_grid, 4), gp + 128 + 8 * t, B);
        }
        break;
    }
    case GGML_IQ3_S: {
        const uint8_t *gp = o + 96 + 208 * g;
        *S0 = *S1 = iq512_s21(_mm512_and_si512(_mm512_srli_epi32(_mm512_loadu_si512((const void *)(o + 32)), 4 * g), n15));
        __m512i hi = iq512_u8(gp + 128);
        for (int t = 0; t < 8; t++) {
            __m512i lo = _mm512_and_si512(_mm512_srli_epi32(_mm512_loadu_si512((const void *)(gp + 64 * (t / 4))), 8 * (t % 4)),
                                          _mm512_set1_epi32(255));
            __m512i idx = _mm512_or_si512(lo, _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(hi, t), _mm512_set1_epi32(1)), 8));
            w[t] = iq512_sgn(_mm512_i32gather_epi32(idx, (const void *)iq3s_grid, 4), gp + 144 + 8 * t, B);
        }
        break;
    }
    case GGML_IQ1_S: case GGML_IQ1_M: {
        // (no VBMI) the 2-bit codes of each step spread to bytes by shifts, B + 8 grid by vpshufb, the delta added
        int m = type == GGML_IQ1_M;
        const uint8_t *gp = o + (m ? 160 + 136 * g : 112 + 128 * g);
        const __m512i m7 = _mm512_set1_epi32(7), m3 = _mm512_set1_epi8(3), ff = _mm512_set1_epi32(255);
        const __m512i lut = _mm512_set1_epi32(0x00110901); // codes 0, 1, 2 -> B + 8 grid = 1, 9, 17
        const __m512i pos = _mm512_set1_epi32(0x01010101), neg = _mm512_set1_epi32(-1);
        if (m) {
            __m512i sc = _mm512_srli_epi32(_mm512_loadu_si512((const void *)(o + 32 + 64 * (g / 4))), 8 * (g % 4));
            *S0 = iq512_s21(_mm512_and_si512(sc, m7));
            *S1 = iq512_s21(_mm512_and_si512(_mm512_srli_epi32(sc, 4), m7));
        } else
            *S0 = *S1 = iq512_s21(_mm512_and_si512(_mm512_srli_epi32(_mm512_loadu_si512((const void *)(o + 32)), 4 * g), m7));
        __m512i c[2] = { _mm512_loadu_si512((const void *)gp), _mm512_loadu_si512((const void *)(gp + 64)) };
        __mmask16 kd = m ? 0 : (__mmask16)kq_u16(o + 96 + 2 * g);
        uint64_t dm = m ? kq_u64(gp + 128) : 0;
        for (int l = 0; l < 4; l++) {
            if (m) kd = (__mmask16)_pext_u64(dm, 0x1111111111111111ull << l); // bit l of each nibble r of dm
            __m512i dv = _mm512_mask_blend_epi32(kd, pos, neg);
            for (int p = 0; p < 2; p++) {
                __m512i x = _mm512_and_si512(_mm512_srli_epi32(c[p], 8 * l), ff);
                x = _mm512_or_si512(_mm512_or_si512(x, _mm512_slli_epi32(x, 6)), _mm512_or_si512(_mm512_slli_epi32(x, 12), _mm512_slli_epi32(x, 18)));
                w[2 * l + p] = _mm512_add_epi8(_mm512_shuffle_epi8(lut, _mm512_and_si512(x, m3)), dv);
            }
        }
        break;
    }
    case GGML_IQ3_XXS_R: case GGML_IQ3_S_R: {
        // the 4-bit codes (--repack): B + v by vpshufb on a 16-entry table, as IQ4_XS (no codebook)
        static const uint8_t lut[2][16] = {
            { 66, 74, 82, 90, 98, 106, 114, 124, 58, 50, 42, 34, 26, 18, 10, 0 }, // IQ3_XXS: 62 +- |v|
            { 16, 18, 20, 22, 24, 26, 28, 30, 14, 12, 10, 8, 6, 4, 2, 0 } };     // IQ3_S: 15 +- |v|
        const uint8_t *gp = o + 96 + 256 * g;
        *S0 = *S1 = iq512_s21(_mm512_and_si512(_mm512_srli_epi32(_mm512_loadu_si512((const void *)(o + 32)), 4 * g), n15));
        const __m512i tab = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)lut[type == GGML_IQ3_S_R]));
        const __m512i m4 = _mm512_set1_epi8(15);
        for (int c = 0; c < 4; c++) {
            __m512i q = _mm512_loadu_si512((const void *)(gp + 64 * c));
            w[2 * c] = _mm512_shuffle_epi8(tab, _mm512_and_si512(q, m4));
            w[2 * c + 1] = _mm512_shuffle_epi8(tab, _mm512_and_si512(_mm512_srli_epi16(q, 4), m4));
        }
        break;
    }
    case GGML_IQ4_XS: {
        const uint8_t *gp = o + 192 + 256 * g;
        *S0 = *S1 = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(o + 32 + 16 * g)));
        const __m512i lut = _mm512_set_epi8(
            (char)241, (char)217, (char)197, (char)181, (char)166, (char)153, (char)141, (char)129, 118, 106, 93, 79, 63, 45, 24, 1,
            (char)241, (char)217, (char)197, (char)181, (char)166, (char)153, (char)141, (char)129, 118, 106, 93, 79, 63, 45, 24, 1,
            (char)241, (char)217, (char)197, (char)181, (char)166, (char)153, (char)141, (char)129, 118, 106, 93, 79, 63, 45, 24, 1,
            (char)241, (char)217, (char)197, (char)181, (char)166, (char)153, (char)141, (char)129, 118, 106, 93, 79, 63, 45, 24, 1);
        const __m512i m4 = _mm512_set1_epi8(15);
        for (int c = 0; c < 4; c++) {
            __m512i q = _mm512_loadu_si512((const void *)(gp + 64 * c));
            w[2 * c] = _mm512_shuffle_epi8(lut, _mm512_and_si512(q, m4));
            w[2 * c + 1] = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(q, 4), m4));
        }
        break;
    }
    }
}

static inline __attribute__((always_inline)) void iq512_blk(const int type, const int NC, float *out, size_t ldo,
                                                            const uint8_t *wb, int nsb, int nc, const int8_t *xq, size_t ldx,
                                                            const float *xs, size_t ldxs, const int32_t *c16, size_t ldc) {
    // iq_dot for nc <= NC activation rows, on the group's decoded codes (each operation rounded: kq6_fold's intrinsics)
    const int sbb = iq_sb_bytes(type), Bi = iq_bias(type), q2 = type == GGML_Q2_K;
    const int per32 = type == GGML_IQ2_XXS || type == GGML_IQ3_XXS || type == GGML_IQ3_S || type == GGML_IQ1_S ||
                      type == GGML_IQ4_XS || type == GGML_IQ3_XXS_R || type == GGML_IQ3_S_R;
    const float cm = iq_dmul(type);
    __m512 val[NC];
    for (int c = 0; c < NC; c++)
        val[c] = _mm512_setzero_ps();
    for (int s = 0; s < nsb; s++) {
        const uint8_t *o = wb + (size_t)s * sbb;
        __m512 D = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)o));
        if (cm != 1.0f) D = _mm512_mul_round_ps(D, _mm512_set1_ps(cm), Q8P_RND); // (exact: a power of 2)
        __m512 Dm = q2 ? _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(o + 32))) : _mm512_setzero_ps();
        for (int g8 = 0; g8 < 8; g8++) {
            __m512i w[8], S0, S1, M0 = _mm512_setzero_si512(), M1 = _mm512_setzero_si512();
            iq512_group(type, o, g8, w, &S0, &S1, &M0, &M1);
            int g = 8 * s + g8;
            for (int c = 0; c < NC; c++) {
                if (c >= nc) break;
                const int8_t *x = xq + c * ldx + 32 * g;
                const int32_t *cc = c16 + c * ldc + 2 * g;
                int n0 = cc[0] >> 5, n1 = cc[1] >> 5; // -X_0, -X_1 (c16 = -32 X, exact)
                __m512i p0 = _mm512_set1_epi32(Bi * n0), p1 = _mm512_set1_epi32(Bi * n1);
                for (int t = 0; t < 4; t++) {
                    p0 = _mm512_dpbusd_epi32(p0, w[t], iq512_bc4(x + 4 * t));
                    p1 = _mm512_dpbusd_epi32(p1, w[4 + t], iq512_bc4(x + 16 + 4 * t));
                }
                __m512i I = per32 ? _mm512_mullo_epi32(S0, _mm512_add_epi32(p0, p1))
                                  : _mm512_add_epi32(_mm512_mullo_epi32(S0, p0), _mm512_mullo_epi32(S1, p1));
                __m512 xsv = _mm512_set1_ps(xs[c * ldxs + g]);
                __m512 a = _mm512_mul_round_ps(_mm512_mul_round_ps(D, xsv, Q8P_RND), _mm512_cvtepi32_ps(I), Q8P_RND);
                if (q2) {
                    __m512i Mi = _mm512_add_epi32(_mm512_mullo_epi32(M0, _mm512_set1_epi32(-n0)),
                                                  _mm512_mullo_epi32(M1, _mm512_set1_epi32(-n1)));
                    __m512 b = _mm512_mul_round_ps(_mm512_mul_round_ps(Dm, xsv, Q8P_RND), _mm512_cvtepi32_ps(Mi), Q8P_RND);
                    a = _mm512_sub_round_ps(a, b, Q8P_RND);
                }
                val[c] = _mm512_add_round_ps(val[c], a, Q8P_RND);
            }
        }
    }
    for (int c = 0; c < nc && c < NC; c++)
        _mm512_storeu_ps(out + c * ldo, val[c]);
}

#define IQ512_ARGS float *out, size_t ldo, const uint8_t *wb, int nsb, int nc, const int8_t *xq, size_t ldx, const float *xs, \
                   size_t ldxs, const int32_t *c16, size_t ldc
#define IQ512_INST(NAME, TYPE) \
    static void NAME##_1(IQ512_ARGS) { iq512_blk(TYPE, 1, out, ldo, wb, nsb, nc, xq, ldx, xs, ldxs, c16, ldc); } \
    static void NAME##_8(IQ512_ARGS) { iq512_blk(TYPE, 8, out, ldo, wb, nsb, nc, xq, ldx, xs, ldxs, c16, ldc); }
IQ512_INST(iq512_q2k, GGML_Q2_K)
IQ512_INST(iq512_i2xxs, GGML_IQ2_XXS)
IQ512_INST(iq512_i2xs, GGML_IQ2_XS)
IQ512_INST(iq512_i2s, GGML_IQ2_S)
IQ512_INST(iq512_i3xxs, GGML_IQ3_XXS)
IQ512_INST(iq512_i3s, GGML_IQ3_S)
IQ512_INST(iq512_i1s, GGML_IQ1_S)
IQ512_INST(iq512_i1m, GGML_IQ1_M)
IQ512_INST(iq512_i4xs, GGML_IQ4_XS)
IQ512_INST(iq512_i3xxsr, GGML_IQ3_XXS_R)
IQ512_INST(iq512_i3sr, GGML_IQ3_S_R)
typedef void (*Iq512Fn)(IQ512_ARGS);

static inline void iq512_fns(int type, Iq512Fn *f1, Iq512Fn *f8) {
    switch (type) {
    case GGML_Q2_K: *f1 = iq512_q2k_1; *f8 = iq512_q2k_8; break;
    case GGML_IQ2_XXS: *f1 = iq512_i2xxs_1; *f8 = iq512_i2xxs_8; break;
    case GGML_IQ2_XS: *f1 = iq512_i2xs_1; *f8 = iq512_i2xs_8; break;
    case GGML_IQ2_S: *f1 = iq512_i2s_1; *f8 = iq512_i2s_8; break;
    case GGML_IQ3_XXS: *f1 = iq512_i3xxs_1; *f8 = iq512_i3xxs_8; break;
    case GGML_IQ3_S: *f1 = iq512_i3s_1; *f8 = iq512_i3s_8; break;
    case GGML_IQ1_S: *f1 = iq512_i1s_1; *f8 = iq512_i1s_8; break;
    case GGML_IQ1_M: *f1 = iq512_i1m_1; *f8 = iq512_i1m_8; break;
    case GGML_IQ3_XXS_R: *f1 = iq512_i3xxsr_1; *f8 = iq512_i3xxsr_8; break;
    case GGML_IQ3_S_R: *f1 = iq512_i3sr_1; *f8 = iq512_i3sr_8; break;
    default: *f1 = iq512_i4xs_1; *f8 = iq512_i4xs_8; break;
    }
}

/* IQ4_NL / Q2_0 (the header comment: super-blocks of 64 values = 2 groups, a fp32 D per group): the group's 8 steps of codes
 * v + B as u8 (IQ4_NL: IQ4_XS's vpshufb decode; Q2_0: B = 1, the raw 2-bit codes cut out of two dwords per lane by a shift
 * and a mask) and the 16 rows' D; iq64_blk is iq512_blk's loop (T by vpdpbusd from -B X, val + (D xs) T, each operation
 * rounded) and iq64_unpack_tile gives the tiled GEMM (iqx_tile, per-32 kind, S = 1) its records: the same integers and
 * the same fp32 operations as iq64_dot */
static inline __attribute__((always_inline)) void iq64_group(const int type, const uint8_t *o, int g, __m512i w[8], __m512 *D) {
    if (type == GGML_IQ4_NL) {
        const uint8_t *gp = o + 64 + 256 * g;
        *D = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(o + 32 * g)));
        const __m512i lut = _mm512_set_epi8(
            (char)241, (char)217, (char)197, (char)181, (char)166, (char)153, (char)141, (char)129, 118, 106, 93, 79, 63, 45, 24, 1,
            (char)241, (char)217, (char)197, (char)181, (char)166, (char)153, (char)141, (char)129, 118, 106, 93, 79, 63, 45, 24, 1,
            (char)241, (char)217, (char)197, (char)181, (char)166, (char)153, (char)141, (char)129, 118, 106, 93, 79, 63, 45, 24, 1,
            (char)241, (char)217, (char)197, (char)181, (char)166, (char)153, (char)141, (char)129, 118, 106, 93, 79, 63, 45, 24, 1);
        const __m512i m4 = _mm512_set1_epi8(15);
        for (int c = 0; c < 4; c++) {
            __m512i q = _mm512_loadu_si512((const void *)(gp + 64 * c));
            w[2 * c] = _mm512_shuffle_epi8(lut, _mm512_and_si512(q, m4));
            w[2 * c + 1] = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(q, 4), m4));
        }
    } else {
        *D = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)o));
        const __m512i m3 = _mm512_set1_epi32(0x03030303);
        __m512i z0 = _mm512_loadu_si512((const void *)(o + 32 + 128 * g)), z1 = _mm512_loadu_si512((const void *)(o + 96 + 128 * g));
        w[0] = _mm512_and_si512(z0, m3);
        w[1] = _mm512_and_si512(_mm512_srli_epi32(z0, 2), m3);
        w[2] = _mm512_and_si512(_mm512_srli_epi32(z0, 4), m3);
        w[3] = _mm512_and_si512(_mm512_srli_epi32(z0, 6), m3);
        w[4] = _mm512_and_si512(z1, m3);
        w[5] = _mm512_and_si512(_mm512_srli_epi32(z1, 2), m3);
        w[6] = _mm512_and_si512(_mm512_srli_epi32(z1, 4), m3);
        w[7] = _mm512_and_si512(_mm512_srli_epi32(z1, 6), m3);
    }
}

static inline __attribute__((always_inline)) void iq64_blk(const int type, const int NC, float *out, size_t ldo,
                                                           const uint8_t *wb, int nsb, int nc, const int8_t *xq, size_t ldx,
                                                           const float *xs, size_t ldxs, const int32_t *c16, size_t ldc) {
    // iq64_dot for nc <= NC activation rows
    const int sbb = iq_sb_bytes(type), Bi = iq_bias(type);
    __m512 val[NC];
    for (int c = 0; c < NC; c++)
        val[c] = _mm512_setzero_ps();
    for (int s = 0; s < nsb; s++) {
        const uint8_t *o = wb + (size_t)s * sbb;
        for (int g2 = 0; g2 < 2; g2++) {
            __m512i w[8];
            __m512 D;
            iq64_group(type, o, g2, w, &D);
            int g = 2 * s + g2;
            for (int c = 0; c < NC; c++) {
                if (c >= nc) break;
                const int8_t *x = xq + c * ldx + 32 * g;
                const int32_t *cc = c16 + c * ldc + 2 * g;
                __m512i p = _mm512_set1_epi32(Bi * ((cc[0] >> 5) + (cc[1] >> 5))); // -B (X_0 + X_1) (c16 = -32 X, exact)
                for (int t = 0; t < 8; t++)
                    p = _mm512_dpbusd_epi32(p, w[t], iq512_bc4(x + 4 * t));
                __m512 xsv = _mm512_set1_ps(xs[c * ldxs + g]);
                __m512 a = _mm512_mul_round_ps(_mm512_mul_round_ps(D, xsv, Q8P_RND), _mm512_cvtepi32_ps(p), Q8P_RND);
                val[c] = _mm512_add_round_ps(val[c], a, Q8P_RND);
            }
        }
    }
    for (int c = 0; c < nc && c < NC; c++)
        _mm512_storeu_ps(out + c * ldo, val[c]);
}

#define IQ64_INST(NAME, TYPE) \
    static void NAME##_1(IQ512_ARGS) { iq64_blk(TYPE, 1, out, ldo, wb, nsb, nc, xq, ldx, xs, ldxs, c16, ldc); } \
    static void NAME##_8(IQ512_ARGS) { iq64_blk(TYPE, 8, out, ldo, wb, nsb, nc, xq, ldx, xs, ldxs, c16, ldc); }
IQ64_INST(iq64_nl, GGML_IQ4_NL)
IQ64_INST(iq64_q20, GGML_Q2_0)

static inline void iq64_fns(int type, Iq512Fn *f1, Iq512Fn *f8) {
    if (type == GGML_IQ4_NL) { *f1 = iq64_nl_1; *f8 = iq64_nl_8; }
    else { *f1 = iq64_q20_1; *f8 = iq64_q20_8; }
}


/* ---------------------------------------------------------------------------------------------
 * Prefill GEMM of Q2_K and the i-quants (forward.c gemm_plan / gemm_item: as the K-quants' kq512_gemm_item). A work item
 * is (32-row tile t of W, chunk ch of nbi activation rows); the items of a tile are claimed together, so the tile is
 * decoded once per claim into the thread's scratch (iqx_unpack_tile: per 16-row block and group of 32 columns the 8 steps
 * of biased codes v + B as u8, the sub-block scales S0, S1 as int32, D as fp32; Q2_K also its mins and Dm),
 * lossless: the same integers iq512_group gives the GEMV / iq_rows kernels (it is their decode), then the register tile
 * (iqx_tile: 2 blocks x C activation rows, each activation broadcast shared by the 32 weight rows) reads u8 codes
 * from L1 / L2 as the K-quant GEMM does, for every row of the chunk. Per (row, group): T_h = sum v x by vpdpbusd from
 * -B X_h (the bias removed with c16 = -32 X_h), I = S0 T0 + S1 T1 (per-32 scale types: S0 (T0 + T1), the same int32),
 * val = val + (D * xs) * (float) I, each fp32 operation rounded (kq6_fold: iq512_blk's operations in its order; Q2_K:
 * minus (Dm * xs) * (float) (M0 X0 + M1 X1) before the add, the int32 M0 X0 + M1 X1 by one vpdpwssd on int16 pairs:
 * M <= 15, |X| <= 2032; and its codes are stored times their scale, S v <= 45, so that one vpdpbusd chain gives
 * S0 T0 + S1 T1 itself: the same int32). Bit-identical to iq_rows and iq_dot.
 */
#define IQS_REC 704 // scratch bytes per (16-row block, group): 8 x 64 u8 codes, 64 S0 (int32), 64 S1, 64 D (fp32)
#define IQS_Q2 832  // Q2_K: + 64 the mins M0 | M1 << 16 (int16 pairs), 64 Dm
#define IQX_SCRATCH(k) ((size_t)2 * ((k) / 32) * IQS_Q2) // per-thread GEMM scratch bytes (2 blocks, the larger record)
#ifndef IQX_C
#define IQX_C 6 // activation rows per register tile, per-32 scale types (2 x C int32 + 2 x C fp32 accumulators)
#endif
#ifndef IQX_C2
#define IQX_C2 5 // the same, types with two sub-block scales per group (t, I and val live together)
#endif
#ifndef IQX_CQ2
#define IQX_CQ2 4 // the same, Q2_K
#endif

static void iq64_unpack_tile(int type, uint8_t *scr, const uint8_t *wt, int rb, int k) {
    // iqx_unpack_tile for IQ4_NL / Q2_0: the rb (1 or 2) 16-row blocks at wt -> scr, block r at scr + r * (k / 32) * IQS_REC,
    // group g at + g * IQS_REC: the 8 steps of codes, S0 = S1 = 1, D (fp32)
    const int nsb = k / 64, sbb = iq_sb_bytes(type);
    for (int r = 0; r < rb; r++)
        for (int s = 0; s < nsb; s++) {
            const uint8_t *o = wt + ((size_t)r * nsb + s) * sbb;
            for (int g2 = 0; g2 < 2; g2++) {
                __m512i w[8];
                __m512 D;
                iq64_group(type, o, g2, w, &D);
                uint8_t *dst = scr + ((size_t)r * (k / 32) + 2 * s + g2) * IQS_REC;
                for (int t = 0; t < 8; t++)
                    _mm512_store_si512((void *)(dst + 64 * t), w[t]);
                _mm512_store_si512((void *)(dst + 512), _mm512_set1_epi32(1));
                _mm512_store_si512((void *)(dst + 576), _mm512_set1_epi32(1));
                _mm512_store_ps((float *)(dst + 640), D);
            }
        }
}

static inline int iqx_per32(int type) {
    // one scale per group of 32 (S0 == S1)
    return type == GGML_IQ2_XXS || type == GGML_IQ3_XXS || type == GGML_IQ3_S || type == GGML_IQ1_S || type == GGML_IQ4_XS ||
           type == GGML_IQ3_XXS_R || type == GGML_IQ3_S_R || iq_is64(type);
}

static void iqx_unpack_tile(int type, uint8_t *scr, const uint8_t *wt, int rb, int k) {
    // the rb (1 or 2) 16-row blocks at wt -> scr, block r at scr + r * (k / 32) * rec, group g at + g * rec
    const int nsb = k / QK_K, sbb = iq_sb_bytes(type), q2 = type == GGML_Q2_K, rec = q2 ? IQS_Q2 : IQS_REC;
    const float cm = iq_dmul(type);
    for (int r = 0; r < rb; r++)
        for (int s = 0; s < nsb; s++) {
            const uint8_t *o = wt + ((size_t)r * nsb + s) * sbb;
            __m512 D = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)o));
            if (cm != 1.0f) D = _mm512_mul_round_ps(D, _mm512_set1_ps(cm), Q8P_RND); // (exact: a power of 2, as iq512_blk)
            __m512 Dm = q2 ? _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(o + 32))) : _mm512_setzero_ps();
            for (int g8 = 0; g8 < 8; g8++) {
                __m512i w[8], S0, S1, M0 = _mm512_setzero_si512(), M1 = _mm512_setzero_si512();
                iq512_group(type, o, g8, w, &S0, &S1, &M0, &M1);
                uint8_t *dst = scr + ((size_t)r * (k / 32) + 8 * s + g8) * rec;
                if (q2) { // the codes times their sub-block's scale (v S <= 45: u8), I the sum of both halves
                    const __m512i m8 = _mm512_set1_epi16(0x00ff);
                    for (int t = 0; t < 8; t++) {
                        __m512i S = t < 4 ? S0 : S1, S16 = _mm512_or_si512(S, _mm512_slli_epi32(S, 16));
                        w[t] = _mm512_or_si512(_mm512_mullo_epi16(_mm512_and_si512(w[t], m8), S16),
                                               _mm512_slli_epi16(_mm512_mullo_epi16(_mm512_srli_epi16(w[t], 8), S16), 8));
                    }
                }
                for (int t = 0; t < 8; t++)
                    _mm512_store_si512((void *)(dst + 64 * t), w[t]);
                _mm512_store_si512((void *)(dst + 512), S0);
                _mm512_store_si512((void *)(dst + 576), S1);
                _mm512_store_ps((float *)(dst + 640), D);
                if (q2) {
                    _mm512_store_si512((void *)(dst + 704), _mm512_or_si512(M0, _mm512_slli_epi32(M1, 16)));
                    _mm512_store_ps((float *)(dst + 768), Dm);
                }
            }
        }
}

static inline __attribute__((always_inline))
void iqx_tile(const int RB, const int C, const int P32, const int Q2, const int Bi, const uint8_t *ws, size_t bstride, int ng,
              const int8_t *x, size_t ldx, const float *xs, size_t ldxs, const int32_t *c16, size_t ldc, float *out, size_t ldo) {
    // out[c * ldo + 16 r + lane] for r < RB blocks of the scratch tile ws, c < C activation rows (x + c * ldx, scales
    // xs + c * ldxs, c16 + c * ldc); P32: one scale per group (one accumulator over the 8 steps); Q2: the mins
    const int rec = Q2 ? IQS_Q2 : IQS_REC;
    __m512 f[2][8];
    for (int r = 0; r < RB; r++)
        for (int c = 0; c < C; c++)
            f[r][c] = _mm512_setzero_ps();
    for (int g = 0; g < ng; g++) {
        const uint8_t *wg = ws + (size_t)g * rec;
        const int8_t *xg = x + (size_t)g * 32;
        __m512i I[2][8];
        if (P32 || Q2) {
            __m512i t[2][8];
            for (int c = 0; c < C; c++) {
                const int32_t *cc = c16 + c * ldc + 2 * g;
                __m512i cv = _mm512_set1_epi32(Bi * (cc[0] >> 5) + Bi * (cc[1] >> 5)); // -B (X0 + X1)
                for (int r = 0; r < RB; r++)
                    t[r][c] = cv;
            }
            #pragma GCC unroll 8
            for (int st = 0; st < 8; st++) {
                __m512i w[2];
                for (int r = 0; r < RB; r++)
                    w[r] = _mm512_load_si512((const void *)(wg + r * bstride + st * 64));
                for (int c = 0; c < C; c++) {
                    __m512i xv = q8p_bcast4(xg + c * ldx + st * 4);
                    for (int r = 0; r < RB; r++)
                        t[r][c] = _mm512_dpbusd_epi32(t[r][c], w[r], xv);
                }
            }
            for (int r = 0; r < RB; r++) {
                __m512i sc = _mm512_load_si512((const void *)(wg + r * bstride + 512));
                for (int c = 0; c < C; c++)
                    I[r][c] = Q2 ? t[r][c] : _mm512_mullo_epi32(sc, t[r][c]); // (Q2_K: the codes carry S)
            }
        } else {
            for (int r = 0; r < RB; r++)
                for (int c = 0; c < C; c++)
                    I[r][c] = _mm512_setzero_si512();
            for (int h = 0; h < 2; h++) {
                __m512i t[2][8];
                for (int c = 0; c < C; c++) {
                    __m512i cv = _mm512_set1_epi32(Bi * (c16[c * ldc + 2 * g + h] >> 5)); // -B X_h
                    for (int r = 0; r < RB; r++)
                        t[r][c] = cv;
                }
                #pragma GCC unroll 4
                for (int st = 4 * h; st < 4 * h + 4; st++) {
                    __m512i w[2];
                    for (int r = 0; r < RB; r++)
                        w[r] = _mm512_load_si512((const void *)(wg + r * bstride + st * 64));
                    for (int c = 0; c < C; c++) {
                        __m512i xv = q8p_bcast4(xg + c * ldx + st * 4);
                        for (int r = 0; r < RB; r++)
                            t[r][c] = _mm512_dpbusd_epi32(t[r][c], w[r], xv);
                    }
                }
                for (int r = 0; r < RB; r++) {
                    __m512i sc = _mm512_load_si512((const void *)(wg + r * bstride + 512 + 64 * h));
                    for (int c = 0; c < C; c++)
                        I[r][c] = _mm512_add_epi32(I[r][c], _mm512_mullo_epi32(sc, t[r][c]));
                }
            }
        }
        for (int r = 0; r < RB; r++) {
            __m512 d = _mm512_load_ps((const float *)(wg + r * bstride + 640));
            if (Q2) {
                __m512i Mp = _mm512_load_si512((const void *)(wg + r * bstride + 704));
                __m512 dm = _mm512_load_ps((const float *)(wg + r * bstride + 768));
                for (int c = 0; c < C; c++) { // (iq512_blk's operations: a - b, then the add)
                    const int32_t *cc = c16 + c * ldc + 2 * g;
                    __m512 xsv = _mm512_set1_ps(xs[c * ldxs + g]);
                    uint32_t xp = (uint32_t)(uint16_t)(-(cc[0] >> 5)) | (uint32_t)(-(cc[1] >> 5)) << 16; // X0 | X1 << 16
                    __m512i Mi = _mm512_dpwssd_epi32(_mm512_setzero_si512(), Mp, _mm512_set1_epi32((int)xp));
                    __m512 a = _mm512_mul_round_ps(_mm512_mul_round_ps(d, xsv, Q8P_RND), _mm512_cvtepi32_ps(I[r][c]), Q8P_RND);
                    __m512 b = _mm512_mul_round_ps(_mm512_mul_round_ps(dm, xsv, Q8P_RND), _mm512_cvtepi32_ps(Mi), Q8P_RND);
                    f[r][c] = _mm512_add_round_ps(f[r][c], _mm512_sub_round_ps(a, b, Q8P_RND), Q8P_RND);
                }
            } else
                for (int c = 0; c < C; c++)
                    f[r][c] = kq6_fold(f[r][c], d, xs[c * ldxs + g], I[r][c]);
        }
    }
    for (int r = 0; r < RB; r++)
        for (int c = 0; c < C; c++)
            _mm512_storeu_ps(out + c * ldo + r * KQ_ROWS, f[r][c]);
}

// the instances: (per-32 scale, two scales, Q2_K) x RB 1..2 x C 1..IQX_C / IQX_C2; B a run-time argument
#define IQX_ARGS const uint8_t *ws, size_t bstride, int ng, const int8_t *x, size_t ldx, const float *xs, size_t ldxs, \
                 const int32_t *c16, size_t ldc, float *out, size_t ldo, int Bi
#define IQX_PASS ws, bstride, ng, x, ldx, xs, ldxs, c16, ldc, out, ldo
#define IQX_FN(R, CC) \
    static void iqx_p32_##R##_##CC(IQX_ARGS) { iqx_tile(R, CC, 1, 0, Bi, IQX_PASS); } \
    static void iqx_two_##R##_##CC(IQX_ARGS) { iqx_tile(R, CC, 0, 0, Bi, IQX_PASS); } \
    static void iqx_q2k_##R##_##CC(IQX_ARGS) { (void)Bi; iqx_tile(R, CC, 0, 1, 0, IQX_PASS); }
#define IQX_FNS(R) IQX_FN(R, 1) IQX_FN(R, 2) IQX_FN(R, 3) IQX_FN(R, 4) IQX_FN(R, 5) IQX_FN(R, 6) IQX_FN(R, 7) IQX_FN(R, 8)
IQX_FNS(1)
IQX_FNS(2)
typedef void (*IqxFn)(IQX_ARGS);
#define IQX_ROW(K, R) { iqx_##K##_##R##_1, iqx_##K##_##R##_2, iqx_##K##_##R##_3, iqx_##K##_##R##_4, iqx_##K##_##R##_5, \
                        iqx_##K##_##R##_6, iqx_##K##_##R##_7, iqx_##K##_##R##_8 }
static const IqxFn iqx_fns[3][2][8] = { { IQX_ROW(p32, 1), IQX_ROW(p32, 2) }, { IQX_ROW(two, 1), IQX_ROW(two, 2) },
                                        { IQX_ROW(q2k, 1), IQX_ROW(q2k, 2) } };
#undef IQX_ROW
#undef IQX_FNS
#undef IQX_FN
#undef IQX_PASS

#ifndef IQX_MIN
// activation rows from which a GEMM phase takes the tiled GEMM for these types (fewer: iq_rows, no tile decode). 8 threads,
// 17408 x 5120 (tests/kernels/iq_gemm_test -b): IQ3_S 0.83 / 0.87 / 1.20 / 1.33 / 1.54x at 4 / 8 / 16 / 24 / 32 rows,
// IQ2_S / IQ4_XS / Q2_K 0.75-0.83 / 0.70-0.87 / 0.94-1.02 / 1.02-1.06 / 1.11-1.15x. Results never depend on it
#define IQX_MIN 24
#endif
#define iqx_nb q8p_nb // (activation rows per work item: the K-quants' rule)

static void iqx_gemm_item(float *out, int ldo, const uint8_t *kp, int type, int d, int t, int ch, int nbi,
                          const int8_t *xq, const float *xs, int ldx, int nb, int k, const int32_t *c16, uint8_t *scr,
                          const void **last) {
    // one GEMM work item of a Q2_K / i-quant matrix (d x k, iq_pack_blocks' layout at kp): 32-row tile t, the
    // activation rows of chunk ch (nbi rows; x at xq + b * ldx, scales xs + b * ldx / 32, c16 + b * k / 16). The
    // thread's scratch scr (IQX_SCRATCH(k) bytes) holds the tile decoded; *last = the tile it holds (decoded again only
    // for another tile: callers claim all chunks of a tile at once)
    int ng = k / 32, n16 = k / 16, sbb = iq_sb_bytes(type), q2 = type == GGML_Q2_K;
    size_t ldxs = (size_t)ldx / 32, bstride = (size_t)ng * (q2 ? IQS_Q2 : IQS_REC);
    int nblk = d / KQ_ROWS, rb0 = 2 * t, rb = nblk - rb0 < 2 ? nblk - rb0 : 2;
    const uint8_t *wt = kp + (size_t)rb0 * (k / iq_unit(type)) * sbb;
    if (*last != wt) {
        if (iq_is64(type)) iq64_unpack_tile(type, scr, wt, rb, k);
        else iqx_unpack_tile(type, scr, wt, rb, k);
        *last = wt;
    }
    int kind = q2 ? 2 : iqx_per32(type) ? 0 : 1, C = kind == 2 ? IQX_CQ2 : kind ? IQX_C2 : IQX_C, Bi = iq_bias(type);
    int b1 = (ch + 1) * nbi < nb ? (ch + 1) * nbi : nb;
    for (int b = ch * nbi; b < b1; b += C) {
        int c = b1 - b < C ? b1 - b : C;
        iqx_fns[kind][rb - 1][c - 1](scr, bstride, ng, xq + (size_t)b * ldx, ldx, xs + (size_t)b * ldxs, ldxs,
                                     c16 + (size_t)b * n16, n16, out + (size_t)b * ldo + (size_t)rb0 * KQ_ROWS, ldo, Bi);
    }
}

/* --act256 on AVX-512 (iqf_dot above is the definition): the rows kernel (iq512_blk with I summed over the super-block,
 * one fold per 256) and the tiled GEMM (iqx_tile's, on iqx_unpack_tile's scratch: per-32 types t, I, f; two-scale types
 * per half; Q2_K, whose scratch codes carry S with no bias, one vpdpbusd chain over the super-block, its mins summed per
 * group by vpdpwssd from the pairs X_0 | X_1 << 16 made once per super-block). 8 threads, 17408 x 5120, the 27B IQ3_S
 * file's types weighted: 1.21-1.23x the per-32 tiled GEMM at 512 rows, 1.14x at 24 (docs/v4h.md section 10) */
static inline uint32_t iqf_xpair(const int32_t *cc) { // X_0 | X_1 << 16 of a group, from its c16 pair (-32 X)
    return (uint32_t)(uint16_t)(-(cc[0] >> 5)) | (uint32_t)(-(cc[1] >> 5)) << 16;
}
static inline __m512 iqf_fold(__m512 f, __m512 d, float a, __m512i I) {
    return _mm512_add_round_ps(f, _mm512_mul_round_ps(_mm512_mul_round_ps(d, _mm512_set1_ps(a), Q8P_RND),
                                                      _mm512_cvtepi32_ps(I), Q8P_RND), Q8P_RND);
}
static inline __m512 iqf_fold2(__m512 f, __m512 d, __m512 dm, float a, __m512i I, __m512i M) { // (Q2_K: x - y, then the add)
    __m512 av = _mm512_set1_ps(a);
    __m512 x = _mm512_mul_round_ps(_mm512_mul_round_ps(d, av, Q8P_RND), _mm512_cvtepi32_ps(I), Q8P_RND);
    __m512 y = _mm512_mul_round_ps(_mm512_mul_round_ps(dm, av, Q8P_RND), _mm512_cvtepi32_ps(M), Q8P_RND);
    return _mm512_add_round_ps(f, _mm512_sub_round_ps(x, y, Q8P_RND), Q8P_RND);
}

static inline __attribute__((always_inline)) void iqf_blk(const int type, const int NC, float *out, size_t ldo,
                                                          const uint8_t *wb, int nsb, int nc, const int8_t *xq, size_t ldx,
                                                          const float *xs, size_t ldxs, const int32_t *c16, size_t ldc) {
    const int sbb = iq_sb_bytes(type), Bi = iq_bias(type), q2 = type == GGML_Q2_K, per32 = iqx_per32(type);
    const float cm = iq_dmul(type);
    __m512 val[NC];
    for (int c = 0; c < NC; c++) val[c] = _mm512_setzero_ps();
    for (int s = 0; s < nsb; s++) {
        const uint8_t *o = wb + (size_t)s * sbb;
        __m512 D = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)o));
        if (cm != 1.0f) D = _mm512_mul_round_ps(D, _mm512_set1_ps(cm), Q8P_RND); // (exact: a power of 2)
        __m512 Dm = q2 ? _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(o + 32))) : _mm512_setzero_ps();
        __m512i I[NC], Mp[8];
        for (int c = 0; c < NC; c++) I[c] = _mm512_setzero_si512();
        for (int g8 = 0; g8 < 8; g8++) {
            __m512i w[8], S0, S1, M0 = _mm512_setzero_si512(), M1 = _mm512_setzero_si512();
            iq512_group(type, o, g8, w, &S0, &S1, &M0, &M1);
            if (q2) Mp[g8] = _mm512_or_si512(M0, _mm512_slli_epi32(M1, 16));
            int g = 8 * s + g8;
            for (int c = 0; c < NC; c++) {
                if (c >= nc) break;
                const int8_t *x = xq + c * ldx + 32 * g;
                const int32_t *cc = c16 + c * ldc + 2 * g;
                __m512i p0 = _mm512_set1_epi32(Bi * (cc[0] >> 5)), p1 = _mm512_set1_epi32(Bi * (cc[1] >> 5));
                for (int t = 0; t < 4; t++) {
                    p0 = _mm512_dpbusd_epi32(p0, w[t], iq512_bc4(x + 4 * t));
                    p1 = _mm512_dpbusd_epi32(p1, w[4 + t], iq512_bc4(x + 16 + 4 * t));
                }
                I[c] = per32 ? _mm512_add_epi32(I[c], _mm512_mullo_epi32(S0, _mm512_add_epi32(p0, p1)))
                             : _mm512_add_epi32(I[c], _mm512_add_epi32(_mm512_mullo_epi32(S0, p0), _mm512_mullo_epi32(S1, p1)));
            }
        }
        for (int c = 0; c < NC && c < nc; c++) {
            if (q2) {
                __m512i M = _mm512_setzero_si512();
                for (int g8 = 0; g8 < 8; g8++) // (m <= 15, |X| <= 2032: int16 pairs)
                    M = _mm512_dpwssd_epi32(M, Mp[g8], _mm512_set1_epi32((int)iqf_xpair(c16 + c * ldc + 2 * (8 * s + g8))));
                val[c] = iqf_fold2(val[c], D, Dm, xs[c * ldxs + 8 * s], I[c], M);
            } else val[c] = iqf_fold(val[c], D, xs[c * ldxs + 8 * s], I[c]);
        }
    }
    for (int c = 0; c < nc && c < NC; c++) _mm512_storeu_ps(out + c * ldo, val[c]);
}

#define IQF_INST(NAME, TYPE) \
    static void NAME##_1(IQ512_ARGS) { iqf_blk(TYPE, 1, out, ldo, wb, nsb, nc, xq, ldx, xs, ldxs, c16, ldc); } \
    static void NAME##_8(IQ512_ARGS) { iqf_blk(TYPE, 8, out, ldo, wb, nsb, nc, xq, ldx, xs, ldxs, c16, ldc); }
IQF_INST(iqf_q2k, GGML_Q2_K)
IQF_INST(iqf_i2xxs, GGML_IQ2_XXS)
IQF_INST(iqf_i2xs, GGML_IQ2_XS)
IQF_INST(iqf_i2s, GGML_IQ2_S)
IQF_INST(iqf_i3xxs, GGML_IQ3_XXS)
IQF_INST(iqf_i3s, GGML_IQ3_S)
IQF_INST(iqf_i1s, GGML_IQ1_S)
IQF_INST(iqf_i1m, GGML_IQ1_M)
IQF_INST(iqf_i4xs, GGML_IQ4_XS)
IQF_INST(iqf_i3xxsr, GGML_IQ3_XXS_R)
IQF_INST(iqf_i3sr, GGML_IQ3_S_R)
#undef IQF_INST

static inline void iqf_fns(int type, Iq512Fn *f1, Iq512Fn *f8) {
#define IQF_C(T, N) case T: *f1 = N##_1; *f8 = N##_8; break;
    switch (type) {
    IQF_C(GGML_Q2_K, iqf_q2k) IQF_C(GGML_IQ2_XXS, iqf_i2xxs) IQF_C(GGML_IQ2_XS, iqf_i2xs) IQF_C(GGML_IQ2_S, iqf_i2s)
    IQF_C(GGML_IQ3_XXS, iqf_i3xxs) IQF_C(GGML_IQ3_S, iqf_i3s) IQF_C(GGML_IQ1_S, iqf_i1s) IQF_C(GGML_IQ1_M, iqf_i1m)
    IQF_C(GGML_IQ4_XS, iqf_i4xs) IQF_C(GGML_IQ3_XXS_R, iqf_i3xxsr) default: IQF_C(GGML_IQ3_S_R, iqf_i3sr)
    }
#undef IQF_C
}

#ifndef IQF_C_P32
#define IQF_C_P32 6 // activation rows per register tile: per-32 scale types (t, I, f: spills a little, still the fastest)
#endif
#ifndef IQF_C_TWO
#define IQF_C_TWO 5 // two scales per group (8 threads, 512 rows: 3 / 4 / 5 / 6 rows 1.00 / 0.86 / 1.20 / 1.20x)
#endif
#ifndef IQF_C_Q2
#define IQF_C_Q2 5  // Q2_K (I, its mins M, f; 4 / 5 / 6: 1.26 / 1.28 / 1.20x)
#endif

static inline __attribute__((always_inline))
void iqf_tile(const int RB, const int C, const int P32, const int Q2, const int Bi, const uint8_t *ws, size_t bstride, int nsb,
              const int8_t *x, size_t ldx, const float *xs, size_t ldxs, const int32_t *c16, size_t ldc, float *out, size_t ldo) {
    // iqx_tile's arguments (ng -> nsb super-blocks); out[c * ldo + 16 r + lane]
    const int rec = Q2 ? IQS_Q2 : IQS_REC;
    __m512 f[2][8];
    for (int r = 0; r < RB; r++)
        for (int c = 0; c < C; c++) f[r][c] = _mm512_setzero_ps();
    for (int s = 0; s < nsb; s++) {
        __m512i I[2][8], Ms[2][8];
        int32_t xp[8][8]; // (Q2_K: [c][g8] the X pairs)
        for (int r = 0; r < RB; r++)
            for (int c = 0; c < C; c++) I[r][c] = Ms[r][c] = _mm512_setzero_si512();
        if (Q2)
            for (int c = 0; c < C; c++)
                for (int g8 = 0; g8 < 8; g8++) xp[c][g8] = (int32_t)iqf_xpair(c16 + c * ldc + 2 * (8 * s + g8));
        for (int g8 = 0; g8 < 8; g8++) {
            const int g = 8 * s + g8;
            const uint8_t *wg = ws + (size_t)g * rec;
            const int8_t *xg = x + (size_t)g * 32;
            if (Q2) {
                #pragma GCC unroll 8
                for (int st = 0; st < 8; st++) {
                    __m512i w[2];
                    for (int r = 0; r < RB; r++) w[r] = _mm512_load_si512((const void *)(wg + r * bstride + st * 64));
                    for (int c = 0; c < C; c++) {
                        __m512i xv = q8p_bcast4(xg + c * ldx + st * 4);
                        for (int r = 0; r < RB; r++) I[r][c] = _mm512_dpbusd_epi32(I[r][c], w[r], xv);
                    }
                }
                for (int r = 0; r < RB; r++) {
                    __m512i Mp = _mm512_load_si512((const void *)(wg + r * bstride + 704));
                    for (int c = 0; c < C; c++) Ms[r][c] = _mm512_dpwssd_epi32(Ms[r][c], Mp, _mm512_set1_epi32(xp[c][g8]));
                }
            } else if (P32) {
                __m512i t[2][8];
                for (int c = 0; c < C; c++) {
                    const int32_t *cc = c16 + c * ldc + 2 * g;
                    __m512i cv = _mm512_set1_epi32(Bi * (cc[0] >> 5) + Bi * (cc[1] >> 5));
                    for (int r = 0; r < RB; r++) t[r][c] = cv;
                }
                #pragma GCC unroll 8
                for (int st = 0; st < 8; st++) {
                    __m512i w[2];
                    for (int r = 0; r < RB; r++) w[r] = _mm512_load_si512((const void *)(wg + r * bstride + st * 64));
                    for (int c = 0; c < C; c++) {
                        __m512i xv = q8p_bcast4(xg + c * ldx + st * 4);
                        for (int r = 0; r < RB; r++) t[r][c] = _mm512_dpbusd_epi32(t[r][c], w[r], xv);
                    }
                }
                for (int r = 0; r < RB; r++) {
                    __m512i sc = _mm512_load_si512((const void *)(wg + r * bstride + 512));
                    for (int c = 0; c < C; c++) I[r][c] = _mm512_add_epi32(I[r][c], _mm512_mullo_epi32(sc, t[r][c]));
                }
            } else {
                for (int h = 0; h < 2; h++) {
                    __m512i t[2][8];
                    for (int c = 0; c < C; c++) {
                        __m512i cv = _mm512_set1_epi32(Bi * (c16[c * ldc + 2 * g + h] >> 5));
                        for (int r = 0; r < RB; r++) t[r][c] = cv;
                    }
                    #pragma GCC unroll 4
                    for (int st = 4 * h; st < 4 * h + 4; st++) {
                        __m512i w[2];
                        for (int r = 0; r < RB; r++) w[r] = _mm512_load_si512((const void *)(wg + r * bstride + st * 64));
                        for (int c = 0; c < C; c++) {
                            __m512i xv = q8p_bcast4(xg + c * ldx + st * 4);
                            for (int r = 0; r < RB; r++) t[r][c] = _mm512_dpbusd_epi32(t[r][c], w[r], xv);
                        }
                    }
                    for (int r = 0; r < RB; r++) {
                        __m512i sc = _mm512_load_si512((const void *)(wg + r * bstride + 512 + 64 * h));
                        for (int c = 0; c < C; c++) I[r][c] = _mm512_add_epi32(I[r][c], _mm512_mullo_epi32(sc, t[r][c]));
                    }
                }
            }
        }
        const uint8_t *w0 = ws + (size_t)8 * s * rec; // (D, Dm: the same in every group record of the super-block)
        for (int r = 0; r < RB; r++) {
            __m512 d = _mm512_load_ps((const float *)(w0 + r * bstride + 640));
            if (Q2) {
                __m512 dm = _mm512_load_ps((const float *)(w0 + r * bstride + 768));
                for (int c = 0; c < C; c++) f[r][c] = iqf_fold2(f[r][c], d, dm, xs[c * ldxs + 8 * s], I[r][c], Ms[r][c]);
            } else
                for (int c = 0; c < C; c++) f[r][c] = iqf_fold(f[r][c], d, xs[c * ldxs + 8 * s], I[r][c]);
        }
    }
    for (int r = 0; r < RB; r++)
        for (int c = 0; c < C; c++) _mm512_storeu_ps(out + c * ldo + r * KQ_ROWS, f[r][c]);
}

#define IQFT_PASS ws, bstride, ng / 8, x, ldx, xs, ldxs, c16, ldc, out, ldo
#define IQFT_FN(R, CC) \
    static void iqft_p32_##R##_##CC(IQX_ARGS) { iqf_tile(R, CC, 1, 0, Bi, IQFT_PASS); } \
    static void iqft_two_##R##_##CC(IQX_ARGS) { iqf_tile(R, CC, 0, 0, Bi, IQFT_PASS); } \
    static void iqft_q2k_##R##_##CC(IQX_ARGS) { (void)Bi; iqf_tile(R, CC, 0, 1, 0, IQFT_PASS); }
#define IQFT_FNS(R) IQFT_FN(R, 1) IQFT_FN(R, 2) IQFT_FN(R, 3) IQFT_FN(R, 4) IQFT_FN(R, 5) IQFT_FN(R, 6) IQFT_FN(R, 7) IQFT_FN(R, 8)
IQFT_FNS(1)
IQFT_FNS(2)
#define IQFT_ROW(K, R) { iqft_##K##_##R##_1, iqft_##K##_##R##_2, iqft_##K##_##R##_3, iqft_##K##_##R##_4, iqft_##K##_##R##_5, \
                         iqft_##K##_##R##_6, iqft_##K##_##R##_7, iqft_##K##_##R##_8 }
static const IqxFn iqft_fns[3][2][8] = { { IQFT_ROW(p32, 1), IQFT_ROW(p32, 2) }, { IQFT_ROW(two, 1), IQFT_ROW(two, 2) },
                                         { IQFT_ROW(q2k, 1), IQFT_ROW(q2k, 2) } };
#undef IQFT_ROW
#undef IQFT_FNS
#undef IQFT_FN
#undef IQFT_PASS

static void iqf_gemm_item(float *out, int ldo, const uint8_t *kp, int type, int d, int t, int ch, int nbi,
                          const int8_t *xq, const float *xs, int ldx, int nb, int k, const int32_t *c16, uint8_t *scr,
                          const void **last) {
    // iqx_gemm_item under --act256 (the same work items, scratch and decode; iqf_tile). IQ4_NL / Q2_0: iqx_gemm_item itself
    if (iq_is64(type)) {
        iqx_gemm_item(out, ldo, kp, type, d, t, ch, nbi, xq, xs, ldx, nb, k, c16, scr, last);
        return;
    }
    int ng = k / 32, n16 = k / 16, sbb = iq_sb_bytes(type), q2 = type == GGML_Q2_K;
    size_t ldxs = (size_t)ldx / 32, bstride = (size_t)ng * (q2 ? IQS_Q2 : IQS_REC);
    int nblk = d / KQ_ROWS, rb0 = 2 * t, rb = nblk - rb0 < 2 ? nblk - rb0 : 2;
    const uint8_t *wt = kp + (size_t)rb0 * (k / QK_K) * sbb;
    if (*last != wt) {
        iqx_unpack_tile(type, scr, wt, rb, k);
        *last = wt;
    }
    int kind = q2 ? 2 : iqx_per32(type) ? 0 : 1, C = kind == 2 ? IQF_C_Q2 : kind ? IQF_C_TWO : IQF_C_P32, Bi = iq_bias(type);
    int b1 = (ch + 1) * nbi < nb ? (ch + 1) * nbi : nb;
    for (int b = ch * nbi; b < b1; b += C) {
        int c = b1 - b < C ? b1 - b : C;
        iqft_fns[kind][rb - 1][c - 1](scr, bstride, ng, xq + (size_t)b * ldx, ldx, xs + (size_t)b * ldxs, ldxs,
                                      c16 + (size_t)b * n16, n16, out + (size_t)b * ldo + (size_t)rb0 * KQ_ROWS, ldo, Bi);
    }
}

#endif // GWENEDEG_VNNI

static void iq_r_convert(int type, uint8_t *o, const uint8_t *sb) {
    // super-block sb in the layout of iq_base(type) (IQ3_XXS / IQ3_S) -> the 4-bit codes of type at o (iq_pack_blocks;
    // rq_repack_info's samples): D and the scales copied, n = e | (v < 0) << 3 with e = |v| >> 1 (IQ3_S) or >> 3 (IQ3_XXS)
    int base = iq_base(type), sh = type == GGML_IQ3_S_R ? 1 : 3;
    memcpy(o, sb, 96); // (D: 16 fp16; the scales: a nibble per group and row, as both bases)
#ifdef GWENEDEG_VNNI
    const __m512i B = _mm512_set1_epi8((char)iq_bias(base)), m7 = _mm512_set1_epi8(7), b8 = _mm512_set1_epi8(8);
    for (int g = 0; g < 8; g++) {
        __m512i w[8], S0, S1, M0, M1;
        iq512_group(base, sb, g, w, &S0, &S1, &M0, &M1); // (B + v per step: the kernels' own decode)
        for (int c = 0; c < 4; c++) {
            __m512i n[2];
            for (int p = 0; p < 2; p++) {
                __m512i v = _mm512_sub_epi8(w[2 * c + p], B);
                __m512i e = _mm512_and_si512(_mm512_srli_epi16(_mm512_abs_epi8(v), sh), m7);
                n[p] = _mm512_mask_add_epi8(e, _mm512_movepi8_mask(v), e, b8);
            }
            _mm512_storeu_si512((void *)(o + 96 + 256 * g + 64 * c), _mm512_or_si512(n[0], _mm512_slli_epi16(n[1], 4)));
        }
    }
#else
    for (int g = 0; g < 8; g++) {
        int8_t v[KQ_ROWS][32];
        int32_t S[KQ_ROWS][2], M[KQ_ROWS][2];
        iq_unpack_group(base, sb, g, v, S, M);
        uint8_t *gp = o + 96 + 256 * g;
        for (int r = 0; r < KQ_ROWS; r++)
            for (int i = 0; i < 32; i++) {
                int x = v[r][i], n = (x < 0 ? -x : x) >> sh | (x < 0) << 3;
                if (i % 8 < 4) gp[64 * (i / 8) + 4 * r + i % 4] = (uint8_t)n;
                else gp[64 * (i / 8) + 4 * r + i % 4] |= (uint8_t)(n << 4);
            }
    }
#endif
}

// ---------------------------------------------------------------------------- NEON (AArch64 + dot product)

#if defined(GWENEDEG_NEON) && !defined(GWENEDEG_IQX)
#define GWENEDEG_IQN 1
// The definition on sdot by element (vdotq_laneq_s32: s8 x s8, so the signed values v directly, no bias and no c16):
// a 16-byte quarter of a lane-major 64-byte field is one "quad" (rows 4 qd .. 4 qd + 3, dword lane r' = row 4 qd + r'),
// as in kernels_neon.h. Per group and quad the 8 steps of 4 columns are decoded into registers w[t] (byte 4 r' + b = v of
// column 4 t + b of row 4 qd + r'), multiplied with the activation bytes 4 t .. 4 t + 3 of the group (T_h, int32 exact),
// then the float fold of the definition, rows in lanes (no horizontal operation): the same integers and the same rounded
// float operations as iq_dot, so bit-identical results.
// Decode: Q2_K shifts; IQ4_XS tbl on its 16 values; IQ2 / IQ3 the codebook entries by scalar-indexed lane loads (the
// books are 1-8 KB, L1-resident; tbl reaches 64 bytes): an IQ3 entry is one dword lane (4 values), an IQ2 one the lanes
// of two steps (uzp1 / uzp2 of two rows' entries), the step's 16 sign bits spread to bytes (tbl, tst) and applied as
// (a ^ m) - m. IQ1: no lookup; v = 8 c - 8 + delta is affine in the stored code c (0..2), so the kernel takes the dot
// products of the codes, C_h, and forms T_h = 8 C_h + sum over the chunks l of h of (delta_l - 8) X8_l (X8_l: the sum of the
// chunk's 8 activations), the same exact integer

#if defined(__clang__)
#define IQN_UNROLL _Pragma("unroll")
#elif defined(__GNUC__)
#define IQN_UNROLL _Pragma("GCC unroll 8")
#else
#define IQN_UNROLL
#endif

static inline int32x4_t iqn_u8x4(const uint8_t *p) {
    // 4 u8 -> int32x4
    uint32_t v;
    memcpy(&v, p, 4);
    return vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vmovl_u8(vcreate_u8(v)))));
}
static inline int32x4_t iqn_s8x4(const uint8_t *p) {
    // 4 s8 -> int32x4
    uint32_t v;
    memcpy(&v, p, 4);
    return vmovl_s16(vget_low_s16(vmovl_s8(vcreate_s8(v))));
}
static inline int32x4_t iqn_s21(uint32x4_t n) { return vreinterpretq_s32_u32(vorrq_u32(vshlq_n_u32(n, 1), vdupq_n_u32(1))); }

static inline uint8x16_t iqn_e2(const uint64_t *grid, unsigned i0, unsigned i1) {
    // the 8-value entries i0, i1 of an IQ2 book, one per half
    return vreinterpretq_u8_u64(vcombine_u64(vld1_u64(grid + i0), vld1_u64(grid + i1)));
}
static inline uint8x16_t iqn_e4(const uint32_t *grid, unsigned i0, unsigned i1, unsigned i2, unsigned i3) {
    // the 4-value entries of an IQ3 book, one per dword lane
#ifdef IQN_E4_LANES
    uint32x4_t v = vld1q_lane_u32(grid + i0, vdupq_n_u32(0), 0);
    v = vld1q_lane_u32(grid + i1, v, 1);
    v = vld1q_lane_u32(grid + i2, v, 2);
    return vreinterpretq_u8_u32(vld1q_lane_u32(grid + i3, v, 3));
#else
    uint64_t a = grid[i0] | (uint64_t)grid[i1] << 32, b = grid[i2] | (uint64_t)grid[i3] << 32;
    return vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(a), vcreate_u64(b)));
#endif
}

static inline int8x16_t iqn_neg(uint8x16_t a, uint8x16_t m) {
    // a, negated where m = 0xff: (a ^ m) - m (the empty asm keeps clang from turning it into and, cmeq, neg, bsl)
#if defined(__GNUC__)
    __asm__("" : "+w"(m));
#endif
    return vreinterpretq_s8_u8(vsubq_u8(veorq_u8(a, m), m));
}

static inline __attribute__((always_inline)) void iqn_quad(const int type, const uint8_t *o, int g, int qd, int8x16_t w[8],
                                                           int32x4_t *S0, int32x4_t *S1, int32x4_t *M0, int32x4_t *M1,
                                                           int32x4_t E[4]) {
    // quad qd of group g of a repacked super-block: the 8 steps w (IQ1: the codes c), the sub-block scales S (Q2_K: the mins
    // M; IQ1: E[l] = delta - 8 of chunk l, IQ1_S: E[0] for all four)
    const uint32x4_t n15 = vdupq_n_u32(15);
    // pair form's sign masks: rows 0, 1 of the quad are the nibbles of byte 2 qd of the step masks of steps 2 l (bytes 0..7
    // of sm), 2 l + 1 (8..15); the entry bytes [row 0: step 2 l, step 2 l + 1; row 1: the same] (rows 2, 3: byte 2 qd + 1)
    const uint8x16_t pat = vaddq_u8(vreinterpretq_u8_u32((uint32x4_t){ 0, 0x08080808u, 0, 0x08080808u }), vdupq_n_u8((uint8_t)(2 * qd)));
    const uint8x16_t pbits = vreinterpretq_u8_u64((uint64x2_t){ 0x0804020108040201ull, 0x8040201080402010ull });
    switch (type) {
    case GGML_Q2_K: {
        const uint8_t *gp = o + 320 + 128 * g;
        int32x4_t s0 = iqn_u8x4(o + 64 + 32 * g + 4 * qd), s1 = iqn_u8x4(o + 80 + 32 * g + 4 * qd);
        *S0 = vandq_s32(s0, vdupq_n_s32(15));
        *S1 = vandq_s32(s1, vdupq_n_s32(15));
        *M0 = vshrq_n_s32(s0, 4);
        *M1 = vshrq_n_s32(s1, 4);
        const uint8x16_t m3 = vdupq_n_u8(3);
        IQN_UNROLL for (int h = 0; h < 2; h++) {
            uint8x16_t q = vld1q_u8(gp + 64 * h + 16 * qd);
            w[4 * h] = vreinterpretq_s8_u8(vandq_u8(q, m3));
            w[4 * h + 1] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q, 2), m3));
            w[4 * h + 2] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q, 4), m3));
            w[4 * h + 3] = vreinterpretq_s8_u8(vshrq_n_u8(q, 6));
        }
        break;
    }
    case GGML_IQ2_XXS: case GGML_IQ2_XS: case GGML_IQ2_S: {
        // pair form: w[2 l] = the entries of chunk l of rows 0, 1 (8 values each), w[2 l + 1] of rows 2, 3
        int xxs = type == GGML_IQ2_XXS;
        const uint8_t *gp = o + (xxs ? 96 + 128 * g : 160 + 144 * g), *sgn = gp + (xxs ? 64 : 80);
        const uint64_t *grid = xxs ? iq2xxs_grid : type == GGML_IQ2_XS ? iq2xs_grid : iq2s_grid;
        if (xxs)
            *S0 = *S1 = iqn_s21(vandq_u32(vshlq_u32(vld1q_u32((const uint32_t *)(o + 32 + 16 * qd)), vdupq_n_s32(-4 * g)), n15));
        else {
            uint32x4_t sc = vshlq_u32(vld1q_u32((const uint32_t *)(o + 32 + 64 * (g / 4) + 16 * qd)), vdupq_n_s32(-8 * (g % 4)));
            *S0 = iqn_s21(vandq_u32(sc, n15));
            *S1 = iqn_s21(vandq_u32(vshrq_n_u32(sc, 4), n15));
        }
        uint64_t i01 = kq_u64(gp + 16 * qd), i23 = kq_u64(gp + 16 * qd + 8); // byte 4 r' + l (rows 0, 1; 2, 3)
        uint32_t hi = xxs ? 0 : iq_u32(gp + 64 + 4 * qd);                       // byte r': bits 2 l, 2 l + 1 = index bits 8, 9
        IQN_UNROLL for (int l = 0; l < 4; l++) {
            unsigned a0 = (unsigned)(i01 >> 8 * l & 255), a1 = (unsigned)(i01 >> (32 + 8 * l) & 255);
            unsigned a2 = (unsigned)(i23 >> 8 * l & 255), a3 = (unsigned)(i23 >> (32 + 8 * l) & 255);
            if (!xxs) {
                a0 |= (hi >> 2 * l & 3) << 8;
                a1 |= (hi >> (8 + 2 * l) & 3) << 8;
                a2 |= (hi >> (16 + 2 * l) & 3) << 8;
                a3 |= (hi >> (24 + 2 * l) & 3) << 8;
            }
            uint8x16_t sm = vld1q_u8(sgn + 16 * l); // the masks of steps 2 l, 2 l + 1
            w[2 * l] = iqn_neg(iqn_e2(grid, a0, a1), vtstq_u8(vqtbl1q_u8(sm, pat), pbits));
            w[2 * l + 1] = iqn_neg(iqn_e2(grid, a2, a3), vtstq_u8(vqtbl1q_u8(sm, vaddq_u8(pat, vdupq_n_u8(1))), pbits));
        }
        break;
    }
    case GGML_IQ3_XXS: case GGML_IQ3_S: {
        // pair form as IQ2's, "chunk" l = steps 2 l, 2 l + 1: w[2 l] = [row 0: entries of steps 2 l, 2 l + 1; row 1: the same].
        // (IQ3_S's index bit 8 merged in scalar code: building the 9-bit indices in NEON (zip with the bits) and moving
        // them to the integer side by umov, or by a store and loads, was 42% / 15% slower on an M1 Pro)
        int xxs = type == GGML_IQ3_XXS;
        const uint8_t *gp = o + 96 + (xxs ? 192 : 208) * g, *sgn = gp + (xxs ? 128 : 144);
        const uint32_t *grid = xxs ? iq3xxs_grid : iq3s_grid;
        *S0 = *S1 = iqn_s21(vandq_u32(vshlq_u32(vld1q_u32((const uint32_t *)(o + 32 + 16 * qd)), vdupq_n_s32(-4 * g)), n15));
        uint32_t hi = xxs ? 0 : iq_u32(gp + 128 + 4 * qd); // byte r': bit t = index bit 8 of step t
        IQN_UNROLL for (int h = 0; h < 2; h++) {
            uint64_t i01 = kq_u64(gp + 64 * h + 16 * qd), i23 = kq_u64(gp + 64 * h + 16 * qd + 8); // byte 4 r' + j: step 4 h + j
            IQN_UNROLL for (int lp = 0; lp < 2; lp++) {
                int l = 2 * h + lp, j = 2 * lp, t = 2 * l;
                unsigned a0 = (unsigned)(i01 >> 8 * j & 255), b0 = (unsigned)(i01 >> (8 * j + 8) & 255);
                unsigned a1 = (unsigned)(i01 >> (32 + 8 * j) & 255), b1 = (unsigned)(i01 >> (40 + 8 * j) & 255);
                unsigned a2 = (unsigned)(i23 >> 8 * j & 255), b2 = (unsigned)(i23 >> (8 * j + 8) & 255);
                unsigned a3 = (unsigned)(i23 >> (32 + 8 * j) & 255), b3 = (unsigned)(i23 >> (40 + 8 * j) & 255);
                if (!xxs) {
                    a0 |= (hi >> t & 1) << 8;
                    b0 |= (hi >> (t + 1) & 1) << 8;
                    a1 |= (hi >> (8 + t) & 1) << 8;
                    b1 |= (hi >> (9 + t) & 1) << 8;
                    a2 |= (hi >> (16 + t) & 1) << 8;
                    b2 |= (hi >> (17 + t) & 1) << 8;
                    a3 |= (hi >> (24 + t) & 1) << 8;
                    b3 |= (hi >> (25 + t) & 1) << 8;
                }
                uint8x16_t sm = vld1q_u8(sgn + 16 * l);
                w[2 * l] = iqn_neg(iqn_e4(grid, a0, b0, a1, b1), vtstq_u8(vqtbl1q_u8(sm, pat), pbits));
                w[2 * l + 1] = iqn_neg(iqn_e4(grid, a2, b2, a3, b3), vtstq_u8(vqtbl1q_u8(sm, vaddq_u8(pat, vdupq_n_u8(1))), pbits));
            }
        }
        break;
    }
    case GGML_IQ1_S: case GGML_IQ1_M: {
        // step 2 l + p: byte l of the lanes of the code bytes p (c_lo, c_hi), spread to the 4 bytes (tbl), 2 bits each
        int m = type == GGML_IQ1_M;
        const uint8_t *gp = o + (m ? 160 + 136 * g : 112 + 128 * g);
        const uint32x4_t m7 = vdupq_n_u32(7);
        const int32x4_t e0 = vdupq_n_s32(-7);
        if (m) {
            uint32x4_t sc = vshlq_u32(vld1q_u32((const uint32_t *)(o + 32 + 64 * (g / 4) + 16 * qd)), vdupq_n_s32(-8 * (g % 4)));
            *S0 = iqn_s21(vandq_u32(sc, m7));
            *S1 = iqn_s21(vandq_u32(vshrq_n_u32(sc, 4), m7));
            // bit 16 qd + 4 r' + l of dm: chunk l of row r' has delta < 0: E = -7 - 2 = -9 there
            uint32x4_t dm = vdupq_n_u32((uint32_t)(kq_u64(gp + 128) >> 16 * qd & 0xffff));
            const uint32x4_t b0 = { 1, 1u << 4, 1u << 8, 1u << 12 };
            IQN_UNROLL for (int l = 0; l < 4; l++)
                E[l] = vaddq_s32(e0, vshlq_n_s32(vreinterpretq_s32_u32(vtstq_u32(dm, vshlq_u32(b0, vdupq_n_s32(l)))), 1));
        } else {
            *S0 = *S1 = iqn_s21(vandq_u32(vshlq_u32(vld1q_u32((const uint32_t *)(o + 32 + 16 * qd)), vdupq_n_s32(-4 * g)), m7));
            uint32x4_t dm = vdupq_n_u32((uint32_t)kq_u16(o + 96 + 2 * g) >> 4 * qd & 15);
            const uint32x4_t b0 = { 1, 2, 4, 8 };
            E[0] = vaddq_s32(e0, vshlq_n_s32(vreinterpretq_s32_u32(vtstq_u32(dm, b0)), 1));
        }
        uint8x16_t c[2] = { vld1q_u8(gp + 16 * qd), vld1q_u8(gp + 64 + 16 * qd) };
        const int8x16_t sh = vreinterpretq_s8_u32(vdupq_n_u32(0xfafcfe00u)); // 0, -2, -4, -6
        const uint8x16_t m3 = vdupq_n_u8(3);
        const uint8x16_t base = vreinterpretq_u8_u32((uint32x4_t){ 0x00000000u, 0x04040404u, 0x08080808u, 0x0c0c0c0cu });
        IQN_UNROLL for (int l = 0; l < 4; l++) {
            uint8x16_t ix = vaddq_u8(base, vdupq_n_u8((uint8_t)l));
            w[2 * l] = vreinterpretq_s8_u8(vandq_u8(vshlq_u8(vqtbl1q_u8(c[0], ix), sh), m3));
            w[2 * l + 1] = vreinterpretq_s8_u8(vandq_u8(vshlq_u8(vqtbl1q_u8(c[1], ix), sh), m3));
        }
        break;
    }
    case GGML_IQ4_XS: {
        const uint8_t *gp = o + 192 + 256 * g;
        *S0 = *S1 = iqn_s8x4(o + 32 + 16 * g + 4 * qd);
        const int8x16_t kv = vld1q_s8(kvalues_iq4nl);
        const uint8x16_t m4 = vdupq_n_u8(15);
        IQN_UNROLL for (int c = 0; c < 4; c++) {
            uint8x16_t q = vld1q_u8(gp + 64 * c + 16 * qd);
            w[2 * c] = vqtbl1q_s8(kv, vandq_u8(q, m4));
            w[2 * c + 1] = vqtbl1q_s8(kv, vshrq_n_u8(q, 4));
        }
        break;
    }
    }
}

static inline __attribute__((always_inline)) void iqn_qd(const int type, const int NC, const uint8_t *o, int g8, int qd,
                                                         float32x4_t Dq, float32x4_t Dmq, int nc, const int8x16_t *x0,
                                                         const int8x16_t *x1, const float *xsg, const int32_t *X0,
                                                         const int32_t *X1, const int32x4_t *X8, float32x4_t (*val)[4]) { RQ_FP_EXACT
    // quad qd of group g8: decode, then the activation rows c < nc: T_h, I, the fold into val[c][qd]
    const int q2 = type == GGML_Q2_K, i1s = type == GGML_IQ1_S, i1m = type == GGML_IQ1_M;
    const int pf = type == GGML_IQ2_XXS || type == GGML_IQ2_XS || type == GGML_IQ2_S || type == GGML_IQ3_XXS || type == GGML_IQ3_S;
    const int per32 = type == GGML_IQ2_XXS || type == GGML_IQ3_XXS || type == GGML_IQ3_S || type == GGML_IQ1_S ||
                      type == GGML_IQ4_XS;
        int8x16_t w[8];
        int32x4_t S0, S1, M0 = vdupq_n_s32(0), M1 = vdupq_n_s32(0), E[4];
        iqn_quad(type, o, g8, qd, w, &S0, &S1, &M0, &M1, E);
        for (int c = 0; c < NC; c++) {
            if (c >= nc) break;
            int32x4_t z = vdupq_n_s32(0), T0, T1, I;
            if (pf) { // pair form: lanes (row 0 values 0..3, 4..7, row 1 ...) . the chunk's 8 activations, twice
                int8x16_t d0 = vreinterpretq_s8_s64(vdupq_laneq_s64(vreinterpretq_s64_s8(x0[c]), 0));
                int8x16_t d1 = vreinterpretq_s8_s64(vdupq_laneq_s64(vreinterpretq_s64_s8(x0[c]), 1));
                int8x16_t d2 = vreinterpretq_s8_s64(vdupq_laneq_s64(vreinterpretq_s64_s8(x1[c]), 0));
                int8x16_t d3 = vreinterpretq_s8_s64(vdupq_laneq_s64(vreinterpretq_s64_s8(x1[c]), 1));
                T0 = vpaddq_s32(vdotq_s32(vdotq_s32(z, w[0], d0), w[2], d1), vdotq_s32(vdotq_s32(z, w[1], d0), w[3], d1));
                T1 = vpaddq_s32(vdotq_s32(vdotq_s32(z, w[4], d2), w[6], d3), vdotq_s32(vdotq_s32(z, w[5], d2), w[7], d3));
            } else {
                int32x4_t a0 = vdotq_laneq_s32(z, w[0], x0[c], 0), b0 = vdotq_laneq_s32(z, w[1], x0[c], 1);
                int32x4_t a1 = vdotq_laneq_s32(z, w[4], x1[c], 0), b1 = vdotq_laneq_s32(z, w[5], x1[c], 1);
                a0 = vdotq_laneq_s32(a0, w[2], x0[c], 2);
                b0 = vdotq_laneq_s32(b0, w[3], x0[c], 3);
                a1 = vdotq_laneq_s32(a1, w[6], x1[c], 2);
                b1 = vdotq_laneq_s32(b1, w[7], x1[c], 3);
                T0 = vaddq_s32(a0, b0);
                T1 = vaddq_s32(a1, b1);
            }
            if (i1s) // 8 (C_0 + C_1) + (delta - 8) (X_0 + X_1)
                I = vmulq_s32(S0, vmlaq_n_s32(vshlq_n_s32(vaddq_s32(T0, T1), 3), E[0], X0[c] + X1[c]));
            else if (i1m) {
                T0 = vmlaq_laneq_s32(vmlaq_laneq_s32(vshlq_n_s32(T0, 3), E[0], X8[c], 0), E[1], X8[c], 1);
                T1 = vmlaq_laneq_s32(vmlaq_laneq_s32(vshlq_n_s32(T1, 3), E[2], X8[c], 2), E[3], X8[c], 3);
                I = vmlaq_s32(vmulq_s32(S0, T0), S1, T1);
            } else if (per32)
                I = vmulq_s32(S0, vaddq_s32(T0, T1));
            else
                I = vmlaq_s32(vmulq_s32(S0, T0), S1, T1);
            float32x4_t a = vmulq_f32(vmulq_n_f32(Dq, xsg[c]), vcvtq_f32_s32(I));
            if (q2) {
                int32x4_t Mi = vmlaq_n_s32(vmulq_n_s32(M0, X0[c]), M1, X1[c]);
                a = vsubq_f32(a, vmulq_f32(vmulq_n_f32(Dmq, xsg[c]), vcvtq_f32_s32(Mi)));
            }
            val[c][qd] = vaddq_f32(val[c][qd], a);
        }
}

static inline __attribute__((always_inline)) void iqn_blk(const int type, const int NC, float *out, size_t ldo,
                                                          const uint8_t *wb, int nsb, int nc, const int8_t *xq, size_t ldx,
                                                          const float *xs, size_t ldxs) { RQ_FP_EXACT
    // iq_dot for nc <= NC activation rows: per group and quad the 8 steps decoded once, then every activation row
    const int sbb = iq_sb_bytes(type), q2 = type == GGML_Q2_K, i1s = type == GGML_IQ1_S, i1m = type == GGML_IQ1_M;
    const float cm = iq_dmul(type);
    float32x4_t val[NC][4];
    for (int c = 0; c < NC; c++)
        for (int qd = 0; qd < 4; qd++)
            val[c][qd] = vdupq_n_f32(0.0f);
    for (int s = 0; s < nsb; s++) {
        const uint8_t *o = wb + (size_t)s * sbb;
        float32x4_t D[4], Dm[4];
        for (int qd = 0; qd < 4; qd++) {
            D[qd] = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16((const uint16_t *)(o + 8 * qd))));
            if (cm != 1.0f) D[qd] = vmulq_n_f32(D[qd], cm); // (exact: a power of 2)
            Dm[qd] = q2 ? vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16((const uint16_t *)(o + 32 + 8 * qd)))) : vdupq_n_f32(0.0f);
        }
        for (int g8 = 0; g8 < 8; g8++) {
            int g = 8 * s + g8;
            // the activation rows' group: bytes, scale, Q2_K's sums of 16, IQ1's sums of 8
            int8x16_t x0[NC], x1[NC];
            float xsg[NC];
            int32_t X0[NC], X1[NC];
            int32x4_t X8[NC];
            for (int c = 0; c < NC; c++) {
                if (c >= nc) break;
                const int8_t *x = xq + c * ldx + 32 * g;
                x0[c] = vld1q_s8(x);
                x1[c] = vld1q_s8(x + 16);
                xsg[c] = xs[c * ldxs + g];
                if (q2 || i1s) {
                    X0[c] = vaddlvq_s8(x0[c]);
                    X1[c] = vaddlvq_s8(x1[c]);
                }
                if (i1m) {
                    int32x4_t a = vpaddlq_s16(vpaddlq_s8(x0[c])), b = vpaddlq_s16(vpaddlq_s8(x1[c])); // sums of 4
                    X8[c] = vpaddq_s32(a, b);                                                       // sums of 8
                }
            }
            if (NC == 1) { // (the GEMV: the quads unrolled, val and D in registers)
                IQN_UNROLL for (int qd = 0; qd < 4; qd++)
                    iqn_qd(type, NC, o, g8, qd, D[qd], Dm[qd], nc, x0, x1, xsg, X0, X1, X8, val);
            } else
                for (int qd = 0; qd < 4; qd++)
                    iqn_qd(type, NC, o, g8, qd, D[qd], Dm[qd], nc, x0, x1, xsg, X0, X1, X8, val);
        }
    }
    for (int c = 0; c < NC; c++) {
        if (c >= nc) break;
        for (int qd = 0; qd < 4; qd++)
            vst1q_f32(out + c * ldo + 4 * qd, val[c][qd]);
    }
}

#define IQN_ARGS float *out, size_t ldo, const uint8_t *wb, int nsb, int nc, const int8_t *xq, size_t ldx, const float *xs, \
                 size_t ldxs
// activation rows per pass over the decoded groups: up to IQN_NC (verify passes, batched decode) or IQN_NCW (prefill: the
// decode amortized over more rows; M1 Pro, single thread, 64 rows: 8 -> 32 is 13-30% less time per weight and row, 32 ->
// 64 ~2%; 16 or 32 at 8 rows ~5% slower than 8)
#ifndef IQN_NC
#define IQN_NC 8
#endif
#ifndef IQN_NCW
#define IQN_NCW 32
#endif
#define IQN_INST(NAME, TYPE) \
    static void NAME##_1(IQN_ARGS) { iqn_blk(TYPE, 1, out, ldo, wb, nsb, nc, xq, ldx, xs, ldxs); } \
    static void NAME##_8(IQN_ARGS) { iqn_blk(TYPE, IQN_NC, out, ldo, wb, nsb, nc, xq, ldx, xs, ldxs); } \
    static void NAME##_w(IQN_ARGS) { iqn_blk(TYPE, IQN_NCW, out, ldo, wb, nsb, nc, xq, ldx, xs, ldxs); }
IQN_INST(iqn_q2k, GGML_Q2_K)
IQN_INST(iqn_i2xxs, GGML_IQ2_XXS)
IQN_INST(iqn_i2xs, GGML_IQ2_XS)
IQN_INST(iqn_i2s, GGML_IQ2_S)
IQN_INST(iqn_i3xxs, GGML_IQ3_XXS)
IQN_INST(iqn_i3s, GGML_IQ3_S)
IQN_INST(iqn_i1s, GGML_IQ1_S)
IQN_INST(iqn_i1m, GGML_IQ1_M)
IQN_INST(iqn_i4xs, GGML_IQ4_XS)
typedef void (*IqnFn)(IQN_ARGS);

static inline void iqn_fns(int type, IqnFn *f1, IqnFn *f8, IqnFn *fw) {
#define IQN_FNS(NAME) do { *f1 = NAME##_1; *f8 = NAME##_8; *fw = NAME##_w; } while (0)
    switch (type) {
    case GGML_Q2_K: IQN_FNS(iqn_q2k); break;
    case GGML_IQ2_XXS: IQN_FNS(iqn_i2xxs); break;
    case GGML_IQ2_XS: IQN_FNS(iqn_i2xs); break;
    case GGML_IQ2_S: IQN_FNS(iqn_i2s); break;
    case GGML_IQ3_XXS: IQN_FNS(iqn_i3xxs); break;
    case GGML_IQ3_S: IQN_FNS(iqn_i3s); break;
    case GGML_IQ1_S: IQN_FNS(iqn_i1s); break;
    case GGML_IQ1_M: IQN_FNS(iqn_i1m); break;
    default: IQN_FNS(iqn_i4xs); break;
    }
#undef IQN_FNS
}
#endif // GWENEDEG_NEON

#if defined(__AVX2__) && defined(__F16C__) && !defined(GWENEDEG_IQX) && !defined(GWENEDEG_GENERIC)
#define GWENEDEG_IQ2 1
#include <immintrin.h>
// AVX2 + F16C kernels for all i-quants (Q2_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS,
// IQ3_XXS_R, IQ3_S_R, IQ4_NL, Q2_0): 16-row blocks processed as two 8-row halves (h = 0, 1).
// Integer dot products are exact (int32_t) for all int8_t activations [-128..127]:
//   - small bias (u <= 30: Q2_K, Q2_0, IQ1_S, IQ1_M, IQ3_S, IQ3_S_R): 4 steps summed in int16_t (max 30,720 < 32,767)
//     before one vpmaddwd per 16 values
//   - medium bias (u <= 124: IQ2_*, IQ3_XXS, IQ3_XXS_R): 1 step in int16_t (max 31,744 < 32,767), widened each step
//   - IQ4_XS / IQ4_NL (signed s8 codes in [-127..113]): s16 x s16 vpmaddwd directly (no bias, no saturation)
// KQ_EXACT / RQ_FP_EXACT keeps every fp32 fold unfused and in-order, bit-identical to iq_dot / iqf_dot / iq64_dot.

#ifndef IQ2_NC
#define IQ2_NC 8
#endif
#ifndef IQ2_NCW
#define IQ2_NCW 32
#endif

static inline __m256i iq2_bc4(const int8_t *p) {
    int32_t v;
    memcpy(&v, p, 4);
    return _mm256_set1_epi32(v);
}

static inline __m256i iq2_bc4_s16(const int8_t *p) {
    int32_t v;
    memcpy(&v, p, 4);
    return _mm256_broadcastq_epi64(_mm_cvtepi8_epi16(_mm_cvtsi32_si128(v)));
}

static inline int32_t iq2_xsum16(const int8_t *x) {
    __m128i v = _mm_xor_si128(_mm_loadu_si128((const __m128i *)x), _mm_set1_epi8((char)0x80));
    __m128i sad = _mm_sad_epu8(v, _mm_setzero_si128());
    return _mm_cvtsi128_si32(_mm_add_epi64(sad, _mm_unpackhi_epi64(sad, sad))) - 2048;
}

static inline __m256i iq2_s21(__m256i n) { return _mm256_or_si256(_mm256_slli_epi32(n, 1), _mm256_set1_epi32(1)); }

static inline __m256i iq2_sgn(__m256i m, const uint8_t *sp, __m256i B) {
    uint32_t sm;
    memcpy(&sm, sp, 4);
    const __m256i shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bits = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, (char)128, 1, 2, 4, 8, 16, 32, 64, (char)128,
        1, 2, 4, 8, 16, 32, 64, (char)128, 1, 2, 4, 8, 16, 32, 64, (char)128);
    __m256i v = _mm256_shuffle_epi8(_mm256_set1_epi32((int)sm), shuf);
    __m256i neg = _mm256_cmpeq_epi8(_mm256_and_si256(v, bits), bits);
    __m256i sv = _mm256_sub_epi8(_mm256_xor_si256(m, neg), neg);
    return _mm256_add_epi8(sv, B);
}

static inline void iq2_g64_scalar(const uint64_t *grid, const uint8_t *gp_h, const uint8_t *hi_h, int l,
                                  __m256i *m0, __m256i *m1) {
    // 8 L1-resident scalar loads instead of microcoded vpgatherdq (much faster on Zen 2)
    uint64_t g[8];
    if (hi_h) {
        for (int r = 0; r < 8; r++)
            g[r] = grid[gp_h[4 * r + l] | ((unsigned)(hi_h[r] >> (2 * l) & 3) << 8)];
    } else {
        for (int r = 0; r < 8; r++)
            g[r] = grid[gp_h[4 * r + l]];
    }
    *m0 = _mm256_setr_epi32((int)g[0], (int)g[1], (int)g[2], (int)g[3], (int)g[4], (int)g[5], (int)g[6], (int)g[7]);
    *m1 = _mm256_setr_epi32((int)(g[0] >> 32), (int)(g[1] >> 32), (int)(g[2] >> 32), (int)(g[3] >> 32),
                            (int)(g[4] >> 32), (int)(g[5] >> 32), (int)(g[6] >> 32), (int)(g[7] >> 32));
}

static inline __attribute__((always_inline)) void iq2_group(const int type, const uint8_t *o, int g, int h,
                                                            __m256i w[8], __m256i *S0, __m256i *S1,
                                                            __m256i *M0, __m256i *M1) {
    const __m256i B = _mm256_set1_epi8((char)iq_bias(type));
    const __m256i n15 = _mm256_set1_epi32(15), ff = _mm256_set1_epi32(255), ones32 = _mm256_set1_epi32(1);
    switch (type) {
    case GGML_Q2_K: {
        const uint8_t *gp = o + 320 + 128 * g;
        __m256i s0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(o + 64 + 32 * g + 8 * h)));
        __m256i s1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(o + 80 + 32 * g + 8 * h)));
        *S0 = _mm256_and_si256(s0, n15);
        *S1 = _mm256_and_si256(s1, n15);
        *M0 = _mm256_srli_epi32(s0, 4);
        *M1 = _mm256_srli_epi32(s1, 4);
        const __m256i m3 = _mm256_set1_epi8(3);
        for (int p = 0; p < 2; p++) {
            __m256i q = _mm256_loadu_si256((const __m256i *)(gp + 64 * p + 32 * h));
            w[4 * p] = _mm256_and_si256(q, m3);
            w[4 * p + 1] = _mm256_and_si256(_mm256_srli_epi16(q, 2), m3);
            w[4 * p + 2] = _mm256_and_si256(_mm256_srli_epi16(q, 4), m3);
            w[4 * p + 3] = _mm256_and_si256(_mm256_srli_epi16(q, 6), m3);
        }
        break;
    }
    case GGML_IQ2_XXS: {
        const uint8_t *gp = o + 96 + 128 * g;
        *S0 = *S1 = iq2_s21(_mm256_and_si256(_mm256_srli_epi32(_mm256_loadu_si256((const __m256i *)(o + 32 + 32 * h)), 4 * g), n15));
        for (int l = 0; l < 4; l++) {
            __m256i m0, m1;
            iq2_g64_scalar(iq2xxs_grid, gp + 32 * h, NULL, l, &m0, &m1);
            w[2 * l] = iq2_sgn(m0, gp + 64 + 16 * l + 4 * h, B);
            w[2 * l + 1] = iq2_sgn(m1, gp + 72 + 16 * l + 4 * h, B);
        }
        break;
    }
    case GGML_IQ2_XS: case GGML_IQ2_S: {
        const uint8_t *gp = o + 160 + 144 * g;
        const uint64_t *grid = type == GGML_IQ2_XS ? iq2xs_grid : iq2s_grid;
        __m256i sc = _mm256_srli_epi32(_mm256_loadu_si256((const __m256i *)(o + 32 + 64 * (g / 4) + 32 * h)), 8 * (g % 4));
        *S0 = iq2_s21(_mm256_and_si256(sc, n15));
        *S1 = iq2_s21(_mm256_and_si256(_mm256_srli_epi32(sc, 4), n15));
        for (int l = 0; l < 4; l++) {
            __m256i m0, m1;
            iq2_g64_scalar(grid, gp + 32 * h, gp + 64 + 8 * h, l, &m0, &m1);
            w[2 * l] = iq2_sgn(m0, gp + 80 + 16 * l + 4 * h, B);
            w[2 * l + 1] = iq2_sgn(m1, gp + 88 + 16 * l + 4 * h, B);
        }
        break;
    }
    case GGML_IQ3_XXS: {
        const uint8_t *gp = o + 96 + 192 * g;
        *S0 = *S1 = iq2_s21(_mm256_and_si256(_mm256_srli_epi32(_mm256_loadu_si256((const __m256i *)(o + 32 + 32 * h)), 4 * g), n15));
        for (int t = 0; t < 8; t++) {
            const uint8_t *p = gp + 64 * (t >> 2) + 32 * h + (t & 3);
            __m256i m = _mm256_setr_epi32((int)iq3xxs_grid[p[0]], (int)iq3xxs_grid[p[4]], (int)iq3xxs_grid[p[8]], (int)iq3xxs_grid[p[12]],
                                          (int)iq3xxs_grid[p[16]], (int)iq3xxs_grid[p[20]], (int)iq3xxs_grid[p[24]], (int)iq3xxs_grid[p[28]]);
            w[t] = iq2_sgn(m, gp + 128 + 8 * t + 4 * h, B);
        }
        break;
    }
    case GGML_IQ3_S: {
        const uint8_t *gp = o + 96 + 208 * g;
        *S0 = *S1 = iq2_s21(_mm256_and_si256(_mm256_srli_epi32(_mm256_loadu_si256((const __m256i *)(o + 32 + 32 * h)), 4 * g), n15));
        const uint8_t *hi = gp + 128 + 8 * h;
        for (int t = 0; t < 8; t++) {
            const uint8_t *p = gp + 64 * (t >> 2) + 32 * h + (t & 3);
            __m256i m = _mm256_setr_epi32(
                (int)iq3s_grid[p[0]  | ((unsigned)(hi[0] >> t & 1) << 8)], (int)iq3s_grid[p[4]  | ((unsigned)(hi[1] >> t & 1) << 8)],
                (int)iq3s_grid[p[8]  | ((unsigned)(hi[2] >> t & 1) << 8)], (int)iq3s_grid[p[12] | ((unsigned)(hi[3] >> t & 1) << 8)],
                (int)iq3s_grid[p[16] | ((unsigned)(hi[4] >> t & 1) << 8)], (int)iq3s_grid[p[20] | ((unsigned)(hi[5] >> t & 1) << 8)],
                (int)iq3s_grid[p[24] | ((unsigned)(hi[6] >> t & 1) << 8)], (int)iq3s_grid[p[28] | ((unsigned)(hi[7] >> t & 1) << 8)]);
            w[t] = iq2_sgn(m, gp + 144 + 8 * t + 4 * h, B);
        }
        break;
    }
    case GGML_IQ1_S: case GGML_IQ1_M: {
        int m = type == GGML_IQ1_M;
        const uint8_t *gp = o + (m ? 160 + 136 * g : 112 + 128 * g);
        const __m256i m7 = _mm256_set1_epi32(7), m3 = _mm256_set1_epi8(3);
        const __m256i lut = _mm256_set1_epi32(0x00110901);
        const __m256i pos = _mm256_set1_epi32(0x01010101);
        if (m) {
            __m256i sc = _mm256_srli_epi32(_mm256_loadu_si256((const __m256i *)(o + 32 + 64 * (g / 4) + 32 * h)), 8 * (g % 4));
            *S0 = iq2_s21(_mm256_and_si256(sc, m7));
            *S1 = iq2_s21(_mm256_and_si256(_mm256_srli_epi32(sc, 4), m7));
        } else
            *S0 = *S1 = iq2_s21(_mm256_and_si256(_mm256_srli_epi32(_mm256_loadu_si256((const __m256i *)(o + 32 + 32 * h)), 4 * g), m7));
        __m256i c[2] = { _mm256_loadu_si256((const __m256i *)(gp + 32 * h)),
                         _mm256_loadu_si256((const __m256i *)(gp + 64 + 32 * h)) };
        __m256i dm_v = m ? _mm256_srlv_epi32(_mm256_set1_epi32((int)iq_u32(gp + 128 + 4 * h)),
                                             _mm256_set_epi32(28, 24, 20, 16, 12, 8, 4, 0))
                         : _mm256_srlv_epi32(_mm256_set1_epi32(o[96 + 2 * g + h]),
                                             _mm256_set_epi32(7, 6, 5, 4, 3, 2, 1, 0));
        __m256i dv_s = _mm256_or_si256(_mm256_cmpeq_epi32(_mm256_and_si256(dm_v, ones32), ones32), pos);
        for (int l = 0; l < 4; l++) {
            __m256i dv = m ? _mm256_or_si256(_mm256_cmpeq_epi32(_mm256_and_si256(_mm256_srli_epi32(dm_v, l), ones32), ones32), pos)
                           : dv_s;
            for (int p = 0; p < 2; p++) {
                __m256i x = _mm256_and_si256(_mm256_srli_epi32(c[p], 8 * l), ff);
                x = _mm256_or_si256(_mm256_or_si256(x, _mm256_slli_epi32(x, 6)),
                                    _mm256_or_si256(_mm256_slli_epi32(x, 12), _mm256_slli_epi32(x, 18)));
                w[2 * l + p] = _mm256_add_epi8(_mm256_shuffle_epi8(lut, _mm256_and_si256(x, m3)), dv);
            }
        }
        break;
    }
    case GGML_IQ3_XXS_R: case GGML_IQ3_S_R: {
        // IQ3_XXS_R values are all even (+-{4,12,20,28,36,44,52,62}), so store (62 +- |v|)/2 in [0..62]:
        // 2 steps fit in int16_t (2 * 62 * 128 * 2 = 31,744 < 32,767), halving vpmaddwd, then << 1.
        static const uint8_t lut[2][16] = {
            { 33, 37, 41, 45, 49, 53, 57, 62, 29, 25, 21, 17, 13, 9, 5, 0 },
            { 16, 18, 20, 22, 24, 26, 28, 30, 14, 12, 10, 8, 6, 4, 2, 0 } };
        const uint8_t *gp = o + 96 + 256 * g;
        *S0 = *S1 = iq2_s21(_mm256_and_si256(_mm256_srli_epi32(_mm256_loadu_si256((const __m256i *)(o + 32 + 32 * h)), 4 * g), n15));
        const __m256i tab = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)lut[type == GGML_IQ3_S_R]));
        const __m256i m4 = _mm256_set1_epi8(15);
        for (int c = 0; c < 4; c++) {
            __m256i q = _mm256_loadu_si256((const __m256i *)(gp + 64 * c + 32 * h));
            w[2 * c] = _mm256_shuffle_epi8(tab, _mm256_and_si256(q, m4));
            w[2 * c + 1] = _mm256_shuffle_epi8(tab, _mm256_and_si256(_mm256_srli_epi16(q, 4), m4));
        }
        break;
    }
    case GGML_IQ4_XS: {
        // signed kvalues_iq4nl directly (no bias; dotted via vpmaddwd)
        const uint8_t *gp = o + 192 + 256 * g;
        *S0 = *S1 = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(o + 32 + 16 * g + 8 * h)));
        const __m256i tab = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)kvalues_iq4nl));
        const __m256i m4 = _mm256_set1_epi8(15);
        for (int c = 0; c < 4; c++) {
            __m256i q = _mm256_loadu_si256((const __m256i *)(gp + 64 * c + 32 * h));
            w[2 * c] = _mm256_shuffle_epi8(tab, _mm256_and_si256(q, m4));
            w[2 * c + 1] = _mm256_shuffle_epi8(tab, _mm256_and_si256(_mm256_srli_epi16(q, 4), m4));
        }
        break;
    }
    }
}

static inline __attribute__((always_inline)) __m256i iq2_dot16_u4(const __m256i w[4], const int8_t *x, int32_t bias) {
    // exact int32 dot of 16 values when u in [0..30] (4 steps summed in int16_t <= 30,720 < 32,767)
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i s = _mm256_maddubs_epi16(w[0], iq2_bc4(x));
    s = _mm256_add_epi16(s, _mm256_maddubs_epi16(w[1], iq2_bc4(x + 4)));
    s = _mm256_add_epi16(s, _mm256_maddubs_epi16(w[2], iq2_bc4(x + 8)));
    s = _mm256_add_epi16(s, _mm256_maddubs_epi16(w[3], iq2_bc4(x + 12)));
    return _mm256_sub_epi32(_mm256_madd_epi16(s, ones16), _mm256_set1_epi32(bias));
}

static inline __attribute__((always_inline)) __m256i iq2_dot16_u1(const __m256i w[4], const int8_t *x, int32_t bias) {
    // exact int32 dot of 16 values when u in [0..124] (1 step in int16_t <= 31,744 < 32,767)
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i s = _mm256_madd_epi16(_mm256_maddubs_epi16(w[0], iq2_bc4(x)), ones16);
    s = _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_maddubs_epi16(w[1], iq2_bc4(x + 4)), ones16));
    s = _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_maddubs_epi16(w[2], iq2_bc4(x + 8)), ones16));
    s = _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_maddubs_epi16(w[3], iq2_bc4(x + 12)), ones16));
    return _mm256_sub_epi32(s, _mm256_set1_epi32(bias));
}

static inline __attribute__((always_inline)) void iq2_widen_s8(const __m256i w[8], __m256i wlo[8], __m256i whi[8]) {
    for (int t = 0; t < 8; t++) {
        wlo[t] = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w[t]));
        whi[t] = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(w[t], 1));
    }
}

static inline __attribute__((always_inline)) __m256i iq2_dot32_s16(const __m256i wlo[8], const __m256i whi[8], const int8_t *x) {
    __m256i alo = _mm256_setzero_si256(), ahi = _mm256_setzero_si256();
    for (int t = 0; t < 8; t++) {
        __m256i x16 = iq2_bc4_s16(x + 4 * t);
        alo = _mm256_add_epi32(alo, _mm256_madd_epi16(wlo[t], x16));
        ahi = _mm256_add_epi32(ahi, _mm256_madd_epi16(whi[t], x16));
    }
    return _mm256_permute4x64_epi64(_mm256_hadd_epi32(alo, ahi), 0xD8);
}

static inline __attribute__((always_inline)) void iq2_dot32_s16_x2(const __m256i wlo[8], const __m256i whi[8],
                                                                   const int8_t *x0, const int8_t *x1,
                                                                   __m256i *r0, __m256i *r1) {
    __m256i al0 = _mm256_setzero_si256(), ah0 = _mm256_setzero_si256();
    __m256i al1 = _mm256_setzero_si256(), ah1 = _mm256_setzero_si256();
    for (int t = 0; t < 8; t++) {
        __m256i xl = wlo[t], xh = whi[t];
        __m256i b0 = iq2_bc4_s16(x0 + 4 * t), b1 = iq2_bc4_s16(x1 + 4 * t);
        al0 = _mm256_add_epi32(al0, _mm256_madd_epi16(xl, b0));
        ah0 = _mm256_add_epi32(ah0, _mm256_madd_epi16(xh, b0));
        al1 = _mm256_add_epi32(al1, _mm256_madd_epi16(xl, b1));
        ah1 = _mm256_add_epi32(ah1, _mm256_madd_epi16(xh, b1));
    }
    *r0 = _mm256_permute4x64_epi64(_mm256_hadd_epi32(al0, ah0), 0xD8);
    *r1 = _mm256_permute4x64_epi64(_mm256_hadd_epi32(al1, ah1), 0xD8);
}

static inline __attribute__((always_inline)) void iq2_dot16_u4_x4(const __m256i w[4], const int8_t *x0, const int8_t *x1,
                                                                  const int8_t *x2, const int8_t *x3,
                                                                  int32_t b0, int32_t b1, int32_t b2, int32_t b3,
                                                                  __m256i out[4]) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i s0 = _mm256_maddubs_epi16(w[0], iq2_bc4(x0));
    __m256i s1 = _mm256_maddubs_epi16(w[0], iq2_bc4(x1));
    __m256i s2 = _mm256_maddubs_epi16(w[0], iq2_bc4(x2));
    __m256i s3 = _mm256_maddubs_epi16(w[0], iq2_bc4(x3));
    for (int t = 1; t < 4; t++) {
        __m256i wt = w[t];
        s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(wt, iq2_bc4(x0 + 4 * t)));
        s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(wt, iq2_bc4(x1 + 4 * t)));
        s2 = _mm256_add_epi16(s2, _mm256_maddubs_epi16(wt, iq2_bc4(x2 + 4 * t)));
        s3 = _mm256_add_epi16(s3, _mm256_maddubs_epi16(wt, iq2_bc4(x3 + 4 * t)));
    }
    out[0] = _mm256_sub_epi32(_mm256_madd_epi16(s0, ones16), _mm256_set1_epi32(b0));
    out[1] = _mm256_sub_epi32(_mm256_madd_epi16(s1, ones16), _mm256_set1_epi32(b1));
    out[2] = _mm256_sub_epi32(_mm256_madd_epi16(s2, ones16), _mm256_set1_epi32(b2));
    out[3] = _mm256_sub_epi32(_mm256_madd_epi16(s3, ones16), _mm256_set1_epi32(b3));
}

static inline __attribute__((always_inline)) void iq2_dot16_u1_x4(const __m256i w[4], const int8_t *x0, const int8_t *x1,
                                                                  const int8_t *x2, const int8_t *x3,
                                                                  int32_t b0, int32_t b1, int32_t b2, int32_t b3,
                                                                  __m256i out[4]) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(w[0], iq2_bc4(x0)), ones16);
    __m256i s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(w[0], iq2_bc4(x1)), ones16);
    __m256i s2 = _mm256_madd_epi16(_mm256_maddubs_epi16(w[0], iq2_bc4(x2)), ones16);
    __m256i s3 = _mm256_madd_epi16(_mm256_maddubs_epi16(w[0], iq2_bc4(x3)), ones16);
    for (int t = 1; t < 4; t++) {
        __m256i wt = w[t];
        s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(_mm256_maddubs_epi16(wt, iq2_bc4(x0 + 4 * t)), ones16));
        s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(_mm256_maddubs_epi16(wt, iq2_bc4(x1 + 4 * t)), ones16));
        s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(_mm256_maddubs_epi16(wt, iq2_bc4(x2 + 4 * t)), ones16));
        s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(_mm256_maddubs_epi16(wt, iq2_bc4(x3 + 4 * t)), ones16));
    }
    out[0] = _mm256_sub_epi32(s0, _mm256_set1_epi32(b0));
    out[1] = _mm256_sub_epi32(s1, _mm256_set1_epi32(b1));
    out[2] = _mm256_sub_epi32(s2, _mm256_set1_epi32(b2));
    out[3] = _mm256_sub_epi32(s3, _mm256_set1_epi32(b3));
}

static inline __attribute__((always_inline)) void iq2_dot32_s8_fast_x4(const __m256i w[8], const __m256i wa[8],
                                                                       const int8_t *x0, const int8_t *x1,
                                                                       const int8_t *x2, const int8_t *x3,
                                                                       __m256i out[4]) {
    // exact int32 dot for IQ4_XS / IQ4_NL when all x in [-127..127]: |v| <= 127 so |v|*127*2 = 32,258 < 32,767 (no sat)
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
    for (int t = 0; t < 8; t++) {
        __m256i wt = w[t], wat = wa[t];
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(wat, _mm256_sign_epi8(iq2_bc4(x0 + 4 * t), wt)), ones16));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(wat, _mm256_sign_epi8(iq2_bc4(x1 + 4 * t), wt)), ones16));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(wat, _mm256_sign_epi8(iq2_bc4(x2 + 4 * t), wt)), ones16));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(wat, _mm256_sign_epi8(iq2_bc4(x3 + 4 * t), wt)), ones16));
    }
    out[0] = a0; out[1] = a1; out[2] = a2; out[3] = a3;
}

static inline __attribute__((always_inline)) __m256i iq2_dot32_s8_fast(const __m256i w[8], const __m256i wa[8], const int8_t *x) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i a = _mm256_setzero_si256();
    for (int t = 0; t < 8; t++)
        a = _mm256_add_epi32(a, _mm256_madd_epi16(_mm256_maddubs_epi16(wa[t], _mm256_sign_epi8(iq2_bc4(x + 4 * t), w[t])), ones16));
    return a;
}

static inline __attribute__((always_inline)) int iq2_pack_act(const int8_t *xq, size_t ldx, int g, int nc,
                                                              int8_t xp[][32], int32_t *X0, int32_t *X1, int need_xsum) {
    // copy nc x 32B activations into contiguous L1-resident xp[nc][32] while computing X0/X1 and checking for -128
    int has_m128 = 0;
    const __m256i m128 = _mm256_set1_epi8((char)-128);
    for (int c = 0; c < nc; c++) {
        const int8_t *src = xq + (size_t)c * ldx + 32 * g;
        __m256i v = _mm256_loadu_si256((const __m256i *)src);
        _mm256_storeu_si256((__m256i *)xp[c], v);
        if (need_xsum) {
            __m256i u = _mm256_xor_si256(v, m128);
            __m256i sad = _mm256_sad_epu8(u, _mm256_setzero_si256());
            __m128i lo = _mm256_castsi256_si128(sad), hi = _mm256_extracti128_si256(sad, 1);
            X0[c] = _mm_cvtsi128_si32(_mm_add_epi64(lo, _mm_unpackhi_epi64(lo, lo))) - 2048;
            X1[c] = _mm_cvtsi128_si32(_mm_add_epi64(hi, _mm_unpackhi_epi64(hi, hi))) - 2048;
        } else {
            has_m128 |= _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, m128));
        }
    }
    return has_m128;
}

static inline __attribute__((always_inline)) __m256i iq2_dot16_u2(const __m256i w[4], const int8_t *x, int32_t bias) {
    // exact int32 dot of 16 values when u in [0..62] (2 steps in int16_t <= 31,744 < 32,767)
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i s0 = _mm256_add_epi16(_mm256_maddubs_epi16(w[0], iq2_bc4(x)),
                                  _mm256_maddubs_epi16(w[1], iq2_bc4(x + 4)));
    __m256i s1 = _mm256_add_epi16(_mm256_maddubs_epi16(w[2], iq2_bc4(x + 8)),
                                  _mm256_maddubs_epi16(w[3], iq2_bc4(x + 12)));
    return _mm256_sub_epi32(_mm256_add_epi32(_mm256_madd_epi16(s0, ones16), _mm256_madd_epi16(s1, ones16)),
                            _mm256_set1_epi32(bias));
}

static inline __attribute__((always_inline)) void iq2_dot16_u2_x4(const __m256i w[4], const int8_t *x0, const int8_t *x1,
                                                                  const int8_t *x2, const int8_t *x3,
                                                                  int32_t b0, int32_t b1, int32_t b2, int32_t b3,
                                                                  __m256i out[4]) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i a0 = _mm256_add_epi16(_mm256_maddubs_epi16(w[0], iq2_bc4(x0)), _mm256_maddubs_epi16(w[1], iq2_bc4(x0 + 4)));
    __m256i a1 = _mm256_add_epi16(_mm256_maddubs_epi16(w[0], iq2_bc4(x1)), _mm256_maddubs_epi16(w[1], iq2_bc4(x1 + 4)));
    __m256i a2 = _mm256_add_epi16(_mm256_maddubs_epi16(w[0], iq2_bc4(x2)), _mm256_maddubs_epi16(w[1], iq2_bc4(x2 + 4)));
    __m256i a3 = _mm256_add_epi16(_mm256_maddubs_epi16(w[0], iq2_bc4(x3)), _mm256_maddubs_epi16(w[1], iq2_bc4(x3 + 4)));
    __m256i c0 = _mm256_add_epi16(_mm256_maddubs_epi16(w[2], iq2_bc4(x0 + 8)), _mm256_maddubs_epi16(w[3], iq2_bc4(x0 + 12)));
    __m256i c1 = _mm256_add_epi16(_mm256_maddubs_epi16(w[2], iq2_bc4(x1 + 8)), _mm256_maddubs_epi16(w[3], iq2_bc4(x1 + 12)));
    __m256i c2 = _mm256_add_epi16(_mm256_maddubs_epi16(w[2], iq2_bc4(x2 + 8)), _mm256_maddubs_epi16(w[3], iq2_bc4(x2 + 12)));
    __m256i c3 = _mm256_add_epi16(_mm256_maddubs_epi16(w[2], iq2_bc4(x3 + 8)), _mm256_maddubs_epi16(w[3], iq2_bc4(x3 + 12)));
    out[0] = _mm256_sub_epi32(_mm256_add_epi32(_mm256_madd_epi16(a0, ones16), _mm256_madd_epi16(c0, ones16)), _mm256_set1_epi32(b0));
    out[1] = _mm256_sub_epi32(_mm256_add_epi32(_mm256_madd_epi16(a1, ones16), _mm256_madd_epi16(c1, ones16)), _mm256_set1_epi32(b1));
    out[2] = _mm256_sub_epi32(_mm256_add_epi32(_mm256_madd_epi16(a2, ones16), _mm256_madd_epi16(c2, ones16)), _mm256_set1_epi32(b2));
    out[3] = _mm256_sub_epi32(_mm256_add_epi32(_mm256_madd_epi16(a3, ones16), _mm256_madd_epi16(c3, ones16)), _mm256_set1_epi32(b3));
}

static inline __attribute__((always_inline)) __m256i iq2_group_I(const int type, const __m256i w[8], const __m256i wa[8],
                                                                 const __m256i wlo[8], const __m256i whi[8], int has_m128,
                                                                 __m256i S0, __m256i S1,
                                                                 const int8_t *x, int32_t X0, int32_t X1) {
    if (type == GGML_IQ4_XS)
        return _mm256_mullo_epi32(S0, has_m128 ? iq2_dot32_s16(wlo, whi, x) : iq2_dot32_s8_fast(w, wa, x));
    if (type == GGML_IQ3_XXS_R) {
        __m256i T = _mm256_add_epi32(iq2_dot16_u2(w, x, 31 * X0), iq2_dot16_u2(w + 4, x + 16, 31 * X1));
        return _mm256_mullo_epi32(S0, _mm256_slli_epi32(T, 1));
    }
    const int Bi = iq_bias(type);
    const int small = type == GGML_Q2_K || type == GGML_IQ1_S || type == GGML_IQ1_M || type == GGML_IQ3_S || type == GGML_IQ3_S_R;
    const int per32 = type == GGML_IQ2_XXS || type == GGML_IQ3_XXS || type == GGML_IQ3_S || type == GGML_IQ1_S ||
                      type == GGML_IQ3_XXS_R || type == GGML_IQ3_S_R;
    __m256i T0 = small ? iq2_dot16_u4(w, x, Bi * X0) : iq2_dot16_u1(w, x, Bi * X0);
    __m256i T1 = small ? iq2_dot16_u4(w + 4, x + 16, Bi * X1) : iq2_dot16_u1(w + 4, x + 16, Bi * X1);
    return per32 ? _mm256_mullo_epi32(S0, _mm256_add_epi32(T0, T1))
                 : _mm256_add_epi32(_mm256_mullo_epi32(S0, T0), _mm256_mullo_epi32(S1, T1));
}

static inline __attribute__((always_inline)) void iq2_group_I4(const int type, const __m256i w[8], const __m256i wa[8],
                                                               const __m256i wlo[8], const __m256i whi[8], int has_m128,
                                                               __m256i S0, __m256i S1,
                                                               const int8_t *x0, const int8_t *x1, const int8_t *x2,
                                                               const int8_t *x3, const int32_t X0[4], const int32_t X1[4],
                                                               __m256i Iout[4]) {
    if (type == GGML_IQ4_XS) {
        if (!has_m128) {
            __m256i r[4];
            iq2_dot32_s8_fast_x4(w, wa, x0, x1, x2, x3, r);
            for (int i = 0; i < 4; i++) Iout[i] = _mm256_mullo_epi32(S0, r[i]);
            return;
        }
        __m256i r0, r1, r2, r3;
        iq2_dot32_s16_x2(wlo, whi, x0, x1, &r0, &r1);
        iq2_dot32_s16_x2(wlo, whi, x2, x3, &r2, &r3);
        Iout[0] = _mm256_mullo_epi32(S0, r0);
        Iout[1] = _mm256_mullo_epi32(S0, r1);
        Iout[2] = _mm256_mullo_epi32(S0, r2);
        Iout[3] = _mm256_mullo_epi32(S0, r3);
        return;
    }
    if (type == GGML_IQ3_XXS_R) {
        __m256i T0[4], T1[4];
        iq2_dot16_u2_x4(w, x0, x1, x2, x3, 31 * X0[0], 31 * X0[1], 31 * X0[2], 31 * X0[3], T0);
        iq2_dot16_u2_x4(w + 4, x0 + 16, x1 + 16, x2 + 16, x3 + 16, 31 * X1[0], 31 * X1[1], 31 * X1[2], 31 * X1[3], T1);
        for (int i = 0; i < 4; i++)
            Iout[i] = _mm256_mullo_epi32(S0, _mm256_slli_epi32(_mm256_add_epi32(T0[i], T1[i]), 1));
        return;
    }
    const int Bi = iq_bias(type);
    const int small = type == GGML_Q2_K || type == GGML_IQ1_S || type == GGML_IQ1_M || type == GGML_IQ3_S || type == GGML_IQ3_S_R;
    const int per32 = type == GGML_IQ2_XXS || type == GGML_IQ3_XXS || type == GGML_IQ3_S || type == GGML_IQ1_S ||
                      type == GGML_IQ3_XXS_R || type == GGML_IQ3_S_R;
    __m256i T0[4], T1[4];
    if (small) {
        iq2_dot16_u4_x4(w, x0, x1, x2, x3, Bi * X0[0], Bi * X0[1], Bi * X0[2], Bi * X0[3], T0);
        iq2_dot16_u4_x4(w + 4, x0 + 16, x1 + 16, x2 + 16, x3 + 16, Bi * X1[0], Bi * X1[1], Bi * X1[2], Bi * X1[3], T1);
    } else {
        iq2_dot16_u1_x4(w, x0, x1, x2, x3, Bi * X0[0], Bi * X0[1], Bi * X0[2], Bi * X0[3], T0);
        iq2_dot16_u1_x4(w + 4, x0 + 16, x1 + 16, x2 + 16, x3 + 16, Bi * X1[0], Bi * X1[1], Bi * X1[2], Bi * X1[3], T1);
    }
    for (int i = 0; i < 4; i++)
        Iout[i] = per32 ? _mm256_mullo_epi32(S0, _mm256_add_epi32(T0[i], T1[i]))
                        : _mm256_add_epi32(_mm256_mullo_epi32(S0, T0[i]), _mm256_mullo_epi32(S1, T1[i]));
}

KQ_EXACT static inline __attribute__((always_inline)) void iq2_blk(const int type, const int NC, float *out, size_t ldo,
                                                                   const uint8_t *wb, int nsb, int nc, const int8_t *xq,
                                                                   size_t ldx, const float *xs, size_t ldxs) { RQ_FP_EXACT
    const int sbb = iq_sb_bytes(type), q2 = type == GGML_Q2_K;
    const float cm = iq_dmul(type);
    __m256 val[NC][2];
    for (int c = 0; c < NC; c++) {
        val[c][0] = _mm256_setzero_ps();
        val[c][1] = _mm256_setzero_ps();
    }
    for (int s = 0; s < nsb; s++) {
        const uint8_t *o = wb + (size_t)s * sbb;
        __m256 D[2] = { _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)o)),
                        _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(o + 16))) };
        if (cm != 1.0f) {
            __m256 cmv = _mm256_set1_ps(cm);
            D[0] = _mm256_mul_ps(D[0], cmv);
            D[1] = _mm256_mul_ps(D[1], cmv);
        }
        __m256 Dm[2] = { q2 ? _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(o + 32))) : _mm256_setzero_ps(),
                         q2 ? _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(o + 48))) : _mm256_setzero_ps() };
        for (int g8 = 0; g8 < 8; g8++) {
            int g = 8 * s + g8;
            int8_t xp[NC][32];
            int32_t X0[NC], X1[NC];
            int has_m128 = iq2_pack_act(xq, ldx, g, nc < NC ? nc : NC, xp, X0, X1, type != GGML_IQ4_XS);
            for (int h = 0; h < 2; h++) {
                __m256i w[8], wa[8], wlo[8], whi[8], S0, S1, M0 = _mm256_setzero_si256(), M1 = _mm256_setzero_si256();
                iq2_group(type, o, g8, h, w, &S0, &S1, &M0, &M1);
                if (type == GGML_IQ4_XS) {
                    if (has_m128) iq2_widen_s8(w, wlo, whi);
                    else for (int t = 0; t < 8; t++) wa[t] = _mm256_abs_epi8(w[t]);
                }
                int c = 0;
                if (NC >= 4) {
                    for (; c + 4 <= nc; c += 4) {
                        __m256i I[4];
                        iq2_group_I4(type, w, wa, wlo, whi, has_m128, S0, S1,
                                     xp[c + 0], xp[c + 1], xp[c + 2], xp[c + 3],
                                     X0 + c, X1 + c, I);
                        for (int j = 0; j < 4; j++) {
                            __m256 xsv = _mm256_set1_ps(xs[(c + j) * ldxs + g]);
                            __m256 a = _mm256_mul_ps(_mm256_mul_ps(D[h], xsv), _mm256_cvtepi32_ps(I[j]));
                            if (q2) {
                                __m256i Mi = _mm256_add_epi32(_mm256_mullo_epi32(M0, _mm256_set1_epi32(X0[c + j])),
                                                              _mm256_mullo_epi32(M1, _mm256_set1_epi32(X1[c + j])));
                                __m256 b = _mm256_mul_ps(_mm256_mul_ps(Dm[h], xsv), _mm256_cvtepi32_ps(Mi));
                                a = _mm256_sub_ps(a, b);
                            }
                            val[c + j][h] = _mm256_add_ps(val[c + j][h], a);
                        }
                    }
                }
                for (; c < NC && c < nc; c++) {
                    __m256i I = iq2_group_I(type, w, wa, wlo, whi, has_m128, S0, S1, xp[c], type != GGML_IQ4_XS ? X0[c] : 0,
                                            type != GGML_IQ4_XS ? X1[c] : 0);
                    __m256 xsv = _mm256_set1_ps(xs[c * ldxs + g]);
                    __m256 a = _mm256_mul_ps(_mm256_mul_ps(D[h], xsv), _mm256_cvtepi32_ps(I));
                    if (q2) {
                        __m256i Mi = _mm256_add_epi32(_mm256_mullo_epi32(M0, _mm256_set1_epi32(X0[c])),
                                                      _mm256_mullo_epi32(M1, _mm256_set1_epi32(X1[c])));
                        __m256 b = _mm256_mul_ps(_mm256_mul_ps(Dm[h], xsv), _mm256_cvtepi32_ps(Mi));
                        a = _mm256_sub_ps(a, b);
                    }
                    val[c][h] = _mm256_add_ps(val[c][h], a);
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

KQ_EXACT static inline __attribute__((always_inline)) void iq2f_blk(const int type, const int NC, float *out, size_t ldo,
                                                                    const uint8_t *wb, int nsb, int nc, const int8_t *xq,
                                                                    size_t ldx, const float *xs, size_t ldxs) { RQ_FP_EXACT
    const int sbb = iq_sb_bytes(type), q2 = type == GGML_Q2_K;
    const float cm = iq_dmul(type);
    __m256 val[NC][2];
    for (int c = 0; c < NC; c++) {
        val[c][0] = _mm256_setzero_ps();
        val[c][1] = _mm256_setzero_ps();
    }
    for (int s = 0; s < nsb; s++) {
        const uint8_t *o = wb + (size_t)s * sbb;
        __m256 D[2] = { _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)o)),
                        _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(o + 16))) };
        if (cm != 1.0f) {
            __m256 cmv = _mm256_set1_ps(cm);
            D[0] = _mm256_mul_ps(D[0], cmv);
            D[1] = _mm256_mul_ps(D[1], cmv);
        }
        __m256 Dm[2] = { q2 ? _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(o + 32))) : _mm256_setzero_ps(),
                         q2 ? _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(o + 48))) : _mm256_setzero_ps() };
        __m256i Isb[NC][2], Msb[NC][2];
        for (int c = 0; c < NC; c++) {
            Isb[c][0] = Isb[c][1] = _mm256_setzero_si256();
            if (q2) Msb[c][0] = Msb[c][1] = _mm256_setzero_si256();
        }
        for (int g8 = 0; g8 < 8; g8++) {
            int g = 8 * s + g8;
            int8_t xp[NC][32];
            int32_t X0[NC], X1[NC];
            int has_m128 = iq2_pack_act(xq, ldx, g, nc < NC ? nc : NC, xp, X0, X1, type != GGML_IQ4_XS);
            for (int h = 0; h < 2; h++) {
                __m256i w[8], wa[8], wlo[8], whi[8], S0, S1, M0 = _mm256_setzero_si256(), M1 = _mm256_setzero_si256();
                iq2_group(type, o, g8, h, w, &S0, &S1, &M0, &M1);
                if (type == GGML_IQ4_XS) {
                    if (has_m128) iq2_widen_s8(w, wlo, whi);
                    else for (int t = 0; t < 8; t++) wa[t] = _mm256_abs_epi8(w[t]);
                }
                int c = 0;
                if (NC >= 4) {
                    for (; c + 4 <= nc; c += 4) {
                        __m256i I[4];
                        iq2_group_I4(type, w, wa, wlo, whi, has_m128, S0, S1,
                                     xp[c + 0], xp[c + 1], xp[c + 2], xp[c + 3],
                                     X0 + c, X1 + c, I);
                        for (int j = 0; j < 4; j++) {
                            Isb[c + j][h] = _mm256_add_epi32(Isb[c + j][h], I[j]);
                            if (q2) {
                                __m256i Mi = _mm256_add_epi32(_mm256_mullo_epi32(M0, _mm256_set1_epi32(X0[c + j])),
                                                              _mm256_mullo_epi32(M1, _mm256_set1_epi32(X1[c + j])));
                                Msb[c + j][h] = _mm256_add_epi32(Msb[c + j][h], Mi);
                            }
                        }
                    }
                }
                for (; c < NC && c < nc; c++) {
                    __m256i I = iq2_group_I(type, w, wa, wlo, whi, has_m128, S0, S1, xp[c], type != GGML_IQ4_XS ? X0[c] : 0,
                                            type != GGML_IQ4_XS ? X1[c] : 0);
                    Isb[c][h] = _mm256_add_epi32(Isb[c][h], I);
                    if (q2) {
                        __m256i Mi = _mm256_add_epi32(_mm256_mullo_epi32(M0, _mm256_set1_epi32(X0[c])),
                                                      _mm256_mullo_epi32(M1, _mm256_set1_epi32(X1[c])));
                        Msb[c][h] = _mm256_add_epi32(Msb[c][h], Mi);
                    }
                }
            }
        }
        for (int c = 0; c < NC; c++) {
            if (c >= nc) break;
            __m256 a = _mm256_set1_ps(xs[c * ldxs + 8 * s]);
            for (int h = 0; h < 2; h++) {
                __m256 t = _mm256_mul_ps(_mm256_mul_ps(D[h], a), _mm256_cvtepi32_ps(Isb[c][h]));
                if (q2) t = _mm256_sub_ps(t, _mm256_mul_ps(_mm256_mul_ps(Dm[h], a), _mm256_cvtepi32_ps(Msb[c][h])));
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

KQ_EXACT static inline __attribute__((always_inline)) void iq2_64_blk(const int type, const int NC, float *out, size_t ldo,
                                                                      const uint8_t *wb, int nsb, int nc, const int8_t *xq,
                                                                      size_t ldx, const float *xs, size_t ldxs) { RQ_FP_EXACT
    const int sbb = iq_sb_bytes(type);
    __m256 val[NC][2];
    for (int c = 0; c < NC; c++) {
        val[c][0] = _mm256_setzero_ps();
        val[c][1] = _mm256_setzero_ps();
    }
    for (int s = 0; s < nsb; s++) {
        const uint8_t *o = wb + (size_t)s * sbb;
        for (int g2 = 0; g2 < 2; g2++) {
            int g = 2 * s + g2;
            int32_t Xg[NC];
            if (type == GGML_Q2_0) {
                for (int c = 0; c < NC; c++) {
                    if (c >= nc) break;
                    const int8_t *x = xq + c * ldx + 32 * g;
                    Xg[c] = iq2_xsum16(x) + iq2_xsum16(x + 16);
                }
            }
            for (int h = 0; h < 2; h++) {
                __m256i w[8];
                __m256 D;
                if (type == GGML_IQ4_NL) {
                    const uint8_t *gp = o + 64 + 256 * g2;
                    D = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(o + 32 * g2 + 16 * h)));
                    const __m256i tab = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)kvalues_iq4nl));
                    const __m256i m4 = _mm256_set1_epi8(15);
                    for (int c = 0; c < 4; c++) {
                        __m256i q = _mm256_loadu_si256((const __m256i *)(gp + 64 * c + 32 * h));
                        w[2 * c] = _mm256_shuffle_epi8(tab, _mm256_and_si256(q, m4));
                        w[2 * c + 1] = _mm256_shuffle_epi8(tab, _mm256_and_si256(_mm256_srli_epi16(q, 4), m4));
                    }
                } else {
                    const uint8_t *gp = o + 32 + 128 * g2;
                    D = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(o + 16 * h)));
                    const __m256i m3 = _mm256_set1_epi8(3);
                    for (int p = 0; p < 2; p++) {
                        __m256i q = _mm256_loadu_si256((const __m256i *)(gp + 64 * p + 32 * h));
                        w[4 * p] = _mm256_and_si256(q, m3);
                        w[4 * p + 1] = _mm256_and_si256(_mm256_srli_epi16(q, 2), m3);
                        w[4 * p + 2] = _mm256_and_si256(_mm256_srli_epi16(q, 4), m3);
                        w[4 * p + 3] = _mm256_and_si256(_mm256_srli_epi16(q, 6), m3);
                    }
                }
                __m256i wlo[8], whi[8];
                if (type == GGML_IQ4_NL) iq2_widen_s8(w, wlo, whi);
                int c = 0;
                if (type == GGML_IQ4_NL && NC >= 2) {
                    for (; c + 2 <= nc; c += 2) {
                        __m256i T0, T1;
                        iq2_dot32_s16_x2(wlo, whi, xq + c * ldx + 32 * g, xq + (c + 1) * ldx + 32 * g, &T0, &T1);
                        val[c][h] = _mm256_add_ps(val[c][h], _mm256_mul_ps(_mm256_mul_ps(D, _mm256_set1_ps(xs[c * ldxs + g])), _mm256_cvtepi32_ps(T0)));
                        val[c + 1][h] = _mm256_add_ps(val[c + 1][h], _mm256_mul_ps(_mm256_mul_ps(D, _mm256_set1_ps(xs[(c + 1) * ldxs + g])), _mm256_cvtepi32_ps(T1)));
                    }
                }
                for (; c < NC && c < nc; c++) {
                    const int8_t *x = xq + c * ldx + 32 * g;
                    __m256i T;
                    if (type == GGML_IQ4_NL) {
                        T = iq2_dot32_s16(wlo, whi, x);
                    } else {
                        const __m256i ones16 = _mm256_set1_epi16(1);
                        __m256i s0 = _mm256_maddubs_epi16(w[0], iq2_bc4(x));
                        s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(w[1], iq2_bc4(x + 4)));
                        s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(w[2], iq2_bc4(x + 8)));
                        s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(w[3], iq2_bc4(x + 12)));
                        __m256i s1 = _mm256_maddubs_epi16(w[4], iq2_bc4(x + 16));
                        s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(w[5], iq2_bc4(x + 20)));
                        s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(w[6], iq2_bc4(x + 24)));
                        s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(w[7], iq2_bc4(x + 28)));
                        T = _mm256_sub_epi32(_mm256_add_epi32(_mm256_madd_epi16(s0, ones16), _mm256_madd_epi16(s1, ones16)),
                                             _mm256_set1_epi32(Xg[c]));
                    }
                    __m256 dx = _mm256_mul_ps(D, _mm256_set1_ps(xs[c * ldxs + g]));
                    val[c][h] = _mm256_add_ps(val[c][h], _mm256_mul_ps(dx, _mm256_cvtepi32_ps(T)));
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

#define IQ2_ARGS float *out, size_t ldo, const uint8_t *wb, int nsb, int nc, const int8_t *xq, size_t ldx, const float *xs, \
                 size_t ldxs
#define IQ2_INST(NAME, FN, TYPE) \
    KQ_EXACT static void NAME##_1(IQ2_ARGS) { FN(TYPE, 1, out, ldo, wb, nsb, nc, xq, ldx, xs, ldxs); } \
    KQ_EXACT static void NAME##_8(IQ2_ARGS) { FN(TYPE, IQ2_NC, out, ldo, wb, nsb, nc, xq, ldx, xs, ldxs); } \
    KQ_EXACT static void NAME##_w(IQ2_ARGS) { FN(TYPE, IQ2_NCW, out, ldo, wb, nsb, nc, xq, ldx, xs, ldxs); }
IQ2_INST(iq2_q2k, iq2_blk, GGML_Q2_K)
IQ2_INST(iq2_i2xxs, iq2_blk, GGML_IQ2_XXS)
IQ2_INST(iq2_i2xs, iq2_blk, GGML_IQ2_XS)
IQ2_INST(iq2_i2s, iq2_blk, GGML_IQ2_S)
IQ2_INST(iq2_i3xxs, iq2_blk, GGML_IQ3_XXS)
IQ2_INST(iq2_i3s, iq2_blk, GGML_IQ3_S)
IQ2_INST(iq2_i1s, iq2_blk, GGML_IQ1_S)
IQ2_INST(iq2_i1m, iq2_blk, GGML_IQ1_M)
IQ2_INST(iq2_i4xs, iq2_blk, GGML_IQ4_XS)
IQ2_INST(iq2_i3xxsr, iq2_blk, GGML_IQ3_XXS_R)
IQ2_INST(iq2_i3sr, iq2_blk, GGML_IQ3_S_R)
IQ2_INST(iq2f_q2k, iq2f_blk, GGML_Q2_K)
IQ2_INST(iq2f_i2xxs, iq2f_blk, GGML_IQ2_XXS)
IQ2_INST(iq2f_i2xs, iq2f_blk, GGML_IQ2_XS)
IQ2_INST(iq2f_i2s, iq2f_blk, GGML_IQ2_S)
IQ2_INST(iq2f_i3xxs, iq2f_blk, GGML_IQ3_XXS)
IQ2_INST(iq2f_i3s, iq2f_blk, GGML_IQ3_S)
IQ2_INST(iq2f_i1s, iq2f_blk, GGML_IQ1_S)
IQ2_INST(iq2f_i1m, iq2f_blk, GGML_IQ1_M)
IQ2_INST(iq2f_i4xs, iq2f_blk, GGML_IQ4_XS)
IQ2_INST(iq2f_i3xxsr, iq2f_blk, GGML_IQ3_XXS_R)
IQ2_INST(iq2f_i3sr, iq2f_blk, GGML_IQ3_S_R)
IQ2_INST(iq2_i4nl, iq2_64_blk, GGML_IQ4_NL)
IQ2_INST(iq2_q20, iq2_64_blk, GGML_Q2_0)
typedef void (*Iq2Fn)(IQ2_ARGS);

static inline void iq2_fns(int type, Iq2Fn *f1, Iq2Fn *f8, Iq2Fn *fw) {
#define IQ2_SET(N) do { *f1 = N##_1; *f8 = N##_8; *fw = N##_w; } while (0)
    switch (type) {
    case GGML_Q2_K: IQ2_SET(iq2_q2k); break;
    case GGML_IQ2_XXS: IQ2_SET(iq2_i2xxs); break;
    case GGML_IQ2_XS: IQ2_SET(iq2_i2xs); break;
    case GGML_IQ2_S: IQ2_SET(iq2_i2s); break;
    case GGML_IQ3_XXS: IQ2_SET(iq2_i3xxs); break;
    case GGML_IQ3_S: IQ2_SET(iq2_i3s); break;
    case GGML_IQ1_S: IQ2_SET(iq2_i1s); break;
    case GGML_IQ1_M: IQ2_SET(iq2_i1m); break;
    case GGML_IQ3_XXS_R: IQ2_SET(iq2_i3xxsr); break;
    case GGML_IQ3_S_R: IQ2_SET(iq2_i3sr); break;
    default: IQ2_SET(iq2_i4xs); break;
    }
#undef IQ2_SET
}

static inline void iq2f_fns(int type, Iq2Fn *f1, Iq2Fn *f8, Iq2Fn *fw) {
#define IQ2_SET(N) do { *f1 = N##_1; *f8 = N##_8; *fw = N##_w; } while (0)
    switch (type) {
    case GGML_Q2_K: IQ2_SET(iq2f_q2k); break;
    case GGML_IQ2_XXS: IQ2_SET(iq2f_i2xxs); break;
    case GGML_IQ2_XS: IQ2_SET(iq2f_i2xs); break;
    case GGML_IQ2_S: IQ2_SET(iq2f_i2s); break;
    case GGML_IQ3_XXS: IQ2_SET(iq2f_i3xxs); break;
    case GGML_IQ3_S: IQ2_SET(iq2f_i3s); break;
    case GGML_IQ1_S: IQ2_SET(iq2f_i1s); break;
    case GGML_IQ1_M: IQ2_SET(iq2f_i1m); break;
    case GGML_IQ3_XXS_R: IQ2_SET(iq2f_i3xxsr); break;
    case GGML_IQ3_S_R: IQ2_SET(iq2f_i3sr); break;
    default: IQ2_SET(iq2f_i4xs); break;
    }
#undef IQ2_SET
}
#endif // GWENEDEG_IQ2

static void iq64_rows(int type, float *out, size_t ldo, const int8_t *xq, size_t ldx, const float *xs, const int32_t *c16,
                      int nb, const uint8_t *kp, int k, int rb0, int rb1) {
    // iq_rows for IQ4_NL / Q2_0 (any build: the AVX-512 kernels, elsewhere iq64_dot)
    int nsb = k / 64;
    size_t sbb = (size_t)iq_sb_bytes(type), ldxs = ldx / 32;
#ifdef GWENEDEG_IQX
    Iq512Fn f1, f8;
    iq64_fns(type, &f1, &f8);
    for (int rb = rb0; rb < rb1; rb++) {
        const uint8_t *wb = kp + (size_t)rb * nsb * sbb;
        if (nb == 1) {
            f1(out + (size_t)rb * KQ_ROWS, ldo, wb, nsb, 1, xq, ldx, xs, ldxs, c16, (size_t)k / 16);
            continue;
        }
        for (int b = 0; b < nb; b += 8)
            f8(out + (size_t)b * ldo + (size_t)rb * KQ_ROWS, ldo, wb, nsb, nb - b < 8 ? nb - b : 8, xq + (size_t)b * ldx, ldx,
               xs + (size_t)b * ldxs, ldxs, c16 + (size_t)b * (k / 16), (size_t)k / 16);
    }
#elif defined(GWENEDEG_IQ2)
    (void)c16;
    Iq2Fn f1 = type == GGML_IQ4_NL ? iq2_i4nl_1 : iq2_q20_1;
    Iq2Fn f8 = type == GGML_IQ4_NL ? iq2_i4nl_8 : iq2_q20_8;
    Iq2Fn fw = type == GGML_IQ4_NL ? iq2_i4nl_w : iq2_q20_w;
    for (int rb = rb0; rb < rb1; rb++) {
        const uint8_t *wb = kp + (size_t)rb * nsb * sbb;
        if (nb == 1) {
            f1(out + (size_t)rb * KQ_ROWS, ldo, wb, nsb, 1, xq, ldx, xs, ldxs);
            continue;
        }
        for (int b = 0, n; b < nb; b += n) {
            n = nb - b < IQ2_NCW ? nb - b : IQ2_NCW;
            (n <= IQ2_NC ? f8 : fw)(out + (size_t)b * ldo + (size_t)rb * KQ_ROWS, ldo, wb, nsb, n, xq + (size_t)b * ldx, ldx,
                                    xs + (size_t)b * ldxs, ldxs);
        }
    }
#else
    (void)c16;
    for (int rb = rb0; rb < rb1; rb++) {
        const uint8_t *wb = kp + (size_t)rb * nsb * sbb;
        for (int b = 0; b < nb; b += KQ_NC)
            iq64_dot(type, out + (size_t)b * ldo + (size_t)rb * KQ_ROWS, ldo, wb, k, nb - b < KQ_NC ? nb - b : KQ_NC,
                     xq + (size_t)b * ldx, ldx, xs + (size_t)b * ldxs, ldxs);
    }
#endif
}

static void iq_rows(int type, float *out, size_t ldo, const int8_t *xq, size_t ldx, const float *xs, const int32_t *c16,
                    int nb, const uint8_t *kp, int k, int rb0, int rb1) {
    // out[b * ldo + i] = W row i . x row b for the rows i of the 16-row blocks rb0..rb1-1, b < nb (x row b at xq + b * ldx,
    // its scales at xs + b * ldx / GS = 32, its sums of 16 at c16 + b * k / 16; c16 is only read by the AVX-512 kernels)
    if (iq_is64(type)) {
        iq64_rows(type, out, ldo, xq, ldx, xs, c16, nb, kp, k, rb0, rb1);
        return;
    }
    int nsb = k / QK_K;
    size_t sbb = (size_t)iq_sb_bytes(type), ldxs = ldx / 32;
#ifdef GWENEDEG_IQX
    Iq512Fn f1, f8;
    iq512_fns(type, &f1, &f8);
    for (int rb = rb0; rb < rb1; rb++) {
        const uint8_t *wb = kp + (size_t)rb * nsb * sbb;
        if (nb == 1) {
            f1(out + (size_t)rb * KQ_ROWS, ldo, wb, nsb, 1, xq, ldx, xs, ldxs, c16, (size_t)k / 16);
            continue;
        }
        for (int b = 0; b < nb; b += 8)
            f8(out + (size_t)b * ldo + (size_t)rb * KQ_ROWS, ldo, wb, nsb, nb - b < 8 ? nb - b : 8, xq + (size_t)b * ldx, ldx,
               xs + (size_t)b * ldxs, ldxs, c16 + (size_t)b * (k / 16), (size_t)k / 16);
    }
#elif defined(GWENEDEG_IQN)
    (void)c16;
    IqnFn f1, f8, fw;
    iqn_fns(type, &f1, &f8, &fw);
    for (int rb = rb0; rb < rb1; rb++) {
        const uint8_t *wb = kp + (size_t)rb * nsb * sbb;
        if (nb == 1) {
            f1(out + (size_t)rb * KQ_ROWS, ldo, wb, nsb, 1, xq, ldx, xs, ldxs);
            continue;
        }
        for (int b = 0, n; b < nb; b += n) { // passes of up to IQN_NCW rows, the last <= IQN_NC rows by the narrow kernel
            n = nb - b < IQN_NCW ? nb - b : IQN_NCW;
            (n <= IQN_NC ? f8 : fw)(out + (size_t)b * ldo + (size_t)rb * KQ_ROWS, ldo, wb, nsb, n, xq + (size_t)b * ldx, ldx,
                                    xs + (size_t)b * ldxs, ldxs);
        }
    }
#elif defined(GWENEDEG_IQ2)
    (void)c16;
    Iq2Fn f1, f8, fw;
    iq2_fns(type, &f1, &f8, &fw);
    for (int rb = rb0; rb < rb1; rb++) {
        const uint8_t *wb = kp + (size_t)rb * nsb * sbb;
        if (nb == 1) {
            f1(out + (size_t)rb * KQ_ROWS, ldo, wb, nsb, 1, xq, ldx, xs, ldxs);
            continue;
        }
        for (int b = 0, n; b < nb; b += n) {
            n = nb - b < IQ2_NCW ? nb - b : IQ2_NCW;
            (n <= IQ2_NC ? f8 : fw)(out + (size_t)b * ldo + (size_t)rb * KQ_ROWS, ldo, wb, nsb, n, xq + (size_t)b * ldx, ldx,
                                    xs + (size_t)b * ldxs, ldxs);
        }
    }
#else
    (void)c16;
    for (int rb = rb0; rb < rb1; rb++) {
        const uint8_t *wb = kp + (size_t)rb * nsb * sbb;
        for (int b = 0; b < nb; b += KQ_NC)
            iq_dot(type, out + (size_t)b * ldo + (size_t)rb * KQ_ROWS, ldo, wb, k, nb - b < KQ_NC ? nb - b : KQ_NC,
                   xq + (size_t)b * ldx, ldx, xs + (size_t)b * ldxs, ldxs);
    }
#endif
}

static void iqf_rows(int type, float *out, size_t ldo, const int8_t *xq, size_t ldx, const float *xs, const int32_t *c16,
                     int nb, const uint8_t *kp, int k, int rb0, int rb1) {
    // iq_rows under --act256: the AVX-512 rows kernel (iqf_blk), AVX2 (iq2f_blk), elsewhere the definition (iqf_dot)
    if (iq_is64(type)) { // (IQ4_NL / Q2_0: no per-256 fold: iq_rows)
        iq64_rows(type, out, ldo, xq, ldx, xs, c16, nb, kp, k, rb0, rb1);
        return;
    }
    int nsb = k / QK_K;
    size_t sbb = (size_t)iq_sb_bytes(type), ldxs = ldx / 32;
#ifdef GWENEDEG_IQX
    Iq512Fn f1, f8;
    iqf_fns(type, &f1, &f8);
    for (int rb = rb0; rb < rb1; rb++) {
        const uint8_t *wb = kp + (size_t)rb * nsb * sbb;
        if (nb == 1) {
            f1(out + (size_t)rb * KQ_ROWS, ldo, wb, nsb, 1, xq, ldx, xs, ldxs, c16, (size_t)k / 16);
            continue;
        }
        for (int b = 0; b < nb; b += 8)
            f8(out + (size_t)b * ldo + (size_t)rb * KQ_ROWS, ldo, wb, nsb, nb - b < 8 ? nb - b : 8, xq + (size_t)b * ldx, ldx,
               xs + (size_t)b * ldxs, ldxs, c16 + (size_t)b * (k / 16), (size_t)k / 16);
    }
#elif defined(GWENEDEG_IQ2)
    (void)c16;
    Iq2Fn f1, f8, fw;
    iq2f_fns(type, &f1, &f8, &fw);
    for (int rb = rb0; rb < rb1; rb++) {
        const uint8_t *wb = kp + (size_t)rb * nsb * sbb;
        if (nb == 1) {
            f1(out + (size_t)rb * KQ_ROWS, ldo, wb, nsb, 1, xq, ldx, xs, ldxs);
            continue;
        }
        for (int b = 0, n; b < nb; b += n) {
            n = nb - b < IQ2_NCW ? nb - b : IQ2_NCW;
            (n <= IQ2_NC ? f8 : fw)(out + (size_t)b * ldo + (size_t)rb * KQ_ROWS, ldo, wb, nsb, n, xq + (size_t)b * ldx, ldx,
                                    xs + (size_t)b * ldxs, ldxs);
        }
    }
#else
    (void)c16;
    for (int rb = rb0; rb < rb1; rb++) {
        const uint8_t *wb = kp + (size_t)rb * nsb * sbb;
        for (int b = 0; b < nb; b += KQ_NC)
            iqf_dot(type, out + (size_t)b * ldo + (size_t)rb * KQ_ROWS, ldo, wb, k, nb - b < KQ_NC ? nb - b : KQ_NC,
                    xq + (size_t)b * ldx, ldx, xs + (size_t)b * ldxs, ldxs);
    }
#endif
}

static inline int iq_repack_type(int type) {
    // the layout --repack gives a matmul weight of this type: IQ3_XXS / IQ3_S -> their 4-bit codes (*_R) on the AVX-512
    // and AVX2 builds (elsewhere unchanged), any other type unchanged
#if defined(GWENEDEG_IQX) || defined(GWENEDEG_IQ2)
    if (type == GGML_IQ3_XXS || type == GGML_IQ3_S) return type | IQ_R;
#endif
    return type;
}

#endif // GWENEDEG_IQUANTS_H
