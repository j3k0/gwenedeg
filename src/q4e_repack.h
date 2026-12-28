/* Qwen4 / Qwen3.8-Flash-Next (qwen4exp) lossless 16-row VNNI-tiled weight repack + wide GEMM kernels.
 *
 * Supported formats (all 100% lossless, bit-identical dequantization to raw GGUF blocks):
 *   - IQ4_XS   : 2240 B per 16x256 tile (float d[16], int8 ls[8][16], u8 qs[8][4][64])
 *   - IQ3_XXS  : 2240 B per 16x256 tile (4-bit code repack, identical layout to IQ4_XS; bias 62)
 *   - Q4_K     : 2432 B per 16x256 tile (float d[16], float dmin[16], u8 sc[8][16], u8 mn[8][16], u8 qs[8][4][64])
 *   - Q5_K     : 2944 B per 16x256 tile (Q4_K layout + u64 qh[8][8] high-bit masks)
 *   - Q6_K     : 3392 B per 16x256 tile (float d[16], int8 sc[16][16], u8 ql[8][4][64], u8 qh[8][2][64])
 *   - Q8_0     :  576 B per 16x32  tile (float d[16], u8 wu[8][64] = (w_i8 ^ 0x80) in 16x4 VNNI layout)
 *
 * Define Q4E_REPACK_PACK_ONLY before including (e.g. in model.c) to expose only the layout helpers
 * and pack functions without pulling in the SIMD GEMM kernels.
 */
#ifndef GWENEDEG_Q4E_REPACK_H
#define GWENEDEG_Q4E_REPACK_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#define Q4E_RP_TILE_IQ4_XS   2240
#define Q4E_RP_TILE_IQ3_XXS  2240
#define Q4E_RP_TILE_IQ3_S    2240
#define Q4E_RP_TILE_IQ2_XXS  2240
#define Q4E_RP_TILE_IQ16     2368
#define Q4E_RP_TILE_Q4_K     2432
#define Q4E_RP_TILE_Q5_K     2944
#define Q4E_RP_TILE_Q6_K     3392
#define Q4E_RP_TILE_Q8_0     576
#define Q4E_RP_TILE_MXFP4    272

#if defined(__AVX2__) && defined(__FMA__) && !defined(__AVX512BF16__) && !defined(GWENEDEG_GENERIC)
#define Q4E_RP_BF16_ON 1
#else
#define Q4E_RP_BF16_ON 0
#endif

static inline int q4e_rp_supported(int type, int k) {
    switch (type) {
    case GGML_IQ4_XS:
    case GGML_IQ3_XXS:
    case GGML_IQ3_S:
    case GGML_IQ2_XXS:
    case GGML_IQ2_XS:
    case GGML_IQ2_S:
    case GGML_IQ1_M:
    case GGML_Q4_K:
    case GGML_Q5_K:
    case GGML_Q6_K:
        return (k > 0) && ((k & 255) == 0);
    case GGML_Q8_0:
    case GGML_MXFP4:
        return (k > 0) && ((k & 31) == 0);
#if Q4E_RP_BF16_ON
    case GGML_BF16:
        return (k > 0) && ((k & 15) == 0);
#endif
    default:
        return 0;
    }
}

static inline size_t q4e_rp_tile_bytes(int type, int k) {
    switch (type) {
    case GGML_IQ4_XS:  return (size_t)(k >> 8) * Q4E_RP_TILE_IQ4_XS;
    case GGML_IQ3_XXS: return (size_t)(k >> 8) * Q4E_RP_TILE_IQ3_XXS;
    case GGML_IQ3_S:   return (size_t)(k >> 8) * Q4E_RP_TILE_IQ3_S;
    case GGML_IQ2_XXS: return (size_t)(k >> 8) * Q4E_RP_TILE_IQ2_XXS;
    case GGML_IQ2_XS:
    case GGML_IQ2_S:
    case GGML_IQ1_M:   return (size_t)(k >> 8) * Q4E_RP_TILE_IQ16;
    case GGML_Q4_K:    return (size_t)(k >> 8) * Q4E_RP_TILE_Q4_K;
    case GGML_Q5_K:    return (size_t)(k >> 8) * Q4E_RP_TILE_Q5_K;
    case GGML_Q6_K:    return (size_t)(k >> 8) * Q4E_RP_TILE_Q6_K;
    case GGML_Q8_0:    return (size_t)(k >> 5) * Q4E_RP_TILE_Q8_0;
    case GGML_MXFP4:   return (size_t)(k >> 5) * Q4E_RP_TILE_MXFP4;
#if Q4E_RP_BF16_ON
    case GGML_BF16:    return (size_t)k * 32; // [k][16] uint16_t
#endif
    default:           return 0;
    }
}

static inline size_t q4e_rp_mat_bytes(int type, int d, int k) {
    if (!q4e_rp_supported(type, k)) return 0;
    size_t ntiles = (size_t)((d + 15) / 16);
    return ntiles * q4e_rp_tile_bytes(type, k);
}

static inline const uint8_t *q4e_rp_expert_ptr(const uint8_t *kp, int type, int d, int k, int e) {
    return kp + (size_t)e * q4e_rp_mat_bytes(type, d, k);
}

// ============================================================================ LOSSLESS 16-ROW TILE PACKERS

static inline void q4e_rp_pack_4bit_group(uint8_t *gp, const uint8_t vals[16][32]) {
    for (int c = 0; c < 4; c++) {
        uint8_t *dst = gp + (size_t)c * 64;
        for (int r = 0; r < 16; r++) {
            for (int j = 0; j < 4; j++) {
                uint8_t v0 = vals[r][8 * c + j] & 0x0fu;
                uint8_t v1 = vals[r][8 * c + 4 + j] & 0x0fu;
                dst[4 * r + j] = (uint8_t)(v0 | (v1 << 4));
            }
        }
    }
}

static void q4e_rp_pack_iq4_xs_tile(uint8_t *dst, const uint8_t *src, size_t rb, int k, int nrows) {
    const int nsb = k >> 8;
    for (int s = 0; s < nsb; s++) {
        uint8_t *tile = dst + (size_t)s * Q4E_RP_TILE_IQ4_XS;
        float *dp = (float *)tile;
        int8_t *lsp = (int8_t *)(tile + 64);
        uint8_t *qsp = tile + 192;
        uint8_t qg[8][16][32];
        memset(dp, 0, 64);
        memset(lsp, 0, 128);
        memset(qg, 0, sizeof(qg));
        for (int r = 0; r < nrows; r++) {
            const uint8_t *sb = src + (size_t)r * rb + (size_t)s * 136;
            dp[r] = fp16_to_f32(kq_u16(sb));
            uint16_t sh = kq_u16(sb + 2);
            for (int g = 0; g < 8; g++) {
                int ls = ((sb[4 + (g >> 1)] >> (4 * (g & 1))) & 0x0f) | (((sh >> (2 * g)) & 3) << 4);
                lsp[g * 16 + r] = (int8_t)(ls - 32);
                const uint8_t *qs = sb + 8 + g * 16;
                for (int j = 0; j < 16; j++) {
                    qg[g][r][j]      = qs[j] & 0x0fu;
                    qg[g][r][16 + j] = qs[j] >> 4;
                }
            }
        }
        for (int g = 0; g < 8; g++)
            q4e_rp_pack_4bit_group(qsp + (size_t)g * 256, qg[g]);
    }
}

static void q4e_rp_pack_iq3_xxs_tile(uint8_t *dst, const uint8_t *src, size_t rb, int k, int nrows) {
    const int nsb = k >> 8;
    for (int s = 0; s < nsb; s++) {
        uint8_t *tile = dst + (size_t)s * Q4E_RP_TILE_IQ3_XXS;
        float *dp = (float *)tile;
        int8_t *lsp = (int8_t *)(tile + 64);
        uint8_t *qsp = tile + 192;
        uint8_t qg[8][16][32];
        memset(dp, 0, 64);
        memset(lsp, 0, 128);
        memset(qg, 0, sizeof(qg));
        for (int r = 0; r < nrows; r++) {
            const uint8_t *sb = src + (size_t)r * rb + (size_t)s * 98;
            dp[r] = 0.25f * fp16_to_f32(kq_u16(sb));
            const uint8_t *qs = sb + 2;
            const uint8_t *ss = sb + 66;
            for (int g = 0; g < 8; g++) {
                uint32_t aux32;
                memcpy(&aux32, ss + 4 * g, 4);
                lsp[g * 16 + r] = (int8_t)(2 * (int)(aux32 >> 28) + 1);
                for (int l = 0; l < 4; l++) {
                    uint8_t signs = iq_ksigns((aux32 >> (7 * l)) & 127u);
                    uint32_t g0 = iq3xxs_grid[qs[8 * g + 2 * l]];
                    uint32_t g1 = iq3xxs_grid[qs[8 * g + 2 * l + 1]];
                    for (int j = 0; j < 4; j++) {
                        uint8_t m0 = (uint8_t)((g0 >> (8 * j)) & 0xffu);
                        uint8_t m1 = (uint8_t)((g1 >> (8 * j)) & 0xffu);
                        uint8_t c0 = (uint8_t)((m0 >> 3) | (((signs >> j) & 1u) << 3));
                        uint8_t c1 = (uint8_t)((m1 >> 3) | (((signs >> (j + 4)) & 1u) << 3));
                        qg[g][r][8 * l + j]     = c0;
                        qg[g][r][8 * l + 4 + j] = c1;
                    }
                }
            }
        }
        for (int g = 0; g < 8; g++)
            q4e_rp_pack_4bit_group(qsp + (size_t)g * 256, qg[g]);
    }
}

static inline void q4e_rp_unpack_k4_sc(const uint8_t *sc, uint8_t s_out[8], uint8_t m_out[8]) {
    for (int g = 0; g < 4; g++) {
        s_out[g] = sc[g] & 63u;
        m_out[g] = sc[g + 4] & 63u;
    }
    for (int g = 4; g < 8; g++) {
        s_out[g] = (uint8_t)((sc[g + 4] & 0x0fu) | ((sc[g - 4] >> 6) << 4));
        m_out[g] = (uint8_t)((sc[g + 4] >> 4)    | ((sc[g] >> 6) << 4));
    }
}

static void q4e_rp_pack_q4_k_tile(uint8_t *dst, const uint8_t *src, size_t rb, int k, int nrows) {
    const int nsb = k >> 8;
    for (int s = 0; s < nsb; s++) {
        uint8_t *tile = dst + (size_t)s * Q4E_RP_TILE_Q4_K;
        float *dp = (float *)tile;
        float *dmp = (float *)(tile + 64);
        uint8_t *scp = tile + 128;
        uint8_t *mnp = tile + 256;
        uint8_t *qsp = tile + 384;
        uint8_t qg[8][16][32];
        memset(dp, 0, 64);
        memset(dmp, 0, 64);
        memset(scp, 0, 128);
        memset(mnp, 0, 128);
        memset(qg, 0, sizeof(qg));
        for (int r = 0; r < nrows; r++) {
            const uint8_t *sb = src + (size_t)r * rb + (size_t)s * 144;
            dp[r] = fp16_to_f32(kq_u16(sb));
            dmp[r] = fp16_to_f32(kq_u16(sb + 2));
            uint8_t sv[8], mv[8];
            q4e_rp_unpack_k4_sc(sb + 4, sv, mv);
            for (int g = 0; g < 8; g++) {
                scp[g * 16 + r] = sv[g];
                mnp[g * 16 + r] = mv[g];
            }
            const uint8_t *qs = sb + 16;
            for (int ch = 0; ch < 4; ch++) {
                const uint8_t *qc = qs + ch * 32;
                for (int j = 0; j < 32; j++) {
                    qg[2 * ch][r][j]     = qc[j] & 0x0fu;
                    qg[2 * ch + 1][r][j] = qc[j] >> 4;
                }
            }
        }
        for (int g = 0; g < 8; g++)
            q4e_rp_pack_4bit_group(qsp + (size_t)g * 256, qg[g]);
    }
}

static void q4e_rp_pack_q5_k_tile(uint8_t *dst, const uint8_t *src, size_t rb, int k, int nrows) {
    const int nsb = k >> 8;
    for (int s = 0; s < nsb; s++) {
        uint8_t *tile = dst + (size_t)s * Q4E_RP_TILE_Q5_K;
        float *dp = (float *)tile;
        float *dmp = (float *)(tile + 64);
        uint8_t *scp = tile + 128;
        uint8_t *mnp = tile + 256;
        uint8_t *qsp = tile + 384;
        uint64_t *qhp = (uint64_t *)(tile + 2432);
        uint8_t qg[8][16][32];
        uint8_t hg[8][16][32];
        memset(dp, 0, 64);
        memset(dmp, 0, 64);
        memset(scp, 0, 128);
        memset(mnp, 0, 128);
        memset(qg, 0, sizeof(qg));
        memset(hg, 0, sizeof(hg));
        for (int r = 0; r < nrows; r++) {
            const uint8_t *sb = src + (size_t)r * rb + (size_t)s * 176;
            dp[r] = fp16_to_f32(kq_u16(sb));
            dmp[r] = fp16_to_f32(kq_u16(sb + 2));
            uint8_t sv[8], mv[8];
            q4e_rp_unpack_k4_sc(sb + 4, sv, mv);
            for (int g = 0; g < 8; g++) {
                scp[g * 16 + r] = sv[g];
                mnp[g * 16 + r] = mv[g];
            }
            const uint8_t *qh = sb + 16;
            const uint8_t *qs = sb + 48;
            for (int ch = 0; ch < 4; ch++) {
                const uint8_t *qc = qs + ch * 32;
                int g0 = 2 * ch, g1 = 2 * ch + 1;
                for (int j = 0; j < 32; j++) {
                    qg[g0][r][j] = qc[j] & 0x0fu;
                    qg[g1][r][j] = qc[j] >> 4;
                    hg[g0][r][j] = (qh[j] >> g0) & 1u;
                    hg[g1][r][j] = (qh[j] >> g1) & 1u;
                }
            }
        }
        for (int g = 0; g < 8; g++) {
            q4e_rp_pack_4bit_group(qsp + (size_t)g * 256, qg[g]);
            for (int ck = 0; ck < 8; ck++) {
                uint64_t mask = 0;
                for (int r = 0; r < 16; r++) {
                    for (int j = 0; j < 4; j++) {
                        if (hg[g][r][4 * ck + j])
                            mask |= (uint64_t)1u << (4 * r + j);
                    }
                }
                qhp[g * 8 + ck] = mask;
            }
        }
    }
}

static void q4e_rp_pack_q6_k_tile(uint8_t *dst, const uint8_t *src, size_t rb, int k, int nrows) {
    const int nsb = k >> 8;
    for (int s = 0; s < nsb; s++) {
        uint8_t *tile = dst + (size_t)s * Q4E_RP_TILE_Q6_K;
        float *dp = (float *)tile;
        int8_t *scp = (int8_t *)(tile + 64);
        uint8_t *qlp = tile + 320;
        uint8_t *qhp = tile + 2368;
        uint8_t qlg[8][16][32];
        uint8_t qhg[8][16][32];
        memset(dp, 0, 64);
        memset(scp, 0, 256);
        memset(qlg, 0, sizeof(qlg));
        memset(qhg, 0, sizeof(qhg));
        for (int r = 0; r < nrows; r++) {
            const uint8_t *sb = src + (size_t)r * rb + (size_t)s * 210;
            const uint8_t *ql = sb;
            const uint8_t *qh = sb + 128;
            const int8_t *sc = (const int8_t *)(sb + 192);
            dp[r] = fp16_to_f32(kq_u16(sb + 208));
            for (int sg = 0; sg < 16; sg++)
                scp[sg * 16 + r] = sc[sg];
            for (int half = 0; half < 2; half++) {
                const uint8_t *ql_h = ql + 64 * half;
                const uint8_t *qh_h = qh + 32 * half;
                int gbase = 4 * half;
                for (int l = 0; l < 32; l++) {
                    qlg[gbase + 0][r][l] = ql_h[l] & 0x0fu;
                    qhg[gbase + 0][r][l] = (qh_h[l] >> 0) & 3u;
                    qlg[gbase + 1][r][l] = ql_h[l + 32] & 0x0fu;
                    qhg[gbase + 1][r][l] = (qh_h[l] >> 2) & 3u;
                    qlg[gbase + 2][r][l] = ql_h[l] >> 4;
                    qhg[gbase + 2][r][l] = (qh_h[l] >> 4) & 3u;
                    qlg[gbase + 3][r][l] = ql_h[l + 32] >> 4;
                    qhg[gbase + 3][r][l] = (qh_h[l] >> 6) & 3u;
                }
            }
        }
        for (int g = 0; g < 8; g++) {
            q4e_rp_pack_4bit_group(qlp + (size_t)g * 256, qlg[g]);
            for (int h = 0; h < 2; h++) {
                uint8_t *hdst = qhp + (size_t)g * 128 + (size_t)h * 64;
                int cbase = 16 * h;
                for (int r = 0; r < 16; r++) {
                    for (int j = 0; j < 4; j++) {
                        uint8_t b0 = qhg[g][r][cbase + 0 + j] & 3u;
                        uint8_t b1 = qhg[g][r][cbase + 4 + j] & 3u;
                        uint8_t b2 = qhg[g][r][cbase + 8 + j] & 3u;
                        uint8_t b3 = qhg[g][r][cbase + 12 + j] & 3u;
                        hdst[4 * r + j] = (uint8_t)(b0 | (b1 << 2) | (b2 << 4) | (b3 << 6));
                    }
                }
            }
        }
    }
}

static void q4e_rp_pack_q8_0_tile(uint8_t *dst, const uint8_t *src, size_t rb, int k, int nrows) {
    const int ng = k >> 5;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512VL__) && !defined(GWENEDEG_GENERIC)
    const uint8_t xor_m = 0x80u;
#else
    const uint8_t xor_m = 0x00u;
#endif
    for (int g = 0; g < ng; g++) {
        uint8_t *tile = dst + (size_t)g * Q4E_RP_TILE_Q8_0;
        float *dp = (float *)tile;
        uint8_t *wup = tile + 64;
        memset(dp, 0, 64);
        memset(wup, xor_m, 512);
        for (int r = 0; r < nrows; r++) {
            const uint8_t *bl = src + (size_t)r * rb + (size_t)g * 34;
            dp[r] = fp16_to_f32(kq_u16(bl));
            const uint8_t *qs = bl + 2;
            for (int c = 0; c < 8; c++) {
                uint8_t *cdst = wup + (size_t)c * 64 + (size_t)r * 4;
                for (int j = 0; j < 4; j++)
                    cdst[j] = (uint8_t)(qs[4 * c + j] ^ xor_m);
            }
        }
    }
}

static void q4e_rp_pack_bf16_tile(uint8_t *dst, const uint8_t *src, size_t rb, int k, int nrows) {
    uint16_t *td = (uint16_t *)dst;
    const uint16_t *rp[16];
    for (int r = 0; r < 16; r++)
        rp[r] = (r < nrows) ? (const uint16_t *)(src + (size_t)r * rb) : NULL;
    // Block 16x16 to stay L1d-hot and avoid 4K aliasing across rows during load-time repack
    for (int c0 = 0; c0 < k; c0 += 16) {
        uint16_t blk[16][16];
        for (int r = 0; r < 16; r++) {
            if (rp[r]) memcpy(blk[r], rp[r] + c0, 16 * sizeof(uint16_t));
            else       memset(blk[r], 0, 16 * sizeof(uint16_t));
        }
        for (int j = 0; j < 16; j++) {
            uint16_t *dc = td + (size_t)(c0 + j) * 16;
            for (int r = 0; r < 16; r++) dc[r] = blk[r][j];
        }
    }
}

static void q4e_rp_pack_mxfp4_tile(uint8_t *dst, const uint8_t *src, size_t rb, int k, int nrows) {
    const int ng = k >> 5;
    for (int g = 0; g < ng; g++) {
        uint8_t *tile = dst + (size_t)g * Q4E_RP_TILE_MXFP4;
        uint8_t *ep = tile;
        uint8_t *qsp = tile + 16;
        uint8_t vals[16][32];
        memset(ep, 0, 16);
        memset(vals, 0, sizeof(vals));
        for (int r = 0; r < nrows; r++) {
            const uint8_t *bl = src + (size_t)r * rb + (size_t)g * MXFP4_BLOCK;
            ep[r] = bl[0];
            const uint8_t *qs = bl + 1;
            for (int j = 0; j < 16; j++) {
                vals[r][j]      = qs[j] & 0x0fu;
                vals[r][16 + j] = qs[j] >> 4;
            }
        }
        q4e_rp_pack_4bit_group(qsp, vals);
    }
}

static inline uint8_t q4e_rp_iq2_code(uint8_t mag, uint8_t neg) {
    uint8_t idx = (mag == 8u) ? 0u : (mag == 25u ? 1u : 2u);
    return (uint8_t)(idx | (neg << 2));
}

static void q4e_rp_pack_iq3_s_tile(uint8_t *dst, const uint8_t *src, size_t rb, int k, int nrows) {
    const int nsb = k >> 8;
    for (int s = 0; s < nsb; s++) {
        uint8_t *tile = dst + (size_t)s * Q4E_RP_TILE_IQ3_S;
        float *dp = (float *)tile;
        int8_t *lsp = (int8_t *)(tile + 64);
        uint8_t *qsp = tile + 192;
        uint8_t qg[8][16][32];
        memset(dp, 0, 64);
        memset(lsp, 0, 128);
        memset(qg, 0, sizeof(qg));
        for (int r = 0; r < nrows; r++) {
            const uint8_t *sb = src + (size_t)r * rb + (size_t)s * 110;
            dp[r] = fp16_to_f32(kq_u16(sb));
            for (int g = 0; g < 8; g++) {
                int sc = (sb[106 + (g >> 1)] >> (4 * (g & 1))) & 0x0f;
                lsp[g * 16 + r] = (int8_t)(1 + 2 * sc);
                int qh = sb[66 + g];
                for (int l = 0; l < 4; l++) {
                    uint32_t g0 = iq3s_grid[sb[2 + 8 * g + 2 * l]     | ((qh << (8 - 2 * l)) & 256)];
                    uint32_t g1 = iq3s_grid[sb[2 + 8 * g + 2 * l + 1] | ((qh << (7 - 2 * l)) & 256)];
                    uint8_t sg = sb[74 + 4 * g + l];
                    for (int j = 0; j < 4; j++) {
                        uint8_t m0 = (uint8_t)((g0 >> (8 * j)) & 0xffu);
                        uint8_t m1 = (uint8_t)((g1 >> (8 * j)) & 0xffu);
                        qg[g][r][8 * l + j]     = (uint8_t)((m0 >> 1) | (((sg >> j) & 1u) << 3));
                        qg[g][r][8 * l + 4 + j] = (uint8_t)((m1 >> 1) | (((sg >> (j + 4)) & 1u) << 3));
                    }
                }
            }
        }
        for (int g = 0; g < 8; g++)
            q4e_rp_pack_4bit_group(qsp + (size_t)g * 256, qg[g]);
    }
}

static void q4e_rp_pack_iq2_xxs_tile(uint8_t *dst, const uint8_t *src, size_t rb, int k, int nrows) {
    const int nsb = k >> 8;
    for (int s = 0; s < nsb; s++) {
        uint8_t *tile = dst + (size_t)s * Q4E_RP_TILE_IQ2_XXS;
        float *dp = (float *)tile;
        int8_t *lsp = (int8_t *)(tile + 64);
        uint8_t *qsp = tile + 192;
        uint8_t qg[8][16][32];
        memset(dp, 0, 64);
        memset(lsp, 0, 128);
        memset(qg, 0, sizeof(qg));
        for (int r = 0; r < nrows; r++) {
            const uint8_t *sb = src + (size_t)r * rb + (size_t)s * 66;
            dp[r] = 0.125f * fp16_to_f32(kq_u16(sb));
            for (int g = 0; g < 8; g++) {
                uint32_t a0, a1;
                memcpy(&a0, sb + 2 + 8 * g, 4);
                memcpy(&a1, sb + 6 + 8 * g, 4);
                lsp[g * 16 + r] = (int8_t)(2 * (int)(a1 >> 28) + 1);
                for (int l = 0; l < 4; l++) {
                    uint64_t gr = iq2xxs_grid[(a0 >> (8 * l)) & 255u];
                    uint8_t sg = iq_ksigns((a1 >> (7 * l)) & 127u);
                    for (int j = 0; j < 8; j++)
                        qg[g][r][8 * l + j] = q4e_rp_iq2_code((uint8_t)((gr >> (8 * j)) & 0xffu), (sg >> j) & 1u);
                }
            }
        }
        for (int g = 0; g < 8; g++)
            q4e_rp_pack_4bit_group(qsp + (size_t)g * 256, qg[g]);
    }
}

static void q4e_rp_pack_iq2_xs_s_tile(uint8_t *dst, const uint8_t *src, size_t rb, int k, int nrows, int is_xs) {
    const int nsb = k >> 8;
    const size_t sbb = is_xs ? 74 : 82;
    for (int s = 0; s < nsb; s++) {
        uint8_t *tile = dst + (size_t)s * Q4E_RP_TILE_IQ16;
        float *dp = (float *)tile;
        int8_t *lsp = (int8_t *)(tile + 64);
        uint8_t *qsp = tile + 320;
        uint8_t qg[8][16][32];
        memset(dp, 0, 64);
        memset(lsp, 0, 256);
        memset(qg, 0, sizeof(qg));
        for (int r = 0; r < nrows; r++) {
            const uint8_t *sb = src + (size_t)r * rb + (size_t)s * sbb;
            dp[r] = 0.125f * fp16_to_f32(kq_u16(sb));
            const uint8_t *sc = sb + (is_xs ? 66 : 74);
            for (int g = 0; g < 8; g++) {
                lsp[(2 * g + 0) * 16 + r] = (int8_t)(2 * (int)(sc[g] & 0x0fu) + 1);
                lsp[(2 * g + 1) * 16 + r] = (int8_t)(2 * (int)(sc[g] >> 4) + 1);
                for (int l = 0; l < 4; l++) {
                    uint64_t gr;
                    uint8_t sg;
                    if (is_xs) {
                        uint16_t q = kq_u16(sb + 2 + 2 * (4 * g + l));
                        gr = iq2xs_grid[q & 511u];
                        sg = iq_ksigns(q >> 9);
                    } else {
                        gr = iq2s_grid[sb[2 + 4 * g + l] | ((sb[66 + g] << (8 - 2 * l)) & 0x300)];
                        sg = sb[34 + 4 * g + l];
                    }
                    for (int j = 0; j < 8; j++)
                        qg[g][r][8 * l + j] = q4e_rp_iq2_code((uint8_t)((gr >> (8 * j)) & 0xffu), (sg >> j) & 1u);
                }
            }
        }
        for (int g = 0; g < 8; g++)
            q4e_rp_pack_4bit_group(qsp + (size_t)g * 256, qg[g]);
    }
}

static void q4e_rp_pack_iq1_m_tile(uint8_t *dst, const uint8_t *src, size_t rb, int k, int nrows) {
    const int nsb = k >> 8;
    for (int s = 0; s < nsb; s++) {
        uint8_t *tile = dst + (size_t)s * Q4E_RP_TILE_IQ16;
        float *dp = (float *)tile;
        int8_t *lsp = (int8_t *)(tile + 64);
        uint8_t *qsp = tile + 320;
        uint8_t qg[8][16][32];
        memset(dp, 0, 64);
        memset(lsp, 0, 256);
        memset(qg, 0, sizeof(qg));
        for (int r = 0; r < nrows; r++) {
            const uint8_t *sb = src + (size_t)r * rb + (size_t)s * 56;
            dp[r] = 0.125f * fp16_to_f32(iq1m_d(sb));
            for (int g = 0; g < 8; g++) {
                uint16_t sc = kq_u16(sb + 48 + 2 * (g >> 1));
                int sh0 = 6 * (g & 1);
                lsp[(2 * g + 0) * 16 + r] = (int8_t)(2 * (int)((sc >> sh0) & 7u) + 1);
                lsp[(2 * g + 1) * 16 + r] = (int8_t)(2 * (int)((sc >> (sh0 + 3)) & 7u) + 1);
                for (int l = 0; l < 4; l++) {
                    int q = sb[32 + 2 * g + (l >> 1)] >> (4 * (l & 1));
                    uint8_t dpos = (q & 8) ? 0u : 1u;
                    uint64_t gr = iq1s_grid[sb[4 * g + l] | ((q & 7) << 8)];
                    for (int j = 0; j < 8; j++) {
                        int gv = (int)(int8_t)((gr >> (8 * j)) & 0xffu); // -1, 0, +1
                        qg[g][r][8 * l + j] = (uint8_t)(((gv + 1) << 1) | dpos);
                    }
                }
            }
        }
        for (int g = 0; g < 8; g++)
            q4e_rp_pack_4bit_group(qsp + (size_t)g * 256, qg[g]);
    }
}

static void q4e_rp_pack_tiles(int type, uint8_t *dst, const uint8_t *src, size_t rb, int d, int k, int t0, int t1) {
    const size_t tb = q4e_rp_tile_bytes(type, k);
    for (int t = t0; t < t1; t++) {
        int r0 = t * 16;
        int nrows = d - r0 < 16 ? d - r0 : 16;
        uint8_t *td = dst + (size_t)t * tb;
        const uint8_t *ts = src + (size_t)r0 * rb;
        switch (type) {
        case GGML_IQ4_XS:  q4e_rp_pack_iq4_xs_tile(td, ts, rb, k, nrows); break;
        case GGML_IQ3_XXS: q4e_rp_pack_iq3_xxs_tile(td, ts, rb, k, nrows); break;
        case GGML_IQ3_S:   q4e_rp_pack_iq3_s_tile(td, ts, rb, k, nrows); break;
        case GGML_IQ2_XXS: q4e_rp_pack_iq2_xxs_tile(td, ts, rb, k, nrows); break;
        case GGML_IQ2_XS:  q4e_rp_pack_iq2_xs_s_tile(td, ts, rb, k, nrows, 1); break;
        case GGML_IQ2_S:   q4e_rp_pack_iq2_xs_s_tile(td, ts, rb, k, nrows, 0); break;
        case GGML_IQ1_M:   q4e_rp_pack_iq1_m_tile(td, ts, rb, k, nrows); break;
        case GGML_Q4_K:    q4e_rp_pack_q4_k_tile(td, ts, rb, k, nrows); break;
        case GGML_Q5_K:    q4e_rp_pack_q5_k_tile(td, ts, rb, k, nrows); break;
        case GGML_Q6_K:    q4e_rp_pack_q6_k_tile(td, ts, rb, k, nrows); break;
        case GGML_Q8_0:    q4e_rp_pack_q8_0_tile(td, ts, rb, k, nrows); break;
        case GGML_MXFP4:   q4e_rp_pack_mxfp4_tile(td, ts, rb, k, nrows); break;
#if Q4E_RP_BF16_ON
        case GGML_BF16:    q4e_rp_pack_bf16_tile(td, ts, rb, k, nrows); break;
#endif
        default: break;
        }
    }
}

static void q4e_rp_pack_matrix(int type, uint8_t *dst, const uint8_t *src, size_t rb, int d, int k) {
    int ntiles = (d + 15) / 16;
    q4e_rp_pack_tiles(type, dst, src, rb, d, k, 0, ntiles);
}

#ifndef Q4E_REPACK_PACK_ONLY

// ============================================================================ WIDE TILED GEMM KERNELS

#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512VL__) && !defined(GWENEDEG_GENERIC)

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("no-associative-math")
#endif

static inline __m512i q4e_rp_bc4_512(const int8_t *p) {
    int32_t v;
    memcpy(&v, p, 4);
    return _mm512_set1_epi32(v);
}

static inline void q4e_rp_store16_512(float *dst, __m512 v, int nrows) {
    if (__builtin_expect(nrows == 16, 1)) {
        _mm512_storeu_ps(dst, v);
    } else {
        __mmask16 km = (__mmask16)((1u << nrows) - 1u);
        _mm512_mask_storeu_ps(dst, km, v);
    }
}

// ---- AVX-512 VNNI: IQ4_XS & IQ3_XXS_R (shared 2240B 16x256 tile, 16 x NC register-blocked)
static inline __attribute__((always_inline)) void q4e_rp512_iq4_tile(
    const uint8_t *tile_base, int nsb, int nrows, const Q4eQxView *V, int t0, int bn,
    float *out_base, int ldo, __m512i lut, int32_t bias, const int NC) {
    const __m512i m0f = _mm512_set1_epi8(0x0f);
    if (NC == 1) {
        const int8_t *qx = V->qx + (size_t)t0 * V->qx_stride;
        const float *sx = V->sx + (size_t)t0 * V->sx_stride;
        const int32_t *s32 = V->sumx32 + (size_t)t0 * V->s32_stride;
        __m512 val = _mm512_setzero_ps();
        for (int s = 0; s < nsb; s++) {
            const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_IQ4_XS;
            __m512i I = _mm512_setzero_si512();
            for (int g = 0; g < 8; g++) {
                const uint8_t *gp = o + 192 + (size_t)g * 256;
                int gg = (s << 3) + g;
                __m512i p0 = _mm512_set1_epi32(-bias * s32[gg]), p1 = _mm512_setzero_si512();
                const int8_t *xg = qx + (size_t)gg * 32;
                for (int c = 0; c < 4; c++) {
                    __m512i q = _mm512_load_si512((const void *)(gp + (size_t)c * 64));
                    p0 = _mm512_dpbusd_epi32(p0, _mm512_shuffle_epi8(lut, _mm512_and_si512(q, m0f)), q4e_rp_bc4_512(xg + c * 8));
                    p1 = _mm512_dpbusd_epi32(p1, _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(q, 4), m0f)), q4e_rp_bc4_512(xg + c * 8 + 4));
                }
                __m512i S = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(o + 64 + (size_t)g * 16)));
                I = _mm512_add_epi32(I, _mm512_mullo_epi32(_mm512_add_epi32(p0, p1), S));
            }
            __m512 D = _mm512_load_ps((const float *)o);
            val = _mm512_fmadd_ps(_mm512_cvtepi32_ps(I), _mm512_mul_ps(D, _mm512_set1_ps(sx[s])), val);
        }
        q4e_rp_store16_512(out_base + (size_t)t0 * ldo, val, nrows);
        return;
    }
    const int8_t *qxp[8];
    const float *sxp[8];
    const int32_t *sum32p[8];
    for (int t = 0; t < NC; t++) {
        int ti = t < bn ? t : 0;
        qxp[t] = V->qx + (size_t)(t0 + ti) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + ti) * V->sx_stride;
        sum32p[t] = V->sumx32 + (size_t)(t0 + ti) * V->s32_stride;
    }
    // At NC==8, keep FP32 outer accumulator in L1d stack (touched once per 256 elements) to avoid ZMM spills!
    float acc[8][16] __attribute__((aligned(64)));
    __m512 val[8];
    if (NC >= 8) {
        for (int t = 0; t < NC; t++) _mm512_store_ps(acc[t], _mm512_setzero_ps());
    } else {
        for (int t = 0; t < NC; t++) val[t] = _mm512_setzero_ps();
    }
    for (int s = 0; s < nsb; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_IQ4_XS;
        __m512i I[8];
        for (int t = 0; t < NC; t++) I[t] = _mm512_setzero_si512();
        for (int g = 0; g < 8; g++) {
            const uint8_t *gp = o + 192 + (size_t)g * 256;
            int gg = (s << 3) + g;
            __m512i p[8];
            for (int t = 0; t < NC; t++)
                p[t] = _mm512_set1_epi32(-bias * sum32p[t][gg]);
            for (int c = 0; c < 4; c++) {
                __m512i q = _mm512_load_si512((const void *)(gp + (size_t)c * 64));
                __m512i w0 = _mm512_shuffle_epi8(lut, _mm512_and_si512(q, m0f));
                __m512i w1 = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(q, 4), m0f));
                size_t xoff = (size_t)gg * 32 + (size_t)c * 8;
                for (int t = 0; t < NC; t++) {
                    p[t] = _mm512_dpbusd_epi32(p[t], w0, q4e_rp_bc4_512(qxp[t] + xoff));
                    p[t] = _mm512_dpbusd_epi32(p[t], w1, q4e_rp_bc4_512(qxp[t] + xoff + 4));
                }
            }
            __m512i S = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(o + 64 + (size_t)g * 16)));
            for (int t = 0; t < NC; t++)
                I[t] = _mm512_add_epi32(I[t], _mm512_mullo_epi32(p[t], S));
        }
        __m512 D = _mm512_load_ps((const float *)o);
        if (NC >= 8) {
            for (int t = 0; t < NC; t++) {
                __m512 ds = _mm512_mul_ps(D, _mm512_set1_ps(sxp[t][s]));
                _mm512_store_ps(acc[t], _mm512_fmadd_ps(_mm512_cvtepi32_ps(I[t]), ds, _mm512_load_ps(acc[t])));
            }
        } else {
            for (int t = 0; t < NC; t++) {
                __m512 ds = _mm512_mul_ps(D, _mm512_set1_ps(sxp[t][s]));
                val[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(I[t]), ds, val[t]);
            }
        }
    }
    for (int t = 0; t < NC; t++) {
        if (t < bn) q4e_rp_store16_512(out_base + (size_t)(t0 + t) * ldo, NC >= 8 ? _mm512_load_ps(acc[t]) : val[t], nrows);
    }
}

static void q4e_rp512_iq4_qx(const uint8_t *kp, int k, const Q4eQxView *V, float *out, int ldo,
                             int nb, int i0, int i1, int mode) {
    static const uint8_t iq3xxs_lut[16] = { 66, 74, 82, 90, 98, 106, 114, 124, 58, 50, 42, 34, 26, 18, 10, 0 };
    static const uint8_t iq3s_lut[16]   = { 16, 18, 20, 22, 24, 26, 28, 30, 14, 12, 10, 8, 6, 4, 2, 0 };
    static const uint8_t iq2_lut[16]    = { 51, 68, 86, 43, 35, 18, 0, 43, 43, 43, 43, 43, 43, 43, 43, 43 };
    __m512i lut;
    int32_t bias;
    if (mode == 1) {
        lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)iq3xxs_lut));
        bias = 62;
    } else if (mode == 2) {
        lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)iq3s_lut));
        bias = 15;
    } else if (mode == 3) {
        lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)iq2_lut));
        bias = 43;
    } else {
        __m128i l128 = _mm_xor_si128(_mm_loadu_si128((const __m128i *)kvalues_iq4nl), _mm_set1_epi8((char)0x80));
        lut = _mm512_broadcast_i32x4(l128);
        bias = 128;
    }
    const int nsb = k >> 8;
    const size_t tb = (size_t)nsb * Q4E_RP_TILE_IQ4_XS;
    const size_t wbytes = (size_t)((i1 - i0 + 15) >> 4) * tb;
    const int TB = (nb > 64 && wbytes <= 262144) ? 64 : (nb >= 768 ? 512 : nb);
    for (int b0 = 0; b0 < nb; b0 += TB) {
        int b1 = b0 + TB < nb ? b0 + TB : nb;
        for (int r = i0; r < i1; r += 16) {
            int nrows = i1 - r < 16 ? i1 - r : 16;
            const uint8_t *tile = kp + (size_t)(r >> 4) * tb;
            float *ob = out + r;
            int t0 = b0;
            for (; t0 + 4 < b1; t0 += 8) {
                int bn = b1 - t0 < 8 ? b1 - t0 : 8;
                q4e_rp512_iq4_tile(tile, nsb, nrows, V, t0, bn, ob, ldo, lut, bias, 8);
            }
            int rem = b1 - t0;
            if (rem == 1) q4e_rp512_iq4_tile(tile, nsb, nrows, V, t0, 1, ob, ldo, lut, bias, 1);
            else if (rem == 2) q4e_rp512_iq4_tile(tile, nsb, nrows, V, t0, 2, ob, ldo, lut, bias, 2);
            else if (rem == 3) q4e_rp512_iq4_tile(tile, nsb, nrows, V, t0, 3, ob, ldo, lut, bias, 3);
            else if (rem == 4) q4e_rp512_iq4_tile(tile, nsb, nrows, V, t0, 4, ob, ldo, lut, bias, 4);
        }
    }
}

// ---- AVX-512 VNNI: IQ2_XS, IQ2_S, IQ1_M (shared 2368B per-16-scale 16x256 tile, 16 x NC)
static inline __attribute__((always_inline)) void q4e_rp512_iq16_tile(
    const uint8_t *tile_base, int nsb, int nrows, const Q4eQxView *V, int t0, int bn,
    float *out_base, int ldo, __m512i lut, int32_t bias, const int NC) {
    const __m512i m0f = _mm512_set1_epi8(0x0f);
    const int8_t *qxp[8];
    const float *sxp[8];
    const int32_t *sum16p[8];
    for (int t = 0; t < NC; t++) {
        int ti = t < bn ? t : 0;
        qxp[t] = V->qx + (size_t)(t0 + ti) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + ti) * V->sx_stride;
        sum16p[t] = V->sumx16 + (size_t)(t0 + ti) * V->s16_stride;
    }
    float acc[8][16] __attribute__((aligned(64)));
    __m512 val[8];
    if (NC >= 8) {
        for (int t = 0; t < NC; t++) _mm512_store_ps(acc[t], _mm512_setzero_ps());
    } else {
        for (int t = 0; t < NC; t++) val[t] = _mm512_setzero_ps();
    }
    for (int s = 0; s < nsb; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_IQ16;
        __m512i I[8];
        for (int t = 0; t < NC; t++) I[t] = _mm512_setzero_si512();
        for (int g = 0; g < 8; g++) {
            const uint8_t *gp = o + 320 + (size_t)g * 256;
            for (int h = 0; h < 2; h++) {
                int sg = (s << 4) + (g << 1) + h;
                __m512i p[8];
                for (int t = 0; t < NC; t++)
                    p[t] = _mm512_set1_epi32(-bias * sum16p[t][sg]);
                for (int c = 0; c < 2; c++) {
                    __m512i q = _mm512_load_si512((const void *)(gp + (size_t)(2 * h + c) * 64));
                    __m512i w0 = _mm512_shuffle_epi8(lut, _mm512_and_si512(q, m0f));
                    __m512i w1 = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(q, 4), m0f));
                    size_t xoff = (size_t)sg * 16 + (size_t)c * 8;
                    for (int t = 0; t < NC; t++) {
                        p[t] = _mm512_dpbusd_epi32(p[t], w0, q4e_rp_bc4_512(qxp[t] + xoff));
                        p[t] = _mm512_dpbusd_epi32(p[t], w1, q4e_rp_bc4_512(qxp[t] + xoff + 4));
                    }
                }
                __m512i S = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(o + 64 + (size_t)((g << 1) + h) * 16)));
                for (int t = 0; t < NC; t++)
                    I[t] = _mm512_add_epi32(I[t], _mm512_mullo_epi32(p[t], S));
            }
        }
        __m512 D = _mm512_load_ps((const float *)o);
        if (NC >= 8) {
            for (int t = 0; t < NC; t++) {
                __m512 ds = _mm512_mul_ps(D, _mm512_set1_ps(sxp[t][s]));
                _mm512_store_ps(acc[t], _mm512_fmadd_ps(_mm512_cvtepi32_ps(I[t]), ds, _mm512_load_ps(acc[t])));
            }
        } else {
            for (int t = 0; t < NC; t++) {
                __m512 ds = _mm512_mul_ps(D, _mm512_set1_ps(sxp[t][s]));
                val[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(I[t]), ds, val[t]);
            }
        }
    }
    for (int t = 0; t < NC; t++) {
        if (t < bn) q4e_rp_store16_512(out_base + (size_t)(t0 + t) * ldo, NC >= 8 ? _mm512_load_ps(acc[t]) : val[t], nrows);
    }
}

static void q4e_rp512_iq16_qx(const uint8_t *kp, int k, const Q4eQxView *V, float *out, int ldo,
                              int nb, int i0, int i1, int is_iq1m) {
    static const uint8_t iq2_lut[16]  = { 51, 68, 86, 43, 35, 18, 0, 43, 43, 43, 43, 43, 43, 43, 43, 43 };
    static const uint8_t iq1m_lut[16] = { 0, 2, 8, 10, 16, 18, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9 };
    __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(is_iq1m ? iq1m_lut : iq2_lut)));
    int32_t bias = is_iq1m ? 9 : 43;
    const int nsb = k >> 8;
    const size_t tb = (size_t)nsb * Q4E_RP_TILE_IQ16;
    const size_t wbytes = (size_t)((i1 - i0 + 15) >> 4) * tb;
    const int TB = (nb > 64 && wbytes <= 262144) ? 64 : (nb >= 768 ? 512 : nb);
    for (int b0 = 0; b0 < nb; b0 += TB) {
        int b1 = b0 + TB < nb ? b0 + TB : nb;
        for (int r = i0; r < i1; r += 16) {
            int nrows = i1 - r < 16 ? i1 - r : 16;
            const uint8_t *tile = kp + (size_t)(r >> 4) * tb;
            float *ob = out + r;
            int t0 = b0;
            for (; t0 + 4 < b1; t0 += 8) {
                int bn = b1 - t0 < 8 ? b1 - t0 : 8;
                q4e_rp512_iq16_tile(tile, nsb, nrows, V, t0, bn, ob, ldo, lut, bias, 8);
            }
            int rem = b1 - t0;
            if (rem == 1) q4e_rp512_iq16_tile(tile, nsb, nrows, V, t0, 1, ob, ldo, lut, bias, 1);
            else if (rem == 2) q4e_rp512_iq16_tile(tile, nsb, nrows, V, t0, 2, ob, ldo, lut, bias, 2);
            else if (rem == 3) q4e_rp512_iq16_tile(tile, nsb, nrows, V, t0, 3, ob, ldo, lut, bias, 3);
            else if (rem == 4) q4e_rp512_iq16_tile(tile, nsb, nrows, V, t0, 4, ob, ldo, lut, bias, 4);
        }
    }
}

// ---- AVX-512 VNNI: Q4_K (2432B 16x256 tile, 16 x NC register-blocked)
static inline __attribute__((always_inline)) void q4e_rp512_q4k_tile(
    const uint8_t *tile_base, int nsb, int nrows, const Q4eQxView *V, int t0, int bn,
    float *out_base, int ldo, const int NC) {
    const __m512i m0f = _mm512_set1_epi8(0x0f);
    if (NC == 1) {
        const int8_t *qx = V->qx + (size_t)t0 * V->qx_stride;
        const float *sx = V->sx + (size_t)t0 * V->sx_stride;
        const int32_t *s32 = V->sumx32 + (size_t)t0 * V->s32_stride;
        __m512 val = _mm512_setzero_ps();
        for (int s = 0; s < nsb; s++) {
            const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_Q4_K;
            __m512i I = _mm512_setzero_si512(), M = _mm512_setzero_si512();
            for (int g = 0; g < 8; g++) {
                const uint8_t *gp = o + 384 + (size_t)g * 256;
                int gg = (s << 3) + g;
                __m512i p0 = _mm512_setzero_si512(), p1 = _mm512_setzero_si512();
                const int8_t *xg = qx + (size_t)gg * 32;
                for (int c = 0; c < 4; c++) {
                    __m512i q = _mm512_load_si512((const void *)(gp + (size_t)c * 64));
                    p0 = _mm512_dpbusd_epi32(p0, _mm512_and_si512(q, m0f), q4e_rp_bc4_512(xg + c * 8));
                    p1 = _mm512_dpbusd_epi32(p1, _mm512_and_si512(_mm512_srli_epi16(q, 4), m0f), q4e_rp_bc4_512(xg + c * 8 + 4));
                }
                __m512i S = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(o + 128 + (size_t)g * 16)));
                __m512i Mn = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(o + 256 + (size_t)g * 16)));
                I = _mm512_add_epi32(I, _mm512_mullo_epi32(_mm512_add_epi32(p0, p1), S));
                M = _mm512_add_epi32(M, _mm512_mullo_epi32(Mn, _mm512_set1_epi32(s32[gg])));
            }
            __m512 xsv = _mm512_set1_ps(sx[s]);
            val = _mm512_fmadd_ps(_mm512_cvtepi32_ps(I), _mm512_mul_ps(_mm512_load_ps((const float *)o), xsv), val);
            val = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(M), _mm512_mul_ps(_mm512_load_ps((const float *)(o + 64)), xsv), val);
        }
        q4e_rp_store16_512(out_base + (size_t)t0 * ldo, val, nrows);
        return;
    }
    const int8_t *qxp[8];
    const float *sxp[8];
    const int32_t *sum32p[8];
    for (int t = 0; t < NC; t++) {
        int ti = t < bn ? t : 0;
        qxp[t] = V->qx + (size_t)(t0 + ti) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + ti) * V->sx_stride;
        sum32p[t] = V->sumx32 + (size_t)(t0 + ti) * V->s32_stride;
    }
    float acc[8][16] __attribute__((aligned(64)));
    __m512 val[8];
    if (NC >= 8) {
        for (int t = 0; t < NC; t++) _mm512_store_ps(acc[t], _mm512_setzero_ps());
    } else {
        for (int t = 0; t < NC; t++) val[t] = _mm512_setzero_ps();
    }
    for (int s = 0; s < nsb; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_Q4_K;
        __m512i I[8];
        for (int t = 0; t < NC; t++) I[t] = _mm512_setzero_si512();
        for (int g = 0; g < 8; g++) {
            const uint8_t *gp = o + 384 + (size_t)g * 256;
            int gg = (s << 3) + g;
            __m512i p[8];
            for (int t = 0; t < NC; t++) p[t] = _mm512_setzero_si512();
            for (int c = 0; c < 4; c++) {
                __m512i q = _mm512_load_si512((const void *)(gp + (size_t)c * 64));
                __m512i w0 = _mm512_and_si512(q, m0f);
                __m512i w1 = _mm512_and_si512(_mm512_srli_epi16(q, 4), m0f);
                size_t xoff = (size_t)gg * 32 + (size_t)c * 8;
                for (int t = 0; t < NC; t++) {
                    p[t] = _mm512_dpbusd_epi32(p[t], w0, q4e_rp_bc4_512(qxp[t] + xoff));
                    p[t] = _mm512_dpbusd_epi32(p[t], w1, q4e_rp_bc4_512(qxp[t] + xoff + 4));
                }
            }
            __m512i S = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(o + 128 + (size_t)g * 16)));
            for (int t = 0; t < NC; t++)
                I[t] = _mm512_add_epi32(I[t], _mm512_mullo_epi32(p[t], S));
        }
        __m512i M[8];
        for (int t = 0; t < NC; t++) M[t] = _mm512_setzero_si512();
        for (int g = 0; g < 8; g++) {
            int gg = (s << 3) + g;
            __m512i Mn = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(o + 256 + (size_t)g * 16)));
            for (int t = 0; t < NC; t++)
                M[t] = _mm512_add_epi32(M[t], _mm512_mullo_epi32(Mn, _mm512_set1_epi32(sum32p[t][gg])));
        }
        __m512 D = _mm512_load_ps((const float *)o);
        __m512 Dm = _mm512_load_ps((const float *)(o + 64));
        if (NC >= 8) {
            for (int t = 0; t < NC; t++) {
                __m512 xsv = _mm512_set1_ps(sxp[t][s]);
                __m512 v = _mm512_fmadd_ps(_mm512_cvtepi32_ps(I[t]), _mm512_mul_ps(D, xsv), _mm512_load_ps(acc[t]));
                v = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(M[t]), _mm512_mul_ps(Dm, xsv), v);
                _mm512_store_ps(acc[t], v);
            }
        } else {
            for (int t = 0; t < NC; t++) {
                __m512 xsv = _mm512_set1_ps(sxp[t][s]);
                val[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(I[t]), _mm512_mul_ps(D, xsv), val[t]);
                val[t] = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(M[t]), _mm512_mul_ps(Dm, xsv), val[t]);
            }
        }
    }
    for (int t = 0; t < NC; t++) {
        if (t < bn) q4e_rp_store16_512(out_base + (size_t)(t0 + t) * ldo, NC >= 8 ? _mm512_load_ps(acc[t]) : val[t], nrows);
    }
}

static void q4e_rp512_q4k_qx(const uint8_t *kp, int k, const Q4eQxView *V, float *out, int ldo,
                             int nb, int i0, int i1) {
    const int nsb = k >> 8;
    const size_t tb = (size_t)nsb * Q4E_RP_TILE_Q4_K;
    const size_t wbytes = (size_t)((i1 - i0 + 15) >> 4) * tb;
    const int TB = (nb > 64 && wbytes <= 262144) ? 64 : (nb >= 768 ? 512 : nb);
    for (int b0 = 0; b0 < nb; b0 += TB) {
        int b1 = b0 + TB < nb ? b0 + TB : nb;
        for (int r = i0; r < i1; r += 16) {
            int nrows = i1 - r < 16 ? i1 - r : 16;
            const uint8_t *tile = kp + (size_t)(r >> 4) * tb;
            float *ob = out + r;
            int t0 = b0;
            for (; t0 + 4 < b1; t0 += 8) {
                int bn = b1 - t0 < 8 ? b1 - t0 : 8;
                q4e_rp512_q4k_tile(tile, nsb, nrows, V, t0, bn, ob, ldo, 8);
            }
            int rem = b1 - t0;
            if (rem == 1) q4e_rp512_q4k_tile(tile, nsb, nrows, V, t0, 1, ob, ldo, 1);
            else if (rem == 2) q4e_rp512_q4k_tile(tile, nsb, nrows, V, t0, 2, ob, ldo, 2);
            else if (rem == 3) q4e_rp512_q4k_tile(tile, nsb, nrows, V, t0, 3, ob, ldo, 3);
            else if (rem == 4) q4e_rp512_q4k_tile(tile, nsb, nrows, V, t0, 4, ob, ldo, 4);
        }
    }
}

// ---- AVX-512 VNNI: Q5_K (2944B 16x256 tile, 16 x NC register-blocked, vpmovm2b high bit!)
static inline __attribute__((always_inline)) void q4e_rp512_q5k_tile(
    const uint8_t *tile_base, int nsb, int nrows, const Q4eQxView *V, int t0, int bn,
    float *out_base, int ldo, const int NC) {
    const __m512i m0f = _mm512_set1_epi8(0x0f);
    const __m512i b16 = _mm512_set1_epi8(16);
    if (NC == 1) {
        const int8_t *qx = V->qx + (size_t)t0 * V->qx_stride;
        const float *sx = V->sx + (size_t)t0 * V->sx_stride;
        const int32_t *s32 = V->sumx32 + (size_t)t0 * V->s32_stride;
        __m512 val = _mm512_setzero_ps();
        for (int s = 0; s < nsb; s++) {
            const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_Q5_K;
            const uint64_t *qhp = (const uint64_t *)(o + 2432);
            __m512i I = _mm512_setzero_si512(), M = _mm512_setzero_si512();
            for (int g = 0; g < 8; g++) {
                const uint8_t *gp = o + 384 + (size_t)g * 256;
                const uint64_t *qhg = qhp + (size_t)g * 8;
                int gg = (s << 3) + g;
                __m512i p0 = _mm512_setzero_si512(), p1 = _mm512_setzero_si512();
                const int8_t *xg = qx + (size_t)gg * 32;
                for (int c = 0; c < 4; c++) {
                    __m512i q = _mm512_load_si512((const void *)(gp + (size_t)c * 64));
                    __m512i lo = _mm512_and_si512(q, m0f);
                    __m512i hi = _mm512_and_si512(_mm512_srli_epi16(q, 4), m0f);
                    __m512i w0 = _mm512_or_si512(lo, _mm512_and_si512(_mm512_movm_epi8((__mmask64)qhg[2 * c]),     b16));
                    __m512i w1 = _mm512_or_si512(hi, _mm512_and_si512(_mm512_movm_epi8((__mmask64)qhg[2 * c + 1]), b16));
                    p0 = _mm512_dpbusd_epi32(p0, w0, q4e_rp_bc4_512(xg + c * 8));
                    p1 = _mm512_dpbusd_epi32(p1, w1, q4e_rp_bc4_512(xg + c * 8 + 4));
                }
                __m512i S = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(o + 128 + (size_t)g * 16)));
                __m512i Mn = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(o + 256 + (size_t)g * 16)));
                I = _mm512_add_epi32(I, _mm512_mullo_epi32(_mm512_add_epi32(p0, p1), S));
                M = _mm512_add_epi32(M, _mm512_mullo_epi32(Mn, _mm512_set1_epi32(s32[gg])));
            }
            __m512 xsv = _mm512_set1_ps(sx[s]);
            val = _mm512_fmadd_ps(_mm512_cvtepi32_ps(I), _mm512_mul_ps(_mm512_load_ps((const float *)o), xsv), val);
            val = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(M), _mm512_mul_ps(_mm512_load_ps((const float *)(o + 64)), xsv), val);
        }
        q4e_rp_store16_512(out_base + (size_t)t0 * ldo, val, nrows);
        return;
    }
    const int8_t *qxp[8];
    const float *sxp[8];
    const int32_t *sum32p[8];
    for (int t = 0; t < NC; t++) {
        int ti = t < bn ? t : 0;
        qxp[t] = V->qx + (size_t)(t0 + ti) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + ti) * V->sx_stride;
        sum32p[t] = V->sumx32 + (size_t)(t0 + ti) * V->s32_stride;
    }
    float acc[8][16] __attribute__((aligned(64)));
    __m512 val[8];
    if (NC >= 8) {
        for (int t = 0; t < NC; t++) _mm512_store_ps(acc[t], _mm512_setzero_ps());
    } else {
        for (int t = 0; t < NC; t++) val[t] = _mm512_setzero_ps();
    }
    for (int s = 0; s < nsb; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_Q5_K;
        const uint64_t *qhp = (const uint64_t *)(o + 2432);
        __m512i I[8];
        for (int t = 0; t < NC; t++) I[t] = _mm512_setzero_si512();
        for (int g = 0; g < 8; g++) {
            const uint8_t *gp = o + 384 + (size_t)g * 256;
            const uint64_t *qhg = qhp + (size_t)g * 8;
            int gg = (s << 3) + g;
            __m512i p[8];
            for (int t = 0; t < NC; t++) p[t] = _mm512_setzero_si512();
            for (int c = 0; c < 4; c++) {
                __m512i q = _mm512_load_si512((const void *)(gp + (size_t)c * 64));
                __m512i lo = _mm512_and_si512(q, m0f);
                __m512i hi = _mm512_and_si512(_mm512_srli_epi16(q, 4), m0f);
                __m512i w0 = _mm512_mask_add_epi8(lo, (__mmask64)qhg[2 * c],     lo, b16);
                __m512i w1 = _mm512_mask_add_epi8(hi, (__mmask64)qhg[2 * c + 1], hi, b16);
                size_t xoff = (size_t)gg * 32 + (size_t)c * 8;
                for (int t = 0; t < NC; t++) {
                    p[t] = _mm512_dpbusd_epi32(p[t], w0, q4e_rp_bc4_512(qxp[t] + xoff));
                    p[t] = _mm512_dpbusd_epi32(p[t], w1, q4e_rp_bc4_512(qxp[t] + xoff + 4));
                }
            }
            __m512i S = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(o + 128 + (size_t)g * 16)));
            for (int t = 0; t < NC; t++)
                I[t] = _mm512_add_epi32(I[t], _mm512_mullo_epi32(p[t], S));
        }
        __m512i M[8];
        for (int t = 0; t < NC; t++) M[t] = _mm512_setzero_si512();
        for (int g = 0; g < 8; g++) {
            int gg = (s << 3) + g;
            __m512i Mn = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(o + 256 + (size_t)g * 16)));
            for (int t = 0; t < NC; t++)
                M[t] = _mm512_add_epi32(M[t], _mm512_mullo_epi32(Mn, _mm512_set1_epi32(sum32p[t][gg])));
        }
        __m512 D = _mm512_load_ps((const float *)o);
        __m512 Dm = _mm512_load_ps((const float *)(o + 64));
        if (NC >= 8) {
            for (int t = 0; t < NC; t++) {
                __m512 xsv = _mm512_set1_ps(sxp[t][s]);
                __m512 v = _mm512_fmadd_ps(_mm512_cvtepi32_ps(I[t]), _mm512_mul_ps(D, xsv), _mm512_load_ps(acc[t]));
                v = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(M[t]), _mm512_mul_ps(Dm, xsv), v);
                _mm512_store_ps(acc[t], v);
            }
        } else {
            for (int t = 0; t < NC; t++) {
                __m512 xsv = _mm512_set1_ps(sxp[t][s]);
                val[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(I[t]), _mm512_mul_ps(D, xsv), val[t]);
                val[t] = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(M[t]), _mm512_mul_ps(Dm, xsv), val[t]);
            }
        }
    }
    for (int t = 0; t < NC; t++) {
        if (t < bn) q4e_rp_store16_512(out_base + (size_t)(t0 + t) * ldo, NC >= 8 ? _mm512_load_ps(acc[t]) : val[t], nrows);
    }
}

static void q4e_rp512_q5k_qx(const uint8_t *kp, int k, const Q4eQxView *V, float *out, int ldo,
                             int nb, int i0, int i1) {
    const int nsb = k >> 8;
    const size_t tb = (size_t)nsb * Q4E_RP_TILE_Q5_K;
    // L2-tile tokens: TB=64 when weight slice fits in L2 (MoE), TB=512 for large dense projections!
    const size_t wbytes = (size_t)((i1 - i0 + 15) >> 4) * tb;
    const int TB = (nb > 64 && wbytes <= 262144) ? 64 : ((nb >= 768 && (i1 - i0) >= 256) ? 512 : nb);
    for (int b0 = 0; b0 < nb; b0 += TB) {
        int b1 = b0 + TB < nb ? b0 + TB : nb;
        for (int r = i0; r < i1; r += 16) {
            int nrows = i1 - r < 16 ? i1 - r : 16;
            const uint8_t *tile = kp + (size_t)(r >> 4) * tb;
            float *ob = out + r;
            int t0 = b0;
            for (; t0 + 4 < b1; t0 += 8) {
                int bn = b1 - t0 < 8 ? b1 - t0 : 8;
                q4e_rp512_q5k_tile(tile, nsb, nrows, V, t0, bn, ob, ldo, 8);
            }
            int rem = b1 - t0;
            if (rem == 1) q4e_rp512_q5k_tile(tile, nsb, nrows, V, t0, 1, ob, ldo, 1);
            else if (rem == 2) q4e_rp512_q5k_tile(tile, nsb, nrows, V, t0, 2, ob, ldo, 2);
            else if (rem == 3) q4e_rp512_q5k_tile(tile, nsb, nrows, V, t0, 3, ob, ldo, 3);
            else if (rem == 4) q4e_rp512_q5k_tile(tile, nsb, nrows, V, t0, 4, ob, ldo, 4);
        }
    }
}

// ---- AVX-512 VNNI: Q6_K (3392B 16x256 tile, 16 x NC register-blocked)
static inline __attribute__((always_inline)) void q4e_rp512_q6k_tile(
    const uint8_t *tile_base, int nsb, int nrows, const Q4eQxView *V, int t0, int bn,
    float *out_base, int ldo, const int NC) {
    const __m512i m0f = _mm512_set1_epi8(0x0f);
    const __m512i m30 = _mm512_set1_epi8(0x30);
    const int8_t *qxp[8];
    const float *sxp[8];
    const int32_t *sum16p[8];
    for (int t = 0; t < NC; t++) {
        int ti = t < bn ? t : 0;
        qxp[t] = V->qx + (size_t)(t0 + ti) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + ti) * V->sx_stride;
        sum16p[t] = V->sumx16 + (size_t)(t0 + ti) * V->s16_stride;
    }
    float acc[8][16] __attribute__((aligned(64)));
    __m512 val[8];
    if (NC >= 8) {
        for (int t = 0; t < NC; t++) _mm512_store_ps(acc[t], _mm512_setzero_ps());
    } else {
        for (int t = 0; t < NC; t++) val[t] = _mm512_setzero_ps();
    }
    for (int s = 0; s < nsb; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_Q6_K;
        __m512i I[8];
        for (int t = 0; t < NC; t++) I[t] = _mm512_setzero_si512();
        for (int g = 0; g < 8; g++) {
            const uint8_t *qlp = o + 320 + (size_t)g * 256;
            const uint8_t *qhp = o + 2368 + (size_t)g * 128;
            for (int h = 0; h < 2; h++) {
                int sg = (s << 4) + (g << 1) + h;
                __m512i p[8];
                for (int t = 0; t < NC; t++)
                    p[t] = _mm512_set1_epi32(-32 * sum16p[t][sg]);
                __m512i h2 = _mm512_load_si512((const void *)(qhp + (size_t)h * 64));
                size_t xoff = (size_t)sg * 16;
                {
                    __m512i q0 = _mm512_load_si512((const void *)(qlp + (size_t)h * 128));
                    __m512i w0 = _mm512_or_si512(_mm512_and_si512(q0, m0f), _mm512_and_si512(_mm512_slli_epi16(h2, 4), m30));
                    __m512i w1 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(q0, 4), m0f), _mm512_and_si512(_mm512_slli_epi16(h2, 2), m30));
                    for (int t = 0; t < NC; t++) {
                        const int8_t *xt = qxp[t] + xoff;
                        p[t] = _mm512_dpbusd_epi32(p[t], w0, q4e_rp_bc4_512(xt));
                        p[t] = _mm512_dpbusd_epi32(p[t], w1, q4e_rp_bc4_512(xt + 4));
                    }
                }
                {
                    __m512i q1 = _mm512_load_si512((const void *)(qlp + (size_t)h * 128 + 64));
                    __m512i w2 = _mm512_or_si512(_mm512_and_si512(q1, m0f), _mm512_and_si512(h2, m30));
                    __m512i w3 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(q1, 4), m0f), _mm512_and_si512(_mm512_srli_epi16(h2, 2), m30));
                    for (int t = 0; t < NC; t++) {
                        const int8_t *xt = qxp[t] + xoff + 8;
                        p[t] = _mm512_dpbusd_epi32(p[t], w2, q4e_rp_bc4_512(xt));
                        p[t] = _mm512_dpbusd_epi32(p[t], w3, q4e_rp_bc4_512(xt + 4));
                    }
                }
                __m512i S = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(o + 64 + (size_t)((g << 1) + h) * 16)));
                for (int t = 0; t < NC; t++)
                    I[t] = _mm512_add_epi32(I[t], _mm512_mullo_epi32(p[t], S));
            }
        }
        __m512 D = _mm512_load_ps((const float *)o);
        if (NC >= 8) {
            for (int t = 0; t < NC; t++) {
                __m512 ds = _mm512_mul_ps(D, _mm512_set1_ps(sxp[t][s]));
                _mm512_store_ps(acc[t], _mm512_fmadd_ps(_mm512_cvtepi32_ps(I[t]), ds, _mm512_load_ps(acc[t])));
            }
        } else {
            for (int t = 0; t < NC; t++) {
                __m512 ds = _mm512_mul_ps(D, _mm512_set1_ps(sxp[t][s]));
                val[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(I[t]), ds, val[t]);
            }
        }
    }
    for (int t = 0; t < NC; t++) {
        if (t < bn) q4e_rp_store16_512(out_base + (size_t)(t0 + t) * ldo, NC >= 8 ? _mm512_load_ps(acc[t]) : val[t], nrows);
    }
}

static void q4e_rp512_q6k_qx(const uint8_t *kp, int k, const Q4eQxView *V, float *out, int ldo,
                             int nb, int i0, int i1) {
    const int nsb = k >> 8;
    const size_t tb = (size_t)nsb * Q4E_RP_TILE_Q6_K;
    const size_t wbytes = (size_t)((i1 - i0 + 15) >> 4) * tb;
    const int TB = (nb > 64 && wbytes <= 262144) ? 64 : (nb >= 768 ? 512 : nb);
    for (int b0 = 0; b0 < nb; b0 += TB) {
        int b1 = b0 + TB < nb ? b0 + TB : nb;
        for (int r = i0; r < i1; r += 16) {
            int nrows = i1 - r < 16 ? i1 - r : 16;
            const uint8_t *tile = kp + (size_t)(r >> 4) * tb;
            float *ob = out + r;
            int t0 = b0;
            for (; t0 + 4 < b1; t0 += 8) {
                int bn = b1 - t0 < 8 ? b1 - t0 : 8;
                q4e_rp512_q6k_tile(tile, nsb, nrows, V, t0, bn, ob, ldo, 8);
            }
            int rem = b1 - t0;
            if (rem == 1) q4e_rp512_q6k_tile(tile, nsb, nrows, V, t0, 1, ob, ldo, 1);
            else if (rem == 2) q4e_rp512_q6k_tile(tile, nsb, nrows, V, t0, 2, ob, ldo, 2);
            else if (rem == 3) q4e_rp512_q6k_tile(tile, nsb, nrows, V, t0, 3, ob, ldo, 3);
            else if (rem == 4) q4e_rp512_q6k_tile(tile, nsb, nrows, V, t0, 4, ob, ldo, 4);
        }
    }
}

// ---- AVX-512 VNNI: Q8_0 (576B 16x32 tile, 16 x NC register-blocked, ZERO unpack!)
static inline __attribute__((always_inline)) void q4e_rp512_q8_0_tile(
    const uint8_t *tile_base, int ng, int nrows, const Q4eQxView *V, int t0, int bn,
    float *out_base, int ldo, const int NC) {
    if (NC == 1) {
        const int8_t *qx = V->qx + (size_t)t0 * V->qx_stride;
        const float *sx = V->sx + (size_t)t0 * V->sx_stride;
        const int32_t *s32 = V->sumx32 + (size_t)t0 * V->s32_stride;
        __m512 val = _mm512_setzero_ps();
        for (int g = 0; g < ng; g++) {
            const uint8_t *o = tile_base + (size_t)g * Q4E_RP_TILE_Q8_0;
            const uint8_t *wup = o + 64;
            __m512i p0 = _mm512_set1_epi32(-128 * s32[g]), p1 = _mm512_setzero_si512();
            const int8_t *xg = qx + (size_t)g * 32;
            for (int c = 0; c < 8; c += 2) {
                p0 = _mm512_dpbusd_epi32(p0, _mm512_load_si512((const void *)(wup + (size_t)c * 64)), q4e_rp_bc4_512(xg + c * 4));
                p1 = _mm512_dpbusd_epi32(p1, _mm512_load_si512((const void *)(wup + (size_t)(c + 1) * 64)), q4e_rp_bc4_512(xg + c * 4 + 4));
            }
            val = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(p0, p1)),
                                  _mm512_mul_ps(_mm512_load_ps((const float *)o), _mm512_set1_ps(sx[g])), val);
        }
        q4e_rp_store16_512(out_base + (size_t)t0 * ldo, val, nrows);
        return;
    }
    const int8_t *qxp[12];
    const float *sxp[12];
    const int32_t *sum32p[12];
    for (int t = 0; t < NC; t++) {
        int ti = t < bn ? t : 0;
        qxp[t] = V->qx + (size_t)(t0 + ti) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + ti) * V->sx_stride;
        sum32p[t] = V->sumx32 + (size_t)(t0 + ti) * V->s32_stride;
    }
    __m512 val[12];
    for (int t = 0; t < NC; t++) val[t] = _mm512_setzero_ps();
    for (int g = 0; g < ng; g++) {
        const uint8_t *o = tile_base + (size_t)g * Q4E_RP_TILE_Q8_0;
        __m512 D = _mm512_load_ps((const float *)o);
        const uint8_t *wup = o + 64;
        __m512i p[12];
        for (int t = 0; t < NC; t++)
            p[t] = _mm512_set1_epi32(-128 * sum32p[t][g]);
        for (int c = 0; c < 8; c++) {
            __m512i w = _mm512_load_si512((const void *)(wup + (size_t)c * 64));
            size_t xoff = (size_t)g * 32 + (size_t)c * 4;
            for (int t = 0; t < NC; t++)
                p[t] = _mm512_dpbusd_epi32(p[t], w, q4e_rp_bc4_512(qxp[t] + xoff));
        }
        for (int t = 0; t < NC; t++) {
            __m512 ds = _mm512_mul_ps(D, _mm512_set1_ps(sxp[t][g]));
            val[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p[t]), ds, val[t]);
        }
    }
    for (int t = 0; t < NC; t++) {
        if (t < bn) q4e_rp_store16_512(out_base + (size_t)(t0 + t) * ldo, val[t], nrows);
    }
}

// L1-tiled K-chunk helper for AVX-512 VNNI Q8_0 (accumulates g0..g1 into acc[a_off..a_off+NC-1][0..15]).
static inline __attribute__((always_inline)) void q4e_rp512_q8_0_kchunk(
    const uint8_t *tile_base, int g0, int g1, const Q4eQxView *V, int t0, int bn,
    float acc[][16], int a_off, const int NC) {
    const int8_t *qxp[12];
    const float *sxp[12];
    const int32_t *sum32p[12];
    for (int t = 0; t < NC; t++) {
        int ti = t < bn ? t : 0;
        qxp[t] = V->qx + (size_t)(t0 + ti) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + ti) * V->sx_stride;
        sum32p[t] = V->sumx32 + (size_t)(t0 + ti) * V->s32_stride;
    }
    __m512 val[12];
    for (int t = 0; t < NC; t++) val[t] = _mm512_loadu_ps(acc[a_off + t]);
    for (int g = g0; g < g1; g++) {
        const uint8_t *o = tile_base + (size_t)g * Q4E_RP_TILE_Q8_0;
        __m512 D = _mm512_load_ps((const float *)o);
        const uint8_t *wup = o + 64;
        __m512i p[12];
        for (int t = 0; t < NC; t++)
            p[t] = _mm512_set1_epi32(-128 * sum32p[t][g]);
        for (int c = 0; c < 8; c++) {
            __m512i w = _mm512_load_si512((const void *)(wup + (size_t)c * 64));
            size_t xoff = (size_t)g * 32 + (size_t)c * 4;
            for (int t = 0; t < NC; t++)
                p[t] = _mm512_dpbusd_epi32(p[t], w, q4e_rp_bc4_512(qxp[t] + xoff));
        }
        for (int t = 0; t < NC; t++) {
            __m512 ds = _mm512_mul_ps(D, _mm512_set1_ps(sxp[t][g]));
            val[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p[t]), ds, val[t]);
        }
    }
    for (int t = 0; t < NC; t++) {
        if (t < bn) _mm512_storeu_ps(acc[a_off + t], val[t]);
    }
}

static int q4e_rp512_q8_0_kslice(const uint8_t *kp, int k, int tile_idx, int g0, int g1,
                                 const Q4eQxView *V, int nb, int nrows, float *out, int ldo) {
    if (!q4e_vnni_enabled()) return 0;
    const int ng = k >> 5;
    const size_t tb = (size_t)ng * Q4E_RP_TILE_Q8_0;
    const uint8_t *tile = kp + (size_t)tile_idx * tb;
    float acc[32][16] __attribute__((aligned(64)));
    for (int tb0 = 0; tb0 < nb; tb0 += 32) {
        int tbn = nb - tb0 < 32 ? nb - tb0 : 32;
        memset(acc, 0, (size_t)tbn * 16 * sizeof(float));
        int to = 0;
        for (; to + 4 < tbn; to += 8) {
            int bn = tbn - to < 8 ? tbn - to : 8;
            q4e_rp512_q8_0_kchunk(tile, g0, g1, V, tb0 + to, bn, acc, to, 8);
        }
        int rem = tbn - to;
        if (rem == 1) q4e_rp512_q8_0_kchunk(tile, g0, g1, V, tb0 + to, 1, acc, to, 1);
        else if (rem == 2) q4e_rp512_q8_0_kchunk(tile, g0, g1, V, tb0 + to, 2, acc, to, 2);
        else if (rem == 3) q4e_rp512_q8_0_kchunk(tile, g0, g1, V, tb0 + to, 3, acc, to, 3);
        else if (rem == 4) q4e_rp512_q8_0_kchunk(tile, g0, g1, V, tb0 + to, 4, acc, to, 4);
        for (int t = 0; t < tbn; t++)
            memcpy(out + (size_t)(tb0 + t) * ldo, acc[t], (size_t)nrows * sizeof(float));
    }
    return 1;
}

static void q4e_rp512_q8_0_qx(const uint8_t *kp, int k, const Q4eQxView *V, float *out, int ldo,
                              int nb, int i0, int i1) {
    const int ng = k >> 5;
    const size_t tb = (size_t)ng * Q4E_RP_TILE_Q8_0;
    if (nb <= 8 || ng <= 40) {
        for (int r = i0; r < i1; r += 16) {
            int nrows = i1 - r < 16 ? i1 - r : 16;
            const uint8_t *tile = kp + (size_t)(r >> 4) * tb;
            float *ob = out + r;
            int t0 = 0;
            for (; t0 + 4 < nb; t0 += 8) {
                int bn = nb - t0 < 8 ? nb - t0 : 8;
                q4e_rp512_q8_0_tile(tile, ng, nrows, V, t0, bn, ob, ldo, 8);
            }
            int rem = nb - t0;
            if (rem == 1) q4e_rp512_q8_0_tile(tile, ng, nrows, V, t0, 1, ob, ldo, 1);
            else if (rem == 2) q4e_rp512_q8_0_tile(tile, ng, nrows, V, t0, 2, ob, ldo, 2);
            else if (rem == 3) q4e_rp512_q8_0_tile(tile, ng, nrows, V, t0, 3, ob, ldo, 3);
            else if (rem == 4) q4e_rp512_q8_0_tile(tile, ng, nrows, V, t0, 4, ob, ldo, 4);
        }
        return;
    }
    // L1-tiled zero-spill Q8_0 GEMM: G_BLK=40 (23 KiB) stays 100% in L1d across T_BLK=64 (8x8 zero-spill: +40% vs NC=12!)
    const int G_BLK = 40;
    const int T_BLK = 64;
    float acc[64][16] __attribute__((aligned(64)));
    for (int r = i0; r < i1; r += 16) {
        int nrows = i1 - r < 16 ? i1 - r : 16;
        const uint8_t *tile = kp + (size_t)(r >> 4) * tb;
        float *ob = out + r;
        for (int tb0 = 0; tb0 < nb; tb0 += T_BLK) {
            int tbn = nb - tb0 < T_BLK ? nb - tb0 : T_BLK;
            memset(acc, 0, (size_t)tbn * 16 * sizeof(float));
            for (int g0 = 0; g0 < ng; g0 += G_BLK) {
                int g1 = g0 + G_BLK < ng ? g0 + G_BLK : ng;
                int to = 0;
                for (; to + 4 < tbn; to += 8) {
                    int bn = tbn - to < 8 ? tbn - to : 8;
                    q4e_rp512_q8_0_kchunk(tile, g0, g1, V, tb0 + to, bn, acc, to, 8);
                }
                int rem = tbn - to;
                if (rem == 1) q4e_rp512_q8_0_kchunk(tile, g0, g1, V, tb0 + to, 1, acc, to, 1);
                else if (rem == 2) q4e_rp512_q8_0_kchunk(tile, g0, g1, V, tb0 + to, 2, acc, to, 2);
                else if (rem == 3) q4e_rp512_q8_0_kchunk(tile, g0, g1, V, tb0 + to, 3, acc, to, 3);
                else if (rem == 4) q4e_rp512_q8_0_kchunk(tile, g0, g1, V, tb0 + to, 4, acc, to, 4);
            }
            for (int t = 0; t < tbn; t++)
                q4e_rp_store16_512(ob + (size_t)(tb0 + t) * ldo, _mm512_load_ps(acc[t]), nrows);
        }
    }
}

static inline __m512 q4e_rp512_e8m0_half(const uint8_t *ep) {
    __m512i ev = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)ep));
    __mmask16 lt2 = _mm512_cmplt_epu32_mask(ev, _mm512_set1_epi32(2));
    __m512i norm = _mm512_slli_epi32(_mm512_sub_epi32(ev, _mm512_set1_epi32(1)), 23);
    __m512i den = _mm512_sllv_epi32(_mm512_set1_epi32(0x00200000), ev);
    return _mm512_castsi512_ps(_mm512_mask_mov_epi32(norm, lt2, den));
}

static inline __attribute__((always_inline)) void q4e_rp512_mxfp4_tile(
    const uint8_t *tile, int ng, int nrows, const Q4eQxView *V, int t0, int bn,
    float *ob, int ldo, int C_BN) {
    const __m512i m0f = _mm512_set1_epi8(0x0f);
    const __m128i lut128 = _mm_add_epi8(_mm_loadu_si128((const __m128i *)kvalues_mxfp4), _mm_set1_epi8(12));
    const __m512i lut = _mm512_broadcast_i32x4(lut128);
    __m512 acc[12];
    const int8_t *qxp[12];
    const float *sxp[12];
    const int32_t *s32p[12];
    for (int t = 0; t < C_BN; t++) {
        acc[t] = _mm512_setzero_ps();
        int idx = t < bn ? (t0 + t) : t0;
        qxp[t] = V->qx + (size_t)idx * V->qx_stride;
        sxp[t] = V->sx + (size_t)idx * V->sx_stride;
        s32p[t] = V->sumx32 + (size_t)idx * V->s32_stride;
    }
    for (int g = 0; g < ng; g++) {
        const uint8_t *gt = tile + (size_t)g * Q4E_RP_TILE_MXFP4;
        __m512 dvec = q4e_rp512_e8m0_half(gt);
        const uint8_t *qs = gt + 16;
        __m512i dp[12];
        for (int t = 0; t < C_BN; t++) dp[t] = _mm512_setzero_si512();
        for (int c = 0; c < 4; c++) {
            __m512i raw = _mm512_loadu_si512((const void *)(qs + (size_t)c * 64));
            __m512i wu_lo = _mm512_shuffle_epi8(lut, _mm512_and_si512(raw, m0f));
            __m512i wu_hi = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(raw, 4), m0f));
            int off = g * 32 + c * 8;
            for (int t = 0; t < C_BN; t++) {
                dp[t] = _mm512_dpbusd_epi32(dp[t], wu_lo, q4e_rp_bc4_512(qxp[t] + off));
                dp[t] = _mm512_dpbusd_epi32(dp[t], wu_hi, q4e_rp_bc4_512(qxp[t] + off + 4));
            }
        }
        for (int t = 0; t < C_BN; t++) {
            __m512i dot = _mm512_sub_epi32(dp[t], _mm512_set1_epi32(12 * s32p[t][g]));
            __m512 ds = _mm512_mul_ps(dvec, _mm512_set1_ps(sxp[t][g]));
            acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), ds, acc[t]);
        }
    }
    for (int t = 0; t < C_BN; t++)
        if (t < bn) q4e_rp_store16_512(ob + (size_t)(t0 + t) * ldo, acc[t], nrows);
}

static void q4e_rp512_mxfp4_qx(const uint8_t *kp, int k, const Q4eQxView *V, float *out, int ldo,
                               int nb, int i0, int i1) {
    const int ng = k >> 5;
    const size_t tb = (size_t)ng * Q4E_RP_TILE_MXFP4;
    const size_t wbytes = (size_t)((i1 - i0 + 15) >> 4) * tb;
    const int TB = (nb > 96 && wbytes <= 262144) ? 96 : (nb >= 768 ? 512 : nb);
    for (int b0 = 0; b0 < nb; b0 += TB) {
        int b1 = b0 + TB < nb ? b0 + TB : nb;
        for (int r = i0; r < i1; r += 16) {
            int nrows = i1 - r < 16 ? i1 - r : 16;
            const uint8_t *tile = kp + (size_t)(r >> 4) * tb;
            float *ob = out + r;
            int t0 = b0;
            for (; t0 + 8 < b1; t0 += 12) {
                int bn = b1 - t0 < 12 ? b1 - t0 : 12;
                q4e_rp512_mxfp4_tile(tile, ng, nrows, V, t0, bn, ob, ldo, 12);
            }
            int rem = b1 - t0;
            if (rem >= 5) q4e_rp512_mxfp4_tile(tile, ng, nrows, V, t0, rem, ob, ldo, 8);
            else if (rem == 1) q4e_rp512_mxfp4_tile(tile, ng, nrows, V, t0, 1, ob, ldo, 1);
            else if (rem == 2) q4e_rp512_mxfp4_tile(tile, ng, nrows, V, t0, 2, ob, ldo, 2);
            else if (rem == 3) q4e_rp512_mxfp4_tile(tile, ng, nrows, V, t0, 3, ob, ldo, 3);
            else if (rem == 4) q4e_rp512_mxfp4_tile(tile, ng, nrows, V, t0, 4, ob, ldo, 4);
        }
    }
}

static int q4e_rp_dispatch_qx(int type, const uint8_t *kp, int k, const Q4eQxView *V,
                              float *out, int ldo, int nb, int i0, int i1) {
    if (!kp || !q4e_vnni_enabled() || (i0 & 15) != 0) return 0;
    switch (type) {
    case GGML_IQ4_XS:  q4e_rp512_iq4_qx(kp, k, V, out, ldo, nb, i0, i1, 0); return 1;
    case GGML_IQ3_XXS: q4e_rp512_iq4_qx(kp, k, V, out, ldo, nb, i0, i1, 1); return 1;
    case GGML_IQ3_S:   q4e_rp512_iq4_qx(kp, k, V, out, ldo, nb, i0, i1, 2); return 1;
    case GGML_IQ2_XXS: q4e_rp512_iq4_qx(kp, k, V, out, ldo, nb, i0, i1, 3); return 1;
    case GGML_IQ2_XS:
    case GGML_IQ2_S:   q4e_rp512_iq16_qx(kp, k, V, out, ldo, nb, i0, i1, 0); return 1;
    case GGML_IQ1_M:   q4e_rp512_iq16_qx(kp, k, V, out, ldo, nb, i0, i1, 1); return 1;
    case GGML_Q4_K:    q4e_rp512_q4k_qx(kp, k, V, out, ldo, nb, i0, i1); return 1;
    case GGML_Q5_K:    q4e_rp512_q5k_qx(kp, k, V, out, ldo, nb, i0, i1); return 1;
    case GGML_Q6_K:    q4e_rp512_q6k_qx(kp, k, V, out, ldo, nb, i0, i1); return 1;
    case GGML_Q8_0:    q4e_rp512_q8_0_qx(kp, k, V, out, ldo, nb, i0, i1); return 1;
    case GGML_MXFP4:   q4e_rp512_mxfp4_qx(kp, k, V, out, ldo, nb, i0, i1); return 1;
    default: return 0;
    }
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__) && !defined(GWENEDEG_GENERIC)
// ============================================================================ AVX2 INT8 BACKEND (8 x NC)

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("no-associative-math")
#endif

static inline __m256i q4e_rp_bc4_256(const int8_t *p) {
    int32_t v;
    memcpy(&v, p, 4);
    return _mm256_set1_epi32(v);
}

static inline __m256i q4e_rp_dp256_u8i8(__m256i acc, __m256i u8, __m256i i8, __m256i ones) {
    return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(u8, i8), ones));
}

static inline __m256i q4e_rp_dp256_i8i8(__m256i acc, __m256i wi8, __m256i xi8, __m256i ones) {
    __m256i aw = _mm256_abs_epi8(wi8);
    __m256i sx = _mm256_sign_epi8(xi8, wi8);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones));
}

static inline __m256i q4e_rp_dp256_i8i8_aw(__m256i acc, __m256i aw, __m256i wi8, __m256i xi8, __m256i ones) {
    __m256i sx = _mm256_sign_epi8(xi8, wi8);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones));
}

static inline void q4e_rp_store8_256(float *dst, __m256 v, int nrows) {
    if (__builtin_expect(nrows >= 8, 1)) {
        _mm256_storeu_ps(dst, v);
    } else if (nrows > 0) {
        float tmp[8];
        _mm256_storeu_ps(tmp, v);
        for (int i = 0; i < nrows; i++) dst[i] = tmp[i];
    }
}

static inline __m256i q4e_rp256_mask32_to_b16(uint32_t mask) {
    const __m256i shuf = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i bitm = _mm256_setr_epi8(
        1,2,4,8,16,32,64,(char)128, 1,2,4,8,16,32,64,(char)128,
        1,2,4,8,16,32,64,(char)128, 1,2,4,8,16,32,64,(char)128);
    __m256i mv = _mm256_shuffle_epi8(_mm256_set1_epi32((int)mask), shuf);
    __m256i nz = _mm256_cmpeq_epi8(_mm256_and_si256(mv, bitm), _mm256_setzero_si256());
    return _mm256_andnot_si256(nz, _mm256_set1_epi8(16));
}

// ---- AVX2: IQ4_XS (no-spill L1 K-blocked 8x6 + clean small-batch 8x1..4, 0-ULP bit-exact)
static void __attribute__((noinline)) q4e_rp256_iq4xs_k6(
    const uint8_t *tile_base, int s0, int s1, int h, const Q4eQxView *V, int t0,
    float acc[32][16], int a_off) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)kvalues_iq4nl));
    const __m256i lut_abs = _mm256_abs_epi8(lut);
    const int8_t *q0 = V->qx + (size_t)(t0 + 0) * V->qx_stride, *q1 = V->qx + (size_t)(t0 + 1) * V->qx_stride;
    const int8_t *q2 = V->qx + (size_t)(t0 + 2) * V->qx_stride, *q3 = V->qx + (size_t)(t0 + 3) * V->qx_stride;
    const int8_t *q4 = V->qx + (size_t)(t0 + 4) * V->qx_stride, *q5 = V->qx + (size_t)(t0 + 5) * V->qx_stride;
    const float *s0p = V->sx + (size_t)(t0 + 0) * V->sx_stride, *s1p = V->sx + (size_t)(t0 + 1) * V->sx_stride;
    const float *s2p = V->sx + (size_t)(t0 + 2) * V->sx_stride, *s3p = V->sx + (size_t)(t0 + 3) * V->sx_stride;
    const float *s4p = V->sx + (size_t)(t0 + 4) * V->sx_stride, *s5p = V->sx + (size_t)(t0 + 5) * V->sx_stride;
    for (int s = s0; s < s1; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_IQ4_XS;
        int32_t Ibuf[6][8] __attribute__((aligned(32)));
        memset(Ibuf, 0, sizeof(Ibuf));
        for (int g = 0; g < 8; g++) {
            const uint8_t *gp = o + 192 + (size_t)g * 256 + (size_t)h * 32;
            int gg = (s << 3) + g;
            __m256i p0 = _mm256_setzero_si256(), p1 = _mm256_setzero_si256(), p2 = _mm256_setzero_si256();
            __m256i p3 = _mm256_setzero_si256(), p4 = _mm256_setzero_si256(), p5 = _mm256_setzero_si256();
            for (int c = 0; c < 4; c++) {
                __m256i q = _mm256_load_si256((const __m256i *)(gp + (size_t)c * 64));
                __m256i ia = _mm256_and_si256(q, m0f);
                __m256i w0 = _mm256_shuffle_epi8(lut, ia), aw0 = _mm256_shuffle_epi8(lut_abs, ia);
                size_t xo = (size_t)gg * 32 + (size_t)c * 8;
                p0 = q4e_rp_dp256_i8i8_aw(p0, aw0, w0, q4e_rp_bc4_256(q0 + xo), ones);
                p1 = q4e_rp_dp256_i8i8_aw(p1, aw0, w0, q4e_rp_bc4_256(q1 + xo), ones);
                p2 = q4e_rp_dp256_i8i8_aw(p2, aw0, w0, q4e_rp_bc4_256(q2 + xo), ones);
                p3 = q4e_rp_dp256_i8i8_aw(p3, aw0, w0, q4e_rp_bc4_256(q3 + xo), ones);
                p4 = q4e_rp_dp256_i8i8_aw(p4, aw0, w0, q4e_rp_bc4_256(q4 + xo), ones);
                p5 = q4e_rp_dp256_i8i8_aw(p5, aw0, w0, q4e_rp_bc4_256(q5 + xo), ones);
                __m256i ib = _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f);
                __m256i w1 = _mm256_shuffle_epi8(lut, ib), aw1 = _mm256_shuffle_epi8(lut_abs, ib);
                xo += 4;
                p0 = q4e_rp_dp256_i8i8_aw(p0, aw1, w1, q4e_rp_bc4_256(q0 + xo), ones);
                p1 = q4e_rp_dp256_i8i8_aw(p1, aw1, w1, q4e_rp_bc4_256(q1 + xo), ones);
                p2 = q4e_rp_dp256_i8i8_aw(p2, aw1, w1, q4e_rp_bc4_256(q2 + xo), ones);
                p3 = q4e_rp_dp256_i8i8_aw(p3, aw1, w1, q4e_rp_bc4_256(q3 + xo), ones);
                p4 = q4e_rp_dp256_i8i8_aw(p4, aw1, w1, q4e_rp_bc4_256(q4 + xo), ones);
                p5 = q4e_rp_dp256_i8i8_aw(p5, aw1, w1, q4e_rp_bc4_256(q5 + xo), ones);
            }
            __m256i S = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(o + 64 + (size_t)g * 16 + (size_t)h * 8)));
            __m256i *Ip = (__m256i *)Ibuf;
            Ip[0] = _mm256_add_epi32(Ip[0], _mm256_mullo_epi32(p0, S));
            Ip[1] = _mm256_add_epi32(Ip[1], _mm256_mullo_epi32(p1, S));
            Ip[2] = _mm256_add_epi32(Ip[2], _mm256_mullo_epi32(p2, S));
            Ip[3] = _mm256_add_epi32(Ip[3], _mm256_mullo_epi32(p3, S));
            Ip[4] = _mm256_add_epi32(Ip[4], _mm256_mullo_epi32(p4, S));
            Ip[5] = _mm256_add_epi32(Ip[5], _mm256_mullo_epi32(p5, S));
        }
        __m256 D = _mm256_load_ps((const float *)(o + (size_t)h * 32));
        const float ss[6] = { s0p[s], s1p[s], s2p[s], s3p[s], s4p[s], s5p[s] };
        for (int t = 0; t < 6; t++) {
            __m256 prev = _mm256_loadu_ps(&acc[a_off + t][h * 8]);
            _mm256_storeu_ps(&acc[a_off + t][h * 8],
                _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *)Ibuf[t])),
                                _mm256_mul_ps(D, _mm256_set1_ps(ss[t])), prev));
        }
    }
}

static void __attribute__((noinline)) q4e_rp256_iq4xs_krem(
    const uint8_t *tile_base, int s0, int s1, int h, const Q4eQxView *V, int t0, int nc,
    float acc[32][16], int a_off) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)kvalues_iq4nl));
    const __m256i lut_abs = _mm256_abs_epi8(lut);
    const int8_t *qxp[7]; const float *sxp[7];
    for (int t = 0; t < nc; t++) {
        qxp[t] = V->qx + (size_t)(t0 + t) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + t) * V->sx_stride;
    }
    for (int s = s0; s < s1; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_IQ4_XS;
        int32_t Ibuf[7][8] __attribute__((aligned(32)));
        memset(Ibuf, 0, (size_t)nc * 32);
        for (int g = 0; g < 8; g++) {
            const uint8_t *gp = o + 192 + (size_t)g * 256 + (size_t)h * 32;
            int gg = (s << 3) + g;
            __m256i p[7];
            for (int t = 0; t < nc; t++) p[t] = _mm256_setzero_si256();
            for (int c = 0; c < 4; c++) {
                __m256i q = _mm256_load_si256((const __m256i *)(gp + (size_t)c * 64));
                __m256i ia = _mm256_and_si256(q, m0f);
                __m256i w0 = _mm256_shuffle_epi8(lut, ia), aw0 = _mm256_shuffle_epi8(lut_abs, ia);
                size_t xo = (size_t)gg * 32 + (size_t)c * 8;
                for (int t = 0; t < nc; t++) p[t] = q4e_rp_dp256_i8i8_aw(p[t], aw0, w0, q4e_rp_bc4_256(qxp[t] + xo), ones);
                __m256i ib = _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f);
                __m256i w1 = _mm256_shuffle_epi8(lut, ib), aw1 = _mm256_shuffle_epi8(lut_abs, ib);
                xo += 4;
                for (int t = 0; t < nc; t++) p[t] = q4e_rp_dp256_i8i8_aw(p[t], aw1, w1, q4e_rp_bc4_256(qxp[t] + xo), ones);
            }
            __m256i S = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(o + 64 + (size_t)g * 16 + (size_t)h * 8)));
            __m256i *Ip = (__m256i *)Ibuf;
            for (int t = 0; t < nc; t++) Ip[t] = _mm256_add_epi32(Ip[t], _mm256_mullo_epi32(p[t], S));
        }
        __m256 D = _mm256_load_ps((const float *)(o + (size_t)h * 32));
        for (int t = 0; t < nc; t++) {
            __m256 prev = _mm256_loadu_ps(&acc[a_off + t][h * 8]);
            _mm256_storeu_ps(&acc[a_off + t][h * 8],
                _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *)Ibuf[t])),
                                _mm256_mul_ps(D, _mm256_set1_ps(sxp[t][s])), prev));
        }
    }
}

static void __attribute__((noinline)) q4e_rp256_iq4xs_b1(
    const uint8_t *tile_base, int nsb, int nrows, const Q4eQxView *V, float *out_base) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)kvalues_iq4nl));
    const __m256i lut_abs = _mm256_abs_epi8(lut);
    const int8_t *qx = V->qx;
    const float *sx = V->sx;
    __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
    for (int s = 0; s < nsb; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_IQ4_XS;
        if (s + 1 < nsb) {
            const char *pf = (const char *)(o + Q4E_RP_TILE_IQ4_XS);
            _mm_prefetch(pf, _MM_HINT_T0);
            _mm_prefetch(pf + 192, _MM_HINT_T0);
        }
        __m256i I0 = _mm256_setzero_si256(), I1 = _mm256_setzero_si256();
        for (int g = 0; g < 8; g++) {
            const uint8_t *gp = o + 192 + (size_t)g * 256;
            const int8_t *xg = qx + (size_t)((s << 3) + g) * 32;
            __m256i p0 = _mm256_setzero_si256(), p1 = _mm256_setzero_si256();
            for (int c = 0; c < 4; c++) {
                __m256i xa = q4e_rp_bc4_256(xg + c * 8);
                __m256i xb = q4e_rp_bc4_256(xg + c * 8 + 4);
                __m256i q0 = _mm256_load_si256((const __m256i *)(gp + (size_t)c * 64));
                __m256i i0a = _mm256_and_si256(q0, m0f), i0b = _mm256_and_si256(_mm256_srli_epi16(q0, 4), m0f);
                p0 = q4e_rp_dp256_i8i8_aw(p0, _mm256_shuffle_epi8(lut_abs, i0a), _mm256_shuffle_epi8(lut, i0a), xa, ones);
                p0 = q4e_rp_dp256_i8i8_aw(p0, _mm256_shuffle_epi8(lut_abs, i0b), _mm256_shuffle_epi8(lut, i0b), xb, ones);
                __m256i q1 = _mm256_load_si256((const __m256i *)(gp + (size_t)c * 64 + 32));
                __m256i i1a = _mm256_and_si256(q1, m0f), i1b = _mm256_and_si256(_mm256_srli_epi16(q1, 4), m0f);
                p1 = q4e_rp_dp256_i8i8_aw(p1, _mm256_shuffle_epi8(lut_abs, i1a), _mm256_shuffle_epi8(lut, i1a), xa, ones);
                p1 = q4e_rp_dp256_i8i8_aw(p1, _mm256_shuffle_epi8(lut_abs, i1b), _mm256_shuffle_epi8(lut, i1b), xb, ones);
            }
            const int8_t *ls = (const int8_t *)(o + 64 + (size_t)g * 16);
            I0 = _mm256_add_epi32(I0, _mm256_mullo_epi32(p0, _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)ls))));
            I1 = _mm256_add_epi32(I1, _mm256_mullo_epi32(p1, _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(ls + 8)))));
        }
        __m256 sxs = _mm256_set1_ps(sx[s]);
        v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(I0), _mm256_mul_ps(_mm256_load_ps((const float *)o), sxs), v0);
        v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(I1), _mm256_mul_ps(_mm256_load_ps((const float *)(o + 32)), sxs), v1);
    }
    q4e_rp_store8_256(out_base, v0, nrows > 8 ? 8 : nrows);
    if (nrows > 8) q4e_rp_store8_256(out_base + 8, v1, nrows - 8);
}

// Ultra-fast --fast-act IQ4_XS 8x8 M=2 deferred-vpmaddwd microkernel (|x| <= 34):
// lut_u8 = (uint8_t)(kvalues_iq4nl + 127) in [0, 240] -> 2*2*240*34 = 32640 <= 32767 (ZERO vpsignb, 1 vpshufb, 2x fewer vpmaddwd!).
static void __attribute__((noinline)) q4e_rp256_iq4xs_fast_k8(
    const uint8_t *tile_base, int s0, int s1, int h, const Q4eQxView *V, int t0,
    float acc[32][16], int a_off) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i lut = _mm256_add_epi8(
        _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)kvalues_iq4nl)),
        _mm256_set1_epi8(127));
    const int8_t *qxp[8]; const float *sxp[8]; const int32_t *sp[8];
    for (int t = 0; t < 8; t++) {
        qxp[t] = V->qx + (size_t)(t0 + t) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + t) * V->sx_stride;
        sp[t] = V->sumx32 + (size_t)(t0 + t) * V->s32_stride;
    }
    for (int s = s0; s < s1; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_IQ4_XS;
        int32_t Ibuf[8][8] __attribute__((aligned(32)));
        memset(Ibuf, 0, sizeof(Ibuf));
        for (int g = 0; g < 8; g++) {
            const uint8_t *gp = o + 192 + (size_t)g * 256 + (size_t)h * 32;
            int gg = (s << 3) + g;
            __m256i p0 = _mm256_set1_epi32(-127 * sp[0][gg]), p1 = _mm256_set1_epi32(-127 * sp[1][gg]);
            __m256i p2 = _mm256_set1_epi32(-127 * sp[2][gg]), p3 = _mm256_set1_epi32(-127 * sp[3][gg]);
            __m256i p4 = _mm256_set1_epi32(-127 * sp[4][gg]), p5 = _mm256_set1_epi32(-127 * sp[5][gg]);
            __m256i p6 = _mm256_set1_epi32(-127 * sp[6][gg]), p7 = _mm256_set1_epi32(-127 * sp[7][gg]);
#if defined(__GNUC__) && !defined(__clang__)
            #pragma GCC unroll 1
#endif
            for (int c = 0; c < 4; c++) {
                __m256i q = _mm256_load_si256((const __m256i *)(gp + (size_t)c * 64));
                __m256i w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(q, m0f));
                __m256i w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f));
                size_t xo = (size_t)gg * 32 + (size_t)c * 8;
                p0 = _mm256_add_epi32(p0, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[0] + xo)), _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[0] + xo + 4))), ones));
                p1 = _mm256_add_epi32(p1, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[1] + xo)), _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[1] + xo + 4))), ones));
                p2 = _mm256_add_epi32(p2, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[2] + xo)), _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[2] + xo + 4))), ones));
                p3 = _mm256_add_epi32(p3, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[3] + xo)), _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[3] + xo + 4))), ones));
                p4 = _mm256_add_epi32(p4, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[4] + xo)), _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[4] + xo + 4))), ones));
                p5 = _mm256_add_epi32(p5, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[5] + xo)), _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[5] + xo + 4))), ones));
                p6 = _mm256_add_epi32(p6, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[6] + xo)), _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[6] + xo + 4))), ones));
                p7 = _mm256_add_epi32(p7, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[7] + xo)), _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[7] + xo + 4))), ones));
            }
            __m256i S = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(o + 64 + (size_t)g * 16 + (size_t)h * 8)));
            __m256i *Ip = (__m256i *)Ibuf;
            Ip[0] = _mm256_add_epi32(Ip[0], _mm256_mullo_epi32(p0, S));
            Ip[1] = _mm256_add_epi32(Ip[1], _mm256_mullo_epi32(p1, S));
            Ip[2] = _mm256_add_epi32(Ip[2], _mm256_mullo_epi32(p2, S));
            Ip[3] = _mm256_add_epi32(Ip[3], _mm256_mullo_epi32(p3, S));
            Ip[4] = _mm256_add_epi32(Ip[4], _mm256_mullo_epi32(p4, S));
            Ip[5] = _mm256_add_epi32(Ip[5], _mm256_mullo_epi32(p5, S));
            Ip[6] = _mm256_add_epi32(Ip[6], _mm256_mullo_epi32(p6, S));
            Ip[7] = _mm256_add_epi32(Ip[7], _mm256_mullo_epi32(p7, S));
        }
        __m256 D = _mm256_load_ps((const float *)(o + (size_t)h * 32));
        for (int t = 0; t < 8; t++) {
            __m256 prev = _mm256_loadu_ps(&acc[a_off + t][h * 8]);
            _mm256_storeu_ps(&acc[a_off + t][h * 8],
                _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *)Ibuf[t])),
                                _mm256_mul_ps(D, _mm256_set1_ps(sxp[t][s])), prev));
        }
    }
}

static void __attribute__((noinline)) q4e_rp256_iq4xs_qx(
    const uint8_t *kp, int k, const Q4eQxView *V, float *out, int ldo, int nb, int i0, int i1) {
    const int nsb = k >> 8;
    const size_t tb = (size_t)nsb * Q4E_RP_TILE_IQ4_XS;
    if (nb == 1) {
        for (int r = i0; r < i1; r += 16) {
            int nrows = i1 - r < 16 ? i1 - r : 16;
            q4e_rp256_iq4xs_b1(kp + (size_t)(r >> 4) * tb, nsb, nrows, V, out + r);
        }
        return;
    }
    const int fa = (V->fast_act || q4e_fast_act_enabled()) && V->sumx32;
    const int T_BLK = fa ? 32 : 24;
    float acc[32][16] __attribute__((aligned(32)));
    for (int r = i0; r < i1; r += 16) {
        int nrows = i1 - r < 16 ? i1 - r : 16;
        const uint8_t *tile = kp + (size_t)(r >> 4) * tb;
        float *ob = out + r;
        int nh = nrows > 8 ? 2 : 1;
        for (int tb0 = 0; tb0 < nb; tb0 += T_BLK) {
            int tbn = nb - tb0 < T_BLK ? nb - tb0 : T_BLK;
            memset(acc, 0, (size_t)tbn * 16 * sizeof(float));
            for (int s0 = 0; s0 < nsb; s0 += 4) {
                int s1 = s0 + 4 < nsb ? s0 + 4 : nsb;
                for (int h = 0; h < nh; h++) {
                    int to = 0;
                    if (fa) {
                        for (; to + 8 <= tbn; to += 8)
                            q4e_rp256_iq4xs_fast_k8(tile, s0, s1, h, V, tb0 + to, acc, to);
                    } else {
                        for (; to + 6 <= tbn; to += 6)
                            q4e_rp256_iq4xs_k6(tile, s0, s1, h, V, tb0 + to, acc, to);
                    }
                    if (to < tbn)
                        q4e_rp256_iq4xs_krem(tile, s0, s1, h, V, tb0 + to, tbn - to, acc, to);
                }
            }
            for (int t = 0; t < tbn; t++)
                memcpy(ob + (size_t)(tb0 + t) * ldo, acc[t], (size_t)nrows * sizeof(float));
        }
    }
}

// ---- AVX2: deferred-vpmaddwd per-32 4-bit LUT microkernel (M=1, M=2, M=4; 0-ULP bit-exact, 0 spills!)
//   - IQ3_XXS: halved even LUT {0..62}, bias 31, s_shift=1 -> M=2 (2x vpmaddubsw -> 1x vpmaddwd, ZERO vpsignb!)
//   - IQ3_S  : LUT {0..30}, bias 15, s_shift=0 -> M=4 (4x vpmaddubsw -> 1x vpmaddwd, ZERO vpsignb!)
//   - IQ2_XXS: LUT {0..86}, bias 43, s_shift=0 -> M=1 (ZERO vpsignb!)
static inline __attribute__((always_inline)) void q4e_rp256_iqlut32_k8_impl(
    const uint8_t *tile_base, int s0, int s1, int h, const Q4eQxView *V, int t0,
    float acc[32][16], int a_off, const uint8_t lut_bytes[16], int32_t bias, const int M_DEF, const int S_SH) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)lut_bytes));
    const int8_t *qxp[8]; const float *sxp[8]; const int32_t *sp[8];
    for (int t = 0; t < 8; t++) {
        qxp[t] = V->qx + (size_t)(t0 + t) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + t) * V->sx_stride;
        sp[t] = V->sumx32 + (size_t)(t0 + t) * V->s32_stride;
    }
    for (int s = s0; s < s1; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_IQ3_XXS;
        int32_t Ibuf[8][8] __attribute__((aligned(32)));
        memset(Ibuf, 0, sizeof(Ibuf));
        for (int g = 0; g < 8; g++) {
            const uint8_t *gp = o + 192 + (size_t)g * 256 + (size_t)h * 32;
            int gg = (s << 3) + g;
            __m256i S = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(o + 64 + (size_t)g * 16 + (size_t)h * 8)));
            if (S_SH) S = _mm256_slli_epi32(S, S_SH);
            __m256i *Ip = (__m256i *)Ibuf;
            if (M_DEF == 8) {
                __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
                __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
                __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256();
                __m256i a6 = _mm256_setzero_si256(), a7 = _mm256_setzero_si256();
#if defined(__GNUC__) && !defined(__clang__)
                #pragma GCC unroll 1
#endif
                for (int c = 0; c < 4; c++) {
                    __m256i q = _mm256_load_si256((const __m256i *)(gp + (size_t)c * 64));
                    __m256i w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(q, m0f));
                    size_t xo = (size_t)gg * 32 + (size_t)c * 8;
                    a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[0] + xo)));
                    a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[1] + xo)));
                    a2 = _mm256_add_epi16(a2, _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[2] + xo)));
                    a3 = _mm256_add_epi16(a3, _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[3] + xo)));
                    a4 = _mm256_add_epi16(a4, _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[4] + xo)));
                    a5 = _mm256_add_epi16(a5, _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[5] + xo)));
                    a6 = _mm256_add_epi16(a6, _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[6] + xo)));
                    a7 = _mm256_add_epi16(a7, _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[7] + xo)));
                    __m256i w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f));
                    xo += 4;
                    a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[0] + xo)));
                    a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[1] + xo)));
                    a2 = _mm256_add_epi16(a2, _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[2] + xo)));
                    a3 = _mm256_add_epi16(a3, _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[3] + xo)));
                    a4 = _mm256_add_epi16(a4, _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[4] + xo)));
                    a5 = _mm256_add_epi16(a5, _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[5] + xo)));
                    a6 = _mm256_add_epi16(a6, _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[6] + xo)));
                    a7 = _mm256_add_epi16(a7, _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[7] + xo)));
                }
                Ip[0] = _mm256_add_epi32(Ip[0], _mm256_mullo_epi32(_mm256_add_epi32(_mm256_slli_epi32(_mm256_madd_epi16(a0, ones), 1), _mm256_set1_epi32(-bias * sp[0][gg])), S));
                Ip[1] = _mm256_add_epi32(Ip[1], _mm256_mullo_epi32(_mm256_add_epi32(_mm256_slli_epi32(_mm256_madd_epi16(a1, ones), 1), _mm256_set1_epi32(-bias * sp[1][gg])), S));
                Ip[2] = _mm256_add_epi32(Ip[2], _mm256_mullo_epi32(_mm256_add_epi32(_mm256_slli_epi32(_mm256_madd_epi16(a2, ones), 1), _mm256_set1_epi32(-bias * sp[2][gg])), S));
                Ip[3] = _mm256_add_epi32(Ip[3], _mm256_mullo_epi32(_mm256_add_epi32(_mm256_slli_epi32(_mm256_madd_epi16(a3, ones), 1), _mm256_set1_epi32(-bias * sp[3][gg])), S));
                Ip[4] = _mm256_add_epi32(Ip[4], _mm256_mullo_epi32(_mm256_add_epi32(_mm256_slli_epi32(_mm256_madd_epi16(a4, ones), 1), _mm256_set1_epi32(-bias * sp[4][gg])), S));
                Ip[5] = _mm256_add_epi32(Ip[5], _mm256_mullo_epi32(_mm256_add_epi32(_mm256_slli_epi32(_mm256_madd_epi16(a5, ones), 1), _mm256_set1_epi32(-bias * sp[5][gg])), S));
                Ip[6] = _mm256_add_epi32(Ip[6], _mm256_mullo_epi32(_mm256_add_epi32(_mm256_slli_epi32(_mm256_madd_epi16(a6, ones), 1), _mm256_set1_epi32(-bias * sp[6][gg])), S));
                Ip[7] = _mm256_add_epi32(Ip[7], _mm256_mullo_epi32(_mm256_add_epi32(_mm256_slli_epi32(_mm256_madd_epi16(a7, ones), 1), _mm256_set1_epi32(-bias * sp[7][gg])), S));
            } else if (M_DEF == 2) {
                __m256i p0 = _mm256_set1_epi32(-bias * sp[0][gg]), p1 = _mm256_set1_epi32(-bias * sp[1][gg]);
                __m256i p2 = _mm256_set1_epi32(-bias * sp[2][gg]), p3 = _mm256_set1_epi32(-bias * sp[3][gg]);
                __m256i p4 = _mm256_set1_epi32(-bias * sp[4][gg]), p5 = _mm256_set1_epi32(-bias * sp[5][gg]);
                __m256i p6 = _mm256_set1_epi32(-bias * sp[6][gg]), p7 = _mm256_set1_epi32(-bias * sp[7][gg]);
#if defined(__GNUC__) && !defined(__clang__)
                #pragma GCC unroll 1
#endif
                for (int c = 0; c < 4; c++) {
                    __m256i q = _mm256_load_si256((const __m256i *)(gp + (size_t)c * 64));
                    __m256i w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(q, m0f));
                    __m256i w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f));
                    size_t xo = (size_t)gg * 32 + (size_t)c * 8;
                    p0 = _mm256_add_epi32(p0, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[0] + xo)), _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[0] + xo + 4))), ones));
                    p1 = _mm256_add_epi32(p1, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[1] + xo)), _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[1] + xo + 4))), ones));
                    p2 = _mm256_add_epi32(p2, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[2] + xo)), _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[2] + xo + 4))), ones));
                    p3 = _mm256_add_epi32(p3, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[3] + xo)), _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[3] + xo + 4))), ones));
                    p4 = _mm256_add_epi32(p4, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[4] + xo)), _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[4] + xo + 4))), ones));
                    p5 = _mm256_add_epi32(p5, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[5] + xo)), _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[5] + xo + 4))), ones));
                    p6 = _mm256_add_epi32(p6, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[6] + xo)), _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[6] + xo + 4))), ones));
                    p7 = _mm256_add_epi32(p7, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[7] + xo)), _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[7] + xo + 4))), ones));
                }
                Ip[0] = _mm256_add_epi32(Ip[0], _mm256_mullo_epi32(p0, S));
                Ip[1] = _mm256_add_epi32(Ip[1], _mm256_mullo_epi32(p1, S));
                Ip[2] = _mm256_add_epi32(Ip[2], _mm256_mullo_epi32(p2, S));
                Ip[3] = _mm256_add_epi32(Ip[3], _mm256_mullo_epi32(p3, S));
                Ip[4] = _mm256_add_epi32(Ip[4], _mm256_mullo_epi32(p4, S));
                Ip[5] = _mm256_add_epi32(Ip[5], _mm256_mullo_epi32(p5, S));
                Ip[6] = _mm256_add_epi32(Ip[6], _mm256_mullo_epi32(p6, S));
                Ip[7] = _mm256_add_epi32(Ip[7], _mm256_mullo_epi32(p7, S));
            } else {
                __m256i p0 = _mm256_set1_epi32(-bias * sp[0][gg]), p1 = _mm256_set1_epi32(-bias * sp[1][gg]);
                __m256i p2 = _mm256_set1_epi32(-bias * sp[2][gg]), p3 = _mm256_set1_epi32(-bias * sp[3][gg]);
                __m256i p4 = _mm256_set1_epi32(-bias * sp[4][gg]), p5 = _mm256_set1_epi32(-bias * sp[5][gg]);
                __m256i p6 = _mm256_set1_epi32(-bias * sp[6][gg]), p7 = _mm256_set1_epi32(-bias * sp[7][gg]);
#if defined(__GNUC__) && !defined(__clang__)
                #pragma GCC unroll 1
#endif
                for (int c = 0; c < 4; c++) {
                    __m256i q = _mm256_load_si256((const __m256i *)(gp + (size_t)c * 64));
                    __m256i w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(q, m0f));
                    __m256i w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f));
                    size_t xo = (size_t)gg * 32 + (size_t)c * 8;
                    p0 = q4e_rp_dp256_u8i8(q4e_rp_dp256_u8i8(p0, w0, q4e_rp_bc4_256(qxp[0] + xo), ones), w1, q4e_rp_bc4_256(qxp[0] + xo + 4), ones);
                    p1 = q4e_rp_dp256_u8i8(q4e_rp_dp256_u8i8(p1, w0, q4e_rp_bc4_256(qxp[1] + xo), ones), w1, q4e_rp_bc4_256(qxp[1] + xo + 4), ones);
                    p2 = q4e_rp_dp256_u8i8(q4e_rp_dp256_u8i8(p2, w0, q4e_rp_bc4_256(qxp[2] + xo), ones), w1, q4e_rp_bc4_256(qxp[2] + xo + 4), ones);
                    p3 = q4e_rp_dp256_u8i8(q4e_rp_dp256_u8i8(p3, w0, q4e_rp_bc4_256(qxp[3] + xo), ones), w1, q4e_rp_bc4_256(qxp[3] + xo + 4), ones);
                    p4 = q4e_rp_dp256_u8i8(q4e_rp_dp256_u8i8(p4, w0, q4e_rp_bc4_256(qxp[4] + xo), ones), w1, q4e_rp_bc4_256(qxp[4] + xo + 4), ones);
                    p5 = q4e_rp_dp256_u8i8(q4e_rp_dp256_u8i8(p5, w0, q4e_rp_bc4_256(qxp[5] + xo), ones), w1, q4e_rp_bc4_256(qxp[5] + xo + 4), ones);
                    p6 = q4e_rp_dp256_u8i8(q4e_rp_dp256_u8i8(p6, w0, q4e_rp_bc4_256(qxp[6] + xo), ones), w1, q4e_rp_bc4_256(qxp[6] + xo + 4), ones);
                    p7 = q4e_rp_dp256_u8i8(q4e_rp_dp256_u8i8(p7, w0, q4e_rp_bc4_256(qxp[7] + xo), ones), w1, q4e_rp_bc4_256(qxp[7] + xo + 4), ones);
                }
                Ip[0] = _mm256_add_epi32(Ip[0], _mm256_mullo_epi32(p0, S));
                Ip[1] = _mm256_add_epi32(Ip[1], _mm256_mullo_epi32(p1, S));
                Ip[2] = _mm256_add_epi32(Ip[2], _mm256_mullo_epi32(p2, S));
                Ip[3] = _mm256_add_epi32(Ip[3], _mm256_mullo_epi32(p3, S));
                Ip[4] = _mm256_add_epi32(Ip[4], _mm256_mullo_epi32(p4, S));
                Ip[5] = _mm256_add_epi32(Ip[5], _mm256_mullo_epi32(p5, S));
                Ip[6] = _mm256_add_epi32(Ip[6], _mm256_mullo_epi32(p6, S));
                Ip[7] = _mm256_add_epi32(Ip[7], _mm256_mullo_epi32(p7, S));
            }
        }
        __m256 D = _mm256_load_ps((const float *)(o + (size_t)h * 32));
        for (int t = 0; t < 8; t++) {
            __m256 prev = _mm256_loadu_ps(&acc[a_off + t][h * 8]);
            _mm256_storeu_ps(&acc[a_off + t][h * 8],
                _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *)Ibuf[t])),
                                _mm256_mul_ps(D, _mm256_set1_ps(sxp[t][s])), prev));
        }
    }
}

static inline __attribute__((always_inline)) void q4e_rp256_iqlut32_krem_impl(
    const uint8_t *tile_base, int s0, int s1, int h, const Q4eQxView *V, int t0, int nc,
    float acc[32][16], int a_off, const uint8_t lut_bytes[16], int32_t bias, const int M_DEF, const int S_SH) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)lut_bytes));
    const int8_t *qxp[7]; const float *sxp[7]; const int32_t *sp[7];
    for (int t = 0; t < nc; t++) {
        qxp[t] = V->qx + (size_t)(t0 + t) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + t) * V->sx_stride;
        sp[t] = V->sumx32 + (size_t)(t0 + t) * V->s32_stride;
    }
    for (int s = s0; s < s1; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_IQ3_XXS;
        int32_t Ibuf[7][8] __attribute__((aligned(32)));
        memset(Ibuf, 0, (size_t)nc * 32);
        for (int g = 0; g < 8; g++) {
            const uint8_t *gp = o + 192 + (size_t)g * 256 + (size_t)h * 32;
            int gg = (s << 3) + g;
            __m256i p[7];
            for (int t = 0; t < nc; t++) p[t] = _mm256_set1_epi32(-bias * sp[t][gg]);
            if (M_DEF == 8) {
                __m256i a[7];
                for (int t = 0; t < nc; t++) a[t] = _mm256_setzero_si256();
                for (int c = 0; c < 4; c++) {
                    __m256i q = _mm256_load_si256((const __m256i *)(gp + (size_t)c * 64));
                    __m256i w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(q, m0f));
                    __m256i w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f));
                    size_t xo = (size_t)gg * 32 + (size_t)c * 8;
                    for (int t = 0; t < nc; t++) {
                        a[t] = _mm256_add_epi16(a[t], _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[t] + xo)));
                        a[t] = _mm256_add_epi16(a[t], _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[t] + xo + 4)));
                    }
                }
                for (int t = 0; t < nc; t++)
                    p[t] = _mm256_add_epi32(p[t], _mm256_slli_epi32(_mm256_madd_epi16(a[t], ones), 1));
            } else if (M_DEF == 2) {
                for (int c = 0; c < 4; c++) {
                    __m256i q = _mm256_load_si256((const __m256i *)(gp + (size_t)c * 64));
                    __m256i w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(q, m0f));
                    __m256i w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f));
                    size_t xo = (size_t)gg * 32 + (size_t)c * 8;
                    for (int t = 0; t < nc; t++)
                        p[t] = _mm256_add_epi32(p[t], _mm256_madd_epi16(_mm256_add_epi16(
                            _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[t] + xo)),
                            _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[t] + xo + 4))), ones));
                }
            } else {
                for (int c = 0; c < 4; c++) {
                    __m256i q = _mm256_load_si256((const __m256i *)(gp + (size_t)c * 64));
                    __m256i w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(q, m0f));
                    __m256i w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f));
                    size_t xo = (size_t)gg * 32 + (size_t)c * 8;
                    for (int t = 0; t < nc; t++) {
                        p[t] = q4e_rp_dp256_u8i8(p[t], w0, q4e_rp_bc4_256(qxp[t] + xo), ones);
                        p[t] = q4e_rp_dp256_u8i8(p[t], w1, q4e_rp_bc4_256(qxp[t] + xo + 4), ones);
                    }
                }
            }
            __m256i S = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(o + 64 + (size_t)g * 16 + (size_t)h * 8)));
            if (S_SH) S = _mm256_slli_epi32(S, S_SH);
            __m256i *Ip = (__m256i *)Ibuf;
            for (int t = 0; t < nc; t++) Ip[t] = _mm256_add_epi32(Ip[t], _mm256_mullo_epi32(p[t], S));
        }
        __m256 D = _mm256_load_ps((const float *)(o + (size_t)h * 32));
        for (int t = 0; t < nc; t++) {
            __m256 prev = _mm256_loadu_ps(&acc[a_off + t][h * 8]);
            _mm256_storeu_ps(&acc[a_off + t][h * 8],
                _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *)Ibuf[t])),
                                _mm256_mul_ps(D, _mm256_set1_ps(sxp[t][s])), prev));
        }
    }
}

static inline __attribute__((always_inline)) void q4e_rp256_iqlut32_b1_impl(
    const uint8_t *tile_base, int nsb, int nrows, const Q4eQxView *V, float *out_base,
    const uint8_t lut_bytes[16], int32_t bias, const int M_DEF, const int S_SH) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)lut_bytes));
    const int8_t *qx = V->qx;
    const float *sx = V->sx;
    const int32_t *s32 = V->sumx32;
    __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
    for (int s = 0; s < nsb; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_IQ3_XXS;
        if (s + 1 < nsb) {
            const char *pf = (const char *)(o + Q4E_RP_TILE_IQ3_XXS);
            _mm_prefetch(pf, _MM_HINT_T0);
            _mm_prefetch(pf + 192, _MM_HINT_T0);
        }
        __m256i I0 = _mm256_setzero_si256(), I1 = _mm256_setzero_si256();
        for (int g = 0; g < 8; g++) {
            const uint8_t *gp = o + 192 + (size_t)g * 256;
            int gg = (s << 3) + g;
            const int8_t *xg = qx + (size_t)gg * 32;
            __m256i p0 = _mm256_set1_epi32(-bias * s32[gg]), p1 = p0;
            if (M_DEF == 8) {
                __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
                for (int c = 0; c < 4; c++) {
                    __m256i xa = q4e_rp_bc4_256(xg + c * 8), xb = q4e_rp_bc4_256(xg + c * 8 + 4);
                    __m256i q0 = _mm256_load_si256((const __m256i *)(gp + (size_t)c * 64));
                    a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut, _mm256_and_si256(q0, m0f)), xa));
                    a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q0, 4), m0f)), xb));
                    __m256i q1 = _mm256_load_si256((const __m256i *)(gp + (size_t)c * 64 + 32));
                    a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut, _mm256_and_si256(q1, m0f)), xa));
                    a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q1, 4), m0f)), xb));
                }
                p0 = _mm256_add_epi32(p0, _mm256_slli_epi32(_mm256_madd_epi16(a0, ones), 1));
                p1 = _mm256_add_epi32(p1, _mm256_slli_epi32(_mm256_madd_epi16(a1, ones), 1));
            } else if (M_DEF == 2) {
                for (int c = 0; c < 4; c++) {
                    __m256i xa = q4e_rp_bc4_256(xg + c * 8), xb = q4e_rp_bc4_256(xg + c * 8 + 4);
                    __m256i q0 = _mm256_load_si256((const __m256i *)(gp + (size_t)c * 64));
                    p0 = _mm256_add_epi32(p0, _mm256_madd_epi16(_mm256_add_epi16(
                        _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut, _mm256_and_si256(q0, m0f)), xa),
                        _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q0, 4), m0f)), xb)), ones));
                    __m256i q1 = _mm256_load_si256((const __m256i *)(gp + (size_t)c * 64 + 32));
                    p1 = _mm256_add_epi32(p1, _mm256_madd_epi16(_mm256_add_epi16(
                        _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut, _mm256_and_si256(q1, m0f)), xa),
                        _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q1, 4), m0f)), xb)), ones));
                }
            } else {
                for (int c = 0; c < 4; c++) {
                    __m256i xa = q4e_rp_bc4_256(xg + c * 8), xb = q4e_rp_bc4_256(xg + c * 8 + 4);
                    __m256i q0 = _mm256_load_si256((const __m256i *)(gp + (size_t)c * 64));
                    p0 = q4e_rp_dp256_u8i8(q4e_rp_dp256_u8i8(p0, _mm256_shuffle_epi8(lut, _mm256_and_si256(q0, m0f)), xa, ones),
                                           _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q0, 4), m0f)), xb, ones);
                    __m256i q1 = _mm256_load_si256((const __m256i *)(gp + (size_t)c * 64 + 32));
                    p1 = q4e_rp_dp256_u8i8(q4e_rp_dp256_u8i8(p1, _mm256_shuffle_epi8(lut, _mm256_and_si256(q1, m0f)), xa, ones),
                                           _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q1, 4), m0f)), xb, ones);
                }
            }
            const int8_t *ls = (const int8_t *)(o + 64 + (size_t)g * 16);
            __m256i S0 = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)ls));
            __m256i S1 = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(ls + 8)));
            if (S_SH) { S0 = _mm256_slli_epi32(S0, S_SH); S1 = _mm256_slli_epi32(S1, S_SH); }
            I0 = _mm256_add_epi32(I0, _mm256_mullo_epi32(p0, S0));
            I1 = _mm256_add_epi32(I1, _mm256_mullo_epi32(p1, S1));
        }
        __m256 sxs = _mm256_set1_ps(sx[s]);
        v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(I0), _mm256_mul_ps(_mm256_load_ps((const float *)o), sxs), v0);
        v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(I1), _mm256_mul_ps(_mm256_load_ps((const float *)(o + 32)), sxs), v1);
    }
    q4e_rp_store8_256(out_base, v0, nrows > 8 ? 8 : nrows);
    if (nrows > 8) q4e_rp_store8_256(out_base + 8, v1, nrows - 8);
}

#define Q4E_RP256_DEFINE_LUT32(NAME, LUT_ARR, BIAS, M_DEF, S_SH) \
static void __attribute__((noinline)) NAME##_k8( \
    const uint8_t *tile, int s0, int s1, int h, const Q4eQxView *V, int t0, float acc[32][16], int a_off) { \
    q4e_rp256_iqlut32_k8_impl(tile, s0, s1, h, V, t0, acc, a_off, LUT_ARR, BIAS, M_DEF, S_SH); \
} \
static void __attribute__((noinline)) NAME##_krem( \
    const uint8_t *tile, int s0, int s1, int h, const Q4eQxView *V, int t0, int nc, float acc[32][16], int a_off) { \
    q4e_rp256_iqlut32_krem_impl(tile, s0, s1, h, V, t0, nc, acc, a_off, LUT_ARR, BIAS, M_DEF, S_SH); \
} \
static void __attribute__((noinline)) NAME##_b1( \
    const uint8_t *tile, int nsb, int nrows, const Q4eQxView *V, float *ob) { \
    q4e_rp256_iqlut32_b1_impl(tile, nsb, nrows, V, ob, LUT_ARR, BIAS, M_DEF, S_SH); \
} \
static void __attribute__((noinline)) NAME##_qx( \
    const uint8_t *kp, int k, const Q4eQxView *V, float *out, int ldo, int nb, int i0, int i1) { \
    const int nsb = k >> 8; \
    const size_t tb = (size_t)nsb * Q4E_RP_TILE_IQ3_XXS; \
    if (nb == 1) { \
        for (int r = i0; r < i1; r += 16) \
            NAME##_b1(kp + (size_t)(r >> 4) * tb, nsb, i1 - r < 16 ? i1 - r : 16, V, out + r); \
        return; \
    } \
    float acc[32][16] __attribute__((aligned(32))); \
    for (int r = i0; r < i1; r += 16) { \
        int nrows = i1 - r < 16 ? i1 - r : 16; \
        const uint8_t *tile = kp + (size_t)(r >> 4) * tb; \
        float *ob = out + r; \
        int nh = nrows > 8 ? 2 : 1; \
        for (int tb0 = 0; tb0 < nb; tb0 += 32) { \
            int tbn = nb - tb0 < 32 ? nb - tb0 : 32; \
            memset(acc, 0, (size_t)tbn * 16 * sizeof(float)); \
            for (int s0 = 0; s0 < nsb; s0 += 4) { \
                int s1 = s0 + 4 < nsb ? s0 + 4 : nsb; \
                for (int h = 0; h < nh; h++) { \
                    int to = 0; \
                    for (; to + 8 <= tbn; to += 8) NAME##_k8(tile, s0, s1, h, V, tb0 + to, acc, to); \
                    if (to < tbn) NAME##_krem(tile, s0, s1, h, V, tb0 + to, tbn - to, acc, to); \
                } \
            } \
            for (int t = 0; t < tbn; t++) \
                memcpy(ob + (size_t)(tb0 + t) * ldo, acc[t], (size_t)nrows * sizeof(float)); \
        } \
    } \
}

static const uint8_t q4e_rp256_lut_iq3xxs[16] = { 33,37,41,45,49,53,57,62, 29,25,21,17,13,9,5,0 };
static const uint8_t q4e_rp256_lut_iq3s[16]   = { 8,9,10,11,12,13,14,15, 7,6,5,4,3,2,1,0 };
static const uint8_t q4e_rp256_lut_iq2xxs[16] = { 51,68,86,43,35,18,0,43, 43,43,43,43,43,43,43,43 };
Q4E_RP256_DEFINE_LUT32(q4e_rp256_iq3xxs, q4e_rp256_lut_iq3xxs, 31, 2, 1)
Q4E_RP256_DEFINE_LUT32(q4e_rp256_iq3s,   q4e_rp256_lut_iq3s,   15, 8, 0)
Q4E_RP256_DEFINE_LUT32(q4e_rp256_iq2xxs, q4e_rp256_lut_iq2xxs, 43, 1, 0)
#undef Q4E_RP256_DEFINE_LUT32

// ---- AVX2: per-16-scale 4-bit LUT (IQ2_XS / IQ2_S M=1, IQ1_M M=4 deferred vpmaddwd! 0 spills!)
static inline __attribute__((always_inline)) void q4e_rp256_iqlut16_k8_impl(
    const uint8_t *tile_base, int s0, int s1, int h, const Q4eQxView *V, int t0,
    float acc[32][16], int a_off, const uint8_t lut_bytes[16], int32_t bias, const int M_DEF) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)lut_bytes));
    const int8_t *qxp[8]; const float *sxp[8]; const int32_t *sp[8];
    for (int t = 0; t < 8; t++) {
        qxp[t] = V->qx + (size_t)(t0 + t) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + t) * V->sx_stride;
        sp[t] = V->sumx16 + (size_t)(t0 + t) * V->s16_stride;
    }
    for (int s = s0; s < s1; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_IQ16;
        int32_t Ibuf[8][8] __attribute__((aligned(32)));
        memset(Ibuf, 0, sizeof(Ibuf));
        for (int g = 0; g < 8; g++) {
            const uint8_t *gp = o + 320 + (size_t)g * 256 + (size_t)h * 32;
            for (int hh = 0; hh < 2; hh++) {
                int sg = (s << 4) + (g << 1) + hh;
                __m256i S = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(o + 64 + (size_t)((g << 1) + hh) * 16 + (size_t)h * 8)));
                __m256i *Ip = (__m256i *)Ibuf;
                if (M_DEF == 4) {
                    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
                    __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
                    __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256();
                    __m256i a6 = _mm256_setzero_si256(), a7 = _mm256_setzero_si256();
#if defined(__GNUC__) && !defined(__clang__)
                    #pragma GCC unroll 1
#endif
                    for (int c = 0; c < 2; c++) {
                        __m256i q = _mm256_load_si256((const __m256i *)(gp + (size_t)(2 * hh + c) * 64));
                        __m256i w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(q, m0f));
                        size_t xo = (size_t)sg * 16 + (size_t)c * 8;
                        a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[0] + xo)));
                        a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[1] + xo)));
                        a2 = _mm256_add_epi16(a2, _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[2] + xo)));
                        a3 = _mm256_add_epi16(a3, _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[3] + xo)));
                        a4 = _mm256_add_epi16(a4, _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[4] + xo)));
                        a5 = _mm256_add_epi16(a5, _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[5] + xo)));
                        a6 = _mm256_add_epi16(a6, _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[6] + xo)));
                        a7 = _mm256_add_epi16(a7, _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[7] + xo)));
                        __m256i w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f));
                        xo += 4;
                        a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[0] + xo)));
                        a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[1] + xo)));
                        a2 = _mm256_add_epi16(a2, _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[2] + xo)));
                        a3 = _mm256_add_epi16(a3, _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[3] + xo)));
                        a4 = _mm256_add_epi16(a4, _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[4] + xo)));
                        a5 = _mm256_add_epi16(a5, _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[5] + xo)));
                        a6 = _mm256_add_epi16(a6, _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[6] + xo)));
                        a7 = _mm256_add_epi16(a7, _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[7] + xo)));
                    }
                    Ip[0] = _mm256_add_epi32(Ip[0], _mm256_mullo_epi32(_mm256_add_epi32(_mm256_set1_epi32(-bias * sp[0][sg]), _mm256_madd_epi16(a0, ones)), S));
                    Ip[1] = _mm256_add_epi32(Ip[1], _mm256_mullo_epi32(_mm256_add_epi32(_mm256_set1_epi32(-bias * sp[1][sg]), _mm256_madd_epi16(a1, ones)), S));
                    Ip[2] = _mm256_add_epi32(Ip[2], _mm256_mullo_epi32(_mm256_add_epi32(_mm256_set1_epi32(-bias * sp[2][sg]), _mm256_madd_epi16(a2, ones)), S));
                    Ip[3] = _mm256_add_epi32(Ip[3], _mm256_mullo_epi32(_mm256_add_epi32(_mm256_set1_epi32(-bias * sp[3][sg]), _mm256_madd_epi16(a3, ones)), S));
                    Ip[4] = _mm256_add_epi32(Ip[4], _mm256_mullo_epi32(_mm256_add_epi32(_mm256_set1_epi32(-bias * sp[4][sg]), _mm256_madd_epi16(a4, ones)), S));
                    Ip[5] = _mm256_add_epi32(Ip[5], _mm256_mullo_epi32(_mm256_add_epi32(_mm256_set1_epi32(-bias * sp[5][sg]), _mm256_madd_epi16(a5, ones)), S));
                    Ip[6] = _mm256_add_epi32(Ip[6], _mm256_mullo_epi32(_mm256_add_epi32(_mm256_set1_epi32(-bias * sp[6][sg]), _mm256_madd_epi16(a6, ones)), S));
                    Ip[7] = _mm256_add_epi32(Ip[7], _mm256_mullo_epi32(_mm256_add_epi32(_mm256_set1_epi32(-bias * sp[7][sg]), _mm256_madd_epi16(a7, ones)), S));
                } else {
                    __m256i p0 = _mm256_set1_epi32(-bias * sp[0][sg]), p1 = _mm256_set1_epi32(-bias * sp[1][sg]);
                    __m256i p2 = _mm256_set1_epi32(-bias * sp[2][sg]), p3 = _mm256_set1_epi32(-bias * sp[3][sg]);
                    __m256i p4 = _mm256_set1_epi32(-bias * sp[4][sg]), p5 = _mm256_set1_epi32(-bias * sp[5][sg]);
                    __m256i p6 = _mm256_set1_epi32(-bias * sp[6][sg]), p7 = _mm256_set1_epi32(-bias * sp[7][sg]);
#if defined(__GNUC__) && !defined(__clang__)
                    #pragma GCC unroll 1
#endif
                    for (int c = 0; c < 2; c++) {
                        __m256i q = _mm256_load_si256((const __m256i *)(gp + (size_t)(2 * hh + c) * 64));
                        __m256i w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(q, m0f));
                        __m256i w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f));
                        size_t xo = (size_t)sg * 16 + (size_t)c * 8;
                        p0 = q4e_rp_dp256_u8i8(q4e_rp_dp256_u8i8(p0, w0, q4e_rp_bc4_256(qxp[0] + xo), ones), w1, q4e_rp_bc4_256(qxp[0] + xo + 4), ones);
                        p1 = q4e_rp_dp256_u8i8(q4e_rp_dp256_u8i8(p1, w0, q4e_rp_bc4_256(qxp[1] + xo), ones), w1, q4e_rp_bc4_256(qxp[1] + xo + 4), ones);
                        p2 = q4e_rp_dp256_u8i8(q4e_rp_dp256_u8i8(p2, w0, q4e_rp_bc4_256(qxp[2] + xo), ones), w1, q4e_rp_bc4_256(qxp[2] + xo + 4), ones);
                        p3 = q4e_rp_dp256_u8i8(q4e_rp_dp256_u8i8(p3, w0, q4e_rp_bc4_256(qxp[3] + xo), ones), w1, q4e_rp_bc4_256(qxp[3] + xo + 4), ones);
                        p4 = q4e_rp_dp256_u8i8(q4e_rp_dp256_u8i8(p4, w0, q4e_rp_bc4_256(qxp[4] + xo), ones), w1, q4e_rp_bc4_256(qxp[4] + xo + 4), ones);
                        p5 = q4e_rp_dp256_u8i8(q4e_rp_dp256_u8i8(p5, w0, q4e_rp_bc4_256(qxp[5] + xo), ones), w1, q4e_rp_bc4_256(qxp[5] + xo + 4), ones);
                        p6 = q4e_rp_dp256_u8i8(q4e_rp_dp256_u8i8(p6, w0, q4e_rp_bc4_256(qxp[6] + xo), ones), w1, q4e_rp_bc4_256(qxp[6] + xo + 4), ones);
                        p7 = q4e_rp_dp256_u8i8(q4e_rp_dp256_u8i8(p7, w0, q4e_rp_bc4_256(qxp[7] + xo), ones), w1, q4e_rp_bc4_256(qxp[7] + xo + 4), ones);
                    }
                    Ip[0] = _mm256_add_epi32(Ip[0], _mm256_mullo_epi32(p0, S));
                    Ip[1] = _mm256_add_epi32(Ip[1], _mm256_mullo_epi32(p1, S));
                    Ip[2] = _mm256_add_epi32(Ip[2], _mm256_mullo_epi32(p2, S));
                    Ip[3] = _mm256_add_epi32(Ip[3], _mm256_mullo_epi32(p3, S));
                    Ip[4] = _mm256_add_epi32(Ip[4], _mm256_mullo_epi32(p4, S));
                    Ip[5] = _mm256_add_epi32(Ip[5], _mm256_mullo_epi32(p5, S));
                    Ip[6] = _mm256_add_epi32(Ip[6], _mm256_mullo_epi32(p6, S));
                    Ip[7] = _mm256_add_epi32(Ip[7], _mm256_mullo_epi32(p7, S));
                }
            }
        }
        __m256 D = _mm256_load_ps((const float *)(o + (size_t)h * 32));
        for (int t = 0; t < 8; t++) {
            __m256 prev = _mm256_loadu_ps(&acc[a_off + t][h * 8]);
            _mm256_storeu_ps(&acc[a_off + t][h * 8],
                _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *)Ibuf[t])),
                                _mm256_mul_ps(D, _mm256_set1_ps(sxp[t][s])), prev));
        }
    }
}

static inline __attribute__((always_inline)) void q4e_rp256_iqlut16_krem_impl(
    const uint8_t *tile_base, int s0, int s1, int h, const Q4eQxView *V, int t0, int nc,
    float acc[32][16], int a_off, const uint8_t lut_bytes[16], int32_t bias, const int M_DEF) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)lut_bytes));
    const int8_t *qxp[7]; const float *sxp[7]; const int32_t *sp[7];
    for (int t = 0; t < nc; t++) {
        qxp[t] = V->qx + (size_t)(t0 + t) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + t) * V->sx_stride;
        sp[t] = V->sumx16 + (size_t)(t0 + t) * V->s16_stride;
    }
    for (int s = s0; s < s1; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_IQ16;
        int32_t Ibuf[7][8] __attribute__((aligned(32)));
        memset(Ibuf, 0, (size_t)nc * 32);
        for (int g = 0; g < 8; g++) {
            const uint8_t *gp = o + 320 + (size_t)g * 256 + (size_t)h * 32;
            for (int hh = 0; hh < 2; hh++) {
                int sg = (s << 4) + (g << 1) + hh;
                __m256i p[7];
                for (int t = 0; t < nc; t++) p[t] = _mm256_set1_epi32(-bias * sp[t][sg]);
                if (M_DEF == 4) {
                    __m256i a[7];
                    for (int t = 0; t < nc; t++) a[t] = _mm256_setzero_si256();
                    for (int c = 0; c < 2; c++) {
                        __m256i q = _mm256_load_si256((const __m256i *)(gp + (size_t)(2 * hh + c) * 64));
                        __m256i w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(q, m0f));
                        __m256i w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f));
                        size_t xo = (size_t)sg * 16 + (size_t)c * 8;
                        for (int t = 0; t < nc; t++) {
                            a[t] = _mm256_add_epi16(a[t], _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[t] + xo)));
                            a[t] = _mm256_add_epi16(a[t], _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[t] + xo + 4)));
                        }
                    }
                    for (int t = 0; t < nc; t++) p[t] = _mm256_add_epi32(p[t], _mm256_madd_epi16(a[t], ones));
                } else {
                    for (int c = 0; c < 2; c++) {
                        __m256i q = _mm256_load_si256((const __m256i *)(gp + (size_t)(2 * hh + c) * 64));
                        __m256i w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(q, m0f));
                        __m256i w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f));
                        size_t xo = (size_t)sg * 16 + (size_t)c * 8;
                        for (int t = 0; t < nc; t++) {
                            p[t] = q4e_rp_dp256_u8i8(p[t], w0, q4e_rp_bc4_256(qxp[t] + xo), ones);
                            p[t] = q4e_rp_dp256_u8i8(p[t], w1, q4e_rp_bc4_256(qxp[t] + xo + 4), ones);
                        }
                    }
                }
                __m256i S = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(o + 64 + (size_t)((g << 1) + hh) * 16 + (size_t)h * 8)));
                __m256i *Ip = (__m256i *)Ibuf;
                for (int t = 0; t < nc; t++) Ip[t] = _mm256_add_epi32(Ip[t], _mm256_mullo_epi32(p[t], S));
            }
        }
        __m256 D = _mm256_load_ps((const float *)(o + (size_t)h * 32));
        for (int t = 0; t < nc; t++) {
            __m256 prev = _mm256_loadu_ps(&acc[a_off + t][h * 8]);
            _mm256_storeu_ps(&acc[a_off + t][h * 8],
                _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *)Ibuf[t])),
                                _mm256_mul_ps(D, _mm256_set1_ps(sxp[t][s])), prev));
        }
    }
}

static inline __attribute__((always_inline)) void q4e_rp256_iqlut16_b1_impl(
    const uint8_t *tile_base, int nsb, int nrows, const Q4eQxView *V, float *out_base,
    const uint8_t lut_bytes[16], int32_t bias, const int M_DEF) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)lut_bytes));
    const int8_t *qx = V->qx;
    const float *sx = V->sx;
    const int32_t *s16 = V->sumx16;
    __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
    for (int s = 0; s < nsb; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_IQ16;
        if (s + 1 < nsb) _mm_prefetch((const char *)(o + Q4E_RP_TILE_IQ16), _MM_HINT_T0);
        __m256i I0 = _mm256_setzero_si256(), I1 = _mm256_setzero_si256();
        for (int g = 0; g < 8; g++) {
            const uint8_t *gp = o + 320 + (size_t)g * 256;
            for (int hh = 0; hh < 2; hh++) {
                int sg = (s << 4) + (g << 1) + hh;
                const int8_t *xg = qx + (size_t)sg * 16;
                __m256i p0 = _mm256_set1_epi32(-bias * s16[sg]), p1 = p0;
                if (M_DEF == 4) {
                    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
                    for (int c = 0; c < 2; c++) {
                        __m256i xa = q4e_rp_bc4_256(xg + c * 8), xb = q4e_rp_bc4_256(xg + c * 8 + 4);
                        __m256i q0 = _mm256_load_si256((const __m256i *)(gp + (size_t)(2 * hh + c) * 64));
                        a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut, _mm256_and_si256(q0, m0f)), xa));
                        a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q0, 4), m0f)), xb));
                        __m256i q1 = _mm256_load_si256((const __m256i *)(gp + (size_t)(2 * hh + c) * 64 + 32));
                        a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut, _mm256_and_si256(q1, m0f)), xa));
                        a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q1, 4), m0f)), xb));
                    }
                    p0 = _mm256_add_epi32(p0, _mm256_madd_epi16(a0, ones));
                    p1 = _mm256_add_epi32(p1, _mm256_madd_epi16(a1, ones));
                } else {
                    for (int c = 0; c < 2; c++) {
                        __m256i xa = q4e_rp_bc4_256(xg + c * 8), xb = q4e_rp_bc4_256(xg + c * 8 + 4);
                        __m256i q0 = _mm256_load_si256((const __m256i *)(gp + (size_t)(2 * hh + c) * 64));
                        p0 = q4e_rp_dp256_u8i8(q4e_rp_dp256_u8i8(p0, _mm256_shuffle_epi8(lut, _mm256_and_si256(q0, m0f)), xa, ones),
                                               _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q0, 4), m0f)), xb, ones);
                        __m256i q1 = _mm256_load_si256((const __m256i *)(gp + (size_t)(2 * hh + c) * 64 + 32));
                        p1 = q4e_rp_dp256_u8i8(q4e_rp_dp256_u8i8(p1, _mm256_shuffle_epi8(lut, _mm256_and_si256(q1, m0f)), xa, ones),
                                               _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q1, 4), m0f)), xb, ones);
                    }
                }
                const int8_t *ls = (const int8_t *)(o + 64 + (size_t)((g << 1) + hh) * 16);
                __m256i S0 = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)ls));
                __m256i S1 = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(ls + 8)));
                I0 = _mm256_add_epi32(I0, _mm256_mullo_epi32(p0, S0));
                I1 = _mm256_add_epi32(I1, _mm256_mullo_epi32(p1, S1));
            }
        }
        __m256 sxs = _mm256_set1_ps(sx[s]);
        v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(I0), _mm256_mul_ps(_mm256_load_ps((const float *)o), sxs), v0);
        v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(I1), _mm256_mul_ps(_mm256_load_ps((const float *)(o + 32)), sxs), v1);
    }
    q4e_rp_store8_256(out_base, v0, nrows > 8 ? 8 : nrows);
    if (nrows > 8) q4e_rp_store8_256(out_base + 8, v1, nrows - 8);
}

#define Q4E_RP256_DEFINE_LUT16(NAME, LUT_ARR, BIAS, M_DEF) \
static void __attribute__((noinline)) NAME##_k8( \
    const uint8_t *tile, int s0, int s1, int h, const Q4eQxView *V, int t0, float acc[32][16], int a_off) { \
    q4e_rp256_iqlut16_k8_impl(tile, s0, s1, h, V, t0, acc, a_off, LUT_ARR, BIAS, M_DEF); \
} \
static void __attribute__((noinline)) NAME##_krem( \
    const uint8_t *tile, int s0, int s1, int h, const Q4eQxView *V, int t0, int nc, float acc[32][16], int a_off) { \
    q4e_rp256_iqlut16_krem_impl(tile, s0, s1, h, V, t0, nc, acc, a_off, LUT_ARR, BIAS, M_DEF); \
} \
static void __attribute__((noinline)) NAME##_b1( \
    const uint8_t *tile, int nsb, int nrows, const Q4eQxView *V, float *ob) { \
    q4e_rp256_iqlut16_b1_impl(tile, nsb, nrows, V, ob, LUT_ARR, BIAS, M_DEF); \
} \
static void __attribute__((noinline)) NAME##_qx( \
    const uint8_t *kp, int k, const Q4eQxView *V, float *out, int ldo, int nb, int i0, int i1) { \
    const int nsb = k >> 8; \
    const size_t tb = (size_t)nsb * Q4E_RP_TILE_IQ16; \
    if (nb == 1) { \
        for (int r = i0; r < i1; r += 16) \
            NAME##_b1(kp + (size_t)(r >> 4) * tb, nsb, i1 - r < 16 ? i1 - r : 16, V, out + r); \
        return; \
    } \
    float acc[32][16] __attribute__((aligned(32))); \
    for (int r = i0; r < i1; r += 16) { \
        int nrows = i1 - r < 16 ? i1 - r : 16; \
        const uint8_t *tile = kp + (size_t)(r >> 4) * tb; \
        float *ob = out + r; \
        int nh = nrows > 8 ? 2 : 1; \
        for (int tb0 = 0; tb0 < nb; tb0 += 32) { \
            int tbn = nb - tb0 < 32 ? nb - tb0 : 32; \
            memset(acc, 0, (size_t)tbn * 16 * sizeof(float)); \
            for (int s0 = 0; s0 < nsb; s0 += 4) { \
                int s1 = s0 + 4 < nsb ? s0 + 4 : nsb; \
                for (int h = 0; h < nh; h++) { \
                    int to = 0; \
                    for (; to + 8 <= tbn; to += 8) NAME##_k8(tile, s0, s1, h, V, tb0 + to, acc, to); \
                    if (to < tbn) NAME##_krem(tile, s0, s1, h, V, tb0 + to, tbn - to, acc, to); \
                } \
            } \
            for (int t = 0; t < tbn; t++) \
                memcpy(ob + (size_t)(tb0 + t) * ldo, acc[t], (size_t)nrows * sizeof(float)); \
        } \
    } \
}

static const uint8_t q4e_rp256_lut_iq2_16[16] = { 51,68,86,43,35,18,0,43, 43,43,43,43,43,43,43,43 };
static const uint8_t q4e_rp256_lut_iq1m[16]   = { 0,2,8,10,16,18,9,9, 9,9,9,9,9,9,9,9 };
Q4E_RP256_DEFINE_LUT16(q4e_rp256_iq2_16, q4e_rp256_lut_iq2_16, 43, 1)
Q4E_RP256_DEFINE_LUT16(q4e_rp256_iq1m,   q4e_rp256_lut_iq1m,    9, 4)
#undef Q4E_RP256_DEFINE_LUT16

// ---- AVX2: Q4_K (unsigned 0..15 -> M=8 deferred vpmaddwd! 8x fewer vpmaddwd, 0 spills, L1 K-blocked!)
static void __attribute__((noinline)) q4e_rp256_q4k_k8(
    const uint8_t *tile_base, int s0, int s1, int h, const Q4eQxView *V, int t0,
    float acc[32][16], int a_off) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    const int8_t *qxp[8]; const float *sxp[8]; const int32_t *sp[8];
    for (int t = 0; t < 8; t++) {
        qxp[t] = V->qx + (size_t)(t0 + t) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + t) * V->sx_stride;
        sp[t] = V->sumx32 + (size_t)(t0 + t) * V->s32_stride;
    }
    for (int s = s0; s < s1; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_Q4_K;
        int32_t Ibuf[8][8] __attribute__((aligned(32))), Mbuf[8][8] __attribute__((aligned(32)));
        memset(Ibuf, 0, sizeof(Ibuf));
        memset(Mbuf, 0, sizeof(Mbuf));
        for (int g = 0; g < 8; g++) {
            const uint8_t *gp = o + 384 + (size_t)g * 256 + (size_t)h * 32;
            int gg = (s << 3) + g;
            __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
            __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
            __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256();
            __m256i a6 = _mm256_setzero_si256(), a7 = _mm256_setzero_si256();
#if defined(__GNUC__) && !defined(__clang__)
            #pragma GCC unroll 1
#endif
            for (int c = 0; c < 4; c++) {
                __m256i q = _mm256_load_si256((const __m256i *)(gp + (size_t)c * 64));
                __m256i w0 = _mm256_and_si256(q, m0f);
                size_t xo = (size_t)gg * 32 + (size_t)c * 8;
                a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[0] + xo)));
                a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[1] + xo)));
                a2 = _mm256_add_epi16(a2, _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[2] + xo)));
                a3 = _mm256_add_epi16(a3, _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[3] + xo)));
                a4 = _mm256_add_epi16(a4, _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[4] + xo)));
                a5 = _mm256_add_epi16(a5, _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[5] + xo)));
                a6 = _mm256_add_epi16(a6, _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[6] + xo)));
                a7 = _mm256_add_epi16(a7, _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[7] + xo)));
                __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f);
                xo += 4;
                a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[0] + xo)));
                a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[1] + xo)));
                a2 = _mm256_add_epi16(a2, _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[2] + xo)));
                a3 = _mm256_add_epi16(a3, _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[3] + xo)));
                a4 = _mm256_add_epi16(a4, _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[4] + xo)));
                a5 = _mm256_add_epi16(a5, _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[5] + xo)));
                a6 = _mm256_add_epi16(a6, _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[6] + xo)));
                a7 = _mm256_add_epi16(a7, _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[7] + xo)));
            }
            __m256i S = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(o + 128 + (size_t)g * 16 + (size_t)h * 8)));
            __m256i Mn = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(o + 256 + (size_t)g * 16 + (size_t)h * 8)));
            __m256i *Ip = (__m256i *)Ibuf, *Mp = (__m256i *)Mbuf;
            Ip[0] = _mm256_add_epi32(Ip[0], _mm256_mullo_epi32(_mm256_madd_epi16(a0, ones), S));
            Ip[1] = _mm256_add_epi32(Ip[1], _mm256_mullo_epi32(_mm256_madd_epi16(a1, ones), S));
            Ip[2] = _mm256_add_epi32(Ip[2], _mm256_mullo_epi32(_mm256_madd_epi16(a2, ones), S));
            Ip[3] = _mm256_add_epi32(Ip[3], _mm256_mullo_epi32(_mm256_madd_epi16(a3, ones), S));
            Ip[4] = _mm256_add_epi32(Ip[4], _mm256_mullo_epi32(_mm256_madd_epi16(a4, ones), S));
            Ip[5] = _mm256_add_epi32(Ip[5], _mm256_mullo_epi32(_mm256_madd_epi16(a5, ones), S));
            Ip[6] = _mm256_add_epi32(Ip[6], _mm256_mullo_epi32(_mm256_madd_epi16(a6, ones), S));
            Ip[7] = _mm256_add_epi32(Ip[7], _mm256_mullo_epi32(_mm256_madd_epi16(a7, ones), S));
            for (int t = 0; t < 8; t++)
                Mp[t] = _mm256_add_epi32(Mp[t], _mm256_mullo_epi32(Mn, _mm256_set1_epi32(sp[t][gg])));
        }
        __m256 D = _mm256_load_ps((const float *)(o + (size_t)h * 32));
        __m256 Dm = _mm256_load_ps((const float *)(o + 64 + (size_t)h * 32));
        for (int t = 0; t < 8; t++) {
            __m256 xsv = _mm256_set1_ps(sxp[t][s]);
            __m256 v = _mm256_loadu_ps(&acc[a_off + t][h * 8]);
            v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *)Ibuf[t])), _mm256_mul_ps(D, xsv), v);
            v = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *)Mbuf[t])), _mm256_mul_ps(Dm, xsv), v);
            _mm256_storeu_ps(&acc[a_off + t][h * 8], v);
        }
    }
}

static void __attribute__((noinline)) q4e_rp256_q4k_krem(
    const uint8_t *tile_base, int s0, int s1, int h, const Q4eQxView *V, int t0, int nc,
    float acc[32][16], int a_off) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    const int8_t *qxp[7]; const float *sxp[7]; const int32_t *sp[7];
    for (int t = 0; t < nc; t++) {
        qxp[t] = V->qx + (size_t)(t0 + t) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + t) * V->sx_stride;
        sp[t] = V->sumx32 + (size_t)(t0 + t) * V->s32_stride;
    }
    for (int s = s0; s < s1; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_Q4_K;
        int32_t Ibuf[7][8] __attribute__((aligned(32))), Mbuf[7][8] __attribute__((aligned(32)));
        memset(Ibuf, 0, (size_t)nc * 32);
        memset(Mbuf, 0, (size_t)nc * 32);
        for (int g = 0; g < 8; g++) {
            const uint8_t *gp = o + 384 + (size_t)g * 256 + (size_t)h * 32;
            int gg = (s << 3) + g;
            __m256i a[7];
            for (int t = 0; t < nc; t++) a[t] = _mm256_setzero_si256();
            for (int c = 0; c < 4; c++) {
                __m256i q = _mm256_load_si256((const __m256i *)(gp + (size_t)c * 64));
                __m256i w0 = _mm256_and_si256(q, m0f);
                __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f);
                size_t xo = (size_t)gg * 32 + (size_t)c * 8;
                for (int t = 0; t < nc; t++) {
                    a[t] = _mm256_add_epi16(a[t], _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[t] + xo)));
                    a[t] = _mm256_add_epi16(a[t], _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[t] + xo + 4)));
                }
            }
            __m256i S = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(o + 128 + (size_t)g * 16 + (size_t)h * 8)));
            __m256i Mn = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(o + 256 + (size_t)g * 16 + (size_t)h * 8)));
            __m256i *Ip = (__m256i *)Ibuf, *Mp = (__m256i *)Mbuf;
            for (int t = 0; t < nc; t++) {
                Ip[t] = _mm256_add_epi32(Ip[t], _mm256_mullo_epi32(_mm256_madd_epi16(a[t], ones), S));
                Mp[t] = _mm256_add_epi32(Mp[t], _mm256_mullo_epi32(Mn, _mm256_set1_epi32(sp[t][gg])));
            }
        }
        __m256 D = _mm256_load_ps((const float *)(o + (size_t)h * 32));
        __m256 Dm = _mm256_load_ps((const float *)(o + 64 + (size_t)h * 32));
        for (int t = 0; t < nc; t++) {
            __m256 xsv = _mm256_set1_ps(sxp[t][s]);
            __m256 v = _mm256_loadu_ps(&acc[a_off + t][h * 8]);
            v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *)Ibuf[t])), _mm256_mul_ps(D, xsv), v);
            v = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *)Mbuf[t])), _mm256_mul_ps(Dm, xsv), v);
            _mm256_storeu_ps(&acc[a_off + t][h * 8], v);
        }
    }
}

static void __attribute__((noinline)) q4e_rp256_q4k_b1(
    const uint8_t *tile_base, int nsb, int nrows, const Q4eQxView *V, float *out_base) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    const int8_t *qx = V->qx;
    const float *sx = V->sx;
    const int32_t *s32 = V->sumx32;
    __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
    for (int s = 0; s < nsb; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_Q4_K;
        if (s + 1 < nsb) _mm_prefetch((const char *)(o + Q4E_RP_TILE_Q4_K), _MM_HINT_T0);
        __m256i I0 = _mm256_setzero_si256(), I1 = _mm256_setzero_si256();
        __m256i M0 = _mm256_setzero_si256(), M1 = _mm256_setzero_si256();
        for (int g = 0; g < 8; g++) {
            const uint8_t *gp = o + 384 + (size_t)g * 256;
            int gg = (s << 3) + g;
            const int8_t *xg = qx + (size_t)gg * 32;
            __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
            for (int c = 0; c < 4; c++) {
                __m256i xa = q4e_rp_bc4_256(xg + c * 8), xb = q4e_rp_bc4_256(xg + c * 8 + 4);
                __m256i q0 = _mm256_load_si256((const __m256i *)(gp + (size_t)c * 64));
                a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(_mm256_and_si256(q0, m0f), xa));
                a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q0, 4), m0f), xb));
                __m256i q1 = _mm256_load_si256((const __m256i *)(gp + (size_t)c * 64 + 32));
                a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(_mm256_and_si256(q1, m0f), xa));
                a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q1, 4), m0f), xb));
            }
            __m256i S0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(o + 128 + (size_t)g * 16)));
            __m256i S1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(o + 128 + (size_t)g * 16 + 8)));
            __m256i Mn0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(o + 256 + (size_t)g * 16)));
            __m256i Mn1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(o + 256 + (size_t)g * 16 + 8)));
            __m256i sumv = _mm256_set1_epi32(s32[gg]);
            I0 = _mm256_add_epi32(I0, _mm256_mullo_epi32(_mm256_madd_epi16(a0, ones), S0));
            I1 = _mm256_add_epi32(I1, _mm256_mullo_epi32(_mm256_madd_epi16(a1, ones), S1));
            M0 = _mm256_add_epi32(M0, _mm256_mullo_epi32(Mn0, sumv));
            M1 = _mm256_add_epi32(M1, _mm256_mullo_epi32(Mn1, sumv));
        }
        __m256 xsv = _mm256_set1_ps(sx[s]);
        v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(I0), _mm256_mul_ps(_mm256_load_ps((const float *)o), xsv), v0);
        v0 = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(M0), _mm256_mul_ps(_mm256_load_ps((const float *)(o + 64)), xsv), v0);
        v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(I1), _mm256_mul_ps(_mm256_load_ps((const float *)(o + 32)), xsv), v1);
        v1 = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(M1), _mm256_mul_ps(_mm256_load_ps((const float *)(o + 96)), xsv), v1);
    }
    q4e_rp_store8_256(out_base, v0, nrows > 8 ? 8 : nrows);
    if (nrows > 8) q4e_rp_store8_256(out_base + 8, v1, nrows - 8);
}

static void __attribute__((noinline)) q4e_rp256_q4k_qx(
    const uint8_t *kp, int k, const Q4eQxView *V, float *out, int ldo, int nb, int i0, int i1) {
    const int nsb = k >> 8;
    const size_t tb = (size_t)nsb * Q4E_RP_TILE_Q4_K;
    if (nb == 1) {
        for (int r = i0; r < i1; r += 16)
            q4e_rp256_q4k_b1(kp + (size_t)(r >> 4) * tb, nsb, i1 - r < 16 ? i1 - r : 16, V, out + r);
        return;
    }
    float acc[32][16] __attribute__((aligned(32)));
    for (int r = i0; r < i1; r += 16) {
        int nrows = i1 - r < 16 ? i1 - r : 16;
        const uint8_t *tile = kp + (size_t)(r >> 4) * tb;
        float *ob = out + r;
        int nh = nrows > 8 ? 2 : 1;
        for (int tb0 = 0; tb0 < nb; tb0 += 32) {
            int tbn = nb - tb0 < 32 ? nb - tb0 : 32;
            memset(acc, 0, (size_t)tbn * 16 * sizeof(float));
            for (int s0 = 0; s0 < nsb; s0 += 4) {
                int s1 = s0 + 4 < nsb ? s0 + 4 : nsb;
                for (int h = 0; h < nh; h++) {
                    int to = 0;
                    for (; to + 8 <= tbn; to += 8) q4e_rp256_q4k_k8(tile, s0, s1, h, V, tb0 + to, acc, to);
                    if (to < tbn) q4e_rp256_q4k_krem(tile, s0, s1, h, V, tb0 + to, tbn - to, acc, to);
                }
            }
            for (int t = 0; t < tbn; t++)
                memcpy(ob + (size_t)(tb0 + t) * ldo, acc[t], (size_t)nrows * sizeof(float));
        }
    }
}

// ---- AVX2: Q5_K (unsigned 0..31 -> M=4 deferred vpmaddwd! 4x fewer vpmaddwd, 0 spills, L1 K-blocked!)
static void __attribute__((noinline)) q4e_rp256_q5k_k8(
    const uint8_t *tile_base, int s0, int s1, int h, const Q4eQxView *V, int t0,
    float acc[32][16], int a_off) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    const int8_t *qxp[8]; const float *sxp[8]; const int32_t *sp[8];
    for (int t = 0; t < 8; t++) {
        qxp[t] = V->qx + (size_t)(t0 + t) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + t) * V->sx_stride;
        sp[t] = V->sumx32 + (size_t)(t0 + t) * V->s32_stride;
    }
    for (int s = s0; s < s1; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_Q5_K;
        const uint64_t *qhp = (const uint64_t *)(o + 2432);
        int32_t Ibuf[8][8] __attribute__((aligned(32))), Mbuf[8][8] __attribute__((aligned(32)));
        memset(Ibuf, 0, sizeof(Ibuf));
        memset(Mbuf, 0, sizeof(Mbuf));
        for (int g = 0; g < 8; g++) {
            const uint8_t *gp = o + 384 + (size_t)g * 256 + (size_t)h * 32;
            const uint64_t *qhg = qhp + (size_t)g * 8;
            int gg = (s << 3) + g;
            __m256i S = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(o + 128 + (size_t)g * 16 + (size_t)h * 8)));
            __m256i Mn = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(o + 256 + (size_t)g * 16 + (size_t)h * 8)));
            __m256i *Ip = (__m256i *)Ibuf, *Mp = (__m256i *)Mbuf;
            for (int hc = 0; hc < 2; hc++) {
                __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
                __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
                __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256();
                __m256i a6 = _mm256_setzero_si256(), a7 = _mm256_setzero_si256();
#if defined(__GNUC__) && !defined(__clang__)
                #pragma GCC unroll 1
#endif
                for (int cc = 0; cc < 2; cc++) {
                    int c = hc * 2 + cc;
                    __m256i q = _mm256_load_si256((const __m256i *)(gp + (size_t)c * 64));
                    uint32_t m0 = (uint32_t)(qhg[2 * c]     >> (32 * h));
                    uint32_t m1 = (uint32_t)(qhg[2 * c + 1] >> (32 * h));
                    __m256i w0 = _mm256_or_si256(_mm256_and_si256(q, m0f), q4e_rp256_mask32_to_b16(m0));
                    size_t xo = (size_t)gg * 32 + (size_t)c * 8;
                    a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[0] + xo)));
                    a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[1] + xo)));
                    a2 = _mm256_add_epi16(a2, _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[2] + xo)));
                    a3 = _mm256_add_epi16(a3, _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[3] + xo)));
                    a4 = _mm256_add_epi16(a4, _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[4] + xo)));
                    a5 = _mm256_add_epi16(a5, _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[5] + xo)));
                    a6 = _mm256_add_epi16(a6, _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[6] + xo)));
                    a7 = _mm256_add_epi16(a7, _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[7] + xo)));
                    __m256i w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 4), m0f), q4e_rp256_mask32_to_b16(m1));
                    xo += 4;
                    a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[0] + xo)));
                    a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[1] + xo)));
                    a2 = _mm256_add_epi16(a2, _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[2] + xo)));
                    a3 = _mm256_add_epi16(a3, _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[3] + xo)));
                    a4 = _mm256_add_epi16(a4, _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[4] + xo)));
                    a5 = _mm256_add_epi16(a5, _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[5] + xo)));
                    a6 = _mm256_add_epi16(a6, _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[6] + xo)));
                    a7 = _mm256_add_epi16(a7, _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[7] + xo)));
                }
                Ip[0] = _mm256_add_epi32(Ip[0], _mm256_mullo_epi32(_mm256_madd_epi16(a0, ones), S));
                Ip[1] = _mm256_add_epi32(Ip[1], _mm256_mullo_epi32(_mm256_madd_epi16(a1, ones), S));
                Ip[2] = _mm256_add_epi32(Ip[2], _mm256_mullo_epi32(_mm256_madd_epi16(a2, ones), S));
                Ip[3] = _mm256_add_epi32(Ip[3], _mm256_mullo_epi32(_mm256_madd_epi16(a3, ones), S));
                Ip[4] = _mm256_add_epi32(Ip[4], _mm256_mullo_epi32(_mm256_madd_epi16(a4, ones), S));
                Ip[5] = _mm256_add_epi32(Ip[5], _mm256_mullo_epi32(_mm256_madd_epi16(a5, ones), S));
                Ip[6] = _mm256_add_epi32(Ip[6], _mm256_mullo_epi32(_mm256_madd_epi16(a6, ones), S));
                Ip[7] = _mm256_add_epi32(Ip[7], _mm256_mullo_epi32(_mm256_madd_epi16(a7, ones), S));
            }
            for (int t = 0; t < 8; t++)
                Mp[t] = _mm256_add_epi32(Mp[t], _mm256_mullo_epi32(Mn, _mm256_set1_epi32(sp[t][gg])));
        }
        __m256 D = _mm256_load_ps((const float *)(o + (size_t)h * 32));
        __m256 Dm = _mm256_load_ps((const float *)(o + 64 + (size_t)h * 32));
        for (int t = 0; t < 8; t++) {
            __m256 xsv = _mm256_set1_ps(sxp[t][s]);
            __m256 v = _mm256_loadu_ps(&acc[a_off + t][h * 8]);
            v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *)Ibuf[t])), _mm256_mul_ps(D, xsv), v);
            v = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *)Mbuf[t])), _mm256_mul_ps(Dm, xsv), v);
            _mm256_storeu_ps(&acc[a_off + t][h * 8], v);
        }
    }
}

static void __attribute__((noinline)) q4e_rp256_q5k_krem(
    const uint8_t *tile_base, int s0, int s1, int h, const Q4eQxView *V, int t0, int nc,
    float acc[32][16], int a_off) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    const int8_t *qxp[7]; const float *sxp[7]; const int32_t *sp[7];
    for (int t = 0; t < nc; t++) {
        qxp[t] = V->qx + (size_t)(t0 + t) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + t) * V->sx_stride;
        sp[t] = V->sumx32 + (size_t)(t0 + t) * V->s32_stride;
    }
    for (int s = s0; s < s1; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_Q5_K;
        const uint64_t *qhp = (const uint64_t *)(o + 2432);
        int32_t Ibuf[7][8] __attribute__((aligned(32))), Mbuf[7][8] __attribute__((aligned(32)));
        memset(Ibuf, 0, (size_t)nc * 32);
        memset(Mbuf, 0, (size_t)nc * 32);
        for (int g = 0; g < 8; g++) {
            const uint8_t *gp = o + 384 + (size_t)g * 256 + (size_t)h * 32;
            const uint64_t *qhg = qhp + (size_t)g * 8;
            int gg = (s << 3) + g;
            __m256i p[7];
            for (int t = 0; t < nc; t++) p[t] = _mm256_setzero_si256();
            for (int hc = 0; hc < 2; hc++) {
                __m256i a[7];
                for (int t = 0; t < nc; t++) a[t] = _mm256_setzero_si256();
                for (int cc = 0; cc < 2; cc++) {
                    int c = hc * 2 + cc;
                    __m256i q = _mm256_load_si256((const __m256i *)(gp + (size_t)c * 64));
                    uint32_t m0 = (uint32_t)(qhg[2 * c]     >> (32 * h));
                    uint32_t m1 = (uint32_t)(qhg[2 * c + 1] >> (32 * h));
                    __m256i w0 = _mm256_or_si256(_mm256_and_si256(q, m0f), q4e_rp256_mask32_to_b16(m0));
                    __m256i w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 4), m0f), q4e_rp256_mask32_to_b16(m1));
                    size_t xo = (size_t)gg * 32 + (size_t)c * 8;
                    for (int t = 0; t < nc; t++) {
                        a[t] = _mm256_add_epi16(a[t], _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[t] + xo)));
                        a[t] = _mm256_add_epi16(a[t], _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[t] + xo + 4)));
                    }
                }
                for (int t = 0; t < nc; t++) p[t] = _mm256_add_epi32(p[t], _mm256_madd_epi16(a[t], ones));
            }
            __m256i S = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(o + 128 + (size_t)g * 16 + (size_t)h * 8)));
            __m256i Mn = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(o + 256 + (size_t)g * 16 + (size_t)h * 8)));
            __m256i *Ip = (__m256i *)Ibuf, *Mp = (__m256i *)Mbuf;
            for (int t = 0; t < nc; t++) {
                Ip[t] = _mm256_add_epi32(Ip[t], _mm256_mullo_epi32(p[t], S));
                Mp[t] = _mm256_add_epi32(Mp[t], _mm256_mullo_epi32(Mn, _mm256_set1_epi32(sp[t][gg])));
            }
        }
        __m256 D = _mm256_load_ps((const float *)(o + (size_t)h * 32));
        __m256 Dm = _mm256_load_ps((const float *)(o + 64 + (size_t)h * 32));
        for (int t = 0; t < nc; t++) {
            __m256 xsv = _mm256_set1_ps(sxp[t][s]);
            __m256 v = _mm256_loadu_ps(&acc[a_off + t][h * 8]);
            v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *)Ibuf[t])), _mm256_mul_ps(D, xsv), v);
            v = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *)Mbuf[t])), _mm256_mul_ps(Dm, xsv), v);
            _mm256_storeu_ps(&acc[a_off + t][h * 8], v);
        }
    }
}

static void __attribute__((noinline)) q4e_rp256_q5k_b1(
    const uint8_t *tile_base, int nsb, int nrows, const Q4eQxView *V, float *out_base) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    const int8_t *qx = V->qx;
    const float *sx = V->sx;
    const int32_t *s32 = V->sumx32;
    __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
    for (int s = 0; s < nsb; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_Q5_K;
        if (s + 1 < nsb) _mm_prefetch((const char *)(o + Q4E_RP_TILE_Q5_K), _MM_HINT_T0);
        const uint64_t *qhp = (const uint64_t *)(o + 2432);
        __m256i I0 = _mm256_setzero_si256(), I1 = _mm256_setzero_si256();
        __m256i M0 = _mm256_setzero_si256(), M1 = _mm256_setzero_si256();
        for (int g = 0; g < 8; g++) {
            const uint8_t *gp = o + 384 + (size_t)g * 256;
            const uint64_t *qhg = qhp + (size_t)g * 8;
            int gg = (s << 3) + g;
            const int8_t *xg = qx + (size_t)gg * 32;
            __m256i p0 = _mm256_setzero_si256(), p1 = _mm256_setzero_si256();
            for (int hc = 0; hc < 2; hc++) {
                __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
                for (int cc = 0; cc < 2; cc++) {
                    int c = hc * 2 + cc;
                    __m256i xa = q4e_rp_bc4_256(xg + c * 8), xb = q4e_rp_bc4_256(xg + c * 8 + 4);
                    uint64_t mh0 = qhg[2 * c], mh1 = qhg[2 * c + 1];
                    __m256i q0 = _mm256_load_si256((const __m256i *)(gp + (size_t)c * 64));
                    a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(q0, m0f), q4e_rp256_mask32_to_b16((uint32_t)mh0)), xa));
                    a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q0, 4), m0f), q4e_rp256_mask32_to_b16((uint32_t)mh1)), xb));
                    __m256i q1 = _mm256_load_si256((const __m256i *)(gp + (size_t)c * 64 + 32));
                    a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(q1, m0f), q4e_rp256_mask32_to_b16((uint32_t)(mh0 >> 32))), xa));
                    a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q1, 4), m0f), q4e_rp256_mask32_to_b16((uint32_t)(mh1 >> 32))), xb));
                }
                p0 = _mm256_add_epi32(p0, _mm256_madd_epi16(a0, ones));
                p1 = _mm256_add_epi32(p1, _mm256_madd_epi16(a1, ones));
            }
            __m256i S0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(o + 128 + (size_t)g * 16)));
            __m256i S1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(o + 128 + (size_t)g * 16 + 8)));
            __m256i Mn0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(o + 256 + (size_t)g * 16)));
            __m256i Mn1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(o + 256 + (size_t)g * 16 + 8)));
            __m256i sumv = _mm256_set1_epi32(s32[gg]);
            I0 = _mm256_add_epi32(I0, _mm256_mullo_epi32(p0, S0));
            I1 = _mm256_add_epi32(I1, _mm256_mullo_epi32(p1, S1));
            M0 = _mm256_add_epi32(M0, _mm256_mullo_epi32(Mn0, sumv));
            M1 = _mm256_add_epi32(M1, _mm256_mullo_epi32(Mn1, sumv));
        }
        __m256 xsv = _mm256_set1_ps(sx[s]);
        v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(I0), _mm256_mul_ps(_mm256_load_ps((const float *)o), xsv), v0);
        v0 = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(M0), _mm256_mul_ps(_mm256_load_ps((const float *)(o + 64)), xsv), v0);
        v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(I1), _mm256_mul_ps(_mm256_load_ps((const float *)(o + 32)), xsv), v1);
        v1 = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(M1), _mm256_mul_ps(_mm256_load_ps((const float *)(o + 96)), xsv), v1);
    }
    q4e_rp_store8_256(out_base, v0, nrows > 8 ? 8 : nrows);
    if (nrows > 8) q4e_rp_store8_256(out_base + 8, v1, nrows - 8);
}

static void __attribute__((noinline)) q4e_rp256_q5k_qx(
    const uint8_t *kp, int k, const Q4eQxView *V, float *out, int ldo, int nb, int i0, int i1) {
    const int nsb = k >> 8;
    const size_t tb = (size_t)nsb * Q4E_RP_TILE_Q5_K;
    if (nb == 1) {
        for (int r = i0; r < i1; r += 16)
            q4e_rp256_q5k_b1(kp + (size_t)(r >> 4) * tb, nsb, i1 - r < 16 ? i1 - r : 16, V, out + r);
        return;
    }
    float acc[32][16] __attribute__((aligned(32)));
    for (int r = i0; r < i1; r += 16) {
        int nrows = i1 - r < 16 ? i1 - r : 16;
        const uint8_t *tile = kp + (size_t)(r >> 4) * tb;
        float *ob = out + r;
        int nh = nrows > 8 ? 2 : 1;
        for (int tb0 = 0; tb0 < nb; tb0 += 32) {
            int tbn = nb - tb0 < 32 ? nb - tb0 : 32;
            memset(acc, 0, (size_t)tbn * 16 * sizeof(float));
            for (int s0 = 0; s0 < nsb; s0 += 4) {
                int s1 = s0 + 4 < nsb ? s0 + 4 : nsb;
                for (int h = 0; h < nh; h++) {
                    int to = 0;
                    for (; to + 8 <= tbn; to += 8) q4e_rp256_q5k_k8(tile, s0, s1, h, V, tb0 + to, acc, to);
                    if (to < tbn) q4e_rp256_q5k_krem(tile, s0, s1, h, V, tb0 + to, tbn - to, acc, to);
                }
            }
            for (int t = 0; t < tbn; t++)
                memcpy(ob + (size_t)(tb0 + t) * ldo, acc[t], (size_t)nrows * sizeof(float));
        }
    }
}

// ---- AVX2: Q6_K (unsigned 0..63 -> M=2 deferred vpmaddwd! 2x fewer vpmaddwd, 0 spills, L1 K-blocked!)
static void __attribute__((noinline)) q4e_rp256_q6k_k8(
    const uint8_t *tile_base, int s0, int s1, int h, const Q4eQxView *V, int t0,
    float acc[32][16], int a_off) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256i m30 = _mm256_set1_epi8(0x30);
    const __m256i ones = _mm256_set1_epi16(1);
    const int8_t *qxp[8]; const float *sxp[8]; const int32_t *sp[8];
    for (int t = 0; t < 8; t++) {
        qxp[t] = V->qx + (size_t)(t0 + t) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + t) * V->sx_stride;
        sp[t] = V->sumx16 + (size_t)(t0 + t) * V->s16_stride;
    }
    for (int s = s0; s < s1; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_Q6_K;
        int32_t Ibuf[8][8] __attribute__((aligned(32)));
        memset(Ibuf, 0, sizeof(Ibuf));
        for (int g = 0; g < 8; g++) {
            const uint8_t *qlp = o + 320 + (size_t)g * 256 + (size_t)h * 32;
            const uint8_t *qhp = o + 2368 + (size_t)g * 128 + (size_t)h * 32;
            for (int hh = 0; hh < 2; hh++) {
                int sg = (s << 4) + (g << 1) + hh;
                __m256i h2 = _mm256_load_si256((const __m256i *)(qhp + (size_t)hh * 64));
                __m256i q0 = _mm256_load_si256((const __m256i *)(qlp + (size_t)hh * 128));
                __m256i w0 = _mm256_or_si256(_mm256_and_si256(q0, m0f), _mm256_and_si256(_mm256_slli_epi16(h2, 4), m30));
                __m256i w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q0, 4), m0f), _mm256_and_si256(_mm256_slli_epi16(h2, 2), m30));
                size_t xo = (size_t)sg * 16;
                __m256i p0 = _mm256_add_epi32(_mm256_set1_epi32(-32 * sp[0][sg]), _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[0] + xo)), _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[0] + xo + 4))), ones));
                __m256i p1 = _mm256_add_epi32(_mm256_set1_epi32(-32 * sp[1][sg]), _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[1] + xo)), _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[1] + xo + 4))), ones));
                __m256i p2 = _mm256_add_epi32(_mm256_set1_epi32(-32 * sp[2][sg]), _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[2] + xo)), _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[2] + xo + 4))), ones));
                __m256i p3 = _mm256_add_epi32(_mm256_set1_epi32(-32 * sp[3][sg]), _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[3] + xo)), _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[3] + xo + 4))), ones));
                __m256i p4 = _mm256_add_epi32(_mm256_set1_epi32(-32 * sp[4][sg]), _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[4] + xo)), _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[4] + xo + 4))), ones));
                __m256i p5 = _mm256_add_epi32(_mm256_set1_epi32(-32 * sp[5][sg]), _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[5] + xo)), _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[5] + xo + 4))), ones));
                __m256i p6 = _mm256_add_epi32(_mm256_set1_epi32(-32 * sp[6][sg]), _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[6] + xo)), _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[6] + xo + 4))), ones));
                __m256i p7 = _mm256_add_epi32(_mm256_set1_epi32(-32 * sp[7][sg]), _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[7] + xo)), _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[7] + xo + 4))), ones));

                __m256i q1 = _mm256_load_si256((const __m256i *)(qlp + (size_t)hh * 128 + 64));
                __m256i w2 = _mm256_or_si256(_mm256_and_si256(q1, m0f), _mm256_and_si256(h2, m30));
                __m256i w3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q1, 4), m0f), _mm256_and_si256(_mm256_srli_epi16(h2, 2), m30));
                xo += 8;
                p0 = _mm256_add_epi32(p0, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w2, q4e_rp_bc4_256(qxp[0] + xo)), _mm256_maddubs_epi16(w3, q4e_rp_bc4_256(qxp[0] + xo + 4))), ones));
                p1 = _mm256_add_epi32(p1, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w2, q4e_rp_bc4_256(qxp[1] + xo)), _mm256_maddubs_epi16(w3, q4e_rp_bc4_256(qxp[1] + xo + 4))), ones));
                p2 = _mm256_add_epi32(p2, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w2, q4e_rp_bc4_256(qxp[2] + xo)), _mm256_maddubs_epi16(w3, q4e_rp_bc4_256(qxp[2] + xo + 4))), ones));
                p3 = _mm256_add_epi32(p3, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w2, q4e_rp_bc4_256(qxp[3] + xo)), _mm256_maddubs_epi16(w3, q4e_rp_bc4_256(qxp[3] + xo + 4))), ones));
                p4 = _mm256_add_epi32(p4, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w2, q4e_rp_bc4_256(qxp[4] + xo)), _mm256_maddubs_epi16(w3, q4e_rp_bc4_256(qxp[4] + xo + 4))), ones));
                p5 = _mm256_add_epi32(p5, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w2, q4e_rp_bc4_256(qxp[5] + xo)), _mm256_maddubs_epi16(w3, q4e_rp_bc4_256(qxp[5] + xo + 4))), ones));
                p6 = _mm256_add_epi32(p6, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w2, q4e_rp_bc4_256(qxp[6] + xo)), _mm256_maddubs_epi16(w3, q4e_rp_bc4_256(qxp[6] + xo + 4))), ones));
                p7 = _mm256_add_epi32(p7, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w2, q4e_rp_bc4_256(qxp[7] + xo)), _mm256_maddubs_epi16(w3, q4e_rp_bc4_256(qxp[7] + xo + 4))), ones));

                __m256i S = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(o + 64 + (size_t)((g << 1) + hh) * 16 + (size_t)h * 8)));
                __m256i *Ip = (__m256i *)Ibuf;
                Ip[0] = _mm256_add_epi32(Ip[0], _mm256_mullo_epi32(p0, S));
                Ip[1] = _mm256_add_epi32(Ip[1], _mm256_mullo_epi32(p1, S));
                Ip[2] = _mm256_add_epi32(Ip[2], _mm256_mullo_epi32(p2, S));
                Ip[3] = _mm256_add_epi32(Ip[3], _mm256_mullo_epi32(p3, S));
                Ip[4] = _mm256_add_epi32(Ip[4], _mm256_mullo_epi32(p4, S));
                Ip[5] = _mm256_add_epi32(Ip[5], _mm256_mullo_epi32(p5, S));
                Ip[6] = _mm256_add_epi32(Ip[6], _mm256_mullo_epi32(p6, S));
                Ip[7] = _mm256_add_epi32(Ip[7], _mm256_mullo_epi32(p7, S));
            }
        }
        __m256 D = _mm256_load_ps((const float *)(o + (size_t)h * 32));
        for (int t = 0; t < 8; t++) {
            __m256 prev = _mm256_loadu_ps(&acc[a_off + t][h * 8]);
            _mm256_storeu_ps(&acc[a_off + t][h * 8],
                _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *)Ibuf[t])),
                                _mm256_mul_ps(D, _mm256_set1_ps(sxp[t][s])), prev));
        }
    }
}

static void __attribute__((noinline)) q4e_rp256_q6k_krem(
    const uint8_t *tile_base, int s0, int s1, int h, const Q4eQxView *V, int t0, int nc,
    float acc[32][16], int a_off) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256i m30 = _mm256_set1_epi8(0x30);
    const __m256i ones = _mm256_set1_epi16(1);
    const int8_t *qxp[7]; const float *sxp[7]; const int32_t *sp[7];
    for (int t = 0; t < nc; t++) {
        qxp[t] = V->qx + (size_t)(t0 + t) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + t) * V->sx_stride;
        sp[t] = V->sumx16 + (size_t)(t0 + t) * V->s16_stride;
    }
    for (int s = s0; s < s1; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_Q6_K;
        int32_t Ibuf[7][8] __attribute__((aligned(32)));
        memset(Ibuf, 0, (size_t)nc * 32);
        for (int g = 0; g < 8; g++) {
            const uint8_t *qlp = o + 320 + (size_t)g * 256 + (size_t)h * 32;
            const uint8_t *qhp = o + 2368 + (size_t)g * 128 + (size_t)h * 32;
            for (int hh = 0; hh < 2; hh++) {
                int sg = (s << 4) + (g << 1) + hh;
                __m256i h2 = _mm256_load_si256((const __m256i *)(qhp + (size_t)hh * 64));
                __m256i q0 = _mm256_load_si256((const __m256i *)(qlp + (size_t)hh * 128));
                __m256i q1 = _mm256_load_si256((const __m256i *)(qlp + (size_t)hh * 128 + 64));
                __m256i w0 = _mm256_or_si256(_mm256_and_si256(q0, m0f), _mm256_and_si256(_mm256_slli_epi16(h2, 4), m30));
                __m256i w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q0, 4), m0f), _mm256_and_si256(_mm256_slli_epi16(h2, 2), m30));
                __m256i w2 = _mm256_or_si256(_mm256_and_si256(q1, m0f), _mm256_and_si256(h2, m30));
                __m256i w3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q1, 4), m0f), _mm256_and_si256(_mm256_srli_epi16(h2, 2), m30));
                __m256i S = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(o + 64 + (size_t)((g << 1) + hh) * 16 + (size_t)h * 8)));
                __m256i *Ip = (__m256i *)Ibuf;
                size_t xo = (size_t)sg * 16;
                for (int t = 0; t < nc; t++) {
                    const int8_t *xt = qxp[t] + xo;
                    __m256i p = _mm256_set1_epi32(-32 * sp[t][sg]);
                    p = _mm256_add_epi32(p, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q4e_rp_bc4_256(xt)), _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(xt + 4))), ones));
                    p = _mm256_add_epi32(p, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w2, q4e_rp_bc4_256(xt + 8)), _mm256_maddubs_epi16(w3, q4e_rp_bc4_256(xt + 12))), ones));
                    Ip[t] = _mm256_add_epi32(Ip[t], _mm256_mullo_epi32(p, S));
                }
            }
        }
        __m256 D = _mm256_load_ps((const float *)(o + (size_t)h * 32));
        for (int t = 0; t < nc; t++) {
            __m256 prev = _mm256_loadu_ps(&acc[a_off + t][h * 8]);
            _mm256_storeu_ps(&acc[a_off + t][h * 8],
                _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *)Ibuf[t])),
                                _mm256_mul_ps(D, _mm256_set1_ps(sxp[t][s])), prev));
        }
    }
}

static void __attribute__((noinline)) q4e_rp256_q6k_b1(
    const uint8_t *tile_base, int nsb, int nrows, const Q4eQxView *V, float *out_base) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256i m30 = _mm256_set1_epi8(0x30);
    const __m256i ones = _mm256_set1_epi16(1);
    const int8_t *qx = V->qx;
    const float *sx = V->sx;
    const int32_t *s16 = V->sumx16;
    __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
    for (int s = 0; s < nsb; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_Q6_K;
        if (s + 1 < nsb) _mm_prefetch((const char *)(o + Q4E_RP_TILE_Q6_K), _MM_HINT_T0);
        __m256i I0 = _mm256_setzero_si256(), I1 = _mm256_setzero_si256();
        for (int g = 0; g < 8; g++) {
            const uint8_t *qlp = o + 320 + (size_t)g * 256;
            const uint8_t *qhp = o + 2368 + (size_t)g * 128;
            for (int hh = 0; hh < 2; hh++) {
                int sg = (s << 4) + (g << 1) + hh;
                const int8_t *xg = qx + (size_t)sg * 16;
                __m256i xa = q4e_rp_bc4_256(xg), xb = q4e_rp_bc4_256(xg + 4);
                __m256i xc = q4e_rp_bc4_256(xg + 8), xd = q4e_rp_bc4_256(xg + 12);
                __m256i biasv = _mm256_set1_epi32(-32 * s16[sg]);

                __m256i h2_0 = _mm256_load_si256((const __m256i *)(qhp + (size_t)hh * 64));
                __m256i q0_0 = _mm256_load_si256((const __m256i *)(qlp + (size_t)hh * 128));
                __m256i q1_0 = _mm256_load_si256((const __m256i *)(qlp + (size_t)hh * 128 + 64));
                __m256i p0 = _mm256_add_epi32(biasv, _mm256_madd_epi16(_mm256_add_epi16(
                    _mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(q0_0, m0f), _mm256_and_si256(_mm256_slli_epi16(h2_0, 4), m30)), xa),
                    _mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q0_0, 4), m0f), _mm256_and_si256(_mm256_slli_epi16(h2_0, 2), m30)), xb)), ones));
                p0 = _mm256_add_epi32(p0, _mm256_madd_epi16(_mm256_add_epi16(
                    _mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(q1_0, m0f), _mm256_and_si256(h2_0, m30)), xc),
                    _mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q1_0, 4), m0f), _mm256_and_si256(_mm256_srli_epi16(h2_0, 2), m30)), xd)), ones));

                __m256i h2_1 = _mm256_load_si256((const __m256i *)(qhp + (size_t)hh * 64 + 32));
                __m256i q0_1 = _mm256_load_si256((const __m256i *)(qlp + (size_t)hh * 128 + 32));
                __m256i q1_1 = _mm256_load_si256((const __m256i *)(qlp + (size_t)hh * 128 + 96));
                __m256i p1 = _mm256_add_epi32(biasv, _mm256_madd_epi16(_mm256_add_epi16(
                    _mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(q0_1, m0f), _mm256_and_si256(_mm256_slli_epi16(h2_1, 4), m30)), xa),
                    _mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q0_1, 4), m0f), _mm256_and_si256(_mm256_slli_epi16(h2_1, 2), m30)), xb)), ones));
                p1 = _mm256_add_epi32(p1, _mm256_madd_epi16(_mm256_add_epi16(
                    _mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(q1_1, m0f), _mm256_and_si256(h2_1, m30)), xc),
                    _mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q1_1, 4), m0f), _mm256_and_si256(_mm256_srli_epi16(h2_1, 2), m30)), xd)), ones));

                const int8_t *ls = (const int8_t *)(o + 64 + (size_t)((g << 1) + hh) * 16);
                __m256i S0 = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)ls));
                __m256i S1 = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(ls + 8)));
                I0 = _mm256_add_epi32(I0, _mm256_mullo_epi32(p0, S0));
                I1 = _mm256_add_epi32(I1, _mm256_mullo_epi32(p1, S1));
            }
        }
        __m256 sxs = _mm256_set1_ps(sx[s]);
        v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(I0), _mm256_mul_ps(_mm256_load_ps((const float *)o), sxs), v0);
        v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(I1), _mm256_mul_ps(_mm256_load_ps((const float *)(o + 32)), sxs), v1);
    }
    q4e_rp_store8_256(out_base, v0, nrows > 8 ? 8 : nrows);
    if (nrows > 8) q4e_rp_store8_256(out_base + 8, v1, nrows - 8);
}

static void __attribute__((noinline)) q4e_rp256_q6k_qx(
    const uint8_t *kp, int k, const Q4eQxView *V, float *out, int ldo, int nb, int i0, int i1) {
    const int nsb = k >> 8;
    const size_t tb = (size_t)nsb * Q4E_RP_TILE_Q6_K;
    if (nb == 1) {
        for (int r = i0; r < i1; r += 16)
            q4e_rp256_q6k_b1(kp + (size_t)(r >> 4) * tb, nsb, i1 - r < 16 ? i1 - r : 16, V, out + r);
        return;
    }
    float acc[32][16] __attribute__((aligned(32)));
    for (int r = i0; r < i1; r += 16) {
        int nrows = i1 - r < 16 ? i1 - r : 16;
        const uint8_t *tile = kp + (size_t)(r >> 4) * tb;
        float *ob = out + r;
        int nh = nrows > 8 ? 2 : 1;
        for (int tb0 = 0; tb0 < nb; tb0 += 32) {
            int tbn = nb - tb0 < 32 ? nb - tb0 : 32;
            memset(acc, 0, (size_t)tbn * 16 * sizeof(float));
            for (int s0 = 0; s0 < nsb; s0 += 4) {
                int s1 = s0 + 4 < nsb ? s0 + 4 : nsb;
                for (int h = 0; h < nh; h++) {
                    int to = 0;
                    for (; to + 8 <= tbn; to += 8) q4e_rp256_q6k_k8(tile, s0, s1, h, V, tb0 + to, acc, to);
                    if (to < tbn) q4e_rp256_q6k_krem(tile, s0, s1, h, V, tb0 + to, tbn - to, acc, to);
                }
            }
            for (int t = 0; t < tbn; t++)
                memcpy(ob + (size_t)(tb0 + t) * ldo, acc[t], (size_t)nrows * sizeof(float));
        }
    }
}

// ---- AVX2: Q8_0 (abs/sign trick -> exact even for w = -128!)
// Single-pass 16-row decode kernel for nb == 1: reads every 64 B cache line ONCE (halves memory bandwidth!).
static void q4e_rp256_q8_0_16row_b1(
    const uint8_t *tile_base, int ng, int nrows, const Q4eQxView *V, int t0,
    float *out_base, int ldo) {
    const __m256i ones = _mm256_set1_epi16(1);
    const int8_t *qx = V->qx + (size_t)t0 * V->qx_stride;
    const float *sx = V->sx + (size_t)t0 * V->sx_stride;
    __m256 val0 = _mm256_setzero_ps(), val1 = _mm256_setzero_ps();
    for (int g = 0; g < ng; g++) {
        const uint8_t *o = tile_base + (size_t)g * Q4E_RP_TILE_Q8_0;
        if (g + 2 < ng) {
            const char *pf = (const char *)(o + 2 * Q4E_RP_TILE_Q8_0);
            _mm_prefetch(pf, _MM_HINT_T0);
            _mm_prefetch(pf + 128, _MM_HINT_T0);
            _mm_prefetch(pf + 256, _MM_HINT_T0);
            _mm_prefetch(pf + 384, _MM_HINT_T0);
            _mm_prefetch(pf + 512, _MM_HINT_T0);
        }
        __m256 D0 = _mm256_load_ps((const float *)o);
        __m256 D1 = _mm256_load_ps((const float *)(o + 32));
        const uint8_t *wup = o + 64;
        const int8_t *xg = qx + (size_t)g * 32;
        __m256i p0 = _mm256_setzero_si256(), p1 = _mm256_setzero_si256();
        for (int c = 0; c < 8; c++) {
            __m256i xv = q4e_rp_bc4_256(xg + c * 4);
            __m256i w0 = _mm256_load_si256((const __m256i *)(wup + (size_t)c * 64));
            __m256i w1 = _mm256_load_si256((const __m256i *)(wup + (size_t)c * 64 + 32));
            p0 = q4e_rp_dp256_i8i8(p0, w0, xv, ones);
            p1 = q4e_rp_dp256_i8i8(p1, w1, xv, ones);
        }
        __m256 sxg = _mm256_set1_ps(sx[g]);
        val0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_mul_ps(D0, sxg), val0);
        val1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_mul_ps(D1, sxg), val1);
    }
    float *dst = out_base + (size_t)t0 * ldo;
    q4e_rp_store8_256(dst, val0, nrows > 8 ? 8 : nrows);
    if (nrows > 8) q4e_rp_store8_256(dst + 8, val1, nrows - 8);
}

// Single-pass 16-row kernel for nb == 2: reads every 64 B cache line ONCE across both halves and 2 tokens!
static void q4e_rp256_q8_0_16row_b2(
    const uint8_t *tile_base, int ng, int nrows, const Q4eQxView *V, int t0,
    float *out_base, int ldo) {
    const __m256i ones = _mm256_set1_epi16(1);
    const int8_t *qx0 = V->qx + (size_t)t0 * V->qx_stride;
    const int8_t *qx1 = V->qx + (size_t)(t0 + 1) * V->qx_stride;
    const float *sx0 = V->sx + (size_t)t0 * V->sx_stride;
    const float *sx1 = V->sx + (size_t)(t0 + 1) * V->sx_stride;
    __m256 v00 = _mm256_setzero_ps(), v01 = _mm256_setzero_ps();
    __m256 v10 = _mm256_setzero_ps(), v11 = _mm256_setzero_ps();
    for (int g = 0; g < ng; g++) {
        const uint8_t *o = tile_base + (size_t)g * Q4E_RP_TILE_Q8_0;
        __m256 D0 = _mm256_load_ps((const float *)o);
        __m256 D1 = _mm256_load_ps((const float *)(o + 32));
        const uint8_t *wup = o + 64;
        const int8_t *xg0 = qx0 + (size_t)g * 32, *xg1 = qx1 + (size_t)g * 32;
        __m256i p00 = _mm256_setzero_si256(), p01 = _mm256_setzero_si256();
        __m256i p10 = _mm256_setzero_si256(), p11 = _mm256_setzero_si256();
        for (int c = 0; c < 8; c++) {
            __m256i x0 = q4e_rp_bc4_256(xg0 + c * 4);
            __m256i x1 = q4e_rp_bc4_256(xg1 + c * 4);
            __m256i w0 = _mm256_load_si256((const __m256i *)(wup + (size_t)c * 64));
            __m256i aw0 = _mm256_abs_epi8(w0);
            p00 = q4e_rp_dp256_i8i8_aw(p00, aw0, w0, x0, ones);
            p01 = q4e_rp_dp256_i8i8_aw(p01, aw0, w0, x1, ones);
            __m256i w1 = _mm256_load_si256((const __m256i *)(wup + (size_t)c * 64 + 32));
            __m256i aw1 = _mm256_abs_epi8(w1);
            p10 = q4e_rp_dp256_i8i8_aw(p10, aw1, w1, x0, ones);
            p11 = q4e_rp_dp256_i8i8_aw(p11, aw1, w1, x1, ones);
        }
        __m256 s0 = _mm256_set1_ps(sx0[g]), s1 = _mm256_set1_ps(sx1[g]);
        v00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p00), _mm256_mul_ps(D0, s0), v00);
        v01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p01), _mm256_mul_ps(D0, s1), v01);
        v10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p10), _mm256_mul_ps(D1, s0), v10);
        v11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p11), _mm256_mul_ps(D1, s1), v11);
    }
    int nr0 = nrows > 8 ? 8 : nrows;
    q4e_rp_store8_256(out_base + (size_t)t0 * ldo,       v00, nr0);
    q4e_rp_store8_256(out_base + (size_t)(t0 + 1) * ldo, v01, nr0);
    if (nrows > 8) {
        int nr1 = nrows - 8;
        q4e_rp_store8_256(out_base + (size_t)t0 * ldo + 8,       v10, nr1);
        q4e_rp_store8_256(out_base + (size_t)(t0 + 1) * ldo + 8, v11, nr1);
    }
}

// Single-pass 16x3 no-spill K-chunk microkernel: 6 int32 accs + 3 x + w + aw + ones = 14 YMM (zero stack spills!),
// shares x0..x2 across both halves h=0,1 and reads every 64 B weight cache line ONCE. Strict g0..g1 order (0-ULP exact).
static void q4e_rp256_q8_0_16x3_kchunk(
    const uint8_t *tile_base, int g0, int g1, const Q4eQxView *V, int t0,
    float acc[24][16], int a_off) {
    const __m256i ones = _mm256_set1_epi16(1);
    const int8_t *q0 = V->qx + (size_t)(t0 + 0) * V->qx_stride;
    const int8_t *q1 = V->qx + (size_t)(t0 + 1) * V->qx_stride;
    const int8_t *q2 = V->qx + (size_t)(t0 + 2) * V->qx_stride;
    const float *s0 = V->sx + (size_t)(t0 + 0) * V->sx_stride;
    const float *s1 = V->sx + (size_t)(t0 + 1) * V->sx_stride;
    const float *s2 = V->sx + (size_t)(t0 + 2) * V->sx_stride;
    for (int g = g0; g < g1; g++) {
        const uint8_t *o = tile_base + (size_t)g * Q4E_RP_TILE_Q8_0;
        const uint8_t *wup = o + 64;
        __m256i p00 = _mm256_setzero_si256(), p01 = _mm256_setzero_si256(), p02 = _mm256_setzero_si256();
        __m256i p10 = _mm256_setzero_si256(), p11 = _mm256_setzero_si256(), p12 = _mm256_setzero_si256();
        for (int c = 0; c < 8; c++) {
            size_t xoff = (size_t)g * 32 + (size_t)c * 4;
            __m256i x0 = q4e_rp_bc4_256(q0 + xoff);
            __m256i x1 = q4e_rp_bc4_256(q1 + xoff);
            __m256i x2 = q4e_rp_bc4_256(q2 + xoff);
            __m256i w0 = _mm256_load_si256((const __m256i *)(wup + (size_t)c * 64));
            __m256i aw0 = _mm256_abs_epi8(w0);
            p00 = q4e_rp_dp256_i8i8_aw(p00, aw0, w0, x0, ones);
            p01 = q4e_rp_dp256_i8i8_aw(p01, aw0, w0, x1, ones);
            p02 = q4e_rp_dp256_i8i8_aw(p02, aw0, w0, x2, ones);
            __m256i w1 = _mm256_load_si256((const __m256i *)(wup + (size_t)c * 64 + 32));
            __m256i aw1 = _mm256_abs_epi8(w1);
            p10 = q4e_rp_dp256_i8i8_aw(p10, aw1, w1, x0, ones);
            p11 = q4e_rp_dp256_i8i8_aw(p11, aw1, w1, x1, ones);
            p12 = q4e_rp_dp256_i8i8_aw(p12, aw1, w1, x2, ones);
        }
        __m256 D0 = _mm256_load_ps((const float *)o);
        __m256 D1 = _mm256_load_ps((const float *)(o + 32));
        __m256 sv;
        sv = _mm256_set1_ps(s0[g]);
        _mm256_storeu_ps(&acc[a_off + 0][0], _mm256_fmadd_ps(_mm256_cvtepi32_ps(p00), _mm256_mul_ps(D0, sv), _mm256_loadu_ps(&acc[a_off + 0][0])));
        _mm256_storeu_ps(&acc[a_off + 0][8], _mm256_fmadd_ps(_mm256_cvtepi32_ps(p10), _mm256_mul_ps(D1, sv), _mm256_loadu_ps(&acc[a_off + 0][8])));
        sv = _mm256_set1_ps(s1[g]);
        _mm256_storeu_ps(&acc[a_off + 1][0], _mm256_fmadd_ps(_mm256_cvtepi32_ps(p01), _mm256_mul_ps(D0, sv), _mm256_loadu_ps(&acc[a_off + 1][0])));
        _mm256_storeu_ps(&acc[a_off + 1][8], _mm256_fmadd_ps(_mm256_cvtepi32_ps(p11), _mm256_mul_ps(D1, sv), _mm256_loadu_ps(&acc[a_off + 1][8])));
        sv = _mm256_set1_ps(s2[g]);
        _mm256_storeu_ps(&acc[a_off + 2][0], _mm256_fmadd_ps(_mm256_cvtepi32_ps(p02), _mm256_mul_ps(D0, sv), _mm256_loadu_ps(&acc[a_off + 2][0])));
        _mm256_storeu_ps(&acc[a_off + 2][8], _mm256_fmadd_ps(_mm256_cvtepi32_ps(p12), _mm256_mul_ps(D1, sv), _mm256_loadu_ps(&acc[a_off + 2][8])));
    }
}

// 16x1 / 16x2 K-chunk tail helper for L1-tiled Q8_0 GEMM.
static void q4e_rp256_q8_0_16x1_kchunk(
    const uint8_t *tile_base, int g0, int g1, const Q4eQxView *V, int t0,
    float acc[24][16], int a_off) {
    const __m256i ones = _mm256_set1_epi16(1);
    const int8_t *qx = V->qx + (size_t)t0 * V->qx_stride;
    const float *sx = V->sx + (size_t)t0 * V->sx_stride;
    __m256 val0 = _mm256_loadu_ps(&acc[a_off][0]);
    __m256 val1 = _mm256_loadu_ps(&acc[a_off][8]);
    for (int g = g0; g < g1; g++) {
        const uint8_t *o = tile_base + (size_t)g * Q4E_RP_TILE_Q8_0;
        const uint8_t *wup = o + 64;
        const int8_t *xg = qx + (size_t)g * 32;
        __m256i p0 = _mm256_setzero_si256(), p1 = _mm256_setzero_si256();
        for (int c = 0; c < 8; c++) {
            __m256i xv = q4e_rp_bc4_256(xg + c * 4);
            __m256i w0 = _mm256_load_si256((const __m256i *)(wup + (size_t)c * 64));
            __m256i w1 = _mm256_load_si256((const __m256i *)(wup + (size_t)c * 64 + 32));
            p0 = q4e_rp_dp256_i8i8(p0, w0, xv, ones);
            p1 = q4e_rp_dp256_i8i8(p1, w1, xv, ones);
        }
        __m256 sxg = _mm256_set1_ps(sx[g]);
        val0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_mul_ps(_mm256_load_ps((const float *)o), sxg), val0);
        val1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_mul_ps(_mm256_load_ps((const float *)(o + 32)), sxg), val1);
    }
    _mm256_storeu_ps(&acc[a_off][0], val0);
    _mm256_storeu_ps(&acc[a_off][8], val1);
}

static void q4e_rp256_q8_0_16x2_kchunk(
    const uint8_t *tile_base, int g0, int g1, const Q4eQxView *V, int t0,
    float acc[24][16], int a_off) {
    const __m256i ones = _mm256_set1_epi16(1);
    const int8_t *qx0 = V->qx + (size_t)t0 * V->qx_stride;
    const int8_t *qx1 = V->qx + (size_t)(t0 + 1) * V->qx_stride;
    const float *sx0 = V->sx + (size_t)t0 * V->sx_stride;
    const float *sx1 = V->sx + (size_t)(t0 + 1) * V->sx_stride;
    __m256 v00 = _mm256_loadu_ps(&acc[a_off + 0][0]), v10 = _mm256_loadu_ps(&acc[a_off + 0][8]);
    __m256 v01 = _mm256_loadu_ps(&acc[a_off + 1][0]), v11 = _mm256_loadu_ps(&acc[a_off + 1][8]);
    for (int g = g0; g < g1; g++) {
        const uint8_t *o = tile_base + (size_t)g * Q4E_RP_TILE_Q8_0;
        const uint8_t *wup = o + 64;
        const int8_t *xg0 = qx0 + (size_t)g * 32, *xg1 = qx1 + (size_t)g * 32;
        __m256i p00 = _mm256_setzero_si256(), p01 = _mm256_setzero_si256();
        __m256i p10 = _mm256_setzero_si256(), p11 = _mm256_setzero_si256();
        for (int c = 0; c < 8; c++) {
            __m256i x0 = q4e_rp_bc4_256(xg0 + c * 4);
            __m256i x1 = q4e_rp_bc4_256(xg1 + c * 4);
            __m256i w0 = _mm256_load_si256((const __m256i *)(wup + (size_t)c * 64));
            __m256i aw0 = _mm256_abs_epi8(w0);
            p00 = q4e_rp_dp256_i8i8_aw(p00, aw0, w0, x0, ones);
            p01 = q4e_rp_dp256_i8i8_aw(p01, aw0, w0, x1, ones);
            __m256i w1 = _mm256_load_si256((const __m256i *)(wup + (size_t)c * 64 + 32));
            __m256i aw1 = _mm256_abs_epi8(w1);
            p10 = q4e_rp_dp256_i8i8_aw(p10, aw1, w1, x0, ones);
            p11 = q4e_rp_dp256_i8i8_aw(p11, aw1, w1, x1, ones);
        }
        __m256 D0 = _mm256_load_ps((const float *)o), D1 = _mm256_load_ps((const float *)(o + 32));
        __m256 s0 = _mm256_set1_ps(sx0[g]), s1 = _mm256_set1_ps(sx1[g]);
        v00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p00), _mm256_mul_ps(D0, s0), v00);
        v01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p01), _mm256_mul_ps(D0, s1), v01);
        v10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p10), _mm256_mul_ps(D1, s0), v10);
        v11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p11), _mm256_mul_ps(D1, s1), v11);
    }
    _mm256_storeu_ps(&acc[a_off + 0][0], v00); _mm256_storeu_ps(&acc[a_off + 0][8], v10);
    _mm256_storeu_ps(&acc[a_off + 1][0], v01); _mm256_storeu_ps(&acc[a_off + 1][8], v11);
}

// Ultra-fast --fast-act Q8_0 8x8 M=2 deferred-vpmaddwd microkernel (|x| <= 31):
// w_u = w ^ 0x80 in [0, 255] -> 2*2*255*31 = 31620 <= 32767 (ZERO vpabsb, ZERO vpsignb, 2x fewer vpmaddwd!).
static void __attribute__((noinline)) q4e_rp256_q8_0_fast_k8(
    const uint8_t *tile_base, int g0, int g1, int h, const Q4eQxView *V, int t0,
    float acc[32][16], int a_off) {
    const __m256i x80 = _mm256_set1_epi8((char)0x80);
    const __m256i ones = _mm256_set1_epi16(1);
    const int8_t *qxp[8]; const float *sxp[8]; const int32_t *sp[8];
    for (int t = 0; t < 8; t++) {
        qxp[t] = V->qx + (size_t)(t0 + t) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + t) * V->sx_stride;
        sp[t] = V->sumx32 + (size_t)(t0 + t) * V->s32_stride;
    }
    for (int g = g0; g < g1; g++) {
        const uint8_t *o = tile_base + (size_t)g * Q4E_RP_TILE_Q8_0;
        const uint8_t *wup = o + 64 + (size_t)h * 32;
        __m256i p0 = _mm256_set1_epi32(-128 * sp[0][g]), p1 = _mm256_set1_epi32(-128 * sp[1][g]);
        __m256i p2 = _mm256_set1_epi32(-128 * sp[2][g]), p3 = _mm256_set1_epi32(-128 * sp[3][g]);
        __m256i p4 = _mm256_set1_epi32(-128 * sp[4][g]), p5 = _mm256_set1_epi32(-128 * sp[5][g]);
        __m256i p6 = _mm256_set1_epi32(-128 * sp[6][g]), p7 = _mm256_set1_epi32(-128 * sp[7][g]);
#if defined(__GNUC__) && !defined(__clang__)
        #pragma GCC unroll 1
#endif
        for (int c = 0; c < 4; c++) {
            __m256i w0 = _mm256_xor_si256(_mm256_load_si256((const __m256i *)(wup + (size_t)(2 * c) * 64)), x80);
            __m256i w1 = _mm256_xor_si256(_mm256_load_si256((const __m256i *)(wup + (size_t)(2 * c + 1) * 64)), x80);
            size_t xo = (size_t)g * 32 + (size_t)c * 8;
            p0 = _mm256_add_epi32(p0, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[0] + xo)), _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[0] + xo + 4))), ones));
            p1 = _mm256_add_epi32(p1, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[1] + xo)), _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[1] + xo + 4))), ones));
            p2 = _mm256_add_epi32(p2, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[2] + xo)), _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[2] + xo + 4))), ones));
            p3 = _mm256_add_epi32(p3, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[3] + xo)), _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[3] + xo + 4))), ones));
            p4 = _mm256_add_epi32(p4, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[4] + xo)), _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[4] + xo + 4))), ones));
            p5 = _mm256_add_epi32(p5, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[5] + xo)), _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[5] + xo + 4))), ones));
            p6 = _mm256_add_epi32(p6, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[6] + xo)), _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[6] + xo + 4))), ones));
            p7 = _mm256_add_epi32(p7, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[7] + xo)), _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[7] + xo + 4))), ones));
        }
        __m256 D = _mm256_load_ps((const float *)(o + (size_t)h * 32));
        _mm256_storeu_ps(&acc[a_off + 0][h * 8], _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_mul_ps(D, _mm256_set1_ps(sxp[0][g])), _mm256_loadu_ps(&acc[a_off + 0][h * 8])));
        _mm256_storeu_ps(&acc[a_off + 1][h * 8], _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_mul_ps(D, _mm256_set1_ps(sxp[1][g])), _mm256_loadu_ps(&acc[a_off + 1][h * 8])));
        _mm256_storeu_ps(&acc[a_off + 2][h * 8], _mm256_fmadd_ps(_mm256_cvtepi32_ps(p2), _mm256_mul_ps(D, _mm256_set1_ps(sxp[2][g])), _mm256_loadu_ps(&acc[a_off + 2][h * 8])));
        _mm256_storeu_ps(&acc[a_off + 3][h * 8], _mm256_fmadd_ps(_mm256_cvtepi32_ps(p3), _mm256_mul_ps(D, _mm256_set1_ps(sxp[3][g])), _mm256_loadu_ps(&acc[a_off + 3][h * 8])));
        _mm256_storeu_ps(&acc[a_off + 4][h * 8], _mm256_fmadd_ps(_mm256_cvtepi32_ps(p4), _mm256_mul_ps(D, _mm256_set1_ps(sxp[4][g])), _mm256_loadu_ps(&acc[a_off + 4][h * 8])));
        _mm256_storeu_ps(&acc[a_off + 5][h * 8], _mm256_fmadd_ps(_mm256_cvtepi32_ps(p5), _mm256_mul_ps(D, _mm256_set1_ps(sxp[5][g])), _mm256_loadu_ps(&acc[a_off + 5][h * 8])));
        _mm256_storeu_ps(&acc[a_off + 6][h * 8], _mm256_fmadd_ps(_mm256_cvtepi32_ps(p6), _mm256_mul_ps(D, _mm256_set1_ps(sxp[6][g])), _mm256_loadu_ps(&acc[a_off + 6][h * 8])));
        _mm256_storeu_ps(&acc[a_off + 7][h * 8], _mm256_fmadd_ps(_mm256_cvtepi32_ps(p7), _mm256_mul_ps(D, _mm256_set1_ps(sxp[7][g])), _mm256_loadu_ps(&acc[a_off + 7][h * 8])));
    }
}

static void __attribute__((noinline)) q4e_rp256_q8_0_fast_krem(
    const uint8_t *tile_base, int g0, int g1, int h, const Q4eQxView *V, int t0, int nc,
    float acc[32][16], int a_off) {
    const __m256i x80 = _mm256_set1_epi8((char)0x80);
    const __m256i ones = _mm256_set1_epi16(1);
    const int8_t *qxp[7]; const float *sxp[7]; const int32_t *sp[7];
    for (int t = 0; t < nc; t++) {
        qxp[t] = V->qx + (size_t)(t0 + t) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + t) * V->sx_stride;
        sp[t] = V->sumx32 + (size_t)(t0 + t) * V->s32_stride;
    }
    for (int g = g0; g < g1; g++) {
        const uint8_t *o = tile_base + (size_t)g * Q4E_RP_TILE_Q8_0;
        const uint8_t *wup = o + 64 + (size_t)h * 32;
        __m256i p[7];
        for (int t = 0; t < nc; t++) p[t] = _mm256_set1_epi32(-128 * sp[t][g]);
        for (int c = 0; c < 4; c++) {
            __m256i w0 = _mm256_xor_si256(_mm256_load_si256((const __m256i *)(wup + (size_t)(2 * c) * 64)), x80);
            __m256i w1 = _mm256_xor_si256(_mm256_load_si256((const __m256i *)(wup + (size_t)(2 * c + 1) * 64)), x80);
            size_t xo = (size_t)g * 32 + (size_t)c * 8;
            for (int t = 0; t < nc; t++)
                p[t] = _mm256_add_epi32(p[t], _mm256_madd_epi16(_mm256_add_epi16(
                    _mm256_maddubs_epi16(w0, q4e_rp_bc4_256(qxp[t] + xo)),
                    _mm256_maddubs_epi16(w1, q4e_rp_bc4_256(qxp[t] + xo + 4))), ones));
        }
        __m256 D = _mm256_load_ps((const float *)(o + (size_t)h * 32));
        for (int t = 0; t < nc; t++)
            _mm256_storeu_ps(&acc[a_off + t][h * 8],
                _mm256_fmadd_ps(_mm256_cvtepi32_ps(p[t]), _mm256_mul_ps(D, _mm256_set1_ps(sxp[t][g])),
                                _mm256_loadu_ps(&acc[a_off + t][h * 8])));
    }
}

// L1-tiled Q8_0 AVX2 dispatcher: single-pass 16-row for nb==1,2; single-pass 16x3 no-spill L1 K-blocked for nb>=3
// (or 8x8 M=2 deferred-vpmaddwd when --fast-act is enabled!).
static void q4e_rp256_q8_0_qx(const uint8_t *kp, int k, const Q4eQxView *V,
                              float *out, int ldo, int nb, int i0, int i1) {
    const int ng = k >> 5;
    const size_t tb = (size_t)ng * Q4E_RP_TILE_Q8_0;
    if (nb == 1) {
        for (int r = i0; r < i1; r += 16) {
            int nrows = i1 - r < 16 ? i1 - r : 16;
            q4e_rp256_q8_0_16row_b1(kp + (size_t)(r >> 4) * tb, ng, nrows, V, 0, out + r, ldo);
        }
        return;
    }
    if (nb == 2) {
        for (int r = i0; r < i1; r += 16) {
            int nrows = i1 - r < 16 ? i1 - r : 16;
            q4e_rp256_q8_0_16row_b2(kp + (size_t)(r >> 4) * tb, ng, nrows, V, 0, out + r, ldo);
        }
        return;
    }
    if ((V->fast_act || q4e_fast_act_enabled()) && V->sumx32) {
        const int G_BLK = 32;
        const int T_BLK = 32;
        float acc[32][16] __attribute__((aligned(32)));
        for (int r = i0; r < i1; r += 16) {
            int nrows = i1 - r < 16 ? i1 - r : 16;
            const uint8_t *tile = kp + (size_t)(r >> 4) * tb;
            float *ob = out + r;
            int nh = nrows > 8 ? 2 : 1;
            for (int tb0 = 0; tb0 < nb; tb0 += T_BLK) {
                int tbn = nb - tb0 < T_BLK ? nb - tb0 : T_BLK;
                memset(acc, 0, (size_t)tbn * 16 * sizeof(float));
                for (int g0 = 0; g0 < ng; g0 += G_BLK) {
                    int g1 = g0 + G_BLK < ng ? g0 + G_BLK : ng;
                    for (int h = 0; h < nh; h++) {
                        int to = 0;
                        for (; to + 8 <= tbn; to += 8)
                            q4e_rp256_q8_0_fast_k8(tile, g0, g1, h, V, tb0 + to, acc, to);
                        if (to < tbn)
                            q4e_rp256_q8_0_fast_krem(tile, g0, g1, h, V, tb0 + to, tbn - to, acc, to);
                    }
                }
                for (int t = 0; t < tbn; t++)
                    memcpy(ob + (size_t)(tb0 + t) * ldo, acc[t], (size_t)nrows * sizeof(float));
            }
        }
        return;
    }
    // Prefill / larger batch: G_BLK=32 (18 KB tile chunk) stays 100% L1-resident across T_BLK=24 tokens (16x3 no-spill!).
    const int G_BLK = 32;
    const int T_BLK = 24;
    float acc[24][16];
    for (int r = i0; r < i1; r += 16) {
        int nrows = i1 - r < 16 ? i1 - r : 16;
        const uint8_t *tile = kp + (size_t)(r >> 4) * tb;
        float *ob = out + r;
        for (int tb0 = 0; tb0 < nb; tb0 += T_BLK) {
            int tbn = nb - tb0 < T_BLK ? nb - tb0 : T_BLK;
            memset(acc, 0, (size_t)tbn * 16 * sizeof(float));
            for (int g0 = 0; g0 < ng; g0 += G_BLK) {
                int g1 = g0 + G_BLK < ng ? g0 + G_BLK : ng;
                int to = 0;
                for (; to + 3 <= tbn; to += 3)
                    q4e_rp256_q8_0_16x3_kchunk(tile, g0, g1, V, tb0 + to, acc, to);
                int rem = tbn - to;
                if (rem == 1) q4e_rp256_q8_0_16x1_kchunk(tile, g0, g1, V, tb0 + to, acc, to);
                else if (rem == 2) q4e_rp256_q8_0_16x2_kchunk(tile, g0, g1, V, tb0 + to, acc, to);
            }
            for (int t = 0; t < tbn; t++)
                memcpy(ob + (size_t)(tb0 + t) * ldo, acc[t], (size_t)nrows * sizeof(float));
        }
    }
}

static inline __m256 q4e_rp256_e8m0_half(const uint8_t *ep) {
    __m256i ev = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)ep));
    __m256i lt2 = _mm256_cmpgt_epi32(_mm256_set1_epi32(2), ev);
    __m256i norm = _mm256_slli_epi32(_mm256_sub_epi32(ev, _mm256_set1_epi32(1)), 23);
    __m256i den = _mm256_sllv_epi32(_mm256_set1_epi32(0x00200000), ev);
    return _mm256_castsi256_ps(_mm256_blendv_epi8(norm, den, lt2));
}

static inline __attribute__((always_inline)) void q4e_rp256_mxfp4_half(
    const uint8_t *tile, int ng, int h, int hr, const Q4eQxView *V, int t0, int BN,
    float *out, int ldo, int r) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m128i lut128 = _mm_add_epi8(_mm_loadu_si128((const __m128i *)kvalues_mxfp4), _mm_set1_epi8(12));
    const __m256i lut = _mm256_broadcastsi128_si256(lut128);
    const int8_t *qxp[6];
    const float *sxp[6];
    const int32_t *s32p[6];
    __m256 acc[6];
    for (int t = 0; t < BN; t++) {
        qxp[t] = V->qx + (size_t)(t0 + t) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + t) * V->sx_stride;
        s32p[t] = V->sumx32 + (size_t)(t0 + t) * V->s32_stride;
        acc[t] = _mm256_setzero_ps();
    }
    if (V->fast_act) {
        // 6-bit activations qx in [-31..31], wu in [0..24] => max |maddubs| <= 1488.
        // Summing all 8 maddubs (c=0..3 lo+hi) <= 11904 < 32767: 1 single vpmaddwd per 32-group!
        for (int g = 0; g < ng; g++) {
            const uint8_t *gt = tile + (size_t)g * Q4E_RP_TILE_MXFP4;
            const uint8_t *qs = gt + 16 + h * 32;
            __m256i dp[6];
            for (int c = 0; c < 4; c++) {
                __m256i raw = _mm256_loadu_si256((const __m256i *)(qs + c * 64));
                __m256i wu_lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(raw, m0f));
                __m256i wu_hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f));
                int off = g * 32 + c * 8;
                for (int t = 0; t < BN; t++) {
                    __m256i p0 = _mm256_maddubs_epi16(wu_lo, q4e_rp_bc4_256(qxp[t] + off));
                    __m256i p1 = _mm256_maddubs_epi16(wu_hi, q4e_rp_bc4_256(qxp[t] + off + 4));
                    __m256i s = _mm256_add_epi16(p0, p1);
                    dp[t] = (c == 0) ? s : _mm256_add_epi16(dp[t], s);
                }
            }
            __m256 dvec = q4e_rp256_e8m0_half(gt + h * 8);
            for (int t = 0; t < BN; t++) {
                __m256i dot = _mm256_sub_epi32(_mm256_madd_epi16(dp[t], ones), _mm256_set1_epi32(12 * s32p[t][g]));
                __m256 ds = _mm256_mul_ps(dvec, _mm256_set1_ps(sxp[t][g]));
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), ds, acc[t]);
            }
        }
    } else {
        for (int g = 0; g < ng; g++) {
            const uint8_t *gt = tile + (size_t)g * Q4E_RP_TILE_MXFP4;
            const uint8_t *qs = gt + 16 + h * 32;
            __m256i dp[6], dp2[6];
            // Bit-exact INT16 fusion: wu in [0..24], qx in [-127..127] => max |maddubs| <= 6096.
            // Summing 4 maddubs (c=0..1 and c=2..3) <= 24384 < 32767: zero overflow, cuts vpmaddwd 8 -> 2!
            {
                __m256i raw = _mm256_loadu_si256((const __m256i *)(qs + 0));
                __m256i wu_lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(raw, m0f));
                __m256i wu_hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f));
                int off = g * 32;
                for (int t = 0; t < BN; t++) {
                    __m256i p0 = _mm256_maddubs_epi16(wu_lo, q4e_rp_bc4_256(qxp[t] + off));
                    __m256i p1 = _mm256_maddubs_epi16(wu_hi, q4e_rp_bc4_256(qxp[t] + off + 4));
                    dp[t] = _mm256_add_epi16(p0, p1);
                }
            }
            {
                __m256i raw = _mm256_loadu_si256((const __m256i *)(qs + 64));
                __m256i wu_lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(raw, m0f));
                __m256i wu_hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f));
                int off = g * 32 + 8;
                for (int t = 0; t < BN; t++) {
                    __m256i p0 = _mm256_maddubs_epi16(wu_lo, q4e_rp_bc4_256(qxp[t] + off));
                    __m256i p1 = _mm256_maddubs_epi16(wu_hi, q4e_rp_bc4_256(qxp[t] + off + 4));
                    dp[t] = _mm256_madd_epi16(_mm256_add_epi16(dp[t], _mm256_add_epi16(p0, p1)), ones);
                }
            }
            {
                __m256i raw = _mm256_loadu_si256((const __m256i *)(qs + 128));
                __m256i wu_lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(raw, m0f));
                __m256i wu_hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f));
                int off = g * 32 + 16;
                for (int t = 0; t < BN; t++) {
                    __m256i p0 = _mm256_maddubs_epi16(wu_lo, q4e_rp_bc4_256(qxp[t] + off));
                    __m256i p1 = _mm256_maddubs_epi16(wu_hi, q4e_rp_bc4_256(qxp[t] + off + 4));
                    dp2[t] = _mm256_add_epi16(p0, p1);
                }
            }
            {
                __m256i raw = _mm256_loadu_si256((const __m256i *)(qs + 192));
                __m256i wu_lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(raw, m0f));
                __m256i wu_hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f));
                int off = g * 32 + 24;
                for (int t = 0; t < BN; t++) {
                    __m256i p0 = _mm256_maddubs_epi16(wu_lo, q4e_rp_bc4_256(qxp[t] + off));
                    __m256i p1 = _mm256_maddubs_epi16(wu_hi, q4e_rp_bc4_256(qxp[t] + off + 4));
                    dp[t] = _mm256_add_epi32(dp[t], _mm256_madd_epi16(_mm256_add_epi16(dp2[t], _mm256_add_epi16(p0, p1)), ones));
                }
            }
            __m256 dvec = q4e_rp256_e8m0_half(gt + h * 8);
            for (int t = 0; t < BN; t++) {
                __m256i dot = _mm256_sub_epi32(dp[t], _mm256_set1_epi32(12 * s32p[t][g]));
                __m256 ds = _mm256_mul_ps(dvec, _mm256_set1_ps(sxp[t][g]));
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), ds, acc[t]);
            }
        }
    }
    float tmp[8];
    for (int t = 0; t < BN; t++) {
        float *dst = out + (size_t)(t0 + t) * ldo + r + h * 8;
        if (hr == 8) _mm256_storeu_ps(dst, acc[t]);
        else { _mm256_storeu_ps(tmp, acc[t]); memcpy(dst, tmp, (size_t)hr * sizeof(float)); }
    }
}

static void q4e_rp256_mxfp4_qx(const uint8_t *kp, int k, const Q4eQxView *V, float *out, int ldo,
                               int nb, int i0, int i1) {
    const int ng = k >> 5;
    const size_t tb = (size_t)ng * Q4E_RP_TILE_MXFP4;
    for (int r = i0; r < i1; r += 16) {
        int nrows = i1 - r < 16 ? i1 - r : 16;
        const uint8_t *tile = kp + (size_t)(r >> 4) * tb;
        int nh = nrows > 8 ? 2 : 1;
        for (int t0 = 0; t0 < nb; t0 += 4) {
            int bn = nb - t0 < 4 ? nb - t0 : 4;
            for (int h = 0; h < nh; h++) {
                int hr = nrows - h * 8;
                if (hr > 8) hr = 8;
                if (bn == 4)      q4e_rp256_mxfp4_half(tile, ng, h, hr, V, t0, 4, out, ldo, r);
                else if (bn == 1) q4e_rp256_mxfp4_half(tile, ng, h, hr, V, t0, 1, out, ldo, r);
                else if (bn == 2) q4e_rp256_mxfp4_half(tile, ng, h, hr, V, t0, 2, out, ldo, r);
                else              q4e_rp256_mxfp4_half(tile, ng, h, hr, V, t0, 3, out, ldo, r);
            }
        }
    }
}

static int q4e_rp_dispatch_qx(int type, const uint8_t *kp, int k, const Q4eQxView *V,
                              float *out, int ldo, int nb, int i0, int i1) {
    if (!kp || !q4e_vnni_enabled() || (i0 & 15) != 0) return 0;
    switch (type) {
    case GGML_IQ4_XS:  q4e_rp256_iq4xs_qx(kp, k, V, out, ldo, nb, i0, i1); return 1;
    case GGML_IQ3_XXS: q4e_rp256_iq3xxs_qx(kp, k, V, out, ldo, nb, i0, i1); return 1;
    case GGML_IQ3_S:   q4e_rp256_iq3s_qx(kp, k, V, out, ldo, nb, i0, i1); return 1;
    case GGML_IQ2_XXS: q4e_rp256_iq2xxs_qx(kp, k, V, out, ldo, nb, i0, i1); return 1;
    case GGML_IQ2_XS:
    case GGML_IQ2_S:   q4e_rp256_iq2_16_qx(kp, k, V, out, ldo, nb, i0, i1); return 1;
    case GGML_IQ1_M:   q4e_rp256_iq1m_qx(kp, k, V, out, ldo, nb, i0, i1); return 1;
    case GGML_Q4_K:    q4e_rp256_q4k_qx(kp, k, V, out, ldo, nb, i0, i1); return 1;
    case GGML_Q5_K:    q4e_rp256_q5k_qx(kp, k, V, out, ldo, nb, i0, i1); return 1;
    case GGML_Q6_K:    q4e_rp256_q6k_qx(kp, k, V, out, ldo, nb, i0, i1); return 1;
    case GGML_Q8_0:    q4e_rp256_q8_0_qx(kp, k, V, out, ldo, nb, i0, i1); return 1;
    case GGML_MXFP4:   q4e_rp256_mxfp4_qx(kp, k, V, out, ldo, nb, i0, i1); return 1;
    default: return 0;
    }
}

static inline int q4e_rp512_q8_0_kslice(const uint8_t *kp, int k, int tile_idx, int g0, int g1,
                                        const Q4eQxView *V, int nb, int nrows, float *out, int ldo) {
    (void)kp; (void)k; (void)tile_idx; (void)g0; (void)g1; (void)V; (void)nb; (void)nrows; (void)out; (void)ldo;
    return 0;
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

#else
static inline int q4e_rp512_q8_0_kslice(const uint8_t *kp, int k, int tile_idx, int g0, int g1,
                                        const Q4eQxView *V, int nb, int nrows, float *out, int ldo) {
    (void)kp; (void)k; (void)tile_idx; (void)g0; (void)g1; (void)V; (void)nb; (void)nrows; (void)out; (void)ldo;
    return 0;
}
static inline int q4e_rp_dispatch_qx(int type, const uint8_t *kp, int k, const Q4eQxView *V,
                                     float *out, int ldo, int nb, int i0, int i1) {
    (void)type; (void)kp; (void)k; (void)V; (void)out; (void)ldo; (void)nb; (void)i0; (void)i1;
    return 0;
}
#endif

#if Q4E_RP_BF16_ON
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("no-associative-math")
#endif

// Pack X [nb, k] -> [nkc][np_tot][256][6] for panels p in [p0, p1), where np_tot = (nb + 5) / 6, nkc = (k + 255) >> 8.
static __attribute__((noinline)) void q4e_blis_pack_x_slice_avx2(const float *x, int ldx, int k, int nb,
                                              float *xp, int p0, int p1) {
    const int np_tot = (nb + 5) / 6;
    const int nkc = (k + 255) >> 8;
    for (int ik = 0; ik < nkc; ik++) {
        const int kc = ik * 256;
        const int kl = k - kc < 256 ? k - kc : 256;
        for (int p = p0; p < p1; p++) {
            const int b0 = p * 6;
            const int bn = nb - b0 < 6 ? nb - b0 : 6;
            float *dst = xp + ((size_t)ik * np_tot + p) * (256 * 6);
            if (bn == 6) {
                const float *x0 = x + (size_t)(b0 + 0) * ldx + kc;
                const float *x1 = x + (size_t)(b0 + 1) * ldx + kc;
                const float *x2 = x + (size_t)(b0 + 2) * ldx + kc;
                const float *x3 = x + (size_t)(b0 + 3) * ldx + kc;
                const float *x4 = x + (size_t)(b0 + 4) * ldx + kc;
                const float *x5 = x + (size_t)(b0 + 5) * ldx + kc;
                int c = 0;
                for (; c + 4 <= kl; c += 4) {
                    __m128 r0 = _mm_loadu_ps(x0 + c), r1 = _mm_loadu_ps(x1 + c);
                    __m128 r2 = _mm_loadu_ps(x2 + c), r3 = _mm_loadu_ps(x3 + c);
                    __m128 r4 = _mm_loadu_ps(x4 + c), r5 = _mm_loadu_ps(x5 + c);
                    __m128 t0 = _mm_unpacklo_ps(r0, r1), t1 = _mm_unpackhi_ps(r0, r1);
                    __m128 t2 = _mm_unpacklo_ps(r2, r3), t3 = _mm_unpackhi_ps(r2, r3);
                    __m128 t4 = _mm_unpacklo_ps(r4, r5), t5 = _mm_unpackhi_ps(r4, r5);
                    _mm_storeu_ps(dst + (c + 0) * 6, _mm_movelh_ps(t0, t2)); _mm_storel_pi((__m64 *)(dst + (c + 0) * 6 + 4), t4);
                    _mm_storeu_ps(dst + (c + 1) * 6, _mm_movehl_ps(t2, t0)); _mm_storeh_pi((__m64 *)(dst + (c + 1) * 6 + 4), t4);
                    _mm_storeu_ps(dst + (c + 2) * 6, _mm_movelh_ps(t1, t3)); _mm_storel_pi((__m64 *)(dst + (c + 2) * 6 + 4), t5);
                    _mm_storeu_ps(dst + (c + 3) * 6, _mm_movehl_ps(t3, t1)); _mm_storeh_pi((__m64 *)(dst + (c + 3) * 6 + 4), t5);
                }
                for (; c < kl; c++) {
                    float *dc = dst + (size_t)c * 6;
                    dc[0] = x0[c]; dc[1] = x1[c]; dc[2] = x2[c];
                    dc[3] = x3[c]; dc[4] = x4[c]; dc[5] = x5[c];
                }
            } else {
                for (int c = 0; c < kl; c++) {
                    float *dc = dst + (size_t)c * 6;
                    for (int t = 0; t < bn; t++) dc[t] = x[(size_t)(b0 + t) * ldx + kc + c];
                    for (int t = bn; t < 6; t++) dc[t] = 0.0f;
                }
            }
        }
    }
}

static inline void q4e_rp256_bf16_store_tile(float *out, int ldo, int b0, int bn, int r0, int nr,
                                             const float *ct) {
    if (nr == 16) {
        for (int bi = 0; bi < bn; bi++) {
            float *od = out + (size_t)(b0 + bi) * ldo + r0;
            _mm256_storeu_ps(od + 0, _mm256_load_ps(ct + bi * 16 + 0));
            _mm256_storeu_ps(od + 8, _mm256_load_ps(ct + bi * 16 + 8));
        }
    } else {
        for (int bi = 0; bi < bn; bi++)
            memcpy(out + (size_t)(b0 + bi) * ldo + r0, ct + bi * 16, (size_t)nr * sizeof(float));
    }
}

// Lossless repacked BF16 GEMM using pre-packed X ([nkc][np_tot][256][6]):
// MC=16 (1 panel), NP_BLK=32 (192 tokens), KC=256, L1d-hot c_tile (12 KiB) + wp_buf (16 KiB).
// Exact sequential c=0..k-1 accumulation -> 0-ULP bit-identical to nb=1..4!
static __attribute__((noinline)) void q4e_rp256_bf16_xp(const uint8_t *kp, int k, const float *xp, int nb,
                              float *out, int ldo, int i0, int i1) {
    const int np_tot = (nb + 5) / 6;
    const int nkc = (k + 255) >> 8;
    const size_t tb = (size_t)k * 32;
    float wp_buf[256 * 16] __attribute__((aligned(32)));
    float c_tile[32][6 * 16] __attribute__((aligned(32)));

    for (int r = i0; r < i1; r += 16) {
        const int nr = i1 - r < 16 ? i1 - r : 16;
        const uint16_t *w_tile = (const uint16_t *)(kp + (size_t)(r >> 4) * tb);
        for (int p0 = 0; p0 < np_tot; p0 += 32) {
            const int np = np_tot - p0 < 32 ? np_tot - p0 : 32;
            memset(c_tile, 0, (size_t)np * 96 * sizeof(float));
            for (int ik = 0; ik < nkc; ik++) {
                const int kc = ik * 256;
                const int kl = k - kc < 256 ? k - kc : 256;
                const uint16_t *ws = w_tile + (size_t)kc * 16;
                for (int c = 0; c < kl; c++) {
                    _mm256_store_ps(wp_buf + c * 16 + 0,
                        _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(ws + c * 16 + 0))), 16)));
                    _mm256_store_ps(wp_buf + c * 16 + 8,
                        _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(ws + c * 16 + 8))), 16)));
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
                    const float *wp = wp_buf;
                    const float *xptr = xp_base + (size_t)pi * (256 * 6);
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
                q4e_rp256_bf16_store_tile(out, ldo, b0, bn, r, nr, c_tile[pi]);
            }
        }
    }
}

// Lossless repacked BF16 GEMV/GEMM (standalone, without pre-packed X):
// - nb == 1: 16-row linear stream (saturates DDR4 at 102.6 GB/s, zero 4K aliasing, 0-ULP identical to nb>1!)
// - nb < 16: chunks of 4/3/2/1 with L1d-packed x_blk[256][bn] (zero 4K aliasing, 101.4 GB/s at nb=4!)
// - nb >= 16: KC=256, NP_BLK=16 with local AVX2-packed xp_loc + L1d c_tile.
static __attribute__((noinline)) void q4e_rp256_bf16(const uint8_t *kp, int k, const float *x, int ldx,
                           float *out, int ldo, int nb, int i0, int i1) {
    const size_t tb = (size_t)k * 32;
    if (nb == 1) {
        for (int r = i0; r < i1; r += 16) {
            const int nr = i1 - r < 16 ? i1 - r : 16;
            const uint16_t *wp = (const uint16_t *)(kp + (size_t)(r >> 4) * tb);
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            for (int c = 0; c < k; c += 2, wp += 32) {
                __m256 x0 = _mm256_broadcast_ss(x + c);
                __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(wp +  0))), 16));
                __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(wp +  8))), 16));
                a0 = _mm256_fmadd_ps(w0, x0, a0);
                a1 = _mm256_fmadd_ps(w1, x0, a1);
                __m256 x1 = _mm256_broadcast_ss(x + c + 1);
                __m256 w2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(wp + 16))), 16));
                __m256 w3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(wp + 24))), 16));
                a0 = _mm256_fmadd_ps(w2, x1, a0);
                a1 = _mm256_fmadd_ps(w3, x1, a1);
            }
            if (nr == 16) {
                _mm256_storeu_ps(out + r + 0, a0);
                _mm256_storeu_ps(out + r + 8, a1);
            } else {
                float tmp[16] __attribute__((aligned(32)));
                _mm256_store_ps(tmp + 0, a0);
                _mm256_store_ps(tmp + 8, a1);
                memcpy(out + r, tmp, (size_t)nr * sizeof(float));
            }
        }
        return;
    }

    if (nb < 16) {
        float xb_loc[256 * 4] __attribute__((aligned(32)));
        for (int b0 = 0; b0 < nb; b0 += 4) {
            const int bn = nb - b0 < 4 ? nb - b0 : 4;
            const float *xs0 = x + (size_t)(b0 + 0) * ldx;
            const float *xs1 = bn > 1 ? x + (size_t)(b0 + 1) * ldx : xs0;
            const float *xs2 = bn > 2 ? x + (size_t)(b0 + 2) * ldx : xs0;
            const float *xs3 = bn > 3 ? x + (size_t)(b0 + 3) * ldx : xs0;
            for (int r = i0; r < i1; r += 16) {
                const int nr = i1 - r < 16 ? i1 - r : 16;
                const uint16_t *w_tile = (const uint16_t *)(kp + (size_t)(r >> 4) * tb);
                __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
                __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
                __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
                for (int kc = 0; kc < k; kc += 256) {
                    const int kl = k - kc < 256 ? k - kc : 256;
                    const uint16_t *wp = w_tile + (size_t)kc * 16;
                    if (bn == 4) {
                        for (int c = 0; c < kl; c++) {
                            xb_loc[c * 4 + 0] = xs0[kc + c];
                            xb_loc[c * 4 + 1] = xs1[kc + c];
                            xb_loc[c * 4 + 2] = xs2[kc + c];
                            xb_loc[c * 4 + 3] = xs3[kc + c];
                        }
                        const float *xp = xb_loc;
                        for (int c = 0; c < kl; c++, wp += 16, xp += 4) {
                            __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(wp + 0))), 16));
                            __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(wp + 8))), 16));
                            __m256 xv;
                            xv = _mm256_broadcast_ss(xp + 0); c00 = _mm256_fmadd_ps(w0, xv, c00); c01 = _mm256_fmadd_ps(w1, xv, c01);
                            xv = _mm256_broadcast_ss(xp + 1); c10 = _mm256_fmadd_ps(w0, xv, c10); c11 = _mm256_fmadd_ps(w1, xv, c11);
                            xv = _mm256_broadcast_ss(xp + 2); c20 = _mm256_fmadd_ps(w0, xv, c20); c21 = _mm256_fmadd_ps(w1, xv, c21);
                            xv = _mm256_broadcast_ss(xp + 3); c30 = _mm256_fmadd_ps(w0, xv, c30); c31 = _mm256_fmadd_ps(w1, xv, c31);
                        }
                    } else if (bn == 3) {
                        for (int c = 0; c < kl; c++) {
                            xb_loc[c * 4 + 0] = xs0[kc + c];
                            xb_loc[c * 4 + 1] = xs1[kc + c];
                            xb_loc[c * 4 + 2] = xs2[kc + c];
                        }
                        const float *xp = xb_loc;
                        for (int c = 0; c < kl; c++, wp += 16, xp += 4) {
                            __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(wp + 0))), 16));
                            __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(wp + 8))), 16));
                            __m256 xv;
                            xv = _mm256_broadcast_ss(xp + 0); c00 = _mm256_fmadd_ps(w0, xv, c00); c01 = _mm256_fmadd_ps(w1, xv, c01);
                            xv = _mm256_broadcast_ss(xp + 1); c10 = _mm256_fmadd_ps(w0, xv, c10); c11 = _mm256_fmadd_ps(w1, xv, c11);
                            xv = _mm256_broadcast_ss(xp + 2); c20 = _mm256_fmadd_ps(w0, xv, c20); c21 = _mm256_fmadd_ps(w1, xv, c21);
                        }
                    } else if (bn == 2) {
                        for (int c = 0; c < kl; c++) {
                            xb_loc[c * 4 + 0] = xs0[kc + c];
                            xb_loc[c * 4 + 1] = xs1[kc + c];
                        }
                        const float *xp = xb_loc;
                        for (int c = 0; c < kl; c++, wp += 16, xp += 4) {
                            __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(wp + 0))), 16));
                            __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(wp + 8))), 16));
                            __m256 xv;
                            xv = _mm256_broadcast_ss(xp + 0); c00 = _mm256_fmadd_ps(w0, xv, c00); c01 = _mm256_fmadd_ps(w1, xv, c01);
                            xv = _mm256_broadcast_ss(xp + 1); c10 = _mm256_fmadd_ps(w0, xv, c10); c11 = _mm256_fmadd_ps(w1, xv, c11);
                        }
                    } else {
                        for (int c = 0; c < kl; c++, wp += 16) {
                            __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(wp + 0))), 16));
                            __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(wp + 8))), 16));
                            __m256 xv = _mm256_broadcast_ss(xs0 + kc + c);
                            c00 = _mm256_fmadd_ps(w0, xv, c00); c01 = _mm256_fmadd_ps(w1, xv, c01);
                        }
                    }
                }
                float ct[4 * 16] __attribute__((aligned(32)));
                _mm256_store_ps(ct +  0, c00); _mm256_store_ps(ct +  8, c01);
                if (bn > 1) { _mm256_store_ps(ct + 16, c10); _mm256_store_ps(ct + 24, c11); }
                if (bn > 2) { _mm256_store_ps(ct + 32, c20); _mm256_store_ps(ct + 40, c21); }
                if (bn > 3) { _mm256_store_ps(ct + 48, c30); _mm256_store_ps(ct + 56, c31); }
                q4e_rp256_bf16_store_tile(out, ldo, b0, bn, r, nr, ct);
            }
        }
        return;
    }

    // nb >= 16 standalone: KC=256, NP_BLK=16 (96 tokens), stack-local xp_loc (96 KiB) + wp_buf (16 KiB) + c_tile (6 KiB)
    const int np_tot = (nb + 5) / 6;
    const int nkc = (k + 255) >> 8;
    float wp_buf[256 * 16] __attribute__((aligned(32)));
    float xp_loc[16][256 * 6] __attribute__((aligned(32)));
    float c_tile[16][6 * 16] __attribute__((aligned(32)));

    for (int r = i0; r < i1; r += 16) {
        const int nr = i1 - r < 16 ? i1 - r : 16;
        const uint16_t *w_tile = (const uint16_t *)(kp + (size_t)(r >> 4) * tb);
        for (int p0 = 0; p0 < np_tot; p0 += 16) {
            const int np = np_tot - p0 < 16 ? np_tot - p0 : 16;
            memset(c_tile, 0, (size_t)np * 96 * sizeof(float));
            for (int ik = 0; ik < nkc; ik++) {
                const int kc = ik * 256;
                const int kl = k - kc < 256 ? k - kc : 256;
                const uint16_t *ws = w_tile + (size_t)kc * 16;
                for (int c = 0; c < kl; c++) {
                    _mm256_store_ps(wp_buf + c * 16 + 0,
                        _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(ws + c * 16 + 0))), 16)));
                    _mm256_store_ps(wp_buf + c * 16 + 8,
                        _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(ws + c * 16 + 8))), 16)));
                }
                for (int pi = 0; pi < np; pi++) {
                    const int b0 = (p0 + pi) * 6;
                    const int bn = nb - b0 < 6 ? nb - b0 : 6;
                    float *xd = xp_loc[pi];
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
                q4e_rp256_bf16_store_tile(out, ldo, b0, bn, r, nr, c_tile[pi]);
            }
        }
    }
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
#endif // Q4E_RP_BF16_ON

// Convenience wrapper that quantizes x in chunks of Q4E_VNNI_CAP via qcache and dispatches to q4e_rp_dispatch_qx.
static inline int q4e_rp_dispatch(int type, const uint8_t *kp, int k, const float *x, int ldx,
                                  float *out, int ldo, int nb, int i0, int i1) {
    if (!kp || !q4e_rp_supported(type, k) || (i0 & 15) != 0) return 0;
#if Q4E_RP_BF16_ON
    if (type == GGML_BF16) {
        if (!q4e_vnni_enabled()) return 0;
        q4e_rp256_bf16(kp, k, x, ldx, out, ldo, nb, i0, i1);
        return 1;
    }
#endif
#if (defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512VL__) && !defined(GWENEDEG_GENERIC)) || \
    (defined(__AVX2__) && defined(__FMA__) && defined(__F16C__) && !defined(GWENEDEG_GENERIC))
    if (!q4e_vnni_enabled() || k > Q4E_VNNI_MAXK) return 0;
    int is32 = (type == GGML_Q8_0 || type == GGML_MXFP4);
    for (int p0 = 0; p0 < nb; p0 += Q4E_VNNI_CAP) {
        int pn = nb - p0 < Q4E_VNNI_CAP ? nb - p0 : Q4E_VNNI_CAP;
        const Q4eQxCache *C = is32 ? q4e_k_get_qx32(x + (size_t)p0 * ldx, ldx, k, pn)
                                   : q4e_k_get_qx256(x + (size_t)p0 * ldx, ldx, k, pn);
        Q4eQxView V = q4e_qx_view_from_cache(C);
        if (!q4e_rp_dispatch_qx(type, kp, k, &V, out + (size_t)p0 * ldo, ldo, pn, i0, i1))
            return 0;
    }
    return 1;
#else
    (void)x; (void)ldx; (void)out; (void)ldo; (void)nb; (void)i1;
    return 0;
#endif
}

#endif // Q4E_REPACK_PACK_ONLY
#endif // GWENEDEG_Q4E_REPACK_H
