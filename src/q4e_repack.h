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
        return (k > 0) && ((k & 31) == 0);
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
    const int8_t *qxp[8];
    const float *sxp[8];
    const int32_t *sum32p[8];
    for (int t = 0; t < NC; t++) {
        int ti = t < bn ? t : 0;
        qxp[t] = V->qx + (size_t)(t0 + ti) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + ti) * V->sx_stride;
        sum32p[t] = V->sumx32 + (size_t)(t0 + ti) * V->s32_stride;
    }
    __m512 val[8];
    for (int t = 0; t < NC; t++) val[t] = _mm512_setzero_ps();
    for (int s = 0; s < nsb; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_IQ4_XS;
        __m512 D = _mm512_load_ps((const float *)o);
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
        for (int t = 0; t < NC; t++) {
            __m512 ds = _mm512_mul_ps(D, _mm512_set1_ps(sxp[t][s]));
            val[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(I[t]), ds, val[t]);
        }
    }
    for (int t = 0; t < NC; t++) {
        if (t < bn) q4e_rp_store16_512(out_base + (size_t)(t0 + t) * ldo, val[t], nrows);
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
    for (int r = i0; r < i1; r += 16) {
        int nrows = i1 - r < 16 ? i1 - r : 16;
        const uint8_t *tile = kp + (size_t)(r >> 4) * tb;
        float *ob = out + r;
        int t0 = 0;
        for (; t0 + 7 < nb; t0 += 8)
            q4e_rp512_iq4_tile(tile, nsb, nrows, V, t0, 8, ob, ldo, lut, bias, 8);
        int rem = nb - t0;
        if (rem >= 4) {
            q4e_rp512_iq4_tile(tile, nsb, nrows, V, t0, 4, ob, ldo, lut, bias, 4);
            t0 += 4; rem -= 4;
        }
        if (rem == 1) q4e_rp512_iq4_tile(tile, nsb, nrows, V, t0, 1, ob, ldo, lut, bias, 1);
        else if (rem == 2) q4e_rp512_iq4_tile(tile, nsb, nrows, V, t0, 2, ob, ldo, lut, bias, 2);
        else if (rem == 3) q4e_rp512_iq4_tile(tile, nsb, nrows, V, t0, 3, ob, ldo, lut, bias, 3);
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
    __m512 val[8];
    for (int t = 0; t < NC; t++) val[t] = _mm512_setzero_ps();
    for (int s = 0; s < nsb; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_IQ16;
        __m512 D = _mm512_load_ps((const float *)o);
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
        for (int t = 0; t < NC; t++) {
            __m512 ds = _mm512_mul_ps(D, _mm512_set1_ps(sxp[t][s]));
            val[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(I[t]), ds, val[t]);
        }
    }
    for (int t = 0; t < NC; t++) {
        if (t < bn) q4e_rp_store16_512(out_base + (size_t)(t0 + t) * ldo, val[t], nrows);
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
    for (int r = i0; r < i1; r += 16) {
        int nrows = i1 - r < 16 ? i1 - r : 16;
        const uint8_t *tile = kp + (size_t)(r >> 4) * tb;
        float *ob = out + r;
        int t0 = 0;
        for (; t0 + 7 < nb; t0 += 8)
            q4e_rp512_iq16_tile(tile, nsb, nrows, V, t0, 8, ob, ldo, lut, bias, 8);
        int rem = nb - t0;
        if (rem >= 4) {
            q4e_rp512_iq16_tile(tile, nsb, nrows, V, t0, 4, ob, ldo, lut, bias, 4);
            t0 += 4; rem -= 4;
        }
        if (rem == 1) q4e_rp512_iq16_tile(tile, nsb, nrows, V, t0, 1, ob, ldo, lut, bias, 1);
        else if (rem == 2) q4e_rp512_iq16_tile(tile, nsb, nrows, V, t0, 2, ob, ldo, lut, bias, 2);
        else if (rem == 3) q4e_rp512_iq16_tile(tile, nsb, nrows, V, t0, 3, ob, ldo, lut, bias, 3);
    }
}

// ---- AVX-512 VNNI: Q4_K (2432B 16x256 tile, 16 x NC register-blocked)
static inline __attribute__((always_inline)) void q4e_rp512_q4k_tile(
    const uint8_t *tile_base, int nsb, int nrows, const Q4eQxView *V, int t0, int bn,
    float *out_base, int ldo, const int NC) {
    const __m512i m0f = _mm512_set1_epi8(0x0f);
    const int8_t *qxp[8];
    const float *sxp[8];
    const int32_t *sum32p[8];
    for (int t = 0; t < NC; t++) {
        int ti = t < bn ? t : 0;
        qxp[t] = V->qx + (size_t)(t0 + ti) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + ti) * V->sx_stride;
        sum32p[t] = V->sumx32 + (size_t)(t0 + ti) * V->s32_stride;
    }
    __m512 val[8];
    for (int t = 0; t < NC; t++) val[t] = _mm512_setzero_ps();
    for (int s = 0; s < nsb; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_Q4_K;
        __m512 D = _mm512_load_ps((const float *)o);
        __m512 Dm = _mm512_load_ps((const float *)(o + 64));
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
        for (int t = 0; t < NC; t++) {
            __m512 xsv = _mm512_set1_ps(sxp[t][s]);
            val[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(I[t]), _mm512_mul_ps(D, xsv), val[t]);
            val[t] = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(M[t]), _mm512_mul_ps(Dm, xsv), val[t]);
        }
    }
    for (int t = 0; t < NC; t++) {
        if (t < bn) q4e_rp_store16_512(out_base + (size_t)(t0 + t) * ldo, val[t], nrows);
    }
}

static void q4e_rp512_q4k_qx(const uint8_t *kp, int k, const Q4eQxView *V, float *out, int ldo,
                             int nb, int i0, int i1) {
    const int nsb = k >> 8;
    const size_t tb = (size_t)nsb * Q4E_RP_TILE_Q4_K;
    for (int r = i0; r < i1; r += 16) {
        int nrows = i1 - r < 16 ? i1 - r : 16;
        const uint8_t *tile = kp + (size_t)(r >> 4) * tb;
        float *ob = out + r;
        int t0 = 0;
        for (; t0 + 7 < nb; t0 += 8)
            q4e_rp512_q4k_tile(tile, nsb, nrows, V, t0, 8, ob, ldo, 8);
        int rem = nb - t0;
        if (rem >= 4) {
            q4e_rp512_q4k_tile(tile, nsb, nrows, V, t0, 4, ob, ldo, 4);
            t0 += 4; rem -= 4;
        }
        if (rem == 1) q4e_rp512_q4k_tile(tile, nsb, nrows, V, t0, 1, ob, ldo, 1);
        else if (rem == 2) q4e_rp512_q4k_tile(tile, nsb, nrows, V, t0, 2, ob, ldo, 2);
        else if (rem == 3) q4e_rp512_q4k_tile(tile, nsb, nrows, V, t0, 3, ob, ldo, 3);
    }
}

// ---- AVX-512 VNNI: Q5_K (2944B 16x256 tile, 16 x NC register-blocked, mask-add high bit!)
static inline __attribute__((always_inline)) void q4e_rp512_q5k_tile(
    const uint8_t *tile_base, int nsb, int nrows, const Q4eQxView *V, int t0, int bn,
    float *out_base, int ldo, const int NC) {
    const __m512i m0f = _mm512_set1_epi8(0x0f);
    const __m512i b16 = _mm512_set1_epi8(16);
    const int8_t *qxp[8];
    const float *sxp[8];
    const int32_t *sum32p[8];
    for (int t = 0; t < NC; t++) {
        int ti = t < bn ? t : 0;
        qxp[t] = V->qx + (size_t)(t0 + ti) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + ti) * V->sx_stride;
        sum32p[t] = V->sumx32 + (size_t)(t0 + ti) * V->s32_stride;
    }
    __m512 val[8];
    for (int t = 0; t < NC; t++) val[t] = _mm512_setzero_ps();
    for (int s = 0; s < nsb; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_Q5_K;
        __m512 D = _mm512_load_ps((const float *)o);
        __m512 Dm = _mm512_load_ps((const float *)(o + 64));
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
        for (int t = 0; t < NC; t++) {
            __m512 xsv = _mm512_set1_ps(sxp[t][s]);
            val[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(I[t]), _mm512_mul_ps(D, xsv), val[t]);
            val[t] = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(M[t]), _mm512_mul_ps(Dm, xsv), val[t]);
        }
    }
    for (int t = 0; t < NC; t++) {
        if (t < bn) q4e_rp_store16_512(out_base + (size_t)(t0 + t) * ldo, val[t], nrows);
    }
}

static void q4e_rp512_q5k_qx(const uint8_t *kp, int k, const Q4eQxView *V, float *out, int ldo,
                             int nb, int i0, int i1) {
    const int nsb = k >> 8;
    const size_t tb = (size_t)nsb * Q4E_RP_TILE_Q5_K;
    for (int r = i0; r < i1; r += 16) {
        int nrows = i1 - r < 16 ? i1 - r : 16;
        const uint8_t *tile = kp + (size_t)(r >> 4) * tb;
        float *ob = out + r;
        int t0 = 0;
        for (; t0 + 7 < nb; t0 += 8)
            q4e_rp512_q5k_tile(tile, nsb, nrows, V, t0, 8, ob, ldo, 8);
        int rem = nb - t0;
        if (rem >= 4) {
            q4e_rp512_q5k_tile(tile, nsb, nrows, V, t0, 4, ob, ldo, 4);
            t0 += 4; rem -= 4;
        }
        if (rem == 1) q4e_rp512_q5k_tile(tile, nsb, nrows, V, t0, 1, ob, ldo, 1);
        else if (rem == 2) q4e_rp512_q5k_tile(tile, nsb, nrows, V, t0, 2, ob, ldo, 2);
        else if (rem == 3) q4e_rp512_q5k_tile(tile, nsb, nrows, V, t0, 3, ob, ldo, 3);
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
    __m512 val[8];
    for (int t = 0; t < NC; t++) val[t] = _mm512_setzero_ps();
    for (int s = 0; s < nsb; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_Q6_K;
        __m512 D = _mm512_load_ps((const float *)o);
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
                __m512i q0 = _mm512_load_si512((const void *)(qlp + (size_t)h * 128));
                __m512i q1 = _mm512_load_si512((const void *)(qlp + (size_t)h * 128 + 64));
                __m512i w0 = _mm512_or_si512(_mm512_and_si512(q0, m0f), _mm512_and_si512(_mm512_slli_epi16(h2, 4), m30));
                __m512i w1 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(q0, 4), m0f), _mm512_and_si512(_mm512_slli_epi16(h2, 2), m30));
                __m512i w2 = _mm512_or_si512(_mm512_and_si512(q1, m0f), _mm512_and_si512(h2, m30));
                __m512i w3 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(q1, 4), m0f), _mm512_and_si512(_mm512_srli_epi16(h2, 2), m30));
                size_t xoff = (size_t)sg * 16;
                for (int t = 0; t < NC; t++) {
                    const int8_t *xt = qxp[t] + xoff;
                    p[t] = _mm512_dpbusd_epi32(p[t], w0, q4e_rp_bc4_512(xt));
                    p[t] = _mm512_dpbusd_epi32(p[t], w1, q4e_rp_bc4_512(xt + 4));
                    p[t] = _mm512_dpbusd_epi32(p[t], w2, q4e_rp_bc4_512(xt + 8));
                    p[t] = _mm512_dpbusd_epi32(p[t], w3, q4e_rp_bc4_512(xt + 12));
                }
                __m512i S = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(o + 64 + (size_t)((g << 1) + h) * 16)));
                for (int t = 0; t < NC; t++)
                    I[t] = _mm512_add_epi32(I[t], _mm512_mullo_epi32(p[t], S));
            }
        }
        for (int t = 0; t < NC; t++) {
            __m512 ds = _mm512_mul_ps(D, _mm512_set1_ps(sxp[t][s]));
            val[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(I[t]), ds, val[t]);
        }
    }
    for (int t = 0; t < NC; t++) {
        if (t < bn) q4e_rp_store16_512(out_base + (size_t)(t0 + t) * ldo, val[t], nrows);
    }
}

static void q4e_rp512_q6k_qx(const uint8_t *kp, int k, const Q4eQxView *V, float *out, int ldo,
                             int nb, int i0, int i1) {
    const int nsb = k >> 8;
    const size_t tb = (size_t)nsb * Q4E_RP_TILE_Q6_K;
    for (int r = i0; r < i1; r += 16) {
        int nrows = i1 - r < 16 ? i1 - r : 16;
        const uint8_t *tile = kp + (size_t)(r >> 4) * tb;
        float *ob = out + r;
        int t0 = 0;
        for (; t0 + 7 < nb; t0 += 8)
            q4e_rp512_q6k_tile(tile, nsb, nrows, V, t0, 8, ob, ldo, 8);
        int rem = nb - t0;
        if (rem >= 4) {
            q4e_rp512_q6k_tile(tile, nsb, nrows, V, t0, 4, ob, ldo, 4);
            t0 += 4; rem -= 4;
        }
        if (rem == 1) q4e_rp512_q6k_tile(tile, nsb, nrows, V, t0, 1, ob, ldo, 1);
        else if (rem == 2) q4e_rp512_q6k_tile(tile, nsb, nrows, V, t0, 2, ob, ldo, 2);
        else if (rem == 3) q4e_rp512_q6k_tile(tile, nsb, nrows, V, t0, 3, ob, ldo, 3);
    }
}

// ---- AVX-512 VNNI: Q8_0 (576B 16x32 tile, 16 x NC register-blocked, ZERO unpack!)
static inline __attribute__((always_inline)) void q4e_rp512_q8_0_tile(
    const uint8_t *tile_base, int ng, int nrows, const Q4eQxView *V, int t0, int bn,
    float *out_base, int ldo, const int NC) {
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

static void q4e_rp512_q8_0_qx(const uint8_t *kp, int k, const Q4eQxView *V, float *out, int ldo,
                              int nb, int i0, int i1) {
    const int ng = k >> 5;
    const size_t tb = (size_t)ng * Q4E_RP_TILE_Q8_0;
    if (nb <= 12 || ng <= 40) {
        for (int r = i0; r < i1; r += 16) {
            int nrows = i1 - r < 16 ? i1 - r : 16;
            const uint8_t *tile = kp + (size_t)(r >> 4) * tb;
            float *ob = out + r;
            int t0 = 0;
            for (; t0 + 11 < nb; t0 += 12)
                q4e_rp512_q8_0_tile(tile, ng, nrows, V, t0, 12, ob, ldo, 12);
            int rem = nb - t0;
            if (rem >= 8) {
                q4e_rp512_q8_0_tile(tile, ng, nrows, V, t0, 8, ob, ldo, 8);
                t0 += 8; rem -= 8;
            }
            if (rem >= 4) {
                q4e_rp512_q8_0_tile(tile, ng, nrows, V, t0, 4, ob, ldo, 4);
                t0 += 4; rem -= 4;
            }
            if (rem == 1) q4e_rp512_q8_0_tile(tile, ng, nrows, V, t0, 1, ob, ldo, 1);
            else if (rem == 2) q4e_rp512_q8_0_tile(tile, ng, nrows, V, t0, 2, ob, ldo, 2);
            else if (rem == 3) q4e_rp512_q8_0_tile(tile, ng, nrows, V, t0, 3, ob, ldo, 3);
        }
        return;
    }
    // L1-tiled Q8_0 GEMM: G_BLK=40 (23 KiB) stays 100% inside 32 KiB L1d across T_BLK=48 tokens (4x12 no-spill!).
    const int G_BLK = 40;
    const int T_BLK = 48;
    float acc[48][16] __attribute__((aligned(64)));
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
                for (; to + 12 <= tbn; to += 12)
                    q4e_rp512_q8_0_kchunk(tile, g0, g1, V, tb0 + to, 12, acc, to, 12);
                int rem = tbn - to;
                if (rem >= 8) {
                    q4e_rp512_q8_0_kchunk(tile, g0, g1, V, tb0 + to, 8, acc, to, 8);
                    to += 8; rem -= 8;
                }
                if (rem >= 4) {
                    q4e_rp512_q8_0_kchunk(tile, g0, g1, V, tb0 + to, 4, acc, to, 4);
                    to += 4; rem -= 4;
                }
                if (rem == 1) q4e_rp512_q8_0_kchunk(tile, g0, g1, V, tb0 + to, 1, acc, to, 1);
                else if (rem == 2) q4e_rp512_q8_0_kchunk(tile, g0, g1, V, tb0 + to, 2, acc, to, 2);
                else if (rem == 3) q4e_rp512_q8_0_kchunk(tile, g0, g1, V, tb0 + to, 3, acc, to, 3);
            }
            for (int t = 0; t < tbn; t++)
                q4e_rp_store16_512(ob + (size_t)(tb0 + t) * ldo, _mm512_load_ps(acc[t]), nrows);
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

// ---- AVX2: IQ4_XS (signed abs/sign trick -> zero int16 saturation overflow!)
static inline __attribute__((always_inline)) void q4e_rp256_iq4xs_half(
    const uint8_t *tile_base, int nsb, int h, int nrows, const Q4eQxView *V, int t0, int bn,
    float *out_base, int ldo, const int NC) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m128i lut128 = _mm_loadu_si128((const __m128i *)kvalues_iq4nl);
    const __m256i lut = _mm256_broadcastsi128_si256(lut128);
    const __m256i lut_abs = _mm256_abs_epi8(lut);
    const int8_t *qxp[4]; const float *sxp[4];
    for (int t = 0; t < NC; t++) {
        int ti = t < bn ? t : 0;
        qxp[t] = V->qx + (size_t)(t0 + ti) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + ti) * V->sx_stride;
    }
    __m256 val[4];
    for (int t = 0; t < NC; t++) val[t] = _mm256_setzero_ps();
    for (int s = 0; s < nsb; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_IQ4_XS;
        __m256 D = _mm256_load_ps((const float *)(o + (size_t)h * 32));
        __m256i I[4];
        for (int t = 0; t < NC; t++) I[t] = _mm256_setzero_si256();
        for (int g = 0; g < 8; g++) {
            const uint8_t *gp = o + 192 + (size_t)g * 256 + (size_t)h * 32;
            int gg = (s << 3) + g;
            __m256i p[4];
            for (int t = 0; t < NC; t++) p[t] = _mm256_setzero_si256();
            for (int c = 0; c < 4; c++) {
                __m256i q = _mm256_load_si256((const __m256i *)(gp + (size_t)c * 64));
                __m256i ia = _mm256_and_si256(q, m0f), ib = _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f);
                __m256i w0 = _mm256_shuffle_epi8(lut, ia), aw0 = _mm256_shuffle_epi8(lut_abs, ia);
                __m256i w1 = _mm256_shuffle_epi8(lut, ib), aw1 = _mm256_shuffle_epi8(lut_abs, ib);
                size_t xoff = (size_t)gg * 32 + (size_t)c * 8;
                for (int t = 0; t < NC; t++) {
                    p[t] = q4e_rp_dp256_i8i8_aw(p[t], aw0, w0, q4e_rp_bc4_256(qxp[t] + xoff), ones);
                    p[t] = q4e_rp_dp256_i8i8_aw(p[t], aw1, w1, q4e_rp_bc4_256(qxp[t] + xoff + 4), ones);
                }
            }
            __m256i S = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(o + 64 + (size_t)g * 16 + (size_t)h * 8)));
            for (int t = 0; t < NC; t++)
                I[t] = _mm256_add_epi32(I[t], _mm256_mullo_epi32(p[t], S));
        }
        for (int t = 0; t < NC; t++) {
            __m256 ds = _mm256_mul_ps(D, _mm256_set1_ps(sxp[t][s]));
            val[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(I[t]), ds, val[t]);
        }
    }
    for (int t = 0; t < NC; t++) {
        if (t < bn) q4e_rp_store8_256(out_base + (size_t)(t0 + t) * ldo + (size_t)h * 8, val[t], nrows);
    }
}

// ---- AVX2: generic per-32 4-bit LUT (IQ3_XXS bias 62, IQ3_S bias 15, IQ2_XXS bias 43: max u8 <= 124, zero overflow!)
static inline __attribute__((always_inline)) void q4e_rp256_iqlut32_half(
    const uint8_t *tile_base, int nsb, int h, int nrows, const Q4eQxView *V, int t0, int bn,
    float *out_base, int ldo, const uint8_t lut_bytes[16], int32_t bias, const int NC) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)lut_bytes));
    const int8_t *qxp[4]; const float *sxp[4]; const int32_t *sum32p[4];
    for (int t = 0; t < NC; t++) {
        int ti = t < bn ? t : 0;
        qxp[t] = V->qx + (size_t)(t0 + ti) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + ti) * V->sx_stride;
        sum32p[t] = V->sumx32 + (size_t)(t0 + ti) * V->s32_stride;
    }
    __m256 val[4];
    for (int t = 0; t < NC; t++) val[t] = _mm256_setzero_ps();
    for (int s = 0; s < nsb; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_IQ3_XXS;
        __m256 D = _mm256_load_ps((const float *)(o + (size_t)h * 32));
        __m256i I[4];
        for (int t = 0; t < NC; t++) I[t] = _mm256_setzero_si256();
        for (int g = 0; g < 8; g++) {
            const uint8_t *gp = o + 192 + (size_t)g * 256 + (size_t)h * 32;
            int gg = (s << 3) + g;
            __m256i p[4];
            for (int t = 0; t < NC; t++) p[t] = _mm256_set1_epi32(-bias * sum32p[t][gg]);
            for (int c = 0; c < 4; c++) {
                __m256i q = _mm256_load_si256((const __m256i *)(gp + (size_t)c * 64));
                __m256i w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(q, m0f));
                __m256i w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f));
                size_t xoff = (size_t)gg * 32 + (size_t)c * 8;
                for (int t = 0; t < NC; t++) {
                    p[t] = q4e_rp_dp256_u8i8(p[t], w0, q4e_rp_bc4_256(qxp[t] + xoff), ones);
                    p[t] = q4e_rp_dp256_u8i8(p[t], w1, q4e_rp_bc4_256(qxp[t] + xoff + 4), ones);
                }
            }
            __m256i S = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(o + 64 + (size_t)g * 16 + (size_t)h * 8)));
            for (int t = 0; t < NC; t++)
                I[t] = _mm256_add_epi32(I[t], _mm256_mullo_epi32(p[t], S));
        }
        for (int t = 0; t < NC; t++) {
            __m256 ds = _mm256_mul_ps(D, _mm256_set1_ps(sxp[t][s]));
            val[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(I[t]), ds, val[t]);
        }
    }
    for (int t = 0; t < NC; t++) {
        if (t < bn) q4e_rp_store8_256(out_base + (size_t)(t0 + t) * ldo + (size_t)h * 8, val[t], nrows);
    }
}

static inline __attribute__((always_inline)) void q4e_rp256_iq3xxs_half(
    const uint8_t *tile_base, int nsb, int h, int nrows, const Q4eQxView *V, int t0, int bn,
    float *out_base, int ldo, const int NC) {
    static const uint8_t lut[16] = { 66, 74, 82, 90, 98, 106, 114, 124, 58, 50, 42, 34, 26, 18, 10, 0 };
    q4e_rp256_iqlut32_half(tile_base, nsb, h, nrows, V, t0, bn, out_base, ldo, lut, 62, NC);
}

static inline __attribute__((always_inline)) void q4e_rp256_iq3s_half(
    const uint8_t *tile_base, int nsb, int h, int nrows, const Q4eQxView *V, int t0, int bn,
    float *out_base, int ldo, const int NC) {
    static const uint8_t lut[16] = { 16, 18, 20, 22, 24, 26, 28, 30, 14, 12, 10, 8, 6, 4, 2, 0 };
    q4e_rp256_iqlut32_half(tile_base, nsb, h, nrows, V, t0, bn, out_base, ldo, lut, 15, NC);
}

static inline __attribute__((always_inline)) void q4e_rp256_iq2xxs_half(
    const uint8_t *tile_base, int nsb, int h, int nrows, const Q4eQxView *V, int t0, int bn,
    float *out_base, int ldo, const int NC) {
    static const uint8_t lut[16] = { 51, 68, 86, 43, 35, 18, 0, 43, 43, 43, 43, 43, 43, 43, 43, 43 };
    q4e_rp256_iqlut32_half(tile_base, nsb, h, nrows, V, t0, bn, out_base, ldo, lut, 43, NC);
}

// ---- AVX2: per-16-scale 4-bit LUT (IQ2_XS / IQ2_S bias 43, IQ1_M bias 9: max u8 <= 86, zero overflow!)
static inline __attribute__((always_inline)) void q4e_rp256_iqlut16_half(
    const uint8_t *tile_base, int nsb, int h, int nrows, const Q4eQxView *V, int t0, int bn,
    float *out_base, int ldo, const uint8_t lut_bytes[16], int32_t bias, const int NC) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)lut_bytes));
    const int8_t *qxp[4]; const float *sxp[4]; const int32_t *sum16p[4];
    for (int t = 0; t < NC; t++) {
        int ti = t < bn ? t : 0;
        qxp[t] = V->qx + (size_t)(t0 + ti) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + ti) * V->sx_stride;
        sum16p[t] = V->sumx16 + (size_t)(t0 + ti) * V->s16_stride;
    }
    __m256 val[4];
    for (int t = 0; t < NC; t++) val[t] = _mm256_setzero_ps();
    for (int s = 0; s < nsb; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_IQ16;
        __m256 D = _mm256_load_ps((const float *)(o + (size_t)h * 32));
        __m256i I[4];
        for (int t = 0; t < NC; t++) I[t] = _mm256_setzero_si256();
        for (int g = 0; g < 8; g++) {
            const uint8_t *gp = o + 320 + (size_t)g * 256 + (size_t)h * 32;
            for (int hh = 0; hh < 2; hh++) {
                int sg = (s << 4) + (g << 1) + hh;
                __m256i p[4];
                for (int t = 0; t < NC; t++) p[t] = _mm256_set1_epi32(-bias * sum16p[t][sg]);
                for (int c = 0; c < 2; c++) {
                    __m256i q = _mm256_load_si256((const __m256i *)(gp + (size_t)(2 * hh + c) * 64));
                    __m256i w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(q, m0f));
                    __m256i w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f));
                    size_t xoff = (size_t)sg * 16 + (size_t)c * 8;
                    for (int t = 0; t < NC; t++) {
                        p[t] = q4e_rp_dp256_u8i8(p[t], w0, q4e_rp_bc4_256(qxp[t] + xoff), ones);
                        p[t] = q4e_rp_dp256_u8i8(p[t], w1, q4e_rp_bc4_256(qxp[t] + xoff + 4), ones);
                    }
                }
                __m256i S = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(o + 64 + (size_t)((g << 1) + hh) * 16 + (size_t)h * 8)));
                for (int t = 0; t < NC; t++)
                    I[t] = _mm256_add_epi32(I[t], _mm256_mullo_epi32(p[t], S));
            }
        }
        for (int t = 0; t < NC; t++) {
            __m256 ds = _mm256_mul_ps(D, _mm256_set1_ps(sxp[t][s]));
            val[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(I[t]), ds, val[t]);
        }
    }
    for (int t = 0; t < NC; t++) {
        if (t < bn) q4e_rp_store8_256(out_base + (size_t)(t0 + t) * ldo + (size_t)h * 8, val[t], nrows);
    }
}

static inline __attribute__((always_inline)) void q4e_rp256_iq2_16_half(
    const uint8_t *tile_base, int nsb, int h, int nrows, const Q4eQxView *V, int t0, int bn,
    float *out_base, int ldo, const int NC) {
    static const uint8_t lut[16] = { 51, 68, 86, 43, 35, 18, 0, 43, 43, 43, 43, 43, 43, 43, 43, 43 };
    q4e_rp256_iqlut16_half(tile_base, nsb, h, nrows, V, t0, bn, out_base, ldo, lut, 43, NC);
}

static inline __attribute__((always_inline)) void q4e_rp256_iq1m_half(
    const uint8_t *tile_base, int nsb, int h, int nrows, const Q4eQxView *V, int t0, int bn,
    float *out_base, int ldo, const int NC) {
    static const uint8_t lut[16] = { 0, 2, 8, 10, 16, 18, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9 };
    q4e_rp256_iqlut16_half(tile_base, nsb, h, nrows, V, t0, bn, out_base, ldo, lut, 9, NC);
}

// ---- AVX2: Q4_K (unsigned 0..15, no overflow)
static inline __attribute__((always_inline)) void q4e_rp256_q4k_half(
    const uint8_t *tile_base, int nsb, int h, int nrows, const Q4eQxView *V, int t0, int bn,
    float *out_base, int ldo, const int NC) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    const int8_t *qxp[4]; const float *sxp[4]; const int32_t *sum32p[4];
    for (int t = 0; t < NC; t++) {
        int ti = t < bn ? t : 0;
        qxp[t] = V->qx + (size_t)(t0 + ti) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + ti) * V->sx_stride;
        sum32p[t] = V->sumx32 + (size_t)(t0 + ti) * V->s32_stride;
    }
    __m256 val[4];
    for (int t = 0; t < NC; t++) val[t] = _mm256_setzero_ps();
    for (int s = 0; s < nsb; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_Q4_K;
        __m256 D = _mm256_load_ps((const float *)(o + (size_t)h * 32));
        __m256 Dm = _mm256_load_ps((const float *)(o + 64 + (size_t)h * 32));
        __m256i I[4], M[4];
        for (int t = 0; t < NC; t++) { I[t] = _mm256_setzero_si256(); M[t] = _mm256_setzero_si256(); }
        for (int g = 0; g < 8; g++) {
            const uint8_t *gp = o + 384 + (size_t)g * 256 + (size_t)h * 32;
            int gg = (s << 3) + g;
            __m256i p[4];
            for (int t = 0; t < NC; t++) p[t] = _mm256_setzero_si256();
            for (int c = 0; c < 4; c++) {
                __m256i q = _mm256_load_si256((const __m256i *)(gp + (size_t)c * 64));
                __m256i w0 = _mm256_and_si256(q, m0f);
                __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f);
                size_t xoff = (size_t)gg * 32 + (size_t)c * 8;
                for (int t = 0; t < NC; t++) {
                    p[t] = q4e_rp_dp256_u8i8(p[t], w0, q4e_rp_bc4_256(qxp[t] + xoff), ones);
                    p[t] = q4e_rp_dp256_u8i8(p[t], w1, q4e_rp_bc4_256(qxp[t] + xoff + 4), ones);
                }
            }
            __m256i S = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(o + 128 + (size_t)g * 16 + (size_t)h * 8)));
            __m256i Mn = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(o + 256 + (size_t)g * 16 + (size_t)h * 8)));
            for (int t = 0; t < NC; t++) {
                I[t] = _mm256_add_epi32(I[t], _mm256_mullo_epi32(p[t], S));
                M[t] = _mm256_add_epi32(M[t], _mm256_mullo_epi32(Mn, _mm256_set1_epi32(sum32p[t][gg])));
            }
        }
        for (int t = 0; t < NC; t++) {
            __m256 xsv = _mm256_set1_ps(sxp[t][s]);
            val[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(I[t]), _mm256_mul_ps(D, xsv), val[t]);
            val[t] = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(M[t]), _mm256_mul_ps(Dm, xsv), val[t]);
        }
    }
    for (int t = 0; t < NC; t++) {
        if (t < bn) q4e_rp_store8_256(out_base + (size_t)(t0 + t) * ldo + (size_t)h * 8, val[t], nrows);
    }
}

// ---- AVX2: Q5_K (unsigned 0..31, no overflow)
static inline __attribute__((always_inline)) void q4e_rp256_q5k_half(
    const uint8_t *tile_base, int nsb, int h, int nrows, const Q4eQxView *V, int t0, int bn,
    float *out_base, int ldo, const int NC) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    const int8_t *qxp[4]; const float *sxp[4]; const int32_t *sum32p[4];
    for (int t = 0; t < NC; t++) {
        int ti = t < bn ? t : 0;
        qxp[t] = V->qx + (size_t)(t0 + ti) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + ti) * V->sx_stride;
        sum32p[t] = V->sumx32 + (size_t)(t0 + ti) * V->s32_stride;
    }
    __m256 val[4];
    for (int t = 0; t < NC; t++) val[t] = _mm256_setzero_ps();
    for (int s = 0; s < nsb; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_Q5_K;
        __m256 D = _mm256_load_ps((const float *)(o + (size_t)h * 32));
        __m256 Dm = _mm256_load_ps((const float *)(o + 64 + (size_t)h * 32));
        const uint64_t *qhp = (const uint64_t *)(o + 2432);
        __m256i I[4], M[4];
        for (int t = 0; t < NC; t++) { I[t] = _mm256_setzero_si256(); M[t] = _mm256_setzero_si256(); }
        for (int g = 0; g < 8; g++) {
            const uint8_t *gp = o + 384 + (size_t)g * 256 + (size_t)h * 32;
            const uint64_t *qhg = qhp + (size_t)g * 8;
            int gg = (s << 3) + g;
            __m256i p[4];
            for (int t = 0; t < NC; t++) p[t] = _mm256_setzero_si256();
            for (int c = 0; c < 4; c++) {
                __m256i q = _mm256_load_si256((const __m256i *)(gp + (size_t)c * 64));
                uint32_t m0 = (uint32_t)(qhg[2 * c]     >> (32 * h));
                uint32_t m1 = (uint32_t)(qhg[2 * c + 1] >> (32 * h));
                __m256i w0 = _mm256_or_si256(_mm256_and_si256(q, m0f), q4e_rp256_mask32_to_b16(m0));
                __m256i w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 4), m0f), q4e_rp256_mask32_to_b16(m1));
                size_t xoff = (size_t)gg * 32 + (size_t)c * 8;
                for (int t = 0; t < NC; t++) {
                    p[t] = q4e_rp_dp256_u8i8(p[t], w0, q4e_rp_bc4_256(qxp[t] + xoff), ones);
                    p[t] = q4e_rp_dp256_u8i8(p[t], w1, q4e_rp_bc4_256(qxp[t] + xoff + 4), ones);
                }
            }
            __m256i S = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(o + 128 + (size_t)g * 16 + (size_t)h * 8)));
            __m256i Mn = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(o + 256 + (size_t)g * 16 + (size_t)h * 8)));
            for (int t = 0; t < NC; t++) {
                I[t] = _mm256_add_epi32(I[t], _mm256_mullo_epi32(p[t], S));
                M[t] = _mm256_add_epi32(M[t], _mm256_mullo_epi32(Mn, _mm256_set1_epi32(sum32p[t][gg])));
            }
        }
        for (int t = 0; t < NC; t++) {
            __m256 xsv = _mm256_set1_ps(sxp[t][s]);
            val[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(I[t]), _mm256_mul_ps(D, xsv), val[t]);
            val[t] = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(M[t]), _mm256_mul_ps(Dm, xsv), val[t]);
        }
    }
    for (int t = 0; t < NC; t++) {
        if (t < bn) q4e_rp_store8_256(out_base + (size_t)(t0 + t) * ldo + (size_t)h * 8, val[t], nrows);
    }
}

// ---- AVX2: Q6_K (unsigned 0..63, max 2*63*127=16002 < 32767, no overflow!)
static inline __attribute__((always_inline)) void q4e_rp256_q6k_half(
    const uint8_t *tile_base, int nsb, int h, int nrows, const Q4eQxView *V, int t0, int bn,
    float *out_base, int ldo, const int NC) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256i m30 = _mm256_set1_epi8(0x30);
    const __m256i ones = _mm256_set1_epi16(1);
    const int8_t *qxp[4]; const float *sxp[4]; const int32_t *sum16p[4];
    for (int t = 0; t < NC; t++) {
        int ti = t < bn ? t : 0;
        qxp[t] = V->qx + (size_t)(t0 + ti) * V->qx_stride;
        sxp[t] = V->sx + (size_t)(t0 + ti) * V->sx_stride;
        sum16p[t] = V->sumx16 + (size_t)(t0 + ti) * V->s16_stride;
    }
    __m256 val[4];
    for (int t = 0; t < NC; t++) val[t] = _mm256_setzero_ps();
    for (int s = 0; s < nsb; s++) {
        const uint8_t *o = tile_base + (size_t)s * Q4E_RP_TILE_Q6_K;
        __m256 D = _mm256_load_ps((const float *)(o + (size_t)h * 32));
        __m256i I[4];
        for (int t = 0; t < NC; t++) I[t] = _mm256_setzero_si256();
        for (int g = 0; g < 8; g++) {
            const uint8_t *qlp = o + 320 + (size_t)g * 256 + (size_t)h * 32;
            const uint8_t *qhp = o + 2368 + (size_t)g * 128 + (size_t)h * 32;
            for (int hh = 0; hh < 2; hh++) {
                int sg = (s << 4) + (g << 1) + hh;
                __m256i p[4];
                for (int t = 0; t < NC; t++) p[t] = _mm256_set1_epi32(-32 * sum16p[t][sg]);
                __m256i h2 = _mm256_load_si256((const __m256i *)(qhp + (size_t)hh * 64));
                __m256i q0 = _mm256_load_si256((const __m256i *)(qlp + (size_t)hh * 128));
                __m256i q1 = _mm256_load_si256((const __m256i *)(qlp + (size_t)hh * 128 + 64));
                __m256i w0 = _mm256_or_si256(_mm256_and_si256(q0, m0f), _mm256_and_si256(_mm256_slli_epi16(h2, 4), m30));
                __m256i w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q0, 4), m0f), _mm256_and_si256(_mm256_slli_epi16(h2, 2), m30));
                __m256i w2 = _mm256_or_si256(_mm256_and_si256(q1, m0f), _mm256_and_si256(h2, m30));
                __m256i w3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q1, 4), m0f), _mm256_and_si256(_mm256_srli_epi16(h2, 2), m30));
                size_t xoff = (size_t)sg * 16;
                for (int t = 0; t < NC; t++) {
                    const int8_t *xt = qxp[t] + xoff;
                    p[t] = q4e_rp_dp256_u8i8(p[t], w0, q4e_rp_bc4_256(xt), ones);
                    p[t] = q4e_rp_dp256_u8i8(p[t], w1, q4e_rp_bc4_256(xt + 4), ones);
                    p[t] = q4e_rp_dp256_u8i8(p[t], w2, q4e_rp_bc4_256(xt + 8), ones);
                    p[t] = q4e_rp_dp256_u8i8(p[t], w3, q4e_rp_bc4_256(xt + 12), ones);
                }
                __m256i S = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(o + 64 + (size_t)((g << 1) + hh) * 16 + (size_t)h * 8)));
                for (int t = 0; t < NC; t++)
                    I[t] = _mm256_add_epi32(I[t], _mm256_mullo_epi32(p[t], S));
            }
        }
        for (int t = 0; t < NC; t++) {
            __m256 ds = _mm256_mul_ps(D, _mm256_set1_ps(sxp[t][s]));
            val[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(I[t]), ds, val[t]);
        }
    }
    for (int t = 0; t < NC; t++) {
        if (t < bn) q4e_rp_store8_256(out_base + (size_t)(t0 + t) * ldo + (size_t)h * 8, val[t], nrows);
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

// L1-tiled Q8_0 AVX2 dispatcher: single-pass 16-row for nb==1,2; single-pass 16x3 no-spill L1 K-blocked for nb>=3.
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

#define Q4E_RP256_LOOP(FN, TILE_BYTES, NBLK_SHIFT) do { \
    const int nblk = k >> (NBLK_SHIFT); \
    const size_t tb = (size_t)nblk * (TILE_BYTES); \
    for (int r = i0; r < i1; r += 16) { \
        int nrows = i1 - r < 16 ? i1 - r : 16; \
        const uint8_t *tile = kp + (size_t)(r >> 4) * tb; \
        float *ob = out + r; \
        for (int h = 0; h < 2; h++) { \
            int nr = nrows - h * 8; \
            if (nr <= 0) break; \
            if (nr > 8) nr = 8; \
            int t0 = 0; \
            for (; t0 + 3 < nb; t0 += 4) FN(tile, nblk, h, nr, V, t0, 4, ob, ldo, 4); \
            int rem = nb - t0; \
            if (rem == 1) FN(tile, nblk, h, nr, V, t0, 1, ob, ldo, 1); \
            else if (rem == 2) FN(tile, nblk, h, nr, V, t0, 2, ob, ldo, 2); \
            else if (rem == 3) FN(tile, nblk, h, nr, V, t0, 3, ob, ldo, 3); \
        } \
    } \
} while (0)

static int q4e_rp_dispatch_qx(int type, const uint8_t *kp, int k, const Q4eQxView *V,
                              float *out, int ldo, int nb, int i0, int i1) {
    if (!kp || !q4e_vnni_enabled() || (i0 & 15) != 0) return 0;
    switch (type) {
    case GGML_IQ4_XS:  Q4E_RP256_LOOP(q4e_rp256_iq4xs_half,  Q4E_RP_TILE_IQ4_XS,  8); return 1;
    case GGML_IQ3_XXS: Q4E_RP256_LOOP(q4e_rp256_iq3xxs_half, Q4E_RP_TILE_IQ3_XXS, 8); return 1;
    case GGML_IQ3_S:   Q4E_RP256_LOOP(q4e_rp256_iq3s_half,   Q4E_RP_TILE_IQ3_S,   8); return 1;
    case GGML_IQ2_XXS: Q4E_RP256_LOOP(q4e_rp256_iq2xxs_half, Q4E_RP_TILE_IQ2_XXS, 8); return 1;
    case GGML_IQ2_XS:
    case GGML_IQ2_S:   Q4E_RP256_LOOP(q4e_rp256_iq2_16_half, Q4E_RP_TILE_IQ16,    8); return 1;
    case GGML_IQ1_M:   Q4E_RP256_LOOP(q4e_rp256_iq1m_half,   Q4E_RP_TILE_IQ16,    8); return 1;
    case GGML_Q4_K:    Q4E_RP256_LOOP(q4e_rp256_q4k_half,    Q4E_RP_TILE_Q4_K,    8); return 1;
    case GGML_Q5_K:    Q4E_RP256_LOOP(q4e_rp256_q5k_half,    Q4E_RP_TILE_Q5_K,    8); return 1;
    case GGML_Q6_K:    Q4E_RP256_LOOP(q4e_rp256_q6k_half,    Q4E_RP_TILE_Q6_K,    8); return 1;
    case GGML_Q8_0:    q4e_rp256_q8_0_qx(kp, k, V, out, ldo, nb, i0, i1); return 1;
    default: return 0;
    }
}
#undef Q4E_RP256_LOOP

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

#else
static inline int q4e_rp_dispatch_qx(int type, const uint8_t *kp, int k, const Q4eQxView *V,
                                     float *out, int ldo, int nb, int i0, int i1) {
    (void)type; (void)kp; (void)k; (void)V; (void)out; (void)ldo; (void)nb; (void)i0; (void)i1;
    return 0;
}
#endif

// Convenience wrapper that quantizes x in chunks of Q4E_VNNI_CAP via qcache and dispatches to q4e_rp_dispatch_qx.
static inline int q4e_rp_dispatch(int type, const uint8_t *kp, int k, const float *x, int ldx,
                                  float *out, int ldo, int nb, int i0, int i1) {
    if (!kp || !q4e_rp_supported(type, k) || (i0 & 15) != 0) return 0;
#if (defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512VL__) && !defined(GWENEDEG_GENERIC)) || \
    (defined(__AVX2__) && defined(__FMA__) && defined(__F16C__) && !defined(GWENEDEG_GENERIC))
    if (!q4e_vnni_enabled() || k > Q4E_VNNI_MAXK) return 0;
    int is32 = (type == GGML_Q8_0);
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
