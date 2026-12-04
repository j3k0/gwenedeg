/* Qwen3.8-Flash-Next (arch qwen4exp): full forward pass (HC, PLE, Gated DeltaNet, QSA sparse
 * attention, MoE + shared expert, final HC head + classifier).
 * Included by layers.h (same translation unit as forward.c) right after inkling.h.
 * Uses ink_gemv_exact / ink_dq_rows_fast / rq_dot16 from ink_kern.h for bit-exact AVX2,
 * AVX-512, and generic execution directly on the mmap'd GGUF shards.
 */
#ifndef GWENEDEG_Q4E_H
#define GWENEDEG_Q4E_H

#include "q4e_model.h"

#define Q4E_EXACT KQ_EXACT

typedef struct Q4eScratch {
    int nb;           // max tokens per pass
    int nthr;         // max threads
    int dim, hc_dim, hc_lr, vdim, conv_dim, q_dim, kv_dim, exp_ffn, shexp_ffn, n_experts, n_used;
    int ple_dim, idx_n_head, idx_head_dim, idx_top_k, idx_kpool;

    float *res_hc;    // [nb, hc_dim]
    float *xn;        // [nb, hc_dim]
    float *hc_lo;     // [nb, hc_lr]
    float *hc_gate;   // [nb, hc_dim]
    float *hc_inj;    // [nb, hc]
    float *cur;       // [nb, dim]
    float *blk_out;   // [nb, dim]

    // PLE
    float *ple_emb;   // [nb, ple_dim]
    float *ple_key;   // [nb, hc_dim]
    float *ple_val;   // [nb, dim]
    float *ple_gated; // [nb, hc_dim]
    float *ple_norm;  // [nb, hc_dim]

    // Linear attention (GDN)
    float *qkv;       // [nb, conv_dim]
    float *z;         // [nb, vdim]
    float *alpha;     // [nb, nv]
    float *beta;      // [nb, nv]
    float *dn_out;    // [nb, vdim]

    // Full attention + QSA
    float *q_full;    // [nb, 2 * H * hd]
    float *k_cur;     // [nb, KV * hd]
    float *v_cur;     // [nb, KV * hd]
    float *att_out;   // [nb, H * hd]
    float *idx_q;     // [nb, idx_n_head * idx_head_dim]
    int   *qsa_sel;   // [nb, max_sel_pools] sorted block indices when sparse
    int   *qsa_nsel;  // [nb] number of selected full pools (0 = dense)
    float *qsa_sc;    // [nb, max_pools] scratch for block scores (allocated on demand)
    int    qsa_cap;   // capacity of qsa_sc per token

    // MoE FFN
    float *router_lg; // [nb, n_experts]
    int   *topk_id;   // [nb, n_used]
    float *topk_w;    // [nb, n_used]
    float *sh_gw;     // [nb]
    float *moe_h;     // [nb, n_used, exp_ffn]
    float *sh_h;      // [nb, shexp_ffn]
    // Batched MoE expert grouping (used when nb > 1 for prefill & MTP verify)
    int   *exp_cnt;   // [n_experts]
    int   *exp_off;   // [n_experts + 1]
    int   *act_exp;   // [n_experts] active expert ids
    int    n_act_exp;
    int   *grp_tok;   // [nb * n_used] token index b for each grouped entry
    int   *bs_to_grp; // [nb * n_used] maps (b * n_used + slot) -> grouped entry index
    float *moe_xin;   // [nb * n_used, dim] gathered inputs in expert-grouped order
    float *moe_yout;  // [nb * n_used, dim] expert outputs in expert-grouped order

    // Per-thread scratch (dequant tmp row + KV block decode buffer)
    float *thr_tmp;   // [nthr, tmp_stride]
    size_t tmp_stride;
    float *thr_kv;    // [nthr, 2 * ATT_P * hd]

    // Loop adapter scratch (allocated only when q->loop && q->loop->T > 1)
    float *lp_anchor; // [nb, hc_dim]
    float *lp_mprev;  // [nb, hc_dim]
    float *lp_cat;    // [nb, 2 * hc_dim]
    float *lp_mid;    // [nb, max(entry_rank, mixer_rank)]
    float *lp_lora_h; // [nb, max_lora_rank]
    float *lp_lora_h2;// [nb, max_lora_rank]
} Q4eScratch;

static void q4e_scratch_free(Q4eScratch *S) {
    if (!S) return;
    free(S->res_hc); free(S->xn); free(S->hc_lo); free(S->hc_gate); free(S->hc_inj);
    free(S->cur); free(S->blk_out);
    free(S->ple_emb); free(S->ple_key); free(S->ple_val); free(S->ple_gated); free(S->ple_norm);
    free(S->qkv); free(S->z); free(S->alpha); free(S->beta); free(S->dn_out);
    free(S->q_full); free(S->k_cur); free(S->v_cur); free(S->att_out);
    free(S->idx_q); free(S->qsa_sel); free(S->qsa_nsel); free(S->qsa_sc);
    free(S->router_lg); free(S->topk_id); free(S->topk_w); free(S->sh_gw);
    free(S->moe_h); free(S->sh_h);
    free(S->exp_cnt); free(S->exp_off); free(S->act_exp); free(S->grp_tok); free(S->bs_to_grp);
    free(S->moe_xin); free(S->moe_yout);
    free(S->thr_tmp); free(S->thr_kv);
    free(S->lp_anchor); free(S->lp_mprev); free(S->lp_cat); free(S->lp_mid);
    free(S->lp_lora_h); free(S->lp_lora_h2);
    free(S);
}

static Q4eScratch *q4e_scratch_ensure(RqCtx *c, int nb) {
    const RqModel *m = c->m;
    const Config *p = &m->config;
    const Hybrid *hy = &m->hy;
    const Q4eModel *q = m->q4e;
    int nthr = rq_nthreads();
    if (nthr < 1) nthr = 1;
    Q4eScratch *S = c->q4e;
    if (S && S->nb >= nb && S->nthr >= nthr) return S;
    q4e_scratch_free(S);
    c->q4e = NULL;

    S = calloc(1, sizeof(*S));
    if (!S) return NULL;
    S->nb = nb;
    S->nthr = nthr;
    S->dim = p->dim;
    S->hc_dim = q->hc * p->dim;
    S->hc_lr = q->hc_lr;
    S->vdim = hy->vdim;
    S->conv_dim = hy->conv_dim;
    S->q_dim = 2 * p->n_heads * p->head_dim;
    S->kv_dim = p->n_kv_heads * p->head_dim;
    S->exp_ffn = q->exp_ffn;
    S->shexp_ffn = q->shexp_ffn;
    S->n_experts = q->n_experts;
    S->n_used = q->n_used;
    S->ple_dim = q->ple_on ? q->ple_dim : 1;
    S->idx_n_head = q->idx_n_head;
    S->idx_head_dim = q->idx_head_dim;
    S->idx_top_k = q->idx_top_k;
    S->idx_kpool = q->idx_kpool > 0 ? q->idx_kpool : 1;

    int max_sel = (q->idx_kpool > 0 ? q->idx_top_k / q->idx_kpool : 1) + 4;
    size_t tmp_k = (size_t)S->hc_dim;
    if ((size_t)S->vdim > tmp_k) tmp_k = (size_t)S->vdim;
    if ((size_t)p->n_heads * p->head_dim > tmp_k) tmp_k = (size_t)p->n_heads * p->head_dim;
    if ((size_t)S->ple_dim > tmp_k) tmp_k = (size_t)S->ple_dim;
    S->tmp_stride = (tmp_k + 63) & ~(size_t)63;

    S->res_hc    = malloc((size_t)nb * S->hc_dim * sizeof(float));
    S->xn        = malloc((size_t)nb * S->hc_dim * sizeof(float));
    S->hc_lo     = malloc((size_t)nb * S->hc_lr * sizeof(float));
    S->hc_gate   = malloc((size_t)nb * S->hc_dim * sizeof(float));
    S->hc_inj    = malloc((size_t)nb * q->hc * sizeof(float));
    S->cur       = malloc((size_t)nb * S->dim * sizeof(float));
    S->blk_out   = malloc((size_t)nb * S->dim * sizeof(float));

    S->ple_emb   = malloc((size_t)nb * S->ple_dim * sizeof(float));
    S->ple_key   = malloc((size_t)nb * S->hc_dim * sizeof(float));
    S->ple_val   = malloc((size_t)nb * S->dim * sizeof(float));
    S->ple_gated = malloc((size_t)nb * S->hc_dim * sizeof(float));
    S->ple_norm  = malloc((size_t)nb * S->hc_dim * sizeof(float));

    S->qkv       = malloc((size_t)nb * S->conv_dim * sizeof(float));
    S->z         = malloc((size_t)nb * S->vdim * sizeof(float));
    S->alpha     = malloc((size_t)nb * hy->nv * sizeof(float));
    S->beta      = malloc((size_t)nb * hy->nv * sizeof(float));
    S->dn_out    = malloc((size_t)nb * S->vdim * sizeof(float));

    S->q_full    = malloc((size_t)nb * S->q_dim * sizeof(float));
    S->k_cur     = malloc((size_t)nb * S->kv_dim * sizeof(float));
    S->v_cur     = malloc((size_t)nb * S->kv_dim * sizeof(float));
    S->att_out   = malloc((size_t)nb * p->n_heads * p->head_dim * sizeof(float));
    S->idx_q     = malloc((size_t)nb * S->idx_n_head * S->idx_head_dim * sizeof(float));
    S->qsa_sel   = malloc((size_t)nb * max_sel * sizeof(int));
    S->qsa_nsel  = malloc((size_t)nb * sizeof(int));

    S->router_lg = malloc((size_t)nb * S->n_experts * sizeof(float));
    S->topk_id   = malloc((size_t)nb * S->n_used * sizeof(int));
    S->topk_w    = malloc((size_t)nb * S->n_used * sizeof(float));
    S->sh_gw     = malloc((size_t)nb * sizeof(float));
    S->moe_h     = malloc((size_t)nb * S->n_used * S->exp_ffn * sizeof(float));
    S->sh_h      = malloc((size_t)nb * S->shexp_ffn * sizeof(float));
    S->exp_cnt   = malloc((size_t)S->n_experts * sizeof(int));
    S->exp_off   = malloc((size_t)(S->n_experts + 1) * sizeof(int));
    S->act_exp   = malloc((size_t)S->n_experts * sizeof(int));
    S->grp_tok   = malloc((size_t)nb * S->n_used * sizeof(int));
    S->bs_to_grp = malloc((size_t)nb * S->n_used * sizeof(int));
    S->moe_xin   = malloc((size_t)nb * S->n_used * S->dim * sizeof(float));
    S->moe_yout  = malloc((size_t)nb * S->n_used * S->dim * sizeof(float));

    S->thr_tmp   = malloc((size_t)nthr * S->tmp_stride * sizeof(float));
    S->thr_kv    = malloc((size_t)nthr * 2 * ATT_P * p->head_dim * sizeof(float));

    if (q->loop && q->loop->T > 1) {
        int mid_r = q->loop->entry_rank > q->loop->mixer_rank ? q->loop->entry_rank : q->loop->mixer_rank;
        int lr_r = q->loop->max_lora_rank > 0 ? q->loop->max_lora_rank : 16;
        S->lp_anchor = malloc((size_t)nb * S->hc_dim * sizeof(float));
        S->lp_mprev  = malloc((size_t)nb * S->hc_dim * sizeof(float));
        S->lp_cat    = malloc((size_t)nb * 2 * S->hc_dim * sizeof(float));
        S->lp_mid    = malloc((size_t)nb * mid_r * sizeof(float));
        S->lp_lora_h = malloc((size_t)nb * lr_r * sizeof(float));
        S->lp_lora_h2= malloc((size_t)nb * lr_r * sizeof(float));
        if (!S->lp_anchor || !S->lp_mprev || !S->lp_cat || !S->lp_mid || !S->lp_lora_h || !S->lp_lora_h2) {
            q4e_scratch_free(S);
            return NULL;
        }
    }

    if (!S->res_hc || !S->xn || !S->hc_lo || !S->hc_gate || !S->hc_inj || !S->cur || !S->blk_out ||
        !S->ple_emb || !S->ple_key || !S->ple_val || !S->ple_gated || !S->ple_norm ||
        !S->qkv || !S->z || !S->alpha || !S->beta || !S->dn_out ||
        !S->q_full || !S->k_cur || !S->v_cur || !S->att_out || !S->idx_q || !S->qsa_sel || !S->qsa_nsel ||
        !S->router_lg || !S->topk_id || !S->topk_w || !S->sh_gw || !S->moe_h || !S->sh_h ||
        !S->exp_cnt || !S->exp_off || !S->act_exp || !S->grp_tok || !S->bs_to_grp ||
        !S->moe_xin || !S->moe_yout ||
        !S->thr_tmp || !S->thr_kv) {
        q4e_scratch_free(S);
        return NULL;
    }
    c->q4e = S;
    return S;
}

static size_t q4e_ple_conv_floats(const RqModel *m) {
    if (!m->q4e || !m->q4e->ple_on || m->q4e->is_mtp_view) return 0;
    const Q4eModel *q = m->q4e;
    return (size_t)(q->ple_conv_k - 1) * q->ple_ngram * (size_t)q->hc * m->config.dim;
}

static size_t q4e_extra_floats(const RqModel *m) {
    if (!m->q4e || m->q4e->is_mtp_view) return 0;
    const Q4eModel *q = m->q4e;
    size_t pf = q4e_ple_conv_floats(m);
    int nk = m->n_kvs > 0 ? m->n_kvs : m->n_attn;
    size_t rf = (q->idx_kpool > 0 && nk > 0) ? (size_t)nk * q->idx_kpool * q->idx_head_dim : 0;
    return pf + rf;
}

static int q4e_seq_ensure(RqSeq *s) {
    const RqModel *m = s->m;
    const Q4eModel *q = m->q4e;
    int nk = m->n_kvs > 0 ? m->n_kvs : m->n_attn;
    if (q->idx_kpool > 0 && nk > 0) {
        if (!m->hy.on) {
            size_t rneed = (size_t)nk * q->idx_kpool * q->idx_head_dim;
            if (!s->q4e_idx_raw || s->q4e_idx_raw_n < rneed) {
                free(s->q4e_idx_raw);
                s->q4e_idx_raw = calloc(rneed ? rneed : 1, sizeof(float));
                s->q4e_idx_raw_n = s->q4e_idx_raw ? rneed : 0;
                if (!s->q4e_idx_raw) return RQ_ERR_NOMEM;
            }
        }
        size_t pneed = (size_t)nk * (size_t)(s->cap / q->idx_kpool + 1) * q->idx_head_dim;
        if (!s->q4e_idx_pool || s->q4e_idx_pool_n < pneed) {
            free(s->q4e_idx_pool);
            s->q4e_idx_pool = calloc(pneed ? pneed : 1, sizeof(float));
            s->q4e_idx_pool_n = s->q4e_idx_pool ? pneed : 0;
            if (!s->q4e_idx_pool) return RQ_ERR_NOMEM;
        }
    }
    return RQ_OK;
}

static int q4e_phases(const RqModel *m, int has_logits) {
    const Q4eModel *q = m->q4e;
    const Q4eLoop *lp = (q->loop && q->loop->T > 1) ? q->loop : NULL;
    int n = q->is_mtp_view ? 2 : 1; // embedding / MTP input
    int n_apps = m->app ? m->n_apps : m->config.n_layers;
    for (int a = 0; a < n_apps; a++) {
        int l = m->app ? m->app[a].phys : a;
        int pass = m->app ? m->app[a].pass : 0;
        const Q4eLayer *L = &q->layer[l];
        if (lp) {
            if (l == lp->core_start && pass == 0) n += 1; // save anchor
            if (l == lp->core_start && pass >= 1) n += 3; // workspace entry
            if (pass >= 1) n += 3 + 9; // cross-pass mixer + up to 9 LoRA proj_a phases
            else if (l >= lp->core_end && l < lp->core_end + lp->coda_n) n += 9; // coda LoRAs
        }
        if (L->is_ple) n += 4;
        n += 4; // hc_attn mix
        n += L->is_recr ? 6 : 5; // token mixer
        n += 4; // hc_attn combine + hc_ffn mix
        n += 5; // MoE FFN (router, topk+group, gate_up, down, scatter/combine)
        n += 1; // hc_ffn combine
    }
    if (has_logits) n += 5; // hc_head (4) + classifier (1)
    return n + 4;
}

static inline float q4e_sigmoid(float x) {
    if (x < -80.0f) return 0.0f;
    if (x > 80.0f) return 1.0f;
    return 1.0f / (1.0f + expf(-x));
}

static inline float q4e_silu(float x) {
    if (x < -80.0f) return 0.0f;
    if (x > 80.0f) return x;
    return x / (1.0f + expf(-x));
}

static inline float q4e_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -80.0f) return 0.0f;
    return log1pf(expf(x));
}

static inline size_t q4e_row_bytes(int type, int k) {
    if (type == GGML_IQ4_NL) return (size_t)(k / 32) * 18;
    if (type == GGML_Q5_0)   return (size_t)(k / 32) * 22;
    if (type == GGML_Q5_1)   return (size_t)(k / 32) * 24;
    return ink_row_bytes(type, k);
}

static inline const uint8_t *q4e_expert_rows(const QuantizedTensor *t, int rpe, int k, int e) {
    return t->b + (size_t)e * rpe * q4e_row_bytes(t->type, k);
}

static void q4e_dq_row(int type, const uint8_t *blk, int k, float *y) {
    if (type == GGML_IQ4_NL) {
        for (int g = 0; g < k / 32; g++) {
            const uint8_t *b = blk + (size_t)g * 18;
            float d = fp16_to_f32((uint16_t)(b[0] | ((uint16_t)b[1] << 8)));
            for (int j = 0; j < 16; j++) {
                y[32 * g + j]      = d * (float)kvalues_iq4nl[b[2 + j] & 0x0f];
                y[32 * g + 16 + j] = d * (float)kvalues_iq4nl[b[2 + j] >> 4];
            }
        }
        return;
    }
    if (type == GGML_Q5_0) {
        for (int g = 0; g < k / 32; g++) {
            const uint8_t *b = blk + (size_t)g * 22;
            float d = fp16_to_f32((uint16_t)(b[0] | ((uint16_t)b[1] << 8)));
            uint32_t qh;
            memcpy(&qh, b + 2, 4);
            const uint8_t *qs = b + 6;
            for (int j = 0; j < 16; j++) {
                int x0 = ((qs[j] & 0x0f) | (int)(((qh >> j) & 1u) << 4)) - 16;
                int x1 = ((qs[j] >> 4)   | (int)(((qh >> (j + 16)) & 1u) << 4)) - 16;
                y[32 * g + j]      = (float)x0 * d;
                y[32 * g + 16 + j] = (float)x1 * d;
            }
        }
        return;
    }
    if (type == GGML_Q5_1) {
        for (int g = 0; g < k / 32; g++) {
            const uint8_t *b = blk + (size_t)g * 24;
            float d = fp16_to_f32((uint16_t)(b[0] | ((uint16_t)b[1] << 8)));
            float m = fp16_to_f32((uint16_t)(b[2] | ((uint16_t)b[3] << 8)));
            uint32_t qh;
            memcpy(&qh, b + 4, 4);
            const uint8_t *qs = b + 8;
            for (int j = 0; j < 16; j++) {
                int x0 = (qs[j] & 0x0f) | (int)(((qh >> j) & 1u) << 4);
                int x1 = (qs[j] >> 4)   | (int)(((qh >> (j + 16)) & 1u) << 4);
                y[32 * g + j]      = (float)x0 * d + m;
                y[32 * g + 16 + j] = (float)x1 * d + m;
            }
        }
        return;
    }
    ink_dq_row(type, blk, k, y);
}

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__) && !defined(GWENEDEG_GENERIC)
static inline float q4e_hsum256(__m256 a0, __m256 a1) {
    __m256 s = _mm256_add_ps(a0, a1);
    __m128 lo = _mm256_castps256_ps128(s);
    __m128 hi = _mm256_extractf128_ps(s, 1);
    __m128 r = _mm_add_ps(lo, hi);
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    return _mm_cvtss_f32(_mm_add_ss(r, _mm_shuffle_ps(r, r, 1)));
}

static inline void q4e_q5_bits_to_f32(uint32_t qh, const uint8_t *qs, int is_signed,
                                      __m256 *v0, __m256 *v1, __m256 *v2, __m256 *v3) {
    const __m128i mask_lo = _mm_set1_epi8(0x0f);
    const __m128i raw = _mm_loadu_si128((const __m128i *)qs);
    const __m128i lo4 = _mm_and_si128(raw, mask_lo);
    const __m128i hi4 = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);

    // unpack 16 bits of qh[0..15] and qh[16..31] into 0 or 16 per byte
    const __m128i shuf_b = _mm_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1);
    const __m128i bit_m  = _mm_setr_epi8(1,2,4,8,16,32,64,(char)128, 1,2,4,8,16,32,64,(char)128);
    const __m128i zero   = _mm_setzero_si128();
    const __m128i b16    = _mm_set1_epi8(16);

    __m128i qh_lo = _mm_shuffle_epi8(_mm_cvtsi32_si128((int)(qh & 0xffffu)), shuf_b);
    __m128i qh_hi = _mm_shuffle_epi8(_mm_cvtsi32_si128((int)(qh >> 16)), shuf_b);
    qh_lo = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(qh_lo, bit_m), zero), b16);
    qh_hi = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(qh_hi, bit_m), zero), b16);

    __m128i u0 = _mm_or_si128(lo4, qh_lo);
    __m128i u1 = _mm_or_si128(hi4, qh_hi);
    __m256i i0 = _mm256_cvtepu8_epi32(u0);
    __m256i i1 = _mm256_cvtepu8_epi32(_mm_srli_si128(u0, 8));
    __m256i i2 = _mm256_cvtepu8_epi32(u1);
    __m256i i3 = _mm256_cvtepu8_epi32(_mm_srli_si128(u1, 8));
    if (is_signed) {
        const __m256i sub16 = _mm256_set1_epi32(16);
        i0 = _mm256_sub_epi32(i0, sub16);
        i1 = _mm256_sub_epi32(i1, sub16);
        i2 = _mm256_sub_epi32(i2, sub16);
        i3 = _mm256_sub_epi32(i3, sub16);
    }
    *v0 = _mm256_cvtepi32_ps(i0);
    *v1 = _mm256_cvtepi32_ps(i1);
    *v2 = _mm256_cvtepi32_ps(i2);
    *v3 = _mm256_cvtepi32_ps(i3);
}

static void q4e_gemv_q5(int is_q5_1, const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                        float *out, int ldo, int nb, int i0, int i1) {
    const int nblk = k / 32;
    const size_t bsz = is_q5_1 ? 24 : 22;
    for (int i = i0; i < i1; i++) {
        const uint8_t *row = wb + (size_t)i * rb;
        for (int b = 0; b < nb; b += 4) {
            int bn = nb - b < 4 ? nb - b : 4;
            if (bn == 1) {
                const float *xb = x + (size_t)b * ldx;
                __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                for (int g = 0; g < nblk; g++) {
                    const uint8_t *bl = row + (size_t)g * bsz;
                    float d = fp16_to_f32((uint16_t)(bl[0] | ((uint16_t)bl[1] << 8)));
                    __m256 vd = _mm256_set1_ps(d);
                    __m256 v0, v1, v2, v3;
                    uint32_t qh;
                    if (is_q5_1) {
                        float m = fp16_to_f32((uint16_t)(bl[2] | ((uint16_t)bl[3] << 8)));
                        __m256 vm = _mm256_set1_ps(m);
                        memcpy(&qh, bl + 4, 4);
                        q4e_q5_bits_to_f32(qh, bl + 8, 0, &v0, &v1, &v2, &v3);
                        v0 = _mm256_fmadd_ps(v0, vd, vm); v1 = _mm256_fmadd_ps(v1, vd, vm);
                        v2 = _mm256_fmadd_ps(v2, vd, vm); v3 = _mm256_fmadd_ps(v3, vd, vm);
                    } else {
                        memcpy(&qh, bl + 2, 4);
                        q4e_q5_bits_to_f32(qh, bl + 6, 1, &v0, &v1, &v2, &v3);
                        v0 = _mm256_mul_ps(v0, vd); v1 = _mm256_mul_ps(v1, vd);
                        v2 = _mm256_mul_ps(v2, vd); v3 = _mm256_mul_ps(v3, vd);
                    }
                    const float *xg = xb + 32 * g;
                    a0 = _mm256_fmadd_ps(v0, _mm256_loadu_ps(xg),      a0);
                    a1 = _mm256_fmadd_ps(v1, _mm256_loadu_ps(xg + 8),  a1);
                    a0 = _mm256_fmadd_ps(v2, _mm256_loadu_ps(xg + 16), a0);
                    a1 = _mm256_fmadd_ps(v3, _mm256_loadu_ps(xg + 24), a1);
                }
                out[(size_t)b * ldo + i] = q4e_hsum256(a0, a1);
            } else {
                __m256 a0[4], a1[4];
                for (int t = 0; t < bn; t++) { a0[t] = _mm256_setzero_ps(); a1[t] = _mm256_setzero_ps(); }
                for (int g = 0; g < nblk; g++) {
                    const uint8_t *bl = row + (size_t)g * bsz;
                    float d = fp16_to_f32((uint16_t)(bl[0] | ((uint16_t)bl[1] << 8)));
                    __m256 vd = _mm256_set1_ps(d);
                    __m256 v0, v1, v2, v3;
                    uint32_t qh;
                    if (is_q5_1) {
                        float m = fp16_to_f32((uint16_t)(bl[2] | ((uint16_t)bl[3] << 8)));
                        __m256 vm = _mm256_set1_ps(m);
                        memcpy(&qh, bl + 4, 4);
                        q4e_q5_bits_to_f32(qh, bl + 8, 0, &v0, &v1, &v2, &v3);
                        v0 = _mm256_fmadd_ps(v0, vd, vm); v1 = _mm256_fmadd_ps(v1, vd, vm);
                        v2 = _mm256_fmadd_ps(v2, vd, vm); v3 = _mm256_fmadd_ps(v3, vd, vm);
                    } else {
                        memcpy(&qh, bl + 2, 4);
                        q4e_q5_bits_to_f32(qh, bl + 6, 1, &v0, &v1, &v2, &v3);
                        v0 = _mm256_mul_ps(v0, vd); v1 = _mm256_mul_ps(v1, vd);
                        v2 = _mm256_mul_ps(v2, vd); v3 = _mm256_mul_ps(v3, vd);
                    }
                    for (int t = 0; t < bn; t++) {
                        const float *xg = x + (size_t)(b + t) * ldx + 32 * g;
                        a0[t] = _mm256_fmadd_ps(v0, _mm256_loadu_ps(xg),      a0[t]);
                        a1[t] = _mm256_fmadd_ps(v1, _mm256_loadu_ps(xg + 8),  a1[t]);
                        a0[t] = _mm256_fmadd_ps(v2, _mm256_loadu_ps(xg + 16), a0[t]);
                        a1[t] = _mm256_fmadd_ps(v3, _mm256_loadu_ps(xg + 24), a1[t]);
                    }
                }
                for (int t = 0; t < bn; t++)
                    out[(size_t)(b + t) * ldo + i] = q4e_hsum256(a0[t], a1[t]);
            }
        }
    }
}
#endif

#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512VL__) && !defined(GWENEDEG_GENERIC)
#define Q4E_VNNI_MAXK 16384
#define Q4E_VNNI_BN   8

typedef struct {
    uint64_t gen;
    const float *x;
    int ldx, k, bn, is256;
    int8_t  qx[Q4E_VNNI_BN][Q4E_VNNI_MAXK];
    float   sx[Q4E_VNNI_BN][Q4E_VNNI_MAXK / 32];
    int32_t sumx16[Q4E_VNNI_BN][Q4E_VNNI_MAXK / 16];
    int32_t sumx32[Q4E_VNNI_BN][Q4E_VNNI_MAXK / 32];
} Q4eQxCache;

static __thread uint64_t q4e_thr_qgen = 1;
static __thread Q4eQxCache q4e_thr_qcache;
static __thread Q4eQxCache q4e_thr_qcache256;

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

static inline void q4e_vnni_quant_x(const float *x, int k, int8_t *qx, float *sx, int32_t *sumx16, int32_t *sumx32) {
    const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
    const int ng = k >> 5;
    for (int g = 0; g < ng; g++) {
        __m512 v0 = _mm512_loadu_ps(x + (size_t)g * 32);
        __m512 v1 = _mm512_loadu_ps(x + (size_t)g * 32 + 16);
        __m512 m = _mm512_max_ps(_mm512_and_ps(v0, abs_mask), _mm512_and_ps(v1, abs_mask));
        float amax = _mm512_reduce_max_ps(m);
        if (amax == 0.0f) {
            sx[g] = 0.0f;
            sumx16[2 * g] = 0;
            sumx16[2 * g + 1] = 0;
            sumx32[g] = 0;
            _mm256_storeu_si256((__m256i *)(qx + (size_t)g * 32), _mm256_setzero_si256());
            continue;
        }
        float scale = amax * (1.0f / 127.0f);
        __m512 inv = _mm512_set1_ps(127.0f / amax);
        __m512i i0 = _mm512_cvtps_epi32(_mm512_mul_ps(v0, inv));
        __m512i i1 = _mm512_cvtps_epi32(_mm512_mul_ps(v1, inv));
        int32_t s0 = _mm512_reduce_add_epi32(i0);
        int32_t s1 = _mm512_reduce_add_epi32(i1);
        sx[g] = scale;
        sumx16[2 * g] = s0;
        sumx16[2 * g + 1] = s1;
        sumx32[g] = s0 + s1;
        _mm_storeu_si128((__m128i *)(qx + (size_t)g * 32), _mm512_cvtsepi32_epi8(i0));
        _mm_storeu_si128((__m128i *)(qx + (size_t)g * 32 + 16), _mm512_cvtsepi32_epi8(i1));
    }
}

static inline void q4e_vnni_quant_x256(const float *x, int k, int8_t *qx, float *sx, int32_t *sumx16, int32_t *sumx32) {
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
            memset(sumx16 + (size_t)s * 16, 0, 16 * sizeof(int32_t));
            memset(sumx32 + (size_t)s * 8, 0, 8 * sizeof(int32_t));
            continue;
        }
        sx[s] = amax * (1.0f / 127.0f);
        __m512 inv = _mm512_set1_ps(127.0f / amax);
        for (int g = 0; g < 8; g++) {
            __m512i i0 = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(xs + g * 32), inv));
            __m512i i1 = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(xs + g * 32 + 16), inv));
            int32_t s0 = _mm512_reduce_add_epi32(i0);
            int32_t s1 = _mm512_reduce_add_epi32(i1);
            sumx16[s * 16 + 2 * g] = s0;
            sumx16[s * 16 + 2 * g + 1] = s1;
            sumx32[s * 8 + g] = s0 + s1;
            _mm_storeu_si128((__m128i *)(qx + (size_t)s * 256 + g * 32), _mm512_cvtsepi32_epi8(i0));
            _mm_storeu_si128((__m128i *)(qx + (size_t)s * 256 + g * 32 + 16), _mm512_cvtsepi32_epi8(i1));
        }
    }
}

static inline const Q4eQxCache *q4e_vnni_get_qx(const float *xb, int ldx, int k, int bn) {
    Q4eQxCache *C = &q4e_thr_qcache;
    int eff_ldx = bn > 1 ? ldx : 0;
    if (C->gen == q4e_thr_qgen && C->x == xb && C->ldx == eff_ldx && C->k == k && C->bn == bn)
        return C;
    C->gen = q4e_thr_qgen;
    C->x = xb;
    C->ldx = eff_ldx;
    C->k = k;
    C->bn = bn;
    for (int t = 0; t < bn; t++)
        q4e_vnni_quant_x(xb + (size_t)t * ldx, k, C->qx[t], C->sx[t], C->sumx16[t], C->sumx32[t]);
    return C;
}

static inline const Q4eQxCache *q4e_vnni_get_qx256(const float *xb, int ldx, int k, int bn) {
    Q4eQxCache *C = &q4e_thr_qcache256;
    int eff_ldx = bn > 1 ? ldx : 0;
    if (C->gen == q4e_thr_qgen && C->x == xb && C->ldx == eff_ldx && C->k == k && C->bn == bn)
        return C;
    C->gen = q4e_thr_qgen;
    C->x = xb;
    C->ldx = eff_ldx;
    C->k = k;
    C->bn = bn;
    for (int t = 0; t < bn; t++)
        q4e_vnni_quant_x256(xb + (size_t)t * ldx, k, C->qx[t], C->sx[t], C->sumx16[t], C->sumx32[t]);
    return C;
}

static inline __m512i q4e_vnni_bcast4x4_i32(int32_t s0, int32_t s1, int32_t s2, int32_t s3) {
    __m128i v0 = _mm_set1_epi32(s0), v1 = _mm_set1_epi32(s1), v2 = _mm_set1_epi32(s2), v3 = _mm_set1_epi32(s3);
    __m256i lo = _mm256_inserti128_si256(_mm256_castsi128_si256(v0), v1, 1);
    __m256i hi = _mm256_inserti128_si256(_mm256_castsi128_si256(v2), v3, 1);
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

static void q4e_vnni_q8_0(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                          float *out, int ldo, int nb, int i0, int i1) {
    const __m512i c80 = _mm512_set1_epi8((char)0x80);
    const __m512i z512 = _mm512_setzero_si512();
    const int ng = k >> 5;
    const int np = ng >> 1;

    for (int b = 0; b < nb; b += Q4E_VNNI_BN) {
        int bn = nb - b < Q4E_VNNI_BN ? nb - b : Q4E_VNNI_BN;
        const Q4eQxCache *C = q4e_vnni_get_qx(x + (size_t)b * ldx, ldx, k, bn);
        if (bn == 1) {
            const int8_t *qx0 = C->qx[0];
            const float *sx0 = C->sx[0];
            const int32_t *s32 = C->sumx32[0];
            for (int i = i0; i < i1; i++) {
                const uint8_t *row = wb + (size_t)i * rb;
                __m512 acc = _mm512_setzero_ps();
                float bias = 0.0f;
                for (int p = 0; p < np; p++) {
                    const uint8_t *b0 = row + (size_t)(2 * p) * Q8_0_BLOCK;
                    const uint8_t *b1 = b0 + Q8_0_BLOCK;
                    float f0 = inkk_f16(kq_u16(b0)) * sx0[2 * p];
                    float f1 = inkk_f16(kq_u16(b1)) * sx0[2 * p + 1];
                    __m256i w0 = _mm256_loadu_si256((const __m256i *)(b0 + 2));
                    __m256i w1 = _mm256_loadu_si256((const __m256i *)(b1 + 2));
                    __m512i wu = _mm512_xor_si512(_mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1), c80);
                    __m512i xv = _mm512_loadu_si512((const void *)(qx0 + (size_t)p * 64));
                    __m512i dp = _mm512_dpbusd_epi32(z512, wu, xv);
                    __m512 ds = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(f0)), _mm256_set1_ps(f1), 1);
                    acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), ds, acc);
                    bias += f0 * (float)s32[2 * p] + f1 * (float)s32[2 * p + 1];
                }
                if (ng & 1) {
                    int g = ng - 1;
                    const uint8_t *b0 = row + (size_t)g * Q8_0_BLOCK;
                    float f0 = inkk_f16(kq_u16(b0)) * sx0[g];
                    __m256i wu = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(b0 + 2)), _mm256_set1_epi8((char)0x80));
                    __m256i xv = _mm256_loadu_si256((const __m256i *)(qx0 + (size_t)g * 32));
                    __m256i dp = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu, xv);
                    __m512 dp5 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_cvtepi32_ps(dp)), _mm256_setzero_ps(), 1);
                    acc = _mm512_fmadd_ps(dp5, _mm512_set1_ps(f0), acc);
                    bias += f0 * (float)s32[g];
                }
                out[(size_t)b * ldo + i] = _mm512_reduce_add_ps(acc) - 128.0f * bias;
            }
        } else {
            for (int i = i0; i < i1; i++) {
                const uint8_t *row = wb + (size_t)i * rb;
                __m512 acc[Q4E_VNNI_BN];
                float bias[Q4E_VNNI_BN];
                for (int t = 0; t < bn; t++) { acc[t] = _mm512_setzero_ps(); bias[t] = 0.0f; }
                for (int p = 0; p < np; p++) {
                    const uint8_t *b0 = row + (size_t)(2 * p) * Q8_0_BLOCK;
                    const uint8_t *b1 = b0 + Q8_0_BLOCK;
                    float d0 = inkk_f16(kq_u16(b0));
                    float d1 = inkk_f16(kq_u16(b1));
                    __m256i w0 = _mm256_loadu_si256((const __m256i *)(b0 + 2));
                    __m256i w1 = _mm256_loadu_si256((const __m256i *)(b1 + 2));
                    __m512i wu = _mm512_xor_si512(_mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1), c80);
                    for (int t = 0; t < bn; t++) {
                        float f0 = d0 * C->sx[t][2 * p];
                        float f1 = d1 * C->sx[t][2 * p + 1];
                        __m512i xv = _mm512_loadu_si512((const void *)(C->qx[t] + (size_t)p * 64));
                        __m512i dp = _mm512_dpbusd_epi32(z512, wu, xv);
                        __m512 ds = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(f0)), _mm256_set1_ps(f1), 1);
                        acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), ds, acc[t]);
                        bias[t] += f0 * (float)C->sumx32[t][2 * p] + f1 * (float)C->sumx32[t][2 * p + 1];
                    }
                }
                if (ng & 1) {
                    int g = ng - 1;
                    const uint8_t *b0 = row + (size_t)g * Q8_0_BLOCK;
                    float d0 = inkk_f16(kq_u16(b0));
                    __m256i wu = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(b0 + 2)), _mm256_set1_epi8((char)0x80));
                    for (int t = 0; t < bn; t++) {
                        float f0 = d0 * C->sx[t][g];
                        __m256i xv = _mm256_loadu_si256((const __m256i *)(C->qx[t] + (size_t)g * 32));
                        __m256i dp = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu, xv);
                        __m512 dp5 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_cvtepi32_ps(dp)), _mm256_setzero_ps(), 1);
                        acc[t] = _mm512_fmadd_ps(dp5, _mm512_set1_ps(f0), acc[t]);
                        bias[t] += f0 * (float)C->sumx32[t][g];
                    }
                }
                for (int t = 0; t < bn; t++)
                    out[(size_t)(b + t) * ldo + i] = _mm512_reduce_add_ps(acc[t]) - 128.0f * bias[t];
            }
        }
    }
}

static inline __m512 q4e_vnni_bcast4x4(float f0, float f1, float f2, float f3) {
    __m128 v0 = _mm_set1_ps(f0), v1 = _mm_set1_ps(f1), v2 = _mm_set1_ps(f2), v3 = _mm_set1_ps(f3);
    __m256 lo = _mm256_insertf128_ps(_mm256_castps128_ps256(v0), v1, 1);
    __m256 hi = _mm256_insertf128_ps(_mm256_castps128_ps256(v2), v3, 1);
    return _mm512_insertf32x8(_mm512_castps256_ps512(lo), hi, 1);
}

static void q4e_vnni_q6_k(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                          float *out, int ldo, int nb, int i0, int i1) {
    const __m512i m0f = _mm512_set1_epi8(0x0f);
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i m30 = _mm256_set1_epi8(0x30);
    const __m512i z512 = _mm512_setzero_si512();
    const int nsb = k / QK_K;

    for (int b = 0; b < nb; b += Q4E_VNNI_BN) {
        int bn = nb - b < Q4E_VNNI_BN ? nb - b : Q4E_VNNI_BN;
        const Q4eQxCache *C = q4e_vnni_get_qx256(x + (size_t)b * ldx, ldx, k, bn);
        for (int i = i0; i < i1; i++) {
            const uint8_t *row = wb + (size_t)i * rb;
            __m512 acc[Q4E_VNNI_BN];
            float bias[Q4E_VNNI_BN];
            for (int t = 0; t < bn; t++) { acc[t] = _mm512_setzero_ps(); bias[t] = 0.0f; }
            for (int s = 0; s < nsb; s++) {
                const uint8_t *sb = row + (size_t)s * Q6_K_BLOCK;
                float d = inkk_f16(kq_u16(sb + 208));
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
                    __m512i sv0 = q4e_vnni_bcast4x4_i32(c0, c1, c2, c3);
                    __m512i sv1 = q4e_vnni_bcast4x4_i32(c4, c5, c6, c7);
                    int xoff = s * 256 + n * 128;
                    int soff = s * 16 + n * 8;
                    for (int t = 0; t < bn; t++) {
                        const int8_t *xt = C->qx[t] + xoff;
                        const int32_t *st16 = C->sumx16[t] + soff;
                        __m512i dp0 = _mm512_dpbusd_epi32(z512, q01, _mm512_loadu_si512((const void *)xt));
                        __m512i dp1 = _mm512_dpbusd_epi32(z512, q23, _mm512_loadu_si512((const void *)(xt + 64)));
                        iacc[t] = _mm512_add_epi32(iacc[t], _mm512_add_epi32(_mm512_mullo_epi32(dp0, sv0), _mm512_mullo_epi32(dp1, sv1)));
                        ibias[t] += c0 * st16[0] + c1 * st16[1] + c2 * st16[2] + c3 * st16[3]
                                  + c4 * st16[4] + c5 * st16[5] + c6 * st16[6] + c7 * st16[7];
                    }
                }
                for (int t = 0; t < bn; t++) {
                    float ds = d * C->sx[t][s];
                    acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iacc[t]), _mm512_set1_ps(ds), acc[t]);
                    bias[t] += ds * (float)ibias[t];
                }
            }
            for (int t = 0; t < bn; t++)
                out[(size_t)(b + t) * ldo + i] = _mm512_reduce_add_ps(acc[t]) - 32.0f * bias[t];
        }
    }
}

static void q4e_vnni_q5_k(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                          float *out, int ldo, int nb, int i0, int i1) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256i z256 = _mm256_setzero_si256();
    const __m256i b16 = _mm256_set1_epi8(16);
    const __m512i z512 = _mm512_setzero_si512();
    const int nsb = k / QK_K;

    for (int b = 0; b < nb; b += Q4E_VNNI_BN) {
        int bn = nb - b < Q4E_VNNI_BN ? nb - b : Q4E_VNNI_BN;
        const Q4eQxCache *C = q4e_vnni_get_qx256(x + (size_t)b * ldx, ldx, k, bn);
        for (int i = i0; i < i1; i++) {
            const uint8_t *row = wb + (size_t)i * rb;
            __m512 acc[Q4E_VNNI_BN];
            float mbias[Q4E_VNNI_BN];
            for (int t = 0; t < bn; t++) { acc[t] = _mm512_setzero_ps(); mbias[t] = 0.0f; }
            for (int s = 0; s < nsb; s++) {
                const uint8_t *sb = row + (size_t)s * Q5_K_BLOCK;
                float d = inkk_f16(kq_u16(sb));
                float dmin = inkk_f16(kq_u16(sb + 2));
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
                    __m256i h0 = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, _mm256_set1_epi8((char)(1u << (2 * pair)))), z256), b16);
                    __m256i h1 = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, _mm256_set1_epi8((char)(1u << (2 * pair + 1)))), z256), b16);
                    __m256i q0 = _mm256_or_si256(_mm256_and_si256(qs, m0f), h0);
                    __m256i q1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qs, 4), m0f), h1);
                    __m512i q64 = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
                    int g0 = s * 8 + 2 * pair;
                    for (int t = 0; t < bn; t++) {
                        __m512i xv = _mm512_loadu_si512((const void *)(C->qx[t] + (size_t)g0 * 32));
                        __m512i dp = _mm512_dpbusd_epi32(z512, q64, xv);
                        iacc[t] = _mm512_add_epi32(iacc[t], _mm512_mullo_epi32(dp, sv));
                        imin[t] += m0 * C->sumx32[t][g0] + m1 * C->sumx32[t][g0 + 1];
                    }
                }
                for (int t = 0; t < bn; t++) {
                    float sxs = C->sx[t][s];
                    acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iacc[t]), _mm512_set1_ps(d * sxs), acc[t]);
                    mbias[t] += (dmin * sxs) * (float)imin[t];
                }
            }
            for (int t = 0; t < bn; t++)
                out[(size_t)(b + t) * ldo + i] = _mm512_reduce_add_ps(acc[t]) - mbias[t];
        }
    }
}

static void q4e_vnni_q4_k(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                          float *out, int ldo, int nb, int i0, int i1) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m512i z512 = _mm512_setzero_si512();
    const int nsb = k / QK_K;

    for (int b = 0; b < nb; b += Q4E_VNNI_BN) {
        int bn = nb - b < Q4E_VNNI_BN ? nb - b : Q4E_VNNI_BN;
        const Q4eQxCache *C = q4e_vnni_get_qx256(x + (size_t)b * ldx, ldx, k, bn);
        for (int i = i0; i < i1; i++) {
            const uint8_t *row = wb + (size_t)i * rb;
            __m512 acc[Q4E_VNNI_BN];
            float mbias[Q4E_VNNI_BN];
            for (int t = 0; t < bn; t++) { acc[t] = _mm512_setzero_ps(); mbias[t] = 0.0f; }
            for (int s = 0; s < nsb; s++) {
                const uint8_t *sb = row + (size_t)s * Q4_K_BLOCK;
                float d = inkk_f16(kq_u16(sb));
                float dmin = inkk_f16(kq_u16(sb + 2));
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
                        __m512i xv = _mm512_loadu_si512((const void *)(C->qx[t] + (size_t)g0 * 32));
                        __m512i dp = _mm512_dpbusd_epi32(z512, q64, xv);
                        iacc[t] = _mm512_add_epi32(iacc[t], _mm512_mullo_epi32(dp, sv));
                        imin[t] += m0 * C->sumx32[t][g0] + m1 * C->sumx32[t][g0 + 1];
                    }
                }
                for (int t = 0; t < bn; t++) {
                    float sxs = C->sx[t][s];
                    acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iacc[t]), _mm512_set1_ps(d * sxs), acc[t]);
                    mbias[t] += (dmin * sxs) * (float)imin[t];
                }
            }
            for (int t = 0; t < bn; t++)
                out[(size_t)(b + t) * ldo + i] = _mm512_reduce_add_ps(acc[t]) - mbias[t];
        }
    }
}

static void q4e_vnni_iq4_xs(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                            float *out, int ldo, int nb, int i0, int i1) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m512i z512 = _mm512_setzero_si512();
    const __m128i lut128 = _mm_xor_si128(_mm_loadu_si128((const __m128i *)kvalues_iq4nl), _mm_set1_epi8((char)0x80));
    const __m512i lut = _mm512_broadcast_i32x4(lut128);
    const int nsb = k / QK_K;

    for (int b = 0; b < nb; b += Q4E_VNNI_BN) {
        int bn = nb - b < Q4E_VNNI_BN ? nb - b : Q4E_VNNI_BN;
        const Q4eQxCache *C = q4e_vnni_get_qx256(x + (size_t)b * ldx, ldx, k, bn);
        for (int i = i0; i < i1; i++) {
            const uint8_t *row = wb + (size_t)i * rb;
            __m512 acc[Q4E_VNNI_BN];
            float bias[Q4E_VNNI_BN];
            for (int t = 0; t < bn; t++) { acc[t] = _mm512_setzero_ps(); bias[t] = 0.0f; }
            for (int s = 0; s < nsb; s++) {
                const uint8_t *sb = row + (size_t)s * 136;
                float d = inkk_f16(kq_u16(sb));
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
                    __m256i lo = _mm256_and_si256(raw, m0f);
                    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f);
                    __m256i v0 = _mm256_permute2x128_si256(lo, hi, 0x20);
                    __m256i v1 = _mm256_permute2x128_si256(lo, hi, 0x31);
                    __m512i wu = _mm512_shuffle_epi8(lut, _mm512_inserti64x4(_mm512_castsi256_si512(v0), v1, 1));
                    int g0 = s * 8 + ib0;
                    for (int t = 0; t < bn; t++) {
                        __m512i xv = _mm512_loadu_si512((const void *)(C->qx[t] + (size_t)g0 * 32));
                        __m512i dp = _mm512_dpbusd_epi32(z512, wu, xv);
                        iacc[t] = _mm512_add_epi32(iacc[t], _mm512_mullo_epi32(dp, sv));
                        ibias[t] += ls0 * C->sumx32[t][g0] + ls1 * C->sumx32[t][g0 + 1];
                    }
                }
                for (int t = 0; t < bn; t++) {
                    float ds = d * C->sx[t][s];
                    acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iacc[t]), _mm512_set1_ps(ds), acc[t]);
                    bias[t] += ds * (float)ibias[t];
                }
            }
            for (int t = 0; t < bn; t++)
                out[(size_t)(b + t) * ldo + i] = _mm512_reduce_add_ps(acc[t]) - 128.0f * bias[t];
        }
    }
}

static void q4e_vnni_iq4_nl(const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                            float *out, int ldo, int nb, int i0, int i1) {
    const __m128i m0f = _mm_set1_epi8(0x0f);
    const __m512i z512 = _mm512_setzero_si512();
    const __m128i lut128 = _mm_xor_si128(_mm_loadu_si128((const __m128i *)kvalues_iq4nl), _mm_set1_epi8((char)0x80));
    const __m512i lut = _mm512_broadcast_i32x4(lut128);
    const int ng = k >> 5;
    const int np = ng >> 1;

    for (int b = 0; b < nb; b += Q4E_VNNI_BN) {
        int bn = nb - b < Q4E_VNNI_BN ? nb - b : Q4E_VNNI_BN;
        const Q4eQxCache *C = q4e_vnni_get_qx(x + (size_t)b * ldx, ldx, k, bn);
        for (int i = i0; i < i1; i++) {
            const uint8_t *row = wb + (size_t)i * rb;
            __m512 acc[Q4E_VNNI_BN];
            float bias[Q4E_VNNI_BN];
            for (int t = 0; t < bn; t++) { acc[t] = _mm512_setzero_ps(); bias[t] = 0.0f; }
            for (int p = 0; p < np; p++) {
                const uint8_t *b0 = row + (size_t)(2 * p) * 18;
                const uint8_t *b1 = b0 + 18;
                float d0 = inkk_f16(kq_u16(b0));
                float d1 = inkk_f16(kq_u16(b1));
                __m128i r0 = _mm_loadu_si128((const __m128i *)(b0 + 2));
                __m128i r1 = _mm_loadu_si128((const __m128i *)(b1 + 2));
                __m256i v0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(r0, m0f)),
                                                     _mm_and_si128(_mm_srli_epi16(r0, 4), m0f), 1);
                __m256i v1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(r1, m0f)),
                                                     _mm_and_si128(_mm_srli_epi16(r1, 4), m0f), 1);
                __m512i wu = _mm512_shuffle_epi8(lut, _mm512_inserti64x4(_mm512_castsi256_si512(v0), v1, 1));
                for (int t = 0; t < bn; t++) {
                    float f0 = d0 * C->sx[t][2 * p];
                    float f1 = d1 * C->sx[t][2 * p + 1];
                    __m512i xv = _mm512_loadu_si512((const void *)(C->qx[t] + (size_t)p * 64));
                    __m512i dp = _mm512_dpbusd_epi32(z512, wu, xv);
                    __m512 ds = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(f0)), _mm256_set1_ps(f1), 1);
                    acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), ds, acc[t]);
                    bias[t] += f0 * (float)C->sumx32[t][2 * p] + f1 * (float)C->sumx32[t][2 * p + 1];
                }
            }
            if (ng & 1) {
                int g = ng - 1;
                const uint8_t *b0 = row + (size_t)g * 18;
                float d0 = inkk_f16(kq_u16(b0));
                __m128i r0 = _mm_loadu_si128((const __m128i *)(b0 + 2));
                __m256i v0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(r0, m0f)),
                                                     _mm_and_si128(_mm_srli_epi16(r0, 4), m0f), 1);
                __m256i wu = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(lut128), v0);
                for (int t = 0; t < bn; t++) {
                    float f0 = d0 * C->sx[t][g];
                    __m256i xv = _mm256_loadu_si256((const __m256i *)(C->qx[t] + (size_t)g * 32));
                    __m256i dp = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu, xv);
                    __m512 dp5 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_cvtepi32_ps(dp)), _mm256_setzero_ps(), 1);
                    acc[t] = _mm512_fmadd_ps(dp5, _mm512_set1_ps(f0), acc[t]);
                    bias[t] += f0 * (float)C->sumx32[t][g];
                }
            }
            for (int t = 0; t < bn; t++)
                out[(size_t)(b + t) * ldo + i] = _mm512_reduce_add_ps(acc[t]) - 128.0f * bias[t];
        }
    }
}
#else
#define Q4E_QINV() ((void)0)
#endif

static inline void q4e_mat_raw(int type, const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                               float *out, int ldo, int nb, int i0, int i1, float *tmp) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512VL__) && !defined(GWENEDEG_GENERIC)
    if (q4e_vnni_enabled() && k <= Q4E_VNNI_MAXK) {
        if (type == GGML_Q8_0 && (k & 31) == 0) {
            q4e_vnni_q8_0(wb, rb, k, x, ldx, out, ldo, nb, i0, i1);
            return;
        }
        if (type == GGML_Q6_K && (k & 255) == 0) {
            q4e_vnni_q6_k(wb, rb, k, x, ldx, out, ldo, nb, i0, i1);
            return;
        }
        if (type == GGML_Q5_K && (k & 255) == 0) {
            q4e_vnni_q5_k(wb, rb, k, x, ldx, out, ldo, nb, i0, i1);
            return;
        }
        if (type == GGML_Q4_K && (k & 255) == 0) {
            q4e_vnni_q4_k(wb, rb, k, x, ldx, out, ldo, nb, i0, i1);
            return;
        }
        if (type == GGML_IQ4_XS && (k & 255) == 0) {
            q4e_vnni_iq4_xs(wb, rb, k, x, ldx, out, ldo, nb, i0, i1);
            return;
        }
        if (type == GGML_IQ4_NL && (k & 31) == 0) {
            q4e_vnni_iq4_nl(wb, rb, k, x, ldx, out, ldo, nb, i0, i1);
            return;
        }
    }
#endif
    if (type == GGML_Q5_0 || type == GGML_Q5_1) {
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__) && !defined(GWENEDEG_GENERIC)
        q4e_gemv_q5(type == GGML_Q5_1, wb, rb, k, x, ldx, out, ldo, nb, i0, i1);
#else
        for (int i = i0; i < i1; i++) {
            q4e_dq_row(type, wb + (size_t)i * rb, k, tmp);
            for (int t = 0; t < nb; t++)
                out[(size_t)t * ldo + i] = rq_dot16(tmp, x + (size_t)t * ldx, k);
        }
#endif
        return;
    }
    ink_gemv_exact(type, wb, rb, k, x, ldx, out, ldo, nb, i0, i1, tmp);
}

static inline void q4e_mat(const QuantizedTensor *w, int k, const float *x, int ldx, float *out, int ldo,
                           int nb, int i0, int i1, float *tmp) {
    q4e_mat_raw(w->type, w->b, q4e_row_bytes(w->type, k), k, x, ldx, out, ldo, nb, i0, i1, tmp);
}

static int q4e_cmp_int(const void *a, const void *b) {
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

// Compute QSA top-K_p block indices for one token at position pos (called when n_full_pools > max_pools)
static void q4e_qsa_topk(const float *q_idx, int n_idx_h, int idx_dim, const float *pool_k,
                         int n_full_pools, int k_top, float *sc_buf, int *out_sel) {
    const float inv_sq = 1.0f / sqrtf((float)idx_dim);
    for (int b = 0; b < n_full_pools; b++) {
        const float *pk = pool_k + (size_t)b * idx_dim;
        float tot = 0.0f;
        for (int h = 0; h < n_idx_h; h++) {
            float d = rq_dot16(q_idx + (size_t)h * idx_dim, pk, idx_dim);
            if (d > 0.0f) tot += d;
        }
        sc_buf[b] = tot * inv_sq;
    }
    // simple O(n * k) or partial selection; k_top <= 512, n_full_pools <= 65536
    // maintain a min-heap of size k_top (value, index)
    int heap_n = 0;
    for (int b = 0; b < n_full_pools; b++) {
        float v = sc_buf[b];
        if (heap_n < k_top) {
            int i = heap_n++;
            out_sel[i] = b;
            while (i > 0) {
                int par = (i - 1) >> 1;
                if (sc_buf[out_sel[par]] <= v) break;
                int t = out_sel[par]; out_sel[par] = out_sel[i]; out_sel[i] = t;
                i = par;
            }
        } else if (v > sc_buf[out_sel[0]]) {
            out_sel[0] = b;
            int i = 0;
            for (;;) {
                int l = 2 * i + 1, r = l + 1, sm = i;
                if (l < k_top && sc_buf[out_sel[l]] < sc_buf[out_sel[sm]]) sm = l;
                if (r < k_top && sc_buf[out_sel[r]] < sc_buf[out_sel[sm]]) sm = r;
                if (sm == i) break;
                int t = out_sel[i]; out_sel[i] = out_sel[sm]; out_sel[sm] = t;
                i = sm;
            }
        }
    }
    qsort(out_sel, (size_t)k_top, sizeof(int), q4e_cmp_int);
}

// Decode one ATT_P block of KV cache (any kvt: f32, f16, bf16, q8, q4, dot) into kf/vf
static void q4e_kv_block(const RqSeq *s, int hd, int nkv, uint64_t loff, int g, int blk, int npos,
                         float *kf, float *vf, const float **out_k, const float **out_v) {
    if (s->kvt == KV_F32) {
        size_t o = kv_tile(blk * ATT_P, g, nkv, hd);
        *out_k = (const float *)s->key_cache + loff + o;
        *out_v = (const float *)s->value_cache + loff + o;
        return;
    }
    int ntl = (npos + ATT_T - 1) / ATT_T;
    size_t o0 = kv_tile(0, g, nkv, hd);
    size_t bsk = (size_t)nkv * (ATT_P / ATT_T) * kv_tile_bytes(s->kvt, hd, 0);
    size_t bsv = (size_t)nkv * (ATT_P / ATT_T) * kv_tile_bytes(s->kvt, hd, 1);
    size_t o = o0 + kv_tile(blk * ATT_P, 0, 1, hd);
    if (kv_quant(s->kvt)) {
        kvq_block_f32(s->kvt, kf, vf,
                      (const uint8_t *)s->key_cache + seq_kvb(s, loff + o0, 0) + (size_t)blk * bsk,
                      (const uint8_t *)s->value_cache + seq_kvb(s, loff + o0, 1) + (size_t)blk * bsv, ntl, hd);
    } else if (s->att & KV_DOT) {
        kv_block_dot(s->kvt, kf, vf,
                     (const uint16_t *)((const char *)s->key_cache + seq_kvb(s, loff + o, 0)),
                     (const uint16_t *)((const char *)s->value_cache + seq_kvb(s, loff + o, 1)), ntl, hd);
    } else {
        kv_block_f32(s->kvt, kf, vf,
                     (const uint16_t *)((const char *)s->key_cache + seq_kvb(s, loff + o, 0)),
                     (const uint16_t *)((const char *)s->value_cache + seq_kvb(s, loff + o, 1)), ntl, hd);
    }
    *out_k = kf;
    *out_v = vf;
}

static inline float q4e_f32_dot(const float *a, const float *b, int n) {
    int n16 = n & ~15;
    float s = n16 ? rq_dot16(a, b, n16) : 0.0f;
    for (int i = n16; i < n; i++) s += a[i] * b[i];
    return s;
}

static inline void q4e_lora_proj_a(const Q4eLora *lr, const float *x, int x_stride,
                                   float *h, int nb, int lo, int hi) {
    const int r = lr->rank, in_dim = lr->in_dim;
    (void)nb;
    for (int it = lo; it < hi; it++) {
        int b = it / r, j = it % r;
        h[(size_t)b * r + j] = q4e_f32_dot(lr->a + (size_t)j * in_dim, x + (size_t)b * x_stride, in_dim);
    }
}

static inline void q4e_lora_add_b(const Q4eLora *lr, const float *h, float *out, int out_stride,
                                  int nb, int i0, int i1) {
    const int r = lr->rank;
    for (int b = 0; b < nb; b++) {
        const float *hb = h + (size_t)b * r;
        float *ob = out + (size_t)b * out_stride;
        for (int i = i0; i < i1; i++)
            ob[i] += q4e_f32_dot(lr->b + (size_t)i * r, hb, r);
    }
}

static int q4e_pass(RqCtx *c, RqSeq *s, const int *tokens, int nb, float *logits, float *hidden,
                    const float *h_in, int last, int tid, int nt) {
    (void)nt;
    const RqModel *m = c->m;
    const Config *p = &m->config;
    const Hybrid *hy = &m->hy;
    const Q4eModel *q = m->q4e;
    Q4eScratch *Sc = c->q4e;
    RqSync *S = &c->sync;

    const int D = p->dim, H = p->n_heads, KV = p->n_kv_heads, hd = p->head_dim, rd = m->rope_dim;
    const int hc = q->hc, hc_dim = hc * D, hc_lr = q->hc_lr;
    const float inv_hc = 1.0f / (float)hc;
    const int pos0 = s->len;
    const size_t ck_ple_off = (size_t)m->n_ssm * m->ssm_layer;
    const size_t ck_raw_off = ck_ple_off + q4e_ple_conv_floats(m);
    int k_ = 0;

    float *tmp = Sc->thr_tmp + (size_t)(tid < Sc->nthr ? tid : 0) * Sc->tmp_stride;
    float *kvf = Sc->thr_kv + (size_t)(tid < Sc->nthr ? tid : 0) * 2 * ATT_P * hd;

    // ------------------------------------------------------------------ 0. Embedding + PLE n-gram lookup (or MTP input)
    Q4E_QINV();
    int dbg = (tid == 0 && getenv("GWENEDEG_Q4E_DBG") != NULL);
    if (q->is_mtp_view) {
        // Phase 0a: enorm(tok_embd) -> Sc->cur[b], hnorm(h_in) -> Sc->xn[b]
        PH_BEGIN(nb, 1)
        for (int b = lo; b < hi; b++) {
            size_t erb = q4e_row_bytes(q->embd.type, D);
            q4e_dq_row(q->embd.type, q->embd.b + (size_t)tokens[b] * erb, D, tmp);
            ink_rms_w(Sc->cur + (size_t)b * D, tmp, q->mtp_enorm, D);
            const float *hb = h_in ? h_in + (size_t)b * hc_dim : NULL;
            for (int st = 0; st < hc; st++) {
                float *dst = Sc->xn + (size_t)b * hc_dim + (size_t)st * D;
                if (hb) ink_rms_w(dst, hb + (size_t)st * D, q->mtp_hnorm + (size_t)st * D, D);
                else memset(dst, 0, (size_t)D * sizeof(float));
            }
        }
        PH_END_NOEPI
        // Phase 0b: res_hc[b, st] = eh_proj @ [e_norm[b] ; h_norm[b, st]]
        const int n_blks = (D + 31) / 32;
        PH_BEGIN(nb * hc * n_blks, 1)
        for (int it = lo; it < hi; it++) {
            int b = it / (hc * n_blks);
            int rem = it % (hc * n_blks);
            int st = rem / n_blks;
            int blk = rem % n_blks;
            int i0 = blk * 32, i1 = i0 + 32; if (i1 > D) i1 = D;
            float cat[5120];
            memcpy(cat, Sc->cur + (size_t)b * D, (size_t)D * sizeof(float));
            memcpy(cat + D, Sc->xn + (size_t)b * hc_dim + (size_t)st * D, (size_t)D * sizeof(float));
            Q4E_QINV();
            q4e_mat(&q->mtp_eh_proj, 2 * D, cat, 2 * D, Sc->res_hc + (size_t)b * hc_dim + (size_t)st * D, D, 1, i0, i1, tmp);
        }
        PH_END_NOEPI
    } else {
        PH_BEGIN(nb, 1)
        for (int b = lo; b < hi; b++) {
            size_t erb = q4e_row_bytes(q->embd.type, D);
            q4e_dq_row(q->embd.type, q->embd.b + (size_t)tokens[b] * erb, D, tmp);
            float *rh = Sc->res_hc + (size_t)b * hc_dim;
            for (int st = 0; st < hc; st++)
                memcpy(rh + (size_t)st * D, tmp, (size_t)D * sizeof(float));

            if (q->ple_on) {
                int ctx_tok[Q4E_MAX_PLE_NGRAM];
                ctx_tok[0] = tokens[b];
                int cut = 0;
                for (int s_off = 1; s_off < q->ple_ngram; s_off++) {
                    int pidx = pos0 + b - s_off;
                    int tk = (cut || pidx < 0) ? -1 : (pidx < pos0 ? s->tokens[pidx] : tokens[pidx - pos0]);
                    if (tk < 0 || tk == q->ple_eos) cut = 1;
                    ctx_tok[s_off] = cut ? q->ple_eos : tk;
                }
                size_t prb = q4e_row_bytes(q->ple_embd.type, q->ple_head_dim);
                float *pe = Sc->ple_emb + (size_t)b * q->ple_dim;
                for (int ng = 2; ng <= q->ple_ngram; ng++) {
                    uint64_t mixed = (uint64_t)ctx_tok[0] * q->ple_mult[0];
                    for (int j = 1; j < ng; j++)
                        mixed ^= (uint64_t)ctx_tok[j] * q->ple_mult[j];
                    int base = (ng - 2) * q->ple_heads_per_ngram;
                    for (int g = 0; g < q->ple_heads_per_ngram; g++) {
                        int hi_ = base + g;
                        uint32_t row = (uint32_t)(mixed % q->ple_vocab[hi_]) + q->ple_off[hi_];
                        float *dst = pe + (size_t)hi_ * q->ple_head_dim;
                        q4e_dq_row(q->ple_embd.type, q->ple_embd.b + (size_t)row * prb, q->ple_head_dim, dst);
                        if (q->ple_scale != 1.0f) {
                            for (int i = 0; i < q->ple_head_dim; i++) dst[i] *= q->ple_scale;
                        }
                    }
                }
            }
        }
        PH_END_NOEPI
    }
    if (dbg) {
        float s0 = 0, s1 = 0; int nan0 = 0;
        for (int i = 0; i < D; i++) { float v = Sc->res_hc[i]; if (v != v) nan0++; else s0 += v * v; }
        for (int i = 0; i < q->ple_dim; i++) { float v = Sc->ple_emb[i]; if (v != v) nan0++; else s1 += v * v; }
        fprintf(stderr, "[q4e_dbg] emb rms=%.4f ple rms=%.4f nan=%d\n", sqrtf(s0/D), sqrtf(s1/q->ple_dim), nan0);
    }

    // ------------------------------------------------------------------ 1. Layers (with optional loop passes)
    const Q4eLoop *lp = (q->loop && q->loop->T > 1) ? q->loop : NULL;
    const int n_apps = m->app ? m->n_apps : p->n_layers;
    for (int a_idx = 0; a_idx < n_apps; a_idx++) {
        const int l = m->app ? m->app[a_idx].phys : a_idx;
        const int pass = m->app ? m->app[a_idx].pass : 0;
        const int ai_slot = m->app ? m->app[a_idx].kv : m->kv_layer[l];
        const int li_slot = m->app ? m->app[a_idx].lin : m->lin_layer[l];
        const Q4eLayer *L = &q->layer[l];
        const Q4eLayerLora *lora = NULL;

        if (lp) {
            const int cs = lp->core_start, ce = lp->core_end, core_len = ce - cs;
            if (l == cs && pass == 0) {
                PH_BEGIN(nb, 1)
                for (int b = lo; b < hi; b++)
                    memcpy(Sc->lp_anchor + (size_t)b * hc_dim, Sc->res_hc + (size_t)b * hc_dim,
                           (size_t)hc_dim * sizeof(float));
                PH_END_NOEPI
            } else if (l == cs && pass >= 1) {
                const Q4eWorkEntry *we = &lp->entry[pass - 1];
                // Save m_prev = res_hc, compute ns = norm_s(m_prev), na = norm_a(anchor),
                // and initial res_hc = anchor + gs_eff * (ns * rms_per_stream(anchor) - anchor)
                PH_BEGIN(nb * hc, 1)
                for (int it = lo; it < hi; it++) {
                    int b = it / hc, st = it % hc;
                    const float *rh = Sc->res_hc + (size_t)b * hc_dim + (size_t)st * D;
                    float *mp = Sc->lp_mprev + (size_t)b * hc_dim + (size_t)st * D;
                    memcpy(mp, rh, (size_t)D * sizeof(float));
                    const float *af = Sc->lp_anchor + (size_t)b * hc_dim + (size_t)st * D;
                    float *ns = Sc->lp_cat + (size_t)b * 2 * hc_dim + (size_t)st * D;
                    float *na = Sc->lp_cat + (size_t)b * 2 * hc_dim + hc_dim + (size_t)st * D;
                    ink_rms_w(ns, mp, we->norm_s + (size_t)st * D, D);
                    ink_rms_w(na, af, we->norm_a + (size_t)st * D, D);
                    float ss = 0.0f;
                    for (int i = 0; i < D; i++) ss += af[i] * af[i];
                    float rms_a = sqrtf(ss / (float)D + 1e-6f);
                    const float *gs = we->gs_eff + (size_t)st * D;
                    float *out = Sc->res_hc + (size_t)b * hc_dim + (size_t)st * D;
                    for (int i = 0; i < D; i++)
                        out[i] = af[i] + gs[i] * (ns[i] * rms_a - af[i]);
                }
                PH_END_NOEPI

                PH_BEGIN(nb * we->rank, 1)
                for (int it = lo; it < hi; it++) {
                    int b = it / we->rank, r = it % we->rank;
                    Sc->lp_mid[(size_t)b * we->rank + r] =
                        q4e_f32_dot(we->entry_a + (size_t)r * 2 * hc_dim,
                                    Sc->lp_cat + (size_t)b * 2 * hc_dim, 2 * hc_dim);
                }
                PH_END_NOEPI

                PH_BEGIN((hc_dim + 15) / 16, 1)
                int i0 = lo * 16, i1 = hi * 16; if (i1 > hc_dim) i1 = hc_dim;
                for (int b = 0; b < nb; b++) {
                    const float *mid = Sc->lp_mid + (size_t)b * we->rank;
                    float *out = Sc->res_hc + (size_t)b * hc_dim;
                    for (int i = i0; i < i1; i++) {
                        float delta = q4e_f32_dot(we->entry_b + (size_t)i * we->rank, mid, we->rank);
                        out[i] += we->gm_eff[i] * delta;
                    }
                }
                PH_END_NOEPI
            }

            if (pass >= 1) {
                const int step_i = l - cs;
                const Q4eCrossMixer *mx = &lp->mixer[(pass - 1) * core_len + step_i];
                PH_BEGIN(nb * hc, 1)
                for (int it = lo; it < hi; it++) {
                    int b = it / hc, st = it % hc;
                    ink_rms_w(Sc->lp_cat + (size_t)b * hc_dim + (size_t)st * D,
                              Sc->lp_mprev + (size_t)b * hc_dim + (size_t)st * D,
                              mx->norm + (size_t)st * D, D);
                }
                PH_END_NOEPI

                PH_BEGIN(nb * mx->rank, 1)
                for (int it = lo; it < hi; it++) {
                    int b = it / mx->rank, r = it % mx->rank;
                    Sc->lp_mid[(size_t)b * mx->rank + r] =
                        q4e_f32_dot(mx->mix_a + (size_t)r * hc_dim,
                                    Sc->lp_cat + (size_t)b * hc_dim, hc_dim);
                }
                PH_END_NOEPI

                PH_BEGIN((hc_dim + 15) / 16, 1)
                int i0 = lo * 16, i1 = hi * 16; if (i1 > hc_dim) i1 = hc_dim;
                for (int b = 0; b < nb; b++) {
                    const float *mid = Sc->lp_mid + (size_t)b * mx->rank;
                    float *out = Sc->res_hc + (size_t)b * hc_dim;
                    for (int i = i0; i < i1; i++) {
                        float delta = q4e_f32_dot(mx->mix_b + (size_t)i * mx->rank, mid, mx->rank);
                        float xf = out[i];
                        out[i] = xf + mx->dk_eff[i] * xf + mx->g_eff[i] * delta;
                    }
                }
                PH_END_NOEPI

                lora = &lp->core_lora[(pass - 1) * core_len + step_i];
            } else if (l >= ce && l < ce + lp->coda_n) {
                lora = &lp->coda_lora[l - ce];
            }
        }

        // ---- 1a. PLE injection (if is_ple)
        if (L->is_ple) {
            PH_BEGIN((hc_dim + 15) / 16, 1)
            int i0 = lo * 16, i1 = hi * 16; if (i1 > hc_dim) i1 = hc_dim;
            q4e_mat(&L->ple_key, q->ple_dim, Sc->ple_emb, q->ple_dim, Sc->ple_key, hc_dim, nb, i0, i1, tmp);
            PH_END_NOEPI

            PH_BEGIN((D + 15) / 16, 1)
            int i0 = lo * 16, i1 = hi * 16; if (i1 > D) i1 = D;
            q4e_mat(&L->ple_value, q->ple_dim, Sc->ple_emb, q->ple_dim, Sc->ple_val, D, nb, i0, i1, tmp);
            PH_END_NOEPI

            PH_BEGIN(nb * hc, 1)
            const float inv_sq = 1.0f / sqrtf((float)D);
            for (int it = lo; it < hi; it++) {
                int b = it / hc, st = it % hc;
                float *ks = Sc->ple_key + (size_t)b * hc_dim + (size_t)st * D;
                const float *qs = Sc->res_hc + (size_t)b * hc_dim + (size_t)st * D;
                ink_rms_w(ks, ks, L->ple_norm_key + (size_t)st * D, D);
                ink_rms_w(tmp, qs, L->ple_norm_query + (size_t)st * D, D);
                float dot = rq_dot16(ks, tmp, D) * inv_sq;
                float ad = fabsf(dot);
                float mag = sqrtf(ad > 1e-6f ? ad : 1e-6f);
                float sgn = dot > 0.0f ? 1.0f : (dot < 0.0f ? -1.0f : 0.0f);
                float g = q4e_sigmoid(sgn * mag);
                const float *val = Sc->ple_val + (size_t)b * D;
                float *gt = Sc->ple_gated + (size_t)b * hc_dim + (size_t)st * D;
                for (int i = 0; i < D; i++) gt[i] = val[i] * g;
                ink_rms_w(Sc->ple_norm + (size_t)b * hc_dim + (size_t)st * D, gt,
                          L->ple_norm_conv + (size_t)st * D, D);
            }
            PH_END_NOEPI

            PH_BEGIN((hc_dim + 31) / 32, 1)
            int c0 = lo * 32, c1 = hi * 32; if (c1 > hc_dim) c1 = hc_dim;
            const int kern = q->ple_conv_k, dil = q->ple_ngram, hist = (kern - 1) * dil;
            for (int ch = c0; ch < c1; ch++) {
                float *hst = s->q4e_ple_conv + (size_t)ch * hist;
                const float *w = L->ple_conv1d + (size_t)ch * kern;
                for (int b = 0; b < nb; b++) {
                    float x_cur = Sc->ple_norm[(size_t)b * hc_dim + ch];
                    float acc = 0.0f;
                    for (int k = 0; k < kern - 1; k++)
                        acc += w[k] * hst[k * dil];
                    acc += w[kern - 1] * x_cur;
                    if (hist > 1) memmove(hst, hst + 1, (size_t)(hist - 1) * sizeof(float));
                    if (hist > 0) hst[hist - 1] = x_cur;
                    for (int r = 0; r < s->ckw.n; r++)
                        if (s->ckw.row[r] == b)
                            memcpy(s->ckw.st[r] + ck_ple_off + (size_t)ch * hist, hst, (size_t)hist * sizeof(float));
                    float co = q4e_silu(acc);
                    Sc->res_hc[(size_t)b * hc_dim + ch] += Sc->ple_gated[(size_t)b * hc_dim + ch] + co;
                }
            }
            PH_END_NOEPI
        }

        // ---- 1b. HC Mix before token mixer (hc_attn)
        Q4E_QINV();
        {
            const Q4eHc *H_ = &L->hc_attn;
            PH_BEGIN(nb * hc, 1)
            for (int it = lo; it < hi; it++) {
                int b = it / hc, st = it % hc;
                ink_rms_w(Sc->xn + (size_t)b * hc_dim + (size_t)st * D,
                          Sc->res_hc + (size_t)b * hc_dim + (size_t)st * D,
                          H_->norm + (size_t)st * D, D);
            }
            PH_END_NOEPI

            PH_BEGIN((hc_lr + 15) / 16, 1)
            int i0 = lo * 16, i1 = hi * 16; if (i1 > hc_lr) i1 = hc_lr;
            const QuantizedTensor *wd = H_->down_inject.b ? &H_->down_inject : &H_->down;
            q4e_mat(wd, hc_dim, Sc->xn, hc_dim, Sc->hc_lo, hc_lr, nb, i0, i1, tmp);
            for (int b = 0; b < nb; b++) {
                float *row = Sc->hc_lo + (size_t)b * hc_lr;
                for (int i = i0; i < i1; i++) row[i] = q4e_silu(row[i] * inv_hc);
            }
            PH_END_NOEPI

            PH_BEGIN((hc_dim + 15) / 16, 1)
            int i0 = lo * 16, i1 = hi * 16; if (i1 > hc_dim) i1 = hc_dim;
            q4e_mat(&H_->up, hc_lr, Sc->hc_lo, hc_lr, Sc->hc_gate, hc_dim, nb, i0, i1, tmp);
            PH_END_NOEPI

            PH_BEGIN(nb, 1)
            for (int b = lo; b < hi; b++) {
                const float *xnb = Sc->xn + (size_t)b * hc_dim;
                const float *gtb = Sc->hc_gate + (size_t)b * hc_dim;
                float *out = Sc->cur + (size_t)b * D;
                for (int i = 0; i < D; i++) {
                    float sum = 0.0f;
                    for (int st = 0; st < hc; st++) {
                        size_t idx = (size_t)st * D + i;
                        sum += xnb[idx] * q4e_sigmoid(gtb[idx]);
                    }
                    out[i] = sum * inv_hc;
                }
                if (H_->down_inject.b) {
                    q4e_mat(&H_->down_inject, hc_dim, xnb, hc_dim, Sc->hc_inj + (size_t)b * hc - hc_lr, hc, 1,
                            hc_lr, hc_lr + hc, tmp);
                } else {
                    q4e_mat(&H_->inject, hc_dim, xnb, hc_dim, Sc->hc_inj + (size_t)b * hc, hc, 1, 0, hc, tmp);
                }
                float *inj = Sc->hc_inj + (size_t)b * hc;
                for (int st = 0; st < hc; st++) inj[st] *= inv_hc;
            }
            PH_END_NOEPI
        }

        // ---- 1c. Token Mixer
        if (L->is_recr) {
            const int li = li_slot;
            float *st_base = s->ssm + (size_t)li * m->ssm_layer;
            const int cd = hy->conv_dim, vd = hy->vdim, dk = hy->dk, dv = hy->dv, nk = hy->nk, nv = hy->nv;
            const int K = hy->conv;

            if (lora && lora->in_proj_qkv.a) {
                PH_BEGIN(nb * lora->in_proj_qkv.rank, 1)
                q4e_lora_proj_a(&lora->in_proj_qkv, Sc->cur, D, Sc->lp_lora_h, nb, lo, hi);
                PH_END_NOEPI
            }
            PH_BEGIN((cd + 15) / 16, 1)
            int i0 = lo * 16, i1 = hi * 16; if (i1 > cd) i1 = cd;
            const QuantizedTensor *wq = L->wqkv_z.b ? &L->wqkv_z : &L->wqkv;
            q4e_mat(wq, D, Sc->cur, D, Sc->qkv, cd, nb, i0, i1, tmp);
            if (lora && lora->in_proj_qkv.a)
                q4e_lora_add_b(&lora->in_proj_qkv, Sc->lp_lora_h, Sc->qkv, cd, nb, i0, i1);
            PH_END_NOEPI

            if (lora && lora->in_proj_z.a) {
                PH_BEGIN(nb * lora->in_proj_z.rank, 1)
                q4e_lora_proj_a(&lora->in_proj_z, Sc->cur, D, Sc->lp_lora_h, nb, lo, hi);
                PH_END_NOEPI
            }
            PH_BEGIN((vd + 15) / 16, 1)
            int i0 = lo * 16, i1 = hi * 16; if (i1 > vd) i1 = vd;
            if (L->wqkv_z.b) {
                q4e_mat(&L->wqkv_z, D, Sc->cur, D, Sc->z - cd, vd, nb, cd + i0, cd + i1, tmp);
            } else {
                q4e_mat(&L->wz, D, Sc->cur, D, Sc->z, vd, nb, i0, i1, tmp);
            }
            if (lora && lora->in_proj_z.a)
                q4e_lora_add_b(&lora->in_proj_z, Sc->lp_lora_h, Sc->z, vd, nb, i0, i1);
            PH_END_NOEPI

            if (lora && lora->in_proj_a.a) {
                PH_BEGIN(nb * lora->in_proj_a.rank, 1)
                q4e_lora_proj_a(&lora->in_proj_a, Sc->cur, D, Sc->lp_lora_h, nb, lo, hi);
                PH_END_NOEPI
            }
            if (lora && lora->in_proj_b.a) {
                PH_BEGIN(nb * lora->in_proj_b.rank, 1)
                q4e_lora_proj_a(&lora->in_proj_b, Sc->cur, D, Sc->lp_lora_h2, nb, lo, hi);
                PH_END_NOEPI
            }
            PH_BEGIN(nv, 1)
            if (L->wba.b) {
                q4e_mat(&L->wba, D, Sc->cur, D, Sc->beta, nv, nb, lo, hi, tmp);
                q4e_mat(&L->wba, D, Sc->cur, D, Sc->alpha - nv, nv, nb, nv + lo, nv + hi, tmp);
            } else {
                q4e_mat(&L->wa, D, Sc->cur, D, Sc->alpha, nv, nb, lo, hi, tmp);
                q4e_mat(&L->wb, D, Sc->cur, D, Sc->beta, nv, nb, lo, hi, tmp);
            }
            if (lora && lora->in_proj_a.a)
                q4e_lora_add_b(&lora->in_proj_a, Sc->lp_lora_h, Sc->alpha, nv, nb, lo, hi);
            if (lora && lora->in_proj_b.a)
                q4e_lora_add_b(&lora->in_proj_b, Sc->lp_lora_h2, Sc->beta, nv, nb, lo, hi);
            PH_END_NOEPI

            // Causal depthwise conv1d + SiLU (state per channel: K-1 floats at st_base + ch*(K-1))
            PH_BEGIN((cd + 31) / 32, 1)
            int c0 = lo * 32, c1 = hi * 32; if (c1 > cd) c1 = cd;
            for (int ch = c0; ch < c1; ch++) {
                float *hst = st_base + (size_t)ch * (K - 1);
                const float *w = L->ssm_conv + (size_t)ch * K;
                for (int b = 0; b < nb; b++) {
                    float xc = Sc->qkv[(size_t)b * cd + ch];
                    float acc = 0.0f;
                    for (int k = 0; k < K - 1; k++) acc += w[k] * hst[k];
                    acc += w[K - 1] * xc;
                    for (int k = 0; k < K - 2; k++) hst[k] = hst[k + 1];
                    if (K > 1) hst[K - 2] = xc;
                    for (int r = 0; r < s->ckw.n; r++)
                        if (s->ckw.row[r] == b)
                            memcpy(s->ckw.st[r] + (size_t)li * m->ssm_layer + (size_t)ch * (K - 1), hst, (size_t)(K - 1) * sizeof(float));
                    Sc->qkv[(size_t)b * cd + ch] = q4e_silu(acc);
                }
            }
            PH_END_NOEPI

            // Gated DeltaNet recurrence: 48 value heads in parallel, SIGMOID output gate!
            PH_BEGIN(nv, 1)
            const float q_scale = 1.0f / sqrtf((float)dk);
            for (int h = lo; h < hi; h++) {
                int kh = h % nk;
                float *Sh = st_base + ssm_conv_floats(hy) + (size_t)h * dk * dv;
                for (int b = 0; b < nb; b++) {
                    const float *q_raw = Sc->qkv + (size_t)b * cd + (size_t)kh * dk;
                    const float *k_raw = Sc->qkv + (size_t)b * cd + (size_t)(nk + kh) * dk;
                    const float *v_raw = Sc->qkv + (size_t)b * cd + (size_t)2 * nk * dk + (size_t)h * dv;

                    // L2 norm q and k (eps = 1e-6)
                    float qs2 = 0.0f, ks2 = 0.0f;
                    for (int i = 0; i < dk; i++) { qs2 += q_raw[i] * q_raw[i]; ks2 += k_raw[i] * k_raw[i]; }
                    float qinv = q_scale / sqrtf(qs2 + 1e-6f);
                    float kinv = 1.0f / sqrtf(ks2 + 1e-6f);
                    float qn[256], kn[256];
                    for (int i = 0; i < dk; i++) { qn[i] = q_raw[i] * qinv; kn[i] = k_raw[i] * kinv; }

                    float bt = q4e_sigmoid(Sc->beta[(size_t)b * nv + h]);
                    float g_val = L->ssm_a[h] * q4e_softplus(Sc->alpha[(size_t)b * nv + h] + L->ssm_dt[h]);
                    float dec = g_val < -80.0f ? 0.0f : expf(g_val);

                    // S *= dec; pred = S^T k; delta = bt*(v - pred); S += k delta^T; o = S^T q
                    float pred[256], out_h[256];
                    for (int j = 0; j < dv; j++) { pred[j] = 0.0f; out_h[j] = 0.0f; }
                    for (int i = 0; i < dk; i++) {
                        float *Sr = Sh + (size_t)i * dv;
                        float ki = kn[i];
                        for (int j = 0; j < dv; j++) {
                            float sv = Sr[j] * dec;
                            Sr[j] = sv;
                            pred[j] += sv * ki;
                        }
                    }
                    float delta[256];
                    for (int j = 0; j < dv; j++) delta[j] = bt * (v_raw[j] - pred[j]);
                    for (int i = 0; i < dk; i++) {
                        float *Sr = Sh + (size_t)i * dv;
                        float ki = kn[i], qi = qn[i];
                        for (int j = 0; j < dv; j++) {
                            float sv = Sr[j] + ki * delta[j];
                            Sr[j] = sv;
                            out_h[j] += sv * qi;
                        }
                    }

                    // Gated RMSNorm with SIGMOID(z) (qwen4exp difference from Qwen3.5's SiLU!)
                    for (int r = 0; r < s->ckw.n; r++)
                        if (s->ckw.row[r] == b)
                            memcpy(s->ckw.st[r] + (size_t)li * m->ssm_layer + ssm_conv_floats(hy) + (size_t)h * dk * dv,
                                   Sh, (size_t)dk * dv * sizeof(float));
                    ink_rms_w(out_h, out_h, L->ssm_norm, dv);
                    const float *zh = Sc->z + (size_t)b * vd + (size_t)h * dv;
                    float *dst = Sc->dn_out + (size_t)b * vd + (size_t)h * dv;
                    for (int j = 0; j < dv; j++) dst[j] = out_h[j] * q4e_sigmoid(zh[j]);
                }
            }
            PH_END_NOEPI

            if (lora && lora->out_proj.a) {
                PH_BEGIN(nb * lora->out_proj.rank, 1)
                q4e_lora_proj_a(&lora->out_proj, Sc->dn_out, vd, Sc->lp_lora_h, nb, lo, hi);
                PH_END_NOEPI
            }
            PH_BEGIN((D + 15) / 16, 1)
            int i0 = lo * 16, i1 = hi * 16; if (i1 > D) i1 = D;
            q4e_mat(&L->wso, vd, Sc->dn_out, vd, Sc->blk_out, D, nb, i0, i1, tmp);
            if (lora && lora->out_proj.a)
                q4e_lora_add_b(&lora->out_proj, Sc->lp_lora_h, Sc->blk_out, D, nb, i0, i1);
            PH_END_NOEPI
        } else {
            // Full GQA Attention + QSA sparse attention indexer
            const int ai = ai_slot;
            const size_t loff = (size_t)ai * s->kv_len * m->kv_dim;
            void *kl = (char *)s->key_cache + seq_kvb(s, loff, 0);
            void *vl = (char *)s->value_cache + seq_kvb(s, loff, 1);

            if (lora && lora->q_proj.a) {
                PH_BEGIN(nb * lora->q_proj.rank, 1)
                q4e_lora_proj_a(&lora->q_proj, Sc->cur, D, Sc->lp_lora_h, nb, lo, hi);
                PH_END_NOEPI
            }
            PH_BEGIN((Sc->q_dim + 15) / 16, 1)
            int i0 = lo * 16, i1 = hi * 16; if (i1 > Sc->q_dim) i1 = Sc->q_dim;
            q4e_mat(&L->wq, D, Sc->cur, D, Sc->q_full, Sc->q_dim, nb, i0, i1, tmp);
            if (lora && lora->q_proj.a)
                q4e_lora_add_b(&lora->q_proj, Sc->lp_lora_h, Sc->q_full, Sc->q_dim, nb, i0, i1);
            PH_END_NOEPI

            if (lora && lora->k_proj.a) {
                PH_BEGIN(nb * lora->k_proj.rank, 1)
                q4e_lora_proj_a(&lora->k_proj, Sc->cur, D, Sc->lp_lora_h, nb, lo, hi);
                PH_END_NOEPI
            }
            if (lora && lora->v_proj.a) {
                PH_BEGIN(nb * lora->v_proj.rank, 1)
                q4e_lora_proj_a(&lora->v_proj, Sc->cur, D, Sc->lp_lora_h2, nb, lo, hi);
                PH_END_NOEPI
            }
            PH_BEGIN((Sc->kv_dim + 15) / 16, 1)
            int i0 = lo * 16, i1 = hi * 16; if (i1 > Sc->kv_dim) i1 = Sc->kv_dim;
            q4e_mat(&L->wk, D, Sc->cur, D, Sc->k_cur, Sc->kv_dim, nb, i0, i1, tmp);
            q4e_mat(&L->wv, D, Sc->cur, D, Sc->v_cur, Sc->kv_dim, nb, i0, i1, tmp);
            if (lora && lora->k_proj.a)
                q4e_lora_add_b(&lora->k_proj, Sc->lp_lora_h, Sc->k_cur, Sc->kv_dim, nb, i0, i1);
            if (lora && lora->v_proj.a)
                q4e_lora_add_b(&lora->v_proj, Sc->lp_lora_h2, Sc->v_cur, Sc->kv_dim, nb, i0, i1);
            PH_END_NOEPI

            // QK-norm + RoPE + KV store + QSA indexer key update & selection
            PH_BEGIN(1, 1)
            (void)lo;
            const int kpool = L->compress_ratio;
            const int idim = q->idx_head_dim, inh = q->idx_n_head;
            const int max_full_pools = kpool > 0 ? q->idx_top_k / kpool : 0;
            const int pool_cap = s->cap / (kpool > 0 ? kpool : 1) + 1;
            float *raw_base = kpool > 0 ? s->q4e_idx_raw + (size_t)ai * kpool * idim : NULL;
            float *pool_base = kpool > 0 ? s->q4e_idx_pool + (size_t)ai * pool_cap * idim : NULL;

            for (int b = 0; b < nb; b++) {
                int pos = pos0 + b;
                float cs[256];
                rope_row(cs, rd, pos, m->rope_log_theta);
                qk_norm_rope(Sc->q_full + (size_t)b * Sc->q_dim, H, 2 * hd, L->q_norm, hd, cs, rd);
                qk_norm_rope(Sc->k_cur + (size_t)b * Sc->kv_dim, KV, hd, L->k_norm, hd, cs, rd);
                for (int g = 0; g < KV; g++)
                    kv_store(s->att, kl, vl, pos, g, KV, hd,
                             Sc->k_cur + (size_t)b * Sc->kv_dim + (size_t)g * hd,
                             Sc->v_cur + (size_t)b * Sc->kv_dim + (size_t)g * hd);

                Sc->qsa_nsel[b] = 0;
                if (kpool > 0) {
                    int rslot = pos % kpool;
                    float *rdst = raw_base + (size_t)rslot * idim;
                    q4e_mat(&L->idx_k, D, Sc->cur + (size_t)b * D, D, rdst, idim, 1, 0, idim, tmp);
                    if (rslot == kpool - 1) {
                        int bidx = pos / kpool;
                        float *pdst = pool_base + (size_t)bidx * idim;
                        for (int i = 0; i < idim; i++) {
                            float sum = 0.0f;
                            for (int r = 0; r < kpool; r++) sum += raw_base[(size_t)r * idim + i];
                            pdst[i] = sum * (1.0f / (float)kpool);
                        }
                        float csp[256];
                        rope_row(csp, rd, bidx * kpool, m->rope_log_theta);
                        qk_norm_rope(pdst, 1, idim, L->idx_k_norm, idim, csp, rd);
                    }
                    for (int r = 0; r < s->ckw.n; r++)
                        if (s->ckw.row[r] == b)
                            memcpy(s->ckw.st[r] + ck_raw_off + (size_t)ai * kpool * idim, raw_base, (size_t)kpool * idim * sizeof(float));
                    int n_full = (pos + 1) / kpool;
                    if (n_full > max_full_pools) {
                        float *qi = Sc->idx_q + (size_t)b * inh * idim;
                        q4e_mat(&L->idx_q, D, Sc->cur + (size_t)b * D, D, qi, inh * idim, 1, 0, inh * idim, tmp);
                        qk_norm_rope(qi, inh, idim, L->idx_q_norm, idim, cs, rd);
                        if (Sc->qsa_cap < n_full) {
                            free(Sc->qsa_sc);
                            Sc->qsa_cap = n_full + 256;
                            Sc->qsa_sc = malloc((size_t)Sc->qsa_cap * sizeof(float));
                        }
                        if (Sc->qsa_sc) {
                            q4e_qsa_topk(qi, inh, idim, pool_base, n_full, max_full_pools,
                                         Sc->qsa_sc, Sc->qsa_sel + (size_t)b * (max_full_pools + 4));
                            Sc->qsa_nsel[b] = max_full_pools;
                        }
                    }
                }
            }
            PH_END_NOEPI

            // Attention across nb * H query heads (dense when qsa_nsel == 0, sparse QSA when > 0)
            PH_BEGIN(nb * H, 1)
            const float scale = m->att_scale;
            const int kv_mul = m->kv_mul;
            const int kpool = L->compress_ratio;
            const int max_sel_stride = (kpool > 0 ? q->idx_top_k / kpool : 0) + 4;
            for (int it = lo; it < hi; it++) {
                int b = it / H, h = it % H;
                int g = h / kv_mul;
                int pos = pos0 + b;
                const float *qh_raw = Sc->q_full + (size_t)b * Sc->q_dim + (size_t)h * 2 * hd;
                const float *gh = qh_raw + hd;
                float qh_rot[256];
                const float *qh = qh_raw;
                if (kv_quant(s->kvt)) {
                    memcpy(qh_rot, qh_raw, (size_t)hd * sizeof(float));
                    kvq_rot(qh_rot, hd, 0);
                    kvq_scale_by(qh_rot, hd);
                    qh = qh_rot;
                }
                float *out = Sc->att_out + (size_t)b * H * hd + (size_t)h * hd;

                float acc[256];
                for (int d = 0; d < hd; d++) acc[d] = 0.0f;
                float m_val = -1e30f, l_val = 0.0f;
                int nsel = Sc->qsa_nsel[b];

                if (nsel == 0) {
                    // Dense attention over 0..pos in ATT_P blocks
                    int nblk = pos / ATT_P + 1;
                    for (int blk = 0; blk < nblk; blk++) {
                        int p0 = blk * ATT_P;
                        int p1 = p0 + ATT_P;
                        if (p1 > pos + 1) p1 = pos + 1;
                        int np = p1 - p0;
                        const float *kf, *vf;
                        q4e_kv_block(s, hd, KV, loff, g, blk, np, kvf, kvf + (size_t)ATT_P * hd, &kf, &vf);
                        for (int j = 0; j < np; j++) {
                            const float *kbp = kf + (size_t)(j / ATT_T) * ATT_T * hd;
                            int tin = j % ATT_T;
                            float sc = 0.0f;
                            for (int d = 0; d < hd; d++) sc += qh[d] * kbp[(size_t)d * ATT_T + tin];
                            sc *= scale;
                            const float *vj = vf + (size_t)j * hd;
                            float nm = sc > m_val ? sc : m_val;
                            float e_old = expf(m_val - nm);
                            float e_new = expf(sc - nm);
                            l_val = l_val * e_old + e_new;
                            for (int d = 0; d < hd; d++) acc[d] = acc[d] * e_old + e_new * vj[d];
                            m_val = nm;
                        }
                    }
                } else {
                    // Sparse QSA attention: selected blocks + incomplete tail (in ascending position order)
                    const int *sel = Sc->qsa_sel + (size_t)b * max_sel_stride;
                    int cached_blk = -1;
                    const float *kf = NULL, *vf = NULL;
                    int tail_start = ((pos + 1) / kpool) * kpool;
                    int total_pos = nsel * kpool + (pos + 1 - tail_start);
                    for (int idx = 0; idx < total_pos; idx++) {
                        int tpos = idx < nsel * kpool ? (sel[idx / kpool] * kpool + (idx % kpool))
                                                      : (tail_start + (idx - nsel * kpool));
                        int blk = tpos / ATT_P;
                        if (blk != cached_blk) {
                            int p0 = blk * ATT_P;
                            int p1 = p0 + ATT_P;
                            if (p1 > pos + 1) p1 = pos + 1;
                            q4e_kv_block(s, hd, KV, loff, g, blk, p1 - p0, kvf, kvf + (size_t)ATT_P * hd, &kf, &vf);
                            cached_blk = blk;
                        }
                        int j = tpos - blk * ATT_P;
                        const float *kbp = kf + (size_t)(j / ATT_T) * ATT_T * hd;
                        int tin = j % ATT_T;
                        float sc = 0.0f;
                        for (int d = 0; d < hd; d++) sc += qh[d] * kbp[(size_t)d * ATT_T + tin];
                        sc *= scale;
                        const float *vj = vf + (size_t)j * hd;
                        float nm = sc > m_val ? sc : m_val;
                        float e_old = expf(m_val - nm);
                        float e_new = expf(sc - nm);
                        l_val = l_val * e_old + e_new;
                        for (int d = 0; d < hd; d++) acc[d] = acc[d] * e_old + e_new * vj[d];
                        m_val = nm;
                    }
                }
                float inv_l = 1.0f / l_val;
                for (int d = 0; d < hd; d++) acc[d] *= inv_l;
                if (kv_quant(s->kvt)) {
                    kvq_rot(acc, hd, 1);
                    kvq_scale_by(acc, hd);
                }
                for (int d = 0; d < hd; d++)
                    out[d] = acc[d] * q4e_sigmoid(gh[d]);
            }
            PH_END_NOEPI

            if (lora && lora->o_proj.a) {
                PH_BEGIN(nb * lora->o_proj.rank, 1)
                q4e_lora_proj_a(&lora->o_proj, Sc->att_out, H * hd, Sc->lp_lora_h, nb, lo, hi);
                PH_END_NOEPI
            }
            PH_BEGIN((D + 15) / 16, 1)
            int i0 = lo * 16, i1 = hi * 16; if (i1 > D) i1 = D;
            q4e_mat(&L->wo, H * hd, Sc->att_out, H * hd, Sc->blk_out, D, nb, i0, i1, tmp);
            if (lora && lora->o_proj.a)
                q4e_lora_add_b(&lora->o_proj, Sc->lp_lora_h, Sc->blk_out, D, nb, i0, i1);
            PH_END_NOEPI
        }

        // ---- 1d. HC Combine (hc_attn) + HC Mix (hc_ffn)
        Q4E_QINV();
        {
            const Q4eHc *H_ = &L->hc_ffn;
            PH_BEGIN(nb * hc, 1)
            for (int it = lo; it < hi; it++) {
                int b = it / hc, st = it % hc;
                float w = 2.0f * q4e_sigmoid(Sc->hc_inj[(size_t)b * hc + st]);
                float *rh = Sc->res_hc + (size_t)b * hc_dim + (size_t)st * D;
                const float *bo = Sc->blk_out + (size_t)b * D;
                for (int i = 0; i < D; i++) rh[i] += bo[i] * w;
                ink_rms_w(Sc->xn + (size_t)b * hc_dim + (size_t)st * D, rh, H_->norm + (size_t)st * D, D);
            }
            PH_END_NOEPI

            PH_BEGIN((hc_lr + 15) / 16, 1)
            int i0 = lo * 16, i1 = hi * 16; if (i1 > hc_lr) i1 = hc_lr;
            const QuantizedTensor *wd = H_->down_inject.b ? &H_->down_inject : &H_->down;
            q4e_mat(wd, hc_dim, Sc->xn, hc_dim, Sc->hc_lo, hc_lr, nb, i0, i1, tmp);
            for (int b = 0; b < nb; b++) {
                float *row = Sc->hc_lo + (size_t)b * hc_lr;
                for (int i = i0; i < i1; i++) row[i] = q4e_silu(row[i] * inv_hc);
            }
            PH_END_NOEPI

            PH_BEGIN((hc_dim + 15) / 16, 1)
            int i0 = lo * 16, i1 = hi * 16; if (i1 > hc_dim) i1 = hc_dim;
            q4e_mat(&H_->up, hc_lr, Sc->hc_lo, hc_lr, Sc->hc_gate, hc_dim, nb, i0, i1, tmp);
            PH_END_NOEPI

            PH_BEGIN(nb, 1)
            for (int b = lo; b < hi; b++) {
                const float *xnb = Sc->xn + (size_t)b * hc_dim;
                const float *gtb = Sc->hc_gate + (size_t)b * hc_dim;
                float *out = Sc->cur + (size_t)b * D;
                for (int i = 0; i < D; i++) {
                    float sum = 0.0f;
                    for (int st = 0; st < hc; st++) {
                        size_t idx = (size_t)st * D + i;
                        sum += xnb[idx] * q4e_sigmoid(gtb[idx]);
                    }
                    out[i] = sum * inv_hc;
                }
                if (H_->down_inject.b) {
                    q4e_mat(&H_->down_inject, hc_dim, xnb, hc_dim, Sc->hc_inj + (size_t)b * hc - hc_lr, hc, 1,
                            hc_lr, hc_lr + hc, tmp);
                } else {
                    q4e_mat(&H_->inject, hc_dim, xnb, hc_dim, Sc->hc_inj + (size_t)b * hc, hc, 1, 0, hc, tmp);
                }
                float *inj = Sc->hc_inj + (size_t)b * hc;
                for (int st = 0; st < hc; st++) inj[st] *= inv_hc;
            }
            PH_END_NOEPI
        }

        // ---- 1e. MoE FFN (512 experts top-10 softmax renorm + shared expert with sigmoid gate)
        {
            const int E = q->n_experts, K_u = q->n_used, I = q->exp_ffn, Is = q->shexp_ffn;

            // Router logits + shared gate
            if (lora && lora->router.a) {
                PH_BEGIN(nb * lora->router.rank, 1)
                q4e_lora_proj_a(&lora->router, Sc->cur, D, Sc->lp_lora_h, nb, lo, hi);
                PH_END_NOEPI
            }
            PH_BEGIN((E + 15) / 16, 1)
            int i0 = lo * 16, i1 = hi * 16; if (i1 > E) i1 = E;
            const float *rp = (const float *)L->router.p;
            for (int b = 0; b < nb; b++) {
                const float *xb = Sc->cur + (size_t)b * D;
                float *lg = Sc->router_lg + (size_t)b * E;
                for (int e = i0; e < i1; e++)
                    lg[e] = rq_dot16(rp + (size_t)e * D, xb, D);
                if (lo == 0)
                    Sc->sh_gw[b] = q4e_sigmoid(rq_dot16(L->sh_gate_inp, xb, D));
            }
            if (lora && lora->router.a)
                q4e_lora_add_b(&lora->router, Sc->lp_lora_h, Sc->router_lg, E, nb, i0, i1);
            PH_END_NOEPI

            // Softmax + top-K_u + renorm (and build expert grouping when nb > 1 in epilogue)
            PH_BEGIN(nb, 1)
            for (int b = lo; b < hi; b++) {
                float *lg = Sc->router_lg + (size_t)b * E;
                float mx = lg[0];
                for (int e = 1; e < E; e++) if (lg[e] > mx) mx = lg[e];
                float sm = 0.0f;
                for (int e = 0; e < E; e++) { lg[e] = expf(lg[e] - mx); sm += lg[e]; }
                float inv_s = 1.0f / sm;
                for (int e = 0; e < E; e++) lg[e] *= inv_s;

                int *ids = Sc->topk_id + (size_t)b * K_u;
                float *ws = Sc->topk_w + (size_t)b * K_u;
                float wsum = 0.0f;
                for (int k = 0; k < K_u; k++) {
                    int best = -1;
                    float bv = -1.0f;
                    for (int e = 0; e < E; e++) {
                        int taken = 0;
                        for (int j = 0; j < k; j++) if (ids[j] == e) { taken = 1; break; }
                        if (!taken && lg[e] > bv) { bv = lg[e]; best = e; }
                    }
                    ids[k] = best;
                    ws[k] = bv;
                    wsum += bv;
                }
                float inv_w = wsum > 0.0f ? (1.0f / wsum) : 1.0f;
                for (int k = 0; k < K_u; k++) ws[k] *= inv_w;
            }
            PH_EPILOGUE
            if (nb > 1) {
                memset(Sc->exp_cnt, 0, (size_t)E * sizeof(int));
                for (int b = 0; b < nb; b++)
                    for (int slot = 0; slot < K_u; slot++)
                        Sc->exp_cnt[Sc->topk_id[(size_t)b * K_u + slot]]++;
                int nact = 0, pos = 0;
                for (int e = 0; e < E; e++) {
                    Sc->exp_off[e] = pos;
                    if (Sc->exp_cnt[e] > 0) {
                        Sc->act_exp[nact++] = e;
                        pos += Sc->exp_cnt[e];
                        Sc->exp_cnt[e] = 0; // reuse as write cursor
                    }
                }
                Sc->exp_off[E] = pos;
                Sc->n_act_exp = nact;
                for (int b = 0; b < nb; b++) {
                    const float *xb = Sc->cur + (size_t)b * D;
                    for (int slot = 0; slot < K_u; slot++) {
                        int e = Sc->topk_id[(size_t)b * K_u + slot];
                        int gi = Sc->exp_off[e] + Sc->exp_cnt[e]++;
                        Sc->grp_tok[gi] = b;
                        Sc->bs_to_grp[(size_t)b * K_u + slot] = gi;
                        memcpy(Sc->moe_xin + (size_t)gi * D, xb, (size_t)D * sizeof(float));
                    }
                }
            }
            PH_END

            if (lora && lora->sh_gate.a) {
                PH_BEGIN(nb * lora->sh_gate.rank, 1)
                q4e_lora_proj_a(&lora->sh_gate, Sc->cur, D, Sc->lp_lora_h, nb, lo, hi);
                PH_END_NOEPI
            }
            if (lora && lora->sh_up.a) {
                PH_BEGIN(nb * lora->sh_up.rank, 1)
                q4e_lora_proj_a(&lora->sh_up, Sc->cur, D, Sc->lp_lora_h2, nb, lo, hi);
                PH_END_NOEPI
            }

            if (nb == 1) {
                // Fast single-token decode path (zero grouping overhead)
                const int n_exp_blks = (I + 15) / 16;
                const int n_sh_blks = (Is + 15) / 16;
                const int routed_items = K_u * n_exp_blks;
                PH_BEGIN(routed_items + n_sh_blks, 1)
                for (int it = lo; it < hi; it++) {
                    if (it < routed_items) {
                        int slot = it / n_exp_blks;
                        int blk = it % n_exp_blks;
                        int i0 = blk * 16, i1 = i0 + 16; if (i1 > I) i1 = I;
                        int e = Sc->topk_id[slot];
                        const float *xb = Sc->cur;
                        float gbuf[16], ubuf[16];
                        if (L->exps_fused) {
                            const uint8_t *eb = q4e_expert_rows(&L->gate_up_exps, 2 * I, D, e);
                            size_t rb = q4e_row_bytes(L->gate_up_exps.type, D);
                            q4e_mat_raw(L->gate_up_exps.type, eb, rb, D, xb, 0, gbuf - i0, 0, 1, i0, i1, tmp);
                            q4e_mat_raw(L->gate_up_exps.type, eb, rb, D, xb, 0, ubuf - (I + i0), 0, 1, I + i0, I + i1, tmp);
                        } else {
                            const uint8_t *gb = q4e_expert_rows(&L->gate_exps, I, D, e);
                            const uint8_t *ub = q4e_expert_rows(&L->up_exps, I, D, e);
                            q4e_mat_raw(L->gate_exps.type, gb, q4e_row_bytes(L->gate_exps.type, D), D,
                                        xb, 0, gbuf - i0, 0, 1, i0, i1, tmp);
                            q4e_mat_raw(L->up_exps.type, ub, q4e_row_bytes(L->up_exps.type, D), D,
                                        xb, 0, ubuf - i0, 0, 1, i0, i1, tmp);
                        }
                        float *ho = Sc->moe_h + (size_t)slot * I + i0;
                        for (int j = 0; j < i1 - i0; j++) ho[j] = q4e_silu(gbuf[j]) * ubuf[j];
                    } else {
                        int blk = it - routed_items;
                        int i0 = blk * 16, i1 = i0 + 16; if (i1 > Is) i1 = Is;
                        float gbuf[16], ubuf[16];
                        q4e_mat(&L->sh_gate, D, Sc->cur, D, gbuf - i0, 16, 1, i0, i1, tmp);
                        q4e_mat(&L->sh_up,   D, Sc->cur, D, ubuf - i0, 16, 1, i0, i1, tmp);
                        if (lora && lora->sh_gate.a)
                            q4e_lora_add_b(&lora->sh_gate, Sc->lp_lora_h, gbuf - i0, 16, 1, i0, i1);
                        if (lora && lora->sh_up.a)
                            q4e_lora_add_b(&lora->sh_up, Sc->lp_lora_h2, ubuf - i0, 16, 1, i0, i1);
                        float *ho = Sc->sh_h + i0;
                        for (int j = 0; j < i1 - i0; j++) ho[j] = q4e_silu(gbuf[j]) * ubuf[j];
                    }
                }
                PH_END_NOEPI

                if (lora && lora->sh_down.a) {
                    PH_BEGIN(lora->sh_down.rank, 1)
                    q4e_lora_proj_a(&lora->sh_down, Sc->sh_h, Is, Sc->lp_lora_h, 1, lo, hi);
                    PH_END_NOEPI
                }
                PH_BEGIN((D + 15) / 16, 1)
                int i0 = lo * 16, i1 = hi * 16; if (i1 > D) i1 = D;
                q4e_mat(&L->sh_down, Is, Sc->sh_h, Is, Sc->blk_out, D, 1, i0, i1, tmp);
                if (lora && lora->sh_down.a)
                    q4e_lora_add_b(&lora->sh_down, Sc->lp_lora_h, Sc->blk_out, D, 1, i0, i1);
                size_t drb = q4e_row_bytes(L->down_exps.type, I);
                float obuf[16];
                float *out = Sc->blk_out;
                float sgw = Sc->sh_gw[0];
                for (int i = i0; i < i1; i++) out[i] *= sgw;
                for (int slot = 0; slot < K_u; slot++) {
                    int e = Sc->topk_id[slot];
                    float w = Sc->topk_w[slot];
                    const uint8_t *db = q4e_expert_rows(&L->down_exps, D, I, e);
                    const float *hb = Sc->moe_h + (size_t)slot * I;
                    for (int j0 = i0; j0 < i1; j0 += 16) {
                        int j1 = j0 + 16 < i1 ? j0 + 16 : i1;
                        q4e_mat_raw(L->down_exps.type, db, drb, I, hb, 0, obuf - j0, 0, 1, j0, j1, tmp);
                        for (int j = j0; j < j1; j++) out[j] += w * obuf[j - j0];
                    }
                }
                PH_END_NOEPI

                // keep phase count aligned with nb > 1 path
                PH_BEGIN(1, 1) (void)lo; PH_END_NOEPI
            } else {
                // Batched expert-grouped path (prefill & MTP verify): reads each active expert once per 4 tokens!
                const int nact = Sc->n_act_exp;
                const int n_exp_blks = (I + 31) / 32;
                const int n_sh_blks = (Is + 15) / 16;
                const int routed_items = nact * n_exp_blks;
                PH_BEGIN(routed_items + n_sh_blks, 1)
                for (int it = lo; it < hi; it++) {
                    if (it < routed_items) {
                        int ai = it / n_exp_blks;
                        int blk = it % n_exp_blks;
                        int e = Sc->act_exp[ai];
                        int goff = Sc->exp_off[e];
                        int m_cnt = Sc->exp_cnt[e];
                        int i0 = blk * 32, i1 = i0 + 32; if (i1 > I) i1 = I;
                        float gbuf[64 * 32], ubuf[64 * 32];
                        const uint8_t *gb = L->exps_fused ? q4e_expert_rows(&L->gate_up_exps, 2 * I, D, e)
                                                          : q4e_expert_rows(&L->gate_exps, I, D, e);
                        const uint8_t *ub = L->exps_fused ? gb : q4e_expert_rows(&L->up_exps, I, D, e);
                        int gt = L->exps_fused ? L->gate_up_exps.type : L->gate_exps.type;
                        int ut = L->exps_fused ? L->gate_up_exps.type : L->up_exps.type;
                        size_t grb = q4e_row_bytes(gt, D), urb = q4e_row_bytes(ut, D);
                        int uoff = L->exps_fused ? I : 0;
                        for (int g0 = 0; g0 < m_cnt; g0 += 64) {
                            int gn = m_cnt - g0 < 64 ? m_cnt - g0 : 64;
                            const float *xg = Sc->moe_xin + (size_t)(goff + g0) * D;
                            q4e_mat_raw(gt, gb, grb, D, xg, D, gbuf - i0, 32, gn, i0, i1, tmp);
                            q4e_mat_raw(ut, ub, urb, D, xg, D, ubuf - (uoff + i0), 32, gn, uoff + i0, uoff + i1, tmp);
                            for (int gg = 0; gg < gn; gg++) {
                                float *ho = Sc->moe_h + (size_t)(goff + g0 + gg) * I + i0;
                                for (int j = 0; j < i1 - i0; j++)
                                    ho[j] = q4e_silu(gbuf[gg * 32 + j]) * ubuf[gg * 32 + j];
                            }
                        }
                    } else {
                        int blk = it - routed_items;
                        int i0 = blk * 16, i1 = i0 + 16; if (i1 > Is) i1 = Is;
                        float gbuf[64 * 16], ubuf[64 * 16];
                        for (int b0 = 0; b0 < nb; b0 += 64) {
                            int bn = nb - b0 < 64 ? nb - b0 : 64;
                            q4e_mat(&L->sh_gate, D, Sc->cur + (size_t)b0 * D, D, gbuf - i0, 16, bn, i0, i1, tmp);
                            q4e_mat(&L->sh_up,   D, Sc->cur + (size_t)b0 * D, D, ubuf - i0, 16, bn, i0, i1, tmp);
                            if (lora && lora->sh_gate.a)
                                q4e_lora_add_b(&lora->sh_gate, Sc->lp_lora_h + (size_t)b0 * lora->sh_gate.rank, gbuf - i0, 16, bn, i0, i1);
                            if (lora && lora->sh_up.a)
                                q4e_lora_add_b(&lora->sh_up, Sc->lp_lora_h2 + (size_t)b0 * lora->sh_up.rank, ubuf - i0, 16, bn, i0, i1);
                            for (int bb = 0; bb < bn; bb++) {
                                float *ho = Sc->sh_h + (size_t)(b0 + bb) * Is + i0;
                                for (int j = 0; j < i1 - i0; j++)
                                    ho[j] = q4e_silu(gbuf[bb * 16 + j]) * ubuf[bb * 16 + j];
                            }
                        }
                    }
                }
                PH_END_NOEPI

                if (lora && lora->sh_down.a) {
                    PH_BEGIN(nb * lora->sh_down.rank, 1)
                    q4e_lora_proj_a(&lora->sh_down, Sc->sh_h, Is, Sc->lp_lora_h, nb, lo, hi);
                    PH_END_NOEPI
                }
                // Down projections: grouped per active expert + shared expert
                const int n_d_blks = (D + 63) / 64;
                const int d_items = nact * n_d_blks;
                const int sh_d_blks = (D + 15) / 16;
                PH_BEGIN(d_items + sh_d_blks, 1)
                size_t drb = q4e_row_bytes(L->down_exps.type, I);
                for (int it = lo; it < hi; it++) {
                    if (it < d_items) {
                        int ai = it / n_d_blks;
                        int blk = it % n_d_blks;
                        int e = Sc->act_exp[ai];
                        int goff = Sc->exp_off[e];
                        int m_cnt = Sc->exp_cnt[e];
                        int i0 = blk * 64, i1 = i0 + 64; if (i1 > D) i1 = D;
                        const uint8_t *db = q4e_expert_rows(&L->down_exps, D, I, e);
                        q4e_mat_raw(L->down_exps.type, db, drb, I,
                                    Sc->moe_h + (size_t)goff * I, I,
                                    Sc->moe_yout + (size_t)goff * D, D, m_cnt, i0, i1, tmp);
                    } else {
                        int blk = it - d_items;
                        int i0 = blk * 16, i1 = i0 + 16; if (i1 > D) i1 = D;
                        q4e_mat(&L->sh_down, Is, Sc->sh_h, Is, Sc->blk_out, D, nb, i0, i1, tmp);
                        if (lora && lora->sh_down.a)
                            q4e_lora_add_b(&lora->sh_down, Sc->lp_lora_h, Sc->blk_out, D, nb, i0, i1);
                    }
                }
                PH_END_NOEPI

                // Scatter-accumulate in exact top-k slot order (deterministic, bit-identical to nb == 1!)
                PH_BEGIN(nb, 1)
                for (int b = lo; b < hi; b++) {
                    float *out = Sc->blk_out + (size_t)b * D;
                    float sgw = Sc->sh_gw[b];
                    for (int i = 0; i < D; i++) out[i] *= sgw;
                    for (int slot = 0; slot < K_u; slot++) {
                        int gi = Sc->bs_to_grp[(size_t)b * K_u + slot];
                        float w = Sc->topk_w[(size_t)b * K_u + slot];
                        const float *yo = Sc->moe_yout + (size_t)gi * D;
                        for (int i = 0; i < D; i++) out[i] += w * yo[i];
                    }
                }
                PH_END_NOEPI
            }
        }

        // ---- 1f. HC Combine (hc_ffn)
        PH_BEGIN(nb * hc, 1)
        for (int it = lo; it < hi; it++) {
            int b = it / hc, st = it % hc;
            float w = 2.0f * q4e_sigmoid(Sc->hc_inj[(size_t)b * hc + st]);
            float *rh = Sc->res_hc + (size_t)b * hc_dim + (size_t)st * D;
            const float *bo = Sc->blk_out + (size_t)b * D;
            for (int i = 0; i < D; i++) rh[i] += bo[i] * w;
        }
        PH_END_NOEPI
        if (dbg) {
            float s0 = 0, mx = 0; int bad = 0;
            const float *rh_last = Sc->res_hc + (size_t)(nb - 1) * hc_dim;
            for (int i = 0; i < hc_dim; i++) {
                uint32_t u; memcpy(&u, &rh_last[i], 4);
                if ((u & 0x7f800000u) == 0x7f800000u) bad++;
                else { s0 += rh_last[i] * rh_last[i]; if (fabsf(rh_last[i]) > mx) mx = fabsf(rh_last[i]); }
            }
            if (l < 8 || bad > 0 || l == p->n_layers - 1)
                fprintf(stderr, "[q4e_dbg] pos=%d L%d(%s) rms=%.4f max=%.3f bad=%d topk0=%d(%.3f)\n",
                        pos0 + nb - 1, l, L->is_recr ? "DN" : "ATT", sqrtf(s0/hc_dim), mx, bad,
                        Sc->topk_id[(nb-1)*q->n_used], Sc->topk_w[(nb-1)*q->n_used]);
        }
    }

    if (hidden && tid == 0) {
        if (last) memcpy(hidden, Sc->res_hc + (size_t)(nb - 1) * hc_dim, (size_t)hc_dim * sizeof(float));
        else memcpy(hidden, Sc->res_hc, (size_t)nb * hc_dim * sizeof(float));
    }

    // ------------------------------------------------------------------ 2. Final HC Head + Classifier
    Q4E_QINV();
    if (logits) {
        const int b0 = last ? nb - 1 : 0;
        const int n_out = last ? 1 : nb;
        const Q4eHc *H_ = &q->hc_head;

        PH_BEGIN(n_out * hc, 1)
        for (int it = lo; it < hi; it++) {
            int b = it / hc, st = it % hc;
            ink_rms_w(Sc->xn + (size_t)b * hc_dim + (size_t)st * D,
                      Sc->res_hc + (size_t)(b0 + b) * hc_dim + (size_t)st * D,
                      H_->norm + (size_t)st * D, D);
        }
        PH_END_NOEPI

        PH_BEGIN((hc_lr + 15) / 16, 1)
        int i0 = lo * 16, i1 = hi * 16; if (i1 > hc_lr) i1 = hc_lr;
        q4e_mat(&H_->down, hc_dim, Sc->xn, hc_dim, Sc->hc_lo, hc_lr, n_out, i0, i1, tmp);
        for (int b = 0; b < n_out; b++) {
            float *row = Sc->hc_lo + (size_t)b * hc_lr;
            for (int i = i0; i < i1; i++) row[i] = q4e_silu(row[i] * inv_hc);
        }
        PH_END_NOEPI

        PH_BEGIN((hc_dim + 15) / 16, 1)
        int i0 = lo * 16, i1 = hi * 16; if (i1 > hc_dim) i1 = hc_dim;
        q4e_mat(&H_->up, hc_lr, Sc->hc_lo, hc_lr, Sc->hc_gate, hc_dim, n_out, i0, i1, tmp);
        PH_END_NOEPI

        PH_BEGIN(n_out, 1)
        for (int b = lo; b < hi; b++) {
            const float *xnb = Sc->xn + (size_t)b * hc_dim;
            const float *gtb = Sc->hc_gate + (size_t)b * hc_dim;
            float *out = Sc->cur + (size_t)b * D;
            for (int i = 0; i < D; i++) {
                float sum = 0.0f;
                for (int st = 0; st < hc; st++) {
                    size_t idx = (size_t)st * D + i;
                    sum += xnb[idx] * q4e_sigmoid(gtb[idx]);
                }
                out[i] = sum * inv_hc;
            }
        }
        PH_END_NOEPI

        const int V = p->vocab_size;
        PH_BEGIN((V + 63) / 64, 1)
        int i0 = lo * 64, i1 = hi * 64; if (i1 > V) i1 = V;
        if (m->cls_n[1] != 0) {
            int c0 = m->cls_n[0], c1 = m->cls_lo[1];
            if (i0 < c0) {
                int e0 = i1 < c0 ? i1 : c0;
                q4e_mat(&q->head, D, Sc->cur, D, logits, V, n_out, i0, e0, tmp);
            }
            int f0 = i0 > c0 ? i0 : c0, f1 = i1 < c1 ? i1 : c1;
            if (f0 < f1) {
                for (int b = 0; b < n_out; b++)
                    for (int i = f0; i < f1; i++) logits[(size_t)b * V + i] = RQ_LOGIT_OFF;
            }
            if (i1 > c1) {
                int s1 = i0 > c1 ? i0 : c1;
                q4e_mat(&q->head, D, Sc->cur, D, logits, V, n_out, s1, i1, tmp);
            }
        } else {
            q4e_mat(&q->head, D, Sc->cur, D, logits, V, n_out, i0, i1, tmp);
        }
        PH_END_NOEPI
    }

    return RQ_OK;
}

#endif // GWENEDEG_Q4E_H
