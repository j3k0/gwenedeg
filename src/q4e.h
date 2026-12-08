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
    float *idx_k_tmp; // [nb, idx_head_dim]
    int   *qsa_sel;   // [nb, max_sel_pools] sorted block indices when sparse
    int   *qsa_nsel;  // [nb] number of selected full pools (0 = dense)
    float *qsa_sc;    // [nthr, qsa_cap] per-thread scratch for block scores (allocated on demand)
    int    qsa_cap;   // capacity of qsa_sc per thread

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

    // Shared pre-quantized activation buffer for large row-parallel prefill matmuls (nb >= 32)
    int8_t  *sh_qx;    // [nb, sh_qx_k + 64]
    float   *sh_sx;    // [nb, sh_qx_k / 32]
    int32_t *sh_sum8;  // [nb, sh_qx_k / 8]
    int32_t *sh_sum16; // [nb, sh_qx_k / 16]
    int32_t *sh_sum32; // [nb, sh_qx_k / 32]
    int      sh_qx_k;

    // Shared pre-quantized MoE grouped activation buffer (reused for moe_gu & moe_dn when nb >= 32)
    int8_t  *moe_qx;    // [nb * n_used, moe_qx_k + 64]
    float   *moe_sx;    // [nb * n_used, moe_qx_k / 32 + 1]
    int32_t *moe_sum16; // [nb * n_used, moe_qx_k / 16 + 1]
    int32_t *moe_sum32; // [nb * n_used, moe_qx_k / 32 + 1]
    int      moe_qx_k;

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
    free(S->idx_q); free(S->idx_k_tmp); free(S->qsa_sel); free(S->qsa_nsel); free(S->qsa_sc);
    free(S->router_lg); free(S->topk_id); free(S->topk_w); free(S->sh_gw);
    free(S->moe_h); free(S->sh_h);
    free(S->exp_cnt); free(S->exp_off); free(S->act_exp); free(S->grp_tok); free(S->bs_to_grp);
    free(S->moe_xin); free(S->moe_yout);
    free(S->thr_tmp); free(S->thr_kv);
    free(S->sh_qx); free(S->sh_sx); free(S->sh_sum8); free(S->sh_sum16); free(S->sh_sum32);
    free(S->moe_qx); free(S->moe_sx); free(S->moe_sum16); free(S->moe_sum32);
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
    S->idx_k_tmp = malloc((size_t)nb * S->idx_head_dim * sizeof(float));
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

    int sh_k = S->dim;
    if (S->vdim > sh_k) sh_k = S->vdim;
    if (p->n_heads * p->head_dim > sh_k) sh_k = p->n_heads * p->head_dim;
    if (S->hc_dim > sh_k) sh_k = S->hc_dim;
    S->sh_qx_k   = sh_k;
    S->sh_qx     = malloc((size_t)nb * (sh_k + 64) * sizeof(int8_t));
    S->sh_sx     = malloc((size_t)nb * (sh_k / 32 + 1) * sizeof(float));
    S->sh_sum8   = malloc((size_t)nb * (sh_k / 8 + 1) * sizeof(int32_t));
    S->sh_sum16  = malloc((size_t)nb * (sh_k / 16 + 1) * sizeof(int32_t));
    S->sh_sum32  = malloc((size_t)nb * (sh_k / 32 + 1) * sizeof(int32_t));

    int moe_k = S->dim > S->exp_ffn ? S->dim : S->exp_ffn;
    size_t moe_n = (size_t)nb * S->n_used;
    S->moe_qx_k  = moe_k;
    S->moe_qx    = malloc(moe_n * (moe_k + 64) * sizeof(int8_t));
    S->moe_sx    = malloc(moe_n * (moe_k / 32 + 1) * sizeof(float));
    S->moe_sum16 = malloc(moe_n * (moe_k / 16 + 1) * sizeof(int32_t));
    S->moe_sum32 = malloc(moe_n * (moe_k / 32 + 1) * sizeof(int32_t));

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
        !S->q_full || !S->k_cur || !S->v_cur || !S->att_out || !S->idx_q || !S->idx_k_tmp || !S->qsa_sel || !S->qsa_nsel ||
        !S->router_lg || !S->topk_id || !S->topk_w || !S->sh_gw || !S->moe_h || !S->sh_h ||
        !S->exp_cnt || !S->exp_off || !S->act_exp || !S->grp_tok || !S->bs_to_grp ||
        !S->moe_xin || !S->moe_yout ||
        !S->thr_tmp || !S->thr_kv ||
        !S->sh_qx || !S->sh_sx || !S->sh_sum8 || !S->sh_sum16 || !S->sh_sum32 ||
        !S->moe_qx || !S->moe_sx || !S->moe_sum16 || !S->moe_sum32) {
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
        n += 5; // hc_attn mix (incl. optional hc_up prequant)
        n += 8; // token mixer (recr: up to 8 w/ prequant; full attn: up to 8 w/ prequant+QSA)
        n += 5; // hc_attn combine + hc_ffn mix (incl. optional hc_up prequant)
        n += 7; // MoE FFN (router, topk+group, gather_qx, gate_up, prequant_dn, down, scatter/combine)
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

#ifdef __AVX512F__
static inline __m512 q4e_expf_v16(__m512 x) {
    const __m512 lo = _mm512_set1_ps(-80.0f), hi = _mm512_set1_ps(80.0f);
    x = _mm512_max_ps(lo, _mm512_min_ps(hi, x));
    const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693145751953125f);
    const __m512 ln2_lo = _mm512_set1_ps(1.428606765330187045e-6f);
    __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, ln2_hi, x);
    r = _mm512_fnmadd_ps(n, ln2_lo, r);
    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
    return _mm512_scalef_ps(p, n);
}

static inline __m512 q4e_sigmoid_v16(__m512 x) {
    const __m512 one = _mm512_set1_ps(1.0f);
    return _mm512_div_ps(one, _mm512_add_ps(one, q4e_expf_v16(_mm512_sub_ps(_mm512_setzero_ps(), x))));
}
#elif defined(__AVX2__) && defined(__FMA__)
static inline __m256 q4e_expf_v8(__m256 x) {
    const __m256 lo = _mm256_set1_ps(-80.0f), hi = _mm256_set1_ps(80.0f);
    x = _mm256_max_ps(lo, _mm256_min_ps(hi, x));
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693145751953125f);
    const __m256 ln2_lo = _mm256_set1_ps(1.428606765330187045e-6f);
    __m256 n = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, ln2_hi, x);
    r = _mm256_fnmadd_ps(n, ln2_lo, r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    __m256i ni = _mm256_cvtps_epi32(n);
    __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23));
    return _mm256_mul_ps(p, pow2n);
}

static inline __m256 q4e_sigmoid_v8(__m256 x) {
    const __m256 one = _mm256_set1_ps(1.0f);
    return _mm256_div_ps(one, _mm256_add_ps(one, q4e_expf_v8(_mm256_sub_ps(_mm256_setzero_ps(), x))));
}
#endif

static inline void q4e_hc_mix_row(const float *xnb, const float *gtb, float *out, int D, int hc, float inv_hc) {
    int i = 0;
#ifdef __AVX512F__
    __m512 vinv = _mm512_set1_ps(inv_hc);
    for (; i + 16 <= D; i += 16) {
        __m512 sum = _mm512_setzero_ps();
        for (int st = 0; st < hc; st++) {
            size_t idx = (size_t)st * D + i;
            sum = _mm512_fmadd_ps(_mm512_loadu_ps(xnb + idx), q4e_sigmoid_v16(_mm512_loadu_ps(gtb + idx)), sum);
        }
        _mm512_storeu_ps(out + i, _mm512_mul_ps(sum, vinv));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 vinv = _mm256_set1_ps(inv_hc);
    for (; i + 8 <= D; i += 8) {
        __m256 sum = _mm256_setzero_ps();
        for (int st = 0; st < hc; st++) {
            size_t idx = (size_t)st * D + i;
            sum = _mm256_fmadd_ps(_mm256_loadu_ps(xnb + idx), q4e_sigmoid_v8(_mm256_loadu_ps(gtb + idx)), sum);
        }
        _mm256_storeu_ps(out + i, _mm256_mul_ps(sum, vinv));
    }
#endif
    for (; i < D; i++) {
        float sum = 0.0f;
        for (int st = 0; st < hc; st++) {
            size_t idx = (size_t)st * D + i;
            sum += xnb[idx] * q4e_sigmoid(gtb[idx]);
        }
        out[i] = sum * inv_hc;
    }
}

static inline void q4e_silu_mul_row(const float *g, const float *u, float *ho, int n) {
    int j = 0;
#ifdef __AVX512F__
    for (; j + 16 <= n; j += 16) {
        __m512 vg = _mm512_loadu_ps(g + j);
        __m512 vu = _mm512_loadu_ps(u + j);
        _mm512_storeu_ps(ho + j, _mm512_mul_ps(_mm512_mul_ps(vg, q4e_sigmoid_v16(vg)), vu));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    for (; j + 8 <= n; j += 8) {
        __m256 vg = _mm256_loadu_ps(g + j);
        __m256 vu = _mm256_loadu_ps(u + j);
        _mm256_storeu_ps(ho + j, _mm256_mul_ps(_mm256_mul_ps(vg, q4e_sigmoid_v8(vg)), vu));
    }
#endif
    for (; j < n; j++) ho[j] = q4e_silu(g[j]) * u[j];
}

static inline float q4e_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -80.0f) return 0.0f;
    return log1pf(expf(x));
}

#include "q4t_kern.h"

static inline size_t q4e_row_bytes(int type, int k) {
    if (type == GGML_Q4T)    return 0;
    if (type == GGML_F16)    return (size_t)k * 2;
    if (type == GGML_Q4_0)   return (size_t)(k / 32) * 18;
    if (type == GGML_Q4_1)   return (size_t)(k / 32) * 20;
    if (type == GGML_IQ4_NL) return (size_t)(k / 32) * 18;
    if (type == GGML_Q5_0)   return (size_t)(k / 32) * 22;
    if (type == GGML_Q5_1)   return (size_t)(k / 32) * 24;
    return ink_row_bytes(type, k);
}

static inline const uint8_t *q4e_expert_rows(const QuantizedTensor *t, int rpe, int k, int e) {
    if (t->type == GGML_Q4T)
        return t->b + (size_t)e * q4t_tensor_bytes(rpe, k);
    return t->b + (size_t)e * rpe * q4e_row_bytes(t->type, k);
}

static void q4e_dq_row(int type, const uint8_t *blk, int k, float *y) {
    if (type == GGML_F16) {
        const uint16_t *h = (const uint16_t *)blk;
        for (int i = 0; i < k; i++) y[i] = fp16_to_f32(h[i]);
        return;
    }
    if (type == GGML_Q4_0) {
        for (int g = 0; g < k / 32; g++) {
            const uint8_t *b = blk + (size_t)g * 18;
            float d = fp16_to_f32((uint16_t)(b[0] | ((uint16_t)b[1] << 8)));
            for (int j = 0; j < 16; j++) {
                y[32 * g + j]      = (float)((b[2 + j] & 0x0f) - 8) * d;
                y[32 * g + 16 + j] = (float)((b[2 + j] >> 4) - 8) * d;
            }
        }
        return;
    }
    if (type == GGML_Q4_1) {
        for (int g = 0; g < k / 32; g++) {
            const uint8_t *b = blk + (size_t)g * 20;
            float d = fp16_to_f32((uint16_t)(b[0] | ((uint16_t)b[1] << 8)));
            float m = fp16_to_f32((uint16_t)(b[2] | ((uint16_t)b[3] << 8)));
            for (int j = 0; j < 16; j++) {
                y[32 * g + j]      = (float)(b[4 + j] & 0x0f) * d + m;
                y[32 * g + 16 + j] = (float)(b[4 + j] >> 4) * d + m;
            }
        }
        return;
    }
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

#include "q4e_kern.h"
#include "q4e_repack.h"

static inline void q4e_mat_raw(int type, const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                               float *out, int ldo, int nb, int i0, int i1, float *tmp) {
    if (q4e_k_dispatch(type, wb, rb, k, x, ldx, out, ldo, nb, i0, i1)) return;
    if (type == GGML_Q4T) {
        for (int i = i0; i < i1; i++) {
            q4t_dequant_row(wb, i, tmp);
            for (int t = 0; t < nb; t++)
                out[(size_t)t * ldo + i] = rq_dot16(tmp, x + (size_t)t * ldx, k);
        }
        return;
    }
    if (type == GGML_F16 || type == GGML_Q4_0 || type == GGML_Q4_1) {
        for (int i = i0; i < i1; i++) {
            q4e_dq_row(type, wb + (size_t)i * rb, k, tmp);
            for (int t = 0; t < nb; t++)
                out[(size_t)t * ldo + i] = rq_dot16(tmp, x + (size_t)t * ldx, k);
        }
        return;
    }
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
    if (w->kp && q4e_rp_dispatch(w->type, w->kp, k, x, ldx, out, ldo, nb, i0, i1)) return;
    q4e_mat_raw(w->type, w->b, q4e_row_bytes(w->type, k), k, x, ldx, out, ldo, nb, i0, i1, tmp);
}

static inline Q4eQxView q4e_sh_qx_view(const Q4eScratch *Sc, int k) {
    Q4eQxView V;
    V.qx = Sc->sh_qx;
    V.sx = Sc->sh_sx;
    V.sumx16 = Sc->sh_sum16;
    V.sumx32 = Sc->sh_sum32;
    V.qx_stride = k + 64;
    V.sx_stride = k >> 5;
    V.s16_stride = k >> 4;
    V.s32_stride = k >> 5;
    return V;
}

static inline Q4eQxView q4e_moe_qx_view(const Q4eScratch *Sc, int k, int goff) {
    Q4eQxView V;
    int qxs = k + 64, sxs = k >> 5, s16s = k >> 4, s32s = k >> 5;
    V.qx = Sc->moe_qx + (size_t)goff * qxs;
    V.sx = Sc->moe_sx + (size_t)goff * sxs;
    V.sumx16 = Sc->moe_sum16 + (size_t)goff * s16s;
    V.sumx32 = Sc->moe_sum32 + (size_t)goff * s32s;
    V.qx_stride = qxs;
    V.sx_stride = sxs;
    V.s16_stride = s16s;
    V.s32_stride = s32s;
    return V;
}

static inline int q4e_mat_qx_mode(const QuantizedTensor *w, int k) {
    if (w && w->kp && q4e_rp_supported(w->type, k))
        return w->type == GGML_Q8_0 ? 32 : 256;
    return w ? q4e_k_qx_mode(w->type, k) : 0;
}

static inline void q4e_mat_qx(const QuantizedTensor *w, int k, const float *x, int ldx,
                              const Q4eQxView *V, int vmode, float *out, int ldo,
                              int nb, int i0, int i1, float *tmp) {
    if (w->kp) {
        if (V && vmode > 0 && q4e_mat_qx_mode(w, k) == vmode &&
            q4e_rp_dispatch_qx(w->type, w->kp, k, V, out, ldo, nb, i0, i1))
            return;
        if (q4e_rp_dispatch(w->type, w->kp, k, x, ldx, out, ldo, nb, i0, i1))
            return;
    }
    size_t rb = q4e_row_bytes(w->type, k);
    if (V && vmode > 0 && q4e_k_qx_mode(w->type, k) == vmode &&
        q4e_k_dispatch_qx(w->type, w->b, rb, k, V, out, ldo, nb, i0, i1))
        return;
    q4e_mat_raw(w->type, w->b, rb, k, x, ldx, out, ldo, nb, i0, i1, tmp);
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
    size_t o = kv_tile(blk * ATT_P, g, nkv, hd);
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

// Vectorized dense attention over one dequantized ATT_P KV block (kf in [n_tiles][hd][ATT_T], vf in [np][hd]).
// Processes ATT_T=16 key positions at a time with contiguous 64-byte AVX-512 loads and 1 tile rescale per 16 keys.
static inline void q4e_att_dense_block(const float *qh, const float *kf, const float *vf,
                                       int np, int hd, float scale,
                                       float *acc, float *m_io, float *l_io) {
    float m_val = *m_io, l_val = *l_io;
    for (int t0 = 0; t0 < np; t0 += ATT_T) {
        int nt = np - t0 < ATT_T ? np - t0 : ATT_T;
        const float *kbp = kf + (size_t)(t0 / ATT_T) * ATT_T * hd;
        float sc_arr[ATT_T];
#ifdef __AVX512F__
        __m512 vsc = _mm512_setzero_ps();
        for (int d = 0; d < hd; d++)
            vsc = _mm512_fmadd_ps(_mm512_set1_ps(qh[d]), _mm512_loadu_ps(kbp + (size_t)d * ATT_T), vsc);
        vsc = _mm512_mul_ps(vsc, _mm512_set1_ps(scale));
        _mm512_storeu_ps(sc_arr, vsc);
#elif defined(__AVX2__) && defined(__FMA__)
        __m256 vsc0 = _mm256_setzero_ps(), vsc1 = _mm256_setzero_ps();
        for (int d = 0; d < hd; d++) {
            __m256 vq = _mm256_set1_ps(qh[d]);
            const float *kd = kbp + (size_t)d * ATT_T;
            vsc0 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(kd), vsc0);
            vsc1 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(kd + 8), vsc1);
        }
        __m256 vs = _mm256_set1_ps(scale);
        _mm256_storeu_ps(sc_arr, _mm256_mul_ps(vsc0, vs));
        _mm256_storeu_ps(sc_arr + 8, _mm256_mul_ps(vsc1, vs));
#else
        for (int j = 0; j < nt; j++) {
            float sc = 0.0f;
            for (int d = 0; d < hd; d++) sc += qh[d] * kbp[(size_t)d * ATT_T + j];
            sc_arr[j] = sc * scale;
        }
#endif
        float tmax = sc_arr[0];
        for (int j = 1; j < nt; j++) if (sc_arr[j] > tmax) tmax = sc_arr[j];
        float nm = tmax > m_val ? tmax : m_val;
        float e_old = expf(m_val - nm);
        float p_arr[ATT_T];
        float l_add = 0.0f;
#ifdef __AVX512F__
        if (nt == ATT_T) {
            __m512 vp = q4e_expf_v16(_mm512_sub_ps(_mm512_loadu_ps(sc_arr), _mm512_set1_ps(nm)));
            _mm512_storeu_ps(p_arr, vp);
            l_add = _mm512_reduce_add_ps(vp);
        } else
#elif defined(__AVX2__) && defined(__FMA__)
        if (nt == ATT_T) {
            __m256 vnm = _mm256_set1_ps(nm);
            __m256 vp0 = q4e_expf_v8(_mm256_sub_ps(_mm256_loadu_ps(sc_arr), vnm));
            __m256 vp1 = q4e_expf_v8(_mm256_sub_ps(_mm256_loadu_ps(sc_arr + 8), vnm));
            _mm256_storeu_ps(p_arr, vp0);
            _mm256_storeu_ps(p_arr + 8, vp1);
            __m256 vs8 = _mm256_add_ps(vp0, vp1);
            __m128 vs4 = _mm_add_ps(_mm256_castps256_ps128(vs8), _mm256_extractf128_ps(vs8, 1));
            __m128 vs2 = _mm_add_ps(vs4, _mm_movehl_ps(vs4, vs4));
            l_add = _mm_cvtss_f32(_mm_add_ss(vs2, _mm_shuffle_ps(vs2, vs2, 1)));
        } else
#endif
        {
            for (int j = 0; j < nt; j++) {
                float pj = expf(sc_arr[j] - nm);
                p_arr[j] = pj;
                l_add += pj;
            }
        }
        l_val = l_val * e_old + l_add;
        m_val = nm;
#ifdef __AVX512F__
        __m512 ve = _mm512_set1_ps(e_old);
        int d = 0;
        for (; d + 16 <= hd; d += 16) {
            __m512 va = _mm512_mul_ps(_mm512_loadu_ps(acc + d), ve);
            for (int j = 0; j < nt; j++)
                va = _mm512_fmadd_ps(_mm512_set1_ps(p_arr[j]), _mm512_loadu_ps(vf + (size_t)(t0 + j) * hd + d), va);
            _mm512_storeu_ps(acc + d, va);
        }
        for (; d < hd; d++) {
            float a = acc[d] * e_old;
            for (int j = 0; j < nt; j++) a += p_arr[j] * vf[(size_t)(t0 + j) * hd + d];
            acc[d] = a;
        }
#elif defined(__AVX2__) && defined(__FMA__)
        __m256 ve = _mm256_set1_ps(e_old);
        int d = 0;
        for (; d + 8 <= hd; d += 8) {
            __m256 va = _mm256_mul_ps(_mm256_loadu_ps(acc + d), ve);
            for (int j = 0; j < nt; j++)
                va = _mm256_fmadd_ps(_mm256_set1_ps(p_arr[j]), _mm256_loadu_ps(vf + (size_t)(t0 + j) * hd + d), va);
            _mm256_storeu_ps(acc + d, va);
        }
        for (; d < hd; d++) {
            float a = acc[d] * e_old;
            for (int j = 0; j < nt; j++) a += p_arr[j] * vf[(size_t)(t0 + j) * hd + d];
            acc[d] = a;
        }
#else
        for (int d = 0; d < hd; d++) acc[d] *= e_old;
        for (int j = 0; j < nt; j++) {
            float pj = p_arr[j];
            const float *vj = vf + (size_t)(t0 + j) * hd;
            for (int d = 0; d < hd; d++) acc[d] += pj * vj[d];
        }
#endif
    }
    *m_io = m_val;
    *l_io = l_val;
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
    static int prof_env = -1;
    if (prof_env < 0) { const char *pe = getenv("GWENEDEG_Q4E_PROF"); prof_env = (pe && pe[0] && pe[0] != '0') ? 1 : 0; }
    int prof = (tid == 0 && nb >= 32 && prof_env);
    double pt[14] = {0}, pt0 = prof ? rq_now() : 0.0;
    #define Q4E_PT(idx) do { if (prof) { double _t = rq_now(); pt[idx] += _t - pt0; pt0 = _t; } } while (0)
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
        Q4E_PT(0); // embd + ple
        Q4E_QINV();
        {
            const Q4eHc *H_ = &L->hc_attn;
            const QuantizedTensor *wd = H_->down_inject.b ? &H_->down_inject : &H_->down;
            int hc_qmode = (nb >= 32) ? q4e_mat_qx_mode(wd, hc_dim) : 0;
            Q4eQxView hc_qx = q4e_sh_qx_view(Sc, hc_dim);
            PH_BEGIN(nb, 1)
            for (int b = lo; b < hi; b++) {
                for (int st = 0; st < hc; st++)
                    ink_rms_w(Sc->xn + (size_t)b * hc_dim + (size_t)st * D,
                              Sc->res_hc + (size_t)b * hc_dim + (size_t)st * D,
                              H_->norm + (size_t)st * D, D);
            }
            if (hc_qmode == 32)
                q4e_k_prequant32(Sc->xn, hc_dim, hc_dim, lo, hi, Sc->sh_qx, hc_dim + 64, Sc->sh_sx, hc_dim >> 5, Sc->sh_sum32, hc_dim >> 5);
            else if (hc_qmode == 256)
                q4e_k_prequant256(Sc->xn, hc_dim, hc_dim, lo, hi, Sc->sh_qx, hc_dim + 64, Sc->sh_sx, hc_dim >> 5,
                                  Sc->sh_sum8, hc_dim >> 3, Sc->sh_sum16, hc_dim >> 4, Sc->sh_sum32, hc_dim >> 5);
            PH_END_NOEPI

            PH_BEGIN((hc_lr + 15) / 16, 1)
            int i0 = lo * 16, i1 = hi * 16; if (i1 > hc_lr) i1 = hc_lr;
            q4e_mat_qx(wd, hc_dim, Sc->xn, hc_dim, &hc_qx, hc_qmode, Sc->hc_lo, hc_lr, nb, i0, i1, tmp);
            for (int b = 0; b < nb; b++) {
                float *row = Sc->hc_lo + (size_t)b * hc_lr;
                for (int i = i0; i < i1; i++) row[i] = q4e_silu(row[i] * inv_hc);
            }
            PH_END_NOEPI

            int up_qmode = (nb >= 32 && hc_lr <= Sc->moe_qx_k) ? q4e_mat_qx_mode(&H_->up, hc_lr) : 0;
            Q4eQxView up_qx = q4e_moe_qx_view(Sc, hc_lr, 0);
            if (up_qmode) {
                PH_BEGIN(nb, 1)
                if (up_qmode == 32)
                    q4e_k_prequant32(Sc->hc_lo, hc_lr, hc_lr, lo, hi, Sc->moe_qx, hc_lr + 64, Sc->moe_sx, hc_lr >> 5, Sc->moe_sum32, hc_lr >> 5);
                else
                    q4e_k_prequant256(Sc->hc_lo, hc_lr, hc_lr, lo, hi, Sc->moe_qx, hc_lr + 64, Sc->moe_sx, hc_lr >> 5,
                                      NULL, 0, Sc->moe_sum16, hc_lr >> 4, Sc->moe_sum32, hc_lr >> 5);
                PH_END_NOEPI
            }

            PH_BEGIN((hc_dim + 15) / 16, 1)
            int i0 = lo * 16, i1 = hi * 16; if (i1 > hc_dim) i1 = hc_dim;
            q4e_mat_qx(&H_->up, hc_lr, Sc->hc_lo, hc_lr, &up_qx, up_qmode, Sc->hc_gate, hc_dim, nb, i0, i1, tmp);
            PH_END_NOEPI

            PH_BEGIN(nb, 1)
            for (int b = lo; b < hi; b++)
                q4e_hc_mix_row(Sc->xn + (size_t)b * hc_dim, Sc->hc_gate + (size_t)b * hc_dim,
                               Sc->cur + (size_t)b * D, D, hc, inv_hc);
            if (hi > lo) {
                int nloc = hi - lo;
                const float *xn_lo = Sc->xn + (size_t)lo * hc_dim;
                float *inj_lo = Sc->hc_inj + (size_t)lo * hc;
                Q4eQxView hc_qx_lo = {
                    hc_qx.qx + (size_t)lo * hc_qx.qx_stride, hc_qx.sx + (size_t)lo * hc_qx.sx_stride,
                    hc_qx.sumx16 + (size_t)lo * hc_qx.s16_stride, hc_qx.sumx32 + (size_t)lo * hc_qx.s32_stride,
                    hc_qx.qx_stride, hc_qx.sx_stride, hc_qx.s16_stride, hc_qx.s32_stride
                };
                if (H_->down_inject.b) {
                    q4e_mat_qx(&H_->down_inject, hc_dim, xn_lo, hc_dim, &hc_qx_lo, hc_qmode, inj_lo - hc_lr, hc, nloc,
                               hc_lr, hc_lr + hc, tmp);
                } else {
                    q4e_mat_qx(&H_->inject, hc_dim, xn_lo, hc_dim, &hc_qx_lo, hc_qmode, inj_lo, hc, nloc, 0, hc, tmp);
                }
                for (int b = 0; b < nloc; b++) {
                    float *inj = inj_lo + (size_t)b * hc;
                    for (int st = 0; st < hc; st++) inj[st] *= inv_hc;
                }
            }
            PH_END_NOEPI
        }

        // ---- 1c. Token Mixer
        Q4E_PT(1); // hc_attn
        if (L->is_recr) {
            const int li = li_slot;
            float *st_base = s->ssm + (size_t)li * m->ssm_layer;
            const int cd = hy->conv_dim, vd = hy->vdim, dk = hy->dk, dv = hy->dv, nk = hy->nk, nv = hy->nv;
            const int K = hy->conv;

            const QuantizedTensor *wq_dn = L->wqkv_z.b ? &L->wqkv_z : &L->wqkv;
            int dn_qmode = (nb >= 32) ? q4e_mat_qx_mode(wq_dn, D) : 0;
            Q4eQxView dn_qx = q4e_sh_qx_view(Sc, D);
            if (dn_qmode) {
                PH_BEGIN(nb, 1)
                if (dn_qmode == 32)
                    q4e_k_prequant32(Sc->cur, D, D, lo, hi, Sc->sh_qx, D + 64, Sc->sh_sx, D >> 5, Sc->sh_sum32, D >> 5);
                else
                    q4e_k_prequant256(Sc->cur, D, D, lo, hi, Sc->sh_qx, D + 64, Sc->sh_sx, D >> 5,
                                      Sc->sh_sum8, D >> 3, Sc->sh_sum16, D >> 4, Sc->sh_sum32, D >> 5);
                PH_END_NOEPI
            }

            if (lora && lora->in_proj_qkv.a) {
                PH_BEGIN(nb * lora->in_proj_qkv.rank, 1)
                q4e_lora_proj_a(&lora->in_proj_qkv, Sc->cur, D, Sc->lp_lora_h, nb, lo, hi);
                PH_END_NOEPI
            }
            PH_BEGIN((cd + 15) / 16, 1)
            int i0 = lo * 16, i1 = hi * 16; if (i1 > cd) i1 = cd;
            q4e_mat_qx(wq_dn, D, Sc->cur, D, &dn_qx, dn_qmode, Sc->qkv, cd, nb, i0, i1, tmp);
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
                q4e_mat_qx(&L->wqkv_z, D, Sc->cur, D, &dn_qx, dn_qmode, Sc->z - cd, vd, nb, cd + i0, cd + i1, tmp);
            } else {
                q4e_mat_qx(&L->wz, D, Sc->cur, D, &dn_qx, dn_qmode, Sc->z, vd, nb, i0, i1, tmp);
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
            if (nb >= 32 && L->wba.b) {
                PH_BEGIN(nb, 1)
                if (hi > lo) {
                    int nloc = hi - lo;
                    const float *xlo = Sc->cur + (size_t)lo * D;
                    q4e_mat(&L->wba, D, xlo, D, Sc->beta + (size_t)lo * nv, nv, nloc, 0, nv, tmp);
                    q4e_mat(&L->wba, D, xlo, D, Sc->alpha + (size_t)lo * nv - nv, nv, nloc, nv, 2 * nv, tmp);
                    if (lora && lora->in_proj_a.a)
                        q4e_lora_add_b(&lora->in_proj_a, Sc->lp_lora_h + (size_t)lo * lora->in_proj_a.rank, Sc->alpha + (size_t)lo * nv, nv, nloc, 0, nv);
                    if (lora && lora->in_proj_b.a)
                        q4e_lora_add_b(&lora->in_proj_b, Sc->lp_lora_h2 + (size_t)lo * lora->in_proj_b.rank, Sc->beta + (size_t)lo * nv, nv, nloc, 0, nv);
                }
                PH_END_NOEPI
            } else {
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
            }

            // Causal depthwise conv1d + SiLU (state per channel: K-1 floats at st_base + ch*(K-1))
            Q4E_PT(2); // dn_in_proj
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
            Q4E_PT(3); // dn_conv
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
                    float out_h[256];
#ifdef __AVX512F__
                    if (dv == 128) {
                        __m512 p0 = _mm512_setzero_ps(), p1 = _mm512_setzero_ps();
                        __m512 p2 = _mm512_setzero_ps(), p3 = _mm512_setzero_ps();
                        __m512 p4 = _mm512_setzero_ps(), p5 = _mm512_setzero_ps();
                        __m512 p6 = _mm512_setzero_ps(), p7 = _mm512_setzero_ps();
                        __m512 vdec = _mm512_set1_ps(dec);
                        for (int i = 0; i < dk; i++) {
                            float *Sr = Sh + (size_t)i * 128;
                            __m512 vki = _mm512_set1_ps(kn[i]);
                            __m512 s;
                            s = _mm512_mul_ps(_mm512_loadu_ps(Sr +   0), vdec); _mm512_storeu_ps(Sr +   0, s); p0 = _mm512_fmadd_ps(s, vki, p0);
                            s = _mm512_mul_ps(_mm512_loadu_ps(Sr +  16), vdec); _mm512_storeu_ps(Sr +  16, s); p1 = _mm512_fmadd_ps(s, vki, p1);
                            s = _mm512_mul_ps(_mm512_loadu_ps(Sr +  32), vdec); _mm512_storeu_ps(Sr +  32, s); p2 = _mm512_fmadd_ps(s, vki, p2);
                            s = _mm512_mul_ps(_mm512_loadu_ps(Sr +  48), vdec); _mm512_storeu_ps(Sr +  48, s); p3 = _mm512_fmadd_ps(s, vki, p3);
                            s = _mm512_mul_ps(_mm512_loadu_ps(Sr +  64), vdec); _mm512_storeu_ps(Sr +  64, s); p4 = _mm512_fmadd_ps(s, vki, p4);
                            s = _mm512_mul_ps(_mm512_loadu_ps(Sr +  80), vdec); _mm512_storeu_ps(Sr +  80, s); p5 = _mm512_fmadd_ps(s, vki, p5);
                            s = _mm512_mul_ps(_mm512_loadu_ps(Sr +  96), vdec); _mm512_storeu_ps(Sr +  96, s); p6 = _mm512_fmadd_ps(s, vki, p6);
                            s = _mm512_mul_ps(_mm512_loadu_ps(Sr + 112), vdec); _mm512_storeu_ps(Sr + 112, s); p7 = _mm512_fmadd_ps(s, vki, p7);
                        }
                        __m512 vbt = _mm512_set1_ps(bt);
                        __m512 d0 = _mm512_mul_ps(vbt, _mm512_sub_ps(_mm512_loadu_ps(v_raw +   0), p0));
                        __m512 d1 = _mm512_mul_ps(vbt, _mm512_sub_ps(_mm512_loadu_ps(v_raw +  16), p1));
                        __m512 d2 = _mm512_mul_ps(vbt, _mm512_sub_ps(_mm512_loadu_ps(v_raw +  32), p2));
                        __m512 d3 = _mm512_mul_ps(vbt, _mm512_sub_ps(_mm512_loadu_ps(v_raw +  48), p3));
                        __m512 d4 = _mm512_mul_ps(vbt, _mm512_sub_ps(_mm512_loadu_ps(v_raw +  64), p4));
                        __m512 d5 = _mm512_mul_ps(vbt, _mm512_sub_ps(_mm512_loadu_ps(v_raw +  80), p5));
                        __m512 d6 = _mm512_mul_ps(vbt, _mm512_sub_ps(_mm512_loadu_ps(v_raw +  96), p6));
                        __m512 d7 = _mm512_mul_ps(vbt, _mm512_sub_ps(_mm512_loadu_ps(v_raw + 112), p7));
                        __m512 o0 = _mm512_setzero_ps(), o1 = _mm512_setzero_ps();
                        __m512 o2 = _mm512_setzero_ps(), o3 = _mm512_setzero_ps();
                        __m512 o4 = _mm512_setzero_ps(), o5 = _mm512_setzero_ps();
                        __m512 o6 = _mm512_setzero_ps(), o7 = _mm512_setzero_ps();
                        for (int i = 0; i < dk; i++) {
                            float *Sr = Sh + (size_t)i * 128;
                            __m512 vki = _mm512_set1_ps(kn[i]);
                            __m512 vqi = _mm512_set1_ps(qn[i]);
                            __m512 s;
                            s = _mm512_fmadd_ps(vki, d0, _mm512_loadu_ps(Sr +   0)); _mm512_storeu_ps(Sr +   0, s); o0 = _mm512_fmadd_ps(s, vqi, o0);
                            s = _mm512_fmadd_ps(vki, d1, _mm512_loadu_ps(Sr +  16)); _mm512_storeu_ps(Sr +  16, s); o1 = _mm512_fmadd_ps(s, vqi, o1);
                            s = _mm512_fmadd_ps(vki, d2, _mm512_loadu_ps(Sr +  32)); _mm512_storeu_ps(Sr +  32, s); o2 = _mm512_fmadd_ps(s, vqi, o2);
                            s = _mm512_fmadd_ps(vki, d3, _mm512_loadu_ps(Sr +  48)); _mm512_storeu_ps(Sr +  48, s); o3 = _mm512_fmadd_ps(s, vqi, o3);
                            s = _mm512_fmadd_ps(vki, d4, _mm512_loadu_ps(Sr +  64)); _mm512_storeu_ps(Sr +  64, s); o4 = _mm512_fmadd_ps(s, vqi, o4);
                            s = _mm512_fmadd_ps(vki, d5, _mm512_loadu_ps(Sr +  80)); _mm512_storeu_ps(Sr +  80, s); o5 = _mm512_fmadd_ps(s, vqi, o5);
                            s = _mm512_fmadd_ps(vki, d6, _mm512_loadu_ps(Sr +  96)); _mm512_storeu_ps(Sr +  96, s); o6 = _mm512_fmadd_ps(s, vqi, o6);
                            s = _mm512_fmadd_ps(vki, d7, _mm512_loadu_ps(Sr + 112)); _mm512_storeu_ps(Sr + 112, s); o7 = _mm512_fmadd_ps(s, vqi, o7);
                        }
                        _mm512_storeu_ps(out_h +   0, o0); _mm512_storeu_ps(out_h +  16, o1);
                        _mm512_storeu_ps(out_h +  32, o2); _mm512_storeu_ps(out_h +  48, o3);
                        _mm512_storeu_ps(out_h +  64, o4); _mm512_storeu_ps(out_h +  80, o5);
                        _mm512_storeu_ps(out_h +  96, o6); _mm512_storeu_ps(out_h + 112, o7);
                    } else
#endif
                    {
                        float pred[256];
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

            Q4E_PT(4); // dn_rec
            int wso_qmode = (nb >= 32) ? q4e_mat_qx_mode(&L->wso, vd) : 0;
            Q4eQxView wso_qx = q4e_sh_qx_view(Sc, vd);
            if (wso_qmode) {
                PH_BEGIN(nb, 1)
                if (wso_qmode == 32)
                    q4e_k_prequant32(Sc->dn_out, vd, vd, lo, hi, Sc->sh_qx, vd + 64, Sc->sh_sx, vd >> 5, Sc->sh_sum32, vd >> 5);
                else
                    q4e_k_prequant256(Sc->dn_out, vd, vd, lo, hi, Sc->sh_qx, vd + 64, Sc->sh_sx, vd >> 5,
                                      Sc->sh_sum8, vd >> 3, Sc->sh_sum16, vd >> 4, Sc->sh_sum32, vd >> 5);
                PH_END_NOEPI
            }
            if (lora && lora->out_proj.a) {
                PH_BEGIN(nb * lora->out_proj.rank, 1)
                q4e_lora_proj_a(&lora->out_proj, Sc->dn_out, vd, Sc->lp_lora_h, nb, lo, hi);
                PH_END_NOEPI
            }
            PH_BEGIN((D + 15) / 16, 1)
            int i0 = lo * 16, i1 = hi * 16; if (i1 > D) i1 = D;
            q4e_mat_qx(&L->wso, vd, Sc->dn_out, vd, &wso_qx, wso_qmode, Sc->blk_out, D, nb, i0, i1, tmp);
            if (lora && lora->out_proj.a)
                q4e_lora_add_b(&lora->out_proj, Sc->lp_lora_h, Sc->blk_out, D, nb, i0, i1);
            PH_END_NOEPI
        } else {
            // Full GQA Attention + QSA sparse attention indexer
            const int ai = ai_slot;
            const size_t loff = (size_t)ai * s->kv_len * m->kv_dim;
            void *kl = (char *)s->key_cache + seq_kvb(s, loff, 0);
            void *vl = (char *)s->value_cache + seq_kvb(s, loff, 1);

            int att_qmode = (nb >= 32) ? q4e_mat_qx_mode(&L->wq, D) : 0;
            Q4eQxView att_qx = q4e_sh_qx_view(Sc, D);
            if (att_qmode) {
                PH_BEGIN(nb, 1)
                if (att_qmode == 32)
                    q4e_k_prequant32(Sc->cur, D, D, lo, hi, Sc->sh_qx, D + 64, Sc->sh_sx, D >> 5, Sc->sh_sum32, D >> 5);
                else
                    q4e_k_prequant256(Sc->cur, D, D, lo, hi, Sc->sh_qx, D + 64, Sc->sh_sx, D >> 5,
                                      Sc->sh_sum8, D >> 3, Sc->sh_sum16, D >> 4, Sc->sh_sum32, D >> 5);
                PH_END_NOEPI
            }

            if (lora && lora->q_proj.a) {
                PH_BEGIN(nb * lora->q_proj.rank, 1)
                q4e_lora_proj_a(&lora->q_proj, Sc->cur, D, Sc->lp_lora_h, nb, lo, hi);
                PH_END_NOEPI
            }
            PH_BEGIN((Sc->q_dim + 15) / 16, 1)
            int i0 = lo * 16, i1 = hi * 16; if (i1 > Sc->q_dim) i1 = Sc->q_dim;
            q4e_mat_qx(&L->wq, D, Sc->cur, D, &att_qx, att_qmode, Sc->q_full, Sc->q_dim, nb, i0, i1, tmp);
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
            q4e_mat_qx(&L->wk, D, Sc->cur, D, &att_qx, att_qmode, Sc->k_cur, Sc->kv_dim, nb, i0, i1, tmp);
            q4e_mat_qx(&L->wv, D, Sc->cur, D, &att_qx, att_qmode, Sc->v_cur, Sc->kv_dim, nb, i0, i1, tmp);
            if (lora && lora->k_proj.a)
                q4e_lora_add_b(&lora->k_proj, Sc->lp_lora_h, Sc->k_cur, Sc->kv_dim, nb, i0, i1);
            if (lora && lora->v_proj.a)
                q4e_lora_add_b(&lora->v_proj, Sc->lp_lora_h2, Sc->v_cur, Sc->kv_dim, nb, i0, i1);
            PH_END_NOEPI

            // QK-norm + RoPE + KV store + QSA indexer key update (parallel over tokens)
            const int kpool = L->compress_ratio;
            const int idim = q->idx_head_dim, inh = q->idx_n_head;
            const int max_full_pools = kpool > 0 ? q->idx_top_k / kpool : 0;
            const int pool_cap = s->cap / (kpool > 0 ? kpool : 1) + 1;
            float *raw_base = kpool > 0 ? s->q4e_idx_raw + (size_t)ai * kpool * idim : NULL;
            float *pool_base = kpool > 0 ? s->q4e_idx_pool + (size_t)ai * pool_cap * idim : NULL;

            PH_BEGIN(nb, 1)
            for (int b = lo; b < hi; b++) {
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
            }
            if (kpool > 0 && hi > lo) {
                q4e_mat(&L->idx_k, D, Sc->cur + (size_t)lo * D, D,
                        Sc->idx_k_tmp + (size_t)lo * idim, idim, hi - lo, 0, idim, tmp);
            }
            PH_EPILOGUE
            if (kpool > 0) {
                for (int b = 0; b < nb; b++) {
                    int pos = pos0 + b;
                    int rslot = pos % kpool;
                    float *rdst = raw_base + (size_t)rslot * idim;
                    memcpy(rdst, Sc->idx_k_tmp + (size_t)b * idim, (size_t)idim * sizeof(float));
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
                }
                int max_n_full = (pos0 + nb) / kpool;
                if (max_n_full > max_full_pools && Sc->qsa_cap < max_n_full) {
                    free(Sc->qsa_sc);
                    Sc->qsa_cap = max_n_full + 256;
                    Sc->qsa_sc = malloc((size_t)Sc->nthr * Sc->qsa_cap * sizeof(float));
                }
            }
            PH_END

            // QSA sparse block selection (parallel over tokens, only when sequence exceeds dense window)
            if (kpool > 0 && (pos0 + nb) / kpool > max_full_pools) {
                const int b0_sparse = (max_full_pools + 1) * kpool - 1 - pos0;
                PH_BEGIN(nb, 1)
                int bs = lo > b0_sparse ? lo : b0_sparse;
                if (bs < hi) {
                    q4e_mat(&L->idx_q, D, Sc->cur + (size_t)bs * D, D,
                            Sc->idx_q + (size_t)bs * inh * idim, inh * idim, hi - bs, 0, inh * idim, tmp);
                    float *sc_thr = Sc->qsa_sc ? Sc->qsa_sc + (size_t)(tid < Sc->nthr ? tid : 0) * Sc->qsa_cap : NULL;
                    for (int b = bs; b < hi; b++) {
                        int pos = pos0 + b;
                        int n_full = (pos + 1) / kpool;
                        float cs[256];
                        rope_row(cs, rd, pos, m->rope_log_theta);
                        float *qi = Sc->idx_q + (size_t)b * inh * idim;
                        qk_norm_rope(qi, inh, idim, L->idx_q_norm, idim, cs, rd);
                        if (sc_thr) {
                            q4e_qsa_topk(qi, inh, idim, pool_base, n_full, max_full_pools,
                                         sc_thr, Sc->qsa_sel + (size_t)b * (max_full_pools + 4));
                            Sc->qsa_nsel[b] = max_full_pools;
                        }
                    }
                }
                PH_END_NOEPI
            }

            // Attention across nb * H query heads (shared KV-block 4xkv_mul dense path, or sparse QSA)
            const int all_dense = (kpool <= 0 || (pos0 + nb) / kpool <= max_full_pools);
            if (all_dense && nb > 1 && m->kv_mul <= 32 && hd <= 256) {
                const int bblk = 4;
                const int n_bblk = (nb + bblk - 1) / bblk;
                PH_BEGIN(n_bblk * KV, 1)
                const float scale = m->att_scale;
                const int kv_mul_ = m->kv_mul;
                const int nq_max = bblk * kv_mul_;
                float q_buf[4 * 32 * 256];
                float acc_buf[4 * 32 * 256];
                float m_buf[4 * 32], l_buf[4 * 32];
                for (int it = lo; it < hi; it++) {
                    int bb = it / KV, g = it % KV;
                    int b0 = bb * bblk, b1 = b0 + bblk; if (b1 > nb) b1 = nb;
                    int bn = b1 - b0;
                    int h0 = g * kv_mul_;
                    int nq = bn * kv_mul_;
                    for (int bi = 0; bi < bn; bi++) {
                        int b = b0 + bi;
                        for (int hi_ = 0; hi_ < kv_mul_; hi_++) {
                            int qidx = bi * kv_mul_ + hi_;
                            const float *qh_raw = Sc->q_full + (size_t)b * Sc->q_dim + (size_t)(h0 + hi_) * 2 * hd;
                            float *qd = q_buf + (size_t)qidx * hd;
                            memcpy(qd, qh_raw, (size_t)hd * sizeof(float));
                            if (kv_quant(s->kvt)) {
                                kvq_rot(qd, hd, 0);
                                kvq_scale_by(qd, hd);
                            }
                            memset(acc_buf + (size_t)qidx * hd, 0, (size_t)hd * sizeof(float));
                            m_buf[qidx] = -1e30f;
                            l_buf[qidx] = 0.0f;
                        }
                    }
                    int max_pos = pos0 + b1 - 1;
                    int nblk = max_pos / ATT_P + 1;
                    for (int blk = 0; blk < nblk; blk++) {
                        int p0 = blk * ATT_P;
                        int p1_max = p0 + ATT_P;
                        if (p1_max > max_pos + 1) p1_max = max_pos + 1;
                        const float *kf, *vf;
                        q4e_kv_block(s, hd, KV, loff, g, blk, p1_max - p0, kvf, kvf + (size_t)ATT_P * hd, &kf, &vf);
                        for (int bi = 0; bi < bn; bi++) {
                            int pos = pos0 + b0 + bi;
                            if (p0 > pos) continue;
                            int p1 = p0 + ATT_P;
                            if (p1 > pos + 1) p1 = pos + 1;
                            int np = p1 - p0;
                            for (int hi_ = 0; hi_ < kv_mul_; hi_++) {
                                int qidx = bi * kv_mul_ + hi_;
                                q4e_att_dense_block(q_buf + (size_t)qidx * hd, kf, vf, np, hd, scale,
                                                    acc_buf + (size_t)qidx * hd, &m_buf[qidx], &l_buf[qidx]);
                            }
                        }
                    }
                    for (int bi = 0; bi < bn; bi++) {
                        int b = b0 + bi;
                        for (int hi_ = 0; hi_ < kv_mul_; hi_++) {
                            int qidx = bi * kv_mul_ + hi_;
                            int h = h0 + hi_;
                            float *acc = acc_buf + (size_t)qidx * hd;
                            float inv_l = 1.0f / l_buf[qidx];
                            for (int d = 0; d < hd; d++) acc[d] *= inv_l;
                            if (kv_quant(s->kvt)) {
                                kvq_rot(acc, hd, 1);
                                kvq_scale_by(acc, hd);
                            }
                            const float *gh = Sc->q_full + (size_t)b * Sc->q_dim + (size_t)h * 2 * hd + hd;
                            float *out = Sc->att_out + (size_t)b * H * hd + (size_t)h * hd;
                            for (int d = 0; d < hd; d++) out[d] = acc[d] * q4e_sigmoid(gh[d]);
                        }
                    }
                    (void)nq; (void)nq_max;
                }
                PH_END_NOEPI
            } else {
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
                        q4e_att_dense_block(qh, kf, vf, np, hd, scale, acc, &m_val, &l_val);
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
            }

            int wo_qmode = (nb >= 32) ? q4e_mat_qx_mode(&L->wo, H * hd) : 0;
            Q4eQxView wo_qx = q4e_sh_qx_view(Sc, H * hd);
            if (wo_qmode) {
                PH_BEGIN(nb, 1)
                if (wo_qmode == 32)
                    q4e_k_prequant32(Sc->att_out, H * hd, H * hd, lo, hi, Sc->sh_qx, H * hd + 64, Sc->sh_sx, (H * hd) >> 5, Sc->sh_sum32, (H * hd) >> 5);
                else
                    q4e_k_prequant256(Sc->att_out, H * hd, H * hd, lo, hi, Sc->sh_qx, H * hd + 64, Sc->sh_sx, (H * hd) >> 5,
                                      Sc->sh_sum8, (H * hd) >> 3, Sc->sh_sum16, (H * hd) >> 4, Sc->sh_sum32, (H * hd) >> 5);
                PH_END_NOEPI
            }
            if (lora && lora->o_proj.a) {
                PH_BEGIN(nb * lora->o_proj.rank, 1)
                q4e_lora_proj_a(&lora->o_proj, Sc->att_out, H * hd, Sc->lp_lora_h, nb, lo, hi);
                PH_END_NOEPI
            }
            PH_BEGIN((D + 15) / 16, 1)
            int i0 = lo * 16, i1 = hi * 16; if (i1 > D) i1 = D;
            q4e_mat_qx(&L->wo, H * hd, Sc->att_out, H * hd, &wo_qx, wo_qmode, Sc->blk_out, D, nb, i0, i1, tmp);
            if (lora && lora->o_proj.a)
                q4e_lora_add_b(&lora->o_proj, Sc->lp_lora_h, Sc->blk_out, D, nb, i0, i1);
            PH_END_NOEPI
        }

        // ---- 1d. HC Combine (hc_attn) + HC Mix (hc_ffn)
        Q4E_PT(L->is_recr ? 5 : 6); // 5=dn_wso, 6=qsa_all
        Q4E_QINV();
        {
            const Q4eHc *H_ = &L->hc_ffn;
            const QuantizedTensor *wd = H_->down_inject.b ? &H_->down_inject : &H_->down;
            int hc_qmode = (nb >= 32) ? q4e_mat_qx_mode(wd, hc_dim) : 0;
            Q4eQxView hc_qx = q4e_sh_qx_view(Sc, hc_dim);
            PH_BEGIN(nb, 1)
            for (int b = lo; b < hi; b++) {
                const float *bo = Sc->blk_out + (size_t)b * D;
                for (int st = 0; st < hc; st++) {
                    float w = 2.0f * q4e_sigmoid(Sc->hc_inj[(size_t)b * hc + st]);
                    float *rh = Sc->res_hc + (size_t)b * hc_dim + (size_t)st * D;
                    for (int i = 0; i < D; i++) rh[i] += bo[i] * w;
                    ink_rms_w(Sc->xn + (size_t)b * hc_dim + (size_t)st * D, rh, H_->norm + (size_t)st * D, D);
                }
            }
            if (hc_qmode == 32)
                q4e_k_prequant32(Sc->xn, hc_dim, hc_dim, lo, hi, Sc->sh_qx, hc_dim + 64, Sc->sh_sx, hc_dim >> 5, Sc->sh_sum32, hc_dim >> 5);
            else if (hc_qmode == 256)
                q4e_k_prequant256(Sc->xn, hc_dim, hc_dim, lo, hi, Sc->sh_qx, hc_dim + 64, Sc->sh_sx, hc_dim >> 5,
                                  Sc->sh_sum8, hc_dim >> 3, Sc->sh_sum16, hc_dim >> 4, Sc->sh_sum32, hc_dim >> 5);
            PH_END_NOEPI

            PH_BEGIN((hc_lr + 15) / 16, 1)
            int i0 = lo * 16, i1 = hi * 16; if (i1 > hc_lr) i1 = hc_lr;
            q4e_mat_qx(wd, hc_dim, Sc->xn, hc_dim, &hc_qx, hc_qmode, Sc->hc_lo, hc_lr, nb, i0, i1, tmp);
            for (int b = 0; b < nb; b++) {
                float *row = Sc->hc_lo + (size_t)b * hc_lr;
                for (int i = i0; i < i1; i++) row[i] = q4e_silu(row[i] * inv_hc);
            }
            PH_END_NOEPI

            int up_qmode = (nb >= 32 && hc_lr <= Sc->moe_qx_k) ? q4e_mat_qx_mode(&H_->up, hc_lr) : 0;
            Q4eQxView up_qx = q4e_moe_qx_view(Sc, hc_lr, 0);
            if (up_qmode) {
                PH_BEGIN(nb, 1)
                if (up_qmode == 32)
                    q4e_k_prequant32(Sc->hc_lo, hc_lr, hc_lr, lo, hi, Sc->moe_qx, hc_lr + 64, Sc->moe_sx, hc_lr >> 5, Sc->moe_sum32, hc_lr >> 5);
                else
                    q4e_k_prequant256(Sc->hc_lo, hc_lr, hc_lr, lo, hi, Sc->moe_qx, hc_lr + 64, Sc->moe_sx, hc_lr >> 5,
                                      NULL, 0, Sc->moe_sum16, hc_lr >> 4, Sc->moe_sum32, hc_lr >> 5);
                PH_END_NOEPI
            }

            PH_BEGIN((hc_dim + 15) / 16, 1)
            int i0 = lo * 16, i1 = hi * 16; if (i1 > hc_dim) i1 = hc_dim;
            q4e_mat_qx(&H_->up, hc_lr, Sc->hc_lo, hc_lr, &up_qx, up_qmode, Sc->hc_gate, hc_dim, nb, i0, i1, tmp);
            PH_END_NOEPI

            PH_BEGIN(nb, 1)
            for (int b = lo; b < hi; b++)
                q4e_hc_mix_row(Sc->xn + (size_t)b * hc_dim, Sc->hc_gate + (size_t)b * hc_dim,
                               Sc->cur + (size_t)b * D, D, hc, inv_hc);
            if (hi > lo) {
                int nloc = hi - lo;
                const float *xn_lo = Sc->xn + (size_t)lo * hc_dim;
                float *inj_lo = Sc->hc_inj + (size_t)lo * hc;
                Q4eQxView hc_qx_lo = {
                    hc_qx.qx + (size_t)lo * hc_qx.qx_stride, hc_qx.sx + (size_t)lo * hc_qx.sx_stride,
                    hc_qx.sumx16 + (size_t)lo * hc_qx.s16_stride, hc_qx.sumx32 + (size_t)lo * hc_qx.s32_stride,
                    hc_qx.qx_stride, hc_qx.sx_stride, hc_qx.s16_stride, hc_qx.s32_stride
                };
                if (H_->down_inject.b) {
                    q4e_mat_qx(&H_->down_inject, hc_dim, xn_lo, hc_dim, &hc_qx_lo, hc_qmode, inj_lo - hc_lr, hc, nloc,
                               hc_lr, hc_lr + hc, tmp);
                } else {
                    q4e_mat_qx(&H_->inject, hc_dim, xn_lo, hc_dim, &hc_qx_lo, hc_qmode, inj_lo, hc, nloc, 0, hc, tmp);
                }
                for (int b = 0; b < nloc; b++) {
                    float *inj = inj_lo + (size_t)b * hc;
                    for (int st = 0; st < hc; st++) inj[st] *= inv_hc;
                }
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
            for (int e = i0; e < i1; e++) {
                const float *re = rp + (size_t)e * D;
                int b = 0;
#ifdef __AVX512F__
                for (; b + 8 <= nb; b += 8) {
                    const float *x0 = Sc->cur + (size_t)(b + 0) * D;
                    const float *x1 = Sc->cur + (size_t)(b + 1) * D;
                    const float *x2 = Sc->cur + (size_t)(b + 2) * D;
                    const float *x3 = Sc->cur + (size_t)(b + 3) * D;
                    const float *x4 = Sc->cur + (size_t)(b + 4) * D;
                    const float *x5 = Sc->cur + (size_t)(b + 5) * D;
                    const float *x6 = Sc->cur + (size_t)(b + 6) * D;
                    const float *x7 = Sc->cur + (size_t)(b + 7) * D;
                    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
                    __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
                    __m512 a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps();
                    __m512 a6 = _mm512_setzero_ps(), a7 = _mm512_setzero_ps();
                    int d = 0;
                    for (; d + 16 <= D; d += 16) {
                        __m512 w = _mm512_loadu_ps(re + d);
                        a0 = _mm512_fmadd_ps(w, _mm512_loadu_ps(x0 + d), a0);
                        a1 = _mm512_fmadd_ps(w, _mm512_loadu_ps(x1 + d), a1);
                        a2 = _mm512_fmadd_ps(w, _mm512_loadu_ps(x2 + d), a2);
                        a3 = _mm512_fmadd_ps(w, _mm512_loadu_ps(x3 + d), a3);
                        a4 = _mm512_fmadd_ps(w, _mm512_loadu_ps(x4 + d), a4);
                        a5 = _mm512_fmadd_ps(w, _mm512_loadu_ps(x5 + d), a5);
                        a6 = _mm512_fmadd_ps(w, _mm512_loadu_ps(x6 + d), a6);
                        a7 = _mm512_fmadd_ps(w, _mm512_loadu_ps(x7 + d), a7);
                    }
                    float s0 = _mm512_reduce_add_ps(a0), s1 = _mm512_reduce_add_ps(a1);
                    float s2 = _mm512_reduce_add_ps(a2), s3 = _mm512_reduce_add_ps(a3);
                    float s4 = _mm512_reduce_add_ps(a4), s5 = _mm512_reduce_add_ps(a5);
                    float s6 = _mm512_reduce_add_ps(a6), s7 = _mm512_reduce_add_ps(a7);
                    for (; d < D; d++) {
                        float w = re[d];
                        s0 += w * x0[d]; s1 += w * x1[d]; s2 += w * x2[d]; s3 += w * x3[d];
                        s4 += w * x4[d]; s5 += w * x5[d]; s6 += w * x6[d]; s7 += w * x7[d];
                    }
                    Sc->router_lg[(size_t)(b + 0) * E + e] = s0;
                    Sc->router_lg[(size_t)(b + 1) * E + e] = s1;
                    Sc->router_lg[(size_t)(b + 2) * E + e] = s2;
                    Sc->router_lg[(size_t)(b + 3) * E + e] = s3;
                    Sc->router_lg[(size_t)(b + 4) * E + e] = s4;
                    Sc->router_lg[(size_t)(b + 5) * E + e] = s5;
                    Sc->router_lg[(size_t)(b + 6) * E + e] = s6;
                    Sc->router_lg[(size_t)(b + 7) * E + e] = s7;
                }
#endif
                for (; b < nb; b++)
                    Sc->router_lg[(size_t)b * E + e] = rq_dot16(re, Sc->cur + (size_t)b * D, D);
            }
            if (lo == 0) {
                for (int b = 0; b < nb; b++)
                    Sc->sh_gw[b] = q4e_sigmoid(rq_dot16(L->sh_gate_inp, Sc->cur + (size_t)b * D, D));
            }
            if (lora && lora->router.a)
                q4e_lora_add_b(&lora->router, Sc->lp_lora_h, Sc->router_lg, E, nb, i0, i1);
            PH_END_NOEPI

            // Softmax + top-K_u + renorm (and build expert grouping when nb > 1 in epilogue)
            const QuantizedTensor *gu_gw = L->exps_fused ? &L->gate_up_exps : &L->gate_exps;
            const QuantizedTensor *gu_uw = L->exps_fused ? &L->gate_up_exps : &L->up_exps;
            const int gu_gm = (nb >= 32) ? q4e_mat_qx_mode(gu_gw, D) : 0;
            const int gu_um = (nb >= 32) ? q4e_mat_qx_mode(gu_uw, D) : 0;
            const int gu_qmode = (gu_gm > 0 && gu_gm == gu_um) ? gu_gm : 0;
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
            if (gu_qmode == 32) {
                q4e_k_prequant32(Sc->cur, D, D, lo, hi, Sc->sh_qx, D + 64, Sc->sh_sx, D >> 5, Sc->sh_sum32, D >> 5);
            } else if (gu_qmode == 256) {
                q4e_k_prequant256(Sc->cur, D, D, lo, hi, Sc->sh_qx, D + 64, Sc->sh_sx, D >> 5,
                                  NULL, 0, Sc->sh_sum16, D >> 4, Sc->sh_sum32, D >> 5);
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
                        if (!gu_qmode)
                            memcpy(Sc->moe_xin + (size_t)gi * D, xb, (size_t)D * sizeof(float));
                    }
                }
            }
            PH_END

            if (gu_qmode) {
                const int qxs = D + 64, sxs = D >> 5, s16s = D >> 4, s32s = D >> 5;
                PH_BEGIN(nb * K_u, 1)
                for (int gi = lo; gi < hi; gi++) {
                    int b = Sc->grp_tok[gi];
                    memcpy(Sc->moe_qx + (size_t)gi * qxs, Sc->sh_qx + (size_t)b * qxs, (size_t)D * sizeof(int8_t));
                    memcpy(Sc->moe_sx + (size_t)gi * sxs, Sc->sh_sx + (size_t)b * sxs, (size_t)sxs * sizeof(float));
                    if (gu_qmode == 256)
                        memcpy(Sc->moe_sum16 + (size_t)gi * s16s, Sc->sh_sum16 + (size_t)b * s16s, (size_t)s16s * sizeof(int32_t));
                    memcpy(Sc->moe_sum32 + (size_t)gi * s32s, Sc->sh_sum32 + (size_t)b * s32s, (size_t)s32s * sizeof(int32_t));
                }
                PH_END_NOEPI
            }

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

            Q4E_PT(7); // hc_ffn + moe_route + pack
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
                            const uint8_t *ekp = L->gate_up_exps.kp ? q4e_rp_expert_ptr(L->gate_up_exps.kp, L->gate_up_exps.type, 2 * I, D, e) : NULL;
                            if (ekp && q4e_rp_dispatch(L->gate_up_exps.type, ekp, D, xb, 0, gbuf - i0, 0, 1, i0, i1) &&
                                       q4e_rp_dispatch(L->gate_up_exps.type, ekp, D, xb, 0, ubuf - (I + i0), 0, 1, I + i0, I + i1)) {
                                // done via repacked tiles
                            } else {
                                const uint8_t *eb = q4e_expert_rows(&L->gate_up_exps, 2 * I, D, e);
                                size_t rb = q4e_row_bytes(L->gate_up_exps.type, D);
                                q4e_mat_raw(L->gate_up_exps.type, eb, rb, D, xb, 0, gbuf - i0, 0, 1, i0, i1, tmp);
                                q4e_mat_raw(L->gate_up_exps.type, eb, rb, D, xb, 0, ubuf - (I + i0), 0, 1, I + i0, I + i1, tmp);
                            }
                        } else {
                            const uint8_t *gkp = L->gate_exps.kp ? q4e_rp_expert_ptr(L->gate_exps.kp, L->gate_exps.type, I, D, e) : NULL;
                            const uint8_t *ukp = L->up_exps.kp   ? q4e_rp_expert_ptr(L->up_exps.kp,   L->up_exps.type,   I, D, e) : NULL;
                            if (!gkp || !q4e_rp_dispatch(L->gate_exps.type, gkp, D, xb, 0, gbuf - i0, 0, 1, i0, i1)) {
                                const uint8_t *gb = q4e_expert_rows(&L->gate_exps, I, D, e);
                                q4e_mat_raw(L->gate_exps.type, gb, q4e_row_bytes(L->gate_exps.type, D), D,
                                            xb, 0, gbuf - i0, 0, 1, i0, i1, tmp);
                            }
                            if (!ukp || !q4e_rp_dispatch(L->up_exps.type, ukp, D, xb, 0, ubuf - i0, 0, 1, i0, i1)) {
                                const uint8_t *ub = q4e_expert_rows(&L->up_exps, I, D, e);
                                q4e_mat_raw(L->up_exps.type, ub, q4e_row_bytes(L->up_exps.type, D), D,
                                            xb, 0, ubuf - i0, 0, 1, i0, i1, tmp);
                            }
                        }
                        float *ho = Sc->moe_h + (size_t)slot * I + i0;
                        q4e_silu_mul_row(gbuf, ubuf, ho, i1 - i0);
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
                        q4e_silu_mul_row(gbuf, ubuf, ho, i1 - i0);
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
                    const uint8_t *dkp = L->down_exps.kp ? q4e_rp_expert_ptr(L->down_exps.kp, L->down_exps.type, D, I, e) : NULL;
                    const float *hb = Sc->moe_h + (size_t)slot * I;
                    for (int j0 = i0; j0 < i1; j0 += 16) {
                        int j1 = j0 + 16 < i1 ? j0 + 16 : i1;
                        if (!dkp || !q4e_rp_dispatch(L->down_exps.type, dkp, I, hb, 0, obuf - j0, 0, 1, j0, j1))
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
                        const uint8_t *gkp = L->exps_fused
                            ? (L->gate_up_exps.kp ? q4e_rp_expert_ptr(L->gate_up_exps.kp, gt, 2 * I, D, e) : NULL)
                            : (L->gate_exps.kp    ? q4e_rp_expert_ptr(L->gate_exps.kp,    gt, I, D, e) : NULL);
                        const uint8_t *ukp = L->exps_fused
                            ? gkp
                            : (L->up_exps.kp      ? q4e_rp_expert_ptr(L->up_exps.kp,      ut, I, D, e) : NULL);
                        for (int g0 = 0; g0 < m_cnt; g0 += 64) {
                            int gn = m_cnt - g0 < 64 ? m_cnt - g0 : 64;
                            if (gu_qmode) {
                                Q4eQxView Vg = q4e_moe_qx_view(Sc, D, goff + g0);
                                if (!gkp || !q4e_rp_dispatch_qx(gt, gkp, D, &Vg, gbuf - i0, 32, gn, i0, i1))
                                    q4e_k_dispatch_qx(gt, gb, grb, D, &Vg, gbuf - i0, 32, gn, i0, i1);
                                if (!ukp || !q4e_rp_dispatch_qx(ut, ukp, D, &Vg, ubuf - (uoff + i0), 32, gn, uoff + i0, uoff + i1))
                                    q4e_k_dispatch_qx(ut, ub, urb, D, &Vg, ubuf - (uoff + i0), 32, gn, uoff + i0, uoff + i1);
                            } else {
                                const float *xg = Sc->moe_xin + (size_t)(goff + g0) * D;
                                if (!gkp || !q4e_rp_dispatch(gt, gkp, D, xg, D, gbuf - i0, 32, gn, i0, i1))
                                    q4e_mat_raw(gt, gb, grb, D, xg, D, gbuf - i0, 32, gn, i0, i1, tmp);
                                if (!ukp || !q4e_rp_dispatch(ut, ukp, D, xg, D, ubuf - (uoff + i0), 32, gn, uoff + i0, uoff + i1))
                                    q4e_mat_raw(ut, ub, urb, D, xg, D, ubuf - (uoff + i0), 32, gn, uoff + i0, uoff + i1, tmp);
                            }
                            for (int gg = 0; gg < gn; gg++) {
                                float *ho = Sc->moe_h + (size_t)(goff + g0 + gg) * I + i0;
                                q4e_silu_mul_row(gbuf + gg * 32, ubuf + gg * 32, ho, i1 - i0);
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
                                q4e_silu_mul_row(gbuf + bb * 16, ubuf + bb * 16, ho, i1 - i0);
                            }
                        }
                    }
                }
                PH_END_NOEPI

                Q4E_PT(8); // moe_gu
                const int dn_qmode = (nb >= 32) ? q4e_mat_qx_mode(&L->down_exps, I) : 0;
                if (dn_qmode) {
                    PH_BEGIN(nb * K_u, 1)
                    if (dn_qmode == 32)
                        q4e_k_prequant32(Sc->moe_h, I, I, lo, hi, Sc->moe_qx, I + 64, Sc->moe_sx, I >> 5, Sc->moe_sum32, I >> 5);
                    else
                        q4e_k_prequant256(Sc->moe_h, I, I, lo, hi, Sc->moe_qx, I + 64, Sc->moe_sx, I >> 5,
                                          NULL, 0, Sc->moe_sum16, I >> 4, Sc->moe_sum32, I >> 5);
                    PH_END_NOEPI
                }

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
                        const uint8_t *dkp = L->down_exps.kp ? q4e_rp_expert_ptr(L->down_exps.kp, L->down_exps.type, D, I, e) : NULL;
                        if (dn_qmode) {
                            Q4eQxView Vd = q4e_moe_qx_view(Sc, I, goff);
                            if (!dkp || !q4e_rp_dispatch_qx(L->down_exps.type, dkp, I, &Vd,
                                                            Sc->moe_yout + (size_t)goff * D, D, m_cnt, i0, i1))
                                q4e_k_dispatch_qx(L->down_exps.type, db, drb, I, &Vd,
                                                  Sc->moe_yout + (size_t)goff * D, D, m_cnt, i0, i1);
                        } else {
                            if (!dkp || !q4e_rp_dispatch(L->down_exps.type, dkp, I,
                                                         Sc->moe_h + (size_t)goff * I, I,
                                                         Sc->moe_yout + (size_t)goff * D, D, m_cnt, i0, i1))
                                q4e_mat_raw(L->down_exps.type, db, drb, I,
                                            Sc->moe_h + (size_t)goff * I, I,
                                            Sc->moe_yout + (size_t)goff * D, D, m_cnt, i0, i1, tmp);
                        }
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
                Q4E_PT(9); // moe_dn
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
        Q4E_PT(10); // moe_scatter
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

    if (prof) {
        Q4E_PT(11); // head + hc_ffn_end
        double tot = 0; for (int i = 0; i < 12; i++) tot += pt[i];
        static const char *pn[12] = {"ple","hc_attn","dn_proj","dn_conv","dn_rec","dn_wso","qsa_all","hc_ffn+rt","moe_gu","moe_dn","scatter","head+end"};
        fprintf(stderr, "[q4e-prof nb=%d tot=%.1fms]", nb, tot * 1e3);
        for (int i = 0; i < 12; i++) fprintf(stderr, " %s=%.0fms(%.0f%%)", pn[i], pt[i]*1e3, 100.0*pt[i]/tot);
        fprintf(stderr, "\n");
    }
    #undef Q4E_PT
    return RQ_OK;
}

#endif // GWENEDEG_Q4E_H
