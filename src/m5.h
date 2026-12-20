/* Mistral 5 / NemoChonk (arch nemochonk): full forward pass
 * (3-stream Wide Residual, Gated DeltaProduct P=3 linear attention,
 *  NoPE Sparse MQA + DSA Lightning Indexer, Dense FFN / Latent Shortcut MoE
 *  with tanh-clamped ReLU^2, and MTP draft layer).
 * Included by layers.h (same translation unit as forward.c) right after q4e.h.
 * Reuses q4e_mat / q4e_dq_row / q4e_row_bytes / q4e_expert_rows / q4e_kv_dequant_slice
 * and rq_dot16 for bit-exact AVX-512, AVX2, and generic execution.
 */
#ifndef GWENEDEG_M5_H
#define GWENEDEG_M5_H

#include "m5_model.h"

typedef struct M5Scratch {
    int nb;
    int nthr;
    int dim, n_stream, vdim, conv_dim, q_dim, hd;
    int max_ff, max_ef, latent_size, n_experts, n_used;
    int idx_n_head, idx_head_dim, idx_top_k;

    float *streams;    // [nb, n_stream, dim] (or [nb, dim] for MTP)
    float *cur;        // [nb, dim]
    float *shortcut;   // [nb, dim] (pre-mixer read for Latent Shortcut MoE)
    float *blk_out;    // [nb, dim]
    float *mtp_eh;     // [nb, 2 * dim] (MTP only)

    // GDP linear attention
    float *qkv;        // [nb, conv_dim] = [q (h*d) | k (r*h*d) | v (r*h*v)]
    float *z;          // [nb, vdim]
    float *alpha;      // [nb, h]
    float *beta;       // [nb, r * h]
    float *dn_out;     // [nb, vdim]

    // NoPE Sparse MQA + DSA Lightning Indexer
    float *q_att;      // [nb, H * hd]
    float *k_att;      // [nb, hd]
    float *v_att;      // [nb, hd]
    float *att_out;    // [nb, H * hd]
    float *idx_q_in;   // [nb, dim]
    float *idx_q;      // [nb, idx_n_head * idx_head_dim]
    float *idx_k_tmp;  // [nb, idx_head_dim]
    float *idx_w;      // [nb, idx_n_head]
    int   *idx_sel;    // [nb, idx_top_k] sorted top-k positions when sparse
    int   *idx_nsel;   // [nb] 0 = dense, else idx_top_k
    float *idx_sc;     // [nthr, idx_sc_cap] per-thread score scratch (grown on demand)
    int    idx_sc_cap;

    // Dense FFN & Latent Shortcut MoE
    float *ff_h;       // [nb, max(max_ff, max_ef)] (dense FFN or shared expert hidden)
    float *sh_out;     // [nb, dim]
    float *router_lg;  // [nb, n_experts]
    int   *topk_id;    // [nb, n_used]
    float *topk_w;     // [nb, n_used]
    float *topk_sel;   // [nb, n_used] biased router scores during selection
    float *lat_in;     // [nb, latent_size]
    float *lat_out;    // [nb, latent_size]
    // Batched MoE expert grouping
    int   *exp_cnt;    // [n_experts]
    int   *exp_off;    // [n_experts + 1]
    int   *act_exp;    // [n_experts]
    int    n_act_exp;
    int   *grp_tok;    // [nb * n_used]
    int   *bs_to_grp;  // [nb * n_used]
    float *moe_xin;    // [nb * n_used, latent_size]
    float *moe_h;      // [nb * n_used, max_ef]
    float *moe_yout;   // [nb * n_used, latent_size]
    // Shared INT8 pre-quantization scratch for MoE experts (MXFP4 / Q8_0 32-block)
    int8_t  *moe_qx;     // [nb * n_used, latent_size + 64]
    float   *moe_sx;     // [nb * n_used, (latent_size + 31) / 32]
    int32_t *moe_s32;    // [nb * n_used, (latent_size + 31) / 32]
    int8_t  *moe_h_qx;   // [nb * n_used, max_ef + 64]
    float   *moe_h_sx;   // [nb * n_used, (max_ef + 31) / 32]
    int32_t *moe_h_s32;  // [nb * n_used, (max_ef + 31) / 32]

    // Per-thread scratch (dequant tmp row + KV slice)
    float *thr_tmp;    // [nthr, tmp_stride]
    size_t tmp_stride;
} M5Scratch;

static void m5_scratch_free(M5Scratch *S) {
    if (!S) return;
    free(S->streams); free(S->cur); free(S->shortcut); free(S->blk_out); free(S->mtp_eh);
    free(S->qkv); free(S->z); free(S->alpha); free(S->beta); free(S->dn_out);
    free(S->q_att); free(S->k_att); free(S->v_att); free(S->att_out);
    free(S->idx_q_in); free(S->idx_q); free(S->idx_k_tmp); free(S->idx_w);
    free(S->idx_sel); free(S->idx_nsel); free(S->idx_sc);
    free(S->ff_h); free(S->sh_out);
    free(S->router_lg); free(S->topk_id); free(S->topk_w); free(S->topk_sel);
    free(S->lat_in); free(S->lat_out);
    free(S->exp_cnt); free(S->exp_off); free(S->act_exp);
    free(S->grp_tok); free(S->bs_to_grp);
    free(S->moe_xin); free(S->moe_h); free(S->moe_yout);
    free(S->moe_qx); free(S->moe_sx); free(S->moe_s32);
    free(S->moe_h_qx); free(S->moe_h_sx); free(S->moe_h_s32);
    free(S->thr_tmp);
    free(S);
}

static M5Scratch *m5_scratch_ensure(RqCtx *c, int nb) {
    const RqModel *m = c->m;
    const Config *p = &m->config;
    const Hybrid *hy = &m->hy;
    const M5Model *q = m->m5;
    int nthr = rq_nthreads();
    if (nthr < 1) nthr = 1;
    M5Scratch *S = c->m5;
    if (S && S->nb >= nb && S->nthr >= nthr) return S;
    m5_scratch_free(S);
    c->m5 = NULL;

    S = calloc(1, sizeof(*S));
    if (!S) return NULL;
    S->nb = nb;
    S->nthr = nthr;
    S->dim = p->dim;
    S->n_stream = q->n_stream;
    S->vdim = hy->on ? hy->vdim : 1;
    S->conv_dim = hy->on ? hy->conv_dim : 1;
    S->q_dim = p->n_heads * p->head_dim;
    S->hd = p->head_dim;
    S->max_ff = q->max_n_ff > 0 ? q->max_n_ff : 1;
    S->max_ef = q->max_n_ff_exp > 0 ? q->max_n_ff_exp : 1;
    S->latent_size = q->moe_latent_size;
    S->n_experts = q->n_experts;
    S->n_used = q->n_used;
    S->idx_n_head = q->idx_n_head;
    S->idx_head_dim = q->idx_head_dim;
    S->idx_top_k = q->idx_top_k;

    int ff_max = S->max_ff > S->max_ef ? S->max_ff : S->max_ef;
    size_t tmp_k = (size_t)2 * S->dim;
    if ((size_t)S->vdim > tmp_k) tmp_k = (size_t)S->vdim;
    if ((size_t)S->q_dim > tmp_k) tmp_k = (size_t)S->q_dim;
    if ((size_t)ff_max > tmp_k) tmp_k = (size_t)ff_max;
    if ((size_t)S->latent_size > tmp_k) tmp_k = (size_t)S->latent_size;
    S->tmp_stride = (tmp_k + 63) & ~(size_t)63;

    int h_ssm = hy->on ? hy->nk : 1;
    int r_ssm = q->ssm_householder;

    S->streams   = malloc((size_t)nb * S->n_stream * S->dim * sizeof(float));
    S->cur       = malloc((size_t)nb * S->dim * sizeof(float));
    S->shortcut  = malloc((size_t)nb * S->dim * sizeof(float));
    S->blk_out   = malloc((size_t)nb * S->dim * sizeof(float));
    S->mtp_eh    = malloc((size_t)nb * 2 * S->dim * sizeof(float));

    S->qkv       = malloc((size_t)nb * S->conv_dim * sizeof(float));
    S->z         = malloc((size_t)nb * S->vdim * sizeof(float));
    S->alpha     = malloc((size_t)nb * h_ssm * sizeof(float));
    S->beta      = malloc((size_t)nb * r_ssm * h_ssm * sizeof(float));
    S->dn_out    = malloc((size_t)nb * S->vdim * sizeof(float));

    S->q_att     = malloc((size_t)nb * S->q_dim * sizeof(float));
    S->k_att     = malloc((size_t)nb * S->hd * sizeof(float));
    S->v_att     = malloc((size_t)nb * S->hd * sizeof(float));
    S->att_out   = malloc((size_t)nb * S->q_dim * sizeof(float));
    S->idx_q_in  = malloc((size_t)nb * S->dim * sizeof(float));
    S->idx_q     = malloc((size_t)nb * S->idx_n_head * S->idx_head_dim * sizeof(float));
    S->idx_k_tmp = malloc((size_t)nb * S->idx_head_dim * sizeof(float));
    S->idx_w     = malloc((size_t)nb * S->idx_n_head * sizeof(float));
    S->idx_sel   = malloc((size_t)nb * S->idx_top_k * sizeof(int));
    S->idx_nsel  = malloc((size_t)nb * sizeof(int));

    S->ff_h      = malloc((size_t)nb * ff_max * sizeof(float));
    S->sh_out    = malloc((size_t)nb * S->dim * sizeof(float));
    S->router_lg = malloc((size_t)nb * S->n_experts * sizeof(float));
    S->topk_id   = malloc((size_t)nb * S->n_used * sizeof(int));
    S->topk_w    = malloc((size_t)nb * S->n_used * sizeof(float));
    S->topk_sel  = malloc((size_t)nb * S->n_used * sizeof(float));
    S->lat_in    = malloc((size_t)nb * S->latent_size * sizeof(float));
    S->lat_out   = malloc((size_t)nb * S->latent_size * sizeof(float));

    S->exp_cnt   = malloc((size_t)S->n_experts * sizeof(int));
    S->exp_off   = malloc((size_t)(S->n_experts + 1) * sizeof(int));
    S->act_exp   = malloc((size_t)S->n_experts * sizeof(int));
    S->grp_tok   = malloc((size_t)nb * S->n_used * sizeof(int));
    S->bs_to_grp = malloc((size_t)nb * S->n_used * sizeof(int));
    S->moe_xin   = malloc((size_t)nb * S->n_used * S->latent_size * sizeof(float));
    S->moe_h     = malloc((size_t)nb * S->n_used * S->max_ef * sizeof(float));
    S->moe_yout  = malloc((size_t)nb * S->n_used * S->latent_size * sizeof(float));
    size_t m_rows = (size_t)nb * (size_t)S->n_used;
    size_t l_ng = (size_t)((S->latent_size + 31) / 32);
    size_t e_ng = (size_t)((S->max_ef + 31) / 32);
    S->moe_qx    = malloc(m_rows * (size_t)(S->latent_size + 64));
    S->moe_sx    = malloc(m_rows * (l_ng ? l_ng : 1) * sizeof(float));
    S->moe_s32   = malloc(m_rows * (l_ng ? l_ng : 1) * sizeof(int32_t));
    S->moe_h_qx  = malloc(m_rows * (size_t)(S->max_ef + 64));
    S->moe_h_sx  = malloc(m_rows * (e_ng ? e_ng : 1) * sizeof(float));
    S->moe_h_s32 = malloc(m_rows * (e_ng ? e_ng : 1) * sizeof(int32_t));

    S->thr_tmp   = malloc((size_t)nthr * S->tmp_stride * sizeof(float));

    if (!S->streams || !S->cur || !S->shortcut || !S->blk_out || !S->mtp_eh ||
        !S->qkv || !S->z || !S->alpha || !S->beta || !S->dn_out ||
        !S->q_att || !S->k_att || !S->v_att || !S->att_out ||
        !S->idx_q_in || !S->idx_q || !S->idx_k_tmp || !S->idx_w ||
        !S->idx_sel || !S->idx_nsel ||
        !S->ff_h || !S->sh_out || !S->router_lg || !S->topk_id || !S->topk_w || !S->topk_sel ||
        !S->lat_in || !S->lat_out ||
        !S->exp_cnt || !S->exp_off || !S->act_exp || !S->grp_tok || !S->bs_to_grp ||
        !S->moe_xin || !S->moe_h || !S->moe_yout ||
        !S->moe_qx || !S->moe_sx || !S->moe_s32 ||
        !S->moe_h_qx || !S->moe_h_sx || !S->moe_h_s32 || !S->thr_tmp) {
        m5_scratch_free(S);
        return NULL;
    }
    c->m5 = S;
    return S;
}

static int m5_seq_ensure(RqSeq *s) {
    const RqModel *m = s->m;
    const M5Model *q = m->m5;
    if (m->n_kvs <= 0) return RQ_OK;
    size_t need = (size_t)m->n_kvs * (size_t)s->cap * (size_t)q->idx_head_dim;
    if (s->m5_idx_k && s->m5_idx_k_n >= need) return RQ_OK;
    free(s->m5_idx_k);
    s->m5_idx_k = calloc(need ? need : 1, sizeof(uint16_t));
    if (!s->m5_idx_k) { s->m5_idx_k_n = 0; return RQ_ERR_NOMEM; }
    s->m5_idx_k_n = need;
    return RQ_OK;
}

static int m5_seq_copy_idx(RqSeq *dst, const RqSeq *src, int n) {
    int e = m5_seq_ensure(dst);
    if (e != RQ_OK) return e;
    int id = src->m->m5->idx_head_dim;
    for (int al = 0; al < src->m->n_kvs; al++) {
        memcpy(dst->m5_idx_k + (size_t)al * (size_t)dst->cap * (size_t)id,
               src->m5_idx_k + (size_t)al * (size_t)src->cap * (size_t)id,
               (size_t)n * (size_t)id * sizeof(uint16_t));
    }
    return RQ_OK;
}

static inline float *m5_ck_dst(const RqSeq *s, int li, int pos) {
    for (int i = 0; i < s->ckw.n; i++)
        if (s->ckw.at[i] == pos + 1)
            return s->ckw.st[i] + (size_t)li * s->m->ssm_layer;
    return NULL;
}

static int m5_phases(const RqModel *m, int has_logits) {
    return 16 + m->config.n_layers * 16 + (has_logits ? 2 : 0);
}

static inline void m5_rmsnorm(float *dst, const float *src, const float *w, int n, float eps) {
    float ss = rq_dot16(src, src, n);
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    if (w) {
        for (int i = 0; i < n; i++) dst[i] = src[i] * inv * w[i];
    } else {
        for (int i = 0; i < n; i++) dst[i] = src[i] * inv;
    }
}

static inline void m5_layernorm(float *dst, const float *src, const float *w, const float *b, int n, float eps) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += (double)src[i];
    float mean = (float)(sum / (double)n);
    double var = 0.0;
    for (int i = 0; i < n; i++) {
        float d = src[i] - mean;
        var += (double)d * (double)d;
    }
    float inv = 1.0f / sqrtf((float)(var / (double)n) + eps);
    for (int i = 0; i < n; i++)
        dst[i] = (src[i] - mean) * inv * w[i] + b[i];
}

static inline float m5_clamped_relu2(float x, float limit) {
    float y = limit * tanhf(x / limit);
    if (y <= 0.0f) return 0.0f;
    return y * y;
}

static inline void m5_hc_read(float *out, const float *streams, const float *w_read, const float *norm,
                              int D, int ns, float eps) {
    // streams: [ns, D]
    for (int i = 0; i < D; i++) {
        float acc = w_read[0] * streams[i];
        for (int s = 1; s < ns; s++) acc += w_read[s] * streams[(size_t)s * D + i];
        out[i] = acc;
    }
    m5_rmsnorm(out, out, norm, D, eps);
}

static inline void m5_hc_write(float *streams, const float *mix, const float *w_write, const float *upd,
                               int D, int ns) {
    // streams[s, d] = sum_k mix[s * ns + k] * streams[k, d] + w_write[s] * upd[d]
    for (int i = 0; i < D; i++) {
        float prev[M5_MAX_STREAMS];
        for (int s = 0; s < ns; s++) prev[s] = streams[(size_t)s * D + i];
        float u = upd[i];
        for (int s = 0; s < ns; s++) {
            const float *mr = mix + (size_t)s * ns;
            float acc = mr[0] * prev[0];
            for (int k = 1; k < ns; k++) acc += mr[k] * prev[k];
            streams[(size_t)s * D + i] = acc + w_write[s] * u;
        }
    }
}

// Lightning Indexer top-k selector: min-heap of size k_top, tie-broken by smaller index, sorted ascending.
static void m5_idx_select_topk(const float *sc, int n_kv, int k_top, int *out_sel) {
    int heap_n = 0;
    for (int pos = 0; pos < n_kv; pos++) {
        float v = sc[pos];
        if (heap_n < k_top) {
            int i = heap_n++;
            out_sel[i] = pos;
            while (i > 0) {
                int par = (i - 1) >> 1;
                float vp = sc[out_sel[par]];
                if (vp < v || (vp == v && out_sel[par] > pos)) break;
                int t = out_sel[par]; out_sel[par] = out_sel[i]; out_sel[i] = t;
                i = par;
            }
        } else {
            float v0 = sc[out_sel[0]];
            if (v > v0) {
                out_sel[0] = pos;
                int i = 0;
                for (;;) {
                    int l = 2 * i + 1, r = l + 1, sm = i;
                    if (l < k_top) {
                        float vl = sc[out_sel[l]], vs = sc[out_sel[sm]];
                        if (vl < vs || (vl == vs && out_sel[l] > out_sel[sm])) sm = l;
                    }
                    if (r < k_top) {
                        float vr = sc[out_sel[r]], vs = sc[out_sel[sm]];
                        if (vr < vs || (vr == vs && out_sel[r] > out_sel[sm])) sm = r;
                    }
                    if (sm == i) break;
                    int t = out_sel[i]; out_sel[i] = out_sel[sm]; out_sel[sm] = t;
                    i = sm;
                }
            }
        }
    }
    qsort(out_sel, (size_t)k_top, sizeof(int), q4e_cmp_int);
}

static int m5_pass(RqCtx *c, RqSeq *s, const int *tokens, int nb, float *logits, float *hidden,
                   const float *h_in, int last_only, int tid, int nt) {
    (void)nt;
    const RqModel *m = c->m;
    const Config *p = &m->config;
    const Hybrid *hy = &m->hy;
    const M5Model *q = m->m5;
    M5Scratch *Sc = c->m5;
    RqSync *S = &c->sync;
    int k_ = 0;
    const int D = p->dim, H = p->n_heads, hd = p->head_dim, V = p->vocab_size;
    const int ns = q->n_stream;
    const int is_mtp = q->is_mtp_only || q->is_mtp_view;
    const int pos0 = s->len;
    float *tmp = Sc->thr_tmp + (size_t)tid * Sc->tmp_stride;

    // 0. Pre-fault KV cache tiles touched by this batch
    if (m->n_kvs > 0) {
        PH_BEGIN(2 * m->n_kvs, 1)
        for (int it = lo; it < hi; it++)
            kv_populate_one(s, p, pos0, nb, it);
        PH_END_NOEPI
    }

    // 1. Token embeddings -> initial streams (trunk) or eh_proj([enorm(e) | hnorm(h)]) (MTP)
    if (!is_mtp) {
        size_t erb = q4e_row_bytes(q->embd.type, D);
        PH_BEGIN(nb, 1)
        for (int b = lo; b < hi; b++) {
            float *dst0 = Sc->streams + (size_t)b * ns * D;
            q4e_dq_row(q->embd.type, q->embd.b + (size_t)tokens[b] * erb, D, dst0);
            for (int st = 1; st < ns; st++)
                memcpy(dst0 + (size_t)st * D, dst0, (size_t)D * sizeof(float));
        }
        PH_END_NOEPI
    } else {
        size_t erb = q4e_row_bytes(q->embd.type, D);
        PH_BEGIN(nb, 1)
        for (int b = lo; b < hi; b++) {
            float *eh = Sc->mtp_eh + (size_t)b * 2 * D;
            q4e_dq_row(q->embd.type, q->embd.b + (size_t)tokens[b] * erb, D, eh);
            m5_rmsnorm(eh, eh, q->mtp_enorm, D, q->rms_eps);
            if (h_in) {
                memcpy(eh + D, h_in + (size_t)b * D, (size_t)D * sizeof(float));
                m5_rmsnorm(eh + D, eh + D, q->mtp_hnorm, D, q->rms_eps);
            } else {
                memset(eh + D, 0, (size_t)D * sizeof(float));
            }
        }
        PH_END_NOEPI
        PH_BEGIN((D + 15) / 16, 1)
        int i0 = lo * 16, i1 = hi * 16 < D ? hi * 16 : D;
        q4e_mat(&q->mtp_eh_proj, 2 * D, Sc->mtp_eh, 2 * D, Sc->streams, D, nb, i0, i1, tmp);
        PH_END_NOEPI
    }

    // 2. Layers
    for (int l = 0; l < p->n_layers; l++) {
        const M5Layer *L = &q->layer[l];
        const int has_moe = (L->ffn_kind == M5_FFN_MOE);

        // 2a. Pre-mixer read (+ pre-mixer shortcut read for Latent Shortcut MoE)
        PH_BEGIN(nb, 1)
        for (int b = lo; b < hi; b++) {
            if (!is_mtp) {
                const float *sb = Sc->streams + (size_t)b * ns * D;
                m5_hc_read(Sc->cur + (size_t)b * D, sb, L->hc_attn_read, L->attn_norm, D, ns, q->rms_eps);
                if (has_moe)
                    m5_hc_read(Sc->shortcut + (size_t)b * D, sb, L->hc_moe_read, L->ffn_pre_exp_norm, D, ns, q->rms_eps);
            } else {
                const float *xb = Sc->streams + (size_t)b * D;
                m5_rmsnorm(Sc->cur + (size_t)b * D, xb, L->attn_norm, D, q->rms_eps);
                if (has_moe && L->ffn_pre_exp_norm)
                    m5_rmsnorm(Sc->shortcut + (size_t)b * D, xb, L->ffn_pre_exp_norm, D, q->rms_eps);
            }
        }
        PH_END_NOEPI

        // 2b. Sequence mixer: GDP (is_recr) or NoPE Sparse MQA + DSA Indexer (!is_recr)
        if (L->is_recr) {
            const int li = m->lin_layer[l];
            const int h = hy->nk, d = hy->dk, v = hy->dv, r = q->ssm_householder;
            const int q_rows = h * d, k_rows = r * h * d, v_rows = r * h * v, g_rows = h * v;
            const int conv_dim = hy->conv_dim;
            const int b_q = (q_rows + 15) / 16, b_k = (k_rows + 15) / 16, b_v = (v_rows + 15) / 16;
            const int b_g = (g_rows + 15) / 16, b_a = (h + 15) / 16, b_b = (r * h + 15) / 16;
            const int tot = b_q + b_k + b_v + b_g + b_a + b_b;

            // Input projections: wq, wk, wv -> qkv; wg -> z; ssm_alpha -> alpha; ssm_beta -> beta
            PH_BEGIN(tot, 1)
            int cur_off = 0;
            // wq -> qkv[0 .. q_rows-1]
            if (lo < cur_off + b_q && hi > cur_off) {
                int a0 = lo > cur_off ? lo - cur_off : 0;
                int a1 = hi < cur_off + b_q ? hi - cur_off : b_q;
                int i0 = a0 * 16, i1 = a1 * 16 < q_rows ? a1 * 16 : q_rows;
                q4e_mat(&L->wq, D, Sc->cur, D, Sc->qkv, conv_dim, nb, i0, i1, tmp);
            }
            cur_off += b_q;
            // wk -> qkv[q_rows .. q_rows + k_rows - 1]
            if (lo < cur_off + b_k && hi > cur_off) {
                int a0 = lo > cur_off ? lo - cur_off : 0;
                int a1 = hi < cur_off + b_k ? hi - cur_off : b_k;
                int i0 = a0 * 16, i1 = a1 * 16 < k_rows ? a1 * 16 : k_rows;
                q4e_mat(&L->wk, D, Sc->cur, D, Sc->qkv + q_rows, conv_dim, nb, i0, i1, tmp);
            }
            cur_off += b_k;
            // wv -> qkv[q_rows + k_rows .. conv_dim - 1]
            if (lo < cur_off + b_v && hi > cur_off) {
                int a0 = lo > cur_off ? lo - cur_off : 0;
                int a1 = hi < cur_off + b_v ? hi - cur_off : b_v;
                int i0 = a0 * 16, i1 = a1 * 16 < v_rows ? a1 * 16 : v_rows;
                q4e_mat(&L->wv, D, Sc->cur, D, Sc->qkv + q_rows + k_rows, conv_dim, nb, i0, i1, tmp);
            }
            cur_off += b_v;
            // wg -> z
            if (lo < cur_off + b_g && hi > cur_off) {
                int a0 = lo > cur_off ? lo - cur_off : 0;
                int a1 = hi < cur_off + b_g ? hi - cur_off : b_g;
                int i0 = a0 * 16, i1 = a1 * 16 < g_rows ? a1 * 16 : g_rows;
                q4e_mat(&L->wg, D, Sc->cur, D, Sc->z, g_rows, nb, i0, i1, tmp);
            }
            cur_off += b_g;
            // ssm_alpha -> alpha
            if (lo < cur_off + b_a && hi > cur_off) {
                int a0 = lo > cur_off ? lo - cur_off : 0;
                int a1 = hi < cur_off + b_a ? hi - cur_off : b_a;
                int i0 = a0 * 16, i1 = a1 * 16 < h ? a1 * 16 : h;
                q4e_mat(&L->ssm_alpha, D, Sc->cur, D, Sc->alpha, h, nb, i0, i1, tmp);
            }
            cur_off += b_a;
            // ssm_beta -> beta
            if (lo < cur_off + b_b && hi > cur_off) {
                int a0 = lo > cur_off ? lo - cur_off : 0;
                int a1 = hi < cur_off + b_b ? hi - cur_off : b_b;
                int i0 = a0 * 16, i1 = a1 * 16 < r * h ? a1 * 16 : r * h;
                q4e_mat(&L->ssm_beta, D, Sc->cur, D, Sc->beta, r * h, nb, i0, i1, tmp);
            }
            PH_END_NOEPI

            // Causal 1D conv (k=4) + SiLU, parallel over channels
            float *ssm_base = s->ssm + (size_t)li * m->ssm_layer;
            const size_t cfloats = ssm_conv_floats(hy);
            PH_BEGIN((conv_dim + 63) / 64, 1)
            int c0 = lo * 64, c1 = hi * 64 < conv_dim ? hi * 64 : conv_dim;
            for (int ch = c0; ch < c1; ch++) {
                float *cs = ssm_base + (size_t)ch * 3;
                const float *cw = L->ssm_conv1d + (size_t)ch * 4;
                float h0 = pos0 == 0 ? 0.0f : cs[0];
                float h1 = pos0 == 0 ? 0.0f : cs[1];
                float h2 = pos0 == 0 ? 0.0f : cs[2];
                for (int b = 0; b < nb; b++) {
                    float xin = Sc->qkv[(size_t)b * conv_dim + ch];
                    float y = cw[0] * h0 + cw[1] * h1 + cw[2] * h2 + cw[3] * xin;
                    Sc->qkv[(size_t)b * conv_dim + ch] = q4e_silu(y);
                    h0 = h1; h1 = h2; h2 = xin;
                    float *ck = m5_ck_dst(s, li, pos0 + b);
                    if (ck) {
                        float *cc = ck + (size_t)ch * 3;
                        cc[0] = h0; cc[1] = h1; cc[2] = h2;
                    }
                }
                cs[0] = h0; cs[1] = h1; cs[2] = h2;
            }
            PH_END_NOEPI

            // GDP P=3 Householder recurrence + gate + per-head RMSNorm + ssm_norm, parallel over heads
            float *state_base = ssm_base + cfloats;
            const float q_scale = 1.0f / sqrtf((float)d);
            PH_BEGIN(h, 1)
            for (int ih = lo; ih < hi; ih++) {
                float *Sh = state_base + (size_t)ih * v * d; // [v, d]: row j is column j of S
                if (pos0 == 0) memset(Sh, 0, (size_t)v * d * sizeof(float));
                for (int b = 0; b < nb; b++) {
                    const float *qkv_b = Sc->qkv + (size_t)b * conv_dim;
                    // g for step 0: clamp(softplus(alpha + dt_b) * ssm_a, decay_min, 0)
                    float g0 = q4e_softplus(Sc->alpha[(size_t)b * h + ih] + L->ssm_dt_b[ih]) * L->ssm_a[ih];
                    if (q->ssm_decay_min < 0.0f) {
                        if (g0 < q->ssm_decay_min) g0 = q->ssm_decay_min;
                        if (g0 > 0.0f) g0 = 0.0f;
                    }
                    float decay0 = g0 < -80.0f ? 0.0f : expf(g0);

                    for (int ir = 0; ir < r; ir++) {
                        if (ir == 0) {
                            for (int j = 0; j < v * d; j++) Sh[j] *= decay0;
                        }
                        const float *k_raw = qkv_b + (size_t)q_rows + (size_t)(ir * h + ih) * d;
                        const float *v_vec = qkv_b + (size_t)(q_rows + k_rows) + (size_t)(ir * h + ih) * v;
                        float k_norm[128];
                        float ks = rq_dot16(k_raw, k_raw, d);
                        float kinv = 1.0f / sqrtf(ks + 1e-6f);
                        for (int c_i = 0; c_i < d; c_i++) k_norm[c_i] = k_raw[c_i] * kinv;

                        float bt = q4e_sigmoid(Sc->beta[(size_t)b * r * h + ir * h + ih]);
                        for (int j = 0; j < v; j++) {
                            float *Sj = Sh + (size_t)j * d;
                            float pred = rq_dot16(Sj, k_norm, d);
                            float delta = (v_vec[j] - pred) * bt;
                            for (int c_i = 0; c_i < d; c_i++) Sj[c_i] += delta * k_norm[c_i];
                        }
                    }

                    // Read output on the last update (ir = r - 1) using L2-normed q
                    const float *q_raw = qkv_b + (size_t)ih * d;
                    float q_norm[128];
                    float qs = rq_dot16(q_raw, q_raw, d);
                    float qinv = 1.0f / sqrtf(qs + 1e-6f);
                    for (int c_i = 0; c_i < d; c_i++) q_norm[c_i] = q_raw[c_i] * qinv;

                    float out_h[64];
                    const float *zb = Sc->z + (size_t)b * g_rows + (size_t)ih * v;
                    for (int j = 0; j < v; j++) {
                        float y = rq_dot16(Sh + (size_t)j * d, q_norm, d) * q_scale;
                        out_h[j] = y * q4e_silu(zb[j]);
                    }
                    // Per-head RMSNorm (width v=64) + per-channel ssm_norm[ih*v .. ih*v+v-1]
                    float ss = rq_dot16(out_h, out_h, v);
                    float inv = 1.0f / sqrtf(ss / (float)v + q->rms_eps);
                    float *dst_h = Sc->dn_out + (size_t)b * g_rows + (size_t)ih * v;
                    const float *sn = L->ssm_norm + (size_t)ih * v;
                    for (int j = 0; j < v; j++) dst_h[j] = out_h[j] * inv * sn[j];

                    float *ck = m5_ck_dst(s, li, pos0 + b);
                    if (ck) memcpy(ck + cfloats + (size_t)ih * v * d, Sh, (size_t)v * d * sizeof(float));
                }
            }
            PH_END_NOEPI

            // Output projection + wide_res write
            PH_BEGIN((D + 15) / 16, 1)
            int i0 = lo * 16, i1 = hi * 16 < D ? hi * 16 : D;
            q4e_mat(&L->wo, g_rows, Sc->dn_out, g_rows, Sc->blk_out, D, nb, i0, i1, tmp);
            PH_EPILOGUE
            for (int b = 0; b < nb; b++) {
                m5_hc_write(Sc->streams + (size_t)b * ns * D, L->hc_attn_mix, L->hc_attn_write,
                            Sc->blk_out + (size_t)b * D, D, ns);
            }
            PH_END
        } else {
            // NoPE Sparse MQA + DSA Lightning Indexer
            const int ai = m->kv_layer[l];
            const int ih = q->idx_n_head, id = q->idx_head_dim, topk = q->idx_top_k;
            const int qd = H * hd;
            const int need_sparse = (pos0 + nb > topk);
            const uint64_t loff = (uint64_t)ai * (uint64_t)s->kv_len * (uint64_t)hd;
            uint8_t *kl = (uint8_t *)s->key_cache + seq_kvb(s, loff, 0);
            uint8_t *vl = (uint8_t *)s->value_cache + seq_kvb(s, loff, 1);
            uint16_t *idx_k_base = s->m5_idx_k + (size_t)ai * (size_t)s->cap * (size_t)id;

            // Projections: wq, wk, wv, idx_k, (and idx_proj when sparse)
            const int b_q = (qd + 15) / 16, b_k = (hd + 15) / 16, b_v = (hd + 15) / 16;
            const int b_ik = (id + 15) / 16, b_ip = need_sparse ? (ih + 15) / 16 : 0;
            const int tot = b_q + b_k + b_v + b_ik + b_ip;
            PH_BEGIN(tot, 1)
            int co = 0;
            if (lo < co + b_q && hi > co) {
                int a0 = lo > co ? lo - co : 0, a1 = hi < co + b_q ? hi - co : b_q;
                int i0 = a0 * 16, i1 = a1 * 16 < qd ? a1 * 16 : qd;
                q4e_mat(&L->wq, D, Sc->cur, D, Sc->q_att, qd, nb, i0, i1, tmp);
            }
            co += b_q;
            if (lo < co + b_k && hi > co) {
                int a0 = lo > co ? lo - co : 0, a1 = hi < co + b_k ? hi - co : b_k;
                int i0 = a0 * 16, i1 = a1 * 16 < hd ? a1 * 16 : hd;
                q4e_mat(&L->wk, D, Sc->cur, D, Sc->k_att, hd, nb, i0, i1, tmp);
            }
            co += b_k;
            if (lo < co + b_v && hi > co) {
                int a0 = lo > co ? lo - co : 0, a1 = hi < co + b_v ? hi - co : b_v;
                int i0 = a0 * 16, i1 = a1 * 16 < hd ? a1 * 16 : hd;
                q4e_mat(&L->wv, D, Sc->cur, D, Sc->v_att, hd, nb, i0, i1, tmp);
            }
            co += b_v;
            if (lo < co + b_ik && hi > co) {
                int a0 = lo > co ? lo - co : 0, a1 = hi < co + b_ik ? hi - co : b_ik;
                int i0 = a0 * 16, i1 = a1 * 16 < id ? a1 * 16 : id;
                q4e_mat(&L->idx_k, D, Sc->cur, D, Sc->idx_k_tmp, id, nb, i0, i1, tmp);
            }
            co += b_ik;
            if (b_ip && lo < co + b_ip && hi > co) {
                int a0 = lo > co ? lo - co : 0, a1 = hi < co + b_ip ? hi - co : b_ip;
                int i0 = a0 * 16, i1 = a1 * 16 < ih ? a1 * 16 : ih;
                q4e_mat(&L->idx_proj, D, Sc->cur, D, Sc->idx_w, ih, nb, i0, i1, tmp);
            }
            PH_END_NOEPI

            // LayerNorm & store indexer keys + prep idx_q_in (parallel), then tile-safe KV store in epilogue
            const float w_scale = 1.0f / sqrtf((float)(id * ih));
            PH_BEGIN(nb, 1)
            for (int b = lo; b < hi; b++) {
                int pos = pos0 + b;
                float kn[1024];
                m5_layernorm(kn, Sc->idx_k_tmp + (size_t)b * id, L->idx_k_norm, L->idx_k_norm_b, id, q->ln_eps);
                uint16_t *kd = idx_k_base + (size_t)pos * id;
                for (int j = 0; j < id; j++) kd[j] = q4t_f32_to_f16(kn[j]);
                Sc->idx_nsel[b] = 0;
                if (need_sparse && pos + 1 > topk) {
                    m5_layernorm(Sc->idx_q_in + (size_t)b * D, Sc->cur + (size_t)b * D,
                                 L->idx_q_norm, L->idx_q_norm_b, D, q->ln_eps);
                    float *wb = Sc->idx_w + (size_t)b * ih;
                    for (int h_i = 0; h_i < ih; h_i++) wb[h_i] *= w_scale;
                }
            }
            PH_EPILOGUE
            for (int b = 0; b < nb; b++) {
                kv_store(s->att, kl, vl, pos0 + b, 0, 1, hd,
                         Sc->k_att + (size_t)b * hd, Sc->v_att + (size_t)b * hd);
            }
            if (need_sparse) {
                int cap_need = pos0 + nb;
                if (Sc->idx_sc_cap < cap_need) {
                    int ncap = cap_need + 1024;
                    float *p_sc = (size_t)ncap <= SIZE_MAX / sizeof(float) / (size_t)Sc->nthr
                        ? realloc(Sc->idx_sc, (size_t)Sc->nthr * (size_t)ncap * sizeof(float)) : NULL;
                    if (p_sc) {
                        Sc->idx_sc = p_sc;
                        Sc->idx_sc_cap = ncap;
                    } else {
                        // Keep participating in every phase: an early return would strand the other workers.
                        // idx_nsel stays zero, and m5_step reports the error after they all finish.
                        c->m5_err = RQ_ERR_NOMEM;
                    }
                }
            }
            PH_END

            if (need_sparse) {
                // Project idx_q_b (after an allocation failure, keep the phases but do no work)
                const int iq_rows = ih * id;
                PH_BEGIN((iq_rows + 15) / 16, 1)
                int i0 = lo * 16, i1 = hi * 16 < iq_rows ? hi * 16 : iq_rows;
                if (Sc->idx_sc_cap >= pos0 + nb)
                    q4e_mat(&L->idx_q_b, D, Sc->idx_q_in, D, Sc->idx_q, iq_rows, nb, i0, i1, tmp);
                PH_END_NOEPI

                // Score causal keys & select top-k per sparse token
                PH_BEGIN(nb, 1)
                float *sc_buf = Sc->idx_sc_cap >= pos0 + nb
                    ? Sc->idx_sc + (size_t)tid * Sc->idx_sc_cap : NULL;
                for (int b = lo; sc_buf && b < hi; b++) {
                    int n_kv = pos0 + b + 1;
                    if (n_kv <= topk) { Sc->idx_nsel[b] = 0; continue; }
                    const float *qb = Sc->idx_q + (size_t)b * ih * id;
                    const float *wb = Sc->idx_w + (size_t)b * ih;
                    float kt[1024];
                    for (int t = 0; t < n_kv; t++) {
                        const uint16_t *ks = idx_k_base + (size_t)t * id;
                        for (int j = 0; j < id; j++) kt[j] = fp16_to_f32(ks[j]);
                        float tot_s = 0.0f;
                        for (int h_i = 0; h_i < ih; h_i++) {
                            float d_hk = rq_dot16(qb + (size_t)h_i * id, kt, id);
                            if (d_hk > 0.0f) tot_s += d_hk * wb[h_i];
                        }
                        sc_buf[t] = tot_s;
                    }
                    m5_idx_select_topk(sc_buf, n_kv, topk, Sc->idx_sel + (size_t)b * topk);
                    Sc->idx_nsel[b] = topk;
                }
                PH_END_NOEPI
            }

            // NoPE MQA attention (n_kv_heads = 1), parallel over (token, head)
            const float att_scale = 1.0f / sqrtf((float)hd);
            PH_BEGIN(nb * H, 1)
            float k_one[512], v_one[512], q_rot[512]; // hd <= 512 (Nano/Flash: 256)
            for (int it = lo; it < hi; it++) {
                int b = it / H, h_i = it % H;
                int n_kv = pos0 + b + 1;
                const float *qh = Sc->q_att + (size_t)b * qd + (size_t)h_i * hd;
                if (kv_quant(s->kvt)) {
                    memcpy(q_rot, qh, (size_t)hd * sizeof(float));
                    kvq_rot(q_rot, hd, 0);
                    kvq_scale_by(q_rot, hd);
                    qh = q_rot;
                }
                float *oh = Sc->att_out + (size_t)b * qd + (size_t)h_i * hd;
                memset(oh, 0, (size_t)hd * sizeof(float));
                float max_s = -INFINITY, sum_e = 0.0f;
                int nsel = Sc->idx_nsel[b];
                if (nsel > 0) {
                    const int *sel = Sc->idx_sel + (size_t)b * topk;
                    for (int si = 0; si < nsel; si++) {
                        q4e_kv_dequant_slice(s, hd, 1, loff, 0, sel[si], 1, 0, 1, k_one, v_one);
                        q4e_att_update_one(rq_dot16(qh, k_one, hd) * att_scale, v_one, hd, oh, &max_s, &sum_e);
                    }
                } else {
                    for (int t = 0; t < n_kv; t++) {
                        q4e_kv_dequant_slice(s, hd, 1, loff, 0, t, 1, 0, 1, k_one, v_one);
                        q4e_att_update_one(rq_dot16(qh, k_one, hd) * att_scale, v_one, hd, oh, &max_s, &sum_e);
                    }
                }
                float inv_l = sum_e > 0.0f ? 1.0f / sum_e : 0.0f;
                for (int j = 0; j < hd; j++) oh[j] *= inv_l;
                if (kv_quant(s->kvt)) {
                    kvq_rot(oh, hd, 1);
                    kvq_scale_by(oh, hd);
                }
            }
            PH_END_NOEPI

            // Output projection + wide_res write (or plain residual add on MTP)
            PH_BEGIN((D + 15) / 16, 1)
            int i0 = lo * 16, i1 = hi * 16 < D ? hi * 16 : D;
            q4e_mat(&L->wo, qd, Sc->att_out, qd, Sc->blk_out, D, nb, i0, i1, tmp);
            PH_EPILOGUE
            for (int b = 0; b < nb; b++) {
                if (!is_mtp) {
                    m5_hc_write(Sc->streams + (size_t)b * ns * D, L->hc_attn_mix, L->hc_attn_write,
                                Sc->blk_out + (size_t)b * D, D, ns);
                } else {
                    float *xb = Sc->streams + (size_t)b * D;
                    const float *ub = Sc->blk_out + (size_t)b * D;
                    for (int j = 0; j < D; j++) xb[j] += ub[j];
                }
            }
            PH_END
        }

        // 2c. FFN (optional: NONE / DENSE / MOE)
        if (L->ffn_kind == M5_FFN_NONE) continue;

        PH_BEGIN(nb, 1)
        for (int b = lo; b < hi; b++) {
            if (!is_mtp) {
                m5_hc_read(Sc->cur + (size_t)b * D, Sc->streams + (size_t)b * ns * D,
                           L->hc_ffn_read, L->ffn_norm, D, ns, q->rms_eps);
            } else {
                m5_rmsnorm(Sc->cur + (size_t)b * D, Sc->streams + (size_t)b * D, L->ffn_norm, D, q->rms_eps);
                if (has_moe && !L->ffn_pre_exp_norm)
                    memcpy(Sc->shortcut + (size_t)b * D, Sc->cur + (size_t)b * D, (size_t)D * sizeof(float));
            }
        }
        PH_END_NOEPI

        if (L->ffn_kind == M5_FFN_DENSE) {
            const int ff = L->n_ff;
            PH_BEGIN((ff + 15) / 16, 1)
            int i0 = lo * 16, i1 = hi * 16 < ff ? hi * 16 : ff;
            q4e_mat(&L->ffn_up, D, Sc->cur, D, Sc->ff_h, ff, nb, i0, i1, tmp);
            for (int b = 0; b < nb; b++) {
                float *hb = Sc->ff_h + (size_t)b * ff;
                for (int j = i0; j < i1; j++) hb[j] = m5_clamped_relu2(hb[j], q->relu_clamp);
            }
            PH_END_NOEPI

            PH_BEGIN((D + 15) / 16, 1)
            int i0 = lo * 16, i1 = hi * 16 < D ? hi * 16 : D;
            q4e_mat(&L->ffn_down, ff, Sc->ff_h, ff, Sc->blk_out, D, nb, i0, i1, tmp);
            PH_EPILOGUE
            for (int b = 0; b < nb; b++) {
                m5_hc_write(Sc->streams + (size_t)b * ns * D, L->hc_ffn_mix, L->hc_ffn_write,
                            Sc->blk_out + (size_t)b * D, D, ns);
            }
            PH_END
        } else {
            // Latent Shortcut MoE
            const int E = q->n_experts, K = q->n_used, ld = q->moe_latent_size, ef = L->n_ff_exp;
            const int b_r = (E + 15) / 16, b_ld = (ld + 15) / 16, b_sh = (ef + 15) / 16;
            const int tot = b_r + b_ld + b_sh;

            PH_BEGIN(tot, 1)
            int co = 0;
            if (lo < co + b_r && hi > co) {
                int a0 = lo > co ? lo - co : 0, a1 = hi < co + b_r ? hi - co : b_r;
                int i0 = a0 * 16, i1 = a1 * 16 < E ? a1 * 16 : E;
                q4e_mat(&L->router, D, Sc->shortcut, D, Sc->router_lg, E, nb, i0, i1, tmp);
            }
            co += b_r;
            if (lo < co + b_ld && hi > co) {
                int a0 = lo > co ? lo - co : 0, a1 = hi < co + b_ld ? hi - co : b_ld;
                int i0 = a0 * 16, i1 = a1 * 16 < ld ? a1 * 16 : ld;
                q4e_mat(&L->latent_down, D, Sc->shortcut, D, Sc->lat_in, ld, nb, i0, i1, tmp);
            }
            co += b_ld;
            if (lo < co + b_sh && hi > co) {
                int a0 = lo > co ? lo - co : 0, a1 = hi < co + b_sh ? hi - co : b_sh;
                int i0 = a0 * 16, i1 = a1 * 16 < ef ? a1 * 16 : ef;
                q4e_mat(&L->up_shexp, D, Sc->cur, D, Sc->ff_h, ef, nb, i0, i1, tmp);
                for (int b = 0; b < nb; b++) {
                    float *hb = Sc->ff_h + (size_t)b * ef;
                    for (int j = i0; j < i1; j++) hb[j] = m5_clamped_relu2(hb[j], q->relu_clamp);
                }
            }
            PH_EPILOGUE
            // Sigmoid routing + bias (score or logit space) + top-K + optional renorm + scale + expert grouping
            memset(Sc->exp_cnt, 0, (size_t)E * sizeof(int));
            for (int b = 0; b < nb; b++) {
                const float *lg = Sc->router_lg + (size_t)b * E;
                int *ids = Sc->topk_id + (size_t)b * K;
                float *ws = Sc->topk_w + (size_t)b * K;
                float *best_sel = Sc->topk_sel + (size_t)b * K;
                for (int k_i = 0; k_i < K; k_i++) { ids[k_i] = -1; best_sel[k_i] = -INFINITY; }
                for (int e = 0; e < E; e++) {
                    float pr = q4e_sigmoid(lg[e]);
                    float sel = (q->router_bias_on_logits ? lg[e] : pr) + L->exp_probs_b[e];
                    if (sel > best_sel[K - 1]) {
                        int pos_k = K - 1;
                        while (pos_k > 0 && sel > best_sel[pos_k - 1]) {
                            best_sel[pos_k] = best_sel[pos_k - 1];
                            ids[pos_k] = ids[pos_k - 1];
                            ws[pos_k] = ws[pos_k - 1];
                            pos_k--;
                        }
                        best_sel[pos_k] = sel;
                        ids[pos_k] = e;
                        ws[pos_k] = pr;
                    }
                }
                if (q->expert_weights_norm) {
                    float wsum = 0.0f;
                    for (int k_i = 0; k_i < K; k_i++) wsum += ws[k_i];
                    if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;
                    float inv_w = 1.0f / wsum;
                    for (int k_i = 0; k_i < K; k_i++) ws[k_i] *= inv_w;
                }
                if (q->expert_weights_scale != 0.0f && q->expert_weights_scale != 1.0f) {
                    for (int k_i = 0; k_i < K; k_i++) ws[k_i] *= q->expert_weights_scale;
                }
                for (int k_i = 0; k_i < K; k_i++) Sc->exp_cnt[ids[k_i]]++;
            }
            int nae = 0, run = 0;
            for (int e = 0; e < E; e++) {
                Sc->exp_off[e] = run;
                if (Sc->exp_cnt[e] > 0) {
                    Sc->act_exp[nae++] = e;
                    run += Sc->exp_cnt[e];
                }
                Sc->exp_cnt[e] = 0;
            }
            Sc->exp_off[E] = run;
            Sc->n_act_exp = nae;
            for (int b = 0; b < nb; b++) {
                const int *ids = Sc->topk_id + (size_t)b * K;
                for (int k_i = 0; k_i < K; k_i++) {
                    int e = ids[k_i];
                    int gidx = Sc->exp_off[e] + Sc->exp_cnt[e]++;
                    Sc->grp_tok[gidx] = b;
                    Sc->bs_to_grp[b * K + k_i] = gidx;
                    memcpy(Sc->moe_xin + (size_t)gidx * ld, Sc->lat_in + (size_t)b * ld, (size_t)ld * sizeof(float));
                }
            }
            PH_END

            // Routed experts in latent space: tiled up_exps (+ Clamped ReLU^2 + in-L1 prequant) -> tiled down_exps.
            // IMPORTANT: PH_BEGIN item count MUST be a layer-invariant constant (max_e * n_t), NEVER the mutable
            // Sc->n_act_exp: threads.h's async phases let fast threads advance to the next layer and overwrite
            // Sc->n_act_exp before a preempted thread enters this phase; a varying it->n would make old-epoch
            // own[] slots look non-empty and re-publish an earlier phase!
            const int max_e = nb * K < E ? nb * K : E;
            const size_t up_rb = q4e_row_bytes(L->up_exps.type, ld);
            const size_t dn_rb = q4e_row_bytes(L->down_exps.type, ef);
            const int up_q32 = (q4e_k_qx_mode(L->up_exps.type, ld) == 32);
            const int dn_q32 = (q4e_k_qx_mode(L->down_exps.type, ef) == 32 && (ef & 31) == 0);
            const int up_qxs = ld + 64, up_sxs = ld >> 5;
            const int dn_qxs = ef + 64, dn_sxs = ef >> 5;
            if (up_q32) {
                PH_BEGIN(nb * K, 1)
                q4e_k_prequant32(Sc->moe_xin, ld, ld, lo, hi,
                                 Sc->moe_qx, up_qxs, Sc->moe_sx, up_sxs, Sc->moe_s32, up_sxs);
                PH_END_NOEPI
            }

            const int T_UP = 64;
            const int n_up_t = (ef + T_UP - 1) / T_UP;
            PH_BEGIN(max_e * n_up_t, 1)
            const int nae_u = Sc->n_act_exp;
            for (int it = lo; it < hi; it++) {
                int ai_e = it / n_up_t, ti = it % n_up_t;
                if (ai_e >= nae_u) continue;
                int e = Sc->act_exp[ai_e];
                int g0 = Sc->exp_off[e], cnt = Sc->exp_cnt[e];
                int i0 = ti * T_UP, i1 = i0 + T_UP < ef ? i0 + T_UP : ef;
                float *mh = Sc->moe_h + (size_t)g0 * ef;
                int done = 0;
                if (up_q32) {
                    Q4eQxView Vup = {
                        Sc->moe_qx + (size_t)g0 * up_qxs,
                        Sc->moe_sx + (size_t)g0 * up_sxs,
                        NULL,
                        Sc->moe_s32 + (size_t)g0 * up_sxs,
                        up_qxs, up_sxs, 0, up_sxs, q4e_fast_act_enabled()
                    };
                    if (L->up_exps.kp) {
                        const uint8_t *kp = q4e_rp_expert_ptr(L->up_exps.kp, L->up_exps.type, ef, ld, e);
                        done = q4e_rp_dispatch_qx(L->up_exps.type, kp, ld, &Vup, mh, ef, cnt, i0, i1);
                    }
                    if (!done)
                        done = q4e_k_dispatch_qx(L->up_exps.type, q4e_expert_rows(&L->up_exps, ef, ld, e),
                                                 up_rb, ld, &Vup, mh, ef, cnt, i0, i1);
                }
                if (!done) {
                    float *xin = Sc->moe_xin + (size_t)g0 * ld;
                    if (!L->up_exps.kp ||
                        !q4e_rp_dispatch(L->up_exps.type,
                                         q4e_rp_expert_ptr(L->up_exps.kp, L->up_exps.type, ef, ld, e),
                                         ld, xin, ld, mh, ef, cnt, i0, i1))
                        q4e_mat_raw(L->up_exps.type, q4e_expert_rows(&L->up_exps, ef, ld, e),
                                    up_rb, ld, xin, ld, mh, ef, cnt, i0, i1, tmp);
                }
                for (int t = 0; t < cnt; t++) {
                    float *row = mh + (size_t)t * ef;
                    for (int j = i0; j < i1; j++) row[j] = m5_clamped_relu2(row[j], q->relu_clamp);
                }
                if (dn_q32) {
                    q4e_k_prequant32(mh + i0, ef, i1 - i0, 0, cnt,
                                     Sc->moe_h_qx + (size_t)g0 * dn_qxs + i0, dn_qxs,
                                     Sc->moe_h_sx + (size_t)g0 * dn_sxs + (i0 >> 5), dn_sxs,
                                     Sc->moe_h_s32 + (size_t)g0 * dn_sxs + (i0 >> 5), dn_sxs);
                }
            }
            PH_END_NOEPI

            const int T_DN = 32;
            const int n_dn_t = (ld + T_DN - 1) / T_DN;
            PH_BEGIN(max_e * n_dn_t, 1)
            const int nae_d = Sc->n_act_exp;
            for (int it = lo; it < hi; it++) {
                int ai_e = it / n_dn_t, ti = it % n_dn_t;
                if (ai_e >= nae_d) continue;
                int e = Sc->act_exp[ai_e];
                int g0 = Sc->exp_off[e], cnt = Sc->exp_cnt[e];
                int i0 = ti * T_DN, i1 = i0 + T_DN < ld ? i0 + T_DN : ld;
                float *yo = Sc->moe_yout + (size_t)g0 * ld;
                int done = 0;
                if (dn_q32) {
                    Q4eQxView Vdn = {
                        Sc->moe_h_qx + (size_t)g0 * dn_qxs,
                        Sc->moe_h_sx + (size_t)g0 * dn_sxs,
                        NULL,
                        Sc->moe_h_s32 + (size_t)g0 * dn_sxs,
                        dn_qxs, dn_sxs, 0, dn_sxs, q4e_fast_act_enabled()
                    };
                    if (L->down_exps.kp) {
                        const uint8_t *kp = q4e_rp_expert_ptr(L->down_exps.kp, L->down_exps.type, ld, ef, e);
                        done = q4e_rp_dispatch_qx(L->down_exps.type, kp, ef, &Vdn, yo, ld, cnt, i0, i1);
                    }
                    if (!done)
                        done = q4e_k_dispatch_qx(L->down_exps.type, q4e_expert_rows(&L->down_exps, ld, ef, e),
                                                 dn_rb, ef, &Vdn, yo, ld, cnt, i0, i1);
                }
                if (!done) {
                    float *mh = Sc->moe_h + (size_t)g0 * ef;
                    if (!L->down_exps.kp ||
                        !q4e_rp_dispatch(L->down_exps.type,
                                         q4e_rp_expert_ptr(L->down_exps.kp, L->down_exps.type, ld, ef, e),
                                         ef, mh, ef, yo, ld, cnt, i0, i1))
                        q4e_mat_raw(L->down_exps.type, q4e_expert_rows(&L->down_exps, ld, ef, e),
                                    dn_rb, ef, mh, ef, yo, ld, cnt, i0, i1, tmp);
                }
            }
            PH_EPILOGUE
            // Deterministic weighted scatter-accumulate in slot 0..K-1 order + routed_norm
            for (int b = 0; b < nb; b++) {
                float *lo_b = Sc->lat_out + (size_t)b * ld;
                memset(lo_b, 0, (size_t)ld * sizeof(float));
                const float *ws = Sc->topk_w + (size_t)b * K;
                for (int k_i = 0; k_i < K; k_i++) {
                    int gidx = Sc->bs_to_grp[b * K + k_i];
                    const float *yo = Sc->moe_yout + (size_t)gidx * ld;
                    float w_k = ws[k_i];
                    for (int j = 0; j < ld; j++) lo_b[j] += w_k * yo[j];
                }
                m5_rmsnorm(lo_b, lo_b, L->routed_norm, ld, q->rms_eps);
            }
            PH_END

            // latent_up(lat_out) + down_shexp(ff_h) -> blk_out + wide_res write (or plain add on MTP)
            const int b_d = (D + 15) / 16;
            PH_BEGIN(2 * b_d, 1)
            if (lo < b_d) {
                int a1 = hi < b_d ? hi : b_d;
                int i0 = lo * 16, i1 = a1 * 16 < D ? a1 * 16 : D;
                q4e_mat(&L->latent_up, ld, Sc->lat_out, ld, Sc->blk_out, D, nb, i0, i1, tmp);
            }
            if (hi > b_d) {
                int a0 = lo > b_d ? lo - b_d : 0, a1 = hi - b_d;
                int i0 = a0 * 16, i1 = a1 * 16 < D ? a1 * 16 : D;
                q4e_mat(&L->down_shexp, ef, Sc->ff_h, ef, Sc->sh_out, D, nb, i0, i1, tmp);
            }
            PH_EPILOGUE
            for (int b = 0; b < nb; b++) {
                float *bo = Sc->blk_out + (size_t)b * D;
                const float *so = Sc->sh_out + (size_t)b * D;
                for (int j = 0; j < D; j++) bo[j] += so[j];
                if (!is_mtp) {
                    m5_hc_write(Sc->streams + (size_t)b * ns * D, L->hc_ffn_mix, L->hc_ffn_write, bo, D, ns);
                } else {
                    float *xb = Sc->streams + (size_t)b * D;
                    for (int j = 0; j < D; j++) xb[j] += bo[j];
                }
            }
            PH_END
        }
    }

    // 3. Final readout (+ hidden state for MTP)
    PH_BEGIN(nb, 1)
    for (int b = lo; b < hi; b++) {
        float *dst = Sc->cur + (size_t)b * D;
        if (!is_mtp) {
            m5_hc_read(dst, Sc->streams + (size_t)b * ns * D, q->hc_head_read, q->output_norm, D, ns, q->rms_eps);
        } else {
            m5_rmsnorm(dst, Sc->streams + (size_t)b * D, q->mtp_head_norm, D, q->rms_eps);
        }
        if (hidden) memcpy(hidden + (size_t)b * D, dst, (size_t)D * sizeof(float));
    }
    PH_END_NOEPI

    // 4. Classifier (respects --mtp-vocab subset via m->cls_n[0] / m->cls_lo[1] / m->cls_n[1])
    if (logits) {
        const float *xin = last_only ? (Sc->cur + (size_t)(nb - 1) * D) : Sc->cur;
        const int n_out = last_only ? 1 : nb;
        const int has_sub = (m->cls_n[0] > 0 && m->cls_n[0] < V);
        const int c0 = has_sub ? m->cls_n[0] : V;
        const int c1 = has_sub ? (m->cls_n[1] ? m->cls_lo[1] : V) : V;
        if (has_sub) {
            const int b0 = (c0 + 63) / 64;
            const int b1 = c1 < V ? (V - c1 + 63) / 64 : 0;
            PH_BEGIN(b0 + b1, 1)
            if (lo < b0) {
                int a1 = hi < b0 ? hi : b0;
                int i0 = lo * 64, i1 = a1 * 64 < c0 ? a1 * 64 : c0;
                q4e_mat(&q->head, D, xin, D, logits, V, n_out, i0, i1, tmp);
            }
            if (b1 && hi > b0) {
                int a0 = lo > b0 ? lo - b0 : 0, a1 = hi - b0;
                int i0 = c1 + a0 * 64, i1 = c1 + a1 * 64 < V ? c1 + a1 * 64 : V;
                q4e_mat(&q->head, D, xin, D, logits, V, n_out, i0, i1, tmp);
            }
            PH_EPILOGUE
            for (int b = 0; b < n_out; b++) {
                float *lb = logits + (size_t)b * V;
                for (int i = c0; i < c1; i++) lb[i] = RQ_LOGIT_OFF;
            }
            PH_END
        } else {
            PH_BEGIN((V + 63) / 64, 1)
            int i0 = lo * 64, i1 = hi * 64 < V ? hi * 64 : V;
            q4e_mat(&q->head, D, xin, D, logits, V, n_out, i0, i1, tmp);
            PH_END_NOEPI
        }
    }

    return RQ_OK;
}

#endif // GWENEDEG_M5_H
