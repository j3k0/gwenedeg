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

typedef struct {
    int e;
    int g0;
    int cnt;
} M5MoeTask;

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
    float *idx_sc;     // per-thread/per-row score scratch (grown on demand)
    int    idx_sc_cap;
    int    idx_sc_rows;
    // Split-K MQA partial buffers for decode & MTP verify (nb <= 8, up to 32 splits)
    float *att_part_acc; // [8, 32, H, hd]
    float *att_part_ml;  // [8, 32, H, 2]
    // Chunk-cached FP32 MQA KV tiles for prefill (nb > 8): deduplicates KV dequant across all tokens
    int   *att_tile_map;  // [att_tile_cap] tile_id -> uniq_idx (or -1)
    int   *att_tile_list; // [att_uniq_cap] uniq_idx -> tile_id
    int    att_tile_cap;
    int    att_uniq_cap;
    float *att_k_f32;     // [att_uniq_cap, ATT_T, hd] row-major [pos_in_tile][hd]
    float *att_v_f32;     // [att_uniq_cap, ATT_T, hd] row-major [pos_in_tile][hd]
    int   *layer_att_nuniq; // [n_layers + 1] immutable per-layer tile count for thread-pool safety

    // Dense FFN & Latent Shortcut MoE
    float *ff_h;       // [nb, max(max_ff, max_ef)] (dense FFN or shared expert hidden)
    float *sh_out;     // [nb, dim]
    float *router_lg;  // [nb, n_experts]
    int   *topk_id;    // [nb, n_used]
    float *topk_w;     // [nb, n_used]
    float *topk_sel;   // [nb, n_used] biased router scores during selection
    float *lat_in;     // [nb, latent_size]
    float *lat_out;    // [nb, latent_size]
    int8_t  *lat_qx;   // [nb, latent_size + 64]
    float   *lat_sx;   // [nb, (latent_size + 31) / 32]
    int32_t *lat_s32;  // [nb, (latent_size + 31) / 32]
    // Batched MoE expert grouping
    int   *exp_cnt;    // [n_experts]
    int   *exp_off;    // [n_experts + 1]
    int   *act_exp;    // [n_experts]
    int    n_act_exp;
    M5MoeTask *moe_tasks;  // [nb * n_used] balanced token-chunked expert tasks (cnt <= 8)
    int   *layer_moe_nt;   // [n_layers + 1] immutable per-layer task count for thread-pool safety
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

    // Pre-packed BLIS X buffers for AVX2 BF16/F32 prefill GEMM (shared read-only across threads)
    float *blis_xp;    // [nkc_max, (nb+5)/6, 256, 6]
    float *blis_xp2;   // [nkc_max2, (nb+5)/6, 256, 6]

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
    free(S->att_part_acc); free(S->att_part_ml);
    free(S->att_tile_map); free(S->att_tile_list); free(S->att_k_f32); free(S->att_v_f32);
    free(S->layer_att_nuniq);
    free(S->ff_h); free(S->sh_out);
    free(S->router_lg); free(S->topk_id); free(S->topk_w); free(S->topk_sel);
    free(S->lat_in); free(S->lat_out);
    free(S->lat_qx); free(S->lat_sx); free(S->lat_s32);
    free(S->exp_cnt); free(S->exp_off); free(S->act_exp);
    free(S->moe_tasks); free(S->layer_moe_nt);
    free(S->grp_tok); free(S->bs_to_grp);
    free(S->moe_xin); free(S->moe_h); free(S->moe_yout);
    free(S->moe_qx); free(S->moe_sx); free(S->moe_s32);
    free(S->moe_h_qx); free(S->moe_h_sx); free(S->moe_h_s32);
    free(S->blis_xp); free(S->blis_xp2);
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
    S->att_part_acc = malloc((size_t)8 * 32 * (size_t)S->q_dim * sizeof(float));
    S->att_part_ml  = malloc((size_t)8 * 32 * (size_t)p->n_heads * 2 * sizeof(float));
    S->layer_att_nuniq = calloc((size_t)p->n_layers + 1, sizeof(int));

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
    S->moe_tasks = malloc((size_t)nb * (size_t)S->n_used * sizeof(M5MoeTask));
    S->layer_moe_nt = calloc((size_t)p->n_layers + 1, sizeof(int));
    S->grp_tok   = malloc((size_t)nb * S->n_used * sizeof(int));
    S->bs_to_grp = malloc((size_t)nb * S->n_used * sizeof(int));
    S->moe_xin   = malloc((size_t)nb * S->n_used * S->latent_size * sizeof(float));
    S->moe_h     = malloc((size_t)nb * S->n_used * S->max_ef * sizeof(float));
    S->moe_yout  = malloc((size_t)nb * S->n_used * S->latent_size * sizeof(float));
    size_t m_rows = (size_t)nb * (size_t)S->n_used;
    size_t l_ng = (size_t)((S->latent_size + 31) / 32);
    size_t e_ng = (size_t)((S->max_ef + 31) / 32);
    S->lat_qx    = malloc((size_t)nb * (size_t)(S->latent_size + 64));
    S->lat_sx    = malloc((size_t)nb * (l_ng ? l_ng : 1) * sizeof(float));
    S->lat_s32   = malloc((size_t)nb * (l_ng ? l_ng : 1) * sizeof(int32_t));
    S->moe_qx    = malloc(m_rows * (size_t)(S->latent_size + 64));
    S->moe_sx    = malloc(m_rows * (l_ng ? l_ng : 1) * sizeof(float));
    S->moe_s32   = malloc(m_rows * (l_ng ? l_ng : 1) * sizeof(int32_t));
    S->moe_h_qx  = malloc(m_rows * (size_t)(S->max_ef + 64));
    S->moe_h_sx  = malloc(m_rows * (e_ng ? e_ng : 1) * sizeof(float));
    S->moe_h_s32 = malloc(m_rows * (e_ng ? e_ng : 1) * sizeof(int32_t));

    S->thr_tmp   = malloc((size_t)nthr * S->tmp_stride * sizeof(float));
#if Q4E_RP_BF16_ON
    if (nb >= 16) {
        size_t np_x = (size_t)((nb + 5) / 6);
        size_t nkc1 = (tmp_k + 255) >> 8;
        size_t k2 = (size_t)(S->dim > S->max_ef ? S->dim : S->max_ef);
        size_t nkc2 = (k2 + 255) >> 8;
        S->blis_xp  = malloc(nkc1 * np_x * (size_t)(256 * 6) * sizeof(float));
        S->blis_xp2 = malloc(nkc2 * np_x * (size_t)(256 * 6) * sizeof(float));
    }
#endif

    if (!S->streams || !S->cur || !S->shortcut || !S->blk_out || !S->mtp_eh ||
        !S->qkv || !S->z || !S->alpha || !S->beta || !S->dn_out ||
        !S->q_att || !S->k_att || !S->v_att || !S->att_out ||
        !S->idx_q_in || !S->idx_q || !S->idx_k_tmp || !S->idx_w ||
        !S->idx_sel || !S->idx_nsel || !S->att_part_acc || !S->att_part_ml || !S->layer_att_nuniq ||
        !S->ff_h || !S->sh_out || !S->router_lg || !S->topk_id || !S->topk_w || !S->topk_sel ||
        !S->lat_in || !S->lat_out || !S->lat_qx || !S->lat_sx || !S->lat_s32 ||
        !S->exp_cnt || !S->exp_off || !S->act_exp || !S->moe_tasks || !S->layer_moe_nt || !S->grp_tok || !S->bs_to_grp ||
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
    return 16 + m->config.n_layers * 32 + (has_logits ? 2 : 0);
}

static __attribute__((noinline)) void m5_mat_xp(const QuantizedTensor *w, int k, const float *xp,
                             const float *x, int ldx, float *out, int ldo,
                             int nb, int i0, int i1, float *tmp) {
#if Q4E_RP_BF16_ON
    if (xp && nb >= 16 && (i0 & 15) == 0 && (k & 15) == 0 && q4e_vnni_enabled()) {
        if (w->type == GGML_BF16 && w->kp) {
            q4e_rp256_bf16_xp(w->kp, k, xp, nb, out, ldo, i0, i1);
            return;
        }
#if !defined(__AVX512F__)
        if ((w->type == GGML_BF16 || w->type == GGML_F32) && (k & 31) == 0) {
            q4e_k_blis_6x16_avx2_xp(w->type == GGML_BF16, w->b, q4e_row_bytes(w->type, k), k, xp, out, ldo, nb, i0, i1);
            return;
        }
#endif
    }
#endif
    (void)xp;
    q4e_mat(w, k, x, ldx, out, ldo, nb, i0, i1, tmp);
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

static inline int m5_build_moe_tasks(M5Scratch *Sc, int nae, int split_lim) {
    int nt = 0;
    for (int ai = 0; ai < nae; ai++) {
        int e = Sc->act_exp[ai];
        int g0 = Sc->exp_off[e];
        int cnt = Sc->exp_cnt[e];
        if (split_lim > 0 && cnt > split_lim) {
            for (int off = 0; off < cnt; off += split_lim) {
                int c = cnt - off < split_lim ? cnt - off : split_lim;
                Sc->moe_tasks[nt++] = (M5MoeTask){ e, g0 + off, c };
            }
        } else {
            Sc->moe_tasks[nt++] = (M5MoeTask){ e, g0, cnt };
        }
    }
    return nt;
}

#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
static inline __m512 m5_avx512_silu16(__m512 x) {
    const __m512 vzero   = _mm512_setzero_ps();
    const __m512 vneg87  = _mm512_set1_ps(-87.0f);
    const __m512 vpos88  = _mm512_set1_ps(88.0f);
    const __m512 vlog2e  = _mm512_set1_ps(1.4426950408889634f);
    const __m512 vln2_hi = _mm512_set1_ps(0.693145751953125f);
    const __m512 vln2_lo = _mm512_set1_ps(1.428606765330187e-6f);
    const __m512 vone    = _mm512_set1_ps(1.0f);
    const __m512 vc2     = _mm512_set1_ps(0.5f);
    const __m512 vc3     = _mm512_set1_ps(0.1666666716337204f);
    const __m512 vc4     = _mm512_set1_ps(0.0416666679084301f);
    const __m512 vc5     = _mm512_set1_ps(0.008333333767950535f);
    const __m512 vc6     = _mm512_set1_ps(0.0013888889225199819f);
    const __m512i v127   = _mm512_set1_epi32(127);
    __m512 nx = _mm512_min_ps(_mm512_max_ps(_mm512_sub_ps(vzero, x), vneg87), vpos88);
    __m512 kf = _mm512_roundscale_ps(_mm512_mul_ps(nx, vlog2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r  = _mm512_fnmadd_ps(kf, vln2_lo, _mm512_fnmadd_ps(kf, vln2_hi, nx));
    __m512 p  = _mm512_fmadd_ps(r, vc6, vc5);
    p = _mm512_fmadd_ps(p, r, vc4);
    p = _mm512_fmadd_ps(p, r, vc3);
    p = _mm512_fmadd_ps(p, r, vc2);
    p = _mm512_fmadd_ps(p, r, vone);
    p = _mm512_fmadd_ps(p, r, vone);
    __m512i ki = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(kf), v127), 23);
    __m512 ex  = _mm512_mul_ps(p, _mm512_castsi512_ps(ki));
    return _mm512_div_ps(x, _mm512_add_ps(vone, ex));
}
#endif

#if defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
static inline __m256 m5_avx2_silu8(__m256 x) {
    // Fast AVX2 SiLU = x / (1 + exp(-x)) using degree-6 minimax polynomial (~1e-7 relative error).
    // Used uniformly for all nb (1, 4, 512) -> 0-ULP plain == MTP parity!
    const __m256 vzero   = _mm256_setzero_ps();
    const __m256 vneg87  = _mm256_set1_ps(-87.0f);
    const __m256 vpos88  = _mm256_set1_ps(88.0f);
    const __m256 vlog2e  = _mm256_set1_ps(1.4426950408889634f);
    const __m256 vln2_hi = _mm256_set1_ps(0.693145751953125f);
    const __m256 vln2_lo = _mm256_set1_ps(1.428606765330187e-6f);
    const __m256 vone    = _mm256_set1_ps(1.0f);
    const __m256 vc2     = _mm256_set1_ps(0.5f);
    const __m256 vc3     = _mm256_set1_ps(0.1666666716337204f);
    const __m256 vc4     = _mm256_set1_ps(0.0416666679084301f);
    const __m256 vc5     = _mm256_set1_ps(0.008333333767950535f);
    const __m256 vc6     = _mm256_set1_ps(0.0013888889225199819f);
    const __m256i v127   = _mm256_set1_epi32(127);
    __m256 nx = _mm256_min_ps(_mm256_max_ps(_mm256_sub_ps(vzero, x), vneg87), vpos88);
    __m256 kf = _mm256_round_ps(_mm256_mul_ps(nx, vlog2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r  = _mm256_fnmadd_ps(kf, vln2_lo, _mm256_fnmadd_ps(kf, vln2_hi, nx));
    __m256 p  = _mm256_fmadd_ps(r, vc6, vc5);
    p = _mm256_fmadd_ps(p, r, vc4);
    p = _mm256_fmadd_ps(p, r, vc3);
    p = _mm256_fmadd_ps(p, r, vc2);
    p = _mm256_fmadd_ps(p, r, vone);
    p = _mm256_fmadd_ps(p, r, vone);
    __m256i ki = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(kf), v127), 23);
    __m256 ex  = _mm256_mul_ps(p, _mm256_castsi256_ps(ki));
    return _mm256_div_ps(x, _mm256_add_ps(vone, ex));
}
#endif

static inline void m5_silu_vec(float *p, int n) {
    int j = 0;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
    for (; j + 16 <= n; j += 16)
        _mm512_storeu_ps(p + j, m5_avx512_silu16(_mm512_loadu_ps(p + j)));
#endif
#if defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
    for (; j + 8 <= n; j += 8)
        _mm256_storeu_ps(p + j, m5_avx2_silu8(_mm256_loadu_ps(p + j)));
#endif
    for (; j < n; j++) p[j] = q4e_silu(p[j]);
}

static inline void m5_moe_scatter_norm(float *lo_b, const float *moe_yout, const int *bs_grp,
                                       const float *ws, const float *routed_norm, int ld, int K, float eps) {
    // Register-fused deterministic scatter-accumulate in exact k_i = 0..K-1 order + RMSNorm (0-ULP bit-exact!)
    int j = 0;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
    if (K <= 16) {
        const float *yop[16];
        __m512 wv[16];
        for (int k_i = 0; k_i < K; k_i++) {
            yop[k_i] = moe_yout + (size_t)bs_grp[k_i] * ld;
            wv[k_i] = _mm512_set1_ps(ws[k_i]);
        }
        for (; j + 16 <= ld; j += 16) {
            __m512 acc = _mm512_mul_ps(wv[0], _mm512_loadu_ps(yop[0] + j));
            for (int k_i = 1; k_i < K; k_i++)
                acc = _mm512_fmadd_ps(wv[k_i], _mm512_loadu_ps(yop[k_i] + j), acc);
            _mm512_storeu_ps(lo_b + j, acc);
        }
    }
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
    if (K <= 16) {
        const float *yop[16];
        __m256 wv[16];
        for (int k_i = 0; k_i < K; k_i++) {
            yop[k_i] = moe_yout + (size_t)bs_grp[k_i] * ld;
            wv[k_i] = _mm256_set1_ps(ws[k_i]);
        }
        for (; j + 8 <= ld; j += 8) {
            __m256 acc = _mm256_mul_ps(wv[0], _mm256_loadu_ps(yop[0] + j));
            for (int k_i = 1; k_i < K; k_i++)
                acc = _mm256_fmadd_ps(wv[k_i], _mm256_loadu_ps(yop[k_i] + j), acc);
            _mm256_storeu_ps(lo_b + j, acc);
        }
    }
#endif
    for (; j < ld; j++) {
        float acc = 0.0f;
        for (int k_i = 0; k_i < K; k_i++)
            acc += ws[k_i] * moe_yout[(size_t)bs_grp[k_i] * ld + j];
        lo_b[j] = acc;
    }
    m5_rmsnorm(lo_b, lo_b, routed_norm, ld, eps);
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
    if (x <= 0.0f) return 0.0f;
    float y = limit * tanhf(x / limit);
    return y * y;
}

static inline void m5_clamped_relu2_vec(float *p, int n, float limit) {
    const float inv_l = 1.0f / limit;
    int j = 0;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
    const __m512 vzero = _mm512_setzero_ps();
    const __m512 vlim = _mm512_set1_ps(limit);
    const __m512 v2invl = _mm512_set1_ps(2.0f * inv_l);
    const __m512 vmax2u = _mm512_set1_ps(20.0f);
    const __m512 vlog2e = _mm512_set1_ps(1.4426950408889634f);
    const __m512 vln2_hi = _mm512_set1_ps(0.693145751953125f);
    const __m512 vln2_lo = _mm512_set1_ps(1.428606765330187e-6f);
    const __m512 vone = _mm512_set1_ps(1.0f);
    const __m512 vc2 = _mm512_set1_ps(0.5f);
    const __m512 vc3 = _mm512_set1_ps(0.1666666716337204f);
    const __m512 vc4 = _mm512_set1_ps(0.0416666679084301f);
    const __m512 vc5 = _mm512_set1_ps(0.008333333767950535f);
    const __m512 vc6 = _mm512_set1_ps(0.0013888889225199819f);
    const __m512i v127 = _mm512_set1_epi32(127);
    for (; j + 16 <= n; j += 16) {
        __m512 x = _mm512_loadu_ps(p + j);
        __mmask16 pos = _mm512_cmp_ps_mask(x, vzero, _CMP_GT_OQ);
        if (!pos) { _mm512_storeu_ps(p + j, vzero); continue; }
        __m512 v = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(x, v2invl), vzero), vmax2u);
        __m512 nv = _mm512_sub_ps(vzero, v);
        __m512 kf = _mm512_roundscale_ps(_mm512_mul_ps(nv, vlog2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m512 r = _mm512_fnmadd_ps(kf, vln2_lo, _mm512_fnmadd_ps(kf, vln2_hi, nv));
        __m512 poly = _mm512_fmadd_ps(r, vc6, vc5);
        poly = _mm512_fmadd_ps(poly, r, vc4);
        poly = _mm512_fmadd_ps(poly, r, vc3);
        poly = _mm512_fmadd_ps(poly, r, vc2);
        poly = _mm512_fmadd_ps(poly, r, vone);
        poly = _mm512_fmadd_ps(poly, r, vone);
        __m512i ki = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(kf), v127), 23);
        __m512 em = _mm512_mul_ps(poly, _mm512_castsi512_ps(ki));
        __m512 t = _mm512_div_ps(_mm512_sub_ps(vone, em), _mm512_add_ps(vone, em));
        __m512 y = _mm512_mul_ps(vlim, t);
        _mm512_storeu_ps(p + j, _mm512_maskz_mul_ps(pos, y, y));
    }
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vlim = _mm256_set1_ps(limit);
    const __m256 v2invl = _mm256_set1_ps(2.0f * inv_l);
    const __m256 vmax2u = _mm256_set1_ps(20.0f);
    const __m256 vlog2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 vln2_hi = _mm256_set1_ps(0.693145751953125f);
    const __m256 vln2_lo = _mm256_set1_ps(1.428606765330187e-6f);
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256 vc2 = _mm256_set1_ps(0.5f);
    const __m256 vc3 = _mm256_set1_ps(0.1666666716337204f);
    const __m256 vc4 = _mm256_set1_ps(0.0416666679084301f);
    const __m256 vc5 = _mm256_set1_ps(0.008333333767950535f);
    const __m256 vc6 = _mm256_set1_ps(0.0013888889225199819f);
    const __m256i v127 = _mm256_set1_epi32(127);
    for (; j + 8 <= n; j += 8) {
        __m256 x = _mm256_loadu_ps(p + j);
        __m256 pos = _mm256_cmp_ps(x, vzero, _CMP_GT_OQ);
        if (_mm256_testz_ps(pos, pos)) { _mm256_storeu_ps(p + j, vzero); continue; }
        __m256 v = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(x, v2invl), vzero), vmax2u);
        __m256 nv = _mm256_sub_ps(vzero, v);
        __m256 kf = _mm256_round_ps(_mm256_mul_ps(nv, vlog2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256 r = _mm256_fnmadd_ps(kf, vln2_lo, _mm256_fnmadd_ps(kf, vln2_hi, nv));
        __m256 poly = _mm256_fmadd_ps(r, vc6, vc5);
        poly = _mm256_fmadd_ps(poly, r, vc4);
        poly = _mm256_fmadd_ps(poly, r, vc3);
        poly = _mm256_fmadd_ps(poly, r, vc2);
        poly = _mm256_fmadd_ps(poly, r, vone);
        poly = _mm256_fmadd_ps(poly, r, vone);
        __m256i ki = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(kf), v127), 23);
        __m256 em = _mm256_mul_ps(poly, _mm256_castsi256_ps(ki));
        __m256 t = _mm256_div_ps(_mm256_sub_ps(vone, em), _mm256_add_ps(vone, em));
        __m256 y = _mm256_mul_ps(vlim, t);
        _mm256_storeu_ps(p + j, _mm256_and_ps(pos, _mm256_mul_ps(y, y)));
    }
#endif
    for (; j < n; j++) p[j] = m5_clamped_relu2(p[j], limit);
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

static inline void m5_hc_write_slice(float *streams, const float *mix, const float *w_write, const float *upd,
                                     int D, int ns, int i0, int i1) {
    // streams[s, d] = sum_k mix[s * ns + k] * streams[k, d] + w_write[s] * upd[d] (exact order, element-wise on [i0, i1))
    if (ns == 3) {
        float *s0 = streams, *s1 = streams + D, *s2 = streams + (size_t)2 * D;
        const float m00 = mix[0], m01 = mix[1], m02 = mix[2], w0 = w_write[0];
        const float m10 = mix[3], m11 = mix[4], m12 = mix[5], w1 = w_write[1];
        const float m20 = mix[6], m21 = mix[7], m22 = mix[8], w2 = w_write[2];
        for (int i = i0; i < i1; i++) {
            float p0 = s0[i], p1 = s1[i], p2 = s2[i], u = upd[i];
            s0[i] = ((m00 * p0 + m01 * p1) + m02 * p2) + w0 * u;
            s1[i] = ((m10 * p0 + m11 * p1) + m12 * p2) + w1 * u;
            s2[i] = ((m20 * p0 + m21 * p1) + m22 * p2) + w2 * u;
        }
        return;
    }
    for (int i = i0; i < i1; i++) {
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

static inline void m5_hc_write(float *streams, const float *mix, const float *w_write, const float *upd,
                               int D, int ns) {
    m5_hc_write_slice(streams, mix, w_write, upd, D, ns, 0, D);
}

static inline uint32_t m5_f32_ord(float v) {
    if (v == 0.0f) v = 0.0f; // canonicalize -0.0f -> +0.0f
    uint32_t u;
    memcpy(&u, &v, 4);
    return u ^ ((u & 0x80000000u) ? 0xffffffffu : 0x80000000u);
}

// Lightning Indexer top-k selector: O(n) 11-bit Radix Histogram + Bitset Extraction Top-K
// (full-range signed IEEE-754 order-preserving map, tie-broken by smaller index, sorted ascending, ZERO qsort!).
static void m5_idx_select_topk(const float *sc, int n_kv, int k_top, int *out_sel) {
    if (k_top <= 0) return;
    if (n_kv <= k_top) {
        for (int pos = 0; pos < n_kv; pos++) out_sel[pos] = pos;
        return;
    }
    if (k_top <= 2048) {
        uint32_t hist[2048];
        memset(hist, 0, sizeof(hist));
        uint16_t bins_s[8192];
        uint16_t *bins = (n_kv <= 8192) ? bins_s : (uint16_t *)malloc((size_t)n_kv * sizeof(uint16_t));
        int nw = (n_kv + 63) >> 6;
        uint64_t bits_s[256];
        uint64_t *bits = (nw <= 256) ? bits_s : (uint64_t *)malloc((size_t)nw * sizeof(uint64_t));
        if (bins && bits) {
            for (int pos = 0; pos < n_kv; pos++) {
                uint32_t bin = m5_f32_ord(sc[pos]) >> 21;
                bins[pos] = (uint16_t)bin;
                hist[bin]++;
            }
            int above = 0, tbin = 0;
            for (int bin = 2047; bin >= 0; bin--) {
                int c = (int)hist[bin];
                if (above + c >= k_top) { tbin = bin; break; }
                above += c;
            }
            int need = k_top - above;
            memset(bits, 0, (size_t)nw * sizeof(uint64_t));
            if (need == (int)hist[tbin]) {
                for (int pos = 0; pos < n_kv; pos++)
                    if ((int)bins[pos] >= tbin) bits[pos >> 6] |= 1ULL << (pos & 63);
            } else {
                uint64_t heap[2048];
                int heap_n = 0;
                for (int pos = 0; pos < n_kv; pos++) {
                    int bn = (int)bins[pos];
                    if (bn > tbin) {
                        bits[pos >> 6] |= 1ULL << (pos & 63);
                    } else if (bn == tbin) {
                        uint64_t key = ((uint64_t)m5_f32_ord(sc[pos]) << 32) | (uint32_t)(~pos);
                        if (heap_n < need) {
                            int i = heap_n++;
                            while (i > 0) {
                                int par = (i - 1) >> 1;
                                if (heap[par] <= key) break;
                                heap[i] = heap[par];
                                i = par;
                            }
                            heap[i] = key;
                        } else if (key > heap[0]) {
                            int i = 0;
                            for (;;) {
                                int l = (i << 1) + 1;
                                if (l >= need) break;
                                int sm = (l + 1 < need && heap[l + 1] < heap[l]) ? l + 1 : l;
                                if (key <= heap[sm]) break;
                                heap[i] = heap[sm];
                                i = sm;
                            }
                            heap[i] = key;
                        }
                    }
                }
                for (int i = 0; i < heap_n; i++) {
                    int pos = (int)(~(uint32_t)heap[i]);
                    bits[pos >> 6] |= 1ULL << (pos & 63);
                }
            }
            int out_n = 0;
            for (int w = 0; w < nw; w++) {
                uint64_t m = bits[w];
                int base = w << 6;
                while (m) {
                    int tz = __builtin_ctzll(m);
                    out_sel[out_n++] = base + tz;
                    m &= m - 1;
                }
            }
            if (bins != bins_s) free(bins);
            if (bits != bits_s) free(bits);
            return;
        }
        if (bins && bins != bins_s) free(bins);
        if (bits && bits != bits_s) free(bits);
    }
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

// Load np <= 8 dense (sel == NULL) or sparse (sel != NULL) MQA KV positions into k_sl[hd, 8] & v_sl[8, hd].
static inline void m5_kv_load_chunk8(const RqSeq *s, int hd, uint64_t loff, const int *sel,
                                     int start, int n_tot, float *k_sl, float *v_sl) {
    int np = n_tot - start < 8 ? n_tot - start : 8;
    if (!sel) {
        int off = 0;
        while (off < np) {
            int pos = start + off;
            int tin = pos % ATT_T;
            int run = ATT_T - tin;
            if (run > np - off) run = np - off;
            q4e_kv_dequant_slice(s, hd, 1, loff, 0, pos, run, off, 8, k_sl, v_sl);
            off += run;
        }
    } else {
        int p = 0;
        while (p < np) {
            int pos0 = sel[start + p];
            int tile0 = pos0 / ATT_T;
            int run = 1;
            while (p + run < np && sel[start + p + run] == pos0 + run && (sel[start + p + run] / ATT_T) == tile0)
                run++;
            q4e_kv_dequant_slice(s, hd, 1, loff, 0, pos0, run, p, 8, k_sl, v_sl);
            p += run;
        }
    }
}

static inline void m5_cvt_f16_row(const uint16_t *src, float *dst, int n) {
    int j = 0;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
    for (; j + 16 <= n; j += 16)
        _mm512_storeu_ps(dst + j, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(src + j))));
#elif defined(__F16C__) && defined(__AVX2__) && !defined(GWENEDEG_GENERIC)
    for (; j + 8 <= n; j += 8)
        _mm256_storeu_ps(dst + j, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + j))));
#endif
    for (; j < n; j++) dst[j] = fp16_to_f32(src[j]);
}

static inline float m5_idx_score_one_key(const float *qb, const float *wb, int ih, int id, const float *kt) {
    float tot_s = 0.0f;
    int h_i = 0;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
    if ((id & 15) == 0) {
        for (; h_i + 4 <= ih; h_i += 4) {
            const float *q0 = qb + (size_t)(h_i + 0) * id;
            const float *q1 = qb + (size_t)(h_i + 1) * id;
            const float *q2 = qb + (size_t)(h_i + 2) * id;
            const float *q3 = qb + (size_t)(h_i + 3) * id;
            __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
            __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
            for (int j = 0; j < id; j += 16) {
                __m512 kv = _mm512_loadu_ps(kt + j);
                s0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0 + j), kv, s0);
                s1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1 + j), kv, s1);
                s2 = _mm512_fmadd_ps(_mm512_loadu_ps(q2 + j), kv, s2);
                s3 = _mm512_fmadd_ps(_mm512_loadu_ps(q3 + j), kv, s3);
            }
            float d0 = _mm512_reduce_add_ps(s0), d1 = _mm512_reduce_add_ps(s1);
            float d2 = _mm512_reduce_add_ps(s2), d3 = _mm512_reduce_add_ps(s3);
            if (d0 > 0.0f) tot_s += d0 * wb[h_i + 0];
            if (d1 > 0.0f) tot_s += d1 * wb[h_i + 1];
            if (d2 > 0.0f) tot_s += d2 * wb[h_i + 2];
            if (d3 > 0.0f) tot_s += d3 * wb[h_i + 3];
        }
    }
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
    if ((id & 7) == 0) {
        for (; h_i + 4 <= ih; h_i += 4) {
            const float *q0 = qb + (size_t)(h_i + 0) * id;
            const float *q1 = qb + (size_t)(h_i + 1) * id;
            const float *q2 = qb + (size_t)(h_i + 2) * id;
            const float *q3 = qb + (size_t)(h_i + 3) * id;
            __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
            __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
            for (int j = 0; j < id; j += 8) {
                __m256 kv = _mm256_loadu_ps(kt + j);
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + j), kv, s0);
                s1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + j), kv, s1);
                s2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + j), kv, s2);
                s3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + j), kv, s3);
            }
            float d0 = q4e_hsum8_f32(s0), d1 = q4e_hsum8_f32(s1);
            float d2 = q4e_hsum8_f32(s2), d3 = q4e_hsum8_f32(s3);
            if (d0 > 0.0f) tot_s += d0 * wb[h_i + 0];
            if (d1 > 0.0f) tot_s += d1 * wb[h_i + 1];
            if (d2 > 0.0f) tot_s += d2 * wb[h_i + 2];
            if (d3 > 0.0f) tot_s += d3 * wb[h_i + 3];
        }
    }
#endif
    for (; h_i < ih; h_i++) {
        float d_hk = rq_dot16(qb + (size_t)h_i * id, kt, id);
        if (d_hk > 0.0f) tot_s += d_hk * wb[h_i];
    }
    return tot_s;
}

static inline void m5_idx_score_4k_one_q(const float *qb, const float *wb, int ih, int id,
                                         const float *k0, const float *k1, const float *k2, const float *k3,
                                         float *out4) {
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
    if ((id & 15) == 0) {
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        for (int h_i = 0; h_i < ih; h_i++) {
            const float *qh = qb + (size_t)h_i * id;
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            for (int j = 0; j < id; j += 16) {
                __m512 qv = _mm512_loadu_ps(qh + j);
                a0 = _mm512_fmadd_ps(qv, _mm512_loadu_ps(k0 + j), a0);
                a1 = _mm512_fmadd_ps(qv, _mm512_loadu_ps(k1 + j), a1);
                a2 = _mm512_fmadd_ps(qv, _mm512_loadu_ps(k2 + j), a2);
                a3 = _mm512_fmadd_ps(qv, _mm512_loadu_ps(k3 + j), a3);
            }
            float w = wb[h_i];
            float d0 = _mm512_reduce_add_ps(a0), d1 = _mm512_reduce_add_ps(a1);
            float d2 = _mm512_reduce_add_ps(a2), d3 = _mm512_reduce_add_ps(a3);
            if (d0 > 0.0f) t0 += d0 * w;
            if (d1 > 0.0f) t1 += d1 * w;
            if (d2 > 0.0f) t2 += d2 * w;
            if (d3 > 0.0f) t3 += d3 * w;
        }
        out4[0] = t0; out4[1] = t1; out4[2] = t2; out4[3] = t3;
        return;
    }
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
    if ((id & 7) == 0) {
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        for (int h_i = 0; h_i < ih; h_i++) {
            const float *qh = qb + (size_t)h_i * id;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (int j = 0; j < id; j += 8) {
                __m256 qv = _mm256_loadu_ps(qh + j);
                a0 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k0 + j), a0);
                a1 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k1 + j), a1);
                a2 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k2 + j), a2);
                a3 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k3 + j), a3);
            }
            float w = wb[h_i];
            float d0 = q4e_hsum8_f32(a0), d1 = q4e_hsum8_f32(a1);
            float d2 = q4e_hsum8_f32(a2), d3 = q4e_hsum8_f32(a3);
            if (d0 > 0.0f) t0 += d0 * w;
            if (d1 > 0.0f) t1 += d1 * w;
            if (d2 > 0.0f) t2 += d2 * w;
            if (d3 > 0.0f) t3 += d3 * w;
        }
        out4[0] = t0; out4[1] = t1; out4[2] = t2; out4[3] = t3;
        return;
    }
#endif
    out4[0] = m5_idx_score_one_key(qb, wb, ih, id, k0);
    out4[1] = m5_idx_score_one_key(qb, wb, ih, id, k1);
    out4[2] = m5_idx_score_one_key(qb, wb, ih, id, k2);
    out4[3] = m5_idx_score_one_key(qb, wb, ih, id, k3);
}

static inline void m5_idx_score_range(const float *qb, const float *wb, int ih, int id,
                                      const uint16_t *idx_k_base, int t0, int t1, float *sc_out) {
    float kt[4][256] __attribute__((aligned(64)));
    int t = t0;
    if (id <= 256) {
        for (; t + 4 <= t1; t += 4) {
            m5_cvt_f16_row(idx_k_base + (size_t)(t + 0) * id, kt[0], id);
            m5_cvt_f16_row(idx_k_base + (size_t)(t + 1) * id, kt[1], id);
            m5_cvt_f16_row(idx_k_base + (size_t)(t + 2) * id, kt[2], id);
            m5_cvt_f16_row(idx_k_base + (size_t)(t + 3) * id, kt[3], id);
            m5_idx_score_4k_one_q(qb, wb, ih, id, kt[0], kt[1], kt[2], kt[3], sc_out + t);
        }
    }
    float kt1[1024] __attribute__((aligned(64)));
    for (; t < t1; t++) {
        m5_cvt_f16_row(idx_k_base + (size_t)t * id, kt1, id);
        sc_out[t] = m5_idx_score_one_key(qb, wb, ih, id, kt1);
    }
}

// Chunk-cached FP32 MQA slice update (np <= 8 positions, H <= 32 query heads, hd <= 512, hd % 8 == 0):
// Direct pointers into L3-resident att_k_f32/att_v_f32 -> zero KV dequant, zero copy, 2-head x 4-key FMA blocking!
#if (defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))) && !defined(GWENEDEG_GENERIC)
static __attribute__((noinline)) void m5_att_slice_cached(
    const float *q_buf, int H, const float *const *kp, const float *const *vp,
    int np, int hd, float scale, float *acc_buf, float *m_buf, float *l_buf) {
    float sc[32][8] __attribute__((aligned(64)));
#if defined(__AVX512F__)
    if (np == 8 && (hd & 15) == 0) {
        for (int p0 = 0; p0 < 8; p0 += 4) {
            const float *k0 = kp[p0 + 0], *k1 = kp[p0 + 1], *k2 = kp[p0 + 2], *k3 = kp[p0 + 3];
            int h = 0;
            for (; h + 2 <= H; h += 2) {
                const float *qh0 = q_buf + (size_t)(h + 0) * hd;
                const float *qh1 = q_buf + (size_t)(h + 1) * hd;
                __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
                __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
                for (int d = 0; d < hd; d += 16) {
                    __m512 q0 = _mm512_loadu_ps(qh0 + d), q1 = _mm512_loadu_ps(qh1 + d);
                    __m512 kv0 = _mm512_loadu_ps(k0 + d);
                    a00 = _mm512_fmadd_ps(q0, kv0, a00); a10 = _mm512_fmadd_ps(q1, kv0, a10);
                    __m512 kv1 = _mm512_loadu_ps(k1 + d);
                    a01 = _mm512_fmadd_ps(q0, kv1, a01); a11 = _mm512_fmadd_ps(q1, kv1, a11);
                    __m512 kv2 = _mm512_loadu_ps(k2 + d);
                    a02 = _mm512_fmadd_ps(q0, kv2, a02); a12 = _mm512_fmadd_ps(q1, kv2, a12);
                    __m512 kv3 = _mm512_loadu_ps(k3 + d);
                    a03 = _mm512_fmadd_ps(q0, kv3, a03); a13 = _mm512_fmadd_ps(q1, kv3, a13);
                }
                sc[h + 0][p0 + 0] = _mm512_reduce_add_ps(a00) * scale; sc[h + 1][p0 + 0] = _mm512_reduce_add_ps(a10) * scale;
                sc[h + 0][p0 + 1] = _mm512_reduce_add_ps(a01) * scale; sc[h + 1][p0 + 1] = _mm512_reduce_add_ps(a11) * scale;
                sc[h + 0][p0 + 2] = _mm512_reduce_add_ps(a02) * scale; sc[h + 1][p0 + 2] = _mm512_reduce_add_ps(a12) * scale;
                sc[h + 0][p0 + 3] = _mm512_reduce_add_ps(a03) * scale; sc[h + 1][p0 + 3] = _mm512_reduce_add_ps(a13) * scale;
            }
            for (; h < H; h++) {
                const float *qh = q_buf + (size_t)h * hd;
                for (int p = 0; p < 4; p++) sc[h][p0 + p] = rq_dot16(qh, kp[p0 + p], hd) * scale;
            }
        }
        float w_mat[32][8] __attribute__((aligned(32)));
        float alpha_v[32];
        for (int h = 0; h < H; h++) {
            float m_old = m_buf[h], m_new = m_old;
            for (int p = 0; p < 8; p++) if (sc[h][p] > m_new) m_new = sc[h][p];
            float a = (l_buf[h] > 0.0f) ? expf(m_old - m_new) : 0.0f;
            float l_add = 0.0f;
            for (int p = 0; p < 8; p++) {
                float w = expf(sc[h][p] - m_new);
                w_mat[h][p] = w;
                l_add += w;
            }
            alpha_v[h] = a;
            m_buf[h] = m_new;
            l_buf[h] = l_buf[h] * a + l_add;
        }
        const float *vp0 = vp[0], *vp1 = vp[1], *vp2 = vp[2], *vp3 = vp[3];
        const float *vp4 = vp[4], *vp5 = vp[5], *vp6 = vp[6], *vp7 = vp[7];
        for (int d = 0; d < hd; d += 16) {
            __m512 v0 = _mm512_loadu_ps(vp0 + d), v1 = _mm512_loadu_ps(vp1 + d);
            __m512 v2 = _mm512_loadu_ps(vp2 + d), v3 = _mm512_loadu_ps(vp3 + d);
            __m512 v4 = _mm512_loadu_ps(vp4 + d), v5 = _mm512_loadu_ps(vp5 + d);
            __m512 v6 = _mm512_loadu_ps(vp6 + d), v7 = _mm512_loadu_ps(vp7 + d);
            for (int h = 0; h < H; h++) {
                float *ah = acc_buf + (size_t)h * hd + d;
                const float *wh = w_mat[h];
                __m512 acc = _mm512_mul_ps(_mm512_loadu_ps(ah), _mm512_set1_ps(alpha_v[h]));
                acc = _mm512_fmadd_ps(_mm512_set1_ps(wh[0]), v0, acc);
                acc = _mm512_fmadd_ps(_mm512_set1_ps(wh[1]), v1, acc);
                acc = _mm512_fmadd_ps(_mm512_set1_ps(wh[2]), v2, acc);
                acc = _mm512_fmadd_ps(_mm512_set1_ps(wh[3]), v3, acc);
                acc = _mm512_fmadd_ps(_mm512_set1_ps(wh[4]), v4, acc);
                acc = _mm512_fmadd_ps(_mm512_set1_ps(wh[5]), v5, acc);
                acc = _mm512_fmadd_ps(_mm512_set1_ps(wh[6]), v6, acc);
                acc = _mm512_fmadd_ps(_mm512_set1_ps(wh[7]), v7, acc);
                _mm512_storeu_ps(ah, acc);
            }
        }
        return;
    }
#endif
    if (np == 8) {
        // Branchless fast path (99.6% of calls): 2-head x 4-key K-dots + 16-head V-reuse!
        for (int p0 = 0; p0 < 8; p0 += 4) {
            const float *k0 = kp[p0 + 0], *k1 = kp[p0 + 1], *k2 = kp[p0 + 2], *k3 = kp[p0 + 3];
            int h = 0;
            for (; h + 2 <= H; h += 2) {
                const float *qh0 = q_buf + (size_t)(h + 0) * hd;
                const float *qh1 = q_buf + (size_t)(h + 1) * hd;
                __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
                __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
                for (int d = 0; d < hd; d += 8) {
                    __m256 q0 = _mm256_loadu_ps(qh0 + d), q1 = _mm256_loadu_ps(qh1 + d);
                    __m256 kv0 = _mm256_loadu_ps(k0 + d);
                    a00 = _mm256_fmadd_ps(q0, kv0, a00); a10 = _mm256_fmadd_ps(q1, kv0, a10);
                    __m256 kv1 = _mm256_loadu_ps(k1 + d);
                    a01 = _mm256_fmadd_ps(q0, kv1, a01); a11 = _mm256_fmadd_ps(q1, kv1, a11);
                    __m256 kv2 = _mm256_loadu_ps(k2 + d);
                    a02 = _mm256_fmadd_ps(q0, kv2, a02); a12 = _mm256_fmadd_ps(q1, kv2, a12);
                    __m256 kv3 = _mm256_loadu_ps(k3 + d);
                    a03 = _mm256_fmadd_ps(q0, kv3, a03); a13 = _mm256_fmadd_ps(q1, kv3, a13);
                }
                sc[h + 0][p0 + 0] = q4e_hsum8_f32(a00) * scale; sc[h + 1][p0 + 0] = q4e_hsum8_f32(a10) * scale;
                sc[h + 0][p0 + 1] = q4e_hsum8_f32(a01) * scale; sc[h + 1][p0 + 1] = q4e_hsum8_f32(a11) * scale;
                sc[h + 0][p0 + 2] = q4e_hsum8_f32(a02) * scale; sc[h + 1][p0 + 2] = q4e_hsum8_f32(a12) * scale;
                sc[h + 0][p0 + 3] = q4e_hsum8_f32(a03) * scale; sc[h + 1][p0 + 3] = q4e_hsum8_f32(a13) * scale;
            }
            for (; h < H; h++) {
                const float *qh = q_buf + (size_t)h * hd;
                for (int p = 0; p < 4; p++) sc[h][p0 + p] = rq_dot16(qh, kp[p0 + p], hd) * scale;
            }
        }
        float w_mat[32][8] __attribute__((aligned(32)));
        float alpha_v[32];
        for (int h = 0; h < H; h++) {
            float m_old = m_buf[h], m_new = m_old;
            for (int p = 0; p < 8; p++) if (sc[h][p] > m_new) m_new = sc[h][p];
            float a = (l_buf[h] > 0.0f) ? expf(m_old - m_new) : 0.0f;
            float l_add = 0.0f;
            for (int p = 0; p < 8; p++) {
                float w = expf(sc[h][p] - m_new);
                w_mat[h][p] = w;
                l_add += w;
            }
            alpha_v[h] = a;
            m_buf[h] = m_new;
            l_buf[h] = l_buf[h] * a + l_add;
        }
        const float *vp0 = vp[0], *vp1 = vp[1], *vp2 = vp[2], *vp3 = vp[3];
        const float *vp4 = vp[4], *vp5 = vp[5], *vp6 = vp[6], *vp7 = vp[7];
        for (int d = 0; d < hd; d += 8) {
            __m256 v0 = _mm256_loadu_ps(vp0 + d), v1 = _mm256_loadu_ps(vp1 + d);
            __m256 v2 = _mm256_loadu_ps(vp2 + d), v3 = _mm256_loadu_ps(vp3 + d);
            __m256 v4 = _mm256_loadu_ps(vp4 + d), v5 = _mm256_loadu_ps(vp5 + d);
            __m256 v6 = _mm256_loadu_ps(vp6 + d), v7 = _mm256_loadu_ps(vp7 + d);
            for (int h = 0; h < H; h++) {
                float *ah = acc_buf + (size_t)h * hd + d;
                const float *wh = w_mat[h];
                __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(ah), _mm256_set1_ps(alpha_v[h]));
                acc = _mm256_fmadd_ps(_mm256_set1_ps(wh[0]), v0, acc);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(wh[1]), v1, acc);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(wh[2]), v2, acc);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(wh[3]), v3, acc);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(wh[4]), v4, acc);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(wh[5]), v5, acc);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(wh[6]), v6, acc);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(wh[7]), v7, acc);
                _mm256_storeu_ps(ah, acc);
            }
        }
        return;
    }
    for (int p0 = 0; p0 < np; p0 += 4) {
        const int pn = np - p0 < 4 ? np - p0 : 4;
        const float *k0 = kp[p0 + 0];
        const float *k1 = pn > 1 ? kp[p0 + 1] : k0;
        const float *k2 = pn > 2 ? kp[p0 + 2] : k0;
        const float *k3 = pn > 3 ? kp[p0 + 3] : k0;
        int h = 0;
        for (; h + 2 <= H; h += 2) {
            const float *qh0 = q_buf + (size_t)(h + 0) * hd;
            const float *qh1 = q_buf + (size_t)(h + 1) * hd;
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
            for (int d = 0; d < hd; d += 8) {
                __m256 q0 = _mm256_loadu_ps(qh0 + d), q1 = _mm256_loadu_ps(qh1 + d);
                __m256 kv;
                kv = _mm256_loadu_ps(k0 + d); a00 = _mm256_fmadd_ps(q0, kv, a00); a10 = _mm256_fmadd_ps(q1, kv, a10);
                if (pn > 1) { kv = _mm256_loadu_ps(k1 + d); a01 = _mm256_fmadd_ps(q0, kv, a01); a11 = _mm256_fmadd_ps(q1, kv, a11); }
                if (pn > 2) { kv = _mm256_loadu_ps(k2 + d); a02 = _mm256_fmadd_ps(q0, kv, a02); a12 = _mm256_fmadd_ps(q1, kv, a12); }
                if (pn > 3) { kv = _mm256_loadu_ps(k3 + d); a03 = _mm256_fmadd_ps(q0, kv, a03); a13 = _mm256_fmadd_ps(q1, kv, a13); }
            }
            sc[h + 0][p0 + 0] = q4e_hsum8_f32(a00) * scale; sc[h + 1][p0 + 0] = q4e_hsum8_f32(a10) * scale;
            if (pn > 1) { sc[h + 0][p0 + 1] = q4e_hsum8_f32(a01) * scale; sc[h + 1][p0 + 1] = q4e_hsum8_f32(a11) * scale; }
            if (pn > 2) { sc[h + 0][p0 + 2] = q4e_hsum8_f32(a02) * scale; sc[h + 1][p0 + 2] = q4e_hsum8_f32(a12) * scale; }
            if (pn > 3) { sc[h + 0][p0 + 3] = q4e_hsum8_f32(a03) * scale; sc[h + 1][p0 + 3] = q4e_hsum8_f32(a13) * scale; }
        }
        for (; h < H; h++) {
            const float *qh = q_buf + (size_t)h * hd;
            for (int p = 0; p < pn; p++) sc[h][p0 + p] = rq_dot16(qh, kp[p0 + p], hd) * scale;
        }
    }
    float w_mat[32][8] __attribute__((aligned(32)));
    float alpha_v[32];
    for (int h = 0; h < H; h++) {
        float m_old = m_buf[h], m_new = m_old;
        for (int p = 0; p < np; p++) if (sc[h][p] > m_new) m_new = sc[h][p];
        float a = (l_buf[h] > 0.0f) ? expf(m_old - m_new) : 0.0f;
        float l_add = 0.0f;
        for (int p = 0; p < np; p++) {
            float w = expf(sc[h][p] - m_new);
            w_mat[h][p] = w;
            l_add += w;
        }
        alpha_v[h] = a;
        m_buf[h] = m_new;
        l_buf[h] = l_buf[h] * a + l_add;
    }
    // Load each V[p][d..d+7] ONCE across all H heads (16x reuse in registers!)
    for (int d = 0; d < hd; d += 8) {
        __m256 v0 = _mm256_loadu_ps(vp[0] + d);
        __m256 v1 = np > 1 ? _mm256_loadu_ps(vp[1] + d) : _mm256_setzero_ps();
        __m256 v2 = np > 2 ? _mm256_loadu_ps(vp[2] + d) : _mm256_setzero_ps();
        __m256 v3 = np > 3 ? _mm256_loadu_ps(vp[3] + d) : _mm256_setzero_ps();
        __m256 v4 = np > 4 ? _mm256_loadu_ps(vp[4] + d) : _mm256_setzero_ps();
        __m256 v5 = np > 5 ? _mm256_loadu_ps(vp[5] + d) : _mm256_setzero_ps();
        __m256 v6 = np > 6 ? _mm256_loadu_ps(vp[6] + d) : _mm256_setzero_ps();
        __m256 v7 = np > 7 ? _mm256_loadu_ps(vp[7] + d) : _mm256_setzero_ps();
        for (int h = 0; h < H; h++) {
            float *ah = acc_buf + (size_t)h * hd + d;
            __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(ah), _mm256_set1_ps(alpha_v[h]));
            acc = _mm256_fmadd_ps(_mm256_set1_ps(w_mat[h][0]), v0, acc);
            if (np > 1) acc = _mm256_fmadd_ps(_mm256_set1_ps(w_mat[h][1]), v1, acc);
            if (np > 2) acc = _mm256_fmadd_ps(_mm256_set1_ps(w_mat[h][2]), v2, acc);
            if (np > 3) acc = _mm256_fmadd_ps(_mm256_set1_ps(w_mat[h][3]), v3, acc);
            if (np > 4) acc = _mm256_fmadd_ps(_mm256_set1_ps(w_mat[h][4]), v4, acc);
            if (np > 5) acc = _mm256_fmadd_ps(_mm256_set1_ps(w_mat[h][5]), v5, acc);
            if (np > 6) acc = _mm256_fmadd_ps(_mm256_set1_ps(w_mat[h][6]), v6, acc);
            if (np > 7) acc = _mm256_fmadd_ps(_mm256_set1_ps(w_mat[h][7]), v7, acc);
            _mm256_storeu_ps(ah, acc);
        }
    }
}
#endif

static inline void m5_gdp_update_row(float *Sj, const float *kn, int d, float decay, float bt, float vj,
                                     const float *qn, float *out_y) {
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
    __m512 vdec = _mm512_set1_ps(decay);
    __m512 p = _mm512_setzero_ps();
    int c_i = 0;
    if (decay != 1.0f) {
        for (; c_i + 16 <= d; c_i += 16)
            p = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_loadu_ps(Sj + c_i), vdec), _mm512_loadu_ps(kn + c_i), p);
    } else {
        for (; c_i + 16 <= d; c_i += 16)
            p = _mm512_fmadd_ps(_mm512_loadu_ps(Sj + c_i), _mm512_loadu_ps(kn + c_i), p);
    }
    float pred = _mm512_reduce_add_ps(p);
    for (; c_i < d; c_i++) pred += (Sj[c_i] * decay) * kn[c_i];
    float delta = (vj - pred) * bt;
    __m512 vd = _mm512_set1_ps(delta);
    c_i = 0;
    if (qn) {
        __m512 yv = _mm512_setzero_ps();
        if (decay != 1.0f) {
            for (; c_i + 16 <= d; c_i += 16) {
                __m512 ns = _mm512_fmadd_ps(vd, _mm512_loadu_ps(kn + c_i), _mm512_mul_ps(_mm512_loadu_ps(Sj + c_i), vdec));
                _mm512_storeu_ps(Sj + c_i, ns);
                yv = _mm512_fmadd_ps(ns, _mm512_loadu_ps(qn + c_i), yv);
            }
        } else {
            for (; c_i + 16 <= d; c_i += 16) {
                __m512 ns = _mm512_fmadd_ps(vd, _mm512_loadu_ps(kn + c_i), _mm512_loadu_ps(Sj + c_i));
                _mm512_storeu_ps(Sj + c_i, ns);
                yv = _mm512_fmadd_ps(ns, _mm512_loadu_ps(qn + c_i), yv);
            }
        }
        float y = _mm512_reduce_add_ps(yv);
        for (; c_i < d; c_i++) { Sj[c_i] = Sj[c_i] * decay + delta * kn[c_i]; y += Sj[c_i] * qn[c_i]; }
        *out_y = y;
    } else {
        if (decay != 1.0f) {
            for (; c_i + 16 <= d; c_i += 16)
                _mm512_storeu_ps(Sj + c_i, _mm512_fmadd_ps(vd, _mm512_loadu_ps(kn + c_i), _mm512_mul_ps(_mm512_loadu_ps(Sj + c_i), vdec)));
        } else {
            for (; c_i + 16 <= d; c_i += 16)
                _mm512_storeu_ps(Sj + c_i, _mm512_fmadd_ps(vd, _mm512_loadu_ps(kn + c_i), _mm512_loadu_ps(Sj + c_i)));
        }
        for (; c_i < d; c_i++) Sj[c_i] = Sj[c_i] * decay + delta * kn[c_i];
    }
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
    __m256 vdec = _mm256_set1_ps(decay);
    __m256 p0 = _mm256_setzero_ps(), p1 = _mm256_setzero_ps();
    int c_i = 0;
    for (; c_i + 16 <= d; c_i += 16) {
        p0 = _mm256_fmadd_ps(_mm256_loadu_ps(Sj + c_i + 0), _mm256_loadu_ps(kn + c_i + 0), p0);
        p1 = _mm256_fmadd_ps(_mm256_loadu_ps(Sj + c_i + 8), _mm256_loadu_ps(kn + c_i + 8), p1);
    }
    float pred = q4e_hsum8_f32(_mm256_add_ps(p0, p1));
    for (; c_i < d; c_i++) pred += Sj[c_i] * kn[c_i];
    if (decay != 1.0f) pred *= decay;
    float delta = (vj - pred) * bt;
    __m256 vd = _mm256_set1_ps(delta);
    c_i = 0;
    if (qn) {
        __m256 y0 = _mm256_setzero_ps(), y1 = _mm256_setzero_ps();
        if (decay != 1.0f) {
            for (; c_i + 16 <= d; c_i += 16) {
                __m256 n0 = _mm256_fmadd_ps(vd, _mm256_loadu_ps(kn + c_i + 0), _mm256_mul_ps(_mm256_loadu_ps(Sj + c_i + 0), vdec));
                __m256 n1 = _mm256_fmadd_ps(vd, _mm256_loadu_ps(kn + c_i + 8), _mm256_mul_ps(_mm256_loadu_ps(Sj + c_i + 8), vdec));
                _mm256_storeu_ps(Sj + c_i + 0, n0);
                _mm256_storeu_ps(Sj + c_i + 8, n1);
                y0 = _mm256_fmadd_ps(n0, _mm256_loadu_ps(qn + c_i + 0), y0);
                y1 = _mm256_fmadd_ps(n1, _mm256_loadu_ps(qn + c_i + 8), y1);
            }
        } else {
            for (; c_i + 16 <= d; c_i += 16) {
                __m256 n0 = _mm256_fmadd_ps(vd, _mm256_loadu_ps(kn + c_i + 0), _mm256_loadu_ps(Sj + c_i + 0));
                __m256 n1 = _mm256_fmadd_ps(vd, _mm256_loadu_ps(kn + c_i + 8), _mm256_loadu_ps(Sj + c_i + 8));
                _mm256_storeu_ps(Sj + c_i + 0, n0);
                _mm256_storeu_ps(Sj + c_i + 8, n1);
                y0 = _mm256_fmadd_ps(n0, _mm256_loadu_ps(qn + c_i + 0), y0);
                y1 = _mm256_fmadd_ps(n1, _mm256_loadu_ps(qn + c_i + 8), y1);
            }
        }
        float y = q4e_hsum8_f32(_mm256_add_ps(y0, y1));
        for (; c_i < d; c_i++) { Sj[c_i] = Sj[c_i] * decay + delta * kn[c_i]; y += Sj[c_i] * qn[c_i]; }
        *out_y = y;
    } else {
        if (decay != 1.0f) {
            for (; c_i + 16 <= d; c_i += 16) {
                _mm256_storeu_ps(Sj + c_i + 0, _mm256_fmadd_ps(vd, _mm256_loadu_ps(kn + c_i + 0), _mm256_mul_ps(_mm256_loadu_ps(Sj + c_i + 0), vdec)));
                _mm256_storeu_ps(Sj + c_i + 8, _mm256_fmadd_ps(vd, _mm256_loadu_ps(kn + c_i + 8), _mm256_mul_ps(_mm256_loadu_ps(Sj + c_i + 8), vdec)));
            }
        } else {
            for (; c_i + 16 <= d; c_i += 16) {
                _mm256_storeu_ps(Sj + c_i + 0, _mm256_fmadd_ps(vd, _mm256_loadu_ps(kn + c_i + 0), _mm256_loadu_ps(Sj + c_i + 0)));
                _mm256_storeu_ps(Sj + c_i + 8, _mm256_fmadd_ps(vd, _mm256_loadu_ps(kn + c_i + 8), _mm256_loadu_ps(Sj + c_i + 8)));
            }
        }
        for (; c_i < d; c_i++) Sj[c_i] = Sj[c_i] * decay + delta * kn[c_i];
    }
#else
    if (decay != 1.0f) {
        for (int c_i = 0; c_i < d; c_i++) Sj[c_i] *= decay;
    }
    float pred = rq_dot16(Sj, kn, d);
    float delta = (vj - pred) * bt;
    for (int c_i = 0; c_i < d; c_i++) Sj[c_i] += delta * kn[c_i];
    if (qn) *out_y = rq_dot16(Sj, qn, d);
#endif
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
    static int m5_prof_env = -1;
    int pe = __atomic_load_n(&m5_prof_env, __ATOMIC_ACQUIRE);
    if (pe < 0) {
        const char *e = getenv("GWENEDEG_M5_PROF");
        pe = (e && e[0] && e[0] != '0') ? atoi(e) : 0;
        __atomic_store_n(&m5_prof_env, pe, __ATOMIC_RELEASE);
    }
    int prof = (tid == 0 && pe && (nb >= 32 || pe >= 2));
    double pt[16] = {0}, pt0 = prof ? rq_now() : 0.0;
    #define M5_PT(idx) do { if (prof) { double _t = rq_now(); pt[idx] += _t - pt0; pt0 = _t; } } while (0)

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
    M5_PT(0); // emb

    // 2. Layers
    for (int l = 0; l < p->n_layers; l++) {
        const M5Layer *L = &q->layer[l];
        const int has_moe = (L->ffn_kind == M5_FFN_MOE);

        // 2a. Pre-mixer read (+ pre-mixer shortcut read for Latent Shortcut MoE)
        //     + parallel AVX2 BLIS X pre-pack of Sc->cur when nb >= 16 (shared across all 5-6 mixer projections!)
        if (Sc->blis_xp && nb >= 16) {
            const int np_x = (nb + 5) / 6;
            PH_BEGIN(np_x, 1)
            for (int p_i = lo; p_i < hi; p_i++) {
                int b0 = p_i * 6, b1 = b0 + 6 < nb ? b0 + 6 : nb;
                for (int b = b0; b < b1; b++) {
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
            }
#if Q4E_RP_BF16_ON
            q4e_blis_pack_x_slice_avx2(Sc->cur, D, D, nb, Sc->blis_xp, lo, hi);
#endif
            PH_END_NOEPI
        } else {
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
        }
        M5_PT(1); // hc_pre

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
                m5_mat_xp(&L->wq, D, Sc->blis_xp, Sc->cur, D, Sc->qkv, conv_dim, nb, i0, i1, tmp);
            }
            cur_off += b_q;
            // wk -> qkv[q_rows .. q_rows + k_rows - 1]
            if (lo < cur_off + b_k && hi > cur_off) {
                int a0 = lo > cur_off ? lo - cur_off : 0;
                int a1 = hi < cur_off + b_k ? hi - cur_off : b_k;
                int i0 = a0 * 16, i1 = a1 * 16 < k_rows ? a1 * 16 : k_rows;
                m5_mat_xp(&L->wk, D, Sc->blis_xp, Sc->cur, D, Sc->qkv + q_rows, conv_dim, nb, i0, i1, tmp);
            }
            cur_off += b_k;
            // wv -> qkv[q_rows + k_rows .. conv_dim - 1]
            if (lo < cur_off + b_v && hi > cur_off) {
                int a0 = lo > cur_off ? lo - cur_off : 0;
                int a1 = hi < cur_off + b_v ? hi - cur_off : b_v;
                int i0 = a0 * 16, i1 = a1 * 16 < v_rows ? a1 * 16 : v_rows;
                m5_mat_xp(&L->wv, D, Sc->blis_xp, Sc->cur, D, Sc->qkv + q_rows + k_rows, conv_dim, nb, i0, i1, tmp);
            }
            cur_off += b_v;
            // wg -> z
            if (lo < cur_off + b_g && hi > cur_off) {
                int a0 = lo > cur_off ? lo - cur_off : 0;
                int a1 = hi < cur_off + b_g ? hi - cur_off : b_g;
                int i0 = a0 * 16, i1 = a1 * 16 < g_rows ? a1 * 16 : g_rows;
                m5_mat_xp(&L->wg, D, Sc->blis_xp, Sc->cur, D, Sc->z, g_rows, nb, i0, i1, tmp);
            }
            cur_off += b_g;
            // ssm_alpha -> alpha
            if (lo < cur_off + b_a && hi > cur_off) {
                int a0 = lo > cur_off ? lo - cur_off : 0;
                int a1 = hi < cur_off + b_a ? hi - cur_off : b_a;
                int i0 = a0 * 16, i1 = a1 * 16 < h ? a1 * 16 : h;
                m5_mat_xp(&L->ssm_alpha, D, Sc->blis_xp, Sc->cur, D, Sc->alpha, h, nb, i0, i1, tmp);
            }
            cur_off += b_a;
            // ssm_beta -> beta
            if (lo < cur_off + b_b && hi > cur_off) {
                int a0 = lo > cur_off ? lo - cur_off : 0;
                int a1 = hi < cur_off + b_b ? hi - cur_off : b_b;
                int i0 = a0 * 16, i1 = a1 * 16 < r * h ? a1 * 16 : r * h;
                m5_mat_xp(&L->ssm_beta, D, Sc->blis_xp, Sc->cur, D, Sc->beta, r * h, nb, i0, i1, tmp);
            }
            PH_END_NOEPI
            M5_PT(2); // gdp_proj

            // Causal 1D conv (k=4) + AVX2 SiLU, parallel over channels (8 channels at a time -> contiguous qkv access!)
            float *ssm_base = s->ssm + (size_t)li * m->ssm_layer;
            const size_t cfloats = ssm_conv_floats(hy);
            const int has_ck = (s->ckw.n > 0);
            float *ck_b[16];
            if (has_ck && nb <= 16) {
                for (int b = 0; b < nb; b++) ck_b[b] = m5_ck_dst(s, li, pos0 + b);
            }
            PH_BEGIN((conv_dim + 63) / 64, 1)
            int c0 = lo * 64, c1 = hi * 64 < conv_dim ? hi * 64 : conv_dim;
            int ch = c0;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
            for (; ch + 16 <= c1; ch += 16) {
                float w0a[16], w1a[16], w2a[16], w3a[16], h0a[16], h1a[16], h2a[16];
                for (int k_i = 0; k_i < 16; k_i++) {
                    const float *cw = L->ssm_conv1d + (size_t)(ch + k_i) * 4;
                    w0a[k_i] = cw[0]; w1a[k_i] = cw[1]; w2a[k_i] = cw[2]; w3a[k_i] = cw[3];
                    if (pos0 == 0) {
                        h0a[k_i] = 0.0f; h1a[k_i] = 0.0f; h2a[k_i] = 0.0f;
                    } else {
                        const float *cs = ssm_base + (size_t)(ch + k_i) * 3;
                        h0a[k_i] = cs[0]; h1a[k_i] = cs[1]; h2a[k_i] = cs[2];
                    }
                }
                __m512 vw0 = _mm512_loadu_ps(w0a), vw1 = _mm512_loadu_ps(w1a);
                __m512 vw2 = _mm512_loadu_ps(w2a), vw3 = _mm512_loadu_ps(w3a);
                __m512 vh0 = _mm512_loadu_ps(h0a), vh1 = _mm512_loadu_ps(h1a), vh2 = _mm512_loadu_ps(h2a);
                for (int b = 0; b < nb; b++) {
                    float *qp = Sc->qkv + (size_t)b * conv_dim + ch;
                    __m512 vx = _mm512_loadu_ps(qp);
                    __m512 vy = _mm512_fmadd_ps(vw3, vx, _mm512_fmadd_ps(vw2, vh2, _mm512_fmadd_ps(vw1, vh1, _mm512_mul_ps(vw0, vh0))));
                    _mm512_storeu_ps(qp, m5_avx512_silu16(vy));
                    vh0 = vh1; vh1 = vh2; vh2 = vx;
                    if (has_ck) {
                        float *ck = (nb <= 16) ? ck_b[b] : m5_ck_dst(s, li, pos0 + b);
                        if (ck) {
                            _mm512_storeu_ps(h0a, vh0); _mm512_storeu_ps(h1a, vh1); _mm512_storeu_ps(h2a, vh2);
                            for (int k_i = 0; k_i < 16; k_i++) {
                                float *cc = ck + (size_t)(ch + k_i) * 3;
                                cc[0] = h0a[k_i]; cc[1] = h1a[k_i]; cc[2] = h2a[k_i];
                            }
                        }
                    }
                }
                _mm512_storeu_ps(h0a, vh0); _mm512_storeu_ps(h1a, vh1); _mm512_storeu_ps(h2a, vh2);
                for (int k_i = 0; k_i < 16; k_i++) {
                    float *cs = ssm_base + (size_t)(ch + k_i) * 3;
                    cs[0] = h0a[k_i]; cs[1] = h1a[k_i]; cs[2] = h2a[k_i];
                }
            }
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
            for (; ch + 8 <= c1; ch += 8) {
                float w0a[8], w1a[8], w2a[8], w3a[8], h0a[8], h1a[8], h2a[8];
                for (int k_i = 0; k_i < 8; k_i++) {
                    const float *cw = L->ssm_conv1d + (size_t)(ch + k_i) * 4;
                    w0a[k_i] = cw[0]; w1a[k_i] = cw[1]; w2a[k_i] = cw[2]; w3a[k_i] = cw[3];
                    if (pos0 == 0) {
                        h0a[k_i] = 0.0f; h1a[k_i] = 0.0f; h2a[k_i] = 0.0f;
                    } else {
                        const float *cs = ssm_base + (size_t)(ch + k_i) * 3;
                        h0a[k_i] = cs[0]; h1a[k_i] = cs[1]; h2a[k_i] = cs[2];
                    }
                }
                __m256 vw0 = _mm256_loadu_ps(w0a), vw1 = _mm256_loadu_ps(w1a);
                __m256 vw2 = _mm256_loadu_ps(w2a), vw3 = _mm256_loadu_ps(w3a);
                __m256 vh0 = _mm256_loadu_ps(h0a), vh1 = _mm256_loadu_ps(h1a), vh2 = _mm256_loadu_ps(h2a);
                for (int b = 0; b < nb; b++) {
                    float *qp = Sc->qkv + (size_t)b * conv_dim + ch;
                    __m256 vx = _mm256_loadu_ps(qp);
                    __m256 vy = _mm256_fmadd_ps(vw3, vx, _mm256_fmadd_ps(vw2, vh2, _mm256_fmadd_ps(vw1, vh1, _mm256_mul_ps(vw0, vh0))));
                    _mm256_storeu_ps(qp, m5_avx2_silu8(vy));
                    vh0 = vh1; vh1 = vh2; vh2 = vx;
                    if (has_ck) {
                        float *ck = (nb <= 16) ? ck_b[b] : m5_ck_dst(s, li, pos0 + b);
                        if (ck) {
                            _mm256_storeu_ps(h0a, vh0); _mm256_storeu_ps(h1a, vh1); _mm256_storeu_ps(h2a, vh2);
                            for (int k_i = 0; k_i < 8; k_i++) {
                                float *cc = ck + (size_t)(ch + k_i) * 3;
                                cc[0] = h0a[k_i]; cc[1] = h1a[k_i]; cc[2] = h2a[k_i];
                            }
                        }
                    }
                }
                _mm256_storeu_ps(h0a, vh0); _mm256_storeu_ps(h1a, vh1); _mm256_storeu_ps(h2a, vh2);
                for (int k_i = 0; k_i < 8; k_i++) {
                    float *cs = ssm_base + (size_t)(ch + k_i) * 3;
                    cs[0] = h0a[k_i]; cs[1] = h1a[k_i]; cs[2] = h2a[k_i];
                }
            }
#endif
            for (; ch < c1; ch++) {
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
                    if (has_ck) {
                        float *ck = (nb <= 16) ? ck_b[b] : m5_ck_dst(s, li, pos0 + b);
                        if (ck) {
                            float *cc = ck + (size_t)ch * 3;
                            cc[0] = h0; cc[1] = h1; cc[2] = h2;
                        }
                    }
                }
                cs[0] = h0; cs[1] = h1; cs[2] = h2;
            }
            PH_END_NOEPI
            M5_PT(3); // gdp_conv

            // GDP P=3 Householder recurrence + vectorized gate (fine-grained over h * n_vb = 192 tasks for 64T balance),
            // zero extra qkv/z DRAM roundtrip, AVX2 silu(z) on v_blk slice, followed by parallel per-head RMSNorm + ssm_norm
            float *state_base = ssm_base + cfloats;
            const float q_scale = 1.0f / sqrtf((float)d);
            const int n_vb = ((v & 7) == 0 && v >= 16) ? 8 : 1;
            const int v_blk = v / n_vb;
            PH_BEGIN(h * n_vb, 1)
            for (int it = lo; it < hi; it++) {
                int ih = it / n_vb, jb = it % n_vb;
                int j0 = jb * v_blk, j1 = j0 + v_blk;
                float *Sh = state_base + (size_t)ih * v * d; // [v, d]: row j is column j of S
                if (pos0 == 0) memset(Sh + (size_t)j0 * d, 0, (size_t)v_blk * d * sizeof(float));
                for (int b = 0; b < nb; b++) {
                    const float *qkv_b = Sc->qkv + (size_t)b * conv_dim;
                    float g0 = q4e_softplus(Sc->alpha[(size_t)b * h + ih] + L->ssm_dt_b[ih]) * L->ssm_a[ih];
                    if (q->ssm_decay_min < 0.0f) {
                        if (g0 < q->ssm_decay_min) g0 = q->ssm_decay_min;
                        if (g0 > 0.0f) g0 = 0.0f;
                    }
                    float decay0 = g0 < -80.0f ? 0.0f : expf(g0);

                    const float *q_raw = qkv_b + (size_t)ih * d;
                    float q_norm[128];
                    float qinv = 1.0f / sqrtf(rq_dot16(q_raw, q_raw, d) + 1e-6f);
                    for (int c_i = 0; c_i < d; c_i++) q_norm[c_i] = q_raw[c_i] * qinv;

                    const float *zb = Sc->z + (size_t)b * g_rows + (size_t)ih * v;
                    float *dst_h = Sc->dn_out + (size_t)b * g_rows + (size_t)ih * v;
                    for (int ir = 0; ir < r; ir++) {
                        float dec_ir = (ir == 0) ? decay0 : 1.0f;
                        const float *k_raw = qkv_b + (size_t)q_rows + (size_t)(ir * h + ih) * d;
                        const float *v_vec = qkv_b + (size_t)(q_rows + k_rows) + (size_t)(ir * h + ih) * v;
                        float k_norm[128];
                        float kinv = 1.0f / sqrtf(rq_dot16(k_raw, k_raw, d) + 1e-6f);
                        for (int c_i = 0; c_i < d; c_i++) k_norm[c_i] = k_raw[c_i] * kinv;

                        float bt = q4e_sigmoid(Sc->beta[(size_t)b * r * h + ir * h + ih]);
                        const float *qn_pass = (ir == r - 1) ? q_norm : NULL;
                        for (int j = j0; j < j1; j++) {
                            float y = 0.0f;
                            m5_gdp_update_row(Sh + (size_t)j * d, k_norm, d, dec_ir, bt, v_vec[j], qn_pass, &y);
                            if (qn_pass) dst_h[j] = y * q_scale;
                        }
                    }
                    // Vectorized AVX-512 / AVX2 SiLU gate on dst_h[j0..j1) (zero extra DRAM pass, 0-ULP identical across nb!)
                    int j = j0;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
                    for (; j + 16 <= j1; j += 16)
                        _mm512_storeu_ps(dst_h + j, _mm512_mul_ps(_mm512_loadu_ps(dst_h + j), m5_avx512_silu16(_mm512_loadu_ps(zb + j))));
#endif
#if defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
                    for (; j + 8 <= j1; j += 8)
                        _mm256_storeu_ps(dst_h + j, _mm256_mul_ps(_mm256_loadu_ps(dst_h + j), m5_avx2_silu8(_mm256_loadu_ps(zb + j))));
#endif
                    for (; j < j1; j++) dst_h[j] *= q4e_silu(zb[j]);
                    if (has_ck) {
                        float *ck = (nb <= 16) ? ck_b[b] : m5_ck_dst(s, li, pos0 + b);
                        if (ck) memcpy(ck + cfloats + ((size_t)ih * v + j0) * d, Sh + (size_t)j0 * d, (size_t)v_blk * d * sizeof(float));
                    }
                }
            }
            PH_END_NOEPI
            if (nb >= 16) {
                if (Sc->blis_xp) {
                    const int np_x = (nb + 5) / 6;
                    PH_BEGIN(np_x, 1)
                    for (int p_i = lo; p_i < hi; p_i++) {
                        int b0 = p_i * 6, b1 = b0 + 6 < nb ? b0 + 6 : nb;
                        for (int b = b0; b < b1; b++) {
                            for (int ih = 0; ih < h; ih++) {
                                float *dst_h = Sc->dn_out + (size_t)b * g_rows + (size_t)ih * v;
                                float ss = rq_dot16(dst_h, dst_h, v);
                                float inv = 1.0f / sqrtf(ss / (float)v + q->rms_eps);
                                const float *sn = L->ssm_norm + (size_t)ih * v;
                                for (int j = 0; j < v; j++) dst_h[j] = dst_h[j] * inv * sn[j];
                            }
                        }
                    }
#if Q4E_RP_BF16_ON
                    q4e_blis_pack_x_slice_avx2(Sc->dn_out, g_rows, g_rows, nb, Sc->blis_xp, lo, hi);
#endif
                    PH_END_NOEPI
                } else {
                    PH_BEGIN(nb, 1)
                    for (int b = lo; b < hi; b++) {
                        for (int ih = 0; ih < h; ih++) {
                            float *dst_h = Sc->dn_out + (size_t)b * g_rows + (size_t)ih * v;
                            float ss = rq_dot16(dst_h, dst_h, v);
                            float inv = 1.0f / sqrtf(ss / (float)v + q->rms_eps);
                            const float *sn = L->ssm_norm + (size_t)ih * v;
                            for (int j = 0; j < v; j++) dst_h[j] = dst_h[j] * inv * sn[j];
                        }
                    }
                    PH_END_NOEPI
                }
            } else {
                PH_BEGIN(nb * h, 1)
                for (int it = lo; it < hi; it++) {
                    int b = it / h, ih = it % h;
                    float *dst_h = Sc->dn_out + (size_t)b * g_rows + (size_t)ih * v;
                    float ss = rq_dot16(dst_h, dst_h, v);
                    float inv = 1.0f / sqrtf(ss / (float)v + q->rms_eps);
                    const float *sn = L->ssm_norm + (size_t)ih * v;
                    for (int j = 0; j < v; j++) dst_h[j] = dst_h[j] * inv * sn[j];
                }
                PH_END_NOEPI
            }
            M5_PT(4); // gdp_rec

            // Output projection + fused L1D-local wide_res write (0 epilogue, 0 cross-CCX snooping!)
            PH_BEGIN((D + 15) / 16, 1)
            int i0 = lo * 16, i1 = hi * 16 < D ? hi * 16 : D;
            m5_mat_xp(&L->wo, g_rows, Sc->blis_xp, Sc->dn_out, g_rows, Sc->blk_out, D, nb, i0, i1, tmp);
            for (int b = 0; b < nb; b++)
                m5_hc_write_slice(Sc->streams + (size_t)b * ns * D, L->hc_attn_mix, L->hc_attn_write,
                                  Sc->blk_out + (size_t)b * D, D, ns, i0, i1);
            PH_END_NOEPI
            M5_PT(5); // gdp_wo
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
                m5_mat_xp(&L->wq, D, Sc->blis_xp, Sc->cur, D, Sc->q_att, qd, nb, i0, i1, tmp);
            }
            co += b_q;
            if (lo < co + b_k && hi > co) {
                int a0 = lo > co ? lo - co : 0, a1 = hi < co + b_k ? hi - co : b_k;
                int i0 = a0 * 16, i1 = a1 * 16 < hd ? a1 * 16 : hd;
                m5_mat_xp(&L->wk, D, Sc->blis_xp, Sc->cur, D, Sc->k_att, hd, nb, i0, i1, tmp);
            }
            co += b_k;
            if (lo < co + b_v && hi > co) {
                int a0 = lo > co ? lo - co : 0, a1 = hi < co + b_v ? hi - co : b_v;
                int i0 = a0 * 16, i1 = a1 * 16 < hd ? a1 * 16 : hd;
                m5_mat_xp(&L->wv, D, Sc->blis_xp, Sc->cur, D, Sc->v_att, hd, nb, i0, i1, tmp);
            }
            co += b_v;
            if (lo < co + b_ik && hi > co) {
                int a0 = lo > co ? lo - co : 0, a1 = hi < co + b_ik ? hi - co : b_ik;
                int i0 = a0 * 16, i1 = a1 * 16 < id ? a1 * 16 : id;
                m5_mat_xp(&L->idx_k, D, Sc->blis_xp, Sc->cur, D, Sc->idx_k_tmp, id, nb, i0, i1, tmp);
            }
            co += b_ik;
            if (b_ip && lo < co + b_ip && hi > co) {
                int a0 = lo > co ? lo - co : 0, a1 = hi < co + b_ip ? hi - co : b_ip;
                int i0 = a0 * 16, i1 = a1 * 16 < ih ? a1 * 16 : ih;
                m5_mat_xp(&L->idx_proj, D, Sc->blis_xp, Sc->cur, D, Sc->idx_w, ih, nb, i0, i1, tmp);
            }
            PH_END_NOEPI

            // LayerNorm & store indexer keys + prep idx_q_in (parallel + BLIS X pack when sparse!), then tile-safe KV store in epilogue
            const float w_scale = 1.0f / sqrtf((float)(id * ih));
            const int pack_idx_q = (need_sparse && Sc->blis_xp && nb >= 16);
            if (pack_idx_q) {
                const int np_x = (nb + 5) / 6;
                PH_BEGIN(np_x, 1)
                for (int p_i = lo; p_i < hi; p_i++) {
                    int b0 = p_i * 6, b1 = b0 + 6 < nb ? b0 + 6 : nb;
                    for (int b = b0; b < b1; b++) {
                        int pos = pos0 + b;
                        float kn[1024];
                        m5_layernorm(kn, Sc->idx_k_tmp + (size_t)b * id, L->idx_k_norm, L->idx_k_norm_b, id, q->ln_eps);
                        uint16_t *kd = idx_k_base + (size_t)pos * id;
                        for (int j = 0; j < id; j++) kd[j] = q4t_f32_to_f16(kn[j]);
                        Sc->idx_nsel[b] = 0;
                        if (pos + 1 > topk) {
                            m5_layernorm(Sc->idx_q_in + (size_t)b * D, Sc->cur + (size_t)b * D,
                                         L->idx_q_norm, L->idx_q_norm_b, D, q->ln_eps);
                            float *wb = Sc->idx_w + (size_t)b * ih;
                            for (int h_i = 0; h_i < ih; h_i++) wb[h_i] *= w_scale;
                        } else {
                            memset(Sc->idx_q_in + (size_t)b * D, 0, (size_t)D * sizeof(float));
                        }
                    }
                }
#if Q4E_RP_BF16_ON
                q4e_blis_pack_x_slice_avx2(Sc->idx_q_in, D, D, nb, Sc->blis_xp, lo, hi);
#endif
                PH_EPILOGUE
                for (int b = 0; b < nb; b++) {
                    kv_store(s->att, kl, vl, pos0 + b, 0, 1, hd,
                             Sc->k_att + (size_t)b * hd, Sc->v_att + (size_t)b * hd);
                }
                int cap_need = pos0 + nb;
                int rows_need = Sc->nthr > 8 ? Sc->nthr : 8;
                if (nb > 8 && cap_need <= 65536) rows_need *= 4;
                if (Sc->idx_sc_cap < cap_need || Sc->idx_sc_rows < rows_need) {
                    int ncap = Sc->idx_sc_cap >= cap_need ? Sc->idx_sc_cap : (cap_need + 1024);
                    int nrows = Sc->idx_sc_rows >= rows_need ? Sc->idx_sc_rows : rows_need;
                    float *p_sc = (size_t)ncap <= SIZE_MAX / sizeof(float) / (size_t)nrows
                        ? realloc(Sc->idx_sc, (size_t)nrows * (size_t)ncap * sizeof(float)) : NULL;
                    if (p_sc) {
                        Sc->idx_sc = p_sc;
                        Sc->idx_sc_cap = ncap;
                        Sc->idx_sc_rows = nrows;
                    } else {
                        c->m5_err = RQ_ERR_NOMEM;
                    }
                }
                PH_END
            } else {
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
                    int rows_need = Sc->nthr > 8 ? Sc->nthr : 8;
                    if (nb > 8 && cap_need <= 65536) rows_need *= 4;
                    if (Sc->idx_sc_cap < cap_need || Sc->idx_sc_rows < rows_need) {
                        int ncap = Sc->idx_sc_cap >= cap_need ? Sc->idx_sc_cap : (cap_need + 1024);
                        int nrows = Sc->idx_sc_rows >= rows_need ? Sc->idx_sc_rows : rows_need;
                        float *p_sc = (size_t)ncap <= SIZE_MAX / sizeof(float) / (size_t)nrows
                            ? realloc(Sc->idx_sc, (size_t)nrows * (size_t)ncap * sizeof(float)) : NULL;
                        if (p_sc) {
                            Sc->idx_sc = p_sc;
                            Sc->idx_sc_cap = ncap;
                            Sc->idx_sc_rows = nrows;
                        } else {
                            c->m5_err = RQ_ERR_NOMEM;
                        }
                    }
                }
                PH_END
            }
            M5_PT(6); // att_proj

            if (need_sparse) {
                // Project idx_q_b (uses pre-packed Sc->blis_xp when nb >= 16!)
                const int iq_rows = ih * id;
                PH_BEGIN((iq_rows + 15) / 16, 1)
                int i0 = lo * 16, i1 = hi * 16 < iq_rows ? hi * 16 : iq_rows;
                if (Sc->idx_sc_cap >= pos0 + nb)
                    m5_mat_xp(&L->idx_q_b, D, pack_idx_q ? Sc->blis_xp : NULL, Sc->idx_q_in, D, Sc->idx_q, iq_rows, nb, i0, i1, tmp);
                PH_END_NOEPI

                // Score causal keys & select top-k:
                // - nb == 1: parallel over 64-key blocks across all threads + topk in epilogue
                // - nb 2..8: parallel over (token, 8 splits) across all threads + parallel topk
                // - nb > 8:  4 queries per key conversion when idx_sc has 4x rows, else 1 per thread
                if (nb == 1) {
                    const int n_kv = pos0 + 1;
                    PH_BEGIN((n_kv + 63) / 64, 1)
                    if (Sc->idx_sc_cap >= n_kv && n_kv > topk) {
                        int t0 = lo * 64, t1 = hi * 64 < n_kv ? hi * 64 : n_kv;
                        if (t0 < t1)
                            m5_idx_score_range(Sc->idx_q, Sc->idx_w, ih, id, idx_k_base, t0, t1, Sc->idx_sc);
                    }
                    PH_EPILOGUE
                    if (Sc->idx_sc_cap >= n_kv && n_kv > topk) {
                        m5_idx_select_topk(Sc->idx_sc, n_kv, topk, Sc->idx_sel);
                        Sc->idx_nsel[0] = topk;
                    } else {
                        Sc->idx_nsel[0] = 0;
                    }
                    PH_END
                } else if (nb <= 8) {
                    const int n_sp = 8;
                    PH_BEGIN(nb * n_sp, 1)
                    if (Sc->idx_sc_cap >= pos0 + nb && Sc->idx_sc_rows >= nb) {
                        for (int it = lo; it < hi; it++) {
                            int b = it / n_sp, sp = it % n_sp;
                            int n_kv = pos0 + b + 1;
                            if (n_kv <= topk) continue;
                            int t0 = (sp * n_kv) / n_sp, t1 = ((sp + 1) * n_kv) / n_sp;
                            if (t0 < t1)
                                m5_idx_score_range(Sc->idx_q + (size_t)b * ih * id, Sc->idx_w + (size_t)b * ih,
                                                   ih, id, idx_k_base, t0, t1, Sc->idx_sc + (size_t)b * Sc->idx_sc_cap);
                        }
                    }
                    PH_END_NOEPI
                    PH_BEGIN(nb, 1)
                    if (Sc->idx_sc_cap >= pos0 + nb && Sc->idx_sc_rows >= nb) {
                        for (int b = lo; b < hi; b++) {
                            int n_kv = pos0 + b + 1;
                            if (n_kv <= topk) { Sc->idx_nsel[b] = 0; continue; }
                            m5_idx_select_topk(Sc->idx_sc + (size_t)b * Sc->idx_sc_cap, n_kv, topk, Sc->idx_sel + (size_t)b * topk);
                            Sc->idx_nsel[b] = topk;
                        }
                    }
                    PH_END_NOEPI
                } else {
                    const int use_b4 = (Sc->idx_sc_rows >= Sc->nthr * 4);
                    if (use_b4) {
                        PH_BEGIN((nb + 3) / 4, 1)
                        float *sc_base = (Sc->idx_sc_cap >= pos0 + nb)
                            ? (Sc->idx_sc + (size_t)tid * 4 * Sc->idx_sc_cap) : NULL;
                        float kt4[4][256] __attribute__((aligned(64)));
                        float kt[1024] __attribute__((aligned(64)));
                        for (int blk4 = lo; sc_base && blk4 < hi; blk4++) {
                            int b0 = blk4 * 4, bn = nb - b0 < 4 ? nb - b0 : 4;
                            int act_b[4], act_nkv[4], na = 0, max_nkv = 0, min_nkv = 1 << 30;
                            for (int bi = 0; bi < bn; bi++) {
                                int b = b0 + bi, n_kv = pos0 + b + 1;
                                if (n_kv <= topk) { Sc->idx_nsel[b] = 0; continue; }
                                act_b[na] = b; act_nkv[na] = n_kv;
                                if (n_kv > max_nkv) max_nkv = n_kv;
                                if (n_kv < min_nkv) min_nkv = n_kv;
                                na++;
                            }
                            if (na == 0) continue;
                            int t = 0;
                            if (id <= 256) {
                                int t_vec = min_nkv & ~3;
                                for (; t < t_vec; t += 4) {
                                    m5_cvt_f16_row(idx_k_base + (size_t)(t + 0) * id, kt4[0], id);
                                    m5_cvt_f16_row(idx_k_base + (size_t)(t + 1) * id, kt4[1], id);
                                    m5_cvt_f16_row(idx_k_base + (size_t)(t + 2) * id, kt4[2], id);
                                    m5_cvt_f16_row(idx_k_base + (size_t)(t + 3) * id, kt4[3], id);
                                    for (int ai_ = 0; ai_ < na; ai_++) {
                                        int b = act_b[ai_];
                                        m5_idx_score_4k_one_q(Sc->idx_q + (size_t)b * ih * id,
                                                              Sc->idx_w + (size_t)b * ih, ih, id,
                                                              kt4[0], kt4[1], kt4[2], kt4[3],
                                                              sc_base + (size_t)ai_ * Sc->idx_sc_cap + t);
                                    }
                                }
                            }
                            for (; t < max_nkv; t++) {
                                m5_cvt_f16_row(idx_k_base + (size_t)t * id, kt, id);
                                for (int ai_ = 0; ai_ < na; ai_++) {
                                    if (t >= act_nkv[ai_]) continue;
                                    int b = act_b[ai_];
                                    sc_base[(size_t)ai_ * Sc->idx_sc_cap + t] =
                                        m5_idx_score_one_key(Sc->idx_q + (size_t)b * ih * id,
                                                             Sc->idx_w + (size_t)b * ih, ih, id, kt);
                                }
                            }
                            for (int ai_ = 0; ai_ < na; ai_++) {
                                int b = act_b[ai_];
                                m5_idx_select_topk(sc_base + (size_t)ai_ * Sc->idx_sc_cap,
                                                   act_nkv[ai_], topk, Sc->idx_sel + (size_t)b * topk);
                                Sc->idx_nsel[b] = topk;
                            }
                        }
                        PH_END_NOEPI
                    } else {
                        PH_BEGIN(nb, 1)
                        float *sc_buf = Sc->idx_sc_cap >= pos0 + nb
                            ? Sc->idx_sc + (size_t)tid * Sc->idx_sc_cap : NULL;
                        for (int b = lo; sc_buf && b < hi; b++) {
                            int n_kv = pos0 + b + 1;
                            if (n_kv <= topk) { Sc->idx_nsel[b] = 0; continue; }
                            m5_idx_score_range(Sc->idx_q + (size_t)b * ih * id, Sc->idx_w + (size_t)b * ih,
                                               ih, id, idx_k_base, 0, n_kv, sc_buf);
                            m5_idx_select_topk(sc_buf, n_kv, topk, Sc->idx_sel + (size_t)b * topk);
                            Sc->idx_nsel[b] = topk;
                        }
                        PH_END_NOEPI
                    }
                }
            }
            M5_PT(7); // att_idx

            // NoPE MQA attention (n_kv_heads = 1):
            // Shared-KV across all H query heads (16x less KV dequantization!).
            // For nb <= 8 (decode & MTP verify): deterministic 32-split Split-K (0-ULP identical nb==1 vs nb==2..8!).
            const float att_scale = 1.0f / sqrtf((float)hd);
            if (H <= 32 && hd <= 512 && nb <= 8) {
                const int n_sp = 32;
                const int h_grp = (nb == 1 && (H & 1) == 0 && H >= 4) ? 2 : 1;
                const int hm = H / h_grp;
                PH_BEGIN(nb * n_sp * h_grp, 1)
                float q_buf[32 * 512] __attribute__((aligned(64)));
                float acc_buf[32 * 512] __attribute__((aligned(64)));
                float m_buf[32], l_buf[32];
                float k_sl[512 * 8] __attribute__((aligned(64)));
                float v_sl[8 * 512] __attribute__((aligned(64)));
                for (int it = lo; it < hi; it++) {
                    int b = it / (n_sp * h_grp);
                    int rem = it % (n_sp * h_grp);
                    int sp = rem / h_grp, hg = rem % h_grp;
                    int h0 = hg * hm;
                    int nsel = Sc->idx_nsel[b];
                    int n_eff = nsel > 0 ? nsel : (pos0 + b + 1);
                    const int *sel = nsel > 0 ? (Sc->idx_sel + (size_t)b * topk) : NULL;
                    int c0, c1;
                    if (n_eff < 256) {
                        c0 = (sp == 0) ? 0 : n_eff;
                        c1 = (sp == 0) ? n_eff : n_eff;
                    } else {
                        int n_ch = (n_eff + 7) / 8;
                        c0 = ((sp * n_ch) / n_sp) * 8;
                        c1 = (((sp + 1) * n_ch) / n_sp) * 8;
                        if (c1 > n_eff) c1 = n_eff;
                    }
                    float *p_acc = Sc->att_part_acc + (((size_t)b * n_sp + sp) * H + h0) * hd;
                    float *p_ml  = Sc->att_part_ml  + (((size_t)b * n_sp + sp) * H + h0) * 2;
                    if (c0 >= c1) {
                        for (int hi_ = 0; hi_ < hm; hi_++) {
                            p_ml[hi_ * 2 + 0] = -1e30f;
                            p_ml[hi_ * 2 + 1] = 0.0f;
                        }
                        continue;
                    }
                    for (int hi_ = 0; hi_ < hm; hi_++) {
                        float *qd_p = q_buf + (size_t)hi_ * hd;
                        memcpy(qd_p, Sc->q_att + (size_t)b * qd + (size_t)(h0 + hi_) * hd, (size_t)hd * sizeof(float));
                        if (kv_quant(s->kvt)) {
                            kvq_rot(qd_p, hd, 0);
                            kvq_scale_by(qd_p, hd);
                        }
                        memset(acc_buf + (size_t)hi_ * hd, 0, (size_t)hd * sizeof(float));
                        m_buf[hi_] = -1e30f;
                        l_buf[hi_] = 0.0f;
                    }
                    for (int pos_i = c0; pos_i < c1; pos_i += 8) {
                        int np = c1 - pos_i < 8 ? c1 - pos_i : 8;
                        m5_kv_load_chunk8(s, hd, loff, sel, pos_i, c1, k_sl, v_sl);
                        q4e_att_slice_multi(q_buf, hm, k_sl, v_sl, np, hd, att_scale, acc_buf, m_buf, l_buf);
                    }
                    memcpy(p_acc, acc_buf, (size_t)hm * hd * sizeof(float));
                    for (int hi_ = 0; hi_ < hm; hi_++) {
                        p_ml[hi_ * 2 + 0] = m_buf[hi_];
                        p_ml[hi_ * 2 + 1] = l_buf[hi_];
                    }
                }
                PH_END_NOEPI

                PH_BEGIN(nb * H, 1)
                for (int it = lo; it < hi; it++) {
                    int b = it / H, h_i = it % H;
                    float *oh = Sc->att_out + (size_t)b * qd + (size_t)h_i * hd;
                    float m_max = -1e30f;
                    for (int sp = 0; sp < n_sp; sp++) {
                        const float *ml = Sc->att_part_ml + (((size_t)b * n_sp + sp) * H + h_i) * 2;
                        if (ml[1] > 0.0f && ml[0] > m_max) m_max = ml[0];
                    }
                    memset(oh, 0, (size_t)hd * sizeof(float));
                    float l_tot = 0.0f;
                    for (int sp = 0; sp < n_sp; sp++) {
                        const float *ml = Sc->att_part_ml + (((size_t)b * n_sp + sp) * H + h_i) * 2;
                        if (ml[1] <= 0.0f) continue;
                        float w = expf(ml[0] - m_max);
                        l_tot += ml[1] * w;
                        const float *pa = Sc->att_part_acc + (((size_t)b * n_sp + sp) * H + h_i) * hd;
                        int j = 0;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
                        __m512 vw = _mm512_set1_ps(w);
                        for (; j + 16 <= hd; j += 16)
                            _mm512_storeu_ps(oh + j, _mm512_fmadd_ps(vw, _mm512_loadu_ps(pa + j), _mm512_loadu_ps(oh + j)));
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
                        __m256 vw = _mm256_set1_ps(w);
                        for (; j + 8 <= hd; j += 8)
                            _mm256_storeu_ps(oh + j, _mm256_fmadd_ps(vw, _mm256_loadu_ps(pa + j), _mm256_loadu_ps(oh + j)));
#endif
                        for (; j < hd; j++) oh[j] += w * pa[j];
                    }
                    float inv_l = l_tot > 0.0f ? 1.0f / l_tot : 0.0f;
                    for (int j = 0; j < hd; j++) oh[j] *= inv_l;
                    if (kv_quant(s->kvt)) {
                        kvq_rot(oh, hd, 1);
                        kvq_scale_by(oh, hd);
                    }
                }
                PH_END_NOEPI
            } else if (H <= 32 && hd <= 512 && (hd & 7) == 0) {
#if (defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))) && !defined(GWENEDEG_GENERIC)
                // Chunk-Cached FP32 MQA Attention (prefill, nb > 8):
                // 1) Deduplicate touched ATT_T=16 tiles across all nb tokens into att_tile_map / att_tile_list.
                // 2) Dequantize each unique tile ONCE in parallel into L3-resident row-major [n_uniq][16][hd].
                // 3) Run register-blocked 2-head x 4-key + 16-head V-reuse attention with ZERO KV dequant!
                const int n_tiles_tot = (pos0 + nb + ATT_T - 1) / ATT_T;
                PH_BEGIN(1, 1)
                (void)lo; (void)hi;
                if (Sc->att_tile_cap < n_tiles_tot) {
                    int ncap = n_tiles_tot + 256;
                    int *p_tm = realloc(Sc->att_tile_map, (size_t)ncap * sizeof(int));
                    if (p_tm) { Sc->att_tile_map = p_tm; Sc->att_tile_cap = ncap; }
                }
                int n_u = 0;
                if (Sc->att_tile_cap >= n_tiles_tot) {
                    int *tmap = Sc->att_tile_map;
                    for (int t = 0; t < n_tiles_tot; t++) tmap[t] = -1;
                    int has_dense = 0;
                    for (int b = 0; b < nb; b++) {
                        int nsel = Sc->idx_nsel[b];
                        if (nsel == 0) {
                            has_dense = 1;
                            int t_end = (pos0 + b + 1 + ATT_T - 1) / ATT_T;
                            for (int t = 0; t < t_end; t++) if (tmap[t] < 0) tmap[t] = 1;
                        } else {
                            const int *sel = Sc->idx_sel + (size_t)b * topk;
                            for (int i = 0; i < nsel; i++) tmap[sel[i] / ATT_T] = 1;
                        }
                    }
                    (void)has_dense;
                    for (int t = 0; t < n_tiles_tot; t++) if (tmap[t] > 0) n_u++;
                    if (Sc->att_uniq_cap < n_u) {
                        int ncap = n_u + 128;
                        size_t el = (size_t)ncap * ATT_T * (size_t)hd;
                        int *p_tl = realloc(Sc->att_tile_list, (size_t)ncap * sizeof(int));
                        float *p_kf = el <= SIZE_MAX / sizeof(float) ? realloc(Sc->att_k_f32, el * sizeof(float)) : NULL;
                        float *p_vf = el <= SIZE_MAX / sizeof(float) ? realloc(Sc->att_v_f32, el * sizeof(float)) : NULL;
                        if (p_tl) Sc->att_tile_list = p_tl;
                        if (p_kf) Sc->att_k_f32 = p_kf;
                        if (p_vf) Sc->att_v_f32 = p_vf;
                        if (p_tl && p_kf && p_vf) Sc->att_uniq_cap = ncap;
                        else n_u = 0;
                    }
                    if (n_u > 0) {
                        int ui = 0;
                        for (int t = 0; t < n_tiles_tot; t++) {
                            if (tmap[t] > 0) { tmap[t] = ui; Sc->att_tile_list[ui++] = t; }
                        }
                    }
                }
                Sc->layer_att_nuniq[l] = n_u;
                PH_END_NOEPI

                const int n_uniq = Sc->layer_att_nuniq[l];
                if (n_uniq > 0) {
                    const size_t ts = (size_t)ATT_T * (size_t)hd;
                    PH_BEGIN(n_uniq, 1)
                    float ktmp[ATT_T * 512] __attribute__((aligned(64)));
                    for (int ui = lo; ui < hi; ui++) {
                        int t = Sc->att_tile_list[ui];
                        int tpos0 = t * ATT_T;
                        int np_t = s->kv_len - tpos0 < ATT_T ? s->kv_len - tpos0 : ATT_T;
                        float *kd = Sc->att_k_f32 + (size_t)ui * ts;
                        float *vd = Sc->att_v_f32 + (size_t)ui * ts;
                        q4e_kv_dequant_slice(s, hd, 1, loff, 0, tpos0, np_t, 0, ATT_T, ktmp, vd);
                        // Transpose ktmp[hd][ATT_T] -> kd[ATT_T][hd] (contiguous 1 KiB per key!)
                        for (int p = 0; p < np_t; p++) {
                            float *kp_dst = kd + (size_t)p * hd;
                            for (int d = 0; d < hd; d++) kp_dst[d] = ktmp[(size_t)d * ATT_T + p];
                        }
                    }
                    PH_END_NOEPI

                    PH_BEGIN(nb, 1)
                    const int *tmap = Sc->att_tile_map;
                    float q_buf[32 * 512] __attribute__((aligned(64)));
                    float acc_buf[32 * 512] __attribute__((aligned(64)));
                    float m_buf[32], l_buf[32];
                    for (int b = lo; b < hi; b++) {
                        int nsel = Sc->idx_nsel[b];
                        int n_eff = nsel > 0 ? nsel : (pos0 + b + 1);
                        const int *sel = nsel > 0 ? (Sc->idx_sel + (size_t)b * topk) : NULL;
                        for (int h_i = 0; h_i < H; h_i++) {
                            float *qd_p = q_buf + (size_t)h_i * hd;
                            memcpy(qd_p, Sc->q_att + (size_t)b * qd + (size_t)h_i * hd, (size_t)hd * sizeof(float));
                            if (kv_quant(s->kvt)) {
                                kvq_rot(qd_p, hd, 0);
                                kvq_scale_by(qd_p, hd);
                            }
                            memset(acc_buf + (size_t)h_i * hd, 0, (size_t)hd * sizeof(float));
                            m_buf[h_i] = -1e30f;
                            l_buf[h_i] = 0.0f;
                        }
                        for (int pos_i = 0; pos_i < n_eff; pos_i += 8) {
                            int np = n_eff - pos_i < 8 ? n_eff - pos_i : 8;
                            const float *kp[8], *vp[8];
                            for (int p = 0; p < np; p++) {
                                int pos = sel ? sel[pos_i + p] : (pos_i + p);
                                int ui = tmap[pos / ATT_T];
                                int tin = pos % ATT_T;
                                size_t off_p = (size_t)ui * ts + (size_t)tin * hd;
                                kp[p] = Sc->att_k_f32 + off_p;
                                vp[p] = Sc->att_v_f32 + off_p;
                            }
                            m5_att_slice_cached(q_buf, H, kp, vp, np, hd, att_scale, acc_buf, m_buf, l_buf);
                        }
                        for (int h_i = 0; h_i < H; h_i++) {
                            float *oh = Sc->att_out + (size_t)b * qd + (size_t)h_i * hd;
                            float *acc = acc_buf + (size_t)h_i * hd;
                            float inv_l = l_buf[h_i] > 0.0f ? 1.0f / l_buf[h_i] : 0.0f;
                            for (int j = 0; j < hd; j++) oh[j] = acc[j] * inv_l;
                            if (kv_quant(s->kvt)) {
                                kvq_rot(oh, hd, 1);
                                kvq_scale_by(oh, hd);
                            }
                        }
                    }
                    PH_END_NOEPI
                } else {
#else
                {
#endif
                    PH_BEGIN(nb, 1)
                    float q_buf[32 * 512] __attribute__((aligned(64)));
                    float acc_buf[32 * 512] __attribute__((aligned(64)));
                    float m_buf[32], l_buf[32];
                    float k_sl[512 * 8] __attribute__((aligned(64)));
                    float v_sl[8 * 512] __attribute__((aligned(64)));
                    for (int b = lo; b < hi; b++) {
                        int nsel = Sc->idx_nsel[b];
                        int n_eff = nsel > 0 ? nsel : (pos0 + b + 1);
                        const int *sel = nsel > 0 ? (Sc->idx_sel + (size_t)b * topk) : NULL;
                        for (int h_i = 0; h_i < H; h_i++) {
                            float *qd_p = q_buf + (size_t)h_i * hd;
                            memcpy(qd_p, Sc->q_att + (size_t)b * qd + (size_t)h_i * hd, (size_t)hd * sizeof(float));
                            if (kv_quant(s->kvt)) {
                                kvq_rot(qd_p, hd, 0);
                                kvq_scale_by(qd_p, hd);
                            }
                            memset(acc_buf + (size_t)h_i * hd, 0, (size_t)hd * sizeof(float));
                            m_buf[h_i] = -1e30f;
                            l_buf[h_i] = 0.0f;
                        }
                        for (int pos_i = 0; pos_i < n_eff; pos_i += 8) {
                            int np = n_eff - pos_i < 8 ? n_eff - pos_i : 8;
                            m5_kv_load_chunk8(s, hd, loff, sel, pos_i, n_eff, k_sl, v_sl);
                            q4e_att_slice_multi(q_buf, H, k_sl, v_sl, np, hd, att_scale, acc_buf, m_buf, l_buf);
                        }
                        for (int h_i = 0; h_i < H; h_i++) {
                            float *oh = Sc->att_out + (size_t)b * qd + (size_t)h_i * hd;
                            float *acc = acc_buf + (size_t)h_i * hd;
                            float inv_l = l_buf[h_i] > 0.0f ? 1.0f / l_buf[h_i] : 0.0f;
                            for (int j = 0; j < hd; j++) oh[j] = acc[j] * inv_l;
                            if (kv_quant(s->kvt)) {
                                kvq_rot(oh, hd, 1);
                                kvq_scale_by(oh, hd);
                            }
                        }
                    }
                    PH_END_NOEPI
                }
            } else {
                PH_BEGIN(nb * H, 1)
                float k_one[512], v_one[512], q_rot[512];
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
            }
            M5_PT(8); // att_mqa

            // Output projection + fused L1D-local wide_res write (0 epilogue, 0 cross-CCX snooping!)
            if (Sc->blis_xp && nb >= 16) {
                const int np_x = (nb + 5) / 6;
                PH_BEGIN(np_x, 1)
#if Q4E_RP_BF16_ON
                q4e_blis_pack_x_slice_avx2(Sc->att_out, qd, qd, nb, Sc->blis_xp, lo, hi);
#endif
                PH_END_NOEPI
            }
            PH_BEGIN((D + 15) / 16, 1)
            int i0 = lo * 16, i1 = hi * 16 < D ? hi * 16 : D;
            m5_mat_xp(&L->wo, qd, Sc->blis_xp, Sc->att_out, qd, Sc->blk_out, D, nb, i0, i1, tmp);
            for (int b = 0; b < nb; b++) {
                if (!is_mtp) {
                    m5_hc_write_slice(Sc->streams + (size_t)b * ns * D, L->hc_attn_mix, L->hc_attn_write,
                                      Sc->blk_out + (size_t)b * D, D, ns, i0, i1);
                } else {
                    float *xb = Sc->streams + (size_t)b * D;
                    const float *ub = Sc->blk_out + (size_t)b * D;
                    for (int j = i0; j < i1; j++) xb[j] += ub[j];
                }
            }
            PH_END_NOEPI
            M5_PT(9); // att_wo
        }

        // 2c. FFN (optional: NONE / DENSE / MOE)
        if (L->ffn_kind == M5_FFN_NONE) continue;

        if (Sc->blis_xp && nb >= 16) {
            const int np_x = (nb + 5) / 6;
            PH_BEGIN(np_x, 1)
            for (int p_i = lo; p_i < hi; p_i++) {
                int b0 = p_i * 6, b1 = b0 + 6 < nb ? b0 + 6 : nb;
                for (int b = b0; b < b1; b++) {
                    if (!is_mtp) {
                        m5_hc_read(Sc->cur + (size_t)b * D, Sc->streams + (size_t)b * ns * D,
                                   L->hc_ffn_read, L->ffn_norm, D, ns, q->rms_eps);
                    } else {
                        m5_rmsnorm(Sc->cur + (size_t)b * D, Sc->streams + (size_t)b * D, L->ffn_norm, D, q->rms_eps);
                        if (has_moe && !L->ffn_pre_exp_norm)
                            memcpy(Sc->shortcut + (size_t)b * D, Sc->cur + (size_t)b * D, (size_t)D * sizeof(float));
                    }
                }
            }
#if Q4E_RP_BF16_ON
            if (has_moe) {
                q4e_blis_pack_x_slice_avx2(Sc->shortcut, D, D, nb, Sc->blis_xp, lo, hi);
                if (Sc->blis_xp2)
                    q4e_blis_pack_x_slice_avx2(Sc->cur, D, D, nb, Sc->blis_xp2, lo, hi);
            } else {
                q4e_blis_pack_x_slice_avx2(Sc->cur, D, D, nb, Sc->blis_xp, lo, hi);
            }
#endif
            PH_END_NOEPI
        } else {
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
        }

        if (L->ffn_kind == M5_FFN_DENSE) {
            const int ff = L->n_ff;
            PH_BEGIN((ff + 15) / 16, 1)
            int i0 = lo * 16, i1 = hi * 16 < ff ? hi * 16 : ff;
            m5_mat_xp(&L->ffn_up, D, Sc->blis_xp, Sc->cur, D, Sc->ff_h, ff, nb, i0, i1, tmp);
            for (int b = 0; b < nb; b++)
                m5_clamped_relu2_vec(Sc->ff_h + (size_t)b * ff + i0, i1 - i0, q->relu_clamp);
            PH_END_NOEPI

            if (Sc->blis_xp && nb >= 16) {
                const int np_x = (nb + 5) / 6;
                PH_BEGIN(np_x, 1)
#if Q4E_RP_BF16_ON
                q4e_blis_pack_x_slice_avx2(Sc->ff_h, ff, ff, nb, Sc->blis_xp, lo, hi);
#endif
                PH_END_NOEPI
            }

            PH_BEGIN((D + 15) / 16, 1)
            int i0 = lo * 16, i1 = hi * 16 < D ? hi * 16 : D;
            m5_mat_xp(&L->ffn_down, ff, Sc->blis_xp, Sc->ff_h, ff, Sc->blk_out, D, nb, i0, i1, tmp);
            for (int b = 0; b < nb; b++)
                m5_hc_write_slice(Sc->streams + (size_t)b * ns * D, L->hc_ffn_mix, L->hc_ffn_write,
                                  Sc->blk_out + (size_t)b * D, D, ns, i0, i1);
            PH_END_NOEPI
            M5_PT(10); // ffn_dense
        } else {
            // Latent Shortcut MoE
            const int E = q->n_experts, K = q->n_used, ld = q->moe_latent_size, ef = L->n_ff_exp;
            const int b_r = (E + 15) / 16, b_ld = (ld + 15) / 16, b_sh = (ef + 15) / 16;
            const int tot = b_r + b_ld + b_sh;

            const int up_q32 = (q4e_k_qx_mode(L->up_exps.type, ld) == 32);
            const int dn_q32 = (q4e_k_qx_mode(L->down_exps.type, ef) == 32 && (ef & 31) == 0);
            const int up_qxs = ld + 64, up_sxs = ld >> 5;
            const int dn_qxs = ef + 64, dn_sxs = ef >> 5;

            if (nb >= 16) {
                PH_BEGIN(tot, 1)
                int co = 0;
                if (lo < co + b_r && hi > co) {
                    int a0 = lo > co ? lo - co : 0, a1 = hi < co + b_r ? hi - co : b_r;
                    int i0 = a0 * 16, i1 = a1 * 16 < E ? a1 * 16 : E;
                    m5_mat_xp(&L->router, D, Sc->blis_xp, Sc->shortcut, D, Sc->router_lg, E, nb, i0, i1, tmp);
                }
                co += b_r;
                if (lo < co + b_ld && hi > co) {
                    int a0 = lo > co ? lo - co : 0, a1 = hi < co + b_ld ? hi - co : b_ld;
                    int i0 = a0 * 16, i1 = a1 * 16 < ld ? a1 * 16 : ld;
                    m5_mat_xp(&L->latent_down, D, Sc->blis_xp, Sc->shortcut, D, Sc->lat_in, ld, nb, i0, i1, tmp);
                }
                co += b_ld;
                if (lo < co + b_sh && hi > co) {
                    int a0 = lo > co ? lo - co : 0, a1 = hi < co + b_sh ? hi - co : b_sh;
                    int i0 = a0 * 16, i1 = a1 * 16 < ef ? a1 * 16 : ef;
                    m5_mat_xp(&L->up_shexp, D, Sc->blis_xp2, Sc->cur, D, Sc->ff_h, ef, nb, i0, i1, tmp);
                    for (int b = 0; b < nb; b++)
                        m5_clamped_relu2_vec(Sc->ff_h + (size_t)b * ef + i0, i1 - i0, q->relu_clamp);
                }
                PH_END_NOEPI

                // Parallel top-K routing + 7x-fewer-row lat_in prequant, then fast prefix-sum in epilogue
                PH_BEGIN(nb, 1)
                for (int b = lo; b < hi; b++) {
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
                }
                if (up_q32) {
                    q4e_k_prequant32(Sc->lat_in, ld, ld, lo, hi,
                                     Sc->lat_qx, up_qxs, Sc->lat_sx, up_sxs, Sc->lat_s32, up_sxs);
                }
                PH_EPILOGUE
                memset(Sc->exp_cnt, 0, (size_t)E * sizeof(int));
                for (int b = 0; b < nb; b++) {
                    const int *ids = Sc->topk_id + (size_t)b * K;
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
                    }
                }
                Sc->layer_moe_nt[l] = m5_build_moe_tasks(Sc, nae, 8);
                PH_END

                // Parallel gather of prequantized int8 (4x smaller than FP32!) or FP32 moe_xin
                PH_BEGIN(nb * K, 1)
                if (up_q32) {
                    for (int gi = lo; gi < hi; gi++) {
                        int b = Sc->grp_tok[gi];
                        memcpy(Sc->moe_qx + (size_t)gi * up_qxs, Sc->lat_qx + (size_t)b * up_qxs, (size_t)ld);
                        memcpy(Sc->moe_sx + (size_t)gi * up_sxs, Sc->lat_sx + (size_t)b * up_sxs, (size_t)up_sxs * sizeof(float));
                        memcpy(Sc->moe_s32 + (size_t)gi * up_sxs, Sc->lat_s32 + (size_t)b * up_sxs, (size_t)up_sxs * sizeof(int32_t));
                    }
                } else {
                    for (int gi = lo; gi < hi; gi++) {
                        int b = Sc->grp_tok[gi];
                        memcpy(Sc->moe_xin + (size_t)gi * ld, Sc->lat_in + (size_t)b * ld, (size_t)ld * sizeof(float));
                    }
                }
                PH_END_NOEPI
            } else {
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
                    for (int b = 0; b < nb; b++)
                        m5_clamped_relu2_vec(Sc->ff_h + (size_t)b * ef + i0, i1 - i0, q->relu_clamp);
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
                if (up_q32) {
                    q4e_k_prequant32(Sc->lat_in, ld, ld, 0, nb,
                                     Sc->lat_qx, up_qxs, Sc->lat_sx, up_sxs, Sc->lat_s32, up_sxs);
                }
                for (int b = 0; b < nb; b++) {
                    const int *ids = Sc->topk_id + (size_t)b * K;
                    for (int k_i = 0; k_i < K; k_i++) {
                        int e = ids[k_i];
                        int gidx = Sc->exp_off[e] + Sc->exp_cnt[e]++;
                        Sc->grp_tok[gidx] = b;
                        Sc->bs_to_grp[b * K + k_i] = gidx;
                        if (up_q32) {
                            memcpy(Sc->moe_qx + (size_t)gidx * up_qxs, Sc->lat_qx + (size_t)b * up_qxs, (size_t)ld);
                            memcpy(Sc->moe_sx + (size_t)gidx * up_sxs, Sc->lat_sx + (size_t)b * up_sxs, (size_t)up_sxs * sizeof(float));
                            memcpy(Sc->moe_s32 + (size_t)gidx * up_sxs, Sc->lat_s32 + (size_t)b * up_sxs, (size_t)up_sxs * sizeof(int32_t));
                        } else {
                            memcpy(Sc->moe_xin + (size_t)gidx * ld, Sc->lat_in + (size_t)b * ld, (size_t)ld * sizeof(float));
                        }
                    }
                }
                Sc->layer_moe_nt[l] = m5_build_moe_tasks(Sc, nae, 0);
                PH_END
            }
            const int n_mt = Sc->layer_moe_nt[l];
            const size_t up_rb = q4e_row_bytes(L->up_exps.type, ld);
            const size_t dn_rb = q4e_row_bytes(L->down_exps.type, ef);
            M5_PT(11); // moe_rt

            // Zero-contention balanced work-stealing over token-chunked active tasks (cnt <= 8, immutable n_mt!)
            const int T_UP = (nb >= 16) ? 128 : 64;
            const int n_up_t = (ef + T_UP - 1) / T_UP;
            PH_BEGIN(n_mt * n_up_t, 1)
            for (int it = lo; it < hi; it++) {
                int ti_e = it / n_up_t, ti = it % n_up_t;
                M5MoeTask mt = Sc->moe_tasks[ti_e];
                int e = mt.e, g0 = mt.g0, cnt = mt.cnt;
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
                for (int t = 0; t < cnt; t++)
                    m5_clamped_relu2_vec(mh + (size_t)t * ef + i0, i1 - i0, q->relu_clamp);
                if (dn_q32) {
                    q4e_k_prequant32(mh + i0, ef, i1 - i0, 0, cnt,
                                     Sc->moe_h_qx + (size_t)g0 * dn_qxs + i0, dn_qxs,
                                     Sc->moe_h_sx + (size_t)g0 * dn_sxs + (i0 >> 5), dn_sxs,
                                     Sc->moe_h_s32 + (size_t)g0 * dn_sxs + (i0 >> 5), dn_sxs);
                }
            }
            PH_END_NOEPI
            M5_PT(12); // moe_up

            const int T_DN = (nb >= 16) ? 96 : 16;
            const int n_dn_t = (ld + T_DN - 1) / T_DN;
            PH_BEGIN(n_mt * n_dn_t, 1)
            for (int it = lo; it < hi; it++) {
                int ti_e = it / n_dn_t, ti = it % n_dn_t;
                M5MoeTask mt = Sc->moe_tasks[ti_e];
                int e = mt.e, g0 = mt.g0, cnt = mt.cnt;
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
            if (nb < 16) {
                for (int b = 0; b < nb; b++) {
                    m5_moe_scatter_norm(Sc->lat_out + (size_t)b * ld, Sc->moe_yout,
                                        Sc->bs_to_grp + (size_t)b * K, Sc->topk_w + (size_t)b * K,
                                        L->routed_norm, ld, K, q->rms_eps);
                }
            }
            PH_END
            if (nb >= 16) {
                if (Sc->blis_xp) {
                    const int np_x = (nb + 5) / 6;
                    PH_BEGIN(np_x, 1)
                    for (int p_i = lo; p_i < hi; p_i++) {
                        int b0 = p_i * 6, b1 = b0 + 6 < nb ? b0 + 6 : nb;
                        for (int b = b0; b < b1; b++) {
                            m5_moe_scatter_norm(Sc->lat_out + (size_t)b * ld, Sc->moe_yout,
                                                Sc->bs_to_grp + (size_t)b * K, Sc->topk_w + (size_t)b * K,
                                                L->routed_norm, ld, K, q->rms_eps);
                        }
                    }
#if Q4E_RP_BF16_ON
                    q4e_blis_pack_x_slice_avx2(Sc->lat_out, ld, ld, nb, Sc->blis_xp, lo, hi);
                    if (Sc->blis_xp2)
                        q4e_blis_pack_x_slice_avx2(Sc->ff_h, ef, ef, nb, Sc->blis_xp2, lo, hi);
#endif
                    PH_END_NOEPI
                } else {
                    PH_BEGIN(nb, 1)
                    for (int b = lo; b < hi; b++) {
                        m5_moe_scatter_norm(Sc->lat_out + (size_t)b * ld, Sc->moe_yout,
                                            Sc->bs_to_grp + (size_t)b * K, Sc->topk_w + (size_t)b * K,
                                            L->routed_norm, ld, K, q->rms_eps);
                    }
                    PH_END_NOEPI
                }
            }
            M5_PT(13); // moe_dn

            // latent_up(lat_out) + down_shexp(ff_h) + fused L1D-local wide_res write (perfect load balance, 0 epilogue!)
            const int b_d = (D + 15) / 16;
            PH_BEGIN(b_d, 1)
            int i0 = lo * 16, i1 = hi * 16 < D ? hi * 16 : D;
            m5_mat_xp(&L->latent_up, ld, Sc->blis_xp, Sc->lat_out, ld, Sc->blk_out, D, nb, i0, i1, tmp);
            m5_mat_xp(&L->down_shexp, ef, Sc->blis_xp2, Sc->ff_h, ef, Sc->sh_out, D, nb, i0, i1, tmp);
            for (int b = 0; b < nb; b++) {
                float *bo = Sc->blk_out + (size_t)b * D;
                const float *so = Sc->sh_out + (size_t)b * D;
                for (int j = i0; j < i1; j++) bo[j] += so[j];
                if (!is_mtp) {
                    m5_hc_write_slice(Sc->streams + (size_t)b * ns * D, L->hc_ffn_mix, L->hc_ffn_write, bo, D, ns, i0, i1);
                } else {
                    float *xb = Sc->streams + (size_t)b * D;
                    for (int j = i0; j < i1; j++) xb[j] += bo[j];
                }
            }
            PH_END_NOEPI
            M5_PT(14); // moe_out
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

    if (prof) {
        M5_PT(15); // head
        double tot = 0; for (int i = 0; i < 16; i++) tot += pt[i];
        static const char *pn[16] = {"emb","hc_pre","gdp_p","gdp_c","gdp_r","gdp_o","att_p","att_idx","att_mqa","att_o","dense","moe_rt","moe_up","moe_dn","moe_o","head"};
        static int cnt = 0;
        if (pe == 1 || nb >= 32 || cnt < 16) {
            if (pe >= 2 && nb < 32) cnt++;
            fprintf(stderr, "[m5-prof%s pos=%d nb=%d tot=%.1fms]", is_mtp ? "-mtp" : "", pos0, nb, tot * 1e3);
            for (int i = 0; i < 16; i++) if (pt[i] * 1e3 >= 0.5) fprintf(stderr, " %s=%.1f(%.0f%%)", pn[i], pt[i]*1e3, 100.0*pt[i]/tot);
            fprintf(stderr, "\n");
        }
    }
    #undef M5_PT
    return RQ_OK;
}

#endif // GWENEDEG_M5_H
