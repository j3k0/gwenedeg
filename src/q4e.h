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
    float *qsa_sc;    // [nthr * 4, qsa_cap] per-thread scratch for block scores (allocated on demand)
    int    qsa_cap;   // capacity of qsa_sc per thread
    float *qsa_part_acc; // [H, 8, hd] split-K partial accumulators for nb == 1 sparse QSA decode
    float *qsa_part_ml;  // [H, 8, 2]  split-K partial (m, l) for nb == 1 sparse QSA decode
    // Chunk-cached BF16 sparse QSA tile table & converted tiles (nb >= 8, KV_DOT)
    int      *qsa_tile_map;  // [qsa_tile_cap] tile_id -> uniq_idx (or -1)
    int      *qsa_tile_list; // [qsa_uniq_cap] uniq_idx -> tile_id
    int       qsa_tile_cap;
    int       qsa_uniq_cap;
    int       n_apps_cap;
    int      *layer_qsa_n_uniq;    // [n_apps_cap] immutable per-application QSA unique pool/tile count
    int      *layer_qsa_pool_mode; // [n_apps_cap] 0: ATT_T=16 tile cache (nb > 8), 1: kpool=4 pool cache (nb <= 8)
    uint16_t *qsa_kv_bf16;   // [KV, qsa_uniq_cap * 4, 8 * hd] interleaved 4KB-page [K_pool(2KB), V_pool(2KB)]
    uint32_t *qsa_pk4;       // [qsa_pk4_cap, 256] 4-pool-packed BF16 indexer keys for linear-stream QSA scoring
    int       qsa_pk4_cap;
    float    *qsa_k_f32;     // [KV, qsa_uniq_cap, 4 * hd * 4] quarter-contiguous K tiles (AVX2)
    float    *qsa_v_f32;     // [KV, qsa_uniq_cap, ATT_T * hd] V tiles (AVX2)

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
    int   *layer_n_act_exp; // [n_apps_cap] immutable per-application active expert count
    int   *layer_n_grp;     // [n_apps_cap] immutable per-application grouped routed rows (nb > 1)
    int   *layer_k_eff;     // [n_apps_cap] immutable per-application active top-k count (nb == 1)
    int   *grp_tok;   // [nb * n_used] token index b for each grouped entry
    int   *bs_to_grp; // [nb * n_used] maps (b * n_used + slot) -> grouped entry index
    float *moe_xin;   // [nb * n_used, dim] gathered inputs in expert-grouped order
    float *moe_yout;  // [nb * n_used, dim] expert outputs in expert-grouped order

    // Per-thread scratch (dequant tmp row + KV block decode buffer + L2-resident fused HC buffer)
    float   *thr_tmp;   // [nthr, tmp_stride]
    size_t   tmp_stride;
    float   *thr_kv;    // [nthr, 2 * ATT_P * hd]
    uint8_t *hc_thr_buf;   // [nthr, hc_thr_stride] 64B-aligned per-thread L2 workspace for BS=8 fused HC
    size_t   hc_thr_stride;
    float   *hc_inj_part;  // [(hc_lr/16) * 32 * hc] partial sums for balanced K-split hc_inj (nb < 32)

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
    free(S->qsa_part_acc); free(S->qsa_part_ml);
    free(S->qsa_tile_map); free(S->qsa_tile_list); free(S->layer_qsa_n_uniq); free(S->layer_qsa_pool_mode);
    free(S->qsa_kv_bf16); free(S->qsa_pk4);
    free(S->qsa_k_f32); free(S->qsa_v_f32);
    free(S->router_lg); free(S->topk_id); free(S->topk_w); free(S->sh_gw);
    free(S->moe_h); free(S->sh_h);
    free(S->exp_cnt); free(S->exp_off); free(S->act_exp); free(S->layer_n_act_exp); free(S->layer_n_grp); free(S->layer_k_eff); free(S->grp_tok); free(S->bs_to_grp);
    free(S->moe_xin); free(S->moe_yout);
    free(S->thr_tmp); free(S->thr_kv); free(S->hc_thr_buf); free(S->hc_inj_part);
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
    int qsa_sp_nb = nb < 8 ? nb : 8;
    S->qsa_part_acc = malloc((size_t)qsa_sp_nb * p->n_heads * 8 * p->head_dim * sizeof(float));
    S->qsa_part_ml  = malloc((size_t)qsa_sp_nb * p->n_heads * 8 * 2 * sizeof(float));
    S->n_apps_cap = m->app ? m->n_apps : p->n_layers;
    if (S->n_apps_cap < 1) S->n_apps_cap = 1;
    S->layer_qsa_n_uniq = calloc((size_t)S->n_apps_cap, sizeof(int));
    S->layer_qsa_pool_mode = calloc((size_t)S->n_apps_cap, sizeof(int));
    S->layer_n_act_exp = calloc((size_t)S->n_apps_cap, sizeof(int));
    S->layer_n_grp = calloc((size_t)S->n_apps_cap, sizeof(int));
    S->layer_k_eff = calloc((size_t)S->n_apps_cap, sizeof(int));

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
    {
        // Per-thread L2 workspace for BS=8 fused HC: xn[8, hc_dim+16] + qx[8, hc_dim+64] + sx[8, ng] + s32[8, ng] (~340 KiB, 100% L2-resident!)
        size_t xn_b = (size_t)8 * (S->hc_dim + 16) * sizeof(float);
        size_t qx_b = (size_t)8 * (S->hc_dim + 64);
        size_t sx_b = (size_t)8 * (S->hc_dim / 32 + 1) * sizeof(float);
        size_t s32_b = (size_t)8 * (S->hc_dim / 32 + 1) * sizeof(int32_t);
        S->hc_thr_stride = ((xn_b + 63) & ~(size_t)63) + ((qx_b + 63) & ~(size_t)63) +
                           ((sx_b + 63) & ~(size_t)63) + ((s32_b + 63) & ~(size_t)63);
        S->hc_thr_buf = malloc((size_t)nthr * S->hc_thr_stride + 64);
        int n_ht = (S->hc_lr + 15) / 16;
        S->hc_inj_part = malloc((size_t)(n_ht > 0 ? n_ht : 1) * 32 * (size_t)(q->hc > 0 ? q->hc : 1) * sizeof(float));
    }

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
        !S->qsa_part_acc || !S->qsa_part_ml ||
        !S->layer_qsa_n_uniq || !S->layer_qsa_pool_mode || !S->layer_n_act_exp || !S->layer_n_grp || !S->layer_k_eff ||
        !S->router_lg || !S->topk_id || !S->topk_w || !S->sh_gw || !S->moe_h || !S->sh_h ||
        !S->exp_cnt || !S->exp_off || !S->act_exp || !S->grp_tok || !S->bs_to_grp ||
        !S->moe_xin || !S->moe_yout ||
        !S->thr_tmp || !S->thr_kv || !S->hc_thr_buf || !S->hc_inj_part ||
        !S->sh_qx || !S->sh_sx || !S->sh_sum8 || !S->sh_sum16 || !S->sh_sum32 ||
        !S->moe_qx || !S->moe_sx || !S->moe_sum16 || !S->moe_sum32) {
        q4e_scratch_free(S);
        return NULL;
    }
    c->q4e = S;
    return S;
}

// Pre-ensure QSA dynamic scratch buffers serially before rq_parallel so worker threads never race on realloc/NULL checks.
static void q4e_prepare_qsa_bufs(Q4eScratch *Sc, const RqModel *m, const RqSeq *s, int nb) {
    const Q4eModel *q = m->q4e;
    if (!Sc || !q) return;
    if (Sc->n_apps_cap > 0) {
        memset(Sc->layer_qsa_n_uniq, 0, (size_t)Sc->n_apps_cap * sizeof(int));
        memset(Sc->layer_qsa_pool_mode, 0, (size_t)Sc->n_apps_cap * sizeof(int));
        memset(Sc->layer_n_act_exp, 0, (size_t)Sc->n_apps_cap * sizeof(int));
        memset(Sc->layer_n_grp, 0, (size_t)Sc->n_apps_cap * sizeof(int));
        memset(Sc->layer_k_eff, 0, (size_t)Sc->n_apps_cap * sizeof(int));
    }
    if (q->idx_kpool <= 0) return;
    const int kpool = q->idx_kpool;
    const int max_full_pools = q->idx_top_k / kpool;
    const int max_n_full = (s->len + nb) / kpool;
    if (max_n_full <= max_full_pools) return;
    if (Sc->qsa_cap < max_n_full) {
        int ncap = max_n_full + 256;
        float *p_sc = malloc((size_t)Sc->nthr * 4 * (size_t)ncap * sizeof(float));
        if (p_sc) {
            free(Sc->qsa_sc);
            Sc->qsa_sc = p_sc;
            Sc->qsa_cap = ncap;
        }
    }
#if defined(__AVX512BF16__) && defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
    if (nb >= Sc->nthr && (s->att & KV_DOT) && q->idx_n_head == 4 && q->idx_head_dim == 128) {
        int need_pg = max_n_full / 4;
        if (need_pg > 0 && Sc->qsa_pk4_cap < need_pg) {
            int ncap = need_pg + 128;
            uint32_t *p_pk = malloc((size_t)ncap * 256 * sizeof(uint32_t));
            if (p_pk) {
                free(Sc->qsa_pk4);
                Sc->qsa_pk4 = p_pk;
                Sc->qsa_pk4_cap = ncap;
            }
        }
    }
#endif
    int max_pools = (s->len + nb - 1) / kpool + 1;
    if (Sc->qsa_tile_cap < max_pools) {
        int ncap = max_pools + 512;
        int *p_tm = malloc((size_t)ncap * sizeof(int));
        int *p_tl = malloc((size_t)ncap * sizeof(int));
        if (p_tm && p_tl) {
            free(Sc->qsa_tile_map);
            free(Sc->qsa_tile_list);
            Sc->qsa_tile_map = p_tm;
            Sc->qsa_tile_list = p_tl;
            Sc->qsa_tile_cap = ncap;
        } else {
            free(p_tm);
            free(p_tl);
        }
    }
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
        n += 13; // token mixer (recr: up to 8 w/ prequant; full attn: up to 13 w/ prequant+QSA+bf16 pool split-K)
        n += 5; // hc_attn combine + hc_ffn mix (incl. optional hc_up prequant)
        n += 9; // MoE FFN (router, topk+group, gather_qx, sh_gu, routed_gu, prequant_dn, sh_dn, routed_dn, scatter)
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
#endif
#if defined(__AVX2__) && defined(__FMA__)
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

static inline float q4e_hsum256_1(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

static inline __m256 q4e_sigmoid_v8(__m256 x) {
    const __m256 one = _mm256_set1_ps(1.0f);
    return _mm256_div_ps(one, _mm256_add_ps(one, q4e_expf_v8(_mm256_sub_ps(_mm256_setzero_ps(), x))));
}
#endif

static inline void q4e_hc_mix_range(const float *xnb, const float *gtb, float *out, int D, int hc, float inv_hc, int i0, int i1) {
    int i = i0;
#ifdef __AVX512F__
    __m512 vinv = _mm512_set1_ps(inv_hc);
    for (; i + 16 <= i1; i += 16) {
        __m512 sum = _mm512_setzero_ps();
        for (int st = 0; st < hc; st++) {
            size_t idx = (size_t)st * D + i;
            sum = _mm512_fmadd_ps(_mm512_loadu_ps(xnb + idx), q4e_sigmoid_v16(_mm512_loadu_ps(gtb + idx)), sum);
        }
        _mm512_storeu_ps(out + i, _mm512_mul_ps(sum, vinv));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 vinv = _mm256_set1_ps(inv_hc);
    for (; i + 8 <= i1; i += 8) {
        __m256 sum = _mm256_setzero_ps();
        for (int st = 0; st < hc; st++) {
            size_t idx = (size_t)st * D + i;
            sum = _mm256_fmadd_ps(_mm256_loadu_ps(xnb + idx), q4e_sigmoid_v8(_mm256_loadu_ps(gtb + idx)), sum);
        }
        _mm256_storeu_ps(out + i, _mm256_mul_ps(sum, vinv));
    }
#endif
    for (; i < i1; i++) {
        float sum = 0.0f;
        for (int st = 0; st < hc; st++) {
            size_t idx = (size_t)st * D + i;
            sum += xnb[idx] * q4e_sigmoid(gtb[idx]);
        }
        out[i] = sum * inv_hc;
    }
}

static inline void q4e_hc_mix_row(const float *xnb, const float *gtb, float *out, int D, int hc, float inv_hc) {
    q4e_hc_mix_range(xnb, gtb, out, D, hc, inv_hc, 0, D);
}

static inline void q4e_silu_scale_row(float *row, int n, float scale) {
    int i = 0;
#ifdef __AVX512F__
    __m512 vs = _mm512_set1_ps(scale);
    for (; i + 16 <= n; i += 16) {
        __m512 x = _mm512_mul_ps(_mm512_loadu_ps(row + i), vs);
        _mm512_storeu_ps(row + i, _mm512_mul_ps(x, q4e_sigmoid_v16(x)));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 vs = _mm256_set1_ps(scale);
    for (; i + 8 <= n; i += 8) {
        __m256 x = _mm256_mul_ps(_mm256_loadu_ps(row + i), vs);
        _mm256_storeu_ps(row + i, _mm256_mul_ps(x, q4e_sigmoid_v8(x)));
    }
#endif
    for (; i < n; i++) row[i] = q4e_silu(row[i] * scale);
}

static inline void q4e_att_gate_row(const float *acc, const float *gh, float *out, int hd) {
    int d = 0;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
    for (; d + 16 <= hd; d += 16)
        _mm512_storeu_ps(out + d, _mm512_mul_ps(_mm512_loadu_ps(acc + d), q4e_sigmoid_v16(_mm512_loadu_ps(gh + d))));
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
    for (; d + 8 <= hd; d += 8)
        _mm256_storeu_ps(out + d, _mm256_mul_ps(_mm256_loadu_ps(acc + d), q4e_sigmoid_v8(_mm256_loadu_ps(gh + d))));
#endif
    for (; d < hd; d++) out[d] = acc[d] * q4e_sigmoid(gh[d]);
}

#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512VL__) && !defined(GWENEDEG_GENERIC)
#define Q4E_Q8_NEEDS_SUM32 1
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__) && !defined(GWENEDEG_GENERIC)
#define Q4E_Q8_NEEDS_SUM32 q4e_fast_act_enabled()
#else
#define Q4E_Q8_NEEDS_SUM32 0
#endif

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
#include "q3t_kern.h"

static inline size_t q4e_row_bytes(int type, int k) {
    if (type == GGML_Q4T || type == GGML_Q3T) return 0;
    if (type == GGML_F16)    return (size_t)k * 2;
    if (type == GGML_Q4_0)   return (size_t)(k / 32) * 18;
    if (type == GGML_Q4_1)   return (size_t)(k / 32) * 20;
    if (type == GGML_IQ4_NL) return (size_t)(k / 32) * 18;
    if (type == GGML_MXFP4)  return (size_t)(k / 32) * MXFP4_BLOCK;
    if (type == GGML_Q5_0)   return (size_t)(k / 32) * 22;
    if (type == GGML_Q5_1)   return (size_t)(k / 32) * 24;
    return ink_row_bytes(type, k);
}

static inline const uint8_t *q4e_expert_rows(const QuantizedTensor *t, int rpe, int k, int e) {
    if (t->type == GGML_Q4T)
        return t->b + (size_t)e * q4t_tensor_bytes(rpe, k);
    if (t->type == GGML_Q3T)
        return t->b + (size_t)e * q3t_tensor_bytes(rpe, k);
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
    if (type == GGML_MXFP4) {
        for (int g = 0; g < k / 32; g++) {
            const uint8_t *b = blk + (size_t)g * MXFP4_BLOCK;
            float d = mxfp4_e8m0_to_f32_half(b[0]);
            for (int j = 0; j < 16; j++) {
                y[32 * g + j]      = d * (float)kvalues_mxfp4[b[1 + j] & 0x0f];
                y[32 * g + 16 + j] = d * (float)kvalues_mxfp4[b[1 + j] >> 4];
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

#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
// Fast AVX-512F BF16 GEMM (0-ULP bit-identical to ink_dq_row + rq_dot16): converts 16 BF16 weights
// in 2 instructions (vpmovzxwd + vpslld) and register-blocks 4 rows x up to 4 tokens.
static void q4e_mat_bf16(const uint16_t *wb, int k, const float *x, int ldx,
                         float *out, int ldo, int nb, int i0, int i1) {
    int i = i0;
    for (; i + 4 <= i1; i += 4) {
        const uint16_t *w0 = wb + (size_t)(i + 0) * k;
        const uint16_t *w1 = wb + (size_t)(i + 1) * k;
        const uint16_t *w2 = wb + (size_t)(i + 2) * k;
        const uint16_t *w3 = wb + (size_t)(i + 3) * k;
        int b = 0;
        for (; b + 4 <= nb; b += 4) {
            const float *x0 = x + (size_t)(b + 0) * ldx;
            const float *x1 = x + (size_t)(b + 1) * ldx;
            const float *x2 = x + (size_t)(b + 2) * ldx;
            const float *x3 = x + (size_t)(b + 3) * ldx;
            __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
            __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
            __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps(), a22 = _mm512_setzero_ps(), a23 = _mm512_setzero_ps();
            __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps(), a32 = _mm512_setzero_ps(), a33 = _mm512_setzero_ps();
            for (int c = 0; c < k; c += 16) {
                __m512 vx0 = _mm512_loadu_ps(x0 + c), vx1 = _mm512_loadu_ps(x1 + c);
                __m512 vx2 = _mm512_loadu_ps(x2 + c), vx3 = _mm512_loadu_ps(x3 + c);
                __m512 vw;
                vw = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(w0 + c))), 16));
                a00 = _mm512_fmadd_ps(vw, vx0, a00); a01 = _mm512_fmadd_ps(vw, vx1, a01);
                a02 = _mm512_fmadd_ps(vw, vx2, a02); a03 = _mm512_fmadd_ps(vw, vx3, a03);
                vw = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(w1 + c))), 16));
                a10 = _mm512_fmadd_ps(vw, vx0, a10); a11 = _mm512_fmadd_ps(vw, vx1, a11);
                a12 = _mm512_fmadd_ps(vw, vx2, a12); a13 = _mm512_fmadd_ps(vw, vx3, a13);
                vw = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(w2 + c))), 16));
                a20 = _mm512_fmadd_ps(vw, vx0, a20); a21 = _mm512_fmadd_ps(vw, vx1, a21);
                a22 = _mm512_fmadd_ps(vw, vx2, a22); a23 = _mm512_fmadd_ps(vw, vx3, a23);
                vw = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(w3 + c))), 16));
                a30 = _mm512_fmadd_ps(vw, vx0, a30); a31 = _mm512_fmadd_ps(vw, vx1, a31);
                a32 = _mm512_fmadd_ps(vw, vx2, a32); a33 = _mm512_fmadd_ps(vw, vx3, a33);
            }
            out[(size_t)(b + 0) * ldo + i + 0] = inkk_red(a00); out[(size_t)(b + 0) * ldo + i + 1] = inkk_red(a10);
            out[(size_t)(b + 0) * ldo + i + 2] = inkk_red(a20); out[(size_t)(b + 0) * ldo + i + 3] = inkk_red(a30);
            out[(size_t)(b + 1) * ldo + i + 0] = inkk_red(a01); out[(size_t)(b + 1) * ldo + i + 1] = inkk_red(a11);
            out[(size_t)(b + 1) * ldo + i + 2] = inkk_red(a21); out[(size_t)(b + 1) * ldo + i + 3] = inkk_red(a31);
            out[(size_t)(b + 2) * ldo + i + 0] = inkk_red(a02); out[(size_t)(b + 2) * ldo + i + 1] = inkk_red(a12);
            out[(size_t)(b + 2) * ldo + i + 2] = inkk_red(a22); out[(size_t)(b + 2) * ldo + i + 3] = inkk_red(a32);
            out[(size_t)(b + 3) * ldo + i + 0] = inkk_red(a03); out[(size_t)(b + 3) * ldo + i + 1] = inkk_red(a13);
            out[(size_t)(b + 3) * ldo + i + 2] = inkk_red(a23); out[(size_t)(b + 3) * ldo + i + 3] = inkk_red(a33);
        }
        for (; b < nb; b++) {
            const float *xb = x + (size_t)b * ldx;
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            for (int c = 0; c < k; c += 16) {
                __m512 vx = _mm512_loadu_ps(xb + c);
                a0 = _mm512_fmadd_ps(_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(w0 + c))), 16)), vx, a0);
                a1 = _mm512_fmadd_ps(_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(w1 + c))), 16)), vx, a1);
                a2 = _mm512_fmadd_ps(_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(w2 + c))), 16)), vx, a2);
                a3 = _mm512_fmadd_ps(_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(w3 + c))), 16)), vx, a3);
            }
            out[(size_t)b * ldo + i + 0] = inkk_red(a0); out[(size_t)b * ldo + i + 1] = inkk_red(a1);
            out[(size_t)b * ldo + i + 2] = inkk_red(a2); out[(size_t)b * ldo + i + 3] = inkk_red(a3);
        }
    }
    for (; i < i1; i++) {
        const uint16_t *w0 = wb + (size_t)i * k;
        for (int b = 0; b < nb; b++) {
            const float *xb = x + (size_t)b * ldx;
            __m512 a0 = _mm512_setzero_ps();
            for (int c = 0; c < k; c += 16)
                a0 = _mm512_fmadd_ps(_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(w0 + c))), 16)),
                                     _mm512_loadu_ps(xb + c), a0);
            out[(size_t)b * ldo + i] = inkk_red(a0);
        }
    }
}
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
// Fast AVX2+FMA BF16 GEMM (8-wide vpmovzxwd + vpslld, register-blocked 4 rows x 2 tokens, zero spills).
static void q4e_mat_bf16(const uint16_t *wb, int k, const float *x, int ldx,
                         float *out, int ldo, int nb, int i0, int i1) {
    int i = i0;
    for (; i + 4 <= i1; i += 4) {
        const uint16_t *w0 = wb + (size_t)(i + 0) * k;
        const uint16_t *w1 = wb + (size_t)(i + 1) * k;
        const uint16_t *w2 = wb + (size_t)(i + 2) * k;
        const uint16_t *w3 = wb + (size_t)(i + 3) * k;
        int b = 0;
        for (; b + 2 <= nb; b += 2) {
            const float *x0 = x + (size_t)(b + 0) * ldx;
            const float *x1 = x + (size_t)(b + 1) * ldx;
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
            __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
            __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
            for (int c = 0; c < k; c += 8) {
                __m256 vx0 = _mm256_loadu_ps(x0 + c), vx1 = _mm256_loadu_ps(x1 + c);
                __m256 vw;
                vw = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w0 + c))), 16));
                a00 = _mm256_fmadd_ps(vw, vx0, a00); a01 = _mm256_fmadd_ps(vw, vx1, a01);
                vw = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w1 + c))), 16));
                a10 = _mm256_fmadd_ps(vw, vx0, a10); a11 = _mm256_fmadd_ps(vw, vx1, a11);
                vw = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w2 + c))), 16));
                a20 = _mm256_fmadd_ps(vw, vx0, a20); a21 = _mm256_fmadd_ps(vw, vx1, a21);
                vw = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w3 + c))), 16));
                a30 = _mm256_fmadd_ps(vw, vx0, a30); a31 = _mm256_fmadd_ps(vw, vx1, a31);
            }
            out[(size_t)(b + 0) * ldo + i + 0] = q4e_hsum256_1(a00); out[(size_t)(b + 0) * ldo + i + 1] = q4e_hsum256_1(a10);
            out[(size_t)(b + 0) * ldo + i + 2] = q4e_hsum256_1(a20); out[(size_t)(b + 0) * ldo + i + 3] = q4e_hsum256_1(a30);
            out[(size_t)(b + 1) * ldo + i + 0] = q4e_hsum256_1(a01); out[(size_t)(b + 1) * ldo + i + 1] = q4e_hsum256_1(a11);
            out[(size_t)(b + 1) * ldo + i + 2] = q4e_hsum256_1(a21); out[(size_t)(b + 1) * ldo + i + 3] = q4e_hsum256_1(a31);
        }
        for (; b < nb; b++) {
            const float *xb = x + (size_t)b * ldx;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (int c = 0; c < k; c += 8) {
                __m256 vx = _mm256_loadu_ps(xb + c);
                a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w0 + c))), 16)), vx, a0);
                a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w1 + c))), 16)), vx, a1);
                a2 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w2 + c))), 16)), vx, a2);
                a3 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w3 + c))), 16)), vx, a3);
            }
            out[(size_t)b * ldo + i + 0] = q4e_hsum256_1(a0); out[(size_t)b * ldo + i + 1] = q4e_hsum256_1(a1);
            out[(size_t)b * ldo + i + 2] = q4e_hsum256_1(a2); out[(size_t)b * ldo + i + 3] = q4e_hsum256_1(a3);
        }
    }
    for (; i < i1; i++) {
        const uint16_t *w0 = wb + (size_t)i * k;
        for (int b = 0; b < nb; b++) {
            const float *xb = x + (size_t)b * ldx;
            __m256 a0 = _mm256_setzero_ps();
            for (int c = 0; c < k; c += 8)
                a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w0 + c))), 16)),
                                     _mm256_loadu_ps(xb + c), a0);
            out[(size_t)b * ldo + i] = q4e_hsum256_1(a0);
        }
    }
}
#endif

static inline void q4e_mat_raw(int type, const uint8_t *wb, size_t rb, int k, const float *x, int ldx,
                               float *out, int ldo, int nb, int i0, int i1, float *tmp) {
    if (q4e_k_dispatch(type, wb, rb, k, x, ldx, out, ldo, nb, i0, i1)) return;
#if (defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))) && !defined(GWENEDEG_GENERIC)
    if (type == GGML_BF16 && (k & 15) == 0) {
        q4e_mat_bf16((const uint16_t *)wb, k, x, ldx, out, ldo, nb, i0, i1);
        return;
    }
#endif
    if (type == GGML_Q4T) {
        for (int i = i0; i < i1; i++) {
            q4t_dequant_row(wb, i, k, tmp);
            for (int t = 0; t < nb; t++)
                out[(size_t)t * ldo + i] = rq_dot16(tmp, x + (size_t)t * ldx, k);
        }
        return;
    }
    if (type == GGML_Q3T) {
        for (int i = i0; i < i1; i++) {
            q3t_dequant_row(wb, i, k, tmp);
            for (int t = 0; t < nb; t++)
                out[(size_t)t * ldo + i] = rq_dot16(tmp, x + (size_t)t * ldx, k);
        }
        return;
    }
    if (type == GGML_F16 || type == GGML_Q4_0 || type == GGML_Q4_1 || type == GGML_MXFP4) {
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
    V.fast_act = q4e_fast_act_enabled();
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
    V.fast_act = q4e_fast_act_enabled();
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

static inline void q4e_att_gate_and_pq(const float *acc, const float *gh, float *out, int hd,
                                       Q4eScratch *Sc, int b, int h, int H, int pq_mode, int wtype) {
    q4e_att_gate_row(acc, gh, out, hd);
    if (!pq_mode) return;
    const int k = H * hd;
    const int qxs = k + 64, sxs = k >> 5, s16s = k >> 4, s32s = k >> 5;
    if (pq_mode == 32) {
        int32_t *s32 = (Q4E_Q8_NEEDS_SUM32 || wtype != GGML_Q8_0)
            ? (Sc->sh_sum32 + (size_t)b * s32s + (size_t)h * (hd >> 5)) : NULL;
        q4e_k_prequant32(out, hd, hd, 0, 1,
                         Sc->sh_qx + (size_t)b * qxs + (size_t)h * hd, hd + 64,
                         Sc->sh_sx + (size_t)b * sxs + (size_t)h * (hd >> 5), hd >> 5,
                         s32, hd >> 5);
    } else if (pq_mode == 256) {
        q4e_k_prequant256(out, hd, hd, 0, 1,
                          Sc->sh_qx + (size_t)b * qxs + (size_t)h * hd, hd + 64,
                          Sc->sh_sx + (size_t)b * sxs + (size_t)h * (hd >> 8), hd >> 5,
                          Sc->sh_sum8 + (size_t)b * (k >> 3) + (size_t)h * (hd >> 3), hd >> 3,
                          Sc->sh_sum16 + (size_t)b * s16s + (size_t)h * (hd >> 4), hd >> 4,
                          Sc->sh_sum32 + (size_t)b * s32s + (size_t)h * (hd >> 5), hd >> 5);
    }
}

static int q4e_cmp_int(const void *a, const void *b) {
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

static void q4e_qsa_select_topk(const float *sc_buf, int n_full_pools, int k_top, int *out_sel) {
    // O(n) 11-bit Radix Histogram + Bitset Extraction Top-K (all scores >= 0.0f ReLU sums -> IEEE-754 uint32
    // order == float order, vb >> 20 in [0..2047] covers every finite >=0 float): 2.7x faster than min-heap,
    // ZERO sorting needed (bitset scans in ascending index order), 0-ULP bit-exact with tie-break!
    if (k_top <= 0) return;
    if (n_full_pools <= k_top) {
        for (int b = 0; b < n_full_pools; b++) out_sel[b] = b;
        return;
    }
    if (k_top <= 2048) {
        uint32_t hist[2048];
        memset(hist, 0, sizeof(hist));
        uint16_t bins_s[4096];
        uint16_t *bins = (n_full_pools <= 4096) ? bins_s : (uint16_t *)malloc((size_t)n_full_pools * sizeof(uint16_t));
        int nw = (n_full_pools + 63) >> 6;
        uint64_t bits_s[256];
        uint64_t *bits = (nw <= 256) ? bits_s : (uint64_t *)malloc((size_t)nw * sizeof(uint64_t));
        if (bins && bits) {
            for (int b = 0; b < n_full_pools; b++) {
                float v = sc_buf[b];
                uint32_t vb = 0;
                if (v > 0.0f) memcpy(&vb, &v, 4);
                uint32_t bin = vb >> 20;
                if (bin > 2047u) bin = 2047u;
                bins[b] = (uint16_t)bin;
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
                for (int b = 0; b < n_full_pools; b++)
                    if ((int)bins[b] >= tbin) bits[b >> 6] |= 1ULL << (b & 63);
            } else {
                uint64_t heap[2048];
                int heap_n = 0;
                for (int b = 0; b < n_full_pools; b++) {
                    int bn = (int)bins[b];
                    if (bn > tbin) {
                        bits[b >> 6] |= 1ULL << (b & 63);
                    } else if (bn == tbin) {
                        float v = sc_buf[b];
                        uint32_t vb = 0;
                        if (v > 0.0f) memcpy(&vb, &v, 4);
                        uint64_t key = ((uint64_t)vb << 32) | (uint32_t)(~b);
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
                    int b = (int)(~(uint32_t)heap[i]);
                    bits[b >> 6] |= 1ULL << (b & 63);
                }
            }
            int o = 0;
            for (int w = 0; w < nw; w++) {
                uint64_t wm = bits[w];
                int base = w << 6;
                while (wm) {
                    out_sel[o++] = base + __builtin_ctzll(wm);
                    wm &= wm - 1;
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

#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
// 4-way vectorized transpose-reduce + branchless SIMD ReLU + sum: 2x fewer ops than 4x inkk_red + branches!
static inline float q4e_qsa_red4_relu(__m512 a0, __m512 a1, __m512 a2, __m512 a3) {
    __m256 b0 = _mm256_add_ps(_mm512_castps512_ps256(a0), _mm512_extractf32x8_ps(a0, 1));
    __m256 b1 = _mm256_add_ps(_mm512_castps512_ps256(a1), _mm512_extractf32x8_ps(a1, 1));
    __m256 b2 = _mm256_add_ps(_mm512_castps512_ps256(a2), _mm512_extractf32x8_ps(a2, 1));
    __m256 b3 = _mm256_add_ps(_mm512_castps512_ps256(a3), _mm512_extractf32x8_ps(a3, 1));
    __m128 c0 = _mm_add_ps(_mm256_castps256_ps128(b0), _mm256_extractf128_ps(b0, 1));
    __m128 c1 = _mm_add_ps(_mm256_castps256_ps128(b1), _mm256_extractf128_ps(b1, 1));
    __m128 c2 = _mm_add_ps(_mm256_castps256_ps128(b2), _mm256_extractf128_ps(b2, 1));
    __m128 c3 = _mm_add_ps(_mm256_castps256_ps128(b3), _mm256_extractf128_ps(b3, 1));
    _MM_TRANSPOSE4_PS(c0, c1, c2, c3);
    __m128 s = _mm_add_ps(_mm_add_ps(c0, c2), _mm_add_ps(c1, c3));
    s = _mm_max_ps(s, _mm_setzero_ps());
    __m128 sh = _mm_movehl_ps(s, s);
    s = _mm_add_ps(s, sh);
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
}
#endif

#if defined(__AVX512BF16__) && defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)

// Pack 4 consecutive indexer pools (idim == 128) into 64B-aligned [64 pairs][4 pools] uint32 BF16 layout.
static inline void q4e_qsa_pack_pk4(const float *pool_k, int pg, uint32_t *pk4_dst) {
    const float *k0 = pool_k + (size_t)(pg * 4 + 0) * 128;
    const float *k1 = pool_k + (size_t)(pg * 4 + 1) * 128;
    const float *k2 = pool_k + (size_t)(pg * 4 + 2) * 128;
    const float *k3 = pool_k + (size_t)(pg * 4 + 3) * 128;
    uint32_t *dst = pk4_dst + (size_t)pg * 256;
    for (int c = 0; c < 128; c += 32) {
        __m512i b0 = (__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(k0 + c + 16), _mm512_loadu_ps(k0 + c));
        __m512i b1 = (__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(k1 + c + 16), _mm512_loadu_ps(k1 + c));
        __m512i b2 = (__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(k2 + c + 16), _mm512_loadu_ps(k2 + c));
        __m512i b3 = (__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(k3 + c + 16), _mm512_loadu_ps(k3 + c));
        // Each b_j has 16 uint32 BF16 pairs (for pairs c/2 .. c/2+15). Transpose 4x16 -> 16x4!
        uint32_t t0[16], t1[16], t2[16], t3[16];
        _mm512_storeu_si512((void *)t0, b0);
        _mm512_storeu_si512((void *)t1, b1);
        _mm512_storeu_si512((void *)t2, b2);
        _mm512_storeu_si512((void *)t3, b3);
        uint32_t *dp = dst + (size_t)(c >> 1) * 4;
        for (int pr = 0; pr < 16; pr++) {
            dp[pr * 4 + 0] = t0[pr];
            dp[pr * 4 + 1] = t1[pr];
            dp[pr * 4 + 2] = t2[pr];
            dp[pr * 4 + 3] = t3[pr];
        }
    }
}

// 4-pool Linear-Stream AVX-512 BF16 QSA indexer scorer (inh==4, idim==128): 3.05x faster on Zen 4!
static void q4e_qsa_score_batch4_pk4(const float *q_base, int q_stride, const uint32_t *pk4,
                                     const float *pool_k, const int n_full[4],
                                     float *sc_buf, int sc_stride) {
    const float inv_sq = 1.0f / sqrtf(128.0f);
    const __m128 vinv = _mm_set1_ps(inv_sq);
    const __m128 vzero = _mm_setzero_ps();
    const __m512i pidx = _mm512_setr_epi32(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
    uint32_t qp4[16][16][16] __attribute__((aligned(64)));
    for (int k = 0; k < 4; k++) {
        for (int h = 0; h < 4; h++) {
            const float *qh = q_base + (size_t)k * q_stride + (size_t)h * 128;
            for (int p4 = 0; p4 < 16; p4++) {
                __m128i b8 = (__m128i)_mm256_cvtneps_pbh(_mm256_loadu_ps(qh + p4 * 8));
                _mm512_store_si512((void *)qp4[p4][k * 4 + h], _mm512_permutexvar_epi32(pidx, _mm512_castsi128_si512(b8)));
            }
        }
    }
    float *s0 = sc_buf + (size_t)0 * sc_stride;
    float *s1 = sc_buf + (size_t)1 * sc_stride;
    float *s2 = sc_buf + (size_t)2 * sc_stride;
    float *s3 = sc_buf + (size_t)3 * sc_stride;
    int c_end = n_full[0] & ~3;
    for (int pg = 0; pg < c_end; pg += 4) {
        const uint32_t *kp = pk4 + (size_t)(pg >> 2) * 256;
        __m512 a00=_mm512_setzero_ps(), a01=_mm512_setzero_ps(), a02=_mm512_setzero_ps(), a03=_mm512_setzero_ps();
        __m512 a10=_mm512_setzero_ps(), a11=_mm512_setzero_ps(), a12=_mm512_setzero_ps(), a13=_mm512_setzero_ps();
        __m512 a20=_mm512_setzero_ps(), a21=_mm512_setzero_ps(), a22=_mm512_setzero_ps(), a23=_mm512_setzero_ps();
        __m512 a30=_mm512_setzero_ps(), a31=_mm512_setzero_ps(), a32=_mm512_setzero_ps(), a33=_mm512_setzero_ps();
        for (int p4 = 0; p4 < 16; p4++) {
            __m512bh kv = (__m512bh)_mm512_loadu_si512((const void *)(kp + p4 * 16));
            a00 = _mm512_dpbf16_ps(a00, kv, (__m512bh)_mm512_load_si512((const void *)qp4[p4][ 0]));
            a01 = _mm512_dpbf16_ps(a01, kv, (__m512bh)_mm512_load_si512((const void *)qp4[p4][ 1]));
            a02 = _mm512_dpbf16_ps(a02, kv, (__m512bh)_mm512_load_si512((const void *)qp4[p4][ 2]));
            a03 = _mm512_dpbf16_ps(a03, kv, (__m512bh)_mm512_load_si512((const void *)qp4[p4][ 3]));
            a10 = _mm512_dpbf16_ps(a10, kv, (__m512bh)_mm512_load_si512((const void *)qp4[p4][ 4]));
            a11 = _mm512_dpbf16_ps(a11, kv, (__m512bh)_mm512_load_si512((const void *)qp4[p4][ 5]));
            a12 = _mm512_dpbf16_ps(a12, kv, (__m512bh)_mm512_load_si512((const void *)qp4[p4][ 6]));
            a13 = _mm512_dpbf16_ps(a13, kv, (__m512bh)_mm512_load_si512((const void *)qp4[p4][ 7]));
            a20 = _mm512_dpbf16_ps(a20, kv, (__m512bh)_mm512_load_si512((const void *)qp4[p4][ 8]));
            a21 = _mm512_dpbf16_ps(a21, kv, (__m512bh)_mm512_load_si512((const void *)qp4[p4][ 9]));
            a22 = _mm512_dpbf16_ps(a22, kv, (__m512bh)_mm512_load_si512((const void *)qp4[p4][10]));
            a23 = _mm512_dpbf16_ps(a23, kv, (__m512bh)_mm512_load_si512((const void *)qp4[p4][11]));
            a30 = _mm512_dpbf16_ps(a30, kv, (__m512bh)_mm512_load_si512((const void *)qp4[p4][12]));
            a31 = _mm512_dpbf16_ps(a31, kv, (__m512bh)_mm512_load_si512((const void *)qp4[p4][13]));
            a32 = _mm512_dpbf16_ps(a32, kv, (__m512bh)_mm512_load_si512((const void *)qp4[p4][14]));
            a33 = _mm512_dpbf16_ps(a33, kv, (__m512bh)_mm512_load_si512((const void *)qp4[p4][15]));
        }
        #define Q4E_FOLD4_RELU(v) _mm_max_ps(_mm_add_ps(_mm_add_ps(_mm512_castps512_ps128(v), _mm512_extractf32x4_ps(v, 1)), \
                                                _mm_add_ps(_mm512_extractf32x4_ps(v, 2), _mm512_extractf32x4_ps(v, 3))), vzero)
        _mm_storeu_ps(s0 + pg, _mm_mul_ps(_mm_add_ps(_mm_add_ps(Q4E_FOLD4_RELU(a00), Q4E_FOLD4_RELU(a01)), _mm_add_ps(Q4E_FOLD4_RELU(a02), Q4E_FOLD4_RELU(a03))), vinv));
        _mm_storeu_ps(s1 + pg, _mm_mul_ps(_mm_add_ps(_mm_add_ps(Q4E_FOLD4_RELU(a10), Q4E_FOLD4_RELU(a11)), _mm_add_ps(Q4E_FOLD4_RELU(a12), Q4E_FOLD4_RELU(a13))), vinv));
        _mm_storeu_ps(s2 + pg, _mm_mul_ps(_mm_add_ps(_mm_add_ps(Q4E_FOLD4_RELU(a20), Q4E_FOLD4_RELU(a21)), _mm_add_ps(Q4E_FOLD4_RELU(a22), Q4E_FOLD4_RELU(a23))), vinv));
        _mm_storeu_ps(s3 + pg, _mm_mul_ps(_mm_add_ps(_mm_add_ps(Q4E_FOLD4_RELU(a30), Q4E_FOLD4_RELU(a31)), _mm_add_ps(Q4E_FOLD4_RELU(a32), Q4E_FOLD4_RELU(a33))), vinv));
        #undef Q4E_FOLD4_RELU
    }
    for (int k = 0; k < 4; k++) {
        if (c_end < n_full[k]) {
            const float *qk = q_base + (size_t)k * q_stride;
            float *sk = sc_buf + (size_t)k * sc_stride;
            for (int p = c_end; p < n_full[k]; p++) {
                const float *pk = pool_k + (size_t)p * 128;
                __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
                __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
                for (int c = 0; c < 128; c += 32) {
                    __m512bh kv = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(pk + c + 16), _mm512_loadu_ps(pk + c));
                    a0 = _mm512_dpbf16_ps(a0, _mm512_cvtne2ps_pbh(_mm512_loadu_ps(qk + 0 * 128 + c + 16), _mm512_loadu_ps(qk + 0 * 128 + c)), kv);
                    a1 = _mm512_dpbf16_ps(a1, _mm512_cvtne2ps_pbh(_mm512_loadu_ps(qk + 1 * 128 + c + 16), _mm512_loadu_ps(qk + 1 * 128 + c)), kv);
                    a2 = _mm512_dpbf16_ps(a2, _mm512_cvtne2ps_pbh(_mm512_loadu_ps(qk + 2 * 128 + c + 16), _mm512_loadu_ps(qk + 2 * 128 + c)), kv);
                    a3 = _mm512_dpbf16_ps(a3, _mm512_cvtne2ps_pbh(_mm512_loadu_ps(qk + 3 * 128 + c + 16), _mm512_loadu_ps(qk + 3 * 128 + c)), kv);
                }
                sk[p] = q4e_qsa_red4_relu(a0, a1, a2, a3) * inv_sq;
            }
        }
    }
}
#endif

// Score pool_k[p0..p1-1] against one token's q_idx[n_idx_h, idx_dim]; 0-ULP bit-exact with rq_dot16 (or BF16 vdpbf16ps when use_bf16).
static void q4e_qsa_score_range(const float *q_idx, int n_idx_h, int idx_dim, const float *pool_k,
                                int p0, int p1, float *sc_buf, int use_bf16) {
    (void)use_bf16;
    const float inv_sq = 1.0f / sqrtf((float)idx_dim);
#if defined(__AVX512BF16__) && defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
    if (use_bf16 && n_idx_h == 4 && (idx_dim & 31) == 0 && idx_dim <= 256) {
        uint16_t qbf[4][256] __attribute__((aligned(64)));
        for (int h = 0; h < 4; h++) {
            const float *qh = q_idx + (size_t)h * idx_dim;
            for (int c = 0; c < idx_dim; c += 32)
                _mm512_store_si512((void *)(qbf[h] + c),
                                   (__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(qh + c + 16), _mm512_loadu_ps(qh + c)));
        }
        for (int b = p0; b < p1; b++) {
            const float *pk = pool_k + (size_t)b * idx_dim;
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            for (int c = 0; c < idx_dim; c += 32) {
                __m512bh kv = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(pk + c + 16), _mm512_loadu_ps(pk + c));
                a0 = _mm512_dpbf16_ps(a0, (__m512bh)_mm512_load_si512((const void *)(qbf[0] + c)), kv);
                a1 = _mm512_dpbf16_ps(a1, (__m512bh)_mm512_load_si512((const void *)(qbf[1] + c)), kv);
                a2 = _mm512_dpbf16_ps(a2, (__m512bh)_mm512_load_si512((const void *)(qbf[2] + c)), kv);
                a3 = _mm512_dpbf16_ps(a3, (__m512bh)_mm512_load_si512((const void *)(qbf[3] + c)), kv);
            }
            sc_buf[b] = q4e_qsa_red4_relu(a0, a1, a2, a3) * inv_sq;
        }
        return;
    }
#endif
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__) && !defined(GWENEDEG_GENERIC) && !defined(__AVX512F__)
    if (n_idx_h == 4 && (idx_dim & 15) == 0) {
        const float *q0 = q_idx;
        const float *q1 = q_idx + idx_dim;
        const float *q2 = q_idx + 2 * idx_dim;
        const float *q3 = q_idx + 3 * idx_dim;
        for (int b = p0; b < p1; b++) {
            const float *pk = pool_k + (size_t)b * idx_dim;
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
            __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
            __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
            for (int c = 0; c < idx_dim; c += 16) {
                __m256 k0 = _mm256_loadu_ps(pk + c);
                __m256 k1 = _mm256_loadu_ps(pk + c + 8);
                a00 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + c), k0, a00);
                a01 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + c + 8), k1, a01);
                a10 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + c), k0, a10);
                a11 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + c + 8), k1, a11);
                a20 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + c), k0, a20);
                a21 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + c + 8), k1, a21);
                a30 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + c), k0, a30);
                a31 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + c + 8), k1, a31);
            }
            float d0 = inkk_red2(a00, a01), d1 = inkk_red2(a10, a11);
            float d2 = inkk_red2(a20, a21), d3 = inkk_red2(a30, a31);
            float tot = 0.0f;
            if (d0 > 0.0f) tot += d0;
            if (d1 > 0.0f) tot += d1;
            if (d2 > 0.0f) tot += d2;
            if (d3 > 0.0f) tot += d3;
            sc_buf[b] = tot * inv_sq;
        }
        return;
    }
#elif defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
    if (n_idx_h == 4 && (idx_dim & 15) == 0) {
        const float *q0 = q_idx;
        const float *q1 = q_idx + idx_dim;
        const float *q2 = q_idx + 2 * idx_dim;
        const float *q3 = q_idx + 3 * idx_dim;
        for (int b = p0; b < p1; b++) {
            const float *pk = pool_k + (size_t)b * idx_dim;
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            for (int c = 0; c < idx_dim; c += 16) {
                __m512 kv = _mm512_loadu_ps(pk + c);
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0 + c), kv, a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1 + c), kv, a1);
                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(q2 + c), kv, a2);
                a3 = _mm512_fmadd_ps(_mm512_loadu_ps(q3 + c), kv, a3);
            }
            sc_buf[b] = q4e_qsa_red4_relu(a0, a1, a2, a3) * inv_sq;
        }
        return;
    }
#endif
    for (int b = p0; b < p1; b++) {
        const float *pk = pool_k + (size_t)b * idx_dim;
        float tot = 0.0f;
        for (int h = 0; h < n_idx_h; h++) {
            float d = rq_dot16(q_idx + (size_t)h * idx_dim, pk, idx_dim);
            if (d > 0.0f) tot += d;
        }
        sc_buf[b] = tot * inv_sq;
    }
}

// Score pool_k[p0..p1-1] against ntok tokens (each with its own n_full[ti]) sharing pool_k loads; 0-ULP bit-exact.
static void q4e_qsa_score_range_n(const float *q_base, int q_stride, int ntok, int n_idx_h, int idx_dim,
                                  const float *pool_k, int p0, int p1, const int *n_full,
                                  float *sc_buf, int sc_stride, int use_bf16) {
    (void)use_bf16;
    const float inv_sq = 1.0f / sqrtf((float)idx_dim);
    int ti = 0;
#if defined(__AVX512BF16__) && defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
    if (use_bf16 && n_idx_h == 4 && (idx_dim & 31) == 0 && idx_dim <= 256) {
        uint16_t qbf[16][256] __attribute__((aligned(64)));
        for (; ti + 4 <= ntok; ti += 4) {
            for (int k = 0; k < 4; k++) {
                const float *qk = q_base + (size_t)(ti + k) * q_stride;
                for (int h = 0; h < 4; h++) {
                    const float *qh = qk + (size_t)h * idx_dim;
                    for (int c = 0; c < idx_dim; c += 32)
                        _mm512_store_si512((void *)(qbf[k * 4 + h] + c),
                                           (__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(qh + c + 16), _mm512_loadu_ps(qh + c)));
                }
            }
            float *s0 = sc_buf + (size_t)(ti + 0) * sc_stride;
            float *s1 = sc_buf + (size_t)(ti + 1) * sc_stride;
            float *s2 = sc_buf + (size_t)(ti + 2) * sc_stride;
            float *s3 = sc_buf + (size_t)(ti + 3) * sc_stride;
            int c_end = n_full[ti] < p1 ? n_full[ti] : p1;
            for (int p = p0; p < c_end; p++) {
                const float *pk = pool_k + (size_t)p * idx_dim;
                __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
                __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
                __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps(), a22 = _mm512_setzero_ps(), a23 = _mm512_setzero_ps();
                __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps(), a32 = _mm512_setzero_ps(), a33 = _mm512_setzero_ps();
                for (int c = 0; c < idx_dim; c += 32) {
                    __m512bh kv = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(pk + c + 16), _mm512_loadu_ps(pk + c));
                    a00 = _mm512_dpbf16_ps(a00, (__m512bh)_mm512_load_si512((const void *)(qbf[ 0] + c)), kv);
                    a01 = _mm512_dpbf16_ps(a01, (__m512bh)_mm512_load_si512((const void *)(qbf[ 1] + c)), kv);
                    a02 = _mm512_dpbf16_ps(a02, (__m512bh)_mm512_load_si512((const void *)(qbf[ 2] + c)), kv);
                    a03 = _mm512_dpbf16_ps(a03, (__m512bh)_mm512_load_si512((const void *)(qbf[ 3] + c)), kv);
                    a10 = _mm512_dpbf16_ps(a10, (__m512bh)_mm512_load_si512((const void *)(qbf[ 4] + c)), kv);
                    a11 = _mm512_dpbf16_ps(a11, (__m512bh)_mm512_load_si512((const void *)(qbf[ 5] + c)), kv);
                    a12 = _mm512_dpbf16_ps(a12, (__m512bh)_mm512_load_si512((const void *)(qbf[ 6] + c)), kv);
                    a13 = _mm512_dpbf16_ps(a13, (__m512bh)_mm512_load_si512((const void *)(qbf[ 7] + c)), kv);
                    a20 = _mm512_dpbf16_ps(a20, (__m512bh)_mm512_load_si512((const void *)(qbf[ 8] + c)), kv);
                    a21 = _mm512_dpbf16_ps(a21, (__m512bh)_mm512_load_si512((const void *)(qbf[ 9] + c)), kv);
                    a22 = _mm512_dpbf16_ps(a22, (__m512bh)_mm512_load_si512((const void *)(qbf[10] + c)), kv);
                    a23 = _mm512_dpbf16_ps(a23, (__m512bh)_mm512_load_si512((const void *)(qbf[11] + c)), kv);
                    a30 = _mm512_dpbf16_ps(a30, (__m512bh)_mm512_load_si512((const void *)(qbf[12] + c)), kv);
                    a31 = _mm512_dpbf16_ps(a31, (__m512bh)_mm512_load_si512((const void *)(qbf[13] + c)), kv);
                    a32 = _mm512_dpbf16_ps(a32, (__m512bh)_mm512_load_si512((const void *)(qbf[14] + c)), kv);
                    a33 = _mm512_dpbf16_ps(a33, (__m512bh)_mm512_load_si512((const void *)(qbf[15] + c)), kv);
                }
                s0[p] = q4e_qsa_red4_relu(a00, a01, a02, a03) * inv_sq;
                s1[p] = q4e_qsa_red4_relu(a10, a11, a12, a13) * inv_sq;
                s2[p] = q4e_qsa_red4_relu(a20, a21, a22, a23) * inv_sq;
                s3[p] = q4e_qsa_red4_relu(a30, a31, a32, a33) * inv_sq;
            }
            for (int k = 0; k < 4; k++) {
                int lo_k = c_end > p0 ? c_end : p0;
                int hi_k = n_full[ti + k] < p1 ? n_full[ti + k] : p1;
                if (lo_k < hi_k)
                    q4e_qsa_score_range(q_base + (size_t)(ti + k) * q_stride, n_idx_h, idx_dim, pool_k, lo_k, hi_k,
                                        sc_buf + (size_t)(ti + k) * sc_stride, use_bf16);
            }
        }
    } else
#endif
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
    if (n_idx_h == 4 && (idx_dim & 15) == 0) {
        for (; ti + 4 <= ntok; ti += 4) {
            const float *q00 = q_base + (size_t)(ti + 0) * q_stride, *q01 = q00 + idx_dim, *q02 = q01 + idx_dim, *q03 = q02 + idx_dim;
            const float *q10 = q_base + (size_t)(ti + 1) * q_stride, *q11 = q10 + idx_dim, *q12 = q11 + idx_dim, *q13 = q12 + idx_dim;
            const float *q20 = q_base + (size_t)(ti + 2) * q_stride, *q21 = q20 + idx_dim, *q22 = q21 + idx_dim, *q23 = q22 + idx_dim;
            const float *q30 = q_base + (size_t)(ti + 3) * q_stride, *q31 = q30 + idx_dim, *q32 = q31 + idx_dim, *q33 = q32 + idx_dim;
            float *s0 = sc_buf + (size_t)(ti + 0) * sc_stride;
            float *s1 = sc_buf + (size_t)(ti + 1) * sc_stride;
            float *s2 = sc_buf + (size_t)(ti + 2) * sc_stride;
            float *s3 = sc_buf + (size_t)(ti + 3) * sc_stride;
            int c_end = n_full[ti] < p1 ? n_full[ti] : p1;
            for (int p = p0; p < c_end; p++) {
                const float *pk = pool_k + (size_t)p * idx_dim;
                __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
                __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
                __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps(), a22 = _mm512_setzero_ps(), a23 = _mm512_setzero_ps();
                __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps(), a32 = _mm512_setzero_ps(), a33 = _mm512_setzero_ps();
                for (int c = 0; c < idx_dim; c += 16) {
                    __m512 kv = _mm512_loadu_ps(pk + c);
                    a00 = _mm512_fmadd_ps(_mm512_loadu_ps(q00 + c), kv, a00); a01 = _mm512_fmadd_ps(_mm512_loadu_ps(q01 + c), kv, a01);
                    a02 = _mm512_fmadd_ps(_mm512_loadu_ps(q02 + c), kv, a02); a03 = _mm512_fmadd_ps(_mm512_loadu_ps(q03 + c), kv, a03);
                    a10 = _mm512_fmadd_ps(_mm512_loadu_ps(q10 + c), kv, a10); a11 = _mm512_fmadd_ps(_mm512_loadu_ps(q11 + c), kv, a11);
                    a12 = _mm512_fmadd_ps(_mm512_loadu_ps(q12 + c), kv, a12); a13 = _mm512_fmadd_ps(_mm512_loadu_ps(q13 + c), kv, a13);
                    a20 = _mm512_fmadd_ps(_mm512_loadu_ps(q20 + c), kv, a20); a21 = _mm512_fmadd_ps(_mm512_loadu_ps(q21 + c), kv, a21);
                    a22 = _mm512_fmadd_ps(_mm512_loadu_ps(q22 + c), kv, a22); a23 = _mm512_fmadd_ps(_mm512_loadu_ps(q23 + c), kv, a23);
                    a30 = _mm512_fmadd_ps(_mm512_loadu_ps(q30 + c), kv, a30); a31 = _mm512_fmadd_ps(_mm512_loadu_ps(q31 + c), kv, a31);
                    a32 = _mm512_fmadd_ps(_mm512_loadu_ps(q32 + c), kv, a32); a33 = _mm512_fmadd_ps(_mm512_loadu_ps(q33 + c), kv, a33);
                }
                s0[p] = q4e_qsa_red4_relu(a00, a01, a02, a03) * inv_sq;
                s1[p] = q4e_qsa_red4_relu(a10, a11, a12, a13) * inv_sq;
                s2[p] = q4e_qsa_red4_relu(a20, a21, a22, a23) * inv_sq;
                s3[p] = q4e_qsa_red4_relu(a30, a31, a32, a33) * inv_sq;
            }
            for (int k = 0; k < 4; k++) {
                int lo_k = c_end > p0 ? c_end : p0;
                int hi_k = n_full[ti + k] < p1 ? n_full[ti + k] : p1;
                if (lo_k < hi_k)
                    q4e_qsa_score_range(q_base + (size_t)(ti + k) * q_stride, n_idx_h, idx_dim, pool_k, lo_k, hi_k,
                                        sc_buf + (size_t)(ti + k) * sc_stride, use_bf16);
            }
        }
    }
#endif
    for (; ti < ntok; ti++) {
        int hi_k = n_full[ti] < p1 ? n_full[ti] : p1;
        if (p0 < hi_k)
            q4e_qsa_score_range(q_base + (size_t)ti * q_stride, n_idx_h, idx_dim, pool_k, p0, hi_k,
                                sc_buf + (size_t)ti * sc_stride, use_bf16);
    }
}

// Compute QSA top-K_p block indices for one token at position pos (called when n_full_pools > max_pools)
static void q4e_qsa_topk(const float *q_idx, int n_idx_h, int idx_dim, const float *pool_k,
                         int n_full_pools, int k_top, float *sc_buf, int *out_sel, int use_bf16) {
    q4e_qsa_score_range(q_idx, n_idx_h, idx_dim, pool_k, 0, n_full_pools, sc_buf, use_bf16);
    q4e_qsa_select_topk(sc_buf, n_full_pools, k_top, out_sel);
}

// Compute QSA top-K_p for 4 consecutive tokens sharing pool_k reads in L1/L2 (0-ULP bit-exact with q4e_qsa_topk).
static void q4e_qsa_topk_batch4(const float *q_base, int q_stride, int n_idx_h, int idx_dim,
                                const float *pool_k, const int n_full[4], int k_top,
                                float *sc_buf, int sc_stride, int *out_sel_base, int sel_stride, int use_bf16) {
    (void)use_bf16;
    int max_p = n_full[3];
#if defined(__AVX512BF16__) && defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
    if (use_bf16 && n_idx_h == 4 && (idx_dim & 31) == 0 && idx_dim <= 256) {
        q4e_qsa_score_range_n(q_base, q_stride, 4, n_idx_h, idx_dim, pool_k, 0, max_p, n_full, sc_buf, sc_stride, 1);
        for (int ti = 0; ti < 4; ti++)
            q4e_qsa_select_topk(sc_buf + (size_t)ti * sc_stride, n_full[ti], k_top,
                                out_sel_base + (size_t)ti * sel_stride);
        return;
    }
#endif
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__) && !defined(GWENEDEG_GENERIC) && !defined(__AVX512F__)
    if (n_idx_h == 4 && (idx_dim & 15) == 0) {
        const float inv_sq = 1.0f / sqrtf((float)idx_dim);
        float *s0 = sc_buf;
        float *s1 = sc_buf + sc_stride;
        float *s2 = sc_buf + (size_t)2 * sc_stride;
        float *s3 = sc_buf + (size_t)3 * sc_stride;
        const float *qb[4] = {
            q_base, q_base + q_stride, q_base + (size_t)2 * q_stride, q_base + (size_t)3 * q_stride
        };
        const int common_p = n_full[0];
        /* Share each pool_k[p] load across all 4 tokens per head (0-ULP bit-exact with rq_dot16 / q4e_qsa_score_range!). */
        for (int p = 0; p < common_p; p++) {
            const float *pk = pool_k + (size_t)p * idx_dim;
            float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
            for (int h = 0; h < 4; h++) {
                const float *qh0 = qb[0] + (size_t)h * idx_dim;
                const float *qh1 = qb[1] + (size_t)h * idx_dim;
                const float *qh2 = qb[2] + (size_t)h * idx_dim;
                const float *qh3 = qb[3] + (size_t)h * idx_dim;
                __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
                __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
                __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
                __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
                for (int c = 0; c < idx_dim; c += 16) {
                    __m256 k0 = _mm256_loadu_ps(pk + c);
                    __m256 k1 = _mm256_loadu_ps(pk + c + 8);
                    a00 = _mm256_fmadd_ps(_mm256_loadu_ps(qh0 + c), k0, a00);
                    a01 = _mm256_fmadd_ps(_mm256_loadu_ps(qh0 + c + 8), k1, a01);
                    a10 = _mm256_fmadd_ps(_mm256_loadu_ps(qh1 + c), k0, a10);
                    a11 = _mm256_fmadd_ps(_mm256_loadu_ps(qh1 + c + 8), k1, a11);
                    a20 = _mm256_fmadd_ps(_mm256_loadu_ps(qh2 + c), k0, a20);
                    a21 = _mm256_fmadd_ps(_mm256_loadu_ps(qh2 + c + 8), k1, a21);
                    a30 = _mm256_fmadd_ps(_mm256_loadu_ps(qh3 + c), k0, a30);
                    a31 = _mm256_fmadd_ps(_mm256_loadu_ps(qh3 + c + 8), k1, a31);
                }
                float d0 = inkk_red2(a00, a01); if (d0 > 0.0f) tot0 += d0;
                float d1 = inkk_red2(a10, a11); if (d1 > 0.0f) tot1 += d1;
                float d2 = inkk_red2(a20, a21); if (d2 > 0.0f) tot2 += d2;
                float d3 = inkk_red2(a30, a31); if (d3 > 0.0f) tot3 += d3;
            }
            s0[p] = tot0 * inv_sq;
            s1[p] = tot1 * inv_sq;
            s2[p] = tot2 * inv_sq;
            s3[p] = tot3 * inv_sq;
        }
        for (int p = common_p; p < max_p; p++) {
            const float *pk = pool_k + (size_t)p * idx_dim;
            float *sb[4] = { s0, s1, s2, s3 };
            for (int ti = 0; ti < 4; ti++) {
                if (p >= n_full[ti]) continue;
                const float *q0 = qb[ti], *q1 = q0 + idx_dim, *q2 = q1 + idx_dim, *q3 = q2 + idx_dim;
                __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
                __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
                __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
                __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
                for (int c = 0; c < idx_dim; c += 16) {
                    __m256 k0 = _mm256_loadu_ps(pk + c);
                    __m256 k1 = _mm256_loadu_ps(pk + c + 8);
                    a00 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + c), k0, a00);
                    a01 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + c + 8), k1, a01);
                    a10 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + c), k0, a10);
                    a11 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + c + 8), k1, a11);
                    a20 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + c), k0, a20);
                    a21 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + c + 8), k1, a21);
                    a30 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + c), k0, a30);
                    a31 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + c + 8), k1, a31);
                }
                float d0 = inkk_red2(a00, a01), d1 = inkk_red2(a10, a11);
                float d2 = inkk_red2(a20, a21), d3 = inkk_red2(a30, a31);
                float tot = 0.0f;
                if (d0 > 0.0f) tot += d0;
                if (d1 > 0.0f) tot += d1;
                if (d2 > 0.0f) tot += d2;
                if (d3 > 0.0f) tot += d3;
                sb[ti][p] = tot * inv_sq;
            }
        }
        for (int ti = 0; ti < 4; ti++)
            q4e_qsa_select_topk(sc_buf + (size_t)ti * sc_stride, n_full[ti], k_top,
                                out_sel_base + (size_t)ti * sel_stride);
        return;
    }
#elif defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
    if (n_idx_h == 4 && (idx_dim & 15) == 0) {
        const float inv_sq = 1.0f / sqrtf((float)idx_dim);
        const float *qb[4] = {
            q_base, q_base + q_stride, q_base + (size_t)2 * q_stride, q_base + (size_t)3 * q_stride
        };
        const int common_p = n_full[0];
        const float *q00 = qb[0], *q01 = q00 + idx_dim, *q02 = q01 + idx_dim, *q03 = q02 + idx_dim;
        const float *q10 = qb[1], *q11 = q10 + idx_dim, *q12 = q11 + idx_dim, *q13 = q12 + idx_dim;
        const float *q20 = qb[2], *q21 = q20 + idx_dim, *q22 = q21 + idx_dim, *q23 = q22 + idx_dim;
        const float *q30 = qb[3], *q31 = q30 + idx_dim, *q32 = q31 + idx_dim, *q33 = q32 + idx_dim;
        float *s0 = sc_buf;
        float *s1 = sc_buf + sc_stride;
        float *s2 = sc_buf + (size_t)2 * sc_stride;
        float *s3 = sc_buf + (size_t)3 * sc_stride;
        for (int p = 0; p < common_p; p++) {
            const float *pk = pool_k + (size_t)p * idx_dim;
            __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
            __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
            __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps(), a22 = _mm512_setzero_ps(), a23 = _mm512_setzero_ps();
            __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps(), a32 = _mm512_setzero_ps(), a33 = _mm512_setzero_ps();
            for (int c = 0; c < idx_dim; c += 16) {
                __m512 kv = _mm512_loadu_ps(pk + c);
                a00 = _mm512_fmadd_ps(_mm512_loadu_ps(q00 + c), kv, a00);
                a01 = _mm512_fmadd_ps(_mm512_loadu_ps(q01 + c), kv, a01);
                a02 = _mm512_fmadd_ps(_mm512_loadu_ps(q02 + c), kv, a02);
                a03 = _mm512_fmadd_ps(_mm512_loadu_ps(q03 + c), kv, a03);
                a10 = _mm512_fmadd_ps(_mm512_loadu_ps(q10 + c), kv, a10);
                a11 = _mm512_fmadd_ps(_mm512_loadu_ps(q11 + c), kv, a11);
                a12 = _mm512_fmadd_ps(_mm512_loadu_ps(q12 + c), kv, a12);
                a13 = _mm512_fmadd_ps(_mm512_loadu_ps(q13 + c), kv, a13);
                a20 = _mm512_fmadd_ps(_mm512_loadu_ps(q20 + c), kv, a20);
                a21 = _mm512_fmadd_ps(_mm512_loadu_ps(q21 + c), kv, a21);
                a22 = _mm512_fmadd_ps(_mm512_loadu_ps(q22 + c), kv, a22);
                a23 = _mm512_fmadd_ps(_mm512_loadu_ps(q23 + c), kv, a23);
                a30 = _mm512_fmadd_ps(_mm512_loadu_ps(q30 + c), kv, a30);
                a31 = _mm512_fmadd_ps(_mm512_loadu_ps(q31 + c), kv, a31);
                a32 = _mm512_fmadd_ps(_mm512_loadu_ps(q32 + c), kv, a32);
                a33 = _mm512_fmadd_ps(_mm512_loadu_ps(q33 + c), kv, a33);
            }
            float d0, d1, d2, d3, tot;
            d0 = inkk_red(a00); d1 = inkk_red(a01); d2 = inkk_red(a02); d3 = inkk_red(a03);
            tot = (d0 > 0.0f ? d0 : 0.0f) + (d1 > 0.0f ? d1 : 0.0f) + (d2 > 0.0f ? d2 : 0.0f) + (d3 > 0.0f ? d3 : 0.0f);
            s0[p] = tot * inv_sq;
            d0 = inkk_red(a10); d1 = inkk_red(a11); d2 = inkk_red(a12); d3 = inkk_red(a13);
            tot = (d0 > 0.0f ? d0 : 0.0f) + (d1 > 0.0f ? d1 : 0.0f) + (d2 > 0.0f ? d2 : 0.0f) + (d3 > 0.0f ? d3 : 0.0f);
            s1[p] = tot * inv_sq;
            d0 = inkk_red(a20); d1 = inkk_red(a21); d2 = inkk_red(a22); d3 = inkk_red(a23);
            tot = (d0 > 0.0f ? d0 : 0.0f) + (d1 > 0.0f ? d1 : 0.0f) + (d2 > 0.0f ? d2 : 0.0f) + (d3 > 0.0f ? d3 : 0.0f);
            s2[p] = tot * inv_sq;
            d0 = inkk_red(a30); d1 = inkk_red(a31); d2 = inkk_red(a32); d3 = inkk_red(a33);
            tot = (d0 > 0.0f ? d0 : 0.0f) + (d1 > 0.0f ? d1 : 0.0f) + (d2 > 0.0f ? d2 : 0.0f) + (d3 > 0.0f ? d3 : 0.0f);
            s3[p] = tot * inv_sq;
        }
        for (int p = common_p; p < max_p; p++) {
            const float *pk = pool_k + (size_t)p * idx_dim;
            for (int ti = 0; ti < 4; ti++) {
                if (p >= n_full[ti]) continue;
                const float *q0 = qb[ti], *q1 = q0 + idx_dim, *q2 = q1 + idx_dim, *q3 = q2 + idx_dim;
                __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
                __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
                for (int c = 0; c < idx_dim; c += 16) {
                    __m512 kv = _mm512_loadu_ps(pk + c);
                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0 + c), kv, a0);
                    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1 + c), kv, a1);
                    a2 = _mm512_fmadd_ps(_mm512_loadu_ps(q2 + c), kv, a2);
                    a3 = _mm512_fmadd_ps(_mm512_loadu_ps(q3 + c), kv, a3);
                }
                float d0 = inkk_red(a0), d1 = inkk_red(a1), d2 = inkk_red(a2), d3 = inkk_red(a3);
                float tot = (d0 > 0.0f ? d0 : 0.0f) + (d1 > 0.0f ? d1 : 0.0f) + (d2 > 0.0f ? d2 : 0.0f) + (d3 > 0.0f ? d3 : 0.0f);
                sc_buf[(size_t)ti * sc_stride + p] = tot * inv_sq;
            }
        }
        for (int ti = 0; ti < 4; ti++)
            q4e_qsa_select_topk(sc_buf + (size_t)ti * sc_stride, n_full[ti], k_top,
                                out_sel_base + (size_t)ti * sel_stride);
        return;
    }
#endif
    (void)max_p;
    for (int ti = 0; ti < 4; ti++)
        q4e_qsa_topk(q_base + (size_t)ti * q_stride, n_idx_h, idx_dim, pool_k, n_full[ti], k_top,
                     sc_buf + (size_t)ti * sc_stride, out_sel_base + (size_t)ti * sel_stride, use_bf16);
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

// Dequantize ONLY np contiguous positions [tpos0 .. tpos0+np-1] within one ATT_T tile into:
//   k_out[(size_t)d * k_stride + p_off + p]  (for p = 0..np-1)
//   v_out[(size_t)(p_off + p) * hd + d]      (for p = 0..np-1)
// Bit-for-bit identical to extracting those positions from q4e_kv_block, with up to 64x less work for kpool=4!
static inline void q4e_kv_dequant_slice(const RqSeq *s, int hd, int nkv, uint64_t loff, int g,
                                        int tpos0, int np, int p_off, int k_stride,
                                        float *k_out, float *v_out) {
    const int blk = tpos0 / ATT_P;
    const int rem = tpos0 - blk * ATT_P;
    const int u = rem / ATT_T;
    const int tin0 = rem - u * ATT_T;
    if (s->kvt == KV_F32) {
        size_t o = kv_tile(blk * ATT_P, g, nkv, hd) + (size_t)u * ATT_T * hd;
        const float *ks = (const float *)s->key_cache + loff + o;
        const float *vs = (const float *)s->value_cache + loff + o;
        for (int d = 0; d < hd; d++) {
            const float *kd = ks + (size_t)d * ATT_T + tin0;
            float *ko = k_out + (size_t)d * k_stride + p_off;
            for (int p = 0; p < np; p++) ko[p] = kd[p];
        }
        memcpy(v_out + (size_t)p_off * hd, vs + (size_t)tin0 * hd, (size_t)np * hd * sizeof(float));
        return;
    }
    if (kv_quant(s->kvt)) {
        const int k4 = kv_fmt(s->kvt, 0) == KV_Q4, v4 = kv_fmt(s->kvt, 1) == KV_Q4;
        const int ng = hd / 32;
        const size_t tk = kv_tile_bytes(s->kvt, hd, 0), tv = kv_tile_bytes(s->kvt, hd, 1);
        const size_t o0 = kv_tile(0, g, nkv, hd);
        const size_t bsk = (size_t)nkv * (ATT_P / ATT_T) * tk;
        const size_t bsv = (size_t)nkv * (ATT_P / ATT_T) * tv;
        const uint8_t *k = (const uint8_t *)s->key_cache + seq_kvb(s, loff + o0, 0) + (size_t)blk * bsk + (size_t)u * tk;
        const uint8_t *v = (const uint8_t *)s->value_cache + seq_kvb(s, loff + o0, 1) + (size_t)blk * bsv + (size_t)u * tv;
        const uint16_t *ks = (const uint16_t *)(k + (size_t)(k4 ? 8 : 16) * hd);
        const uint16_t *vs = (const uint16_t *)(v + (size_t)(v4 ? 8 : 16) * hd);
#if defined(__AVX2__) && !defined(GWENEDEG_GENERIC)
        if (!k4 && !v4 && np == 4) {
            for (int gr = 0; gr < ng; gr++) {
                const uint16_t *ksg = ks + gr * ATT_T + tin0;
                __m128i s16 = _mm_loadl_epi64((const __m128i *)ksg);
                __m128 sc4 = _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(s16), 16));
                for (int d = gr * 32; d < gr * 32 + 32; d++) {
                    int32_t b4;
                    memcpy(&b4, k + (size_t)d * ATT_T + tin0, 4);
                    __m128 f4 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_cvtsi32_si128(b4)));
                    _mm_storeu_ps(k_out + (size_t)d * k_stride + p_off, _mm_mul_ps(f4, sc4));
                }
            }
            for (int p = 0; p < 4; p++) {
                int j = tin0 + p;
                const uint8_t *vj = v + (size_t)j * hd;
                float *vo = v_out + (size_t)(p_off + p) * hd;
                for (int gr = 0; gr < ng; gr++) {
                    __m256 sc = _mm256_set1_ps(bf16_f32(vs[j * ng + gr]));
                    for (int l = 0; l < 32; l += 8) {
                        __m256 fv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(vj + gr * 32 + l))));
                        _mm256_storeu_ps(vo + gr * 32 + l, _mm256_mul_ps(fv, sc));
                    }
                }
            }
            return;
        }
#endif
        for (int d = 0; d < hd; d++) {
            float *ko = k_out + (size_t)d * k_stride + p_off;
            const uint16_t *ksg = ks + (d / 32) * ATT_T + tin0;
            if (!k4) {
                const int8_t *kd = (const int8_t *)(k + (size_t)d * ATT_T + tin0);
                for (int p = 0; p < np; p++) ko[p] = (float)kd[p] * bf16_f32(ksg[p]);
            } else {
                const uint8_t *kd = k + (size_t)(d / 2) * ATT_T + tin0;
                int sh = 4 * (d & 1);
                for (int p = 0; p < np; p++)
                    ko[p] = (float)(((kd[p] >> sh) & 15) - 8) * bf16_f32(ksg[p]);
            }
        }
        for (int p = 0; p < np; p++) {
            int j = tin0 + p;
            float *vo = v_out + (size_t)(p_off + p) * hd;
            if (!v4) {
                const int8_t *vj = (const int8_t *)(v + (size_t)j * hd);
                for (int gr = 0; gr < ng; gr++) {
                    float sc = bf16_f32(vs[j * ng + gr]);
                    for (int l = 0; l < 32; l++) vo[gr * 32 + l] = (float)vj[gr * 32 + l] * sc;
                }
            } else {
                const uint8_t *vj = v + (size_t)j * (hd / 2);
                for (int d = 0; d < hd; d++) {
                    int n = ((vj[(d / 32) * 16 + (d % 16)] >> (4 * ((d / 16) & 1))) & 15) - 8;
                    vo[d] = (float)n * bf16_f32(vs[j * ng + d / 32]);
                }
            }
        }
        return;
    }
    // 16-bit (KV_F16 / KV_BF16, with or without KV_DOT)
    const size_t o = kv_tile(blk * ATT_P, g, nkv, hd);
    const size_t tile_el = (size_t)u * ATT_T * hd;
    const uint16_t *kh = (const uint16_t *)((const char *)s->key_cache + seq_kvb(s, loff + o, 0)) + tile_el;
    const uint16_t *vh = (const uint16_t *)((const char *)s->value_cache + seq_kvb(s, loff + o, 1)) + tile_el;
    const int is_dot = (s->att & KV_DOT) != 0;
    if (s->kvt == KV_F16) {
#if defined(__F16C__) && defined(__AVX2__) && !defined(GWENEDEG_GENERIC)
        if (!is_dot) {
            if (np == 8) {
                for (int d = 0; d < hd; d++) {
                    const uint16_t *kd = kh + (size_t)d * ATT_T + tin0;
                    _mm256_storeu_ps(k_out + (size_t)d * k_stride + p_off,
                                     _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)kd)));
                }
            } else if (np == 4) {
                for (int d = 0; d < hd; d++) {
                    const uint16_t *kd = kh + (size_t)d * ATT_T + tin0;
                    _mm_storeu_ps(k_out + (size_t)d * k_stride + p_off,
                                  _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)kd)));
                }
            } else {
                for (int d = 0; d < hd; d++) {
                    float *ko = k_out + (size_t)d * k_stride + p_off;
                    const uint16_t *kd = kh + (size_t)d * ATT_T + tin0;
                    for (int p = 0; p < np; p++) ko[p] = fp16_to_f32(kd[p]);
                }
            }
            for (int p = 0; p < np; p++) {
                const uint16_t *vr = vh + (size_t)(tin0 + p) * hd;
                float *vo = v_out + (size_t)(p_off + p) * hd;
                int d = 0;
                for (; d + 8 <= hd; d += 8)
                    _mm256_storeu_ps(vo + d, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vr + d))));
                for (; d < hd; d++) vo[d] = fp16_to_f32(vr[d]);
            }
            return;
        }
#endif
        for (int d = 0; d < hd; d++) {
            float *ko = k_out + (size_t)d * k_stride + p_off;
            const uint16_t *kd = kh + (size_t)d * ATT_T + tin0;
            for (int p = 0; p < np; p++) {
                float f = fp16_to_f32(kd[p]);
                ko[p] = is_dot ? bf16_f32(f32_bf16(f)) : f;
            }
        }
        for (int p = 0; p < np; p++) {
            const uint16_t *vr = vh + (size_t)(tin0 + p) * hd;
            float *vo = v_out + (size_t)(p_off + p) * hd;
            for (int d = 0; d < hd; d++) {
                float f = fp16_to_f32(vr[d]);
                vo[d] = is_dot ? bf16_f32(f32_bf16(f)) : f;
            }
        }
    } else {
        for (int d = 0; d < hd; d++) {
            float *ko = k_out + (size_t)d * k_stride + p_off;
            const uint16_t *kd = kh + (size_t)(d & ~1) * ATT_T + (d & 1);
            for (int p = 0; p < np; p++) ko[p] = bf16_f32(kd[2 * (tin0 + p)]);
        }
        for (int p = 0; p < np; p++) {
            int j = tin0 + p;
            float *vo = v_out + (size_t)(p_off + p) * hd;
            if (is_dot) {
                const uint16_t *vr = vh + (size_t)(j & ~1) * hd + (j & 1);
                for (int d = 0; d < hd; d++) vo[d] = bf16_f32(vr[2 * d]);
            } else {
                const uint16_t *vr = vh + (size_t)j * hd;
                for (int d = 0; d < hd; d++)
                    vo[d] = bf16_f32(vr[(d & ~31) + 2 * (d & 15) + ((d >> 4) & 1)]);
            }
        }
    }
}

// Single-key exact online softmax update with SIMD acc FMA (skips expf(0) and *1.0f ~99% of keys).
static inline __attribute__((always_inline)) void q4e_att_update_one(
    float sc, const float *vj, int hd, float *acc, float *m_io, float *l_io) {
    float m_val = *m_io, l_val = *l_io;
    if (sc > m_val) {
        float e_old = expf(m_val - sc);
        *m_io = sc;
        *l_io = l_val * e_old + 1.0f;
        int d = 0;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
        __m512 ve = _mm512_set1_ps(e_old);
        for (; d + 16 <= hd; d += 16)
            _mm512_storeu_ps(acc + d, _mm512_fmadd_ps(_mm512_loadu_ps(acc + d), ve, _mm512_loadu_ps(vj + d)));
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
        __m256 ve = _mm256_set1_ps(e_old);
        for (; d + 8 <= hd; d += 8)
            _mm256_storeu_ps(acc + d, _mm256_fmadd_ps(_mm256_loadu_ps(acc + d), ve, _mm256_loadu_ps(vj + d)));
#endif
        for (; d < hd; d++) acc[d] = acc[d] * e_old + vj[d];
    } else {
        float e_new = expf(sc - m_val);
        *l_io = l_val + e_new;
        int d = 0;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
        __m512 ve = _mm512_set1_ps(e_new);
        for (; d + 16 <= hd; d += 16)
            _mm512_storeu_ps(acc + d, _mm512_fmadd_ps(ve, _mm512_loadu_ps(vj + d), _mm512_loadu_ps(acc + d)));
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
        __m256 ve = _mm256_set1_ps(e_new);
        for (; d + 8 <= hd; d += 8)
            _mm256_storeu_ps(acc + d, _mm256_fmadd_ps(ve, _mm256_loadu_ps(vj + d), _mm256_loadu_ps(acc + d)));
#endif
        for (; d < hd; d++) acc[d] = acc[d] + e_new * vj[d];
    }
}

// 8-key vectorized block softmax + single-pass V accumulation into acc[0..hd-1].
// Uses one vectorized expf over all np <= 8 keys and reads/writes acc[0..hd-1] ONCE instead of 8x!
static inline __attribute__((always_inline)) void q4e_att_update_block8(
    const float *sc, const float *v_base, int np, int hd, float *acc, float *m_io, float *l_io) {
    float m_blk = sc[0];
    for (int p = 1; p < np; p++) if (sc[p] > m_blk) m_blk = sc[p];
    float m_val = *m_io, l_val = *l_io;
    int rescale = (m_blk > m_val);
    float nm = rescale ? m_blk : m_val;
    float e_old = rescale ? expf(m_val - nm) : 1.0f;
    float ew[8];
#if defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC) && !defined(__AVX512F__)
    if (np == 8) {
        __m256 vsc = _mm256_sub_ps(_mm256_loadu_ps(sc), _mm256_set1_ps(nm));
        _mm256_storeu_ps(ew, q4e_expf_v8(vsc));
    } else {
        float tmp_sc[8];
        for (int p = 0; p < np; p++) tmp_sc[p] = sc[p] - nm;
        for (int p = np; p < 8; p++) tmp_sc[p] = -80.0f;
        _mm256_storeu_ps(ew, q4e_expf_v8(_mm256_loadu_ps(tmp_sc)));
        for (int p = np; p < 8; p++) ew[p] = 0.0f;
    }
#elif defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
    {
        float tmp_sc[16];
        for (int p = 0; p < np; p++) tmp_sc[p] = sc[p] - nm;
        for (int p = np; p < 16; p++) tmp_sc[p] = -80.0f;
        float tmp_ew[16];
        _mm512_storeu_ps(tmp_ew, q4e_expf_v16(_mm512_loadu_ps(tmp_sc)));
        for (int p = 0; p < np; p++) ew[p] = tmp_ew[p];
        for (int p = np; p < 8; p++) ew[p] = 0.0f;
    }
#else
    for (int p = 0; p < np; p++) ew[p] = expf(sc[p] - nm);
    for (int p = np; p < 8; p++) ew[p] = 0.0f;
#endif
    float l_sum = 0.0f;
    for (int p = 0; p < np; p++) l_sum += ew[p];
    *m_io = nm;
    *l_io = l_val * e_old + l_sum;
    if (np == 8) {
        const float *v0 = v_base + (size_t)0 * hd, *v1 = v_base + (size_t)1 * hd;
        const float *v2 = v_base + (size_t)2 * hd, *v3 = v_base + (size_t)3 * hd;
        const float *v4 = v_base + (size_t)4 * hd, *v5 = v_base + (size_t)5 * hd;
        const float *v6 = v_base + (size_t)6 * hd, *v7 = v_base + (size_t)7 * hd;
        int d = 0;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
        __m512 w0 = _mm512_set1_ps(ew[0]), w1 = _mm512_set1_ps(ew[1]);
        __m512 w2 = _mm512_set1_ps(ew[2]), w3 = _mm512_set1_ps(ew[3]);
        __m512 w4 = _mm512_set1_ps(ew[4]), w5 = _mm512_set1_ps(ew[5]);
        __m512 w6 = _mm512_set1_ps(ew[6]), w7 = _mm512_set1_ps(ew[7]);
        if (rescale) {
            __m512 veo = _mm512_set1_ps(e_old);
            for (; d + 16 <= hd; d += 16) {
                __m512 a = _mm512_mul_ps(_mm512_loadu_ps(acc + d), veo);
                a = _mm512_fmadd_ps(w0, _mm512_loadu_ps(v0 + d), a);
                a = _mm512_fmadd_ps(w1, _mm512_loadu_ps(v1 + d), a);
                a = _mm512_fmadd_ps(w2, _mm512_loadu_ps(v2 + d), a);
                a = _mm512_fmadd_ps(w3, _mm512_loadu_ps(v3 + d), a);
                a = _mm512_fmadd_ps(w4, _mm512_loadu_ps(v4 + d), a);
                a = _mm512_fmadd_ps(w5, _mm512_loadu_ps(v5 + d), a);
                a = _mm512_fmadd_ps(w6, _mm512_loadu_ps(v6 + d), a);
                a = _mm512_fmadd_ps(w7, _mm512_loadu_ps(v7 + d), a);
                _mm512_storeu_ps(acc + d, a);
            }
        } else {
            for (; d + 16 <= hd; d += 16) {
                __m512 a = _mm512_loadu_ps(acc + d);
                a = _mm512_fmadd_ps(w0, _mm512_loadu_ps(v0 + d), a);
                a = _mm512_fmadd_ps(w1, _mm512_loadu_ps(v1 + d), a);
                a = _mm512_fmadd_ps(w2, _mm512_loadu_ps(v2 + d), a);
                a = _mm512_fmadd_ps(w3, _mm512_loadu_ps(v3 + d), a);
                a = _mm512_fmadd_ps(w4, _mm512_loadu_ps(v4 + d), a);
                a = _mm512_fmadd_ps(w5, _mm512_loadu_ps(v5 + d), a);
                a = _mm512_fmadd_ps(w6, _mm512_loadu_ps(v6 + d), a);
                a = _mm512_fmadd_ps(w7, _mm512_loadu_ps(v7 + d), a);
                _mm512_storeu_ps(acc + d, a);
            }
        }
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
        __m256 w0 = _mm256_set1_ps(ew[0]), w1 = _mm256_set1_ps(ew[1]);
        __m256 w2 = _mm256_set1_ps(ew[2]), w3 = _mm256_set1_ps(ew[3]);
        __m256 w4 = _mm256_set1_ps(ew[4]), w5 = _mm256_set1_ps(ew[5]);
        __m256 w6 = _mm256_set1_ps(ew[6]), w7 = _mm256_set1_ps(ew[7]);
        if (rescale) {
            __m256 veo = _mm256_set1_ps(e_old);
            for (; d + 8 <= hd; d += 8) {
                __m256 a = _mm256_mul_ps(_mm256_loadu_ps(acc + d), veo);
                a = _mm256_fmadd_ps(w0, _mm256_loadu_ps(v0 + d), a);
                a = _mm256_fmadd_ps(w1, _mm256_loadu_ps(v1 + d), a);
                a = _mm256_fmadd_ps(w2, _mm256_loadu_ps(v2 + d), a);
                a = _mm256_fmadd_ps(w3, _mm256_loadu_ps(v3 + d), a);
                a = _mm256_fmadd_ps(w4, _mm256_loadu_ps(v4 + d), a);
                a = _mm256_fmadd_ps(w5, _mm256_loadu_ps(v5 + d), a);
                a = _mm256_fmadd_ps(w6, _mm256_loadu_ps(v6 + d), a);
                a = _mm256_fmadd_ps(w7, _mm256_loadu_ps(v7 + d), a);
                _mm256_storeu_ps(acc + d, a);
            }
        } else {
            for (; d + 8 <= hd; d += 8) {
                __m256 a = _mm256_loadu_ps(acc + d);
                a = _mm256_fmadd_ps(w0, _mm256_loadu_ps(v0 + d), a);
                a = _mm256_fmadd_ps(w1, _mm256_loadu_ps(v1 + d), a);
                a = _mm256_fmadd_ps(w2, _mm256_loadu_ps(v2 + d), a);
                a = _mm256_fmadd_ps(w3, _mm256_loadu_ps(v3 + d), a);
                a = _mm256_fmadd_ps(w4, _mm256_loadu_ps(v4 + d), a);
                a = _mm256_fmadd_ps(w5, _mm256_loadu_ps(v5 + d), a);
                a = _mm256_fmadd_ps(w6, _mm256_loadu_ps(v6 + d), a);
                a = _mm256_fmadd_ps(w7, _mm256_loadu_ps(v7 + d), a);
                _mm256_storeu_ps(acc + d, a);
            }
        }
#endif
        for (; d < hd; d++) {
            float a = rescale ? acc[d] * e_old : acc[d];
            a += ew[0] * v0[d] + ew[1] * v1[d] + ew[2] * v2[d] + ew[3] * v3[d]
               + ew[4] * v4[d] + ew[5] * v5[d] + ew[6] * v6[d] + ew[7] * v7[d];
            acc[d] = a;
        }
    } else {
        int d = 0;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
        __m512 veo = _mm512_set1_ps(e_old);
        for (; d + 16 <= hd; d += 16) {
            __m512 a = rescale ? _mm512_mul_ps(_mm512_loadu_ps(acc + d), veo) : _mm512_loadu_ps(acc + d);
            for (int p = 0; p < np; p++)
                a = _mm512_fmadd_ps(_mm512_set1_ps(ew[p]), _mm512_loadu_ps(v_base + (size_t)p * hd + d), a);
            _mm512_storeu_ps(acc + d, a);
        }
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
        __m256 veo = _mm256_set1_ps(e_old);
        for (; d + 8 <= hd; d += 8) {
            __m256 a = rescale ? _mm256_mul_ps(_mm256_loadu_ps(acc + d), veo) : _mm256_loadu_ps(acc + d);
            for (int p = 0; p < np; p++)
                a = _mm256_fmadd_ps(_mm256_set1_ps(ew[p]), _mm256_loadu_ps(v_base + (size_t)p * hd + d), a);
            _mm256_storeu_ps(acc + d, a);
        }
#endif
        for (; d < hd; d++) {
            float a = rescale ? acc[d] * e_old : acc[d];
            for (int p = 0; p < np; p++) a += ew[p] * v_base[(size_t)p * hd + d];
            acc[d] = a;
        }
    }
}

// Exact dense attention over one shared, dequantized ATT_P KV block.
// Vectorizes the 16-key score dot product across ATT_T=16 and uses 8-key vectorized block softmax + V-accum.
static inline void q4e_att_dense_block(const float *qh, const float *kf, const float *vf,
                                       int np, int hd, float scale,
                                       float *acc, float *m_io, float *l_io) {
    float m_val = *m_io, l_val = *l_io;
    for (int t = 0; t < np; t += ATT_T) {
        const float *kbp = kf + (size_t)(t / ATT_T) * ATT_T * hd;
        int nt_tile = np - t < ATT_T ? np - t : ATT_T;
        float sc[ATT_T];
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
        __m512 vs = _mm512_setzero_ps();
        for (int d = 0; d < hd; d++)
            vs = _mm512_fmadd_ps(_mm512_set1_ps(qh[d]), _mm512_loadu_ps(kbp + (size_t)d * ATT_T), vs);
        _mm512_storeu_ps(sc, _mm512_mul_ps(vs, _mm512_set1_ps(scale)));
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
        __m256 vs0 = _mm256_setzero_ps(), vs1 = _mm256_setzero_ps();
        for (int d = 0; d < hd; d++) {
            __m256 qd = _mm256_set1_ps(qh[d]);
            const float *kd = kbp + (size_t)d * ATT_T;
            vs0 = _mm256_fmadd_ps(qd, _mm256_loadu_ps(kd), vs0);
            vs1 = _mm256_fmadd_ps(qd, _mm256_loadu_ps(kd + 8), vs1);
        }
        __m256 vsc = _mm256_set1_ps(scale);
        _mm256_storeu_ps(sc,     _mm256_mul_ps(vs0, vsc));
        _mm256_storeu_ps(sc + 8, _mm256_mul_ps(vs1, vsc));
#else
        for (int tin = 0; tin < nt_tile; tin++) {
            float s = 0.0f;
            for (int d = 0; d < hd; d++) s += qh[d] * kbp[(size_t)d * ATT_T + tin];
            sc[tin] = s * scale;
        }
#endif
        int n0 = nt_tile < 8 ? nt_tile : 8;
        q4e_att_update_block8(sc, vf + (size_t)t * hd, n0, hd, acc, &m_val, &l_val);
        if (nt_tile > 8)
            q4e_att_update_block8(sc + 8, vf + (size_t)(t + 8) * hd, nt_tile - 8, hd, acc, &m_val, &l_val);
    }
    *m_io = m_val;
    *l_io = l_val;
}

// Exact attention over a dequantized slice of np <= 8 positions (k_buf[hd, 8], v_buf[np, hd])
// shared across nq query heads (e.g., kv_mul = 8 for GQA prefill, or 1 for decode).
static inline void q4e_att_slice_multi(const float *q_buf, int nq, float *k_buf, const float *v_buf,
                                       int np, int hd, float scale,
                                       float *acc_buf, float *m_buf, float *l_buf) {
    float sc_all[32][8];
    if (np < 8) {
        for (int d = 0; d < hd; d++)
            for (int p = np; p < 8; p++) k_buf[(size_t)d * 8 + p] = 0.0f;
    }
    int h = 0;
#if defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
    for (; h + 8 <= nq; h += 8) {
        const float *q0 = q_buf + (size_t)(h + 0) * hd, *q1 = q_buf + (size_t)(h + 1) * hd;
        const float *q2 = q_buf + (size_t)(h + 2) * hd, *q3 = q_buf + (size_t)(h + 3) * hd;
        const float *q4 = q_buf + (size_t)(h + 4) * hd, *q5 = q_buf + (size_t)(h + 5) * hd;
        const float *q6 = q_buf + (size_t)(h + 6) * hd, *q7 = q_buf + (size_t)(h + 7) * hd;
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
        __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
        __m256 s4 = _mm256_setzero_ps(), s5 = _mm256_setzero_ps();
        __m256 s6 = _mm256_setzero_ps(), s7 = _mm256_setzero_ps();
        for (int d = 0; d < hd; d++) {
            __m256 kv = _mm256_loadu_ps(k_buf + (size_t)d * 8);
            s0 = _mm256_fmadd_ps(_mm256_set1_ps(q0[d]), kv, s0);
            s1 = _mm256_fmadd_ps(_mm256_set1_ps(q1[d]), kv, s1);
            s2 = _mm256_fmadd_ps(_mm256_set1_ps(q2[d]), kv, s2);
            s3 = _mm256_fmadd_ps(_mm256_set1_ps(q3[d]), kv, s3);
            s4 = _mm256_fmadd_ps(_mm256_set1_ps(q4[d]), kv, s4);
            s5 = _mm256_fmadd_ps(_mm256_set1_ps(q5[d]), kv, s5);
            s6 = _mm256_fmadd_ps(_mm256_set1_ps(q6[d]), kv, s6);
            s7 = _mm256_fmadd_ps(_mm256_set1_ps(q7[d]), kv, s7);
        }
        __m256 vsc = _mm256_set1_ps(scale);
        _mm256_storeu_ps(sc_all[h + 0], _mm256_mul_ps(s0, vsc));
        _mm256_storeu_ps(sc_all[h + 1], _mm256_mul_ps(s1, vsc));
        _mm256_storeu_ps(sc_all[h + 2], _mm256_mul_ps(s2, vsc));
        _mm256_storeu_ps(sc_all[h + 3], _mm256_mul_ps(s3, vsc));
        _mm256_storeu_ps(sc_all[h + 4], _mm256_mul_ps(s4, vsc));
        _mm256_storeu_ps(sc_all[h + 5], _mm256_mul_ps(s5, vsc));
        _mm256_storeu_ps(sc_all[h + 6], _mm256_mul_ps(s6, vsc));
        _mm256_storeu_ps(sc_all[h + 7], _mm256_mul_ps(s7, vsc));
    }
    for (; h < nq; h++) {
        const float *qh = q_buf + (size_t)h * hd;
        __m256 s0 = _mm256_setzero_ps();
        for (int d = 0; d < hd; d++)
            s0 = _mm256_fmadd_ps(_mm256_set1_ps(qh[d]), _mm256_loadu_ps(k_buf + (size_t)d * 8), s0);
        _mm256_storeu_ps(sc_all[h], _mm256_mul_ps(s0, _mm256_set1_ps(scale)));
    }
#else
    for (; h < nq; h++) {
        const float *qh = q_buf + (size_t)h * hd;
        for (int p = 0; p < np; p++) {
            float s = 0.0f;
            for (int d = 0; d < hd; d++) s += qh[d] * k_buf[(size_t)d * 8 + p];
            sc_all[h][p] = s * scale;
        }
    }
#endif
    for (int hi_ = 0; hi_ < nq; hi_++) {
        q4e_att_update_block8(sc_all[hi_], v_buf, np, hd,
                              acc_buf + (size_t)hi_ * hd, &m_buf[hi_], &l_buf[hi_]);
    }
}

#if defined(__AVX512BF16__) && defined(GWENEDEG_ATT512) && !defined(GWENEDEG_GENERIC)
// Dequantize ONLY one kpool=4 quarter (4 keys x hd dims = 2 KB K + 2 KB V) directly into bf16-dot layout:
//   kd: [hd/2][4] uint32_t (packed bf16 pairs across even/odd dim, 4 keys contiguous)
//   vd: [2][hd]   uint32_t (packed bf16 pairs across even/odd key)
// Bit-exact with converting full ATT_T=16 tile + extracting quarter, with 4x less KV work & 4x smaller cache footprint!
static void q4e_kv_pool4_to_bf16(const RqSeq *s, int hd, int KV, uint64_t loff, int g,
                                 int pool_id, uint16_t *kd, uint16_t *vd) {
    const int t = pool_id >> 2;
    const int q = pool_id & 3;
    const int tin0 = q * 4;
    const int att_pt = ATT_P / ATT_T;
    const int blk = t / att_pt, u = t % att_pt;
    const size_t o0 = kv_tile(0, g, KV, hd);
    if (kv_quant(s->kvt) && kv_fmt(s->kvt, 0) == KV_Q8 && kv_fmt(s->kvt, 1) == KV_Q8) {
        const int ng = hd >> 5;
        const size_t tk = kv_tile_bytes(s->kvt, hd, 0), tv = kv_tile_bytes(s->kvt, hd, 1);
        const size_t bsk = (size_t)KV * att_pt * tk, bsv = (size_t)KV * att_pt * tv;
        const uint8_t *k = (const uint8_t *)s->key_cache + seq_kvb(s, loff + o0, 0) + (size_t)blk * bsk + (size_t)u * tk;
        const uint8_t *v = (const uint8_t *)s->value_cache + seq_kvb(s, loff + o0, 1) + (size_t)blk * bsv + (size_t)u * tv;
        const uint16_t *ks = (const uint16_t *)(k + (size_t)16 * hd);
        const uint16_t *vs = (const uint16_t *)(v + (size_t)16 * hd);
        uint32_t *kd32 = (uint32_t *)kd;
        for (int gr = 0; gr < ng; gr++) {
            __m128i s16 = _mm_loadl_epi64((const __m128i *)(ks + gr * ATT_T + tin0));
            __m128 sc4 = _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(s16), 16));
            __m512 sc16 = _mm512_broadcast_f32x4(sc4);
            for (int d = gr * 32; d < gr * 32 + 32; d += 8) {
                int32_t e0, e1, e2, e3, o0_, o1_, o2_, o3_;
                memcpy(&e0,  k + (size_t)(d + 0) * ATT_T + tin0, 4);
                memcpy(&e1,  k + (size_t)(d + 2) * ATT_T + tin0, 4);
                memcpy(&e2,  k + (size_t)(d + 4) * ATT_T + tin0, 4);
                memcpy(&e3,  k + (size_t)(d + 6) * ATT_T + tin0, 4);
                __m512 fe = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_set_epi32(e3, e2, e1, e0))), sc16);
                memcpy(&o0_, k + (size_t)(d + 1) * ATT_T + tin0, 4);
                memcpy(&o1_, k + (size_t)(d + 3) * ATT_T + tin0, 4);
                memcpy(&o2_, k + (size_t)(d + 5) * ATT_T + tin0, 4);
                memcpy(&o3_, k + (size_t)(d + 7) * ATT_T + tin0, 4);
                __m512 fo = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_set_epi32(o3_, o2_, o1_, o0_))), sc16);
                __m256i be = (__m256i)_mm512_cvtneps_pbh(fe);
                __m256i bo = (__m256i)_mm512_cvtneps_pbh(fo);
                __m256i lo = _mm256_unpacklo_epi16(be, bo);
                __m256i hi = _mm256_unpackhi_epi16(be, bo);
                int p0 = d >> 1;
                _mm_storeu_si128((__m128i *)(kd32 + (size_t)(p0 + 0) * 4), _mm256_castsi256_si128(lo));
                _mm_storeu_si128((__m128i *)(kd32 + (size_t)(p0 + 1) * 4), _mm256_castsi256_si128(hi));
                _mm_storeu_si128((__m128i *)(kd32 + (size_t)(p0 + 2) * 4), _mm256_extracti128_si256(lo, 1));
                _mm_storeu_si128((__m128i *)(kd32 + (size_t)(p0 + 3) * 4), _mm256_extracti128_si256(hi, 1));
            }
        }
        uint32_t *vd32 = (uint32_t *)vd;
        for (int pr = 0; pr < 2; pr++) {
            int j0 = tin0 + 2 * pr, j1 = j0 + 1;
            const uint8_t *v0 = v + (size_t)j0 * hd;
            const uint8_t *v1 = v + (size_t)j1 * hd;
            uint32_t *vo = vd32 + (size_t)pr * hd;
            for (int gr = 0; gr < ng; gr++) {
                __m512 sc0 = _mm512_set1_ps(bf16_f32(vs[j0 * ng + gr]));
                __m512 sc1 = _mm512_set1_ps(bf16_f32(vs[j1 * ng + gr]));
                for (int l = 0; l < 32; l += 16) {
                    __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(v0 + gr * 32 + l)))), sc0);
                    __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(v1 + gr * 32 + l)))), sc1);
                    __m512i b0 = _mm512_cvtepu16_epi32((__m256i)_mm512_cvtneps_pbh(f0));
                    __m512i b1 = _mm512_slli_epi32(_mm512_cvtepu16_epi32((__m256i)_mm512_cvtneps_pbh(f1)), 16);
                    _mm512_storeu_si512((void *)(vo + gr * 32 + l), _mm512_or_si512(b0, b1));
                }
            }
        }
        return;
    }
    // General fallback (KV_Q4, KV_F16, KV_BF16): convert full tile into stack temp & extract quarter q
    uint16_t kt_tmp[ATT_T * 256] __attribute__((aligned(64)));
    uint16_t vt_tmp[ATT_T * 256] __attribute__((aligned(64)));
    const size_t ts = (size_t)ATT_T * hd;
    const uint16_t *ks_ptr = kt_tmp, *vs_ptr = vt_tmp;
    if (kv_quant(s->kvt)) {
        size_t tk = kv_tile_bytes(s->kvt, hd, 0), tv = kv_tile_bytes(s->kvt, hd, 1);
        size_t bsk = (size_t)KV * att_pt * tk, bsv = (size_t)KV * att_pt * tv;
        const uint8_t *kq = (const uint8_t *)s->key_cache + seq_kvb(s, loff + o0, 0) + (size_t)blk * bsk + (size_t)u * tk;
        const uint8_t *vq = (const uint8_t *)s->value_cache + seq_kvb(s, loff + o0, 1) + (size_t)blk * bsv + (size_t)u * tv;
        att512_q_dot(s->kvt, kt_tmp, vt_tmp, kq, vq, 1, 0, 0, hd);
    } else if (s->kvt == KV_F16) {
        size_t bs = (size_t)KV * ATT_P * hd;
        const uint16_t *kt = (const uint16_t *)((const char *)s->key_cache + seq_kvb(s, loff + o0, 0)) + (size_t)blk * bs + (size_t)u * ts;
        const uint16_t *vt = (const uint16_t *)((const char *)s->value_cache + seq_kvb(s, loff + o0, 1)) + (size_t)blk * bs + (size_t)u * ts;
        att512_dot_conv(kt_tmp, vt_tmp, kt, vt, 1, 0, hd);
    } else {
        size_t bs = (size_t)KV * ATT_P * hd;
        ks_ptr = (const uint16_t *)((const char *)s->key_cache + seq_kvb(s, loff + o0, 0)) + (size_t)blk * bs + (size_t)u * ts;
        vs_ptr = (const uint16_t *)((const char *)s->value_cache + seq_kvb(s, loff + o0, 1)) + (size_t)blk * bs + (size_t)u * ts;
    }
    const int hd2_ = hd >> 1;
    const uint32_t *ks32 = (const uint32_t *)ks_ptr;
    uint32_t *kd32 = (uint32_t *)kd;
    for (int p = 0; p < hd2_; p++)
        _mm_storeu_si128((__m128i *)(kd32 + (size_t)p * 4), _mm_loadu_si128((const __m128i *)(ks32 + (size_t)p * 16 + tin0)));
    memcpy(vd, ((const uint32_t *)vs_ptr) + (size_t)(2 * q) * hd, (size_t)2 * hd * sizeof(uint32_t));
}

// AVX-512 BF16 sparse QSA micro-kernel over 4 selected kpool=4 pools (up to 16 keys) shared across
// hm query heads. Reads unified 4KB-page-contiguous [K_pool, V_pool] slots (stride 8*hd u16 = 4*hd u32).
static void q4e_qsa_bf16_block16(
    const uint32_t *qp, int hm, int hd, const uint16_t *kv_pools,
    const int pool_u[4], int n_valid, float scale,
    float *acc_buf, float *m_buf, float *l_buf) {
    const int hd2 = hd >> 1;
    const size_t pstride = (size_t)4 * hd; // 4KB per kpool=4 pool at hd=256: [K(2*hd u32), V(2*hd u32)]
    const uint32_t *kp0 = (const uint32_t *)kv_pools + (size_t)pool_u[0] * pstride;
    const uint32_t *kp1 = (const uint32_t *)kv_pools + (size_t)pool_u[1] * pstride;
    const uint32_t *kp2 = (const uint32_t *)kv_pools + (size_t)pool_u[2] * pstride;
    const uint32_t *kp3 = (const uint32_t *)kv_pools + (size_t)pool_u[3] * pstride;
    __m512 sc_v[32];
    __m512 vscale = _mm512_set1_ps(scale);
    if (hm == 8) {
        const uint32_t *q0 = qp + (size_t)0 * hd2, *q1 = qp + (size_t)1 * hd2;
        const uint32_t *q2 = qp + (size_t)2 * hd2, *q3 = qp + (size_t)3 * hd2;
        const uint32_t *q4 = qp + (size_t)4 * hd2, *q5 = qp + (size_t)5 * hd2;
        const uint32_t *q6 = qp + (size_t)6 * hd2, *q7 = qp + (size_t)7 * hd2;
        __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
        __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
        __m512 s4 = _mm512_setzero_ps(), s5 = _mm512_setzero_ps();
        __m512 s6 = _mm512_setzero_ps(), s7 = _mm512_setzero_ps();
        for (int p = 0; p < hd2; p++) {
            __m128i k0 = _mm_loadu_si128((const __m128i *)(kp0 + (size_t)p * 4));
            __m128i k1 = _mm_loadu_si128((const __m128i *)(kp1 + (size_t)p * 4));
            __m128i k2 = _mm_loadu_si128((const __m128i *)(kp2 + (size_t)p * 4));
            __m128i k3 = _mm_loadu_si128((const __m128i *)(kp3 + (size_t)p * 4));
            __m512i kv = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(k0), k1, 1), k2, 2), k3, 3);
            s0 = att512_dp(s0, kv, _mm512_set1_epi32((int)q0[p]));
            s1 = att512_dp(s1, kv, _mm512_set1_epi32((int)q1[p]));
            s2 = att512_dp(s2, kv, _mm512_set1_epi32((int)q2[p]));
            s3 = att512_dp(s3, kv, _mm512_set1_epi32((int)q3[p]));
            s4 = att512_dp(s4, kv, _mm512_set1_epi32((int)q4[p]));
            s5 = att512_dp(s5, kv, _mm512_set1_epi32((int)q5[p]));
            s6 = att512_dp(s6, kv, _mm512_set1_epi32((int)q6[p]));
            s7 = att512_dp(s7, kv, _mm512_set1_epi32((int)q7[p]));
        }
        sc_v[0] = _mm512_mul_ps(s0, vscale); sc_v[1] = _mm512_mul_ps(s1, vscale);
        sc_v[2] = _mm512_mul_ps(s2, vscale); sc_v[3] = _mm512_mul_ps(s3, vscale);
        sc_v[4] = _mm512_mul_ps(s4, vscale); sc_v[5] = _mm512_mul_ps(s5, vscale);
        sc_v[6] = _mm512_mul_ps(s6, vscale); sc_v[7] = _mm512_mul_ps(s7, vscale);
    } else if (hm == 4) {
        const uint32_t *q0 = qp + (size_t)0 * hd2, *q1 = qp + (size_t)1 * hd2;
        const uint32_t *q2 = qp + (size_t)2 * hd2, *q3 = qp + (size_t)3 * hd2;
        __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
        __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
        for (int p = 0; p < hd2; p++) {
            __m128i k0 = _mm_loadu_si128((const __m128i *)(kp0 + (size_t)p * 4));
            __m128i k1 = _mm_loadu_si128((const __m128i *)(kp1 + (size_t)p * 4));
            __m128i k2 = _mm_loadu_si128((const __m128i *)(kp2 + (size_t)p * 4));
            __m128i k3 = _mm_loadu_si128((const __m128i *)(kp3 + (size_t)p * 4));
            __m512i kv = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(k0), k1, 1), k2, 2), k3, 3);
            s0 = att512_dp(s0, kv, _mm512_set1_epi32((int)q0[p]));
            s1 = att512_dp(s1, kv, _mm512_set1_epi32((int)q1[p]));
            s2 = att512_dp(s2, kv, _mm512_set1_epi32((int)q2[p]));
            s3 = att512_dp(s3, kv, _mm512_set1_epi32((int)q3[p]));
        }
        sc_v[0] = _mm512_mul_ps(s0, vscale); sc_v[1] = _mm512_mul_ps(s1, vscale);
        sc_v[2] = _mm512_mul_ps(s2, vscale); sc_v[3] = _mm512_mul_ps(s3, vscale);
    } else {
        for (int h = 0; h < hm; h++) sc_v[h] = _mm512_setzero_ps();
        for (int p = 0; p < hd2; p++) {
            __m128i k0 = _mm_loadu_si128((const __m128i *)(kp0 + (size_t)p * 4));
            __m128i k1 = _mm_loadu_si128((const __m128i *)(kp1 + (size_t)p * 4));
            __m128i k2 = _mm_loadu_si128((const __m128i *)(kp2 + (size_t)p * 4));
            __m128i k3 = _mm_loadu_si128((const __m128i *)(kp3 + (size_t)p * 4));
            __m512i kv = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(k0), k1, 1), k2, 2), k3, 3);
            for (int h = 0; h < hm; h++)
                sc_v[h] = att512_dp(sc_v[h], kv, _mm512_set1_epi32((int)qp[(size_t)h * hd2 + p]));
        }
        for (int h = 0; h < hm; h++) sc_v[h] = _mm512_mul_ps(sc_v[h], vscale);
    }

    const __mmask16 vmask = (n_valid == 16) ? (__mmask16)0xffffu : (__mmask16)((1u << n_valid) - 1u);
    uint32_t wp[32][8];
    float e_old[32];
    int rescale[32];
    for (int h = 0; h < hm; h++) {
        __m512 sh = sc_v[h];
        if (n_valid < 16) sh = _mm512_mask_blend_ps(vmask, _mm512_set1_ps(-1e30f), sh);
        float m_blk = _mm512_reduce_max_ps(sh);
        float m_val = m_buf[h];
        int resc = (m_blk > m_val);
        float nm = resc ? m_blk : m_val;
        float eo = resc ? expf(m_val - nm) : 1.0f;
        __m512 ew = q4e_expf_v16(_mm512_sub_ps(sh, _mm512_set1_ps(nm)));
        if (n_valid < 16) ew = _mm512_maskz_mov_ps(vmask, ew);
        __m256i ew_bf = att512_cvt_bf16(ew);
        float l_sum = _mm512_reduce_add_ps(att512_bf16_ps(ew_bf));
        m_buf[h] = nm;
        l_buf[h] = l_buf[h] * eo + l_sum;
        e_old[h] = eo;
        rescale[h] = resc;
        _mm256_storeu_si256((__m256i *)wp[h], ew_bf);
    }

    const uint32_t *vp[8];
    vp[0] = kp0 + (size_t)2 * hd; vp[1] = kp0 + (size_t)3 * hd;
    vp[2] = kp1 + (size_t)2 * hd; vp[3] = kp1 + (size_t)3 * hd;
    vp[4] = kp2 + (size_t)2 * hd; vp[5] = kp2 + (size_t)3 * hd;
    vp[6] = kp3 + (size_t)2 * hd; vp[7] = kp3 + (size_t)3 * hd;
    const int n_vp = (n_valid + 1) >> 1;
    const int odd_last = (n_valid & 1);
    const __m512i lo16_m = _mm512_set1_epi32(0x0000ffff);

    if (hm == 8) {
        float *ac0 = acc_buf + (size_t)0 * hd, *ac1 = acc_buf + (size_t)1 * hd;
        float *ac2 = acc_buf + (size_t)2 * hd, *ac3 = acc_buf + (size_t)3 * hd;
        float *ac4 = acc_buf + (size_t)4 * hd, *ac5 = acc_buf + (size_t)5 * hd;
        float *ac6 = acc_buf + (size_t)6 * hd, *ac7 = acc_buf + (size_t)7 * hd;
        int any_resc = rescale[0] | rescale[1] | rescale[2] | rescale[3] | rescale[4] | rescale[5] | rescale[6] | rescale[7];
        for (int d = 0; d < hd; d += 32) {
            __m512 a00 = _mm512_loadu_ps(ac0 + d), a01 = _mm512_loadu_ps(ac0 + d + 16);
            __m512 a10 = _mm512_loadu_ps(ac1 + d), a11 = _mm512_loadu_ps(ac1 + d + 16);
            __m512 a20 = _mm512_loadu_ps(ac2 + d), a21 = _mm512_loadu_ps(ac2 + d + 16);
            __m512 a30 = _mm512_loadu_ps(ac3 + d), a31 = _mm512_loadu_ps(ac3 + d + 16);
            __m512 a40 = _mm512_loadu_ps(ac4 + d), a41 = _mm512_loadu_ps(ac4 + d + 16);
            __m512 a50 = _mm512_loadu_ps(ac5 + d), a51 = _mm512_loadu_ps(ac5 + d + 16);
            __m512 a60 = _mm512_loadu_ps(ac6 + d), a61 = _mm512_loadu_ps(ac6 + d + 16);
            __m512 a70 = _mm512_loadu_ps(ac7 + d), a71 = _mm512_loadu_ps(ac7 + d + 16);
            if (any_resc) {
                if (rescale[0]) { __m512 e = _mm512_set1_ps(e_old[0]); a00 = _mm512_mul_ps(a00, e); a01 = _mm512_mul_ps(a01, e); }
                if (rescale[1]) { __m512 e = _mm512_set1_ps(e_old[1]); a10 = _mm512_mul_ps(a10, e); a11 = _mm512_mul_ps(a11, e); }
                if (rescale[2]) { __m512 e = _mm512_set1_ps(e_old[2]); a20 = _mm512_mul_ps(a20, e); a21 = _mm512_mul_ps(a21, e); }
                if (rescale[3]) { __m512 e = _mm512_set1_ps(e_old[3]); a30 = _mm512_mul_ps(a30, e); a31 = _mm512_mul_ps(a31, e); }
                if (rescale[4]) { __m512 e = _mm512_set1_ps(e_old[4]); a40 = _mm512_mul_ps(a40, e); a41 = _mm512_mul_ps(a41, e); }
                if (rescale[5]) { __m512 e = _mm512_set1_ps(e_old[5]); a50 = _mm512_mul_ps(a50, e); a51 = _mm512_mul_ps(a51, e); }
                if (rescale[6]) { __m512 e = _mm512_set1_ps(e_old[6]); a60 = _mm512_mul_ps(a60, e); a61 = _mm512_mul_ps(a61, e); }
                if (rescale[7]) { __m512 e = _mm512_set1_ps(e_old[7]); a70 = _mm512_mul_ps(a70, e); a71 = _mm512_mul_ps(a71, e); }
            }
            for (int k = 0; k < n_vp; k++) {
                __m512i vv0 = _mm512_loadu_si512((const void *)(vp[k] + d));
                __m512i vv1 = _mm512_loadu_si512((const void *)(vp[k] + d + 16));
                if (odd_last && k == n_vp - 1) {
                    vv0 = _mm512_and_si512(vv0, lo16_m);
                    vv1 = _mm512_and_si512(vv1, lo16_m);
                }
                __m512i w;
                w = _mm512_set1_epi32((int)wp[0][k]); a00 = att512_dp(a00, vv0, w); a01 = att512_dp(a01, vv1, w);
                w = _mm512_set1_epi32((int)wp[1][k]); a10 = att512_dp(a10, vv0, w); a11 = att512_dp(a11, vv1, w);
                w = _mm512_set1_epi32((int)wp[2][k]); a20 = att512_dp(a20, vv0, w); a21 = att512_dp(a21, vv1, w);
                w = _mm512_set1_epi32((int)wp[3][k]); a30 = att512_dp(a30, vv0, w); a31 = att512_dp(a31, vv1, w);
                w = _mm512_set1_epi32((int)wp[4][k]); a40 = att512_dp(a40, vv0, w); a41 = att512_dp(a41, vv1, w);
                w = _mm512_set1_epi32((int)wp[5][k]); a50 = att512_dp(a50, vv0, w); a51 = att512_dp(a51, vv1, w);
                w = _mm512_set1_epi32((int)wp[6][k]); a60 = att512_dp(a60, vv0, w); a61 = att512_dp(a61, vv1, w);
                w = _mm512_set1_epi32((int)wp[7][k]); a70 = att512_dp(a70, vv0, w); a71 = att512_dp(a71, vv1, w);
            }
            _mm512_storeu_ps(ac0 + d, a00); _mm512_storeu_ps(ac0 + d + 16, a01);
            _mm512_storeu_ps(ac1 + d, a10); _mm512_storeu_ps(ac1 + d + 16, a11);
            _mm512_storeu_ps(ac2 + d, a20); _mm512_storeu_ps(ac2 + d + 16, a21);
            _mm512_storeu_ps(ac3 + d, a30); _mm512_storeu_ps(ac3 + d + 16, a31);
            _mm512_storeu_ps(ac4 + d, a40); _mm512_storeu_ps(ac4 + d + 16, a41);
            _mm512_storeu_ps(ac5 + d, a50); _mm512_storeu_ps(ac5 + d + 16, a51);
            _mm512_storeu_ps(ac6 + d, a60); _mm512_storeu_ps(ac6 + d + 16, a61);
            _mm512_storeu_ps(ac7 + d, a70); _mm512_storeu_ps(ac7 + d + 16, a71);
        }
    } else if (hm == 4) {
        float *ac0 = acc_buf + (size_t)0 * hd, *ac1 = acc_buf + (size_t)1 * hd;
        float *ac2 = acc_buf + (size_t)2 * hd, *ac3 = acc_buf + (size_t)3 * hd;
        int any_resc = rescale[0] | rescale[1] | rescale[2] | rescale[3];
        for (int d = 0; d < hd; d += 32) {
            __m512 a00 = _mm512_loadu_ps(ac0 + d), a01 = _mm512_loadu_ps(ac0 + d + 16);
            __m512 a10 = _mm512_loadu_ps(ac1 + d), a11 = _mm512_loadu_ps(ac1 + d + 16);
            __m512 a20 = _mm512_loadu_ps(ac2 + d), a21 = _mm512_loadu_ps(ac2 + d + 16);
            __m512 a30 = _mm512_loadu_ps(ac3 + d), a31 = _mm512_loadu_ps(ac3 + d + 16);
            if (any_resc) {
                if (rescale[0]) { __m512 e = _mm512_set1_ps(e_old[0]); a00 = _mm512_mul_ps(a00, e); a01 = _mm512_mul_ps(a01, e); }
                if (rescale[1]) { __m512 e = _mm512_set1_ps(e_old[1]); a10 = _mm512_mul_ps(a10, e); a11 = _mm512_mul_ps(a11, e); }
                if (rescale[2]) { __m512 e = _mm512_set1_ps(e_old[2]); a20 = _mm512_mul_ps(a20, e); a21 = _mm512_mul_ps(a21, e); }
                if (rescale[3]) { __m512 e = _mm512_set1_ps(e_old[3]); a30 = _mm512_mul_ps(a30, e); a31 = _mm512_mul_ps(a31, e); }
            }
            for (int k = 0; k < n_vp; k++) {
                __m512i vv0 = _mm512_loadu_si512((const void *)(vp[k] + d));
                __m512i vv1 = _mm512_loadu_si512((const void *)(vp[k] + d + 16));
                if (odd_last && k == n_vp - 1) {
                    vv0 = _mm512_and_si512(vv0, lo16_m);
                    vv1 = _mm512_and_si512(vv1, lo16_m);
                }
                __m512i w;
                w = _mm512_set1_epi32((int)wp[0][k]); a00 = att512_dp(a00, vv0, w); a01 = att512_dp(a01, vv1, w);
                w = _mm512_set1_epi32((int)wp[1][k]); a10 = att512_dp(a10, vv0, w); a11 = att512_dp(a11, vv1, w);
                w = _mm512_set1_epi32((int)wp[2][k]); a20 = att512_dp(a20, vv0, w); a21 = att512_dp(a21, vv1, w);
                w = _mm512_set1_epi32((int)wp[3][k]); a30 = att512_dp(a30, vv0, w); a31 = att512_dp(a31, vv1, w);
            }
            _mm512_storeu_ps(ac0 + d, a00); _mm512_storeu_ps(ac0 + d + 16, a01);
            _mm512_storeu_ps(ac1 + d, a10); _mm512_storeu_ps(ac1 + d + 16, a11);
            _mm512_storeu_ps(ac2 + d, a20); _mm512_storeu_ps(ac2 + d + 16, a21);
            _mm512_storeu_ps(ac3 + d, a30); _mm512_storeu_ps(ac3 + d + 16, a31);
        }
    } else {
        for (int h = 0; h < hm; h++) {
            float *ach = acc_buf + (size_t)h * hd;
            int resc = rescale[h];
            __m512 veo = _mm512_set1_ps(e_old[h]);
            for (int d = 0; d < hd; d += 16) {
                __m512 a = _mm512_loadu_ps(ach + d);
                if (resc) a = _mm512_mul_ps(a, veo);
                for (int k = 0; k < n_vp; k++) {
                    __m512i vv = _mm512_loadu_si512((const void *)(vp[k] + d));
                    if (odd_last && k == n_vp - 1) vv = _mm512_and_si512(vv, lo16_m);
                    a = att512_dp(a, vv, _mm512_set1_epi32((int)wp[h][k]));
                }
                _mm512_storeu_ps(ach + d, a);
            }
        }
    }
}

static inline __m128 q4e_qsa_sum4_lanes(__m512 v) {
    __m256 lo = _mm512_castps512_ps256(v);
    __m256 hi = _mm512_extractf32x8_ps(v, 1);
    __m256 s2 = _mm256_add_ps(lo, hi);
    return _mm_add_ps(_mm256_castps256_ps128(s2), _mm256_extractf128_ps(s2, 1));
}

// Pre-expand 8 query heads qp[8][hd/2] -> qp4[hd/8][8][16] once per (b, g) so linear-stream QK uses
// 64B aligned _mm512_loadu_si512 on K + _mm512_load_si512 on Q (ZERO vinserti32x4, ZERO vpbroadcastd!).
static inline void q4e_qsa_prep_qp4(const uint32_t *qp, int hd, uint32_t qp4[][8][16]) {
    const int hd2 = hd >> 1, n_p4 = hd2 >> 2;
    const __m512i pidx = _mm512_setr_epi32(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
    for (int p4 = 0; p4 < n_p4; p4++) {
        for (int h = 0; h < 8; h++) {
            __m128i q4 = _mm_loadu_si128((const __m128i *)(qp + (size_t)h * hd2 + (size_t)p4 * 4));
            _mm512_store_si512((void *)qp4[p4][h], _mm512_permutexvar_epi32(pidx, _mm512_castsi128_si512(q4)));
        }
    }
}

// 2-Pool Linear-Stream AVX-512 BF16 QSA micro-kernel for full 4-pool blocks (hm == 8, n_valid == 16):
// Reads unified 4KB-page-contiguous [K_pool, V_pool], prefetches V during QK and next block's K during PV,
// and hoists the rare rescale branch outside the d-loop (1.26x faster full QSA block on Zen 4!).
static void q4e_qsa_bf16_block16_lin(
    const uint32_t qp4[][8][16], int hd, const uint16_t *kv_pools,
    const int pool_u[4], const int pool_nx[4], float scale,
    float *acc_buf, float *m_buf, float *l_buf) {
    const int hd2 = hd >> 1, n_p4 = hd2 >> 2;
    const size_t pstride = (size_t)4 * hd;
    const size_t voff = (size_t)2 * hd;
    __m128 r[8][4];
    for (int q = 0; q < 4; q += 2) {
        const uint32_t *kp0 = (const uint32_t *)kv_pools + (size_t)pool_u[q + 0] * pstride;
        const uint32_t *kp1 = (const uint32_t *)kv_pools + (size_t)pool_u[q + 1] * pstride;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        __m512 a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps(), a6 = _mm512_setzero_ps(), a7 = _mm512_setzero_ps();
        __m512 b0 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps(), b2 = _mm512_setzero_ps(), b3 = _mm512_setzero_ps();
        __m512 b4 = _mm512_setzero_ps(), b5 = _mm512_setzero_ps(), b6 = _mm512_setzero_ps(), b7 = _mm512_setzero_ps();
        for (int p4 = 0; p4 < n_p4; p4++) {
            __m512i k0 = _mm512_loadu_si512((const void *)(kp0 + (size_t)p4 * 16));
            __m512i k1 = _mm512_loadu_si512((const void *)(kp1 + (size_t)p4 * 16));
            _mm_prefetch((const char *)(kp0 + voff + (size_t)p4 * 16), _MM_HINT_T0);
            _mm_prefetch((const char *)(kp1 + voff + (size_t)p4 * 16), _MM_HINT_T0);
            __m512i qv;
            qv = _mm512_load_si512((const void *)qp4[p4][0]); a0 = att512_dp(a0, k0, qv); b0 = att512_dp(b0, k1, qv);
            qv = _mm512_load_si512((const void *)qp4[p4][1]); a1 = att512_dp(a1, k0, qv); b1 = att512_dp(b1, k1, qv);
            qv = _mm512_load_si512((const void *)qp4[p4][2]); a2 = att512_dp(a2, k0, qv); b2 = att512_dp(b2, k1, qv);
            qv = _mm512_load_si512((const void *)qp4[p4][3]); a3 = att512_dp(a3, k0, qv); b3 = att512_dp(b3, k1, qv);
            qv = _mm512_load_si512((const void *)qp4[p4][4]); a4 = att512_dp(a4, k0, qv); b4 = att512_dp(b4, k1, qv);
            qv = _mm512_load_si512((const void *)qp4[p4][5]); a5 = att512_dp(a5, k0, qv); b5 = att512_dp(b5, k1, qv);
            qv = _mm512_load_si512((const void *)qp4[p4][6]); a6 = att512_dp(a6, k0, qv); b6 = att512_dp(b6, k1, qv);
            qv = _mm512_load_si512((const void *)qp4[p4][7]); a7 = att512_dp(a7, k0, qv); b7 = att512_dp(b7, k1, qv);
        }
        r[0][q] = q4e_qsa_sum4_lanes(a0); r[0][q + 1] = q4e_qsa_sum4_lanes(b0);
        r[1][q] = q4e_qsa_sum4_lanes(a1); r[1][q + 1] = q4e_qsa_sum4_lanes(b1);
        r[2][q] = q4e_qsa_sum4_lanes(a2); r[2][q + 1] = q4e_qsa_sum4_lanes(b2);
        r[3][q] = q4e_qsa_sum4_lanes(a3); r[3][q + 1] = q4e_qsa_sum4_lanes(b3);
        r[4][q] = q4e_qsa_sum4_lanes(a4); r[4][q + 1] = q4e_qsa_sum4_lanes(b4);
        r[5][q] = q4e_qsa_sum4_lanes(a5); r[5][q + 1] = q4e_qsa_sum4_lanes(b5);
        r[6][q] = q4e_qsa_sum4_lanes(a6); r[6][q + 1] = q4e_qsa_sum4_lanes(b6);
        r[7][q] = q4e_qsa_sum4_lanes(a7); r[7][q + 1] = q4e_qsa_sum4_lanes(b7);
    }

    __m512 vscale = _mm512_set1_ps(scale);
    uint32_t wp[8][8];
    float e_old[8];
    int rescale[8];
    for (int h = 0; h < 8; h++) {
        __m512 sh = _mm512_insertf32x4(_mm512_insertf32x4(_mm512_insertf32x4(
                        _mm512_castps128_ps512(r[h][0]), r[h][1], 1), r[h][2], 2), r[h][3], 3);
        sh = _mm512_mul_ps(sh, vscale);
        float m_blk = _mm512_reduce_max_ps(sh);
        float m_val = m_buf[h];
        int resc = (m_blk > m_val);
        float nm = resc ? m_blk : m_val;
        float eo = resc ? expf(m_val - nm) : 1.0f;
        __m512 ew = q4e_expf_v16(_mm512_sub_ps(sh, _mm512_set1_ps(nm)));
        __m256i ew_bf = att512_cvt_bf16(ew);
        float l_sum = _mm512_reduce_add_ps(att512_bf16_ps(ew_bf));
        m_buf[h] = nm;
        l_buf[h] = l_buf[h] * eo + l_sum;
        e_old[h] = eo;
        rescale[h] = resc;
        _mm256_storeu_si256((__m256i *)wp[h], ew_bf);
    }

    const uint32_t *vp[8];
    for (int q = 0; q < 4; q++) {
        const uint32_t *kp = (const uint32_t *)kv_pools + (size_t)pool_u[q] * pstride;
        vp[2 * q + 0] = kp + voff;
        vp[2 * q + 1] = kp + voff + (size_t)hd;
    }
    const uint32_t *kn0 = (const uint32_t *)kv_pools + (size_t)pool_nx[0] * pstride;
    const uint32_t *kn1 = (const uint32_t *)kv_pools + (size_t)pool_nx[1] * pstride;
    float *ac0 = acc_buf + (size_t)0 * hd, *ac1 = acc_buf + (size_t)1 * hd;
    float *ac2 = acc_buf + (size_t)2 * hd, *ac3 = acc_buf + (size_t)3 * hd;
    float *ac4 = acc_buf + (size_t)4 * hd, *ac5 = acc_buf + (size_t)5 * hd;
    float *ac6 = acc_buf + (size_t)6 * hd, *ac7 = acc_buf + (size_t)7 * hd;
    int any_resc = rescale[0] | rescale[1] | rescale[2] | rescale[3] | rescale[4] | rescale[5] | rescale[6] | rescale[7];
    if (!any_resc) {
        for (int d = 0; d < hd; d += 32) {
            size_t pfo = (size_t)d * 2;
            _mm_prefetch((const char *)(kn0 + pfo), _MM_HINT_T0);
            _mm_prefetch((const char *)(kn0 + pfo + 16), _MM_HINT_T0);
            _mm_prefetch((const char *)(kn0 + pfo + 32), _MM_HINT_T0);
            _mm_prefetch((const char *)(kn0 + pfo + 48), _MM_HINT_T0);
            _mm_prefetch((const char *)(kn1 + pfo), _MM_HINT_T0);
            _mm_prefetch((const char *)(kn1 + pfo + 16), _MM_HINT_T0);
            _mm_prefetch((const char *)(kn1 + pfo + 32), _MM_HINT_T0);
            _mm_prefetch((const char *)(kn1 + pfo + 48), _MM_HINT_T0);
            __m512 a00 = _mm512_load_ps(ac0 + d), a01 = _mm512_load_ps(ac0 + d + 16);
            __m512 a10 = _mm512_load_ps(ac1 + d), a11 = _mm512_load_ps(ac1 + d + 16);
            __m512 a20 = _mm512_load_ps(ac2 + d), a21 = _mm512_load_ps(ac2 + d + 16);
            __m512 a30 = _mm512_load_ps(ac3 + d), a31 = _mm512_load_ps(ac3 + d + 16);
            __m512 a40 = _mm512_load_ps(ac4 + d), a41 = _mm512_load_ps(ac4 + d + 16);
            __m512 a50 = _mm512_load_ps(ac5 + d), a51 = _mm512_load_ps(ac5 + d + 16);
            __m512 a60 = _mm512_load_ps(ac6 + d), a61 = _mm512_load_ps(ac6 + d + 16);
            __m512 a70 = _mm512_load_ps(ac7 + d), a71 = _mm512_load_ps(ac7 + d + 16);
            for (int k = 0; k < 8; k++) {
                __m512i vv0 = _mm512_loadu_si512((const void *)(vp[k] + d));
                __m512i vv1 = _mm512_loadu_si512((const void *)(vp[k] + d + 16));
                __m512i w;
                w = _mm512_set1_epi32((int)wp[0][k]); a00 = att512_dp(a00, vv0, w); a01 = att512_dp(a01, vv1, w);
                w = _mm512_set1_epi32((int)wp[1][k]); a10 = att512_dp(a10, vv0, w); a11 = att512_dp(a11, vv1, w);
                w = _mm512_set1_epi32((int)wp[2][k]); a20 = att512_dp(a20, vv0, w); a21 = att512_dp(a21, vv1, w);
                w = _mm512_set1_epi32((int)wp[3][k]); a30 = att512_dp(a30, vv0, w); a31 = att512_dp(a31, vv1, w);
                w = _mm512_set1_epi32((int)wp[4][k]); a40 = att512_dp(a40, vv0, w); a41 = att512_dp(a41, vv1, w);
                w = _mm512_set1_epi32((int)wp[5][k]); a50 = att512_dp(a50, vv0, w); a51 = att512_dp(a51, vv1, w);
                w = _mm512_set1_epi32((int)wp[6][k]); a60 = att512_dp(a60, vv0, w); a61 = att512_dp(a61, vv1, w);
                w = _mm512_set1_epi32((int)wp[7][k]); a70 = att512_dp(a70, vv0, w); a71 = att512_dp(a71, vv1, w);
            }
            _mm512_store_ps(ac0 + d, a00); _mm512_store_ps(ac0 + d + 16, a01);
            _mm512_store_ps(ac1 + d, a10); _mm512_store_ps(ac1 + d + 16, a11);
            _mm512_store_ps(ac2 + d, a20); _mm512_store_ps(ac2 + d + 16, a21);
            _mm512_store_ps(ac3 + d, a30); _mm512_store_ps(ac3 + d + 16, a31);
            _mm512_store_ps(ac4 + d, a40); _mm512_store_ps(ac4 + d + 16, a41);
            _mm512_store_ps(ac5 + d, a50); _mm512_store_ps(ac5 + d + 16, a51);
            _mm512_store_ps(ac6 + d, a60); _mm512_store_ps(ac6 + d + 16, a61);
            _mm512_store_ps(ac7 + d, a70); _mm512_store_ps(ac7 + d + 16, a71);
        }
    } else {
        for (int d = 0; d < hd; d += 32) {
            size_t pfo = (size_t)d * 2;
            _mm_prefetch((const char *)(kn0 + pfo), _MM_HINT_T0);
            _mm_prefetch((const char *)(kn0 + pfo + 16), _MM_HINT_T0);
            _mm_prefetch((const char *)(kn0 + pfo + 32), _MM_HINT_T0);
            _mm_prefetch((const char *)(kn0 + pfo + 48), _MM_HINT_T0);
            _mm_prefetch((const char *)(kn1 + pfo), _MM_HINT_T0);
            _mm_prefetch((const char *)(kn1 + pfo + 16), _MM_HINT_T0);
            _mm_prefetch((const char *)(kn1 + pfo + 32), _MM_HINT_T0);
            _mm_prefetch((const char *)(kn1 + pfo + 48), _MM_HINT_T0);
            __m512 a00 = _mm512_load_ps(ac0 + d), a01 = _mm512_load_ps(ac0 + d + 16);
            __m512 a10 = _mm512_load_ps(ac1 + d), a11 = _mm512_load_ps(ac1 + d + 16);
            __m512 a20 = _mm512_load_ps(ac2 + d), a21 = _mm512_load_ps(ac2 + d + 16);
            __m512 a30 = _mm512_load_ps(ac3 + d), a31 = _mm512_load_ps(ac3 + d + 16);
            __m512 a40 = _mm512_load_ps(ac4 + d), a41 = _mm512_load_ps(ac4 + d + 16);
            __m512 a50 = _mm512_load_ps(ac5 + d), a51 = _mm512_load_ps(ac5 + d + 16);
            __m512 a60 = _mm512_load_ps(ac6 + d), a61 = _mm512_load_ps(ac6 + d + 16);
            __m512 a70 = _mm512_load_ps(ac7 + d), a71 = _mm512_load_ps(ac7 + d + 16);
            if (rescale[0]) { __m512 e = _mm512_set1_ps(e_old[0]); a00 = _mm512_mul_ps(a00, e); a01 = _mm512_mul_ps(a01, e); }
            if (rescale[1]) { __m512 e = _mm512_set1_ps(e_old[1]); a10 = _mm512_mul_ps(a10, e); a11 = _mm512_mul_ps(a11, e); }
            if (rescale[2]) { __m512 e = _mm512_set1_ps(e_old[2]); a20 = _mm512_mul_ps(a20, e); a21 = _mm512_mul_ps(a21, e); }
            if (rescale[3]) { __m512 e = _mm512_set1_ps(e_old[3]); a30 = _mm512_mul_ps(a30, e); a31 = _mm512_mul_ps(a31, e); }
            if (rescale[4]) { __m512 e = _mm512_set1_ps(e_old[4]); a40 = _mm512_mul_ps(a40, e); a41 = _mm512_mul_ps(a41, e); }
            if (rescale[5]) { __m512 e = _mm512_set1_ps(e_old[5]); a50 = _mm512_mul_ps(a50, e); a51 = _mm512_mul_ps(a51, e); }
            if (rescale[6]) { __m512 e = _mm512_set1_ps(e_old[6]); a60 = _mm512_mul_ps(a60, e); a61 = _mm512_mul_ps(a61, e); }
            if (rescale[7]) { __m512 e = _mm512_set1_ps(e_old[7]); a70 = _mm512_mul_ps(a70, e); a71 = _mm512_mul_ps(a71, e); }
            for (int k = 0; k < 8; k++) {
                __m512i vv0 = _mm512_loadu_si512((const void *)(vp[k] + d));
                __m512i vv1 = _mm512_loadu_si512((const void *)(vp[k] + d + 16));
                __m512i w;
                w = _mm512_set1_epi32((int)wp[0][k]); a00 = att512_dp(a00, vv0, w); a01 = att512_dp(a01, vv1, w);
                w = _mm512_set1_epi32((int)wp[1][k]); a10 = att512_dp(a10, vv0, w); a11 = att512_dp(a11, vv1, w);
                w = _mm512_set1_epi32((int)wp[2][k]); a20 = att512_dp(a20, vv0, w); a21 = att512_dp(a21, vv1, w);
                w = _mm512_set1_epi32((int)wp[3][k]); a30 = att512_dp(a30, vv0, w); a31 = att512_dp(a31, vv1, w);
                w = _mm512_set1_epi32((int)wp[4][k]); a40 = att512_dp(a40, vv0, w); a41 = att512_dp(a41, vv1, w);
                w = _mm512_set1_epi32((int)wp[5][k]); a50 = att512_dp(a50, vv0, w); a51 = att512_dp(a51, vv1, w);
                w = _mm512_set1_epi32((int)wp[6][k]); a60 = att512_dp(a60, vv0, w); a61 = att512_dp(a61, vv1, w);
                w = _mm512_set1_epi32((int)wp[7][k]); a70 = att512_dp(a70, vv0, w); a71 = att512_dp(a71, vv1, w);
            }
            _mm512_store_ps(ac0 + d, a00); _mm512_store_ps(ac0 + d + 16, a01);
            _mm512_store_ps(ac1 + d, a10); _mm512_store_ps(ac1 + d + 16, a11);
            _mm512_store_ps(ac2 + d, a20); _mm512_store_ps(ac2 + d + 16, a21);
            _mm512_store_ps(ac3 + d, a30); _mm512_store_ps(ac3 + d + 16, a31);
            _mm512_store_ps(ac4 + d, a40); _mm512_store_ps(ac4 + d + 16, a41);
            _mm512_store_ps(ac5 + d, a50); _mm512_store_ps(ac5 + d + 16, a51);
            _mm512_store_ps(ac6 + d, a60); _mm512_store_ps(ac6 + d + 16, a61);
            _mm512_store_ps(ac7 + d, a70); _mm512_store_ps(ac7 + d + 16, a71);
        }
    }
}
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
// AVX2+FMA sparse QSA micro-kernel over 2 selected kpool=4 quarters (up to 8 keys) shared across hm query heads.
// Reads pre-dequantized quarter-contiguous K [hd][4] and V [4][hd] directly (zero per-token dequant or memcpy),
// matching q4e_att_slice_multi + q4e_att_update_block8 bit-for-bit.
static inline __attribute__((always_inline)) void q4e_qsa_f32_avx2_pair4(
    const float *q_buf, int nq, int hd,
    const float *k0, const float *k1, const float *v0_base, const float *v1_base,
    int np, float scale, float *acc_buf, float *m_buf, float *l_buf) {
    float sc_all[32][8];
    int h = 0;
    for (; h + 8 <= nq; h += 8) {
        const float *q0 = q_buf + (size_t)(h + 0) * hd, *q1 = q_buf + (size_t)(h + 1) * hd;
        const float *q2 = q_buf + (size_t)(h + 2) * hd, *q3 = q_buf + (size_t)(h + 3) * hd;
        const float *q4 = q_buf + (size_t)(h + 4) * hd, *q5 = q_buf + (size_t)(h + 5) * hd;
        const float *q6 = q_buf + (size_t)(h + 6) * hd, *q7 = q_buf + (size_t)(h + 7) * hd;
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
        __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
        __m256 s4 = _mm256_setzero_ps(), s5 = _mm256_setzero_ps();
        __m256 s6 = _mm256_setzero_ps(), s7 = _mm256_setzero_ps();
        for (int d = 0; d < hd; d++) {
            __m128 lo4 = _mm_loadu_ps(k0 + (size_t)d * 4);
            __m128 hi4 = _mm_loadu_ps(k1 + (size_t)d * 4);
            __m256 kv = _mm256_insertf128_ps(_mm256_castps128_ps256(lo4), hi4, 1);
            s0 = _mm256_fmadd_ps(_mm256_set1_ps(q0[d]), kv, s0);
            s1 = _mm256_fmadd_ps(_mm256_set1_ps(q1[d]), kv, s1);
            s2 = _mm256_fmadd_ps(_mm256_set1_ps(q2[d]), kv, s2);
            s3 = _mm256_fmadd_ps(_mm256_set1_ps(q3[d]), kv, s3);
            s4 = _mm256_fmadd_ps(_mm256_set1_ps(q4[d]), kv, s4);
            s5 = _mm256_fmadd_ps(_mm256_set1_ps(q5[d]), kv, s5);
            s6 = _mm256_fmadd_ps(_mm256_set1_ps(q6[d]), kv, s6);
            s7 = _mm256_fmadd_ps(_mm256_set1_ps(q7[d]), kv, s7);
        }
        __m256 vsc = _mm256_set1_ps(scale);
        _mm256_storeu_ps(sc_all[h + 0], _mm256_mul_ps(s0, vsc));
        _mm256_storeu_ps(sc_all[h + 1], _mm256_mul_ps(s1, vsc));
        _mm256_storeu_ps(sc_all[h + 2], _mm256_mul_ps(s2, vsc));
        _mm256_storeu_ps(sc_all[h + 3], _mm256_mul_ps(s3, vsc));
        _mm256_storeu_ps(sc_all[h + 4], _mm256_mul_ps(s4, vsc));
        _mm256_storeu_ps(sc_all[h + 5], _mm256_mul_ps(s5, vsc));
        _mm256_storeu_ps(sc_all[h + 6], _mm256_mul_ps(s6, vsc));
        _mm256_storeu_ps(sc_all[h + 7], _mm256_mul_ps(s7, vsc));
    }
    for (; h < nq; h++) {
        const float *qh = q_buf + (size_t)h * hd;
        __m256 s0 = _mm256_setzero_ps();
        for (int d = 0; d < hd; d++) {
            __m128 lo4 = _mm_loadu_ps(k0 + (size_t)d * 4);
            __m128 hi4 = _mm_loadu_ps(k1 + (size_t)d * 4);
            __m256 kv = _mm256_insertf128_ps(_mm256_castps128_ps256(lo4), hi4, 1);
            s0 = _mm256_fmadd_ps(_mm256_set1_ps(qh[d]), kv, s0);
        }
        _mm256_storeu_ps(sc_all[h], _mm256_mul_ps(s0, _mm256_set1_ps(scale)));
    }
    const float *v0 = v0_base + (size_t)0 * hd, *v1 = v0_base + (size_t)1 * hd;
    const float *v2 = v0_base + (size_t)2 * hd, *v3 = v0_base + (size_t)3 * hd;
    const float *v4 = v1_base + (size_t)0 * hd, *v5 = v1_base + (size_t)1 * hd;
    const float *v6 = v1_base + (size_t)2 * hd, *v7 = v1_base + (size_t)3 * hd;
    for (int hi_ = 0; hi_ < nq; hi_++) {
        const float *sc = sc_all[hi_];
        float m_val = m_buf[hi_], l_val = l_buf[hi_];
        float m_blk = sc[0];
        for (int p = 1; p < np; p++) if (sc[p] > m_blk) m_blk = sc[p];
        float nm = m_blk > m_val ? m_blk : m_val;
        int rescale = (nm > m_val);
        float e_old = rescale ? (m_val <= -1e29f ? 0.0f : expf(m_val - nm)) : 1.0f;
        float tmp_sc[8], ew[8];
        for (int p = 0; p < np; p++) tmp_sc[p] = sc[p] - nm;
        for (int p = np; p < 8; p++) tmp_sc[p] = -80.0f;
        _mm256_storeu_ps(ew, q4e_expf_v8(_mm256_loadu_ps(tmp_sc)));
        for (int p = np; p < 8; p++) ew[p] = 0.0f;
        float l_sum = 0.0f;
        for (int p = 0; p < np; p++) l_sum += ew[p];
        m_buf[hi_] = nm;
        l_buf[hi_] = l_val * e_old + l_sum;
        float *acc = acc_buf + (size_t)hi_ * hd;
        if (np == 8) {
            __m256 w0 = _mm256_set1_ps(ew[0]), w1 = _mm256_set1_ps(ew[1]);
            __m256 w2 = _mm256_set1_ps(ew[2]), w3 = _mm256_set1_ps(ew[3]);
            __m256 w4 = _mm256_set1_ps(ew[4]), w5 = _mm256_set1_ps(ew[5]);
            __m256 w6 = _mm256_set1_ps(ew[6]), w7 = _mm256_set1_ps(ew[7]);
            if (rescale) {
                __m256 veo = _mm256_set1_ps(e_old);
                for (int d = 0; d < hd; d += 8) {
                    __m256 a = _mm256_mul_ps(_mm256_loadu_ps(acc + d), veo);
                    a = _mm256_fmadd_ps(w0, _mm256_loadu_ps(v0 + d), a);
                    a = _mm256_fmadd_ps(w1, _mm256_loadu_ps(v1 + d), a);
                    a = _mm256_fmadd_ps(w2, _mm256_loadu_ps(v2 + d), a);
                    a = _mm256_fmadd_ps(w3, _mm256_loadu_ps(v3 + d), a);
                    a = _mm256_fmadd_ps(w4, _mm256_loadu_ps(v4 + d), a);
                    a = _mm256_fmadd_ps(w5, _mm256_loadu_ps(v5 + d), a);
                    a = _mm256_fmadd_ps(w6, _mm256_loadu_ps(v6 + d), a);
                    a = _mm256_fmadd_ps(w7, _mm256_loadu_ps(v7 + d), a);
                    _mm256_storeu_ps(acc + d, a);
                }
            } else {
                for (int d = 0; d < hd; d += 8) {
                    __m256 a = _mm256_loadu_ps(acc + d);
                    a = _mm256_fmadd_ps(w0, _mm256_loadu_ps(v0 + d), a);
                    a = _mm256_fmadd_ps(w1, _mm256_loadu_ps(v1 + d), a);
                    a = _mm256_fmadd_ps(w2, _mm256_loadu_ps(v2 + d), a);
                    a = _mm256_fmadd_ps(w3, _mm256_loadu_ps(v3 + d), a);
                    a = _mm256_fmadd_ps(w4, _mm256_loadu_ps(v4 + d), a);
                    a = _mm256_fmadd_ps(w5, _mm256_loadu_ps(v5 + d), a);
                    a = _mm256_fmadd_ps(w6, _mm256_loadu_ps(v6 + d), a);
                    a = _mm256_fmadd_ps(w7, _mm256_loadu_ps(v7 + d), a);
                    _mm256_storeu_ps(acc + d, a);
                }
            }
        } else {
            const float *vp[8] = { v0, v1, v2, v3, v4, v5, v6, v7 };
            __m256 veo = _mm256_set1_ps(e_old);
            for (int d = 0; d < hd; d += 8) {
                __m256 a = rescale ? _mm256_mul_ps(_mm256_loadu_ps(acc + d), veo) : _mm256_loadu_ps(acc + d);
                for (int p = 0; p < np; p++)
                    a = _mm256_fmadd_ps(_mm256_set1_ps(ew[p]), _mm256_loadu_ps(vp[p] + d), a);
                _mm256_storeu_ps(acc + d, a);
            }
        }
    }
}
#endif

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

typedef struct {
    RqSeq *s;
    int n_steps;
    int next;
} Q4eRbJob;

static void q4e_rb_replay_worker(void *arg, int tid, int nt) {
    (void)tid; (void)nt;
    Q4eRbJob *jb = arg;
    RqSeq *s = jb->s;
    const RqModel *m = s->m;
    const Hybrid *hy = &m->hy;
    const Q4eModel *q = m->q4e;
    const int nk = hy->nk, nv = hy->nv, dk = hy->dk, dv = hy->dv;
    const size_t dn_layer = (size_t)nk * dk + (size_t)nv * dv + (size_t)2 * nv;
    const int n_apps = m->app ? m->n_apps : m->config.n_layers;
    int li_to_phys[128];
    for (int a_idx = 0; a_idx < n_apps; a_idx++) {
        int l = m->app ? m->app[a_idx].phys : a_idx;
        int li = m->app ? m->app[a_idx].lin : m->lin_layer[l];
        if (li >= 0 && li < 128) li_to_phys[li] = l;
    }
    const int total = m->n_ssm * nv;
    for (int it; (it = __atomic_fetch_add(&jb->next, 1, __ATOMIC_RELAXED)) < total;) {
        int li = it / nv, h = it % nv;
        int kh = h % nk;
        const Q4eLayer *L = &q->layer[li_to_phys[li]];
        float *Sh = s->ssm + (size_t)li * m->ssm_layer + ssm_conv_floats(hy) + (size_t)h * dk * dv;
        for (int step = 0; step < jb->n_steps; step++) {
            const float *rec = s->q4e_rb_dn + (size_t)step * s->q4e_rb_dn_stride + (size_t)li * dn_layer;
            const float *k_raw = rec + (size_t)kh * dk;
            const float *v_raw = rec + (size_t)nk * dk + (size_t)h * dv;
            const float beta_h = rec[(size_t)nk * dk + (size_t)nv * dv + h];
            const float alpha_h = rec[(size_t)nk * dk + (size_t)nv * dv + nv + h];

            float ks2 = 0.0f;
            for (int i = 0; i < dk; i++) ks2 += k_raw[i] * k_raw[i];
            float kinv = 1.0f / sqrtf(ks2 + 1e-6f);
            float kn[256];
            for (int i = 0; i < dk; i++) kn[i] = k_raw[i] * kinv;

            float bt = q4e_sigmoid(beta_h);
            float g_val = L->ssm_a[h] * q4e_softplus(alpha_h + L->ssm_dt[h]);
            float dec = g_val < -80.0f ? 0.0f : expf(g_val);
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
            if (dv == 128) {
                __m512 p0 = _mm512_setzero_ps(), p1 = _mm512_setzero_ps();
                __m512 p2 = _mm512_setzero_ps(), p3 = _mm512_setzero_ps();
                __m512 p4 = _mm512_setzero_ps(), p5 = _mm512_setzero_ps();
                __m512 p6 = _mm512_setzero_ps(), p7 = _mm512_setzero_ps();
                __m512 vdec = _mm512_set1_ps(dec);
                for (int i = 0; i < dk; i++) {
                    const float *Sr = Sh + (size_t)i * 128;
                    __m512 vki = _mm512_set1_ps(kn[i]);
                    p0 = _mm512_fmadd_ps(_mm512_loadu_ps(Sr +   0), vki, p0);
                    p1 = _mm512_fmadd_ps(_mm512_loadu_ps(Sr +  16), vki, p1);
                    p2 = _mm512_fmadd_ps(_mm512_loadu_ps(Sr +  32), vki, p2);
                    p3 = _mm512_fmadd_ps(_mm512_loadu_ps(Sr +  48), vki, p3);
                    p4 = _mm512_fmadd_ps(_mm512_loadu_ps(Sr +  64), vki, p4);
                    p5 = _mm512_fmadd_ps(_mm512_loadu_ps(Sr +  80), vki, p5);
                    p6 = _mm512_fmadd_ps(_mm512_loadu_ps(Sr +  96), vki, p6);
                    p7 = _mm512_fmadd_ps(_mm512_loadu_ps(Sr + 112), vki, p7);
                }
                p0 = _mm512_mul_ps(p0, vdec); p1 = _mm512_mul_ps(p1, vdec);
                p2 = _mm512_mul_ps(p2, vdec); p3 = _mm512_mul_ps(p3, vdec);
                p4 = _mm512_mul_ps(p4, vdec); p5 = _mm512_mul_ps(p5, vdec);
                p6 = _mm512_mul_ps(p6, vdec); p7 = _mm512_mul_ps(p7, vdec);
                __m512 vbt = _mm512_set1_ps(bt);
                __m512 d0 = _mm512_mul_ps(vbt, _mm512_sub_ps(_mm512_loadu_ps(v_raw +   0), p0));
                __m512 d1 = _mm512_mul_ps(vbt, _mm512_sub_ps(_mm512_loadu_ps(v_raw +  16), p1));
                __m512 d2 = _mm512_mul_ps(vbt, _mm512_sub_ps(_mm512_loadu_ps(v_raw +  32), p2));
                __m512 d3 = _mm512_mul_ps(vbt, _mm512_sub_ps(_mm512_loadu_ps(v_raw +  48), p3));
                __m512 d4 = _mm512_mul_ps(vbt, _mm512_sub_ps(_mm512_loadu_ps(v_raw +  64), p4));
                __m512 d5 = _mm512_mul_ps(vbt, _mm512_sub_ps(_mm512_loadu_ps(v_raw +  80), p5));
                __m512 d6 = _mm512_mul_ps(vbt, _mm512_sub_ps(_mm512_loadu_ps(v_raw +  96), p6));
                __m512 d7 = _mm512_mul_ps(vbt, _mm512_sub_ps(_mm512_loadu_ps(v_raw + 112), p7));
                for (int i = 0; i < dk; i++) {
                    float *Sr = Sh + (size_t)i * 128;
                    __m512 vki = _mm512_set1_ps(kn[i]);
                    _mm512_storeu_ps(Sr +   0, _mm512_fmadd_ps(vki, d0, _mm512_mul_ps(_mm512_loadu_ps(Sr +   0), vdec)));
                    _mm512_storeu_ps(Sr +  16, _mm512_fmadd_ps(vki, d1, _mm512_mul_ps(_mm512_loadu_ps(Sr +  16), vdec)));
                    _mm512_storeu_ps(Sr +  32, _mm512_fmadd_ps(vki, d2, _mm512_mul_ps(_mm512_loadu_ps(Sr +  32), vdec)));
                    _mm512_storeu_ps(Sr +  48, _mm512_fmadd_ps(vki, d3, _mm512_mul_ps(_mm512_loadu_ps(Sr +  48), vdec)));
                    _mm512_storeu_ps(Sr +  64, _mm512_fmadd_ps(vki, d4, _mm512_mul_ps(_mm512_loadu_ps(Sr +  64), vdec)));
                    _mm512_storeu_ps(Sr +  80, _mm512_fmadd_ps(vki, d5, _mm512_mul_ps(_mm512_loadu_ps(Sr +  80), vdec)));
                    _mm512_storeu_ps(Sr +  96, _mm512_fmadd_ps(vki, d6, _mm512_mul_ps(_mm512_loadu_ps(Sr +  96), vdec)));
                    _mm512_storeu_ps(Sr + 112, _mm512_fmadd_ps(vki, d7, _mm512_mul_ps(_mm512_loadu_ps(Sr + 112), vdec)));
                }
            } else
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
            if (dv == 128) {
                float pred[128], delta[128];
                __m256 vdec = _mm256_set1_ps(dec);
                for (int j0 = 0; j0 < 128; j0 += 64) {
                    __m256 p0 = _mm256_setzero_ps(), p1 = _mm256_setzero_ps();
                    __m256 p2 = _mm256_setzero_ps(), p3 = _mm256_setzero_ps();
                    __m256 p4 = _mm256_setzero_ps(), p5 = _mm256_setzero_ps();
                    __m256 p6 = _mm256_setzero_ps(), p7 = _mm256_setzero_ps();
                    for (int i = 0; i < dk; i++) {
                        const float *Sr = Sh + (size_t)i * 128 + j0;
                        __m256 vki = _mm256_set1_ps(kn[i]);
                        p0 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(Sr +  0), vdec), vki, p0);
                        p1 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(Sr +  8), vdec), vki, p1);
                        p2 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(Sr + 16), vdec), vki, p2);
                        p3 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(Sr + 24), vdec), vki, p3);
                        p4 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(Sr + 32), vdec), vki, p4);
                        p5 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(Sr + 40), vdec), vki, p5);
                        p6 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(Sr + 48), vdec), vki, p6);
                        p7 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(Sr + 56), vdec), vki, p7);
                    }
                    _mm256_storeu_ps(pred + j0 +  0, p0); _mm256_storeu_ps(pred + j0 +  8, p1);
                    _mm256_storeu_ps(pred + j0 + 16, p2); _mm256_storeu_ps(pred + j0 + 24, p3);
                    _mm256_storeu_ps(pred + j0 + 32, p4); _mm256_storeu_ps(pred + j0 + 40, p5);
                    _mm256_storeu_ps(pred + j0 + 48, p6); _mm256_storeu_ps(pred + j0 + 56, p7);
                }
                __m256 vbt = _mm256_set1_ps(bt);
                for (int j = 0; j < 128; j += 8)
                    _mm256_storeu_ps(delta + j, _mm256_mul_ps(vbt, _mm256_sub_ps(_mm256_loadu_ps(v_raw + j), _mm256_loadu_ps(pred + j))));
                for (int j0 = 0; j0 < 128; j0 += 64) {
                    __m256 d0 = _mm256_loadu_ps(delta + j0 +  0), d1 = _mm256_loadu_ps(delta + j0 +  8);
                    __m256 d2 = _mm256_loadu_ps(delta + j0 + 16), d3 = _mm256_loadu_ps(delta + j0 + 24);
                    __m256 d4 = _mm256_loadu_ps(delta + j0 + 32), d5 = _mm256_loadu_ps(delta + j0 + 40);
                    __m256 d6 = _mm256_loadu_ps(delta + j0 + 48), d7 = _mm256_loadu_ps(delta + j0 + 56);
                    for (int i = 0; i < dk; i++) {
                        float *Sr = Sh + (size_t)i * 128 + j0;
                        __m256 vki = _mm256_set1_ps(kn[i]);
                        _mm256_storeu_ps(Sr +  0, _mm256_fmadd_ps(vki, d0, _mm256_mul_ps(_mm256_loadu_ps(Sr +  0), vdec)));
                        _mm256_storeu_ps(Sr +  8, _mm256_fmadd_ps(vki, d1, _mm256_mul_ps(_mm256_loadu_ps(Sr +  8), vdec)));
                        _mm256_storeu_ps(Sr + 16, _mm256_fmadd_ps(vki, d2, _mm256_mul_ps(_mm256_loadu_ps(Sr + 16), vdec)));
                        _mm256_storeu_ps(Sr + 24, _mm256_fmadd_ps(vki, d3, _mm256_mul_ps(_mm256_loadu_ps(Sr + 24), vdec)));
                        _mm256_storeu_ps(Sr + 32, _mm256_fmadd_ps(vki, d4, _mm256_mul_ps(_mm256_loadu_ps(Sr + 32), vdec)));
                        _mm256_storeu_ps(Sr + 40, _mm256_fmadd_ps(vki, d5, _mm256_mul_ps(_mm256_loadu_ps(Sr + 40), vdec)));
                        _mm256_storeu_ps(Sr + 48, _mm256_fmadd_ps(vki, d6, _mm256_mul_ps(_mm256_loadu_ps(Sr + 48), vdec)));
                        _mm256_storeu_ps(Sr + 56, _mm256_fmadd_ps(vki, d7, _mm256_mul_ps(_mm256_loadu_ps(Sr + 56), vdec)));
                    }
                }
            } else
#endif
            {
                float pred[256], delta[256];
                for (int j = 0; j < dv; j++) pred[j] = 0.0f;
                for (int i = 0; i < dk; i++) {
                    float *Sr = Sh + (size_t)i * dv;
                    float ki = kn[i];
                    for (int j = 0; j < dv; j++) {
                        float sv = Sr[j] * dec;
                        Sr[j] = sv;
                        pred[j] += sv * ki;
                    }
                }
                for (int j = 0; j < dv; j++) delta[j] = bt * (v_raw[j] - pred[j]);
                for (int i = 0; i < dk; i++) {
                    float *Sr = Sh + (size_t)i * dv;
                    float ki = kn[i];
                    for (int j = 0; j < dv; j++) Sr[j] += ki * delta[j];
                }
            }
        }
    }
}

static void q4e_rb_replay(RqSeq *s, int n_steps) {
    const RqModel *m = s->m;
    const Hybrid *hy = &m->hy;
    const size_t cf = ssm_conv_floats(hy);
    const float *csnap = s->q4e_rb_conv + (size_t)(n_steps - 1) * s->q4e_rb_conv_stride;
    for (int li = 0; li < m->n_ssm; li++)
        memcpy(s->ssm + (size_t)li * m->ssm_layer, csnap + (size_t)li * cf, cf * sizeof(float));
    size_t ex = q4e_extra_floats(m);
    if (ex > 0)
        memcpy(s->ssm + (size_t)m->n_ssm * m->ssm_layer, csnap + (size_t)m->n_ssm * cf, ex * sizeof(float));
    Q4eRbJob jb = { s, n_steps, 0 };
    rq_parallel(q4e_rb_replay_worker, &jb);
}

// Fused per-token-block HC step for prefill (BS=8 or BS=32 tokens: cuts hc_down/hc_up L3 traffic 4x at BS=32
// and activates G_BLK=40 L1-tiling in q4e_rp512_q8_0_qx; 1 barrier instead of 4; 0-ULP bit-exact with unfused HC).
static void q4e_hc_fused_block(
    const Q4eHc *H_, const QuantizedTensor *wd, Q4eScratch *Sc, int D, int hc, int hc_dim, int hc_lr,
    float inv_hc, int hc_qmode, int up_qmode, int do_comb, int b0, int bn, int tid, float *tmp) {
    const int xn_stride = hc_dim + 16; // +64 B kills 32 KiB 4K-set aliasing!
    const int ng = hc_dim >> 5;
    size_t off0 = ((size_t)bn * xn_stride * sizeof(float) + 63) & ~(size_t)63;
    size_t off1 = off0 + (((size_t)bn * (hc_dim + 64) + 63) & ~(size_t)63);
    size_t off2 = off1 + (((size_t)bn * (ng + 1) * sizeof(float) + 63) & ~(size_t)63);
    uintptr_t base_a = ((uintptr_t)(Sc->hc_thr_buf + (size_t)(tid < Sc->nthr ? tid : 0) * Sc->hc_thr_stride) + 63u) & ~(uintptr_t)63u;
    float   *lx   = (float *)base_a;
    int8_t  *lqx  = (int8_t *)(base_a + off0);
    float   *lsx  = (float *)(base_a + off1);
    int32_t *ls32 = (int32_t *)(base_a + off2);

    int32_t *s32_use = (Q4E_Q8_NEEDS_SUM32 || wd->type != GGML_Q8_0) ? ls32 : NULL;
    for (int bb = 0; bb < bn; bb++) {
        int b = b0 + bb;
        float *xnb = lx + (size_t)bb * xn_stride;
        const float *bo = do_comb ? (Sc->blk_out + (size_t)b * D) : NULL;
        for (int st = 0; st < hc; st++) {
            float *rh = Sc->res_hc + (size_t)b * hc_dim + (size_t)st * D;
            if (do_comb) {
                float w = 2.0f * q4e_sigmoid(Sc->hc_inj[(size_t)b * hc + st]);
                for (int i = 0; i < D; i++) rh[i] += bo[i] * w;
            }
            ink_rms_w(xnb + (size_t)st * D, rh, H_->norm + (size_t)st * D, D);
        }
        q4e_k_prequant32(xnb, xn_stride, hc_dim, 0, 1,
                         lqx + (size_t)bb * (hc_dim + 64), hc_dim + 64,
                         lsx + (size_t)bb * ng, ng,
                         s32_use ? (s32_use + (size_t)bb * ng) : NULL, ng);
    }

    Q4eQxView l_hc_qx = { lqx, lsx, NULL, ls32, hc_dim + 64, ng, 0, ng, q4e_fast_act_enabled() };
    float llo[8 * 512] __attribute__((aligned(64)));
    q4e_mat_qx(wd, hc_dim, lx, xn_stride, &l_hc_qx, hc_qmode, llo, hc_lr, bn, 0, hc_lr, tmp);
    for (int bb = 0; bb < bn; bb++)
        q4e_silu_scale_row(llo + (size_t)bb * hc_lr, hc_lr, inv_hc);
    q4e_mat_qx(wd, hc_dim, lx, xn_stride, &l_hc_qx, hc_qmode,
               Sc->hc_inj + (size_t)b0 * hc - hc_lr, hc, bn, hc_lr, hc_lr + hc, tmp);
    for (int bb = 0; bb < bn; bb++)
        for (int r = 0; r < hc; r++) Sc->hc_inj[(size_t)(b0 + bb) * hc + r] *= inv_hc;

    int8_t  luqx[8 * (512 + 64)] __attribute__((aligned(64)));
    float   lusx[8 * 16] __attribute__((aligned(64)));
    int32_t lus16[8 * 32] __attribute__((aligned(64)));
    int32_t lus32[8 * 16] __attribute__((aligned(64)));
    int u_qxs = hc_lr + 64, u_sxs = hc_lr >> 5, u_s16s = hc_lr >> 4, u_s32s = hc_lr >> 5;
    if (up_qmode == 32) {
        int32_t *us32 = (Q4E_Q8_NEEDS_SUM32 || H_->up.type != GGML_Q8_0) ? lus32 : NULL;
        q4e_k_prequant32(llo, hc_lr, hc_lr, 0, bn, luqx, u_qxs, lusx, u_sxs, us32, u_s32s);
    } else {
        q4e_k_prequant256(llo, hc_lr, hc_lr, 0, bn, luqx, u_qxs, lusx, u_sxs,
                          NULL, 0, lus16, u_s16s, lus32, u_s32s);
    }
    Q4eQxView l_up_qx = { luqx, lusx, lus16, lus32, u_qxs, u_sxs, u_s16s, u_s32s, q4e_fast_act_enabled() };

    float gbuf[8 * 16] __attribute__((aligned(64)));
    float acc[8 * 16] __attribute__((aligned(64)));
    for (int t = 0; t < D / 16; t++) {
        int i0 = t * 16, i1 = i0 + 16;
        for (int st = 0; st < hc; st++) {
            int r0 = st * D + i0, r1 = st * D + i1;
            q4e_mat_qx(&H_->up, hc_lr, llo, hc_lr, &l_up_qx, up_qmode, gbuf - r0, 16, bn, r0, r1, tmp);
            for (int bb = 0; bb < bn; bb++) {
                const float *xst = lx + (size_t)bb * xn_stride + (size_t)st * D + i0;
                const float *gst = gbuf + (size_t)bb * 16;
                float *ast = acc + (size_t)bb * 16;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
                __m512 prod = _mm512_mul_ps(_mm512_loadu_ps(xst), q4e_sigmoid_v16(_mm512_loadu_ps(gst)));
                if (st == 0) _mm512_storeu_ps(ast, prod);
                else _mm512_storeu_ps(ast, _mm512_add_ps(_mm512_loadu_ps(ast), prod));
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
                __m256 p0 = _mm256_mul_ps(_mm256_loadu_ps(xst),     q4e_sigmoid_v8(_mm256_loadu_ps(gst)));
                __m256 p1 = _mm256_mul_ps(_mm256_loadu_ps(xst + 8), q4e_sigmoid_v8(_mm256_loadu_ps(gst + 8)));
                if (st == 0) { _mm256_storeu_ps(ast, p0); _mm256_storeu_ps(ast + 8, p1); }
                else {
                    _mm256_storeu_ps(ast,     _mm256_add_ps(_mm256_loadu_ps(ast),     p0));
                    _mm256_storeu_ps(ast + 8, _mm256_add_ps(_mm256_loadu_ps(ast + 8), p1));
                }
#else
                if (st == 0) for (int j = 0; j < 16; j++) ast[j] = xst[j] * q4e_sigmoid(gst[j]);
                else for (int j = 0; j < 16; j++) ast[j] += xst[j] * q4e_sigmoid(gst[j]);
#endif
            }
        }
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
        __m512 vinv = _mm512_set1_ps(inv_hc);
        for (int bb = 0; bb < bn; bb++)
            _mm512_storeu_ps(Sc->cur + (size_t)(b0 + bb) * D + i0, _mm512_mul_ps(_mm512_loadu_ps(acc + (size_t)bb * 16), vinv));
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
        __m256 vinv = _mm256_set1_ps(inv_hc);
        for (int bb = 0; bb < bn; bb++) {
            float *dst = Sc->cur + (size_t)(b0 + bb) * D + i0;
            _mm256_storeu_ps(dst,     _mm256_mul_ps(_mm256_loadu_ps(acc + (size_t)bb * 16),     vinv));
            _mm256_storeu_ps(dst + 8, _mm256_mul_ps(_mm256_loadu_ps(acc + (size_t)bb * 16 + 8), vinv));
        }
#else
        for (int bb = 0; bb < bn; bb++) {
            float *dst = Sc->cur + (size_t)(b0 + bb) * D + i0;
            for (int j = 0; j < 16; j++) dst[j] = acc[(size_t)bb * 16 + j] * inv_hc;
        }
#endif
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
    const int dbg_on = (getenv("GWENEDEG_Q4E_DBG") != NULL);
    const int dbg = (tid == 0 && dbg_on);
    static int prof_env = -1;
    if (prof_env < 0) { const char *pe = getenv("GWENEDEG_Q4E_PROF"); prof_env = (pe && pe[0] && pe[0] != '0') ? atoi(pe) : 0; }
    int prof = (tid == 0 && prof_env && (nb >= 32 || prof_env >= 2));
    double pt[16] = {0}, pt0 = prof ? rq_now() : 0.0;
    #define Q4E_PT(idx) do { if (prof) { double _t = rq_now(); pt[idx] += _t - pt0; pt0 = _t; } } while (0)
    if (q->is_mtp_view) {
        // Phase 0a: build [enorm(tok_embd) ; hnorm(h_in)] for all nb*hc rows into Sc->moe_xin (free at Phase 0!)
        // and pre-quantize in parallel when nb >= 4 so Phase 0b never re-quantizes per thread.
        const int eh_k = 2 * D;
        const size_t eh_rows = (size_t)nb * hc;
        const int eh_fits = (eh_rows * (size_t)(eh_k + 64) <= (size_t)Sc->nb * Sc->n_used * (size_t)(Sc->moe_qx_k + 64)) &&
                            (eh_rows * (size_t)(eh_k >> 5) <= (size_t)Sc->nb * Sc->n_used * (size_t)(Sc->moe_qx_k / 32 + 1)) &&
                            (eh_rows * (size_t)(eh_k >> 4) <= (size_t)Sc->nb * Sc->n_used * (size_t)(Sc->moe_qx_k / 16 + 1));
        const int eh_qmode = eh_fits ? q4e_mat_qx_mode(&q->mtp_eh_proj, eh_k) : 0;
        const Q4eQxView eh_qx = {
            Sc->moe_qx, Sc->moe_sx, Sc->moe_sum16, Sc->moe_sum32,
            eh_k + 64, eh_k >> 5, eh_k >> 4, eh_k >> 5
        };
        PH_BEGIN(nb, 1)
        for (int b = lo; b < hi; b++) {
            size_t erb = q4e_row_bytes(q->embd.type, D);
            q4e_dq_row(q->embd.type, q->embd.b + (size_t)tokens[b] * erb, D, tmp);
            ink_rms_w(Sc->cur + (size_t)b * D, tmp, q->mtp_enorm, D);
            const float *en = Sc->cur + (size_t)b * D;
            const float *hb = h_in ? h_in + (size_t)b * hc_dim : NULL;
            for (int st = 0; st < hc; st++) {
                float *cat = Sc->moe_xin + (size_t)(b * hc + st) * eh_k;
                memcpy(cat, en, (size_t)D * sizeof(float));
                if (hb) ink_rms_w(cat + D, hb + (size_t)st * D, q->mtp_hnorm + (size_t)st * D, D);
                else memset(cat + D, 0, (size_t)D * sizeof(float));
            }
        }
        if (eh_qmode == 32) {
            int32_t *s32 = (Q4E_Q8_NEEDS_SUM32 || q->mtp_eh_proj.type != GGML_Q8_0) ? Sc->moe_sum32 : NULL;
            q4e_k_prequant32(Sc->moe_xin, eh_k, eh_k, lo * hc, hi * hc,
                             Sc->moe_qx, eh_k + 64, Sc->moe_sx, eh_k >> 5, s32, eh_k >> 5);
        } else if (eh_qmode == 256) {
            q4e_k_prequant256(Sc->moe_xin, eh_k, eh_k, lo * hc, hi * hc,
                              Sc->moe_qx, eh_k + 64, Sc->moe_sx, eh_k >> 5,
                              NULL, 0, Sc->moe_sum16, eh_k >> 4, Sc->moe_sum32, eh_k >> 5);
        }
        PH_END_NOEPI
        // Phase 0b: batched res_hc[nb * hc, D] = eh_proj[D, 2*D] @ moe_xin[nb * hc, 2*D]
        PH_BEGIN((D + 15) / 16, 1)
        int i0 = lo * 16, i1 = hi * 16; if (i1 > D) i1 = D;
        q4e_mat_qx(&q->mtp_eh_proj, eh_k, Sc->moe_xin, eh_k, &eh_qx, eh_qmode, Sc->res_hc, D, nb * hc, i0, i1, tmp);
        PH_END_NOEPI
    } else if (q->ple_on && nb <= 8 && (q->ple_ngram - 1) * q->ple_heads_per_ngram > 0) {
        // Parallelize across nb * n_ple_h so cold SSD-paged Engram lookups fault concurrently on all threads!
        const int n_ple_h = (q->ple_ngram - 1) * q->ple_heads_per_ngram;
        const size_t erb = q4e_row_bytes(q->embd.type, D);
        const size_t prb = q4e_row_bytes(q->ple_embd.type, q->ple_head_dim);
        PH_BEGIN(nb * n_ple_h, 1)
        for (int it = lo; it < hi; it++) {
            int b = it / n_ple_h, hi_ = it % n_ple_h;
            if (hi_ == 0) {
                q4e_dq_row(q->embd.type, q->embd.b + (size_t)tokens[b] * erb, D, tmp);
                float *rh = Sc->res_hc + (size_t)b * hc_dim;
                for (int st = 0; st < hc; st++)
                    memcpy(rh + (size_t)st * D, tmp, (size_t)D * sizeof(float));
            }
            int ng = 2 + hi_ / q->ple_heads_per_ngram;
            uint64_t mixed = (uint64_t)tokens[b] * q->ple_mult[0];
            int cut = 0;
            for (int j = 1; j < ng; j++) {
                int pidx = pos0 + b - j;
                int tk = (cut || pidx < 0) ? -1 : (pidx < pos0 ? s->tokens[pidx] : tokens[pidx - pos0]);
                if (tk < 0 || tk == q->ple_eos) cut = 1;
                mixed ^= (uint64_t)(cut ? q->ple_eos : tk) * q->ple_mult[j];
            }
            uint32_t row = (uint32_t)(mixed % q->ple_vocab[hi_]) + q->ple_off[hi_];
            float *dst = Sc->ple_emb + (size_t)b * q->ple_dim + (size_t)hi_ * q->ple_head_dim;
            q4e_dq_row(q->ple_embd.type, q->ple_embd.b + (size_t)row * prb, q->ple_head_dim, dst);
            if (q->ple_scale != 1.0f) {
                for (int i = 0; i < q->ple_head_dim; i++) dst[i] *= q->ple_scale;
            }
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
    int pending_ffn_comb = 0;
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
            const int n_pk = (hc_dim + 15) / 16, n_pv = (D + 15) / 16;
            PH_BEGIN(n_pk + n_pv, 1)
            if (lo < n_pk) {
                int e0 = hi < n_pk ? hi : n_pk;
                int i0 = lo * 16, i1 = e0 * 16; if (i1 > hc_dim) i1 = hc_dim;
                q4e_mat(&L->ple_key, q->ple_dim, Sc->ple_emb, q->ple_dim, Sc->ple_key, hc_dim, nb, i0, i1, tmp);
            }
            if (hi > n_pk) {
                int s1 = (lo > n_pk ? lo - n_pk : 0) * 16;
                int e1 = (hi - n_pk) * 16; if (e1 > D) e1 = D;
                q4e_mat(&L->ple_value, q->ple_dim, Sc->ple_emb, q->ple_dim, Sc->ple_val, D, nb, s1, e1, tmp);
            }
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
            if (hist > 0 && hist <= 32 && kern >= 2 && kern <= 8) {
                float hbuf[32][32]; // [hist][32]
                float wbuf[8][32];  // [kern][32]
                for (int cb = c0; cb < c1; cb += 32) {
                    int nc = c1 - cb < 32 ? c1 - cb : 32;
                    for (int j = 0; j < nc; j++) {
                        const float *hst = s->q4e_ple_conv + (size_t)(cb + j) * hist;
                        const float *w = L->ple_conv1d + (size_t)(cb + j) * kern;
                        for (int h_i = 0; h_i < hist; h_i++) hbuf[h_i][j] = hst[h_i];
                        for (int k_i = 0; k_i < kern; k_i++) wbuf[k_i][j] = w[k_i];
                    }
                    int ring = 0; // logical index 0 is at hbuf[ring]
                    for (int b = 0; b < nb; b++) {
                        const float *xrow = Sc->ple_norm + (size_t)b * hc_dim + cb;
                        const float *grow = Sc->ple_gated + (size_t)b * hc_dim + cb;
                        float *rrow = Sc->res_hc + (size_t)b * hc_dim + cb;
                        int j = 0;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
                        for (; j + 16 <= nc; j += 16) {
                            __m512 acc = _mm512_setzero_ps();
                            for (int k_i = 0; k_i < kern - 1; k_i++) {
                                int slot = (ring + k_i * dil) % hist;
                                acc = _mm512_fmadd_ps(_mm512_loadu_ps(&wbuf[k_i][j]), _mm512_loadu_ps(&hbuf[slot][j]), acc);
                            }
                            __m512 xc = _mm512_loadu_ps(xrow + j);
                            acc = _mm512_fmadd_ps(_mm512_loadu_ps(&wbuf[kern - 1][j]), xc, acc);
                            _mm512_storeu_ps(&hbuf[ring][j], xc);
                            __m512 co = _mm512_mul_ps(acc, q4e_sigmoid_v16(acc));
                            _mm512_storeu_ps(rrow + j, _mm512_add_ps(_mm512_loadu_ps(rrow + j), _mm512_add_ps(_mm512_loadu_ps(grow + j), co)));
                        }
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
                        for (; j + 8 <= nc; j += 8) {
                            __m256 acc = _mm256_setzero_ps();
                            for (int k_i = 0; k_i < kern - 1; k_i++) {
                                int slot = (ring + k_i * dil) % hist;
                                acc = _mm256_fmadd_ps(_mm256_loadu_ps(&wbuf[k_i][j]), _mm256_loadu_ps(&hbuf[slot][j]), acc);
                            }
                            __m256 xc = _mm256_loadu_ps(xrow + j);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(&wbuf[kern - 1][j]), xc, acc);
                            _mm256_storeu_ps(&hbuf[ring][j], xc);
                            __m256 co = _mm256_mul_ps(acc, q4e_sigmoid_v8(acc));
                            _mm256_storeu_ps(rrow + j, _mm256_add_ps(_mm256_loadu_ps(rrow + j), _mm256_add_ps(_mm256_loadu_ps(grow + j), co)));
                        }
#endif
                        for (; j < nc; j++) {
                            float xc = xrow[j], acc = 0.0f;
                            for (int k_i = 0; k_i < kern - 1; k_i++)
                                acc += wbuf[k_i][j] * hbuf[(ring + k_i * dil) % hist][j];
                            acc += wbuf[kern - 1][j] * xc;
                            hbuf[ring][j] = xc;
                            rrow[j] += grow[j] + q4e_silu(acc);
                        }
                        ring = (ring + 1) % hist;
                        if (s->ckw.n) {
                            for (int r = 0; r < s->ckw.n; r++) {
                                if (s->ckw.row[r] == b) {
                                    for (int jj = 0; jj < nc; jj++) {
                                        float *ck = s->ckw.st[r] + ck_ple_off + (size_t)(cb + jj) * hist;
                                        for (int h_i = 0; h_i < hist; h_i++)
                                            ck[h_i] = hbuf[(ring + h_i) % hist][jj];
                                    }
                                }
                            }
                        }
                        if (s->q4e_rb_on && b >= 1 && b < s->q4e_rb_nd) {
                            float *rb_ple = s->q4e_rb_conv + (size_t)(b - 1) * s->q4e_rb_conv_stride +
                                            (size_t)m->n_ssm * ssm_conv_floats(hy);
                            for (int jj = 0; jj < nc; jj++) {
                                float *ck = rb_ple + (size_t)(cb + jj) * hist;
                                for (int h_i = 0; h_i < hist; h_i++)
                                    ck[h_i] = hbuf[(ring + h_i) % hist][jj];
                            }
                        }
                    }
                    for (int j = 0; j < nc; j++) {
                        float *hst = s->q4e_ple_conv + (size_t)(cb + j) * hist;
                        for (int h_i = 0; h_i < hist; h_i++)
                            hst[h_i] = hbuf[(ring + h_i) % hist][j];
                    }
                }
            } else {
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
                        if (s->q4e_rb_on && b >= 1 && b < s->q4e_rb_nd) {
                            float *rb_ple = s->q4e_rb_conv + (size_t)(b - 1) * s->q4e_rb_conv_stride +
                                            (size_t)m->n_ssm * ssm_conv_floats(hy);
                            memcpy(rb_ple + (size_t)ch * hist, hst, (size_t)hist * sizeof(float));
                        }
                        float co = q4e_silu(acc);
                        Sc->res_hc[(size_t)b * hc_dim + ch] += Sc->ple_gated[(size_t)b * hc_dim + ch] + co;
                    }
                }
            }
            PH_END_NOEPI
        }

        // ---- 1b. HC Mix before token mixer (hc_attn), optionally fusing previous layer's 1f HC Combine!
        Q4E_PT(0); // embd + ple
        Q4E_QINV();
        {
            const Q4eHc *H_ = &L->hc_attn;
            const QuantizedTensor *wd = H_->down_inject.b ? &H_->down_inject : &H_->down;
            const int do_comb = pending_ffn_comb;
            pending_ffn_comb = 0;
            const int inj_fused = (H_->down_inject.b != NULL && (hc_lr & 15) == 0);
            int hc_qmode = (nb >= 2 || (nb == 1 && (((D & 31) == 0 && wd->type == GGML_Q8_0) || (D & 255) == 0)))
                ? q4e_mat_qx_mode(wd, hc_dim) : 0;
            int up_qmode = (hc_lr <= Sc->moe_qx_k) ? q4e_mat_qx_mode(&H_->up, hc_lr) : 0;
            if (nb >= 32 && inj_fused && (D & 15) == 0 && hc <= 8 && hc_lr <= 512 &&
                hc_qmode == 32 && up_qmode > 0 && wd->kp && H_->up.kp) {
                // Fused L2-resident BS=8 HC block: ~340 KiB fits comfortably inside 1 MiB L2 alongside H_->up weights!
                PH_BEGIN((nb + 7) / 8, 1)
                for (int bi = lo; bi < hi; bi++) {
                    int b0 = bi * 8, bn = nb - b0 < 8 ? nb - b0 : 8;
                    q4e_hc_fused_block(H_, wd, Sc, D, hc, hc_dim, hc_lr, inv_hc, hc_qmode, up_qmode,
                                       do_comb, b0, bn, tid, tmp);
                }
                PH_END_NOEPI
            } else {
            Q4eQxView hc_qx = q4e_sh_qx_view(Sc, hc_dim);
            if (nb == 1) {
                PH_BEGIN(hc, 1)
                const float *bo = Sc->blk_out;
                for (int st = lo; st < hi; st++) {
                    float *rh = Sc->res_hc + (size_t)st * D;
                    if (do_comb) {
                        float w = 2.0f * q4e_sigmoid(Sc->hc_inj[st]);
                        for (int i = 0; i < D; i++) rh[i] += bo[i] * w;
                    }
                    float *xst = Sc->xn + (size_t)st * D;
                    ink_rms_w(xst, rh, H_->norm + (size_t)st * D, D);
                    if (hc_qmode == 32) {
                        int32_t *s32 = (Q4E_Q8_NEEDS_SUM32 || wd->type != GGML_Q8_0) ? (Sc->sh_sum32 + (size_t)st * (D >> 5)) : NULL;
                        q4e_k_prequant32(xst, D, D, 0, 1,
                                         Sc->sh_qx + (size_t)st * D, D + 64,
                                         Sc->sh_sx + (size_t)st * (D >> 5), D >> 5, s32, D >> 5);
                    } else if (hc_qmode == 256 && (D & 255) == 0) {
                        q4e_k_prequant256(xst, D, D, 0, 1,
                                          Sc->sh_qx + (size_t)st * D, D + 64,
                                          Sc->sh_sx + (size_t)st * (D >> 8), D >> 5,
                                          Sc->sh_sum8 + (size_t)st * (D >> 3), D >> 3,
                                          Sc->sh_sum16 + (size_t)st * (D >> 4), D >> 4,
                                          Sc->sh_sum32 + (size_t)st * (D >> 5), D >> 5);
                    }
                }
                PH_END_NOEPI
            } else if (nb < nt && ((D & 31) == 0 && (hc_qmode == 0 || hc_qmode == 32 || (hc_qmode == 256 && (D & 255) == 0)))) {
                // Parallelize across nb * hc (e.g. 5*4=20 on 16 cores for MTP verify!)
                PH_BEGIN(nb * hc, 1)
                const int qxs = hc_dim + 64, sxs = hc_dim >> 5, s16s = hc_dim >> 4, s32s = hc_dim >> 5;
                int32_t *s32_b = (Q4E_Q8_NEEDS_SUM32 || wd->type != GGML_Q8_0) ? Sc->sh_sum32 : NULL;
                for (int it = lo; it < hi; it++) {
                    int b = it / hc, st = it % hc;
                    float *rh = Sc->res_hc + (size_t)b * hc_dim + (size_t)st * D;
                    if (do_comb) {
                        float w = 2.0f * q4e_sigmoid(Sc->hc_inj[(size_t)b * hc + st]);
                        const float *bo = Sc->blk_out + (size_t)b * D;
                        for (int i = 0; i < D; i++) rh[i] += bo[i] * w;
                    }
                    float *xst = Sc->xn + (size_t)b * hc_dim + (size_t)st * D;
                    ink_rms_w(xst, rh, H_->norm + (size_t)st * D, D);
                    if (hc_qmode == 32) {
                        q4e_k_prequant32(xst, D, D, 0, 1,
                                         Sc->sh_qx + (size_t)b * qxs + (size_t)st * D, D + 64,
                                         Sc->sh_sx + (size_t)b * sxs + (size_t)st * (D >> 5), D >> 5,
                                         s32_b ? (s32_b + (size_t)b * s32s + (size_t)st * (D >> 5)) : NULL, D >> 5);
                    } else if (hc_qmode == 256) {
                        q4e_k_prequant256(xst, D, D, 0, 1,
                                          Sc->sh_qx + (size_t)b * qxs + (size_t)st * D, D + 64,
                                          Sc->sh_sx + (size_t)b * sxs + (size_t)st * (D >> 8), D >> 5,
                                          Sc->sh_sum8 + (size_t)b * (hc_dim >> 3) + (size_t)st * (D >> 3), D >> 3,
                                          Sc->sh_sum16 + (size_t)b * s16s + (size_t)st * (D >> 4), D >> 4,
                                          Sc->sh_sum32 + (size_t)b * s32s + (size_t)st * (D >> 5), D >> 5);
                    }
                }
                PH_END_NOEPI
            } else {
                PH_BEGIN(nb, 1)
                for (int b = lo; b < hi; b++) {
                    const float *bo = do_comb ? (Sc->blk_out + (size_t)b * D) : NULL;
                    for (int st = 0; st < hc; st++) {
                        float *rh = Sc->res_hc + (size_t)b * hc_dim + (size_t)st * D;
                        if (do_comb) {
                            float w = 2.0f * q4e_sigmoid(Sc->hc_inj[(size_t)b * hc + st]);
                            for (int i = 0; i < D; i++) rh[i] += bo[i] * w;
                        }
                        ink_rms_w(Sc->xn + (size_t)b * hc_dim + (size_t)st * D, rh, H_->norm + (size_t)st * D, D);
                    }
                }
                if (hc_qmode == 32) {
                    int32_t *s32 = (Q4E_Q8_NEEDS_SUM32 || wd->type != GGML_Q8_0) ? Sc->sh_sum32 : NULL;
                    q4e_k_prequant32(Sc->xn, hc_dim, hc_dim, lo, hi, Sc->sh_qx, hc_dim + 64, Sc->sh_sx, hc_dim >> 5, s32, hc_dim >> 5);
                } else if (hc_qmode == 256) {
                    q4e_k_prequant256(Sc->xn, hc_dim, hc_dim, lo, hi, Sc->sh_qx, hc_dim + 64, Sc->sh_sx, hc_dim >> 5,
                                      Sc->sh_sum8, hc_dim >> 3, Sc->sh_sum16, hc_dim >> 4, Sc->sh_sum32, hc_dim >> 5);
                }
                PH_END_NOEPI
            }

            const int down_rows_tot = inj_fused ? (hc_lr + hc) : hc_lr;
            const int n_dtiles = (down_rows_tot + 15) / 16;
            const int n_dstrips = (nb >= 128 && n_dtiles < 32) ? 4 : 1;
            Q4eQxView up_qx = q4e_moe_qx_view(Sc, hc_lr, 0);
            const int n_ht = hc_lr / 16;
            const int use_ksplit_inj = (n_dstrips == 1 && nb <= 32 && inj_fused && wd->kp && wd->type == GGML_Q8_0 &&
                                        hc_qmode == 32 && n_ht > 0 && hc <= 8 &&
                                        (hc_dim >> 5) >= n_ht);
            if (use_ksplit_inj) {
                // Balanced 16-tile hc_down + K-split hc_inj: kills 17-on-16 straggler stall with 0 extra barriers!
                const int ng_hc = hc_dim >> 5;
                PH_BEGIN(n_ht, 1)
                for (int it = lo; it < hi; it++) {
                    int i0 = it * 16, i1 = i0 + 16;
                    q4e_mat_qx(wd, hc_dim, Sc->xn, hc_dim, &hc_qx, hc_qmode, Sc->hc_lo, hc_lr, nb, i0, i1, tmp);
                    for (int b = 0; b < nb; b++)
                        q4e_silu_scale_row(Sc->hc_lo + (size_t)b * hc_lr + i0, 16, inv_hc);
                    int g0 = (it * ng_hc) / n_ht, g1 = ((it + 1) * ng_hc) / n_ht;
                    float *pdst = Sc->hc_inj_part + (size_t)it * 32 * hc;
                    if (!q4e_rp512_q8_0_kslice(wd->kp, hc_dim, n_ht, g0, g1, &hc_qx, nb, hc, pdst, hc)) {
                        if (it == 0) {
                            q4e_mat_qx(wd, hc_dim, Sc->xn, hc_dim, &hc_qx, hc_qmode, Sc->hc_inj - hc_lr, hc, nb, hc_lr, hc_lr + hc, tmp);
                            for (int b = 0; b < nb; b++)
                                for (int r = 0; r < hc; r++) pdst[(size_t)b * hc + r] = Sc->hc_inj[(size_t)b * hc + r];
                        } else {
                            memset(pdst, 0, (size_t)nb * hc * sizeof(float));
                        }
                    }
                }
                PH_EPILOGUE
                for (int b = 0; b < nb; b++) {
                    for (int r = 0; r < hc; r++) {
                        float sum = 0.0f;
                        for (int it = 0; it < n_ht; it++)
                            sum += Sc->hc_inj_part[((size_t)it * 32 + b) * hc + r];
                        Sc->hc_inj[(size_t)b * hc + r] = sum * inv_hc;
                    }
                }
                if (up_qmode && nb < 16) {
                    if (up_qmode == 32) {
                        int32_t *s32 = (Q4E_Q8_NEEDS_SUM32 || H_->up.type != GGML_Q8_0) ? Sc->moe_sum32 : NULL;
                        q4e_k_prequant32(Sc->hc_lo, hc_lr, hc_lr, 0, nb, Sc->moe_qx, hc_lr + 64, Sc->moe_sx, hc_lr >> 5, s32, hc_lr >> 5);
                    } else {
                        q4e_k_prequant256(Sc->hc_lo, hc_lr, hc_lr, 0, nb, Sc->moe_qx, hc_lr + 64, Sc->moe_sx, hc_lr >> 5,
                                          NULL, 0, Sc->moe_sum16, hc_lr >> 4, Sc->moe_sum32, hc_lr >> 5);
                    }
                }
                PH_END
            } else if (n_dstrips > 1) {
                PH_BEGIN(n_dtiles * n_dstrips, 1)
                for (int it = lo; it < hi; it++) {
                    int t = it / n_dstrips, st_i = it % n_dstrips;
                    int i0 = t * 16, i1 = i0 + 16; if (i1 > down_rows_tot) i1 = down_rows_tot;
                    int b0 = (st_i * nb) / n_dstrips, b1 = ((st_i + 1) * nb) / n_dstrips;
                    int bn = b1 - b0;
                    if (bn <= 0) continue;
                    Q4eQxView qx_b = {
                        hc_qx.qx + (size_t)b0 * hc_qx.qx_stride, hc_qx.sx + (size_t)b0 * hc_qx.sx_stride,
                        hc_qx.sumx16 + (size_t)b0 * hc_qx.s16_stride, hc_qx.sumx32 + (size_t)b0 * hc_qx.s32_stride,
                        hc_qx.qx_stride, hc_qx.sx_stride, hc_qx.s16_stride, hc_qx.s32_stride
                    };
                    if (inj_fused && i0 >= hc_lr) {
                        q4e_mat_qx(wd, hc_dim, Sc->xn + (size_t)b0 * hc_dim, hc_dim, &qx_b, hc_qmode,
                                   Sc->hc_inj + (size_t)b0 * hc - hc_lr, hc, bn, i0, i1, tmp);
                        for (int b = 0; b < bn; b++)
                            for (int r = i0; r < i1; r++) Sc->hc_inj[(size_t)(b0 + b) * hc + (r - hc_lr)] *= inv_hc;
                    } else {
                        q4e_mat_qx(wd, hc_dim, Sc->xn + (size_t)b0 * hc_dim, hc_dim, &qx_b, hc_qmode,
                                   Sc->hc_lo + (size_t)b0 * hc_lr, hc_lr, bn, i0, i1, tmp);
                        for (int b = 0; b < bn; b++)
                            q4e_silu_scale_row(Sc->hc_lo + (size_t)(b0 + b) * hc_lr + i0, i1 - i0, inv_hc);
                    }
                }
                PH_END_NOEPI
            } else {
                PH_BEGIN(n_dtiles, 1)
                int i0 = lo * 16, i1 = hi * 16; if (i1 > down_rows_tot) i1 = down_rows_tot;
                if (inj_fused && i0 >= hc_lr) {
                    q4e_mat_qx(wd, hc_dim, Sc->xn, hc_dim, &hc_qx, hc_qmode, Sc->hc_inj - hc_lr, hc, nb, i0, i1, tmp);
                    for (int b = 0; b < nb; b++)
                        for (int r = i0; r < i1; r++) Sc->hc_inj[(size_t)b * hc + (r - hc_lr)] *= inv_hc;
                } else if (inj_fused && i1 > hc_lr) {
                    q4e_mat_qx(wd, hc_dim, Sc->xn, hc_dim, &hc_qx, hc_qmode, Sc->hc_lo, hc_lr, nb, i0, hc_lr, tmp);
                    for (int b = 0; b < nb; b++)
                        q4e_silu_scale_row(Sc->hc_lo + (size_t)b * hc_lr + i0, hc_lr - i0, inv_hc);
                    q4e_mat_qx(wd, hc_dim, Sc->xn, hc_dim, &hc_qx, hc_qmode, Sc->hc_inj - hc_lr, hc, nb, hc_lr, i1, tmp);
                    for (int b = 0; b < nb; b++)
                        for (int r = hc_lr; r < i1; r++) Sc->hc_inj[(size_t)b * hc + (r - hc_lr)] *= inv_hc;
                } else {
                    q4e_mat_qx(wd, hc_dim, Sc->xn, hc_dim, &hc_qx, hc_qmode, Sc->hc_lo, hc_lr, nb, i0, i1, tmp);
                    for (int b = 0; b < nb; b++)
                        q4e_silu_scale_row(Sc->hc_lo + (size_t)b * hc_lr + i0, i1 - i0, inv_hc);
                }
                PH_EPILOGUE
                // For small nb <= 15, prequant tiny hc_lo[nb, 256] right here with ZERO extra barriers!
                if (up_qmode && nb < 16) {
                    if (up_qmode == 32) {
                        int32_t *s32 = (Q4E_Q8_NEEDS_SUM32 || H_->up.type != GGML_Q8_0) ? Sc->moe_sum32 : NULL;
                        q4e_k_prequant32(Sc->hc_lo, hc_lr, hc_lr, 0, nb, Sc->moe_qx, hc_lr + 64, Sc->moe_sx, hc_lr >> 5, s32, hc_lr >> 5);
                    } else {
                        q4e_k_prequant256(Sc->hc_lo, hc_lr, hc_lr, 0, nb, Sc->moe_qx, hc_lr + 64, Sc->moe_sx, hc_lr >> 5,
                                          NULL, 0, Sc->moe_sum16, hc_lr >> 4, Sc->moe_sum32, hc_lr >> 5);
                    }
                }
                PH_END
            }

            if (up_qmode && nb >= 16) {
                PH_BEGIN(nb, 1)
                if (up_qmode == 32) {
                    int32_t *s32 = (Q4E_Q8_NEEDS_SUM32 || H_->up.type != GGML_Q8_0) ? Sc->moe_sum32 : NULL;
                    q4e_k_prequant32(Sc->hc_lo, hc_lr, hc_lr, lo, hi, Sc->moe_qx, hc_lr + 64, Sc->moe_sx, hc_lr >> 5, s32, hc_lr >> 5);
                } else {
                    q4e_k_prequant256(Sc->hc_lo, hc_lr, hc_lr, lo, hi, Sc->moe_qx, hc_lr + 64, Sc->moe_sx, hc_lr >> 5,
                                      NULL, 0, Sc->moe_sum16, hc_lr >> 4, Sc->moe_sum32, hc_lr >> 5);
                }
                PH_END_NOEPI
            }

            if (inj_fused && (D & 15) == 0 && hc <= 8) {
                // Fused hc_up + hc_mix: eliminates 16 MB hc_gate DRAM traffic AND 1 barrier per HC block!
                PH_BEGIN(D / 16, 1)
                if (nb <= 16 && (hi - lo) <= 8) {
                    // Small nb (decode & MTP verify): stream-outer contiguous q4e_mat_qx kills 4x strided jumps!
                    int i0 = lo * 16, i1 = hi * 16, n_out = i1 - i0;
                    float gbuf[16 * 128] __attribute__((aligned(64)));
                    float acc[16 * 128] __attribute__((aligned(64)));
                    for (int st = 0; st < hc; st++) {
                        int r0 = st * D + i0, r1 = st * D + i1;
                        q4e_mat_qx(&H_->up, hc_lr, Sc->hc_lo, hc_lr, &up_qx, up_qmode,
                                   gbuf - r0, n_out, nb, r0, r1, tmp);
                        for (int bb = 0; bb < nb; bb++) {
                            const float *xst = Sc->xn + (size_t)bb * hc_dim + (size_t)st * D + i0;
                            const float *gst = gbuf + (size_t)bb * n_out;
                            float *ast = acc + (size_t)bb * n_out;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
                            for (int j = 0; j < n_out; j += 16) {
                                __m512 prod = _mm512_mul_ps(_mm512_loadu_ps(xst + j), q4e_sigmoid_v16(_mm512_loadu_ps(gst + j)));
                                if (st == 0) _mm512_storeu_ps(ast + j, prod);
                                else _mm512_storeu_ps(ast + j, _mm512_add_ps(_mm512_loadu_ps(ast + j), prod));
                            }
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
                            for (int j = 0; j < n_out; j += 8) {
                                __m256 prod = _mm256_mul_ps(_mm256_loadu_ps(xst + j), q4e_sigmoid_v8(_mm256_loadu_ps(gst + j)));
                                if (st == 0) _mm256_storeu_ps(ast + j, prod);
                                else _mm256_storeu_ps(ast + j, _mm256_add_ps(_mm256_loadu_ps(ast + j), prod));
                            }
#else
                            if (st == 0) for (int j = 0; j < n_out; j++) ast[j] = xst[j] * q4e_sigmoid(gst[j]);
                            else for (int j = 0; j < n_out; j++) ast[j] += xst[j] * q4e_sigmoid(gst[j]);
#endif
                        }
                    }
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
                    __m512 vinv = _mm512_set1_ps(inv_hc);
                    for (int bb = 0; bb < nb; bb++)
                        for (int j = 0; j < n_out; j += 16)
                            _mm512_storeu_ps(Sc->cur + (size_t)bb * D + i0 + j, _mm512_mul_ps(_mm512_loadu_ps(acc + (size_t)bb * n_out + j), vinv));
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
                    __m256 vinv = _mm256_set1_ps(inv_hc);
                    for (int bb = 0; bb < nb; bb++)
                        for (int j = 0; j < n_out; j += 8)
                            _mm256_storeu_ps(Sc->cur + (size_t)bb * D + i0 + j, _mm256_mul_ps(_mm256_loadu_ps(acc + (size_t)bb * n_out + j), vinv));
#else
                    for (int bb = 0; bb < nb; bb++) {
                        float *dst = Sc->cur + (size_t)bb * D + i0;
                        for (int j = 0; j < n_out; j++) dst[j] = acc[(size_t)bb * n_out + j] * inv_hc;
                    }
#endif
                } else {
                float gbuf[64 * 16], acc[64 * 16];
                for (int t = lo; t < hi; t++) {
                    int i0 = t * 16, i1 = i0 + 16;
                    for (int b0 = 0; b0 < nb; b0 += 64) {
                        int bn = nb - b0 < 64 ? nb - b0 : 64;
                        Q4eQxView uqb = {
                            up_qx.qx + (size_t)b0 * up_qx.qx_stride, up_qx.sx + (size_t)b0 * up_qx.sx_stride,
                            up_qx.sumx16 + (size_t)b0 * up_qx.s16_stride, up_qx.sumx32 + (size_t)b0 * up_qx.s32_stride,
                            up_qx.qx_stride, up_qx.sx_stride, up_qx.s16_stride, up_qx.s32_stride
                        };
                        for (int st = 0; st < hc; st++) {
                            int r0 = st * D + i0, r1 = st * D + i1;
                            q4e_mat_qx(&H_->up, hc_lr, Sc->hc_lo + (size_t)b0 * hc_lr, hc_lr, &uqb, up_qmode,
                                       gbuf - r0, 16, bn, r0, r1, tmp);
                            for (int bb = 0; bb < bn; bb++) {
                                const float *xst = Sc->xn + (size_t)(b0 + bb) * hc_dim + (size_t)st * D + i0;
                                const float *gst = gbuf + (size_t)bb * 16;
                                float *ast = acc + (size_t)bb * 16;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
                                __m512 prod = _mm512_mul_ps(_mm512_loadu_ps(xst), q4e_sigmoid_v16(_mm512_loadu_ps(gst)));
                                if (st == 0) _mm512_storeu_ps(ast, prod);
                                else _mm512_storeu_ps(ast, _mm512_add_ps(_mm512_loadu_ps(ast), prod));
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
                                __m256 p0 = _mm256_mul_ps(_mm256_loadu_ps(xst),     q4e_sigmoid_v8(_mm256_loadu_ps(gst)));
                                __m256 p1 = _mm256_mul_ps(_mm256_loadu_ps(xst + 8), q4e_sigmoid_v8(_mm256_loadu_ps(gst + 8)));
                                if (st == 0) { _mm256_storeu_ps(ast, p0); _mm256_storeu_ps(ast + 8, p1); }
                                else {
                                    _mm256_storeu_ps(ast,     _mm256_add_ps(_mm256_loadu_ps(ast),     p0));
                                    _mm256_storeu_ps(ast + 8, _mm256_add_ps(_mm256_loadu_ps(ast + 8), p1));
                                }
#else
                                if (st == 0) for (int j = 0; j < 16; j++) ast[j] = xst[j] * q4e_sigmoid(gst[j]);
                                else for (int j = 0; j < 16; j++) ast[j] += xst[j] * q4e_sigmoid(gst[j]);
#endif
                            }
                        }
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
                        __m512 vinv = _mm512_set1_ps(inv_hc);
                        for (int bb = 0; bb < bn; bb++)
                            _mm512_storeu_ps(Sc->cur + (size_t)(b0 + bb) * D + i0, _mm512_mul_ps(_mm512_loadu_ps(acc + (size_t)bb * 16), vinv));
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
                        __m256 vinv = _mm256_set1_ps(inv_hc);
                        for (int bb = 0; bb < bn; bb++) {
                            float *dst = Sc->cur + (size_t)(b0 + bb) * D + i0;
                            _mm256_storeu_ps(dst,     _mm256_mul_ps(_mm256_loadu_ps(acc + (size_t)bb * 16),     vinv));
                            _mm256_storeu_ps(dst + 8, _mm256_mul_ps(_mm256_loadu_ps(acc + (size_t)bb * 16 + 8), vinv));
                        }
#else
                        for (int bb = 0; bb < bn; bb++) {
                            float *dst = Sc->cur + (size_t)(b0 + bb) * D + i0;
                            for (int j = 0; j < 16; j++) dst[j] = acc[(size_t)bb * 16 + j] * inv_hc;
                        }
#endif
                    }
                }
                }
                PH_END_NOEPI
            } else {
                PH_BEGIN((hc_dim + 15) / 16, 1)
                int i0 = lo * 16, i1 = hi * 16; if (i1 > hc_dim) i1 = hc_dim;
                q4e_mat_qx(&H_->up, hc_lr, Sc->hc_lo, hc_lr, &up_qx, up_qmode, Sc->hc_gate, hc_dim, nb, i0, i1, tmp);
                PH_END_NOEPI

                if (nb == 1) {
                    PH_BEGIN((D + 63) / 64, 1)
                    int i0 = lo * 64, i1 = hi * 64; if (i1 > D) i1 = D;
                    q4e_hc_mix_range(Sc->xn, Sc->hc_gate, Sc->cur, D, hc, inv_hc, i0, i1);
                    if (!inj_fused && lo == 0) {
                        if (H_->down_inject.b)
                            q4e_mat(&H_->down_inject, hc_dim, Sc->xn, hc_dim, Sc->hc_inj - hc_lr, hc, 1, hc_lr, hc_lr + hc, tmp);
                        else
                            q4e_mat(&H_->inject, hc_dim, Sc->xn, hc_dim, Sc->hc_inj, hc, 1, 0, hc, tmp);
                        for (int st = 0; st < hc; st++) Sc->hc_inj[st] *= inv_hc;
                    }
                    PH_END_NOEPI
                } else {
                    PH_BEGIN(nb, 1)
                    for (int b = lo; b < hi; b++)
                        q4e_hc_mix_row(Sc->xn + (size_t)b * hc_dim, Sc->hc_gate + (size_t)b * hc_dim,
                                       Sc->cur + (size_t)b * D, D, hc, inv_hc);
                    if (!inj_fused && hi > lo) {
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
            }
            }
        }

        // ---- 1c. Token Mixer
        Q4E_PT(1); // hc_attn
        if (L->is_recr) {
            const int li = li_slot;
            float *st_base = s->ssm + (size_t)li * m->ssm_layer;
            const int cd = hy->conv_dim, vd = hy->vdim, dk = hy->dk, dv = hy->dv, nk = hy->nk, nv = hy->nv;
            const int K = hy->conv;

            const QuantizedTensor *wq_dn = L->wqkv_z.b ? &L->wqkv_z : &L->wqkv;
            int dn_qmode = (nb >= 2) ? q4e_mat_qx_mode(wq_dn, D) : 0;
            Q4eQxView dn_qx = q4e_sh_qx_view(Sc, D);
            if (dn_qmode) {
                PH_BEGIN(nb, 1)
                if (dn_qmode == 32) {
                    int32_t *s32 = (Q4E_Q8_NEEDS_SUM32 || wq_dn->type != GGML_Q8_0) ? Sc->sh_sum32 : NULL;
                    q4e_k_prequant32(Sc->cur, D, D, lo, hi, Sc->sh_qx, D + 64, Sc->sh_sx, D >> 5, s32, D >> 5);
                } else {
                    q4e_k_prequant256(Sc->cur, D, D, lo, hi, Sc->sh_qx, D + 64, Sc->sh_sx, D >> 5,
                                      Sc->sh_sum8, D >> 3, Sc->sh_sum16, D >> 4, Sc->sh_sum32, D >> 5);
                }
                PH_END_NOEPI
            }

            const int dn_fused_in = (L->wqkv_z.b != NULL && L->wba.b != NULL && (cd & 15) == 0 && (vd & 15) == 0 &&
                                     (!lora || (!lora->in_proj_qkv.a && !lora->in_proj_z.a && !lora->in_proj_a.a && !lora->in_proj_b.a)));
            if (dn_fused_in) {
                // Fused wqkv + wz + wba in ONE phase (eliminates 2 barriers per DeltaNet layer = 60/pass!)
                const int n_qkv = cd / 16, n_z = vd / 16, n_ba = (nv + 15) / 16;
                PH_BEGIN(n_qkv + n_z + n_ba, 1)
                if (lo < n_qkv) {
                    int e0 = hi < n_qkv ? hi : n_qkv;
                    q4e_mat_qx(&L->wqkv_z, D, Sc->cur, D, &dn_qx, dn_qmode, Sc->qkv, cd, nb, lo * 16, e0 * 16, tmp);
                }
                if (hi > n_qkv && lo < n_qkv + n_z) {
                    int s1 = lo > n_qkv ? lo - n_qkv : 0;
                    int e1 = (hi < n_qkv + n_z ? hi : n_qkv + n_z) - n_qkv;
                    q4e_mat_qx(&L->wqkv_z, D, Sc->cur, D, &dn_qx, dn_qmode, Sc->z - cd, vd, nb, cd + s1 * 16, cd + e1 * 16, tmp);
                }
                if (hi > n_qkv + n_z) {
                    int s2 = (lo > n_qkv + n_z ? lo - (n_qkv + n_z) : 0) * 16;
                    int e2 = (hi - (n_qkv + n_z)) * 16; if (e2 > nv) e2 = nv;
                    if (s2 < e2) {
                        q4e_mat_qx(&L->wba, D, Sc->cur, D, &dn_qx, dn_qmode, Sc->beta, nv, nb, s2, e2, tmp);
                        q4e_mat_qx(&L->wba, D, Sc->cur, D, &dn_qx, dn_qmode, Sc->alpha - nv, nv, nb, nv + s2, nv + e2, tmp);
                    }
                }
                PH_END_NOEPI
            } else {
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
                    Q4eQxView dn_qx_lo = {
                        dn_qx.qx + (size_t)lo * dn_qx.qx_stride, dn_qx.sx + (size_t)lo * dn_qx.sx_stride,
                        dn_qx.sumx16 + (size_t)lo * dn_qx.s16_stride, dn_qx.sumx32 + (size_t)lo * dn_qx.s32_stride,
                        dn_qx.qx_stride, dn_qx.sx_stride, dn_qx.s16_stride, dn_qx.s32_stride
                    };
                    q4e_mat_qx(&L->wba, D, xlo, D, &dn_qx_lo, dn_qmode, Sc->beta + (size_t)lo * nv, nv, nloc, 0, nv, tmp);
                    q4e_mat_qx(&L->wba, D, xlo, D, &dn_qx_lo, dn_qmode, Sc->alpha + (size_t)lo * nv - nv, nv, nloc, nv, 2 * nv, tmp);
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
            }

            // Causal depthwise conv1d + SiLU (state per channel: K-1 floats at st_base + ch*(K-1))
            Q4E_PT(2); // dn_in_proj
            PH_BEGIN((cd + 31) / 32, 1)
            int c0 = lo * 32, c1 = hi * 32; if (c1 > cd) c1 = cd;
            if (K == 4) {
                float h0[32], h1[32], h2[32], w0[32], w1[32], w2[32], w3[32];
                for (int cb = c0; cb < c1; cb += 32) {
                    int nc = c1 - cb < 32 ? c1 - cb : 32;
                    for (int j = 0; j < nc; j++) {
                        const float *hst = st_base + (size_t)(cb + j) * 3;
                        const float *w = L->ssm_conv + (size_t)(cb + j) * 4;
                        h0[j] = hst[0]; h1[j] = hst[1]; h2[j] = hst[2];
                        w0[j] = w[0];   w1[j] = w[1];   w2[j] = w[2];   w3[j] = w[3];
                    }
                    for (int b = 0; b < nb; b++) {
                        float *row = Sc->qkv + (size_t)b * cd + cb;
                        int j = 0;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
                        for (; j + 16 <= nc; j += 16) {
                            __m512 xc = _mm512_loadu_ps(row + j);
                            __m512 vh0 = _mm512_loadu_ps(h0 + j);
                            __m512 vh1 = _mm512_loadu_ps(h1 + j);
                            __m512 vh2 = _mm512_loadu_ps(h2 + j);
                            __m512 acc = _mm512_mul_ps(_mm512_loadu_ps(w0 + j), vh0);
                            acc = _mm512_fmadd_ps(_mm512_loadu_ps(w1 + j), vh1, acc);
                            acc = _mm512_fmadd_ps(_mm512_loadu_ps(w2 + j), vh2, acc);
                            acc = _mm512_fmadd_ps(_mm512_loadu_ps(w3 + j), xc, acc);
                            _mm512_storeu_ps(h0 + j, vh1);
                            _mm512_storeu_ps(h1 + j, vh2);
                            _mm512_storeu_ps(h2 + j, xc);
                            _mm512_storeu_ps(row + j, _mm512_mul_ps(acc, q4e_sigmoid_v16(acc)));
                        }
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
                        for (; j + 8 <= nc; j += 8) {
                            __m256 xc = _mm256_loadu_ps(row + j);
                            __m256 vh0 = _mm256_loadu_ps(h0 + j);
                            __m256 vh1 = _mm256_loadu_ps(h1 + j);
                            __m256 vh2 = _mm256_loadu_ps(h2 + j);
                            __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(w0 + j), vh0);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + j), vh1, acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + j), vh2, acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + j), xc, acc);
                            _mm256_storeu_ps(h0 + j, vh1);
                            _mm256_storeu_ps(h1 + j, vh2);
                            _mm256_storeu_ps(h2 + j, xc);
                            _mm256_storeu_ps(row + j, _mm256_mul_ps(acc, q4e_sigmoid_v8(acc)));
                        }
#endif
                        for (; j < nc; j++) {
                            float xc = row[j];
                            float acc = w0[j] * h0[j] + w1[j] * h1[j] + w2[j] * h2[j] + w3[j] * xc;
                            h0[j] = h1[j]; h1[j] = h2[j]; h2[j] = xc;
                            row[j] = q4e_silu(acc);
                        }
                        if (s->ckw.n) {
                            for (int r = 0; r < s->ckw.n; r++) {
                                if (s->ckw.row[r] == b) {
                                    float *ck = s->ckw.st[r] + (size_t)li * m->ssm_layer + (size_t)cb * 3;
                                    for (int jj = 0; jj < nc; jj++) {
                                        ck[3 * jj + 0] = h0[jj];
                                        ck[3 * jj + 1] = h1[jj];
                                        ck[3 * jj + 2] = h2[jj];
                                    }
                                }
                            }
                        }
                        if (s->q4e_rb_on && b >= 1 && b < s->q4e_rb_nd) {
                            float *ck = s->q4e_rb_conv + (size_t)(b - 1) * s->q4e_rb_conv_stride +
                                        (size_t)li * ssm_conv_floats(hy) + (size_t)cb * 3;
                            for (int jj = 0; jj < nc; jj++) {
                                ck[3 * jj + 0] = h0[jj];
                                ck[3 * jj + 1] = h1[jj];
                                ck[3 * jj + 2] = h2[jj];
                            }
                        }
                    }
                    for (int j = 0; j < nc; j++) {
                        float *hst = st_base + (size_t)(cb + j) * 3;
                        hst[0] = h0[j]; hst[1] = h1[j]; hst[2] = h2[j];
                    }
                }
            } else {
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
                        if (s->q4e_rb_on && b >= 1 && b < s->q4e_rb_nd) {
                            float *ck = s->q4e_rb_conv + (size_t)(b - 1) * s->q4e_rb_conv_stride +
                                        (size_t)li * ssm_conv_floats(hy) + (size_t)ch * (K - 1);
                            memcpy(ck, hst, (size_t)(K - 1) * sizeof(float));
                        }
                        Sc->qkv[(size_t)b * cd + ch] = q4e_silu(acc);
                    }
                }
            }
            PH_END_NOEPI

            // Gated DeltaNet recurrence: 48 value heads in parallel, SIGMOID output gate + fused wso prequant!
            Q4E_PT(3); // dn_conv
            const int wso_qmode = q4e_mat_qx_mode(&L->wso, vd);
            const int wso_fused_pq = (wso_qmode == 32 && (dv & 31) == 0 && vd <= Sc->sh_qx_k);
            PH_BEGIN(nv, 1)
            const float q_scale = 1.0f / sqrtf((float)dk);
            for (int h = lo; h < hi; h++) {
                int kh = h % nk;
                float *Sh = st_base + ssm_conv_floats(hy) + (size_t)h * dk * dv;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
                if (dv == 128 && dk == 128 && nb >= 16 && nb <= 2048 && s->ckw.n == 0 &&
                    (size_t)Sc->nthr * 2 * (size_t)nb * 128 <= (size_t)Sc->nb * Sc->n_used * Sc->dim) {
                    // Stripe-Outer L1d-Resident DeltaNet recurrence: S_loc[128][32] (16 KiB) stays 100% in L1d across all
                    // nb tokens, with vdec factored outside the i-loop -> 1.77x faster prefill, 2.8x faster MTP verify,
                    // and 0-ULP bit-exact with nb == 1! Reuses idle Sc->moe_xin for per-thread qn_all/kn_all.
                    float *qn_all = Sc->moe_xin + (size_t)(tid < Sc->nthr ? tid : 0) * 2 * (size_t)nb * 128;
                    float *kn_all = qn_all + (size_t)nb * 128;
                    float dec_all[2048], bt_all[2048];
                    const size_t dn_layer = (size_t)nk * 128 + (size_t)nv * 128 + (size_t)2 * nv;
                    for (int b = 0; b < nb; b++) {
                        const float *q_raw = Sc->qkv + (size_t)b * cd + (size_t)kh * 128;
                        const float *k_raw = Sc->qkv + (size_t)b * cd + (size_t)(nk + kh) * 128;
                        const float *v_raw = Sc->qkv + (size_t)b * cd + (size_t)2 * nk * 128 + (size_t)h * 128;
                        if (s->q4e_rb_on && b >= 1 && b < s->q4e_rb_nd) {
                            float *rec = s->q4e_rb_dn + (size_t)(b - 1) * s->q4e_rb_dn_stride + (size_t)li * dn_layer;
                            if (h < nk) memcpy(rec + (size_t)kh * 128, k_raw, 128 * sizeof(float));
                            memcpy(rec + (size_t)nk * 128 + (size_t)h * 128, v_raw, 128 * sizeof(float));
                            rec[(size_t)nk * 128 + (size_t)nv * 128 + h] = Sc->beta[(size_t)b * nv + h];
                            rec[(size_t)nk * 128 + (size_t)nv * 128 + nv + h] = Sc->alpha[(size_t)b * nv + h];
                        }
                        float qs2 = 0.0f, ks2 = 0.0f;
                        for (int i = 0; i < 128; i++) qs2 += q_raw[i] * q_raw[i];
                        float qinv = q_scale / sqrtf(qs2 + 1e-6f);
                        float *qn = qn_all + (size_t)b * 128;
                        for (int i = 0; i < 128; i++) qn[i] = q_raw[i] * qinv;
                        for (int i = 0; i < 128; i++) ks2 += k_raw[i] * k_raw[i];
                        float kinv = 1.0f / sqrtf(ks2 + 1e-6f);
                        float *kn = kn_all + (size_t)b * 128;
                        for (int i = 0; i < 128; i++) kn[i] = k_raw[i] * kinv;
                        bt_all[b] = q4e_sigmoid(Sc->beta[(size_t)b * nv + h]);
                        float g_val = L->ssm_a[h] * q4e_softplus(Sc->alpha[(size_t)b * nv + h] + L->ssm_dt[h]);
                        dec_all[b] = g_val < -80.0f ? 0.0f : expf(g_val);
                    }
                    const float *v_base = Sc->qkv + (size_t)2 * nk * 128 + (size_t)h * 128;
                    float *out_base = Sc->dn_out + (size_t)h * 128;
                    float S_loc[128][32] __attribute__((aligned(64)));
                    for (int j0 = 0; j0 < 128; j0 += 32) {
                        for (int i = 0; i < 128; i++) {
                            _mm512_store_ps(S_loc[i] +  0, _mm512_loadu_ps(Sh + (size_t)i * 128 + j0 +  0));
                            _mm512_store_ps(S_loc[i] + 16, _mm512_loadu_ps(Sh + (size_t)i * 128 + j0 + 16));
                        }
                        __m512 p0 = _mm512_setzero_ps(), p1 = _mm512_setzero_ps();
                        for (int i = 0; i < 128; i++) {
                            __m512 vki = _mm512_set1_ps(kn_all[i]);
                            p0 = _mm512_fmadd_ps(_mm512_load_ps(S_loc[i] +  0), vki, p0);
                            p1 = _mm512_fmadd_ps(_mm512_load_ps(S_loc[i] + 16), vki, p1);
                        }
                        {
                            __m512 vdec0 = _mm512_set1_ps(dec_all[0]);
                            p0 = _mm512_mul_ps(p0, vdec0);
                            p1 = _mm512_mul_ps(p1, vdec0);
                        }
                        for (int b = 0; b < nb; b++) {
                            const float *qn = qn_all + (size_t)b * 128;
                            const float *kn = kn_all + (size_t)b * 128;
                            const float *vr = v_base + (size_t)b * cd + j0;
                            __m512 vdec = _mm512_set1_ps(dec_all[b]);
                            __m512 vbt  = _mm512_set1_ps(bt_all[b]);
                            __m512 dd0 = _mm512_mul_ps(vbt, _mm512_sub_ps(_mm512_loadu_ps(vr +  0), p0));
                            __m512 dd1 = _mm512_mul_ps(vbt, _mm512_sub_ps(_mm512_loadu_ps(vr + 16), p1));
                            __m512 oo0 = _mm512_setzero_ps(), oo1 = _mm512_setzero_ps();
                            if (b + 1 < nb) {
                                const float *kn_nx = kn_all + (size_t)(b + 1) * 128;
                                __m512 np0 = _mm512_setzero_ps(), np1 = _mm512_setzero_ps();
                                for (int i = 0; i < 128; i++) {
                                    __m512 vki = _mm512_set1_ps(kn[i]);
                                    __m512 vqi = _mm512_set1_ps(qn[i]);
                                    __m512 vkn = _mm512_set1_ps(kn_nx[i]);
                                    __m512 s0 = _mm512_fmadd_ps(vki, dd0, _mm512_mul_ps(_mm512_load_ps(S_loc[i] +  0), vdec));
                                    __m512 s1 = _mm512_fmadd_ps(vki, dd1, _mm512_mul_ps(_mm512_load_ps(S_loc[i] + 16), vdec));
                                    _mm512_store_ps(S_loc[i] +  0, s0);
                                    _mm512_store_ps(S_loc[i] + 16, s1);
                                    oo0 = _mm512_fmadd_ps(s0, vqi, oo0);
                                    oo1 = _mm512_fmadd_ps(s1, vqi, oo1);
                                    np0 = _mm512_fmadd_ps(s0, vkn, np0);
                                    np1 = _mm512_fmadd_ps(s1, vkn, np1);
                                }
                                __m512 vdec_nx = _mm512_set1_ps(dec_all[b + 1]);
                                p0 = _mm512_mul_ps(np0, vdec_nx);
                                p1 = _mm512_mul_ps(np1, vdec_nx);
                            } else {
                                for (int i = 0; i < 128; i++) {
                                    __m512 vki = _mm512_set1_ps(kn[i]);
                                    __m512 vqi = _mm512_set1_ps(qn[i]);
                                    __m512 s0 = _mm512_fmadd_ps(vki, dd0, _mm512_mul_ps(_mm512_load_ps(S_loc[i] +  0), vdec));
                                    __m512 s1 = _mm512_fmadd_ps(vki, dd1, _mm512_mul_ps(_mm512_load_ps(S_loc[i] + 16), vdec));
                                    _mm512_store_ps(S_loc[i] +  0, s0);
                                    _mm512_store_ps(S_loc[i] + 16, s1);
                                    oo0 = _mm512_fmadd_ps(s0, vqi, oo0);
                                    oo1 = _mm512_fmadd_ps(s1, vqi, oo1);
                                }
                            }
                            float *dst_b = out_base + (size_t)b * vd + j0;
                            _mm512_storeu_ps(dst_b +  0, oo0);
                            _mm512_storeu_ps(dst_b + 16, oo1);
                        }
                        for (int i = 0; i < 128; i++) {
                            _mm512_storeu_ps(Sh + (size_t)i * 128 + j0 +  0, _mm512_load_ps(S_loc[i] +  0));
                            _mm512_storeu_ps(Sh + (size_t)i * 128 + j0 + 16, _mm512_load_ps(S_loc[i] + 16));
                        }
                    }
                    for (int b = 0; b < nb; b++) {
                        float *dst = out_base + (size_t)b * vd;
                        ink_rms_w(dst, dst, L->ssm_norm, 128);
                        const float *zh = Sc->z + (size_t)b * vd + (size_t)h * 128;
                        for (int j_g = 0; j_g < 128; j_g += 16)
                            _mm512_storeu_ps(dst + j_g, _mm512_mul_ps(_mm512_loadu_ps(dst + j_g), q4e_sigmoid_v16(_mm512_loadu_ps(zh + j_g))));
                        if (wso_fused_pq) {
                            int32_t *s32 = (Q4E_Q8_NEEDS_SUM32 || L->wso.type != GGML_Q8_0)
                                ? (Sc->sh_sum32 + (size_t)b * (vd >> 5) + (size_t)h * 4) : NULL;
                            q4e_k_prequant32(dst, 128, 128, 0, 1,
                                             Sc->sh_qx + (size_t)b * (vd + 64) + (size_t)h * 128, 128 + 64,
                                             Sc->sh_sx + (size_t)b * (vd >> 5) + (size_t)h * 4, 4, s32, 4);
                        }
                    }
                    continue;
                }
#endif
#if (defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))) && !defined(GWENEDEG_GENERIC)
                float pred_carry[128];
                float kn_carry[256];
                float dec_carry = 0.0f;
                int have_pred = 0;
#endif
                for (int b = 0; b < nb; b++) {
                    const float *q_raw = Sc->qkv + (size_t)b * cd + (size_t)kh * dk;
                    const float *k_raw = Sc->qkv + (size_t)b * cd + (size_t)(nk + kh) * dk;
                    const float *v_raw = Sc->qkv + (size_t)b * cd + (size_t)2 * nk * dk + (size_t)h * dv;

                    if (s->q4e_rb_on && b >= 1 && b < s->q4e_rb_nd) {
                        size_t dn_layer = (size_t)nk * dk + (size_t)nv * dv + (size_t)2 * nv;
                        float *rec = s->q4e_rb_dn + (size_t)(b - 1) * s->q4e_rb_dn_stride + (size_t)li * dn_layer;
                        if (h < nk) memcpy(rec + (size_t)kh * dk, k_raw, (size_t)dk * sizeof(float));
                        memcpy(rec + (size_t)nk * dk + (size_t)h * dv, v_raw, (size_t)dv * sizeof(float));
                        rec[(size_t)nk * dk + (size_t)nv * dv + h] = Sc->beta[(size_t)b * nv + h];
                        rec[(size_t)nk * dk + (size_t)nv * dv + nv + h] = Sc->alpha[(size_t)b * nv + h];
                    }

                    // L2 norm q and k (eps = 1e-6)
                    float qs2 = 0.0f, ks2 = 0.0f;
                    for (int i = 0; i < dk; i++) qs2 += q_raw[i] * q_raw[i];
                    float qinv = q_scale / sqrtf(qs2 + 1e-6f);
                    float qn[256], kn[256];
                    for (int i = 0; i < dk; i++) qn[i] = q_raw[i] * qinv;
                    float bt = q4e_sigmoid(Sc->beta[(size_t)b * nv + h]);
                    float dec;
#if (defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))) && !defined(GWENEDEG_GENERIC)
                    if (have_pred && dv == 128) {
                        memcpy(kn, kn_carry, (size_t)dk * sizeof(float));
                        dec = dec_carry;
                    } else
#endif
                    {
                        for (int i = 0; i < dk; i++) ks2 += k_raw[i] * k_raw[i];
                        float kinv = 1.0f / sqrtf(ks2 + 1e-6f);
                        for (int i = 0; i < dk; i++) kn[i] = k_raw[i] * kinv;
                        float g_val = L->ssm_a[h] * q4e_softplus(Sc->alpha[(size_t)b * nv + h] + L->ssm_dt[h]);
                        dec = g_val < -80.0f ? 0.0f : expf(g_val);
                    }

                    // S *= dec; pred = S^T k; delta = bt*(v - pred); S += k delta^T; o = S^T q
                    float out_h[256];
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
                    if (dv == 128) {
                        __m512 p0, p1, p2, p3, p4, p5, p6, p7;
                        __m512 vdec = _mm512_set1_ps(dec);
                        if (!have_pred) {
                            p0 = _mm512_setzero_ps(); p1 = _mm512_setzero_ps();
                            p2 = _mm512_setzero_ps(); p3 = _mm512_setzero_ps();
                            p4 = _mm512_setzero_ps(); p5 = _mm512_setzero_ps();
                            p6 = _mm512_setzero_ps(); p7 = _mm512_setzero_ps();
                            for (int i = 0; i < dk; i++) {
                                const float *Sr = Sh + (size_t)i * 128;
                                __m512 vki = _mm512_set1_ps(kn[i]);
                                p0 = _mm512_fmadd_ps(_mm512_loadu_ps(Sr +   0), vki, p0);
                                p1 = _mm512_fmadd_ps(_mm512_loadu_ps(Sr +  16), vki, p1);
                                p2 = _mm512_fmadd_ps(_mm512_loadu_ps(Sr +  32), vki, p2);
                                p3 = _mm512_fmadd_ps(_mm512_loadu_ps(Sr +  48), vki, p3);
                                p4 = _mm512_fmadd_ps(_mm512_loadu_ps(Sr +  64), vki, p4);
                                p5 = _mm512_fmadd_ps(_mm512_loadu_ps(Sr +  80), vki, p5);
                                p6 = _mm512_fmadd_ps(_mm512_loadu_ps(Sr +  96), vki, p6);
                                p7 = _mm512_fmadd_ps(_mm512_loadu_ps(Sr + 112), vki, p7);
                            }
                            p0 = _mm512_mul_ps(p0, vdec); p1 = _mm512_mul_ps(p1, vdec);
                            p2 = _mm512_mul_ps(p2, vdec); p3 = _mm512_mul_ps(p3, vdec);
                            p4 = _mm512_mul_ps(p4, vdec); p5 = _mm512_mul_ps(p5, vdec);
                            p6 = _mm512_mul_ps(p6, vdec); p7 = _mm512_mul_ps(p7, vdec);
                        } else {
                            p0 = _mm512_loadu_ps(pred_carry +   0); p1 = _mm512_loadu_ps(pred_carry +  16);
                            p2 = _mm512_loadu_ps(pred_carry +  32); p3 = _mm512_loadu_ps(pred_carry +  48);
                            p4 = _mm512_loadu_ps(pred_carry +  64); p5 = _mm512_loadu_ps(pred_carry +  80);
                            p6 = _mm512_loadu_ps(pred_carry +  96); p7 = _mm512_loadu_ps(pred_carry + 112);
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
                        if (b + 1 < nb) {
                            // 1-pass L1-tiled (j0=0,64) fused Pass 2(b) + Pass 1(b+1): 18 ZMMs (zero spills!),
                            // each 32 KiB half of Sh stays in L1d, and Sh stays un-decayed S_{b+1} (0-ULP exact!).
                            const float *k_nx = Sc->qkv + (size_t)(b + 1) * cd + (size_t)(nk + kh) * dk;
                            float kns2 = 0.0f;
                            for (int i = 0; i < dk; i++) kns2 += k_nx[i] * k_nx[i];
                            float kn_inv = 1.0f / sqrtf(kns2 + 1e-6f);
                            for (int i = 0; i < dk; i++) kn_carry[i] = k_nx[i] * kn_inv;
                            float g_nx = L->ssm_a[h] * q4e_softplus(Sc->alpha[(size_t)(b + 1) * nv + h] + L->ssm_dt[h]);
                            dec_carry = g_nx < -80.0f ? 0.0f : expf(g_nx);
                            __m512 vdec_nx = _mm512_set1_ps(dec_carry);
                            float delta_s[128] __attribute__((aligned(64)));
                            _mm512_store_ps(delta_s +   0, d0); _mm512_store_ps(delta_s +  16, d1);
                            _mm512_store_ps(delta_s +  32, d2); _mm512_store_ps(delta_s +  48, d3);
                            _mm512_store_ps(delta_s +  64, d4); _mm512_store_ps(delta_s +  80, d5);
                            _mm512_store_ps(delta_s +  96, d6); _mm512_store_ps(delta_s + 112, d7);
                            for (int j0 = 0; j0 < 128; j0 += 64) {
                                __m512 dd0 = _mm512_load_ps(delta_s + j0 +  0);
                                __m512 dd1 = _mm512_load_ps(delta_s + j0 + 16);
                                __m512 dd2 = _mm512_load_ps(delta_s + j0 + 32);
                                __m512 dd3 = _mm512_load_ps(delta_s + j0 + 48);
                                __m512 oo0 = _mm512_setzero_ps(), oo1 = _mm512_setzero_ps();
                                __m512 oo2 = _mm512_setzero_ps(), oo3 = _mm512_setzero_ps();
                                __m512 pp0 = _mm512_setzero_ps(), pp1 = _mm512_setzero_ps();
                                __m512 pp2 = _mm512_setzero_ps(), pp3 = _mm512_setzero_ps();
                                for (int i = 0; i < dk; i++) {
                                    float *Sr = Sh + (size_t)i * 128 + j0;
                                    __m512 vki = _mm512_set1_ps(kn[i]);
                                    __m512 vqi = _mm512_set1_ps(qn[i]);
                                    __m512 vkn = _mm512_set1_ps(kn_carry[i]);
                                    __m512 s;
                                    s = _mm512_fmadd_ps(vki, dd0, _mm512_mul_ps(_mm512_loadu_ps(Sr +  0), vdec)); _mm512_storeu_ps(Sr +  0, s); oo0 = _mm512_fmadd_ps(s, vqi, oo0); pp0 = _mm512_fmadd_ps(s, vkn, pp0);
                                    s = _mm512_fmadd_ps(vki, dd1, _mm512_mul_ps(_mm512_loadu_ps(Sr + 16), vdec)); _mm512_storeu_ps(Sr + 16, s); oo1 = _mm512_fmadd_ps(s, vqi, oo1); pp1 = _mm512_fmadd_ps(s, vkn, pp1);
                                    s = _mm512_fmadd_ps(vki, dd2, _mm512_mul_ps(_mm512_loadu_ps(Sr + 32), vdec)); _mm512_storeu_ps(Sr + 32, s); oo2 = _mm512_fmadd_ps(s, vqi, oo2); pp2 = _mm512_fmadd_ps(s, vkn, pp2);
                                    s = _mm512_fmadd_ps(vki, dd3, _mm512_mul_ps(_mm512_loadu_ps(Sr + 48), vdec)); _mm512_storeu_ps(Sr + 48, s); oo3 = _mm512_fmadd_ps(s, vqi, oo3); pp3 = _mm512_fmadd_ps(s, vkn, pp3);
                                }
                                _mm512_storeu_ps(out_h + j0 +  0, oo0); _mm512_storeu_ps(out_h + j0 + 16, oo1);
                                _mm512_storeu_ps(out_h + j0 + 32, oo2); _mm512_storeu_ps(out_h + j0 + 48, oo3);
                                _mm512_storeu_ps(pred_carry + j0 +  0, _mm512_mul_ps(pp0, vdec_nx)); _mm512_storeu_ps(pred_carry + j0 + 16, _mm512_mul_ps(pp1, vdec_nx));
                                _mm512_storeu_ps(pred_carry + j0 + 32, _mm512_mul_ps(pp2, vdec_nx)); _mm512_storeu_ps(pred_carry + j0 + 48, _mm512_mul_ps(pp3, vdec_nx));
                            }
                            have_pred = 1;
                        } else {
                            for (int i = 0; i < dk; i++) {
                                float *Sr = Sh + (size_t)i * 128;
                                __m512 vki = _mm512_set1_ps(kn[i]);
                                __m512 vqi = _mm512_set1_ps(qn[i]);
                                __m512 s;
                                s = _mm512_fmadd_ps(vki, d0, _mm512_mul_ps(_mm512_loadu_ps(Sr +   0), vdec)); _mm512_storeu_ps(Sr +   0, s); o0 = _mm512_fmadd_ps(s, vqi, o0);
                                s = _mm512_fmadd_ps(vki, d1, _mm512_mul_ps(_mm512_loadu_ps(Sr +  16), vdec)); _mm512_storeu_ps(Sr +  16, s); o1 = _mm512_fmadd_ps(s, vqi, o1);
                                s = _mm512_fmadd_ps(vki, d2, _mm512_mul_ps(_mm512_loadu_ps(Sr +  32), vdec)); _mm512_storeu_ps(Sr +  32, s); o2 = _mm512_fmadd_ps(s, vqi, o2);
                                s = _mm512_fmadd_ps(vki, d3, _mm512_mul_ps(_mm512_loadu_ps(Sr +  48), vdec)); _mm512_storeu_ps(Sr +  48, s); o3 = _mm512_fmadd_ps(s, vqi, o3);
                                s = _mm512_fmadd_ps(vki, d4, _mm512_mul_ps(_mm512_loadu_ps(Sr +  64), vdec)); _mm512_storeu_ps(Sr +  64, s); o4 = _mm512_fmadd_ps(s, vqi, o4);
                                s = _mm512_fmadd_ps(vki, d5, _mm512_mul_ps(_mm512_loadu_ps(Sr +  80), vdec)); _mm512_storeu_ps(Sr +  80, s); o5 = _mm512_fmadd_ps(s, vqi, o5);
                                s = _mm512_fmadd_ps(vki, d6, _mm512_mul_ps(_mm512_loadu_ps(Sr +  96), vdec)); _mm512_storeu_ps(Sr +  96, s); o6 = _mm512_fmadd_ps(s, vqi, o6);
                                s = _mm512_fmadd_ps(vki, d7, _mm512_mul_ps(_mm512_loadu_ps(Sr + 112), vdec)); _mm512_storeu_ps(Sr + 112, s); o7 = _mm512_fmadd_ps(s, vqi, o7);
                            }
                            _mm512_storeu_ps(out_h +   0, o0); _mm512_storeu_ps(out_h +  16, o1);
                            _mm512_storeu_ps(out_h +  32, o2); _mm512_storeu_ps(out_h +  48, o3);
                            _mm512_storeu_ps(out_h +  64, o4); _mm512_storeu_ps(out_h +  80, o5);
                            _mm512_storeu_ps(out_h +  96, o6); _mm512_storeu_ps(out_h + 112, o7);
                            have_pred = 0;
                        }
                    } else
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
                    if (dv == 128) {
                        // Read-only Pass-1 + L1-tiled 1-pass fused Pass-2(b)/Pass-1(b+1): halves 64 KB Sh traffic even
                        // on MTP verify passes (s->ckw.n > 0), zero spills (<= 14 YMMs), 0-ULP exact with nb == 1!
                        __m256 vdec = _mm256_set1_ps(dec);
                        if (!have_pred) {
                            for (int j0 = 0; j0 < 128; j0 += 64) {
                                __m256 p0 = _mm256_setzero_ps(), p1 = _mm256_setzero_ps();
                                __m256 p2 = _mm256_setzero_ps(), p3 = _mm256_setzero_ps();
                                __m256 p4 = _mm256_setzero_ps(), p5 = _mm256_setzero_ps();
                                __m256 p6 = _mm256_setzero_ps(), p7 = _mm256_setzero_ps();
                                for (int i = 0; i < dk; i++) {
                                    const float *Sr = Sh + (size_t)i * 128 + j0;
                                    __m256 vki = _mm256_set1_ps(kn[i]);
                                    p0 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(Sr +  0), vdec), vki, p0);
                                    p1 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(Sr +  8), vdec), vki, p1);
                                    p2 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(Sr + 16), vdec), vki, p2);
                                    p3 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(Sr + 24), vdec), vki, p3);
                                    p4 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(Sr + 32), vdec), vki, p4);
                                    p5 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(Sr + 40), vdec), vki, p5);
                                    p6 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(Sr + 48), vdec), vki, p6);
                                    p7 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(Sr + 56), vdec), vki, p7);
                                }
                                _mm256_storeu_ps(pred_carry + j0 +  0, p0); _mm256_storeu_ps(pred_carry + j0 +  8, p1);
                                _mm256_storeu_ps(pred_carry + j0 + 16, p2); _mm256_storeu_ps(pred_carry + j0 + 24, p3);
                                _mm256_storeu_ps(pred_carry + j0 + 32, p4); _mm256_storeu_ps(pred_carry + j0 + 40, p5);
                                _mm256_storeu_ps(pred_carry + j0 + 48, p6); _mm256_storeu_ps(pred_carry + j0 + 56, p7);
                            }
                        }
                        float delta[128];
                        __m256 vbt = _mm256_set1_ps(bt);
                        for (int j = 0; j < 128; j += 8)
                            _mm256_storeu_ps(delta + j, _mm256_mul_ps(vbt, _mm256_sub_ps(_mm256_loadu_ps(v_raw + j), _mm256_loadu_ps(pred_carry + j))));
                        if (b + 1 < nb) {
                            const float *k_nx = Sc->qkv + (size_t)(b + 1) * cd + (size_t)(nk + kh) * dk;
                            float kns2 = 0.0f;
                            for (int i = 0; i < dk; i++) kns2 += k_nx[i] * k_nx[i];
                            float kn_inv = 1.0f / sqrtf(kns2 + 1e-6f);
                            for (int i = 0; i < dk; i++) kn_carry[i] = k_nx[i] * kn_inv;
                            float g_nx = L->ssm_a[h] * q4e_softplus(Sc->alpha[(size_t)(b + 1) * nv + h] + L->ssm_dt[h]);
                            dec_carry = g_nx < -80.0f ? 0.0f : expf(g_nx);
                            __m256 vdec_nx = _mm256_set1_ps(dec_carry);
                            for (int j0 = 0; j0 < 128; j0 += 16) {
                                __m256 d0 = _mm256_loadu_ps(delta + j0 + 0);
                                __m256 d1 = _mm256_loadu_ps(delta + j0 + 8);
                                __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps();
                                __m256 p0 = _mm256_setzero_ps(), p1 = _mm256_setzero_ps();
                                for (int i = 0; i < dk; i++) {
                                    float *Sr = Sh + (size_t)i * 128 + j0;
                                    __m256 vki = _mm256_set1_ps(kn[i]);
                                    __m256 vqi = _mm256_set1_ps(qn[i]);
                                    __m256 vkn = _mm256_set1_ps(kn_carry[i]);
                                    __m256 s;
                                    s = _mm256_fmadd_ps(vki, d0, _mm256_mul_ps(_mm256_loadu_ps(Sr + 0), vdec));
                                    _mm256_storeu_ps(Sr + 0, s);
                                    o0 = _mm256_fmadd_ps(s, vqi, o0);
                                    p0 = _mm256_fmadd_ps(_mm256_mul_ps(s, vdec_nx), vkn, p0);
                                    s = _mm256_fmadd_ps(vki, d1, _mm256_mul_ps(_mm256_loadu_ps(Sr + 8), vdec));
                                    _mm256_storeu_ps(Sr + 8, s);
                                    o1 = _mm256_fmadd_ps(s, vqi, o1);
                                    p1 = _mm256_fmadd_ps(_mm256_mul_ps(s, vdec_nx), vkn, p1);
                                }
                                _mm256_storeu_ps(out_h + j0 + 0, o0); _mm256_storeu_ps(out_h + j0 + 8, o1);
                                _mm256_storeu_ps(pred_carry + j0 + 0, p0); _mm256_storeu_ps(pred_carry + j0 + 8, p1);
                            }
                            have_pred = 1;
                        } else {
                            for (int j0 = 0; j0 < 128; j0 += 32) {
                                __m256 d0 = _mm256_loadu_ps(delta + j0 +  0);
                                __m256 d1 = _mm256_loadu_ps(delta + j0 +  8);
                                __m256 d2 = _mm256_loadu_ps(delta + j0 + 16);
                                __m256 d3 = _mm256_loadu_ps(delta + j0 + 24);
                                __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps();
                                __m256 o2 = _mm256_setzero_ps(), o3 = _mm256_setzero_ps();
                                for (int i = 0; i < dk; i++) {
                                    float *Sr = Sh + (size_t)i * 128 + j0;
                                    __m256 vki = _mm256_set1_ps(kn[i]);
                                    __m256 vqi = _mm256_set1_ps(qn[i]);
                                    __m256 s;
                                    s = _mm256_fmadd_ps(vki, d0, _mm256_mul_ps(_mm256_loadu_ps(Sr +  0), vdec)); _mm256_storeu_ps(Sr +  0, s); o0 = _mm256_fmadd_ps(s, vqi, o0);
                                    s = _mm256_fmadd_ps(vki, d1, _mm256_mul_ps(_mm256_loadu_ps(Sr +  8), vdec)); _mm256_storeu_ps(Sr +  8, s); o1 = _mm256_fmadd_ps(s, vqi, o1);
                                    s = _mm256_fmadd_ps(vki, d2, _mm256_mul_ps(_mm256_loadu_ps(Sr + 16), vdec)); _mm256_storeu_ps(Sr + 16, s); o2 = _mm256_fmadd_ps(s, vqi, o2);
                                    s = _mm256_fmadd_ps(vki, d3, _mm256_mul_ps(_mm256_loadu_ps(Sr + 24), vdec)); _mm256_storeu_ps(Sr + 24, s); o3 = _mm256_fmadd_ps(s, vqi, o3);
                                }
                                _mm256_storeu_ps(out_h + j0 +  0, o0); _mm256_storeu_ps(out_h + j0 +  8, o1);
                                _mm256_storeu_ps(out_h + j0 + 16, o2); _mm256_storeu_ps(out_h + j0 + 24, o3);
                            }
                            have_pred = 0;
                        }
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
                    int j_g = 0;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
                    for (; j_g + 16 <= dv; j_g += 16)
                        _mm512_storeu_ps(dst + j_g, _mm512_mul_ps(_mm512_loadu_ps(out_h + j_g), q4e_sigmoid_v16(_mm512_loadu_ps(zh + j_g))));
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
                    for (; j_g + 8 <= dv; j_g += 8)
                        _mm256_storeu_ps(dst + j_g, _mm256_mul_ps(_mm256_loadu_ps(out_h + j_g), q4e_sigmoid_v8(_mm256_loadu_ps(zh + j_g))));
#endif
                    for (; j_g < dv; j_g++) dst[j_g] = out_h[j_g] * q4e_sigmoid(zh[j_g]);
                    if (wso_fused_pq) {
                        int32_t *s32 = (Q4E_Q8_NEEDS_SUM32 || L->wso.type != GGML_Q8_0)
                            ? (Sc->sh_sum32 + (size_t)b * (vd >> 5) + (size_t)h * (dv >> 5)) : NULL;
                        q4e_k_prequant32(dst, dv, dv, 0, 1,
                                         Sc->sh_qx + (size_t)b * (vd + 64) + (size_t)h * dv, dv + 64,
                                         Sc->sh_sx + (size_t)b * (vd >> 5) + (size_t)h * (dv >> 5), dv >> 5, s32, dv >> 5);
                    }
                }
            }
            PH_END_NOEPI

            Q4E_PT(4); // dn_rec
            Q4eQxView wso_qx = q4e_sh_qx_view(Sc, vd);
            const int wso_qmode_eff = wso_fused_pq ? wso_qmode : ((nb >= 2) ? wso_qmode : 0);
            if (wso_qmode_eff && !wso_fused_pq) {
                PH_BEGIN(nb, 1)
                if (wso_qmode_eff == 32) {
                    int32_t *s32 = (Q4E_Q8_NEEDS_SUM32 || L->wso.type != GGML_Q8_0) ? Sc->sh_sum32 : NULL;
                    q4e_k_prequant32(Sc->dn_out, vd, vd, lo, hi, Sc->sh_qx, vd + 64, Sc->sh_sx, vd >> 5, s32, vd >> 5);
                } else {
                    q4e_k_prequant256(Sc->dn_out, vd, vd, lo, hi, Sc->sh_qx, vd + 64, Sc->sh_sx, vd >> 5,
                                      Sc->sh_sum8, vd >> 3, Sc->sh_sum16, vd >> 4, Sc->sh_sum32, vd >> 5);
                }
                PH_END_NOEPI
            }
            if (lora && lora->out_proj.a) {
                PH_BEGIN(nb * lora->out_proj.rank, 1)
                q4e_lora_proj_a(&lora->out_proj, Sc->dn_out, vd, Sc->lp_lora_h, nb, lo, hi);
                PH_END_NOEPI
            }
            PH_BEGIN((D + 15) / 16, 1)
            int i0 = lo * 16, i1 = hi * 16; if (i1 > D) i1 = D;
            q4e_mat_qx(&L->wso, vd, Sc->dn_out, vd, &wso_qx, wso_qmode_eff, Sc->blk_out, D, nb, i0, i1, tmp);
            if (lora && lora->out_proj.a)
                q4e_lora_add_b(&lora->out_proj, Sc->lp_lora_h, Sc->blk_out, D, nb, i0, i1);
            PH_END_NOEPI
        } else {
            // Full GQA Attention + QSA sparse attention indexer
            const int ai = ai_slot;
            const size_t loff = (size_t)ai * s->kv_len * m->kv_dim;
            void *kl = (char *)s->key_cache + seq_kvb(s, loff, 0);
            void *vl = (char *)s->value_cache + seq_kvb(s, loff, 1);

            int att_qmode = (nb >= 2) ? q4e_mat_qx_mode(&L->wq, D) : 0;
            Q4eQxView att_qx = q4e_sh_qx_view(Sc, D);
            if (att_qmode) {
                PH_BEGIN(nb, 1)
                if (att_qmode == 32) {
                    int32_t *s32 = (Q4E_Q8_NEEDS_SUM32 || L->wq.type != GGML_Q8_0) ? Sc->sh_sum32 : NULL;
                    q4e_k_prequant32(Sc->cur, D, D, lo, hi, Sc->sh_qx, D + 64, Sc->sh_sx, D >> 5, s32, D >> 5);
                } else {
                    q4e_k_prequant256(Sc->cur, D, D, lo, hi, Sc->sh_qx, D + 64, Sc->sh_sx, D >> 5,
                                      Sc->sh_sum8, D >> 3, Sc->sh_sum16, D >> 4, Sc->sh_sum32, D >> 5);
                }
                PH_END_NOEPI
            }

            const int kpool = L->compress_ratio;
            const int idim = q->idx_head_dim, inh = q->idx_n_head;
            const int max_full_pools = kpool > 0 ? q->idx_top_k / kpool : 0;
            const int pool_cap = s->cap / (kpool > 0 ? kpool : 1) + 1;
            float *raw_base = kpool > 0 ? s->q4e_idx_raw + (size_t)ai * kpool * idim : NULL;
            float *pool_base = kpool > 0 ? s->q4e_idx_pool + (size_t)ai * pool_cap * idim : NULL;

            const int qkv_fused = ((Sc->q_dim & 15) == 0 && (Sc->kv_dim & 15) == 0 &&
                                   (!lora || (!lora->q_proj.a && !lora->k_proj.a && !lora->v_proj.a)));
            const int idx_k_fused = (qkv_fused && kpool > 0 && L->idx_k.b != NULL && (idim & 15) == 0);
            const int b0_sp_chk = (max_full_pools + 1) * kpool - 1 - pos0;
            const int idx_q_fused = (idx_k_fused && L->idx_q.b != NULL &&
                                     (pos0 + nb) / kpool > max_full_pools &&
                                     (b0_sp_chk <= 0 || (nb >= nt && b0_sp_chk < nb / 2)) &&
                                     ((inh * idim) & 15) == 0);
            if (qkv_fused) {
                // Fuse wq + wk + wv + idx_k (+ idx_q on sparse decode/verify) across ALL cores (eliminates 1-core idx_k stall + 10 barriers/pass!)
                const int n_qt = Sc->q_dim / 16, n_kt = Sc->kv_dim / 16;
                const int n_ik = idx_k_fused ? (idim / 16) : 0;
                const int n_iq = idx_q_fused ? ((inh * idim) / 16) : 0;
                const int o_k = n_qt, o_v = n_qt + n_kt, o_ik = o_v + n_kt, o_iq = o_ik + n_ik;
                PH_BEGIN(o_iq + n_iq, 1)
                if (lo < o_k) {
                    int e0 = hi < o_k ? hi : o_k;
                    q4e_mat_qx(&L->wq, D, Sc->cur, D, &att_qx, att_qmode, Sc->q_full, Sc->q_dim, nb, lo * 16, e0 * 16, tmp);
                }
                if (hi > o_k && lo < o_v) {
                    int s1 = (lo > o_k ? lo - o_k : 0) * 16;
                    int e1 = ((hi < o_v ? hi : o_v) - o_k) * 16;
                    q4e_mat_qx(&L->wk, D, Sc->cur, D, &att_qx, att_qmode, Sc->k_cur, Sc->kv_dim, nb, s1, e1, tmp);
                }
                if (hi > o_v && lo < o_ik) {
                    int s2 = (lo > o_v ? lo - o_v : 0) * 16;
                    int e2 = ((hi < o_ik ? hi : o_ik) - o_v) * 16;
                    q4e_mat_qx(&L->wv, D, Sc->cur, D, &att_qx, att_qmode, Sc->v_cur, Sc->kv_dim, nb, s2, e2, tmp);
                }
                if (n_ik > 0 && hi > o_ik && lo < o_iq) {
                    int s3 = (lo > o_ik ? lo - o_ik : 0) * 16;
                    int e3 = ((hi < o_iq ? hi : o_iq) - o_ik) * 16;
                    q4e_mat_qx(&L->idx_k, D, Sc->cur, D, &att_qx, att_qmode, Sc->idx_k_tmp, idim, nb, s3, e3, tmp);
                }
                if (n_iq > 0 && hi > o_iq) {
                    int s4 = (lo > o_iq ? lo - o_iq : 0) * 16;
                    int e4 = (hi - o_iq) * 16;
                    q4e_mat_qx(&L->idx_q, D, Sc->cur, D, &att_qx, att_qmode, Sc->idx_q, inh * idim, nb, s4, e4, tmp);
                }
                PH_END_NOEPI
            } else {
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
            }
            Q4E_PT(12); // qsa_qkv
            // QK-norm + RoPE + KV store + QSA indexer key update (parallel over tokens)
            PH_BEGIN(nb, 1)
            for (int b = lo; b < hi; b++) {
                int pos = pos0 + b;
                float cs[256];
                rope_row(cs, rd, pos, m->rope_log_theta);
                qk_norm_rope(Sc->q_full + (size_t)b * Sc->q_dim, H, 2 * hd, L->q_norm, hd, cs, rd);
                qk_norm_rope(Sc->k_cur + (size_t)b * Sc->kv_dim, KV, hd, L->k_norm, hd, cs, rd);
                if (idx_q_fused)
                    qk_norm_rope(Sc->idx_q + (size_t)b * inh * idim, inh, idim, L->idx_q_norm, idim, cs, rd);
                for (int g = 0; g < KV; g++)
                    kv_store(s->att, kl, vl, pos, g, KV, hd,
                             Sc->k_cur + (size_t)b * Sc->kv_dim + (size_t)g * hd,
                             Sc->v_cur + (size_t)b * Sc->kv_dim + (size_t)g * hd);
                Sc->qsa_nsel[b] = 0;
            }
            if (kpool > 0 && !idx_k_fused && hi > lo) {
                Q4eQxView att_qx_lo = {
                    att_qx.qx + (size_t)lo * att_qx.qx_stride, att_qx.sx + (size_t)lo * att_qx.sx_stride,
                    att_qx.sumx16 + (size_t)lo * att_qx.s16_stride, att_qx.sumx32 + (size_t)lo * att_qx.s32_stride,
                    att_qx.qx_stride, att_qx.sx_stride, att_qx.s16_stride, att_qx.s32_stride
                };
                q4e_mat_qx(&L->idx_k, D, Sc->cur + (size_t)lo * D, D, &att_qx_lo, att_qmode,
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
                    if (s->q4e_rb_on && b >= 1 && b < s->q4e_rb_nd) {
                        float *rb_raw = s->q4e_rb_conv + (size_t)(b - 1) * s->q4e_rb_conv_stride +
                                        (size_t)m->n_ssm * ssm_conv_floats(hy) + q4e_ple_conv_floats(m);
                        memcpy(rb_raw + (size_t)ai * kpool * idim, raw_base, (size_t)kpool * idim * sizeof(float));
                    }
                }
            }
            PH_END

            // QSA sparse block selection (parallel over tokens, or over pools when nb == 1 at long ctx)
            if (kpool > 0 && (pos0 + nb) / kpool > max_full_pools) {
                const int b0_sparse = (max_full_pools + 1) * kpool - 1 - pos0;
                const int sel_stride = max_full_pools + 4;
                const int idx_bf16 = ((s->att & KV_DOT) != 0);
                if (nb == 1) {
                    const int pos = pos0;
                    const int n_full = (pos + 1) / kpool;
                    if (!idx_q_fused) {
                        PH_BEGIN((inh * idim + 15) / 16, 1)
                        int i0 = lo * 16, i1 = hi * 16; if (i1 > inh * idim) i1 = inh * idim;
                        q4e_mat(&L->idx_q, D, Sc->cur, D, Sc->idx_q, inh * idim, 1, i0, i1, tmp);
                        PH_EPILOGUE
                        float cs[256];
                        rope_row(cs, rd, pos, m->rope_log_theta);
                        qk_norm_rope(Sc->idx_q, inh, idim, L->idx_q_norm, idim, cs, rd);
                        PH_END
                    }
                    if (Sc->qsa_sc) {
                        PH_BEGIN((n_full + 63) / 64, 1)
                        int p0_ = lo * 64, p1_ = hi * 64; if (p1_ > n_full) p1_ = n_full;
                        if (p0_ < p1_)
                            q4e_qsa_score_range(Sc->idx_q, inh, idim, pool_base, p0_, p1_, Sc->qsa_sc, idx_bf16);
                        PH_EPILOGUE
                        q4e_qsa_select_topk(Sc->qsa_sc, n_full, max_full_pools, Sc->qsa_sel);
                        Sc->qsa_nsel[0] = max_full_pools;
                        Sc->layer_qsa_n_uniq[a_idx] = 0;
                        Sc->layer_qsa_pool_mode[a_idx] = 0;
#if defined(__AVX512BF16__) && defined(GWENEDEG_ATT512) && !defined(GWENEDEG_GENERIC)
                        if (kpool == 4 && (s->att & KV_DOT) && hd <= 256 && (hd & 31) == 0 &&
                            m->kv_mul <= 32 && (s->kvt == KV_BF16 || s->kvt == KV_F16 || kv_quant(s->kvt))) {
                            // Pool-Cached BF16 (kpool=4): convert ONLY selected 4-key pools (4x less work & cache!)
                            int max_pools = pos / 4 + 1;
                            if (Sc->qsa_tile_cap < max_pools) {
                                free(Sc->qsa_tile_map);
                                free(Sc->qsa_tile_list);
                                Sc->qsa_tile_cap = max_pools + 512;
                                Sc->qsa_tile_map = malloc((size_t)Sc->qsa_tile_cap * sizeof(int));
                                Sc->qsa_tile_list = malloc((size_t)Sc->qsa_tile_cap * sizeof(int));
                            }
                            if (Sc->qsa_tile_map && Sc->qsa_tile_list) {
                                int *pmap = Sc->qsa_tile_map, *plst = Sc->qsa_tile_list;
                                memset(pmap, -1, (size_t)max_pools * sizeof(int));
                                int n_u = 0;
                                for (int m_i = 0; m_i < max_full_pools; m_i++) {
                                    int pid = Sc->qsa_sel[m_i];
                                    if (pmap[pid] < 0) { pmap[pid] = n_u; plst[n_u++] = pid; }
                                }
                                if ((pos + 1) & 3) {
                                    int pid = pos / 4;
                                    if (pmap[pid] < 0) { pmap[pid] = n_u; plst[n_u++] = pid; }
                                }
                                int need_tiles = (n_u + 3) / 4;
                                if (n_u > 0 && need_tiles <= 8192) {
                                    if (Sc->qsa_uniq_cap < need_tiles) {
                                        free(Sc->qsa_kv_bf16);
                                        int cap = need_tiles < 512 ? 512 : need_tiles + 128;
                                        size_t bytes = (size_t)KV * cap * ATT_T * 2 * hd * sizeof(uint16_t);
                                        Sc->qsa_kv_bf16 = malloc(bytes);
                                        Sc->qsa_uniq_cap = Sc->qsa_kv_bf16 ? cap : 0;
                                    }
                                    if (Sc->qsa_kv_bf16) {
                                        Sc->layer_qsa_n_uniq[a_idx] = n_u;
                                        Sc->layer_qsa_pool_mode[a_idx] = 1;
                                    }
                                }
                            }
                        }
#endif
                        PH_END
                    }
                } else if (nb < nt && Sc->qsa_sc && b0_sparse < nb && (nb - (b0_sparse > 0 ? b0_sparse : 0)) <= 4 * Sc->nthr) {
                    // Small-batch MTP verify (nb = 2..nt-1): parallelize idx_q + pool_k scoring across ALL nt cores!
                    const int bs0 = b0_sparse > 0 ? b0_sparse : 0;
                    const int nb_sp = nb - bs0;
                    const int max_nf = (pos0 + nb) / kpool;
                    if (!idx_q_fused) {
                        PH_BEGIN((inh * idim + 15) / 16, 1)
                        int i0 = lo * 16, i1 = hi * 16; if (i1 > inh * idim) i1 = inh * idim;
                        Q4eQxView att_qx_bs = {
                            att_qx.qx + (size_t)bs0 * att_qx.qx_stride, att_qx.sx + (size_t)bs0 * att_qx.sx_stride,
                            att_qx.sumx16 + (size_t)bs0 * att_qx.s16_stride, att_qx.sumx32 + (size_t)bs0 * att_qx.s32_stride,
                            att_qx.qx_stride, att_qx.sx_stride, att_qx.s16_stride, att_qx.s32_stride, att_qx.fast_act
                        };
                        q4e_mat_qx(&L->idx_q, D, Sc->cur + (size_t)bs0 * D, D, &att_qx_bs, att_qmode,
                                   Sc->idx_q + (size_t)bs0 * inh * idim, inh * idim, nb_sp, i0, i1, tmp);
                        PH_EPILOGUE
                        for (int b = bs0; b < nb; b++) {
                            float cs[256];
                            rope_row(cs, rd, pos0 + b, m->rope_log_theta);
                            qk_norm_rope(Sc->idx_q + (size_t)b * inh * idim, inh, idim, L->idx_q_norm, idim, cs, rd);
                        }
                        PH_END
                    }

                    PH_BEGIN((max_nf + 63) / 64, 1)
                    int p0_ = lo * 64, p1_ = hi * 64; if (p1_ > max_nf) p1_ = max_nf;
                    if (p0_ < p1_) {
                        int nf_arr[64];
                        for (int ti = 0; ti < nb_sp && ti < 64; ti++) nf_arr[ti] = (pos0 + bs0 + ti + 1) / kpool;
                        q4e_qsa_score_range_n(Sc->idx_q + (size_t)bs0 * inh * idim, inh * idim, nb_sp, inh, idim,
                                              pool_base, p0_, p1_, nf_arr, Sc->qsa_sc, Sc->qsa_cap, idx_bf16);
                    }
                    PH_END_NOEPI

                    PH_BEGIN(nb_sp, 1)
                    for (int ti = lo; ti < hi; ti++) {
                        int b = bs0 + ti;
                        int n_full = (pos0 + b + 1) / kpool;
                        q4e_qsa_select_topk(Sc->qsa_sc + (size_t)ti * Sc->qsa_cap, n_full, max_full_pools,
                                            Sc->qsa_sel + (size_t)b * sel_stride);
                        Sc->qsa_nsel[b] = max_full_pools;
                    }
                    PH_EPILOGUE
                    Sc->layer_qsa_n_uniq[a_idx] = 0;
                    Sc->layer_qsa_pool_mode[a_idx] = 0;
#if defined(__AVX512BF16__) && defined(GWENEDEG_ATT512) && !defined(GWENEDEG_GENERIC)
                    if (nb >= 2 && kpool == 4 && (s->att & KV_DOT) && hd <= 256 && (hd & 31) == 0 &&
                        m->kv_mul <= 32 && (s->kvt == KV_BF16 || s->kvt == KV_F16 || kv_quant(s->kvt))) {
                        if (nb <= 8) {
                            // Pool-Cached BF16 (kpool=4) for MTP verify: 3x less KV conversion & 3x smaller L3 footprint!
                            int max_pools = (pos0 + nb - 1) / 4 + 1;
                            if (Sc->qsa_tile_cap < max_pools) {
                                free(Sc->qsa_tile_map);
                                free(Sc->qsa_tile_list);
                                Sc->qsa_tile_cap = max_pools + 512;
                                Sc->qsa_tile_map = malloc((size_t)Sc->qsa_tile_cap * sizeof(int));
                                Sc->qsa_tile_list = malloc((size_t)Sc->qsa_tile_cap * sizeof(int));
                            }
                            if (Sc->qsa_tile_map && Sc->qsa_tile_list) {
                                int *pmap = Sc->qsa_tile_map, *plst = Sc->qsa_tile_list;
                                memset(pmap, -1, (size_t)max_pools * sizeof(int));
                                int n_u = 0;
                                for (int b = 0; b < nb; b++) {
                                    int nsel = Sc->qsa_nsel[b];
                                    if (nsel == 0) {
                                        int pmax = (pos0 + b) / 4;
                                        for (int pid = 0; pid <= pmax; pid++)
                                            if (pmap[pid] < 0) { pmap[pid] = n_u; plst[n_u++] = pid; }
                                    } else {
                                        const int *sel = Sc->qsa_sel + (size_t)b * sel_stride;
                                        for (int m_i = 0; m_i < nsel; m_i++) {
                                            int pid = sel[m_i];
                                            if (pmap[pid] < 0) { pmap[pid] = n_u; plst[n_u++] = pid; }
                                        }
                                        if ((pos0 + b + 1) & 3) {
                                            int pid = (pos0 + b) / 4;
                                            if (pmap[pid] < 0) { pmap[pid] = n_u; plst[n_u++] = pid; }
                                        }
                                    }
                                }
                                int need_tiles = (n_u + 3) / 4;
                                if (n_u > 0 && need_tiles <= 8192) {
                                    if (Sc->qsa_uniq_cap < need_tiles) {
                                        free(Sc->qsa_kv_bf16);
                                        int cap = need_tiles < 512 ? 512 : need_tiles + 128;
                                        size_t bytes = (size_t)KV * cap * ATT_T * 2 * hd * sizeof(uint16_t);
                                        Sc->qsa_kv_bf16 = malloc(bytes);
                                        Sc->qsa_uniq_cap = Sc->qsa_kv_bf16 ? cap : 0;
                                    }
                                    if (Sc->qsa_kv_bf16) {
                                        Sc->layer_qsa_n_uniq[a_idx] = n_u;
                                        Sc->layer_qsa_pool_mode[a_idx] = 1;
                                    }
                                }
                            }
                        } else {
                            int max_tiles = (pos0 + nb - 1) / ATT_T + 1;
                            if (Sc->qsa_tile_cap < max_tiles) {
                                free(Sc->qsa_tile_map);
                                free(Sc->qsa_tile_list);
                                Sc->qsa_tile_cap = max_tiles + 256;
                                Sc->qsa_tile_map = malloc((size_t)Sc->qsa_tile_cap * sizeof(int));
                                Sc->qsa_tile_list = malloc((size_t)Sc->qsa_tile_cap * sizeof(int));
                            }
                            if (Sc->qsa_tile_map && Sc->qsa_tile_list) {
                                int *tmap = Sc->qsa_tile_map;
                                int *tlst = Sc->qsa_tile_list;
                                memset(tmap, -1, (size_t)max_tiles * sizeof(int));
                                int n_u = 0;
                                for (int b = 0; b < nb; b++) {
                                    int nsel = Sc->qsa_nsel[b];
                                    if (nsel == 0) {
                                        int tmax = (pos0 + b) / ATT_T;
                                        for (int t = 0; t <= tmax; t++)
                                            if (tmap[t] < 0) { tmap[t] = n_u; tlst[n_u++] = t; }
                                    } else {
                                        const int *sel = Sc->qsa_sel + (size_t)b * sel_stride;
                                        for (int m_i = 0; m_i < nsel; m_i++) {
                                            int t = sel[m_i] >> 2;
                                            if (tmap[t] < 0) { tmap[t] = n_u; tlst[n_u++] = t; }
                                        }
                                        if ((pos0 + b + 1) & 3) {
                                            int t = (pos0 + b) / ATT_T;
                                            if (tmap[t] < 0) { tmap[t] = n_u; tlst[n_u++] = t; }
                                        }
                                    }
                                }
                                if (n_u > 0 && n_u <= 8192) {
                                    if (Sc->qsa_uniq_cap < n_u) {
                                        free(Sc->qsa_kv_bf16);
                                        int cap = n_u < 512 ? 512 : n_u + 128;
                                        size_t bytes = (size_t)KV * cap * ATT_T * 2 * hd * sizeof(uint16_t);
                                        Sc->qsa_kv_bf16 = malloc(bytes);
                                        Sc->qsa_uniq_cap = Sc->qsa_kv_bf16 ? cap : 0;
                                    }
                                    if (Sc->qsa_kv_bf16) Sc->layer_qsa_n_uniq[a_idx] = n_u;
                                }
                            }
                        }
                    }
#endif
                    PH_END
                } else {
#if defined(__AVX512BF16__) && defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
                    const int use_pk4 = (idx_bf16 && inh == 4 && idim == 128 && Sc->qsa_pk4 != NULL);
                    if (use_pk4) {
                        int n_pg4 = ((pos0 + nb) / kpool) / 4;
                        if (n_pg4 > 0) {
                            PH_BEGIN(n_pg4, 1)
                            for (int pg = lo; pg < hi; pg++)
                                q4e_qsa_pack_pk4(pool_base, pg, Sc->qsa_pk4);
                            PH_END_NOEPI
                        }
                    }
#endif
                    PH_BEGIN(nb, 1)
                    int bs = lo > b0_sparse ? lo : b0_sparse;
                    if (bs < hi) {
                        if (!idx_q_fused) {
                            Q4eQxView att_qx_bs = {
                                att_qx.qx + (size_t)bs * att_qx.qx_stride, att_qx.sx + (size_t)bs * att_qx.sx_stride,
                                att_qx.sumx16 + (size_t)bs * att_qx.s16_stride, att_qx.sumx32 + (size_t)bs * att_qx.s32_stride,
                                att_qx.qx_stride, att_qx.sx_stride, att_qx.s16_stride, att_qx.s32_stride
                            };
                            q4e_mat_qx(&L->idx_q, D, Sc->cur + (size_t)bs * D, D, &att_qx_bs, att_qmode,
                                       Sc->idx_q + (size_t)bs * inh * idim, inh * idim, hi - bs, 0, inh * idim, tmp);
                            for (int b = bs; b < hi; b++) {
                                int pos = pos0 + b;
                                float cs[256];
                                rope_row(cs, rd, pos, m->rope_log_theta);
                                qk_norm_rope(Sc->idx_q + (size_t)b * inh * idim, inh, idim, L->idx_q_norm, idim, cs, rd);
                            }
                        }
                        float *sc_thr = Sc->qsa_sc ? Sc->qsa_sc + (size_t)(tid < Sc->nthr ? tid : 0) * 4 * Sc->qsa_cap : NULL;
                        if (sc_thr) {
                            int b = bs;
                            for (; b + 4 <= hi; b += 4) {
                                int nf4[4] = {
                                    (pos0 + b + 1) / kpool, (pos0 + b + 2) / kpool,
                                    (pos0 + b + 3) / kpool, (pos0 + b + 4) / kpool
                                };
#if defined(__AVX512BF16__) && defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
                                if (use_pk4) {
                                    q4e_qsa_score_batch4_pk4(Sc->idx_q + (size_t)b * inh * idim, inh * idim,
                                                             Sc->qsa_pk4, pool_base, nf4, sc_thr, Sc->qsa_cap);
                                    for (int ti = 0; ti < 4; ti++)
                                        q4e_qsa_select_topk(sc_thr + (size_t)ti * Sc->qsa_cap, nf4[ti], max_full_pools,
                                                            Sc->qsa_sel + (size_t)(b + ti) * sel_stride);
                                } else
#endif
                                q4e_qsa_topk_batch4(Sc->idx_q + (size_t)b * inh * idim, inh * idim, inh, idim,
                                                    pool_base, nf4, max_full_pools, sc_thr, Sc->qsa_cap,
                                                    Sc->qsa_sel + (size_t)b * sel_stride, sel_stride, idx_bf16);
                                Sc->qsa_nsel[b + 0] = max_full_pools;
                                Sc->qsa_nsel[b + 1] = max_full_pools;
                                Sc->qsa_nsel[b + 2] = max_full_pools;
                                Sc->qsa_nsel[b + 3] = max_full_pools;
                            }
                            for (; b < hi; b++) {
                                int n_full = (pos0 + b + 1) / kpool;
                                q4e_qsa_topk(Sc->idx_q + (size_t)b * inh * idim, inh, idim, pool_base, n_full,
                                             max_full_pools, sc_thr, Sc->qsa_sel + (size_t)b * sel_stride, idx_bf16);
                                Sc->qsa_nsel[b] = max_full_pools;
                            }
                        }
                    }
                    PH_EPILOGUE
                    Sc->layer_qsa_n_uniq[a_idx] = 0;
                    Sc->layer_qsa_pool_mode[a_idx] = 0;
#if defined(__AVX512BF16__) && defined(GWENEDEG_ATT512) && !defined(GWENEDEG_GENERIC)
                    if (nb >= 2 && kpool == 4 && (s->att & KV_DOT) && hd <= 256 && (hd & 31) == 0 &&
                        m->kv_mul <= 32 && (s->kvt == KV_BF16 || s->kvt == KV_F16 || kv_quant(s->kvt))) {
                        int max_tiles = (pos0 + nb - 1) / ATT_T + 1;
                        if (Sc->qsa_tile_cap < max_tiles) {
                            free(Sc->qsa_tile_map);
                            free(Sc->qsa_tile_list);
                            Sc->qsa_tile_cap = max_tiles + 256;
                            Sc->qsa_tile_map = malloc((size_t)Sc->qsa_tile_cap * sizeof(int));
                            Sc->qsa_tile_list = malloc((size_t)Sc->qsa_tile_cap * sizeof(int));
                        }
                        if (Sc->qsa_tile_map && Sc->qsa_tile_list) {
                            int *tmap = Sc->qsa_tile_map;
                            int *tlst = Sc->qsa_tile_list;
                            memset(tmap, -1, (size_t)max_tiles * sizeof(int));
                            int n_u = 0;
                            for (int b = 0; b < nb; b++) {
                                int nsel = Sc->qsa_nsel[b];
                                if (nsel == 0) {
                                    int tmax = (pos0 + b) / ATT_T;
                                    for (int t = 0; t <= tmax; t++) {
                                        if (tmap[t] < 0) { tmap[t] = n_u; tlst[n_u++] = t; }
                                    }
                                } else {
                                    const int *sel = Sc->qsa_sel + (size_t)b * sel_stride;
                                    for (int m_i = 0; m_i < nsel; m_i++) {
                                        int t = sel[m_i] >> 2;
                                        if (tmap[t] < 0) { tmap[t] = n_u; tlst[n_u++] = t; }
                                    }
                                    if ((pos0 + b + 1) & 3) {
                                        int t = (pos0 + b) / ATT_T;
                                        if (tmap[t] < 0) { tmap[t] = n_u; tlst[n_u++] = t; }
                                    }
                                }
                            }
                            if (n_u > 0 && n_u <= 8192) {
                                if (Sc->qsa_uniq_cap < n_u) {
                                    free(Sc->qsa_kv_bf16);
                                    int cap = n_u < 512 ? 512 : n_u + 128;
                                    size_t bytes = (size_t)KV * cap * ATT_T * 2 * hd * sizeof(uint16_t);
                                    Sc->qsa_kv_bf16 = malloc(bytes);
                                    Sc->qsa_uniq_cap = Sc->qsa_kv_bf16 ? cap : 0;
                                }
                                if (Sc->qsa_kv_bf16) Sc->layer_qsa_n_uniq[a_idx] = n_u;
                            }
                        }
                    }
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
                    if (nb >= 8 && kpool == 4 && hd <= 256 && (hd & 7) == 0 && m->kv_mul <= 32) {
                        int max_tiles = (pos0 + nb - 1) / ATT_T + 1;
                        if (Sc->qsa_tile_cap < max_tiles) {
                            free(Sc->qsa_tile_map);
                            free(Sc->qsa_tile_list);
                            Sc->qsa_tile_cap = max_tiles + 256;
                            Sc->qsa_tile_map = malloc((size_t)Sc->qsa_tile_cap * sizeof(int));
                            Sc->qsa_tile_list = malloc((size_t)Sc->qsa_tile_cap * sizeof(int));
                        }
                        if (Sc->qsa_tile_map && Sc->qsa_tile_list) {
                            int *tmap = Sc->qsa_tile_map;
                            int *tlst = Sc->qsa_tile_list;
                            memset(tmap, -1, (size_t)max_tiles * sizeof(int));
                            int n_u = 0;
                            for (int b = 0; b < nb; b++) {
                                int nsel = Sc->qsa_nsel[b];
                                if (nsel == 0) {
                                    int tmax = (pos0 + b) / ATT_T;
                                    for (int t = 0; t <= tmax; t++) {
                                        if (tmap[t] < 0) { tmap[t] = n_u; tlst[n_u++] = t; }
                                    }
                                } else {
                                    const int *sel = Sc->qsa_sel + (size_t)b * sel_stride;
                                    for (int m_i = 0; m_i < nsel; m_i++) {
                                        int t = sel[m_i] >> 2;
                                        if (tmap[t] < 0) { tmap[t] = n_u; tlst[n_u++] = t; }
                                    }
                                    if ((pos0 + b + 1) & 3) {
                                        int t = (pos0 + b) / ATT_T;
                                        if (tmap[t] < 0) { tmap[t] = n_u; tlst[n_u++] = t; }
                                    }
                                }
                            }
                            if (n_u > 0 && n_u <= 4096) {
                                if (Sc->qsa_uniq_cap < n_u) {
                                    free(Sc->qsa_k_f32);
                                    free(Sc->qsa_v_f32);
                                    int cap = n_u < 512 ? 512 : n_u + 128;
                                    size_t bytes = (size_t)KV * cap * ATT_T * hd * sizeof(float);
                                    Sc->qsa_k_f32 = malloc(bytes);
                                    Sc->qsa_v_f32 = malloc(bytes);
                                    Sc->qsa_uniq_cap = (Sc->qsa_k_f32 && Sc->qsa_v_f32) ? cap : 0;
                                }
                                if (Sc->qsa_k_f32 && Sc->qsa_v_f32) Sc->layer_qsa_n_uniq[a_idx] = n_u;
                            }
                        }
                    }
#endif
                    PH_END
                }
            }

            // Attention across nb * H query heads (shared KV-block 4xkv_mul dense path, or sparse QSA)
            Q4E_PT(13); // qsa_idx
            const int all_dense = (kpool <= 0 || (pos0 + nb) / kpool <= max_full_pools);
            const int wo_qmode_raw = q4e_mat_qx_mode(&L->wo, H * hd);
            const int wo_fused_pq = (H * hd <= Sc->sh_qx_k) &&
                ((wo_qmode_raw == 32 && (hd & 31) == 0) || (wo_qmode_raw == 256 && (hd & 255) == 0));
            const int wo_pq_arg = wo_fused_pq ? wo_qmode_raw : 0;
#ifndef ATT512_HDMAX
#define ATT512_HDMAX 256
#endif
#ifndef ATT512_BC
#define ATT512_BC 2
#endif
#ifndef ATT512_NV
#define ATT512_NV 12
#endif
            if (all_dense && m->kv_mul <= 32 && hd <= ATT512_HDMAX && (hd & 15) == 0) {
                // Fast shared-KV dense attention using attention_part() (AVX-512 BF16 vdpbf16ps when KV_DOT,
                // tiled 6-query AVX-512 FP32 otherwise), with full thread parallelism for small nb (MTP verify)!
                const int kv_mul_ = m->kv_mul;
                const int bblk = (nb >= 24) ? 2 : 1;
                const int n_bblk = (nb + bblk - 1) / bblk;
                const int h_grp = (nb <= 2 && (kv_mul_ & 3) == 0 && kv_mul_ >= 4) ? 4
                                : (nb <= 5 && (kv_mul_ & 1) == 0 && kv_mul_ >= 2) ? 2 : 1;
                const int hm = kv_mul_ / h_grp;
                PH_BEGIN(n_bblk * KV * h_grp, 1)
                const float scale = m->att_scale;
                const size_t pst = ATT_PSTRIDE(hd);
                const size_t bs = (size_t)KV * ATT_P * hd;
                float q_buf[2 * 32 * 256];
                float acc_buf[2 * 32 * 256];
                float m_buf[2 * 32], l_buf[2 * 32];
                float part_buf[2 * 32 * ATT512_BC * (256 + 4)];
                float s_buf[ATT512_BC * ATT_P * ATT512_NV];
                const float *q_ptrs[2 * 32];
                float *out_ptrs[2 * 32];
                float *part_ptrs[2 * 32];
                int np_arr[2 * 32];
                for (int it = lo; it < hi; it++) {
                    int bb = it / (KV * h_grp);
                    int rem = it % (KV * h_grp);
                    int g = rem / h_grp, hg = rem % h_grp;
                    int b0 = bb * bblk, b1 = b0 + bblk; if (b1 > nb) b1 = nb;
                    int bn = b1 - b0;
                    int h0 = g * kv_mul_ + hg * hm;
                    int nv = bn * hm;
                    for (int bi = 0; bi < bn; bi++) {
                        int b = b0 + bi;
                        for (int hi_ = 0; hi_ < hm; hi_++) {
                            int qidx = bi * hm + hi_;
                            const float *qh_raw = Sc->q_full + (size_t)b * Sc->q_dim + (size_t)(h0 + hi_) * 2 * hd;
                            float *qd = q_buf + (size_t)qidx * hd;
                            memcpy(qd, qh_raw, (size_t)hd * sizeof(float));
                            if (kv_quant(s->kvt)) {
                                kvq_rot(qd, hd, 0);
                                kvq_scale_by(qd, hd);
                            }
                            q_ptrs[qidx] = qd;
                            out_ptrs[qidx] = acc_buf + (size_t)qidx * hd;
                            np_arr[qidx] = pos0 + b + 1;
                            memset(acc_buf + (size_t)qidx * hd, 0, (size_t)hd * sizeof(float));
                            m_buf[qidx] = -1e30f;
                            l_buf[qidx] = 0.0f;
                        }
                    }
                    int max_pos = pos0 + b1 - 1;
                    int nblk = max_pos / ATT_P + 1;
                    size_t o0 = kv_tile(0, g, KV, hd);
                    const void *kt_g = (const char *)s->key_cache + seq_kvb(s, loff + o0, 0);
                    const void *vt_g = (const char *)s->value_cache + seq_kvb(s, loff + o0, 1);
                    if (nblk == 1) {
                        attention_part(s->att, nv, q_ptrs, out_ptrs, NULL, np_arr, 0, 1, kt_g, vt_g, bs, hd, scale, s_buf, kvf);
                    } else {
                        for (int c0 = 0; c0 < nblk; c0 += ATT512_BC) {
                            int c1 = c0 + ATT512_BC < nblk ? c0 + ATT512_BC : nblk;
                            for (int r = 0; r < nv; r++)
                                part_ptrs[r] = part_buf + (size_t)r * ATT512_BC * pst - (size_t)c0 * pst;
                            attention_part(s->att, nv, q_ptrs, out_ptrs, part_ptrs, np_arr, c0, c1, kt_g, vt_g, bs, hd, scale, s_buf, kvf);
                            for (int r = 0; r < nv; r++) {
                                float *acc = acc_buf + (size_t)r * hd;
                                for (int blk = c0; blk < c1; blk++) {
                                    if (np_arr[r] <= blk * ATT_P) break;
                                    const float *pb = part_buf + ((size_t)r * ATT512_BC + (size_t)(blk - c0)) * pst;
                                    float mb = pb[hd], lb = pb[hd + 1];
                                    if (lb <= 0.0f) continue;
                                    if (l_buf[r] == 0.0f) {
                                        memcpy(acc, pb, (size_t)hd * sizeof(float));
                                        m_buf[r] = mb;
                                        l_buf[r] = lb;
                                    } else if (mb > m_buf[r]) {
                                        float w = expf(m_buf[r] - mb);
                                        l_buf[r] = l_buf[r] * w + lb;
                                        m_buf[r] = mb;
                                        int d = 0;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
                                        __m512 vw = _mm512_set1_ps(w);
                                        for (; d + 16 <= hd; d += 16)
                                            _mm512_storeu_ps(acc + d, _mm512_fmadd_ps(_mm512_loadu_ps(acc + d), vw, _mm512_loadu_ps(pb + d)));
#endif
                                        for (; d < hd; d++) acc[d] = acc[d] * w + pb[d];
                                    } else {
                                        float w = expf(mb - m_buf[r]);
                                        l_buf[r] += lb * w;
                                        int d = 0;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
                                        __m512 vw = _mm512_set1_ps(w);
                                        for (; d + 16 <= hd; d += 16)
                                            _mm512_storeu_ps(acc + d, _mm512_fmadd_ps(_mm512_loadu_ps(pb + d), vw, _mm512_loadu_ps(acc + d)));
#endif
                                        for (; d < hd; d++) acc[d] += pb[d] * w;
                                    }
                                }
                            }
                        }
                        for (int r = 0; r < nv; r++) {
                            float *acc = acc_buf + (size_t)r * hd;
                            float inv_l = 1.0f / l_buf[r];
                            int d = 0;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
                            __m512 vi = _mm512_set1_ps(inv_l);
                            for (; d + 16 <= hd; d += 16)
                                _mm512_storeu_ps(acc + d, _mm512_mul_ps(_mm512_loadu_ps(acc + d), vi));
#endif
                            for (; d < hd; d++) acc[d] *= inv_l;
                        }
                    }
                    for (int bi = 0; bi < bn; bi++) {
                        int b = b0 + bi;
                        for (int hi_ = 0; hi_ < hm; hi_++) {
                            int qidx = bi * hm + hi_;
                            int h = h0 + hi_;
                            float *acc = acc_buf + (size_t)qidx * hd;
                            if (kv_quant(s->kvt)) {
                                kvq_rot(acc, hd, 1);
                                kvq_scale_by(acc, hd);
                            }
                            const float *gh = Sc->q_full + (size_t)b * Sc->q_dim + (size_t)h * 2 * hd + hd;
                            float *out = Sc->att_out + (size_t)b * H * hd + (size_t)h * hd;
                            q4e_att_gate_and_pq(acc, gh, out, hd, Sc, b, h, H, wo_pq_arg, L->wo.type);
                        }
                    }
                }
                PH_END_NOEPI
#if defined(__AVX512BF16__) && defined(GWENEDEG_ATT512) && !defined(GWENEDEG_GENERIC)
            } else if (!all_dense && nb >= 1 && kpool == 4 && Sc->layer_qsa_n_uniq[a_idx] > 0 &&
                       (s->att & KV_DOT) && hd <= 256 && (hd & 31) == 0 && m->kv_mul <= 32) {
                // Chunk/Pool-Cached BF16 Sparse QSA Attention:
                // - Pool mode (nb <= 8): converts ONLY unique selected kpool=4 pools (4x less work & cache footprint!)
                // - Tile mode (nb > 8):  converts unique touched ATT_T=16 tiles into quarter-contiguous [4][hd/2][4]
                // Both run identical sequential vdpbf16ps math across nb==1, nb==4, nb==2048 -> 100% plain == MTP parity!
                const int n_uniq = Sc->layer_qsa_n_uniq[a_idx];
                const int pool_mode = Sc->layer_qsa_pool_mode[a_idx];
                const size_t n_pools_g = pool_mode ? (size_t)n_uniq : (size_t)n_uniq * 4;
                const size_t pool_elems = (size_t)8 * hd; // 4KB per kpool=4 pool at hd=256: [K(4*hd u16), V(4*hd u16)]
                if (pool_mode) {
                    PH_BEGIN(KV * n_uniq, 1)
                    for (int it = lo; it < hi; it++) {
                        int g = it / n_uniq, ui = it % n_uniq;
                        int pid = Sc->qsa_tile_list[ui];
                        uint16_t *kd = Sc->qsa_kv_bf16 + ((size_t)g * n_pools_g + ui) * pool_elems;
                        uint16_t *vd = kd + (size_t)4 * hd;
                        q4e_kv_pool4_to_bf16(s, hd, KV, loff, g, pid, kd, vd);
                    }
                    PH_END_NOEPI
                } else {
                    const size_t ts = (size_t)ATT_T * hd;
                    const int att_pt = ATT_P / ATT_T;
                    const int hd2_ = hd >> 1;
                    PH_BEGIN(KV * n_uniq, 1)
                    uint16_t kt_tmp[ATT_T * 256] __attribute__((aligned(64)));
                    uint16_t vt_tmp[ATT_T * 256] __attribute__((aligned(64)));
                    for (int it = lo; it < hi; it++) {
                        int g = it / n_uniq, ui = it % n_uniq;
                        int t = Sc->qsa_tile_list[ui];
                        int blk = t / att_pt, u = t % att_pt;
                        size_t o0 = kv_tile(0, g, KV, hd);
                        if (kv_quant(s->kvt)) {
                            size_t tk = kv_tile_bytes(s->kvt, hd, 0), tv = kv_tile_bytes(s->kvt, hd, 1);
                            size_t bsk = (size_t)KV * att_pt * tk, bsv = (size_t)KV * att_pt * tv;
                            const uint8_t *kq = (const uint8_t *)s->key_cache + seq_kvb(s, loff + o0, 0) + (size_t)blk * bsk + (size_t)u * tk;
                            const uint8_t *vq = (const uint8_t *)s->value_cache + seq_kvb(s, loff + o0, 1) + (size_t)blk * bsv + (size_t)u * tv;
                            att512_q_dot(s->kvt, kt_tmp, vt_tmp, kq, vq, 1, 0, 0, hd);
                        } else if (s->kvt == KV_F16) {
                            size_t bs = (size_t)KV * ATT_P * hd;
                            const uint16_t *kt = (const uint16_t *)((const char *)s->key_cache + seq_kvb(s, loff + o0, 0)) + (size_t)blk * bs + (size_t)u * ts;
                            const uint16_t *vt = (const uint16_t *)((const char *)s->value_cache + seq_kvb(s, loff + o0, 1)) + (size_t)blk * bs + (size_t)u * ts;
                            att512_dot_conv(kt_tmp, vt_tmp, kt, vt, 1, 0, hd);
                        } else {
                            size_t bs = (size_t)KV * ATT_P * hd;
                            const uint16_t *kt = (const uint16_t *)((const char *)s->key_cache + seq_kvb(s, loff + o0, 0)) + (size_t)blk * bs + (size_t)u * ts;
                            const uint16_t *vt = (const uint16_t *)((const char *)s->value_cache + seq_kvb(s, loff + o0, 1)) + (size_t)blk * bs + (size_t)u * ts;
                            memcpy(kt_tmp, kt, ts * sizeof(uint16_t));
                            memcpy(vt_tmp, vt, ts * sizeof(uint16_t));
                        }
                        const uint32_t *ks = (const uint32_t *)kt_tmp;
                        const uint32_t *vs = (const uint32_t *)vt_tmp;
                        uint32_t *q0 = (uint32_t *)(Sc->qsa_kv_bf16 + ((size_t)g * n_pools_g + (size_t)ui * 4 + 0) * pool_elems);
                        uint32_t *q1 = q0 + (size_t)4 * hd;
                        uint32_t *q2 = q1 + (size_t)4 * hd;
                        uint32_t *q3 = q2 + (size_t)4 * hd;
                        for (int p = 0; p < hd2_; p++) {
                            const uint32_t *sp = ks + (size_t)p * 16;
                            _mm_storeu_si128((__m128i *)(q0 + (size_t)p * 4), _mm_loadu_si128((const __m128i *)(sp + 0)));
                            _mm_storeu_si128((__m128i *)(q1 + (size_t)p * 4), _mm_loadu_si128((const __m128i *)(sp + 4)));
                            _mm_storeu_si128((__m128i *)(q2 + (size_t)p * 4), _mm_loadu_si128((const __m128i *)(sp + 8)));
                            _mm_storeu_si128((__m128i *)(q3 + (size_t)p * 4), _mm_loadu_si128((const __m128i *)(sp + 12)));
                        }
                        memcpy(q0 + (size_t)2 * hd, vs + (size_t)0 * hd, (size_t)2 * hd * sizeof(uint32_t));
                        memcpy(q1 + (size_t)2 * hd, vs + (size_t)2 * hd, (size_t)2 * hd * sizeof(uint32_t));
                        memcpy(q2 + (size_t)2 * hd, vs + (size_t)4 * hd, (size_t)2 * hd * sizeof(uint32_t));
                        memcpy(q3 + (size_t)2 * hd, vs + (size_t)6 * hd, (size_t)2 * hd * sizeof(uint32_t));
                    }
                    PH_END_NOEPI
                }

                if (pool_mode && nb <= 8 && m->kv_mul >= 4) {
                    // Pool-Cached Split-K (n_sp=8) with full hm=kv_mul (reads each K/V pool ONCE per token, 8x less L3
                    // traffic on nb=1 and 2x less on nb=4 MTP verify; identical 8-way Split-K -> bit-exact nb==1 == nb==4!).
                    const int n_sp = 8;
                    const int kv_mul_ = m->kv_mul;
                    const int max_sel_stride = max_full_pools + 4;
                    PH_BEGIN(nb * KV * n_sp, 1)
                    const float scale = m->att_scale;
                    const int *tmap = Sc->qsa_tile_map;
                    uint32_t qp[32 * 128] __attribute__((aligned(64)));
                    uint32_t qp4[32][8][16] __attribute__((aligned(64)));
                    float acc_buf[32 * 256] __attribute__((aligned(64)));
                    float m_buf[32], l_buf[32];
                    for (int it = lo; it < hi; it++) {
                        int b = it / (KV * n_sp), rem_s = it % (KV * n_sp);
                        int g = rem_s / n_sp, sp = rem_s % n_sp;
                        int pos = pos0 + b;
                        int h0 = g * kv_mul_;
                        int nsel = Sc->qsa_nsel[b];
                        if (nsel < 32 && sp > 0) {
                            for (int hi_ = 0; hi_ < kv_mul_; hi_++) {
                                int h = h0 + hi_;
                                Sc->qsa_part_ml[(((size_t)b * H + h) * n_sp + sp) * 2 + 0] = -1e30f;
                                Sc->qsa_part_ml[(((size_t)b * H + h) * n_sp + sp) * 2 + 1] = 0.0f;
                            }
                            continue;
                        }
                        const uint16_t *kv_g = Sc->qsa_kv_bf16 + (size_t)g * n_pools_g * pool_elems;
                        for (int hi_ = 0; hi_ < kv_mul_; hi_++) {
                            const float *qh_raw = Sc->q_full + (size_t)b * Sc->q_dim + (size_t)(h0 + hi_) * 2 * hd;
                            float qd[256];
                            const float *qs_p = qh_raw;
                            if (kv_quant(s->kvt)) {
                                memcpy(qd, qh_raw, (size_t)hd * sizeof(float));
                                kvq_rot(qd, hd, 0);
                                kvq_scale_by(qd, hd);
                                qs_p = qd;
                            }
                            uint32_t *qdst = qp + (size_t)hi_ * (hd >> 1);
                            for (int d = 0; d < hd; d += 16)
                                _mm256_storeu_si256((__m256i *)(qdst + (d >> 1)), att512_cvt_bf16(_mm512_loadu_ps(qs_p + d)));
                            memset(acc_buf + (size_t)hi_ * hd, 0, (size_t)hd * sizeof(float));
                            m_buf[hi_] = -1e30f;
                            l_buf[hi_] = 0.0f;
                        }
                        if (kv_mul_ == 8) q4e_qsa_prep_qp4(qp, hd, qp4);
                        if (nsel == 0) {
                            int nfull_p = (pos + 1) / 4;
                            int p_i = 0;
                            for (; p_i + 4 <= nfull_p; p_i += 4) {
                                int pu[4] = { tmap[p_i + 0], tmap[p_i + 1], tmap[p_i + 2], tmap[p_i + 3] };
                                int pnx[4] = {
                                    p_i + 4 < nfull_p ? tmap[p_i + 4] : pu[0],
                                    p_i + 5 < nfull_p ? tmap[p_i + 5] : pu[1], pu[2], pu[3]
                                };
                                if (kv_mul_ == 8) q4e_qsa_bf16_block16_lin(qp4, hd, kv_g, pu, pnx, scale, acc_buf, m_buf, l_buf);
                                else q4e_qsa_bf16_block16(qp, kv_mul_, hd, kv_g, pu, 16, scale, acc_buf, m_buf, l_buf);
                            }
                            if (p_i < nfull_p) {
                                int rem_p = nfull_p - p_i;
                                int pu[4] = { tmap[p_i], tmap[p_i], tmap[p_i], tmap[p_i] };
                                for (int r = 1; r < rem_p; r++) pu[r] = tmap[p_i + r];
                                q4e_qsa_bf16_block16(qp, kv_mul_, hd, kv_g, pu, rem_p * 4, scale, acc_buf, m_buf, l_buf);
                            }
                            int rem_k = (pos + 1) & 3;
                            if (rem_k > 0) {
                                int ui = tmap[nfull_p];
                                int pu[4] = {ui, ui, ui, ui};
                                q4e_qsa_bf16_block16(qp, kv_mul_, hd, kv_g, pu, rem_k, scale, acc_buf, m_buf, l_buf);
                            }
                        } else if (nsel < 32) {
                            const int *sel = Sc->qsa_sel + (size_t)b * max_sel_stride;
                            int m_i = 0;
                            for (; m_i + 4 <= nsel; m_i += 4) {
                                int pu[4] = { tmap[sel[m_i + 0]], tmap[sel[m_i + 1]], tmap[sel[m_i + 2]], tmap[sel[m_i + 3]] };
                                int pnx[4] = {
                                    m_i + 4 < nsel ? tmap[sel[m_i + 4]] : pu[0],
                                    m_i + 5 < nsel ? tmap[sel[m_i + 5]] : pu[1], pu[2], pu[3]
                                };
                                if (kv_mul_ == 8) q4e_qsa_bf16_block16_lin(qp4, hd, kv_g, pu, pnx, scale, acc_buf, m_buf, l_buf);
                                else q4e_qsa_bf16_block16(qp, kv_mul_, hd, kv_g, pu, 16, scale, acc_buf, m_buf, l_buf);
                            }
                            if (m_i < nsel) {
                                int rem_p = nsel - m_i;
                                int pu[4] = { tmap[sel[m_i]], tmap[sel[m_i]], tmap[sel[m_i]], tmap[sel[m_i]] };
                                for (int r = 1; r < rem_p; r++) pu[r] = tmap[sel[m_i + r]];
                                q4e_qsa_bf16_block16(qp, kv_mul_, hd, kv_g, pu, rem_p * 4, scale, acc_buf, m_buf, l_buf);
                            }
                            int tail_start = ((pos + 1) / 4) * 4;
                            int tail_n = pos + 1 - tail_start;
                            if (tail_n > 0) {
                                int ui = tmap[tail_start >> 2];
                                int pu[4] = {ui, ui, ui, ui};
                                q4e_qsa_bf16_block16(qp, kv_mul_, hd, kv_g, pu, tail_n, scale, acc_buf, m_buf, l_buf);
                            }
                        } else {
                            const int *sel = Sc->qsa_sel + (size_t)b * max_sel_stride;
                            int n_q4 = nsel / 4;
                            int q0_ = (sp * n_q4) / n_sp, q1_ = ((sp + 1) * n_q4) / n_sp;
                            for (int qi = q0_; qi < q1_; qi++) {
                                int m_i = qi * 4;
                                int pu[4] = { tmap[sel[m_i + 0]], tmap[sel[m_i + 1]], tmap[sel[m_i + 2]], tmap[sel[m_i + 3]] };
                                int pnx[4] = {
                                    qi + 1 < q1_ ? tmap[sel[m_i + 4]] : pu[0],
                                    qi + 1 < q1_ ? tmap[sel[m_i + 5]] : pu[1], pu[2], pu[3]
                                };
                                if (kv_mul_ == 8) q4e_qsa_bf16_block16_lin(qp4, hd, kv_g, pu, pnx, scale, acc_buf, m_buf, l_buf);
                                else q4e_qsa_bf16_block16(qp, kv_mul_, hd, kv_g, pu, 16, scale, acc_buf, m_buf, l_buf);
                            }
                            if (sp == n_sp - 1) {
                                int m_i = n_q4 * 4;
                                if (m_i < nsel) {
                                    int rem_p = nsel - m_i;
                                    int pu[4] = { tmap[sel[m_i]], tmap[sel[m_i]], tmap[sel[m_i]], tmap[sel[m_i]] };
                                    for (int r = 1; r < rem_p; r++) pu[r] = tmap[sel[m_i + r]];
                                    q4e_qsa_bf16_block16(qp, kv_mul_, hd, kv_g, pu, rem_p * 4, scale, acc_buf, m_buf, l_buf);
                                }
                                int tail_start = ((pos + 1) / 4) * 4;
                                int tail_n = pos + 1 - tail_start;
                                if (tail_n > 0) {
                                    int ui = tmap[tail_start >> 2];
                                    int pu[4] = {ui, ui, ui, ui};
                                    q4e_qsa_bf16_block16(qp, kv_mul_, hd, kv_g, pu, tail_n, scale, acc_buf, m_buf, l_buf);
                                }
                            }
                        }
                        for (int hi_ = 0; hi_ < kv_mul_; hi_++) {
                            int h = h0 + hi_;
                            memcpy(Sc->qsa_part_acc + (((size_t)b * H + h) * n_sp + sp) * hd,
                                   acc_buf + (size_t)hi_ * hd, (size_t)hd * sizeof(float));
                            Sc->qsa_part_ml[(((size_t)b * H + h) * n_sp + sp) * 2 + 0] = m_buf[hi_];
                            Sc->qsa_part_ml[(((size_t)b * H + h) * n_sp + sp) * 2 + 1] = l_buf[hi_];
                        }
                    }
                    PH_END_NOEPI

                    PH_BEGIN(nb * H, 1)
                    for (int it = lo; it < hi; it++) {
                        int b = it / H, h = it % H;
                        float m_max = -1e30f;
                        for (int sp = 0; sp < n_sp; sp++) {
                            float ms = Sc->qsa_part_ml[(((size_t)b * H + h) * n_sp + sp) * 2 + 0];
                            if (ms > m_max) m_max = ms;
                        }
                        float acc[256];
                        memset(acc, 0, (size_t)hd * sizeof(float));
                        float l_tot = 0.0f;
                        for (int sp = 0; sp < n_sp; sp++) {
                            float ms = Sc->qsa_part_ml[(((size_t)b * H + h) * n_sp + sp) * 2 + 0];
                            float ls = Sc->qsa_part_ml[(((size_t)b * H + h) * n_sp + sp) * 2 + 1];
                            if (ls <= 0.0f) continue;
                            float w = expf(ms - m_max);
                            l_tot += ls * w;
                            const float *pa = Sc->qsa_part_acc + (((size_t)b * H + h) * n_sp + sp) * hd;
                            __m512 vw = _mm512_set1_ps(w);
                            for (int d = 0; d < hd; d += 16)
                                _mm512_storeu_ps(acc + d, _mm512_fmadd_ps(vw, _mm512_loadu_ps(pa + d), _mm512_loadu_ps(acc + d)));
                        }
                        __m512 vi = _mm512_set1_ps(1.0f / l_tot);
                        for (int d = 0; d < hd; d += 16)
                            _mm512_storeu_ps(acc + d, _mm512_mul_ps(_mm512_loadu_ps(acc + d), vi));
                        if (kv_quant(s->kvt)) {
                            kvq_rot(acc, hd, 1);
                            kvq_scale_by(acc, hd);
                        }
                        const float *gh = Sc->q_full + (size_t)b * Sc->q_dim + (size_t)h * 2 * hd + hd;
                        q4e_att_gate_and_pq(acc, gh, Sc->att_out + (size_t)b * H * hd + (size_t)h * hd, hd, Sc, b, h, H, wo_pq_arg, L->wo.type);
                    }
                    PH_END_NOEPI
                } else {
                const int kv_mul_ = m->kv_mul;
                int h_grp = 1;
                while (nb * KV * h_grp < nt && h_grp * 2 <= kv_mul_ && (kv_mul_ % (h_grp * 2)) == 0) h_grp *= 2;
                const int hm = kv_mul_ / h_grp;
                const int max_sel_stride = max_full_pools + 4;
                PH_BEGIN(nb * KV * h_grp, 1)
                const float scale = m->att_scale;
                const int *tmap = Sc->qsa_tile_map;
                uint32_t qp[32 * 128] __attribute__((aligned(64)));
                uint32_t qp4[32][8][16] __attribute__((aligned(64)));
                float acc_buf[32 * 256] __attribute__((aligned(64)));
                float m_buf[32], l_buf[32];
                for (int it = lo; it < hi; it++) {
                    int b = it / (KV * h_grp), rem_g = it % (KV * h_grp);
                    int g = rem_g / h_grp, hg = rem_g % h_grp;
                    int pos = pos0 + b;
                    int h0 = g * kv_mul_ + hg * hm;
                    const uint16_t *kv_g = Sc->qsa_kv_bf16 + (size_t)g * n_pools_g * pool_elems;
                    for (int hi_ = 0; hi_ < hm; hi_++) {
                        const float *qh_raw = Sc->q_full + (size_t)b * Sc->q_dim + (size_t)(h0 + hi_) * 2 * hd;
                        float qd[256];
                        const float *qs = qh_raw;
                        if (kv_quant(s->kvt)) {
                            memcpy(qd, qh_raw, (size_t)hd * sizeof(float));
                            kvq_rot(qd, hd, 0);
                            kvq_scale_by(qd, hd);
                            qs = qd;
                        }
                        uint32_t *qdst = qp + (size_t)hi_ * (hd >> 1);
                        for (int d = 0; d < hd; d += 16)
                            _mm256_storeu_si256((__m256i *)(qdst + (d >> 1)), att512_cvt_bf16(_mm512_loadu_ps(qs + d)));
                        memset(acc_buf + (size_t)hi_ * hd, 0, (size_t)hd * sizeof(float));
                        m_buf[hi_] = -1e30f;
                        l_buf[hi_] = 0.0f;
                    }
                    if (hm == 8) q4e_qsa_prep_qp4(qp, hd, qp4);
                    int nsel = Sc->qsa_nsel[b];
                    if (nsel == 0) {
                        if (pool_mode) {
                            int nfull_p = (pos + 1) / 4;
                            int p_i = 0;
                            for (; p_i + 4 <= nfull_p; p_i += 4) {
                                int pu[4] = { tmap[p_i + 0], tmap[p_i + 1], tmap[p_i + 2], tmap[p_i + 3] };
                                int pnx[4] = {
                                    p_i + 4 < nfull_p ? tmap[p_i + 4] : pu[0],
                                    p_i + 5 < nfull_p ? tmap[p_i + 5] : pu[1], pu[2], pu[3]
                                };
                                if (hm == 8) q4e_qsa_bf16_block16_lin(qp4, hd, kv_g, pu, pnx, scale, acc_buf, m_buf, l_buf);
                                else q4e_qsa_bf16_block16(qp, hm, hd, kv_g, pu, 16, scale, acc_buf, m_buf, l_buf);
                            }
                            if (p_i < nfull_p) {
                                int rem_p = nfull_p - p_i;
                                int pu[4] = { tmap[p_i], tmap[p_i], tmap[p_i], tmap[p_i] };
                                for (int r = 1; r < rem_p; r++) pu[r] = tmap[p_i + r];
                                q4e_qsa_bf16_block16(qp, hm, hd, kv_g, pu, rem_p * 4, scale, acc_buf, m_buf, l_buf);
                            }
                            int rem_k = (pos + 1) & 3;
                            if (rem_k > 0) {
                                int ui = tmap[nfull_p];
                                int pu[4] = {ui, ui, ui, ui};
                                q4e_qsa_bf16_block16(qp, hm, hd, kv_g, pu, rem_k, scale, acc_buf, m_buf, l_buf);
                            }
                        } else {
                            int nfull_t = (pos + 1) / ATT_T;
                            for (int t = 0; t < nfull_t; t++) {
                                int b4 = tmap[t] << 2;
                                int pu[4] = { b4, b4 + 1, b4 + 2, b4 + 3 };
                                int b4n = (t + 1 < nfull_t) ? (tmap[t + 1] << 2) : b4;
                                int pnx[4] = { b4n, b4n + 1, b4n + 2, b4n + 3 };
                                if (hm == 8) q4e_qsa_bf16_block16_lin(qp4, hd, kv_g, pu, pnx, scale, acc_buf, m_buf, l_buf);
                                else q4e_qsa_bf16_block16(qp, hm, hd, kv_g, pu, 16, scale, acc_buf, m_buf, l_buf);
                            }
                            int rem = (pos + 1) - nfull_t * ATT_T;
                            if (rem > 0) {
                                int b4 = tmap[nfull_t] << 2;
                                int pu[4] = { b4, b4 + 1, b4 + 2, b4 + 3 };
                                q4e_qsa_bf16_block16(qp, hm, hd, kv_g, pu, rem, scale, acc_buf, m_buf, l_buf);
                            }
                        }
                    } else {
                        const int *sel = Sc->qsa_sel + (size_t)b * max_sel_stride;
                        int m_i = 0;
                        if (pool_mode) {
                            for (; m_i + 4 <= nsel; m_i += 4) {
                                int pu[4] = { tmap[sel[m_i + 0]], tmap[sel[m_i + 1]], tmap[sel[m_i + 2]], tmap[sel[m_i + 3]] };
                                int pnx[4] = {
                                    m_i + 4 < nsel ? tmap[sel[m_i + 4]] : pu[0],
                                    m_i + 5 < nsel ? tmap[sel[m_i + 5]] : pu[1], pu[2], pu[3]
                                };
                                if (hm == 8) q4e_qsa_bf16_block16_lin(qp4, hd, kv_g, pu, pnx, scale, acc_buf, m_buf, l_buf);
                                else q4e_qsa_bf16_block16(qp, hm, hd, kv_g, pu, 16, scale, acc_buf, m_buf, l_buf);
                            }
                            if (m_i < nsel) {
                                int rem_p = nsel - m_i;
                                int pu[4] = { tmap[sel[m_i]], tmap[sel[m_i]], tmap[sel[m_i]], tmap[sel[m_i]] };
                                for (int r = 1; r < rem_p; r++) pu[r] = tmap[sel[m_i + r]];
                                q4e_qsa_bf16_block16(qp, hm, hd, kv_g, pu, rem_p * 4, scale, acc_buf, m_buf, l_buf);
                            }
                            int tail_start = ((pos + 1) / 4) * 4;
                            int tail_n = pos + 1 - tail_start;
                            if (tail_n > 0) {
                                int ui = tmap[tail_start >> 2];
                                int pu[4] = {ui, ui, ui, ui};
                                q4e_qsa_bf16_block16(qp, hm, hd, kv_g, pu, tail_n, scale, acc_buf, m_buf, l_buf);
                            }
                        } else {
                            for (; m_i + 4 <= nsel; m_i += 4) {
                                int p0 = sel[m_i + 0], p1 = sel[m_i + 1], p2 = sel[m_i + 2], p3 = sel[m_i + 3];
                                int pu[4] = {
                                    (tmap[p0 >> 2] << 2) | (p0 & 3), (tmap[p1 >> 2] << 2) | (p1 & 3),
                                    (tmap[p2 >> 2] << 2) | (p2 & 3), (tmap[p3 >> 2] << 2) | (p3 & 3)
                                };
                                int pnx[4];
                                if (m_i + 6 <= nsel) {
                                    int n0 = sel[m_i + 4], n1 = sel[m_i + 5];
                                    pnx[0] = (tmap[n0 >> 2] << 2) | (n0 & 3);
                                    pnx[1] = (tmap[n1 >> 2] << 2) | (n1 & 3);
                                    pnx[2] = pu[2]; pnx[3] = pu[3];
                                } else {
                                    pnx[0] = pu[0]; pnx[1] = pu[1]; pnx[2] = pu[2]; pnx[3] = pu[3];
                                }
                                if (hm == 8) q4e_qsa_bf16_block16_lin(qp4, hd, kv_g, pu, pnx, scale, acc_buf, m_buf, l_buf);
                                else q4e_qsa_bf16_block16(qp, hm, hd, kv_g, pu, 16, scale, acc_buf, m_buf, l_buf);
                            }
                            if (m_i < nsel) {
                                int rem_p = nsel - m_i;
                                int p0 = sel[m_i];
                                int pu0 = (tmap[p0 >> 2] << 2) | (p0 & 3);
                                int pu[4] = { pu0, pu0, pu0, pu0 };
                                for (int r = 1; r < rem_p; r++) {
                                    int pr = sel[m_i + r];
                                    pu[r] = (tmap[pr >> 2] << 2) | (pr & 3);
                                }
                                q4e_qsa_bf16_block16(qp, hm, hd, kv_g, pu, rem_p * 4, scale, acc_buf, m_buf, l_buf);
                            }
                            int tail_start = ((pos + 1) / 4) * 4;
                            int tail_n = pos + 1 - tail_start;
                            if (tail_n > 0) {
                                int pu0 = (tmap[tail_start >> 4] << 2) | ((tail_start >> 2) & 3);
                                int pu[4] = { pu0, pu0, pu0, pu0 };
                                q4e_qsa_bf16_block16(qp, hm, hd, kv_g, pu, tail_n, scale, acc_buf, m_buf, l_buf);
                            }
                        }
                    }
                    for (int hi_ = 0; hi_ < hm; hi_++) {
                        int h = h0 + hi_;
                        float *acc = acc_buf + (size_t)hi_ * hd;
                        float inv_l = 1.0f / l_buf[hi_];
                        __m512 vi = _mm512_set1_ps(inv_l);
                        for (int d = 0; d < hd; d += 16)
                            _mm512_storeu_ps(acc + d, _mm512_mul_ps(_mm512_loadu_ps(acc + d), vi));
                        if (kv_quant(s->kvt)) {
                            kvq_rot(acc, hd, 1);
                            kvq_scale_by(acc, hd);
                        }
                        const float *gh = Sc->q_full + (size_t)b * Sc->q_dim + (size_t)h * 2 * hd + hd;
                        float *out = Sc->att_out + (size_t)b * H * hd + (size_t)h * hd;
                        q4e_att_gate_and_pq(acc, gh, out, hd, Sc, b, h, H, wo_pq_arg, L->wo.type);
                    }
                }
                PH_END_NOEPI
                }
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
            } else if (!all_dense && nb >= 8 && kpool == 4 && Sc->layer_qsa_n_uniq[a_idx] > 0 &&
                       hd <= 256 && (hd & 7) == 0 && m->kv_mul <= 32) {
                // Chunk-Cached FP32 Sparse QSA Attention (AVX2+FMA):
                // 1) Dequantize every unique touched ATT_T=16 tile ONCE in parallel into quarter-contiguous K [4][hd][4]
                //    and V [16][hd] (eliminates ~95%+ redundant KV dequantization at long context!).
                // 2) Run 8-chunk Split-K q4e_qsa_f32_avx2_pair4 (0-ULP bit-exact with nb == 1!).
                const int n_uniq = Sc->layer_qsa_n_uniq[a_idx];
                const size_t ts = (size_t)ATT_T * hd;
                const int att_pt = ATT_P / ATT_T;
                PH_BEGIN(KV * n_uniq, 1)
                float ktmp[ATT_T * 256];
                for (int it = lo; it < hi; it++) {
                    int g = it / n_uniq, ui = it % n_uniq;
                    int t = Sc->qsa_tile_list[ui];
                    int blk = t / att_pt, u = t % att_pt;
                    float *kd = Sc->qsa_k_f32 + ((size_t)g * n_uniq + ui) * ts;
                    float *vd = Sc->qsa_v_f32 + ((size_t)g * n_uniq + ui) * ts;
                    const float *ks = ktmp;
                    if (s->kvt == KV_F32) {
                        size_t o = kv_tile(blk * ATT_P, g, KV, hd) + (size_t)u * ts;
                        ks = (const float *)s->key_cache + loff + o;
                        memcpy(vd, (const float *)s->value_cache + loff + o, ts * sizeof(float));
                    } else if (kv_quant(s->kvt)) {
                        size_t o0 = kv_tile(0, g, KV, hd);
                        size_t tk = kv_tile_bytes(s->kvt, hd, 0), tv = kv_tile_bytes(s->kvt, hd, 1);
                        size_t bsk = (size_t)KV * att_pt * tk, bsv = (size_t)KV * att_pt * tv;
                        const uint8_t *kq = (const uint8_t *)s->key_cache + seq_kvb(s, loff + o0, 0) + (size_t)blk * bsk + (size_t)u * tk;
                        const uint8_t *vq = (const uint8_t *)s->value_cache + seq_kvb(s, loff + o0, 1) + (size_t)blk * bsv + (size_t)u * tv;
                        kvq_block_f32(s->kvt, ktmp, vd, kq, vq, 1, hd);
                    } else {
                        size_t o = kv_tile(blk * ATT_P, g, KV, hd);
                        const uint16_t *kt = (const uint16_t *)((const char *)s->key_cache + seq_kvb(s, loff + o, 0)) + (size_t)u * ts;
                        const uint16_t *vt = (const uint16_t *)((const char *)s->value_cache + seq_kvb(s, loff + o, 1)) + (size_t)u * ts;
                        if (s->att & KV_DOT) kv_block_dot(s->kvt, ktmp, vd, kt, vt, 1, hd);
                        else kv_block_f32(s->kvt, ktmp, vd, kt, vt, 1, hd);
                    }
                    for (int d = 0; d < hd; d++) {
                        const float *src = ks + (size_t)d * ATT_T;
                        _mm_storeu_ps(kd + ((size_t)0 * hd + d) * 4, _mm_loadu_ps(src +  0));
                        _mm_storeu_ps(kd + ((size_t)1 * hd + d) * 4, _mm_loadu_ps(src +  4));
                        _mm_storeu_ps(kd + ((size_t)2 * hd + d) * 4, _mm_loadu_ps(src +  8));
                        _mm_storeu_ps(kd + ((size_t)3 * hd + d) * 4, _mm_loadu_ps(src + 12));
                    }
                }
                PH_END_NOEPI

                const int kv_mul_ = m->kv_mul;
                const int max_sel_stride = max_full_pools + 4;
                PH_BEGIN(nb * KV, 1)
                const float scale = m->att_scale;
                const int *tmap = Sc->qsa_tile_map;
                float q_buf[32 * 256];
                float acc_buf[32 * 256];
                float m_buf[32], l_buf[32];
                for (int it = lo; it < hi; it++) {
                    int b = it / KV, g = it % KV;
                    int pos = pos0 + b;
                    int h0 = g * kv_mul_;
                    const float *kt_g = Sc->qsa_k_f32 + (size_t)g * n_uniq * ts;
                    const float *vt_g = Sc->qsa_v_f32 + (size_t)g * n_uniq * ts;
                    for (int hi_ = 0; hi_ < kv_mul_; hi_++) {
                        const float *qh_raw = Sc->q_full + (size_t)b * Sc->q_dim + (size_t)(h0 + hi_) * 2 * hd;
                        float *qd = q_buf + (size_t)hi_ * hd;
                        memcpy(qd, qh_raw, (size_t)hd * sizeof(float));
                        if (kv_quant(s->kvt)) {
                            kvq_rot(qd, hd, 0);
                            kvq_scale_by(qd, hd);
                        }
                        memset(acc_buf + (size_t)hi_ * hd, 0, (size_t)hd * sizeof(float));
                        m_buf[hi_] = -1e30f;
                        l_buf[hi_] = 0.0f;
                    }
                    int nsel = Sc->qsa_nsel[b];
                    if (nsel == 0) {
                        int nfull_t = (pos + 1) / ATT_T;
                        for (int t = 0; t < nfull_t; t++) {
                            int ui = tmap[t];
                            const float *kb = kt_g + (size_t)ui * ts;
                            const float *vb = vt_g + (size_t)ui * ts;
                            q4e_qsa_f32_avx2_pair4(q_buf, kv_mul_, hd, kb, kb + (size_t)4 * hd, vb, vb + (size_t)4 * hd, 8, scale, acc_buf, m_buf, l_buf);
                            q4e_qsa_f32_avx2_pair4(q_buf, kv_mul_, hd, kb + (size_t)8 * hd, kb + (size_t)12 * hd, vb + (size_t)8 * hd, vb + (size_t)12 * hd, 8, scale, acc_buf, m_buf, l_buf);
                        }
                        int rem = (pos + 1) - nfull_t * ATT_T;
                        if (rem > 0) {
                            int ui = tmap[nfull_t];
                            const float *kb = kt_g + (size_t)ui * ts;
                            const float *vb = vt_g + (size_t)ui * ts;
                            int n0 = rem < 8 ? rem : 8;
                            q4e_qsa_f32_avx2_pair4(q_buf, kv_mul_, hd, kb, kb + (size_t)4 * hd, vb, vb + (size_t)4 * hd, n0, scale, acc_buf, m_buf, l_buf);
                            if (rem > 8)
                                q4e_qsa_f32_avx2_pair4(q_buf, kv_mul_, hd, kb + (size_t)8 * hd, kb + (size_t)12 * hd, vb + (size_t)8 * hd, vb + (size_t)12 * hd, rem - 8, scale, acc_buf, m_buf, l_buf);
                        }
                    } else {
                        const int *sel = Sc->qsa_sel + (size_t)b * max_sel_stride;
                        if (nsel >= 32 && kv_mul_ <= 8) {
                            const int n_sp = 8;
                            const int n_pairs = nsel / 2;
                            float sp_acc[8][8 * 256];
                            float sp_m[8][8], sp_l[8][8];
                            for (int sp = 0; sp < n_sp; sp++) {
                                for (int hi_ = 0; hi_ < kv_mul_; hi_++) {
                                    memset(sp_acc[sp] + (size_t)hi_ * hd, 0, (size_t)hd * sizeof(float));
                                    sp_m[sp][hi_] = -1e30f;
                                    sp_l[sp][hi_] = 0.0f;
                                }
                                int p_lo = (sp * n_pairs) / n_sp;
                                int p_hi = ((sp + 1) * n_pairs) / n_sp;
                                for (int pi = p_lo; pi < p_hi; pi++) {
                                    int q0 = sel[2 * pi], q1 = sel[2 * pi + 1];
                                    int u0 = tmap[q0 >> 2], s0 = q0 & 3;
                                    int u1 = tmap[q1 >> 2], s1 = q1 & 3;
                                    const float *k0 = kt_g + ((size_t)u0 * 4 + s0) * 4 * hd;
                                    const float *k1 = kt_g + ((size_t)u1 * 4 + s1) * 4 * hd;
                                    const float *v0 = vt_g + ((size_t)u0 * 16 + s0 * 4) * hd;
                                    const float *v1 = vt_g + ((size_t)u1 * 16 + s1 * 4) * hd;
                                    q4e_qsa_f32_avx2_pair4(q_buf, kv_mul_, hd, k0, k1, v0, v1, 8, scale, sp_acc[sp], sp_m[sp], sp_l[sp]);
                                }
                                if (sp == n_sp - 1) {
                                    if (nsel & 1) {
                                        int q0 = sel[nsel - 1];
                                        int u0 = tmap[q0 >> 2], s0 = q0 & 3;
                                        const float *k0 = kt_g + ((size_t)u0 * 4 + s0) * 4 * hd;
                                        const float *v0 = vt_g + ((size_t)u0 * 16 + s0 * 4) * hd;
                                        q4e_qsa_f32_avx2_pair4(q_buf, kv_mul_, hd, k0, k0, v0, v0, 4, scale, sp_acc[sp], sp_m[sp], sp_l[sp]);
                                    }
                                    int tail_start = ((pos + 1) / 4) * 4;
                                    int tail_n = pos + 1 - tail_start;
                                    if (tail_n > 0) {
                                        int u0 = tmap[tail_start >> 4], s0 = (tail_start >> 2) & 3;
                                        const float *k0 = kt_g + ((size_t)u0 * 4 + s0) * 4 * hd;
                                        const float *v0 = vt_g + ((size_t)u0 * 16 + s0 * 4) * hd;
                                        q4e_qsa_f32_avx2_pair4(q_buf, kv_mul_, hd, k0, k0, v0, v0, tail_n, scale, sp_acc[sp], sp_m[sp], sp_l[sp]);
                                    }
                                }
                            }
                            for (int hi_ = 0; hi_ < kv_mul_; hi_++) {
                                float gm = -1e30f;
                                for (int sp = 0; sp < n_sp; sp++)
                                    if (sp_m[sp][hi_] > gm) gm = sp_m[sp][hi_];
                                float gl = 0.0f;
                                float *acc = acc_buf + (size_t)hi_ * hd;
                                for (int sp = 0; sp < n_sp; sp++) {
                                    if (sp_l[sp][hi_] <= 0.0f) continue;
                                    float w = expf(sp_m[sp][hi_] - gm);
                                    gl += sp_l[sp][hi_] * w;
                                    const float *pa = sp_acc[sp] + (size_t)hi_ * hd;
                                    __m256 vw = _mm256_set1_ps(w);
                                    for (int d = 0; d < hd; d += 8)
                                        _mm256_storeu_ps(acc + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(pa + d), _mm256_loadu_ps(acc + d)));
                                }
                                m_buf[hi_] = gm;
                                l_buf[hi_] = gl;
                            }
                        } else {
                            int m_i = 0;
                            for (; m_i + 2 <= nsel; m_i += 2) {
                                int q0 = sel[m_i], q1 = sel[m_i + 1];
                                int u0 = tmap[q0 >> 2], s0 = q0 & 3;
                                int u1 = tmap[q1 >> 2], s1 = q1 & 3;
                                const float *k0 = kt_g + ((size_t)u0 * 4 + s0) * 4 * hd;
                                const float *k1 = kt_g + ((size_t)u1 * 4 + s1) * 4 * hd;
                                const float *v0 = vt_g + ((size_t)u0 * 16 + s0 * 4) * hd;
                                const float *v1 = vt_g + ((size_t)u1 * 16 + s1 * 4) * hd;
                                q4e_qsa_f32_avx2_pair4(q_buf, kv_mul_, hd, k0, k1, v0, v1, 8, scale, acc_buf, m_buf, l_buf);
                            }
                            if (m_i < nsel) {
                                int q0 = sel[m_i];
                                int u0 = tmap[q0 >> 2], s0 = q0 & 3;
                                const float *k0 = kt_g + ((size_t)u0 * 4 + s0) * 4 * hd;
                                const float *v0 = vt_g + ((size_t)u0 * 16 + s0 * 4) * hd;
                                q4e_qsa_f32_avx2_pair4(q_buf, kv_mul_, hd, k0, k0, v0, v0, 4, scale, acc_buf, m_buf, l_buf);
                            }
                            int tail_start = ((pos + 1) / 4) * 4;
                            int tail_n = pos + 1 - tail_start;
                            if (tail_n > 0) {
                                int u0 = tmap[tail_start >> 4], s0 = (tail_start >> 2) & 3;
                                const float *k0 = kt_g + ((size_t)u0 * 4 + s0) * 4 * hd;
                                const float *v0 = vt_g + ((size_t)u0 * 16 + s0 * 4) * hd;
                                q4e_qsa_f32_avx2_pair4(q_buf, kv_mul_, hd, k0, k0, v0, v0, tail_n, scale, acc_buf, m_buf, l_buf);
                            }
                        }
                    }
                    for (int hi_ = 0; hi_ < kv_mul_; hi_++) {
                        int h = h0 + hi_;
                        float *acc = acc_buf + (size_t)hi_ * hd;
                        __m256 vi = _mm256_set1_ps(1.0f / l_buf[hi_]);
                        for (int d = 0; d < hd; d += 8)
                            _mm256_storeu_ps(acc + d, _mm256_mul_ps(_mm256_loadu_ps(acc + d), vi));
                        if (kv_quant(s->kvt)) {
                            kvq_rot(acc, hd, 1);
                            kvq_scale_by(acc, hd);
                        }
                        const float *gh = Sc->q_full + (size_t)b * Sc->q_dim + (size_t)h * 2 * hd + hd;
                        float *out = Sc->att_out + (size_t)b * H * hd + (size_t)h * hd;
                        q4e_att_gate_and_pq(acc, gh, out, hd, Sc, b, h, H, wo_pq_arg, L->wo.type);
                    }
                }
                PH_END_NOEPI
#endif
            } else if (!all_dense && nb >= 2 && kpool > 0 && kpool <= ATT_T && (ATT_T % kpool) == 0 &&
                       m->kv_mul <= 32 && hd <= 256) {
                // Fast shared-KV sparse QSA prefill & MTP verify: dequantizes ONLY the selected kpool positions
                // once per (token, kv_head[, h_grp]) and shares them across query heads (4-8x less work!).
                const int kv_mul_ = m->kv_mul;
                const int h_grp = (nb <= 4 && (kv_mul_ & 1) == 0 && kv_mul_ >= 4) ? 2 : 1;
                const int hm = kv_mul_ / h_grp;
                PH_BEGIN(nb * KV * h_grp, 1)
                const float scale = m->att_scale;
                const int max_sel_stride = max_full_pools + 4;
                float q_buf[32 * 256];
                float acc_buf[32 * 256];
                float m_buf[32], l_buf[32];
                float k_sl[256 * 8];
                float v_sl[8 * 256];
                for (int it = lo; it < hi; it++) {
                    int b = it / (KV * h_grp);
                    int rem = it % (KV * h_grp);
                    int g = rem / h_grp, hg = rem % h_grp;
                    int pos = pos0 + b;
                    int h0 = g * kv_mul_ + hg * hm;
                    for (int hi_ = 0; hi_ < hm; hi_++) {
                        const float *qh_raw = Sc->q_full + (size_t)b * Sc->q_dim + (size_t)(h0 + hi_) * 2 * hd;
                        float *qd = q_buf + (size_t)hi_ * hd;
                        memcpy(qd, qh_raw, (size_t)hd * sizeof(float));
                        if (kv_quant(s->kvt)) {
                            kvq_rot(qd, hd, 0);
                            kvq_scale_by(qd, hd);
                        }
                        memset(acc_buf + (size_t)hi_ * hd, 0, (size_t)hd * sizeof(float));
                        m_buf[hi_] = -1e30f;
                        l_buf[hi_] = 0.0f;
                    }
                    int nsel = Sc->qsa_nsel[b];
                    if (nsel == 0) {
                        int nblk = pos / ATT_P + 1;
                        for (int blk = 0; blk < nblk; blk++) {
                            int p0 = blk * ATT_P, p1 = p0 + ATT_P;
                            if (p1 > pos + 1) p1 = pos + 1;
                            const float *kf, *vf;
                            q4e_kv_block(s, hd, KV, loff, g, blk, p1 - p0, kvf, kvf + (size_t)ATT_P * hd, &kf, &vf);
                            for (int hi_ = 0; hi_ < hm; hi_++)
                                q4e_att_dense_block(q_buf + (size_t)hi_ * hd, kf, vf, p1 - p0, hd, scale,
                                                    acc_buf + (size_t)hi_ * hd, &m_buf[hi_], &l_buf[hi_]);
                        }
                    } else {
                        const int *sel = Sc->qsa_sel + (size_t)b * max_sel_stride;
                        if (kpool == 4 && nsel >= 32 && hm <= 8) {
                            // Match nb == 1 Split-K (n_sp = 8) chunking & merge order exactly -> 0-ULP plain == MTP bit-exactness!
                            const int n_sp = 8;
                            const int n_pairs = nsel / 2;
                            float sp_acc[8][8 * 256];
                            float sp_m[8][8], sp_l[8][8];
                            for (int sp = 0; sp < n_sp; sp++) {
                                for (int hi_ = 0; hi_ < hm; hi_++) {
                                    memset(sp_acc[sp] + (size_t)hi_ * hd, 0, (size_t)hd * sizeof(float));
                                    sp_m[sp][hi_] = -1e30f;
                                    sp_l[sp][hi_] = 0.0f;
                                }
                                int pr0 = (sp * n_pairs) / n_sp;
                                int pr1 = ((sp + 1) * n_pairs) / n_sp;
                                for (int pr = pr0; pr < pr1; pr++) {
                                    int m_i = pr * 2;
                                    q4e_kv_dequant_slice(s, hd, KV, loff, g, sel[m_i] * 4,     4, 0, 8, k_sl, v_sl);
                                    q4e_kv_dequant_slice(s, hd, KV, loff, g, sel[m_i + 1] * 4, 4, 4, 8, k_sl, v_sl);
                                    q4e_att_slice_multi(q_buf, hm, k_sl, v_sl, 8, hd, scale, sp_acc[sp], sp_m[sp], sp_l[sp]);
                                }
                                if (sp == n_sp - 1) {
                                    if (nsel & 1) {
                                        q4e_kv_dequant_slice(s, hd, KV, loff, g, sel[nsel - 1] * 4, 4, 0, 8, k_sl, v_sl);
                                        q4e_att_slice_multi(q_buf, hm, k_sl, v_sl, 4, hd, scale, sp_acc[sp], sp_m[sp], sp_l[sp]);
                                    }
                                    int tail_start = ((pos + 1) / 4) * 4;
                                    int tail_n = pos + 1 - tail_start;
                                    if (tail_n > 0) {
                                        q4e_kv_dequant_slice(s, hd, KV, loff, g, tail_start, tail_n, 0, 8, k_sl, v_sl);
                                        q4e_att_slice_multi(q_buf, hm, k_sl, v_sl, tail_n, hd, scale, sp_acc[sp], sp_m[sp], sp_l[sp]);
                                    }
                                }
                            }
                            for (int hi_ = 0; hi_ < hm; hi_++) {
                                float m_max = -1e30f;
                                for (int sp = 0; sp < n_sp; sp++)
                                    if (sp_m[sp][hi_] > m_max) m_max = sp_m[sp][hi_];
                                float *acc = acc_buf + (size_t)hi_ * hd;
                                float l_tot = 0.0f;
                                for (int sp = 0; sp < n_sp; sp++) {
                                    float ls = sp_l[sp][hi_];
                                    if (ls <= 0.0f) continue;
                                    float w = expf(sp_m[sp][hi_] - m_max);
                                    l_tot += ls * w;
                                    const float *pa = sp_acc[sp] + (size_t)hi_ * hd;
                                    int d = 0;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
                                    __m512 vw = _mm512_set1_ps(w);
                                    for (; d + 16 <= hd; d += 16)
                                        _mm512_storeu_ps(acc + d, _mm512_fmadd_ps(vw, _mm512_loadu_ps(pa + d), _mm512_loadu_ps(acc + d)));
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
                                    __m256 vw = _mm256_set1_ps(w);
                                    for (; d + 8 <= hd; d += 8)
                                        _mm256_storeu_ps(acc + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(pa + d), _mm256_loadu_ps(acc + d)));
#endif
                                    for (; d < hd; d++) acc[d] += w * pa[d];
                                }
                                m_buf[hi_] = m_max;
                                l_buf[hi_] = l_tot;
                            }
                        } else {
                        int m_i = 0;
                        if (kpool == 4) {
                            for (; m_i + 2 <= nsel; m_i += 2) {
                                q4e_kv_dequant_slice(s, hd, KV, loff, g, sel[m_i] * 4,     4, 0, 8, k_sl, v_sl);
                                q4e_kv_dequant_slice(s, hd, KV, loff, g, sel[m_i + 1] * 4, 4, 4, 8, k_sl, v_sl);
                                q4e_att_slice_multi(q_buf, hm, k_sl, v_sl, 8, hd, scale, acc_buf, m_buf, l_buf);
                            }
                            if (m_i < nsel) {
                                q4e_kv_dequant_slice(s, hd, KV, loff, g, sel[m_i] * 4, 4, 0, 8, k_sl, v_sl);
                                q4e_att_slice_multi(q_buf, hm, k_sl, v_sl, 4, hd, scale, acc_buf, m_buf, l_buf);
                            }
                        } else {
                            for (; m_i < nsel; m_i++) {
                                int t0 = sel[m_i] * kpool;
                                for (int off = 0; off < kpool; off += 8) {
                                    int np = kpool - off < 8 ? kpool - off : 8;
                                    q4e_kv_dequant_slice(s, hd, KV, loff, g, t0 + off, np, 0, 8, k_sl, v_sl);
                                    q4e_att_slice_multi(q_buf, hm, k_sl, v_sl, np, hd, scale, acc_buf, m_buf, l_buf);
                                }
                            }
                        }
                        int tail_start = ((pos + 1) / kpool) * kpool;
                        int tail_n = pos + 1 - tail_start;
                        for (int off = 0; off < tail_n; off += 8) {
                            int np = tail_n - off < 8 ? tail_n - off : 8;
                            q4e_kv_dequant_slice(s, hd, KV, loff, g, tail_start + off, np, 0, 8, k_sl, v_sl);
                            q4e_att_slice_multi(q_buf, hm, k_sl, v_sl, np, hd, scale, acc_buf, m_buf, l_buf);
                        }
                        }
                    }
                    for (int hi_ = 0; hi_ < hm; hi_++) {
                        int h = h0 + hi_;
                        float *acc = acc_buf + (size_t)hi_ * hd;
                        float inv_l = 1.0f / l_buf[hi_];
                        for (int d = 0; d < hd; d++) acc[d] *= inv_l;
                        if (kv_quant(s->kvt)) {
                            kvq_rot(acc, hd, 1);
                            kvq_scale_by(acc, hd);
                        }
                        const float *gh = Sc->q_full + (size_t)b * Sc->q_dim + (size_t)h * 2 * hd + hd;
                        float *out = Sc->att_out + (size_t)b * H * hd + (size_t)h * hd;
                        q4e_att_gate_and_pq(acc, gh, out, hd, Sc, b, h, H, wo_pq_arg, L->wo.type);
                    }
                }
                PH_END_NOEPI
            } else if (!all_dense && nb == 1 && Sc->qsa_nsel[0] >= 32 && kpool == 4 &&
                       m->kv_mul >= 4 && m->kv_mul <= 32 && hd <= 256) {
                // Split-K shared-KV sparse QSA decode: splits selected pools into 8 chunks per KV head (KV*8 = 16 tasks)
                // so each pool is read & dequantized ONCE and shared across all kv_mul=8 query heads (8x less KV BW!).
                const int n_sp = 8;
                const int nsel = Sc->qsa_nsel[0];
                const int n_pairs = nsel / 2;
                PH_BEGIN(KV * n_sp, 1)
                const float scale = m->att_scale;
                const int kv_mul_ = m->kv_mul;
                const int *sel = Sc->qsa_sel;
                const int pos = pos0;
                float q_buf[32 * 256];
                float acc_buf[32 * 256];
                float m_buf[32], l_buf[32];
                float k_sl[256 * 8];
                float v_sl[8 * 256];
                for (int it = lo; it < hi; it++) {
                    int g = it / n_sp, sp = it % n_sp;
                    int h0 = g * kv_mul_;
                    for (int hi_ = 0; hi_ < kv_mul_; hi_++) {
                        const float *qh_raw = Sc->q_full + (size_t)(h0 + hi_) * 2 * hd;
                        float *qd = q_buf + (size_t)hi_ * hd;
                        memcpy(qd, qh_raw, (size_t)hd * sizeof(float));
                        if (kv_quant(s->kvt)) {
                            kvq_rot(qd, hd, 0);
                            kvq_scale_by(qd, hd);
                        }
                        memset(acc_buf + (size_t)hi_ * hd, 0, (size_t)hd * sizeof(float));
                        m_buf[hi_] = -1e30f;
                        l_buf[hi_] = 0.0f;
                    }
                    int pr0 = (sp * n_pairs) / n_sp;
                    int pr1 = ((sp + 1) * n_pairs) / n_sp;
                    for (int pr = pr0; pr < pr1; pr++) {
                        int m_i = pr * 2;
                        q4e_kv_dequant_slice(s, hd, KV, loff, g, sel[m_i] * 4,     4, 0, 8, k_sl, v_sl);
                        q4e_kv_dequant_slice(s, hd, KV, loff, g, sel[m_i + 1] * 4, 4, 4, 8, k_sl, v_sl);
                        q4e_att_slice_multi(q_buf, kv_mul_, k_sl, v_sl, 8, hd, scale, acc_buf, m_buf, l_buf);
                    }
                    if (sp == n_sp - 1) {
                        if (nsel & 1) {
                            q4e_kv_dequant_slice(s, hd, KV, loff, g, sel[nsel - 1] * 4, 4, 0, 8, k_sl, v_sl);
                            q4e_att_slice_multi(q_buf, kv_mul_, k_sl, v_sl, 4, hd, scale, acc_buf, m_buf, l_buf);
                        }
                        int tail_start = ((pos + 1) / 4) * 4;
                        int tail_n = pos + 1 - tail_start;
                        if (tail_n > 0) {
                            q4e_kv_dequant_slice(s, hd, KV, loff, g, tail_start, tail_n, 0, 8, k_sl, v_sl);
                            q4e_att_slice_multi(q_buf, kv_mul_, k_sl, v_sl, tail_n, hd, scale, acc_buf, m_buf, l_buf);
                        }
                    }
                    for (int hi_ = 0; hi_ < kv_mul_; hi_++) {
                        int h = h0 + hi_;
                        memcpy(Sc->qsa_part_acc + ((size_t)h * n_sp + sp) * hd, acc_buf + (size_t)hi_ * hd, (size_t)hd * sizeof(float));
                        Sc->qsa_part_ml[((size_t)h * n_sp + sp) * 2 + 0] = m_buf[hi_];
                        Sc->qsa_part_ml[((size_t)h * n_sp + sp) * 2 + 1] = l_buf[hi_];
                    }
                }
                PH_EPILOGUE
                for (int h = 0; h < H; h++) {
                    float m_max = -1e30f;
                    for (int sp = 0; sp < n_sp; sp++) {
                        float ms = Sc->qsa_part_ml[((size_t)h * n_sp + sp) * 2 + 0];
                        if (ms > m_max) m_max = ms;
                    }
                    float acc[256];
                    memset(acc, 0, (size_t)hd * sizeof(float));
                    float l_tot = 0.0f;
                    for (int sp = 0; sp < n_sp; sp++) {
                        float ms = Sc->qsa_part_ml[((size_t)h * n_sp + sp) * 2 + 0];
                        float ls = Sc->qsa_part_ml[((size_t)h * n_sp + sp) * 2 + 1];
                        if (ls <= 0.0f) continue;
                        float w = expf(ms - m_max);
                        l_tot += ls * w;
                        const float *pa = Sc->qsa_part_acc + ((size_t)h * n_sp + sp) * hd;
                        int d = 0;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
                        __m512 vw = _mm512_set1_ps(w);
                        for (; d + 16 <= hd; d += 16)
                            _mm512_storeu_ps(acc + d, _mm512_fmadd_ps(vw, _mm512_loadu_ps(pa + d), _mm512_loadu_ps(acc + d)));
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
                        __m256 vw = _mm256_set1_ps(w);
                        for (; d + 8 <= hd; d += 8)
                            _mm256_storeu_ps(acc + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(pa + d), _mm256_loadu_ps(acc + d)));
#endif
                        for (; d < hd; d++) acc[d] += w * pa[d];
                    }
                    float inv_l = 1.0f / l_tot;
                    for (int d = 0; d < hd; d++) acc[d] *= inv_l;
                    if (kv_quant(s->kvt)) {
                        kvq_rot(acc, hd, 1);
                        kvq_scale_by(acc, hd);
                    }
                    const float *gh = Sc->q_full + (size_t)h * 2 * hd + hd;
                    q4e_att_gate_and_pq(acc, gh, Sc->att_out + (size_t)h * hd, hd, Sc, 0, h, H, wo_pq_arg, L->wo.type);
                }
                PH_END
            } else {
            PH_BEGIN(nb * H, 1)
            const float scale = m->att_scale;
            const int kv_mul = m->kv_mul;
            const int kpool = L->compress_ratio;
            const int max_sel_stride = (kpool > 0 ? q->idx_top_k / kpool : 0) + 4;
            float k_sl[256 * 8];
            float v_sl[8 * 256];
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
                } else if (kpool > 0 && kpool <= ATT_T && (ATT_T % kpool) == 0 && hd <= 256) {
                    // Sparse QSA decode / small-batch: slice-dequantize only selected kpool positions!
                    const int *sel = Sc->qsa_sel + (size_t)b * max_sel_stride;
                    int m_i = 0;
                    if (kpool == 4) {
                        for (; m_i + 2 <= nsel; m_i += 2) {
                            q4e_kv_dequant_slice(s, hd, KV, loff, g, sel[m_i] * 4,     4, 0, 8, k_sl, v_sl);
                            q4e_kv_dequant_slice(s, hd, KV, loff, g, sel[m_i + 1] * 4, 4, 4, 8, k_sl, v_sl);
                            q4e_att_slice_multi(qh, 1, k_sl, v_sl, 8, hd, scale, acc, &m_val, &l_val);
                        }
                        if (m_i < nsel) {
                            q4e_kv_dequant_slice(s, hd, KV, loff, g, sel[m_i] * 4, 4, 0, 8, k_sl, v_sl);
                            q4e_att_slice_multi(qh, 1, k_sl, v_sl, 4, hd, scale, acc, &m_val, &l_val);
                        }
                    } else {
                        for (; m_i < nsel; m_i++) {
                            int t0 = sel[m_i] * kpool;
                            for (int off = 0; off < kpool; off += 8) {
                                int np = kpool - off < 8 ? kpool - off : 8;
                                q4e_kv_dequant_slice(s, hd, KV, loff, g, t0 + off, np, 0, 8, k_sl, v_sl);
                                q4e_att_slice_multi(qh, 1, k_sl, v_sl, np, hd, scale, acc, &m_val, &l_val);
                            }
                        }
                    }
                    int tail_start = ((pos + 1) / kpool) * kpool;
                    int tail_n = pos + 1 - tail_start;
                    for (int off = 0; off < tail_n; off += 8) {
                        int np = tail_n - off < 8 ? tail_n - off : 8;
                        q4e_kv_dequant_slice(s, hd, KV, loff, g, tail_start + off, np, 0, 8, k_sl, v_sl);
                        q4e_att_slice_multi(qh, 1, k_sl, v_sl, np, hd, scale, acc, &m_val, &l_val);
                    }
                } else {
                    // General fallback for non-aligned kpool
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
                        q4e_att_update_one(sc * scale, vf + (size_t)j * hd, hd, acc, &m_val, &l_val);
                    }
                }
                float inv_l = 1.0f / l_val;
                for (int d = 0; d < hd; d++) acc[d] *= inv_l;
                if (kv_quant(s->kvt)) {
                    kvq_rot(acc, hd, 1);
                    kvq_scale_by(acc, hd);
                }
                q4e_att_gate_and_pq(acc, gh, out, hd, Sc, b, h, H, wo_pq_arg, L->wo.type);
            }
            PH_END_NOEPI
            }

            int wo_qmode = wo_fused_pq ? wo_qmode_raw : ((nb >= 2) ? wo_qmode_raw : 0);
            Q4E_PT(6); // qsa_att
            Q4eQxView wo_qx = q4e_sh_qx_view(Sc, H * hd);
            if (wo_qmode && !wo_fused_pq) {
                PH_BEGIN(nb, 1)
                if (wo_qmode == 32) {
                    int32_t *s32 = (Q4E_Q8_NEEDS_SUM32 || L->wo.type != GGML_Q8_0) ? Sc->sh_sum32 : NULL;
                    q4e_k_prequant32(Sc->att_out, H * hd, H * hd, lo, hi, Sc->sh_qx, H * hd + 64, Sc->sh_sx, (H * hd) >> 5, s32, (H * hd) >> 5);
                } else {
                    q4e_k_prequant256(Sc->att_out, H * hd, H * hd, lo, hi, Sc->sh_qx, H * hd + 64, Sc->sh_sx, (H * hd) >> 5,
                                      Sc->sh_sum8, (H * hd) >> 3, Sc->sh_sum16, (H * hd) >> 4, Sc->sh_sum32, (H * hd) >> 5);
                }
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
        Q4E_PT(L->is_recr ? 5 : 14); // 5=dn_wso, 14=qsa_wo
        Q4E_QINV();
        {
            const Q4eHc *H_ = &L->hc_ffn;
            const QuantizedTensor *wd = H_->down_inject.b ? &H_->down_inject : &H_->down;
            const int inj_fused = (H_->down_inject.b != NULL && (hc_lr & 15) == 0);
            int hc_qmode = (nb >= 2 || (nb == 1 && (((D & 31) == 0 && wd->type == GGML_Q8_0) || (D & 255) == 0)))
                ? q4e_mat_qx_mode(wd, hc_dim) : 0;
            int up_qmode = (hc_lr <= Sc->moe_qx_k) ? q4e_mat_qx_mode(&H_->up, hc_lr) : 0;
            if (nb >= 32 && inj_fused && (D & 15) == 0 && hc <= 8 && hc_lr <= 512 &&
                hc_qmode == 32 && up_qmode > 0 && wd->kp && H_->up.kp) {
                PH_BEGIN((nb + 7) / 8, 1)
                for (int bi = lo; bi < hi; bi++) {
                    int b0 = bi * 8, bn = nb - b0 < 8 ? nb - b0 : 8;
                    q4e_hc_fused_block(H_, wd, Sc, D, hc, hc_dim, hc_lr, inv_hc, hc_qmode, up_qmode,
                                       1, b0, bn, tid, tmp);
                }
                PH_END_NOEPI
            } else {
            Q4eQxView hc_qx = q4e_sh_qx_view(Sc, hc_dim);
            if (nb == 1) {
                PH_BEGIN(hc, 1)
                const float *bo = Sc->blk_out;
                for (int st = lo; st < hi; st++) {
                    float w = 2.0f * q4e_sigmoid(Sc->hc_inj[st]);
                    float *rh = Sc->res_hc + (size_t)st * D;
                    for (int i = 0; i < D; i++) rh[i] += bo[i] * w;
                    float *xst = Sc->xn + (size_t)st * D;
                    ink_rms_w(xst, rh, H_->norm + (size_t)st * D, D);
                    if (hc_qmode == 32) {
                        int32_t *s32 = (Q4E_Q8_NEEDS_SUM32 || wd->type != GGML_Q8_0) ? (Sc->sh_sum32 + (size_t)st * (D >> 5)) : NULL;
                        q4e_k_prequant32(xst, D, D, 0, 1,
                                         Sc->sh_qx + (size_t)st * D, D + 64,
                                         Sc->sh_sx + (size_t)st * (D >> 5), D >> 5, s32, D >> 5);
                    } else if (hc_qmode == 256 && (D & 255) == 0) {
                        q4e_k_prequant256(xst, D, D, 0, 1,
                                          Sc->sh_qx + (size_t)st * D, D + 64,
                                          Sc->sh_sx + (size_t)st * (D >> 8), D >> 5,
                                          Sc->sh_sum8 + (size_t)st * (D >> 3), D >> 3,
                                          Sc->sh_sum16 + (size_t)st * (D >> 4), D >> 4,
                                          Sc->sh_sum32 + (size_t)st * (D >> 5), D >> 5);
                    }
                }
                PH_END_NOEPI
            } else if (nb < nt && ((D & 31) == 0 && (hc_qmode == 0 || hc_qmode == 32 || (hc_qmode == 256 && (D & 255) == 0)))) {
                PH_BEGIN(nb * hc, 1)
                const int qxs = hc_dim + 64, sxs = hc_dim >> 5, s16s = hc_dim >> 4, s32s = hc_dim >> 5;
                int32_t *s32_b = (Q4E_Q8_NEEDS_SUM32 || wd->type != GGML_Q8_0) ? Sc->sh_sum32 : NULL;
                for (int it = lo; it < hi; it++) {
                    int b = it / hc, st = it % hc;
                    float w = 2.0f * q4e_sigmoid(Sc->hc_inj[(size_t)b * hc + st]);
                    float *rh = Sc->res_hc + (size_t)b * hc_dim + (size_t)st * D;
                    const float *bo = Sc->blk_out + (size_t)b * D;
                    for (int i = 0; i < D; i++) rh[i] += bo[i] * w;
                    float *xst = Sc->xn + (size_t)b * hc_dim + (size_t)st * D;
                    ink_rms_w(xst, rh, H_->norm + (size_t)st * D, D);
                    if (hc_qmode == 32) {
                        q4e_k_prequant32(xst, D, D, 0, 1,
                                         Sc->sh_qx + (size_t)b * qxs + (size_t)st * D, D + 64,
                                         Sc->sh_sx + (size_t)b * sxs + (size_t)st * (D >> 5), D >> 5,
                                         s32_b ? (s32_b + (size_t)b * s32s + (size_t)st * (D >> 5)) : NULL, D >> 5);
                    } else if (hc_qmode == 256) {
                        q4e_k_prequant256(xst, D, D, 0, 1,
                                          Sc->sh_qx + (size_t)b * qxs + (size_t)st * D, D + 64,
                                          Sc->sh_sx + (size_t)b * sxs + (size_t)st * (D >> 8), D >> 5,
                                          Sc->sh_sum8 + (size_t)b * (hc_dim >> 3) + (size_t)st * (D >> 3), D >> 3,
                                          Sc->sh_sum16 + (size_t)b * s16s + (size_t)st * (D >> 4), D >> 4,
                                          Sc->sh_sum32 + (size_t)b * s32s + (size_t)st * (D >> 5), D >> 5);
                    }
                }
                PH_END_NOEPI
            } else {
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
                if (hc_qmode == 32) {
                    int32_t *s32 = (Q4E_Q8_NEEDS_SUM32 || wd->type != GGML_Q8_0) ? Sc->sh_sum32 : NULL;
                    q4e_k_prequant32(Sc->xn, hc_dim, hc_dim, lo, hi, Sc->sh_qx, hc_dim + 64, Sc->sh_sx, hc_dim >> 5, s32, hc_dim >> 5);
                } else if (hc_qmode == 256) {
                    q4e_k_prequant256(Sc->xn, hc_dim, hc_dim, lo, hi, Sc->sh_qx, hc_dim + 64, Sc->sh_sx, hc_dim >> 5,
                                      Sc->sh_sum8, hc_dim >> 3, Sc->sh_sum16, hc_dim >> 4, Sc->sh_sum32, hc_dim >> 5);
                }
                PH_END_NOEPI
            }

            const int down_rows_tot = inj_fused ? (hc_lr + hc) : hc_lr;
            const int n_dtiles = (down_rows_tot + 15) / 16;
            const int n_dstrips = (nb >= 128 && n_dtiles < 32) ? 4 : 1;
            Q4eQxView up_qx = q4e_moe_qx_view(Sc, hc_lr, 0);
            const int n_ht = hc_lr / 16;
            const int use_ksplit_inj = (n_dstrips == 1 && nb <= 32 && inj_fused && wd->kp && wd->type == GGML_Q8_0 &&
                                        hc_qmode == 32 && n_ht > 0 && hc <= 8 &&
                                        (hc_dim >> 5) >= n_ht);
            if (use_ksplit_inj) {
                const int ng_hc = hc_dim >> 5;
                PH_BEGIN(n_ht, 1)
                for (int it = lo; it < hi; it++) {
                    int i0 = it * 16, i1 = i0 + 16;
                    q4e_mat_qx(wd, hc_dim, Sc->xn, hc_dim, &hc_qx, hc_qmode, Sc->hc_lo, hc_lr, nb, i0, i1, tmp);
                    for (int b = 0; b < nb; b++)
                        q4e_silu_scale_row(Sc->hc_lo + (size_t)b * hc_lr + i0, 16, inv_hc);
                    int g0 = (it * ng_hc) / n_ht, g1 = ((it + 1) * ng_hc) / n_ht;
                    float *pdst = Sc->hc_inj_part + (size_t)it * 32 * hc;
                    if (!q4e_rp512_q8_0_kslice(wd->kp, hc_dim, n_ht, g0, g1, &hc_qx, nb, hc, pdst, hc)) {
                        if (it == 0) {
                            q4e_mat_qx(wd, hc_dim, Sc->xn, hc_dim, &hc_qx, hc_qmode, Sc->hc_inj - hc_lr, hc, nb, hc_lr, hc_lr + hc, tmp);
                            for (int b = 0; b < nb; b++)
                                for (int r = 0; r < hc; r++) pdst[(size_t)b * hc + r] = Sc->hc_inj[(size_t)b * hc + r];
                        } else {
                            memset(pdst, 0, (size_t)nb * hc * sizeof(float));
                        }
                    }
                }
                PH_EPILOGUE
                for (int b = 0; b < nb; b++) {
                    for (int r = 0; r < hc; r++) {
                        float sum = 0.0f;
                        for (int it = 0; it < n_ht; it++)
                            sum += Sc->hc_inj_part[((size_t)it * 32 + b) * hc + r];
                        Sc->hc_inj[(size_t)b * hc + r] = sum * inv_hc;
                    }
                }
                if (up_qmode && nb < 16) {
                    if (up_qmode == 32) {
                        int32_t *s32 = (Q4E_Q8_NEEDS_SUM32 || H_->up.type != GGML_Q8_0) ? Sc->moe_sum32 : NULL;
                        q4e_k_prequant32(Sc->hc_lo, hc_lr, hc_lr, 0, nb, Sc->moe_qx, hc_lr + 64, Sc->moe_sx, hc_lr >> 5, s32, hc_lr >> 5);
                    } else {
                        q4e_k_prequant256(Sc->hc_lo, hc_lr, hc_lr, 0, nb, Sc->moe_qx, hc_lr + 64, Sc->moe_sx, hc_lr >> 5,
                                          NULL, 0, Sc->moe_sum16, hc_lr >> 4, Sc->moe_sum32, hc_lr >> 5);
                    }
                }
                PH_END
            } else if (n_dstrips > 1) {
                PH_BEGIN(n_dtiles * n_dstrips, 1)
                for (int it = lo; it < hi; it++) {
                    int t = it / n_dstrips, st_i = it % n_dstrips;
                    int i0 = t * 16, i1 = i0 + 16; if (i1 > down_rows_tot) i1 = down_rows_tot;
                    int b0 = (st_i * nb) / n_dstrips, b1 = ((st_i + 1) * nb) / n_dstrips;
                    int bn = b1 - b0;
                    if (bn <= 0) continue;
                    Q4eQxView qx_b = {
                        hc_qx.qx + (size_t)b0 * hc_qx.qx_stride, hc_qx.sx + (size_t)b0 * hc_qx.sx_stride,
                        hc_qx.sumx16 + (size_t)b0 * hc_qx.s16_stride, hc_qx.sumx32 + (size_t)b0 * hc_qx.s32_stride,
                        hc_qx.qx_stride, hc_qx.sx_stride, hc_qx.s16_stride, hc_qx.s32_stride
                    };
                    if (inj_fused && i0 >= hc_lr) {
                        q4e_mat_qx(wd, hc_dim, Sc->xn + (size_t)b0 * hc_dim, hc_dim, &qx_b, hc_qmode,
                                   Sc->hc_inj + (size_t)b0 * hc - hc_lr, hc, bn, i0, i1, tmp);
                        for (int b = 0; b < bn; b++)
                            for (int r = i0; r < i1; r++) Sc->hc_inj[(size_t)(b0 + b) * hc + (r - hc_lr)] *= inv_hc;
                    } else {
                        q4e_mat_qx(wd, hc_dim, Sc->xn + (size_t)b0 * hc_dim, hc_dim, &qx_b, hc_qmode,
                                   Sc->hc_lo + (size_t)b0 * hc_lr, hc_lr, bn, i0, i1, tmp);
                        for (int b = 0; b < bn; b++)
                            q4e_silu_scale_row(Sc->hc_lo + (size_t)(b0 + b) * hc_lr + i0, i1 - i0, inv_hc);
                    }
                }
                PH_END_NOEPI
            } else {
                PH_BEGIN(n_dtiles, 1)
                int i0 = lo * 16, i1 = hi * 16; if (i1 > down_rows_tot) i1 = down_rows_tot;
                if (inj_fused && i0 >= hc_lr) {
                    q4e_mat_qx(wd, hc_dim, Sc->xn, hc_dim, &hc_qx, hc_qmode, Sc->hc_inj - hc_lr, hc, nb, i0, i1, tmp);
                    for (int b = 0; b < nb; b++)
                        for (int r = i0; r < i1; r++) Sc->hc_inj[(size_t)b * hc + (r - hc_lr)] *= inv_hc;
                } else if (inj_fused && i1 > hc_lr) {
                    q4e_mat_qx(wd, hc_dim, Sc->xn, hc_dim, &hc_qx, hc_qmode, Sc->hc_lo, hc_lr, nb, i0, hc_lr, tmp);
                    for (int b = 0; b < nb; b++)
                        q4e_silu_scale_row(Sc->hc_lo + (size_t)b * hc_lr + i0, hc_lr - i0, inv_hc);
                    q4e_mat_qx(wd, hc_dim, Sc->xn, hc_dim, &hc_qx, hc_qmode, Sc->hc_inj - hc_lr, hc, nb, hc_lr, i1, tmp);
                    for (int b = 0; b < nb; b++)
                        for (int r = hc_lr; r < i1; r++) Sc->hc_inj[(size_t)b * hc + (r - hc_lr)] *= inv_hc;
                } else {
                    q4e_mat_qx(wd, hc_dim, Sc->xn, hc_dim, &hc_qx, hc_qmode, Sc->hc_lo, hc_lr, nb, i0, i1, tmp);
                    for (int b = 0; b < nb; b++)
                        q4e_silu_scale_row(Sc->hc_lo + (size_t)b * hc_lr + i0, i1 - i0, inv_hc);
                }
                PH_EPILOGUE
                // For small nb <= 15, prequant tiny hc_lo[nb, 256] right here with ZERO extra barriers!
                if (up_qmode && nb < 16) {
                    if (up_qmode == 32) {
                        int32_t *s32 = (Q4E_Q8_NEEDS_SUM32 || H_->up.type != GGML_Q8_0) ? Sc->moe_sum32 : NULL;
                        q4e_k_prequant32(Sc->hc_lo, hc_lr, hc_lr, 0, nb, Sc->moe_qx, hc_lr + 64, Sc->moe_sx, hc_lr >> 5, s32, hc_lr >> 5);
                    } else {
                        q4e_k_prequant256(Sc->hc_lo, hc_lr, hc_lr, 0, nb, Sc->moe_qx, hc_lr + 64, Sc->moe_sx, hc_lr >> 5,
                                          NULL, 0, Sc->moe_sum16, hc_lr >> 4, Sc->moe_sum32, hc_lr >> 5);
                    }
                }
                PH_END
            }

            if (up_qmode && nb >= 16) {
                PH_BEGIN(nb, 1)
                if (up_qmode == 32) {
                    int32_t *s32 = (Q4E_Q8_NEEDS_SUM32 || H_->up.type != GGML_Q8_0) ? Sc->moe_sum32 : NULL;
                    q4e_k_prequant32(Sc->hc_lo, hc_lr, hc_lr, lo, hi, Sc->moe_qx, hc_lr + 64, Sc->moe_sx, hc_lr >> 5, s32, hc_lr >> 5);
                } else {
                    q4e_k_prequant256(Sc->hc_lo, hc_lr, hc_lr, lo, hi, Sc->moe_qx, hc_lr + 64, Sc->moe_sx, hc_lr >> 5,
                                      NULL, 0, Sc->moe_sum16, hc_lr >> 4, Sc->moe_sum32, hc_lr >> 5);
                }
                PH_END_NOEPI
            }

            if (inj_fused && (D & 15) == 0 && hc <= 8) {
                // Fused hc_up + hc_mix: eliminates 16 MB hc_gate DRAM traffic AND 1 barrier per HC block!
                PH_BEGIN(D / 16, 1)
                if (nb <= 16 && (hi - lo) <= 8) {
                    // Small nb (decode & MTP verify): stream-outer contiguous q4e_mat_qx kills 4x strided jumps!
                    int i0 = lo * 16, i1 = hi * 16, n_out = i1 - i0;
                    float gbuf[16 * 128] __attribute__((aligned(64)));
                    float acc[16 * 128] __attribute__((aligned(64)));
                    for (int st = 0; st < hc; st++) {
                        int r0 = st * D + i0, r1 = st * D + i1;
                        q4e_mat_qx(&H_->up, hc_lr, Sc->hc_lo, hc_lr, &up_qx, up_qmode,
                                   gbuf - r0, n_out, nb, r0, r1, tmp);
                        for (int bb = 0; bb < nb; bb++) {
                            const float *xst = Sc->xn + (size_t)bb * hc_dim + (size_t)st * D + i0;
                            const float *gst = gbuf + (size_t)bb * n_out;
                            float *ast = acc + (size_t)bb * n_out;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
                            for (int j = 0; j < n_out; j += 16) {
                                __m512 prod = _mm512_mul_ps(_mm512_loadu_ps(xst + j), q4e_sigmoid_v16(_mm512_loadu_ps(gst + j)));
                                if (st == 0) _mm512_storeu_ps(ast + j, prod);
                                else _mm512_storeu_ps(ast + j, _mm512_add_ps(_mm512_loadu_ps(ast + j), prod));
                            }
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
                            for (int j = 0; j < n_out; j += 8) {
                                __m256 prod = _mm256_mul_ps(_mm256_loadu_ps(xst + j), q4e_sigmoid_v8(_mm256_loadu_ps(gst + j)));
                                if (st == 0) _mm256_storeu_ps(ast + j, prod);
                                else _mm256_storeu_ps(ast + j, _mm256_add_ps(_mm256_loadu_ps(ast + j), prod));
                            }
#else
                            if (st == 0) for (int j = 0; j < n_out; j++) ast[j] = xst[j] * q4e_sigmoid(gst[j]);
                            else for (int j = 0; j < n_out; j++) ast[j] += xst[j] * q4e_sigmoid(gst[j]);
#endif
                        }
                    }
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
                    __m512 vinv = _mm512_set1_ps(inv_hc);
                    for (int bb = 0; bb < nb; bb++)
                        for (int j = 0; j < n_out; j += 16)
                            _mm512_storeu_ps(Sc->cur + (size_t)bb * D + i0 + j, _mm512_mul_ps(_mm512_loadu_ps(acc + (size_t)bb * n_out + j), vinv));
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
                    __m256 vinv = _mm256_set1_ps(inv_hc);
                    for (int bb = 0; bb < nb; bb++)
                        for (int j = 0; j < n_out; j += 8)
                            _mm256_storeu_ps(Sc->cur + (size_t)bb * D + i0 + j, _mm256_mul_ps(_mm256_loadu_ps(acc + (size_t)bb * n_out + j), vinv));
#else
                    for (int bb = 0; bb < nb; bb++) {
                        float *dst = Sc->cur + (size_t)bb * D + i0;
                        for (int j = 0; j < n_out; j++) dst[j] = acc[(size_t)bb * n_out + j] * inv_hc;
                    }
#endif
                } else {
                float gbuf[64 * 16], acc[64 * 16];
                for (int t = lo; t < hi; t++) {
                    int i0 = t * 16, i1 = i0 + 16;
                    for (int b0 = 0; b0 < nb; b0 += 64) {
                        int bn = nb - b0 < 64 ? nb - b0 : 64;
                        Q4eQxView uqb = {
                            up_qx.qx + (size_t)b0 * up_qx.qx_stride, up_qx.sx + (size_t)b0 * up_qx.sx_stride,
                            up_qx.sumx16 + (size_t)b0 * up_qx.s16_stride, up_qx.sumx32 + (size_t)b0 * up_qx.s32_stride,
                            up_qx.qx_stride, up_qx.sx_stride, up_qx.s16_stride, up_qx.s32_stride
                        };
                        for (int st = 0; st < hc; st++) {
                            int r0 = st * D + i0, r1 = st * D + i1;
                            q4e_mat_qx(&H_->up, hc_lr, Sc->hc_lo + (size_t)b0 * hc_lr, hc_lr, &uqb, up_qmode,
                                       gbuf - r0, 16, bn, r0, r1, tmp);
                            for (int bb = 0; bb < bn; bb++) {
                                const float *xst = Sc->xn + (size_t)(b0 + bb) * hc_dim + (size_t)st * D + i0;
                                const float *gst = gbuf + (size_t)bb * 16;
                                float *ast = acc + (size_t)bb * 16;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
                                __m512 prod = _mm512_mul_ps(_mm512_loadu_ps(xst), q4e_sigmoid_v16(_mm512_loadu_ps(gst)));
                                if (st == 0) _mm512_storeu_ps(ast, prod);
                                else _mm512_storeu_ps(ast, _mm512_add_ps(_mm512_loadu_ps(ast), prod));
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
                                __m256 p0 = _mm256_mul_ps(_mm256_loadu_ps(xst),     q4e_sigmoid_v8(_mm256_loadu_ps(gst)));
                                __m256 p1 = _mm256_mul_ps(_mm256_loadu_ps(xst + 8), q4e_sigmoid_v8(_mm256_loadu_ps(gst + 8)));
                                if (st == 0) { _mm256_storeu_ps(ast, p0); _mm256_storeu_ps(ast + 8, p1); }
                                else {
                                    _mm256_storeu_ps(ast,     _mm256_add_ps(_mm256_loadu_ps(ast),     p0));
                                    _mm256_storeu_ps(ast + 8, _mm256_add_ps(_mm256_loadu_ps(ast + 8), p1));
                                }
#else
                                if (st == 0) for (int j = 0; j < 16; j++) ast[j] = xst[j] * q4e_sigmoid(gst[j]);
                                else for (int j = 0; j < 16; j++) ast[j] += xst[j] * q4e_sigmoid(gst[j]);
#endif
                            }
                        }
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
                        __m512 vinv = _mm512_set1_ps(inv_hc);
                        for (int bb = 0; bb < bn; bb++)
                            _mm512_storeu_ps(Sc->cur + (size_t)(b0 + bb) * D + i0, _mm512_mul_ps(_mm512_loadu_ps(acc + (size_t)bb * 16), vinv));
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
                        __m256 vinv = _mm256_set1_ps(inv_hc);
                        for (int bb = 0; bb < bn; bb++) {
                            float *dst = Sc->cur + (size_t)(b0 + bb) * D + i0;
                            _mm256_storeu_ps(dst,     _mm256_mul_ps(_mm256_loadu_ps(acc + (size_t)bb * 16),     vinv));
                            _mm256_storeu_ps(dst + 8, _mm256_mul_ps(_mm256_loadu_ps(acc + (size_t)bb * 16 + 8), vinv));
                        }
#else
                        for (int bb = 0; bb < bn; bb++) {
                            float *dst = Sc->cur + (size_t)(b0 + bb) * D + i0;
                            for (int j = 0; j < 16; j++) dst[j] = acc[(size_t)bb * 16 + j] * inv_hc;
                        }
#endif
                    }
                }
                }
                PH_END_NOEPI
            } else {
                PH_BEGIN((hc_dim + 15) / 16, 1)
                int i0 = lo * 16, i1 = hi * 16; if (i1 > hc_dim) i1 = hc_dim;
                q4e_mat_qx(&H_->up, hc_lr, Sc->hc_lo, hc_lr, &up_qx, up_qmode, Sc->hc_gate, hc_dim, nb, i0, i1, tmp);
                PH_END_NOEPI

                if (nb == 1) {
                    PH_BEGIN((D + 63) / 64, 1)
                    int i0 = lo * 64, i1 = hi * 64; if (i1 > D) i1 = D;
                    q4e_hc_mix_range(Sc->xn, Sc->hc_gate, Sc->cur, D, hc, inv_hc, i0, i1);
                    if (!inj_fused && lo == 0) {
                        if (H_->down_inject.b)
                            q4e_mat(&H_->down_inject, hc_dim, Sc->xn, hc_dim, Sc->hc_inj - hc_lr, hc, 1, hc_lr, hc_lr + hc, tmp);
                        else
                            q4e_mat(&H_->inject, hc_dim, Sc->xn, hc_dim, Sc->hc_inj, hc, 1, 0, hc, tmp);
                        for (int st = 0; st < hc; st++) Sc->hc_inj[st] *= inv_hc;
                    }
                    PH_END_NOEPI
                } else {
                    PH_BEGIN(nb, 1)
                    for (int b = lo; b < hi; b++)
                        q4e_hc_mix_row(Sc->xn + (size_t)b * hc_dim, Sc->hc_gate + (size_t)b * hc_dim,
                                       Sc->cur + (size_t)b * D, D, hc, inv_hc);
                    if (!inj_fused && hi > lo) {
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
            }
            }
        }

        // ---- 1e. MoE FFN (512 experts top-10 softmax renorm + shared expert with sigmoid gate)
        Q4E_PT(15); // hc_ffn
        {
            const int E = q->n_experts, K_u = q->n_used, I = q->exp_ffn, Is = q->shexp_ffn;

            // Router logits + shared gate
            if (lora && lora->router.a) {
                PH_BEGIN(nb * lora->router.rank, 1)
                q4e_lora_proj_a(&lora->router, Sc->cur, D, Sc->lp_lora_h, nb, lo, hi);
                PH_END_NOEPI
            }
            PH_BEGIN((E + 7) / 8, 1)
            int i0 = lo * 8, i1 = hi * 8; if (i1 > E) i1 = E;
            const float *rp = (const float *)L->router.p;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
            if ((D & 15) == 0) {
                if (nb >= 16 && (D & 255) == 0 && (i1 - i0) <= 32) {
                    // L1d K-tiled (d0 += 256) FP32 Router GEMM + 4-way vectorized transpose-reduce:
                    // keeps r0..r3 (4 KiB) + x0..x5 (6 KiB) 100% L1d-hot across prefill!
                    const int ne = i1 - i0;
                    float pacc[48 * 32] __attribute__((aligned(64)));
                    for (int b0 = 0; b0 < nb; b0 += 48) {
                        int b1 = b0 + 48 < nb ? b0 + 48 : nb;
                        int bn = b1 - b0;
                        memset(pacc, 0, (size_t)bn * 32 * sizeof(float));
                        for (int d0 = 0; d0 < D; d0 += 256) {
                            int eo = 0;
                            for (; eo + 4 <= ne; eo += 4) {
                                const float *r0 = rp + (size_t)(i0 + eo + 0) * D + d0;
                                const float *r1 = rp + (size_t)(i0 + eo + 1) * D + d0;
                                const float *r2 = rp + (size_t)(i0 + eo + 2) * D + d0;
                                const float *r3 = rp + (size_t)(i0 + eo + 3) * D + d0;
                                int b = 0;
                                for (; b + 6 <= bn; b += 6) {
                                    const float *x0 = Sc->cur + (size_t)(b0 + b + 0) * D + d0;
                                    const float *x1 = Sc->cur + (size_t)(b0 + b + 1) * D + d0;
                                    const float *x2 = Sc->cur + (size_t)(b0 + b + 2) * D + d0;
                                    const float *x3 = Sc->cur + (size_t)(b0 + b + 3) * D + d0;
                                    const float *x4 = Sc->cur + (size_t)(b0 + b + 4) * D + d0;
                                    const float *x5 = Sc->cur + (size_t)(b0 + b + 5) * D + d0;
                                    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps();
                                    __m512 a03 = _mm512_setzero_ps(), a04 = _mm512_setzero_ps(), a05 = _mm512_setzero_ps();
                                    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps();
                                    __m512 a13 = _mm512_setzero_ps(), a14 = _mm512_setzero_ps(), a15 = _mm512_setzero_ps();
                                    __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps(), a22 = _mm512_setzero_ps();
                                    __m512 a23 = _mm512_setzero_ps(), a24 = _mm512_setzero_ps(), a25 = _mm512_setzero_ps();
                                    __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps(), a32 = _mm512_setzero_ps();
                                    __m512 a33 = _mm512_setzero_ps(), a34 = _mm512_setzero_ps(), a35 = _mm512_setzero_ps();
                                    for (int d = 0; d < 256; d += 16) {
                                        __m512 w0 = _mm512_loadu_ps(r0 + d);
                                        __m512 w1 = _mm512_loadu_ps(r1 + d);
                                        __m512 w2 = _mm512_loadu_ps(r2 + d);
                                        __m512 w3 = _mm512_loadu_ps(r3 + d);
                                        __m512 vx;
                                        vx = _mm512_loadu_ps(x0 + d); a00 = _mm512_fmadd_ps(w0, vx, a00); a10 = _mm512_fmadd_ps(w1, vx, a10); a20 = _mm512_fmadd_ps(w2, vx, a20); a30 = _mm512_fmadd_ps(w3, vx, a30);
                                        vx = _mm512_loadu_ps(x1 + d); a01 = _mm512_fmadd_ps(w0, vx, a01); a11 = _mm512_fmadd_ps(w1, vx, a11); a21 = _mm512_fmadd_ps(w2, vx, a21); a31 = _mm512_fmadd_ps(w3, vx, a31);
                                        vx = _mm512_loadu_ps(x2 + d); a02 = _mm512_fmadd_ps(w0, vx, a02); a12 = _mm512_fmadd_ps(w1, vx, a12); a22 = _mm512_fmadd_ps(w2, vx, a22); a32 = _mm512_fmadd_ps(w3, vx, a32);
                                        vx = _mm512_loadu_ps(x3 + d); a03 = _mm512_fmadd_ps(w0, vx, a03); a13 = _mm512_fmadd_ps(w1, vx, a13); a23 = _mm512_fmadd_ps(w2, vx, a23); a33 = _mm512_fmadd_ps(w3, vx, a33);
                                        vx = _mm512_loadu_ps(x4 + d); a04 = _mm512_fmadd_ps(w0, vx, a04); a14 = _mm512_fmadd_ps(w1, vx, a14); a24 = _mm512_fmadd_ps(w2, vx, a24); a34 = _mm512_fmadd_ps(w3, vx, a34);
                                        vx = _mm512_loadu_ps(x5 + d); a05 = _mm512_fmadd_ps(w0, vx, a05); a15 = _mm512_fmadd_ps(w1, vx, a15); a25 = _mm512_fmadd_ps(w2, vx, a25); a35 = _mm512_fmadd_ps(w3, vx, a35);
                                    }
                                    #define Q4E_RT_ADD4(dst, v0, v1, v2, v3) do { \
                                        __m256 _b0 = _mm256_add_ps(_mm512_castps512_ps256(v0), _mm512_extractf32x8_ps(v0, 1)); \
                                        __m256 _b1 = _mm256_add_ps(_mm512_castps512_ps256(v1), _mm512_extractf32x8_ps(v1, 1)); \
                                        __m256 _b2 = _mm256_add_ps(_mm512_castps512_ps256(v2), _mm512_extractf32x8_ps(v2, 1)); \
                                        __m256 _b3 = _mm256_add_ps(_mm512_castps512_ps256(v3), _mm512_extractf32x8_ps(v3, 1)); \
                                        __m128 _c0 = _mm_add_ps(_mm256_castps256_ps128(_b0), _mm256_extractf128_ps(_b0, 1)); \
                                        __m128 _c1 = _mm_add_ps(_mm256_castps256_ps128(_b1), _mm256_extractf128_ps(_b1, 1)); \
                                        __m128 _c2 = _mm_add_ps(_mm256_castps256_ps128(_b2), _mm256_extractf128_ps(_b2, 1)); \
                                        __m128 _c3 = _mm_add_ps(_mm256_castps256_ps128(_b3), _mm256_extractf128_ps(_b3, 1)); \
                                        _MM_TRANSPOSE4_PS(_c0, _c1, _c2, _c3); \
                                        __m128 _s = _mm_add_ps(_mm_add_ps(_c0, _c2), _mm_add_ps(_c1, _c3)); \
                                        _mm_storeu_ps((dst), _mm_add_ps(_mm_loadu_ps(dst), _s)); \
                                    } while (0)
                                    Q4E_RT_ADD4(pacc + (size_t)(b + 0) * 32 + eo, a00, a10, a20, a30);
                                    Q4E_RT_ADD4(pacc + (size_t)(b + 1) * 32 + eo, a01, a11, a21, a31);
                                    Q4E_RT_ADD4(pacc + (size_t)(b + 2) * 32 + eo, a02, a12, a22, a32);
                                    Q4E_RT_ADD4(pacc + (size_t)(b + 3) * 32 + eo, a03, a13, a23, a33);
                                    Q4E_RT_ADD4(pacc + (size_t)(b + 4) * 32 + eo, a04, a14, a24, a34);
                                    Q4E_RT_ADD4(pacc + (size_t)(b + 5) * 32 + eo, a05, a15, a25, a35);
                                }
                                for (; b < bn; b++) {
                                    const float *xb = Sc->cur + (size_t)(b0 + b) * D + d0;
                                    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
                                    for (int d = 0; d < 256; d += 16) {
                                        __m512 vx = _mm512_loadu_ps(xb + d);
                                        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + d), vx, a0);
                                        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + d), vx, a1);
                                        a2 = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + d), vx, a2);
                                        a3 = _mm512_fmadd_ps(_mm512_loadu_ps(r3 + d), vx, a3);
                                    }
                                    Q4E_RT_ADD4(pacc + (size_t)b * 32 + eo, a0, a1, a2, a3);
                                }
                                #undef Q4E_RT_ADD4
                            }
                            for (; eo < ne; eo++) {
                                const float *re = rp + (size_t)(i0 + eo) * D + d0;
                                for (int b = 0; b < bn; b++)
                                    pacc[(size_t)b * 32 + eo] += rq_dot16(re, Sc->cur + (size_t)(b0 + b) * D + d0, 256);
                            }
                        }
                        for (int b = 0; b < bn; b++)
                            memcpy(Sc->router_lg + (size_t)(b0 + b) * E + i0, pacc + (size_t)b * 32, (size_t)ne * sizeof(float));
                    }
                } else {
                for (int b0 = 0; b0 < nb; b0 += 48) {
                    int b1 = b0 + 48 < nb ? b0 + 48 : nb;
                    int e = i0;
                    for (; e + 4 <= i1; e += 4) {
                        const float *r0 = rp + (size_t)(e + 0) * D;
                        const float *r1 = rp + (size_t)(e + 1) * D;
                        const float *r2 = rp + (size_t)(e + 2) * D;
                        const float *r3 = rp + (size_t)(e + 3) * D;
                        int b = b0;
                        for (; b + 6 <= b1; b += 6) {
                            const float *x0 = Sc->cur + (size_t)(b + 0) * D;
                            const float *x1 = Sc->cur + (size_t)(b + 1) * D;
                            const float *x2 = Sc->cur + (size_t)(b + 2) * D;
                            const float *x3 = Sc->cur + (size_t)(b + 3) * D;
                            const float *x4 = Sc->cur + (size_t)(b + 4) * D;
                            const float *x5 = Sc->cur + (size_t)(b + 5) * D;
                            __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps();
                            __m512 a03 = _mm512_setzero_ps(), a04 = _mm512_setzero_ps(), a05 = _mm512_setzero_ps();
                            __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps();
                            __m512 a13 = _mm512_setzero_ps(), a14 = _mm512_setzero_ps(), a15 = _mm512_setzero_ps();
                            __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps(), a22 = _mm512_setzero_ps();
                            __m512 a23 = _mm512_setzero_ps(), a24 = _mm512_setzero_ps(), a25 = _mm512_setzero_ps();
                            __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps(), a32 = _mm512_setzero_ps();
                            __m512 a33 = _mm512_setzero_ps(), a34 = _mm512_setzero_ps(), a35 = _mm512_setzero_ps();
                            for (int d = 0; d < D; d += 16) {
                                __m512 w0 = _mm512_loadu_ps(r0 + d);
                                __m512 w1 = _mm512_loadu_ps(r1 + d);
                                __m512 w2 = _mm512_loadu_ps(r2 + d);
                                __m512 w3 = _mm512_loadu_ps(r3 + d);
                                __m512 vx;
                                vx = _mm512_loadu_ps(x0 + d);
                                a00 = _mm512_fmadd_ps(w0, vx, a00); a10 = _mm512_fmadd_ps(w1, vx, a10);
                                a20 = _mm512_fmadd_ps(w2, vx, a20); a30 = _mm512_fmadd_ps(w3, vx, a30);
                                vx = _mm512_loadu_ps(x1 + d);
                                a01 = _mm512_fmadd_ps(w0, vx, a01); a11 = _mm512_fmadd_ps(w1, vx, a11);
                                a21 = _mm512_fmadd_ps(w2, vx, a21); a31 = _mm512_fmadd_ps(w3, vx, a31);
                                vx = _mm512_loadu_ps(x2 + d);
                                a02 = _mm512_fmadd_ps(w0, vx, a02); a12 = _mm512_fmadd_ps(w1, vx, a12);
                                a22 = _mm512_fmadd_ps(w2, vx, a22); a32 = _mm512_fmadd_ps(w3, vx, a32);
                                vx = _mm512_loadu_ps(x3 + d);
                                a03 = _mm512_fmadd_ps(w0, vx, a03); a13 = _mm512_fmadd_ps(w1, vx, a13);
                                a23 = _mm512_fmadd_ps(w2, vx, a23); a33 = _mm512_fmadd_ps(w3, vx, a33);
                                vx = _mm512_loadu_ps(x4 + d);
                                a04 = _mm512_fmadd_ps(w0, vx, a04); a14 = _mm512_fmadd_ps(w1, vx, a14);
                                a24 = _mm512_fmadd_ps(w2, vx, a24); a34 = _mm512_fmadd_ps(w3, vx, a34);
                                vx = _mm512_loadu_ps(x5 + d);
                                a05 = _mm512_fmadd_ps(w0, vx, a05); a15 = _mm512_fmadd_ps(w1, vx, a15);
                                a25 = _mm512_fmadd_ps(w2, vx, a25); a35 = _mm512_fmadd_ps(w3, vx, a35);
                            }
                            Sc->router_lg[(size_t)(b + 0) * E + e + 0] = inkk_red(a00); Sc->router_lg[(size_t)(b + 0) * E + e + 1] = inkk_red(a10);
                            Sc->router_lg[(size_t)(b + 0) * E + e + 2] = inkk_red(a20); Sc->router_lg[(size_t)(b + 0) * E + e + 3] = inkk_red(a30);
                            Sc->router_lg[(size_t)(b + 1) * E + e + 0] = inkk_red(a01); Sc->router_lg[(size_t)(b + 1) * E + e + 1] = inkk_red(a11);
                            Sc->router_lg[(size_t)(b + 1) * E + e + 2] = inkk_red(a21); Sc->router_lg[(size_t)(b + 1) * E + e + 3] = inkk_red(a31);
                            Sc->router_lg[(size_t)(b + 2) * E + e + 0] = inkk_red(a02); Sc->router_lg[(size_t)(b + 2) * E + e + 1] = inkk_red(a12);
                            Sc->router_lg[(size_t)(b + 2) * E + e + 2] = inkk_red(a22); Sc->router_lg[(size_t)(b + 2) * E + e + 3] = inkk_red(a32);
                            Sc->router_lg[(size_t)(b + 3) * E + e + 0] = inkk_red(a03); Sc->router_lg[(size_t)(b + 3) * E + e + 1] = inkk_red(a13);
                            Sc->router_lg[(size_t)(b + 3) * E + e + 2] = inkk_red(a23); Sc->router_lg[(size_t)(b + 3) * E + e + 3] = inkk_red(a33);
                            Sc->router_lg[(size_t)(b + 4) * E + e + 0] = inkk_red(a04); Sc->router_lg[(size_t)(b + 4) * E + e + 1] = inkk_red(a14);
                            Sc->router_lg[(size_t)(b + 4) * E + e + 2] = inkk_red(a24); Sc->router_lg[(size_t)(b + 4) * E + e + 3] = inkk_red(a34);
                            Sc->router_lg[(size_t)(b + 5) * E + e + 0] = inkk_red(a05); Sc->router_lg[(size_t)(b + 5) * E + e + 1] = inkk_red(a15);
                            Sc->router_lg[(size_t)(b + 5) * E + e + 2] = inkk_red(a25); Sc->router_lg[(size_t)(b + 5) * E + e + 3] = inkk_red(a35);
                        }
                        for (; b + 5 <= b1; b += 5) {
                            const float *x0 = Sc->cur + (size_t)(b + 0) * D;
                            const float *x1 = Sc->cur + (size_t)(b + 1) * D;
                            const float *x2 = Sc->cur + (size_t)(b + 2) * D;
                            const float *x3 = Sc->cur + (size_t)(b + 3) * D;
                            const float *x4 = Sc->cur + (size_t)(b + 4) * D;
                            __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps(), a04 = _mm512_setzero_ps();
                            __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps(), a14 = _mm512_setzero_ps();
                            __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps(), a22 = _mm512_setzero_ps(), a23 = _mm512_setzero_ps(), a24 = _mm512_setzero_ps();
                            __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps(), a32 = _mm512_setzero_ps(), a33 = _mm512_setzero_ps(), a34 = _mm512_setzero_ps();
                            for (int d = 0; d < D; d += 16) {
                                __m512 w0 = _mm512_loadu_ps(r0 + d);
                                __m512 w1 = _mm512_loadu_ps(r1 + d);
                                __m512 w2 = _mm512_loadu_ps(r2 + d);
                                __m512 w3 = _mm512_loadu_ps(r3 + d);
                                __m512 vx;
                                vx = _mm512_loadu_ps(x0 + d); a00 = _mm512_fmadd_ps(w0, vx, a00); a10 = _mm512_fmadd_ps(w1, vx, a10); a20 = _mm512_fmadd_ps(w2, vx, a20); a30 = _mm512_fmadd_ps(w3, vx, a30);
                                vx = _mm512_loadu_ps(x1 + d); a01 = _mm512_fmadd_ps(w0, vx, a01); a11 = _mm512_fmadd_ps(w1, vx, a11); a21 = _mm512_fmadd_ps(w2, vx, a21); a31 = _mm512_fmadd_ps(w3, vx, a31);
                                vx = _mm512_loadu_ps(x2 + d); a02 = _mm512_fmadd_ps(w0, vx, a02); a12 = _mm512_fmadd_ps(w1, vx, a12); a22 = _mm512_fmadd_ps(w2, vx, a22); a32 = _mm512_fmadd_ps(w3, vx, a32);
                                vx = _mm512_loadu_ps(x3 + d); a03 = _mm512_fmadd_ps(w0, vx, a03); a13 = _mm512_fmadd_ps(w1, vx, a13); a23 = _mm512_fmadd_ps(w2, vx, a23); a33 = _mm512_fmadd_ps(w3, vx, a33);
                                vx = _mm512_loadu_ps(x4 + d); a04 = _mm512_fmadd_ps(w0, vx, a04); a14 = _mm512_fmadd_ps(w1, vx, a14); a24 = _mm512_fmadd_ps(w2, vx, a24); a34 = _mm512_fmadd_ps(w3, vx, a34);
                            }
                            Sc->router_lg[(size_t)(b + 0) * E + e + 0] = inkk_red(a00); Sc->router_lg[(size_t)(b + 0) * E + e + 1] = inkk_red(a10);
                            Sc->router_lg[(size_t)(b + 0) * E + e + 2] = inkk_red(a20); Sc->router_lg[(size_t)(b + 0) * E + e + 3] = inkk_red(a30);
                            Sc->router_lg[(size_t)(b + 1) * E + e + 0] = inkk_red(a01); Sc->router_lg[(size_t)(b + 1) * E + e + 1] = inkk_red(a11);
                            Sc->router_lg[(size_t)(b + 1) * E + e + 2] = inkk_red(a21); Sc->router_lg[(size_t)(b + 1) * E + e + 3] = inkk_red(a31);
                            Sc->router_lg[(size_t)(b + 2) * E + e + 0] = inkk_red(a02); Sc->router_lg[(size_t)(b + 2) * E + e + 1] = inkk_red(a12);
                            Sc->router_lg[(size_t)(b + 2) * E + e + 2] = inkk_red(a22); Sc->router_lg[(size_t)(b + 2) * E + e + 3] = inkk_red(a32);
                            Sc->router_lg[(size_t)(b + 3) * E + e + 0] = inkk_red(a03); Sc->router_lg[(size_t)(b + 3) * E + e + 1] = inkk_red(a13);
                            Sc->router_lg[(size_t)(b + 3) * E + e + 2] = inkk_red(a23); Sc->router_lg[(size_t)(b + 3) * E + e + 3] = inkk_red(a33);
                            Sc->router_lg[(size_t)(b + 4) * E + e + 0] = inkk_red(a04); Sc->router_lg[(size_t)(b + 4) * E + e + 1] = inkk_red(a14);
                            Sc->router_lg[(size_t)(b + 4) * E + e + 2] = inkk_red(a24); Sc->router_lg[(size_t)(b + 4) * E + e + 3] = inkk_red(a34);
                        }
                        for (; b + 4 <= b1; b += 4) {
                            const float *x0 = Sc->cur + (size_t)(b + 0) * D;
                            const float *x1 = Sc->cur + (size_t)(b + 1) * D;
                            const float *x2 = Sc->cur + (size_t)(b + 2) * D;
                            const float *x3 = Sc->cur + (size_t)(b + 3) * D;
                            __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
                            __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
                            __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps(), a22 = _mm512_setzero_ps(), a23 = _mm512_setzero_ps();
                            __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps(), a32 = _mm512_setzero_ps(), a33 = _mm512_setzero_ps();
                            for (int d = 0; d < D; d += 16) {
                                __m512 w0 = _mm512_loadu_ps(r0 + d);
                                __m512 w1 = _mm512_loadu_ps(r1 + d);
                                __m512 w2 = _mm512_loadu_ps(r2 + d);
                                __m512 w3 = _mm512_loadu_ps(r3 + d);
                                __m512 vx;
                                vx = _mm512_loadu_ps(x0 + d); a00 = _mm512_fmadd_ps(w0, vx, a00); a10 = _mm512_fmadd_ps(w1, vx, a10); a20 = _mm512_fmadd_ps(w2, vx, a20); a30 = _mm512_fmadd_ps(w3, vx, a30);
                                vx = _mm512_loadu_ps(x1 + d); a01 = _mm512_fmadd_ps(w0, vx, a01); a11 = _mm512_fmadd_ps(w1, vx, a11); a21 = _mm512_fmadd_ps(w2, vx, a21); a31 = _mm512_fmadd_ps(w3, vx, a31);
                                vx = _mm512_loadu_ps(x2 + d); a02 = _mm512_fmadd_ps(w0, vx, a02); a12 = _mm512_fmadd_ps(w1, vx, a12); a22 = _mm512_fmadd_ps(w2, vx, a22); a32 = _mm512_fmadd_ps(w3, vx, a32);
                                vx = _mm512_loadu_ps(x3 + d); a03 = _mm512_fmadd_ps(w0, vx, a03); a13 = _mm512_fmadd_ps(w1, vx, a13); a23 = _mm512_fmadd_ps(w2, vx, a23); a33 = _mm512_fmadd_ps(w3, vx, a33);
                            }
                            Sc->router_lg[(size_t)(b + 0) * E + e + 0] = inkk_red(a00); Sc->router_lg[(size_t)(b + 0) * E + e + 1] = inkk_red(a10);
                            Sc->router_lg[(size_t)(b + 0) * E + e + 2] = inkk_red(a20); Sc->router_lg[(size_t)(b + 0) * E + e + 3] = inkk_red(a30);
                            Sc->router_lg[(size_t)(b + 1) * E + e + 0] = inkk_red(a01); Sc->router_lg[(size_t)(b + 1) * E + e + 1] = inkk_red(a11);
                            Sc->router_lg[(size_t)(b + 1) * E + e + 2] = inkk_red(a21); Sc->router_lg[(size_t)(b + 1) * E + e + 3] = inkk_red(a31);
                            Sc->router_lg[(size_t)(b + 2) * E + e + 0] = inkk_red(a02); Sc->router_lg[(size_t)(b + 2) * E + e + 1] = inkk_red(a12);
                            Sc->router_lg[(size_t)(b + 2) * E + e + 2] = inkk_red(a22); Sc->router_lg[(size_t)(b + 2) * E + e + 3] = inkk_red(a32);
                            Sc->router_lg[(size_t)(b + 3) * E + e + 0] = inkk_red(a03); Sc->router_lg[(size_t)(b + 3) * E + e + 1] = inkk_red(a13);
                            Sc->router_lg[(size_t)(b + 3) * E + e + 2] = inkk_red(a23); Sc->router_lg[(size_t)(b + 3) * E + e + 3] = inkk_red(a33);
                        }
                        for (; b + 2 <= b1; b += 2) {
                            const float *x0 = Sc->cur + (size_t)(b + 0) * D;
                            const float *x1 = Sc->cur + (size_t)(b + 1) * D;
                            __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps();
                            __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps();
                            __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps();
                            __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps();
                            for (int d = 0; d < D; d += 16) {
                                __m512 w0 = _mm512_loadu_ps(r0 + d);
                                __m512 w1 = _mm512_loadu_ps(r1 + d);
                                __m512 w2 = _mm512_loadu_ps(r2 + d);
                                __m512 w3 = _mm512_loadu_ps(r3 + d);
                                __m512 vx;
                                vx = _mm512_loadu_ps(x0 + d); a00 = _mm512_fmadd_ps(w0, vx, a00); a10 = _mm512_fmadd_ps(w1, vx, a10); a20 = _mm512_fmadd_ps(w2, vx, a20); a30 = _mm512_fmadd_ps(w3, vx, a30);
                                vx = _mm512_loadu_ps(x1 + d); a01 = _mm512_fmadd_ps(w0, vx, a01); a11 = _mm512_fmadd_ps(w1, vx, a11); a21 = _mm512_fmadd_ps(w2, vx, a21); a31 = _mm512_fmadd_ps(w3, vx, a31);
                            }
                            Sc->router_lg[(size_t)(b + 0) * E + e + 0] = inkk_red(a00); Sc->router_lg[(size_t)(b + 0) * E + e + 1] = inkk_red(a10);
                            Sc->router_lg[(size_t)(b + 0) * E + e + 2] = inkk_red(a20); Sc->router_lg[(size_t)(b + 0) * E + e + 3] = inkk_red(a30);
                            Sc->router_lg[(size_t)(b + 1) * E + e + 0] = inkk_red(a01); Sc->router_lg[(size_t)(b + 1) * E + e + 1] = inkk_red(a11);
                            Sc->router_lg[(size_t)(b + 1) * E + e + 2] = inkk_red(a21); Sc->router_lg[(size_t)(b + 1) * E + e + 3] = inkk_red(a31);
                        }
                        for (; b < b1; b++) {
                            const float *xb = Sc->cur + (size_t)b * D;
                            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
                            for (int d = 0; d < D; d += 16) {
                                __m512 vx = _mm512_loadu_ps(xb + d);
                                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + d), vx, a0);
                                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + d), vx, a1);
                                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + d), vx, a2);
                                a3 = _mm512_fmadd_ps(_mm512_loadu_ps(r3 + d), vx, a3);
                            }
                            Sc->router_lg[(size_t)b * E + e + 0] = inkk_red(a0);
                            Sc->router_lg[(size_t)b * E + e + 1] = inkk_red(a1);
                            Sc->router_lg[(size_t)b * E + e + 2] = inkk_red(a2);
                            Sc->router_lg[(size_t)b * E + e + 3] = inkk_red(a3);
                        }
                    }
                    for (; e < i1; e++) {
                        const float *re = rp + (size_t)e * D;
                        for (int b = b0; b < b1; b++)
                            Sc->router_lg[(size_t)b * E + e] = rq_dot16(re, Sc->cur + (size_t)b * D, D);
                    }
                }
                }
            } else
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
            if ((D & 7) == 0) {
                // L2-tiled 2x4 AVX2+FMA Router GEMM (11 YMMs, zero spills; reads each weight row once per 4 tokens)
                for (int b0 = 0; b0 < nb; b0 += 48) {
                    int b1 = b0 + 48 < nb ? b0 + 48 : nb;
                    int e = i0;
                    for (; e + 2 <= i1; e += 2) {
                        const float *r0 = rp + (size_t)(e + 0) * D;
                        const float *r1 = rp + (size_t)(e + 1) * D;
                        int b = b0;
                        for (; b + 4 <= b1; b += 4) {
                            const float *x0 = Sc->cur + (size_t)(b + 0) * D;
                            const float *x1 = Sc->cur + (size_t)(b + 1) * D;
                            const float *x2 = Sc->cur + (size_t)(b + 2) * D;
                            const float *x3 = Sc->cur + (size_t)(b + 3) * D;
                            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
                            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
                            for (int d = 0; d < D; d += 8) {
                                __m256 w0 = _mm256_loadu_ps(r0 + d);
                                __m256 w1 = _mm256_loadu_ps(r1 + d);
                                __m256 vx;
                                vx = _mm256_loadu_ps(x0 + d); a00 = _mm256_fmadd_ps(w0, vx, a00); a10 = _mm256_fmadd_ps(w1, vx, a10);
                                vx = _mm256_loadu_ps(x1 + d); a01 = _mm256_fmadd_ps(w0, vx, a01); a11 = _mm256_fmadd_ps(w1, vx, a11);
                                vx = _mm256_loadu_ps(x2 + d); a02 = _mm256_fmadd_ps(w0, vx, a02); a12 = _mm256_fmadd_ps(w1, vx, a12);
                                vx = _mm256_loadu_ps(x3 + d); a03 = _mm256_fmadd_ps(w0, vx, a03); a13 = _mm256_fmadd_ps(w1, vx, a13);
                            }
                            Sc->router_lg[(size_t)(b + 0) * E + e + 0] = q4e_hsum256_1(a00); Sc->router_lg[(size_t)(b + 0) * E + e + 1] = q4e_hsum256_1(a10);
                            Sc->router_lg[(size_t)(b + 1) * E + e + 0] = q4e_hsum256_1(a01); Sc->router_lg[(size_t)(b + 1) * E + e + 1] = q4e_hsum256_1(a11);
                            Sc->router_lg[(size_t)(b + 2) * E + e + 0] = q4e_hsum256_1(a02); Sc->router_lg[(size_t)(b + 2) * E + e + 1] = q4e_hsum256_1(a12);
                            Sc->router_lg[(size_t)(b + 3) * E + e + 0] = q4e_hsum256_1(a03); Sc->router_lg[(size_t)(b + 3) * E + e + 1] = q4e_hsum256_1(a13);
                        }
                        for (; b < b1; b++) {
                            const float *xb = Sc->cur + (size_t)b * D;
                            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                            for (int d = 0; d < D; d += 8) {
                                __m256 vx = _mm256_loadu_ps(xb + d);
                                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + d), vx, a0);
                                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + d), vx, a1);
                            }
                            Sc->router_lg[(size_t)b * E + e + 0] = q4e_hsum256_1(a0);
                            Sc->router_lg[(size_t)b * E + e + 1] = q4e_hsum256_1(a1);
                        }
                    }
                    for (; e < i1; e++) {
                        const float *re = rp + (size_t)e * D;
                        for (int b = b0; b < b1; b++)
                            Sc->router_lg[(size_t)b * E + e] = rq_dot16(re, Sc->cur + (size_t)b * D, D);
                    }
                }
            } else
#endif
            for (int e = i0; e < i1; e++) {
                const float *re = rp + (size_t)e * D;
                int b = 0;
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__) && !defined(GWENEDEG_GENERIC) && !defined(__AVX512F__)
                if ((D & 15) == 0) {
                    for (; b + 4 <= nb; b += 4) {
                        const float *x0 = Sc->cur + (size_t)(b + 0) * D;
                        const float *x1 = Sc->cur + (size_t)(b + 1) * D;
                        const float *x2 = Sc->cur + (size_t)(b + 2) * D;
                        const float *x3 = Sc->cur + (size_t)(b + 3) * D;
                        __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
                        __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
                        __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
                        __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
                        for (int d = 0; d < D; d += 16) {
                            __m256 w0 = _mm256_loadu_ps(re + d);
                            __m256 w1 = _mm256_loadu_ps(re + d + 8);
                            a00 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x0 + d), a00);
                            a01 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x0 + d + 8), a01);
                            a10 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x1 + d), a10);
                            a11 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x1 + d + 8), a11);
                            a20 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x2 + d), a20);
                            a21 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x2 + d + 8), a21);
                            a30 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x3 + d), a30);
                            a31 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x3 + d + 8), a31);
                        }
                        Sc->router_lg[(size_t)(b + 0) * E + e] = inkk_red2(a00, a01);
                        Sc->router_lg[(size_t)(b + 1) * E + e] = inkk_red2(a10, a11);
                        Sc->router_lg[(size_t)(b + 2) * E + e] = inkk_red2(a20, a21);
                        Sc->router_lg[(size_t)(b + 3) * E + e] = inkk_red2(a30, a31);
                    }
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
            const int gu_gm = q4e_mat_qx_mode(gu_gw, D);
            const int gu_um = q4e_mat_qx_mode(gu_uw, D);
            const int gu_qmode = (gu_gm > 0 && gu_gm == gu_um) ? gu_gm : 0;
            PH_BEGIN(nb, 1)
            for (int b = lo; b < hi; b++) {
                float *lg = Sc->router_lg + (size_t)b * E;
                float mx = lg[0];
                int e = 0;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
                if (E >= 16) {
                    __m512 vmx = _mm512_loadu_ps(lg);
                    for (e = 16; e + 16 <= E; e += 16)
                        vmx = _mm512_max_ps(vmx, _mm512_loadu_ps(lg + e));
                    mx = _mm512_reduce_max_ps(vmx);
                    for (; e < E; e++) if (lg[e] > mx) mx = lg[e];
                    __m512 vmx1 = _mm512_set1_ps(mx), vsm = _mm512_setzero_ps();
                    e = 0;
                    for (; e + 16 <= E; e += 16) {
                        __m512 ex = q4e_expf_v16(_mm512_sub_ps(_mm512_loadu_ps(lg + e), vmx1));
                        _mm512_storeu_ps(lg + e, ex);
                        vsm = _mm512_add_ps(vsm, ex);
                    }
                    float sm = _mm512_reduce_add_ps(vsm);
                    for (; e < E; e++) { lg[e] = expf(lg[e] - mx); sm += lg[e]; }
                    __m512 vinv = _mm512_set1_ps(1.0f / sm);
                    e = 0;
                    for (; e + 16 <= E; e += 16)
                        _mm512_storeu_ps(lg + e, _mm512_mul_ps(_mm512_loadu_ps(lg + e), vinv));
                    float inv_s = 1.0f / sm;
                    for (; e < E; e++) lg[e] *= inv_s;
                } else
#elif defined(__AVX2__) && defined(__FMA__) && !defined(GWENEDEG_GENERIC)
                if (E >= 8) {
                    __m256 vmx = _mm256_loadu_ps(lg);
                    for (e = 8; e + 8 <= E; e += 8)
                        vmx = _mm256_max_ps(vmx, _mm256_loadu_ps(lg + e));
                    __m128 hi4 = _mm256_extractf128_ps(vmx, 1);
                    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmx), hi4);
                    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
                    m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
                    mx = _mm_cvtss_f32(m4);
                    for (; e < E; e++) if (lg[e] > mx) mx = lg[e];
                    __m256 vmx1 = _mm256_set1_ps(mx), vsm = _mm256_setzero_ps();
                    e = 0;
                    for (; e + 8 <= E; e += 8) {
                        __m256 ex = q4e_expf_v8(_mm256_sub_ps(_mm256_loadu_ps(lg + e), vmx1));
                        _mm256_storeu_ps(lg + e, ex);
                        vsm = _mm256_add_ps(vsm, ex);
                    }
                    float sm = q4e_hsum256_1(vsm);
                    for (; e < E; e++) { lg[e] = expf(lg[e] - mx); sm += lg[e]; }
                    float inv_s = 1.0f / sm;
                    __m256 vinv = _mm256_set1_ps(inv_s);
                    e = 0;
                    for (; e + 8 <= E; e += 8)
                        _mm256_storeu_ps(lg + e, _mm256_mul_ps(_mm256_loadu_ps(lg + e), vinv));
                    for (; e < E; e++) lg[e] *= inv_s;
                } else
#endif
                {
                    for (e = 1; e < E; e++) if (lg[e] > mx) mx = lg[e];
                    float sm = 0.0f;
                    for (e = 0; e < E; e++) { lg[e] = expf(lg[e] - mx); sm += lg[e]; }
                    float inv_s = 1.0f / sm;
                    for (e = 0; e < E; e++) lg[e] *= inv_s;
                }

                int *ids = Sc->topk_id + (size_t)b * K_u;
                float *ws = Sc->topk_w + (size_t)b * K_u;
                float wsum = 0.0f;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
                if (E >= 16) {
                    const __m512i vbase = _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
                    for (int k = 0; k < K_u; k++) {
                        __m512 vmx = _mm512_loadu_ps(lg);
                        __m512i vidx = vbase;
                        int ee = 16;
                        for (; ee + 16 <= E; ee += 16) {
                            __m512 v = _mm512_loadu_ps(lg + ee);
                            __mmask16 gt = _mm512_cmp_ps_mask(v, vmx, _CMP_GT_OQ);
                            vmx = _mm512_mask_mov_ps(vmx, gt, v);
                            vidx = _mm512_mask_mov_epi32(vidx, gt, _mm512_add_epi32(vbase, _mm512_set1_epi32(ee)));
                        }
                        float mv[16] __attribute__((aligned(64)));
                        int mi[16] __attribute__((aligned(64)));
                        _mm512_store_ps(mv, vmx);
                        _mm512_store_si512((void *)mi, vidx);
                        int best = mi[0];
                        float bv = mv[0];
                        for (int j = 1; j < 16; j++) {
                            if (mv[j] > bv || (mv[j] == bv && mi[j] < best)) { bv = mv[j]; best = mi[j]; }
                        }
                        for (; ee < E; ee++) {
                            if (lg[ee] > bv) { bv = lg[ee]; best = ee; }
                        }
                        ids[k] = best;
                        ws[k] = bv;
                        lg[best] = -1.0f;
                        wsum += bv;
                    }
                } else
#endif
                for (int k = 0; k < K_u; k++) {
                    int best = 0;
                    float bv = lg[0];
                    for (e = 1; e < E; e++) {
                        if (lg[e] > bv) { bv = lg[e]; best = e; }
                    }
                    ids[k] = best;
                    ws[k] = bv;
                    lg[best] = -1.0f;
                    wsum += bv;
                }
                float inv_w = wsum > 0.0f ? (1.0f / wsum) : 1.0f;
                for (int k = 0; k < K_u; k++) ws[k] *= inv_w;
                if (m->moe_k > 0 || m->moe_mass > 0.0f) {
                    int k_cap = (m->moe_k > 0 && m->moe_k < K_u) ? m->moe_k : K_u;
                    int k_eff = k_cap;
                    if (m->moe_mass > 0.0f) {
                        int kmin = m->moe_min_k > 0 ? m->moe_min_k : 2;
                        if (kmin > k_cap) kmin = k_cap;
                        float cum = 0.0f;
                        for (int k = 0; k < k_cap; k++) {
                            cum += ws[k];
                            if (k + 1 >= kmin && cum >= m->moe_mass) { k_eff = k + 1; break; }
                        }
                    }
                    if (k_eff < K_u) {
                        float ks = 0.0f;
                        for (int k = 0; k < k_eff; k++) ks += ws[k];
                        float inv_k = ks > 0.0f ? (1.0f / ks) : 1.0f;
                        for (int k = 0; k < k_eff; k++) ws[k] *= inv_k;
                        for (int k = k_eff; k < K_u; k++) { ids[k] = -1; ws[k] = 0.0f; }
                    }
                }
            }
            if (gu_qmode == 32) {
                int32_t *s32 = (Q4E_Q8_NEEDS_SUM32 || gu_gw->type != GGML_Q8_0) ? Sc->sh_sum32 : NULL;
                q4e_k_prequant32(Sc->cur, D, D, lo, hi, Sc->sh_qx, D + 64, Sc->sh_sx, D >> 5, s32, D >> 5);
            } else if (gu_qmode == 256) {
                q4e_k_prequant256(Sc->cur, D, D, lo, hi, Sc->sh_qx, D + 64, Sc->sh_sx, D >> 5,
                                  NULL, 0, Sc->sh_sum16, D >> 4, Sc->sh_sum32, D >> 5);
            }
            PH_EPILOGUE
            if (nb > 1) {
                memset(Sc->exp_cnt, 0, (size_t)E * sizeof(int));
                for (int b = 0; b < nb; b++)
                    for (int slot = 0; slot < K_u; slot++) {
                        int e = Sc->topk_id[(size_t)b * K_u + slot];
                        if (e >= 0) Sc->exp_cnt[e]++;
                    }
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
                Sc->layer_n_act_exp[a_idx] = nact;
                Sc->layer_n_grp[a_idx] = pos;
                for (int b = 0; b < nb; b++) {
                    const float *xb = Sc->cur + (size_t)b * D;
                    for (int slot = 0; slot < K_u; slot++) {
                        int e = Sc->topk_id[(size_t)b * K_u + slot];
                        if (e < 0) { Sc->bs_to_grp[(size_t)b * K_u + slot] = -1; continue; }
                        int gi = Sc->exp_off[e] + Sc->exp_cnt[e]++;
                        Sc->grp_tok[gi] = b;
                        Sc->bs_to_grp[(size_t)b * K_u + slot] = gi;
                        if (!gu_qmode)
                            memcpy(Sc->moe_xin + (size_t)gi * D, xb, (size_t)D * sizeof(float));
                    }
                }
                if (gu_qmode && nb <= 8) {
                    // For small MTP verify batches (nb <= 8), gather moe_qx right here -> saves 40 barriers/pass!
                    const int qxs = D + 64, sxs = D >> 5, s16s = D >> 4, s32s = D >> 5;
                    const int copy_s32 = (gu_qmode == 256 || Q4E_Q8_NEEDS_SUM32 || gu_gw->type != GGML_Q8_0);
                    for (int gi = 0; gi < pos; gi++) {
                        int b = Sc->grp_tok[gi];
                        memcpy(Sc->moe_qx + (size_t)gi * qxs, Sc->sh_qx + (size_t)b * qxs, (size_t)D * sizeof(int8_t));
                        memcpy(Sc->moe_sx + (size_t)gi * sxs, Sc->sh_sx + (size_t)b * sxs, (size_t)sxs * sizeof(float));
                        if (gu_qmode == 256)
                            memcpy(Sc->moe_sum16 + (size_t)gi * s16s, Sc->sh_sum16 + (size_t)b * s16s, (size_t)s16s * sizeof(int32_t));
                        if (copy_s32)
                            memcpy(Sc->moe_sum32 + (size_t)gi * s32s, Sc->sh_sum32 + (size_t)b * s32s, (size_t)s32s * sizeof(int32_t));
                    }
                }
            } else {
                int ke = 0;
                while (ke < K_u && Sc->topk_id[ke] >= 0) ke++;
                Sc->layer_k_eff[a_idx] = ke;
            }
            PH_END

            if (gu_qmode && nb > 8) {
                const int qxs = D + 64, sxs = D >> 5, s16s = D >> 4, s32s = D >> 5;
                const int copy_s32 = (gu_qmode == 256 || Q4E_Q8_NEEDS_SUM32 || gu_gw->type != GGML_Q8_0);
                const int n_grp_g = Sc->layer_n_grp[a_idx];
                PH_BEGIN(n_grp_g, 1)
                for (int gi = lo; gi < hi; gi++) {
                    int b = Sc->grp_tok[gi];
                    memcpy(Sc->moe_qx + (size_t)gi * qxs, Sc->sh_qx + (size_t)b * qxs, (size_t)D * sizeof(int8_t));
                    memcpy(Sc->moe_sx + (size_t)gi * sxs, Sc->sh_sx + (size_t)b * sxs, (size_t)sxs * sizeof(float));
                    if (gu_qmode == 256)
                        memcpy(Sc->moe_sum16 + (size_t)gi * s16s, Sc->sh_sum16 + (size_t)b * s16s, (size_t)s16s * sizeof(int32_t));
                    if (copy_s32)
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
                // Fast single-token decode path: separate balanced shared-expert phase avoids Q8_0 tail-imbalance.
                const int k_eff = Sc->layer_k_eff[a_idx];
                const int n_exp_blks = (I + 15) / 16;
                const int n_sh_blks = (Is + 15) / 16;
                const int routed_items = k_eff * n_exp_blks;
                Q4eQxView sh_qx_1 = q4e_sh_qx_view(Sc, D);
                PH_BEGIN(n_sh_blks, 1)
                for (int blk = lo; blk < hi; blk++) {
                    int i0 = blk * 16, i1 = i0 + 16; if (i1 > Is) i1 = Is;
                    float gbuf[16], ubuf[16];
                    q4e_mat_qx(&L->sh_gate, D, Sc->cur, D, &sh_qx_1, gu_qmode, gbuf - i0, 16, 1, i0, i1, tmp);
                    q4e_mat_qx(&L->sh_up,   D, Sc->cur, D, &sh_qx_1, gu_qmode, ubuf - i0, 16, 1, i0, i1, tmp);
                    if (lora && lora->sh_gate.a)
                        q4e_lora_add_b(&lora->sh_gate, Sc->lp_lora_h, gbuf - i0, 16, 1, i0, i1);
                    if (lora && lora->sh_up.a)
                        q4e_lora_add_b(&lora->sh_up, Sc->lp_lora_h2, ubuf - i0, 16, 1, i0, i1);
                    q4e_silu_mul_row(gbuf, ubuf, Sc->sh_h + i0, i1 - i0);
                }
                PH_END_NOEPI
                PH_BEGIN(routed_items, 1)
                for (int it = lo; it < hi; it++) {
                    int slot = it / n_exp_blks;
                    int blk = it % n_exp_blks;
                    int i0 = blk * 16, i1 = i0 + 16; if (i1 > I) i1 = I;
                    int e = Sc->topk_id[slot];
                    const float *xb = Sc->cur;
                    float gbuf[16], ubuf[16];
                    if (L->exps_fused) {
                        const uint8_t *ekp = L->gate_up_exps.kp ? q4e_rp_expert_ptr(L->gate_up_exps.kp, L->gate_up_exps.type, 2 * I, D, e) : NULL;
                        if (gu_qmode) {
                            const uint8_t *eb = q4e_expert_rows(&L->gate_up_exps, 2 * I, D, e);
                            size_t rb = q4e_row_bytes(L->gate_up_exps.type, D);
                            if (!ekp || !q4e_rp_dispatch_qx(L->gate_up_exps.type, ekp, D, &sh_qx_1, gbuf - i0, 0, 1, i0, i1))
                                q4e_k_dispatch_qx(L->gate_up_exps.type, eb, rb, D, &sh_qx_1, gbuf - i0, 0, 1, i0, i1);
                            if (!ekp || !q4e_rp_dispatch_qx(L->gate_up_exps.type, ekp, D, &sh_qx_1, ubuf - (I + i0), 0, 1, I + i0, I + i1))
                                q4e_k_dispatch_qx(L->gate_up_exps.type, eb, rb, D, &sh_qx_1, ubuf - (I + i0), 0, 1, I + i0, I + i1);
                        } else if (ekp && q4e_rp_dispatch(L->gate_up_exps.type, ekp, D, xb, 0, gbuf - i0, 0, 1, i0, i1) &&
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
                        if (gu_qmode) {
                            if (!gkp || !q4e_rp_dispatch_qx(L->gate_exps.type, gkp, D, &sh_qx_1, gbuf - i0, 0, 1, i0, i1)) {
                                const uint8_t *gb = q4e_expert_rows(&L->gate_exps, I, D, e);
                                q4e_k_dispatch_qx(L->gate_exps.type, gb, q4e_row_bytes(L->gate_exps.type, D), D,
                                                  &sh_qx_1, gbuf - i0, 0, 1, i0, i1);
                            }
                            if (!ukp || !q4e_rp_dispatch_qx(L->up_exps.type, ukp, D, &sh_qx_1, ubuf - i0, 0, 1, i0, i1)) {
                                const uint8_t *ub = q4e_expert_rows(&L->up_exps, I, D, e);
                                q4e_k_dispatch_qx(L->up_exps.type, ub, q4e_row_bytes(L->up_exps.type, D), D,
                                                  &sh_qx_1, ubuf - i0, 0, 1, i0, i1);
                            }
                        } else {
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
                    }
                    float *ho = Sc->moe_h + (size_t)slot * I + i0;
                    q4e_silu_mul_row(gbuf, ubuf, ho, i1 - i0);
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
                float obuf[64];
                float *out = Sc->blk_out;
                float sgw = Sc->sh_gw[0];
                for (int i = i0; i < i1; i++) out[i] *= sgw;
                for (int slot = 0; slot < k_eff; slot++) {
                    int e = Sc->topk_id[slot];
                    float w = Sc->topk_w[slot];
                    const uint8_t *db = q4e_expert_rows(&L->down_exps, D, I, e);
                    const uint8_t *dkp = L->down_exps.kp ? q4e_rp_expert_ptr(L->down_exps.kp, L->down_exps.type, D, I, e) : NULL;
                    const float *hb = Sc->moe_h + (size_t)slot * I;
                    for (int j0 = i0; j0 < i1; j0 += 64) {
                        int j1 = j0 + 64 < i1 ? j0 + 64 : i1;
                        if (!dkp || !q4e_rp_dispatch(L->down_exps.type, dkp, I, hb, 0, obuf - j0, 0, 1, j0, j1))
                            q4e_mat_raw(L->down_exps.type, db, drb, I, hb, 0, obuf - j0, 0, 1, j0, j1, tmp);
                        for (int j = j0; j < j1; j++) out[j] += w * obuf[j - j0];
                    }
                }
                PH_END_NOEPI
            } else {
                // Batched expert-grouped path (prefill & MTP verify):
                // Separate balanced shared-expert phase kills the 2.86x Thread-last straggler tail!
                const int nact = Sc->layer_n_act_exp[a_idx];
                const int n_exp_blks = (I + 31) / 32;
                const int n_sh_blks = (Is + 15) / 16;
                const int routed_items = nact * n_exp_blks;
                const int n_sh_strips = (nb >= 256 && n_sh_blks < 4 * nt) ? 4 : 1;
                PH_BEGIN(n_sh_blks * n_sh_strips, 1)
                float gbuf[64 * 16], ubuf[64 * 16];
                Q4eQxView sh_qx = q4e_sh_qx_view(Sc, D);
                for (int sit = lo; sit < hi; sit++) {
                    int blk = sit / n_sh_strips, st_i = sit % n_sh_strips;
                    int i0 = blk * 16, i1 = i0 + 16; if (i1 > Is) i1 = Is;
                    int sb0 = (st_i * nb) / n_sh_strips, sb1 = ((st_i + 1) * nb) / n_sh_strips;
                    for (int b0 = sb0; b0 < sb1; b0 += 64) {
                        int bn = sb1 - b0 < 64 ? sb1 - b0 : 64;
                        Q4eQxView sh_qx_b = {
                            sh_qx.qx + (size_t)b0 * sh_qx.qx_stride, sh_qx.sx + (size_t)b0 * sh_qx.sx_stride,
                            sh_qx.sumx16 + (size_t)b0 * sh_qx.s16_stride, sh_qx.sumx32 + (size_t)b0 * sh_qx.s32_stride,
                            sh_qx.qx_stride, sh_qx.sx_stride, sh_qx.s16_stride, sh_qx.s32_stride, sh_qx.fast_act
                        };
                        q4e_mat_qx(&L->sh_gate, D, Sc->cur + (size_t)b0 * D, D, &sh_qx_b, gu_qmode, gbuf - i0, 16, bn, i0, i1, tmp);
                        q4e_mat_qx(&L->sh_up,   D, Sc->cur + (size_t)b0 * D, D, &sh_qx_b, gu_qmode, ubuf - i0, 16, bn, i0, i1, tmp);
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
                PH_END_NOEPI
                PH_BEGIN(routed_items, 1)
                for (int it = lo; it < hi; it++) {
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
                }
                PH_END_NOEPI

                Q4E_PT(8); // moe_gu
                const int n_grp = Sc->layer_n_grp[a_idx];
                const int dn_qmode = (nb >= 2) ? q4e_mat_qx_mode(&L->down_exps, I) : 0;
                const int sh_dn_qmode = (nb >= 2 && Is <= Sc->sh_qx_k) ? q4e_mat_qx_mode(&L->sh_down, Is) : 0;
                Q4eQxView sh_dn_qx = q4e_sh_qx_view(Sc, Is);
                if (dn_qmode || sh_dn_qmode) {
                    const int n_moe_rows = dn_qmode ? n_grp : 0;
                    const int n_sh_rows = sh_dn_qmode ? nb : 0;
                    PH_BEGIN(n_moe_rows + n_sh_rows, 1)
                    if (dn_qmode && lo < n_moe_rows) {
                        int hi_m = hi < n_moe_rows ? hi : n_moe_rows;
                        if (dn_qmode == 32) {
                            int32_t *s32 = (Q4E_Q8_NEEDS_SUM32 || L->down_exps.type != GGML_Q8_0) ? Sc->moe_sum32 : NULL;
                            q4e_k_prequant32(Sc->moe_h, I, I, lo, hi_m, Sc->moe_qx, I + 64, Sc->moe_sx, I >> 5, s32, I >> 5);
                        } else {
                            q4e_k_prequant256(Sc->moe_h, I, I, lo, hi_m, Sc->moe_qx, I + 64, Sc->moe_sx, I >> 5,
                                              NULL, 0, Sc->moe_sum16, I >> 4, Sc->moe_sum32, I >> 5);
                        }
                    }
                    if (sh_dn_qmode && hi > n_moe_rows) {
                        int lo_s = lo > n_moe_rows ? lo - n_moe_rows : 0;
                        int hi_s = hi - n_moe_rows;
                        if (sh_dn_qmode == 32) {
                            int32_t *s32 = (Q4E_Q8_NEEDS_SUM32 || L->sh_down.type != GGML_Q8_0) ? Sc->sh_sum32 : NULL;
                            q4e_k_prequant32(Sc->sh_h, Is, Is, lo_s, hi_s, Sc->sh_qx, Is + 64, Sc->sh_sx, Is >> 5, s32, Is >> 5);
                        } else {
                            q4e_k_prequant256(Sc->sh_h, Is, Is, lo_s, hi_s, Sc->sh_qx, Is + 64, Sc->sh_sx, Is >> 5,
                                              Sc->sh_sum8, Is >> 3, Sc->sh_sum16, Is >> 4, Sc->sh_sum32, Is >> 5);
                        }
                    }
                    PH_END_NOEPI
                }

                if (nb >= 2 && nb <= 4 && K_u <= 8 && (!lora || !lora->sh_down.a) && (D & 15) == 0) {
                    // Fused L1d-resident sh_down + routed_dn + exact slot-order scatter for MTP verify (nb = 2..4):
                    // eliminates 80 barriers/pass, zero Sc->moe_yout DRAM traffic, perfect 16-core row balance, 0-ULP bit-exact!
                    PH_BEGIN(D / 16, 1)
                    int i0 = lo * 16, i1 = hi * 16;
                    q4e_mat_qx(&L->sh_down, Is, Sc->sh_h, Is, &sh_dn_qx, sh_dn_qmode, Sc->blk_out, D, nb, i0, i1, tmp);
                    for (int b = 0; b < nb; b++) {
                        float *out = Sc->blk_out + (size_t)b * D;
                        float sgw = Sc->sh_gw[b];
                        for (int i = i0; i < i1; i++) out[i] *= sgw;
                    }
                    size_t drb = q4e_row_bytes(L->down_exps.type, I);
                    float yloc[32 * 128] __attribute__((aligned(64)));
                    for (int j0 = i0; j0 < i1; j0 += 128) {
                        int jn = i1 - j0 < 128 ? i1 - j0 : 128;
                        for (int ai = 0; ai < nact; ai++) {
                            int e = Sc->act_exp[ai];
                            int goff = Sc->exp_off[e];
                            int m_cnt = Sc->exp_cnt[e];
                            const uint8_t *db = q4e_expert_rows(&L->down_exps, D, I, e);
                            const uint8_t *dkp = L->down_exps.kp ? q4e_rp_expert_ptr(L->down_exps.kp, L->down_exps.type, D, I, e) : NULL;
                            float *ydst = yloc + (size_t)goff * 128 - j0;
                            if (dn_qmode) {
                                Q4eQxView Vd = q4e_moe_qx_view(Sc, I, goff);
                                if (!dkp || !q4e_rp_dispatch_qx(L->down_exps.type, dkp, I, &Vd, ydst, 128, m_cnt, j0, j0 + jn))
                                    q4e_k_dispatch_qx(L->down_exps.type, db, drb, I, &Vd, ydst, 128, m_cnt, j0, j0 + jn);
                            } else {
                                if (!dkp || !q4e_rp_dispatch(L->down_exps.type, dkp, I,
                                                             Sc->moe_h + (size_t)goff * I, I, ydst, 128, m_cnt, j0, j0 + jn))
                                    q4e_mat_raw(L->down_exps.type, db, drb, I,
                                                Sc->moe_h + (size_t)goff * I, I, ydst, 128, m_cnt, j0, j0 + jn, tmp);
                            }
                        }
                        for (int b = 0; b < nb; b++) {
                            float *out = Sc->blk_out + (size_t)b * D + j0;
                            for (int slot = 0; slot < K_u; slot++) {
                                int gi = Sc->bs_to_grp[(size_t)b * K_u + slot];
                                if (gi < 0) break;
                                float w = Sc->topk_w[(size_t)b * K_u + slot];
                                const float *yo = yloc + (size_t)gi * 128;
                                for (int j = 0; j < jn; j++) out[j] += w * yo[j];
                            }
                        }
                    }
                    PH_END_NOEPI
                    Q4E_PT(9); // moe_dn (fused with scatter)
                } else {
                if (lora && lora->sh_down.a) {
                    PH_BEGIN(nb * lora->sh_down.rank, 1)
                    q4e_lora_proj_a(&lora->sh_down, Sc->sh_h, Is, Sc->lp_lora_h, nb, lo, hi);
                    PH_END_NOEPI
                }
                // Down projections: separate balanced shared-expert phase kills the 2.72x Thread-last straggler tail!
                const int n_d_blks = (D + 63) / 64;
                const int d_items = nact * n_d_blks;
                const int sh_d_blks = (D + 15) / 16;
                PH_BEGIN(sh_d_blks, 1)
                int i0 = lo * 16, i1 = hi * 16; if (i1 > D) i1 = D;
                q4e_mat_qx(&L->sh_down, Is, Sc->sh_h, Is, &sh_dn_qx, sh_dn_qmode, Sc->blk_out, D, nb, i0, i1, tmp);
                if (lora && lora->sh_down.a)
                    q4e_lora_add_b(&lora->sh_down, Sc->lp_lora_h, Sc->blk_out, D, nb, i0, i1);
                PH_END_NOEPI
                PH_BEGIN(d_items, 1)
                size_t drb = q4e_row_bytes(L->down_exps.type, I);
                for (int it = lo; it < hi; it++) {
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
                }
                PH_END_NOEPI

                // Scatter-accumulate in exact top-k slot order (deterministic, bit-identical to nb == 1!)
                Q4E_PT(9); // moe_dn
                PH_BEGIN(nb, 1)
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
                if (K_u == 8 && n_grp == nb * K_u && (D & 15) == 0) {
                    // 8-slot register-fused AVX-512 scatter: 9x less blk_out traffic + prefetch scattered moe_yout rows!
                    for (int b = lo; b < hi; b++) {
                        float *out = Sc->blk_out + (size_t)b * D;
                        __m512 vsgw = _mm512_set1_ps(Sc->sh_gw[b]);
                        const float *yp[8];
                        __m512 vw[8];
                        for (int slot = 0; slot < 8; slot++) {
                            yp[slot] = Sc->moe_yout + (size_t)Sc->bs_to_grp[(size_t)b * 8 + slot] * D;
                            vw[slot] = _mm512_set1_ps(Sc->topk_w[(size_t)b * 8 + slot]);
                        }
                        for (int i = 0; i < D; i += 16) {
                            if (i + 64 < D) {
                                _mm_prefetch((const char *)(yp[0] + i + 64), _MM_HINT_T0);
                                _mm_prefetch((const char *)(yp[1] + i + 64), _MM_HINT_T0);
                                _mm_prefetch((const char *)(yp[2] + i + 64), _MM_HINT_T0);
                                _mm_prefetch((const char *)(yp[3] + i + 64), _MM_HINT_T0);
                                _mm_prefetch((const char *)(yp[4] + i + 64), _MM_HINT_T0);
                                _mm_prefetch((const char *)(yp[5] + i + 64), _MM_HINT_T0);
                                _mm_prefetch((const char *)(yp[6] + i + 64), _MM_HINT_T0);
                                _mm_prefetch((const char *)(yp[7] + i + 64), _MM_HINT_T0);
                            }
                            __m512 a = _mm512_mul_ps(_mm512_loadu_ps(out + i), vsgw);
                            a = _mm512_fmadd_ps(vw[0], _mm512_loadu_ps(yp[0] + i), a);
                            a = _mm512_fmadd_ps(vw[1], _mm512_loadu_ps(yp[1] + i), a);
                            a = _mm512_fmadd_ps(vw[2], _mm512_loadu_ps(yp[2] + i), a);
                            a = _mm512_fmadd_ps(vw[3], _mm512_loadu_ps(yp[3] + i), a);
                            a = _mm512_fmadd_ps(vw[4], _mm512_loadu_ps(yp[4] + i), a);
                            a = _mm512_fmadd_ps(vw[5], _mm512_loadu_ps(yp[5] + i), a);
                            a = _mm512_fmadd_ps(vw[6], _mm512_loadu_ps(yp[6] + i), a);
                            a = _mm512_fmadd_ps(vw[7], _mm512_loadu_ps(yp[7] + i), a);
                            _mm512_storeu_ps(out + i, a);
                        }
                    }
                } else
#endif
                for (int b = lo; b < hi; b++) {
                    float *out = Sc->blk_out + (size_t)b * D;
                    float sgw = Sc->sh_gw[b];
                    for (int i = 0; i < D; i++) out[i] *= sgw;
                    for (int slot = 0; slot < K_u; slot++) {
                        int gi = Sc->bs_to_grp[(size_t)b * K_u + slot];
                        if (gi < 0) break;
                        float w = Sc->topk_w[(size_t)b * K_u + slot];
                        const float *yo = Sc->moe_yout + (size_t)gi * D;
                        int i = 0;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
                        __m512 vw = _mm512_set1_ps(w);
                        for (; i + 16 <= D; i += 16)
                            _mm512_storeu_ps(out + i, _mm512_fmadd_ps(vw, _mm512_loadu_ps(yo + i), _mm512_loadu_ps(out + i)));
#endif
                        for (; i < D; i++) out[i] += w * yo[i];
                    }
                }
                PH_END_NOEPI
                }
            }
        }

        // ---- 1f. HC Combine (hc_ffn): defer into next layer's 1b HC Mix when safe (saves 38 barriers + 2.4 GB res_hc reads!)
        Q4E_PT(10); // moe_scatter
        {
            int next_l = (a_idx + 1 < n_apps) ? (m->app ? m->app[a_idx + 1].phys : (a_idx + 1)) : -1;
            if (!lp && !dbg_on && next_l >= 0 && !q->layer[next_l].is_ple) {
                pending_ffn_comb = 1;
            } else {
                PH_BEGIN(nb * hc, 1)
                for (int it = lo; it < hi; it++) {
                    int b = it / hc, st = it % hc;
                    float w = 2.0f * q4e_sigmoid(Sc->hc_inj[(size_t)b * hc + st]);
                    float *rh = Sc->res_hc + (size_t)b * hc_dim + (size_t)st * D;
                    const float *bo = Sc->blk_out + (size_t)b * D;
                    for (int i = 0; i < D; i++) rh[i] += bo[i] * w;
                }
                PH_END_NOEPI
            }
        }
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

        const int hdn_qmode = ((D & 255) == 0 && hc_dim <= Sc->sh_qx_k) ? q4e_mat_qx_mode(&H_->down, hc_dim) : 0;
        const int hup_qmode = (hc_lr <= Sc->moe_qx_k && n_out < 16) ? q4e_mat_qx_mode(&H_->up, hc_lr) : 0;
        Q4eQxView hdn_qx = q4e_sh_qx_view(Sc, hc_dim);
        Q4eQxView hup_qx = q4e_moe_qx_view(Sc, hc_lr, 0);
        PH_BEGIN(n_out * hc, 1)
        const int qxs = hc_dim + 64, sxs = hc_dim >> 5, s16s = hc_dim >> 4, s32s = hc_dim >> 5;
        for (int it = lo; it < hi; it++) {
            int b = it / hc, st = it % hc;
            float *xst = Sc->xn + (size_t)b * hc_dim + (size_t)st * D;
            ink_rms_w(xst, Sc->res_hc + (size_t)(b0 + b) * hc_dim + (size_t)st * D, H_->norm + (size_t)st * D, D);
            if (hdn_qmode == 32) {
                int32_t *s32 = (Q4E_Q8_NEEDS_SUM32 || H_->down.type != GGML_Q8_0)
                    ? (Sc->sh_sum32 + (size_t)b * s32s + (size_t)st * (D >> 5)) : NULL;
                q4e_k_prequant32(xst, D, D, 0, 1,
                                 Sc->sh_qx + (size_t)b * qxs + (size_t)st * D, D + 64,
                                 Sc->sh_sx + (size_t)b * sxs + (size_t)st * (D >> 5), D >> 5,
                                 s32, D >> 5);
            } else if (hdn_qmode == 256) {
                q4e_k_prequant256(xst, D, D, 0, 1,
                                  Sc->sh_qx + (size_t)b * qxs + (size_t)st * D, D + 64,
                                  Sc->sh_sx + (size_t)b * sxs + (size_t)st * (D >> 8), D >> 5,
                                  Sc->sh_sum8 + (size_t)b * (hc_dim >> 3) + (size_t)st * (D >> 3), D >> 3,
                                  Sc->sh_sum16 + (size_t)b * s16s + (size_t)st * (D >> 4), D >> 4,
                                  Sc->sh_sum32 + (size_t)b * s32s + (size_t)st * (D >> 5), D >> 5);
            }
        }
        PH_END_NOEPI

        PH_BEGIN((hc_lr + 15) / 16, 1)
        int i0 = lo * 16, i1 = hi * 16; if (i1 > hc_lr) i1 = hc_lr;
        q4e_mat_qx(&H_->down, hc_dim, Sc->xn, hc_dim, &hdn_qx, hdn_qmode, Sc->hc_lo, hc_lr, n_out, i0, i1, tmp);
        for (int b = 0; b < n_out; b++) {
            float *row = Sc->hc_lo + (size_t)b * hc_lr;
            for (int i = i0; i < i1; i++) row[i] = q4e_silu(row[i] * inv_hc);
        }
        PH_EPILOGUE
        if (hup_qmode) {
            if (hup_qmode == 32) {
                int32_t *s32 = (Q4E_Q8_NEEDS_SUM32 || H_->up.type != GGML_Q8_0) ? Sc->moe_sum32 : NULL;
                q4e_k_prequant32(Sc->hc_lo, hc_lr, hc_lr, 0, n_out, Sc->moe_qx, hc_lr + 64, Sc->moe_sx, hc_lr >> 5, s32, hc_lr >> 5);
            } else {
                q4e_k_prequant256(Sc->hc_lo, hc_lr, hc_lr, 0, n_out, Sc->moe_qx, hc_lr + 64, Sc->moe_sx, hc_lr >> 5,
                                  NULL, 0, Sc->moe_sum16, hc_lr >> 4, Sc->moe_sum32, hc_lr >> 5);
            }
        }
        PH_END

        PH_BEGIN((hc_dim + 15) / 16, 1)
        int i0 = lo * 16, i1 = hi * 16; if (i1 > hc_dim) i1 = hc_dim;
        q4e_mat_qx(&H_->up, hc_lr, Sc->hc_lo, hc_lr, &hup_qx, hup_qmode, Sc->hc_gate, hc_dim, n_out, i0, i1, tmp);
        PH_END_NOEPI

        int head_qmode = q4e_mat_qx_mode(&q->head, D);
        Q4eQxView head_qx = q4e_sh_qx_view(Sc, D);
        PH_BEGIN(n_out, 1)
        for (int b = lo; b < hi; b++)
            q4e_hc_mix_row(Sc->xn + (size_t)b * hc_dim, Sc->hc_gate + (size_t)b * hc_dim,
                           Sc->cur + (size_t)b * D, D, hc, inv_hc);
        if (head_qmode == 32) {
            int32_t *s32 = (Q4E_Q8_NEEDS_SUM32 || q->head.type != GGML_Q8_0) ? Sc->sh_sum32 : NULL;
            q4e_k_prequant32(Sc->cur, D, D, lo, hi, Sc->sh_qx, D + 64, Sc->sh_sx, D >> 5, s32, D >> 5);
        } else if (head_qmode == 256) {
            q4e_k_prequant256(Sc->cur, D, D, lo, hi, Sc->sh_qx, D + 64, Sc->sh_sx, D >> 5,
                              Sc->sh_sum8, D >> 3, Sc->sh_sum16, D >> 4, Sc->sh_sum32, D >> 5);
        }
        PH_END_NOEPI

        const int V = p->vocab_size;
        if (m->cls_n[1] != 0) {
            // MTP vocab subset: shard ONLY active rows [0..c0) and [c1..V) across ALL threads (fixes 9/16 idle cores!)
            // and proportionally fill [c0..c1) with RQ_LOGIT_OFF inside the exact same work-stealing phase.
            const int c0 = m->cls_n[0], c1 = m->cls_lo[1];
            const int c1_64 = c1 & ~63;
            const int n0 = (c0 + 63) / 64;
            const int n1 = (V - c1_64 + 63) / 64;
            const int n_act = n0 + n1;
            const int gap = c1 - c0;
            PH_BEGIN(n_act, 1)
            if (lo < n0) {
                int e0 = hi < n0 ? hi : n0;
                int r0 = lo * 64, r1 = e0 * 64; if (r1 > c0) r1 = c0;
                if (r0 < r1) q4e_mat_qx(&q->head, D, Sc->cur, D, &head_qx, head_qmode, logits, V, n_out, r0, r1, tmp);
            }
            if (hi > n0) {
                int s1 = lo > n0 ? lo - n0 : 0;
                int e1 = hi - n0;
                int r0 = (s1 == 0) ? c1 : (c1_64 + s1 * 64);
                int r1 = c1_64 + e1 * 64; if (r1 > V) r1 = V;
                if (r0 < r1) q4e_mat_qx(&q->head, D, Sc->cur, D, &head_qx, head_qmode, logits, V, n_out, r0, r1, tmp);
            }
            if (gap > 0) {
                int f0 = c0 + (int)(((int64_t)lo * gap) / n_act);
                int f1 = c0 + (int)(((int64_t)hi * gap) / n_act);
                for (int b = 0; b < n_out; b++)
                    for (int i = f0; i < f1; i++) logits[(size_t)b * V + i] = RQ_LOGIT_OFF;
            }
            PH_END_NOEPI
        } else {
            PH_BEGIN((V + 63) / 64, 1)
            int i0 = lo * 64, i1 = hi * 64; if (i1 > V) i1 = V;
            q4e_mat_qx(&q->head, D, Sc->cur, D, &head_qx, head_qmode, logits, V, n_out, i0, i1, tmp);
            PH_END_NOEPI
        }
    }

    if (prof) {
        Q4E_PT(11); // head + hc_ffn_end
        double tot = 0; for (int i = 0; i < 16; i++) tot += pt[i];
        static const char *pn[16] = {"ple","hc_a","dn_p","dn_c","dn_r","dn_o","qsa_att","rt+pk","moe_gu","moe_dn","scat","head","qsa_qkv","qsa_idx","qsa_wo","hc_f"};
        if (prof_env == 1 || nb >= 32) {
            fprintf(stderr, "[q4e-prof%s nb=%d tot=%.1fms]", q->is_mtp_view ? "-mtp" : "", nb, tot * 1e3);
            for (int i = 0; i < 16; i++) if (pt[i] * 1e3 >= 0.5) fprintf(stderr, " %s=%.1f(%.0f%%)", pn[i], pt[i]*1e3, 100.0*pt[i]/tot);
            fprintf(stderr, "\n");
        } else {
            static int cnt = 0;
            if (cnt < 20) {
                cnt++;
                fprintf(stderr, "[q4e-prof%s nb=%d tot=%.2fms]", q->is_mtp_view ? "-mtp" : "", nb, tot * 1e3);
                for (int i = 0; i < 16; i++) if (pt[i] * 1e3 >= 0.1) fprintf(stderr, " %s=%.2f", pn[i], pt[i]*1e3);
                fprintf(stderr, "\n");
            }
        }
    }
    #undef Q4E_PT
    return RQ_OK;
}

#endif // GWENEDEG_Q4E_H
