// layers.h: the per-layer glue and the dense FFN as shared ops, included by forward.c (one translation unit) before the
// workers. Each op is the exact code the workers had (same functions, same order: bit-identical); the decode, small-batch
// (bd_) and prefill (pf_) variants differ in how a row's activation prep is laid out.

static inline QuantizedTensor qrow(QuantizedTensor *t, int b, int ld) {
    // row b of a batch of quantized rows with row stride ld (a multiple of GS)
    return (QuantizedTensor) { .q = t->q + (size_t)b * ld, .s = t->s + (size_t)b * ld / GS, .p = NULL };
}

static void act_prep_row(QuantizedTensor *xq, int k, int32_t *corr, float *xf, int32_t *c16, int b) {
    // the GEMM activation prep of quantized row b (k values; the Gemm strides): matvec_prep
    matvec_prep(corr + (size_t)b * (k / GS), xf ? xf + (size_t)b * (k / GS) : NULL, c16 ? c16 + (size_t)b * (k / 16) : NULL,
                xq, 0, k);
}

// ---- glue: the attention's residual, then the ffn's rmsnorm + quantize (physical layer l)

static inline void glue_ffn_norm_dec(RqCtx *c, const TransformerWeights *w, int l) {
    // decode: x += xb, xb = rmsnorm(x) with layer l's ffn weights, quantized into xq + its GEMV prep
    int dim = c->m->config.dim;
    for (int i = 0; i < dim; i++)
        c->x[i] += c->xb[i];
    rmsnorm(c->xb, c->x, w->rms_ffn_weight + l * dim, dim);
    quantize_act(c->m, &c->xq, c->xb, dim);
    matvec_prep(c->xq_corr, c->xq_xf, c->xq_c16, &c->xq, 0, dim);
}

static inline void glue_ffn_norm_pf(RqCtx *c, const TransformerWeights *w, int l, int b) {
    // prefill: the same for row b of the chunk
    const RqModel *m = c->m;
    int dim = m->config.dim, xs = m->xs;
    float *x = c->x_b + (size_t)b * dim, *xb = c->xb_b + (size_t)b * xs;
    QuantizedTensor xq = qrow(&c->xq_b, b, xs);
    for (int i = 0; i < dim; i++)
        x[i] += xb[i];
    rmsnorm(xb, x, w->rms_ffn_weight + l * dim, dim);
    quantize_act(m, &xq, xb, dim);
    act_prep_row(&xq, dim, c->bq_corr, c->bq_xf, c->bq_c16, b);
}

// ---- dense FFN (SwiGLU): w1 / w3 + activation + quantization of `ff` hidden rows from i0

static inline void ffn_dense_gate_dec(RqCtx *c, const TransformerWeights *w, int l, int i0, int ff) {
    int dim = c->m->config.dim;
    matvec_rows(c->hb, &c->xq, c->xq_corr, c->xq_xf, c->xq_c16, w->w1 + l, dim, i0, i0 + ff);
    matvec_rows(c->hb2, &c->xq, c->xq_corr, c->xq_xf, c->xq_c16, w->w3 + l, dim, i0, i0 + ff);
    swiglu(c->hb + i0, c->hb2 + i0, ff);
    QuantizedTensor hg = (QuantizedTensor) { .q = c->hq.q + i0, .s = c->hq.s + i0 / GS, .p = NULL };
    quantize_act(c->m, &hg, c->hb + i0, ff);
    matvec_prep(c->hq_corr, c->hq_xf, c->hq_c16, &c->hq, i0, ff);
}

static inline void ffn_dense_gate_bd(RqCtx *c, const TransformerWeights *w, int l, int n, int i0, int ff) {
    // small batch: n rows at once (rows_mm), then per row the activation and quantization
    const RqModel *m = c->m;
    int dim = m->config.dim, hidden = m->config.hidden_dim, xs = m->xs;
    rows_mm(c, w->w1 + l, c->hb_b, hidden, &c->xq_b, xs, c->bq_corr, c->bq_xf, c->bq_c16, n, dim, i0, i0 + ff);
    rows_mm(c, w->w3 + l, c->hb2_b, hidden, &c->xq_b, xs, c->bq_corr, c->bq_xf, c->bq_c16, n, dim, i0, i0 + ff);
    for (int b = 0; b < n; b++) {
        float *hb = c->hb_b + (size_t)b * hidden;
        swiglu(hb + i0, c->hb2_b + (size_t)b * hidden + i0, ff);
        QuantizedTensor hr = qrow(&c->hq_b, b, hidden), hg = qsub(&hr, i0);
        quantize_act(m, &hg, hb + i0, ff);
        matvec_prep(c->bh_corr + (size_t)b * (hidden / GS), c->bh_xf ? c->bh_xf + (size_t)b * (hidden / GS) : NULL,
                    c->bh_c16 ? c->bh_c16 + (size_t)b * (hidden / 16) : NULL, &hr, i0, ff);
    }
}

static inline void ffn_dense_act_pf(RqCtx *c, int b) {
    // prefill: row b's SwiGLU over the whole hidden width + quantization (after the w1 / w3 GEMMs)
    const RqModel *m = c->m;
    int hidden = m->config.hidden_dim;
    QuantizedTensor hq = qrow(&c->hq_b, b, hidden);
    swiglu(c->hb_b + (size_t)b * hidden, c->hb2_b + (size_t)b * hidden, hidden);
    quantize_act(m, &hq, c->hb_b + (size_t)b * hidden, hidden);
    act_prep_row(&hq, hidden, c->bh_corr, c->bh_xf, c->bh_c16, b);
}

// ---- mixer ops: Qwen attention (behind AttnSpec) and Qwen3.5 DeltaNet

// The Qwen attention variants are the only ones implemented in INK.1. The other AttnSpec values are
// documented Inkling extension points (PLAN-INKLING 2.3, INK.3): no RoPE, the Q/K clip, a gate from its own
// matrix, distance bias, sink score, K/V convolution and a sliding window need their new arithmetic and
// kernel plumbing first. Refuse them here rather than silently assembling a plain Qwen layer.
static inline void attn_spec_qwen_only(const AttnSpec *ts) {
    if (ts->rope != ATTN_ROPE_STD || ts->qknorm != ATTN_QK_NORM ||
        (ts->gate != ATTN_GATE_NONE && ts->gate != ATTN_GATE_QROWS) || ts->bias != ATTN_BIAS_NONE ||
        ts->sink != ATTN_SINK_NONE || ts->conv != ATTN_CONV_NONE || ts->window != 0 || ts->kv < 0)
        __builtin_unreachable();
}

static inline AttnSpec attn_spec_qwen(const RqModel *m, int kv) {
    AttnSpec ts = { .rope = ATTN_ROPE_STD, .qknorm = ATTN_QK_NORM,
                    .gate = m->gated ? ATTN_GATE_QROWS : ATTN_GATE_NONE,
                    .bias = ATTN_BIAS_NONE, .sink = ATTN_SINK_NONE, .conv = ATTN_CONV_NONE, .kv = kv, .window = 0 };
    return ts;
}

static inline void layer_app_qwen_only(const LayerApp *ap) {
    // MIX_* is dispatched at the call; the other kinds have only their Qwen op so far (INK.3 adds the rest).
    if (ap->ffn != FFN_DENSE || ap->glue != GLUE_PLAIN || ap->hook != HOOK_NONE)
        __builtin_unreachable();
}

// DeltaNet, decode: the original decode_worker phase verbatim (one phase; dc .. dc + 2 nv are the
// application's dependency counters). kp carries the worker's phase index through the PH_* macros.
static void dn_dec(RqCtx *c, RqSeq *s, TransformerWeights *w, int li, int ss, int pos, int a, int tid, int *kp) {
    const RqModel *m = c->m;
    const Config *p = &m->config;
    const Hybrid *hy = &m->hy;
    RqSync *S = &c->sync;
    int dim = p->dim, k_ = *kp;
    // Qwen3.5's linear attention, in one phase (dependency counters dc .. dc + 2 nv): item 0 the alpha / beta
    // rows (counter dc); then per value head its v / z rows (and if h < nk key head h's q / k rows) and dn_prep
    // (after item 0; counter dc + 1 + h); then per (head, block of DN_BW v columns) dn_rec (after the prep of
    // the head and of its key head's item h % nk); the last block of a head to finish runs dn_out and quantizes
    // the head's outputs for ssm_out (into aq; head slices are whole groups)
    // (F32 alpha / beta: items 0 .. nab - 1, ab_items, on the fp32 row xb; counter dc counts them)
    float *st = s->ssm + (size_t)ss * m->ssm_layer;
    int nblk = dn_nblk(hy), dc = dn_counter0(m, a), nab = ab_items(w->wa + li, w->wb + li, hy->nv);
    const int lin_whole = m->act256 && hy->dv % 256; // (--act256: the epilogue quantizes the row; Qwen3.5: dv 128)
    PH_BEGIN_DYN(nab + hy->nv + hy->nv * nblk, 1)
    for (int it = lo; it < hi; it++) {
        if (it < nab) {
            float *ab = c->lin + hy->conv_dim + hy->vdim;
            if (nab == 1) {
                matvec_rows(ab, &c->xq, c->xq_corr, c->xq_xf, c->xq_c16, w->wa + li, dim, 0, hy->nv);
                matvec_rows(ab + hy->nv, &c->xq, c->xq_corr, c->xq_xf, c->xq_c16, w->wb + li, dim, 0, hy->nv);
            } else {
                int r0, r1, beta;
                QuantizedTensor *t = (QuantizedTensor *)ab_item(w->wa + li, w->wb + li, hy->nv, it, &r0, &r1, &beta);
                if (t->f)
                    f32_rows(ab + beta * hy->nv, t->f, c->xb, dim, r0, r1);
                else
                    matvec_rows(ab + beta * hy->nv, &c->xq, c->xq_corr, c->xq_xf, c->xq_c16, t, dim, r0, r1);
            }
            rq_count(S, dc, 1);
            continue;
        }
        int iv = it - (nab - 1); // (the items below numbered as with one alpha / beta item)
        if (iv <= hy->nv) {
            int h = iv - 1, i0 = h * hy->dv;
            int r0[3] = { h * hy->dk, hy->nk * hy->dk + h * hy->dk, 2 * hy->nk * hy->dk + h * hy->dv }, rn[3] = { hy->dk, hy->dk, hy->dv };
            for (int t = h < hy->nk ? 0 : 2; t < 3; t++)
                matvec_rows(c->lin, &c->xq, c->xq_corr, c->xq_xf, c->xq_c16, w->wqkv + li, dim, r0[t], r0[t] + rn[t]);
            matvec_rows(c->lin + hy->conv_dim, &c->xq, c->xq_corr, c->xq_xf, c->xq_c16, w->wz + li, dim, i0, i0 + hy->dv);
            rq_wait_count(S, dc, nab);
            dn_prep(m, li, h, st, pos == 0, dn_ck(s, ss, pos), c->lin);
            rq_count(S, dc + 1 + h, 1);
            continue;
        }
        int h = (iv - 1 - hy->nv) / nblk, jb = (iv - 1 - hy->nv) % nblk, i0 = h * hy->dv;
        rq_wait_count(S, dc + 1 + h, 1);
        if (h >= hy->nk) // (its key head's q / k)
            rq_wait_count(S, dc + 1 + h % hy->nk, 1);
        dn_rec(m, h, jb, st, pos == 0, &s->ckw, (size_t)ss * m->ssm_layer, c->lin, c->xb + i0);
        if (rq_count(S, dc + 1 + hy->nv + h, 1) < nblk)
            continue;
        dn_out(m, li, h, c->lin, c->xb + i0);
        if (!lin_whole) {
            QuantizedTensor ag = qsub(&c->aq, i0);
            quantize_act(m, &ag, c->xb + i0, hy->dv);
            matvec_prep(c->aq_corr, c->aq_xf, c->aq_c16, &c->aq, i0, hy->dv);
        }
    }
    PH_EPILOGUE
    if (lin_whole) { // (--act256, heads of fewer than 256 values: the whole row once every head is done)
        quantize_act(m, &c->aq, c->xb, hy->vdim);
        matvec_prep(c->aq_corr, c->aq_xf, c->aq_c16, &c->aq, 0, hy->vdim);
    }
    PH_END

    *kp = k_;
}

// Qwen attention, decode: qkv matmuls, QK-norm + RoPE, K/V stores and attention in the original single
// phase, with the same items, dependency counters, att_combine order and output quantization. The variant
// supplies the KV slot and gate kind; attn_spec_qwen_only makes every unimplemented variant unreachable.
static void attn_dec(RqCtx *c, RqSeq *s, TransformerWeights *w, const AttnSpec *ts, int al, int pos, int a, int tid,
                     int *kp) {
    const RqModel *m = c->m;
    const Config *p = &m->config;
    RqSync *S = &c->sync;
    int k_ = *kp;
    int dim = p->dim, hd = p->head_dim, nh = p->n_heads, nkv = p->n_kv_heads;
    int kv_dim = nkv * hd;
    int kv_mul = nh / nkv; // integer multiplier of the kv sharing in multiquery
    int all_heads_dim = nh * hd;
    const int att_whole = m->act256 && (kv_mul * hd) % 256; // (--act256: the attention phase's epilogue quantizes the row)
    int qh = m->qh, rd = m->rope_dim;
    int ng = kv_mul + 2; // qkv items per kv head: its kv_mul query heads, its key head, its value head
    int nb = (pos + 1 + ATT_P - 1) / ATT_P; // attention blocks (kernels_avx512.h): items per kv head
    size_t bs = (size_t)nkv * ATT_P * hd, pst = ATT_PSTRIDE(hd); // (cache: elements from a head's block to its next)
    float *conv = c->att_conv + (size_t)tid * 2 * ATT_P * hd;
    attn_spec_qwen_only(ts);
    uint64_t loff = ts->kv * (uint64_t)s->kv_len * kv_dim; // kv cache layer offset for convenience
    char *kl = (char *)s->key_cache + seq_kvb(s, loff, 0), *vl = (char *)s->value_cache + seq_kvb(s, loff, 1);

    // qkv matmuls for this position, then the attention, in one phase. Items 0 .. nkv * ng - 1:
    // per kv head g its query heads (QK-norm + RoPE), its key head (QK-norm + RoPE, cache store)
    // and value head (cache store), counted in dependency counter g; then per kv head nb items,
    // one per block of ATT_P positions (its kv_mul query heads together, after the ng items of
    // its group): with one block the attention itself, else the block's partial results, which
    // the last of the nb items to finish combines (att_combine: the same definition as the
    // prefill's attention_kv); then the quantization of the outputs for wo (into aq: xq may
    // still be read)
    PH_BEGIN_DYN(nkv * ng + nkv * nb, 1)
    for (int it = lo; it < hi; it++) {
        if (it < nkv * ng) {
            int g = it / ng, r = it % ng;
            if (r < kv_mul) { // (Qwen3.5: the head's rows are [q | gate])
                int h = g * kv_mul + r;
                matvec_rows(c->q, &c->xq, c->xq_corr, c->xq_xf, c->xq_c16, w->wq + al, dim, h * qh, (h + 1) * qh);
                qk_norm_rope(c->q + h * qh, 1, qh, w->q_norm_weights + al * hd, hd, c->rope, rd);
                att_q_rot(s->att, c->q + h * qh, 1, qh, hd);
            } else if (r == kv_mul) {
                matvec_rows(c->k, &c->xq, c->xq_corr, c->xq_xf, c->xq_c16, w->wk + al, dim, g * hd, (g + 1) * hd);
                qk_norm_rope(c->k + g * hd, 1, hd, w->k_norm_weights + al * hd, hd, c->rope, rd);
                kv_store(s->att, kl, NULL, pos, g, nkv, hd, c->k + g * hd, NULL);
            } else {
                matvec_rows(c->v, &c->xq, c->xq_corr, c->xq_xf, c->xq_c16, w->wv + al, dim, g * hd, (g + 1) * hd);
                kv_store(s->att, NULL, vl, pos, g, nkv, hd, NULL, c->v + g * hd);
            }
            rq_count(S, a * nkv + g, 1);
            continue;
        }
        int g = (it - nkv * ng) / nb, b = (it - nkv * ng) % nb;
        rq_wait_count(S, a * nkv + g, ng);
        const float *qv[ATT_NV_MAX];
        float *ov[ATT_NV_MAX], *pv[ATT_NV_MAX];
        int npv[ATT_NV_MAX];
        float *part = c->att_part + (size_t)g * kv_mul * c->att_nb * pst; // vector r, block b: + (r * att_nb + b) * pst
        for (int r = 0; r < kv_mul; r++) {
            qv[r] = c->q + (g * kv_mul + r) * qh;
            ov[r] = c->xb + (g * kv_mul + r) * hd;
            pv[r] = part + (size_t)r * c->att_nb * pst;
            npv[r] = pos + 1;
        }
        size_t o = kv_tile(0, g, nkv, hd);
        attention_part(s->att, kv_mul, qv, ov, nb == 1 ? NULL : pv, npv, b, b + 1, kl + seq_kvb(s, o, 0), vl + seq_kvb(s, o, 1), bs,
                       hd, m->att_scale, c->att + ((size_t)g * c->att_nb + b) * kv_mul * ATT_P, conv);
        if (nb > 1) { // the last block of this kv head to finish combines them
            if (rq_count(S, (m->n_apps + a) * nkv + g, 1) < nb)
                continue;
            for (int r = 0; r < kv_mul; r++)
                att_combine(ov[r], nb, pv[r], pst, hd);
        }
        att_o_unrot(s->att, ov, kv_mul, hd);
        if (ts->gate == ATTN_GATE_QROWS)
            for (int r = 0; r < kv_mul; r++)
                attn_gate(ov[r], qv[r] + hd, hd);
        int i0 = g * kv_mul * hd;
        if (!att_whole) {
            QuantizedTensor ag = qsub(&c->aq, i0);
            quantize_act(m, &ag, c->xb + i0, kv_mul * hd);
            matvec_prep(c->aq_corr, c->aq_xf, c->aq_c16, &c->aq, i0, kv_mul * hd);
        }
    }
    PH_EPILOGUE
    if (att_whole) { // (--act256 with kv groups not whole super-blocks: the row once every group is done)
        quantize_act(m, &c->aq, c->xb, all_heads_dim);
        matvec_prep(c->aq_corr, c->aq_xf, c->aq_c16, &c->aq, 0, all_heads_dim);
    }
    PH_END
    *kp = k_;
}
