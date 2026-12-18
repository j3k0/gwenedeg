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
    // the Qwen FFN and glue kinds (Inkling's applications never reach this: the workers dispatch on m->ink first)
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

// DeltaNet, prefill: the original qkv/z/alpha/beta GEMM, dn_prep, dn_rec, dn_out + quantization and
// ssm_out phases verbatim. A segment's rows retain their order for the convolution state and recurrence.
static void dn_prefill(RqCtx *c, TransformerWeights *w, int li, int ss, int tid, int nt, PrefillJob *job, int *kp) {
    const RqModel *m = c->m;
    const Config *p = &m->config;
    const Hybrid *hy = &m->hy;
    RqSync *S = &c->sync;
    const PfSeg *seg = c->seg;
    int n = job->n, k_ = *kp;
    int dim = p->dim, xs = m->xs, lw = hy->on ? lin_width(hy) : 0;
    int rch = n / (4 * nt) > 1 ? n / (4 * nt) : 1; // rows per claim in the per-row phases
    uint8_t *scr = c->kq_scr ? c->kq_scr + (size_t)tid * c->kq_scr_bytes : NULL;
    Gemm G;
    // Qwen3.5's linear attention: the qkv / z / alpha / beta GEMMs (one phase, into lin_b rows), then dn_prep per
    // (segment, channel group: q / k of a key head, v of a value head, dn_prep_item) over the segment's rows in
    // order (the conv state), dn_rec per (segment, value head, block
    // of DN_BW v columns) over the rows in order (the block of S, 16 KB, stays in this thread's L1 for the whole
    // chunk), and per row dn_out + the quantization of the row's outputs for ssm_out
    float *lb = c->lin_b;
    MatJob lj[4] = { { c->lin_b, lw, w->wqkv + li, hy->conv_dim }, { c->lin_b + hy->conv_dim, lw, w->wz + li, hy->vdim },
                     { c->lin_b + hy->conv_dim + hy->vdim, lw, w->wa + li, hy->nv },
                     { c->lin_b + hy->conv_dim + hy->vdim + hy->nv, lw, w->wb + li, hy->nv } };
    if (m->trl) { // NariQ: the coded linears, whole (trl_pass)
        TrlJob tj[4] = { { w->wqkv[li].trl, c->xb_b, xs, lb, lw, NULL }, { w->wz[li].trl, c->xb_b, xs, lb + hy->conv_dim, lw, NULL },
                         { w->wa[li].trl, c->xb_b, xs, lb + hy->conv_dim + hy->vdim, lw, NULL },
                         { w->wb[li].trl, c->xb_b, xs, lb + hy->conv_dim + hy->vdim + hy->nv, lw, NULL } };
        trl_pass(c, tid, &k_, tj, 4, n);
    } else {
    gemm_plan(c, &G, 4, lj, &c->xq_b, xs, n, dim, c->bq_corr, c->bq_xf, c->bq_c16, nt);
    G.xa = c->xb_b; // (F32 alpha / beta: the rmsnorm'd rows)
    G.ldxa = xs;
    {
        const void *last = NULL;
        PH_BEGIN_U(G.it0[G.nj], G.chunk, G.unit)
        for (int it = lo; it < hi; it++)
            gemm_item(&G, it, scr, &last);
        PH_END_NOEPI
    }
    }
    PPROF(PF_QKV);
    int npi = dn_prep_items(hy);
    PH_BEGIN_DYN(job->nseg * npi, 1)
    for (int it = lo; it < hi; it++) {
        const PfSeg *sg = &seg[it / npi];
        RqSeq *sq = sg->seq;
        int h, t;
        dn_prep_item(hy, it % npi, &h, &t);
        float *st = sq->ssm + (size_t)ss * m->ssm_layer;
        for (int b = sg->b0; b < sg->b0 + sg->n; b++) {
            int pos = c->row_pos[b];
            dn_prep_part(m, li, h, t, st, pos == 0, dn_ck(sq, ss, pos), lb + (size_t)b * lw,
                         b + 1 < sg->b0 + sg->n ? lb + (size_t)(b + 1) * lw : NULL);
        }
    }
    PH_END_NOEPI
                PPROF(PF_DNPREP);
    int nblk = dn_nblk(hy);
    PH_BEGIN_DYN(job->nseg * hy->nv * nblk, 1)
    for (int it = lo; it < hi; it++) {
        const PfSeg *sg = &seg[it / (hy->nv * nblk)];
        RqSeq *sq = sg->seq;
        int h = it / nblk % hy->nv, jb = it % nblk, i0 = h * hy->dv;
        float *st = sq->ssm + (size_t)ss * m->ssm_layer;
        dn_rec_run(m, h, jb, st, sg->pos0 == 0, lb + (size_t)sg->b0 * lw, lw, c->xb_b + (size_t)sg->b0 * xs + i0, xs, sg->n,
                   &sq->ckw, (size_t)ss * m->ssm_layer);
    }
    PH_END_NOEPI
    PPROF(PF_DNREC);
    PH_BEGIN(n, rch)
    for (int b = lo; b < hi; b++) {
        for (int h = 0; h < hy->nv; h++)
            dn_out(m, li, h, lb + (size_t)b * lw, c->xb_b + (size_t)b * xs + h * hy->dv);
        QuantizedTensor xr = qrow(&c->xq_b, b, xs);
        quantize_act(m, &xr, c->xb_b + (size_t)b * xs, hy->vdim);
        act_prep_row(&xr, hy->vdim, c->bq_corr, c->bq_xf, c->bq_c16, b);
    }
    PH_END_NOEPI
    PPROF(PF_DNOUT);
    MatJob so = { c->xb_b, xs, w->wso + li, dim };
    if (m->trl) {
        TrlJob tj = { w->wso[li].trl, c->xb_b, xs, c->xb_b, xs, NULL };
        trl_pass(c, tid, &k_, &tj, 1, n);
    } else {
    gemm_plan(c, &G, 1, &so, &c->xq_b, xs, n, hy->vdim, c->bq_corr, c->bq_xf, c->bq_c16, nt);
    {
        const void *last = NULL;
        PH_BEGIN_U(G.it0[G.nj], G.chunk, G.unit)
        for (int it = lo; it < hi; it++)
            gemm_item(&G, it, scr, &last);
        PH_END_NOEPI
    }
    }
    PPROF(PF_WO);

    *kp = k_;
}

// Qwen attention, prefill: the original qkv GEMM, per-tile QK-norm + RoPE + K/V stores, row-block
// attention (including split blocks and att_combine), and wo GEMM. ncl and every dependency counter are
// unchanged. The AttnSpec gate and KV slot replace the worker's direct model / schedule lookups.
static void attn_pf(RqCtx *c, TransformerWeights *w, const AttnSpec *ts, int al, int a, int tid, int nt,
                    PrefillJob *job, int *kp) {
    const RqModel *m = c->m;
    const Config *p = &m->config;
    RqSync *S = &c->sync;
    const PfSeg *seg = c->seg;
    int n = job->n, k_ = *kp;
    int dim = p->dim, hd = p->head_dim, xs = m->xs, nkv = p->n_kv_heads;
    int kv_dim = nkv * hd;
    int kv_mul = p->n_heads / nkv;
    int all_heads_dim = p->n_heads * hd;
    int qh = m->qh, qd = p->n_heads * qh, rd = m->rope_dim;
    size_t bs = (size_t)nkv * ATT_P * hd;
    uint8_t *scr = c->kq_scr ? c->kq_scr + (size_t)tid * c->kq_scr_bytes : NULL;
    float *att = c->att_b + (size_t)tid * att_scores_floats((size_t)m->att_rows * kv_mul, c->att_nb);
    float *part = c->att_pb + (size_t)tid * m->att_rows * kv_mul * c->att_nb * ATT_PSTRIDE(hd);
    float *conv = c->att_conv + (size_t)tid * 2 * ATT_P * hd;
    Gemm G;
    uint64_t loff = ts->kv * (uint64_t)kv_dim; // (times the sequence's kv_len)
    attn_spec_qwen_only(ts);
    // qkv GEMMs (one phase)
    MatJob qkv[3] = { { c->q_b, qd, w->wq + al, qd }, { c->k_b, kv_dim, w->wk + al, kv_dim },
                      { c->v_b, kv_dim, w->wv + al, kv_dim } };
    if (m->trl) {
        TrlJob tj[3] = { { w->wq[al].trl, c->xb_b, xs, c->q_b, qd, NULL }, { w->wk[al].trl, c->xb_b, xs, c->k_b, kv_dim, NULL },
                         { w->wv[al].trl, c->xb_b, xs, c->v_b, kv_dim, NULL } };
        trl_pass(c, tid, &k_, tj, 3, n);
    } else {
    gemm_plan(c, &G, 3, qkv, &c->xq_b, xs, n, dim, c->bq_corr, c->bq_xf, c->bq_c16, nt);
    {
        const void *last = NULL;
        PH_BEGIN_U(G.it0[G.nj], G.chunk, G.unit)
        for (int it = lo; it < hi; it++)
            gemm_item(&G, it, scr, &last);
        PH_END_NOEPI
    }
    }
    PPROF(PF_QKV);

    // QK-norm + RoPE, each row at its own position, and the K / V rows into the cache: one item per
    // (16-position cache tile of one segment, kv head): its rows' query heads of that kv head, its key
    // head (+ store) and value head (store). (Per tile only: a short chunk, e.g. 16 rows next to decode
    // rows, ran on one thread, ~1.5 ms of a 16-row pass at 12 threads)
    PH_BEGIN(job->ntile * nkv, 1)
    for (int it = lo; it < hi; it++) {
        const PfSeg *sg = &seg[c->tile_seg[it / nkv]];
        RqSeq *sq = sg->seq;
        char *kl = (char *)sq->key_cache + seq_kvb(sq, loff * sq->kv_len, 0);
        char *vl = (char *)sq->value_cache + seq_kvb(sq, loff * sq->kv_len, 1);
        int tb = c->tile_tb[it / nkv], pos0 = sg->pos0, g = it % nkv;
        int t1 = (tb + 1) * ATT_T < pos0 + sg->n ? (tb + 1) * ATT_T : pos0 + sg->n;
        for (int t = tb * ATT_T > pos0 ? tb * ATT_T : pos0; t < t1; t++) {
            int b = sg->b0 + t - pos0;
            const float *cs = c->rope_b + (size_t)b * hd;
            float *kr = c->k_b + (size_t)b * kv_dim + g * hd;
            qk_norm_rope(c->q_b + (size_t)b * qd + g * kv_mul * qh, kv_mul, qh, w->q_norm_weights + al * hd, hd, cs, rd);
            att_q_rot(sq->att, c->q_b + (size_t)b * qd + g * kv_mul * qh, kv_mul, qh, hd);
            qk_norm_rope(kr, 1, hd, w->k_norm_weights + al * hd, hd, cs, rd);
            kv_store(sq->att, kl, vl, t, g, nkv, hd, kr, c->v_b + (size_t)b * kv_dim + g * hd);
        }
    }
    PH_END_NOEPI
    PPROF(PF_ROPE);

    // causal attention: row b (position pos of its sequence) attends to positions 0..pos of that
    // sequence, whose K/V are all in its cache now. Work item = (row block: up to att_rows rows of
    // one segment, kv head): its rows x kv_mul query heads in one attention_kv call (K/V read once
    // for all of them); a split row block (a single row, few items in the pass) has one item per
    // (kv head, block of ATT_P positions), the last block of a kv head to finish combines (as in
    // decode). Longest items first, for the load balance. The last of a row block's kv heads to
    // finish quantizes its rows for wo (into xq_b: the qkv GEMM is done with it)
    int ncl = job->nrb + job->nsp * nkv; // dependency counters per layer: row blocks, (split row block, kv head)
    PH_BEGIN_DYN(c->rb_it0[job->nrb], 1)
    for (int it = lo; it < hi; it++) {
        int rb = 0, r1 = job->nrb; // the row block holding item it: rb_it0[rb] <= it < rb_it0[rb + 1]
        while (r1 - rb > 1) {
            int mid = (rb + r1) / 2;
            if (c->rb_it0[mid] <= it) rb = mid; else r1 = mid;
        }
        int i = it - c->rb_it0[rb], sp = c->rb_sp[rb];
        RqSeq *sq = seg[c->rb_seg[rb]].seq;
        char *kl = (char *)sq->key_cache + seq_kvb(sq, loff * sq->kv_len, 0);
        char *vl = (char *)sq->value_cache + seq_kvb(sq, loff * sq->kv_len, 1);
        int b0 = c->rb_b0[rb], b1 = c->rb_b1[rb], nv = 0, nbk = (c->row_pos[b0] + 1 + ATT_P - 1) / ATT_P;
        int g = sp >= 0 ? i / nbk : i;
        const float *qv[ATT_NV_MAX];
        float *ov[ATT_NV_MAX], *pv[ATT_NV_MAX];
        int npv[ATT_NV_MAX];
        for (int b = b0; b < b1; b++)
            for (int r = 0; r < kv_mul; r++, nv++) {
                int h = g * kv_mul + r;
                qv[nv] = c->q_b + (size_t)b * qd + h * qh;
                ov[nv] = c->xb_b + (size_t)b * xs + h * hd;
                npv[nv] = c->row_pos[b] + 1;
                if (sp >= 0)
                    pv[nv] = c->att_sp + ((size_t)sp * p->n_heads + h) * job->nbmax * ATT_PSTRIDE(hd);
            }
        size_t o = kv_tile(0, g, nkv, hd);
        if (sp >= 0) { // block j of the single row b0
            int j = i % nbk;
            attention_part(sq->att, nv, qv, ov, pv, npv, j, j + 1, kl + seq_kvb(sq, o, 0), vl + seq_kvb(sq, o, 1), bs, hd, m->att_scale,
                           att, conv);
            if (rq_count(S, a * ncl + job->nrb + sp * nkv + g, 1) < nbk)
                continue;
            for (int r = 0; r < nv; r++)
                att_combine(ov[r], nbk, pv[r], ATT_PSTRIDE(hd), hd);
        } else {
            attention_kv(sq->att, nv, qv, ov, npv, kl + seq_kvb(sq, o, 0), vl + seq_kvb(sq, o, 1), bs, hd, m->att_scale, att, part,
                         conv);
        }
        att_o_unrot(sq->att, ov, nv, hd);
        if (rq_count(S, a * ncl + rb, 1) < nkv)
            continue;
        for (int b = b0; b < b1; b++) {
            QuantizedTensor xq = qrow(&c->xq_b, b, xs);
            if (ts->gate == ATTN_GATE_QROWS) // (after every kv head of the row is done)
                for (int h = 0; h < p->n_heads; h++)
                    attn_gate(c->xb_b + (size_t)b * xs + h * hd, c->q_b + (size_t)b * qd + h * qh + hd, hd);
            quantize_act(m, &xq, c->xb_b + (size_t)b * xs, all_heads_dim);
            act_prep_row(&xq, all_heads_dim, c->bq_corr, c->bq_xf, c->bq_c16, b);
        }
    }
    PH_END_NOEPI
    PPROF(PF_ATT);

    MatJob wo = { c->xb_b, xs, w->wo + al, dim };
    if (m->trl) {
        TrlJob tj = { w->wo[al].trl, c->xb_b, xs, c->xb_b, xs, NULL };
        trl_pass(c, tid, &k_, &tj, 1, n);
    } else {
    gemm_plan(c, &G, 1, &wo, &c->xq_b, xs, n, all_heads_dim, c->bq_corr, c->bq_xf, c->bq_c16, nt);
    {
        const void *last = NULL;
        PH_BEGIN_U(G.it0[G.nj], G.chunk, G.unit)
        for (int it = lo; it < hi; it++)
            gemm_item(&G, it, scr, &last);
        PH_END_NOEPI
    }
    }
    PPROF(PF_WO);
    *kp = k_;
}

// DeltaNet, batch decode: the original single phase verbatim. cb = a * ncl selects the same dependency
// counters; every segment's rows retain their order in dn_prep and dn_rec_run. Row quantization remains in
// batch_decode_worker, after this op and before ssm_out, as before.
static void dn_bd(RqCtx *c, TransformerWeights *w, int li, int ss, int a, int ncl, int tid, BatchDecJob *job,
                  int *kp) {
    const RqModel *m = c->m;
    const Config *p = &m->config;
    const Hybrid *hy = &m->hy;
    RqSync *S = &c->sync;
    const PfSeg *seg = c->seg;
    int n = job->n, k_ = *kp;
    int dim = p->dim, xs = m->xs, lw = hy->on ? lin_width(hy) : 0;
    int cb = a * ncl;
    // Qwen3.5's linear attention over all rows, as decode_worker's: item 0 alpha / beta (counter cb), then per
    // value head its v / z rows (h < nk: and key head h's q / k rows) and, per row, dn_prep (counter cb + 1 + h),
    // then per (head, block) dn_rec (after the preps of h and h % nk) over the rows (each on its sequence), the
    // last block of a head to finish runs dn_out on every row
    // (the rows are quantized by the next phase)
    int nblk = dn_nblk(hy);
    int nab = ab_items(w->wa + li, w->wb + li, hy->nv); // (F32 alpha / beta: items 0 .. nab - 1 on the fp32 rows)
    PH_BEGIN_DYN(nab + hy->nv + hy->nv * nblk, 1)
    for (int it = lo; it < hi; it++) {
        float *lb = c->lin_b;
        if (it < nab) {
            float *ab = lb + hy->conv_dim + hy->vdim;
            if (nab == 1) {
                rows_mm(c, w->wa + li, ab, lw, &c->xq_b, xs, c->bq_corr, c->bq_xf, c->bq_c16, n, dim, 0, hy->nv);
                rows_mm(c, w->wb + li, ab + hy->nv, lw, &c->xq_b, xs, c->bq_corr, c->bq_xf, c->bq_c16, n, dim, 0, hy->nv);
            } else {
                int r0, r1, beta;
                QuantizedTensor *t = (QuantizedTensor *)ab_item(w->wa + li, w->wb + li, hy->nv, it, &r0, &r1, &beta);
                for (int b = 0; b < n && t->f; b++)
                    f32_rows(ab + (size_t)b * lw + beta * hy->nv, t->f, c->xb_b + (size_t)b * xs, dim, r0, r1);
                if (!t->f)
                    rows_mm(c, t, ab + beta * hy->nv, lw, &c->xq_b, xs, c->bq_corr, c->bq_xf, c->bq_c16, n, dim, r0, r1);
            }
            rq_count(S, cb, 1);
            continue;
        }
        int iv = it - (nab - 1); // (the items below numbered as with one alpha / beta item)
        if (iv <= hy->nv) {
            int h = iv - 1, i0 = h * hy->dv;
            int r0[3] = { h * hy->dk, hy->nk * hy->dk + h * hy->dk, 2 * hy->nk * hy->dk + h * hy->dv }, rn[3] = { hy->dk, hy->dk, hy->dv };
            for (int t = h < hy->nk ? 0 : 2; t < 3; t++)
                rows_mm(c, w->wqkv + li, lb, lw, &c->xq_b, xs, c->bq_corr, c->bq_xf, c->bq_c16, n, dim, r0[t], r0[t] + rn[t]);
            rows_mm(c, w->wz + li, lb + hy->conv_dim, lw, &c->xq_b, xs, c->bq_corr, c->bq_xf, c->bq_c16, n, dim, i0, i0 + hy->dv);
            rq_wait_count(S, cb, nab);
            if (c->tree) {
                const RqSpecTree *T = c->tree;
                RqSeq *sq = seg[0].seq;
                float *st_cur = sq->ssm + (size_t)ss * m->ssm_layer;
                int K = hy->conv;
                for (int b = 0; b < n; b++) {
                    if (b > 0) {
                        const float *pst = sq->ck[c->tree_ck_slot[T->parent[b]]].st + (size_t)ss * m->ssm_layer;
                        for (int t = h < hy->nk ? 0 : 2; t < 3; t++) {
                            size_t c0; int cn;
                            dn_chan(hy, h, t, &c0, &cn);
                            memcpy(st_cur + (size_t)(K - 1) * c0, pst + (size_t)(K - 1) * c0, (size_t)(K - 1) * cn * sizeof(float));
                        }
                    }
                    float *dst_ck = sq->ck[c->tree_ck_slot[b]].st + (size_t)ss * m->ssm_layer;
                    dn_prep(m, li, h, st_cur, T->depth[b] == 0 && c->tree_pos0 == 0, dst_ck, lb + (size_t)b * lw);
                }
            } else {
                for (int b = 0; b < n; b++) { // (a segment's rows in order: the conv state)
                    RqSeq *sq = seg[c->row_seg[b]].seq;
                    int pos = c->row_pos[b];
                    dn_prep(m, li, h, sq->ssm + (size_t)ss * m->ssm_layer, pos == 0, dn_ck(sq, ss, pos), lb + (size_t)b * lw);
                }
            }
            rq_count(S, cb + 1 + h, 1);
            continue;
        }
        int h = (iv - 1 - hy->nv) / nblk, jb = (iv - 1 - hy->nv) % nblk, i0 = h * hy->dv;
        rq_wait_count(S, cb + 1 + h, 1);
        if (h >= hy->nk) // (its key head's q / k)
            rq_wait_count(S, cb + 1 + h % hy->nk, 1);
        if (c->tree) {
            const RqSpecTree *T = c->tree;
            RqSeq *sq = seg[0].seq;
            float *st_cur = sq->ssm + (size_t)ss * m->ssm_layer;
            float *S_work = dn_sblock(m, st_cur, h, jb);
            size_t sb_bytes = (size_t)hy->dk * DN_BW * sizeof(float);
            CkPass no_ck;
            no_ck.n = 0;
            for (int b = 0; b < n; b++) {
                if (b > 0 && T->parent[b] != b - 1) {
                    const float *Sp = dn_sblock(m, sq->ck[c->tree_ck_slot[T->parent[b]]].st + (size_t)ss * m->ssm_layer, h, jb);
                    memcpy(S_work, Sp, sb_bytes);
                }
                dn_rec_run(m, h, jb, st_cur, T->depth[b] == 0 && c->tree_pos0 == 0,
                           lb + (size_t)b * lw, lw, c->xb_b + (size_t)b * xs + i0, xs, 1, &no_ck, 0);
                float *Sd = dn_sblock(m, sq->ck[c->tree_ck_slot[b]].st + (size_t)ss * m->ssm_layer, h, jb);
                memcpy(Sd, S_work, sb_bytes);
            }
        } else {
            for (int i = 0; i < job->nseg; i++) { // (a segment's rows in order: the recurrence)
                const PfSeg *sg = &seg[i];
                RqSeq *sq = sg->seq;
                dn_rec_run(m, h, jb, sq->ssm + (size_t)ss * m->ssm_layer, sg->pos0 == 0, lb + (size_t)sg->b0 * lw, lw,
                           c->xb_b + (size_t)sg->b0 * xs + i0, xs, sg->n, &sq->ckw, (size_t)ss * m->ssm_layer);
            }
        }
        if (rq_count(S, cb + 1 + hy->nv + h, 1) < nblk)
            continue;
        for (int b = 0; b < n; b++)
            dn_out(m, li, h, lb + (size_t)b * lw, c->xb_b + (size_t)b * xs + i0);
    }
    PH_END_NOEPI
    PPROF(PF_BDQKV);
    // (the outputs are quantized per row by the next phase's items: xq_b is read by the items above)

    *kp = k_;
}

// Qwen attention, batch decode: the original combined q/k/v + QK-norm/RoPE/store + attention phase,
// including row-block splits, att_combine and the last-kv-head output quantization. cb = a * ncl and all
// counters are unchanged. AttnSpec supplies the Qwen gate kind and the application's KV slot.
static void attn_bd(RqCtx *c, TransformerWeights *w, const AttnSpec *ts, int al, int a, int ncl, int tid,
                    BatchDecJob *job, int *kp) {
    const RqModel *m = c->m;
    const Config *p = &m->config;
    RqSync *S = &c->sync;
    const PfSeg *seg = c->seg;
    int n = job->n, k_ = *kp;
    int dim = p->dim, hd = p->head_dim, xs = m->xs, nkv = p->n_kv_heads, nh = p->n_heads;
    int kv_dim = nkv * hd, kv_mul = nh / nkv, ahd = nh * hd;
    int qh = m->qh, qd = nh * qh, rd = m->rope_dim;
    // q / k / v items per kv head, qr rows each (Qwen3.5: a query head's rows are [q | gate], 2 hd)
    int qr = hd % BD_QKV_ROWS ? hd : BD_QKV_ROWS, ng = (kv_mul * qh + 2 * hd) / qr;
    int nrb = job->nrb, nat = job->split ? c->row_it0[nrb] : nrb; // attention items per kv head
    size_t bs = (size_t)nkv * ATT_P * hd, pst = ATT_PSTRIDE(hd);
    float *att = c->att_b + (size_t)tid * att_scores_floats((size_t)m->att_rows * kv_mul, c->att_nb);
    float *part = c->att_pb + (size_t)tid * m->att_rows * kv_mul * (c->att_nb + 1) * pst;
    float *conv = c->att_conv + (size_t)tid * 2 * ATT_P * hd;
    int cb = a * ncl; // this layer's dependency counters
    uint64_t loff = ts->kv * (uint64_t)kv_dim; // (times the sequence's kv_len)
    attn_spec_qwen_only(ts);
    // q / k / v over all rows in items of qr weight rows (the kv head's query heads, its key head, its
    // value head: ng items per kv head); the last of a kv head's items to finish runs its QK-norm +
    // RoPE and the K / V stores of every row, then the attention items of that kv head may start
    PH_BEGIN_DYN(nkv * ng + nkv * nat, 1)
    for (int it = lo; it < hi; it++) {
        // (the attention items of each kv head interleaved after the next head's q / k / v items instead:
        // ~5-10% slower at 8 decode rows, 8 and 14 threads)
        if (it < nkv * ng) {
            int g = it / ng, r = (it % ng) * qr, nq = kv_mul * qh; // r: row offset in [q heads | k | v] of head g
            if (r < nq)
                rows_mm(c, w->wq + al, c->q_b, qd, &c->xq_b, xs, c->bq_corr, c->bq_xf, c->bq_c16, n, dim, g * nq + r, g * nq + r + qr);
            else if (r < nq + hd)
                rows_mm(c, w->wk + al, c->k_b, kv_dim, &c->xq_b, xs, c->bq_corr, c->bq_xf, c->bq_c16, n, dim, g * hd + r - nq,
                        g * hd + r - nq + qr);
            else
                rows_mm(c, w->wv + al, c->v_b, kv_dim, &c->xq_b, xs, c->bq_corr, c->bq_xf, c->bq_c16, n, dim, g * hd + r - nq - hd,
                        g * hd + r - nq - hd + qr);
            if (rq_count(S, cb + g, 1) < ng)
                continue;
            for (int b = 0; b < n; b++) {
                RqSeq *sq = seg[c->row_seg[b]].seq;
                const float *cs = c->rope_b + (size_t)b * hd;
                float *kr = c->k_b + (size_t)b * kv_dim + g * hd;
                qk_norm_rope(c->q_b + (size_t)b * qd + g * nq, kv_mul, qh, w->q_norm_weights + al * hd, hd, cs, rd);
                att_q_rot(sq->att, c->q_b + (size_t)b * qd + g * nq, kv_mul, qh, hd);
                qk_norm_rope(kr, 1, hd, w->k_norm_weights + al * hd, hd, cs, rd);
                if (c->tree) {
                    size_t toff = ((size_t)ts->kv * RQ_TREE_MAX + b) * kv_dim + (size_t)g * hd;
                    memcpy(c->tree_k + toff, kr, (size_t)hd * sizeof(float));
                    memcpy(c->tree_v + toff, c->v_b + (size_t)b * kv_dim + g * hd, (size_t)hd * sizeof(float));
                } else {
                    kv_store(sq->att, (char *)sq->key_cache + seq_kvb(sq, loff * sq->kv_len, 0),
                             (char *)sq->value_cache + seq_kvb(sq, loff * sq->kv_len, 1), c->row_pos[b], g, nkv, hd, kr,
                             c->v_b + (size_t)b * kv_dim + g * hd);
                }
            }
            rq_count(S, cb + nkv + g, 1);
            continue;
        }
        // attention item: kv head g, row block u (rows b0..b1-1 of one segment, each row's kv_mul query heads
        // in one call: the K / V read once for them), block j of its longest row if split
        int a = it - nkv * ng, g = a / nat, i = a % nat, u = i, j = 0;
        if (job->split) {
            int lo_ = 0, hi_ = nrb; // the row block whose items hold i: row_it0[u] <= i < row_it0[u + 1]
            while (hi_ - lo_ > 1) {
                int mid = (lo_ + hi_) / 2;
                if (c->row_it0[mid] <= i) lo_ = mid; else hi_ = mid;
            }
            u = lo_;
            j = i - c->row_it0[u];
        }
        rq_wait_count(S, cb + nkv + g, 1);
        RqSeq *sq = seg[c->rb_seg[u]].seq;
        const char *kl = (const char *)sq->key_cache + seq_kvb(sq, loff * sq->kv_len, 0) + seq_kvb(sq, kv_tile(0, g, nkv, hd), 0);
        const char *vl = (const char *)sq->value_cache + seq_kvb(sq, loff * sq->kv_len, 1) + seq_kvb(sq, kv_tile(0, g, nkv, hd), 1);
        int b0 = c->rb_b0[u], b1 = c->rb_b1[u], nv = 0, nbk = (c->row_pos[b1 - 1] + 1 + ATT_P - 1) / ATT_P;
        const float *qv[ATT_NV_MAX];
        float *ov[ATT_NV_MAX], *pv[ATT_NV_MAX];
        int npv[ATT_NV_MAX];
        for (int b = b0; b < b1; b++)
            for (int r = 0; r < kv_mul; r++, nv++) {
                qv[nv] = c->q_b + (size_t)b * qd + (g * kv_mul + r) * qh;
                ov[nv] = c->xb_b + (size_t)b * xs + (g * kv_mul + r) * hd;
                pv[nv] = c->att_sp + ((size_t)b * nh + g * kv_mul + r) * job->nbmax * pst;
                npv[nv] = c->row_pos[b] + 1;
            }
        if (c->tree) {
            const RqSpecTree *T = c->tree;
            int P = c->tree_pos0;
            int nbm = P > 0 ? (P + ATT_P - 1) / ATT_P : 0;
            int is_qkv = kv_quant(sq->att);
            float *tpv[ATT_NV_MAX];
            for (int r = 0; r < nv; r++) {
                npv[r] = P;
                tpv[r] = part + (size_t)r * (nbm + 1) * pst;
            }
            if (nbm > 0)
                attention_part(sq->att, nv, qv, NULL, tpv, npv, 0, nbm, kl, vl, bs, hd, m->att_scale, att, conv);
            float tk_rot[RQ_TREE_MAX][256], tv_rot[RQ_TREE_MAX][256];
            const float *tkp[RQ_TREE_MAX], *tvp[RQ_TREE_MAX];
            int kvt_base = sq->att & ~KV_DOT;
            for (int a_i = 0; a_i < n; a_i++) {
                size_t toff = ((size_t)ts->kv * RQ_TREE_MAX + a_i) * kv_dim + (size_t)g * hd;
                if (is_qkv) {
                    memcpy(tk_rot[a_i], c->tree_k + toff, (size_t)hd * sizeof(float));
                    memcpy(tv_rot[a_i], c->tree_v + toff, (size_t)hd * sizeof(float));
                    kvq_rot(tk_rot[a_i], hd, 0);
                    kvq_rot(tv_rot[a_i], hd, 0);
                    tkp[a_i] = tk_rot[a_i];
                    tvp[a_i] = tv_rot[a_i];
                } else if (kvt_base == KV_F16) {
                    const float *ks = c->tree_k + toff, *vs = c->tree_v + toff;
                    for (int d_i = 0; d_i < hd; d_i++) {
                        tk_rot[a_i][d_i] = fp16_to_f32(f32_f16(ks[d_i]));
                        tv_rot[a_i][d_i] = fp16_to_f32(f32_f16(vs[d_i]));
                    }
                    tkp[a_i] = tk_rot[a_i];
                    tvp[a_i] = tv_rot[a_i];
                } else if (kvt_base == KV_BF16) {
                    const float *ks = c->tree_k + toff, *vs = c->tree_v + toff;
                    for (int d_i = 0; d_i < hd; d_i++) {
                        tk_rot[a_i][d_i] = bf16_f32(f32_bf16(ks[d_i]));
                        tv_rot[a_i][d_i] = bf16_f32(f32_bf16(vs[d_i]));
                    }
                    tkp[a_i] = tk_rot[a_i];
                    tvp[a_i] = tv_rot[a_i];
                } else {
                    tkp[a_i] = c->tree_k + toff;
                    tvp[a_i] = c->tree_v + toff;
                }
            }
            for (int b = b0; b < b1; b++) {
                int anc[RQ_TREE_MAX], na = 0;
                for (int cur = b; cur >= 0; cur = T->parent[cur]) anc[na++] = cur;
                for (int i0_ = 0, i1_ = na - 1; i0_ < i1_; i0_++, i1_--) {
                    int sw = anc[i0_]; anc[i0_] = anc[i1_]; anc[i1_] = sw;
                }
                for (int r = 0; r < kv_mul; r++) {
                    int vi = (b - b0) * kv_mul + r;
                    const float *qvec = qv[vi];
                    float *pt = tpv[vi] + (size_t)nbm * pst;
                    float sc[RQ_TREE_MAX], mx = -1e30f;
                    for (int ai = 0; ai < na; ai++) {
                        const float *kv_a = tkp[anc[ai]];
                        float dot = 0.0f;
                        for (int d_i = 0; d_i < hd; d_i++) dot += qvec[d_i] * kv_a[d_i];
                        sc[ai] = dot * m->att_scale;
                        if (sc[ai] > mx) mx = sc[ai];
                    }
                    float ls = 0.0f;
                    for (int d_i = 0; d_i < hd; d_i++) pt[d_i] = 0.0f;
                    for (int ai = 0; ai < na; ai++) {
                        float w_a = exp_att(sc[ai] - mx);
                        ls += w_a;
                        const float *vv_a = tvp[anc[ai]];
                        for (int d_i = 0; d_i < hd; d_i++) pt[d_i] = ATT_FMA(w_a, vv_a[d_i], pt[d_i]);
                    }
                    pt[hd] = mx;
                    pt[hd + 1] = ls;
                    att_combine(ov[vi], nbm + 1, tpv[vi], pst, hd);
                }
            }
        } else if (job->split && nbk > 1) { // block j's partial results; the last block of (row block, kv head) combines
            attention_part(sq->att, nv, qv, ov, pv, npv, j, j + 1, kl, vl, bs, hd, m->att_scale, att, conv);
            if (rq_count(S, cb + 2 * nkv + n + u * nkv + g, 1) < nbk)
                continue;
            for (int r = 0; r < nv; r++) // (each row over its own blocks)
                att_combine(ov[r], (npv[r] + ATT_P - 1) / ATT_P, pv[r], pst, hd);
        } else {
            attention_kv(sq->att, nv, qv, ov, npv, kl, vl, bs, hd, m->att_scale, att, part, conv);
        }
        att_o_unrot(sq->att, ov, nv, hd);
        if (rq_count(S, cb + 2 * nkv + u, 1) < nkv)
            continue;
        // the row block's last kv head: its rows' attention output quantized for wo (xq_b: every qkv item is done)
        for (int b = b0; b < b1; b++) {
            QuantizedTensor xq = qrow(&c->xq_b, b, xs);
            if (ts->gate == ATTN_GATE_QROWS)
                for (int h = 0; h < nh; h++)
                    attn_gate(c->xb_b + (size_t)b * xs + h * hd, c->q_b + (size_t)b * qd + h * qh + hd, hd);
            quantize_act(m, &xq, c->xb_b + (size_t)b * xs, ahd);
            act_prep_row(&xq, ahd, c->bq_corr, c->bq_xf, c->bq_c16, b);
        }
    }
    PH_END_NOEPI
    PPROF(PF_BDQKV);
    *kp = k_;
}


// ---- Inkling-2 (inkling2_loop): the attention / conv / message / MoE ops and the whole pass (src/inkling.h)
//
// The op variants of report-layers-c.md's AttnSpec extension points are realized here as one pass, not as variants of
// attn_dec / attn_bd / attn_pf: no RoPE, the Q/K L2 clip with a per-channel scale, V as an unweighted RMS per head, the
// gate as its own matrix, the distance bias, the sink score, the K/V convs (static and input-dependent), the sliding
// window, the log-position scale - all of them always on, and the messages, block residuals and mixes around them.
// A row's bits do not depend on the path it took: ink_pass runs the rows of a chunk in order through one code path
// (decode, the small batch and a prefill chunk call it with n = 1 / the chunk's rows), which is the bit-exactness
// rule this file is written for.
#include "inkling.h"
#include "q4e.h"
#include "m5.h"
