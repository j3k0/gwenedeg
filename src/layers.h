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
