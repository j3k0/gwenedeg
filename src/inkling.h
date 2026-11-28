/* Inkling-2 (inkling2_loop): the attention / short-conv / message ops of an Inkling layer application, and the whole
 * pass over a chunk of rows. PLAN-INKLING.md 1.2 and report-hf.md 1.1-1.5 are the specification; np_forward.py
 * (tests/ink_ref, verified against HF on the tiny model) is the operation-by-operation reference this follows.
 *
 * Included by layers.h (one translation unit with forward.c), after the attention primitives, the GEMV helpers,
 * quantize_act, exp_att and kv_block_f32.
 *
 * One definition per row. ink_pass runs a chunk's rows through the same code, one row at a time, so decode (n = 1),
 * the small batch and a prefill chunk give bit-identical results for each row: the only cross-row dependence is the
 * per-application K/V and short-conv state, updated in the same order. (The rows are serial here: INK.4 splits an
 * application into phases - projections, conv + store, attention, glue - for speed; this is the reference.)
 *
 * Everything the three paths share lives here; the workers never see Inkling arithmetic.
 */
#ifndef GWENEDEG_INKLING_H
#define GWENEDEG_INKLING_H

#include "inkling_model.h"
#include "moe.h" // the shared MoE FFN op (FFN_MOE): the inkling spec and its per-pass adapter are below
#include <stdio.h>

#define INK_EXACT KQ_EXACT

// ----------------------------------------------------------------------------------------------------- primitives

INK_EXACT static float ink_dot(const float *a, const float *b, int n) { RQ_FP_EXACT
    // a . b as f32_rows' definition: 16 partial sums (column mod 16, increasing) and the fixed tree; else one sum
    if ((n & 15) == 0) {
        float s[16];
        for (int j = 0; j < 16; j++)
            s[j] = 0;
        for (int c = 0; c < n; c += 16)
            for (int j = 0; j < 16; j++)
                s[j] = s[j] + a[c + j] * b[c + j];
        for (int h = 8; h >= 1; h /= 2)
            for (int j = 0; j < h; j++)
                s[j] = s[j] + s[j + h];
        return s[0];
    }
    float s = 0;
    for (int i = 0; i < n; i++)
        s = s + a[i] * b[i];
    return s;
}

INK_EXACT static void ink_rms_nw(float *o, const float *x, int n) { RQ_FP_EXACT
    // unweighted RMS norm (the mixes' states, the controls' inputs, V per head): rmsnorm's arithmetic, eps 1e-6
    float ss = 0;
    for (int j = 0; j < n; j++)
        ss += x[j] * x[j];
    ss = 1.0f / sqrtf((ss * (1.0f / n)) + 1e-6f);
    for (int j = 0; j < n; j++)
        o[j] = ss * x[j];
}

INK_EXACT static void ink_rms_w(float *o, const float *x, const float *w, int n) { RQ_FP_EXACT
    // the model's weighted RMS norm (as forward.c's rmsnorm: the explicit reciprocal, eps 1e-6)
    float ss = 0;
    for (int j = 0; j < n; j++)
        ss += x[j] * x[j];
    ss = 1.0f / sqrtf((ss * (1.0f / n)) + 1e-6f);
    for (int j = 0; j < n; j++)
        o[j] = w[j] * (ss * x[j]);
}

INK_EXACT static void ink_l2clip(float *v, int n, float thr) { RQ_FP_EXACT
    // v *= min(1, thr / (||v|| + 1e-6)): the Q / K / relative-bias clip (the 1e-6 is added to the NORM)
    float ss = 0;
    for (int i = 0; i < n; i++)
        ss += v[i] * v[i];
    float s = thr / (sqrtf(ss) + 1e-6f);
    if (s > 1.0f)
        s = 1.0f;
    for (int i = 0; i < n; i++)
        v[i] = v[i] * s;
}

static inline float ink_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

static void ink_softmax(float *p, int n) {
    // the mixes' softmax over the n states (plain expf: not the attention's exact exp_att)
    float m = p[0];
    for (int i = 1; i < n; i++)
        if (p[i] > m) m = p[i];
    float sum = 0;
    for (int i = 0; i < n; i++) {
        p[i] = expf(p[i] - m);
        sum += p[i];
    }
    float inv = 1.0f / sum;
    for (int i = 0; i < n; i++)
        p[i] = p[i] * inv;
}

// --------------------------------------------------------------------------------------------- a matrix's rows

static void ink_dq_row(int type, const uint8_t *blk, int n, float *y) {
    // one row of n values from its blocks (the file's layout): F32 / BF16 / Q8_0 here, the i-quants and K-quants
    // through their dequantizers (ggml's expressions)
    if (type == GGML_F32) {
        memcpy(y, blk, (size_t)n * sizeof(float));
        return;
    }
    if (type == GGML_BF16) {
        for (int i = 0; i < n; i++)
            y[i] = bf16_f32(((const uint16_t *)blk)[i]);
        return;
    }
    if (type == GGML_Q8_0) {
        for (int g = 0; g < n / 32; g++, blk += Q8_0_BLOCK) {
            uint16_t h;
            memcpy(&h, blk, 2);
            float s = fp16_to_f32(h);
            for (int i = 0; i < 32; i++)
                y[g * 32 + i] = (int8_t)blk[2 + i] * s;
        }
        return;
    }
    if (iq_type(type)) {
        iq_dequant_row(type, blk, n, y);
        return;
    }
    kq_dequant_row(type, blk, n, y);
}

static inline int ink_fp_type(int type) { return type == GGML_F32 || type == GGML_BF16; }

typedef struct {
    // one matrix's activation: the engine's int8 quantization + its GEMV prep, and one dequantized weight row
    QuantizedTensor q;
    int32_t *corr;
    float *xf;
    int32_t *c16;
    float *f;
} InkAct;

static void ink_rows(float *out, const QuantizedTensor *w, const float *x, const RqModel *m, InkAct *a, int k, int i0, int i1) {
    // out[i] = W row i . x for i0 <= i < i1. Inkling's weights stay in the file's mapping (model.c's prepare_weights
    // leaves them; no repacked p / q arrays), so a row is dequantized and dotted in fp32: ink_dot's definition, the
    // same for every type and path (the exact widening for BF16). (A model with converted weights - not Inkling -
    // would take the engine's GEMV; the branch keeps both correct.)
    if (!ink_fp_type(w->type) && w->q) {
        quantize_act(m, &a->q, (float *)x, k);
        matvec_prep(a->corr, a->xf, a->c16, &a->q, 0, k);
        matvec_rows(out, &a->q, a->corr, a->xf, a->c16, (QuantizedTensor *)w, k, i0, i1);
        return;
    }
    size_t rb = ink_row_bytes(w->type, k);
    for (int i = i0; i < i1; i++) {
        ink_dq_row(w->type, w->b + (size_t)i * rb, k, a->f);
        out[i] = ink_dot(a->f, x, k);
    }
}

static void ink_wrows(float *out, const InkW *w, const float *x, int k, int i0, int i1) {
    // out[i] = row i of a copied F32 / BF16 weight . x (BF16 widened exactly)
    if (w->bf16) {
        const uint16_t *h = w->p;
        for (int i = i0; i < i1; i++) {
            float s[16], s0 = 0;
            if ((k & 15) == 0) {
                for (int j = 0; j < 16; j++) s[j] = 0;
                for (int c = 0; c < k; c += 16)
                    for (int j = 0; j < 16; j++)
                        s[j] = s[j] + bf16_f32(h[(size_t)i * k + c + j]) * x[c + j];
                for (int hh = 8; hh >= 1; hh /= 2)
                    for (int j = 0; j < hh; j++)
                        s[j] = s[j] + s[j + hh];
                out[i] = s[0];
            } else {
                for (int c = 0; c < k; c++)
                    s0 = s0 + bf16_f32(h[(size_t)i * k + c]) * x[c];
                out[i] = s0;
            }
        }
        return;
    }
    const float *f = w->p;
    for (int i = i0; i < i1; i++)
        out[i] = ink_dot(f + (size_t)i * k, x, k);
}

typedef struct InkMoeOp InkMoeOp;
static void ink_moe_op_free(InkMoeOp *M);

// ---------------------------------------------------------------------------------------------------- the scratch

typedef struct InkScratch {
    int nrows, maxb, cap, dim, hd, nh, nkv, kv_dim, drel, extmax, convch, lmax;
    const RqModel *m; // (ink_kv_block: the quantized caches' conversion)
    int convoff[4]; // the four convs' offsets in one application's history (convch floats per input)
    float *x;    // [nrows][dim] residual streams
    float *blk;  // [nrows][maxb][dim] pushed blocks
    int *nblk;
    float *x0;   // [nrows][dim] the loop start's input
    float *b0;   // [nrows][maxb][dim] and its blocks
    int nb0;
    float *bank; // [nrows][maxb + 1][dim] the previous pass's blocks + output
    int *nbank;
    float *prev; // [nrows][dim] the previous pass's output
    int *pblk;   // [nrows] blocks at the end of the previous pass
    float *q, *kk, *vv, *rel, *sink, *gate, *ao, *h, *mo, *ins, *mixb, *tmp, *tmp2, *nst, *g1, *tab, *dyn, *sc, *kf, *vf, *win;
    float *nbuf; // [maxb + 2][dim]: the mixes' normed states
    float *attp; // [dim]: the attention's W_o output and the post-attention conv's result (the residual)
    float *tmp3; // [2 exp_ffn]: the experts' gate | up rows
    float *ctloo, *ctlfg; // [dim] each: the control's forget / gain rows
    float *ra, *rb, *eact; // lmax: the router's logits, the top-k ids / weights, an expert's hidden values
    InkAct act;
    void *mop;   // InkMoeOp: the shared MoE FFN op of this pass (src/moe.h), allocated at the first application
    // test hook (GWENEDEG_INK_DUMP=<prefix>): every application's output rows, in feed order (float32,
    // <prefix>.appNN, one file per application, rewritten by each pass): tests/ink_fwd_check.py compares them with
    // tests/ink_ref/np_forward.py's per-application dumps
    char *dump_prefix;
    FILE **dump_fp;
    int dump_n;
} InkScratch;

static void ink_scratch_free(InkScratch *S) {
    if (!S) return;
    void *b[] = { S->x, S->blk, S->nblk, S->x0, S->b0, S->bank, S->nbank, S->prev, S->pblk, S->q, S->kk, S->vv, S->rel,
                  S->sink, S->gate, S->ao, S->h, S->mo, S->ins, S->mixb, S->tmp, S->tmp2, S->nst, S->g1, S->tab, S->dyn,
                  S->sc, S->kf, S->vf, S->win, S->nbuf, S->attp, S->tmp3, S->ctloo, S->ctlfg, S->ra, S->rb, S->eact,
                  S->dump_prefix, S->act.q.q, S->act.q.s, S->act.corr, S->act.xf, S->act.c16, S->act.f };
    if (S->dump_fp) {
        for (int i = 0; i < S->dump_n; i++)
            if (S->dump_fp[i]) fclose(S->dump_fp[i]);
        free(S->dump_fp);
    }
    ink_moe_op_free(S->mop);
    for (size_t i = 0; i < sizeof(b) / sizeof(b[0]); i++)
        free(b[i]);
    free(S);
}

static InkScratch *ink_scratch(RqCtx *c, int nrows, int cap) {
    // the pass's scratch (kept in the context, grown when a pass needs more)
    const RqModel *m = c->m;
    const InkModel *ink = m->ink;
    const Config *p = &m->config;
    int dim = p->dim, hd = p->head_dim, nh = p->n_heads, nkv = p->n_kv_heads, drel = ink->d_rel;
    int maxb = p->n_layers / ink->blk_size + 2;
    int convch = 2 * (m->kv_dim > dim ? m->kv_dim : dim); // a conv's widest row (the conv channels are <= this)
    int lmax = dim > nh * hd ? dim : nh * hd;
    if (lmax < 2 * ink->exp_ffn) lmax = 2 * ink->exp_ffn;
    if (lmax < ink->n_experts) lmax = ink->n_experts;
    if (lmax < p->vocab_size) lmax = p->vocab_size;
    if (lmax < ink->gate_rank) lmax = ink->gate_rank;
    if (lmax < ink->n_used) lmax = ink->n_used;
    if (lmax < ink->n_experts + 72) lmax = ink->n_experts + 72; // (the MoE's router, its top-k ids and weights)
    if (lmax < 4) lmax = 4;
    int extmax = ink->rel_ext > ink->window ? ink->rel_ext : ink->window;
    InkScratch *S = c->ink;
    if (S && S->nrows >= nrows && S->dim == dim && S->maxb >= maxb && S->cap >= cap && S->lmax >= lmax && S->extmax >= extmax)
        return S;
    ink_scratch_free(S);
    c->ink = S = calloc(1, sizeof(*S));
    if (!S) return NULL;
    S->m = m;
    S->nrows = nrows < 1 ? 1 : nrows;
    S->maxb = maxb;
    S->cap = cap < 1 ? 1 : cap;
    S->dim = dim;
    S->hd = hd;
    S->nh = nh;
    S->nkv = nkv;
    S->kv_dim = m->kv_dim;
    S->drel = drel;
    S->extmax = extmax;
    S->convch = convch;
    S->convoff[0] = 0;                     // K     (kv_dim channels)
    S->convoff[1] = m->kv_dim;             // V     (kv_dim)
    S->convoff[2] = 2 * m->kv_dim;         // post-attention (dim)
    S->convoff[3] = 2 * m->kv_dim + dim;   // post-FFN       (dim)
    S->convch = 2 * m->kv_dim + 2 * dim;   // (the loader's accounting: (2 kv_dim + 2 dim) x (conv_k - 1) floats)
    S->lmax = lmax;
    size_t n = (size_t)S->nrows, d = (size_t)dim;
    S->x = calloc(n * d, sizeof(float));
    S->blk = calloc(n * maxb * d, sizeof(float));
    S->nblk = calloc(n, sizeof(int));
    S->x0 = calloc(n * d, sizeof(float));
    S->b0 = calloc(n * maxb * d, sizeof(float));
    S->bank = calloc(n * (maxb + 1) * d, sizeof(float));
    S->nbank = calloc(n, sizeof(int));
    S->prev = calloc(n * d, sizeof(float));
    S->pblk = calloc(n, sizeof(int));
    S->q = calloc((size_t)nh * hd + 16, sizeof(float));
    S->kk = calloc((size_t)m->kv_dim, sizeof(float));
    S->vv = calloc((size_t)m->kv_dim, sizeof(float));
    S->rel = calloc((size_t)nh * drel, sizeof(float));
    S->sink = calloc((size_t)nh, sizeof(float));
    S->gate = calloc((size_t)nh * hd, sizeof(float));
    S->ao = calloc((size_t)nh * hd, sizeof(float)); // (the attention's output is nh * hd wide, not dim)
    S->h = calloc((size_t)d, sizeof(float)); // (the glue's x + attention output: dim wide even when nh * hd < dim)
    S->attp = calloc((size_t)d, sizeof(float));
    S->mo = calloc(d, sizeof(float));
    S->ins = calloc(3 * d, sizeof(float));
    S->mixb = calloc(4 * d, sizeof(float)); // (the messages' 4 rows)
    S->nbuf = calloc((size_t)(maxb + 2) * d, sizeof(float));
    S->tmp3 = calloc((size_t)2 * ink->exp_ffn + 16, sizeof(float));
    S->ctloo = calloc(d, sizeof(float));
    S->ctlfg = calloc(d, sizeof(float));
    S->ra = calloc((size_t)lmax, sizeof(float));
    S->rb = calloc((size_t)lmax, sizeof(float));
    S->eact = calloc((size_t)lmax, sizeof(float));
    S->tmp = calloc(3 * d, sizeof(float));
    S->tmp2 = calloc(3 * d, sizeof(float));
    S->nst = calloc((size_t)(maxb + 2) * d, sizeof(float));
    S->g1 = calloc((size_t)lmax, sizeof(float));
    S->tab = calloc((size_t)nh * extmax + 16, sizeof(float));
    S->dyn = calloc((size_t)m->kv_dim * ink->conv_k, sizeof(float));
    S->sc = calloc((size_t)S->cap + 16, sizeof(float));
    S->kf = calloc((size_t)ATT_P * hd, sizeof(float));
    S->vf = calloc((size_t)ATT_P * hd, sizeof(float));
    S->win = calloc((size_t)ink->conv_k * convch, sizeof(float));
    S->act.q.q = calloc((size_t)lmax, sizeof(int8_t));
    S->act.q.s = calloc((size_t)lmax / GS + 2, sizeof(float));
    S->act.corr = calloc((size_t)lmax / GS + 2, sizeof(int32_t));
    S->act.xf = calloc((size_t)lmax / GS + 2, sizeof(float));
    S->act.c16 = calloc((size_t)lmax / 16 + 2, sizeof(int32_t));
    S->act.f = calloc((size_t)lmax, sizeof(float));
    if (!S->x || !S->blk || !S->nblk || !S->x0 || !S->b0 || !S->bank || !S->nbank || !S->prev || !S->pblk || !S->q ||
        !S->kk || !S->vv || !S->rel || !S->sink || !S->gate || !S->ao || !S->h || !S->mo || !S->ins || !S->mixb ||
        !S->tmp || !S->tmp2 || !S->nst || !S->g1 || !S->tab || !S->dyn || !S->sc || !S->kf || !S->vf || !S->win ||
        !S->nbuf || !S->tmp3 || !S->attp || !S->ctloo || !S->ctlfg || !S->ra || !S->rb || !S->eact || !S->act.q.q ||
        !S->act.q.s || !S->act.corr || !S->act.xf || !S->act.c16 || !S->act.f) {
        ink_scratch_free(S);
        c->ink = NULL;
        return NULL;
    }
    return S;
}

// the four short convs' histories of one application in a sequence: K, V, post-attention, post-FFN, conv_k - 1 inputs
// each, at convoff[0..3]; convch is the sum of the four convs' channels (the loader's accounting:
// model.c seq_mem's state)
static inline size_t ink_conv_stride(const InkModel *ink, int convch) {
    return (size_t)(ink->conv_k - 1) * (size_t)convch;
}

static float *ink_conv_state(RqSeq *s, InkScratch *S, int app) {
    // the application's conv history in the sequence (allocated at the first Inkling pass)
    size_t st = ink_conv_stride(s->m->ink, S->convch), need = (size_t)s->m->n_apps * st;
    if (!s->ink_conv || s->ink_conv_n < need) {
        free(s->ink_conv);
        s->ink_conv = calloc(need ? need : 1, sizeof(float));
        s->ink_conv_n = s->ink_conv ? need : 0;
        if (!s->ink_conv)
            return NULL;
    }
    return s->ink_conv + (size_t)app * st;
}

// ----------------------------------------------------------------------------------------------- the row's ops

typedef struct {
    RqCtx *c;
    const RqModel *m;
    const InkModel *ink;
    const Config *p;
    InkScratch *S;
    RqSeq *s;
    const InkLayer *L;
    int pos, app, l, glob, loop, ext, pass;
    float *cht; // the application's four conv histories (this row's)
} InkRow;

INK_EXACT static void ink_mix(float *out, const float *states, int ns, const float *q, int nq, int dim, float *nbuf,
                             float *sc) { RQ_FP_EXACT
    // mix(S, q): the states RMS-normed without a weight, the scores against the query rows / sqrt(dim), a softmax over
    // the states, the weighted sum of the normed states (out: nq rows of dim)
    for (int i = 0; i < ns; i++)
        ink_rms_nw(nbuf + (size_t)i * dim, states + (size_t)i * dim, dim);
    for (int r = 0; r < nq; r++) {
        const float *qr = q + (size_t)r * dim;
        for (int i = 0; i < ns; i++)
            sc[i] = ink_dot(qr, nbuf + (size_t)i * dim, dim) / sqrtf((float)dim);
        ink_softmax(sc, ns);
        float *o = out + (size_t)r * dim;
        for (int j = 0; j < dim; j++)
            o[j] = 0;
        for (int i = 0; i < ns; i++) {
            const float *st = nbuf + (size_t)i * dim;
            float w = sc[i];
            for (int j = 0; j < dim; j++)
                o[j] = o[j] + w * st[j];
        }
    }
}

static void ink_conv(InkRow *r, float *out, const float *x, const float *w, const float *dyn, int ch, int nkvh,
                     float *hist) {
    // out = (x + sum_j tap[c][k-1-j] in[t-j]) / sqrt(k+1), or / sqrt(2k+1) with the global layers' dynamic taps
    // (tap[c][lag] = w[c][k-1-lag] + dyn[(c / (ch / nkvh)) * k + lag], lag 0 = the current token, report-hf 1.4).
    // hist: this conv's last k-1 inputs (shifted here); tap index k-1 = the current token
    InkScratch *S = r->S;
    int k = r->ink->conv_k;
    float sum = sqrtf((float)(dyn ? 2 * k + 1 : k + 1));
    float *win = S->win;
    for (int j = 0; j < k - 1; j++)
        memcpy(win + (size_t)j * ch, hist + (size_t)j * ch, (size_t)ch * sizeof(float));
    memcpy(win + (size_t)(k - 1) * ch, x, (size_t)ch * sizeof(float));
    for (int c = 0; c < ch; c++) {
        float o = 0;
        const float *dc = dyn ? dyn + (size_t)(c / (ch / nkvh)) * k : NULL;
        for (int j = 0; j < k; j++) {
            float tap = w[(size_t)c * k + (k - 1 - j)];
            if (dc)
                tap = tap + dc[j];
            o = o + tap * win[(size_t)(k - 1 - j) * ch + c];
        }
        out[c] = (x[c] + o) / sum;
    }
    for (int j = 0; j + 2 < k; j++)
        memcpy(hist + (size_t)j * ch, hist + (size_t)(j + 1) * ch, (size_t)ch * sizeof(float));
    if (k > 1)
        memcpy(hist + (size_t)(k - 2) * ch, x, (size_t)ch * sizeof(float));
}

INK_EXACT static void ink_control(InkRow *r, float *x, const float *msg, int cid) { RQ_FP_EXACT
    // control(x, m) = x - tanh(forget(g)) x + tanh(gain(g)) m  with  g = down [rms(x); rms(m)] (report-hf 1.5)
    InkScratch *S = r->S;
    const InkLayer *L = r->L;
    int dim = r->p->dim, R = r->ink->gate_rank;
    ink_rms_nw(S->tmp, x, dim);
    ink_rms_nw(S->tmp + dim, msg, dim);
    ink_wrows(S->g1, &L->ctrl_down[cid], S->tmp, 2 * dim, 0, R);
    ink_wrows(S->ctloo, &L->ctrl_forget[cid], S->g1, R, 0, dim); // (not into tmp: x may be tmp2 / tmp)
    ink_wrows(S->ctlfg, &L->ctrl_gain[cid], S->g1, R, 0, dim);
    for (int i = 0; i < dim; i++)
        x[i] = x[i] - tanhf(S->ctloo[i]) * x[i] + tanhf(S->ctlfg[i]) * msg[i];
}

// ---------------------------------------------------------------------------------------- the MoE FFN op (src/moe.h)

// The FFN of every Inkling application is one shared op (FFN_MOE, PLAN-INKLING 2.3: src/moe.h). ink_app runs the
// chunk's rows up to their (normed) FFN inputs, calls ink_moe_run once for the whole application, then does the
// post-FFN conv and the residual row by row - so a row's experts are computed inside a group of that application's
// rows (one rows_mm per expert's 16-row block over its rows), and every row's bits are still its own: an expert's
// output row is the GEMV's bit for bit (mo.h's contract, tests/moe_test.c's -b 1 gate).
struct InkMoeOp {
    MoeSpec spec;         // the layer's spec (moe_spec_inkling, rebuilt per application)
    MoeWork wk;           // the op's buffers (moe_work_alloc; nb rows)
    RqSync sync;          // the op's phases, run single-threaded from inside one worker phase
    int init, nb, dim;    // sizeof the op's buffers
    float *ffi;           // [nb][dim] the rows' FFN inputs (the normed mixes)
    QuantizedTensor fq;   // [nb][dim] the same, quantized per GS (the expert matmuls' activations)
    int32_t *fcorr; float *fxf; int32_t *fc16;
    float *mo;            // [nb][dim] the rows' FFN outputs
    float *res;           // [nb][dim] the residual each row's FFN output is added to
};

static void ink_moe_op_free(InkMoeOp *M) {
    if (!M) return;
    moe_work_free(&M->wk);
    rq_sync_free(&M->sync);
    free(M->ffi);
    free(M->fq.q);
    free(M->fq.s);
    free(M->fcorr);
    free(M->fxf);
    free(M->fc16);
    free(M->mo);
    free(M->res);
    free(M);
}

static InkMoeOp *ink_moe_op_alloc(InkMoeOp *M, RqCtx *c, int nb, int dim) {
    // the op's buffers for nb rows (reallocated when a pass needs more). NULL: no memory
    if (M && M->init && M->nb >= nb && M->dim == dim)
        return M;
    if (M)
        ink_moe_op_free(M);
    if (!(M = calloc(1, sizeof(*M))))
        return NULL;
    int n = nb < 1 ? 1 : nb;
    M->nb = n;
    M->dim = dim;
    M->ffi = calloc((size_t)n * dim, sizeof(float));
    M->mo = calloc((size_t)n * dim, sizeof(float));
    M->res = calloc((size_t)n * dim, sizeof(float));
    M->fq.q = calloc((size_t)n * dim, sizeof(int8_t));
    M->fq.s = calloc((size_t)n * dim / GS + 2, sizeof(float));
    M->fcorr = calloc((size_t)n * dim / GS + 2, sizeof(int32_t));
    M->fxf = calloc((size_t)n * dim / GS + 2, sizeof(float));
    M->fc16 = calloc((size_t)n * dim / 16 + 2, sizeof(int32_t));
    if (!M->ffi || !M->mo || !M->res || !M->fq.q || !M->fq.s || !M->fcorr || !M->fxf || !M->fc16) {
        ink_moe_op_free(M);
        return NULL;
    }
    M->init = 1;
    (void)c;
    return M;
}

static int ink_moe_run(InkMoeOp *M, RqCtx *c, const InkLayer *L, int l, int nb, int dim) {
    // one application's FFN over nb rows: the spec, the activations' quantization, the op's phases. The op's phase
    // machinery runs single-threaded here (nt = 1), because the whole Inkling pass is one worker phase today; INK.4
    // splits the pass into the workers' phases and the op then runs with the job's threads (its phases are already the
    // right shape for that: moe_phases(spec) phases, moe_run's *kp).
    const InkModel *ink = c->m->ink;
    if (nb < 1 || !M->init || M->nb < nb)
        return RQ_ERR_NOMEM;
    M->spec = moe_spec_inkling(ink, l, dim); // (before the phase count: it is the spec's)
    if (!moe_spec_ok(&M->spec))
        return RQ_ERR_STATE;
    int nph = moe_phases(&M->spec);
    if (M->wk.nb < nb) {
        moe_work_free(&M->wk);
        if (!moe_work_alloc(&M->wk, &M->spec, nb))
            return RQ_ERR_NOMEM;
    }
    if (!M->sync.nph || M->sync.nph < nph) { // (the phase counters: sized for the op's phases, one thread)
        rq_sync_free(&M->sync);
        memset(&M->sync, 0, sizeof(M->sync));
        if (rq_sync_init(&M->sync, nph, 1) != 0)
            return RQ_ERR_NOMEM;
    }
    for (int b = 0; b < nb; b++) { // the rows' activations: per GS (never act256: the experts' columns are not 256-multiples)
        QuantizedTensor r = qrow(&M->fq, b, dim);
        quantize(&r, M->ffi + (size_t)b * dim, dim);
        act_prep_row(&M->fq, dim, M->fcorr, M->fxf, M->fc16, b);
        M->fq.act256 = 0;
    }
    MoeIn in = { .x32 = M->ffi, .ldx32 = dim, .xq = &M->fq, .ldxq = dim, .corr = M->fcorr, .xf = M->fxf,
                 .c16 = M->fc16 };
    int kp = 0;
    if (rq_begin(&M->sync, nph, 1, 1, 1000) != 0)
        return RQ_ERR_NOMEM;
    moe_run(&M->sync, c, &M->spec, &M->wk, &in, M->mo, dim, 0, &kp);
    return RQ_OK;
}

static void ink_kv_block(const RqSeq *s, InkScratch *S, uint64_t loff, int g, int b, int npos) {
    // one (kv head, block of ATT_P positions) of a cache that is not fp32 as fp32 tiles in the fp32 layout (the npos
    // positions needed): a 16-bit cache exactly (kv_block_f32), a 16-bit-dot cache's K' / V' by kv_block_dot (the dot
    // cache's V layout is the position-pair one), a q8 / q4 cache as the engine's fp32 attention converts it
    // (kvq_block_f32; the q8 / q4 store is the same with and without KV_DOT). S->kf / S->vf: the block's tiles from
    // tile 0
    int hd = S->hd, nkv = S->nkv;
    int ntl = (npos + ATT_T - 1) / ATT_T;
    size_t o0 = kv_tile(0, g, nkv, hd), bsk = (size_t)nkv * ATT_P / ATT_T * kv_tile_bytes(s->kvt, hd, 0),
           bsv = (size_t)nkv * ATT_P / ATT_T * kv_tile_bytes(s->kvt, hd, 1), o = o0 + kv_tile(b * ATT_P, 0, 1, hd);
    if (kv_quant(s->kvt)) {
        kvq_block_f32(s->kvt, S->kf, S->vf, (const uint8_t *)s->key_cache + seq_kvb(s, loff + o0, 0) + (size_t)b * bsk,
                      (const uint8_t *)s->value_cache + seq_kvb(s, loff + o0, 1) + (size_t)b * bsv, ntl, hd);
        return;
    }
    if (s->att & KV_DOT) {
        kv_block_dot(s->kvt, S->kf, S->vf, (const uint16_t *)((const char *)s->key_cache + seq_kvb(s, loff + o, 0)),
                     (const uint16_t *)((const char *)s->value_cache + seq_kvb(s, loff + o, 1)), ntl, hd);
        return;
    }
    kv_block_f32(s->kvt, S->kf, S->vf, (const uint16_t *)((const char *)s->key_cache + seq_kvb(s, loff + o, 0)),
                 (const uint16_t *)((const char *)s->value_cache + seq_kvb(s, loff + o, 1)), ntl, hd);
}

static void ink_attn(InkRow *r, const float *xq, const float *xk, const float *xv, float *ao) {
    // the attention of one row: the projections of the three inputs, the K / V short convs and clips, the store, the
    // scores + relative bias + sink, the V sum, the gate, W_o and the post-attention conv
    InkScratch *S = r->S;
    const RqModel *m = r->m;
    const Config *p = r->p;
    const InkModel *ink = r->ink;
    const InkLayer *L = r->L;
    RqSeq *s = r->s;
    int dim = p->dim, hd = p->head_dim, nh = p->n_heads, nkv = p->n_kv_heads, kv_dim = m->kv_dim;
    int kv_mul = m->kv_mul, k = ink->conv_k, ext = r->ext, pos = r->pos;
    float *q = S->q, *kk = S->kk, *vv = S->vv, *rel = S->rel, *sink = S->sink, *gate = S->gate;
    float *h_k = r->cht + (size_t)S->convoff[0] * (k - 1), *h_v = r->cht + (size_t)S->convoff[1] * (k - 1);
    float *h_a = r->cht + (size_t)S->convoff[2] * (k - 1);
    // 1. the projections: q, rel, sink, gate from the q input; k, v from theirs
    ink_rows(q, &L->q, xq, m, &S->act, dim, 0, nh * hd);
    ink_rows(kk, &L->k, xk, m, &S->act, dim, 0, kv_dim);
    ink_rows(vv, &L->v, xv, m, &S->act, dim, 0, kv_dim);
    ink_rows(rel, &L->rel, xq, m, &S->act, dim, 0, nh * ink->d_rel);
    ink_rows(sink, &L->sink_proj, xq, m, &S->act, dim, 0, nh);
    ink_rows(gate, &L->gate, xq, m, &S->act, dim, 0, nh * hd);
    // 2. the causal short convs of K and V (the global layers add the input-dependent taps of their K / V input)
    if (r->glob) {
        ink_rows(S->dyn, &L->k_conv_proj, xk, m, &S->act, dim, 0, nkv * k);
        ink_conv(r, S->tmp, kk, L->k_conv, S->dyn, kv_dim, nkv, h_k);
        memcpy(kk, S->tmp, (size_t)kv_dim * sizeof(float));
        ink_rows(S->dyn, &L->v_conv_proj, xv, m, &S->act, dim, 0, nkv * k);
        ink_conv(r, S->tmp, vv, L->v_conv, S->dyn, kv_dim, nkv, h_v);
        memcpy(vv, S->tmp, (size_t)kv_dim * sizeof(float));
    } else {
        ink_conv(r, S->tmp, kk, L->k_conv, NULL, kv_dim, nkv, h_k);
        memcpy(kk, S->tmp, (size_t)kv_dim * sizeof(float));
        ink_conv(r, S->tmp, vv, L->v_conv, NULL, kv_dim, nkv, h_v);
        memcpy(vv, S->tmp, (size_t)kv_dim * sizeof(float));
    }
    // 3. K clip per head, V unweighted RMS per head, Q clip with its channel scale, rel clip with its scale
    for (int g = 0; g < nkv; g++)
        ink_l2clip(kk + (size_t)g * hd, hd, ink->qk_clip);
    for (int g = 0; g < nkv; g++) {
        float *v = vv + (size_t)g * hd;
        memcpy(S->tmp, v, (size_t)hd * sizeof(float));
        ink_rms_nw(v, S->tmp, hd);
    }
    for (int h = 0; h < nh; h++) {
        float *qh = q + (size_t)h * hd;
        for (int i = 0; i < hd; i++)
            qh[i] = qh[i] * L->q_clip[(size_t)h * hd + i];
        ink_l2clip(qh, hd, ink->qk_clip);
        float *rh = rel + (size_t)h * ink->d_rel;
        for (int i = 0; i < ink->d_rel; i++)
            rh[i] = rh[i] * L->rel_clip[(size_t)h * ink->d_rel + i];
        ink_l2clip(rh, ink->d_rel, ink->rel_clip);
    }
    if (r->glob) { // 4. tau, AFTER the clips
        float t = (float)(pos + 1) / (float)ink->log_floor;
        float tau = 1.0f + ink->log_alpha * logf(t > 1.0f ? t : 1.0f);
        for (int i = 0; i < nh * hd; i++)
            q[i] = q[i] * tau;
        for (int i = 0; i < nh * ink->d_rel; i++)
            rel[i] = rel[i] * tau;
    }
    // 5. K / V into the application's cache slot
    uint64_t loff = (uint64_t)r->app * (uint64_t)s->kv_len * kv_dim;
    char *kl = (char *)s->key_cache + seq_kvb(s, loff, 0), *vl = (char *)s->value_cache + seq_kvb(s, loff, 1);
    for (int g = 0; g < nkv; g++)
        kv_store(s->att, kl, vl, pos, g, nkv, hd, kk + (size_t)g * hd, vv + (size_t)g * hd);
    // 6. the relative-bias table: tab[h][d] = R_h . attn_rel_bias[d] for 0 <= d < ext (0 beyond, and for d < 0)
    for (int h = 0; h < nh; h++)
        for (int d = 0; d < ext; d++)
            S->tab[(size_t)h * ext + d] = ink_dot(rel + (size_t)h * ink->d_rel, L->rel_bias + (size_t)d * ink->d_rel, ink->d_rel);
    // 7. the attention: per head the visible positions (0 .. pos, or the window); scores in ATT_DC-dim chunks (as
    // attention_vec); a 16-bit cache's block converted once per (head, block) into the fp32 tile layout
    int nbk = (pos + 1 + ATT_P - 1) / ATT_P;
    int t0 = r->glob ? 0 : (pos + 1 > ink->window ? pos + 1 - ink->window : 0);
    int wide = s->kvt == KV_F32;
    float *base_k = (float *)s->key_cache + loff, *base_v = (float *)s->value_cache + loff;
    for (int h = 0; h < nh; h++) {
        int g = h / kv_mul;
        float *qh = q + (size_t)h * hd, *oh = ao + (size_t)h * hd;
        int nb = 0;
        for (int b = 0; b < nbk; b++) {
            int lo = b * ATT_P > t0 ? b * ATT_P : t0, hi = (b + 1) * ATT_P < pos + 1 ? (b + 1) * ATT_P : pos + 1;
            if (hi <= lo)
                continue;
            const float *kf;
            if (wide) {
                kf = base_k + kv_tile(b * ATT_P, g, nkv, hd);
            } else {
                ink_kv_block(s, S, loff, g, b, hi - b * ATT_P);
                kf = S->kf;
            }
            for (int t = lo; t < hi; t++, nb++) {
                // (kf holds the block's tiles from its tile 0: position t's is at (t % ATT_P / ATT_T) tiles)
                const float *kb = kf + (size_t)(t % ATT_P / ATT_T) * ATT_T * hd;
                float s0 = 0;
                for (int i0 = 0; i0 < hd; i0 += ATT_DC) {
                    float cc = 0;
                    for (int i = i0; i < i0 + ATT_DC && i < hd; i++)
                        cc = ATT_FMA(qh[i], kb[(size_t)i * ATT_T + (t % ATT_T)], cc);
                    s0 = i0 > 0 ? s0 + cc : cc;
                }
                s0 = s0 * m->att_scale;
                int dd = pos - t;
                if (dd >= 0 && dd < ext)
                    s0 = s0 + S->tab[(size_t)h * ext + dd];
                S->sc[nb] = s0;
            }
        }
        int nvis = nb;
        float mx = sink[h];
        for (int i = 0; i < nvis; i++)
            if (S->sc[i] > mx)
                mx = S->sc[i];
        float den = exp_att(sink[h] - mx); // the sink: in the denominator only
        for (int i = 0; i < nvis; i++) {
            float e = exp_att(S->sc[i] - mx);
            S->sc[i] = e;
            den = den + e;
        }
        float inv = 1.0f / den;
        for (int i = 0; i < hd; i++)
            oh[i] = 0;
        int ii = 0;
        for (int b = 0; b < nbk; b++) {
            int lo = b * ATT_P > t0 ? b * ATT_P : t0, hi = (b + 1) * ATT_P < pos + 1 ? (b + 1) * ATT_P : pos + 1;
            if (hi <= lo)
                continue;
            const float *vf;
            if (wide) {
                vf = base_v + kv_tile(b * ATT_P, g, nkv, hd);
            } else { // (converted again: the score loop's copy was of the last (head, block))
                ink_kv_block(s, S, loff, g, b, hi - b * ATT_P);
                vf = S->vf;
            }
            for (int t = lo; t < hi; t++, ii++) {
                const float *vr = vf + (size_t)(t - b * ATT_P) * hd;
                float e = S->sc[ii];
                for (int i = 0; i < hd; i++)
                    oh[i] = oh[i] + e * vr[i];
            }
        }
        for (int i = 0; i < hd; i++)
            oh[i] = oh[i] * inv;
    }
    // 8. the output gate (own matrix, sigmoid), W_o, the post-attention conv
    for (int i = 0; i < nh * hd; i++)
        ao[i] = ao[i] * ink_sigmoid(gate[i]);
    ink_rows(S->tmp, &L->o, ao, m, &S->act, nh * hd, 0, dim);
    ink_conv(r, S->attp, S->tmp, L->post_conv, NULL, dim, 1, h_a);
}

// one application over all rows of the pass, in order
static int ink_app(InkRow *R, int nrows, RqSeq *s, int a) {
    InkScratch *S = R[0].S;
    const RqModel *m = R[0].m;
    const InkModel *ink = R[0].ink;
    const Config *p = R[0].p;
    const LayerApp *ap = &m->app[a];
    int l = ap->phys, dim = p->dim;
    const InkLayer *L = &ink->layer[l];
    int glob = !ink->sliding[l], nq = glob ? 3 : 1;
    int loopapp = l >= ink->loop_start && l < ink->loop_end, k = ink->conv_k, e2;
    InkMoeOp *M = ink_moe_op_alloc(S->mop, R[0].c, nrows, dim);
    if (!M)
        return RQ_ERR_NOMEM;
    S->mop = M;
    for (int i = 0; i < nrows; i++) {
        InkRow *r = &R[i];
        float *x = S->x + (size_t)i * dim, *blk = S->blk + (size_t)i * S->maxb * dim, *ins = S->ins;
        float *bank = S->bank + (size_t)i * (S->maxb + 1) * dim;
        int nb = S->nblk[i];
        r->l = l;
        r->L = L;
        r->app = a;
        r->glob = glob;
        r->loop = loopapp;
        r->ext = glob ? ink->rel_ext : ink->window;
        r->pass = ap->pass;
        r->cht = ink_conv_state(s, S, a);
        if (!r->cht)
            return RQ_ERR_NOMEM;
        // 1. the attention's inputs: x at layer 0, else mix([blocks (without this layer's push), x], attn_res_query)
        if (l == 0) {
            memcpy(ins, x, (size_t)dim * sizeof(float));
            memcpy(ins + dim, x, (size_t)dim * sizeof(float));
            memcpy(ins + 2 * dim, x, (size_t)dim * sizeof(float));
        } else {
            memcpy(S->nst, blk, (size_t)nb * dim * sizeof(float));
            memcpy(S->nst + (size_t)nb * dim, x, (size_t)dim * sizeof(float));
            ink_mix(S->mixb, S->nst, nb + 1, L->attn_res_query, nq, dim, S->nbuf, S->sc);
            for (int q = 0; q < nq; q++)
                memcpy(ins + (size_t)q * dim, S->mixb + (size_t)q * dim, (size_t)dim * sizeof(float));
            if (nq == 1) {
                memcpy(ins + dim, S->mixb, (size_t)dim * sizeof(float));
                memcpy(ins + 2 * dim, S->mixb, (size_t)dim * sizeof(float));
            }
        }
        if (r->pass >= 1 && loopapp) { // messages = mix(bank, loop_msg_query rows q, k, v, ffn); control the q/k/v inputs
            memcpy(S->nst, bank, (size_t)S->nbank[i] * dim * sizeof(float));
            ink_mix(S->mixb, S->nst, S->nbank[i], L->msg_query, 4, dim, S->nbuf, S->sc);
            for (int q = 0; q < 3; q++)
                ink_control(r, ins + (size_t)q * dim, S->mixb + (size_t)q * dim, q);
        }
        // the attention input norms
        if (glob) {
            ink_rms_w(S->tmp, ins, L->q_inp_norm, dim);
            memcpy(ins, S->tmp, (size_t)dim * sizeof(float));
            ink_rms_w(S->tmp, ins + dim, L->k_inp_norm, dim);
            memcpy(ins + dim, S->tmp, (size_t)dim * sizeof(float));
            ink_rms_w(S->tmp, ins + 2 * dim, L->v_inp_norm, dim);
            memcpy(ins + 2 * dim, S->tmp, (size_t)dim * sizeof(float));
        } else { // (the three inputs differ once the loop's controls ran: each gets attn_norm)
            for (int q = 0; q < 3; q++) {
                ink_rms_w(S->tmp, ins + (size_t)q * dim, L->attn_norm, dim);
                memcpy(ins + (size_t)q * dim, S->tmp, (size_t)dim * sizeof(float));
            }
        }
        // 2..8. the attention (into S->ao)
        ink_attn(r, ins, ins + dim, ins + 2 * dim, S->ao);
        // 5. the glue: a block boundary pushes the layer's input and continues from the attention output
        const float *res;
        if (l % ink->blk_size == 0) {
            memcpy(blk + (size_t)nb * dim, x, (size_t)dim * sizeof(float));
            S->nblk[i] = ++nb;
            res = S->attp;
        } else {
            for (int j = 0; j < dim; j++)
                S->h[j] = x[j] + S->attp[j];
            res = S->h;
        }
        // 6. the FFN: mix([blocks (this layer's push included), res], ffn_res_query), the control, the router + experts,
        // the post-FFN conv, the residual
        memcpy(S->nst, blk, (size_t)nb * dim * sizeof(float));
        memcpy(S->nst + (size_t)nb * dim, res, (size_t)dim * sizeof(float));
        ink_mix(S->tmp2, S->nst, nb + 1, L->ffn_res_query, 1, dim, S->nbuf, S->sc);
        if (r->pass >= 1 && loopapp)
            ink_control(r, S->tmp2, S->mixb + (size_t)3 * dim, 3);
        ink_rms_w(S->tmp, S->tmp2, L->ffn_norm, dim);
        // (the FFN itself runs below, once for all rows; here: its input and the residual it is added to)
        memcpy(M->ffi + (size_t)i * dim, S->tmp, (size_t)dim * sizeof(float));
        memcpy(M->res + (size_t)i * dim, res, (size_t)dim * sizeof(float));
    }
    // 6. the FFN of every row at once (the shared FFN_MOE op, src/moe.h)
    if ((e2 = ink_moe_run(M, R[0].c, L, l, nrows, dim)) != RQ_OK)
        return e2;
    for (int i = 0; i < nrows; i++) { // the post-FFN conv and the residual, in row order
        InkRow *r = &R[i];
        float *h_f = r->cht + (size_t)S->convoff[3] * (k - 1);
        ink_conv(r, S->tmp2, M->mo + (size_t)i * dim, L->ffn_post_conv, NULL, dim, 1, h_f);
        for (int j = 0; j < dim; j++)
            S->x[(size_t)i * dim + j] = M->res[(size_t)i * dim + j] + S->tmp2[j];
    }
    if (S->dump_fp) { // (the test hook: this application's output rows, in feed order)
        if (!S->dump_fp[a]) {
            char path[4096];
            snprintf(path, sizeof(path), "%s.app%02d", S->dump_prefix, a);
            S->dump_fp[a] = fopen(path, "wb");
        }
        if (S->dump_fp[a])
            fwrite(S->x, sizeof(float), (size_t)nrows * dim, S->dump_fp[a]);
        if (S->dump_fp[a])
            fflush(S->dump_fp[a]);
    }
    return RQ_OK;
}

// ---------------------------------------------------------------------------------------------------- the pass

static void ink_classifier(InkRow *r, const float *xrow, float *logits) {
    // the logits of one row: W_out on the final normed row, 30 tanh(z / 30), the first vocab_size_unpadded values;
    // the padded rows past it are -infinite ( Inkling-2's file has vocab_size rows, the model's logits cover
    // vocab_size_unpadded, the rest are dropped)
    InkScratch *S = r->S;
    const InkModel *ink = r->ink;
    int dim = r->p->dim, U = ink->vocab_unpadded, V = r->p->vocab_size;
    for (int i0 = 0; i0 < U; i0 += 16) {
        int i1 = i0 + 16 < U ? i0 + 16 : U;
        ink_rows(S->g1, &ink->head, xrow, r->m, &S->act, dim, i0, i1); // (out[i] at the absolute row i)
        for (int i = i0; i < i1; i++) {
            float z = S->g1[i];
            logits[i] = ink->softcap * tanhf(z / ink->softcap);
        }
    }
    for (int i = U; i < V; i++)
        logits[i] = -INFINITY;
}

static int ink_pass(RqCtx *c, RqSeq *s, const int *tokens, int n, float *logits, float *hidden, int last) {
    // the whole schedule over n new positions of s (s->len = the first position); logits: n x vocab_unpadded and
    // hidden: n x dim (the final normed rows) if asked. The rows run in order through one code path: each row's bits
    // are its decode's, whatever n is
    const RqModel *m = c->m;
    const InkModel *ink = m->ink;
    const Config *p = &m->config;
    int dim = p->dim;
    if (!ink || n < 1)
        return RQ_ERR_ARG;
    InkScratch *S = ink_scratch(c, n, s->cap);
    if (!S)
        return RQ_ERR_NOMEM;
    if (c->ink_rows_n < n) {
        free(c->ink_rows);
        c->ink_rows = calloc((size_t)n, sizeof(InkRow));
        c->ink_rows_n = c->ink_rows ? n : 0;
        if (!c->ink_rows)
            return RQ_ERR_NOMEM;
    }
    InkRow *R = c->ink_rows;
    int pos0 = s->len;
    {
        const char *dp = getenv("GWENEDEG_INK_DUMP");
        if (dp && *dp && (!S->dump_prefix || strcmp(S->dump_prefix, dp) != 0)) {
            if (S->dump_fp)
                for (int i = 0; i < S->dump_n; i++)
                    if (S->dump_fp[i]) fclose(S->dump_fp[i]);
            free(S->dump_fp);
            free(S->dump_prefix);
            S->dump_fp = calloc((size_t)m->n_apps + 1, sizeof(FILE *));
            S->dump_prefix = strdup(dp);
            S->dump_n = m->n_apps + 1;
            if (!S->dump_fp || !S->dump_prefix) { // (no memory: the hook off)
                free(S->dump_fp);
                free(S->dump_prefix);
                S->dump_fp = NULL;
                S->dump_prefix = NULL;
                S->dump_n = 0;
            }
        }
    }
    if (pos0 == 0 && s->ink_conv) // a fresh sequence: the conv histories (also a rewind's)
        memset(s->ink_conv, 0, s->ink_conv_n * sizeof(float));
    for (int i = 0; i < n; i++) {
        InkRow *r = &R[i];
        r->c = c;
        r->m = m;
        r->ink = ink;
        r->p = p;
        r->S = S;
        r->s = s;
        r->pos = pos0 + i;
        r->app = 0;
        ink_dq_row(ink->embd.type, ink->embd.b + (size_t)tokens[i] * ink_row_bytes(ink->embd.type, dim), dim, S->tmp2);
        ink_rms_w(S->x + (size_t)i * dim, S->tmp2, ink->tok_norm, dim); // (the token's row: not embed_row, whose int8 /
          // K-quant paths do not take BF16 / the i-quant block formats Inkling's embedding has)
        S->nblk[i] = 0;
        S->nbank[i] = 0;
    }
    int ls = ink->loop_start, le = ink->loop_end, np = ink->loop_passes, na = m->n_apps, e = RQ_OK, a = 0;
    for (; a < na && m->app[a].phys < ls; a++)
        if ((e = ink_app(R, n, s, a)) != RQ_OK) return e;
    for (int i = 0; i < n; i++) { // the loop start's input and blocks
        memcpy(S->x0 + (size_t)i * dim, S->x + (size_t)i * dim, (size_t)dim * sizeof(float));
        memcpy(S->b0 + (size_t)i * S->maxb * dim, S->blk + (size_t)i * S->maxb * dim, (size_t)S->maxb * dim * sizeof(float));
        S->pblk[i] = S->nblk[i];
    }
    S->nb0 = n ? S->nblk[0] : 0;
    if (S->dump_fp) // (a new pass: the dumps restart)
        for (int i = 0; i < S->dump_n; i++) {
            if (S->dump_fp[i]) fclose(S->dump_fp[i]);
            S->dump_fp[i] = NULL;
        }
    for (int pass = 0; pass < np; pass++) {
        if (pass > 0) {
            for (int i = 0; i < n; i++) {
                // the bank: the previous pass's blocks minus its first one, then the previous pass's output
                int cnt = 0;
                for (int b = S->nb0 + 1; b < S->pblk[i] && cnt < S->maxb; b++, cnt++)
                    memcpy(S->bank + ((size_t)i * (S->maxb + 1) + cnt) * dim, S->blk + ((size_t)i * S->maxb + b) * dim,
                           (size_t)dim * sizeof(float));
                memcpy(S->bank + ((size_t)i * (S->maxb + 1) + cnt) * dim, S->prev + (size_t)i * dim, (size_t)dim * sizeof(float));
                S->nbank[i] = cnt + 1;
                // restart from the loop start's input and blocks
                memcpy(S->x + (size_t)i * dim, S->x0 + (size_t)i * dim, (size_t)dim * sizeof(float));
                memcpy(S->blk + (size_t)i * S->maxb * dim, S->b0 + (size_t)i * S->maxb * dim,
                       (size_t)S->maxb * dim * sizeof(float));
                S->nblk[i] = S->nb0;
            }
        }
        for (int l = ls; l < le; l++, a++)
            if ((e = ink_app(R, n, s, a)) != RQ_OK) return e;
        if (pass + 1 < np)
            for (int i = 0; i < n; i++) {
                memcpy(S->prev + (size_t)i * dim, S->x + (size_t)i * dim, (size_t)dim * sizeof(float));
                S->pblk[i] = S->nblk[i];
            }
    }
    for (; a < na; a++)
        if ((e = ink_app(R, n, s, a)) != RQ_OK) return e;
    // the output: mix([blocks, x], output_res_query), RMSNorm(output_norm), the classifier
    for (int i = 0; i < n; i++) {
        int nb = S->nblk[i];
        memcpy(S->nst, S->blk + (size_t)i * S->maxb * dim, (size_t)nb * dim * sizeof(float));
        memcpy(S->nst + (size_t)nb * dim, S->x + (size_t)i * dim, (size_t)dim * sizeof(float));
        ink_mix(S->tmp2, S->nst, nb + 1, ink->out_res_query, 1, dim, S->nbuf, S->sc);
        ink_rms_w(S->tmp, S->tmp2, ink->out_norm, dim);
        memcpy(S->x + (size_t)i * dim, S->tmp, (size_t)dim * sizeof(float));
        if (hidden)
            memcpy(hidden + (size_t)i * dim, S->tmp, (size_t)dim * sizeof(float));
        if (logits && (!last || i == n - 1))
            ink_classifier(&R[i], S->x + (size_t)i * dim, logits + (size_t)(last ? 0 : i) * p->vocab_size);
    }
    return RQ_OK;
}

#endif // GWENEDEG_INKLING_H
