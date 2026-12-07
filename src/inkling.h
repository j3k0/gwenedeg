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
    // a . b as f32_rows' definition: 16 partial sums (column mod 16, increasing) and the fixed tree; else one sum.
    // (src/ink_kern.h's rq_dot16: the same arithmetic in one zmm, the tree over its 16 lanes)
    return rq_dot16(a, b, n);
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
    // one row of n values from its blocks (the file's layout): the vectorized dequantization of src/ink_kern.h for
    // the formats it has a kernel for, else ggml's expression (F32 / BF16 / Q8_0 / the i-quants / the K-quants)
    ink_dq_rows_fast(type, blk, 0, 1, n, y);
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

static void ink_wmatb(float *out, int ldo, const InkW *w, const float *x, int ldx, int k, int nb, int i0, int i1) {
    // out[b * ldo + i] = row i of a copied F32 / BF16 weight . x row b (BF16 widened exactly, in ink_dot's order)
    const float *f = w->p;
    const uint16_t *h = w->p;
    for (int i = i0; i < i1; i++)
        for (int b = 0; b < nb; b++)
            out[(size_t)b * ldo + i] = w->bf16 ? rq_dot16_bf16(h + (size_t)i * k, x + (size_t)b * ldx, k)
                                              : rq_dot16(f + (size_t)i * k, x + (size_t)b * ldx, k);
}

// Test / profiling hooks: all environment-gated, none read unless set, no effect on the arithmetic of a pass
//   GWENEDEG_INK_DUMP=<prefix>  every application's output rows of a pass (tests/ink_fwd_check.py's app dumps)
//   GWENEDEG_INK_PROF=<any>     each pass's groups' wall times on stderr (a profiling build's counters)
//   GWENEDEG_INK_KERN=<bits>    src/ink_kern.h's kernel A/B switch (INKK_*, the speed reports' A/B runs)
//   GWENEDEG_TEST_INK_ABL=<bits> the ablation runs of report-speed3: 1 the MoE, 2 the projections, 4 the attention block,
//                               8 the glue / controls, 16 the post-FFN conv, 32 the output + classifier; 0 (unset): every
//                               stage computed. A measurement switch only (a GWENEDEG_TEST_* name: not a production path)
static double ink_tprof[12]; // (GWENEDEG_INK_PROF: the pass's groups' wall times, ms)
static int ink_prof_on;
static int ink_skip;
typedef struct InkMoeOp InkMoeOp;
static void ink_moe_op_free(InkMoeOp *M);

// ---------------------------------------------------------------------------------------- the MoE FFN op (src/moe.h)

// The FFN of every Inkling application is one shared op (FFN_MOE, PLAN-INKLING 2.3: src/moe.h). ink_app runs the
// chunk's rows up to their (normed) FFN inputs, calls ink_moe_run once for the whole application, then does the
// post-FFN conv and the residual row by row - so a row's experts are computed inside a group of that application's
// rows (one rows_mm per expert's 16-row block over its rows), and every row's bits are still its own: an expert's
// output row is the GEMV's bit for bit (mo.h's contract, tests/moe_test.c's -b 1 gate).
struct InkMoeOp {
    MoeSpec spec;         // the layer's spec (moe_spec_inkling; ink_prepare fills `specs` per application)
    MoeSpec *specs;       // [nspecs] one per application (built serially: the phase items only read them)
    int nspecs;
    MoeWork wk;           // the op's buffers (moe_work_alloc; nb rows)
    RqSync sync;          // the op's phases, run single-threaded from inside one worker phase
    int init, nb, dim;    // sizeof the op's buffers (nb: rows allocated)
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
    free(M->specs);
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

static int ink_moe_run(InkMoeOp *M, RqCtx *c, int a, int nb, int dim, RqSync *S_, int *kp, int tid, int nt, int skip) {
    // one application's FFN over nb rows: the spec, then the op's phases on the job's sync (moe_run advances *kp), on
    // every thread of the job. The rows' activations are quantized only for a model that takes the engine's int8
    // kernels: Inkling's spec dequantizes the expert blocks to fp32 (MoeMat.widen), so moe.h reads M->ffi directly.
    const MoeSpec *sp = M->nspecs > a ? &M->specs[a] : &M->spec;
    (void)c;
    (void)nt;
    if (nb < 1 || !M->init || M->nb < nb)
        return RQ_ERR_NOMEM;
    if (!moe_widen(sp)) {
        for (int b2 = 0; b2 < nb; b2++) { // per GS (never act256: the experts' columns are not 256-multiples)
            QuantizedTensor r = qrow(&M->fq, b2, dim);
            quantize(&r, M->ffi + (size_t)b2 * dim, dim);
            act_prep_row(&M->fq, dim, M->fcorr, M->fxf, M->fc16, b2);
        }
        M->fq.act256 = 0;
    }
    MoeIn in = { .x32 = M->ffi, .ldx32 = dim, .xq = &M->fq, .ldxq = dim, .corr = M->fcorr, .xf = M->fxf,
                 .c16 = M->fc16 };
    moe_run(S_, c, sp, &M->wk, &in, M->mo, dim, tid, kp, skip);
    return RQ_OK;
}

// ------------------------------------------------------------- the pass's scratch (one InkThr per thread)

typedef struct {
    // one thread's private buffers: the GEMV's row scratch, the small matvecs' outputs, the converted cache tiles, a
    // conv's window and a mix's states
    InkAct act;     // (a model with prepared int8 rows: the engine's GEMV; Inkling's weights take src/ink_kern.h)
    float *f;       // [kmax] a dequantized row (the fallback kernels), and a small matvec's output
    float *kf, *vf; // [ATT_P * hd] the converted K / V tiles of a 16-bit or quantized cache
    float *win;     // [conv_k * convch] a conv's window
    float *nst;     // [(maxb + 2) * dim] a mix's states
    float *sc;      // [max(cap, maxb + 1)] a mix's scores, then a head's attention scores (per row and head: no sharing)
    float *g;       // [64] a small matvec's output (a block of 32 rows: the classifier)
} InkThr;

typedef struct InkScratch {
    int nrows, maxb, cap, dim, hd, nh, nkv, kv_dim, drel, extmax, convch, lmax, kmax, nthr;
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
    // per row (row i at + i * its width): the phases' intermediate values
    float *q;        // [nrows][nh * hd]
    float *kk, *vv;  // [nrows][kv_dim] each
    float *rel;      // [nrows][nh * drel]
    float *sink;     // [nrows][nh]
    float *gate;     // [nrows][nh * hd]
    float *ao;       // [nrows][nh * hd] the attention's output
    float *ins;      // [nrows][3 dim]  the attention's three (normed) inputs
    float *mixb;     // [nrows][4 dim]  the loop's messages
    float *crm;      // [nrows][4][2 dim] the controls' normed inputs
    float *cg;       // [nrows][4][gate_rank] their down projections' outputs
    float *ctl;      // [nrows][4][2 dim] tanh(forget g), tanh(gain g)
    float *dyn;      // [nrows][2 nkv conv_k] the global layers' conv taps
    float *tab;      // [nrows][nh][extmax] the relative-bias table
    float *t1, *t2;  // [nrows][dim] W_o's output; the FFN's mix
    float *attp;     // [nrows][dim] the post-attention conv's result (the residual)
    float *hx;       // [nrows][dim] x + attention
    float *nbuf;     // [nrows][maxb + 2][dim] the mixes' normed states
    float *postwin;  // [conv_k * dim] (the epilogues' conv window: one thread at a time)
    float **cht_of;  // [n_apps] each application's conv history in the sequence
    InkThr *thr;     // [nthr] the threads' private buffers
    void *mop;       // InkMoeOp: the shared MoE FFN op of this pass (src/moe.h)
    // test hook (GWENEDEG_INK_DUMP=<prefix>): every application's output rows, in feed order (float32,
    // <prefix>.appNN, one file per application, rewritten by each pass): tests/ink_fwd_check.py compares them with
    // tests/ink_ref/np_forward.py's per-application dumps
    char *dump_prefix;
    FILE **dump_fp;
    int dump_n;
} InkScratch;

static void ink_thr_free(InkThr *T) {
    if (!T) return;
    free(T->act.q.q);
    free(T->act.q.s);
    free(T->act.corr);
    free(T->act.xf);
    free(T->act.c16);
    free(T->act.f);
    free(T->f);
    free(T->kf);
    free(T->vf);
    free(T->win);
    free(T->nst);
    free(T->sc);
    free(T->g);
}

static void ink_scratch_free(InkScratch *S) {
    if (!S) return;
    void *b[] = { S->x, S->blk, S->nblk, S->x0, S->b0, S->bank, S->nbank, S->prev, S->pblk, S->q, S->kk, S->vv, S->rel,
                  S->sink, S->gate, S->ao, S->ins, S->mixb, S->crm, S->cg, S->ctl, S->dyn, S->tab, S->t1, S->t2,
                  S->attp, S->hx, S->nbuf, S->postwin, S->cht_of, S->dump_prefix };
    if (S->dump_fp) {
        for (int i = 0; i < S->dump_n; i++)
            if (S->dump_fp[i]) fclose(S->dump_fp[i]);
        free(S->dump_fp);
    }
    ink_moe_op_free(S->mop);
    if (S->thr)
        for (int i = 0; i < S->nthr; i++)
            ink_thr_free(&S->thr[i]);
    free(S->thr);
    for (size_t i = 0; i < sizeof(b) / sizeof(b[0]); i++)
        free(b[i]);
    free(S);
}

static int ink_thr_alloc(InkThr *T, int kmax, int lmax, int convk, int convch, int maxb, int dim, int hd, int cap) {
    memset(T, 0, sizeof(*T));
    T->act.q.q = calloc((size_t)lmax, sizeof(int8_t));
    T->act.q.s = calloc((size_t)lmax / GS + 2, sizeof(float));
    T->act.corr = calloc((size_t)lmax / GS + 2, sizeof(int32_t));
    T->act.xf = calloc((size_t)lmax / GS + 2, sizeof(float));
    T->act.c16 = calloc((size_t)lmax / 16 + 2, sizeof(int32_t));
    T->act.f = calloc((size_t)kmax, sizeof(float));
    T->f = calloc((size_t)kmax, sizeof(float));
    T->kf = calloc((size_t)ATT_P * hd + 16, sizeof(float));
    T->vf = calloc((size_t)ATT_P * hd + 16, sizeof(float));
    T->win = calloc((size_t)convk * convch, sizeof(float));
    T->nst = calloc((size_t)(maxb + 2) * dim, sizeof(float));
    // the scores: a mix's (nblk + 1 states, up to maxb + 1) or a head's attention over the sequence's positions
    // (up to cap): whichever is wider, so no config's block count can outgrow it
    T->sc = calloc((size_t)(cap > maxb + 1 ? cap : maxb + 1) + 16, sizeof(float));
    T->g = calloc(96, sizeof(float));
    return T->act.q.q && T->act.q.s && T->act.corr && T->act.xf && T->act.c16 && T->act.f && T->f && T->kf && T->vf &&
           T->win && T->nst && T->sc && T->g;
}

static InkScratch *ink_scratch(RqCtx *c, int nrows, int cap) {
    // the pass's scratch (kept in the context, grown when a pass needs more)
    const RqModel *m = c->m;
    const InkModel *ink = m->ink;
    const Config *p = &m->config;
    int dim = p->dim, hd = p->head_dim, nh = p->n_heads, nkv = p->n_kv_heads, drel = ink->d_rel;
    int maxb = p->n_layers / ink->blk_size + 2;
    int kmax = 2 * dim > nh * hd ? 2 * dim : nh * hd; // a matrix's widest row
    int lmax = dim > nh * hd ? dim : nh * hd;
    if (lmax < 2 * ink->exp_ffn) lmax = 2 * ink->exp_ffn;
    if (lmax < ink->n_experts + 72) lmax = ink->n_experts + 72; // (the MoE's router, its top-k ids and weights)
    if (lmax < ink->gate_rank) lmax = ink->gate_rank;
    if (lmax < p->vocab_size) lmax = p->vocab_size;
    if (lmax < 4) lmax = 4;
    int extmax = ink->rel_ext > ink->window ? ink->rel_ext : ink->window;
    int nthr = rq_nthreads();
    if (nthr < 1) nthr = 1;
    InkScratch *S = c->ink;
    if (S && S->nrows >= nrows && S->dim == dim && S->maxb >= maxb && S->cap >= cap && S->lmax >= lmax &&
        S->extmax >= extmax && S->nthr >= nthr && S->kmax >= kmax)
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
    S->convoff[0] = 0;                   // K     (kv_dim channels)
    S->convoff[1] = m->kv_dim;           // V     (kv_dim)
    S->convoff[2] = 2 * m->kv_dim;       // post-attention (dim)
    S->convoff[3] = 2 * m->kv_dim + dim; // post-FFN       (dim)
    S->convch = 2 * m->kv_dim + 2 * dim; // (the loader's accounting: (2 kv_dim + 2 dim) x (conv_k - 1) floats)
    S->lmax = lmax;
    S->kmax = kmax;
    S->nthr = nthr;
    size_t n = (size_t)S->nrows, d = (size_t)dim, nhi = (size_t)nh * hd, kvd = (size_t)m->kv_dim;
    S->x = calloc(n * d, sizeof(float));
    S->blk = calloc(n * maxb * d, sizeof(float));
    S->nblk = calloc(n, sizeof(int));
    S->x0 = calloc(n * d, sizeof(float));
    S->b0 = calloc(n * maxb * d, sizeof(float));
    S->bank = calloc(n * (maxb + 1) * d, sizeof(float));
    S->nbank = calloc(n, sizeof(int));
    S->prev = calloc(n * d, sizeof(float));
    S->pblk = calloc(n, sizeof(int));
    S->q = calloc(n * nhi, sizeof(float));
    S->kk = calloc(n * kvd, sizeof(float));
    S->vv = calloc(n * kvd, sizeof(float));
    S->rel = calloc(n * (size_t)nh * drel, sizeof(float));
    S->sink = calloc(n * (size_t)nh, sizeof(float));
    S->gate = calloc(n * nhi, sizeof(float));
    S->ao = calloc(n * nhi, sizeof(float));
    S->ins = calloc(n * 3 * d, sizeof(float));
    S->mixb = calloc(n * 4 * d, sizeof(float));
    S->crm = calloc(n * 4 * 2 * d, sizeof(float));
    S->cg = calloc(n * 4 * (size_t)ink->gate_rank, sizeof(float));
    S->ctl = calloc(n * 4 * 2 * d, sizeof(float));
    S->dyn = calloc(n * 2 * (size_t)nkv * ink->conv_k, sizeof(float));
    S->tab = calloc(n * (size_t)nh * extmax + 16, sizeof(float));
    S->t1 = calloc(n * d, sizeof(float));
    S->t2 = calloc(n * d, sizeof(float));
    S->attp = calloc(n * d, sizeof(float));
    S->hx = calloc(n * d, sizeof(float));
    S->nbuf = calloc(n * (size_t)(maxb + 2) * d, sizeof(float));
    S->postwin = calloc((size_t)ink->conv_k * d, sizeof(float));
    S->thr = calloc((size_t)nthr, sizeof(InkThr));
    if (!S->x || !S->blk || !S->nblk || !S->x0 || !S->b0 || !S->bank || !S->nbank || !S->prev || !S->pblk || !S->q ||
        !S->kk || !S->vv || !S->rel || !S->sink || !S->gate || !S->ao || !S->ins || !S->mixb || !S->crm || !S->cg ||
        !S->ctl || !S->dyn || !S->tab || !S->t1 || !S->t2 || !S->attp || !S->hx || !S->nbuf || !S->postwin ||
        !S->thr) {
        ink_scratch_free(S);
        c->ink = NULL;
        return NULL;
    }
    for (int i = 0; i < nthr; i++)
        if (!ink_thr_alloc(&S->thr[i], kmax, lmax, ink->conv_k, S->convch, maxb, dim, hd, S->cap)) {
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
    int pos; // (the pass's fields: written once, serially; the application's are in InkApp)
} InkRow;

typedef struct {
    // one application's constants, built by every thread from the model and the schedule (never shared: identical by
    // construction, so no thread sees another's write)
    const InkLayer *L;
    float *cht;  // the application's four conv histories in the sequence
    int a, l, glob, loop, ext, pass, msgs;
} InkApp;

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

static void ink_mat(float *out, int out0, const QuantizedTensor *w, const float *x, const RqModel *m, InkThr *T, int k,
                    int i0, int i1) {
    // out[i - out0] = W row i . x for i0 <= i < i1 (src/ink_kern.h's fused dequantizing GEMV; a model with prepared
    // int8 rows takes the engine's GEMV)
    if (!ink_fp_type(w->type) && w->q) {
        quantize_act(m, &T->act.q, (float *)x, k);
        matvec_prep(T->act.corr, T->act.xf, T->act.c16, &T->act.q, 0, k);
        matvec_rows(out - out0, &T->act.q, T->act.corr, T->act.xf, T->act.c16, (QuantizedTensor *)w, k, i0, i1);
        return;
    }
    ink_gemv_exact(w->type, w->b, ink_row_bytes(w->type, k), k, x, 0, out - out0, 0, 1, i0, i1, T->f);
}

static void ink_matb(float *out, int ldo, const QuantizedTensor *w, const float *x, int ldx, const RqModel *m, InkThr *T,
                     int k, int nb, int i0, int i1) {
    // out[b * ldo + i] = W row i . x row b (i0 <= i < i1, b < nb): one dequantization of the row for nb rows
    if (!ink_fp_type(w->type) && w->q) {
        for (int b = 0; b < nb; b++) {
            quantize_act(m, &T->act.q, (float *)(x + (size_t)b * ldx), k);
            matvec_prep(T->act.corr, T->act.xf, T->act.c16, &T->act.q, 0, k);
            matvec_rows(out + (size_t)b * ldo, &T->act.q, T->act.corr, T->act.xf, T->act.c16, (QuantizedTensor *)w, k, i0, i1);
        }
        return;
    }
    ink_gemv_exact(w->type, w->b, ink_row_bytes(w->type, k), k, x, ldx, out, ldo, nb, i0, i1, T->f);
}

static void ink_conv_part(float *out, const float *x, const float *w, const float *dyn, int c0, int ch, int chstride,
                          int nkvh, float *hist, int k, float *win) {
    // out[c0 + c] for c < ch: (x + sum_j tap * in[t - j]) / sqrt(k + 1), or / sqrt(2 k + 1) with the global layers'
    // dynamic taps; tap[c][lag] = w[c][k - 1 - lag] + dyn[(c / (chstride / nkvh)) * k + lag] (report-hf 1.4). hist:
    // this conv's k - 1 inputs at the channels c0 .., one row of chstride floats each (shifted here)
    float sum = sqrtf((float)(dyn ? 2 * k + 1 : k + 1));
    for (int j = 0; j < k - 1; j++)
        memcpy(win + (size_t)j * ch, hist + (size_t)j * chstride, (size_t)ch * sizeof(float));
    memcpy(win + (size_t)(k - 1) * ch, x + c0, (size_t)ch * sizeof(float));
    for (int c = 0; c < ch; c++) {
        float o = 0;
        const float *dc = dyn ? dyn + (size_t)((c0 + c) / (chstride / nkvh)) * k : NULL;
        for (int j = 0; j < k; j++) {
            float tap = w[(size_t)c * k + (k - 1 - j)];
            if (dc)
                tap = tap + dc[j];
            o = o + tap * win[(size_t)(k - 1 - j) * ch + c];
        }
        out[c0 + c] = (x[c0 + c] + o) / sum;
    }
    for (int j = 0; j + 2 < k; j++)
        memcpy(hist + (size_t)j * chstride, hist + (size_t)(j + 1) * chstride, (size_t)ch * sizeof(float));
    if (k > 1) // (from the window: out may be x itself, already overwritten above)
        memcpy(hist + (size_t)(k - 2) * chstride, win + (size_t)(k - 1) * ch, (size_t)ch * sizeof(float));
}

static void ink_kv_block(const RqSeq *s, const int hd, const int nkv, const InkModel *ink, InkThr *T, uint64_t loff, int g,
                         int b, int npos) {
    // one (kv head, block of ATT_P positions) of a cache that is not fp32 as fp32 tiles in the fp32 layout (the npos
    // positions needed): a 16-bit cache exactly (kv_block_f32), a 16-bit-dot cache's K' / V' by kv_block_dot (the dot
    // cache's V layout is the position-pair one), a q8 / q4 cache as the engine's fp32 attention converts it.
    // Block b of head g is at kv_tile(b * ATT_P, g, nkv, hd): the blocks hold every head (nkv streams), so block b
    // starts b * nkv streams in, not b (from position ATT_P on, the 16-bit caches read another head's keys)
    int ntl = (npos + ATT_T - 1) / ATT_T;
    size_t o0 = kv_tile(0, g, nkv, hd), bsk = (size_t)nkv * ATT_P / ATT_T * kv_tile_bytes(s->kvt, hd, 0),
           bsv = (size_t)nkv * ATT_P / ATT_T * kv_tile_bytes(s->kvt, hd, 1), o = kv_tile(b * ATT_P, g, nkv, hd);
    (void)ink;
    if (kv_quant(s->kvt)) {
        kvq_block_f32(s->kvt, T->kf, T->vf, (const uint8_t *)s->key_cache + seq_kvb(s, loff + o0, 0) + (size_t)b * bsk,
                      (const uint8_t *)s->value_cache + seq_kvb(s, loff + o0, 1) + (size_t)b * bsv, ntl, hd);
        return;
    }
    if (s->att & KV_DOT) {
        kv_block_dot(s->kvt, T->kf, T->vf, (const uint16_t *)((const char *)s->key_cache + seq_kvb(s, loff + o, 0)),
                     (const uint16_t *)((const char *)s->value_cache + seq_kvb(s, loff + o, 1)), ntl, hd);
        return;
    }
    kv_block_f32(s->kvt, T->kf, T->vf, (const uint16_t *)((const char *)s->key_cache + seq_kvb(s, loff + o, 0)),
                 (const uint16_t *)((const char *)s->value_cache + seq_kvb(s, loff + o, 1)), ntl, hd);
}

// ---------------------------------------------------------------------------------------------- the phases' items

// The pieces of one application, as the work items of the engine's phases (threads.h). Every item writes a buffer
// whose readers are in a later phase, and every output is computed by one thread with the same arithmetic as before
// (the serial reference), so the results do not depend on the thread count or the schedule. The number of phases is
// data-independent (the routing, the rows, the sequence's length do not change it: rq_begin needs it up front).

#define INK_P_MSG 0   // (passes 1-2) each row's four messages: mix(bank, loop_msg_query)
#define INK_P_AIN 1   // each row's attention inputs: mix([blocks, x], attn_res_query); (passes 1-2) the controls' norms
#define INK_P_CDN 2   // (passes 1-2) the three controls' down projections (rows of gate_rank)
#define INK_P_CGF 3   // (passes 1-2) their forget / gain projections (dim rows each, tanh'd here)
#define INK_P_CAP 4   // the three attention inputs: the control applied, then the norm
#define INK_P_PRJ 5   // q, k, v, rel, sink, gate (and the global layers' conv taps)
#define INK_P_CNV 6   // the K / V convs + clips + store per kv head; the Q / rel clips per q head
#define INK_P_TAB 7   // the relative-bias table per head
#define INK_P_ATT 8   // the attention per head (+ the output gate)
#define INK_P_WO  9   // W_o (+ the post-attention conv)
#define INK_P_GL1 10  // the glue: the block push or the residual, the FFN mix; (passes 1-2) its norms
#define INK_P_FDN 11  // (passes 1-2) the FFN control's down projection
#define INK_P_FGF 12  // (passes 1-2) its forget / gain
#define INK_P_GL2 13  // the FFN control applied, the FFN norm: the MoE op's inputs
#define INK_P_MOE 14  // the MoE FFN (moe_phases(spec) phases)
#define INK_P_FPO 15  // the post-FFN conv and the residual, then the test hook's dump
#define INK_NPH 16    // (> the number of phases this file adds per application)

static int ink_app_phases(const InkModel *ink, const LayerApp *ap) {
    // the phases of one application: AIN, CAP, PRJ, CNV, TAB, ATT, WO, GL1, GL2, FPO (10), plus the messages' and
    // the controls' 5 on the loop's passes 1-2. moe_phases(spec) for the FFN are added by the caller
    int msgs = ap->phys >= ink->loop_start && ap->phys < ink->loop_end && ap->pass >= 1;
    return 10 + (msgs ? 5 : 0);
}

static int ink_prj_plan(const InkLayer *L, const InkModel *ink, int glob, int nh, int hd, int kv_dim, int nkv,
                        const QuantizedTensor *w[8], int rows[8], int nblk[8]) {
    // the application's projection matrices in the reference's order (q, k, v, rel, sink, gate, and the global
    // layers' dynamic conv taps), their rows, and the 32-row blocks of each: the projection phase's items are
    // these blocks in that order (item count and index -> matrix / block with no list to size: any config)
    const QuantizedTensor *mw[8] = { &L->q, &L->k, &L->v, &L->rel, &L->sink_proj, &L->gate, &L->k_conv_proj,
                                     &L->v_conv_proj };
    int mr[8] = { nh * hd, kv_dim, kv_dim, nh * ink->d_rel, nh, nh * hd, 0, 0 };
    int nt = glob ? 8 : 6, n = 0;
    if (glob)
        mr[6] = mr[7] = nkv * ink->conv_k;
    for (int i = 0; i < nt; i++) {
        w[i] = mw[i];
        rows[i] = mr[i];
        nblk[i] = (mr[i] + 31) / 32;
        n += nblk[i];
    }
    return n;
}



static int ink_app(InkRow *R, int nrows, RqSeq *s, int a, RqSync *S, int k0, int tid, int nt, InkThr *T) {
    // one application's phases (k0 .. k0 + its count - 1)
    InkRow *r0 = &R[0];
    InkScratch *Sc = r0->S;
    const RqModel *m = r0->m;
    const InkModel *ink = r0->ink;
    const Config *p = r0->p;
    const LayerApp *ap = &m->app[a];
    int l = ap->phys, dim = p->dim, hd = p->head_dim, nh = p->n_heads, nkv = p->n_kv_heads, kv_dim = m->kv_dim;
    const InkLayer *L = &ink->layer[l];
    int glob = !ink->sliding[l], loopapp = l >= ink->loop_start && l < ink->loop_end;
    int msgs = loopapp && ap->pass >= 1, k = ink->conv_k, kv_mul = m->kv_mul, R2 = ink->gate_rank;
    size_t nhi = (size_t)nh * hd, kvd = (size_t)kv_dim;
    InkMoeOp *M = Sc->mop;
    int k_ = k0;
    double app_t0_ = ink_prof_on ? rq_now() : 0;
    InkApp app_ = { L, Sc->cht_of ? Sc->cht_of[a] : NULL, a, l, glob, loopapp,
                    glob ? ink->rel_ext : ink->window, ap->pass, msgs };
    const InkApp *APP = &app_;
    if (!APP->cht)
        return RQ_ERR_NOMEM;
    (void)kv_mul;
    double tt_ = ink_prof_on ? rq_now() : 0;
    if (ink_prof_on) ink_tprof[10] += tt_ - app_t0_; // (the application's prologue)
    // 1. the messages (passes 1-2): each row's four rows of mix(bank, loop_msg_query)
    if (msgs)
        PH_BEGIN(nrows, 1)
        for (int i = lo; i < hi; i++) {
            InkRow *r = &R[i];
            float *bank = Sc->bank + (size_t)i * (Sc->maxb + 1) * dim, *mixb = Sc->mixb + (size_t)i * 4 * dim;
            ink_mix(mixb, bank, Sc->nbank[i], L->msg_query, 4, dim, Sc->nbuf + (size_t)i * (Sc->maxb + 2) * dim,
                    T->sc);
        }
        PH_END_NOEPI
    // 2. the attention's inputs: mix([blocks, x], attn_res_query) into ins; (passes 1-2) the controls' normed inputs
    PH_BEGIN(nrows, 1)
    for (int i = lo; i < hi; i++) {
        InkRow *r = &R[i];
        float *x = Sc->x + (size_t)i * dim, *blk = Sc->blk + (size_t)i * Sc->maxb * dim, *ins = Sc->ins + (size_t)i * 3 * dim;
        int nq = glob ? 3 : 1, nb = Sc->nblk[i];
        if (l == 0) {
            memcpy(ins, x, (size_t)dim * sizeof(float));
            memcpy(ins + dim, x, (size_t)dim * sizeof(float));
            memcpy(ins + 2 * dim, x, (size_t)dim * sizeof(float));
        } else {
            float *nst = T->nst;
            memcpy(nst, blk, (size_t)nb * dim * sizeof(float));
            memcpy(nst + (size_t)nb * dim, x, (size_t)dim * sizeof(float));
            ink_mix(ins, nst, nb + 1, L->attn_res_query, nq, dim, Sc->nbuf + (size_t)i * (Sc->maxb + 2) * dim,
                    T->sc);
            if (nq == 1) {
                memcpy(ins + dim, ins, (size_t)dim * sizeof(float));
                memcpy(ins + 2 * dim, ins, (size_t)dim * sizeof(float));
            }
        }
        if (APP->msgs) // the controls' inputs: rms(x) and rms(m), 2 dim values each
            for (int q = 0; q < 3; q++) {
                float *g = Sc->crm + ((size_t)i * 4 + q) * 2 * dim;
                ink_rms_nw(g, ins + (size_t)q * dim, dim);
                ink_rms_nw(g + dim, Sc->mixb + (size_t)i * 4 * dim + (size_t)q * dim, dim);
            }
    }
    PH_END_NOEPI
    // 3. the controls' down projections (the rows of gate_rank)
    if (msgs)
        PH_BEGIN(nrows * 3, 1)
        for (int it = lo; it < hi; it++) {
            int i = it / 3, q = it % 3;
            float *g = Sc->cg + ((size_t)i * 4 + q) * R2;
            ink_wmatb(g, 0, &L->ctrl_down[q], Sc->crm + ((size_t)i * 4 + q) * 2 * dim, 0, 2 * dim, 1, 0, R2);
        }
        PH_END_NOEPI
    // 4. their forget / gain rows (dim rows each), tanh'd into ctl
    if (msgs)
        PH_BEGIN(nrows * 3 * 2 * ((dim + 63) / 64), 1)
        for (int it = lo; it < hi; it++) {
            int nb2 = (dim + 63) / 64;
            int i = it / (3 * 2 * nb2), q = it / (2 * nb2) % 3, pn = it / nb2 % 2, b = it % nb2;
            int i0 = b * 64, i1 = i0 + 64 < dim ? i0 + 64 : dim;
            float *o = Sc->ctl + ((size_t)i * 4 + q) * 2 * dim + (size_t)pn * dim;
            ink_wmatb(o, 0, pn ? &L->ctrl_gain[q] : &L->ctrl_forget[q], Sc->cg + ((size_t)i * 4 + q) * R2, 0, R2, 1, i0, i1);
            for (int j = i0; j < i1; j++)
                o[j] = tanhf(o[j]);
        }
        PH_END_NOEPI
    // 5. the control applied to each attention input, then its norm
    PH_BEGIN(nrows * 3, 1)
    for (int it = lo; it < hi; it++) {
        int i = it / 3, q = it % 3;
        float *ins = Sc->ins + (size_t)i * 3 * dim + (size_t)q * dim;
        InkRow *r = &R[i];
        if (APP->msgs) { // x - tanh(forget g) x + tanh(gain g) m
            const float *fg = Sc->ctl + ((size_t)i * 4 + q) * 2 * dim, *gn = fg + dim;
            const float *mm = Sc->mixb + (size_t)i * 4 * dim + (size_t)q * dim;
            for (int j = 0; j < dim; j++)
                ins[j] = ins[j] - fg[j] * ins[j] + gn[j] * mm[j];
        }
        // (a thread's own scratch: the three inputs of one row are items of the same phase)
        if (glob)
            ink_rms_w(T->f, ins, q == 0 ? L->q_inp_norm : q == 1 ? L->k_inp_norm : L->v_inp_norm, dim);
        else
            ink_rms_w(T->f, ins, L->attn_norm, dim);
        memcpy(ins, T->f, (size_t)dim * sizeof(float));
    }
    PH_END_NOEPI
    // 6. the projections: q, k, v, rel, sink, gate (and the global layers' conv taps), all rows per block
    {
        const QuantizedTensor *pw[8];
        int prows[8], pnb[8];
        int npt = ink_prj_plan(L, ink, glob, nh, hd, kv_dim, nkv, pw, prows, pnb);
        PH_BEGIN(npt, 1)
        for (int it = lo; it < hi; it++) {
            int dst = 0, b = it; // (the item's matrix and its block: the plan's order)
            while (b >= pnb[dst]) b -= pnb[dst++];
            int i0 = b * 32, i1 = i0 + 32 < prows[dst] ? i0 + 32 : prows[dst];
            float *x = Sc->ins + (size_t)((dst == 1 || dst == 6) ? 1 : (dst == 2 || dst == 7) ? 2 : 0) * dim;
            float *out;
            size_t ld;
            switch (dst) {
            case 0: out = Sc->q; ld = nhi; break;
            case 1: out = Sc->kk; ld = kvd; break;
            case 2: out = Sc->vv; ld = kvd; break;
            case 3: out = Sc->rel; ld = (size_t)nh * ink->d_rel; break;
            case 4: out = Sc->sink; ld = (size_t)nh; break;
            case 5: out = Sc->gate; ld = nhi; break;
            default: out = Sc->dyn + (dst == 7 ? (size_t)nkv * k : 0); ld = (size_t)2 * nkv * k; break;
            }
            if (!(ink_skip & 2)) ink_matb(out, (int)ld, pw[dst], x, 3 * dim, m, T, dim, nrows, i0, i1);
        }
        PH_END_NOEPI
    }
    if (ink_prof_on) { ink_tprof[0] += rq_now() - tt_; tt_ = rq_now(); }
    // 7. the K / V convs, their clips and the stores (per kv head, the rows in order); the Q / rel clips (per q head)
    PH_BEGIN(nkv + nh, 1)
    for (int it = lo; it < hi; it++) {
        if (ink_skip & 4) continue;
        if (it < nkv) {
            int g = it;
            for (int i = 0; i < nrows; i++) {
                InkRow *r = &R[i];
                float *kk = Sc->kk + (size_t)i * kv_dim, *vv = Sc->vv + (size_t)i * kv_dim;
                float *h_k = APP->cht + (size_t)Sc->convoff[0] * (k - 1) + (size_t)g * hd;
                float *h_v = APP->cht + (size_t)Sc->convoff[1] * (k - 1) + (size_t)g * hd;
                float *dyn = Sc->dyn + (size_t)i * 2 * nkv * k;
                if (glob) {
                    // (the taps are indexed by the channel: the head's group is g either way)
                    ink_conv_part(kk, kk, L->k_conv + (size_t)g * hd * k, dyn, g * hd, hd, kv_dim, nkv, h_k, k, T->win);
                    ink_conv_part(vv, vv, L->v_conv + (size_t)g * hd * k, dyn + (size_t)nkv * k, g * hd, hd, kv_dim, nkv,
                                  h_v, k, T->win);
                } else {
                    ink_conv_part(kk, kk, L->k_conv + (size_t)g * hd * k, NULL, g * hd, hd, kv_dim, nkv, h_k, k, T->win);
                    ink_conv_part(vv, vv, L->v_conv + (size_t)g * hd * k, NULL, g * hd, hd, kv_dim, nkv, h_v, k, T->win);
                }
                ink_l2clip(kk + (size_t)g * hd, hd, ink->qk_clip);
                float *v = vv + (size_t)g * hd;
                memcpy(T->win, v, (size_t)hd * sizeof(float));
                ink_rms_nw(v, T->win, hd);
                // the store: this application's slot of the sequence's cache
                uint64_t loff = (uint64_t)APP->a * (uint64_t)s->kv_len * kv_dim;
                char *kl = (char *)s->key_cache + seq_kvb(s, loff, 0), *vl = (char *)s->value_cache + seq_kvb(s, loff, 1);
                kv_store(s->att, kl, vl, r->pos, g, nkv, hd, kk + (size_t)g * hd, vv + (size_t)g * hd);
            }
        } else {
            int h = it - nkv;
            for (int i = 0; i < nrows; i++) {
                InkRow *r = &R[i];
                float *qh = Sc->q + (size_t)i * nhi + (size_t)h * hd;
                float *rh = Sc->rel + (size_t)i * nh * ink->d_rel + (size_t)h * ink->d_rel;
                for (int j = 0; j < hd; j++)
                    qh[j] = qh[j] * L->q_clip[(size_t)h * hd + j];
                ink_l2clip(qh, hd, ink->qk_clip);
                for (int j = 0; j < ink->d_rel; j++)
                    rh[j] = rh[j] * L->rel_clip[(size_t)h * ink->d_rel + j];
                ink_l2clip(rh, ink->d_rel, ink->rel_clip);
                if (glob) { // tau, after the clips
                    float t = (float)(r->pos + 1) / (float)ink->log_floor;
                    float tau = 1.0f + ink->log_alpha * logf(t > 1.0f ? t : 1.0f);
                    for (int j = 0; j < hd; j++)
                        qh[j] = qh[j] * tau;
                    for (int j = 0; j < ink->d_rel; j++)
                        rh[j] = rh[j] * tau;
                }
            }
        }
    }
    PH_END_NOEPI
    // 8. the relative-bias table: tab[h][d] = R_h . attn_rel_bias[d] for 0 <= d < ext (0 beyond, and for d < 0)
    PH_BEGIN(nrows * nh, 1)
    for (int it = lo; it < hi; it++) {
        if (ink_skip & 4) continue;
        int i = it / nh, h = it % nh;
        InkRow *r = &R[i];
        const float *rel = Sc->rel + (size_t)i * nh * ink->d_rel + (size_t)h * ink->d_rel;
        float *tab = Sc->tab + ((size_t)i * nh + h) * Sc->extmax;
        for (int d = 0; d < APP->ext; d++)
            tab[d] = ink_dot(rel, L->rel_bias + (size_t)d * ink->d_rel, ink->d_rel);
    }
    PH_END_NOEPI
    // 9. the attention per head: the visible positions' scores + bias + sink, the softmax, the V sum, the output gate
    PH_BEGIN(nrows * nh, 1)
    for (int it = lo; it < hi; it++) {
        if (ink_skip & 4) continue;
        int i = it / nh, h = it % nh;
        InkRow *r = &R[i];
        int g = h / kv_mul, pos = r->pos, ext = APP->ext;
        float *qh = Sc->q + (size_t)i * nhi + (size_t)h * hd, *oh = Sc->ao + (size_t)i * nhi + (size_t)h * hd;
        float *sc = T->sc, *tab = Sc->tab + ((size_t)i * nh + h) * Sc->extmax;
        // a q8 / q4 cache holds K' = H D k and V' = H D v (forward.c's "8-bit / 4-bit KV cache"): the scores take
        // q' (att_q_rot's), and the output o' comes back as o after the V sum (att_o_unrot's)
        int rot = kv_quant(s->kvt);
        float qr[rot ? hd : 1];
        if (rot) {
            memcpy(qr, qh, (size_t)hd * sizeof(float));
            kvq_rot(qr, hd, 0);
            kvq_scale_by(qr, hd);
            qh = qr;
        }
        uint64_t loff = (uint64_t)APP->a * (uint64_t)s->kv_len * kv_dim;
        int nbk = (pos + 1 + ATT_P - 1) / ATT_P;
        int t0 = glob ? 0 : (pos + 1 > ink->window ? pos + 1 - ink->window : 0);
        int wide = s->kvt == KV_F32;
        float *base_k = (float *)s->key_cache + loff, *base_v = (float *)s->value_cache + loff;
        int nb = 0;
        for (int b = 0; b < nbk; b++) {
            int lo2 = b * ATT_P > t0 ? b * ATT_P : t0, hi2 = (b + 1) * ATT_P < pos + 1 ? (b + 1) * ATT_P : pos + 1;
            if (hi2 <= lo2)
                continue;
            const float *kf;
            if (wide) {
                kf = base_k + kv_tile(b * ATT_P, g, nkv, hd);
            } else {
                ink_kv_block(s, hd, nkv, ink, T, loff, g, b, hi2 - b * ATT_P);
                kf = T->kf;
            }
            for (int t = lo2; t < hi2; t++, nb++) {
                const float *kbp = kf + (size_t)(t % ATT_P / ATT_T) * ATT_T * hd;
                float s0 = 0;
                for (int i0 = 0; i0 < hd; i0 += ATT_DC) {
                    float cc = 0;
                    for (int i2 = i0; i2 < i0 + ATT_DC && i2 < hd; i2++)
                        cc = ATT_FMA(qh[i2], kbp[(size_t)i2 * ATT_T + (t % ATT_T)], cc);
                    s0 = i0 > 0 ? s0 + cc : cc;
                }
                s0 = s0 * m->att_scale;
                int dd = pos - t;
                if (dd >= 0 && dd < ext)
                    s0 = s0 + tab[dd];
                sc[nb] = s0;
            }
        }
        int nvis = nb;
        float mx = Sc->sink[i * nh + h];
        for (int i2 = 0; i2 < nvis; i2++)
            if (sc[i2] > mx)
                mx = sc[i2];
        float den = exp_att(Sc->sink[i * nh + h] - mx); // the sink: in the denominator only
        for (int i2 = 0; i2 < nvis; i2++) {
            float e = exp_att(sc[i2] - mx);
            sc[i2] = e;
            den = den + e;
        }
        float inv = 1.0f / den;
        for (int i2 = 0; i2 < hd; i2++)
            oh[i2] = 0;
        int ii = 0;
        for (int b = 0; b < nbk; b++) {
            int lo2 = b * ATT_P > t0 ? b * ATT_P : t0, hi2 = (b + 1) * ATT_P < pos + 1 ? (b + 1) * ATT_P : pos + 1;
            if (hi2 <= lo2)
                continue;
            const float *vf;
            if (wide) {
                vf = base_v + kv_tile(b * ATT_P, g, nkv, hd);
            } else {
                ink_kv_block(s, hd, nkv, ink, T, loff, g, b, hi2 - b * ATT_P);
                vf = T->vf;
            }
            for (int t = lo2; t < hi2; t++, ii++) {
                const float *vr = vf + (size_t)(t - b * ATT_P) * hd;
                float e = sc[ii];
                for (int i2 = 0; i2 < hd; i2++)
                    oh[i2] = oh[i2] + e * vr[i2];
            }
        }
        if (rot) {
            kvq_rot(oh, hd, 1);
            kvq_scale_by(oh, hd);
        }
        // the output gate (own matrix, sigmoid)
        const float *gt = Sc->gate + (size_t)i * nhi + (size_t)h * hd;
        for (int i2 = 0; i2 < hd; i2++)
            oh[i2] = oh[i2] * inv * ink_sigmoid(gt[i2]);
    }
    PH_END_NOEPI
    // 10. W_o, then the post-attention conv (all the rows of the attention must be in: its history advances per row)
    {
        int nblk = (dim + 31) / 32;
        PH_BEGIN(nblk, 1)
        for (int it = lo; it < hi; it++) {
            int i0 = it * 32, i1 = i0 + 32 < dim ? i0 + 32 : dim;
            if (!(ink_skip & 4)) ink_matb(Sc->t1, dim, &L->o, Sc->ao, (int)nhi, m, T, (int)nhi, nrows, i0, i1);
        }
        PH_EPILOGUE
        for (int i = 0; i < nrows; i++) {
            InkRow *r = &R[i];
            float *h_a = APP->cht + (size_t)Sc->convoff[2] * (k - 1);
            ink_conv_part(Sc->attp + (size_t)i * dim, Sc->t1 + (size_t)i * dim, L->post_conv, NULL, 0, dim, dim, 1, h_a, k,
                          Sc->postwin);
        }
        PH_END
    }
    if (ink_prof_on) { ink_tprof[1] += rq_now() - tt_; tt_ = rq_now(); }
    // 11. the glue: the block push or the residual, the FFN mix; (passes 1-2) the FFN control's normed inputs
    PH_BEGIN(nrows, 1)
    for (int i = lo; i < hi; i++) {
        if (ink_skip & 8) continue;
        InkRow *r = &R[i];
        float *x = Sc->x + (size_t)i * dim, *blk = Sc->blk + (size_t)i * Sc->maxb * dim;
        float *attp = Sc->attp + (size_t)i * dim;
        const float *res;
        int nb = Sc->nblk[i];
        if (l % ink->blk_size == 0) {
            memcpy(blk + (size_t)nb * dim, x, (size_t)dim * sizeof(float));
            Sc->nblk[i] = ++nb;
            res = attp;
        } else {
            float *h = Sc->hx + (size_t)i * dim;
            for (int j = 0; j < dim; j++)
                h[j] = x[j] + attp[j];
            res = h;
        }
        float *nst = T->nst;
        memcpy(nst, blk, (size_t)nb * dim * sizeof(float));
        memcpy(nst + (size_t)nb * dim, res, (size_t)dim * sizeof(float));
        ink_mix(Sc->t2 + (size_t)i * dim, nst, nb + 1, L->ffn_res_query, 1, dim, Sc->nbuf + (size_t)i * (Sc->maxb + 2) * dim,
                T->sc);
        memcpy(M->res + (size_t)i * dim, res, (size_t)dim * sizeof(float));
        if (APP->pass >= 1 && loopapp) {
            float *g = Sc->crm + ((size_t)i * 4 + 3) * 2 * dim;
            ink_rms_nw(g, Sc->t2 + (size_t)i * dim, dim);
            ink_rms_nw(g + dim, Sc->mixb + (size_t)i * 4 * dim + (size_t)3 * dim, dim);
        }
    }
    PH_END_NOEPI
    // 12. the FFN control's down projection, then its forget / gain
    if (msgs)
        PH_BEGIN(nrows, 1)
        for (int it = lo; it < hi; it++) {
            int i = it;
            ink_wmatb(Sc->cg + ((size_t)i * 4 + 3) * R2, 0, &L->ctrl_down[3], Sc->crm + ((size_t)i * 4 + 3) * 2 * dim, 0,
                      2 * dim, 1, 0, R2);
        }
        PH_END_NOEPI
    if (msgs)
        PH_BEGIN(nrows * 2 * ((dim + 63) / 64), 1)
        for (int it = lo; it < hi; it++) {
            int nb2 = (dim + 63) / 64;
            int i = it / (2 * nb2), pn = it / nb2 % 2, b = it % nb2;
            int i0 = b * 64, i1 = i0 + 64 < dim ? i0 + 64 : dim;
            float *o = Sc->ctl + ((size_t)i * 4 + 3) * 2 * dim + (size_t)pn * dim;
            ink_wmatb(o, 0, pn ? &L->ctrl_gain[3] : &L->ctrl_forget[3], Sc->cg + ((size_t)i * 4 + 3) * R2, 0, R2, 1, i0, i1);
            for (int j = i0; j < i1; j++)
                o[j] = tanhf(o[j]);
        }
        PH_END_NOEPI
    // 13. the FFN control applied, the FFN norm: the MoE op's inputs (and the residual it is added to)
    PH_BEGIN(nrows, 1)
    for (int it = lo; it < hi; it++) {
        int i = it;
        float *t2 = Sc->t2 + (size_t)i * dim;
        if (APP->msgs) {
            const float *fg = Sc->ctl + ((size_t)i * 4 + 3) * 2 * dim, *gn = fg + dim;
            const float *mm = Sc->mixb + (size_t)i * 4 * dim + (size_t)3 * dim;
            for (int j = 0; j < dim; j++)
                t2[j] = t2[j] - fg[j] * t2[j] + gn[j] * mm[j];
        }
        ink_rms_w(Sc->t1 + (size_t)i * dim, t2, L->ffn_norm, dim);
        memcpy(M->ffi + (size_t)i * dim, Sc->t1 + (size_t)i * dim, (size_t)dim * sizeof(float));
    }
    PH_END_NOEPI
    if (ink_prof_on) { ink_tprof[2] += rq_now() - tt_; tt_ = rq_now(); }
    // 14. the FFN of every row at once (the shared FFN_MOE op, src/moe.h, on this job's phases)
    {
        int e2 = ink_moe_run(M, R[0].c, a, nrows, dim, S, &k_, tid, nt, (ink_skip & 1) != 0);
        if (e2 != RQ_OK)
            return e2;
    }
    if (ink_prof_on) { ink_tprof[3] += rq_now() - tt_; tt_ = rq_now(); }
    // 15. the post-FFN conv and the residual, in row order (its history advances per row), then the test hook
    PH_BEGIN(1, 1)
    for (int it = lo; it < hi; it++) {
        (void)it;
        for (int i = 0; i < nrows; i++) {
            InkRow *r = &R[i];
            float *h_f = APP->cht + (size_t)Sc->convoff[3] * (k - 1);
            if (!(ink_skip & 16))
            ink_conv_part(Sc->t2 + (size_t)i * dim, M->mo + (size_t)i * dim, L->ffn_post_conv, NULL, 0, dim, dim, 1, h_f, k,
                          Sc->postwin);
            for (int j = 0; j < dim; j++)
                Sc->x[(size_t)i * dim + j] = M->res[(size_t)i * dim + j] + Sc->t2[(size_t)i * dim + j];
        }
        if (Sc->dump_fp && a < Sc->dump_n) {
            if (!Sc->dump_fp[a]) {
                char path[4096];
                snprintf(path, sizeof(path), "%s.app%02d", Sc->dump_prefix, a);
                Sc->dump_fp[a] = fopen(path, "wb");
            }
            if (Sc->dump_fp[a]) {
                fwrite(Sc->x, sizeof(float), (size_t)nrows * dim, Sc->dump_fp[a]);
                fflush(Sc->dump_fp[a]);
            }
        }
    }
    PH_END_NOEPI
    if (ink_prof_on) {
        ink_tprof[4] += rq_now() - tt_; // (the post-FFN conv)
        ink_tprof[9] += rq_now() - app_t0_; // (the application's whole span)
        ink_tprof[11] += rq_now() - tt_;    // (after the FPO's timing: the app's tail)
    }
    return RQ_OK;
}

// ---------------------------------------------------------------------------------------------------- the pass

static int ink_phases(const RqModel *m, int n, int want_logits, int last) {
    // the phases of a pass over n rows (data-independent: rq_begin needs it up front)
    const InkModel *ink = m->ink;
    MoeSpec sp = moe_spec_inkling(ink, m->app[0].phys, m->config.dim);
    int moe = moe_phases(&sp), ph = 2 + (ink->loop_passes > 1 ? 2 * ink->loop_passes - 1 : 2);
    // (the embedding, the loop start's copy, a phase per later pass, one after each pass but the last, the output)
    for (int a = 0; a < m->n_apps; a++)
        ph += ink_app_phases(ink, &m->app[a]) + moe;
    if (want_logits)
        ph += (last ? 1 : n) * ((ink->vocab_unpadded + 31) / 32);
    return ph;
}

static int ink_phase_capacity(RqCtx *c) {
    // the most phases one Inkling job can take: the largest pass's (ink_phases), with room for the classifier's blocks
    const RqModel *m = c->m;
    int n = c->nb_max > 1 ? c->nb_max : 1;
    int ph = ink_phases(m, n, 1, 0) + (m->ink->vocab_unpadded + 31) / 32;
    return ph + 8;
}

int rq_ink_moe_ok(const RqModel *m, int l) {
    // 1 if layer l's FFN is an MoE the shared op takes (moe_spec_ok: dim / ffn multiples of 16 and GS, the expert
    // counts, the matrices' row and column units). model.c calls this at load: the loader accepts the config, so the
    // refusal belongs there, not in the first pass
    MoeSpec sp = moe_spec_inkling(m->ink, l, m->config.dim);
    return moe_spec_ok(&sp);
}

size_t rq_ink_ctx_bytes(const RqModel *m, int nb, int cap, int nt) {
    // The Inkling context's own buffers for nb rows and cap positions on nt threads: ink_scratch, one InkThr per
    // thread, the per-application MoE op (ink_moe_op_alloc + moe_work_alloc) and the pass's rows and phase arrays.
    // model.c's memory estimate adds this to ctx_mem's shared buffers (the context allocates both; rq_ctx_new keeps
    // the batch buffers it makes for every family). Each term is the corresponding allocation's, rounded up where a
    // count is divided - an estimate, not an accounting: no config's allocation is smaller than this
    const InkModel *ink = m->ink;
    const Config *p = &m->config;
    if (!ink) return 0;
    int dim = p->dim, hd = p->head_dim, nh = p->n_heads, nkv = p->n_kv_heads, convk = ink->conv_k;
    int maxb = p->n_layers / ink->blk_size + 2;
    int extmax = ink->rel_ext > ink->window ? ink->rel_ext : ink->window;
    size_t n = nb > 0 ? (size_t)nb : 1, d = (size_t)dim, nhi = (size_t)nh * hd, kvd = (size_t)m->kv_dim;
    size_t convch = 2 * kvd + 2 * d;
    int lmax = dim > nh * hd ? dim : nh * hd;
    if (lmax < 2 * ink->exp_ffn) lmax = 2 * ink->exp_ffn;
    if (lmax < ink->n_experts + 72) lmax = ink->n_experts + 72;
    if (lmax < ink->gate_rank) lmax = ink->gate_rank;
    if (lmax < p->vocab_size) lmax = p->vocab_size;
    if (lmax < 4) lmax = 4;
    int kmax = 2 * dim > nh * hd ? 2 * dim : nh * hd;
    if (nt < 1) nt = 1;
    // the scratch's floats and ints (ink_scratch's list, row-major in n rows)
    size_t fl = n * d * 7;                                  // x, x0, prev, t1, t2, attp, hx
    fl += n * (size_t)maxb * d * 2;                        // blk, b0
    fl += n * (size_t)(maxb + 1) * d;                      // bank
    fl += n * (size_t)(maxb + 2) * d;                      // nbuf
    fl += n * (nhi * 3 + kvd * 2 + (size_t)nh * ink->d_rel + (size_t)nh); // q, gate, ao; kk, vv; rel; sink
    fl += n * (3 + 4 + 8 + 8) * d;                         // ins, mixb, crm, ctl
    fl += n * 4 * (size_t)ink->gate_rank;                  // cg
    fl += n * 2 * (size_t)nkv * convk;                     // dyn
    fl += n * (size_t)nh * extmax + 16;                    // tab
    fl += (size_t)convk * d;                               // postwin
    size_t in = n * 3;                                     // nblk, nbank, pblk
    size_t b = fl * sizeof(float) + in * sizeof(int) + sizeof(InkScratch) + (size_t)nt * sizeof(InkThr);
    // one thread's private buffers (ink_thr_alloc)
    size_t tb = (size_t)lmax;                              // act.q.q
    tb += ((size_t)lmax / GS + 2) * (3 * sizeof(float) + sizeof(int32_t)); // act.s, act.xf, act.corr
    tb += ((size_t)lmax / 16 + 2) * sizeof(int32_t);       // act.c16
    tb += 2 * (size_t)kmax * sizeof(float);                // f, T->f
    tb += 2 * ((size_t)ATT_P * hd + 16) * sizeof(float);   // kf, vf
    tb += (size_t)convk * convch * sizeof(float);          // win
    tb += (size_t)(maxb + 2) * d * sizeof(float);          // nst
    tb += ((size_t)(cap > maxb + 1 ? cap : maxb + 1) + 16) * sizeof(float); // sc
    tb += 96 * sizeof(float);                              // g
    b += (size_t)nt * tb;
    // the MoE op: its rows, the quantized FFN inputs, the op's own buffers and one spec per application
    MoeSpec sp = moe_spec_inkling(ink, m->app[0].phys, dim);
    b += sizeof(InkMoeOp) + n * d * (3 * sizeof(float) + 1) + ((size_t)n * d / GS + 2) * (2 * sizeof(float) + 2 * sizeof(int32_t)) +
         ((size_t)n * d / 16 + 2) * sizeof(int32_t) + moe_work_bytes(&sp, (int)n);
    b += ((size_t)m->n_apps + 1) * sizeof(MoeSpec);
    // the phase arrays: the pass's (ink_phases' count) and the MoE op's, one 64-byte RqPhase each
    size_t ph = (size_t)ink_phases(m, (int)n, 1, 0) + (size_t)(ink->vocab_unpadded + 31) / 32 + 8;
    b += (ph + (size_t)moe_phases(&sp)) * (sizeof(RqPhase) + (size_t)nt * sizeof(uint64_t) + 3 * sizeof(int));
    b += n * sizeof(InkRow); // (the pass's rows)
    return b;
}

static int ink_prepare(RqCtx *c, RqSeq *s, int n, int want_logits, int last) {
    // the pass's scratch, the MoE op and the rows (serial, before the job: the phase items only read them)
    const RqModel *m = c->m;
    const InkModel *ink = m->ink;
    int dim = m->config.dim;
    ink_kern_init(); // (the kernels' A/B switch, read by every thread)
    {
        const char *pf = getenv("GWENEDEG_INK_PROF"); // (the profile hook: off unless asked for)
        ink_prof_on = pf && *pf;
        const char *sk = getenv("GWENEDEG_TEST_INK_ABL"); // (the ablation hook: unset in production)
        ink_skip = sk && *sk ? atoi(sk) : 0;
    }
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
    InkMoeOp *M = ink_moe_op_alloc(S->mop, c, n, dim);
    if (!M)
        return RQ_ERR_NOMEM;
    S->mop = M;
    // each application's conv history (allocated here: the phase items only read the pointer)
    if (!S->cht_of) {
        S->cht_of = calloc((size_t)m->n_apps + 1, sizeof(float *));
        if (!S->cht_of)
            return RQ_ERR_NOMEM;
    }
    for (int a = 0; a < m->n_apps; a++)
        if (!(S->cht_of[a] = ink_conv_state(s, S, a)))
            return RQ_ERR_NOMEM;
    if (s->len == 0 && s->ink_conv)
        memset(s->ink_conv, 0, s->ink_conv_n * sizeof(float));
    for (int i = 0; i < n; i++) {
        InkRow *r = &((InkRow *)c->ink_rows)[i]; // (not &c->ink_rows[i]: a void *'s element is one byte)
        r->c = c;
        r->m = m;
        r->ink = ink;
        r->p = &m->config;
        r->S = S;
        r->s = s;
        r->pos = s->len + i;
    }
    // each application's spec (its router and bias pointers) and the op's buffers: serially, before the job
    if (M->nspecs < m->n_apps) {
        free(M->specs);
        M->specs = calloc((size_t)m->n_apps + 1, sizeof(MoeSpec));
        M->nspecs = M->specs ? m->n_apps : 0;
        if (!M->specs)
            return RQ_ERR_NOMEM;
        for (int a = 0; a < m->n_apps; a++)
            M->specs[a] = moe_spec_inkling(ink, m->app[a].phys, dim);
    }
    for (int a = 0; a < m->n_apps; a++)
        if (!moe_spec_ok(&M->specs[a]))
            return RQ_ERR_STATE;
    M->spec = M->specs[0];
    if (!M->wk.nb || M->wk.nb < n || M->wk.K != M->spec.n_used || M->wk.E != M->spec.n_experts ||
        M->wk.ffn != M->spec.ffn) {
        moe_work_free(&M->wk);
        if (!moe_work_alloc(&M->wk, &M->spec, n))
            return RQ_ERR_NOMEM;
    }
    M->wk.nb = n;
    return RQ_OK;
}

static int ink_pass(RqCtx *c, RqSeq *s, const int *tokens, int n, float *logits, float *hidden, int last, int tid, int nt) {
    // the whole schedule over n new positions of s (s->len = the first position); logits: n x vocab (the last row's only
    // if `last`) and hidden: n x dim if asked. One phase per stage (the engine's threads.h), every output computed by
    // one thread in the reference's arithmetic: the rows' bits do not depend on n, the thread count or the schedule.
    const RqModel *m = c->m;
    const InkModel *ink = m->ink;
    const Config *p = &m->config;
    int dim = p->dim;
    if (!ink || n < 1)
        return RQ_ERR_ARG;
    InkScratch *Sc = c->ink;
    InkRow *R = c->ink_rows;
    if (!Sc || !R || Sc->nrows < n)
        return RQ_ERR_STATE;
    RqSync *S = &c->sync;
    int pos0 = s->len, k_ = 0;
    InkThr *T = Sc->thr + (tid < Sc->nthr ? tid : 0);
    {
        const char *dp = getenv("GWENEDEG_INK_DUMP");
        if (dp && *dp && tid == 0 && (!Sc->dump_prefix || strcmp(Sc->dump_prefix, dp) != 0)) {
            if (Sc->dump_fp)
                for (int i = 0; i < Sc->dump_n; i++)
                    if (Sc->dump_fp[i]) fclose(Sc->dump_fp[i]);
            free(Sc->dump_fp);
            free(Sc->dump_prefix);
            Sc->dump_fp = calloc((size_t)m->n_apps + 1, sizeof(FILE *));
            Sc->dump_prefix = strdup(dp);
            Sc->dump_n = m->n_apps + 1;
            if (!Sc->dump_fp || !Sc->dump_prefix) {
                free(Sc->dump_fp);
                free(Sc->dump_prefix);
                Sc->dump_fp = NULL;
                Sc->dump_prefix = NULL;
                Sc->dump_n = 0;
            }
        }
    }
    double pp_ = ink_prof_on ? rq_now() : 0;
    // the embedding rows (the tests' hook may dump from the first application on)
    PH_BEGIN(n, 1)
    for (int i = lo; i < hi; i++) {
        ink_dq_row(ink->embd.type, ink->embd.b + (size_t)tokens[i] * ink_row_bytes(ink->embd.type, dim), dim, T->f);
        ink_rms_w(Sc->x + (size_t)i * dim, T->f, ink->tok_norm, dim); // (the token's row: not embed_row, whose int8 /
        // K-quant paths do not take BF16 / the i-quant block formats Inkling's embedding has)
        Sc->nblk[i] = 0;
        Sc->nbank[i] = 0;
    }
    PH_END_NOEPI
    if (ink_prof_on) { ink_tprof[5] += rq_now() - pp_; pp_ = rq_now(); }
    int ls = ink->loop_start, le = ink->loop_end, np = ink->loop_passes, na = m->n_apps, e = RQ_OK, a = 0;
    for (; a < na && m->app[a].phys < ls; a++)
        if ((e = ink_app(R, n, s, a, S, k_, tid, nt, T)) != RQ_OK) return e;
    else
        k_ += ink_app_phases(ink, &m->app[a]) + moe_phases(&((InkMoeOp *)Sc->mop)->specs[0]);
    // the loop start's input and blocks (one item, its epilogue: the next phase's items read them)
    PH_BEGIN(1, 1)
    (void)lo;
    PH_EPILOGUE
    for (int i = 0; i < n; i++) {
        memcpy(Sc->x0 + (size_t)i * dim, Sc->x + (size_t)i * dim, (size_t)dim * sizeof(float));
        memcpy(Sc->b0 + (size_t)i * Sc->maxb * dim, Sc->blk + (size_t)i * Sc->maxb * dim,
               (size_t)Sc->maxb * dim * sizeof(float));
        Sc->pblk[i] = Sc->nblk[i];
    }
    Sc->nb0 = n ? Sc->nblk[0] : 0;
    if (Sc->dump_fp) // (a new pass: the dumps restart)
        for (int i = 0; i < Sc->dump_n; i++) {
            if (Sc->dump_fp[i]) fclose(Sc->dump_fp[i]);
            Sc->dump_fp[i] = NULL;
        }
    PH_END
    for (int pass = 0; pass < np; pass++) {
        if (pass > 0) {
            PH_BEGIN(1, 1)
            (void)lo;
            PH_EPILOGUE
            for (int i = 0; i < n; i++) {
                // the bank: the previous pass's blocks minus its first one, then the previous pass's output
                int cnt = 0;
                for (int b = Sc->nb0 + 1; b < Sc->pblk[i] && cnt < Sc->maxb; b++, cnt++)
                    memcpy(Sc->bank + ((size_t)i * (Sc->maxb + 1) + cnt) * dim, Sc->blk + ((size_t)i * Sc->maxb + b) * dim,
                           (size_t)dim * sizeof(float));
                memcpy(Sc->bank + ((size_t)i * (Sc->maxb + 1) + cnt) * dim, Sc->prev + (size_t)i * dim, (size_t)dim * sizeof(float));
                Sc->nbank[i] = cnt + 1;
                memcpy(Sc->x + (size_t)i * dim, Sc->x0 + (size_t)i * dim, (size_t)dim * sizeof(float));
                memcpy(Sc->blk + (size_t)i * Sc->maxb * dim, Sc->b0 + (size_t)i * Sc->maxb * dim,
                       (size_t)Sc->maxb * dim * sizeof(float));
                Sc->nblk[i] = Sc->nb0;
            }
            PH_END
        }
        for (int l = ls; l < le; l++, a++) {
            if ((e = ink_app(R, n, s, a, S, k_, tid, nt, T)) != RQ_OK) return e;
            k_ += ink_app_phases(ink, &m->app[a]) + moe_phases(&((InkMoeOp *)Sc->mop)->specs[0]);
        }
        if (pass + 1 < np) { // (the pass's output and blocks: the next pass's bank)
            PH_BEGIN(1, 1)
            (void)lo;
            PH_EPILOGUE
            for (int i = 0; i < n; i++) {
                memcpy(Sc->prev + (size_t)i * dim, Sc->x + (size_t)i * dim, (size_t)dim * sizeof(float));
                Sc->pblk[i] = Sc->nblk[i];
            }
            PH_END
        }
    }
    for (; a < na; a++) {
        if ((e = ink_app(R, n, s, a, S, k_, tid, nt, T)) != RQ_OK) return e;
        k_ += ink_app_phases(ink, &m->app[a]) + moe_phases(&((InkMoeOp *)Sc->mop)->specs[0]);
    }
    if (ink_prof_on) { ink_tprof[6] += rq_now() - pp_; pp_ = rq_now(); }
    // the output: mix([blocks, x], output_res_query), RMSNorm(output_norm), the classifier
    PH_BEGIN(n, 1)
    for (int i = lo; i < hi && !(ink_skip & 32); i++) {
        int nb = Sc->nblk[i];
        float *nst = T->nst;
        memcpy(nst, Sc->blk + (size_t)i * Sc->maxb * dim, (size_t)nb * dim * sizeof(float));
        memcpy(nst + (size_t)nb * dim, Sc->x + (size_t)i * dim, (size_t)dim * sizeof(float));
        ink_mix(Sc->t2 + (size_t)i * dim, nst, nb + 1, ink->out_res_query, 1, dim,
                Sc->nbuf + (size_t)i * (Sc->maxb + 2) * dim, T->sc);
        ink_rms_w(Sc->t1 + (size_t)i * dim, Sc->t2 + (size_t)i * dim, ink->out_norm, dim);
        memcpy(Sc->x + (size_t)i * dim, Sc->t1 + (size_t)i * dim, (size_t)dim * sizeof(float));
        if (hidden)
            memcpy(hidden + (size_t)i * dim, Sc->t1 + (size_t)i * dim, (size_t)dim * sizeof(float));
    }
    PH_END_NOEPI
    if (logits) { // the classifier's blocks over the rows that want logits
        int nblk = (ink->vocab_unpadded + 31) / 32, nrow = last ? 1 : n;
        PH_BEGIN(nrow * nblk, 1)
        for (int it = lo; it < hi && !(ink_skip & 32); it++) {
            int i = last ? n - 1 : it / nblk, b = it % nblk;
            int i0 = b * 32, i1 = i0 + 32 < ink->vocab_unpadded ? i0 + 32 : ink->vocab_unpadded;
            float *lg = logits + (size_t)(last ? 0 : i) * p->vocab_size;
            ink_mat(T->g, i0, &ink->head, Sc->x + (size_t)i * dim, NULL, T, dim, i0, i1);
            for (int j = i0; j < i1; j++) { // (not T->f: that is the GEMV's own row scratch)
                float z = T->g[j - i0];
                lg[j] = ink->softcap * tanhf(z / ink->softcap);
            }
        }
        PH_EPILOGUE
        for (int i2 = 0; i2 < nrow; i2++) { // the padded rows past the unpadded vocabulary
            float *lg = logits + (size_t)(last ? 0 : (last ? n - 1 : i2)) * p->vocab_size;
            for (int j = ink->vocab_unpadded; j < p->vocab_size; j++)
                lg[j] = -INFINITY;
        }
        PH_END
    }
    if (ink_prof_on) ink_tprof[7] += rq_now() - pp_; // (the output + the classifier)
    if (tid == 0 && ink_prof_on) {
        const char *nm[8] = { "ains+prj", "cnv..wo", "glue", "moe", "fpost", "embed", "passlv", "out+cls" };
        double tot = 0, nt_ = nt > 0 ? nt : 1; // (the job's thread count was a constant here: the dev box's 14)
        fprintf(stderr, "ink_prof/%d: ", nt);
        for (int i = 0; i < 8; i++) {
            fprintf(stderr, "%s %.0f  ", nm[i], ink_tprof[i] * 1e3 / nt_);
            tot += ink_tprof[i];
        }
        fprintf(stderr, "| apptot %.0f pro %.0f tail %.0f total %.0f ms\n", ink_tprof[9] * 1e3 / nt_,
                ink_tprof[10] * 1e3 / nt_, ink_tprof[11] * 1e3 / nt_, tot * 1e3 / nt_);
        for (int i = 0; i < 11; i++) ink_tprof[i] = 0;
    }
    return RQ_OK;
}

#endif // GWENEDEG_INKLING_H
