// The MoE FFN op (src/moe.h): its knobs, its pieces, the preparation of the expert rows and the three paths'
// bit-exactness. A standalone harness: it defines the op's primitives itself (a serial rows_mm and quantizer over
// plain int8 rows), includes src/moe.h and runs real parallel jobs through threads.h's phase machinery at any
// thread count.
//
// Checked:
//   1. the pieces: moe_f32_dot on F32 and BF16 rows; moe_sigmoidf / moe_tanhf / moe_act1 (SwiGLU, SiTU) against
//      the literal expressions; moe_select's order (ties to the lowest id) and weights for softmax / sigmoid, with
//      and without a selection bias, renormalized or not, with the route scale;
//   2. moe_prep_block: F32 rows copied, BF16 rows widened exactly, Q8_0 blocks -> int8 rows + fp32 scales, and an
//      expert's row offset;
//   3. the op against this file's reference (the same flow, one row, explicit loops) on random specs: fused and
//      two-tensor gate_up, F32 expert rows in the file (prepared per pass) and prepared int8 rows, with / without a
//      shared expert, SiTU and SwiGLU, sigmoid and softmax, a bias, renorm off, 1 / 7 / 64 rows;
//   4. the gates: -b 1 (one pass per row) == -b nb for every nb (a grouped row's bits are its GEMV's), 1 / 2 / 3
//      threads give the same bits, and the reference agrees in both shapes.
// With an argument, a fixed spec's op output is written as text (one hexadecimal float32 per line) for
// tests/moe_test.py's numpy reference of the same flow.
// Usage: build/moe_test [OUT.txt]; exit status 1 on a failure.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>

int rq_iq_gather = 0; // (the globals src/internal.h defines; the headers below read them)
int rq_actq_sim = 0;
int GS = 32;
enum { GGML_F32 = 0, GGML_Q8_0 = 8, GGML_BF16 = 30 }; // (internal.h's tensor types)
#define Q8_0_BLOCK 34

#ifdef MOE_REAL_KERNELS
#include "../src/kernels_avx512.h" // (the engine's AVX-512 kernels, when the build has them: GWENEDEG_KQX / Q8X)
#include "../src/kernels_neon.h"
#endif
#include "../src/kquants.h"
#include "../src/iquants.h"
#include "../src/ink_kern.h"

// src/internal.h's QuantizedTensor, as much of it as the op reads
typedef struct {
    int8_t *q;
    float *s;
    const uint8_t *b;
    int type;
    uint8_t *kp;
    float *f;
    void *trl;
    int ntrl;
    int act256;
} QuantizedTensor;

#include "../src/threads.h"

static int fails = 0;
#define OK(x) do { if (!(x)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); fails++; } } while (0)

static uint32_t rs = 20261128u;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static float rf(void) { return (float)((int32_t)(rnd() % 20001) - 10000) / 10000.0f * 3.0f; } // [-3, 3)

// ---- the harness's primitives (moe.h's MOE_* macros)

typedef struct { int dummy; } TCtx;

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off", "no-associative-math")))
#endif
static void t_f32_rows(float *out, const float *w, const float *x, int k, int i0, int i1) {
    // the op's dot (src/ink_kern.h's rq_dot16): 16 partial sums by column mod 16 in increasing column order, one
    // fused multiply-add per term (an FMA: the engine's -Ofast build compiles `s + a * b` that way, and the kernels
    // use _mm512_fmadd_ps), then the tree. This test is built with fp-contract=off, so the fmaf is explicit.
    for (int i = i0; i < i1; i++) {
        const float *wr = w + (size_t)i * k;
        float s[16];
        for (int j = 0; j < 16; j++) s[j] = 0;
        for (int c = 0; c < k; c += 16)
            for (int j = 0; j < 16; j++) s[j] = fmaf(wr[c + j], x[c + j], s[j]);
        for (int h = 8; h >= 1; h /= 2)
            for (int j = 0; j < h; j++) s[j] = s[j] + s[j + h];
        out[i] = s[0];
    }
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off", "no-associative-math")))
#endif
static inline float t_dot8(const int8_t *w, const float *ws, const int8_t *x, const float *xs, int k) {
    // forward.c's dot_q8, one operation per line: per group of 32 an int32 sum, then the scale chain
    float val = 0;
    for (int j = 0; j < k; j += 32) {
        int32_t ival = 0;
        for (int i = 0; i < 32; i++)
            ival += x[j + i] * w[j + i];
        val += ((float)ival) * ws[j / 32] * xs[j / 32];
    }
    return val;
}

static void t_rows_mm(const TCtx *c, const QuantizedTensor *w, float *out, int ldo, const QuantizedTensor *x, int ldx,
                      const int32_t *corr, const float *xf, const int32_t *c16, int nb, int k, int i0, int i1) {
    // rows_mm's definition over plain int8 rows: out[b * ldo + i] = w row i . x row b
    (void)c; (void)corr; (void)xf; (void)c16;
    for (int b = 0; b < nb; b++)
        for (int i = i0; i < i1; i++)
            out[(size_t)b * ldo + i] = t_dot8(w->q + (size_t)i * k, w->s + (size_t)i * (k / 32), x->q + (size_t)b * ldx,
                                              x->s + (size_t)b * (ldx / 32), k);
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off", "no-associative-math")))
#endif
static void t_quantize(int8_t *q, float *s, const float *x, int n) {
    // forward.c's quantize, per group of 32
    for (int g = 0; g < n / 32; g++) {
        const float *xg = x + (size_t)g * 32;
        float wmax = 0;
        for (int i = 0; i < 32; i++) {
            float v = fabsf(xg[i]);
            if (v > wmax) wmax = v;
        }
        s[g] = wmax * (1.0f / 127.0f);
        if (!(wmax > 0)) {
            memset(q + (size_t)g * 32, 0, 32);
            continue;
        }
        float inv = 127.0f / wmax;
        for (int i = 0; i < 32; i++) {
            float v = xg[i] * inv;
            q[(size_t)g * 32 + i] = (int8_t)(int32_t)(v + copysignf(0.49999997f, v));
        }
    }
}

// With -DMOE_REAL_KERNELS the op runs on the engine's own row primitives (iquants.h / kquants.h: iq_rows, the
// K-quant kq_dot, the real quantizer), through the same dispatch rows_mm uses - the point being that a group's
// rows (whatever nb) give the bits of one row's GEMV. The harness's own reference stays t_rows_mm / t_quantize.
#ifdef MOE_REAL_KERNELS
static void t_real_rows_mm(const QuantizedTensor *w, float *out, int ldo, const QuantizedTensor *x, int ldx,
                           const int32_t *corr, const float *xf, const int32_t *c16, int nb, int k, int i0, int i1) {
    // forward.c's rows_mm, without its RqCtx: iq_rows for the i-quants, kq_dot for the K-quants, dot_q8's loop else
    if (w->kp && iq_type(w->type)) {
        iq_rows(w->type, out, ldo, x->q, ldx, x->s, c16, nb, w->kp, k, i0 / 16, i1 / 16);
        return;
    }
    if (w->kp) { // (generic builds: kq_dot gives a whole 16-row block at once)
        for (int b = 0; b < nb; b++)
            for (int i = i0; i < i1; i += KQ_ROWS) {
                float y[KQ_ROWS];
                kq_dot(w->type, y, 1, w->kp + (size_t)(i / KQ_ROWS) * (k / QK_K) * kq_sb_bytes(w->type), k, 1,
                       x->q + (size_t)b * ldx, ldx, x->s + (size_t)b * ldx / GS, ldx / GS,
                       xf ? xf + (size_t)b * (k / GS) : NULL, k / GS);
                for (int r = 0; r < KQ_ROWS && i + r < i1; r++)
                    out[(size_t)b * ldo + i + r] = y[r];
            }
        return;
    }
    for (int b = 0; b < nb; b++)
        for (int i = i0; i < i1; i++)
            out[(size_t)b * ldo + i] = t_dot8(w->q + (size_t)i * k, w->s + (size_t)i * (k / 32), x->q + (size_t)b * ldx,
                                              x->s + (size_t)b * (ldx / 32), k);
}
#define MOE_ROWS_MM(c, w, out, ldo, x, ldx, corr, xf, c16, nb, k, i0, i1) \
    t_real_rows_mm((w), (out), (ldo), (x), (ldx), (corr), (xf), (c16), (nb), (k), (i0), (i1))
#else
#define MOE_ROWS_MM(c, w, out, ldo, x, ldx, corr, xf, c16, nb, k, i0, i1) \
    t_rows_mm((c), (w), (out), (ldo), (x), (ldx), (corr), (xf), (c16), (nb), (k), (i0), (i1))
#endif
#define MOE_F32_ROWS(out, w, x, k, i0, i1) t_f32_rows((out), (w), (x), (k), (i0), (i1))
#define MOE_QUANTIZE(c, qx, x, n) t_quantize((qx)->q, (qx)->s, (x), (n))
#define MOE_ACT_PREP(qx, k, corr, xf, c16, b) t_prep(qx, k, corr, xf, c16, b)
#define MOE_QROW(t, b, ld) ((QuantizedTensor) { .q = (t)->q + (size_t)(b) * (ld), .s = (t)->s + (size_t)(b) * (ld) / 32 })

static void t_prep(QuantizedTensor *qx, int k, int32_t *corr, float *xf, int32_t *c16, int b) {
    // layers.h's act_prep_row: the engine's per-row activation sums (VNNI corrections, K-quant group sums, c16) of
    // row b, at their per-row offsets (k / GS, k / GS, k / 16)
#ifdef GWENEDEG_Q8X
    q8x_gemv_corr(corr + (size_t)b * (k / GS), qx->q, k, GS);
#endif
#ifdef GWENEDEG_KQX
    if (c16) kqx_c16(c16 + (size_t)b * (k / 16), qx->q, k);
#endif
    if (xf) kq_act_prep(xf + (size_t)b * (k / GS), qx->q, qx->s, k);
}

// forward.c's phase macros (its own definitions, unchanged): phases over RqSync, per-thread ranges
#define PH_BEGIN(n_, chunk_) PH_BEGIN_U(n_, chunk_, 1)
#define PH_BEGIN_DYN(n_, chunk_) PH_BEGIN_U(n_, chunk_, 0)
#define PH_BEGIN_U(n_, chunk_, unit_) { RqIt it_ = rq_it(k_, (n_), (chunk_), (unit_), tid); int lo, hi; \
    while (rq_next(S, &it_, &lo, &hi)) {
#define PH_EPILOGUE if (rq_finish(S, &it_, hi - lo)) {
#define PH_END rq_publish(S, k_ + 1); } } rq_wait(S, ++k_); }
#define PH_END_NOEPI PH_EPILOGUE PH_END

#include "../src/moe.h"

// ---- the test's model

typedef struct {
    MoeSpec s;
    float *router, *bias, *sh_gate;
    float *f32[3];     // the F32 source rows of gu / up / down (3: unused when fused)
    int8_t *q8[3];     // or the prepared int8 rows
    float *q8s[3];
    size_t rows[3], cols[3];
    int is_q8;         // 1: the experts are prepared int8 rows (0: F32 rows in the "file")
    int widen;         // (the spec's: the op dequantizes its blocks to F32 and dots in fp32)
    float *shf[3];     // the shared expert's prepared F32 rows
} Model;

static size_t m_rows(const MoeSpec *s, int w) { return w == 0 ? (size_t)(s->fused ? 2 * s->ffn : s->ffn) : w == 1 ? (size_t)s->ffn : (size_t)s->dim; }
static size_t m_cols(const MoeSpec *s, int w) { return w == 2 ? (size_t)s->ffn : (size_t)s->dim; }

static void model_make(Model *m, int dim, int ffn, int E, int K, int fused, int is_q8, int sh, int situ, int score, int bias_on,
                       int renorm) {
    memset(m, 0, sizeof(*m));
    MoeSpec *s = &m->s;
    s->dim = dim; s->ffn = ffn; s->n_experts = E; s->n_used = K; s->fused = (uint8_t)fused; s->sh = (uint8_t)sh;
    s->score = (uint8_t)(score ? MOE_SCORE_SIGMOID : MOE_SCORE_SOFTMAX);
    s->act = (uint8_t)(situ ? MOE_ACT_SITU : MOE_ACT_SWIGLU);
    s->renorm = (uint8_t)renorm;
    s->route_scale = situ ? 8.0f : 1.0f;
    s->situ_beta = 4.0f; s->situ_lin_beta = 25.0f;
    m->is_q8 = is_q8;
    m->widen = 0; // (a widen spec sets it after model_make: the spec's gu / down widen)
    m->router = malloc((size_t)E * dim * sizeof(float));
    for (int i = 0; i < E * dim; i++) m->router[i] = rf();
    s->router = m->router;
    if (bias_on) {
        m->bias = malloc((size_t)E * sizeof(float));
        for (int i = 0; i < E; i++) m->bias[i] = rf() * 0.2f;
        s->sel_bias = m->bias;
    }
    for (int w = 0; w < 3; w++) {
        if (w == 1 && fused) continue;
        m->rows[w] = m_rows(s, w);
        m->cols[w] = m_cols(s, w);
        size_t n = (size_t)E * m->rows[w] * m->cols[w];
        m->f32[w] = malloc(n * sizeof(float));
        for (size_t i = 0; i < n; i++) m->f32[w][i] = rf();
        MoeMat *mm = w == 0 ? &s->gu : w == 1 ? &s->up : &s->down;
        mm->rows = (int)m->rows[w];
        mm->k = (int)m->cols[w];
        if (!is_q8) { // F32 rows in the file: the op prepares them per pass (moe_prep_block)
            mm->w.b = (const uint8_t *)m->f32[w];
            mm->w.type = GGML_F32;
        } else { // prepared int8 rows + fp32 scales (what a Q8_0 preparation would hand the op)
            m->q8[w] = malloc(n);
            m->q8s[w] = malloc(n / 32 * sizeof(float));
            for (size_t i = 0; i < n; i += 32) t_quantize(m->q8[w] + i, m->q8s[w] + i / 32, m->f32[w] + i, 32);
            mm->w.q = m->q8[w];
            mm->w.s = m->q8s[w];
            mm->w.type = GGML_Q8_0;
        }
    }
    if (sh) {
        for (int w = 0; w < 3; w++) {
            if (w == 1 && fused) continue;
            size_t n = m_rows(s, w) * m_cols(s, w);
            m->shf[w] = malloc(n * sizeof(float));
            for (size_t i = 0; i < n; i++) m->shf[w][i] = rf();
            MoeMat *mm = w == 0 ? &s->sh_gu : w == 1 ? &s->sh_up : &s->sh_down;
            mm->rows = (int)m_rows(s, w);
            mm->k = (int)m_cols(s, w);
            mm->w.f = m->shf[w];
            mm->w.type = GGML_F32;
        }
        m->sh_gate = malloc((size_t)dim * sizeof(float));
        for (int i = 0; i < dim; i++) m->sh_gate[i] = rf();
        s->sh_gate = m->sh_gate;
    }
}

static void model_free(Model *m) {
    for (int w = 0; w < 3; w++) {
        free(m->f32[w]);
        free(m->q8[w]);
        free(m->q8s[w]);
        free(m->shf[w]);
    }
    free(m->router);
    free(m->bias);
    free(m->sh_gate);
    memset(m, 0, sizeof(*m));
}

// ---- the reference: the same flow, one row at a time, explicit loops

#define REF_EXACT __attribute__((optimize("fp-contract=off", "no-associative-math", "no-reciprocal-math")))

REF_EXACT static void ref_sel(const MoeSpec *s, const float *lg, int *idx, float *wt) {
    int E = s->n_experts, K = s->n_used;
    float p[MOE_EXPERTS_MAX];
    if (s->score == MOE_SCORE_SOFTMAX) {
        float mx = lg[0];
        for (int e = 1; e < E; e++) if (lg[e] > mx) mx = lg[e];
        float sum = 0;
        for (int e = 0; e < E; e++) { p[e] = expf(lg[e] - mx); sum += p[e]; }
        for (int e = 0; e < E; e++) p[e] = p[e] / sum;
    } else {
        for (int e = 0; e < E; e++) p[e] = 1.0f / (1.0f + expf(-lg[e]));
    }
    char taken[MOE_EXPERTS_MAX];
    memset(taken, 0, (size_t)E);
    float wsum = 0;
    for (int j = 0; j < K; j++) {
        int bi = -1;
        float best = 0;
        for (int e = 0; e < E; e++) {
            if (taken[e]) continue;
            float sc = p[e] + (s->sel_bias ? s->sel_bias[e] : 0.0f);
            if (bi < 0 || sc > best) bi = e, best = sc;
        }
        taken[bi] = 1;
        idx[j] = bi;
        wt[j] = p[bi];
        wsum += p[bi];
    }
    for (int j = 0; j < K; j++) wt[j] = (s->renorm ? wt[j] / (wsum + 1e-20f) : wt[j]) * s->route_scale;
    if (s->sort_id) // (the ascending-id combine order, as moe_select's)
        for (int i = 1; i < K; i++)
            for (int j = i; j > 0 && idx[j - 1] > idx[j]; j--) {
                int t = idx[j];
                idx[j] = idx[j - 1];
                idx[j - 1] = t;
                float u = wt[j];
                wt[j] = wt[j - 1];
                wt[j - 1] = u;
            }
}

REF_EXACT static float ref_act(const MoeSpec *s, float g, float u) {
    if (s->act == MOE_ACT_SITU)
        return (s->situ_beta * tanhf(g / s->situ_beta) * (1.0f / (1.0f + expf(-g)))) *
               (s->situ_lin_beta * tanhf(u / s->situ_lin_beta));
    return g * (1.0f / (1.0f + expf(fminf(-g, 80.0f)))) * u;
}

REF_EXACT static void ref_mat(const Model *m, int w, int e, const float *h, float *out) {
    // out[i] = expert e's row i of matrix w . h: F32 rows through f32_rows' arithmetic, int8 rows through dot8 with
    // the same quantization of h as the op
    const MoeSpec *s = &m->s;
    size_t k = m->cols[w];
    int8_t hq[8192];
    float hs[256];
    if (m->is_q8 && !m->widen) t_quantize(hq, hs, h, (int)k);
    for (size_t i = 0; i < m->rows[w]; i++) {
        size_t r = (size_t)e * m->rows[w] + i;
        if (!m->is_q8)
            t_f32_rows(out + i, m->f32[w] + r * k, h, (int)k, 0, 1);
        else if (m->widen) { // (widen: the int8 row dequantized to F32, then the fp32 dot - the op's arithmetic)
            static float wrow[8192];
            for (size_t j = 0; j < k; j++) wrow[j] = (float)m->q8[w][r * k + j] * m->q8s[w][r * (k / 32) + j / 32];
            t_f32_rows(out + i, wrow, h, (int)k, 0, 1);
        } else
            out[i] = t_dot8(m->q8[w] + r * k, m->q8s[w] + r * (k / 32), hq, hs, (int)k);
    }
    (void)s;
}

REF_EXACT static void ref_row(const Model *m, const float *x, float *out) {
    const MoeSpec *s = &m->s;
    int dim = s->dim, ffn = s->ffn, K = s->n_used;
    static float lg[MOE_EXPERTS_MAX], gu[32768], h[8192], y[8192], acc[8192];
    int idx[64];
    float wt[64];
    for (int e = 0; e < s->n_experts; e++) {
        float o[1];
        t_f32_rows(o, m->router + (size_t)e * dim, x, dim, 0, 1);
        lg[e] = o[0];
    }
    ref_sel(s, lg, idx, wt);
    for (int i = 0; i < dim; i++) acc[i] = 0;
    for (int j = 0; j < K; j++) {
        int e = idx[j];
        ref_mat(m, 0, e, x, gu);
        if (!s->fused) ref_mat(m, 1, e, x, gu + ffn);
        for (int i = 0; i < ffn; i++) h[i] = ref_act(s, gu[i], gu[ffn + i]);
        ref_mat(m, 2, e, h, y);
        for (int i = 0; i < dim; i++) acc[i] = acc[i] + wt[j] * y[i];
    }
    if (s->sh) { // the shared expert (prepared F32 rows), the sigmoid of its gate
        float o[1];
        t_f32_rows(o, m->sh_gate, x, dim, 0, 1);
        float sg = 1.0f / (1.0f + expf(-o[0]));
        for (size_t i = 0; i < m_rows(s, 0); i++) t_f32_rows(gu + i, m->shf[0] + i * dim, x, dim, 0, 1);
        if (!s->fused)
            for (size_t i = 0; i < m_rows(s, 1); i++) t_f32_rows(gu + ffn + i, m->shf[1] + i * dim, x, dim, 0, 1);
        for (int i = 0; i < ffn; i++) h[i] = ref_act(s, gu[i], gu[ffn + i]);
        for (int i = 0; i < dim; i++) t_f32_rows(y + i, m->shf[2] + (size_t)i * ffn, h, ffn, 0, 1);
        for (int i = 0; i < dim; i++) acc[i] = acc[i] + sg * y[i];
    }
    memcpy(out, acc, (size_t)dim * sizeof(float));
}

// ---- one job: nb rows through moe_run

typedef struct {
    RqSync *S;
    const MoeSpec *s;
    MoeWork *wk;
    MoeIn in;
    float *out;
    int ldo;
} Job;

static void worker(void *arg, int tid, int nt) {
    (void)nt;
    Job *j = arg;
    int kp = 0;
    moe_run(j->S, NULL, j->s, j->wk, &j->in, j->out, j->ldo, tid, &kp, 0);
}

static RqSync *test_sync(const MoeSpec *s) {
    // the phase machinery moe_run needs: one RqSync per spec's phase count, fresh counters per pass
    static RqSync *S;
    static int nph;
    int n = moe_phases(s);
    if (!S || nph < n) { free(S); S = calloc(1, sizeof(RqSync)); nph = S && rq_sync_init(S, n, 8) == 0 ? n : 0; }
    return S;
}

static int run_op(const MoeSpec *s, MoeWork *wk, MoeIn *in, float *out, int ldo, int nt) {
    // one pass of the op over wk->nb rows at nt threads
    RqSync *S = test_sync(s);
    if (!S) return 0;
    Job j = { S, s, wk, *in, out, ldo };
    rq_set_threads(nt);
    if (rq_begin(S, moe_phases(s), 8, nt, 1000) != 0) return 0;
    rq_parallel(worker, &j);
    return 1;
}

// ---- the drivers

static int same_or_nan(float a, float b) {
    // equal bits, or both NaN (random block bytes can produce a NaN, whose sign is not a value: the two paths build
    // it from different expressions)
    return memcmp(&a, &b, 4) == 0 || (a != a && b != b);
}

static int all_equal(const float *a, const float *b, int n) { return memcmp(a, b, (size_t)n * sizeof(float)) == 0; }

static int rows_equal(const float *a, const float *c, int nb, int ld, int dim) {
    // the dim values of every row (the padding of the row strides is not an output)
    for (int r = 0; r < nb; r++)
        if (memcmp(a + (size_t)r * ld, c + (size_t)r * ld, (size_t)dim * sizeof(float))) return 0;
    return 1;
}

static int check_rows_only(const Model *m, int nb, const char *tag) {
    // the op at nb rows vs one row per pass (a grouped row == its GEMV), and 1 / 2 / 3 threads: no reference (the
    // expert rows are a quantized type's blocks, whose reference is its dequantization: iq64_test / iq_gemm_test)
    const MoeSpec *s = &m->s;
    int dim = s->dim;
    size_t ld = moe_ld(dim);
    float *x = malloc((size_t)nb * ld * sizeof(float));
    int8_t *xq = malloc((size_t)nb * ld);
    float *xs = malloc((size_t)nb * ld / 32 * sizeof(float));
    float *out = malloc((size_t)nb * ld * sizeof(float));
    float *one = malloc((size_t)nb * ld * sizeof(float));
    int32_t *corr = calloc((size_t)nb * ld / 32, sizeof(int32_t));
    float *xf = calloc((size_t)nb * ld / 32, sizeof(float));
    int32_t *c16 = calloc((size_t)nb * ld / 16 + 2, sizeof(int32_t));
    for (size_t i = 0; i < (size_t)nb * ld; i++) x[i] = i % ld < (size_t)dim ? rf() : 0.0f;
    for (int b = 0; b < nb; b++) t_quantize(xq + (size_t)b * ld, xs + (size_t)b * (ld / 32), x + (size_t)b * ld, dim);
    MoeIn in = { .x32 = x, .ldx32 = (int)ld, .xq = &(QuantizedTensor) { .q = xq, .s = xs }, .ldxq = (int)ld,
                 .corr = corr, .xf = xf, .c16 = c16 };
    MoeWork wk, w1;
    if (!moe_work_alloc(&wk, s, nb) || !moe_work_alloc(&w1, s, 1)) {
        fprintf(stderr, "FAIL %s: moe_work_alloc\n", tag);
        fails++;
        goto done;
    }
    OK(run_op(s, &wk, &in, out, (int)ld, rq_nthreads()));
    for (int b = 0; b < nb; b++) {
        MoeIn i1 = in;
        i1.x32 = x + (size_t)b * ld;
        i1.xq = &(QuantizedTensor) { .q = xq + (size_t)b * ld, .s = xs + (size_t)b * (ld / 32) };
        i1.corr = corr + (size_t)b * (ld / 32);
        i1.xf = xf + (size_t)b * (ld / 32);
        i1.c16 = c16 + (size_t)b * (ld / 16);
        OK(run_op(s, &w1, &i1, one + (size_t)b * ld, (int)ld, rq_nthreads()));
    }
    if (!rows_equal(one, out, nb, (int)ld, dim)) {
        fprintf(stderr, "  %s: a group's row != its GEMV\n", tag);
        OK(0);
    }
    for (int nt = 1; nt <= 3; nt++) {
        float *o2 = malloc((size_t)nb * ld * sizeof(float));
        run_op(s, &wk, &in, o2, (int)ld, nt);
        if (!rows_equal(o2, out, nb, (int)ld, dim)) {
            fprintf(stderr, "  %s: %d threads differ\n", tag, nt);
            OK(0);
        }
        free(o2);
    }
    moe_work_free(&wk);
    moe_work_free(&w1);
done:
    free(x); free(xq); free(xs); free(out); free(one); free(corr); free(xf); free(c16);
    return 0;
}

static int check_spec(const Model *m, int nb, const char *tag) {
    // (a) the op at nb rows == the reference; (b) nb rows at once == nb passes of one row; (c) 1 / 2 / 3 threads
    const MoeSpec *s = &m->s;
    int dim = s->dim, nbz = nb > 0 ? nb : 1;
    size_t ld = moe_ld(dim);
    float *x = malloc((size_t)nbz * ld * sizeof(float));
    int8_t *xq = malloc((size_t)nbz * ld);
    float *xs = malloc((size_t)nbz * ld / 32 * sizeof(float));
    int32_t *corr = malloc((size_t)nbz * ld / 32 * sizeof(int32_t));
    float *out = malloc((size_t)nbz * ld * sizeof(float));
    float *ref = malloc((size_t)nbz * ld * sizeof(float));
    float *one = malloc((size_t)nbz * ld * sizeof(float));
    for (size_t i = 0; i < (size_t)nbz * ld; i++) x[i] = i % ld < (size_t)dim ? rf() : 0.0f;
    for (int b = 0; b < nbz; b++) {
        t_quantize(xq + (size_t)b * ld, xs + (size_t)b * (ld / 32), x + (size_t)b * ld, dim);
        for (size_t i = 0; i < ld / 32; i++) corr[(size_t)b * (ld / 32) + i] = 0;
    }
    MoeIn in = { .x32 = x, .ldx32 = (int)ld, .xq = &(QuantizedTensor) { .q = xq, .s = xs }, .ldxq = (int)ld,
                 .corr = corr, .xf = NULL, .c16 = NULL };
    MoeWork wk;
    if (!moe_work_alloc(&wk, s, nbz)) { fprintf(stderr, "FAIL %s: moe_work_alloc\n", tag); fails++; goto out; }
    int rc = run_op(s, &wk, &in, out, (int)ld, rq_nthreads());
    OK(rc);
    // the reference
    for (int b = 0; b < nbz; b++) ref_row(m, x + (size_t)b * ld, ref + (size_t)b * ld);
    if (!rows_equal(out, ref, nbz, (int)ld, dim)) {
        int nd = 0;
        for (int b = 0; b < nbz && nd < 3; b++)
            for (int i = 0; i < dim && nd < 3; i++)
                if (memcmp(out + (size_t)b * ld + i, ref + (size_t)b * ld + i, 4)) {
                    fprintf(stderr, "  %s: row %d col %d out %.9g ref %.9g\n", tag, b, i, out[(size_t)b * ld + i],
                            ref[(size_t)b * ld + i]);
                    nd++;
                }
        OK(0);
    }
    // nb rows at once == nb passes of one row
    if (nb > 1) {
        MoeWork w1;
        if (moe_work_alloc(&w1, s, 1)) {
            for (int b = 0; b < nbz; b++) {
                MoeIn i1 = in;
                i1.x32 = x + (size_t)b * ld;
                i1.xq = &(QuantizedTensor) { .q = xq + (size_t)b * ld, .s = xs + (size_t)b * (ld / 32) };
                i1.corr = corr + (size_t)b * (ld / 32);
                run_op(s, &w1, &i1, one + (size_t)b * ld, (int)ld, rq_nthreads());
            }
            if (!rows_equal(one, out, nbz, (int)ld, dim)) {
                fprintf(stderr, "  %s: -b 1 != -b %d\n", tag, nbz);
                OK(0);
            }
            moe_work_free(&w1);
        }
    }
    // threads
    for (int nt = 1; nt <= 3; nt++) {
        float *o2 = malloc((size_t)nbz * ld * sizeof(float));
        run_op(s, &wk, &in, o2, (int)ld, nt);
        if (!rows_equal(o2, out, nbz, (int)ld, dim)) {
            fprintf(stderr, "  %s: %d threads differ\n", tag, nt);
            OK(0);
        }
        free(o2);
    }
    moe_work_free(&wk);
out:
    free(x); free(xq); free(xs); free(corr); free(out); free(ref); free(one);
    return 0;
}

// ---- the benchmark: the old per-row path (dequantize every weight row, dot it in fp32: inkling.h's ink_rows) vs the
// shared op, on Inkling's expert types and shapes. Both run the same router / top-k (moe_router_row + moe_select), so
// the difference is the experts: the old path decompresses each weight row once per *row of the batch*, the op once per
// (expert, 16-row block) per *slot*, and then reuses it for every row of that expert's group.

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static void bench_old_row(const MoeSpec *s, const float *x, float *out, int type_gu, int type_dn, const float *router) {
    // one row through the old path: the router, the top-k, then per expert: gu rows dequantized + fp32 dots, SiTU, the
    // down rows dequantized + fp32 dots. (Exactly ink_rows: ink_dq_row then ink_dot, the 16-lane tree.)
    int D = s->dim, I = s->ffn, E = s->n_experts, K = s->n_used;
    static float lg[MOE_EXPERTS_MAX], gu[2 * 4096], act[4096], y[4096], wrow[4096];
    int idx[64];
    float wt[64];
    for (int e = 0; e < E; e++) lg[e] = moe_f32_dot(router + (size_t)e * D, 0, x, D);
    moe_select(s, lg, idx, wt);
    for (int j = 0; j < D; j++) out[j] = 0;
    const uint8_t *gb = s->gu.w.b, *db = s->down.w.b;
    size_t gb_r = moe_file_row_bytes(type_gu, D), db_r = moe_file_row_bytes(type_dn, I);
    for (int i2 = 0; i2 < K; i2++) {
        int e = idx[i2];
        const uint8_t *g = gb + (size_t)e * 2 * I * gb_r, *d = db + (size_t)e * D * db_r;
        for (int i = 0; i < 2 * I; i++) {
            iq_dequant_row(type_gu, g + (size_t)i * gb_r, D, wrow);
            gu[i] = moe_f32_dot(wrow, 0, x, D);
        }
        for (int i = 0; i < I; i++) act[i] = moe_act1(s, gu[i], gu[I + i]);
        for (int i = 0; i < D; i++) {
            iq_dequant_row(type_dn, d + (size_t)i * db_r, I, wrow);
            y[i] = moe_f32_dot(wrow, 0, act, I);
        }
        for (int i = 0; i < D; i++) out[i] = out[i] + wt[i2] * y[i];
    }
}

static int bench(void) {
    // Inkling-2-Mini's expert shapes and its two down types; E = 64 experts (128 would be 286 MB of blocks: the cost is
    // driven by the 8 active experts and their sizes, the router's 128 rows cost ~0.2% and E = 64 keeps the run small)
    enum { DIM = 2304, FFN = 1152, E = 64, K = 8 };
    static const struct { int gu, dn; const char *name; } cfgs[] = {
        { GGML_Q2_0, GGML_IQ4_NL, "Q2_0 gate_up + IQ4_NL down (blk.0's)" },
        { GGML_IQ3_S, GGML_IQ4_NL, "IQ3_S gate_up + IQ4_NL down (most layers')" },
    };
    int nth = rq_nthreads(); // (the pool's thread count, before any rq_set_threads below)
    if (nth > 4) nth = 4;
    printf("\nmoe_bench: dim %d, expert ffn %d, %d experts, top-%d, %d threads\n", DIM, FFN, E, K, nth);
    int fails0 = 0;
    for (size_t c = 0; c < sizeof(cfgs) / sizeof(cfgs[0]); c++) {
        int tgu = cfgs[c].gu, tdn = cfgs[c].dn;
        Model m;
        model_make(&m, DIM, FFN, E, K, 1, 0, 0, 1, 1, 0, 1); // (F32 rows: replaced by the types' blocks below)
        uint8_t *blk[2] = { NULL, NULL };
        int rows[2] = { 2 * FFN, DIM }, cols[2] = { DIM, FFN }, tp[2] = { tgu, tdn };
        for (int w = 0; w < 2; w++) {
            size_t bb = (size_t)lq_block_bytes(tp[w]), rb = (size_t)(cols[w] / lq_unit(tp[w])) * bb;
            size_t total = rb * (size_t)E * rows[w];
            blk[w] = malloc(total);
            if (!blk[w]) {
                fprintf(stderr, "moe_bench: no memory for %zu MB\n", total >> 20);
                model_free(&m);
                return 1;
            }
            for (size_t i = 0; i < total; i++) blk[w][i] = (uint8_t)rnd();
            for (size_t i = 0; i < total / bb; i++) { // (finite scales: a corrupt block would be refused at load)
                uint8_t *b = blk[w] + i * bb;
                uint16_t h = 0x2800; // ~0.031
                if (tp[w] == GGML_IQ4_NL) {
                    memcpy(b, &h, 2);
                    memcpy(b + 18, &h, 2);
                } else if (tp[w] == GGML_Q2_0) memcpy(b, &h, 2);
                else memcpy(b + bb - 2, &h, 2);
            }
        }
        m.s.gu.w = (QuantizedTensor) { .b = blk[0], .type = tgu };
        m.s.down.w = (QuantizedTensor) { .b = blk[1], .type = tdn };
        printf("\n%s  (%zu MB of blocks)\n", cfgs[c].name, ((size_t)E * rows[0] * (cols[0] / lq_unit(tgu)) * lq_block_bytes(tgu) +
                                                             (size_t)E * rows[1] * (cols[1] / lq_unit(tdn)) * lq_block_bytes(tdn)) >> 20);
        for (int widen = 1; widen >= 0; widen--) { // (1: the Inkling spec's arithmetic - dequantize a block once, dot
            m.s.gu.widen = m.s.down.widen = widen; //  in fp32; 0: the engine's int8 kernels on repacked blocks)
        printf("  %s\n", widen ? "block dequantized to F32 + fp32 dot (what Inkling runs)" : "engine int8 kernels (widen = 0)");
        printf("  %4s %9s %9s %8s %9s %9s\n", "rows", "old (s)", "op 1t (s)", "speedup", "op 4t (s)", "vs old 4t");
        for (int nb = 1; nb <= 128; nb = nb == 1 ? 8 : nb == 8 ? 32 : nb * 4) {
            size_t ld = moe_ld(DIM);
            float *x = calloc((size_t)nb * ld, sizeof(float));
            for (size_t i = 0; i < (size_t)nb * ld; i++) x[i] = i % ld < DIM ? rf() : 0.0f;
            int8_t *xq = malloc((size_t)nb * ld);
            float *xs = malloc((size_t)nb * ld / 32 * sizeof(float));
            int32_t *corr = calloc((size_t)nb * ld / 32, sizeof(int32_t));
            float *xf = calloc((size_t)nb * ld / 32, sizeof(float));
            int32_t *c16 = calloc((size_t)nb * ld / 16 + 2, sizeof(int32_t));
            float *out = malloc((size_t)nb * ld * sizeof(float));
            for (int b = 0; b < nb; b++) t_quantize(xq + (size_t)b * ld, xs + (size_t)b * (ld / 32), x + (size_t)b * ld, DIM);
            int reps = nb == 1 ? 6 : nb == 8 ? 4 : 2;
            // the old path
            double t0 = now_s(), tb = 1e9;
            for (int r = 0; r < reps; r++) {
                double a = now_s();
                for (int b = 0; b < nb; b++) bench_old_row(&m.s, x + (size_t)b * ld, out + (size_t)b * ld, tgu, tdn, m.s.router);
                double d = now_s() - a;
                if (d < tb) tb = d;
            }
            double t_old = tb;
            // the op
            MoeIn in = { .x32 = x, .ldx32 = (int)ld, .xq = &(QuantizedTensor) { .q = xq, .s = xs }, .ldxq = (int)ld,
                         .corr = corr, .xf = xf, .c16 = c16 };
            MoeWork wk;
            if (!moe_work_alloc(&wk, &m.s, nb)) {
                fprintf(stderr, "moe_bench: moe_work_alloc failed\n");
                fails0++;
                goto next;
            }
            double tn = 1e9, tn4 = 1e9;
            for (int r = 0; r < reps; r++) {
                double a = now_s();
                run_op(&m.s, &wk, &in, out, (int)ld, 1);
                double d = now_s() - a;
                if (d < tn) tn = d;
            }
            for (int r = 0; r < reps && nth > 1; r++) {
                double a = now_s();
                run_op(&m.s, &wk, &in, out, (int)ld, nth);
                double d = now_s() - a;
                if (d < tn4) tn4 = d;
            }
            rq_set_threads(1);
            moe_work_free(&wk);
            char s4[32] = "-", x4[32] = "-";
            if (tn4 < 1e8) {
                snprintf(s4, sizeof(s4), "%.4f", tn4);
                snprintf(x4, sizeof(x4), "%.2fx", t_old / tn4);
            }
            printf("  %4d %9.4f %9.4f %7.2fx %9s %9s\n", nb, t_old, tn, t_old / tn, s4, x4);
            (void)t0;
        next:
            free(x);
            free(xq);
            free(xs);
            free(corr);
            free(xf);
            free(c16);
            free(out);
        }
        }
        for (int w = 0; w < 2; w++) free(blk[w]);
        model_free(&m);
    }
    return fails0;
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "--bench")) {
        int f = bench();
        return f ? 1 : 0;
    }
    const char *dump = argc > 1 ? argv[1] : NULL;
    // 1. the pieces
    {
        float x[64], w[64], o[1];
        for (int i = 0; i < 64; i++) { x[i] = rf(); w[i] = rf(); }
        t_f32_rows(o, w, x, 64, 0, 1);
        float a = moe_f32_dot(w, 0, x, 64);
        OK(memcmp(&a, &o[0], 4) == 0);
        uint16_t wb[64];
        float wf[64];
        for (int i = 0; i < 64; i++) {
            uint32_t u;
            memcpy(&u, &w[i], 4);
            wb[i] = (uint16_t)(u >> 16);
            uint32_t v = (uint32_t)wb[i] << 16;
            memcpy(&wf[i], &v, 4);
        }
        float c = moe_f32_dot(wb, 1, x, 64), d = moe_f32_dot(wf, 0, x, 64);
        OK(memcmp(&c, &d, 4) == 0); // a BF16 row gives the bits of its exact F32 widening
        for (int i = 0; i < 64; i++) {
            float s1 = moe_sigmoidf(x[i]), r1 = 1.0f / (1.0f + expf(-x[i]));
            OK(memcmp(&s1, &r1, 4) == 0);
            float t1 = moe_tanhf(x[i]), r2 = tanhf(x[i]);
            OK(memcmp(&t1, &r2, 4) == 0);
        }
        MoeSpec sw = { .act = MOE_ACT_SWIGLU, .situ_beta = 4, .situ_lin_beta = 25 };
        MoeSpec si = { .act = MOE_ACT_SITU, .situ_beta = 4, .situ_lin_beta = 25 };
        for (int i = 0; i < 64; i++) {
            float g = x[i], u = w[i];
            float a1 = moe_act1(&sw, g, u), r1 = g * (1.0f / (1.0f + expf(fminf(-g, 80.0f)))) * u;
            OK(memcmp(&a1, &r1, 4) == 0);
            float a2 = moe_act1(&si, g, u);
            float r2 = (4.0f * tanhf(g / 4.0f) * (1.0f / (1.0f + expf(-g)))) * (25.0f * tanhf(u / 25.0f));
            OK(memcmp(&a2, &r2, 4) == 0);
        }
        MoeSpec s = { .n_experts = 8, .n_used = 3, .score = MOE_SCORE_SOFTMAX, .renorm = 1, .route_scale = 8 };
        float lg[8] = { 1, 1, 1, 1, 1, 1, 1, 1 };
        int idx[8];
        float wt[8];
        moe_select(&s, lg, idx, wt);
        OK(idx[0] == 0 && idx[1] == 1 && idx[2] == 2); // (equal logits: the lowest ids)
        float wsum = 0;
        for (int j = 0; j < 3; j++) wsum += wt[j];
        OK(fabsf(wsum - 8.0f) < 1e-5f);
        float bias[8] = { 0, 0, 0, 0, 0, 5, 0, 0 };
        s.sel_bias = bias;
        s.renorm = 0;
        moe_select(&s, lg, idx, wt);
        OK(idx[0] == 5);
        MoeSpec sg = { .n_experts = 8, .n_used = 2, .score = MOE_SCORE_SIGMOID, .renorm = 0, .route_scale = 1 };
        float lg2[8] = { 0.5f, 0.5f, -1, -1, -1, -1, -1, -1 };
        moe_select(&sg, lg2, idx, wt);
        OK(idx[0] == 0 && idx[1] == 1);
        float lg3[8] = { -1, 0.5f, 0.5f, -1, -1, -1, -1, -1 };
        moe_select(&sg, lg3, idx, wt);
        OK(idx[0] == 1 && idx[1] == 2);
        // the ascending-id combine order (sort_id): the weights follow their experts
        MoeSpec so = { .n_experts = 8, .n_used = 3, .score = MOE_SCORE_SIGMOID, .renorm = 0, .route_scale = 1, .sort_id = 1 };
        float lg4[8] = { 0.1f, 2.0f, 0.2f, 3.0f, 0.3f, 2.5f, 0.4f, 0.5f };
        int i1[3];
        float w1[3], w0[3];
        moe_select(&so, lg4, i1, w1);
        so.sort_id = 0;
        moe_select(&so, lg4, idx, w0);
        OK(i1[0] < i1[1] && i1[1] < i1[2]); // ascending ids
        for (int j = 0; j < 3; j++) { // the same experts in a different order, each with its own weight
            int f = 0;
            while (idx[f] != i1[j]) f++;
            OK(w1[j] == w0[f]);
        }
        // and the op's whole FFN in ascending order == the top-k order's (same experts, same weights, 1 ulp of sum order)
        {
            Model m2;
            model_make(&m2, 64, 32, 8, 3, 1, 1, 0, 1, 1, 0, 1);
            m2.s.sort_id = 1;
            check_spec(&m2, 5, "sort-id");
            model_free(&m2);
        }
    }
    if (fails) { fprintf(stderr, "moe_test: %d failures (the pieces)\n", fails); return 1; }
    printf("moe_test: pieces ok\n");
    // 2. moe_prep_block: F32, BF16, Q8_0 and an expert's offset
    {
        float src[64 * 64];
        for (int i = 0; i < 64 * 64; i++) src[i] = rf();
        MoeMat m = { .w = { .b = (const uint8_t *)src, .type = GGML_F32 }, .rows = 32, .k = 64 };
        uint8_t *buf = malloc(moe_region(&m) + 64);
        OK(buf != NULL);
        QuantizedTensor o;
        moe_prep_block(&m, 0, 0, buf, &o);
        OK(o.f != NULL && o.type == GGML_F32 && memcmp(o.f, src, 16 * 64 * sizeof(float)) == 0);
        moe_prep_block(&m, 0, 1, buf, &o);
        OK(o.f != NULL && memcmp(o.f, src + 16 * 64, 16 * 64 * sizeof(float)) == 0); // block 1 = rows 16 ..
        moe_prep_block(&m, 1, 0, buf, &o);                                    // expert 1 = rows 32 ..
        OK(o.f != NULL && memcmp(o.f, src + 32 * 64, 16 * 64 * sizeof(float)) == 0);
        uint16_t bsrc[64 * 64];
        for (int i = 0; i < 64 * 64; i++) { uint32_t u; memcpy(&u, &src[i], 4); bsrc[i] = (uint16_t)(u >> 16); }
        MoeMat mb = m;
        mb.w.type = GGML_BF16;
        mb.w.b = (const uint8_t *)bsrc;
        moe_prep_block(&mb, 0, 0, buf, &o);
        for (int i = 0; i < 16 * 64; i++) {
            uint32_t u = (uint32_t)bsrc[i] << 16;
            float e;
            memcpy(&e, &u, 4);
            OK(memcmp(o.f + i, &e, 4) == 0);
        }
        uint8_t *q8 = malloc((size_t)32 * (64 / 32) * Q8_0_BLOCK);
        for (int r = 0; r < 32; r++)
            for (int g = 0; g < 2; g++) {
                uint8_t *blk = q8 + ((size_t)r * 2 + g) * Q8_0_BLOCK;
                uint16_t h = 0x3c00; // 1.0
                memcpy(blk, &h, 2);
                for (int i = 0; i < 32; i++) blk[2 + i] = (uint8_t)rnd();
            }
        MoeMat mq = m;
        mq.w.type = GGML_Q8_0;
        mq.w.b = q8;
        moe_prep_block(&mq, 0, 0, buf, &o);
        OK(o.q != NULL && o.s != NULL);
        for (int r = 0; r < 16 && fails < 20; r++)
            for (int i = 0; i < 64; i++) {
                size_t blk = (size_t)r * 2 + i / 32;
                OK(o.q[(size_t)r * 64 + i] == (int8_t)q8[blk * Q8_0_BLOCK + 2 + i % 32]);
                OK(o.s[(size_t)r * 2 + i / 32] == 1.0f);
            }
        free(q8);
        free(buf);
    }
    if (fails) { fprintf(stderr, "moe_test: %d failures (moe_prep_block)\n", fails); return 1; }
    printf("moe_test: moe_prep_block ok\n");
    // 2b. moe_prep_block on the quantized types: a file's blocks (in the test's own number of blocks for k = 64 / 256
    // values) repacked, then dequantized by iq_packed_row / kq_packed_row == iq_dequant_row / kq_dequant_row of the
    // same blocks, and the expert's offset (block multiples) == the same blocks of the expert's rows
    {
        static const int types[] = { GGML_IQ4_NL, GGML_Q2_0, GGML_IQ3_S, GGML_IQ3_XXS, GGML_IQ4_XS };
        for (size_t t0 = 0; t0 < sizeof(types) / sizeof(types[0]); t0++) {
            int type = types[t0], unit = lq_unit(type);
            int k = type == GGML_IQ4_NL || type == GGML_Q2_0 ? 1152 : 256; // (Inkling's ffn_down_exps: k = 1152)
            int rows = 32;                                                 // 2 experts
            size_t rb = (size_t)(k / unit) * lq_block_bytes(type);
            uint8_t *src = malloc(rb * rows);
            for (size_t i = 0; i < rb * rows; i++) src[i] = (uint8_t)rnd();
            for (int r = 0; r < rows; r++)
                for (int s = 0; s < k / unit; s++) { // (a corrupt block would fail the load: zero invalid ones)
                    uint8_t *b = src + (size_t)r * rb + (size_t)s * lq_block_bytes(type);
                    if (iq_type(type) ? !iq_block_ok(type, b) : !kq_block_ok(type, b)) memset(b, 0, (size_t)lq_block_bytes(type));
                }
            MoeMat m = { .w = { .b = src, .type = type }, .rows = 16, .k = k };
            uint8_t *buf = malloc(moe_region(&m) + 64);
            QuantizedTensor o;
            moe_prep_block(&m, 0, 0, buf, &o);
            OK(o.kp != NULL && o.act256 == 0);
            for (int r = 0; r < 16; r++) {
                float a[2048], b2[2048];
                iq_dequant_row(type, src + (size_t)r * rb, k, a);
                iq_packed_row(type, o.kp, r, k, b2);
                OK(memcmp(a, b2, (size_t)k * sizeof(float)) == 0);
                if (memcmp(a, b2, (size_t)k * sizeof(float))) fprintf(stderr, "  type %d r %d a0 %.9g b0 %.9g\n", type, r, a[0], b2[0]);
            }
            moe_prep_block(&m, 1, 0, buf, &o); // expert 1 = rows 16 ..
            for (int r = 0; r < 16; r++) {
                float a[2048], b2[2048];
                iq_dequant_row(type, src + (size_t)(16 + r) * rb, k, a);
                iq_packed_row(type, o.kp, r, k, b2);
                OK(memcmp(a, b2, (size_t)k * sizeof(float)) == 0);
            }
            free(buf);
            free(src);
        }
    }
    if (fails) { fprintf(stderr, "moe_test: %d failures (moe_prep_block, quantized)\n", fails); return 1; }
    printf("moe_test: moe_prep_block on the quantized types ok\n");
    // 3. the op: the specs x the row counts
    {
        // (fused, F32 rows in the file, no shared expert, SwiGLU, softmax, no bias)
        Model m;
        model_make(&m, 64, 32, 8, 3, 1, 0, 0, 0, 0, 0, 1);
        for (int nb = 1; nb <= 8; nb *= 7) check_spec(&m, nb, "f32-fused");
        check_spec(&m, 64, "f32-fused");
        model_free(&m);
        // (two tensors, prepared int8 rows, a shared expert, SiTU, sigmoid, a bias, no renorm)
        model_make(&m, 128, 64, 16, 4, 0, 1, 1, 1, 1, 1, 0);
        check_spec(&m, 1, "q8-two-sh-situ");
        check_spec(&m, 7, "q8-two-sh-situ");
        check_spec(&m, 64, "q8-two-sh-situ");
        model_free(&m);
        // (fused, prepared int8 rows, a shared expert, SwiGLU, sigmoid, renorm)
        model_make(&m, 96, 64, 12, 2, 1, 1, 1, 0, 1, 0, 1);
        check_spec(&m, 5, "q8-fused-sh-swish");
        model_free(&m);
        // (two tensors, F32 rows in the file, SiTU, softmax, K = 1 and K = E)
        model_make(&m, 32, 32, 4, 1, 0, 0, 0, 1, 0, 0, 1);
        check_spec(&m, 3, "f32-two-situ");
        model_free(&m);
        model_make(&m, 64, 32, 4, 4, 1, 0, 0, 0, 0, 1, 1);
        check_spec(&m, 9, "f32-fused-kE");
        model_free(&m);
        // (widen: the prepared int8 rows dequantized to F32 per 16-row block and dotted in fp32 - Inkling's arithmetic,
        // which must be the per-row dequantize-then-dot bits for every row)
        model_make(&m, 96, 64, 12, 3, 1, 1, 1, 1, 1, 1, 0);
        m.s.gu.widen = m.s.down.widen = 1;
        m.widen = 1;
        check_spec(&m, 1, "widen-fused-sh");
        check_spec(&m, 7, "widen-fused-sh");
        check_spec(&m, 64, "widen-fused-sh");
        model_free(&m);
    }
    if (fails) { fprintf(stderr, "moe_test: %d failures (the op)\n", fails); return 1; }
    printf("moe_test: the op ok\n");
#ifdef MOE_REAL_KERNELS
    // 3b. the gate the fast paths rest on, on real quantized blocks: a group's rows (the op at nb rows, through
    // iq_rows / kq_dot) give the bits of the same rows one at a time (-b 1, the GEMV) - for IQ4_NL, IQ3_S, Q4_K
    // and Q8_0 expert rows, dim = ffn = 256 (the K-quants' super-block)
    {
        static const int types[] = { GGML_IQ4_NL, GGML_Q2_0, GGML_IQ3_S }; // (Inkling's expert types; the K-quants and Q8_0 go through kq_dot / dot_q8, covered above)
        for (size_t t0 = 0; t0 < sizeof(types) / sizeof(types[0]); t0++) {
            // (the K-quant / IQ3_S super-blocks are 256 values: those types take dim = ffn = 256; IQ4_NL / Q2_0
            // take Inkling's k = 1152)
            int type = types[t0], dim = type == GGML_IQ3_S ? 256 : 1152, ffn = type == GGML_IQ3_S ? 256 : 1152, E = 6, K = 2,
                nb = 5;
            int unit = lq_unit(type);
            Model m;
            model_make(&m, dim, ffn, E, K, 1, 0, 0, 0, 1, 0, 1); // (the F32 rows: replaced by the blocks below)
            uint8_t *blk[3] = { NULL, NULL, NULL };
            int rows[3] = { 2 * ffn, ffn, dim }, cols[3] = { dim, dim, ffn };
            for (int w = 0; w < 3; w++) {
                if (w == 1) continue; // (fused)
                size_t rb = (size_t)(cols[w] / unit) * lq_block_bytes(type), total = rb * (size_t)E * rows[w];
                blk[w] = malloc(total);
                size_t bb = (size_t)lq_block_bytes(type);
                for (size_t i = 0; i < total; i++) blk[w][i] = (uint8_t)rnd();
                for (size_t i = 0; i < total / bb; i++) { // (the type's own blocks: small finite scales)
                    uint8_t *b = blk[w] + i * bb;
                    uint16_t h = 0x2800; // ~0.031
                    if (type == GGML_IQ4_NL) { memcpy(b, &h, 2); memcpy(b + 18, &h, 2); }
                    else if (type == GGML_Q2_0) memcpy(b, &h, 2);
                    else memcpy(b + bb - 2, &h, 2); // (IQ3_S: d at the super-block's end)
                }
            }
            m.s.gu.w = (QuantizedTensor) { .b = blk[0], .type = type };
            m.s.down.w = (QuantizedTensor) { .b = blk[2], .type = type };
            char tag[64];
            snprintf(tag, sizeof(tag), "kernels-%s-%d", iq_type(type) ? "iq" : "k", type);
            check_rows_only(&m, nb, tag);
            // the Inkling arithmetic on the same blocks: the op dequantizes a 16-row block once and dots in fp32 -
            // identical, bit for bit, to dequantizing every row and dotting it (the old per-row path), for every row
            {
                int dim2 = dim, nb2 = 4;
                size_t ld2 = moe_ld(dim2);
                float *x2 = calloc((size_t)nb2 * ld2, sizeof(float)), *o2 = calloc((size_t)nb2 * ld2, sizeof(float));
                for (size_t i = 0; i < (size_t)nb2 * ld2; i++) x2[i] = i % ld2 < (size_t)dim2 ? rf() : 0.0f;
                m.s.gu.widen = m.s.down.widen = 1;
                m.widen = 1;
                MoeIn in2 = { .x32 = x2, .ldx32 = (int)ld2, .xq = &(QuantizedTensor) { 0 }, .ldxq = (int)ld2,
                              .corr = NULL, .xf = NULL, .c16 = NULL };
                MoeWork wk2;
                if (moe_work_alloc(&wk2, &m.s, nb2) && run_op(&m.s, &wk2, &in2, o2, (int)ld2,1)) {
                    for (int b = 0; b < nb2; b++) { // the old path, row by row
                        float ref2[4096], y2[4096], gu2[4096], h2[2048], wrow[4096];
                        int D = m.s.dim, I = m.s.ffn;
                        size_t gb_r = moe_file_row_bytes(type, D), db_r = moe_file_row_bytes(type, I);
                        for (int i = 0; i < D; i++) ref2[i] = 0;
                        float lg2[MOE_EXPERTS_MAX];
                        moe_router_row(&m.s, x2 + (size_t)b * ld2, lg2);
                        int idx2[64];
                        float wt2[64];
                        moe_select(&m.s, lg2, idx2, wt2);
                        for (int j = 0; j < m.s.n_used; j++) {
                            int e = idx2[j];
                            const uint8_t *g = blk[0] + (size_t)e * 2 * I * gb_r;
                            for (int i = 0; i < 2 * I; i++) {
                                iq_dequant_row(type, g + (size_t)i * gb_r, D, wrow);
                                gu2[i] = moe_f32_dot(wrow, 0, x2 + (size_t)b * ld2, D);
                            }
                            for (int i = 0; i < I; i++) h2[i] = moe_act1(&m.s, gu2[i], gu2[I + i]);
                            const uint8_t *d = blk[2] + (size_t)e * D * db_r;
                            for (int i = 0; i < D; i++) {
                                iq_dequant_row(type, d + (size_t)i * db_r, I, wrow);
                                y2[i] = moe_f32_dot(wrow, 0, h2, I);
                            }
                            for (int i = 0; i < D; i++) ref2[i] = ref2[i] + wt2[j] * y2[i];
                        }
                        int nd2 = 0;
                        for (int i = 0; i < D; i++)
                            if (!same_or_nan(ref2[i], o2[(size_t)b * ld2 + i])) nd2++;
                        if (nd2) {
                            for (int i = 0; i < D; i++)
                                if (!same_or_nan(ref2[i], o2[(size_t)b * ld2 + i]))
                                    fprintf(stderr, "    i %d op %.9g ref %.9g\n", i, o2[(size_t)b * ld2 + i], ref2[i]);
                            fprintf(stderr, "  %s widen row %d: %d/%d values differ\n", tag, b, nd2, D);
                            OK(0);
                        }
                    }
                } else {
                    fprintf(stderr, "FAIL %s: widen job\n", tag);
                    fails++;
                }
                moe_work_free(&wk2);
                free(x2);
                free(o2);
            }
            for (int w = 0; w < 3; w++) free(blk[w]);
            model_free(&m);
        }
    }
    if (fails) { fprintf(stderr, "moe_test: %d failures (the op on the engine's kernels)\n", fails); return 1; }
    printf("moe_test: the op on the engine's kernels ok\n");
#endif
    // 4. the dump for tests/moe_test.py: a fixed spec (fused gate_up, prepared int8 rows: the quantization's
    // arithmetic is then the reference's too, a shared expert, SiTU, sigmoid, a bias, no renorm, 4 rows) and the
    // op's outputs, all as hexadecimal float32, for an independent numpy forward of the same flow
    if (dump) {
        Model m;
        model_make(&m, 64, 32, 8, 3, 1, 1, 1, 1, 1, 1, 0);
        MoeSpec *s = &m.s;
        int dim = s->dim, E = s->n_experts, K = s->n_used, ffn = s->ffn, nb = 4;
        size_t ld = moe_ld(dim);
        float *x = malloc((size_t)nb * ld * sizeof(float));
        for (int i = 0; i < nb * (int)ld; i++) x[i] = i % (int)ld < dim ? rf() : 0.0f;
        int8_t *xq = malloc((size_t)nb * ld);
        float *xs = malloc((size_t)nb * ld / 32 * sizeof(float));
        int32_t *corr = calloc((size_t)nb * ld / 32, sizeof(int32_t));
        for (int b = 0; b < nb; b++) t_quantize(xq + (size_t)b * ld, xs + (size_t)b * (ld / 32), x + (size_t)b * ld, dim);
        MoeIn in = { x, (int)ld, &(QuantizedTensor) { .q = xq, .s = xs }, (int)ld, corr, NULL, NULL };
        float *out = calloc((size_t)nb * ld, sizeof(float));
        MoeWork wk;
        if (!moe_work_alloc(&wk, s, nb) || !run_op(s, &wk, &in, out, (int)ld, rq_nthreads())) {
            fprintf(stderr, "moe_test: the dump's job failed\n");
            fails++;
            return 1;
        }
        FILE *f = fopen(dump, "w");
        if (!f) {
            fprintf(stderr, "moe_test: cannot write %s\n", dump);
            fails++;
            return 1;
        }
        // the spec (one key per line), then the weights and inputs (one hexadecimal float32 per line), then the
        // output rows (ditto), each group under a # line
        fprintf(f, "dim %d\nffn %d\nexperts %d\nused %d\nfused %d\nshared %d\nscore %d\nact %d\nrenorm %d\n"
                   "route_scale %a\nsitu_beta %a\nsitu_lin_beta %a\nrows %d\nq8 %d\n",
                dim, ffn, E, K, (int)s->fused, (int)s->sh, (int)s->score, (int)s->act, (int)s->renorm, s->route_scale,
                s->situ_beta, s->situ_lin_beta, nb, m.is_q8);
        struct { const char *name; float *p; size_t n; } grp[] = {
            { "router", m.router, (size_t)E * dim }, { "bias", m.bias, (size_t)E }, { "shared_gate", m.sh_gate, (size_t)dim },
            { "gate_up", m.f32[0], (size_t)E * m_rows(s, 0) * m_cols(s, 0) },
            { "down", m.f32[2], (size_t)E * m_rows(s, 2) * m_cols(s, 2) },
            { "sh_gate_up", m.shf[0], m_rows(s, 0) * m_cols(s, 0) },
            { "sh_down", m.shf[2], m_rows(s, 2) * m_cols(s, 2) },
            { "x", x, (size_t)nb * dim },
        };
        for (size_t i = 0; i < sizeof(grp) / sizeof(grp[0]); i++) {
            fprintf(f, "# %s %zu\n", grp[i].name, grp[i].n);
            if (grp[i].name[0] == 'x') { // (the input rows: the dim values of each row, the stride's padding dropped)
                for (int b = 0; b < nb; b++)
                    for (int c = 0; c < dim; c++) fprintf(f, "%a\n", x[(size_t)b * ld + c]);
            } else
                for (size_t c = 0; c < grp[i].n; c++) fprintf(f, "%a\n", grp[i].p[c]);
        }
        fprintf(f, "# sel %zu\n", (size_t)nb * K);
        for (int b = 0; b < nb; b++)
            for (int j = 0; j < K; j++) fprintf(f, "%d\n", wk.sel[(size_t)b * K + j]);
        fprintf(f, "# wt %zu\n", (size_t)nb * K);
        for (int b = 0; b < nb; b++)
            for (int j = 0; j < K; j++) fprintf(f, "%a\n", wk.wt[(size_t)b * K + j]);
        fprintf(f, "# out %zu\n", (size_t)nb * dim);
        for (int b = 0; b < nb; b++)
            for (int c = 0; c < dim; c++) fprintf(f, "%a\n", out[(size_t)b * ld + c]);
        fclose(f);
        moe_work_free(&wk);
        free(x);
        free(xq);
        free(xs);
        free(corr);
        free(out);
        model_free(&m);
        printf("moe_test: dump %s\n", dump);
    }
    if (fails) { fprintf(stderr, "moe_test: %d failures\n", fails); return 1; }
    printf("moe_test: all ok\n");
    return 0;
}
