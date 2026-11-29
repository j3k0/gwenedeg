// The MoE op on a real inkling2_loop file's weights (tests/moe_test.c's harness for the arithmetic; this checks the
// interface the forward pass will use): moe_spec_inkling's fields against the loader's structures for every layer of
// the tiny model (tests/report-np.md's tiny.gguf), the expert row addressing (moe_file_row_bytes == ink_expert_rows'
// stride) on the file's real block types, and one layer's whole FFN for one row against a reference that dequantizes
// the file's own expert blocks - the gate_up row order (0 .. I-1 the gate, I .. 2 I-1 the up), SiTU's betas, the
// sigmoid router with exp_probs_b, the top-k and the renormalized weights x 8, all on the real numbers.
//
// Usage: build/moe_ink_test [TINY_GGUF]; the default is /var/tmp/inkedeg-ref-hf/tiny-out/tiny.gguf (skipped if
// absent). Exit status 1 on a failure.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

// (rq_iq_gather / rq_actq_sim: src/internal.h declares them, model.c defines them)

#include "../src/internal.h"
#include "../src/inkling_model.h"

static int fails = 0;
#define OK(x) do { if (!(x)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); fails++; } } while (0)

// the harness's primitives (as tests/moe_test.c: the engine's kernels for the matmuls, its own quantizer, and this
// file's reference built from the same primitives)
static void t_quantize(int8_t *q, float *s, const float *x, int n) {
    for (int g = 0; g < n / GS; g++) {
        const float *xg = x + (size_t)g * GS;
        float wmax = 0;
        for (int i = 0; i < GS; i++) {
            float v = fabsf(xg[i]);
            if (v > wmax) wmax = v;
        }
        s[g] = wmax * (1.0f / 127.0f);
        if (!(wmax > 0)) {
            memset(q + (size_t)g * GS, 0, GS);
            continue;
        }
        float inv = 127.0f / wmax;
        for (int i = 0; i < GS; i++) {
            float v = xg[i] * inv;
            q[(size_t)g * GS + i] = (int8_t)(int32_t)(v + copysignf(0.49999997f, v));
        }
    }
}

static void t_prep(QuantizedTensor *qx, int k, int32_t *corr, float *xf, int32_t *c16, int b) {
#ifdef GWENEDEG_Q8X
    q8x_gemv_corr(corr + (size_t)b * (k / GS), qx->q, k, GS);
#else
    (void)corr;
#endif
#ifdef GWENEDEG_KQX
    if (c16) kqx_c16(c16 + (size_t)b * (k / 16), qx->q, k);
#else
    (void)c16;
#endif
    if (xf) kq_act_prep(xf + (size_t)b * (k / GS), qx->q, qx->s, k);
}

static void t_real_rows_mm(const QuantizedTensor *w, float *out, int ldo, const QuantizedTensor *x, int ldx,
                           const int32_t *corr, const float *xf, const int32_t *c16, int nb, int k, int i0, int i1) {
    // forward.c's rows_mm, without its RqCtx
    if (w->kp && iq_type(w->type)) {
        iq_rows(w->type, out, ldo, x->q, ldx, x->s, c16, nb, w->kp, k, i0 / 16, i1 / 16);
        return;
    }
    if (w->kp) {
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
        for (int i = i0; i < i1; i++) {
            float val = 0;
            const int8_t *wr = w->q + (size_t)i * k, *xr = x->q + (size_t)b * ldx;
            const float *ws = w->s + (size_t)i * (k / GS), *xs = x->s + (size_t)b * (ldx / GS);
            for (int j = 0; j < k; j += GS) {
                int32_t ival = 0;
                for (int jj = 0; jj < GS; jj++) ival += xr[j + jj] * wr[j + jj];
                val += ((float)ival) * ws[j / GS] * xs[j / GS];
            }
            out[(size_t)b * ldo + i] = val;
        }
}

#define MOE_ROWS_MM(c, w, out, ldo, x, ldx, corr, xf, c16, nb, k, i0, i1) \
    t_real_rows_mm((w), (out), (ldo), (x), (ldx), (corr), (xf), (c16), (nb), (k), (i0), (i1))
static void t_f32_rows(float *out, const float *w, const float *x, int k, int i0, int i1) {
    // f32_rows' arithmetic (16 lanes, then a tree)
    for (int i = i0; i < i1; i++) {
        const float *wr = w + (size_t)i * k;
        float s[16];
        for (int j = 0; j < 16; j++) s[j] = 0;
        for (int c = 0; c < k; c += 16)
            for (int j = 0; j < 16; j++) s[j] = fmaf(wr[c + j], x[c + j], s[j]); // (the op's dot: an FMA per term)
        for (int h = 8; h >= 1; h /= 2)
            for (int j = 0; j < h; j++) s[j] = s[j] + s[j + h];
        out[i] = s[0];
    }
}
#define MOE_F32_ROWS(out, w, x, k, i0, i1) t_f32_rows((out), (w), (x), (k), (i0), (i1))
#define MOE_QUANTIZE(c, qx, x, n) t_quantize((qx)->q, (qx)->s, (x), (n))
#define MOE_ACT_PREP(qx, k, corr, xf, c16, b) t_prep((qx), (k), (corr), (xf), (c16), (b))
#define MOE_QROW(t, b, ld) ((QuantizedTensor) { .q = (t)->q + (size_t)(b) * (ld), .s = (t)->s + (size_t)(b) * (ld) / GS })

#define PH_BEGIN(n_, chunk_) PH_BEGIN_U(n_, chunk_, 1)
#define PH_BEGIN_DYN(n_, chunk_) PH_BEGIN_U(n_, chunk_, 0)
#define PH_BEGIN_U(n_, chunk_, unit_) { RqIt it_ = rq_it(k_, (n_), (chunk_), (unit_), tid); int lo, hi; \
    while (rq_next(S, &it_, &lo, &hi)) {
#define PH_EPILOGUE if (rq_finish(S, &it_, hi - lo)) {
#define PH_END rq_publish(S, k_ + 1); } } rq_wait(S, ++k_); }
#define PH_END_NOEPI PH_EPILOGUE PH_END

#include "../src/moe.h"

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

static int run_op(const MoeSpec *s, MoeWork *wk, MoeIn *in, float *out, int ldo, int nt) {
    static RqSync *S;
    static int nph;
    int n = moe_phases(s);
    if (!S || nph < n) {
        free(S);
        S = calloc(1, sizeof(RqSync));
        nph = S && rq_sync_init(S, n, 8) == 0 ? n : 0;
    }
    if (!S) return 0;
    Job j = { S, s, wk, *in, out, ldo };
    rq_set_threads(nt);
    if (rq_begin(S, n, 8, nt, 1000) != 0) return 0;
    rq_parallel(worker, &j);
    return 1;
}

// the file's expert rows, dequantized, through the reference's own arithmetic (dot_q8 on quantized rows)
static void t_dot8_row(const int8_t *wq, const float *ws, const int8_t *xq, const float *xs, int k, float *out) {
    // dot_q8's arithmetic for one row
    float val = 0;
    for (int j = 0; j < k; j += GS) {
        int32_t ival = 0;
        for (int jj = 0; jj < GS; jj++) ival += xq[j + jj] * wq[j + jj];
        val += ((float)ival) * ws[j / GS] * xs[j / GS];
    }
    *out = val;
}

static void ref_mat_rows(const QuantizedTensor *t, int rpe, int k, int e, int i0, int i1, const float *h, float *out) {
    // rows i0 .. i1-1 of expert e of the file's tensor, times h, by the reference's own arithmetic: the file's blocks
    // dequantized (iq_dequant_row / kq_dequant_row: ggml's expression, in every build), then dot_q8's sum on the
    // dequantized row quantized to int8 per GS (what the op's preparation does for every type it repacks, and what
    // f32_rows / matvec_rows compute for the types that are prepared as F32 rows). This checks the op's expert
    // addressing (ink_expert_rows' stride), the gate / up row order (rows 0 .. I-1 are the gate) and the ordering of
    // the whole FFN; ggml's int8 dot on the packed blocks is iq64_test / iq_gemm_test's, and moe_test.c runs the op
    // against the generic definition on real blocks of those types.
    // (ink_row_bytes has no Q8_0 branch - no inkling2_loop file has Q8_0 experts - so the reference's own offset
    // arithmetic, moe_file_row_bytes, is used: the same value as ink_expert_rows for every type a file can have)
    size_t rb = moe_file_row_bytes(t->type, k);
    const uint8_t *rows = t->b + (size_t)e * rpe * rb;
    int8_t *hq = malloc((size_t)k);
    float *hs = malloc((size_t)k / GS * sizeof(float));
    t_quantize(hq, hs, h, k);
    float *wrow = malloc((size_t)k * sizeof(float));
    int8_t *wq = malloc((size_t)k);
    float *ws = malloc((size_t)k / GS * sizeof(float));
    int fp = t->type == GGML_F32 || t->type == GGML_BF16;
    for (int r = 0; r < i1 - i0; r++) {
        const uint8_t *row = rows + (size_t)(i0 + r) * rb;
        if (fp) { // F32 / BF16 rows: f32_rows' arithmetic on the widened row
            const float *wf;
            float *tmp = NULL;
            if (t->type == GGML_F32) wf = (const float *)row;
            else {
                tmp = malloc((size_t)k * sizeof(float));
                for (int c = 0; c < k; c++) {
                    uint32_t u = (uint32_t)kq_u16(row + 2 * c) << 16;
                    memcpy(tmp + c, &u, 4);
                }
                wf = tmp;
            }
            t_f32_rows(&out[r], wf, h, k, 0, 1);
            free(tmp);
            continue;
        }
        if (t->type == GGML_Q8_0) { // q8_0 blocks -> the int8 row + its fp32 scales
            for (int g = 0; g < k / 32; g++) {
                const uint8_t *blk = row + (size_t)g * Q8_0_BLOCK;
                ws[g] = fp16_to_f32(kq_u16(blk));
                memcpy(wq + 32 * g, blk + 2, 32);
            }
        } else {
            if (iq_type(t->type)) iq_dequant_row(t->type, row, k, wrow);
            else kq_dequant_row(t->type, row, k, wrow);
            t_quantize(wq, ws, wrow, k);
        }
        t_dot8_row(wq, ws, hq, hs, k, &out[r]);
    }
    free(hq);
    free(hs);
    free(wrow);
    free(wq);
    free(ws);
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "/var/tmp/inkedeg-ref-hf/tiny-out/tiny.gguf";
    char err[512] = "";
    RqModelOpts o = { 0 };
    o.mem = -1;
    o.no_tokenizer = 1;
    RqModel *m = rq_model_load(path, &o, err, sizeof(err));
    if (!m) {
        printf("moe_ink_test: SKIP (%s: %s)\n", path, err);
        return 0;
    }
    const InkModel *ink = m->ink;
    int dim = m->config.dim, I = ink->exp_ffn;
    OK(ink != NULL && ink->n_experts > 0);
    printf("moe_ink_test: %s, dim %d, %d experts, %d used, expert ffn %d, route scale %g, SiTU %g / %g\n", path, dim,
           ink->n_experts, ink->n_used, I, ink->route_scale, ink->situ_beta, ink->situ_lin_beta);
    rq_set_threads(2);
    for (int l = 0; l < m->config.n_layers; l++) {
        MoeSpec s = moe_spec_inkling(ink, l, dim);
        OK(moe_spec_ok(&s));
        OK(s.n_experts == ink->n_experts && s.n_used == ink->n_used && s.ffn == I && s.dim == dim);
        OK(s.fused == 1 && s.sh == 0 && s.score == MOE_SCORE_SIGMOID && s.act == MOE_ACT_SITU && s.renorm == 1);
        OK(s.route_scale == ink->route_scale);
        OK(s.router == ink->layer[l].router.p && s.router_bf16 == ink->layer[l].router.bf16);
        OK(s.sel_bias == ink->layer[l].exp_probs_b);
        // the expert addressing: the op's row bytes are ink_expert_rows' stride. (ink_row_bytes does not know Q8_0 -
        // it falls through to a K-quant block size - and no inkling2_loop file has Q8_0 experts; moe_file_row_bytes
        // does, so the two agree on every type a file's experts can be, and the op never calls the loader's helper.)
        int gt = ink->layer[l].gate_up.type;
        OK(moe_file_row_bytes(gt, dim) == (gt == GGML_Q8_0 ? (size_t)(dim / 32) * Q8_0_BLOCK : ink_row_bytes(gt, dim)));
        OK(moe_file_row_bytes(ink->layer[l].down.type, I) ==
           (ink->layer[l].down.type == GGML_Q8_0 ? (size_t)(I / 32) * Q8_0_BLOCK : ink_row_bytes(ink->layer[l].down.type, I)));
        if (gt != GGML_Q8_0) {
            const uint8_t *e1 = ink_expert_rows(&ink->layer[l].gate_up, 2 * I, dim, 1);
            OK(e1 - ink->layer[l].gate_up.b == (ptrdiff_t)((size_t)2 * I * moe_file_row_bytes(gt, dim)));
        }
    }
    if (fails) {
        fprintf(stderr, "moe_ink_test: %d failures (the spec / the addressing)\n", fails);
        rq_model_free(m);
        return 1;
    }
    printf("moe_ink_test: the spec and the expert addressing ok on every layer\n");
    // one layer's FFN for one row, against the reference over the file's own expert blocks
    for (int l = 0; l < m->config.n_layers; l += 3) {
        MoeSpec s = moe_spec_inkling(ink, l, dim);
        size_t ld = moe_ld(dim);
        float *x = calloc(ld, sizeof(float));
        for (int i = 0; i < dim; i++) x[i] = (float)((i * 37) % 101 - 50) / 23.0f;
        int8_t *xq = malloc(ld);
        float *xs = malloc(ld / GS * sizeof(float));
        t_quantize(xq, xs, x, dim);
        int32_t *corr = calloc(ld / GS, sizeof(int32_t));
        float *xf = calloc(ld / GS, sizeof(float));
        int32_t *c16 = calloc(ld / 16 + 2, sizeof(int32_t));
        MoeIn in = { .x32 = x, .ldx32 = (int)ld, .xq = &(QuantizedTensor) { .q = xq, .s = xs }, .ldxq = (int)ld,
                     .corr = corr, .xf = xf, .c16 = c16 };
        float *out = calloc(ld, sizeof(float));
        MoeWork wk;
        if (!moe_work_alloc(&wk, &s, 1) || !run_op(&s, &wk, &in, out, (int)ld, 2)) {
            fprintf(stderr, "FAIL layer %d: the job failed\n", l);
            fails++;
            continue;
        }
        // the reference: the router's logits (the F32 / BF16 rows through f32_rows' arithmetic), the top-k, the
        // renormalized weights x 8, the fused gate_up over the file's blocks, SiTU, the down projection
        float logits[MOE_EXPERTS_MAX];
        for (int e = 0; e < s.n_experts; e++)
            logits[e] = moe_f32_dot((const char *)s.router + (s.router_bf16 ? (size_t)e * dim * 2 : (size_t)e * dim * 4),
                                    s.router_bf16, x, dim);
        int idx[64];
        float wt[64];
        moe_select(&s, logits, idx, wt);
        float acc[8192];
        for (int i = 0; i < dim; i++) acc[i] = 0;
        float *gu = malloc((size_t)2 * I * sizeof(float)), *h = malloc((size_t)I * sizeof(float)),
              *y = malloc((size_t)dim * sizeof(float));
        for (int j = 0; j < s.n_used; j++) {
            int e = idx[j];
            ref_mat_rows(&ink->layer[l].gate_up, 2 * I, dim, e, 0, 2 * I, x, gu);
            for (int i = 0; i < I; i++) h[i] = moe_act1(&s, gu[i], gu[I + i]); // (the gate rows, then the up rows)
            ref_mat_rows(&ink->layer[l].down, dim, I, e, 0, dim, h, y);
            for (int i = 0; i < dim; i++) acc[i] = acc[i] + wt[j] * y[i];
        }
        int nd = 0;
        for (int i = 0; i < dim; i++)
            if (memcmp(&acc[i], &out[i], 4)) {
                if (nd < 3) fprintf(stderr, "  layer %d col %d op %.9g ref %.9g\n", l, i, out[i], acc[i]);
                nd++;
            }
        OK(nd == 0);
        printf("moe_ink_test: layer %2d, %d rows' FFN: %s (top-k %d %d %d)\n", l, 1, nd ? "DIFFER" : "identical",
               idx[0], idx[1], idx[2]);
        free(gu);
        free(h);
        free(y);
        moe_work_free(&wk);
        free(x);
        free(xq);
        free(xs);
        free(corr);
        free(xf);
        free(c16);
        free(out);
    }
    rq_model_free(m);
    if (fails) {
        fprintf(stderr, "moe_ink_test: %d failures\n", fails);
        return 1;
    }
    printf("moe_ink_test: PASS\n");
    return 0;
}
