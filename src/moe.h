/* moe.h: the MoE FFN as a shared op (FFN_MOE, PLAN-INKLING 2.3): one implementation for the three forward
 * paths (decode's one row, the small batch's grouped rows, the prefill chunks). Included by forward.c after
 * layers.h; a test harness includes it with its own MOE_* primitives (tests/moe_test.c).
 *
 * The knobs (MoeSpec):
 *   - router scoring: softmax over the experts' logits, or the sigmoid of each (Inkling, qwen35moe)
 *   - an optional selection bias: added to the score for the top-k only (the weights use the unbiased score)
 *   - top-k, ties to the LOWEST expert id
 *   - weights: the selected scores, renormalized (p / (sum + 1e-20)) or not, times a route scale
 *   - an optional shared expert, always on, with its own sigmoid gate
 *   - the activation: SwiGLU (silu(g) * u) or SiTU (4 tanh(g/4) sigmoid(g) * 25 tanh(u/25))
 *   - gate / up rows fused in one tensor (rows 0 .. I-1 gate, I .. 2I-1 up) or two tensors
 *   - expert matrices 3-D in the file (expert e's rows start at e * rows_per_expert) or one expert's
 *   - expert rows of every matmul type the kernels take (the i-quants, IQ4_NL / Q2_0, the K-quants, Q8_0),
 *     F32 / BF16 rows, prepared rows (kp / f / q + s) or the file's blocks (b: repacked per pass)
 *
 * Exactness (docs/DEVELOPMENT.md, PLAN-INKLING 2.6):
 *   - every expert output row goes through the same row-matmul primitive the dense FFN uses (MOE_ROWS_MM:
 *     rows_mm in forward.c), so a grouped GEMM row is its GEMV's bit for bit and the rows grouped with it
 *     never change its bits;
 *   - the routed experts are combined in top-k order, one contribution per (row, slot) (moe_accum);
 *   - the transcendentals have one definition each (moe_expf / moe_tanhf / moe_sigmoidf: noinline scalar
 *     functions, so the AVX-512 and the generic build make the same libm call with the same argument);
 *   - the activations are quantized per GS (quantize_act; an expert's column count need not be a multiple of
 *     256, and a prepared expert tensor gets act256 = 0);
 *   - one output is computed whole by one work item, so any thread count gives the same bits;
 *   - the phase count (moe_phases) does not depend on the routing: the slot plans come from phase 0's epilogue.
 *
 * Phases, in order (moe_phases = 6):
 *   0     per row: the router's logits, the top-k, the shared expert's gate
 *         epilogue: the slot plans (active experts, row groups), the routed sum = 0, the merged phases' item ranges
 *   1     gather: every slot's group input rows (items = the slots' groups, one phase)
 *   2     gate_up: every slot's gate / up blocks (items = the slots' (group, block) pairs)
 *   3     activation (+ quantize): every slot's compact rows
 *   4     down: every slot's output blocks, the slots applied in order per output block (a row's sum is still its
 *         top-k experts' contributions in top-k order)
 *   5     the rows out (the sum of the slots)
 *   last  the rows out: out[b * ldo + i] = the sum, i < dim
 * A group is one (slot, expert) pair: a contiguous run of the compact buffers in row order, so a sequence's
 * rows keep their order and a batch's rows are visited in ascending order everywhere.
 *
 * Speed (INK.4, each step bit-identical by construction): the expert matmuls are the row primitive (16-row
 * blocks over the group's rows: the small-batch kernel, iq_rows, or the GEMV for one row), not gemm_plan's
 * tiled GEMM; an expert's prepared rows are rebuilt per pass instead of cached; the per-slot phases can fuse.
 */
#ifndef GWENEDEG_MOE_H
#define GWENEDEG_MOE_H

// (the workers do not call the op yet - INK.3's next step is the three FFN phases on it - so its functions are
// unused in forward.c until then: MOE_UNUSED keeps -Wall quiet without lying about the code path)
#if defined(__GNUC__) || defined(__clang__)
    #define MOE_UNUSED __attribute__((unused))
#else
    #define MOE_UNUSED
#endif

#if defined(__GNUC__) && !defined(__clang__)
    #define MOE_EXACT __attribute__((optimize("fp-contract=off", "no-associative-math", "no-reciprocal-math")))
    #define MOE_SCALAR __attribute__((noinline, optimize("fp-contract=off", "no-associative-math", "no-reciprocal-math", \
                                                          "no-tree-vectorize")))
#else
    #define MOE_EXACT
    #define MOE_SCALAR
#endif

#ifndef MOE_EXPERTS_MAX
#define MOE_EXPERTS_MAX 1024 // experts at most (the router's logits and scores live on the stack)
#endif

enum { MOE_SCORE_SOFTMAX = 0, MOE_SCORE_SIGMOID }; // 0: the zero default (qwen3moe: softmax, no bias)
enum { MOE_ACT_SWIGLU = 0, MOE_ACT_SITU };         // 0: the zero default (Qwen: SwiGLU)

// The primitives: forward.c's, unless the including test defines its own before this header
#ifndef MOE_ROWS_MM
#define MOE_ROWS_MM(c, w, out, ldo, x, ldx, corr, xf, c16, nb, k, i0, i1) \
    rows_mm((c), (w), (out), (ldo), (x), (ldx), (corr), (xf), (c16), (nb), (k), (i0), (i1))
#endif
#ifndef MOE_QUANTIZE
#define MOE_QUANTIZE(c, qx, x, n) quantize((qx), (x), (n)) // (per GS: an expert's columns need not be 256-multiples)
#endif
#ifndef MOE_F32_ROWS
// The op's own F32 row dot: src/ink_kern.h's rq_dot16 (16 partial sums by column mod 16, one FMA per term, then the
// fixed tree). This is NOT forward.c's f32_rows, which keeps the product-and-sum order (no FMA; the same bits as a
// KQ_EXACT build of the naive loop): the Inkling MoE's single-row (moe_f32_dot) and multi-row paths must agree bit for
// bit, and the op's F32 rows (routers, shared expert, a tiny F32 model's experts) belong to Inkling, whose reference is
// fp32 with a cos threshold, so either order is correct as long as it is one. Qwen's ssm_alpha / ssm_beta are the only
// other F32 rows and they are f32_rows'
static MOE_EXACT MOE_UNUSED void moe_f32_rows(float *out, const float *w, const float *x, int k, int i0, int i1) { RQ_FP_EXACT
    for (int i = i0; i < i1; i++)
        out[i] = rq_dot16(w + (size_t)i * k, x, k);
}
#define MOE_F32_ROWS(out, w, x, k, i0, i1) moe_f32_rows((out), (w), (x), (k), (i0), (i1))
#endif
#ifndef MOE_ACT_PREP
#define MOE_ACT_PREP(qx, k, corr, xf, c16, b) act_prep_row((qx), (k), (corr), (xf), (c16), (b))
#endif
#ifndef MOE_QROW
#define MOE_QROW(t, b, ld) qrow((t), (b), (ld))
#endif

// ---- the transcendentals: one definition each (see the header comment)

MOE_SCALAR static float moe_expf(float x) { RQ_FP_EXACT
    return expf(x);
}
MOE_SCALAR static float moe_tanhf(float x) { RQ_FP_EXACT
    return tanhf(x);
}
MOE_SCALAR static float moe_sigmoidf(float x) { RQ_FP_EXACT
    return 1.0f / (1.0f + expf(-x));
}

// ---- the spec

typedef struct {
    QuantizedTensor w; // the type and the rows: the file's (b), or prepared (kp / q + s / f)
    int rows;          // rows per expert (a multiple of 16; the whole matrix for the shared expert)
    int k;             // columns
    int widen;         // prepare each 16-row block as F32 rows (dequantize once per block, then dot in fp32): the
                       // reference's arithmetic - dequantize a row and dot it in fp32 - with the dequantization
                       // amortized over the block's rows instead of repeated per row, and no int8 activation noise.
                       // 0: the engine's kernels on the repacked blocks (act256 = 0, per-32 activation scales)
} MoeMat;

typedef struct {
    int dim, ffn, n_experts, n_used;       // D, I, E, K
    uint8_t score, act, renorm, fused, sh; // MOE_SCORE_*, MOE_ACT_*, renormalize, gate / up fused, a shared expert
    uint8_t sort_id;                       // combine the selected experts in ascending id (HF's and Inkling's order)
    float route_scale;                     // the weights' scale (expert_weights_scale; qwen3moe: 1)
    float situ_beta, situ_lin_beta;        // SiTU's betas (the gate's / the up value's softcap)
    const void *router;                    // (n_experts, dim) rows: F32, or BF16 (uint16) if router_bf16
    int router_bf16;
    const float *sel_bias;                 // (n_experts) the selection bias, or NULL
    MoeMat gu, up, down;                   // the routed experts (gu holds the up rows too if fused)
    MoeMat sh_gu, sh_up, sh_down;          // the shared expert: rows 2 I (fused) / I / dim, prepared at load
    const float *sh_gate;                  // (dim): the shared expert's sigmoid gate
} MoeSpec;

// ---- one definition each of the pieces (the three paths share them; tests/moe_test.c checks each)

MOE_EXACT static float moe_f32_dot(const void *w, int bf16, const float *x, int k) { RQ_FP_EXACT
    // w row . x: f32_rows' arithmetic (16 lanes, then a tree), so that a BF16 row gives the bits of its exact
    // F32 widening (plan 2.6). src/ink_kern.h's rq_dot16: the same sum, in one zmm
    if (bf16) return rq_dot16_bf16((const uint16_t *)w, x, k);
    return rq_dot16((const float *)w, x, k);
}

MOE_EXACT static void moe_router_row(const MoeSpec *s, const float *x, float *logits) { RQ_FP_EXACT
    // the router's logits of one row (n_experts rows of dim values); the shared gate is one more such row
    const int dim = s->dim, E = s->n_experts, es = s->router_bf16 ? 2 : 4;
    for (int e = 0; e < E; e++)
        logits[e] = moe_f32_dot((const char *)s->router + (size_t)e * dim * es, s->router_bf16, x, dim);
}

MOE_EXACT static void moe_router_part(const MoeSpec *s, const float *x, float *logits, int e0, int e1) { RQ_FP_EXACT
    // logits[e] for e0 <= e < e1 (the router's phase splits an expert's block of 16 rows off for another thread)
    const int dim = s->dim, es = s->router_bf16 ? 2 : 4;
    for (int e = e0; e < e1; e++)
        logits[e] = moe_f32_dot((const char *)s->router + (size_t)e * dim * es, s->router_bf16, x, dim);
}

MOE_EXACT static void moe_select(const MoeSpec *s, const float *logits, int *idx, float *wt) { RQ_FP_EXACT
    // p (softmax over all experts, or the sigmoid of each), the selection on p + bias (ties: the lowest id),
    // the weights = the p of the selected experts (renormalized or not) x route_scale, in top-k order
    const int E = s->n_experts, K = s->n_used;
    float p[MOE_EXPERTS_MAX];
    if (s->score == MOE_SCORE_SOFTMAX) {
        float mx = logits[0];
        for (int e = 1; e < E; e++)
            if (logits[e] > mx) mx = logits[e];
        float sum = 0;
        for (int e = 0; e < E; e++) {
            p[e] = moe_expf(logits[e] - mx);
            sum += p[e];
        }
        for (int e = 0; e < E; e++)
            p[e] = p[e] / sum;
    } else {
        for (int e = 0; e < E; e++)
            p[e] = moe_sigmoidf(logits[e]);
    }
    char taken[MOE_EXPERTS_MAX];
    memset(taken, 0, (size_t)E);
    float wsum = 0;
    for (int j = 0; j < K; j++) {
        int bi = -1;
        float best = 0;
        for (int e = 0; e < E; e++) { // (ascending: a tie keeps the lowest id)
            if (taken[e]) continue;
            float sc = p[e] + (s->sel_bias ? s->sel_bias[e] : 0.0f);
            if (bi < 0 || sc > best) bi = e, best = sc;
        }
        taken[bi] = 1;
        idx[j] = bi;
        wt[j] = p[bi];
        wsum += p[bi];
    }
    for (int j = 0; j < K; j++)
        wt[j] = (s->renorm ? wt[j] / (wsum + 1e-20f) : wt[j]) * s->route_scale;
    if (s->sort_id) // the selected experts in ascending id (a stable insertion sort: the sum's order, report-hf 1.7)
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

MOE_EXACT static float moe_act1(const MoeSpec *s, float g, float u) { RQ_FP_EXACT
    // one pair: SwiGLU (forward.c's swiglu: silu(g) * u, the exponent clamped at -80) or SiTU
    if (s->act == MOE_ACT_SITU) {
        float bg = s->situ_beta, bu = s->situ_lin_beta;
        return (bg * moe_tanhf(g / bg) * moe_sigmoidf(g)) * (bu * moe_tanhf(u / bu));
    }
    return g * (1.0f / (1.0f + moe_expf(fminf(-g, 80.0f)))) * u;
}

MOE_EXACT static void moe_act(float *h, const float *g, const float *u, const MoeSpec *s, int n) { RQ_FP_EXACT
    for (int i = 0; i < n; i++)
        h[i] = moe_act1(s, g[i], u[i]);
}

MOE_EXACT static void moe_accum(float *acc, const float *y, float wt, int n) { RQ_FP_EXACT
    // acc += wt * y: one expert's contribution, in top-k order
    for (int i = 0; i < n; i++)
        acc[i] = acc[i] + wt * y[i];
}

// ---- the expert matrices and their preparation


static inline int moe_widen(const MoeSpec *s) {
    // the whole FFN works from F32 rows (dequantize a 16-row block once, then fp32 dots): the activations' int8
    // quantization is then unused, so the op skips it (and needs no quantized input rows at all)
    return s->gu.widen && (s->fused || s->up.widen) && s->down.widen;
}

static inline int moe_fp_type(int type) { return type == GGML_F32 || type == GGML_BF16; }

static inline size_t moe_file_row_bytes(int type, int k) {
    // bytes of one row of k values in a file
    return type == GGML_F32 ? (size_t)k * sizeof(float)
         : type == GGML_BF16 ? (size_t)k * sizeof(uint16_t)
         : type == GGML_Q8_0 ? (size_t)(k / 32) * Q8_0_BLOCK
         : (size_t)(k / lq_unit(type)) * lq_block_bytes(type);
}

static size_t moe_blk_bytes(const MoeMat *m) {
    // bytes of one 16-row block of an expert's prepared rows (0: nothing to prepare - a prepared tensor's kp / f /
    // q + s rows are read in place, at the block's own row offset)
    const QuantizedTensor *w = &m->w;
    int k = m->k;
    if (w->kp || w->f) return 0;
    if (m->widen) return w->b || w->q ? (size_t)KQ_ROWS * k * sizeof(float) : 0;
    if (!w->b) return 0;
    if (moe_fp_type(w->type)) return (size_t)KQ_ROWS * k * sizeof(float);
    if (w->type == GGML_Q8_0) return (size_t)KQ_ROWS * k + (size_t)KQ_ROWS * (k / 32) * sizeof(float);
    return (size_t)(k / lq_unit(w->type)) * lq_sb_bytes(w->type);
}

static inline size_t moe_region(const MoeMat *m) { return (moe_blk_bytes(m) + 63) / 64 * 64; }

static void moe_prep_block(const MoeMat *m, int e, int rb, uint8_t *dst, QuantizedTensor *out) {
    // 16-row block rb of expert e of m (e = -1: the whole matrix, a shared expert's), into dst as a QuantizedTensor
    // the kernels read: the block's rows are the expert's rows [rb * 16, rb * 16 + 16) at the tensor's row e * m->rows
    // + rb * 16. dst holds moe_region(m) bytes when anything must be repacked; a prepared tensor (kp / f / q + s) is
    // addressed in place at that row and dst is unused.
    const QuantizedTensor *w = &m->w;
    int k = m->k;
    *out = *w;
    out->act256 = 0; // (an expert's columns need not be a multiple of 256: the per-GS definition)
    size_t r0 = (e < 0 ? 0 : (size_t)e * m->rows) + (size_t)rb * KQ_ROWS;
    if (!moe_blk_bytes(m)) { // prepared rows: the block's offset into them
        if (w->kp) out->kp = w->kp + (r0 / KQ_ROWS) * (size_t)(k / lq_unit(w->type)) * lq_sb_bytes(w->type);
        else if (w->f) out->f = w->f + r0 * k;
        else {
            out->q = w->q + r0 * k;
            out->s = w->s + r0 * (k / GS);
        }
        return;
    }
    if (m->widen && !w->b) { // prepared int8 rows + their fp32 scales, dequantized to F32 (the same floats dot_q8 reads)
        float *f = (float *)dst;
        for (int r = 0; r < KQ_ROWS; r++)
            for (int j = 0; j < k; j++)
                f[(size_t)r * k + j] = (float)w->q[(r0 + r) * k + j] * w->s[(r0 + r) * (k / GS) + j / GS];
        out->f = f;
        out->type = GGML_F32;
        return;
    }
    const uint8_t *src = w->b + r0 * moe_file_row_bytes(w->type, k);
    if (m->widen && !moe_fp_type(w->type)) {
        // the block's 16 rows dequantized to F32 (ggml's expression, iq_dequant_row / kq_dequant_row: the functions
        // this file's reference path used row by row), then dotted in fp32 by f32_rows: one dequantization per
        // block instead of one per row, and the same bits as per-row dequantize-then-dot.
        float *f = (float *)dst;
        // (src/ink_kern.h: the block's formats vectorized, else ggml's expressions; the same values either way)
        ink_dq_rows_fast(w->type, src, moe_file_row_bytes(w->type, k), KQ_ROWS, k, f);
        out->f = f;
        out->type = GGML_F32;
        return;
    }
    if (moe_fp_type(w->type)) { // F32 / BF16 -> F32 rows (BF16: the exact widening)
        float *f = (float *)dst;
        if (w->type == GGML_BF16)
            for (size_t i = 0; i < (size_t)KQ_ROWS * k; i++) {
                uint32_t u = (uint32_t)kq_u16(src + 2 * i) << 16;
                memcpy(f + i, &u, 4);
            }
        else
            memcpy(f, src, (size_t)KQ_ROWS * k * sizeof(float));
        out->f = f;
        out->type = GGML_F32;
        return;
    }
    if (w->type == GGML_Q8_0) { // q8_0 blocks -> int8 rows + fp32 scales (dot_q8's definition in both builds)
        int8_t *q = (int8_t *)dst;
        float *sc = (float *)(dst + (size_t)KQ_ROWS * k);
        for (int r = 0; r < KQ_ROWS; r++)
            for (int g = 0; g < k / 32; g++) {
                const uint8_t *blk = src + ((size_t)r * (k / 32) + g) * Q8_0_BLOCK;
                sc[(size_t)r * (k / 32) + g] = fp16_to_f32(kq_u16(blk));
                memcpy(q + (size_t)r * k + 32 * g, blk + 2, 32);
            }
        out->q = q;
        out->s = sc;
        return;
    }
    out->kp = dst;
    if (iq_type(w->type))
        iq_pack_blocks(w->type, dst, src, 1, k);
    else
        kq_pack_blocks(w->type, dst, src, 1, k);
}

static int moe_spec_ok(const MoeSpec *s) {
    // the shapes the op takes (the loader checks the file; this is the op's own contract)
    if (s->dim < 16 || s->dim % 16 || s->ffn < 16 || s->ffn % 16 || s->dim % GS || s->ffn % GS) return 0;
    if (s->n_experts < 1 || s->n_experts > MOE_EXPERTS_MAX || s->n_used < 1 || s->n_used > s->n_experts) return 0;
    if (!s->router || (s->score != MOE_SCORE_SOFTMAX && s->score != MOE_SCORE_SIGMOID)) return 0;
    if (s->act != MOE_ACT_SWIGLU && s->act != MOE_ACT_SITU) return 0;
    if ((int)s->gu.widen + (s->fused ? 0 : (int)s->up.widen) + (int)s->down.widen != 0 &&
        !moe_widen(s)) // (all or nothing: the op skips the quantized activations only if every matrix is fp32 rows)
        return 0;
    const MoeMat *m[3] = { &s->gu, &s->up, &s->down };
    for (int i = 0; i < 3; i++) {
        if (i == 1 && s->fused) continue; // (the fused tensor holds the up rows)
        int k = i == 2 ? s->ffn : s->dim;
        int rows = i == 0 ? (s->fused ? 2 * s->ffn : s->ffn) : i == 1 ? s->ffn : s->dim;
        const QuantizedTensor *w = &m[i]->w;
        if (m[i]->k != k || m[i]->rows != rows || rows % KQ_ROWS) return 0;
        if (!(w->kp || w->f || w->q || w->b)) return 0;
        if (!moe_fp_type(w->type) && w->type != GGML_Q8_0 && k % lq_unit(w->type)) return 0;
        if (w->type == GGML_Q8_0 && k % 32) return 0;
    }
    if (s->sh) {
        const MoeMat *v[3] = { &s->sh_gu, &s->sh_up, &s->sh_down };
        for (int i = 0; i < 3; i++) {
            if (i == 1 && s->fused) continue;
            int k = i == 2 ? s->ffn : s->dim;
            int rows = i == 0 ? (s->fused ? 2 * s->ffn : s->ffn) : i == 1 ? s->ffn : s->dim;
            const QuantizedTensor *w = &v[i]->w;
            if (v[i]->k != k || v[i]->rows != rows) return 0;
            if (!(w->kp || w->f || w->q)) return 0; // (prepared at load: no per-pass repack)
        }
        if (!s->sh_gate) return 0;
    }
    return 1;
}

// ---- one pass's buffers (allocated once by the caller: one per forward context)

typedef struct {
    int nb, dim, ffn, K, E, nsh, Kx; // K: the routed slots; nsh: 1 with a shared expert (slot K)
    int maxg;                        // groups per slot at most (the plan's bound only)
    size_t ld;                       // row stride of the dim-wide buffers (a multiple of 64)
    size_t ld2;                      // row stride of hh: 2 * I
    size_t ldh;                      // row stride of hq: I
    float *hh;                       // (nb, ld2): the group's gate rows, then its up rows
    float *hact;                     // (nb, ldh): the activation
    QuantizedTensor hq;              // (nb, ldh): the activation, quantized
    int32_t *hq_corr; float *hq_xf; int32_t *hq_c16;
    float *y;                        // (nb, ld): the group's expert outputs
    float *acc;                      // (nb, ld): the routed sum, in top-k order
    float *shg;                      // (nb): the shared expert's gate
    float *rl;                       // (nb, E): the router's logits (the phase's items are 16-expert blocks)
    int *sel;                        // (nb, K): each row's experts, in top-k order
    float *wt;                       // (nb, K): their weights
    QuantizedTensor xg;              // (nb, ld): the input rows, gathered per group (quantized)
    float *xg32;                     // (nb, ld): the same, fp32 (the router's and F32 / BF16 expert rows' input)
    int32_t *xg_corr; float *xg_xf; int32_t *xg_c16;
    QuantizedTensor *gm;             // (nt, 3): the gate / up / down 16-row block a thread works on
    int *ng, *tot;                   // (Kx): groups, compact rows, of each slot
    int *pxg, *pxu, *pxr;            // (Kx + 1) each: the first item of each slot in the merged gather / gate_up /
                                     // activation phases (so those phases are one each, not one per slot)
    int *acte;                       // (Kx, E): the active experts of each slot
    int *cnt, *goff;                 // (Kx, E): rows per (slot, expert), their compact offsets
    int *rowpos, *crow;              // (Kx, nb): row -> compact index, compact index -> row
    float *rt;                       // (nt, max(dim, ffn)): a dequantized row for the formats without a fused kernel
    uint8_t *prep;                   // (nt): the prepared rows of the blocks a thread works on
    size_t poff_step;                // bytes per thread: one gate block + one up block + one down block
    int nt;                          // threads: the blocks above are per thread
} MoeWork;

static inline size_t moe_ld(int n) { return (size_t)((n + 63) / 64 * 64); } // (row strides keep vector loads in bounds)

static inline int moe_phases(const MoeSpec *s) {
    // the phases one MoE FFN adds to a worker (data-independent: the plans come from phase 0's epilogue):
    // the router, the gather / gate_up / activation of every slot (one phase each), the down of every slot (one phase,
    // the slots inside each item so a row's sum is still accumulated in top-k order) and the output rows
    return 6;
}

static size_t moe_block_bytes(const MoeSpec *s) {
    // one thread's three prepared 16-row blocks: the gate's, the up's (a fused tensor's up rows are another block of
    // it) and the down's. A shared expert's rows are prepared at load and read in place: no bytes for it.
    // So the op's weight scratch is 3 x 16 rows per thread (Inkling: 3 x 16 x 2304 values), independent of the
    // expert count, the row count and the chunk size.
    return moe_region(&s->gu) + moe_region(s->fused ? &s->gu : &s->up) + moe_region(&s->down) + 128;
}

static void moe_work_free(MoeWork *wk);

MOE_UNUSED static size_t moe_work_bytes(const MoeSpec *s, int nb) {
    // what moe_work_alloc allocates for nb rows, without allocating it (the memory estimates: model.c's
    // rq_ink_ctx_bytes, gwenedeg.h's RqModelMem). Every term is moe_work_alloc's own; 0 for a spec the op refuses
    if (!moe_spec_ok(s)) return 0;
    int dim = s->dim, ffn = s->ffn, K = s->n_used, E = s->n_experts, nsh = s->sh ? 1 : 0, Kx = K + nsh;
    size_t nbz = (size_t)(nb > 0 ? nb : 1), ld = moe_ld(dim), ld2 = 2 * moe_ld(ffn), ldh = moe_ld(ffn);
    size_t ncr = (size_t)Kx * nbz, nq = ncr * ld, nh = ncr * ldh, nh2 = ncr * ld2, ngs = nq / GS, nhg = nh / GS;
    size_t fl = nh2 + nh + 2 * nbz * ld + nq + nbz * K + nbz + nbz * E;
    size_t i32 = nhg + ngs, c32 = (nh / 16 + 1) + (nq / 16 + 1);
    size_t nin = (size_t)Kx * E * 3 + (size_t)Kx * 2 + (size_t)Kx * nbz * 2 + nbz * K + (size_t)(Kx + 1) * 3;
    int nt = rq_nthreads();
    if (nt < 1) nt = 1;
    return fl * sizeof(float) + (2 * nh + nq + 1) + i32 * sizeof(int32_t) + (nhg + ngs) * sizeof(float) +
           c32 * sizeof(int32_t) + nin * sizeof(int) + (size_t)nt * 3 * sizeof(QuantizedTensor) +
           (size_t)nt * moe_block_bytes(s) + 128 + (size_t)nt * (size_t)(dim > ffn ? dim : ffn) * sizeof(float) +
           (nhg + ngs) * sizeof(float);
}

MOE_UNUSED static int moe_work_alloc(MoeWork *wk, const MoeSpec *s, int nb) {
    // the pass's buffers for nb rows. 1, or 0 (no memory / shapes the op does not take)
    if (!moe_spec_ok(s)) return 0;
    memset(wk, 0, sizeof(*wk));
    int dim = s->dim, ffn = s->ffn, K = s->n_used, E = s->n_experts, nsh = s->sh ? 1 : 0, Kx = K + nsh;
    // a slot has at most min(rows, experts) groups (one row per expert at least: nb rows at most); the shared
    // slot: one group per 16 rows
    int maxg = nb < E ? nb : E; // (the plan's group bound; no buffer is sized by it)
    if (nsh && (nb + KQ_ROWS - 1) / KQ_ROWS > maxg) maxg = (nb + KQ_ROWS - 1) / KQ_ROWS;
    if (maxg < 1) maxg = 1;
    size_t nbz = (size_t)(nb > 0 ? nb : 1), ld = moe_ld(dim), ld2 = 2 * moe_ld(ffn), ldh = moe_ld(ffn);
    // the compact rows of every slot at once (the gather / gate_up / activation phases of all slots are one phase
    // each), so a row's compact index is its slot's base (wk->pxr) plus its offset in that slot
    size_t ncr = (size_t)Kx * nbz;
    size_t nq = ncr * ld, nh = ncr * ldh, nh2 = ncr * ld2, ngs = nq / GS, nhg = nh / GS;
    size_t fl = nh2 + nh /* hact */ + 2 * nbz * ld /* y, acc */ + nq /* xg32 */ + nbz * K /* wt */ + nbz +
                nbz * E /* the router's logits */;
    size_t i32 = nhg + ngs;
    size_t c32 = (nh / 16 + 1) + (nq / 16 + 1);
    size_t nin = (size_t)Kx * E * 3 + (size_t)Kx * 2 + (size_t)Kx * nbz * 2 + nbz * K + (size_t)(Kx + 1) * 3;
    float *f = malloc(fl * sizeof(float));
    int8_t *q = malloc(2 * nh + nq + 1);
    int32_t *i = malloc(i32 * sizeof(int32_t));
    float *sc = malloc((nhg + ngs) * sizeof(float));
    int32_t *c16 = malloc(c32 * sizeof(int32_t));
    int *ip = malloc(nin * sizeof(int));
    int nt = rq_nthreads(); // (one gate / up / down block at a time per thread)
    if (nt < 1) nt = 1;
    QuantizedTensor *gm = calloc((size_t)nt * 3, sizeof(QuantizedTensor));
    uint8_t *pr = malloc((size_t)nt * moe_block_bytes(s) + 128);
    float *rt = malloc((size_t)nt * (size_t)(dim > ffn ? dim : ffn) * sizeof(float));
    if (!f || !q || !i || !sc || !c16 || !ip || !gm || !pr || !rt) {
        free(f); free(q); free(i); free(sc); free(c16); free(ip); free(gm); free(pr); free(rt);
        return 0;
    }
    wk->nb = nb; wk->dim = dim; wk->ffn = ffn; wk->K = K; wk->E = E; wk->nsh = nsh; wk->Kx = Kx; wk->maxg = maxg;
    wk->nt = nt;
    wk->ld = ld; wk->ld2 = ld2; wk->ldh = ldh;
    wk->hh = f; f += nh2;
    wk->hact = f; f += nh;
    wk->y = f; f += nbz * ld;
    wk->acc = f; f += nbz * ld;
    wk->xg32 = f; f += nq;
    wk->wt = f; f += nbz * K;
    wk->rl = f; f += nbz * E;
    wk->shg = f;
    wk->hq.q = q; q += nh;
    wk->xg.q = q;
    wk->hq.s = sc;
    wk->xg.s = sc + nhg;
    wk->hq_corr = i; i += nhg;
    wk->xg_corr = i;
    wk->hq_c16 = c16;
    wk->xg_c16 = c16 + nh / 16 + 1;
    wk->sel = ip; ip += nbz * K;
    wk->ng = ip; ip += Kx;
    wk->tot = ip; ip += Kx;
    wk->rowpos = ip; ip += (size_t)Kx * nbz;
    wk->crow = ip; ip += (size_t)Kx * nbz;
    wk->acte = ip; ip += (size_t)Kx * E;
    wk->cnt = ip; ip += (size_t)Kx * E;
    wk->goff = ip; ip += (size_t)Kx * E;
    wk->pxg = ip; ip += Kx + 1;
    wk->pxu = ip; ip += Kx + 1;
    wk->pxr = ip; ip += Kx + 1;
    wk->gm = gm;
    wk->prep = pr;
    wk->rt = rt;
    wk->poff_step = moe_block_bytes(s);
    for (int j = 0; j < Kx; j++) {
        wk->ng[j] = 0;
        wk->tot[j] = 0;
        for (int b = 0; b < (int)nbz; b++) wk->rowpos[(size_t)j * nbz + b] = -1;
    }
    wk->hq_xf = malloc((nhg + ngs) * sizeof(float));
    wk->xg_xf = wk->hq_xf + nhg;
    if (!wk->hq_xf) { moe_work_free(wk); return 0; }
    return 1;
}

static void moe_work_free(MoeWork *wk) {
    if (!wk) return;
    free(wk->hh);      // (one allocation: hh, hact, y, acc, xg32, wt, shg)
    free(wk->hq.q);    // (one allocation: hq.q, xg.q)
    free(wk->hq.s);    // (one allocation: hq.s, xg.s)
    free(wk->hq_corr); // (one allocation: hq_corr, xg_corr)
    free(wk->hq_c16);  // (one allocation: hq_c16, xg_c16)
    free(wk->hq_xf);   // (one allocation: hq_xf, xg_xf)
    free(wk->sel);     // (one allocation: sel, ng, tot, rowpos, crow, acte, cnt, goff)
    free(wk->gm);
    free(wk->prep);
    free(wk->rt);
    memset(wk, 0, sizeof(*wk));
}

// ---- the input rows of one pass

typedef struct {
    const float *x32;    // the fp32 rows (the router's, F32 / BF16 expert rows' input), row b at x32 + b * ldx32
    int ldx32;
    QuantizedTensor *xq; // the quantized rows (the expert matmuls), row b at xq->q + b * ldxq
    int ldxq;
    const int32_t *corr; // their activation prep (act_prep_row), per row (k / GS, k / 16)
    const float *xf;
    const int32_t *c16;
} MoeIn;

// ---- the op

static void moe_plan(MoeWork *wk) {
    // phase 0's epilogue: per routed slot, its active experts, each expert's run of rows (compact order: by
    // row) and each row's compact index; the shared slot's 16-row chunks; the routed sum = 0. O(K nb + K E)
    int nb = wk->nb, K = wk->K, E = wk->E;
    memset(wk->acc, 0, (size_t)(nb > 0 ? nb : 1) * wk->ld * sizeof(float));
    for (int j = 0; j < K; j++) {
        int o = 0;
        wk->ng[j] = 0;
        for (int e = 0; e < E; e++)
            wk->cnt[(size_t)j * E + e] = 0;
        for (int b = 0; b < nb; b++)
            wk->cnt[(size_t)j * E + wk->sel[(size_t)b * K + j]]++;
        for (int e = 0; e < E; e++) {
            if (!wk->cnt[(size_t)j * E + e]) continue;
            wk->acte[(size_t)j * E + wk->ng[j]++] = e;
            wk->goff[(size_t)j * E + e] = o;
            o += wk->cnt[(size_t)j * E + e];
        }
        wk->tot[j] = o;
        for (int b = 0; b < nb; b++) {
            int e = wk->sel[(size_t)b * K + j], c = wk->goff[(size_t)j * E + e]++;
            wk->rowpos[(size_t)j * nb + b] = c;
            wk->crow[(size_t)j * nb + c] = b;
        }
        for (int a = 0; a < wk->ng[j]; a++) { // (goff back to each expert's first row)
            int e = wk->acte[(size_t)j * E + a];
            wk->goff[(size_t)j * E + e] -= wk->cnt[(size_t)j * E + e];
        }
    }
    if (wk->nsh) { // the shared expert: every row, in groups of 16 rows (prepared once at load)
        int j = K, ng = (nb + KQ_ROWS - 1) / KQ_ROWS;
        wk->ng[j] = ng;
        wk->tot[j] = nb;
        for (int a = 0; a < ng; a++) wk->acte[(size_t)j * E + a] = 0;
        for (int b = 0; b < nb; b++) {
            wk->rowpos[(size_t)j * nb + b] = b;
            wk->crow[(size_t)j * nb + b] = b;
        }
    }
}

static void moe_prefix(MoeWork *wk) {
    // the merged phases' item ranges: slot j owns the items [px[j], px[j + 1]) of the gather (one per group), the
    // gate_up (one per (group, block)) and the activation (one per compact row) phases
    int Kx = wk->Kx, nbg = wk->ffn / KQ_ROWS, g = 0, u = 0, r = 0;
    for (int j = 0; j < Kx; j++) {
        wk->pxg[j] = g;
        wk->pxu[j] = u;
        wk->pxr[j] = r;
        g += wk->ng[j];
        u += wk->ng[j] * nbg;
        r += wk->tot[j];
    }
    wk->pxg[Kx] = g;
    wk->pxu[Kx] = u;
    wk->pxr[Kx] = r;
}

static inline int moe_slot_of(const int *px, int Kx, int it) {
    // the slot that owns item it (Kx <= 8: a scan is cheaper than a search)
    int j = 0;
    while (j + 1 < Kx && px[j + 1] <= it) j++;
    return j;
}

static inline void moe_group(const MoeWork *wk, int j, int o, int *e, int *c0, int *n) {
    // group o of slot j: its expert (e < 0: the shared expert), its first compact row, its rows
    int E = wk->E;
    if (j < wk->K) {
        int ex = wk->acte[(size_t)j * E + o];
        *e = ex;
        *c0 = wk->goff[(size_t)j * E + ex];
        *n = wk->cnt[(size_t)j * E + ex];
        return;
    }
    *e = -1;
    *c0 = o * KQ_ROWS;
    *n = wk->nb - *c0 < KQ_ROWS ? wk->nb - *c0 : KQ_ROWS;
}

static inline void moe_prep_row(QuantizedTensor *base, int ld, int k, int32_t *corr, float *xf, int32_t *c16, int b) {
    // the activation prep of row b of a batched quantized buffer (row stride ld), as layers.h's act_prep_row
    QuantizedTensor r = MOE_QROW(base, b, ld);
    (void)r;
    MOE_ACT_PREP(&r, k, corr, xf, c16, b);
}

typedef struct {
    QuantizedTensor x;   // the activation rows (row b at x.q + b * ldx / its scales)
    int ldx;
    const float *x32;    // the same rows, fp32 (F32 / BF16 weights)
    int ldx32;
    const int32_t *corr, *c16;
    const float *xf;     // their activation prep
    int nb;              // rows, from row `b0` of the buffers on
    int b0;
} MoeRows;

static void moe_mat_rows(void *ctx, const QuantizedTensor *w, float *out, int ldo, const MoeRows *r, int k, int i0, int i1) {
    // out[b * ldo + i] = w row i . the activation row b0 + b, i0 <= i < i1, b < nb: rows_mm (the dense FFN's, so the
    // GEMV's bits), or for F32 / BF16 weights f32_rows on the fp32 rows (forward.c's path for f matrices). The group's
    // rows are a contiguous run of the buffers from r->b0: rows_mm reads rows 0 .. nb - 1 of what it is given.
    int nb = r->nb, kq = k / GS;
    if (w->f) {
        for (int b = 0; b < nb; b++)
            MOE_F32_ROWS(out + (size_t)b * ldo, w->f, r->x32 + (size_t)(r->b0 + b) * r->ldx32, k, i0, i1);
        return;
    }
    QuantizedTensor x = MOE_QROW((QuantizedTensor *)&r->x, r->b0, r->ldx);
    MOE_ROWS_MM(ctx, (QuantizedTensor *)w, out, ldo, &x, r->ldx, r->corr ? r->corr + (size_t)r->b0 * kq : NULL,
                r->xf ? r->xf + (size_t)r->b0 * kq : NULL,
                r->c16 ? r->c16 + (size_t)r->b0 * (k / 16) : NULL, nb, k, i0, i1);
}

static int moe_fused_row(const MoeMat *m, int e, int t, const float *x, float *dst, int ldo, float *tmp) {
    // dst[i] = the block's row i . x for i < KQ_ROWS, the block being (expert e, block t) of m. 1: done from the file's
    // blocks through src/ink_kern.h's fused GEMV (the dequantization never reaches memory: for a one-row group the
    // widening of the block to a 16-row f32 scratch was 8x the weights' bytes through L1/L2). 0: not a file tensor
    // (prepared rows, or a shared expert) or not the fp32-rows arithmetic the caller needs.
    const QuantizedTensor *w = &m->w;
    if (!w->b || w->f || w->kp || w->q || m->k % 32)
        return 0;
    size_t rb = moe_file_row_bytes(w->type, m->k);
    size_t r0 = (e < 0 ? 0 : (size_t)e * m->rows) + (size_t)t * KQ_ROWS;
    ink_gemv_exact(w->type, w->b + r0 * rb, rb, m->k, x, 0, dst, ldo, 1, 0, KQ_ROWS, tmp);
    return 1;
}

MOE_UNUSED static void moe_run(RqSync *S, void *ctx, const MoeSpec *s, MoeWork *wk, const MoeIn *in, float *out,
                               int ldo, int tid, int *kp, int skip) {
    // the op: moe_phases(s) phases from *kp on; out[b * ldo + i] = the MoE FFN's output of row b (i < dim).
    // ctx goes to MOE_ROWS_MM / MOE_QUANTIZE (forward.c: the RqCtx c; a test's own).
    //
    // A gate_up / down work item is (slot, group, block t): one 16-row block of the expert's matrix, prepared into
    // this thread's scratch and applied to every row of the group. So the resident weight memory is three 16-row
    // blocks per thread - independent of the expert count, the row count and the chunk size - and each item's math is
    // the GEMV's for every one of its rows (moe_mat_rows -> rows_mm; -b 1 is the same bits, tests/moe_test.c).
    //
    //   hh:  row c of the compact buffers, gate values at [c * ld2, c * ld2 + ffn), up values at + ldh
    //   the gate / up blocks: block t covers the expert's rows [t * 16, t * 16 + 16); a fused tensor keeps the up rows
    //   at [I + t * 16, I + t * 16 + 16), a two-tensor model's up tensor at the same rows as its gate block
    const int nb = wk->nb, dim = s->dim, ffn = s->ffn, K = wk->K, Kx = wk->Kx;
    const size_t ld = wk->ld, ld2 = wk->ld2, ldh = wk->ldh;
    const int nbg = ffn / KQ_ROWS; // gate (and up) blocks of one expert
    const int nbd = dim / KQ_ROWS; // down blocks
    const int wd = moe_widen(s); // (all F32 rows: no quantized activations)
    const int ub = s->fused ? ffn / KQ_ROWS : 0; // the up block's index offset: a fused tensor's up rows follow its gate's
    uint8_t *prep = wk->prep + (size_t)tid * wk->poff_step;
    QuantizedTensor *gm = wk->gm + (size_t)tid * 3; // gate, up, down: the block a thread works on
    size_t rgu = moe_region(&s->gu), rup = moe_region(s->fused ? &s->gu : &s->up);
    int k_ = *kp;
    // [the router]: the logits of every row, 16 experts at a time (one expert block of a row is one item: 48
    // applications' routers are ~1 MB each, and one thread reading one is 100 us), then the top-k in the epilogue
    {
        const int nrb = (wk->E + KQ_ROWS - 1) / KQ_ROWS;
        PH_BEGIN(nb * nrb, 1)
        for (int it = lo; it < hi; it++) {
            int b = it / nrb, rb = it % nrb, e0 = rb * KQ_ROWS, e1 = e0 + KQ_ROWS < wk->E ? e0 + KQ_ROWS : wk->E;
            moe_router_part(s, in->x32 + (size_t)b * in->ldx32, wk->rl + (size_t)b * wk->E, e0, e1);
        }
        PH_EPILOGUE
            for (int b = 0; b < nb; b++) {
                moe_select(s, wk->rl + (size_t)b * wk->E, wk->sel + (size_t)b * K, wk->wt + (size_t)b * K);
                if (s->sh)
                    wk->shg[b] = moe_sigmoidf(moe_f32_dot(s->sh_gate, 0, in->x32 + (size_t)b * in->ldx32, dim));
            }
            moe_plan(wk);
            moe_prefix(wk);
        PH_END
    }
    // [gather every slot's group input rows] (one phase: the slots' groups, their items ranged by wk->pxg)
    PH_BEGIN(wk->pxg[Kx], 1)
    for (int it = lo; it < hi && !skip; it++) {
        int j = moe_slot_of(wk->pxg, Kx, it), o = it - wk->pxg[j], e, c0, n;
        moe_group(wk, j, o, &e, &c0, &n);
        int b0 = wk->pxr[j] + c0; // (this slot's rows in the compact buffers)
        for (int c = 0; c < n; c++) {
            size_t row = (size_t)wk->crow[(size_t)j * nb + c0 + c];
            memcpy(wk->xg32 + (size_t)(b0 + c) * ld, in->x32 + row * in->ldx32, (size_t)dim * sizeof(float));
            if (wd) continue; // (fp32 rows: the quantized copies and their prep are unused)
            memcpy(wk->xg.q + (size_t)(b0 + c) * ld, in->xq->q + row * in->ldxq, (size_t)dim);
            memcpy(wk->xg.s + (size_t)(b0 + c) * (ld / GS), in->xq->s + row * (in->ldxq / GS),
                   (size_t)(dim / GS) * sizeof(float));
            moe_prep_row(&wk->xg, (int)ld, dim, wk->xg_corr, wk->xg_xf, wk->xg_c16, b0 + c);
        }
    }
    PH_END_NOEPI
    // [gate_up]: block t of the expert's gate rows and block t of its up rows, for every row of the group, all slots in
    // one phase. Both blocks come from moe_prep_block, so a row block is always read at its own rows 0 .. 15 (a file's
    // block is repacked into the thread's scratch; a prepared matrix is addressed at the block's offset).
    PH_BEGIN(wk->pxu[Kx], 1)
    for (int it = lo; it < hi && !skip; it++) {
        int j = moe_slot_of(wk->pxu, Kx, it), rel = it - wk->pxu[j], sh = j >= K;
        int o = rel / nbg, t = rel % nbg, e, c0, n;
        const MoeMat *mg = sh ? &s->sh_gu : &s->gu;
        const MoeMat *mu = sh ? (s->fused ? &s->sh_gu : &s->sh_up) : (s->fused ? &s->gu : &s->up);
        moe_group(wk, j, o, &e, &c0, &n);
        float *dst = wk->hh + (size_t)(wk->pxr[j] + c0) * ld2 + t * KQ_ROWS;
        float *rt = wk->rt + (size_t)tid * (size_t)(dim > ffn ? dim : ffn);
        if (n == 1 && wd && moe_fused_row(mg, e, t, wk->xg32 + (size_t)(wk->pxr[j] + c0) * ld, dst, (int)ld2, rt) &&
            moe_fused_row(mu, e, t + ub, wk->xg32 + (size_t)(wk->pxr[j] + c0) * ld, dst + ldh, (int)ld2, rt))
            continue;
        moe_prep_block(mg, e, t, prep, &gm[0]);
        moe_prep_block(mu, e, t + ub, prep + rgu, &gm[1]);
        MoeRows r = { .x = wk->xg, .ldx = (int)ld, .x32 = wk->xg32, .ldx32 = (int)ld, .corr = wk->xg_corr,
                      .xf = wk->xg_xf, .c16 = wk->xg_c16, .nb = n, .b0 = wk->pxr[j] + c0 };
        moe_mat_rows(ctx, &gm[0], dst, (int)ld2, &r, dim, 0, KQ_ROWS);
        moe_mat_rows(ctx, &gm[1], dst + ldh, (int)ld2, &r, dim, 0, KQ_ROWS);
    }
    PH_END_NOEPI
    // [activation + quantize per compact row of every slot] (the elementwise activation of a row is split over chunks
    // when the FFN runs on F32 rows, so one row does not serialize the phase; the int8 path keeps whole rows, its
    // quantize + prep being per row)
    if (wd) {
        const int ach = 128, nch = (ffn + ach - 1) / ach;
        PH_BEGIN(wk->pxr[Kx] * nch, 1)
        for (int it = lo; it < hi && !skip; it++) {
            int rg = it / nch, ch = it % nch, a0 = ch * ach, a1 = a0 + ach < ffn ? a0 + ach : ffn;
            float *g = wk->hh + (size_t)rg * ld2 + a0, *h = wk->hact + (size_t)rg * ldh + a0;
            moe_act(h, g, g + ldh, s, a1 - a0);
        }
        PH_END_NOEPI
    } else {
        PH_BEGIN(wk->pxr[Kx], 1)
        for (int rg = lo; rg < hi && !skip; rg++) {
            float *g = wk->hh + (size_t)rg * ld2, *h = wk->hact + (size_t)rg * ldh;
            moe_act(h, g, g + ldh, s, ffn);
            QuantizedTensor hr = MOE_QROW((QuantizedTensor *)&wk->hq, rg, (int)ldh);
            MOE_QUANTIZE(ctx, &hr, h, ffn);
            moe_prep_row(&wk->hq, (int)ldh, ffn, wk->hq_corr, wk->hq_xf, wk->hq_c16, rg);
        }
        PH_END_NOEPI
    }
    // [down]: block t of the experts' output rows, the slots applied in order (so every output element still sums its
    // top-k experts in slot order, one slot's contribution at a time). One item per output block: the slots are inside
    // it, which keeps the arithmetic and needs no barrier per slot.
    PH_BEGIN(nbd, 1)
    for (int ti = lo; ti < hi && !skip; ti++) {
        int t = ti;
        for (int j = 0; j < Kx; j++) {
            const int ng = wk->ng[j], sh = j >= K;
            // (slot K is the shared expert: one matrix per the model, prepared at load, addressed in place)
            const MoeMat *md = sh ? &s->sh_down : &s->down;
            for (int o = 0; o < ng; o++) {
                int e, c0, n;
                moe_group(wk, j, o, &e, &c0, &n);
                float *dst = wk->y + (size_t)c0 * ld + t * KQ_ROWS;
                float *rt = wk->rt + (size_t)tid * (size_t)(dim > ffn ? dim : ffn);
                if (!(n == 1 && wd && moe_fused_row(md, e, t, wk->hact + (size_t)(wk->pxr[j] + c0) * ldh, dst, (int)ld, rt))) {
                    moe_prep_block(md, e, t, prep, &gm[2]);
                    MoeRows r = { .x = wk->hq, .ldx = (int)ldh, .x32 = wk->hact, .ldx32 = (int)ldh, .corr = wk->hq_corr,
                                  .xf = wk->hq_xf, .c16 = wk->hq_c16, .nb = n, .b0 = wk->pxr[j] + c0 };
                    moe_mat_rows(ctx, &gm[2], dst, (int)ld, &r, ffn, 0, KQ_ROWS);
                }
                for (int c = 0; c < n; c++) {
                    int row = wk->crow[(size_t)j * nb + c0 + c];
                    float w = sh ? wk->shg[row] : wk->wt[(size_t)row * K + j];
                    moe_accum(wk->acc + (size_t)row * ld + t * KQ_ROWS, dst + (size_t)c * ld, w, KQ_ROWS);
                }
            }
        }
    }
    PH_END_NOEPI
    // [out]
    PH_BEGIN(nb, 1)
    for (int b = lo; b < hi; b++)
        memcpy(out + (size_t)b * ldo, wk->acc + (size_t)b * ld, (size_t)dim * sizeof(float));
    PH_END_NOEPI
    *kp = k_;
}

// ---- the architecture spec builders (the loader's structures: inkling_model.h's InkLayer for Inkling-2; a caller's
// own for qwen35moe, which is the same struct with ceil_train / a shared expert)

#include "inkling_model.h" // (InkModel / InkLayer: the Inkling-2 spec builder; needs internal.h's QuantizedTensor)

MOE_UNUSED static MoeSpec moe_spec_inkling(const InkModel *ink, int l, int dim) {
    // Inkling-2's FFN (PLAN-INKLING 1.2 item 8, report-hf.md A2-A4): the sigmoid router with exp_probs_b, the top-k
    // on p + bias, the weights renormalized, the route scale 8, the fused gate_up (rows 0 .. I-1 gate, I .. 2I-1 up),
    // SiTU with its two betas, 3-D experts (expert e's rows at e * rows_per_expert: ink_expert_rows), no shared
    // expert. The expert rows are the file's blocks: the op repacks one expert's rows per pass (moe_prep_mat).
    const InkLayer *x = &ink->layer[l];
    MoeSpec s;
    memset(&s, 0, sizeof(s));
    s.dim = dim;
    s.ffn = ink->exp_ffn;
    s.n_experts = ink->n_experts;
    s.n_used = ink->n_used;
    s.score = MOE_SCORE_SIGMOID;
    s.act = MOE_ACT_SITU;
    s.renorm = 1;
    s.fused = 1;
    s.sort_id = 1; // (ascending expert id: the order the reference and np_forward.py sum in)
    s.route_scale = ink->route_scale;
    s.situ_beta = ink->situ_beta;
    s.situ_lin_beta = ink->situ_lin_beta;
    s.router = x->router.p;
    s.router_bf16 = x->router.bf16;
    s.sel_bias = x->exp_probs_b;
    // (the expert blocks are dequantized to F32 and dotted in fp32: the verified reference's arithmetic, which keeps
    // the tiny model's routing stable - an int8 activation's 1e-4 flips top-k on it - with the dequantization
    // amortized over a block's rows. The engine's int8 kernels are `widen = 0`, for models that prefer them.)
    s.gu = (MoeMat) { .w = x->gate_up, .rows = 2 * ink->exp_ffn, .k = dim, .widen = 1 };
    s.down = (MoeMat) { .w = x->down, .rows = dim, .k = ink->exp_ffn, .widen = 1 };
    return s;
}

#endif // GWENEDEG_MOE_H
