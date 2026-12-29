/* The model (RqModel): loading a qwen3.c .bin or a GGUF file, the weights converted / repacked for the
 * kernels once (prepare_weights), the tokenizer, the chat templates. Read-only once loaded.
 * Errors anywhere in the load (corrupt or unsupported files, allocation failures) go through
 * load_fail / gguf_fail, which longjmp back to rq_model_load: it frees what was allocated so far
 * (every allocation is reachable from the model) and returns NULL with the message. */
#include "internal.h"
#include "inkling_model.h" // Inkling-2 (arch inkling2_loop): the ink_* loader below
#include "q4e_model.h"     // Qwen3.8-Flash-Next (arch qwen4exp): the q4e_* loader below
#include "m5_model.h"      // Mistral 5 / NemoChonk (arch nemochonk): the m5_* loader below
#include "q4t_kern.h"      // Q4T header validation at load
#include "q3t_kern.h"      // Q3T header validation at load
#define Q4E_REPACK_PACK_ONLY
#include "q4e_repack.h"    // lossless 16-row VNNI-tiled repackers for qwen4exp (--repack)
#undef Q4E_REPACK_PACK_ONLY
#include "safetensors.h"   // Looped-Qwen3.8-Flash-Next FP32 adapter overlay
#if !defined(_WIN32)
    #include <sys/stat.h>
    #include <errno.h>
#endif

#ifndef Q8X_BLOCK_STRIDE
#define Q8X_BLOCK_STRIDE Q8X_GROUP // (Q8P / Q8N: one 16-row block; Q8A defines two 8-row groups)
#endif

int GS = 0;
int rq_actq_sim = 0; // (forward.c quantize(): a diagnostic activation format, GWENEDEG_ACTQ_SIM; docs/v4h.md)
int rq_iq_gather = 0; // (iquants.h: the AVX-512 i-quant decode by gathers instead of VBMI, GWENEDEG_IQ_GATHER; a test switch)
static int gs_models = 0; // loaded models with weights (all of the same group size GS)

void load_fail(LoadErr *e, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(e->msg, e->len, fmt, ap);
    va_end(ap);
    longjmp(e->jb, 1);
}

#if defined _WIN32
    #include <malloc.h> // _aligned_malloc
#endif
void *alloc_big(size_t n) {
    // large zeroed 64-byte aligned buffer (repacked weights, KV cache): page-aligned anonymous
    // memory on Linux, touched lazily. No MADV_HUGEPAGE: no measurable decode gain here, and with
    // THP defrag=madvise the faults can stall on compaction (seen for the KV cache: 2-3x slower
    // prefill)
#if defined _WIN32
    void *p = _aligned_malloc(n, 64);
    if (p) memset(p, 0, n);
    return p;
#else
    void *p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? NULL : p;
#endif
}

void free_big(void *p, size_t n) {
#if defined _WIN32
    (void)n;
    _aligned_free(p);
#else
    if (p) munmap(p, n);
#endif
}

static int raw_mat_type(int type) {
    return type == GGML_Q4_0 || type == GGML_Q4_1 || type == GGML_F16;
}

static int raw_blocks_ok(int type, const uint8_t *buf, size_t nblk_or_elems) {
    // validate fp16 scales (Q4_0 / Q4_1) or fp16 weights (F16): 0 if any is inf / NaN
    int ok = 1;
    if (type == GGML_Q4_0) {
        for (size_t i = 0; i < nblk_or_elems; i++, buf += 18) {
            uint16_t h;
            memcpy(&h, buf, 2);
            ok &= (h & 0x7c00) != 0x7c00;
        }
    } else if (type == GGML_Q4_1) {
        for (size_t i = 0; i < nblk_or_elems; i++, buf += 20) {
            uint16_t hd, hm;
            memcpy(&hd, buf, 2);
            memcpy(&hm, buf + 2, 2);
            ok &= (hd & 0x7c00) != 0x7c00 && (hm & 0x7c00) != 0x7c00;
        }
    } else { // GGML_F16
        const uint16_t *h = (const uint16_t *)buf;
        for (size_t i = 0; i < nblk_or_elems; i++)
            ok &= (h[i] & 0x7c00) != 0x7c00;
    }
    return ok;
}

static int q8_from_blocks(int8_t *q, float *s, const uint8_t *blk, size_t nblk) {
    // nblk GGUF Q8_0 blocks -> 32 * nblk int8 values + nblk fp32 scales (exact); 0 if a scale is
    // inf / NaN (a corrupt file)
    int ok = 1;
    for (size_t i = 0; i < nblk; i++, blk += Q8_0_BLOCK) {
        uint16_t h;
        memcpy(&h, blk, 2);
        ok &= (h & 0x7c00) != 0x7c00;
        s[i] = fp16_to_f32(h);
        memcpy(q + 32 * i, blk + 2, 32);
    }
    return ok;
}

// ---------------------------------------------------------------------------- .bin weights

static void bin_tensors(QuantizedTensor **dst, char **ptr, int n, size_t size_each, LoadErr *e) {
    // n quantized tensors of size_each values from *ptr on (the .bin layout: int8 values, then one
    // float scale per GS values), into *dst (malloc'd)
    QuantizedTensor *res = *dst = calloc(n, sizeof(QuantizedTensor));
    if (!res) load_fail(e, "malloc failed!");
    for (int i = 0; i < n; i++) {
        res[i].q = (int8_t *)*ptr;
        *ptr += size_each;
        res[i].s = (float *)*ptr;
        *ptr += size_each / GS * sizeof(float);
        res[i].type = GGML_Q8_0;
    }
}

static void bin_map_weights(RqModel *m, const char *path, LoadErr *e) {
    // the weights of a .bin in its mapping: after the 256-byte header the norm weights (fp32), then
    // the quantized matrices (the token embeddings first; their rows are dequantized at lookup,
    // embed_row: upstream dequantized the whole table here, 622 MB of floats, ~0.3 s of page faults)
    Config *p = &m->config;
    TransformerWeights *w = &m->weights;
    size_t L = p->n_layers, dim = p->dim, hd = p->head_dim, hid = p->hidden_dim, V = p->vocab_size;
    size_t qd = (size_t)p->n_heads * hd, kvd = (size_t)p->n_kv_heads * hd;
    size_t nq = V * dim + L * (dim * qd + 2 * dim * kvd + qd * dim + 3 * dim * hid) + (p->shared_classifier ? 0 : dim * V);
    size_t need = 256 + (2 * L * dim + dim + 2 * L * hd) * sizeof(float) + nq + nq / GS * sizeof(float);
    if (need > m->file_size) load_fail(e, "File %s is truncated (%zu bytes, need %zu)", path, m->file_size, need);
    float *f = (float *)((char *)m->data + 256);
    w->rms_att_weight = f;
    f += L * dim;
    w->rms_ffn_weight = f;
    f += L * dim;
    w->rms_final_weight = f;
    f += dim;
    w->q_norm_weights = f;
    f += L * hd;
    w->k_norm_weights = f;
    f += L * hd;
    char *ptr = (char *)f;
    bin_tensors(&w->q_tokens, &ptr, 1, V * dim, e);
    bin_tensors(&w->wq, &ptr, (int)L, dim * qd, e);
    bin_tensors(&w->wk, &ptr, (int)L, dim * kvd, e);
    bin_tensors(&w->wv, &ptr, (int)L, dim * kvd, e);
    bin_tensors(&w->wo, &ptr, (int)L, qd * dim, e);
    bin_tensors(&w->w1, &ptr, (int)L, dim * hid, e);
    bin_tensors(&w->w2, &ptr, (int)L, hid * dim, e);
    bin_tensors(&w->w3, &ptr, (int)L, dim * hid, e);
    if (p->shared_classifier)
        w->wcls = w->q_tokens;
    else
        bin_tensors(&w->wcls, &ptr, 1, dim * V, e);
}

// ---------------------------------------------------------------------------- GGUF weights

static int fp_type(int type) { return type == GGML_F32 || type == GGML_F16 || type == GGML_BF16; } // (stored as F32 rows: QuantizedTensor.f)

typedef struct { QuantizedTensor *t; int n, d, k; } PrepMat; // a role of prepare_weights: n matrices (d, k)
#define PREP_MAX 80 // roles of prep_mats at most (13 + a banded classifier's bands, <= 64)
static int prep_mats(const RqModel *m, PrepMat *mt);

// ---------------------------------------------------------------------------- NariQ coded matrices (trellis.h)

static int trl_count(const Gguf *g) {
    // the coded tensors in the directory (the capacity of RqModel.trl_mats)
    int n = 0;
    for (uint64_t i = 0; i < g->n_t; i++)
        n += trl_type((int)g->t[i].type);
    return n;
}

static int pow2(int64_t v) { return v > 0 && (v & (v - 1)) == 0; }

static void trl_matrix(RqModel *m, QuantizedTensor *res, const char *name, int d, int k, int embed) {
    // a coded matrix (d, k) from the tensor directory and the metadata (no tensor data read): its codes and side
    // tensors in the mapping, its descriptor trellis.desc.<name without .weight> (nariq/FORMAT.md): the layouts this
    // file version uses (blockwise Hadamards or none, one part, no whole-slice transforms) are taken, the others refused;
    // embed: the token embedding (rows unrotated, no gathers: trl_embed_row)
    const Gguf *g = &m->gguf;
    const GgufTensor *gt = gguf_tensor(g, name);
    int64_t ver = 0;
    if (!gguf_get_int(g, "trellis.version", &ver) || ver != 1)
        gguf_fail(g, "tensor %s is NariQ-coded (TRL types 44-49), but the file has no trellis.version = 1", name);
    if (m->trl_n >= m->trl_cap) gguf_fail(g, "tensor %s: more coded tensors than in the directory", name);
    res->b = gguf_weight(g, name, gt->type, k, d);
    res->type = (int)gt->type;
    if (d % 16 || k % 32) gguf_fail(g, "coded tensor %s: shape not supported (rows a multiple of 16, columns of 32)", name);
    TrlMat *t = &m->trl_mats[m->trl_n++];
    memset(t, 0, sizeof(*t));
    t->bits = trl_bits(res->type);
    t->d = d;
    t->k = k;
    t->file = res->b;
    char base[96], key[128], side[128];
    size_t bl = strlen(name);
    if (bl < 8 || bl - 7 >= sizeof(base) || strcmp(name + bl - 7, ".weight")) gguf_fail(g, "coded tensor %s: name not <x>.weight", name);
    memcpy(base, name, bl - 7);
    base[bl - 7] = 0;
    snprintf(key, sizeof(key), "trellis.desc.%s", base);
    const GgufKV *kv = gguf_get_array(g, key, GV_I32);
    if (!kv) gguf_fail(g, "coded tensor %s: no trellis.desc metadata", name);
    int32_t a[8];
    if (kv->n != 8) gguf_fail(g, "coded tensor %s: a descriptor with several parts is not supported", name);
    memcpy(a, g->map + kv->off, sizeof(a));
    // [rows_kind, rows_block, rows_shards, cols_kind, cols_block, cols_shards, nparts, part_0]
    if (a[2] != 1 || a[5] != 1 || a[6] != 1 || a[7] != d || (a[0] != 0 && a[0] != 1) || (a[3] != 0 && a[3] != 1) ||
        (a[0] == 1 && (!pow2(a[1]) || a[1] < 16 || d % a[1])) || (a[3] == 1 && (!pow2(a[4]) || a[4] < 32 || a[4] > 4096 || k % a[4])) ||
        (embed && a[0] != 0))
        gguf_fail(g, "coded tensor %s: side transforms not supported (whole-slice Hadamards, parts, shapes)", name);
    t->rblk = a[0] ? a[1] : 0;
    t->cblk = a[3] ? a[4] : 0;
    snprintf(side, sizeof(side), "%s.trellis_s16", base);
    t->f_s16 = gguf_weight(g, side, GGML_F16, k / 16, 0);
    snprintf(side, sizeof(side), "%s.trellis_pre", base);
    t->f_pre = gguf_weight(g, side, GGML_F32, k, 0);
    snprintf(side, sizeof(side), "%s.trellis_post", base);
    t->f_post = gguf_weight(g, side, GGML_F32, d, 0);
    snprintf(side, sizeof(side), "%s.trellis_pin", base);
    if (gguf_tensor(g, side)) t->f_pin = gguf_weight(g, side, GGML_I32, k, 0);
    snprintf(side, sizeof(side), "%s.trellis_pout", base);
    if (gguf_tensor(g, side)) t->f_pout = gguf_weight(g, side, GGML_I32, d, 0);
    if (embed && (t->f_pin || t->f_pout)) gguf_fail(g, "coded embedding %s: gathers not supported", name);
    res->trl = t;
    res->ntrl = 1;
    m->trl = 1;
}

static void trl_bands(RqModel *m, int nb) {
    // a classifier in nb frequency bands (output.bandNN.weight, output.vocab_gather; trellis.lm_head_bands): the bands
    // as coded matrices (consecutive in trl_mats), the classifier wcls their container
    const Gguf *g = &m->gguf;
    TransformerWeights *w = &m->weights;
    int V = m->config.vocab_size, dim = m->config.dim, rows = 0;
    if (nb < 1 || nb > 64) gguf_fail(g, "trellis.lm_head_bands: %s bands (need 1 .. 64)", nb < 1 ? "too few" : "too many");
    m->cls_bands = calloc(nb, sizeof(QuantizedTensor));
    w->wcls = calloc(1, sizeof(QuantizedTensor));
    if (!m->cls_bands || !w->wcls) load_fail(g->err, "malloc failed!");
    m->n_bands = nb;
    for (int b = 0; b < nb; b++) {
        char name[64];
        snprintf(name, sizeof(name), "output.band%02d.weight", b);
        const GgufTensor *t = gguf_tensor(g, name);
        if (!t || !trl_type((int)t->type) || t->n_dims != 2 || t->ne[1] > (uint64_t)V) gguf_fail(g, "banded classifier: %s missing or not coded", name);
        trl_matrix(m, &m->cls_bands[b], name, (int)t->ne[1], dim, 0);
        rows += (int)t->ne[1];
        if (m->cls_bands[b].trl->f_pout) gguf_fail(g, "banded classifier: %s has an output gather", name);
    }
    if (rows != V) gguf_fail(g, "banded classifier: the bands do not hold the vocabulary%s", "");
    m->trl_vg = (const int32_t *)gguf_weight(g, "output.vocab_gather", GGML_I32, V, 0);
    *w->wcls = m->cls_bands[0];
    w->wcls->trl = m->cls_bands[0].trl;
    w->wcls->ntrl = nb;
}

static int32_t *trl_perm(RqModel *m, const void *src, int n, uint8_t *seen, const char *what) {
    // a permutation of 0 .. n-1 from the file (untrusted: checked), copied; NULL if src is NULL
    if (!src) return NULL;
    int32_t *p = malloc((size_t)n * sizeof(int32_t));
    if (!p) load_fail(m->gguf.err, "malloc failed!");
    memcpy(p, src, (size_t)n * sizeof(int32_t));
    memset(seen, 0, n);
    for (int i = 0; i < n; i++) {
        if (p[i] < 0 || p[i] >= n || seen[p[i]]) {
            free(p);
            gguf_fail(&m->gguf, "Corrupt checkpoint: a NariQ gather of %s is not a permutation", what);
        }
        seen[p[i]] = 1;
    }
    return p;
}

static void trl_load_sides(RqModel *m) {
    // the side vectors of every coded matrix, after the memory check: s16 widened, pre / post copied (finite), the
    // gathers checked; the output gather inverted into the scatter (a band's: composed with the vocab gather)
    if (!m->trl) return;
    size_t n = 0;
    for (int i = 0; i < m->trl_n; i++) {
        TrlMat *t = &m->trl_mats[i];
        n += (size_t)t->k / 16 + t->k + t->d + (t->f_pin ? t->k : 0) + (t->f_pout || m->n_bands ? t->d : 0);
    }
    float *f = m->trl_side = malloc(n * sizeof(float) + 64);
    int V = m->config.vocab_size, kmax = V;
    for (int i = 0; i < m->trl_n; i++)
        if (m->trl_mats[i].k > kmax) kmax = m->trl_mats[i].k;
    uint8_t *seen = malloc(kmax);
    int32_t *inv = m->n_bands ? malloc((size_t)V * sizeof(int32_t)) : NULL;
    if (!f || !seen || (m->n_bands && !inv)) { free(seen); free(inv); load_fail(m->gguf.err, "malloc failed!"); }
    if (inv) { // the vocab gather (logit t = banded row vg[t]) inverted: banded row r -> logit inv[r]
        int32_t *vg = trl_perm(m, m->trl_vg, V, seen, "output.vocab_gather");
        for (int t = 0; t < V; t++) inv[vg[t]] = t;
        free(vg);
    }
    int bad = 0, band0 = m->n_bands ? (int)(m->cls_bands[0].trl - m->trl_mats) : -1, boff = 0;
    for (int i = 0; i < m->trl_n; i++) {
        TrlMat *t = &m->trl_mats[i];
        float *s16 = f, *pre = s16 + t->k / 16, *post = pre + t->k;
        f = post + t->d;
        const uint16_t *h = t->f_s16;
        for (int j = 0; j < t->k / 16; j++) {
            uint16_t x;
            memcpy(&x, h + j, 2);
            s16[j] = fp16_to_f32(x);
        }
        memcpy(pre, t->f_pre, (size_t)t->k * sizeof(float));
        memcpy(post, t->f_post, (size_t)t->d * sizeof(float));
        for (int j = 0; j < t->k / 16; j++) bad |= !isfinite(s16[j]);
        for (int j = 0; j < t->k; j++) bad |= !isfinite(pre[j]);
        for (int j = 0; j < t->d; j++) bad |= !isfinite(post[j]);
        t->s16 = s16;
        t->pre = pre;
        t->post = post;
        if (t->f_pin) {
            int32_t *p = trl_perm(m, t->f_pin, t->k, seen, "an input");
            memcpy(f, p, (size_t)t->k * 4);
            free(p);
            t->pin = (const int32_t *)f;
            f += t->k;
        }
        int band = band0 >= 0 && i >= band0 && i < band0 + m->n_bands;
        if (t->f_pout || band) {
            int32_t *sc = (int32_t *)f;
            f += t->d;
            if (band) { // banded row boff + r -> its logit
                for (int r = 0; r < t->d; r++) sc[r] = inv[boff + r];
                boff += t->d;
            } else { // the file's y_final[r] = y[pout[r]]: scatter y[pout[r]] -> r
                int32_t *p = trl_perm(m, t->f_pout, t->d, seen, "an output");
                for (int r = 0; r < t->d; r++) sc[p[r]] = r;
                free(p);
            }
            t->scat = sc;
        }
    }
    free(seen);
    free(inv);
    if (bad) gguf_fail(&m->gguf, "Corrupt checkpoint: a NariQ side vector is inf or NaN%s", "");
}

static void gguf_matrix(RqModel *m, QuantizedTensor *res, const char *name, int d, int k, int f32) {
    // one matrix (d, k): Q8_0, Q3_K, Q4_K, Q5_K, Q6_K, Q2_K or an i-quant (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS,
    // IQ3_S, IQ4_XS, and the block formats IQ4_NL, Q2_0 (k % 64): iquants.h; dispatch per tensor: Q4_K_M or an IQ mix combines them within a role), or F32 / BF16 if
    // f32 (only where forward.c's fp32 path takes it: ssm_alpha / ssm_beta; BF16 is widened to F32 at load, exact: the
    // IQ3_S-mtp 27B file's), its data in the mapping (q / s / p / kp / f are set by prepare_weights); or NariQ-coded
    // (TRL1 .. TRL6: trl_matrix)
    const Gguf *g = &m->gguf;
    const GgufTensor *t = gguf_tensor(g, name);
    uint32_t type = t ? t->type : GGML_Q8_0; // (missing: gguf_weight reports it)
    if ((type == GGML_IQ4_NL || type == GGML_Q2_0) && !strcmp(name, "token_embd.weight"))
        gguf_fail(g, "tensor %s: IQ4_NL / Q2_0 token_embd is not supported (the lookup reads 256-value blocks)", name);
    if (trl_type((int)type)) {
        trl_matrix(m, res, name, d, k, 0);
        return;
    }
    if (type != GGML_Q8_0 && !raw_mat_type((int)type) &&
        type != GGML_Q3_K && type != GGML_Q4_K && type != GGML_Q5_K && type != GGML_Q6_K &&
        !iq_type((int)type) && !(f32 && fp_type((int)type))) {
        char msg[280];
        snprintf(msg, sizeof(msg), "tensor %%s has ggml type %u, need Q4_0 (2), Q4_1 (3), Q8_0 (8), F16 (1), Q2_K .. Q6_K (10 .. 14), IQ2_XXS (16), IQ2_XS (17), "
                 "IQ3_XXS (18), IQ1_S (19), IQ4_NL (20), IQ3_S (21), IQ2_S (22), IQ4_XS (23), IQ1_M (29)%s or Q2_0 (42)", type,
                 f32 ? ", F32 (0), BF16 (30)" : "");
        gguf_fail(g, msg, name);
    }
    res->b = gguf_weight(g, name, type, k, d);
    res->type = (int)type;
    if (raw_mat_type((int)type) && (k % 32 != 0 || GS != 32))
        gguf_fail(g, "tensor %s: Q4_0 / Q4_1 / F16 shape not supported (columns % 32, GS 32)", name);
    // the repacked layouts: 16-row blocks, 256-column super-blocks (IQ4_NL, Q2_0: 64; activation groups of 32)
    if (type != GGML_Q8_0 && !raw_mat_type((int)type) && !fp_type((int)type) && (d % KQ_ROWS || k % lq_unit((int)type) || GS != 32))
        gguf_fail(g, "tensor %s: K-quant / i-quant shape not supported (rows % 16, columns % 256; IQ4_NL / Q2_0: % 64)", name);
}

static void gguf_matrices(RqModel *m, QuantizedTensor **dst, int L, const int *sel, const char *fmt, int d, int k, int f32) {
    // the matrices (d, k) of layers 0..L-1 (fmt: name with the layer number, or a plain name for L = 1), those
    // with sel[l] >= 0 into (*dst)[sel[l]] (sel NULL: all, into (*dst)[l]): gguf_matrix (f32: F32 / BF16 accepted too)
    const Gguf *g = &m->gguf;
    int n = 0;
    for (int l = 0; l < L; l++)
        n += !sel || sel[l] >= 0;
    QuantizedTensor *res = *dst = calloc(n > 0 ? n : 1, sizeof(QuantizedTensor));
    if (!res) load_fail(g->err, "malloc failed!");
    for (int l0 = 0; l0 < L; l0++) {
        if (sel && sel[l0] < 0) continue;
        int l = sel ? sel[l0] : l0;
        char name[96];
        snprintf(name, sizeof(name), fmt, l0);
        gguf_matrix(m, &res[l], name, d, k, f32);
        if (res[l].type != GGML_Q8_0 && res[l].type != GGML_Q4_0 && res[l].type != GGML_Q4_1 && !fp_type(res[l].type))
            m->kq = 1;
    }
}

// ---------------------------------------------------------------------------- Inkling-2 (inkling2_loop)

static int ink_int(const Gguf *g, const char *name, int64_t lo, int64_t hi) {
    char key[96];
    snprintf(key, sizeof(key), "inkling2_loop.%s", name);
    int64_t v;
    if (!gguf_get_int(g, key, &v)) gguf_fail(g, "metadata %s missing", key);
    if (v < lo || v > hi) gguf_fail(g, "metadata %s out of range", key);
    return (int)v;
}

static float ink_float(const Gguf *g, const char *name) {
    char key[96];
    snprintf(key, sizeof(key), "inkling2_loop.%s", name);
    float v;
    if (!gguf_get_float(g, key, &v)) gguf_fail(g, "metadata %s missing", key);
    uint32_t u;
    memcpy(&u, &v, 4);
    if (!(v > 0) || (u & 0x7f800000u) == 0x7f800000u) gguf_fail(g, "metadata %s must be finite and positive", key);
    return v;
}

static void ink_config(RqModel *m) {
    // the architecture's own metadata, before model_layers builds the loop schedule. gguf_config_ink has
    // already filled the shared Config; every value used by the forward pass is required here
    const Gguf *g = &m->gguf;
    uint64_t an;
    const char *arch = gguf_get_str(g, "general.architecture", &an);
    if (!arch || an != 13 || memcmp(arch, "inkling2_loop", 13)) return;
    InkModel *ink = m->ink = calloc(1, sizeof(*ink));
    if (!ink) load_fail(g->err, "malloc failed!");
    int L = m->config.n_layers;
    ink->n_experts = ink_int(g, "expert_count", 1, 1 << 16);
    ink->n_used = ink_int(g, "expert_used_count", 1, ink->n_experts);
    ink->exp_ffn = ink_int(g, "expert_feed_forward_length", 1, 1 << 20);
    if (ink_int(g, "feed_forward_length", 1, 1 << 20) != ink->exp_ffn)
        gguf_fail(g, "inkling2_loop.feed_forward_length != expert_feed_forward_length (dense FFNs not supported)%s", NULL);
    ink->window = ink_int(g, "attention.sliding_window", 1, 1 << 20);
    ink->conv_k = ink_int(g, "shortconv.l_cache", 2, 8);
    ink->blk_size = ink_int(g, "attn_res.block_size", 1, L);
    ink->d_rel = ink_int(g, "attention.relative_length", 1, 1 << 16);
    if (m->config.n_heads > (1 << 20) / ink->d_rel) gguf_fail(g, "attention.relative_length x head_count is too large%s", NULL);
    ink->rel_ext = ink_int(g, "attention.relative_extent", 1, 1 << 20);
    ink->loop_start = ink_int(g, "loop.start", 0, L - 1);
    ink->loop_end = ink_int(g, "loop.end", ink->loop_start + 1, L);
    ink->loop_passes = ink_int(g, "loop.count", 1, 64);
    ink->gate_rank = ink_int(g, "loop.gate_rank", 1, 1 << 16);
    if (ink->loop_start % ink->blk_size || ink->loop_end % ink->blk_size)
        gguf_fail(g, "inkling2_loop.loop.start / end must be multiples of attn_res.block_size%s", NULL);
    int varying = 0;
    if (!gguf_get_bool(g, "inkling2_loop.loop.varying", &varying)) gguf_fail(g, "metadata inkling2_loop.loop.varying missing%s", NULL);
    if (varying) gguf_fail(g, "inkling2_loop.loop.varying = true is not supported (pass-specific weights)%s", NULL);
    ink->vocab_unpadded = ink_int(g, "vocab_size_unpadded", 1, m->config.vocab_size);
    if (ink_int(g, "vocab_size", 1, 1 << 24) != m->config.vocab_size)
        gguf_fail(g, "inkling2_loop.vocab_size != token_embd rows%s", NULL);
    ink->log_floor = ink_int(g, "attention.log_scale_floor", 1, 1 << 30);
    ink->log_alpha = ink_float(g, "attention.log_scale_alpha");
    ink->qk_clip = ink_float(g, "attention.qk_clip");
    ink->rel_clip = ink_float(g, "attention.relative_clip");
    ink->situ_beta = ink_float(g, "activation.situ_beta");
    ink->situ_lin_beta = ink_float(g, "activation.situ_linear_beta");
    ink->route_scale = ink_float(g, "expert_weights_scale");
    ink->softcap = ink_float(g, "final_logit_softcapping");
    const GgufKV *a = gguf_get_array(g, "inkling2_loop.attention.sliding_window_pattern", GV_BOOL);
    if (!a) gguf_fail(g, "metadata inkling2_loop.attention.sliding_window_pattern missing%s", NULL);
    if (a->n != (uint64_t)L) gguf_fail(g, "inkling2_loop.attention.sliding_window_pattern: need one value per layer%s", NULL);
    ink->sliding = malloc(L);
    ink->layer = calloc(L, sizeof(*ink->layer));
    if (!ink->sliding || !ink->layer) load_fail(g->err, "malloc failed!");
    memcpy(ink->sliding, g->map + a->off, L);
    for (int l = 0; l < L; l++) ink->sliding[l] = ink->sliding[l] != 0;
}

static const char *ink_name(char *buf, size_t n, int l, const char *role) {
    if (l >= 0) snprintf(buf, n, "blk.%d.%s", l, role);
    else snprintf(buf, n, "%s", role);
    return buf;
}

static void ink_dims(const Gguf *g, const GgufTensor *t, const char *name, int k, int d, int e) {
    int nd = e ? 3 : d ? 2 : 1;
    if ((int)t->n_dims != nd || t->ne[0] != (uint64_t)k || (d && t->ne[1] != (uint64_t)d) ||
        (e && t->ne[2] != (uint64_t)e)) {
        char msg[256];
        snprintf(msg, sizeof(msg), "tensor %%s has shape [%llu, %llu, %llu], need [%d, %d, %d]",
                 (unsigned long long)t->ne[0], (unsigned long long)t->ne[1], (unsigned long long)t->ne[2], k, d, e);
        gguf_fail(g, msg, name);
    }
    if (t->size == UINT64_MAX) gguf_fail(g, "tensor %s: rows are not a whole number of blocks", name);
}

static void ink_mat(RqModel *m, QuantizedTensor *dst, int l, const char *role, int d, int k, int fp_only, int e) {
    // a matrix in the mapping. fp_only: BF16 / F32 rows (the relative / sink / dynamic-conv projections and
    // the embedding lookup). The other matrices also take Q8_0, Q2_K .. Q6_K and every i-quant the merged
    // kernels implement; IQ4_NL / Q2_0 expert rows keep their 64-value repack unit (iquants.h)
    const Gguf *g = &m->gguf;
    char nb[96];
    const char *name = ink_name(nb, sizeof(nb), l, role);
    const GgufTensor *t = gguf_tensor(g, name);
    if (!t) gguf_fail(g, "tensor %s not found", name);
    ink_dims(g, t, name, k, d, e);
    int fp = fp_type((int)t->type);
    if (fp_only && !fp) {
        char msg[160];
        snprintf(msg, sizeof(msg), "tensor %%s has ggml type %u, need F32 (0) or BF16 (30)", t->type);
        gguf_fail(g, msg, name);
    }
    if (!fp && t->type != GGML_Q8_0 && (t->type < GGML_Q2_K || t->type > GGML_Q6_K) && !iq_type((int)t->type)) {
        char msg[220];
        snprintf(msg, sizeof(msg), "tensor %%s has ggml type %u, need F32 / BF16, Q8_0, Q2_K .. Q6_K or a supported i-quant", t->type);
        gguf_fail(g, msg, name);
    }
    if (!fp && ((t->type == GGML_Q8_0 && k % 32) ||
                (t->type != GGML_Q8_0 && (d % KQ_ROWS || k % lq_unit((int)t->type) || GS != 32))))
        gguf_fail(g, "tensor %s: quantized shape not supported (rows % 16, columns at the type's block unit)", name);
    dst->b = t->data;
    dst->type = (int)t->type;
    if (!fp && t->type != GGML_Q8_0) m->kq = 1;
}

static const uint8_t *ink_f32_src(const Gguf *g, int l, const char *role, int d, int k) {
    char nb[96];
    const char *name = ink_name(nb, sizeof(nb), l, role);
    return gguf_weight(g, name, GGML_F32, k ? k : d, k ? d : 0);
}

static void ink_f32(RqModel *m, const float **dst, int l, const char *role, int d, int k, int copy, size_t *off) {
    // an F32 tensor copied into ink->buf on the second pass; the first pass only validates and sizes it
    InkModel *ink = m->ink;
    const float *src = (const float *)ink_f32_src(&m->gguf, l, role, d, k);
    size_t n = (size_t)d * (k ? k : 1), bytes = n * sizeof(float);
    if (copy) {
        float *out = (float *)(ink->buf + *off);
        for (size_t i = 0; i < n; i++) {
            uint32_t u;
            memcpy(&u, src + i, 4);
            if ((u & 0x7f800000u) == 0x7f800000u) {
                char nb[96];
                gguf_fail(&m->gguf, "tensor %s contains inf or NaN", ink_name(nb, sizeof(nb), l, role));
            }
        }
        memcpy(out, src, bytes);
        *dst = out;
    } else *dst = src;
    *off += bytes;
}

static void ink_router(RqModel *m, InkW *dst, int l, const char *role, int d, int k, int copy, size_t *off) {
    // a router / controller matrix: F32 in the GGUF. Store BF16 iff every value is exactly bf16-representable
    // (low 16 bits zero; infinities / NaNs are rejected, never narrowed), else keep the F32 rows
    InkModel *ink = m->ink;
    const float *src = (const float *)ink_f32_src(&m->gguf, l, role, d, k);
    size_t n = (size_t)d * k;
    if (!copy) {
        dst->p = src;
        dst->bf16 = 0;
        *off += n * sizeof(float);
        return;
    }
    int bf16 = 1;
    for (size_t i = 0; i < n; i++) {
        uint32_t u;
        memcpy(&u, src + i, 4);
        if ((u & 0x7f800000u) == 0x7f800000u) {
            char nb[96];
            gguf_fail(&m->gguf, "tensor %s contains inf or NaN", ink_name(nb, sizeof(nb), l, role));
        }
        bf16 &= (u & 0xffffu) == 0;
    }
    if (bf16) {
        uint16_t *out = (uint16_t *)(ink->buf + *off);
        for (size_t i = 0; i < n; i++) {
            uint32_t u;
            memcpy(&u, src + i, 4);
            out[i] = (uint16_t)(u >> 16);
        }
        dst->p = out;
        dst->bf16 = 1;
    } else {
        memcpy(ink->buf + *off, src, n * sizeof(float));
        dst->p = ink->buf + *off;
        dst->bf16 = 0;
    }
    *off += n * sizeof(float); // (the reservation is the F32 size even when narrowed: the first pass sized it)
}

static int ink_block_ok(int type, const uint8_t *blk) {
    // this block's fp16 scale(s) are finite (kquants.h / iquants.h: prepare_weights' test, which only the families it
    // converts get). 1 for the types without a scale (F32 / BF16: ink_mat's fp_only rows and the F32 copies, whose
    // values are finite-checked where they are written)
    if (type == GGML_Q8_0) return (kq_u16(blk) & 0x7c00) != 0x7c00;
    if (iq_type(type)) return iq_block_ok(type, blk);
    if (type >= GGML_Q2_K && type <= GGML_Q6_K) return kq_block_ok(type, blk);
    return 1;
}

static void ink_check_mapped(RqModel *m) {
    // The load-time checks of a mapped Inkling file that no tensor copy performs: every application's MoE spec is one
    // the shared op takes (moe_spec_ok, which the first pass would otherwise report at inference), and the fp16 scales
    // of the mapped matrices are finite. Scales: the *first* block of each matrix and of the embedding / classifier.
    // A full scan is an 11 GB file's whole payload, so it is not done, and nothing else re-validates the mapped blocks:
    // a corrupt block past the first (a NaN scale, say) is NOT rejected -- not here, not by the forward pass -- and
    // gives NaN logits, a wrong answer, never memory unsafety. What is validated completely is what the load copies or
    // narrows (ink_f32 / ink_router, every value: the norms, the conv taps, the relative biases, the routers and
    // controllers) and every tensor's type and shape (ink_mat)
    const Gguf *g = &m->gguf;
    InkModel *ink = m->ink;
    char nb[96];
    const struct { const QuantizedTensor *t; const char *role; } first[] = { { &ink->embd, "token_embd.weight" },
                                                                            { &ink->head, "output.weight" } };
    for (size_t j = 0; j < sizeof(first) / sizeof(first[0]); j++) {
        if (!first[j].t->b || ink_block_ok(first[j].t->type, first[j].t->b)) continue;
        gguf_fail(g, "tensor %s: a weight scale (fp16 d / dmin) is inf or NaN", first[j].role);
    }
    for (int l = 0; l < m->config.n_layers; l++) {
        const InkLayer *x = &ink->layer[l];
        const QuantizedTensor *mat[] = { &x->q, &x->k, &x->v, &x->gate, &x->o, &x->rel, &x->sink_proj, &x->k_conv_proj,
                                         &x->v_conv_proj, &x->gate_up, &x->down };
        const char *roles[] = { "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight", "attn_output.weight",
                                "attn_rel.weight", "attn_sink_proj.weight", "attn_k_conv_proj.weight",
                                "attn_v_conv_proj.weight", "ffn_gate_up_exps.weight", "ffn_down_exps.weight" };
        for (size_t j = 0; j < sizeof(mat) / sizeof(mat[0]); j++) {
            if (!mat[j]->b || ink_block_ok(mat[j]->type, mat[j]->b)) continue;
            gguf_fail(g, "tensor %s: a weight scale (fp16 d / dmin) is inf or NaN",
                      ink_name(nb, sizeof(nb), l, roles[j]));
        }
        if (!rq_ink_moe_ok(m, l)) {
            char msg[220];
            snprintf(msg, sizeof(msg), "inkling2_loop layer %d: the FFN shapes are not ones the MoE op takes (dim and "
                     "expert_feed_forward_length multiples of 16 and of the group size %d; expert_count and "
                     "expert_used_count within the op's bounds)", l, GS);
            gguf_fail(g, "%s", msg);
        }
    }
}

static void ink_weights(RqModel *m, int copy) {
    // every tensor of an inkling2_loop file, from report-np.md section 1. The mapping pass validates the
    // complete directory before any tensor data is read; the copy pass reads only the F32 tensors and the
    // routers / controllers. All matrix and expert bytes stay in the mapping
    InkModel *ink = m->ink;
    const Gguf *g = &m->gguf;
    const Config *c = &m->config;
    int L = c->n_layers, D = c->dim, H = c->n_heads, KV = c->n_kv_heads, hd = c->head_dim;
    int E = ink->n_experts, I = ink->exp_ffn, R = ink->gate_rank, ck = ink->conv_k;
    size_t off = 0;
    if (copy && !(ink->buf = malloc(ink->buf_bytes ? ink->buf_bytes : 1))) load_fail(g->err, "malloc failed!");
    ink_mat(m, &ink->embd, -1, "token_embd.weight", c->vocab_size, D, 1, 0);
    ink_mat(m, &ink->head, -1, "output.weight", c->vocab_size, D, 0, 0);
    ink_f32(m, &ink->tok_norm, -1, "token_embd_norm.weight", D, 0, copy, &off);
    ink_f32(m, &ink->out_norm, -1, "output_norm.weight", D, 0, copy, &off);
    ink_f32(m, &ink->out_res_query, -1, "output_res_query.weight", D, 0, copy, &off);
    for (int l = 0; l < L; l++) {
        InkLayer *x = &ink->layer[l];
        int global = !ink->sliding[l], loop = l >= ink->loop_start && l < ink->loop_end;
        int ext = global ? ink->rel_ext : ink->window;
        ink_mat(m, &x->q, l, "attn_q.weight", H * hd, D, 0, 0);
        ink_mat(m, &x->k, l, "attn_k.weight", KV * hd, D, 0, 0);
        ink_mat(m, &x->v, l, "attn_v.weight", KV * hd, D, 0, 0);
        ink_mat(m, &x->gate, l, "attn_gate.weight", H * hd, D, 0, 0);
        ink_mat(m, &x->o, l, "attn_output.weight", D, H * hd, 0, 0);
        ink_mat(m, &x->rel, l, "attn_rel.weight", H * ink->d_rel, D, 1, 0);
        ink_mat(m, &x->sink_proj, l, "attn_sink_proj.weight", H, D, 1, 0);
        if (global) {
            ink_mat(m, &x->k_conv_proj, l, "attn_k_conv_proj.weight", KV * ck, D, 1, 0);
            ink_mat(m, &x->v_conv_proj, l, "attn_v_conv_proj.weight", KV * ck, D, 1, 0);
            ink_f32(m, &x->q_inp_norm, l, "attn_q_inp_norm.weight", D, 0, copy, &off);
            ink_f32(m, &x->k_inp_norm, l, "attn_k_inp_norm.weight", D, 0, copy, &off);
            ink_f32(m, &x->v_inp_norm, l, "attn_v_inp_norm.weight", D, 0, copy, &off);
        } else ink_f32(m, &x->attn_norm, l, "attn_norm.weight", D, 0, copy, &off);
        ink_f32(m, &x->k_conv, l, "attn_k_conv.weight", KV * hd, ck, copy, &off);
        ink_f32(m, &x->v_conv, l, "attn_v_conv.weight", KV * hd, ck, copy, &off);
        ink_f32(m, &x->post_conv, l, "attn_post_conv.weight", D, ck, copy, &off);
        ink_f32(m, &x->ffn_post_conv, l, "ffn_post_conv.weight", D, ck, copy, &off);
        ink_f32(m, &x->q_clip, l, "attn_q_clip.weight", H, hd, copy, &off);
        ink_f32(m, &x->rel_clip, l, "attn_rel_clip.weight", H, ink->d_rel, copy, &off);
        ink_f32(m, &x->rel_bias, l, "attn_rel_bias.weight", ext, ink->d_rel, copy, &off);
        if (l) ink_f32(m, &x->attn_res_query, l, "attn_res_query.weight", global ? 3 : D, global ? D : 0, copy, &off);
        ink_f32(m, &x->ffn_res_query, l, "ffn_res_query.weight", D, 0, copy, &off);
        ink_f32(m, &x->ffn_norm, l, "ffn_norm.weight", D, 0, copy, &off);
        ink_f32(m, &x->exp_probs_b, l, "exp_probs_b.bias", E, 0, copy, &off);
        ink_router(m, &x->router, l, "ffn_gate_inp.weight", E, D, copy, &off);
        if (loop) {
            static const char *ctl[4] = { "q", "k", "v", "ffn" };
            for (int j = 0; j < 4; j++) {
                char role[48];
                snprintf(role, sizeof(role), "loop_%s_ctrl_down.weight", ctl[j]);
                ink_router(m, &x->ctrl_down[j], l, role, R, 2 * D, copy, &off);
                snprintf(role, sizeof(role), "loop_%s_ctrl_forget.weight", ctl[j]);
                ink_router(m, &x->ctrl_forget[j], l, role, D, R, copy, &off);
                snprintf(role, sizeof(role), "loop_%s_ctrl_gain.weight", ctl[j]);
                ink_router(m, &x->ctrl_gain[j], l, role, D, R, copy, &off);
            }
            ink_f32(m, &x->msg_query, l, "loop_msg_query.weight", 4, D, copy, &off);
        }
        // [D, 2I, E] and [I, D, E]: expert e starts at row e * 2I / e * D (ink_expert_rows)
        ink_mat(m, &x->gate_up, l, "ffn_gate_up_exps.weight", 2 * I, D, 0, E);
        ink_mat(m, &x->down, l, "ffn_down_exps.weight", D, I, 0, E);
    }
    if (!copy) {
        ink->buf_bytes = off;
        int nw = 0, ng = 0;
        for (int l = 0; l < L; l++) ink->sliding[l] ? nw++ : ng++;
        uint64_t expected = 5 + (uint64_t)L * 20 + (L - 1) + nw + 5 * ng +
                            13 * (ink->loop_end - ink->loop_start);
        if (g->n_t != expected) {
            char detail[96];
            snprintf(detail, sizeof(detail), "file has %llu, this config needs %llu", (unsigned long long)g->n_t,
                     (unsigned long long)expected);
            gguf_fail(g, "unexpected tensor table for inkling2_loop (%s)", detail);
        }
        ink->read_mapped = ink->read_experts = 0;
        ink->read_head = ink->head.b ? gguf_tensor(g, "output.weight")->size : 0;
        for (int l = 0; l < L; l++) {
            const InkLayer *x = &ink->layer[l];
            const QuantizedTensor *mat[] = { &x->q, &x->k, &x->v, &x->gate, &x->o, &x->rel, &x->sink_proj,
                                             &x->k_conv_proj, &x->v_conv_proj };
            char nb[96];
            for (size_t j = 0; j < sizeof(mat) / sizeof(mat[0]); j++) {
                if (!mat[j]->b) continue;
                const char *roles[] = { "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight",
                                        "attn_output.weight", "attn_rel.weight", "attn_sink_proj.weight",
                                        "attn_k_conv_proj.weight", "attn_v_conv_proj.weight" };
                ink->read_mapped += gguf_tensor(g, ink_name(nb, sizeof(nb), l, roles[j]))->size;
            }
            ink->read_experts += gguf_tensor(g, ink_name(nb, sizeof(nb), l, "ffn_gate_up_exps.weight"))->size +
                                 gguf_tensor(g, ink_name(nb, sizeof(nb), l, "ffn_down_exps.weight"))->size;
        }
        ink_check_mapped(m); // (the checks no copy performs: the MoE shapes and the mapped scales)
    } else if (off != ink->buf_bytes) load_fail(g->err, "internal error: Inkling weight buffer size mismatch");
}

static void ink_free(RqModel *m) {
    if (!m->ink) return;
    free(m->ink->buf);
    free(m->ink->sliding);
    free(m->ink->layer);
    free(m->ink);
    m->ink = NULL;
}

// ------------------------------------------------------------------------ Qwen3.8-Flash-Next (qwen4exp)

static int64_t q4e_req_int(const Gguf *g, const char *name, int64_t lo, int64_t hi) {
    char key[96];
    snprintf(key, sizeof(key), "qwen4exp.%s", name);
    int64_t v = 0;
    if (!gguf_get_int(g, key, &v) || v < lo || v > hi)
        gguf_fail(g, "metadata %s missing or out of range", key);
    return v;
}

static void q4e_config(RqModel *m) {
    const Gguf *g = &m->gguf;
    uint64_t an = 0;
    const char *arch = gguf_get_str(g, "general.architecture", &an);
    if (!arch || an != 8 || memcmp(arch, "qwen4exp", 8)) return;

    Q4eModel *q = m->q4e = calloc(1, sizeof(*q));
    if (!q) load_fail(g->err, "malloc failed!");
    const int L = m->config.n_layers;

    q->hc = (int)q4e_req_int(g, "hyper_connection.count", 2, Q4E_MAX_HC);
    q->hc_lr = (int)q4e_req_int(g, "hyper_connection.low_rank", 1, 65536);
    q->n_experts = (int)q4e_req_int(g, "expert_count", 1, 1024);
    q->n_used = (int)q4e_req_int(g, "expert_used_count", 1, q->n_experts);
    q->exp_ffn = (int)q4e_req_int(g, "expert_feed_forward_length", 1, 1 << 20);
    int64_t sh_ffn = q->exp_ffn;
    gguf_get_int(g, "qwen4exp.expert_shared_feed_forward_length", &sh_ffn);
    q->shexp_ffn = (int)sh_ffn;

    q->idx_n_head = (int)q4e_req_int(g, "attention.indexer.head_count", 1, 128);
    q->idx_head_dim = (int)q4e_req_int(g, "attention.indexer.key_length", 16, 1024);
    q->idx_top_k = (int)q4e_req_int(g, "attention.indexer.top_k", 1, 1 << 20);

    q->layer = calloc((size_t)L, sizeof(Q4eLayer));
    if (!q->layer) load_fail(g->err, "malloc failed!");

    const GgufKV *rl = gguf_get_array(g, "qwen4exp.attention.recurrent_layers", GV_BOOL);
    const GgufKV *cr = gguf_get_array(g, "qwen4exp.attention.compress_ratios", GV_I32);
    for (int l = 0; l < L; l++) {
        q->layer[l].is_recr = rl && (uint64_t)l < rl->n ? (g->map[rl->off + l] != 0) : ((l + 1) % m->hy.interval != 0);
        int32_t r = 0;
        if (cr && (uint64_t)l < cr->n) memcpy(&r, g->map + cr->off + (size_t)l * 4, 4);
        q->layer[l].compress_ratio = r;
        if (r > 0) {
            if (q->idx_kpool && q->idx_kpool != r)
                gguf_fail(g, "qwen4exp: QSA layers must share one compress_ratio%s", NULL);
            q->idx_kpool = r;
        }
    }
    if (q->idx_kpool == 1 || (q->idx_kpool > 0 && q->idx_top_k % q->idx_kpool != 0))
        gguf_fail(g, "qwen4exp: invalid QSA compress_ratio vs top_k%s", NULL);

    // PLE n-gram hash embeddings (optional)
    const GgufKV *pl = gguf_get_array(g, "qwen4exp.ple.layers", GV_I32);
    if (pl && pl->n > 0) {
        q->ple_on = 1;
        for (uint64_t i = 0; i < pl->n; i++) {
            int32_t il = 0;
            memcpy(&il, g->map + pl->off + i * 4, 4);
            if (il < 0 || il >= L) gguf_fail(g, "qwen4exp.ple.layers out of range%s", NULL);
            q->layer[il].is_ple = 1;
        }
        q->ple_ngram = (int)q4e_req_int(g, "ple.ngram_size", 2, Q4E_MAX_PLE_NGRAM);
        q->ple_heads_per_ngram = (int)q4e_req_int(g, "ple.heads_per_ngram", 1, Q4E_MAX_PLE_HEADS);
        q->ple_conv_k = (int)q4e_req_int(g, "ple.conv_kernel", 1, 16);
        q->ple_eos = (int)q4e_req_int(g, "ple.eos_token_id", 0, (1 << 24));
        int64_t img = 0;
        gguf_get_int(g, "qwen4exp.ple.image_token_id", &img);
        q->ple_img = img ? (int)img : q->ple_eos;
        q->ple_head_dim = (int)q4e_req_int(g, "embedding_length_per_layer_input", 16, 4096);
        q->ple_n_heads = (q->ple_ngram - 1) * q->ple_heads_per_ngram;
        if (q->ple_n_heads > Q4E_MAX_PLE_HEADS) gguf_fail(g, "qwen4exp: too many PLE heads%s", NULL);
        q->ple_dim = q->ple_n_heads * q->ple_head_dim;

        const GgufKV *km = gguf_get_array(g, "qwen4exp.ple.layer_multipliers", GV_U64);
        const GgufKV *ko = gguf_get_array(g, "qwen4exp.ple.head_offsets", GV_U64);
        const GgufKV *kv = gguf_get_array(g, "qwen4exp.ple.head_vocab_sizes", GV_U64);
        if (!km || km->n < (uint64_t)q->ple_ngram || !ko || ko->n < (uint64_t)q->ple_n_heads ||
            !kv || kv->n < (uint64_t)q->ple_n_heads)
            gguf_fail(g, "qwen4exp: missing or short PLE hash metadata arrays%s", NULL);
        for (int i = 0; i < q->ple_ngram; i++)
            memcpy(&q->ple_mult[i], g->map + km->off + (size_t)i * 8, 8);
        for (int h = 0; h < q->ple_n_heads; h++) {
            uint64_t off_h = 0, voc_h = 0;
            memcpy(&off_h, g->map + ko->off + (size_t)h * 8, 8);
            memcpy(&voc_h, g->map + kv->off + (size_t)h * 8, 8);
            if (voc_h == 0 || off_h + voc_h > INT32_MAX)
                gguf_fail(g, "qwen4exp: PLE head range out of int32 bounds%s", NULL);
            q->ple_off[h] = (uint32_t)off_h;
            q->ple_vocab[h] = (uint32_t)voc_h;
            if ((int64_t)(off_h + voc_h) > q->ple_rows) q->ple_rows = (int64_t)(off_h + voc_h);
        }
    }
    q->ple_scale = 1.0f;
}

static int q4e_mat_opt(RqModel *m, QuantizedTensor *dst, const char *name, int d, int k, int e, int required) {
    const Gguf *g = &m->gguf;
    const GgufTensor *t = gguf_tensor(g, name);
    if (!t) {
        if (!required) { memset(dst, 0, sizeof(*dst)); return 0; }
        gguf_fail(g, "tensor %s not found", name);
    }
    int nd = e ? 3 : 2;
    if (t->n_dims != (uint32_t)nd || t->ne[0] != (uint64_t)k || t->ne[1] != (uint64_t)d || (e && t->ne[2] != (uint64_t)e)) {
        char msg[200];
        snprintf(msg, sizeof(msg), "tensor %%s has shape [%llu, %llu, %llu], need [%d, %d, %d]",
                 (unsigned long long)t->ne[0], (unsigned long long)t->ne[1],
                 (unsigned long long)(t->n_dims > 2 ? t->ne[2] : 0), k, d, e);
        gguf_fail(g, msg, name);
    }
    int fp = fp_type((int)t->type);
    if (!fp && t->type != GGML_Q8_0 && t->type != GGML_Q4_0 && t->type != GGML_Q4_1 &&
        t->type != GGML_Q5_0 && t->type != GGML_Q5_1 && t->type != GGML_MXFP4 &&
        t->type != GGML_Q4T && t->type != GGML_Q3T &&
        (t->type < GGML_Q2_K || t->type > GGML_Q6_K) && !iq_type((int)t->type)) {
        char msg[200];
        snprintf(msg, sizeof(msg), "tensor %%s has unsupported ggml type %u for qwen4exp", t->type);
        gguf_fail(g, msg, name);
    }
    if (t->size == UINT64_MAX) gguf_fail(g, "tensor %s: rows are not a whole number of blocks", name);
    if (t->type == GGML_Q4T) {
        if (!strcmp(name, "token_embd.weight"))
            gguf_fail(g, "tensor %s: Q4T is not supported for embeddings", name);
        size_t slice = q4t_tensor_bytes(d, k);
        for (int i = 0; i < (e ? e : 1); i++)
            if (!q4t_header_ok(t->data + (size_t)i * slice, (uint32_t)d, (uint32_t)k))
                gguf_fail(g, "tensor %s: invalid Q4T header (magic/version/shape/flags/LUT/reserved)", name);
    }
    if (t->type == GGML_Q3T) {
        if (!strcmp(name, "token_embd.weight"))
            gguf_fail(g, "tensor %s: Q3T is not supported for embeddings", name);
        size_t slice = q3t_tensor_bytes(d, k);
        for (int i = 0; i < (e ? e : 1); i++)
            if (!q3t_header_ok(t->data + (size_t)i * slice, (uint32_t)d, (uint32_t)k))
                gguf_fail(g, "tensor %s: invalid Q3T header (magic/version/shape/flags/LUT/reserved)", name);
    }
    dst->b = t->data;
    dst->type = (int)t->type;
    return 1;
}

static void q4e_f32(RqModel *m, const float **dst, const char *name, size_t n, int copy, size_t *off) {
    const Gguf *g = &m->gguf;
    const GgufTensor *t = gguf_tensor(g, name);
    if (!t) gguf_fail(g, "tensor %s not found", name);
    uint64_t elems = 1;
    for (uint32_t i = 0; i < t->n_dims; i++) elems *= t->ne[i];
    if (elems != (uint64_t)n) gguf_fail(g, "tensor %s: unexpected element count", name);
    if (t->type != GGML_F32 && t->type != GGML_F16 && t->type != GGML_BF16)
        gguf_fail(g, "tensor %s: expected F32/F16/BF16", name);
    *off = (*off + 63) & ~(size_t)63;
    if (copy) {
        float *p = (float *)(m->q4e->buf + *off);
        if (t->type == GGML_F32) {
            memcpy(p, t->data, n * sizeof(float));
        } else if (t->type == GGML_F16) {
            const uint16_t *h = (const uint16_t *)t->data;
            for (size_t i = 0; i < n; i++) p[i] = fp16_to_f32(h[i]);
        } else {
            const uint16_t *h = (const uint16_t *)t->data;
            for (size_t i = 0; i < n; i++) p[i] = bf16_f32(h[i]);
        }
        *dst = p;
    }
    *off += n * sizeof(float);
}

static void q4e_hc_load(RqModel *m, Q4eHc *hc, const char *pfx, int has_inject, int copy, size_t *off) {
    Q4eModel *q = m->q4e;
    int hc_dim = q->hc * m->config.dim, hc_lr = q->hc_lr;
    char nm[128];
    snprintf(nm, sizeof(nm), "%s_norm.weight", pfx);
    q4e_f32(m, &hc->norm, nm, (size_t)hc_dim, copy, off);
    snprintf(nm, sizeof(nm), "%s_up.weight", pfx);
    q4e_mat_opt(m, &hc->up, nm, hc_dim, hc_lr, 0, 1);
    hc->has_inject = has_inject;
    if (has_inject) {
        snprintf(nm, sizeof(nm), "%s_down_inject.weight", pfx);
        if (!q4e_mat_opt(m, &hc->down_inject, nm, hc_lr + q->hc, hc_dim, 0, 0)) {
            snprintf(nm, sizeof(nm), "%s_down.weight", pfx);
            q4e_mat_opt(m, &hc->down, nm, hc_lr, hc_dim, 0, 1);
            snprintf(nm, sizeof(nm), "%s_inject.weight", pfx);
            q4e_mat_opt(m, &hc->inject, nm, q->hc, hc_dim, 0, 1);
        }
    } else {
        snprintf(nm, sizeof(nm), "%s_down.weight", pfx);
        q4e_mat_opt(m, &hc->down, nm, hc_lr, hc_dim, 0, 1);
    }
}

static void q4e_load_layer(RqModel *m, Q4eLayer *L, int l, int copy, size_t *off) {
    Q4eModel *q = m->q4e;
    const Config *p = &m->config;
    const Hybrid *hy = &m->hy;
    int D = p->dim, H = p->n_heads, KV = p->n_kv_heads, hd = p->head_dim;
    int hc_dim = q->hc * D;
    char nm[128], pfx[64];

    snprintf(pfx, sizeof(pfx), "blk.%d.hc_attn", l);
    q4e_hc_load(m, &L->hc_attn, pfx, 1, copy, off);
    snprintf(pfx, sizeof(pfx), "blk.%d.hc_ffn", l);
    q4e_hc_load(m, &L->hc_ffn, pfx, 1, copy, off);

    if (L->is_recr) {
        snprintf(nm, sizeof(nm), "blk.%d.attn_qkv_gate.weight", l);
        if (!q4e_mat_opt(m, &L->wqkv_z, nm, hy->conv_dim + hy->vdim, D, 0, 0)) {
            snprintf(nm, sizeof(nm), "blk.%d.attn_qkv.weight", l);
            q4e_mat_opt(m, &L->wqkv, nm, hy->conv_dim, D, 0, 1);
            snprintf(nm, sizeof(nm), "blk.%d.attn_gate.weight", l);
            q4e_mat_opt(m, &L->wz, nm, hy->vdim, D, 0, 1);
        }
        snprintf(nm, sizeof(nm), "blk.%d.ssm_ba.weight", l);
        int has_ba = q4e_mat_opt(m, &L->wba, nm, 2 * hy->nv, D, 0, 0);
        if (!has_ba) {
            snprintf(nm, sizeof(nm), "blk.%d.ssm_beta_alpha.weight", l);
            has_ba = q4e_mat_opt(m, &L->wba, nm, 2 * hy->nv, D, 0, 0);
        }
        if (!has_ba) {
            snprintf(nm, sizeof(nm), "blk.%d.ssm_alpha.weight", l);
            q4e_mat_opt(m, &L->wa, nm, hy->nv, D, 0, 1);
            snprintf(nm, sizeof(nm), "blk.%d.ssm_beta.weight", l);
            q4e_mat_opt(m, &L->wb, nm, hy->nv, D, 0, 1);
        }
        snprintf(nm, sizeof(nm), "blk.%d.ssm_out.weight", l);
        q4e_mat_opt(m, &L->wso, nm, D, hy->vdim, 0, 1);
        snprintf(nm, sizeof(nm), "blk.%d.ssm_conv1d.weight", l);
        q4e_f32(m, &L->ssm_conv, nm, (size_t)hy->conv * hy->conv_dim, copy, off);
        snprintf(nm, sizeof(nm), "blk.%d.ssm_a", l);
        q4e_f32(m, &L->ssm_a, nm, (size_t)hy->nv, copy, off);
        snprintf(nm, sizeof(nm), "blk.%d.ssm_dt.bias", l);
        q4e_f32(m, &L->ssm_dt, nm, (size_t)hy->nv, copy, off);
        snprintf(nm, sizeof(nm), "blk.%d.ssm_norm.weight", l);
        q4e_f32(m, &L->ssm_norm, nm, (size_t)hy->dv, copy, off);
    } else {
        snprintf(nm, sizeof(nm), "blk.%d.attn_q.weight", l);
        q4e_mat_opt(m, &L->wq, nm, 2 * H * hd, D, 0, 1);
        snprintf(nm, sizeof(nm), "blk.%d.attn_k.weight", l);
        q4e_mat_opt(m, &L->wk, nm, KV * hd, D, 0, 1);
        snprintf(nm, sizeof(nm), "blk.%d.attn_v.weight", l);
        q4e_mat_opt(m, &L->wv, nm, KV * hd, D, 0, 1);
        snprintf(nm, sizeof(nm), "blk.%d.attn_output.weight", l);
        q4e_mat_opt(m, &L->wo, nm, D, H * hd, 0, 1);
        snprintf(nm, sizeof(nm), "blk.%d.attn_q_norm.weight", l);
        q4e_f32(m, &L->q_norm, nm, (size_t)hd, copy, off);
        snprintf(nm, sizeof(nm), "blk.%d.attn_k_norm.weight", l);
        q4e_f32(m, &L->k_norm, nm, (size_t)hd, copy, off);
        if (L->compress_ratio > 0) {
            snprintf(nm, sizeof(nm), "blk.%d.indexer.q_proj.weight", l);
            q4e_mat_opt(m, &L->idx_q, nm, q->idx_n_head * q->idx_head_dim, D, 0, 1);
            snprintf(nm, sizeof(nm), "blk.%d.indexer.k_proj.weight", l);
            q4e_mat_opt(m, &L->idx_k, nm, q->idx_head_dim, D, 0, 1);
            snprintf(nm, sizeof(nm), "blk.%d.indexer.q_norm.weight", l);
            q4e_f32(m, &L->idx_q_norm, nm, (size_t)q->idx_head_dim, copy, off);
            snprintf(nm, sizeof(nm), "blk.%d.indexer.k_norm.weight", l);
            q4e_f32(m, &L->idx_k_norm, nm, (size_t)q->idx_head_dim, copy, off);
        }
    }

    if (L->is_ple) {
        snprintf(nm, sizeof(nm), "blk.%d.ple_key.weight", l);
        q4e_mat_opt(m, &L->ple_key, nm, hc_dim, q->ple_dim, 0, 1);
        snprintf(nm, sizeof(nm), "blk.%d.ple_value.weight", l);
        q4e_mat_opt(m, &L->ple_value, nm, D, q->ple_dim, 0, 1);
        snprintf(nm, sizeof(nm), "blk.%d.ple_norm_key.weight", l);
        q4e_f32(m, &L->ple_norm_key, nm, (size_t)hc_dim, copy, off);
        snprintf(nm, sizeof(nm), "blk.%d.ple_norm_query.weight", l);
        q4e_f32(m, &L->ple_norm_query, nm, (size_t)hc_dim, copy, off);
        snprintf(nm, sizeof(nm), "blk.%d.ple_norm_conv.weight", l);
        q4e_f32(m, &L->ple_norm_conv, nm, (size_t)hc_dim, copy, off);
        snprintf(nm, sizeof(nm), "blk.%d.ple_conv1d.weight", l);
        q4e_f32(m, &L->ple_conv1d, nm, (size_t)q->ple_conv_k * hc_dim, copy, off);
    }

    // MoE FFN
    snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_inp.weight", l);
    {
        const float *rp = NULL;
        q4e_f32(m, &rp, nm, (size_t)q->n_experts * D, copy, off);
        if (copy) { L->router.p = rp; L->router.bf16 = 0; }
    }
    snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_up_exps.weight", l);
    if (q4e_mat_opt(m, &L->gate_up_exps, nm, 2 * q->exp_ffn, D, q->n_experts, 0)) {
        L->exps_fused = 1;
    } else {
        L->exps_fused = 0;
        snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_exps.weight", l);
        q4e_mat_opt(m, &L->gate_exps, nm, q->exp_ffn, D, q->n_experts, 1);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_up_exps.weight", l);
        q4e_mat_opt(m, &L->up_exps, nm, q->exp_ffn, D, q->n_experts, 1);
    }
    snprintf(nm, sizeof(nm), "blk.%d.ffn_down_exps.weight", l);
    q4e_mat_opt(m, &L->down_exps, nm, D, q->exp_ffn, q->n_experts, 1);

    snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_inp_shexp.weight", l);
    q4e_f32(m, &L->sh_gate_inp, nm, (size_t)D, copy, off);
    snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_shexp.weight", l);
    q4e_mat_opt(m, &L->sh_gate, nm, q->shexp_ffn, D, 0, 1);
    snprintf(nm, sizeof(nm), "blk.%d.ffn_up_shexp.weight", l);
    q4e_mat_opt(m, &L->sh_up, nm, q->shexp_ffn, D, 0, 1);
    snprintf(nm, sizeof(nm), "blk.%d.ffn_down_shexp.weight", l);
    q4e_mat_opt(m, &L->sh_down, nm, D, q->shexp_ffn, 0, 1);
}

static void q4e_weights(RqModel *m, int copy) {
    Q4eModel *q = m->q4e;
    const Config *p = &m->config;
    const Hybrid *hy = &m->hy;
    const Gguf *g = &m->gguf;
    int D = p->dim, V = p->vocab_size;
    int hc_dim = q->hc * D;
    size_t off = 0;

    q4e_mat_opt(m, &q->embd, "token_embd.weight", V, D, 0, 1);
    if (!q4e_mat_opt(m, &q->head, "output.weight", V, D, 0, 0))
        q->head = q->embd;
    q4e_hc_load(m, &q->hc_head, "output_hc", 0, copy, &off);

    if (q->ple_on) {
        const GgufTensor *pt = gguf_tensor(g, "per_layer_token_embd.weight");
        if (!pt || pt->n_dims != 2 || pt->ne[0] != (uint64_t)q->ple_head_dim || (int64_t)pt->ne[1] < q->ple_rows)
            gguf_fail(g, "tensor per_layer_token_embd.weight missing or wrong shape%s", NULL);
        if (pt->type == GGML_Q4T || pt->type == GGML_Q3T) gguf_fail(g, "tensor per_layer_token_embd.weight: Q4T/Q3T is not supported for embeddings%s", NULL);
        q->ple_rows = (int64_t)pt->ne[1];
        q->ple_embd.b = pt->data;
        q->ple_embd.type = (int)pt->type;
        if (!copy && pt->size != UINT64_MAX) q->read_ple = (size_t)pt->size;
#if !defined _WIN32 && defined MADV_RANDOM
        if (copy && pt->size != UINT64_MAX && pt->size > 4096) {
            uintptr_t a = (uintptr_t)pt->data & ~(uintptr_t)4095;
            size_t len = (size_t)(((uintptr_t)pt->data + (size_t)pt->size) - a);
            madvise((void *)a, len, MADV_RANDOM);
        }
#endif
        const GgufTensor *ps = gguf_tensor(g, "per_layer_token_embd.scale");
        if (ps && ps->type == GGML_F32 && copy)
            memcpy(&q->ple_scale, ps->data, 4);
    }

    for (int l = 0; l < p->n_layers; l++)
        q4e_load_layer(m, &q->layer[l], l, copy, &off);

    // Optional MTP block (blk.<n_layers> when nextn_predict_layers == 1)
    if (hy->nextn == 1) {
        int ml = p->n_layers;
        char nm[128], pfx[64];
        snprintf(nm, sizeof(nm), "blk.%d.nextn.eh_proj.weight", ml);
        if (gguf_tensor(g, nm)) {
            q->mtp_layer.is_recr = 0;
            q->mtp_layer.is_ple = 0;
            q->mtp_layer.compress_ratio = q->idx_kpool;
            q4e_load_layer(m, &q->mtp_layer, ml, copy, &off);
            q4e_mat_opt(m, &q->mtp_eh_proj, nm, D, 2 * D, 0, 1);
            snprintf(nm, sizeof(nm), "blk.%d.nextn.enorm.weight", ml);
            q4e_f32(m, &q->mtp_enorm, nm, (size_t)D, copy, &off);
            snprintf(nm, sizeof(nm), "blk.%d.nextn.hnorm.weight", ml);
            q4e_f32(m, &q->mtp_hnorm, nm, (size_t)hc_dim, copy, &off);
            snprintf(pfx, sizeof(pfx), "blk.%d.nextn.hc_head", ml);
            q4e_hc_load(m, &q->mtp_hc_head, pfx, 0, copy, &off);
            q->has_mtp = 1;
            m->mtp.layer = ml;
        }
    }

    if (!copy) {
        q->buf_bytes = off;
        size_t tot = 0;
        for (int s = 0; s < g->n_shards; s++) tot += (size_t)g->shard_size[s];
        if (q->read_ple && tot > q->read_ple) tot -= q->read_ple; // PLE/engram is demand-paged from disk
        if (q->loop) tot += q->loop->bytes;
        q->read_mapped = tot;
    }
}

static void q4e_loop_free(Q4eLoop *lp) {
    if (!lp) return;
    if (lp->st_file) {
        st_close((StFile *)lp->st_file);
        free(lp->st_file);
    }
    free(lp->fold_buf);
    free(lp->entry);
    free(lp->mixer);
    free(lp->core_lora);
    free(lp->coda_lora);
    free(lp);
}

static inline int q4e_clamp_slot(int idx, int n_slots) {
    if (idx < 0) return 0;
    if (idx >= n_slots) return n_slots - 1;
    return idx;
}

static const float *q4e_st_req(const StFile *sf, const char *name, size_t nelem, LoadErr *e) {
    int bad = 0;
    const float *p = st_get_f32(sf, name, NULL, NULL, nelem, &bad);
    if (!p) load_fail(e, "loop adapter: %s %s (expected %zu F32 values)", bad ? "bad tensor" : "missing tensor", name, nelem);
    return p;
}

static void q4e_loop_load_lora(const StFile *sf, const char *pfx, Q4eLora *dst,
                               int in_dim, int out_dim, float alpha,
                               int p_idx, int rem_idx, int per_pass,
                               int fold, float **fcur, size_t *fcount, int *max_rank, LoadErr *e) {
    char ka[160], kb[160], kp[160], kr[160];
    snprintf(ka, sizeof(ka), "%s.lora_a", pfx);
    snprintf(kb, sizeof(kb), "%s.lora_b", pfx);
    int64_t sha[4] = {0}, shb[4] = {0};
    int nda = 0, ndb = 0, bada = 0, badb = 0;
    const float *a = st_get_f32(sf, ka, sha, &nda, 0, &bada);
    const float *b = st_get_f32(sf, kb, shb, &ndb, 0, &badb);
    if (!a && !b && !bada && !badb) return;
    if (!a || !b || bada || badb || nda != 2 || ndb != 2 ||
        sha[1] != in_dim || shb[0] != out_dim || sha[0] != shb[1] || sha[0] <= 0)
        load_fail(e, "loop adapter: invalid LoRA pair %s (expected [r,%d] & [%d,r])", pfx, in_dim, out_dim);
    int r = (int)sha[0];
    if (max_rank && r > *max_rank) *max_rank = r;
    size_t b_nelem = (size_t)out_dim * (size_t)r;
    if (!fold) {
        *fcount += b_nelem;
        return;
    }
    float scale = (r > 0 && alpha > 0.0f) ? (alpha / (float)r) : 1.0f;
    float gate[256];
    if (r > 256) load_fail(e, "loop adapter: LoRA rank %d > 256 in %s", r, pfx);
    for (int j = 0; j < r; j++) gate[j] = 1.0f;
    if (per_pass && p_idx >= 0 && rem_idx >= 0) {
        snprintf(kp, sizeof(kp), "%s.pass_delta", pfx);
        snprintf(kr, sizeof(kr), "%s.rem_delta", pfx);
        int64_t shp[4] = {0}, shr[4] = {0};
        int ndp = 0, ndr = 0, badp = 0, badr = 0;
        const float *pd = st_get_f32(sf, kp, shp, &ndp, 0, &badp);
        const float *rd = st_get_f32(sf, kr, shr, &ndr, 0, &badr);
        if (pd && rd && !badp && !badr && ndp == 2 && ndr == 2 && shp[1] == r && shr[1] == r && shp[0] == shr[0] && shp[0] > 0) {
            int pi = q4e_clamp_slot(p_idx, (int)shp[0]);
            int ri = q4e_clamp_slot(rem_idx, (int)shr[0]);
            const float *p_row = pd + (size_t)pi * r;
            const float *r_row = rd + (size_t)ri * r;
            for (int j = 0; j < r; j++) gate[j] += p_row[j] + r_row[j];
        }
    }
    float *b_eff = *fcur;
    *fcur += b_nelem;
    for (int j = 0; j < r; j++) gate[j] *= scale;
    for (int i = 0; i < out_dim; i++) {
        const float *brow = b + (size_t)i * r;
        float *drow = b_eff + (size_t)i * r;
        for (int j = 0; j < r; j++) drow[j] = brow[j] * gate[j];
    }
    dst->a = a;
    dst->b = b_eff;
    dst->rank = r;
    dst->in_dim = in_dim;
    dst->out_dim = out_dim;
}

static void q4e_loop_scan_layer_loras(const RqModel *m, const StFile *sf, const char *pfx,
                                      int l, Q4eLayerLora *dst, float alpha,
                                      int p_idx, int rem_idx, int per_pass,
                                      int fold, float **fcur, size_t *fcount, int *max_rank, LoadErr *e) {
    const Config *p = &m->config;
    const Hybrid *hy = &m->hy;
    const Q4eModel *q = m->q4e;
    const Q4eLayer *L = &q->layer[l];
    const int D = p->dim;
    char k[192];
    if (L->is_recr) {
        snprintf(k, sizeof(k), "%s.linear_attn.in_proj_qkv", pfx);
        q4e_loop_load_lora(sf, k, dst ? &dst->in_proj_qkv : NULL, D, hy->conv_dim, alpha, p_idx, rem_idx, per_pass, fold, fcur, fcount, max_rank, e);
        snprintf(k, sizeof(k), "%s.linear_attn.in_proj_z", pfx);
        q4e_loop_load_lora(sf, k, dst ? &dst->in_proj_z : NULL, D, hy->vdim, alpha, p_idx, rem_idx, per_pass, fold, fcur, fcount, max_rank, e);
        snprintf(k, sizeof(k), "%s.linear_attn.in_proj_a", pfx);
        q4e_loop_load_lora(sf, k, dst ? &dst->in_proj_a : NULL, D, hy->nv, alpha, p_idx, rem_idx, per_pass, fold, fcur, fcount, max_rank, e);
        snprintf(k, sizeof(k), "%s.linear_attn.in_proj_b", pfx);
        q4e_loop_load_lora(sf, k, dst ? &dst->in_proj_b : NULL, D, hy->nv, alpha, p_idx, rem_idx, per_pass, fold, fcur, fcount, max_rank, e);
        snprintf(k, sizeof(k), "%s.linear_attn.out_proj", pfx);
        q4e_loop_load_lora(sf, k, dst ? &dst->out_proj : NULL, hy->vdim, D, alpha, p_idx, rem_idx, per_pass, fold, fcur, fcount, max_rank, e);
    } else {
        int q_dim = 2 * p->n_heads * p->head_dim;
        int kv_dim = p->n_kv_heads * p->head_dim;
        int att_dim = p->n_heads * p->head_dim;
        snprintf(k, sizeof(k), "%s.self_attn.q_proj", pfx);
        q4e_loop_load_lora(sf, k, dst ? &dst->q_proj : NULL, D, q_dim, alpha, p_idx, rem_idx, per_pass, fold, fcur, fcount, max_rank, e);
        snprintf(k, sizeof(k), "%s.self_attn.k_proj", pfx);
        q4e_loop_load_lora(sf, k, dst ? &dst->k_proj : NULL, D, kv_dim, alpha, p_idx, rem_idx, per_pass, fold, fcur, fcount, max_rank, e);
        snprintf(k, sizeof(k), "%s.self_attn.v_proj", pfx);
        q4e_loop_load_lora(sf, k, dst ? &dst->v_proj : NULL, D, kv_dim, alpha, p_idx, rem_idx, per_pass, fold, fcur, fcount, max_rank, e);
        snprintf(k, sizeof(k), "%s.self_attn.o_proj", pfx);
        q4e_loop_load_lora(sf, k, dst ? &dst->o_proj : NULL, att_dim, D, alpha, p_idx, rem_idx, per_pass, fold, fcur, fcount, max_rank, e);
    }
    snprintf(k, sizeof(k), "%s.mlp.gate", pfx);
    q4e_loop_load_lora(sf, k, dst ? &dst->router : NULL, D, q->n_experts, alpha, p_idx, rem_idx, per_pass, fold, fcur, fcount, max_rank, e);
    snprintf(k, sizeof(k), "%s.mlp.shared_expert.gate_proj", pfx);
    q4e_loop_load_lora(sf, k, dst ? &dst->sh_gate : NULL, D, q->shexp_ffn, alpha, p_idx, rem_idx, per_pass, fold, fcur, fcount, max_rank, e);
    snprintf(k, sizeof(k), "%s.mlp.shared_expert.up_proj", pfx);
    q4e_loop_load_lora(sf, k, dst ? &dst->sh_up : NULL, D, q->shexp_ffn, alpha, p_idx, rem_idx, per_pass, fold, fcur, fcount, max_rank, e);
    snprintf(k, sizeof(k), "%s.mlp.shared_expert.down_proj", pfx);
    q4e_loop_load_lora(sf, k, dst ? &dst->sh_down : NULL, q->shexp_ffn, D, alpha, p_idx, rem_idx, per_pass, fold, fcur, fcount, max_rank, e);
}

static void q4e_loop_open(RqModel *m, const char *path, int passes, float cd_omega, LoadErr *e) {
    Q4eModel *q = m->q4e;
    const Config *p = &m->config;
    Q4eLoop *lp = calloc(1, sizeof(*lp));
    if (!lp) load_fail(e, "malloc failed!");
    q->loop = lp;

    lp->T = passes > 0 ? passes : 2;
    lp->core_start = 16;
    lp->core_end = 32;
    lp->coda_n = 8;
    lp->per_pass = 1;
    lp->entry_rank = 128;
    lp->mixer_rank = 128;
    lp->lora_alpha = 32.0f;
    lp->cd_omega = cd_omega;

    // Optional companion JSON (<path without .safetensors>.json)
    size_t plen = strlen(path);
    const char *suf = ".safetensors";
    size_t slen = strlen(suf);
    if (plen > slen && strcmp(path + plen - slen, suf) == 0) {
        char *jpath = malloc(plen + 8);
        if (jpath) {
            memcpy(jpath, path, plen - slen);
            strcpy(jpath + plen - slen, ".json");
            FILE *jf = fopen(jpath, "rb");
            if (jf) {
                fseek(jf, 0, SEEK_END);
                long jsz = ftell(jf);
                fseek(jf, 0, SEEK_SET);
                if (jsz > 0 && jsz < (1 << 20)) {
                    char *jbuf = malloc((size_t)jsz + 1);
                    if (jbuf && fread(jbuf, 1, (size_t)jsz, jf) == (size_t)jsz) {
                        jbuf[jsz] = 0;
                        char jerr[128];
                        JsDoc *jd = json_parse(jbuf, (size_t)jsz, jerr, sizeof(jerr));
                        if (jd) {
                            const Js *rt = json_root(jd);
                            long long iv;
                            const Js *v;
                            if ((v = json_get(rt, "core_start")) && json_is_int(v, &iv)) lp->core_start = (int)iv;
                            if ((v = json_get(rt, "core_end")) && json_is_int(v, &iv)) lp->core_end = (int)iv;
                            if ((v = json_get(rt, "coda_lora_layers")) && json_is_int(v, &iv)) lp->coda_n = (int)iv;
                            if ((v = json_get(rt, "entry_rank")) && json_is_int(v, &iv)) lp->entry_rank = (int)iv;
                            if ((v = json_get(rt, "mixer_rank")) && json_is_int(v, &iv)) lp->mixer_rank = (int)iv;
                            if ((v = json_get(rt, "per_pass_conditioning"))) lp->per_pass = (v->t == JS_TRUE);
                            if ((v = json_get(rt, "lora_alpha")) && v->t == JS_NUM) lp->lora_alpha = (float)v->num;
                            if ((v = json_get(rt, "mode")) && v->t == JS_STR && !json_str_eq(v, "gated_workspace"))
                                load_fail(e, "loop adapter: unsupported mode '%s' (only gated_workspace is supported)", v->s);
                            json_free(jd);
                        }
                    }
                    free(jbuf);
                }
                fclose(jf);
            }
            free(jpath);
        }
    }

    if (lp->T < 1 || lp->T > 16) load_fail(e, "loop adapter: bad --loop-passes %d (expected 1..16)", lp->T);
    if (lp->core_start < 0 || lp->core_end <= lp->core_start || lp->core_end > p->n_layers)
        load_fail(e, "loop adapter: invalid core range [%d, %d) for %d layers", lp->core_start, lp->core_end, p->n_layers);
    if (lp->coda_n < 0 || lp->core_end + lp->coda_n > p->n_layers)
        lp->coda_n = p->n_layers - lp->core_end;
    for (int l = lp->core_start; l < p->n_layers; l++)
        if (q->layer[l].is_ple)
            load_fail(e, "loop adapter: PLE layer %d must precede core_start=%d", l, lp->core_start);

    StFile *sf = calloc(1, sizeof(*sf));
    if (!sf) load_fail(e, "malloc failed!");
    lp->st_file = sf;
    char serr[256];
    if (!st_open(sf, path, serr, sizeof(serr)))
        load_fail(e, "%s", serr);

    if (lp->T <= 1) {
        lp->bytes = sf->file_size;
        return;
    }

    const int hc_dim = q->hc * p->dim;
    const int core_len = lp->core_end - lp->core_start;
    int64_t sh[4] = {0};
    int nd = 0, bad = 0;
    const float *ea = st_get_f32(sf, "workspace_entry.entry_a", sh, &nd, 0, &bad);
    if (!ea || bad || nd != 2 || sh[1] != (int64_t)2 * hc_dim || sh[0] <= 0)
        load_fail(e, "loop adapter: bad or missing workspace_entry.entry_a");
    lp->entry_rank = (int)sh[0];
    q4e_st_req(sf, "workspace_entry.entry_b", (size_t)hc_dim * lp->entry_rank, e);
    q4e_st_req(sf, "workspace_entry.norm_s.weight", (size_t)hc_dim, e);
    q4e_st_req(sf, "workspace_entry.norm_a.weight", (size_t)hc_dim, e);
    q4e_st_req(sf, "workspace_entry.g_state_base", (size_t)hc_dim, e);
    q4e_st_req(sf, "workspace_entry.g_mix_base", (size_t)hc_dim, e);

    size_t fcount = (size_t)(lp->T - 1) * 2 * (size_t)hc_dim; // gs_eff + gm_eff per pass
    for (int i = 0; i < core_len; i++) {
        char nm[160];
        snprintf(nm, sizeof(nm), "core_steps.%d.mixer.mix_a", i);
        const float *ma = st_get_f32(sf, nm, sh, &nd, 0, &bad);
        if (!ma || bad || nd != 2 || sh[1] != hc_dim || sh[0] <= 0)
            load_fail(e, "loop adapter: bad or missing %s", nm);
        if (i == 0) lp->mixer_rank = (int)sh[0];
        else if ((int)sh[0] != lp->mixer_rank)
            load_fail(e, "loop adapter: inconsistent mixer rank in %s", nm);
        snprintf(nm, sizeof(nm), "core_steps.%d.mixer.mix_b", i);
        q4e_st_req(sf, nm, (size_t)hc_dim * lp->mixer_rank, e);
        snprintf(nm, sizeof(nm), "core_steps.%d.mixer.norm.weight", i);
        q4e_st_req(sf, nm, (size_t)hc_dim, e);
        snprintf(nm, sizeof(nm), "core_steps.%d.mixer.gamma", i);
        q4e_st_req(sf, nm, (size_t)hc_dim, e);
        snprintf(nm, sizeof(nm), "core_steps.%d.mixer.delta_kappa", i);
        q4e_st_req(sf, nm, (size_t)hc_dim, e);
    }
    fcount += (size_t)(lp->T - 1) * (size_t)core_len * 2 * (size_t)hc_dim; // g_eff + dk_eff

    for (int pp = 1; pp < lp->T; pp++) {
        for (int i = 0; i < core_len; i++) {
            char pfx[64];
            snprintf(pfx, sizeof(pfx), "core_steps.%d.layer", i);
            q4e_loop_scan_layer_loras(m, sf, pfx, lp->core_start + i, NULL, lp->lora_alpha,
                                      pp - 1, lp->T - 1 - pp, lp->per_pass, 0, NULL, &fcount, &lp->max_lora_rank, e);
        }
    }
    for (int j = 0; j < lp->coda_n; j++) {
        char pfx[64];
        snprintf(pfx, sizeof(pfx), "coda.%d", j);
        q4e_loop_scan_layer_loras(m, sf, pfx, lp->core_end + j, NULL, lp->lora_alpha,
                                  -1, -1, 0, 0, NULL, &fcount, &lp->max_lora_rank, e);
    }
    lp->fold_floats = fcount;
    lp->bytes = sf->file_size + fcount * sizeof(float);
}

static void q4e_loop_fold(RqModel *m, LoadErr *e) {
    if (!m->q4e || !m->q4e->loop || m->q4e->loop->T <= 1) return;
    Q4eModel *q = m->q4e;
    Q4eLoop *lp = q->loop;
    const StFile *sf = (const StFile *)lp->st_file;
    const int hc_dim = q->hc * m->config.dim;
    const int core_len = lp->core_end - lp->core_start;
    const int n_extra = lp->T - 1;

    lp->fold_buf = malloc((lp->fold_floats ? lp->fold_floats : 1) * sizeof(float));
    lp->entry = calloc((size_t)n_extra, sizeof(Q4eWorkEntry));
    lp->mixer = calloc((size_t)n_extra * (size_t)core_len, sizeof(Q4eCrossMixer));
    lp->core_lora = calloc((size_t)n_extra * (size_t)core_len, sizeof(Q4eLayerLora));
    lp->coda_lora = lp->coda_n > 0 ? calloc((size_t)lp->coda_n, sizeof(Q4eLayerLora)) : NULL;
    if (!lp->fold_buf || !lp->entry || !lp->mixer || !lp->core_lora || (lp->coda_n > 0 && !lp->coda_lora))
        load_fail(e, "malloc failed!");

    float *fcur = lp->fold_buf;
    const float *w_ns = q4e_st_req(sf, "workspace_entry.norm_s.weight", (size_t)hc_dim, e);
    const float *w_na = q4e_st_req(sf, "workspace_entry.norm_a.weight", (size_t)hc_dim, e);
    const float *w_ea = q4e_st_req(sf, "workspace_entry.entry_a", (size_t)lp->entry_rank * 2 * hc_dim, e);
    const float *w_eb = q4e_st_req(sf, "workspace_entry.entry_b", (size_t)hc_dim * lp->entry_rank, e);
    const float *gs_base = q4e_st_req(sf, "workspace_entry.g_state_base", (size_t)hc_dim, e);
    const float *gm_base = q4e_st_req(sf, "workspace_entry.g_mix_base", (size_t)hc_dim, e);
    int64_t sh[4] = {0};
    int nd = 0, bad = 0;
    const float *gs_pass = lp->per_pass ? st_get_f32(sf, "workspace_entry.g_state_pass", sh, &nd, 0, &bad) : NULL;
    int ws_slots = (gs_pass && !bad && nd == 2 && sh[1] == hc_dim) ? (int)sh[0] : 0;
    const float *gs_rem = ws_slots ? q4e_st_req(sf, "workspace_entry.g_state_rem", (size_t)ws_slots * hc_dim, e) : NULL;
    const float *gm_pass = ws_slots ? q4e_st_req(sf, "workspace_entry.g_mix_pass", (size_t)ws_slots * hc_dim, e) : NULL;
    const float *gm_rem = ws_slots ? q4e_st_req(sf, "workspace_entry.g_mix_rem", (size_t)ws_slots * hc_dim, e) : NULL;

    for (int pp = 1; pp < lp->T; pp++) {
        int p_idx = pp - 1, rem_idx = lp->T - 1 - pp;
        Q4eWorkEntry *we = &lp->entry[pp - 1];
        we->norm_s = w_ns;
        we->norm_a = w_na;
        we->entry_a = w_ea;
        we->entry_b = w_eb;
        we->rank = lp->entry_rank;
        float *gs = fcur; fcur += hc_dim;
        float *gm = fcur; fcur += hc_dim;
        if (ws_slots > 0) {
            int pi = q4e_clamp_slot(p_idx, ws_slots), ri = q4e_clamp_slot(rem_idx, ws_slots);
            const float *gsp = gs_pass + (size_t)pi * hc_dim, *gsr = gs_rem + (size_t)ri * hc_dim;
            const float *gmp = gm_pass + (size_t)pi * hc_dim, *gmr = gm_rem + (size_t)ri * hc_dim;
            for (int k = 0; k < hc_dim; k++) {
                gs[k] = tanhf(gs_base[k] + gsp[k] + gsr[k]);
                gm[k] = gm_base[k] + gmp[k] + gmr[k];
            }
        } else {
            for (int k = 0; k < hc_dim; k++) {
                gs[k] = tanhf(gs_base[k]);
                gm[k] = gm_base[k];
            }
        }
        we->gs_eff = gs;
        we->gm_eff = gm;

        for (int i = 0; i < core_len; i++) {
            char nm[160];
            Q4eCrossMixer *mx = &lp->mixer[(pp - 1) * core_len + i];
            snprintf(nm, sizeof(nm), "core_steps.%d.mixer.norm.weight", i);
            mx->norm = q4e_st_req(sf, nm, (size_t)hc_dim, e);
            snprintf(nm, sizeof(nm), "core_steps.%d.mixer.mix_a", i);
            mx->mix_a = q4e_st_req(sf, nm, (size_t)lp->mixer_rank * hc_dim, e);
            snprintf(nm, sizeof(nm), "core_steps.%d.mixer.mix_b", i);
            mx->mix_b = q4e_st_req(sf, nm, (size_t)hc_dim * lp->mixer_rank, e);
            mx->rank = lp->mixer_rank;
            snprintf(nm, sizeof(nm), "core_steps.%d.mixer.gamma", i);
            const float *gb = q4e_st_req(sf, nm, (size_t)hc_dim, e);
            snprintf(nm, sizeof(nm), "core_steps.%d.mixer.delta_kappa", i);
            const float *dkb = q4e_st_req(sf, nm, (size_t)hc_dim, e);
            snprintf(nm, sizeof(nm), "core_steps.%d.mixer.gamma_pass", i);
            const float *gp = lp->per_pass ? st_get_f32(sf, nm, sh, &nd, 0, &bad) : NULL;
            int ms = (gp && !bad && nd == 2 && sh[1] == hc_dim) ? (int)sh[0] : 0;
            float *ge = fcur; fcur += hc_dim;
            float *dke = fcur; fcur += hc_dim;
            if (ms > 0) {
                snprintf(nm, sizeof(nm), "core_steps.%d.mixer.gamma_rem", i);
                const float *gr = q4e_st_req(sf, nm, (size_t)ms * hc_dim, e);
                snprintf(nm, sizeof(nm), "core_steps.%d.mixer.dkappa_pass", i);
                const float *dp = q4e_st_req(sf, nm, (size_t)ms * hc_dim, e);
                snprintf(nm, sizeof(nm), "core_steps.%d.mixer.dkappa_rem", i);
                const float *dr = q4e_st_req(sf, nm, (size_t)ms * hc_dim, e);
                int pi = q4e_clamp_slot(p_idx, ms), ri = q4e_clamp_slot(rem_idx, ms);
                const float *gpp = gp + (size_t)pi * hc_dim, *grr = gr + (size_t)ri * hc_dim;
                const float *dpp = dp + (size_t)pi * hc_dim, *drr = dr + (size_t)ri * hc_dim;
                for (int k = 0; k < hc_dim; k++) {
                    ge[k] = gb[k] + gpp[k] + grr[k];
                    dke[k] = dkb[k] + dpp[k] + drr[k];
                }
            } else {
                memcpy(ge, gb, (size_t)hc_dim * sizeof(float));
                memcpy(dke, dkb, (size_t)hc_dim * sizeof(float));
            }
            mx->g_eff = ge;
            mx->dk_eff = dke;

            snprintf(nm, sizeof(nm), "core_steps.%d.layer", i);
            q4e_loop_scan_layer_loras(m, sf, nm, lp->core_start + i, &lp->core_lora[(pp - 1) * core_len + i],
                                      lp->lora_alpha, p_idx, rem_idx, lp->per_pass, 1, &fcur, NULL, NULL, e);
        }
    }
    for (int j = 0; j < lp->coda_n; j++) {
        char pfx[64];
        snprintf(pfx, sizeof(pfx), "coda.%d", j);
        q4e_loop_scan_layer_loras(m, sf, pfx, lp->core_end + j, &lp->coda_lora[j],
                                  lp->lora_alpha, -1, -1, 0, 1, &fcur, NULL, NULL, e);
    }
}

static void q4e_free(RqModel *m) {
    if (!m->q4e) return;
    if (!m->borrowed) {
        q4e_loop_free(m->q4e->loop);
        if (m->q4e->repack_map) {
#if !defined(_WIN32)
            munmap(m->q4e->repack_map, m->q4e->repack_map_bytes);
#endif
        } else {
            free_big(m->q4e->repack_buf, m->q4e->repack_bytes);
        }
        free(m->q4e->buf);
        free(m->q4e->layer);
    }
    free(m->q4e);
    m->q4e = NULL;
}

typedef struct {
    QuantizedTensor *qt;
    int d, k, n_exp;
    size_t dst_off;
} Q4eRpItem;

typedef struct {
    const Q4eRpItem *it;
    uint8_t *dst_base;
    size_t rb;
    size_t exp_src_bytes;
    size_t exp_dst_bytes;
    int ntiles;
    long nwork;
    long next;
} Q4eRpJob;

static size_t q4e_rp_raw_row_bytes(int type, int k) {
    switch (type) {
    case GGML_BF16:    return (size_t)k * 2;
    case GGML_Q8_0:    return (size_t)(k >> 5) * 34;
    case GGML_MXFP4:   return (size_t)(k >> 5) * MXFP4_BLOCK;
    case GGML_Q4_K:    return (size_t)(k >> 8) * 144;
    case GGML_Q5_K:    return (size_t)(k >> 8) * 176;
    case GGML_Q6_K:    return (size_t)(k >> 8) * 210;
    case GGML_IQ1_M:   return (size_t)(k >> 8) * 56;
    case GGML_IQ2_XXS: return (size_t)(k >> 8) * 66;
    case GGML_IQ2_XS:  return (size_t)(k >> 8) * 74;
    case GGML_IQ2_S:   return (size_t)(k >> 8) * 82;
    case GGML_IQ3_XXS: return (size_t)(k >> 8) * 98;
    case GGML_IQ3_S:   return (size_t)(k >> 8) * 110;
    case GGML_IQ4_XS:  return (size_t)(k >> 8) * 136;
    default:           return 0;
    }
}

static void q4e_rp_worker(void *arg, int tid, int nt) {
    (void)tid; (void)nt;
    Q4eRpJob *J = (Q4eRpJob *)arg;
    const Q4eRpItem *it = J->it;
    int type = it->qt->type;
    for (;;) {
        long idx = __atomic_fetch_add(&J->next, 1, __ATOMIC_RELAXED);
        if (idx >= J->nwork) break;
        if (it->n_exp > 1) {
            int e = (int)idx;
            q4e_rp_pack_tiles(type, J->dst_base + (size_t)e * J->exp_dst_bytes,
                              it->qt->b + (size_t)e * J->exp_src_bytes, J->rb, it->d, it->k, 0, J->ntiles);
        } else {
            int t = (int)idx;
            q4e_rp_pack_tiles(type, J->dst_base, it->qt->b, J->rb, it->d, it->k, t, t + 1);
        }
    }
}

static int q4e_rp_want(int mask, int type, int k) {
    if (mask <= 0 || !q4e_rp_supported(type, k)) return 0;
    if (mask & RQ_REPACK_ALL) return 1;
    if (type == GGML_IQ3_XXS && (mask & RQ_REPACK_IQ3_XXS)) return 1;
    if (type == GGML_IQ3_S && (mask & RQ_REPACK_IQ3_S)) return 1;
    return 0;
}

static void q4e_rp_add(Q4eRpItem *items, int *n, int cap, size_t *off, int mask,
                       QuantizedTensor *qt, int d, int k, int n_exp) {
    if (!qt || !qt->b || !q4e_rp_want(mask, qt->type, k)) return;
    if (*n >= cap) return;
    int ne = n_exp > 0 ? n_exp : 1;
    size_t sz = (size_t)ne * q4e_rp_mat_bytes(qt->type, d, k);
    if (!sz) return;
    *off = (*off + 63) & ~(size_t)63;
    items[*n] = (Q4eRpItem){ qt, d, k, ne, *off };
    (*n)++;
    *off += sz;
}

static void drop_cached(int fd, const void *base, const void *mapped, size_t n);

#define Q4E_RP_CACHE_HDR_BYTES 4096u
#define Q4E_RP_CACHE_VERSION   1u
#define Q4E_RP_CACHE_ARCH_Q4E  1u
#define Q4E_RP_CACHE_ARCH_M5   2u

typedef struct {
    char     magic[8];        // "GWRPC01\0"
    uint32_t version;
    uint32_t arch;
    uint64_t model_fp;
    uint64_t items_hash;
    uint64_t payload_bytes;
    uint32_t endian_check;    // 0x01020304u
    uint32_t flags;           // bit 0: Q4E_RP_BF16_ON
    uint8_t  pad[Q4E_RP_CACHE_HDR_BYTES - 48];
} Q4eRpCacheHdr;

static double q4e_rp_now_s(void) {
#if !defined(_WIN32)
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#else
    return 0.0;
#endif
}

static uint64_t q4e_rp_model_fp(const RqModel *m) {
    uint64_t h = m->fp;
    uint32_t ns = (uint32_t)m->gguf.n_shards;
    h = fnv1a64(h, &ns, sizeof(ns));
    for (int s = 1; s < m->gguf.n_shards; s++) {
        uint64_t sz = m->gguf.shard_size[s];
        const uint8_t *mp = m->gguf.shard_map[s];
        h = fnv1a64(h, &sz, sizeof(sz));
        if (mp && sz > 0) {
            size_t a = sz < (1u << 16) ? (size_t)sz : (1u << 16);
            h = fnv1a64(h, mp, a);
            h = fnv1a64(h, mp + sz - a, a);
        }
    }
    return h;
}

static uint64_t q4e_rp_items_hash(uint32_t arch, int mask, uint32_t flags, const Q4eRpItem *items, int n, size_t off) {
    uint64_t h = 1469598103934665603ull;
    uint32_t ver = Q4E_RP_CACHE_VERSION;
    uint64_t off64 = (uint64_t)off;
    h = fnv1a64(h, &ver, sizeof(ver));
    h = fnv1a64(h, &arch, sizeof(arch));
    h = fnv1a64(h, &mask, sizeof(mask));
    h = fnv1a64(h, &flags, sizeof(flags));
    h = fnv1a64(h, &n, sizeof(n));
    h = fnv1a64(h, &off64, sizeof(off64));
    for (int i = 0; i < n; i++) {
        uint64_t rec[5] = {
            (uint64_t)items[i].qt->type,
            (uint64_t)items[i].d,
            (uint64_t)items[i].k,
            (uint64_t)items[i].n_exp,
            (uint64_t)items[i].dst_off
        };
        h = fnv1a64(h, rec, sizeof(rec));
    }
    return h;
}

static void q4e_rp_run_pack(RqModel *m, int fd, int drop, const Q4eRpItem *items, int n, uint8_t *buf) {
    for (int i = 0; i < n; i++) {
        const Q4eRpItem *it = &items[i];
        uint8_t *dst = buf + it->dst_off;
        size_t rb = q4e_rp_raw_row_bytes(it->qt->type, it->k);
        size_t exp_src = (size_t)it->d * rb;
        size_t exp_dst = q4e_rp_mat_bytes(it->qt->type, it->d, it->k);
        int ntiles = (it->d + 15) / 16;
        long nwork = it->n_exp > 1 ? (long)it->n_exp : (long)ntiles;
        Q4eRpJob job = { it, dst, rb, exp_src, exp_dst, ntiles, nwork, 0 };
        rq_parallel(q4e_rp_worker, &job);
        it->qt->kp = dst;
        size_t src_tot = (size_t)it->n_exp * exp_src;
        if (drop || src_tot >= (16u << 20)) {
#if !defined(_WIN32) && defined(MADV_DONTNEED)
            uintptr_t p0 = ((uintptr_t)it->qt->b + 4095u) & ~(uintptr_t)4095u;
            uintptr_t p1 = ((uintptr_t)it->qt->b + src_tot) & ~(uintptr_t)4095u;
            if (p1 > p0) madvise((void *)p0, (size_t)(p1 - p0), MADV_DONTNEED);
#endif
            if (fd >= 0 && it->qt->b >= m->gguf.map && it->qt->b < m->gguf.map + m->gguf.size)
                drop_cached(fd, m->gguf.map, it->qt->b, src_tot);
        }
    }
    /* Note: do NOT call drop_cached(..., 0) on the whole file here — every repacked tensor
     * already dropped its exact source range above, while directly-mmap'd tensors (Q3T/Q4T
     * pre-tiled weights, F32 routers, norms, embeddings) must remain hot in the page cache! */
}

static void q4e_rp_execute(RqModel *m, uint32_t arch, int fd, int drop, const char *cache_dir,
                           const Q4eRpItem *items, int n, size_t off,
                           uint8_t **out_buf, size_t *out_bytes, void **out_map, size_t *out_map_bytes,
                           LoadErr *e) {
    off = (off + 4095) & ~(size_t)4095;
    *out_map = NULL;
    *out_map_bytes = 0;

#if !defined(_WIN32)
    const char *cdir = (cache_dir && *cache_dir) ? cache_dir : rq_getenv("GWENEDEG_REPACK_CACHE");
    if (cdir && *cdir) {
        double t0 = q4e_rp_now_s();
        uint32_t flags = (uint32_t)(Q4E_RP_BF16_ON ? 1u : 0u);
        uint64_t mfp = q4e_rp_model_fp(m);
        uint64_t ih = q4e_rp_items_hash(arch, m->repack, flags, items, n, off);
        const char *aname = (arch == Q4E_RP_CACHE_ARCH_M5) ? "m5" : "q4e";
        size_t total_bytes = Q4E_RP_CACHE_HDR_BYTES + off;
        char final_path[1024], tmp_path[1152];
        int pn = snprintf(final_path, sizeof(final_path), "%s/gwrp-%s-%016llx-%016llx.bin",
                          cdir, aname, (unsigned long long)mfp, (unsigned long long)ih);
        if (pn > 0 && (size_t)pn < sizeof(final_path)) {
            if (mkdir(cdir, 0755) != 0 && errno != EEXIST) {
                fprintf(stderr, "[repack-cache] cannot create %s (%s): falling back to in-memory repack\n",
                        cdir, strerror(errno));
            } else {
                // 1) Fast path: validate and mmap existing cache file
                int cfd = open(final_path, O_RDONLY);
                if (cfd >= 0) {
                    struct stat st;
                    if (fstat(cfd, &st) == 0 && (size_t)st.st_size == total_bytes) {
                        void *mp = mmap(NULL, total_bytes, PROT_READ, MAP_SHARED, cfd, 0);
                        close(cfd);
                        if (mp != MAP_FAILED) {
                            Q4eRpCacheHdr hdr;
                            memcpy(&hdr, mp, sizeof(hdr));
                            if (memcmp(hdr.magic, "GWRPC01\0", 8) == 0 &&
                                hdr.version == Q4E_RP_CACHE_VERSION &&
                                hdr.arch == arch &&
                                hdr.model_fp == mfp &&
                                hdr.items_hash == ih &&
                                hdr.payload_bytes == (uint64_t)off &&
                                hdr.endian_check == 0x01020304u &&
                                hdr.flags == flags) {
                                uint8_t *buf = (uint8_t *)mp + Q4E_RP_CACHE_HDR_BYTES;
                                for (int i = 0; i < n; i++) items[i].qt->kp = buf + items[i].dst_off;
                                if (drop && fd >= 0)
                                    drop_cached(fd, m->gguf.map, m->gguf.map, 0);
                                *out_map = mp;
                                *out_map_bytes = total_bytes;
                                *out_buf = buf;
                                *out_bytes = off;
                                fprintf(stderr, "[repack-cache] hit: %s (%.2f GiB, %.1f ms)\n",
                                        final_path, (double)off / (1024.0 * 1024.0 * 1024.0),
                                        (q4e_rp_now_s() - t0) * 1e3);
                                return;
                            }
                            munmap(mp, total_bytes);
                        }
                    } else {
                        close(cfd);
                    }
                }

                // 2) Cold path: allocate temp file, repack directly into MAP_SHARED, write header, atomic rename
                static unsigned tmp_seq = 0;
                unsigned seq = __atomic_fetch_add(&tmp_seq, 1, __ATOMIC_RELAXED);
                int tn = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%ld.%u",
                                  final_path, (long)getpid(), seq);
                if (tn > 0 && (size_t)tn < sizeof(tmp_path)) {
                    int tfd = open(tmp_path, O_RDWR | O_CREAT | O_EXCL, 0644);
                    if (tfd >= 0) {
                        int alloc_ok = 0;
#if defined(__linux__)
                        int pe = posix_fallocate(tfd, 0, (off_t)total_bytes);
                        alloc_ok = (pe == 0);
                        if (!alloc_ok) errno = pe;
#else
                        alloc_ok = (ftruncate(tfd, (off_t)total_bytes) == 0);
#endif
                        if (!alloc_ok) {
                            int sv = errno;
                            close(tfd);
                            unlink(tmp_path);
                            fprintf(stderr, "[repack-cache] skipped %s (%s): falling back to in-memory repack\n",
                                    final_path, strerror(sv));
                        } else {
                            void *mp = mmap(NULL, total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, tfd, 0);
                            if (mp == MAP_FAILED) {
                                int sv = errno;
                                close(tfd);
                                unlink(tmp_path);
                                fprintf(stderr, "[repack-cache] mmap failed (%s): falling back to in-memory repack\n",
                                        strerror(sv));
                            } else {
                                uint8_t *buf = (uint8_t *)mp + Q4E_RP_CACHE_HDR_BYTES;
                                q4e_rp_run_pack(m, fd, drop, items, n, buf);
                                Q4eRpCacheHdr hdr;
                                memset(&hdr, 0, sizeof(hdr));
                                memcpy(hdr.magic, "GWRPC01\0", 8);
                                hdr.version = Q4E_RP_CACHE_VERSION;
                                hdr.arch = arch;
                                hdr.model_fp = mfp;
                                hdr.items_hash = ih;
                                hdr.payload_bytes = (uint64_t)off;
                                hdr.endian_check = 0x01020304u;
                                hdr.flags = flags;
                                memcpy(mp, &hdr, sizeof(hdr));
                                msync(mp, Q4E_RP_CACHE_HDR_BYTES, MS_SYNC);
                                (void)mprotect(mp, total_bytes, PROT_READ);
                                if (rename(tmp_path, final_path) != 0)
                                    unlink(tmp_path);
                                close(tfd);
                                *out_map = mp;
                                *out_map_bytes = total_bytes;
                                *out_buf = buf;
                                *out_bytes = off;
                                fprintf(stderr, "[repack-cache] built: %s (%.2f GiB, %.2f s)\n",
                                        final_path, (double)off / (1024.0 * 1024.0 * 1024.0),
                                        q4e_rp_now_s() - t0);
                                return;
                            }
                        }
                    } else {
                        fprintf(stderr, "[repack-cache] cannot create temp file in %s (%s): falling back to in-memory repack\n",
                                cdir, strerror(errno));
                    }
                }
            }
        }
    }
#else
    (void)arch; (void)cache_dir;
#endif

    uint8_t *buf = (uint8_t *)alloc_big(off);
    if (!buf) load_fail(e, "repack alloc_big failed!");
    *out_buf = buf;
    *out_bytes = off;
    q4e_rp_run_pack(m, fd, drop, items, n, buf);
}

static void q4e_repack_all(RqModel *m, int fd, int drop, const char *cache_dir, LoadErr *e) {
    Q4eModel *q = m->q4e;
    if (!q || m->repack <= 0) return;
    const Config *p = &m->config;
    const Hybrid *hy = &m->hy;
    int D = p->dim, H = p->n_heads, KV = p->n_kv_heads, hd = p->head_dim;
    int hc_dim = q->hc * D, hc_lr = q->hc_lr;
    int cap = (p->n_layers + (q->has_mtp ? 1 : 0)) * 24 + 16;
    Q4eRpItem *items = malloc((size_t)cap * sizeof(*items));
    if (!items) load_fail(e, "malloc failed!");
    int n = 0;
    size_t off = 0;
    int mask = m->repack;

    for (int l = 0; l < p->n_layers; l++) {
        Q4eLayer *L = &q->layer[l];
        if (L->hc_attn.down_inject.b)
            q4e_rp_add(items, &n, cap, &off, mask, &L->hc_attn.down_inject, hc_lr + q->hc, hc_dim, 0);
        else {
            q4e_rp_add(items, &n, cap, &off, mask, &L->hc_attn.down, hc_lr, hc_dim, 0);
            q4e_rp_add(items, &n, cap, &off, mask, &L->hc_attn.inject, q->hc, hc_dim, 0);
        }
        q4e_rp_add(items, &n, cap, &off, mask, &L->hc_attn.up, hc_dim, hc_lr, 0);

        if (L->hc_ffn.down_inject.b)
            q4e_rp_add(items, &n, cap, &off, mask, &L->hc_ffn.down_inject, hc_lr + q->hc, hc_dim, 0);
        else {
            q4e_rp_add(items, &n, cap, &off, mask, &L->hc_ffn.down, hc_lr, hc_dim, 0);
            q4e_rp_add(items, &n, cap, &off, mask, &L->hc_ffn.inject, q->hc, hc_dim, 0);
        }
        q4e_rp_add(items, &n, cap, &off, mask, &L->hc_ffn.up, hc_dim, hc_lr, 0);

        if (L->is_recr) {
            if (L->wqkv_z.b) q4e_rp_add(items, &n, cap, &off, mask, &L->wqkv_z, hy->conv_dim + hy->vdim, D, 0);
            else {
                q4e_rp_add(items, &n, cap, &off, mask, &L->wqkv, hy->conv_dim, D, 0);
                q4e_rp_add(items, &n, cap, &off, mask, &L->wz, hy->vdim, D, 0);
            }
            if (L->wba.b) q4e_rp_add(items, &n, cap, &off, mask, &L->wba, 2 * hy->nv, D, 0);
            else {
                q4e_rp_add(items, &n, cap, &off, mask, &L->wa, hy->nv, D, 0);
                q4e_rp_add(items, &n, cap, &off, mask, &L->wb, hy->nv, D, 0);
            }
            q4e_rp_add(items, &n, cap, &off, mask, &L->wso, D, hy->vdim, 0);
        } else {
            q4e_rp_add(items, &n, cap, &off, mask, &L->wq, 2 * H * hd, D, 0);
            q4e_rp_add(items, &n, cap, &off, mask, &L->wk, KV * hd, D, 0);
            q4e_rp_add(items, &n, cap, &off, mask, &L->wv, KV * hd, D, 0);
            q4e_rp_add(items, &n, cap, &off, mask, &L->wo, D, H * hd, 0);
            if (L->compress_ratio > 0) {
                q4e_rp_add(items, &n, cap, &off, mask, &L->idx_q, q->idx_n_head * q->idx_head_dim, D, 0);
                q4e_rp_add(items, &n, cap, &off, mask, &L->idx_k, q->idx_head_dim, D, 0);
            }
        }
        if (L->is_ple) {
            q4e_rp_add(items, &n, cap, &off, mask, &L->ple_key, hc_dim, q->ple_dim, 0);
            q4e_rp_add(items, &n, cap, &off, mask, &L->ple_value, D, q->ple_dim, 0);
        }
        if (L->exps_fused) {
            q4e_rp_add(items, &n, cap, &off, mask, &L->gate_up_exps, 2 * q->exp_ffn, D, q->n_experts);
        } else {
            q4e_rp_add(items, &n, cap, &off, mask, &L->gate_exps, q->exp_ffn, D, q->n_experts);
            q4e_rp_add(items, &n, cap, &off, mask, &L->up_exps, q->exp_ffn, D, q->n_experts);
        }
        q4e_rp_add(items, &n, cap, &off, mask, &L->down_exps, D, q->exp_ffn, q->n_experts);
        q4e_rp_add(items, &n, cap, &off, mask, &L->sh_gate, q->shexp_ffn, D, 0);
        q4e_rp_add(items, &n, cap, &off, mask, &L->sh_up, q->shexp_ffn, D, 0);
        q4e_rp_add(items, &n, cap, &off, mask, &L->sh_down, D, q->shexp_ffn, 0);
    }
    q4e_rp_add(items, &n, cap, &off, mask, &q->hc_head.down, hc_lr, hc_dim, 0);
    q4e_rp_add(items, &n, cap, &off, mask, &q->hc_head.up, hc_dim, hc_lr, 0);
    if (q->has_mtp) {
        Q4eLayer *ML = &q->mtp_layer;
        if (ML->hc_attn.down_inject.b)
            q4e_rp_add(items, &n, cap, &off, mask, &ML->hc_attn.down_inject, hc_lr + q->hc, hc_dim, 0);
        else {
            q4e_rp_add(items, &n, cap, &off, mask, &ML->hc_attn.down, hc_lr, hc_dim, 0);
            q4e_rp_add(items, &n, cap, &off, mask, &ML->hc_attn.inject, q->hc, hc_dim, 0);
        }
        q4e_rp_add(items, &n, cap, &off, mask, &ML->hc_attn.up, hc_dim, hc_lr, 0);
        if (ML->hc_ffn.down_inject.b)
            q4e_rp_add(items, &n, cap, &off, mask, &ML->hc_ffn.down_inject, hc_lr + q->hc, hc_dim, 0);
        else {
            q4e_rp_add(items, &n, cap, &off, mask, &ML->hc_ffn.down, hc_lr, hc_dim, 0);
            q4e_rp_add(items, &n, cap, &off, mask, &ML->hc_ffn.inject, q->hc, hc_dim, 0);
        }
        q4e_rp_add(items, &n, cap, &off, mask, &ML->hc_ffn.up, hc_dim, hc_lr, 0);
        q4e_rp_add(items, &n, cap, &off, mask, &ML->wq, 2 * H * hd, D, 0);
        q4e_rp_add(items, &n, cap, &off, mask, &ML->wk, KV * hd, D, 0);
        q4e_rp_add(items, &n, cap, &off, mask, &ML->wv, KV * hd, D, 0);
        q4e_rp_add(items, &n, cap, &off, mask, &ML->wo, D, H * hd, 0);
        if (ML->compress_ratio > 0) {
            q4e_rp_add(items, &n, cap, &off, mask, &ML->idx_q, q->idx_n_head * q->idx_head_dim, D, 0);
            q4e_rp_add(items, &n, cap, &off, mask, &ML->idx_k, q->idx_head_dim, D, 0);
        }
        if (ML->exps_fused) {
            q4e_rp_add(items, &n, cap, &off, mask, &ML->gate_up_exps, 2 * q->exp_ffn, D, q->n_experts);
        } else {
            q4e_rp_add(items, &n, cap, &off, mask, &ML->gate_exps, q->exp_ffn, D, q->n_experts);
            q4e_rp_add(items, &n, cap, &off, mask, &ML->up_exps, q->exp_ffn, D, q->n_experts);
        }
        q4e_rp_add(items, &n, cap, &off, mask, &ML->down_exps, D, q->exp_ffn, q->n_experts);
        q4e_rp_add(items, &n, cap, &off, mask, &ML->sh_gate, q->shexp_ffn, D, 0);
        q4e_rp_add(items, &n, cap, &off, mask, &ML->sh_up, q->shexp_ffn, D, 0);
        q4e_rp_add(items, &n, cap, &off, mask, &ML->sh_down, D, q->shexp_ffn, 0);
        q4e_rp_add(items, &n, cap, &off, mask, &q->mtp_eh_proj, D, 2 * D, 0);
        q4e_rp_add(items, &n, cap, &off, mask, &q->mtp_hc_head.down, hc_lr, hc_dim, 0);
        q4e_rp_add(items, &n, cap, &off, mask, &q->mtp_hc_head.up, hc_dim, hc_lr, 0);
    }
    if (q->head.b && q->head.b != q->embd.b)
        q4e_rp_add(items, &n, cap, &off, mask, &q->head, p->vocab_size, D, 0);

    if (n == 0 || off == 0) { free(items); return; }
    q4e_rp_execute(m, Q4E_RP_CACHE_ARCH_Q4E, fd, drop, cache_dir, items, n, off,
                   &q->repack_buf, &q->repack_bytes, &q->repack_map, &q->repack_map_bytes, e);
    free(items);
}

// ------------------------------------------------------------------------ Mistral 5 / NemoChonk (nemochonk)

static int64_t m5_req_int(const Gguf *g, const char *name, int64_t lo, int64_t hi) {
    char key[96];
    snprintf(key, sizeof(key), "nemochonk.%s", name);
    int64_t v = 0;
    if (!gguf_get_int(g, key, &v) || v < lo || v > hi)
        gguf_fail(g, "metadata %s missing or out of range", key);
    return v;
}

static void m5_config(RqModel *m) {
    const Gguf *g = &m->gguf;
    uint64_t an = 0;
    const char *arch = gguf_get_str(g, "general.architecture", &an);
    if (!arch || an != 9 || memcmp(arch, "nemochonk", 9)) return;

    M5Model *q = m->m5 = calloc(1, sizeof(*q));
    if (!q) load_fail(g->err, "malloc failed!");

    q->n_stream = (int)m5_req_int(g, "hyper_connection.count", 1, M5_MAX_STREAMS);
    if (q->n_stream != 3) gguf_fail(g, "nemochonk.hyper_connection.count must be 3%s", NULL);
    q->n_experts = (int)m5_req_int(g, "expert_count", 1, 2048);
    q->n_used = (int)m5_req_int(g, "expert_used_count", 1, q->n_experts);
    int64_t sh_cnt = m5_req_int(g, "expert_shared_count", 1, 1);
    (void)sh_cnt;
    int64_t gfunc = m5_req_int(g, "expert_gating_func", 2, 2); // LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID == 2
    (void)gfunc;
    q->moe_latent_size = (int)m5_req_int(g, "moe_latent_size", 1, 1 << 20);
    if (!gguf_get_float(g, "nemochonk.expert_weights_scale", &q->expert_weights_scale))
        gguf_fail(g, "metadata nemochonk.expert_weights_scale missing%s", NULL);
    if (!gguf_get_bool(g, "nemochonk.expert_weights_norm", &q->expert_weights_norm))
        gguf_fail(g, "metadata nemochonk.expert_weights_norm missing%s", NULL);

    uint64_t bn = 0;
    const char *bspace = gguf_get_str(g, "nemochonk.router_bias_space", &bn);
    if (!bspace || !((bn == 5 && !memcmp(bspace, "score", 5)) || (bn == 5 && !memcmp(bspace, "logit", 5))))
        gguf_fail(g, "nemochonk.router_bias_space must be 'score' or 'logit'%s", NULL);
    q->router_bias_on_logits = (memcmp(bspace, "logit", 5) == 0);

    if (!gguf_get_float(g, "nemochonk.attention.layer_norm_rms_epsilon", &q->rms_eps))
        gguf_fail(g, "metadata nemochonk.attention.layer_norm_rms_epsilon missing%s", NULL);
    if (!gguf_get_float(g, "nemochonk.attention.layer_norm_epsilon", &q->ln_eps))
        gguf_fail(g, "metadata nemochonk.attention.layer_norm_epsilon missing%s", NULL);

    q->idx_n_head = (int)m5_req_int(g, "attention.indexer.head_count", 1, 256);
    q->idx_head_dim = (int)m5_req_int(g, "attention.indexer.key_length", 16, 1024);
    q->idx_top_k = (int)m5_req_int(g, "attention.indexer.top_k", 1, 1 << 20);

    q->ssm_householder = 3;
    q->relu_clamp = 16.0f;
    q->ssm_decay_min = 0.0f;
    gguf_get_float(g, "nemochonk.ssm.decay_min", &q->ssm_decay_min);

    int64_t total_blocks = m5_req_int(g, "block_count", 1, 4096);
    int nx = m->hy.nextn;
    int n_trunk = (int)(total_blocks - nx);
    q->is_mtp_only = (nx == 1 && gguf_tensor(g, "blk.0.attn_norm.weight") == NULL);
    q->mtp_block_idx = nx == 1 ? n_trunk : -1;

    if (q->is_mtp_only) {
        int64_t ffe = 0;
        gguf_get_int_at(g, "nemochonk.expert_feed_forward_length", (uint64_t)n_trunk, &ffe);
        q->mtp_layer.is_recr = 0;
        q->mtp_layer.ffn_kind = M5_FFN_MOE;
        q->mtp_layer.n_ff_exp = (int)ffe;
        q->max_n_ff_exp = (int)ffe;
        q->layer = &q->mtp_layer;
        q->has_mtp = 1;
        m->is_mtp_model = 1;
        return;
    }

    int L = m->config.n_layers;
    q->layer = calloc((size_t)L, sizeof(M5Layer));
    if (!q->layer) load_fail(g->err, "malloc failed!");
    for (int l = 0; l < L; l++) {
        int64_t nkv = 0, ff = 0, ffe = 0;
        gguf_get_int_at(g, "nemochonk.attention.head_count_kv", (uint64_t)l, &nkv);
        gguf_get_int_at(g, "nemochonk.feed_forward_length", (uint64_t)l, &ff);
        gguf_get_int_at(g, "nemochonk.expert_feed_forward_length", (uint64_t)l, &ffe);
        if (ff < 0 || ffe < 0 || (ff > 0 && ffe > 0))
            gguf_fail(g, "nemochonk: layer cannot have both dense and MoE FFN%s", NULL);
        q->layer[l].is_recr = (nkv == 0);
        if (ffe > 0) {
            q->layer[l].ffn_kind = M5_FFN_MOE;
            q->layer[l].n_ff_exp = (int)ffe;
            if ((int)ffe > q->max_n_ff_exp) q->max_n_ff_exp = (int)ffe;
        } else if (ff > 0) {
            q->layer[l].ffn_kind = M5_FFN_DENSE;
            q->layer[l].n_ff = (int)ff;
            if ((int)ff > q->max_n_ff) q->max_n_ff = (int)ff;
        } else {
            q->layer[l].ffn_kind = M5_FFN_NONE;
        }
    }
    if (nx == 1) {
        int64_t ffe = 0;
        gguf_get_int_at(g, "nemochonk.expert_feed_forward_length", (uint64_t)n_trunk, &ffe);
        q->mtp_layer.is_recr = 0;
        q->mtp_layer.ffn_kind = M5_FFN_MOE;
        q->mtp_layer.n_ff_exp = (int)ffe;
        if ((int)ffe > q->max_n_ff_exp) q->max_n_ff_exp = (int)ffe;
    }
}

static int m5_f32_opt(RqModel *m, const float **dst, const char *name, size_t n, int copy, size_t *off, int required) {
    const Gguf *g = &m->gguf;
    const GgufTensor *t = gguf_tensor(g, name);
    if (!t) {
        if (!required) { *dst = NULL; return 0; }
        gguf_fail(g, "tensor %s not found", name);
    }
    uint64_t elems = 1;
    for (uint32_t i = 0; i < t->n_dims; i++) elems *= t->ne[i];
    if (elems != (uint64_t)n) gguf_fail(g, "tensor %s: unexpected element count", name);
    if (t->type != GGML_F32 && t->type != GGML_F16 && t->type != GGML_BF16)
        gguf_fail(g, "tensor %s: expected F32/F16/BF16", name);
    *off = (*off + 63) & ~(size_t)63;
    if (copy) {
        float *p = (float *)(m->m5->buf + *off);
        if (t->type == GGML_F32) {
            memcpy(p, t->data, n * sizeof(float));
        } else if (t->type == GGML_F16) {
            const uint16_t *h = (const uint16_t *)t->data;
            for (size_t i = 0; i < n; i++) p[i] = fp16_to_f32(h[i]);
        } else {
            const uint16_t *h = (const uint16_t *)t->data;
            for (size_t i = 0; i < n; i++) p[i] = bf16_f32(h[i]);
        }
        *dst = p;
    }
    *off += n * sizeof(float);
    return 1;
}

static void m5_f32(RqModel *m, const float **dst, const char *name, size_t n, int copy, size_t *off) {
    m5_f32_opt(m, dst, name, n, copy, off, 1);
}

static void m5_load_layer(RqModel *m, M5Layer *L, int bid, int is_mtp, int copy, size_t *off) {
    const Config *p = &m->config;
    const Hybrid *hy = &m->hy;
    M5Model *q = m->m5;
    int D = p->dim, H = p->n_heads, hd = p->head_dim, ns = q->n_stream;
    char nm[128];

    snprintf(nm, sizeof(nm), "blk.%d.attn_norm.weight", bid);
    m5_f32(m, &L->attn_norm, nm, (size_t)D, copy, off);

    if (!is_mtp) {
        snprintf(nm, sizeof(nm), "blk.%d.hc_attn_read.weight", bid);
        m5_f32(m, &L->hc_attn_read, nm, (size_t)ns, copy, off);
        snprintf(nm, sizeof(nm), "blk.%d.hc_attn_write.weight", bid);
        m5_f32(m, &L->hc_attn_write, nm, (size_t)ns, copy, off);
        snprintf(nm, sizeof(nm), "blk.%d.hc_attn_mix.weight", bid);
        m5_f32(m, &L->hc_attn_mix, nm, (size_t)ns * ns, copy, off);
    }

    if (L->is_recr) {
        int h = hy->nk, d = hy->dk, v = hy->dv, r = q->ssm_householder;
        snprintf(nm, sizeof(nm), "blk.%d.attn_q.weight", bid);
        q4e_mat_opt(m, &L->wq, nm, h * d, D, 0, 1);
        snprintf(nm, sizeof(nm), "blk.%d.attn_k.weight", bid);
        q4e_mat_opt(m, &L->wk, nm, h * d * r, D, 0, 1);
        snprintf(nm, sizeof(nm), "blk.%d.attn_v.weight", bid);
        q4e_mat_opt(m, &L->wv, nm, h * v * r, D, 0, 1);
        snprintf(nm, sizeof(nm), "blk.%d.attn_output.weight", bid);
        q4e_mat_opt(m, &L->wo, nm, D, h * v, 0, 1);
        snprintf(nm, sizeof(nm), "blk.%d.attn_gate.weight", bid);
        q4e_mat_opt(m, &L->wg, nm, h * v, D, 0, 1);
        snprintf(nm, sizeof(nm), "blk.%d.ssm_conv1d.weight", bid);
        m5_f32(m, &L->ssm_conv1d, nm, (size_t)hy->conv * hy->conv_dim, copy, off);
        snprintf(nm, sizeof(nm), "blk.%d.ssm_alpha.weight", bid);
        q4e_mat_opt(m, &L->ssm_alpha, nm, h, D, 0, 1);
        snprintf(nm, sizeof(nm), "blk.%d.ssm_beta.weight", bid);
        q4e_mat_opt(m, &L->ssm_beta, nm, h * r, D, 0, 1);
        snprintf(nm, sizeof(nm), "blk.%d.ssm_a.weight", bid);
        m5_f32(m, &L->ssm_a, nm, (size_t)h, copy, off);
        snprintf(nm, sizeof(nm), "blk.%d.ssm_dt.bias", bid);
        m5_f32(m, &L->ssm_dt_b, nm, (size_t)h, copy, off);
        snprintf(nm, sizeof(nm), "blk.%d.ssm_norm.weight", bid);
        m5_f32(m, &L->ssm_norm, nm, (size_t)h * v, copy, off);
    } else {
        int ih = q->idx_n_head, id = q->idx_head_dim;
        snprintf(nm, sizeof(nm), "blk.%d.attn_q.weight", bid);
        q4e_mat_opt(m, &L->wq, nm, H * hd, D, 0, 1);
        snprintf(nm, sizeof(nm), "blk.%d.attn_k.weight", bid);
        q4e_mat_opt(m, &L->wk, nm, hd, D, 0, 1);
        snprintf(nm, sizeof(nm), "blk.%d.attn_v.weight", bid);
        q4e_mat_opt(m, &L->wv, nm, hd, D, 0, 1);
        snprintf(nm, sizeof(nm), "blk.%d.attn_output.weight", bid);
        q4e_mat_opt(m, &L->wo, nm, D, H * hd, 0, 1);

        snprintf(nm, sizeof(nm), "blk.%d.indexer.q_norm.weight", bid);
        m5_f32(m, &L->idx_q_norm, nm, (size_t)D, copy, off);
        snprintf(nm, sizeof(nm), "blk.%d.indexer.q_norm.bias", bid);
        m5_f32(m, &L->idx_q_norm_b, nm, (size_t)D, copy, off);
        snprintf(nm, sizeof(nm), "blk.%d.indexer.k_norm.weight", bid);
        m5_f32(m, &L->idx_k_norm, nm, (size_t)id, copy, off);
        snprintf(nm, sizeof(nm), "blk.%d.indexer.k_norm.bias", bid);
        m5_f32(m, &L->idx_k_norm_b, nm, (size_t)id, copy, off);
        snprintf(nm, sizeof(nm), "blk.%d.indexer.attn_q_b.weight", bid);
        q4e_mat_opt(m, &L->idx_q_b, nm, ih * id, D, 0, 1);
        snprintf(nm, sizeof(nm), "blk.%d.indexer.attn_k.weight", bid);
        q4e_mat_opt(m, &L->idx_k, nm, id, D, 0, 1);
        snprintf(nm, sizeof(nm), "blk.%d.indexer.proj.weight", bid);
        q4e_mat_opt(m, &L->idx_proj, nm, ih, D, 0, 1);
    }

    if (L->ffn_kind == M5_FFN_NONE) return;

    snprintf(nm, sizeof(nm), "blk.%d.ffn_norm.weight", bid);
    m5_f32(m, &L->ffn_norm, nm, (size_t)D, copy, off);
    if (!is_mtp) {
        snprintf(nm, sizeof(nm), "blk.%d.hc_ffn_read.weight", bid);
        m5_f32(m, &L->hc_ffn_read, nm, (size_t)ns, copy, off);
        snprintf(nm, sizeof(nm), "blk.%d.hc_ffn_write.weight", bid);
        m5_f32(m, &L->hc_ffn_write, nm, (size_t)ns, copy, off);
        snprintf(nm, sizeof(nm), "blk.%d.hc_ffn_mix.weight", bid);
        m5_f32(m, &L->hc_ffn_mix, nm, (size_t)ns * ns, copy, off);
    }

    if (L->ffn_kind == M5_FFN_DENSE) {
        snprintf(nm, sizeof(nm), "blk.%d.ffn_up.weight", bid);
        q4e_mat_opt(m, &L->ffn_up, nm, L->n_ff, D, 0, 1);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_down.weight", bid);
        q4e_mat_opt(m, &L->ffn_down, nm, D, L->n_ff, 0, 1);
    } else {
        int ld = q->moe_latent_size, f = L->n_ff_exp, ne = q->n_experts;
        if (!is_mtp) {
            snprintf(nm, sizeof(nm), "blk.%d.hc_moe_read.weight", bid);
            m5_f32(m, &L->hc_moe_read, nm, (size_t)ns, copy, off);
        }
        snprintf(nm, sizeof(nm), "blk.%d.ffn_pre_exp_norm.weight", bid);
        m5_f32_opt(m, &L->ffn_pre_exp_norm, nm, (size_t)D, copy, off, !is_mtp);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_inp.weight", bid);
        q4e_mat_opt(m, &L->router, nm, ne, D, 0, 1);
        snprintf(nm, sizeof(nm), "blk.%d.exp_probs_b.bias", bid);
        m5_f32(m, &L->exp_probs_b, nm, (size_t)ne, copy, off);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_latent_down.weight", bid);
        q4e_mat_opt(m, &L->latent_down, nm, ld, D, 0, 1);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_latent_up.weight", bid);
        q4e_mat_opt(m, &L->latent_up, nm, D, ld, 0, 1);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_routed_norm.weight", bid);
        m5_f32(m, &L->routed_norm, nm, (size_t)ld, copy, off);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_up_exps.weight", bid);
        q4e_mat_opt(m, &L->up_exps, nm, f, ld, ne, 1);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_down_exps.weight", bid);
        q4e_mat_opt(m, &L->down_exps, nm, ld, f, ne, 1);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_up_shexp.weight", bid);
        q4e_mat_opt(m, &L->up_shexp, nm, f, D, 0, 1);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_down_shexp.weight", bid);
        q4e_mat_opt(m, &L->down_shexp, nm, D, f, 0, 1);
    }
}

static void m5_weights(RqModel *m, int copy) {
    M5Model *q = m->m5;
    const Config *p = &m->config;
    int D = p->dim, V = p->vocab_size;
    size_t off = 0;

    q4e_mat_opt(m, &q->embd, "token_embd.weight", V, D, 0, 1);
    if (p->shared_classifier) q->head = q->embd;
    else q4e_mat_opt(m, &q->head, "output.weight", V, D, 0, 1);

    if (!q->is_mtp_only) {
        m5_f32(m, &q->output_norm, "output_norm.weight", (size_t)D, copy, &off);
        m5_f32(m, &q->hc_head_read, "hc_head_read.weight", (size_t)q->n_stream, copy, &off);
        for (int l = 0; l < p->n_layers; l++)
            m5_load_layer(m, &q->layer[l], l, 0, copy, &off);
    }

    if (m->hy.nextn == 1) {
        int ml = q->mtp_block_idx;
        char nm[128];
        snprintf(nm, sizeof(nm), "blk.%d.nextn.eh_proj.weight", ml);
        if (q->is_mtp_only || gguf_tensor(&m->gguf, nm)) {
            m5_load_layer(m, &q->mtp_layer, ml, 1, copy, &off);
            q4e_mat_opt(m, &q->mtp_eh_proj, nm, D, 2 * D, 0, 1);
            snprintf(nm, sizeof(nm), "blk.%d.nextn.enorm.weight", ml);
            m5_f32(m, &q->mtp_enorm, nm, (size_t)D, copy, &off);
            snprintf(nm, sizeof(nm), "blk.%d.nextn.hnorm.weight", ml);
            m5_f32(m, &q->mtp_hnorm, nm, (size_t)D, copy, &off);
            snprintf(nm, sizeof(nm), "blk.%d.nextn.shared_head_norm.weight", ml);
            m5_f32(m, &q->mtp_head_norm, nm, (size_t)D, copy, &off);
            q->has_mtp = 1;
            if (!q->is_mtp_only) m->mtp.layer = ml;
        }
    }

    if (!copy) {
        q->buf_bytes = off;
        q->read_mapped = 0;
        q->read_experts = 0;
        q->read_head = gguf_tensor(&m->gguf, p->shared_classifier ? "token_embd.weight" : "output.weight")->size;
        for (uint64_t i = 0; i < m->gguf.n_t; i++) {
            const GgufTensor *t = &m->gguf.t[i];
            if (t->size == UINT64_MAX) continue;
            if (t->n_dims == 3) q->read_experts += t->size;
            q->read_mapped += t->size;
        }
    }
}

static void m5_free(RqModel *m) {
    if (!m->m5) return;
    if (!m->borrowed) {
        if (m->m5->repack_map) {
#if !defined(_WIN32)
            munmap(m->m5->repack_map, m->m5->repack_map_bytes);
#endif
        } else {
            free_big(m->m5->repack_buf, m->m5->repack_bytes);
        }
        free(m->m5->buf);
        if (!m->m5->is_mtp_only && !m->m5->is_mtp_view) free(m->m5->layer);
    }
    free(m->m5);
    m->m5 = NULL;
}

static void m5_rp_add_layer(Q4eRpItem *items, int *n, int cap, size_t *off, int mask,
                            const RqModel *m, M5Layer *L) {
    const Config *p = &m->config;
    const Hybrid *hy = &m->hy;
    const M5Model *q = m->m5;
    int D = p->dim, H = p->n_heads, hd = p->head_dim;
    if (L->is_recr) {
        int h = hy->nk, d = hy->dk, v = hy->dv, r = q->ssm_householder;
        q4e_rp_add(items, n, cap, off, mask, &L->wq, h * d, D, 0);
        q4e_rp_add(items, n, cap, off, mask, &L->wk, h * d * r, D, 0);
        q4e_rp_add(items, n, cap, off, mask, &L->wv, h * v * r, D, 0);
        q4e_rp_add(items, n, cap, off, mask, &L->wo, D, h * v, 0);
        q4e_rp_add(items, n, cap, off, mask, &L->wg, h * v, D, 0);
        q4e_rp_add(items, n, cap, off, mask, &L->ssm_alpha, h, D, 0);
        q4e_rp_add(items, n, cap, off, mask, &L->ssm_beta, h * r, D, 0);
    } else {
        int ih = q->idx_n_head, id = q->idx_head_dim;
        q4e_rp_add(items, n, cap, off, mask, &L->wq, H * hd, D, 0);
        q4e_rp_add(items, n, cap, off, mask, &L->wk, hd, D, 0);
        q4e_rp_add(items, n, cap, off, mask, &L->wv, hd, D, 0);
        q4e_rp_add(items, n, cap, off, mask, &L->wo, D, H * hd, 0);
        q4e_rp_add(items, n, cap, off, mask, &L->idx_q_b, ih * id, D, 0);
        q4e_rp_add(items, n, cap, off, mask, &L->idx_k, id, D, 0);
        q4e_rp_add(items, n, cap, off, mask, &L->idx_proj, ih, D, 0);
    }
    if (L->ffn_kind == M5_FFN_DENSE) {
        q4e_rp_add(items, n, cap, off, mask, &L->ffn_up, L->n_ff, D, 0);
        q4e_rp_add(items, n, cap, off, mask, &L->ffn_down, D, L->n_ff, 0);
    } else if (L->ffn_kind == M5_FFN_MOE) {
        int ld = q->moe_latent_size, f = L->n_ff_exp, ne = q->n_experts;
        q4e_rp_add(items, n, cap, off, mask, &L->router, ne, D, 0);
        q4e_rp_add(items, n, cap, off, mask, &L->latent_down, ld, D, 0);
        q4e_rp_add(items, n, cap, off, mask, &L->latent_up, D, ld, 0);
        q4e_rp_add(items, n, cap, off, mask, &L->up_exps, f, ld, ne);
        q4e_rp_add(items, n, cap, off, mask, &L->down_exps, ld, f, ne);
        q4e_rp_add(items, n, cap, off, mask, &L->up_shexp, f, D, 0);
        q4e_rp_add(items, n, cap, off, mask, &L->down_shexp, D, f, 0);
    }
}

static void m5_repack_all(RqModel *m, int fd, int drop, const char *cache_dir, LoadErr *e) {
    M5Model *q = m->m5;
    if (!q || m->repack <= 0) return;
    const Config *p = &m->config;
    int cap = (p->n_layers + (q->has_mtp ? 1 : 0)) * 20 + 16;
    Q4eRpItem *items = malloc((size_t)cap * sizeof(*items));
    if (!items) load_fail(e, "malloc failed!");
    int n = 0;
    size_t off = 0;
    int mask = m->repack;

    if (!q->is_mtp_only) {
        for (int l = 0; l < p->n_layers; l++)
            m5_rp_add_layer(items, &n, cap, &off, mask, m, &q->layer[l]);
    }
    if (q->has_mtp) {
        m5_rp_add_layer(items, &n, cap, &off, mask, m, &q->mtp_layer);
        q4e_rp_add(items, &n, cap, &off, mask, &q->mtp_eh_proj, p->dim, 2 * p->dim, 0);
    }
    if (!p->shared_classifier)
        q4e_rp_add(items, &n, cap, &off, mask, &q->head, p->vocab_size, p->dim, 0);
    if (n == 0 || off == 0) { free(items); return; }

    q4e_rp_execute(m, Q4E_RP_CACHE_ARCH_M5, fd, drop, cache_dir, items, n, off,
                   &q->repack_buf, &q->repack_bytes, &q->repack_map, &q->repack_map_bytes, e);
    free(items);
}

static void gguf_map_mtp(RqModel *m) {
    // the MTP block (MtpBlock): qwen35 with nextn_predict_layers 1, blk.<n_layers> after the main layers. Validated
    // from the tensor directory (every tensor present with its shape and a type the kernels take; norms F32); not
    // read. Other MTP layouts (several blocks, another architecture) are refused: the layer pattern of a
    // future one is unknown
    const Config *p = &m->config;
    const Gguf *g = &m->gguf;
    MtpBlock *x = &m->mtp;
    int dim = p->dim, hd = p->head_dim, hid = p->hidden_dim, kvd = p->n_kv_heads * hd, b = p->n_layers;
    if (!m->hy.on || m->hy.nextn != 1) {
        char a[64];
        snprintf(a, sizeof(a), "%s.nextn_predict_layers = %d", m->hy.on ? "qwen35" : "qwen3", m->hy.nextn);
        gguf_fail(g, "MTP (multi-token prediction) blocks: %s is not supported (qwen35 with one block only)", a);
    }
    struct { QuantizedTensor *t; const char *role; int d, k; } mt[] = {
        { &x->wq, "attn_q", p->n_heads * m->qh, dim }, { &x->wk, "attn_k", kvd, dim }, { &x->wv, "attn_v", kvd, dim },
        { &x->wo, "attn_output", dim, p->n_heads * hd }, { &x->w1, "ffn_gate", hid, dim }, { &x->w2, "ffn_down", dim, hid },
        { &x->w3, "ffn_up", hid, dim }, { &x->eh_proj, "nextn.eh_proj", dim, 2 * dim } };
    struct { const float **v; const char *role; int n; } nv[] = {
        { &x->attn_norm, "attn_norm", dim }, { &x->ffn_norm, "post_attention_norm", dim }, { &x->q_norm, "attn_q_norm", hd },
        { &x->k_norm, "attn_k_norm", hd }, { &x->enorm, "nextn.enorm", dim }, { &x->hnorm, "nextn.hnorm", dim },
        { &x->head_norm, "nextn.shared_head_norm", dim } };
    char name[96];
    for (size_t i = 0; i < sizeof(mt) / sizeof(mt[0]); i++) {
        snprintf(name, sizeof(name), "blk.%d.%s.weight", b, mt[i].role);
        gguf_matrix(m, mt[i].t, name, mt[i].d, mt[i].k, 0);
    }
    for (size_t i = 0; i < sizeof(nv) / sizeof(nv[0]); i++) {
        snprintf(name, sizeof(name), "blk.%d.%s.weight", b, nv[i].role);
        *nv[i].v = (const float *)gguf_weight(g, name, GGML_F32, nv[i].n, 0);
    }
    x->layer = b;
}

static void model_layers(RqModel *m, LoadErr *e) {
    // the layer maps: per layer its attention layer index (KV cache, attention weights) and its linear-attention
    // layer index (Qwen3.5: layer l is attention iff (l + 1) % interval == 0)
    int L = m->config.n_layers;
    m->kv_layer = malloc(L * sizeof(int));
    m->lin_layer = malloc(L * sizeof(int));
    if (!m->kv_layer || !m->lin_layer) load_fail(e, "malloc failed!");
    m->n_attn = 0;
    for (int l = 0, nl = 0; l < L; l++) {
        int att = m->q4e ? !m->q4e->layer[l].is_recr
                : m->m5  ? !m->m5->layer[l].is_recr
                         : (!m->hy.on || (l + 1) % m->hy.interval == 0);
        m->kv_layer[l] = att ? m->n_attn++ : -1;
        m->lin_layer[l] = att ? -1 : nl++;
    }
    // the schedule: identity for every Qwen model (application a = layer a). Inkling-2 (ink): the loop,
    // layers loop_start .. loop_end-1 repeated loop_passes times. GWENEDEG_TEST_LOOP=a:b:n (a test hook):
    // layers a..b repeated n times, each application with its own state slot (a fake loop, as Inkling's)
    int la = 0, lb = -1, ln = 1;
    if (m->ink) {
        la = m->ink->loop_start;
        lb = m->ink->loop_end - 1;
        ln = m->ink->loop_passes;
    } else if (m->q4e && m->q4e->loop && m->q4e->loop->T > 1) {
        la = m->q4e->loop->core_start;
        lb = m->q4e->loop->core_end - 1;
        ln = m->q4e->loop->T;
    } else {
        const char *tl = getenv("GWENEDEG_TEST_LOOP");
        if (!(tl && !m->mtp_of && sscanf(tl, "%d:%d:%d", &la, &lb, &ln) == 3 && la >= 0 && la <= lb && lb < L && ln >= 1))
            la = 0, lb = -1, ln = 1;
    }
    int NA = L + (lb - la + 1) * (ln - 1);
    m->n_apps = NA;
    m->app = malloc(NA * sizeof(LayerApp));
    if (!m->app) load_fail(e, "malloc failed!");
    m->n_kvs = m->n_ssm = 0;
    for (int a = 0, l = 0, pass = 0; a < NA; a++) {
        int kv = m->kv_layer[l] >= 0 ? m->n_kvs++ : -1, ls = m->lin_layer[l] >= 0 ? m->n_ssm++ : -1;
        m->app[a] = (LayerApp) { l, a, pass, kv, ls, ls >= 0 ? MIX_DN : MIX_ATT, FFN_DENSE, GLUE_PLAIN, HOOK_NONE };
        if (l == lb && pass + 1 < ln) l = la, pass++;
        else {
            l++;
            if (l > lb) pass = 0; // (the suffix after the loop is not a loop application)
        }
    }
}

static size_t norm_floats(const RqModel *m) {
    // the F32 tensors of gguf_copy_norms: floats
    const Config *p = &m->config;
    const Hybrid *hy = &m->hy;
    return (size_t)2 * p->n_layers * p->dim + p->dim + (size_t)2 * m->n_attn * p->head_dim +
           (size_t)hy->n_lin * (hy->conv * hy->conv_dim + 2 * hy->nv + hy->dv) + (m->mtp_of ? (size_t)2 * p->dim : 0); // (a view: + enorm, hnorm)
}

static void gguf_copy_norms(RqModel *m) {
    // The F32 tensors (norms; qwen35's conv kernel, transposed to tap-major, and ssm_a / ssm_dt / ssm_norm) are
    // copied into one buffer, attention ones per attention layer, the others per linear layer (after the memory
    // check: the first tensor data read)
    Config *p = &m->config;
    TransformerWeights *w = &m->weights;
    const Gguf *g = &m->gguf;
    const Hybrid *hy = &m->hy;
    int L = p->n_layers, dim = p->dim, hd = p->head_dim, NL = hy->n_lin;
    float *f = w->norms = malloc(norm_floats(m) * sizeof(float));
    if (!f) load_fail(g->err, "malloc failed!");
    // (n: layers, 1 for a plain name; sel: the layers with sel[l] >= 0, NULL all)
    struct { float **dst; const char *fmt; int n; const int *sel; int len; } nm[] = {
        { &w->rms_att_weight, "blk.%d.attn_norm.weight", L, NULL, dim },
        { &w->rms_ffn_weight, hy->on ? "blk.%d.post_attention_norm.weight" : "blk.%d.ffn_norm.weight", L, NULL, dim },
        { &w->rms_final_weight, "output_norm.weight", 1, NULL, dim },
        { &w->q_norm_weights, "blk.%d.attn_q_norm.weight", L, m->kv_layer, hd },
        { &w->k_norm_weights, "blk.%d.attn_k_norm.weight", L, m->kv_layer, hd },
        { &w->ssm_a, "blk.%d.ssm_a", NL ? L : 0, m->lin_layer, hy->nv },
        { &w->ssm_dt, "blk.%d.ssm_dt.bias", NL ? L : 0, m->lin_layer, hy->nv },
        { &w->ssm_norm, "blk.%d.ssm_norm.weight", NL ? L : 0, m->lin_layer, hy->dv } };
    for (size_t i = 0; i < sizeof(nm) / sizeof(nm[0]); i++) {
        if (!nm[i].n) continue;
        *nm[i].dst = f;
        for (int l = 0; l < nm[i].n; l++) {
            if (nm[i].sel && nm[i].sel[l] < 0) continue;
            char name[96];
            snprintf(name, sizeof(name), nm[i].fmt, l);
            memcpy(f, gguf_weight(g, name, GGML_F32, nm[i].len, 0), nm[i].len * sizeof(float));
            f += nm[i].len;
        }
    }
    if (NL) { // the conv kernels: (conv_dim, conv) in the file, per channel group (conv, n) here
        w->ssm_conv = f;
        for (int l = 0; l < L; l++) {
            if (m->lin_layer[l] < 0) continue;
            char name[96];
            snprintf(name, sizeof(name), "blk.%d.ssm_conv1d.weight", l);
            const float *src = (const float *)gguf_weight(g, name, GGML_F32, hy->conv, hy->conv_dim);
            // (per channel group, forward.c dn_prep: q heads, k heads, v heads; group g = channels c0 .. c0 + n - 1 at conv * c0)
            for (int g = 0; g < 2 * hy->nk + hy->nv; g++) {
                int n = g < 2 * hy->nk ? hy->dk : hy->dv;
                int c0 = g < 2 * hy->nk ? g * hy->dk : 2 * hy->nk * hy->dk + (g - 2 * hy->nk) * hy->dv;
                for (int c = 0; c < n; c++)
                    for (int j = 0; j < hy->conv; j++)
                        memcpy(f + (size_t)hy->conv * c0 + (size_t)j * n + c, src + (size_t)(c0 + c) * hy->conv + j, sizeof(float));
            }
            f += (size_t)hy->conv * hy->conv_dim;
        }
    }
}

static void gguf_map_weights(RqModel *m) {
    // the matrices (from the tensor directory: no tensor data read). Tensor names of llama.cpp's
    // convert_hf_to_gguf.py for qwen3 / qwen35 (no Q/K row permutation: that is done for the llama architecture
    // only; checked by the logits test against HF). ffn_gate / ffn_up / ffn_down are w1 / w3 / w2 (qwen35: the FFN
    // norm is post_attention_norm; gguf_copy_norms)
    Config *p = &m->config;
    TransformerWeights *w = &m->weights;
    const Hybrid *hy = &m->hy;
    int L = p->n_layers, dim = p->dim, hd = p->head_dim, qd = p->n_heads * hd, kvd = p->n_kv_heads * hd, NL = hy->n_lin;
    const Gguf *g = &m->gguf;
    if ((m->trl_cap = trl_count(g)) > 0 && !(m->trl_mats = calloc(m->trl_cap, sizeof(TrlMat)))) load_fail(g->err, "malloc failed!");
    const GgufTensor *te = gguf_tensor(g, "token_embd.weight");
    if (te && trl_type((int)te->type)) {
        // a coded embedding: its rows decoded at lookup from the mapping (embed_row)
        if (!(w->q_tokens = calloc(1, sizeof(QuantizedTensor)))) load_fail(g->err, "malloc failed!");
        trl_matrix(m, w->q_tokens, "token_embd.weight", p->vocab_size, dim, 1);
    } else
        gguf_matrices(m, &w->q_tokens, 1, NULL, "token_embd.weight", p->vocab_size, dim, 0);
    gguf_matrices(m, &w->wq, L, m->kv_layer, "blk.%d.attn_q.weight", p->n_heads * m->qh, dim, 0);
    gguf_matrices(m, &w->wk, L, m->kv_layer, "blk.%d.attn_k.weight", kvd, dim, 0);
    gguf_matrices(m, &w->wv, L, m->kv_layer, "blk.%d.attn_v.weight", kvd, dim, 0);
    gguf_matrices(m, &w->wo, L, m->kv_layer, "blk.%d.attn_output.weight", dim, qd, 0);
    gguf_matrices(m, &w->w1, L, NULL, "blk.%d.ffn_gate.weight", p->hidden_dim, dim, 0);
    gguf_matrices(m, &w->w2, L, NULL, "blk.%d.ffn_down.weight", dim, p->hidden_dim, 0);
    gguf_matrices(m, &w->w3, L, NULL, "blk.%d.ffn_up.weight", p->hidden_dim, dim, 0);
    if (NL) { // (alpha / beta: F32 in Qwen3.8-27B's file, [48, 5120], BF16 in the IQ3_S-mtp one; forward.c's fp32 path, f32_rows)
        gguf_matrices(m, &w->wqkv, L, m->lin_layer, "blk.%d.attn_qkv.weight", hy->conv_dim, dim, 0);
        gguf_matrices(m, &w->wz, L, m->lin_layer, "blk.%d.attn_gate.weight", hy->vdim, dim, 0);
        gguf_matrices(m, &w->wa, L, m->lin_layer, "blk.%d.ssm_alpha.weight", hy->nv, dim, 1);
        gguf_matrices(m, &w->wb, L, m->lin_layer, "blk.%d.ssm_beta.weight", hy->nv, dim, 1);
        gguf_matrices(m, &w->wso, L, m->lin_layer, "blk.%d.ssm_out.weight", dim, hy->vdim, 0);
    }
    int64_t nbands = 0;
    if (gguf_get_int(g, "trellis.lm_head_bands", &nbands) && nbands != 0)
        trl_bands(m, (int)nbands);
    else if (p->shared_classifier)
        w->wcls = w->q_tokens;
    else
        gguf_matrices(m, &w->wcls, 1, NULL, "output.weight", p->vocab_size, dim, 0);
    if (hy->nextn)
        gguf_map_mtp(m);
    if (m->trl) { // NariQ: every matmul weight coded (forward.c runs them as coded linears only), the embedding too or not
        PrepMat mt[PREP_MAX];
        int nm = prep_mats(m, mt);
        for (int i = 0; i < nm; i++)
            for (int l = 0; l < mt[i].n; l++)
                if (!mt[i].t[l].trl) gguf_fail(g, "a NariQ file with uncoded matrices is not supported%s", "");
        if (hy->nextn) gguf_fail(g, "a NariQ file with an MTP block is not supported%s", "");
    }
}

// ---------------------------------------------------------------------------- weight conversion

static void read_at(int fd, const void *base, void *dst, size_t n, const void *mapped) {
    // n bytes of the checkpoint at the file offset of `mapped` (a pointer into its mapping at base)
    // into dst with pread: the file pages are copied from the page cache without being mapped into
    // the process (no page faults, not part of our resident size, nothing to drop afterwards). Falls
    // back to copying from the mapping
    size_t done = 0;
#ifndef _WIN32
    off_t off = (off_t)((const char *)mapped - (const char *)base);
    while (done < n && fd >= 0) {
        ssize_t r = pread(fd, (char *)dst + done, n - done, off + (off_t)done);
        if (r <= 0) break;
        done += (size_t)r;
    }
#else
    (void)fd; (void)base;
#endif
    if (done < n)
        memcpy((char *)dst + done, (const char *)mapped + done, n - done);
}

static void drop_cached(int fd, const void *base, const void *mapped, size_t n) {
    // drops the page cache of n bytes of the file at the offset of `mapped` (the whole file if n == 0), after
    // read_at copied them: clean, unmapped pages go now instead of competing with the repacked copy for the RAM
    // (partial pages at the ends stay: the final whole-file call in load_model takes them). Per matrix, not per
    // work item: each call costs (an LRU drain on every CPU; per 64 KB item: +1.1 s on the 8B's 6 s cold load)
#if !defined _WIN32 && defined POSIX_FADV_DONTNEED
    if (fd >= 0) posix_fadvise(fd, (off_t)((const char *)mapped - (const char *)base), (off_t)n, POSIX_FADV_DONTNEED);
#else
    (void)fd; (void)base; (void)mapped; (void)n;
#endif
}


static int prep_mats(const RqModel *m, PrepMat *mt) {
    // the matmul weights prepare_weights converts (7 per layer, the classifier, Qwen3.5's linear layers): mt[13]
    const Config *p = &m->config;
    const TransformerWeights *w = &m->weights;
    const Hybrid *hy = &m->hy;
    int L = p->n_layers, dim = p->dim, hid = p->hidden_dim, NA = m->n_attn, NL = hy->n_lin;
    int qd = p->n_heads * p->head_dim, kvd = p->n_kv_heads * p->head_dim;
    if (m->mtp_of) { // an MTP view: its block's 7 matrices and eh_proj (token_embd and the classifier are the target's)
        PrepMat v[] = {
            { w->wq, 1, p->n_heads * m->qh, dim }, { w->wk, 1, kvd, dim }, { w->wv, 1, kvd, dim }, { w->wo, 1, dim, qd },
            { w->w1, 1, hid, dim }, { w->w2, 1, dim, hid }, { w->w3, 1, hid, dim }, { w->eh_proj, 1, dim, 2 * dim } };
        memcpy(mt, v, sizeof(v));
        return sizeof(v) / sizeof(v[0]);
    }
    PrepMat t[] = {
        { w->wq, NA, p->n_heads * m->qh, dim }, { w->wk, NA, kvd, dim }, { w->wv, NA, kvd, dim }, { w->wo, NA, dim, qd },
        { w->w1, L, hid, dim }, { w->w2, L, dim, hid }, { w->w3, L, hid, dim }, { w->wcls, 1, p->vocab_size, dim },
        { w->wqkv, NL, hy->conv_dim, dim }, { w->wz, NL, hy->vdim, dim }, { w->wa, NL, hy->nv, dim },
        { w->wb, NL, hy->nv, dim }, { w->wso, NL, dim, hy->vdim } };
    memcpy(mt, t, sizeof(t));
    int n = sizeof(t) / sizeof(t[0]);
    if (m->n_bands) { // a banded classifier: its bands instead of wcls (the container converts nothing)
        mt[7] = mt[--n];
        for (int b = 0; b < m->n_bands; b++)
            mt[n++] = (PrepMat) { &m->cls_bands[b], 1, m->cls_bands[b].trl->d, dim };
    }
    return n;
}

static int repack_type(int mask, int type) {
    // the layout of a matmul weight of this (file) type under RqModelOpts.repack mask (RQ_REPACK_*)
    int bit = type == GGML_IQ3_S ? RQ_REPACK_IQ3_S : type == GGML_IQ3_XXS ? RQ_REPACK_IQ3_XXS : 0;
    return mask > 0 && (mask & (RQ_REPACK_ALL | bit)) && bit ? iq_repack_type(type) : type;
}

static int repack_types(RqModel *m) {
    // RqModelOpts.repack: the matmul weights' types -> their --repack layouts (iq_repack_type: IQ3_XXS / IQ3_S on the
    // AVX-512 builds), before the memory estimate and prepare_weights; how many. (A tied classifier's embedding rows still
    // come from the file's blocks: iq_dequant_row reads them as the base type)
    if (m->ink || m->q4e || m->m5) return 0; // (Inkling / qwen4exp / nemochonk weights stay in the mapping)
    if (m->repack <= 0 || !m->is_gguf) return 0;
    PrepMat mt[PREP_MAX];
    int nm = prep_mats(m, mt), n = 0;
    for (int i = 0; i < nm; i++)
        for (int l = 0; l < mt[i].n; l++) {
            QuantizedTensor *t = mt[i].t + l;
            int r = repack_type(m->repack, t->type);
            n += r != t->type;
            t->type = r;
        }
    return n;
}

static int act256_auto(const RqModel *m) {
    // RqModelOpts.act256 0 (auto): on for a GGUF file whose matmul weights (the 2-D tensors but token_embd) are at least
    // half, by values, of the types with --act256 kernels (Q2_K, the i-quants, Q3_K .. Q6_K: their prefill GEMMs gain
    // 1.05-1.3x, docs/v4h.md sections 10-13); off for the others (Q8_0, F32 / BF16, NariQ, .bin: their kernels fold per
    // 32 whatever the activations, so the flag would only cost them). From the file's tensor table, never from the build:
    // the same command gives the same bits everywhere
    if (!m->is_gguf || !m->gguf.t) return 0;
    uint64_t flat = 0, all = 0;
    for (uint64_t i = 0; i < m->gguf.n_t; i++) {
        const GgufTensor *t = &m->gguf.t[i];
        if (t->n_dims != 2 || (t->name_len == 17 && !memcmp(t->name, "token_embd.weight", 17))) continue;
        uint64_t n = t->ne[0] * t->ne[1];
        all += n;
        if (iq_type((int)t->type) || (t->type >= GGML_Q3_K && t->type <= GGML_Q6_K)) flat += n;
    }
    return all && 2 * flat >= all;
}

static void act256_flags(RqModel *m) {
    // RqModelOpts.act256: every matmul weight's kernels take the activations' scale per 256 (QuantizedTensor.act256)
    if (m->ink || m->q4e || m->m5) return;
    PrepMat mt[PREP_MAX];
    int nm = prep_mats(m, mt);
    for (int i = 0; i < nm; i++)
        for (int l = 0; l < mt[i].n; l++) {
            mt[i].t[l].act256 = m->act256;
            mt[i].t[l].fast_act = m->fast_act;
        }
}

static int prep_pack(const PrepMat *mt, int nm, char *warning, size_t wlen) {
    // 1 if the Q8_0 matrices are repacked for the SIMD kernels (else a warning, if not NULL)
    int pack = 0;
    (void)mt; (void)nm; (void)warning; (void)wlen;
#ifdef GWENEDEG_Q8X
    pack = 1;
    for (int i = 0; i < nm && pack; i++) {
        int q8 = 0; // (roles without a Q8_0 matrix do not count: e.g. F32 alpha / beta of 12 rows)
        for (int l = 0; l < mt[i].n && !q8; l++)
            q8 = mt[i].t[l].type == GGML_Q8_0;
        if (q8 && !q8x_ok(mt[i].d, mt[i].k, GS)) {
            if (warning)
                snprintf(warning, wlen, "weights not packable for the SIMD Q8_0 kernels (GS %d, %d x %d), using the generic ones", GS, mt[i].d, mt[i].k);
            pack = 0;
        }
    }
#endif
    return pack;
}

static size_t prep_bytes(const QuantizedTensor *t, int d, int k, int pack) {
    // a matrix's place in the packed buffer (64-byte multiples)
    size_t sz = (size_t)d * k + (size_t)d * (k / GS) * sizeof(float); // (generic kernels on GGUF Q8_0: q / s arrays)
    if (t->trl) // NariQ: the codes as in the file, TRL_PAD readable bytes after
        sz = trl_code_bytes(t->trl->bits, d, k) + TRL_PAD;
    else if (t->type == GGML_Q4_0) // compact native Q4_0 (18 B/32, 1x file RAM)
        sz = (size_t)d * (k / 32) * 18;
    else if (t->type == GGML_Q4_1) // compact native Q4_1 (20 B/32, 1x file RAM)
        sz = (size_t)d * (k / 32) * 20;
    else if (t->type == GGML_F16)  // compact native F16 (2 B/elem, 1x file RAM)
        sz = (size_t)d * k * sizeof(uint16_t);
    else if (fp_type(t->type))     // F32 / BF16: widened to F32 rows
        sz = (size_t)d * k * sizeof(float);
    else if (t->type != GGML_Q8_0) // Q2_K .. Q6_K, the i-quants (GGUF; d % 16 == 0, k % 256 == 0 checked)
        sz = lq_size(t->type, d, k);
#ifdef GWENEDEG_Q8X
    else if (pack)
        sz = q8x_size(d, k, GS);
#endif
    (void)pack;
    return (sz + 63) / 64 * 64;
}

typedef struct { QuantizedTensor *t; int d, k, bpi; size_t off; long it0; } PrepItem; // a matrix of prepare_weights

typedef struct {
    const PrepItem *job; long nit;
    uint8_t *packed; size_t total, pg_chunk; long npg;
    size_t rows_max; int kmax, gguf, pack, fd;
    long *left;                   // drop: per matrix its items not done yet (the last one drops its page cache), else NULL
    const void *base;             // the file mapping (read_at)
    long next_pg, next_it; int bad; // shared: claim counters; bad: 1 a corrupt scale, 2 no memory, 4 an F32 inf / NaN
} PrepJob;

static void prep_item_done(PrepJob *P, int j) {
    // drop: the page cache of matrix j's rows in the file once its last item is done
    if (!P->left || __atomic_sub_fetch(&P->left[j], 1, __ATOMIC_ACQ_REL) != 0) return;
    const PrepItem *it = &P->job[j];
    const QuantizedTensor *t = it->t;
    if (t->trl)
        drop_cached(P->fd, P->base, t->b, trl_code_bytes(t->trl->bits, it->d, it->k));
    else if (t->b) {
        drop_cached(P->fd, P->base, t->b, t->type == GGML_F32 ? (size_t)it->d * it->k * sizeof(float)
                                          : (t->type == GGML_BF16 || t->type == GGML_F16) ? (size_t)it->d * it->k * sizeof(uint16_t)
                                          : t->type == GGML_Q4_0 ? (size_t)it->d * (it->k / 32) * 18
                                          : t->type == GGML_Q4_1 ? (size_t)it->d * (it->k / 32) * 20
                                          : t->type != GGML_Q8_0 ? (size_t)it->d * (it->k / lq_unit(t->type)) * lq_block_bytes(t->type)
                                                                 : (size_t)it->d * (it->k / 32) * Q8_0_BLOCK);
    } else {
        drop_cached(P->fd, P->base, t->q, (size_t)it->d * it->k);
        drop_cached(P->fd, P->base, t->s, (size_t)it->d * (it->k / GS) * sizeof(float));
    }
}

static void prepare_worker(void *arg, int tid, int nt) {
    // prepare_weights' parallel part: pre-fault the destination (2 MB per item), then convert the
    // items (runs of 16-row blocks of one matrix), both claimed from shared counters
    (void)tid; (void)nt;
    PrepJob *P = arg;
    const PrepItem *job = P->job;
    size_t rows_max = P->rows_max;
    int kmax = P->kmax, gguf = P->gguf, pack = P->pack, fd = P->fd, bad = 0;
#if !defined _WIN32 && defined MADV_POPULATE_WRITE
    for (long c; (c = __atomic_fetch_add(&P->next_pg, 1, __ATOMIC_RELAXED)) < P->npg;) {
        size_t a = (size_t)c * P->pg_chunk, e = a + P->pg_chunk < P->total ? a + P->pg_chunk : P->total;
        madvise(P->packed + a, e - a, MADV_POPULATE_WRITE); // (errors ignored: plain faults then)
    }
#endif
    // scratch: source rows (VNNI: q / s before packing; GGUF: the blocks, Q8_0 the largest)
    int8_t *qb = malloc(rows_max * kmax);
    float *sb = malloc(rows_max * (kmax / GS) * sizeof(float));
    uint8_t *bb = gguf ? malloc(rows_max * (kmax / 32) * Q8_0_BLOCK) : NULL;
    if (!qb || !sb || (gguf && !bb)) {
        free(qb);
        free(sb);
        free(bb);
        __atomic_fetch_or(&P->bad, 2, __ATOMIC_RELAXED);
        return; // (the other threads do the work; the load fails anyway)
    }
    int jj = 0;
    for (long i0; (i0 = __atomic_fetch_add(&P->next_it, 4, __ATOMIC_RELAXED)) < P->nit;)
    for (long it = i0; it < i0 + 4 && it < P->nit; it++) {
        while (it >= job[jj + 1].it0) jj++; // (items in order per claim)
        while (it < job[jj].it0) jj--;
        QuantizedTensor *t = job[jj].t;
        int k = job[jj].k, ng = k / GS, nblk = (job[jj].d + 15) / 16; // (VNNI: d % 16 == 0)
        int rb0 = (int)(it - job[jj].it0) * job[jj].bpi;
        int nb = nblk - rb0 < job[jj].bpi ? nblk - rb0 : job[jj].bpi;
        size_t r0 = (size_t)rb0 * 16, nr = (size_t)nb * 16;
        if (r0 + nr > (size_t)job[jj].d) nr = job[jj].d - r0;
        if (t->trl) { // NariQ: the tile rows as they are (any bits are valid codes)
            size_t bb = trl_block_bytes(t->trl);
            read_at(fd, P->base, t->trl->codes + (size_t)rb0 * bb, (size_t)nb * bb, t->b + (size_t)rb0 * bb);
            prep_item_done(P, jj);
            continue;
        }
        if (t->raw) { // compact native Q4_0 / Q4_1 / F16: copied directly at 1x file RAM, scales/values validated
            size_t rowb = t->type == GGML_Q4_0 ? (size_t)ng * 18
                        : t->type == GGML_Q4_1 ? (size_t)ng * 20
                                               : (size_t)k * sizeof(uint16_t);
            uint8_t *dst = t->raw + r0 * rowb;
            read_at(fd, P->base, dst, nr * rowb, t->b + r0 * rowb);
            size_t nchk = t->type == GGML_F16 ? nr * k : nr * ng;
            if (!raw_blocks_ok(t->type, dst, nchk))
                bad |= (t->type == GGML_F16 ? 4 : 1);
            prep_item_done(P, jj);
            continue;
        }
        if (t->f) { // F32 / BF16: widened to F32 rows; inf / NaN is a corrupt file
            float *dst = t->f + r0 * k;
            if (t->type == GGML_BF16) {
                size_t n = nr * k;
                uint16_t *src = (uint16_t *)dst + n;
                read_at(fd, P->base, src, n * sizeof(uint16_t), t->b + r0 * k * sizeof(uint16_t));
                for (size_t i = 0; i < n; i++) {
                    uint32_t u = (uint32_t)src[i] << 16;
                    memcpy(dst + i, &u, 4);
                }
            } else
                read_at(fd, P->base, dst, nr * k * sizeof(float), t->b + r0 * k * sizeof(float));
            for (size_t i = 0; i < nr * k; i++) {
                uint32_t u;
                memcpy(&u, dst + i, 4);
                bad |= ((u & 0x7f800000u) == 0x7f800000u) << 2;
            }
            prep_item_done(P, jj);
            continue;
        }
        if (t->kp) { // Q3_K .. Q6_K: blocks of nr rows (k / 256 each) -> Q3P / Q4P / Q5P / Q6P; Q2_K, i-quants: iquants.h
            int iq = iq_type(t->type), blkb = lq_block_bytes(t->type);
            int unit = lq_unit(t->type); // (256 columns per block; IQ4_NL, Q2_0: 64)
            size_t rowb = (size_t)(k / unit) * blkb;
            read_at(fd, P->base, bb, nr * rowb, t->b + r0 * rowb);
            for (size_t i = 0; i < nr * (k / unit); i++)
                bad |= !(iq ? iq_block_ok(t->type, bb + i * blkb) : kq_block_ok(t->type, bb + i * blkb));
            uint8_t *dst = t->kp + (size_t)rb0 * (k / unit) * lq_sb_bytes(t->type);
            if (iq)
                iq_pack_blocks(t->type, dst, bb, nb, k);
            else
                kq_pack_blocks(t->type, dst, bb, nb, k);
            prep_item_done(P, jj);
            continue;
        }
        int8_t *q = pack ? qb : t->q + r0 * k;
        float *s = pack ? sb : t->s + r0 * ng;
        if (t->b) { // GGUF Q8_0 (GS == 32: one block per group)
            read_at(fd, P->base, bb, nr * ng * Q8_0_BLOCK, t->b + r0 * ng * Q8_0_BLOCK);
            bad |= !q8_from_blocks(q, s, bb, nr * ng);
        } else {
            read_at(fd, P->base, q, nr * k, t->q + r0 * k);
            read_at(fd, P->base, s, nr * ng * sizeof(float), t->s + r0 * ng);
        }
#ifdef GWENEDEG_Q8X
        if (pack)
            q8x_pack_blocks(t->p + (size_t)rb0 * ng * Q8X_BLOCK_STRIDE(GS), qb, sb, nb, k, GS);
#endif
        prep_item_done(P, jj);
    }
    free(qb);
    free(sb);
    free(bb);
    if (bad)
        __atomic_fetch_or(&P->bad, bad, __ATOMIC_RELAXED);
}

static int prepare_weights(RqModel *m, int fd, int drop, LoadErr *e, char *warning, size_t wlen) {
    // Converts every matmul weight (7 per layer + the classifier) once at load, into one allocation,
    // in one parallel loop over (matrix, block of rows) items:
    //   VNNI build: repacked into the Q8P layout of kernels_avx512.h (group size GS: 64 for .bin,
    //     32 for GGUF; the same size as the Q8_0 data with fp32 scales)
    //   generic kernels on a GGUF file: its Q8_0 blocks (fp16 scale + 32 int8) into the q / s
    //     arrays the .bin format has (fp16 -> fp32 is exact)
    //   generic kernels on a .bin file: nothing to do, q / s are the mapping
    //   GGUF Q3_K / Q4_K / Q5_K / Q6_K tensors (any build): repacked into the Q3P / Q4P / Q5P / Q6P layouts of kquants.h,
    //   Q2_K and the i-quants into the layouts of iquants.h
    // The source rows are read with pread (read_at), not through the mapping: only the norms and
    // the token embedding rows looked up later (the classifier is shared with them) are ever
    // mapped. The destination is pre-faulted in parallel (MADV_POPULATE_WRITE, 2 MB per call).
    // (On the thread pool of threads.h, like the forward passes: no second set of threads)
    // Was: faults on both sides + one MADV_DONTNEED of the mapped source per tensor, ~90 ms; now
    // ~25 ms (12 threads). drop: the page cache of each matrix is dropped once it is converted (drop_cached).
    // Returns 1 if the weights were converted (0: a .bin on the generic kernels, which run from the mapping)
    if (m->ink || m->q4e || m->m5) return 0; // (the mapping is the weight store for Inkling / qwen4exp / nemochonk)
    TransformerWeights *w = &m->weights;
    PrepMat mt[PREP_MAX];
    int nm = prep_mats(m, mt);
    int gguf = w->wq[0].b != NULL, pack = prep_pack(mt, nm, warning, wlen);
    if (!pack && !gguf)
        return 0;
    int nt = 0, kmax = 0;
    for (int i = 0; i < nm; i++) {
        nt += mt[i].n;
        if (mt[i].n > 0)
            kmax = mt[i].k > kmax ? mt[i].k : kmax;
    }

    // the matrices in order, their place in the packed buffer, and the work items: runs of
    // bpi(k) 16-row blocks, ~64 KB of source rows each
    PrepItem *job = malloc((nt + 1) * sizeof(*job));
    if (!job) load_fail(e, "malloc failed!");
    size_t off = 0;
    long nit = 0;
    int j = 0;
    for (int i = 0; i < nm; i++)
        for (int l = 0; l < mt[i].n; l++, j++) {
            // items of 16-row blocks (the VNNI blocks; the generic conversion uses the same split)
            int bpi = 65536 / (16 * mt[i].k);
            QuantizedTensor *t = mt[i].t + l;
            job[j].t = t;
            job[j].d = mt[i].d;
            job[j].k = mt[i].k;
            job[j].bpi = bpi > 0 ? bpi : 1;
            job[j].off = off;
            job[j].it0 = nit;
            off += prep_bytes(t, mt[i].d, mt[i].k, pack);
            nit += ((mt[i].d + 15) / 16 + job[j].bpi - 1) / job[j].bpi;
        }
    job[nt].it0 = nit;
    size_t total = off;
    w->packed = alloc_big(total);
    if (!w->packed) {
        free(job);
        load_fail(e, "malloc failed!");
    }
    w->packed_size = total;
    for (j = 0; j < nt; j++) {
        QuantizedTensor *t = job[j].t;
        size_t nq = (size_t)job[j].d * job[j].k;
        if (t->trl) {
            t->trl->codes = w->packed + job[j].off;
            memset(t->trl->codes + trl_code_bytes(t->trl->bits, job[j].d, job[j].k), 0, TRL_PAD); // (read, never used)
        } else if (raw_mat_type(t->type))
            t->raw = w->packed + job[j].off;
        else if (fp_type(t->type))
            t->f = (float *)(w->packed + job[j].off);
        else if (t->type != GGML_Q8_0)
            t->kp = w->packed + job[j].off;
#ifdef GWENEDEG_Q8X
        else if (pack)
            t->p = w->packed + job[j].off;
#endif
        else { // generic kernels on GGUF: q / s arrays
            t->q = (int8_t *)(w->packed + job[j].off);
            t->s = (float *)(w->packed + job[j].off + nq); // (nq is a multiple of 16 * GS)
        }
    }
    size_t rows_max = 65536 / kmax > 16 ? 65536 / kmax : 16;
    rows_max = rows_max / 16 * 16 + 16;
    size_t pg_chunk = (size_t)2 << 20;
    long *left = drop ? malloc(nt * sizeof(long)) : NULL;
    for (j = 0; left && j < nt; j++)
        left[j] = job[j + 1].it0 - job[j].it0;
    PrepJob pj = { job, nit, w->packed, total, pg_chunk, (long)((total + pg_chunk - 1) / pg_chunk), rows_max, kmax,
                   gguf, pack, fd, left, m->data, 0, 0, 0 };
    rq_parallel(prepare_worker, &pj);
    int bad = pj.bad;
    free(job);
    free(left);
    if (bad & 2) load_fail(e, "malloc failed!");
    if (bad & 1) load_fail(e, "Corrupt checkpoint: a weight scale (fp16 d / dmin) is inf or NaN");
    if (bad) load_fail(e, "Corrupt checkpoint: an F32 weight is inf or NaN");
    return 1;
}

// ---------------------------------------------------------------------------- memory estimates

static int seq_checkpoints(const RqModel *m, int n) {
    // the recurrent-state checkpoints a sequence keeps at most (rq_seq_checkpoint_at; n > 0: rq_seq_set_checkpoints(n),
    // e.g. the server's --checkpoints): read only here
    return m->hy.on ? (n > 0 ? n : RQ_SEQ_CK) : 0;
}

static void seq_mem(const RqModel *m, int cap, int kv_type, int ck, RqSeqMem *o) {
    // rq_seq_new's buffers (KV cache of whole attention blocks, tokens, state) and its checkpoints (ck_slot)
    size_t kv_len = ((size_t)cap + ATT_P - 1) / ATT_P * ATT_P;
    size_t tiles = (size_t)m->n_kvs * (kv_len / ATT_T) * m->config.n_kv_heads;
    // (= rq_seq_kv_bytes at cap)
    o->kv = mem_pages(tiles * kv_tile_bytes(kv_type, m->config.head_dim, 0)) + mem_pages(tiles * kv_tile_bytes(kv_type, m->config.head_dim, 1)) +
            (size_t)cap * sizeof(int);
    if (m->m5 && m->n_kvs > 0)
        o->kv += mem_pages((size_t)m->n_kvs * (size_t)cap * (size_t)m->m5->idx_head_dim * sizeof(uint16_t));
    // Inkling: each application also owns the last conv_k - 1 inputs of its K, V, post-attention and
    // post-FFN convs (2 * kv_dim + 2 * dim channels); no DeltaNet state or checkpoints
    o->state = m->ink ? mem_pages((size_t)m->n_apps * (2 * m->kv_dim + 2 * m->config.dim) * (m->ink->conv_k - 1) * sizeof(float))
                      : m->hy.on ? mem_pages((size_t)m->n_ssm * m->ssm_layer * sizeof(float)) : 0;
    o->checkpoints = seq_checkpoints(m, ck);
    o->total = o->kv + (1 + (size_t)o->checkpoints) * o->state;
}

static size_t ctx_mem(const RqModel *m, int nb, int max_ctx, int nt) {
    // rq_ctx_new's buffers for nb rows and max_ctx positions on nt threads (the large ones, all of them: what
    // the passes touch at most)
    const Config *p = &m->config;
    const Hybrid *hy = &m->hy;
    size_t xs = m->xs, hid = p->hidden_dim, hd = p->head_dim, V = p->vocab_size;
    size_t lw = hy->on ? (size_t)hy->conv_dim + hy->vdim + 2 * hy->nv : 0, qd = (size_t)p->n_heads * m->qh;
    size_t ng = xs / GS + hid / GS;
    size_t row = 4 * (p->dim + xs + qd + lw + 2 * (size_t)m->kv_dim + 2 * hid + hd) + xs + hid + 8 * ng; // floats, int8, scales
    if (m->kq) row += 4 * ng + 4 * (xs / 16 + hid / 16);
    size_t att_nb = ((size_t)max_ctx + ATT_P - 1) / ATT_P, blk = (size_t)(ATT_P + ATT_PSTRIDE(hd)) * sizeof(float);
    size_t n = row + 12 * V + (size_t)nt * 2 * ATT_P * hd * sizeof(float) + (size_t)p->n_heads * att_nb * blk;
    if (m->trl) n += trl_ctx_bytes(m, nb > 1 ? nb : 1, nt); // (NariQ: trl_pass's scratch)
    if (nb > 1) {
        size_t vr = (size_t)m->att_rows * m->kv_mul; // (per thread: the scores, the partial results)
        n += (size_t)nb * row + (size_t)nt * (att_scores_floats(vr, att_nb) + vr * att_nb * ATT_PSTRIDE(hd)) * sizeof(float);
#ifdef GWENEDEG_KQX
        size_t kmax = hid > xs ? hid : xs;
        if (m->kq) n += (size_t)nt * ((GEMM_SCRATCH(kmax) + 63) / 64 * 64);
#endif
    }
    return n;
}

static void model_mem(RqModel *m, int kv_type, int ck) {
    // the estimates (rq_model_mem) from the shapes and the tensor directory (no tensor data read)
    RqModelMem *o = &m->mem;
    if (m->m5) {
        const M5Model *q = m->m5;
        size_t V = m->config.vocab_size, cap = 1;
        while (cap < 2 * V) cap <<= 1;
        size_t meta = m->gguf.data_off;
        o->weights = q->read_mapped + q->buf_bytes;
        o->read = q->read_mapped + q->buf_bytes;
        o->runtime = V * (sizeof(char *) + 3 * sizeof(int)) + cap * 8 + 2 * meta +
                     ctx_mem(m, RQ_BATCH_DEFAULT, m->config.seq_len, rq_threads()) + ((size_t)64 << 20);
        seq_mem(m, m->config.seq_len, kv_type, ck, &o->seq);
        o->total = o->weights + o->runtime + o->seq.total;
        return;
    }
    if (m->q4e) {
        const Q4eModel *q = m->q4e;
        size_t V = m->config.vocab_size, cap = 1;
        while (cap < 2 * V) cap <<= 1;
        size_t meta = m->gguf.data_off;
        o->weights = q->read_mapped + q->buf_bytes;
        o->read = q->read_mapped + q->buf_bytes;
        o->runtime = V * (sizeof(char *) + 3 * sizeof(int)) + cap * 8 + 2 * meta +
                     ctx_mem(m, RQ_BATCH_DEFAULT, m->config.seq_len, rq_threads()) + ((size_t)64 << 20);
        seq_mem(m, m->config.seq_len, kv_type, ck, &o->seq);
        o->total = o->weights + o->runtime + o->seq.total;
        return;
    }
    if (m->ink) {
        // Inkling: the mapped matrices (all experts), the copied F32 / narrowed BF16 rows, the tokenizer
        // and one sequence's 48 KV slots and conv states. read: a decoded token's bytes with all experts
        // counted (the routed-expert traffic is the forward's routing-dependent share of read_experts)
        const InkModel *ink = m->ink;
        size_t V = m->config.vocab_size, cap = 1;
        while (cap < 2 * V) cap <<= 1;
        size_t meta = m->gguf.data_off;
        size_t embd = gguf_tensor(&m->gguf, "token_embd.weight")->size;
        o->weights = embd + ink->read_head + ink->read_mapped + ink->read_experts + ink->buf_bytes;
        o->read = ink->read_mapped + ink->read_experts + ink->read_head + ink->buf_bytes +
                  ink_row_bytes(ink->embd.type, m->config.dim);
        // the context: ctx_mem's shared buffers (rq_ctx_new makes them for every family) and the Inkling pass's own
        // scratch, MoE op and rows (rq_ink_ctx_bytes: at RQ_BATCH_MAX rows and the model's whole context this is the
        // larger of the two - hundreds of MB at a real dim - and it is what --mem's admission must see)
        o->runtime = V * (sizeof(char *) + 3 * sizeof(int)) + cap * 8 + 2 * meta +
                     ctx_mem(m, RQ_BATCH_DEFAULT, m->config.seq_len, rq_threads()) +
                     rq_ink_ctx_bytes(m, RQ_BATCH_DEFAULT, m->config.seq_len, rq_threads()) + ((size_t)8 << 20);
        seq_mem(m, m->config.seq_len, kv_type, ck, &o->seq);
        o->total = o->weights + o->runtime + o->seq.total;
        return;
    }
    PrepMat mt[PREP_MAX];
    int nm = prep_mats(m, mt), pack = prep_pack(mt, nm, NULL, 0);
    size_t wb = 0;
    if (!pack && !m->is_gguf) // (the generic kernels on a .bin: the weights are the file's mapping)
        wb = m->file_size;
    else
        for (int i = 0; i < nm; i++)
            for (int l = 0; l < mt[i].n; l++)
                wb += prep_bytes(mt[i].t + l, mt[i].d, mt[i].k, pack);
    o->weights = wb + norm_floats(m) * sizeof(float);
    o->read = o->weights;
    if (m->mtp_of) { // (a view's pass also reads the target's classifier rows it computes and one token_embd row)
        const RqModel *t = m->mtp_of;
        const QuantizedTensor *e = t->weights.q_tokens;
        PrepMat tm[PREP_MAX];
        int tp = prep_pack(tm, prep_mats(t, tm), NULL, 0), dim = m->config.dim, nv = m->config.vocab_size;
        int rows = m->cls_n[1] ? m->cls_n[0] + m->cls_n[1] : nv;
        o->read += (size_t)((double)prep_bytes(t->weights.wcls, nv, dim, tp) * rows / nv);
        o->read += e->type == GGML_Q8_0 ? (size_t)dim / 32 * Q8_0_BLOCK : (size_t)dim / lq_unit(e->type) * lq_block_bytes(e->type);
    }
    // the tokenizer (vocab, lengths, scores, added; its hash table; the strings: within the metadata's size), the
    // file's metadata (GGUF: mapped and read by the tokenizer; .bin: the .tokenizer file, about), a compute
    // context, the process (code, thread stacks, heap: measured ~8 MiB)
    size_t V = m->config.vocab_size, cap = 1;
    while (cap < 2 * V) cap <<= 1;
    size_t meta = m->is_gguf ? m->gguf.data_off : 16 * V;
    if (m->mtp_of) // (an MTP view: a context only; the tokenizer, the metadata and the process are the target's)
        o->runtime = ctx_mem(m, RQ_BATCH_DEFAULT, m->config.seq_len, rq_threads());
    else
        o->runtime = V * (sizeof(char *) + 3 * sizeof(int)) + cap * 8 + 2 * meta +
                     ctx_mem(m, RQ_BATCH_DEFAULT, m->config.seq_len, rq_threads()) + ((size_t)8 << 20);
    seq_mem(m, m->config.seq_len, kv_type, ck, &o->seq);
    o->total = o->weights + o->runtime + o->seq.total;
}

double rq_mem_available(void) {
#ifdef __linux__
    FILE *f = fopen("/proc/meminfo", "r");
    char line[256];
    long long kb = -1;
    while (f && fgets(line, sizeof(line), f))
        if (sscanf(line, "MemAvailable: %lld kB", &kb) == 1) break;
    if (f) fclose(f);
    return kb >= 0 ? kb * 1024.0 : -1;
#else
    return -1;
#endif
}

#define GIB(x) ((double)(x) / 1073741824.0)

static void mem_check(RqModel *m, const RqModelOpts *o, const char *path, LoadErr *e) {
    // the estimate against the budget (RqModelOpts.mem), before any weight is read: a refusal if it does not fit
    RqModelMem *mm = &m->mem;
    model_mem(m, o->kv_bits == 32 ? KV_F32 : o->kv_bits == 8 ? KV_Q8 : o->kv_bits == 6 ? KV_Q4 : o->kv_bits == 4 ? KV_Q4K4 : KV_F16,
              o->checkpoints);
    if (o->load_only) return; // (headers and the mapping only: no converted weights, runtime buffers or sequence)
    double avail = o->mem < 0 ? -1 : o->mem > 0 ? o->mem * 1073741824.0 : rq_mem_available();
    if (avail < 0) return;
    mm->budget = avail;
    mm->budget_src = o->mem > 0 ? 2 : 1;
    char what[96];
    snprintf(what, sizeof(what), o->mem > 0 ? "the budget of %.2f GiB (--mem)" : "MemAvailable (%.2f GiB)", GIB(avail));
    char seq[128] = "";
    if (mm->seq.state)
        snprintf(seq, sizeof(seq), " + recurrent state %.0f MiB x (1 + %d checkpoints)", mm->seq.state / 1048576.0, mm->seq.checkpoints);
    if ((double)mm->total > avail)
        load_fail(e, "%s: needs ~%.2f GiB (weights %.2f, runtime %.2f, a sequence of %d positions: KV cache %.2f%s), more "
                  "than %s: not loaded (a smaller -c lowers it; --mem 0 loads anyway)", path, GIB(mm->total), GIB(mm->weights),
                  GIB(mm->runtime), m->config.seq_len, GIB(mm->seq.kv), seq, what);
}

static void mem_warn(RqModel *m) {
    // a warning past 3/4 of the budget (after prepare_weights, which may set one too)
    const RqModelMem *mm = &m->mem;
    if (mm->budget > 0 && (double)mm->total > 0.75 * mm->budget) {
        size_t l = strlen(m->warning);
        snprintf(m->warning + l, sizeof(m->warning) - l, "%smemory: needs ~%.2f GiB, %.0f%% of %s %.2f GiB", l ? "; " : "",
                 GIB(mm->total), 100.0 * mm->total / mm->budget, mm->budget_src == 2 ? "--mem" : "MemAvailable", GIB(mm->budget));
    }
}

int rq_model_mem(const RqModel *m, RqModelMem *mem) {
    memset(mem, 0, sizeof(*mem));
    if (!m->has_weights) return RQ_ERR_STATE;
    *mem = m->mem;
    return RQ_OK;
}

int rq_seq_mem(const RqModel *m, int capacity, int kv_type, RqSeqMem *mem) {
    memset(mem, 0, sizeof(*mem));
    if (!m->has_weights) return RQ_ERR_STATE;
    if (capacity <= 0) capacity = m->config.seq_len;
    if (capacity > m->config.seq_len || !kv_type_fits(kv_type, m->config.head_dim)) return RQ_ERR_ARG;
    seq_mem(m, capacity, kv_type, 0, mem);
    return RQ_OK;
}

static int drop_page_cache(const RqModel *m, const RqModelOpts *o) {
    // RqModelOpts.page_cache: 0 = if the file is >= 1/4 of the RAM (a big model: its cached file would take as
    // much RAM again as the repacked copy), 1 = always, -1 = never
    if (o->page_cache) return o->page_cache > 0;
#ifndef _WIN32
    long pg = sysconf(_SC_PHYS_PAGES), psz = sysconf(_SC_PAGESIZE);
    return pg > 0 && psz > 0 && (double)m->file_size >= 0.25 * (double)pg * psz;
#else
    (void)m;
    return 0;
#endif
}

// ---------------------------------------------------------------------------- chat templates

// Qwen3's chat template (tokenizer_config.json) rendered for one user message "%s", with and without
// a system message "%s" and enable_thinking: the strings export.py writes into the .template* files
// (byte-identical; make test compares the chat token ids of a .bin and a GGUF run). Used for GGUF
// files, whose tokenizer.chat_template is Jinja (not interpreted here)
#define QWEN3_TMPL_SYS "<|im_start|>system\n%s<|im_end|>\n"
#define QWEN3_TMPL_USER "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n"
#define QWEN3_TMPL_NOTHINK "<think>\n\n</think>\n\n"
#define QWEN3_TMPL_THINK "<think>\n" // Thinking-2507's generation prompt opens the reasoning block

const char *rq_chat_name(int v) {
    return v == RQ_CHAT_INSTRUCT ? "instruct-2507" : v == RQ_CHAT_THINKING ? "thinking-2507" : v == RQ_CHAT_QWEN35 ? "qwen3.5"
         : v == RQ_CHAT_QWEN38 ? "qwen3.8" : v == RQ_CHAT_INKLING ? "inkling2" : v == RQ_CHAT_MISTRAL5 ? "mistral5" : "qwen3";
}

const char *chat_gen_suffix(const RqModel *m, int thinking) {
    // what the generation prompt adds after "<|im_start|>assistant\n" (chat.c, load_templates)
    if (m->chat == RQ_CHAT_INSTRUCT) return "";
    if (m->chat == RQ_CHAT_THINKING || m->chat == RQ_CHAT_QWEN35 || m->chat == RQ_CHAT_QWEN38)
        return thinking ? QWEN3_TMPL_THINK : QWEN3_TMPL_NOTHINK;
    return thinking ? "" : QWEN3_TMPL_NOTHINK;
}

static int read_template(const char *path, const char *suffix, char *out, char *missing) {
    // <path><suffix> (at most TMPL_MAX - 1 bytes); 0 and its name in missing if it cannot be read
    char p[TMPL_MAX + 64];
    snprintf(p, sizeof(p), "%s%s", path, suffix);
    memset(out, 0, TMPL_MAX);
    FILE *f = fopen(p, "rb");
    if (!f) {
        snprintf(missing, TMPL_MAX + 64, "%s", p);
        return 0;
    }
    size_t n = fread(out, 1, TMPL_MAX - 1, f);
    (void)n;
    fclose(f);
    return 1;
}

static void load_templates(RqModel *m, const char *path) {
    // per thinking mode: the user turn template and the system block (the system template is the
    // system block + the user turn: its start, if it ends with the user template)
    for (int t = 0; t < 2; t++) {
        m->tmpl_missing[t][0] = 0;
        if (m->is_gguf) { // (the variant's generation prompt: chat_gen_suffix)
            snprintf(m->user_tmpl[t], TMPL_MAX, "%s%s", QWEN3_TMPL_USER, chat_gen_suffix(m, t));
            strcpy(m->sys_tmpl[t], QWEN3_TMPL_SYS);
            continue;
        }
        char sys[TMPL_MAX];
        if (!read_template(path, t ? ".template.with-thinking" : ".template", m->user_tmpl[t], m->tmpl_missing[t]))
            continue;
        if (!read_template(path, t ? ".template.with-system-and-thinking" : ".template.with-system", sys, m->tmpl_missing[t]))
            continue;
        strcpy(m->sys_tmpl[t], QWEN3_TMPL_SYS);
        size_t ls = strlen(sys), lp = strlen(m->user_tmpl[t]);
        if (ls > lp && !strcmp(sys + ls - lp, m->user_tmpl[t])) {
            memcpy(m->sys_tmpl[t], sys, ls - lp);
            m->sys_tmpl[t][ls - lp] = 0;
        }
    }
}

int rq_chat_check(const RqModel *m, int thinking, char *err, size_t errlen) {
    thinking = thinking != 0;
    if (!m->has_tok) {
        snprintf(err, errlen, "model loaded without a tokenizer");
        return RQ_ERR_STATE;
    }
    if (m->tmpl_missing[thinking][0]) {
        snprintf(err, errlen, "%s", m->tmpl_missing[thinking]);
        return RQ_ERR_LOAD;
    }
    return RQ_OK;
}

// ---------------------------------------------------------------------------- loading

static int file_is_gguf(const char *path) {
    // the checkpoint format by magic: GGUF, else a qwen3.c .bin
    FILE *f = fopen(path, "rb");
    uint32_t magic = 0;
    if (f && fread(&magic, 4, 1, f) != 1) magic = 0;
    if (f) fclose(f);
    return magic == GGUF_MAGIC;
}

static int64_t file_size_of(FILE *f) {
#if defined _WIN32
    _fseeki64(f, 0, SEEK_END);
    return _ftelli64(f);
#else
    fseek(f, 0, SEEK_END);
    return ftell(f);
#endif
}

static void unmap_file(RqModel *m) {
#ifndef _WIN32
    for (int s = 1; s < m->gguf.n_shards; s++)
        if (m->gguf.shard_map[s]) munmap((void *)m->gguf.shard_map[s], (size_t)m->gguf.shard_size[s]);
#endif
    m->gguf.n_shards = 0;
    if (m->data) munmap(m->data, m->file_size);
    m->data = NULL;
    m->gguf.map = NULL;
}

typedef struct { LoadErr e; FILE *file; } Loader; // (the open file is closed after a failure too)

static void load_tokenizer_only(RqModel *m, const char *path, Loader *ld) {
    // -m tokenize: the header / metadata and the tokenizer, nothing else mapped or read
    LoadErr *e = &ld->e;
    if (file_is_gguf(path)) {
        FILE *f = ld->file = fopen(path, "rb");
        if (!f) load_fail(e, "Couldn't open %s", path);
        int64_t size = file_size_of(f);
        if (size < 24) load_fail(e, "GGUF %s: file too small", path);
        void *map = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fileno(f), 0);
        fclose(f);
        ld->file = NULL;
        if (map == MAP_FAILED) load_fail(e, "mmap failed!");
        m->data = map;
        m->file_size = (size_t)size;
        m->is_gguf = 1;
        m->gguf.map = map;
        m->gguf.size = (uint64_t)size;
        m->gguf.path = path;
        m->gguf.err = e;
        gguf_parse(&m->gguf);
        gguf_parse_shards(&m->gguf);
        gguf_config(&m->gguf, &m->config, &m->rope_theta, &m->rope_dim, &m->hy);
        ink_config(m); // (also marks tokenizer-only models as Inkling for RqModelInfo)
        q4e_config(m);
        m5_config(m);
        m->chat = gguf_chat_variant(&m->gguf);
        m->samp_set = gguf_sampling(&m->gguf, &m->samp_temp, &m->samp_topp, &m->samp_topk);
        build_tokenizer_gguf(&m->tok, &m->gguf, m->config.vocab_size);
        m->has_tok = 1;
        unmap_file(m); // (the tokenizer copied what it needs)
        free(m->gguf.kv);
        free(m->gguf.t);
        m->gguf.kv = NULL;
        m->gguf.t = NULL;
    } else {
        FILE *f = ld->file = fopen(path, "rb");
        if (!f || fread(&m->config, sizeof(Config), 1, f) != 1 || m->config.magic_number != BIN_MAGIC)
            load_fail(e, "Couldn't read qwen3.c checkpoint header from %s", path);
        fclose(f);
        ld->file = NULL;
        if (m->config.vocab_size < 256 || m->config.vocab_size > (1 << 24))
            load_fail(e, "Couldn't read qwen3.c checkpoint header from %s", path);
        build_tokenizer(&m->tok, path, m->config.vocab_size, e);
        m->has_tok = 1;
    }
}

static void load_model(RqModel *m, const char *path, const RqModelOpts *o, Loader *ld, char *warning, size_t wlen) {
    LoadErr *e = &ld->e;
    FILE *file = ld->file = fopen(path, "rb");
    if (!file) load_fail(e, "Couldn't open checkpoint %s", path);
    size_t pl = strlen(path) + 1; // (a copy: rq_mtp_load opens the file again)
    if (!(m->path = malloc(pl))) load_fail(e, "malloc failed!");
    memcpy(m->path, path, pl);
    int64_t size = file_size_of(file);
    if (size < 256) load_fail(e, "File %s is too small for a checkpoint", path);
    void *map = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fileno(file), 0);
    if (map == MAP_FAILED) load_fail(e, "mmap failed!");
    m->data = map;
    m->file_size = (size_t)size;
    { // (the saved sequences' owner: rq_seq_save; the header, metadata and the last tensor bytes)
        size_t a = size < (1 << 20) ? (size_t)size : 1 << 20, z = size < (1 << 16) ? (size_t)size : 1 << 16;
        uint64_t sz = (uint64_t)size;
        m->fp = fnv1a64(fnv1a64(fnv1a64(1469598103934665603ull, &sz, 8), map, a), (char *)map + size - z, z);
    }
    Config *c = &m->config;
    uint32_t magic;
    memcpy(&magic, map, 4);
    if (magic == GGUF_MAGIC) {
        m->is_gguf = 1;
        m->gguf.map = map;
        m->gguf.size = (uint64_t)size;
        m->gguf.path = path;
        m->gguf.err = e;
        gguf_parse(&m->gguf);
        gguf_parse_shards(&m->gguf);
        gguf_config(&m->gguf, c, &m->rope_theta, &m->rope_dim, &m->hy);
        ink_config(m); // (no-op for qwen3 / qwen35; Inkling's metadata before the loop schedule)
        q4e_config(m);
        m5_config(m);
        m->chat = gguf_chat_variant(&m->gguf);
        m->samp_set = gguf_sampling(&m->gguf, &m->samp_temp, &m->samp_topp, &m->samp_topk);
        // (an MTP block: not in c->n_layers, gguf_config; validated by gguf_map_weights, gguf_map_mtp)
    } else {
        // checkpoint format is 256-byte header, and then the model weights
        memcpy(c, map, sizeof(Config));
        if (c->magic_number != BIN_MAGIC) load_fail(e, "File %s is not a qwen3.c checkpoint or a GGUF file", path);
        if (c->version != 1) load_fail(e, "Checkpoint %s is version %d, need version 1", path, c->version);
        if (c->dim < 1 || c->hidden_dim < 1 || c->n_layers < 1 || c->n_heads < 1 || c->n_kv_heads < 1 || c->vocab_size < 256 ||
            c->seq_len < 1 || c->head_dim < 1 || c->group_size < 1 || c->dim > (1 << 20) || c->hidden_dim > (1 << 20) ||
            c->n_layers > 4096 || c->n_heads > 4096 || c->head_dim > 4096 || c->vocab_size > (1 << 24) || c->group_size > 4096)
            load_fail(e, "Checkpoint %s has an invalid header", path);
        m->rope_dim = c->head_dim;
    }
    if (o->loop_adapter && o->loop_adapter[0]) {
        if (!m->q4e) load_fail(e, "--loop-adapter is only supported for qwen4exp models");
        q4e_loop_open(m, o->loop_adapter, o->loop_passes, o->loop_cd_omega, e);
    }
    model_layers(m, e);
    m->hdim = m->q4e ? m->q4e->hc * m->config.dim : m->config.dim;
    if (gs_models > 0 && GS != c->group_size)
        load_fail(e, "%s: group size %d, but a model with group size %d is loaded (one group size per process)", path,
                  c->group_size, GS);
    GS = c->group_size; // (process-wide: the kernels read it)
    if (o->ctx_len < 0) load_fail(e, "bad context length %d", o->ctx_len);
    m->ctx_max = c->seq_len;
    if (o->ctx_len != 0 && o->ctx_len <= c->seq_len)
        c->seq_len = o->ctx_len;
    else if (o->ctx_len == 0 && c->seq_len > RQ_CTX_DEFAULT_MAX) // (Qwen3: 40,960 = the cap; 2507: 262,144)
        c->seq_len = RQ_CTX_DEFAULT_MAX;
    m->gated = m->hy.on; // (Qwen3.5's attention layers are gated)
    // RqModelOpts.act256 (before forward_model_init: its FFN items are then whole super-blocks of 256 hidden rows):
    // > 0 on, < 0 off, 0 the file's choice (act256_auto), which the environment variable GWENEDEG_ACT256 = 1 / 0 (a test
    // switch: the suite pins the per-32 goldens' definition with it) overrides
    int want = o->act256;
    if (want == 0) {
        const char *ev = rq_getenv("GWENEDEG_ACT256");
        want = ev && (*ev == '0' || *ev == '1') ? (*ev == '1' ? 1 : -1) : act256_auto(m) ? 1 : -1;
    }
    m->act256 = want > 0 && !m->trl && c->hidden_dim % 256 == 0;
    if (want > 0 && o->act256 > 0 && !m->act256) {
        size_t l = strlen(m->warning);
        snprintf(m->warning + l, sizeof(m->warning) - l, "%s--act256 not taken (%s): one activation scale per 32",
                 l ? "; " : "", m->trl ? "a NariQ file" : "hidden size not a multiple of 256");
    }
    if (!forward_model_init(m))
        load_fail(e, "unsupported model shape (heads %d / %d, head_dim %d, dim %d, hidden %d, GS %d%s)", c->n_heads,
                  c->n_kv_heads, c->head_dim, c->dim, c->hidden_dim, GS, m->hy.on ? ", linear attention" : "");
    if (m->is_gguf) {
        if (m->ink) ink_weights(m, 0);
        else if (m->q4e) q4e_weights(m, 0);
        else if (m->m5) m5_weights(m, 0);
        else gguf_map_weights(m);
    } else
        bin_map_weights(m, path, e);
    if (m->trl)
        trl_tab_init();
    m->repack = o->repack > 0 ? o->repack : 0;
    m->moe_k = o->moe_k > 0 ? o->moe_k : 0;
    m->moe_mass = (o->moe_mass > 0.0f && o->moe_mass < 1.0f) ? o->moe_mass : 0.0f;
    m->moe_min_k = o->moe_min_k > 0 ? o->moe_min_k : 2;
    {
        int want_fa = o->fast_act;
        if (want_fa == 0) {
            const char *ev = rq_getenv("GWENEDEG_FAST_ACT");
            want_fa = (ev && ev[0] == '1') ? 1 : 0;
        }
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__) && !defined(__AVX512VNNI__) && !defined(GWENEDEG_GENERIC)
        m->fast_act = want_fa > 0 ? 1 : 0;
#else
        m->fast_act = 0;
#endif
    }
    repack_types(m); // (before the check: it counts the repacked sizes)
    act256_flags(m);
    mem_check(m, o, path, e); // (nothing of the tensor data read yet)
    if (o->load_only) {
        // --load-only: every required tensor's header, shape, type and data range is validated, but no
        // tensor payload or tokenizer is copied / touched (the 11 GB Inkling file's safe check)
        m->has_weights = 1;
        fclose(file);
        ld->file = NULL;
        return;
    }
    if (m->is_gguf) {
        if (m->ink) ink_weights(m, 1);
        else if (m->q4e) {
            m->q4e->buf = calloc(m->q4e->buf_bytes ? m->q4e->buf_bytes : 1, 1);
            if (!m->q4e->buf) load_fail(e, "malloc failed!");
            q4e_weights(m, 1);
            q4e_loop_fold(m, e);
        } else if (m->m5) {
            m->m5->buf = calloc(m->m5->buf_bytes ? m->m5->buf_bytes : 1, 1);
            if (!m->m5->buf) load_fail(e, "malloc failed!");
            m5_weights(m, 1);
        } else {
            gguf_copy_norms(m);
            trl_load_sides(m);
        }
    }
    int drop = drop_page_cache(m, o);
    if (m->is_gguf && m->q4e && m->repack > 0)
        q4e_repack_all(m, fileno(file), drop, o->repack_cache, e);
    if (m->is_gguf && m->m5 && m->repack > 0)
        m5_repack_all(m, fileno(file), drop, o->repack_cache, e);
    if (prepare_weights(m, fileno(file), drop, e, warning, wlen) && drop)
        drop_cached(fileno(file), map, map, 0); // (the rest: partial pages, readahead; mapped pages stay)
    mem_warn(m);
    m->has_weights = 1;
    fclose(file);
    ld->file = NULL;
    if (!o->no_tokenizer) {
        if (m->is_gguf)
            build_tokenizer_gguf(&m->tok, &m->gguf, c->vocab_size);
        else
            build_tokenizer(&m->tok, path, c->vocab_size, e);
        m->has_tok = 1;
    }
}

static int load_guarded(RqModel *m0, Loader *ld0, const char *path0, const RqModelOpts *o0) {
    // the load with its error exit: 0 after a load_fail / gguf_fail (only volatile locals are live
    // across the setjmp)
    RqModel *volatile m = m0;
    Loader *volatile ld = ld0;
    const char *volatile path = path0;
    const RqModelOpts *volatile o = o0;
    if (setjmp(ld->e.jb))
        return 0;
    if (o->tokenizer_only) {
        load_tokenizer_only(m, path, ld);
    } else {
        load_model(m, path, o, ld, m->warning, sizeof(m->warning));
        gs_models++;
        m->gs_counted = 1;
    }
    if (m->has_tok)
        load_templates(m, path);
    return 1;
}

RqModel *rq_model_load(const char *path, const RqModelOpts *opts, char *err, size_t errlen) {
    static const RqModelOpts defaults = { 0, 0, 0, 0, 0, 0 };
    char dummy[8];
    if (!err || errlen == 0) {
        err = dummy;
        errlen = sizeof(dummy);
    }
    err[0] = 0;
    RqModel *m = calloc(1, sizeof(RqModel));
    Loader *ld = calloc(1, sizeof(Loader));
    if (!m || !ld) {
        free(m);
        free(ld);
        snprintf(err, errlen, "malloc failed!");
        return NULL;
    }
    m->rope_theta = 1e6f; // (.bin files: Qwen3's; GGUF: gguf_config)
    m->mtp.layer = -1;
    ld->e.msg = err;
    ld->e.len = errlen;
    int ok = load_guarded(m, ld, path, opts ? opts : &defaults);
    if (ld->file) fclose(ld->file); // (open only after a failure)
    free(ld);
    if (!ok) {
        rq_model_free(m); // (frees what exists: everything is reachable from m, NULL otherwise)
        return NULL;
    }
    m->gguf.err = NULL;
    m->rope_log_theta = (float)log((double)m->rope_theta);
    if (!m->ctx_max) m->ctx_max = m->config.seq_len; // (tokenizer only)
    return m;
}

void rq_model_free(RqModel *m) {
    if (!m) return;
    TransformerWeights *w = &m->weights;
    if (m->gs_counted) gs_models--;
    if (m->borrowed) { // an MTP view: its own parts only (never the target's: it may be gone already)
        free(w->wq);
        free(w->wk);
        free(w->wv);
        free(w->wo);
        free(w->w1);
        free(w->w2);
        free(w->w3);
        free(w->eh_proj);
        free_big(w->packed, w->packed_size);
        free(w->norms);
        free(m->app);
        free(m->kv_layer);
        free(m->lin_layer);
        free(m);
        return;
    }
    {
        free(w->q_tokens);
        free(w->wq);
        free(w->wk);
        free(w->wv);
        free(w->wo);
        free(w->w1);
        free(w->w2);
        free(w->w3);
        free(w->wqkv);
        free(w->wz);
        free(w->wa);
        free(w->wb);
        free(w->wso);
        if (w->wcls != w->q_tokens) free(w->wcls);
        free_big(w->packed, w->packed_size);
        free(w->norms);
        free(m->trl_mats);
        free(m->trl_side);
        free(m->cls_bands);
    }
    ink_free(m);
    q4e_free(m);
    m5_free(m);
    free(m->gguf.kv);
    free(m->gguf.t);
    free(m->app);
    free(m->kv_layer);
    free(m->lin_layer);
    free_tokenizer(&m->tok);
    unmap_file(m);
    free(m->path);
    free(m);
}

// ---------------------------------------------------------------------------- the MTP block as a model

static QuantizedTensor rows_from(const QuantizedTensor *t, int r0, int k) {
    // the converted matrix t (k columns) from row r0 on (a multiple of 16) as a matrix of its own: the same buffer from
    // there (the repacked layouts are whole 16-row blocks one after the other; the generic Q8_0 arrays row by row)
    QuantizedTensor s = *t;
    size_t rb = (size_t)r0 / 16;
    s.b = NULL; // (the file's blocks: not used by the kernels)
    if (t->kp)
        s.kp = t->kp + rb * (k / lq_unit(t->type)) * lq_sb_bytes(t->type);
#ifdef GWENEDEG_Q8X
    else if (t->p)
        s.p = t->p + rb * (k / GS) * Q8X_BLOCK_STRIDE(GS);
#endif
    else {
        s.q = t->q + (size_t)r0 * k;
        s.s = t->s + (size_t)r0 * (k / GS);
    }
    return s;
}

typedef struct { LoadErr e; FILE *file; } MtpLoader; // (the file opened to read the block, closed after a failure too)

static void mtp_build(RqModel *v, const RqMtpOpts *o, MtpLoader *ld) {
    // the view's own parts (rq_mtp_load; v is a copy of the target with the shared parts): the layer maps, the block's
    // matrices (from the target's MtpBlock: validated at its load), the shape parameters, the classifier ranges, the
    // memory check, then (the first tensor data read) the norms and the conversion of the 8 matrices
    LoadErr *e = &ld->e;
    const RqModel *t = v->mtp_of;
    const MtpBlock *x = &t->mtp;
    TransformerWeights *w = &v->weights;
    const Config *p = &v->config;
    int dim = p->dim, hd = p->head_dim, V = p->vocab_size;
    const char *path = t->path ? t->path : "model";
    if (!(v->kv_layer = malloc(sizeof(int))) || !(v->lin_layer = malloc(sizeof(int)))) load_fail(e, "malloc failed!");
    v->kv_layer[0] = 0;
    v->lin_layer[0] = -1;
    v->n_apps = 1;
    if (!(v->app = malloc(sizeof(LayerApp)))) load_fail(e, "malloc failed!");
    v->app[0] = (LayerApp) { 0, 0, 0, 0, -1 };
    if (t->m5) {
        M5Model *vm = v->m5 = calloc(1, sizeof(M5Model));
        if (!vm) load_fail(e, "malloc failed!");
        *vm = *t->m5;
        vm->is_mtp_view = 1;
        vm->is_mtp_only = 1;
        vm->layer = &vm->mtp_layer;
        vm->buf = NULL;
        vm->buf_bytes = 0;
        vm->repack_buf = NULL;
        vm->repack_bytes = 0;
        vm->read_mapped = 0;
        v->hdim = t->hdim;
        if (!forward_model_init(v)) load_fail(e, "%s: nemochonk MTP block of an unsupported shape", path);
        v->cls_n[0] = V;
        v->cls_lo[0] = v->cls_lo[1] = v->cls_n[1] = 0;
        if (o->vocab < 0) load_fail(e, "bad MTP vocabulary %d", o->vocab);
        if (o->vocab > 0) {
            if (!t->has_tok) load_fail(e, "%s: an MTP vocabulary subset needs the tokenizer", path);
            int first = V, last = -1;
            for (int i = 0; i < t->tok.n_added; i++) {
                int id = t->tok.added[i];
                if (id < first) first = id;
                if (id > last) last = id;
            }
            int hi = o->vocab < V ? (o->vocab + 15) / 16 * 16 : V, lo1 = first / 16 * 16;
            if (last < hi && hi < V) {
                // Tekken: all control/added tokens live in 0..last (< hi), so [0, hi) already includes them
                v->cls_n[0] = hi;
                v->cls_lo[1] = V;
                v->cls_n[1] = 0;
            } else if (hi < lo1) {
                v->cls_n[0] = hi;
                v->cls_lo[1] = lo1;
                v->cls_n[1] = V - lo1;
            }
        }
        v->has_weights = 1;
        return;
    }
    if (t->q4e) {
        Q4eModel *vq = v->q4e = calloc(1, sizeof(Q4eModel));
        if (!vq) load_fail(e, "malloc failed!");
        *vq = *t->q4e;
        vq->is_mtp_view = 1;
        vq->ple_on = 0;
        vq->loop = NULL;
        vq->layer = &vq->mtp_layer;
        vq->hc_head = t->q4e->mtp_hc_head;
        vq->buf = NULL;
        vq->buf_bytes = 0;
        vq->read_mapped = 0;
        v->moe_k = t->moe_k;
        v->moe_mass = t->moe_mass;
        v->moe_min_k = t->moe_min_k;
        {
            const char *emk = rq_getenv("GWENEDEG_MTP_MOE_K");
            if (emk && emk[0]) { int mk = atoi(emk); if (mk > 0) v->moe_k = mk; }
        }
        v->hdim = t->hdim;
        if (!forward_model_init(v)) load_fail(e, "%s: qwen4exp MTP block of an unsupported shape", path);
        v->cls_n[0] = V;
        v->cls_lo[0] = v->cls_lo[1] = v->cls_n[1] = 0;
        if (o->vocab < 0) load_fail(e, "bad MTP vocabulary %d", o->vocab);
        if (o->vocab > 0) {
            if (!t->has_tok) load_fail(e, "%s: an MTP vocabulary subset needs the tokenizer", path);
            int first = V, last = -1;
            for (int i = 0; i < t->tok.n_added; i++) {
                int id = t->tok.added[i];
                if (id < first) first = id;
                if (id > last) last = id;
            }
            int hi = o->vocab < V ? (o->vocab + 15) / 16 * 16 : V, lo1 = first / 16 * 16;
            if (last < hi && hi < V) {
                // Tekken: all control/added tokens live in 0..last (< hi), so [0, hi) already includes them
                v->cls_n[0] = hi;
                v->cls_lo[1] = V;
                v->cls_n[1] = 0;
            } else if (hi < lo1) {
                v->cls_n[0] = hi;
                v->cls_lo[1] = lo1;
                v->cls_n[1] = V - lo1;
            }
        }
        model_mem(v, KV_F16, 0);
        return;
    }
    QuantizedTensor **dst[] = { &w->wq, &w->wk, &w->wv, &w->wo, &w->w1, &w->w2, &w->w3, &w->eh_proj };
    const QuantizedTensor *src[] = { &x->wq, &x->wk, &x->wv, &x->wo, &x->w1, &x->w2, &x->w3, &x->eh_proj };
    for (size_t i = 0; i < sizeof(dst) / sizeof(dst[0]); i++) {
        if (!(*dst[i] = calloc(1, sizeof(QuantizedTensor)))) load_fail(e, "malloc failed!");
        (*dst[i])->b = src[i]->b;
        (*dst[i])->type = src[i]->type;
        if (src[i]->type != GGML_Q8_0) v->kq = 1; // (the target's kq covers its embedding and classifier)
        (*dst[i])->type = repack_type(t->repack, src[i]->type); // (RqModelOpts.repack: as the target's)
    }
    act256_flags(v); // (v->act256: the target's)
    if (!forward_model_init(v)) load_fail(e, "%s: MTP block of an unsupported shape", path);
    if (v->xs < 2 * dim) v->xs = 2 * dim; // (the input row [e | h] in the batched xb / xq rows and decode's xb / xq)
    // the classifier rows (RqMtpOpts.vocab): [0, vocab) and the added tokens, in whole 16-row blocks
    v->cls_n[0] = V;
    v->cls_lo[0] = v->cls_lo[1] = v->cls_n[1] = 0;
    if (o->vocab < 0) load_fail(e, "bad MTP vocabulary %d", o->vocab);
    if (o->vocab > 0) {
        if (!t->has_tok) load_fail(e, "%s: an MTP vocabulary subset needs the tokenizer (its added tokens)", path);
        int first = V;
        for (int i = 0; i < t->tok.n_added; i++)
            first = t->tok.added[i] < first ? t->tok.added[i] : first;
        int hi = o->vocab < V ? (o->vocab + 15) / 16 * 16 : V, lo1 = first / 16 * 16;
        if (hi < lo1) {
            v->cls_n[0] = hi;
            v->cls_lo[1] = lo1;
            v->cls_n[1] = V - lo1;
            for (int r = 0; r < 2; r++)
                v->cls_part[r] = rows_from(w->wcls, v->cls_lo[r], dim);
        }
    }
    // the memory check (RqMtpOpts.mem; a sequence of the context length, f16), before any of the block is read
    RqModelMem *mm = &v->mem;
    model_mem(v, KV_F16, 0);
    double avail = o->mem < 0 ? -1 : o->mem > 0 ? o->mem * 1073741824.0 : rq_mem_available();
    if (avail >= 0) {
        mm->budget = avail;
        mm->budget_src = o->mem > 0 ? 2 : 1;
        char what[96];
        snprintf(what, sizeof(what), o->mem > 0 ? "the budget of %.2f GiB" : "MemAvailable (%.2f GiB)", GIB(avail));
        if ((double)mm->total > avail)
            load_fail(e, "%s: the MTP block needs ~%.2f GiB (weights %.2f, runtime %.2f, a sequence of %d positions: KV cache "
                      "%.2f), more than %s: not loaded", path, GIB(mm->total), GIB(mm->weights), GIB(mm->runtime), p->seq_len,
                      GIB(mm->seq.kv), what);
    }
    // the norms (the view's layer 0, its final norm = shared_head_norm, the input's enorm / hnorm)
    float *f = w->norms = malloc(norm_floats(v) * sizeof(float));
    if (!f) load_fail(e, "malloc failed!");
    struct { float **d; const float *s; int n; } nm[] = {
        { &w->rms_att_weight, x->attn_norm, dim }, { &w->rms_ffn_weight, x->ffn_norm, dim }, { &w->rms_final_weight, x->head_norm, dim },
        { &w->q_norm_weights, x->q_norm, hd }, { &w->k_norm_weights, x->k_norm, hd }, { &w->enorm, x->enorm, dim }, { &w->hnorm, x->hnorm, dim } };
    for (size_t i = 0; i < sizeof(nm) / sizeof(nm[0]); i++) {
        *nm[i].d = f;
        memcpy(f, nm[i].s, nm[i].n * sizeof(float));
        f += nm[i].n;
    }
    // the matrices, read with pread from the file (else from the mapping: read_at), page cache dropped as at the
    // target's load by default (a file of >= 1/4 of the RAM)
    RqModelOpts po = { 0 };
    ld->file = t->path ? fopen(t->path, "rb") : NULL;
    prepare_weights(v, ld->file ? fileno(ld->file) : -1, drop_page_cache(t, &po), e, v->warning, sizeof(v->warning));
    if (ld->file) fclose(ld->file);
    ld->file = NULL;
    mem_warn(v);
}

static int mtp_guarded(RqModel *v0, const RqMtpOpts *o0, MtpLoader *ld0) {
    // mtp_build with its error exit (as load_guarded): 0 after a load_fail
    RqModel *volatile v = v0;
    const RqMtpOpts *volatile o = o0;
    MtpLoader *volatile ld = ld0;
    if (setjmp(ld->e.jb))
        return 0;
    mtp_build(v, o, ld);
    return 1;
}

RqModel *rq_mtp_load(const RqModel *target, const RqMtpOpts *opts, char *err, size_t errlen) {
    static const RqMtpOpts defaults = { 0, 0 };
    char dummy[8];
    if (!err || errlen == 0) {
        err = dummy;
        errlen = sizeof(dummy);
    }
    err[0] = 0;
    if (!target || !target->has_weights) {
        snprintf(err, errlen, "model loaded without weights");
        return NULL;
    }
    const char *path = target->path ? target->path : "model";
    if (target->mtp_of || target->mtp.layer < 0 || !target->is_gguf) {
        snprintf(err, errlen, "%s: no MTP block", path);
        return NULL;
    }
    for (int i = 0; i < 2; i++) { // (llama.cpp's optional per-block embedding / head: a layout not handled here)
        char name[96];
        snprintf(name, sizeof(name), "blk.%d.nextn.%s.weight", target->mtp.layer, i ? "shared_head_head" : "embed_tokens");
        if (gguf_tensor(&target->gguf, name)) {
            snprintf(err, errlen, "%s: optional MTP tensors (nextn.embed_tokens / shared_head_head) not supported (%s)", path, name);
            return NULL;
        }
    }
    RqModel *v = malloc(sizeof(RqModel));
    MtpLoader *ld = calloc(1, sizeof(MtpLoader));
    if (!v || !ld) {
        free(v);
        free(ld);
        snprintf(err, errlen, "malloc failed!");
        return NULL;
    }
    // a copy of the target (config, rope, tokenizer, mapping, GGUF directory, templates, sampling: shared), then the
    // view's own fields
    *v = *target;
    v->mtp_of = target;
    v->is_mtp_model = 1;
    v->borrowed = 1;
    v->gs_counted = 0;
    v->path = NULL;
    v->warning[0] = 0;
    memset(&v->weights, 0, sizeof(v->weights));
    v->weights.q_tokens = target->weights.q_tokens;
    v->weights.wcls = target->weights.wcls;
    v->kv_layer = v->lin_layer = NULL;
    v->app = NULL;
    memset(&v->hy, 0, sizeof(v->hy)); // (plain KV cache sequences: no state, no checkpoints)
    memset(&v->mem, 0, sizeof(v->mem));
    v->gated = 1;
    v->config.n_layers = 1;
    v->n_attn = 1;
    v->n_kvs = 1;
    v->n_ssm = 0;
    v->fp = fnv1a64(target->fp, "mtp", 3); // (saved sequences: not the target's)
    ld->e.msg = err;
    ld->e.len = errlen;
    int ok = mtp_guarded(v, opts ? opts : &defaults, ld);
    if (ld->file) fclose(ld->file);
    free(ld);
    if (!ok) {
        rq_model_free(v);
        return NULL;
    }
    gs_models++; // (a model with weights of the same group size)
    v->gs_counted = 1;
    return v;
}

void rq_model_info(const RqModel *m, RqModelInfo *info) {
    const Config *c = &m->config;
    info->dim = c->dim;
    info->hidden_dim = c->hidden_dim;
    info->n_layers = c->n_layers;
    info->n_heads = c->n_heads;
    info->n_kv_heads = c->n_kv_heads;
    info->head_dim = c->head_dim;
    info->vocab_size = c->vocab_size;
    info->seq_len = c->seq_len;
    info->group_size = c->group_size;
    info->shared_classifier = c->shared_classifier;
    info->gguf = m->is_gguf;
    info->bos = m->has_tok ? (int)m->tok.bos_token_id : -1;
    info->eos = m->has_tok ? (int)m->tok.eos_token_id : -1;
    info->warning = m->warning[0] ? m->warning : NULL;
    info->ctx_max = m->ctx_max;
    info->chat = m->chat;
    info->rope_theta = m->rope_theta;
    info->linear_layers = m->hy.n_lin;
    info->fingerprint = m->fp;
    info->act256 = m->act256;
    info->fast_act = m->fast_act;
    info->inkling = m->ink != NULL;
    info->hdim = m->hdim ? m->hdim : c->dim;
}

// ---------------------------------------------------------------------------- test hook

int rq_dequant_rows(const RqModel *m, const char *name, size_t nlen, long r0, long nr, float **rows, float **packed,
                    int *ncols, int *npacked, char *err, size_t errlen) {
    // rows of the matrix `name` dequantized from the file's blocks (embed_row: ggml's expressions) and,
    // for the K-quants, also from the repacked weights (kq_packed_row, the same expressions: checks the
    // repacking)
    const Config *p = &m->config;
    const TransformerWeights *w = &m->weights;
    *rows = NULL;
    if (packed) *packed = NULL;
    if (!m->has_weights) { snprintf(err, errlen, "model loaded without weights"); return RQ_ERR_STATE; }
    if (!m->is_gguf) { snprintf(err, errlen, "GGUF files only"); return RQ_ERR_STATE; }
    const Hybrid *hy = &m->hy;
    int L = p->n_layers, dim = p->dim, hid = p->hidden_dim, qd = p->n_heads * p->head_dim, kvd = p->n_kv_heads * p->head_dim;
    // (n: layers, 1 for a plain name; sel: the layer's index into t, NULL l itself; -1 none)
    struct { const char *fmt; QuantizedTensor *t; int n; const int *sel; int d, k; } mt[] = {
        { "token_embd.weight", w->q_tokens, 1, NULL, p->vocab_size, dim }, { "output.weight", w->wcls, 1, NULL, p->vocab_size, dim },
        { "blk.%d.attn_q.weight", w->wq, L, m->kv_layer, p->n_heads * m->qh, dim }, { "blk.%d.attn_k.weight", w->wk, L, m->kv_layer, kvd, dim },
        { "blk.%d.attn_v.weight", w->wv, L, m->kv_layer, kvd, dim }, { "blk.%d.attn_output.weight", w->wo, L, m->kv_layer, dim, qd },
        { "blk.%d.ffn_gate.weight", w->w1, L, NULL, hid, dim }, { "blk.%d.ffn_down.weight", w->w2, L, NULL, dim, hid },
        { "blk.%d.ffn_up.weight", w->w3, L, NULL, hid, dim },
        { "blk.%d.attn_qkv.weight", w->wqkv, hy->n_lin ? L : 0, m->lin_layer, hy->conv_dim, dim },
        { "blk.%d.attn_gate.weight", w->wz, hy->n_lin ? L : 0, m->lin_layer, hy->vdim, dim },
        { "blk.%d.ssm_alpha.weight", w->wa, hy->n_lin ? L : 0, m->lin_layer, hy->nv, dim },
        { "blk.%d.ssm_beta.weight", w->wb, hy->n_lin ? L : 0, m->lin_layer, hy->nv, dim },
        { "blk.%d.ssm_out.weight", w->wso, hy->n_lin ? L : 0, m->lin_layer, dim, hy->vdim } };
    const QuantizedTensor *t = NULL;
    int d = 0, k = 0;
    if (m->mtp_of) { // an MTP view: its block's matrices only, by their names in the file (blk.<layer>.*)
        const char *role[] = { "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_down", "ffn_up", "nextn.eh_proj" };
        QuantizedTensor *vt[] = { w->wq, w->wk, w->wv, w->wo, w->w1, w->w2, w->w3, w->eh_proj };
        int vd[] = { p->n_heads * m->qh, kvd, kvd, dim, hid, dim, hid, dim }, vk[] = { dim, dim, dim, qd, dim, hid, dim, 2 * dim };
        for (int i = 0; i < 8 && !t; i++) {
            char nm[96];
            snprintf(nm, sizeof(nm), "blk.%d.%s.weight", m->mtp.layer, role[i]);
            if (strlen(nm) == nlen && !memcmp(nm, name, nlen)) { t = vt[i]; d = vd[i]; k = vk[i]; }
        }
    }
    for (size_t i = m->mtp_of ? sizeof(mt) / sizeof(mt[0]) : 0; i < sizeof(mt) / sizeof(mt[0]) && !t; i++) {
        if (i == 1 && p->shared_classifier) continue; // (no output.weight: tied)
        for (int l = 0; l < mt[i].n && !t; l++) {
            int li = mt[i].sel ? mt[i].sel[l] : l;
            if (li < 0) continue;
            char nm[96];
            snprintf(nm, sizeof(nm), mt[i].fmt, l);
            if (strlen(nm) == nlen && !memcmp(nm, name, nlen)) { t = mt[i].t + li; d = mt[i].d; k = mt[i].k; }
        }
    }
    if (!t || !t->b) { snprintf(err, errlen, "no matrix %.*s", (int)nlen, name); return RQ_ERR_ARG; }
    if (r0 < 0 || nr < 1 || r0 > d - nr) { snprintf(err, errlen, "rows %ld..%ld out of range (%d rows)", r0, r0 + nr - 1, d); return RQ_ERR_ARG; }
    float *a = malloc((size_t)nr * k * sizeof(float)), *b = t->kp && packed ? malloc((size_t)nr * k * sizeof(float)) : NULL;
    if (!a || (t->kp && packed && !b)) {
        free(a);
        free(b);
        snprintf(err, errlen, "malloc failed!");
        return RQ_ERR_NOMEM;
    }
    for (long r = 0; r < nr; r++) {
        if (t->type == GGML_BF16) { // (BF16 alpha / beta: widened as at load, prepare_worker)
            for (int i = 0; i < k; i++) {
                uint16_t h;
                memcpy(&h, t->b + ((size_t)(r0 + r) * k + i) * sizeof(uint16_t), 2);
                uint32_t u = (uint32_t)h << 16;
                memcpy(a + (size_t)r * k + i, &u, 4);
            }
            continue;
        }
        embed_row(a + (size_t)r * k, t, (int)(r0 + r), k);
        if (b && iq_type(t->type))
            iq_packed_row(t->type, t->kp, (int)(r0 + r), k, b + (size_t)r * k);
        else if (b)
            kq_packed_row(t->type, t->kp, (int)(r0 + r), k, b + (size_t)r * k);
    }
    *rows = a;
    if (packed) *packed = b;
    *ncols = k;
    *npacked = b != NULL;
    return RQ_OK;
}

// ---------------------------------------------------------------------------- --repack: its cost (rq_repack_info), times

int rq_repack_info(const RqModel *m, RqRepackInfo *ri) {
    memset(ri, 0, sizeof(*ri));
    if (!m || !m->has_weights) return RQ_ERR_STATE;
    if (m->ink || m->q4e || m->m5) return RQ_ERR_ARG; // (not prep_mats roles)
    ri->available = iq_repack_type(GGML_IQ3_S) != GGML_IQ3_S;
    ri->weights = m->mem.weights;
    static const int types[RQ_REPACK_TYPES] = { GGML_IQ3_S, GGML_IQ3_XXS, GGML_IQ1_S, GGML_IQ1_M };
    static const int bits[RQ_REPACK_TYPES] = { RQ_REPACK_IQ3_S, RQ_REPACK_IQ3_XXS, 0, 0 };
    PrepMat mt[PREP_MAX];
    int nm = m->is_gguf ? prep_mats(m, mt) : 0;
    double all = 0;
    for (int i = 0; i < nm; i++)
        for (int l = 0; l < mt[i].n; l++)
            all += (double)mt[i].d * mt[i].k;
    for (int j = 0; j < RQ_REPACK_TYPES; j++) {
        RqRepackType *x = &ri->t[ri->n];
        for (int i = 0; i < nm; i++)
            for (int l = 0; l < mt[i].n; l++) {
                const QuantizedTensor *t = mt[i].t + l;
                if (!iq_type(t->type) || iq_base(t->type) != types[j]) continue;
                int d = mt[i].d, k = mt[i].k;
                x->mats++;
                x->share += (double)d * k / all;
                x->bytes += lq_size(t->type, d, k);
                x->repacked = t->type != types[j];
                x->extra += bits[j] ? iq_size(types[j] | IQ_R, d, k) - iq_size(types[j], d, k)
                                    : iq_size(t->type, d, k) - (size_t)d * (k / iq_unit(t->type)) * iq_block_bytes(t->type);
            }
        if (!x->mats) continue;
        x->type = iq_name(types[j]);
        x->bit = bits[j];
        if (x->bit && !x->repacked) ri->extra += x->extra;
        ri->n++;
    }
    return RQ_OK;
}

int rq_pass_times(const RqModel *m, int reps, double *t1, double *t4) {
    int e, V = m->config.vocab_size, L = 32, toks[4];
    RqCtx *c = rq_ctx_new(m, 4, 0, &e);
    RqSeq *s = c ? rq_seq_new(m, 128, RQ_KV_DEFAULT, &e) : NULL;
    float *out = malloc((size_t)4 * V * sizeof(float)), *lg;
    *t1 = *t4 = 1e30;
    e = !c || !s || !out ? RQ_ERR_NOMEM : rq_seq_fill_synthetic(s, L, 0x5eed);
    if (e == RQ_OK) e = rq_seq_checkpoint_at(s, L); // (Qwen3.5: the truncations land here)
    for (int i = 0; i < 4; i++) toks[i] = (1000 + 37 * i) % V;
    for (int rep = -1; rep < reps && e == RQ_OK; rep++) // (rep -1: a warm-up)
        for (int r = 0; r < 2 && e == RQ_OK; r++) {
            double t0 = rq_now();
            e = r ? rq_prefill(c, s, toks, 4, RQ_LOGITS_ALL, out, &lg) : rq_decode(c, s, toks[0], &lg);
            double dt = rq_now() - t0;
            if (e == RQ_OK) e = rq_seq_truncate(s, L);
            if (rep >= 0 && dt < (r ? *t4 : *t1)) *(r ? t4 : t1) = dt;
        }
    free(out);
    if (s) rq_seq_free(s);
    if (c) rq_ctx_free(c);
    return e;
}
