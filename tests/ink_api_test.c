/* Inkling-2 (arch inkling2_loop) regressions of the library API (src/gwenedeg.h), the ones FOV-3139's merge review
 * found unguarded. No tokenizer needed: the prompts are explicit token ids (the fixtures' vocabularies are synthetic).
 *
 *   build/ink_api_test MODEL [MODEL...] [--cap N]
 *
 * (make ink-api-test runs it on the Inkling fixtures that are present. --cap: the sequences' capacity, 64 by default;
 * a small one (8) makes the mix-state scratch wider than the cap on a many-block model, which is what
 * tests/ink_shape_cases.py's manyblocks fixture tests)
 *
 * The cases, per model, all bitwise against the decode path (rq_decode, the reference every other path must equal):
 *   last_out     rq_forward_batch, one segment, RQ_LOGITS_LAST, a caller's `out`: the last row's logits go *into out*
 *                (and *logits == out), as every other model family's do. The engine samples this buffer in its
 *                per-segment fallback (engine.c's seg_fallback), so before the fix every concurrent serve request
 *                sampled whatever malloc left there
 *   one_row_out  the same with one row
 *   all_out      RQ_LOGITS_ALL into a caller's out: every row == the decode path's logits of that token
 *   two_segments two sequences in one rq_forward_batch: refused (RQ_ERR_ARG, one sequence per Inkling pass), then the
 *                engine's exact fallback -- each segment alone, RQ_LOGITS_LAST, into its row of the caller's buffer,
 *                sampled from there: both rows == the sequential decode, and differ from each other
 *   no_logits    RQ_LOGITS_NONE leaves out untouched and *logits NULL (the cache-only rows of a mixed pass)
 *   seqfile      rq_seq_save / rq_seq_load refuse an Inkling sequence (RQ_ERR_STATE: the conv histories are not in the
 *                file format), so no caller can persist a state that would decode differently
 *
 * Prints PASS / FAIL lines, exit status 1 if any failed. At most 4 threads (OMP_NUM_THREADS); one process.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/gwenedeg.h"

static int failed, ncase;
static RqModel *M;
static RqModelInfo I;
static int V;
static const int IDS[] = { 11, 23, 47, 5, 3 }; // (any ids below the smallest fixture vocabulary: 4096)
static int CAP = 64;                          // (--cap: the sequences' capacity; N tokens at most)
static const int NIDS = (int)(sizeof(IDS) / sizeof(IDS[0]));

static void check(int ok, const char *model, const char *what, const char *detail) {
    ncase++;
    if (!ok) failed++;
    printf("%s %s/%s%s%s\n", ok ? "PASS" : "FAIL", model, what, ok || !detail || !*detail ? "" : ": ", ok ? "" : detail);
    fflush(stdout);
}

static int same(const float *a, const float *b, int n) { return memcmp(a, b, (size_t)n * sizeof(float)) == 0; }

static int argmax(const float *x, int n) {
    int b = 0;
    for (int i = 1; i < n; i++)
        if (x[i] > x[b]) b = i;
    return b;
}

static int no_nan(const float *x, int n) {
    // (the rows past vocab_size_unpadded are -INFINITY by design: only NaN is a failure here)
    for (int i = 0; i < n; i++)
        if (x[i] != x[i]) return 0;
    return 1;
}

static RqSeq *seq_new(int cap) {
    int e;
    RqSeq *s = rq_seq_new(M, cap, RQ_KV_DEFAULT, &e);
    if (!s) {
        printf("FAIL setup  rq_seq_new: %s\n", rq_strerror(e));
        exit(1);
    }
    return s;
}

static void one_model(const char *path, const char *name) {
    char err[512] = "";
    RqModelOpts o = { 0 };
    o.ctx_len = 256;
    o.mem = -1; // (no memory check: the estimate counts a sequence of the model's whole context)
    M = rq_model_load(path, &o, err, sizeof(err));
    if (!M) {
        printf("FAIL setup  %s\n", err);
        failed++;
        return;
    }
    rq_model_info(M, &I);
    V = I.vocab_size;
    const int cap = CAP, N = NIDS;
    float *ref = malloc((size_t)N * V * sizeof(float)); // the decode path's logits of every prompt token
    int e, ok = 1;

    // the reference: the prompt through rq_decode, one token at a time
    RqCtx *c = rq_ctx_new(M, 8, cap, &e);
    RqSeq *r = seq_new(cap);
    float *lg = NULL;
    if (!c || e != RQ_OK) {
        check(0, name, "setup/ctx", rq_strerror(e));
        goto done;
    }
    for (int i = 0; i < N && ok; i++) {
        e = rq_decode(c, r, IDS[i], &lg);
        if (e != RQ_OK) ok = 0;
        else memcpy(ref + (size_t)i * V, lg, (size_t)V * sizeof(float));
    }
    check(ok && no_nan(ref, N * V), name, "decode/reference", ok ? "the decode path's logits are not finite" : rq_ctx_error(c));
    if (!ok) goto done;

    // ---- last_out: RQ_LOGITS_LAST with a caller's out: the last row into out, *logits == out
    {
        RqSeq *s = seq_new(cap);
        float *out = calloc((size_t)V, sizeof(float)), *l2 = NULL;
        RqSegment sg = { s, (const int *)IDS, N, RQ_LOGITS_LAST, NULL, NULL };
        e = rq_forward_batch(c, &sg, 1, out, &l2);
        char d[256];
        int nonzero = 0;
        for (int i = 0; i < V; i++) nonzero |= out[i] != 0;
        ok = e == RQ_OK && l2 == out && same(out, ref + (size_t)(N - 1) * V, V) && no_nan(out, V) && nonzero &&
             argmax(out, V) == argmax(ref + (size_t)(N - 1) * V, V);
        snprintf(d, sizeof(d), "%s; *logits %s out; equal to the decode's last row: %d; out non-zero: %d (%d)",
                 e == RQ_OK ? "ok" : rq_ctx_error(c), l2 == out ? "==" : "!=",
                 same(out, ref + (size_t)(N - 1) * V, V), nonzero, nonzero ? argmax(out, V) : -1);
        check(ok, name, "last_out", d);
        free(out);
        rq_seq_free(s);
    }

    // ---- one_row_out: one row, RQ_LOGITS_LAST, out given
    {
        RqSeq *s = seq_new(cap);
        float *out = calloc((size_t)V, sizeof(float)), *l2 = NULL;
        RqSegment sg = { s, (const int *)IDS, 1, RQ_LOGITS_LAST, NULL, NULL };
        e = rq_forward_batch(c, &sg, 1, out, &l2);
        ok = e == RQ_OK && l2 == out && same(out, ref, V) && no_nan(out, V);
        check(ok, name, "one_row_out", e == RQ_OK ? "the one row's logits are not the decode path's" : rq_ctx_error(c));
        free(out);
        rq_seq_free(s);
    }

    // ---- all_out: every row's logits into out
    {
        RqSeq *s = seq_new(cap);
        float *out = calloc((size_t)N * V, sizeof(float)), *l2 = NULL;
        RqSegment sg = { s, (const int *)IDS, N, RQ_LOGITS_ALL, NULL, NULL };
        e = rq_forward_batch(c, &sg, 1, out, &l2);
        int all = e == RQ_OK && l2 == out;
        for (int i = 0; i < N && all; i++) all = same(out + (size_t)i * V, ref + (size_t)i * V, V);
        check(all, name, "all_out", e == RQ_OK ? "a row is not the decode path's" : rq_ctx_error(c));
        free(out);
        rq_seq_free(s);
    }

    // ---- two_segments: refused as one pass, then the engine's per-segment fallback (each into its row of out)
    {
        RqSeq *s1 = seq_new(cap), *s2 = seq_new(cap), *s3 = seq_new(cap);
        float *out = calloc((size_t)2 * V, sizeof(float)), *refb = malloc((size_t)V * sizeof(float));
        // the second segment's own reference: its prompt (IDS[2..4]) through the decode path on a fresh sequence
        int ok3 = 1;
        for (int i = 2; i < N && ok3; i++) ok3 = (e = rq_decode(c, s3, IDS[i], &lg)) == RQ_OK;
        if (ok3) memcpy(refb, lg, (size_t)V * sizeof(float));
        RqSegment two[2] = { { s1, (const int *)IDS, N - 2, RQ_LOGITS_LAST, NULL, NULL },
                             { s2, (const int *)IDS + 2, 3, RQ_LOGITS_LAST, NULL, NULL } };
        e = rq_forward_batch(c, two, 2, out, NULL);
        check(e == RQ_ERR_ARG, name, "two_segments/refused", rq_ctx_error(c));
        // (engine.c's seg_fallback: nseg == 1 per pass, the segment's row at out + sel * V; sel += the rows selected)
        int sel = 0, good = ok3;
        for (int i = 0; i < 2 && good; i++) {
            float *l2 = NULL;
            int ei = rq_forward_batch(c, &two[i], 1, out + (size_t)sel * V, &l2);
            good = ei == RQ_OK && l2 == out + (size_t)sel * V;
            sel++;
        }
        // row 0: IDS[0..2]'s last row (the reference's row N - 3); row 1: IDS[2..4]'s last row (its own sequence's)
        int eq0 = same(out, ref + (size_t)(N - 3) * V, V), eq1 = same(out + V, refb, V);
        int differ = !same(out, out + V, V);
        check(good && eq0 && eq1 && differ && no_nan(out, 2 * V), name, "two_segments/fallback",
              "the fallback's rows are not the decode path's (the RQ_LOGITS_LAST/out contract, engine.c's samples)");
        free(out);
        free(refb);
        rq_seq_free(s1);
        rq_seq_free(s2);
        rq_seq_free(s3);
    }

    // ---- no_logits: out untouched, *logits NULL
    {
        RqSeq *s = seq_new(cap);
        float *out = malloc((size_t)V * sizeof(float)), *l2 = (float *)1;
        for (int i = 0; i < V; i++) out[i] = 0.5f;
        RqSegment sg = { s, (const int *)IDS, 2, RQ_LOGITS_NONE, NULL, NULL };
        e = rq_forward_batch(c, &sg, 1, out, &l2);
        int untouched = 1;
        for (int i = 0; i < V; i++) untouched &= out[i] == 0.5f;
        check(e == RQ_OK && l2 == NULL && untouched, name, "no_logits",
              "a row without logits wrote the buffer, or *logits is not NULL");
        free(out);
        rq_seq_free(s);
    }

    // ---- seqfile: an Inkling sequence cannot be saved or loaded (no conv history in the format)
    {
        RqSeq *s = seq_new(cap);
        rq_decode(c, s, IDS[0], NULL);
        e = rq_seq_save(s, "/var/tmp/inkedeg-ink-api-unused.rqseq");
        check(e == RQ_ERR_STATE, name, "seqfile/save", rq_strerror(e));
        e = rq_seq_load(s, "/var/tmp/inkedeg-ink-api-unused.rqseq", 1);
        check(e == RQ_ERR_STATE, name, "seqfile/load", rq_strerror(e));
        rq_seq_free(s);
    }

done:
    free(ref);
    rq_ctx_free(c);
    rq_model_free(M);
    M = NULL;
}

int main(int argc, char **argv) {
    const char *w = rq_threads_init(4);
    if (w) fprintf(stderr, "%s\n", w);
    if (argc < 2) {
        fprintf(stderr, "usage: ink_api_test MODEL [MODEL...] [--cap N]\n");
        return 2;
    }
    const char *models[64];
    int nm = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--cap") && i + 1 < argc) {
            CAP = atoi(argv[++i]);
            if (CAP < NIDS + 1 || CAP > 4096) {
                fprintf(stderr, "ink_api_test: --cap needs %d .. 4096\n", NIDS + 1);
                return 2;
            }
            continue;
        }
        if (nm == (int)(sizeof(models) / sizeof(models[0]))) {
            fprintf(stderr, "ink_api_test: too many models\n");
            return 2;
        }
        models[nm++] = argv[i];
    }
    if (nm < 1) {
        fprintf(stderr, "usage: ink_api_test MODEL [MODEL...] [--cap N]\n");
        return 2;
    }
    printf("ink_api_test: the Inkling-2 API's logits-buffer and seqfile contracts\n");
    for (int i = 0; i < nm; i++) {
        const char *b = strrchr(models[i], '/');
        one_model(models[i], b ? b + 1 : models[i]);
    }
    printf("ink_api_test: %d passed, %d failed\n", ncase - failed, failed);
    return failed ? 1 : 0;
}
