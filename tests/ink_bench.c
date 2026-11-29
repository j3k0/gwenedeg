/* Inkling-2 (inkling2_loop) decode / prefill timing on a real file (INK.4). The library API only.
 *
 *   build/ink_bench MODEL [-p 64] [-r 16] [-P 512] [-c 4096] [-k f32] [-D]
 *
 * prefills -p tokens (the same text, tokenized; the model's tokenizer, so a real file works), then times -r decode
 * steps (rq_decode, the logits: one row per pass), then prefills a chunk of -P tokens and times it. -D: the per-pass
 * wall times of every decode step (the profile of a step's phases: GWENEDEG_PROFILE's counters with a profiling build).
 * Threads: OMP_NUM_THREADS (else the default). Every timing is best-of and median over the steps.
 *
 * Decode is one row per pass, which is what generation costs; the prefill figure is a chunk of -P rows in passes of -c
 * rows (the CLI's chunk), tokens/s.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/gwenedeg.h"

static void die(const char *what, int e, RqCtx *c) {
    fprintf(stderr, "ink_bench: %s: %s %s\n", what, rq_strerror(e), c ? rq_ctx_error(c) : "");
    exit(1);
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static const char *TEXT =
    "The keeper of the lighthouse rose before dawn, trimmed the wicks, polished the great lens and wrote the wind, "
    "the swell and the passing ships into the log, as his father had done before him, and as his son would. ";

int main(int argc, char **argv) {
    const char *path = NULL;
    int pre = 64, reps = 16, P = 512, cap = 4096, kvt = RQ_KV_DEFAULT, per_pass = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-p") && i + 1 < argc) pre = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-r") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-P") && i + 1 < argc) P = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-c") && i + 1 < argc) cap = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-k") && i + 1 < argc) kvt = rq_kv_parse(argv[++i]);
        else if (!strcmp(argv[i], "-D")) per_pass = 1;
        else if (argv[i][0] == '-') {
            fprintf(stderr, "ink_bench: bad option %s\n", argv[i]);
            return 2;
        } else path = argv[i];
    }
    if (!path || pre < 1 || reps < 1 || P < 1 || cap < pre + P + reps + 8) {
        fprintf(stderr, "usage: ink_bench MODEL [-p PREFILL] [-r REPS] [-P CHUNK] [-c CAP] [-k f32|f16|q8|q4] [-D]\n");
        return 2;
    }
    const char *w = rq_threads_init(0);
    if (w) fprintf(stderr, "%s\n", w);
    char err[512];
    RqModelOpts o = { 0 };
    o.ctx_len = cap;
    o.kv_bits = rq_kv_bits(kvt);
    double t0 = rq_now();
    RqModel *m = rq_model_load(path, &o, err, sizeof(err));
    if (!m) {
        fprintf(stderr, "ink_bench: %s\n", err);
        return 1;
    }
    double tload = rq_now() - t0;
    RqModelInfo I;
    rq_model_info(m, &I);
    int V = I.vocab_size, e;
    RqCtx *c = rq_ctx_new(m, 64, cap, &e);
    if (!c) die("rq_ctx_new", e, NULL);
    RqSeq *s = rq_seq_new(m, cap, kvt, &e);
    if (!s) die("rq_seq_new", e, NULL);
    RqTokens t = { 0 }, para = { 0 };
    if (rq_tokenize(m, TEXT, -1, &para) != RQ_OK) die("rq_tokenize", RQ_ERR_ARG, NULL);
    while (t.n < pre + P + 1) {
        if (rq_tokens_push(&t, para.v, para.n) != RQ_OK) die("rq_tokens_push", RQ_ERR_NOMEM, NULL);
    }
    printf("# %s, %d threads, KV %s, capacity %d, load %.1f s\n", path, rq_threads(), rq_kv_name(kvt), cap, tload);
    // the prompt
    float *lg = NULL;
    if ((e = rq_prefill(c, s, t.v, pre, RQ_LOGITS_LAST, NULL, &lg)) != RQ_OK) die("rq_prefill (prompt)", e, c);
    // decode: one row per pass
    double *d = malloc((size_t)reps * sizeof(double));
    int tok = 0;
    for (int i = 0; i < reps; i++) {
        double a = rq_now();
        if ((e = rq_decode(c, s, t.v[pre + i], &lg)) != RQ_OK) die("rq_decode", e, c);
        d[i] = (rq_now() - a) * 1e3;
        if (lg) { // the greedy token (kept for a sanity print only)
            int best = 0;
            for (int j = 1; j < V; j++)
                if (lg[j] > lg[best]) best = j;
            tok = best;
        }
        if (per_pass) printf("# dec %2d %8.1f ms\n", i, d[i]);
    }
    qsort(d, (size_t)reps, sizeof(double), cmpd);
    double med = d[reps / 2], best = d[0];
    printf("# decode %d rows at %d positions: median %.1f ms, best %.1f ms -> %.2f tok/s (median), %.2f (best); argmax %d\n",
           reps, pre, med, best, 1e3 / med, 1e3 / best, tok);
    // prefill a chunk of P tokens
    double a = rq_now();
    if ((e = rq_prefill(c, s, t.v + pre, P, RQ_LOGITS_LAST, NULL, &lg)) != RQ_OK) die("rq_prefill (chunk)", e, c);
    double tp = (rq_now() - a) * 1e3;
    printf("# prefill %d rows from %d positions: %.1f ms -> %.1f tok/s\n", P, pre, tp, P * 1e3 / tp);
    rq_tokens_free(&t);
    rq_tokens_free(&para);
    free(d);
    rq_seq_free(s);
    rq_ctx_free(c);
    rq_model_free(m);
    return 0;
}
