/* The gwenedeg command line, on the library API (gwenedeg.h): chat (multi-turn, the conversation kept in
 * the KV cache), generate, and the test hooks (-m tokenize / logits / dequant, GWENEDEG_CHAT_DUMP).
 * Derived from qwen3.c's runq.c main(); all printing and exiting happens here. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#if defined _WIN32
    #include "win.h"
#else
    #include <unistd.h>
#endif
#include "gwenedeg.h"
#include "serve.h" // (-m render request: serve_render; Inkling's -m render / chat: ink_chat_render / ink_reply_parse)
#include "json.h" // (-m render: the messages as JSON)

static int max_new_tokens = 0; // -n: stop after this many generated tokens, 0 = unlimited
#define SPEC_K_DEFAULT 3       // -G with -D (the best fixed k for Qwen3-1.7B + 0.6B: docs/notes/qwen38-speculative.md)

// speculative decoding (-D draft.gguf, -G k, --tau; --lookup N, --lookup-min L): the draft model, its context and
// sequence (m NULL: no draft model), the options (o.k 0 and o.lookup 0: plain decoding); -D mtp: m is the model's MTP
// view (rq_mtp_load), mtp its block's index, vocab --mtp-vocab
static struct { RqModel *m; RqCtx *c; RqSeq *s; RqSpecOpts o; RqPassCost tc, dc; int mtp, vocab; } draft;
#define SPECULATIVE (draft.m || draft.o.lookup > 0)

static void die(const char *msg) {
    fprintf(stderr, "%s\n", msg);
    exit(EXIT_FAILURE);
}

static void check(int e, RqCtx *c) {
    // a library error in a request path: its message, then exit as the CLI always did
    if (e == RQ_OK) return;
    const char *d = c ? rq_ctx_error(c) : "";
    die(e == RQ_ERR_NOMEM ? "malloc failed!" : d[0] ? d : rq_strerror(e));
}

static void push(RqTokens *t, const int *x, int n) { check(rq_tokens_push(t, x, n), NULL); }

static void print_token(const RqModel *m, int token) {
    printf("%s", rq_token_bytes(m, token, NULL)); // (raw bytes; a character split over tokens comes out whole)
}

static void report_timing(int n_prompt, double pf, int n_gen, double dc) {
    fprintf(stderr, "\n[timing] prompt: %d tok in %.3f s (%.1f tok/s) | generated: %d tok in %.3f s (%.1f tok/s)\n",
            n_prompt, pf, n_prompt / (pf > 0 ? pf : 1e-9), n_gen, dc, n_gen / (dc > 0 ? dc : 1e-9));
}

static void report_spec(const RqSpecStats *st) {
    // the speculative loop's counters (after report_timing); with the prompt lookup, its share after the totals
    char tau[32] = "", how[160] = "", lk[160] = "";
    if (draft.o.tau > 0) snprintf(tau, sizeof(tau), ", tau %g", draft.o.tau);
    char mtp[96] = "";
    if (draft.o.cost) snprintf(how, sizeof(how), "auto, ");
    if (draft.m && draft.mtp >= 0) {
        snprintf(how + strlen(how), sizeof(how) - strlen(how), "draft mtp (blk.%d, vocab %s%.0d), ", draft.mtp,
                 draft.vocab ? "" : "all", draft.vocab);
        snprintf(mtp, sizeof(mtp), " | mtp rows %d (approx %d)", st->mtp_rows, st->mtp_approx);
    }
    if (draft.m) snprintf(how + strlen(how), sizeof(how) - strlen(how), "k %s%d%s", draft.o.cost ? "<= " : "", draft.o.k, tau);
    if (draft.o.lookup > 0) {
        size_t l = strlen(how);
        snprintf(how + l, sizeof(how) - l, "%slookup %s%d (match >= %d)", l && how[l - 1] != ' ' ? ", " : "", draft.o.cost ? "<= " : "",
                 draft.o.lookup, draft.o.lookup_min > 0 ? draft.o.lookup_min : draft.o.cost ? 2 : RQ_LOOKUP_MIN_DEFAULT);
        snprintf(lk, sizeof(lk), " | lookup: %d passes, %d drafted, %d accepted (%.1f%%)", st->lookup_passes,
                 st->lookup_drafted, st->lookup_accepted, 100.0 * st->lookup_accepted / (st->lookup_drafted > 0 ? st->lookup_drafted : 1));
    }
    fprintf(stderr, "[timing] speculative: %s: %d passes, %d drafted, %d accepted (%.1f%%), %.2f tok/pass | draft %.3f s "
            "(%d steps), verify %.3f s%s%s\n", how, st->passes, st->drafted, st->accepted,
            100.0 * st->accepted / (st->drafted > 0 ? st->drafted : 1), (double)st->gen.n_gen / (st->passes > 0 ? st->passes : 1),
            st->t_draft, st->draft_steps, st->t_verify, lk, mtp);
}

// -m generate with a draft: the output of generate()'s loop (the prompt, then at most -n - 1 generated tokens, those
// that fit in the context), through rq_spec_run (no RNG draws for the prompt, as there)
typedef struct { const RqModel *m; int pos, cap, left; } GenOut;

static int on_gen_token(void *user, int token) {
    GenOut *g = user;
    if (g->pos >= g->cap || g->left == 0) return 1; // (generate() stops before printing it)
    print_token(g->m, token);
    fflush(stdout);
    g->pos++;
    if (g->left > 0) g->left--;
    return 0;
}

// ----------------------------------------------------------------------------
// generation loop (-m generate): the prompt printed, then the generated text (upstream's loop)

static void generate(RqModel *m, RqCtx *c, RqSeq *s, const RqSampling *cfg, char *prompt) {
    char *empty_prompt = "";
    if (prompt == NULL) { prompt = empty_prompt; }

    // encode the (string) prompt into tokens sequence
    RqTokens pt = { 0 };
    check(rq_tokenize(m, prompt, -1, &pt), NULL);
    int num_prompt_tokens = pt.n, *prompt_tokens = pt.v;
    if (num_prompt_tokens < 1) {
        fprintf(stderr, "Please provide a prompt using -i <string> on the command line.\n");
        exit(EXIT_FAILURE);
    }

    // start the main loop
    int seq_len = rq_seq_capacity(s);
    int next = 0;    // will store the next token in the sequence
    int token = prompt_tokens[0]; // kick off with the first token in the prompt
    int pos = 0;     // position in the sequence
    int n_gen = 0;
    double t0 = rq_now(), t_prefill = t0;
    float *pre_logits = NULL; // logits of the last prompt token, from the batched prefill

    if (SPECULATIVE && num_prompt_tokens <= seq_len) {
        // speculative: the prompt (both models: the draft what fits; the MTP view in lockstep), then the loop (rq_spec_run)
        // prints what generate's loop would
        float *logits;
        check(rq_prefill_spec(c, s, draft.c, draft.s, prompt_tokens, num_prompt_tokens, RQ_LOGITS_LAST, NULL, &logits), c);
        for (int i = 0; i < num_prompt_tokens; i++)
            print_token(m, prompt_tokens[i]);
        fflush(stdout);
        t_prefill = rq_now();
        GenOut go = { m, num_prompt_tokens, seq_len, max_new_tokens > 0 ? max_new_tokens - 1 : -1 };
        RqCallbacks cb = { on_gen_token, NULL, &go };
        RqGen g;
        rq_gen_start(&g, s, cfg, max_new_tokens > 1 ? max_new_tokens - 1 : 0, &cb, 1);
        RqSpecStats st;
        memset(&st, 0, sizeof(st));
        check(rq_spec_run(&g, c, logits, draft.c, draft.s, &draft.o, &st), c);
        printf("\n");
        report_timing(num_prompt_tokens, t_prefill - t0, go.pos - num_prompt_tokens, rq_now() - t_prefill);
        report_spec(&st);
        rq_tokens_free(&pt);
        return;
    }

    if (rq_ctx_max_batch(c) > 1 && num_prompt_tokens <= seq_len) {
        // batched prefill of the whole prompt, then resume the loop at its last token
        check(rq_prefill(c, s, prompt_tokens, num_prompt_tokens, RQ_LOGITS_LAST, NULL, &pre_logits), c);
        for (int i = 0; i < num_prompt_tokens - 1; i++)
            print_token(m, prompt_tokens[i]);
        fflush(stdout);
        pos = num_prompt_tokens - 1;
        token = prompt_tokens[pos];
    }

    while (pos < seq_len) {
        // forward the transformer to get logits for the next token (at position pos = the
        // sequence's length; only needed from the last prompt token on)
        float *logits = pre_logits;
        if (!logits)
            check(rq_decode(c, s, token, pos >= num_prompt_tokens - 1 ? &logits : NULL), c);
        pre_logits = NULL;

        // advance the state state machine
        if (pos < num_prompt_tokens - 1) {
            // if we are still processing the input prompt, force the next prompt token
            next = prompt_tokens[pos + 1];
        } else {
            // otherwise sample the next token from the logits
            if (pos == num_prompt_tokens - 1) t_prefill = rq_now();
            else n_gen++;
            next = rq_sample(c, s, logits, cfg);
            check(next < 0 ? next : RQ_OK, c);
        }
        pos++;
        if (max_new_tokens > 0 && n_gen >= max_new_tokens) break;

        // print the token as string, decode it with the Tokenizer object
        print_token(m, token);
        fflush(stdout);
        token = next;

        // data-dependent terminating condition: the BOS token delimits sequences
        if (pos >= num_prompt_tokens && rq_is_end_token(m, next))
            break;
    }
    printf("\n");
    double t_end = rq_now();
    report_timing(num_prompt_tokens, t_prefill - t0, n_gen, t_end - t_prefill);
    rq_tokens_free(&pt);
}

// ----------------------------------------------------------------------------
// chat loop (multi-turn, the conversation stays in the KV cache; rendering: chat.c)
//
// A new turn k is the canonical sequence  [system] + sum over kept turns i < k (P_i + H_i + E) + P_k
// (pieces: chat.c). Of that sequence, the longest prefix that is already in the cache is kept and the
// rest is prefilled from there: normally just E + P_k (the sampled <|im_end|> that ended the reply is
// the first token of the next prefill, so it is in the cache before the next turn), with -r 1 from
// the start of the previous answer (its reasoning is dropped and the answer re-prefilled).
// Context full: if the canonical sequence plus a reserve for the reply (-n, else seq_len / 4, at most
// seq_len / 2) does not fit in -c, the oldest turns are dropped until it is at most half of the
// rest (seq_len - reserve) / 2, keeping the system prompt (cached prefix) and the newest turns, and
// the rest is re-prefilled. A reply reaching the end of the context is cut there.
// RNG: one draw per prefilled token but the last, then one per sampled token (seeded output does
// not depend on -b; for a single turn the same draws as before batched prefill).

static char *read_line(FILE *f) {
    // one line of any length without its "\n" (or "\r\n"), malloc'd; NULL at EOF with nothing read
    size_t cap = 256, n = 0;
    char *s = malloc(cap);
    if (!s) die("malloc failed!");
    int c;
    while ((c = fgetc(f)) != EOF && c != '\n') {
        if (n + 1 >= cap && !(s = realloc(s, cap *= 2))) die("malloc failed!");
        s[n++] = (char)c;
    }
    if (c == EOF && n == 0) { free(s); return NULL; }
    if (n > 0 && s[n - 1] == '\r') n--;
    s[n] = 0;
    return s;
}

// test hook: GWENEDEG_CHAT_DUMP=<prefix> writes <prefix>.ids (the token ids in the KV cache at the end,
// space-separated) and <prefix>.logits (int32 n, int32 vocab, int32 pos[n], float32 logits[n][vocab]:
// every logits vector chat sampled from, pos = the position of the token that produced it; those of
// positions overwritten later, by a re-prefill, are dropped). tests/check.py compares them with
// -m logits on the decoded conversation
static struct { const char *prefix; int n, cap, vocab; int *pos; float *logits; } cdump;

static void cdump_record(int pos, const float *logits) {
    if (!cdump.prefix) return;
    if (cdump.n == cdump.cap) {
        cdump.cap = cdump.cap ? 2 * cdump.cap : 64;
        cdump.pos = realloc(cdump.pos, cdump.cap * sizeof(int));
        cdump.logits = realloc(cdump.logits, (size_t)cdump.cap * cdump.vocab * sizeof(float));
        if (!cdump.pos || !cdump.logits) die("malloc failed!");
    }
    cdump.pos[cdump.n] = pos;
    memcpy(cdump.logits + (size_t)cdump.n * cdump.vocab, logits, cdump.vocab * sizeof(float));
    cdump.n++;
}

static void cdump_truncate(int pos) {
    // positions >= pos are about to be overwritten
    while (cdump.n > 0 && cdump.pos[cdump.n - 1] >= pos)
        cdump.n--;
}

static void cdump_write(const int *kv, int n) {
    if (!cdump.prefix) return;
    size_t len = strlen(cdump.prefix) + 8;
    char *path = malloc(len);
    if (!path) die("malloc failed!");
    snprintf(path, len, "%s.ids", cdump.prefix);
    FILE *f = fopen(path, "w");
    if (!f) { fprintf(stderr, "Couldn't open %s for writing\n", path); exit(EXIT_FAILURE); }
    for (int i = 0; i < n; i++)
        fprintf(f, i ? " %d" : "%d", kv[i]);
    fprintf(f, "\n");
    fclose(f);
    snprintf(path, len, "%s.logits", cdump.prefix);
    f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "Couldn't open %s for writing\n", path); exit(EXIT_FAILURE); }
    int32_t header[2] = { cdump.n, cdump.vocab };
    int ok = fwrite(header, sizeof(int32_t), 2, f) == 2 && fwrite(cdump.pos, sizeof(int32_t), cdump.n, f) == (size_t)cdump.n
          && fwrite(cdump.logits, sizeof(float), (size_t)cdump.n * cdump.vocab, f) == (size_t)cdump.n * cdump.vocab;
    if (fclose(f) != 0 || !ok) { fprintf(stderr, "Error writing %s\n", path); exit(EXIT_FAILURE); }
    free(path);
}

typedef struct {
    RqTokens prompt; // P_i: user message + assistant header (+ empty think block with -r 0)
    RqTokens phist;  // P_i once answered (rq_chat_user_history: Thinking-2507 without its "<think>\n")
    RqTokens reply;  // R_i: the generated tokens, without the <|im_end|> that ended them
    RqTokens hist;   // H_i: the reply as part of the history
} ChatTurn;

typedef struct { const RqModel *m; RqTokens *reply; } ReplyOut;

static int on_reply_token(void *user, int token) {
    ReplyOut *r = user;
    print_token(r->m, token);
    fflush(stdout);
    push(r->reply, &token, 1);
    return 0;
}

static void on_reply_logits(void *user, int pos, const float *logits) {
    (void)user;
    cdump_record(pos, logits);
}

static void render_conversation(RqTokens *out, const RqTokens *sys, const ChatTurn *turns, int j0, int k, const RqTokens *close) {
    // [system] + turns j0..k-1 (prompt, history reply, <|im_end|>\n) + the prompt of turn k
    out->n = 0;
    push(out, sys->v, sys->n);
    for (int i = j0; i < k; i++) {
        push(out, turns[i].phist.v, turns[i].phist.n);
        push(out, turns[i].hist.v, turns[i].hist.n);
        push(out, close->v, close->n);
    }
    push(out, turns[k].prompt.v, turns[k].prompt.n);
}

static const char *m5_effort_name(int thinking) {
    return thinking == RQ_THINK_LOW ? "low" : thinking == RQ_THINK_MAX ? "max" : "high";
}

static const char *ink_effort_name(int thinking) {
    // -r / -e for Inkling's template: the effort line's value (RQ_THINK_ON = its default 0.9, "high";
    // xhigh / max also give RQ_THINK_ON for the CLI: the template's name for 0.9 is printed instead)
    return !thinking ? "none" : thinking == RQ_THINK_MEDIUM ? "medium" : thinking == RQ_THINK_LOW ? "low" : "high";
}

// Inkling-2's chat (its template, chat_ink.c): the conversation kept as messages and rendered by
// ink_chat_render every turn, exactly like a serve request; the reply's messages parsed back by
// ink_reply_parse into reasoning_content / content / tool_calls for the history (the KV keeps the raw
// generated tokens: the next turn's prefill reuses them while the model followed the template).
// A rewind would lose Inkling's conv state, so when the context fills, the cache is empty anyway: the
// oldest turns are dropped and everything is prefilled again.
static void ink_msg_json(JBuf *b, const char *role, const char *text, const char *reason, const StrList *calls) {
    jb_cstr(b, "{\"role\": \"");
    jb_cstr(b, role);
    jb_cstr(b, "\", \"content\": ");
    py_str(b, text ? text : "", text ? strlen(text) : 0);
    if (reason && reason[0]) {
        jb_cstr(b, ", \"reasoning_content\": ");
        py_str(b, reason, strlen(reason));
    }
    if (calls && calls->n > 0) { // (the reply parser's OpenAI items: the arguments (their string) parsed and
        // inlined as the object the template renders; a string is refused there)
        jb_cstr(b, ", \"tool_calls\": [");
        for (int i = 0; i < calls->n; i++) {
            if (i) jb_cstr(b, ", ");
            char perr[128], aerr[128];
            char *item = malloc(strlen(calls->v[i]) + 3);
            if (!item) { b->oom = 1; return; }
            snprintf(item, strlen(calls->v[i]) + 3, "{%s}", calls->v[i]);
            JsDoc *d = json_parse(item, strlen(item), perr, sizeof(perr));
            free(item);
            const Js *r = d ? json_root(d) : NULL, *f = r ? json_get(r, "function") : NULL;
            if (!r || !f || f->t != JS_OBJ) { // (not parseable: the item verbatim, best effort)
                jb_raw(b, calls->v[i], strlen(calls->v[i]));
                if (d) json_free(d);
                continue;
            }
            jb_cstr(b, "{\"id\": ");
            jb_value(b, json_get(r, "id"), ":", ",");
            jb_cstr(b, ", \"type\": \"function\", \"function\": {\"name\": ");
            jb_value(b, json_get(f, "name"), ":", ",");
            jb_cstr(b, ", \"arguments\": ");
            const Js *ar = json_get(f, "arguments");
            JsDoc *ad = ar && ar->t == JS_STR ? json_parse(ar->s, ar->n, aerr, sizeof(aerr)) : NULL;
            if (ad) jb_value(b, json_root(ad), ":", ",");
            else if (ar && ar->t != JS_STR && ar->t != JS_NULL) jb_value(b, ar, ":", ",");
            else jb_cstr(b, "{}");
            if (ad) json_free(ad);
            jb_cstr(b, "}}");
            json_free(d);
        }
        jb_cstr(b, "]");
    }
    jb_cstr(b, "}");
}

static void ink_req_json(JBuf *b, const char *sys, const void *turns_v, int n_turns, const char *effort) {
    typedef struct { char *user, *reason, *content; StrList calls; RqTokens reply_tokens; } InkTurn;
    const InkTurn *turns = turns_v;
    jb_cstr(b, "{\"messages\": [");
    int first = 1;
    if (sys && sys[0]) {
        ink_msg_json(b, "system", sys, NULL, NULL);
        first = 0;
    }
    for (int i = 0; i < n_turns; i++) {
        if (!first) jb_cstr(b, ", ");
        first = 0;
        ink_msg_json(b, "user", turns[i].user, NULL, NULL);
        jb_cstr(b, ", ");
        ink_msg_json(b, "assistant", turns[i].content, turns[i].reason, &turns[i].calls);
    }
    jb_printf(b, "], \"reasoning_effort\": \"%s\"}", effort);
}

typedef struct { const RqModel *m; RqTokens *reply; } InkReplyOut;

static int ink_on_reply_token(void *user, int token) {
    InkReplyOut *r = user;
    print_token((RqModel *)r->m, token);
    fflush(stdout);
    return rq_tokens_push(r->reply, &token, 1) != RQ_OK;
}

static void ink_chat(RqModel *m, RqCtx *c, RqSeq *s, const RqSampling *cfg, char *cli_user_prompt, char *system_prompt,
                     int thinking) {
    int seq_len = rq_seq_capacity(s);
    typedef struct { char *user, *reason, *content; StrList calls; RqTokens reply_tokens; } InkTurn;
    InkTurn *turns = NULL;
    int n_turns = 0;
    char *sys = system_prompt ? strdup(system_prompt) : NULL;
    int reserve = max_new_tokens > 0 ? max_new_tokens : seq_len / 4;
    if (reserve > seq_len / 2) reserve = seq_len / 2;
    if (reserve < 1) reserve = 1;
    cdump.prefix = rq_getenv("GWENEDEG_CHAT_DUMP");
    RqModelInfo info;
    rq_model_info(m, &info);
    cdump.vocab = info.vocab_size;
    RqTokens et = { 0 };
    int eos_id = rq_tokenize(m, "<|content_model_end_sampling|>", -1, &et) == RQ_OK && et.n == 1 ? et.v[0] : info.eos;
    rq_tokens_free(&et);
#ifndef _WIN32
    int echo = !isatty(fileno(stdin));
#else
    int echo = 0;
#endif
    for (int asked = 0;; asked++) {
        char *user;
        if (cli_user_prompt) {
            if (asked) break;
            user = strdup(cli_user_prompt);
            if (!user) die("malloc failed!");
        } else {
            printf("\n> ");
            fflush(stdout);
            user = read_line(stdin);
            if (!user || !user[0]) { free(user); break; }
            if (echo) printf("%s\n", user);
            fflush(stdout);
        }
        turns = realloc(turns, (size_t)(n_turns + 1) * sizeof(InkTurn));
        if (!turns) die("malloc failed!");
        memset(&turns[n_turns], 0, sizeof(turns[n_turns]));
        turns[n_turns].user = user;
        int k = n_turns, j = 0, kept_from = 0, ok = 0, e;
        n_turns = k + 1; // (the new turn is in the render; dropped turns are freed as they go)

        // the canonical sequence = ink_chat_render of the whole conversation; the context full: the oldest
        // turns are dropped (the system prompt kept) like the ChatML chat does
        RqTokens want = { 0 };
        JBuf req = { 0 }, text = { 0 };
        char err[300] = "";
        for (;;) {
            jb_reset(&req);
            jb_reset(&text);
            ink_req_json(&req, sys, turns + j, n_turns - j,
                         info.chat == RQ_CHAT_MISTRAL5 ? m5_effort_name(thinking) : ink_effort_name(thinking));
            JsDoc *doc = req.oom ? NULL : json_parse(req.p, req.n, err, sizeof(err));
            e = RQ_ERR_NOMEM;
            if (doc && !req.oom &&
                (info.chat == RQ_CHAT_MISTRAL5 ? m5_chat_render(json_root(doc), &text, err, sizeof(err))
                                               : ink_chat_render(json_root(doc), &text, err, sizeof(err))) == 0 && !text.oom)
                e = rq_tokenize(m, text.p, (long)text.n, &want);
            if (doc) json_free(doc);
            if (e != RQ_OK) break;
            if (want.n + reserve <= seq_len) {
                ok = 1;
                break;
            }
            if (j >= k) break; // (even the new turn alone does not fit)
            rq_tokens_free(&want);
            free(turns[j].user);
            free(turns[j].reason);
            free(turns[j].content);
            strlist_free(&turns[j].calls);
            memset(&turns[j], 0, sizeof(turns[j]));
            j++;
            kept_from = j;
        }
        jb_free(&req);
        jb_free(&text);
        if (!ok) {
            fprintf(stderr, "(conversation too long: %s; the turn was skipped)\n",
                    e != RQ_OK && e != RQ_ERR_CONTEXT ? err[0] ? err : rq_strerror(e) : "it does not fit in the context (-c)");
            rq_tokens_free(&want);
            free(turns[k].user);
            free(turns[k].reason);
            free(turns[k].content);
            strlist_free(&turns[k].calls);
            memset(&turns[k], 0, sizeof(turns[k]));
            n_turns = k;
            continue;
        }
        if (kept_from > 0)
            fprintf(stderr, "[context] full (-c %d): dropped the %d oldest turn(s), the cache is re-prefilled\n", seq_len, kept_from);
        // (rq_seq_truncate rewinds to 0 below the current length: Inkling's conv state cannot be rewound)
        int L = rq_seq_common_prefix(s, want.v, want.n);
        check(rq_seq_truncate(s, L), c);
        L = rq_seq_len(s);
        cdump_truncate(L);
        if (draft.m) {
            check(rq_seq_truncate(draft.s, rq_seq_common_prefix(draft.s, want.v, want.n)), draft.c);
        }
        InkReplyOut ro = { m, &turns[k].reply_tokens };
        RqCallbacks cb = { ink_on_reply_token, on_reply_logits, &ro };
        RqSpecStats sst;
        RqGenStats st;
        if (SPECULATIVE) {
            check(rq_generate_spec(c, s, draft.c, draft.s, want.v + L, want.n - L, cfg, max_new_tokens, &draft.o, &cb, &sst), c);
            st = sst.gen;
        } else {
            check(rq_generate(c, s, want.v + L, want.n - L, cfg, max_new_tokens, &cb, &st), c);
        }
        check(rq_tokens_push(&turns[k].reply_tokens, &eos_id, 1), c); // (the sampled <|content_model_end_sampling|>:
        // the cache has it at the next position, so the next turn's prompt (which contains it) keeps the prefix)
        if (st.stop == RQ_STOP_CONTEXT)
            fprintf(stderr, "\n(context window full (-c %d): reply cut)", seq_len);
        printf("\n");
        report_timing(st.n_prompt, st.t_prefill, st.n_gen, st.t_gen);
        if (SPECULATIVE) report_spec(&sst);
        // the reply's messages for the history (and so that the model's calls are not lost): ink_reply_parse
        JBuf reason = { 0 }, content = { 0 };
        if ((info.chat == RQ_CHAT_MISTRAL5
             ? m5_reply_parse(m, turns[k].reply_tokens.v, turns[k].reply_tokens.n, (unsigned long long)time(NULL),
                              &reason, &content, &turns[k].calls)
             : ink_reply_parse(m, turns[k].reply_tokens.v, turns[k].reply_tokens.n, (unsigned long long)time(NULL),
                               &reason, &content, &turns[k].calls)) != RQ_OK)
            die("malloc failed!");
        turns[k].reason = reason.p ? reason.p : NULL;
        reason = (JBuf){ 0 };
        turns[k].content = content.p ? content.p : NULL;
        content = (JBuf){ 0 };
        rq_tokens_free(&want);
    }
    cdump_write(rq_seq_tokens(s), rq_seq_len(s));
    for (int i = 0; i < n_turns; i++) {
        free(turns[i].user);
        free(turns[i].reason);
        free(turns[i].content);
        strlist_free(&turns[i].calls);
        rq_tokens_free(&turns[i].reply_tokens);
    }
    free(turns);
    free(sys);
}
static void chat(RqModel *m, RqCtx *c, RqSeq *s, const RqSampling *cfg, char *cli_user_prompt, char *system_prompt,
                 int enable_thinking) {
    int seq_len = rq_seq_capacity(s);
    RqModelInfo info;
    rq_model_info(m, &info);
    if (info.chat == RQ_CHAT_INKLING || info.chat == RQ_CHAT_MISTRAL5) {
        ink_chat(m, c, s, cfg, cli_user_prompt, system_prompt, enable_thinking);
        return;
    }
    RqTokens sys = { 0 }, close = { 0 }, want = { 0 };
    ChatTurn *turns = NULL;
    int n_turns = 0, j0 = 0; // turns[j0..] are in the conversation, older ones were dropped (context full)

    check(rq_chat_system(m, system_prompt, enable_thinking, &sys), NULL); // (none: Qwen3.8's effort instruction, if any)
    check(rq_chat_end(m, &close), NULL);
    int reserve = max_new_tokens > 0 ? max_new_tokens : seq_len / 4;
    if (reserve > seq_len / 2) reserve = seq_len / 2;
    if (reserve < 1) reserve = 1;
    cdump.prefix = rq_getenv("GWENEDEG_CHAT_DUMP");
    cdump.vocab = info.vocab_size;
#ifndef _WIN32
    int echo = !isatty(fileno(stdin)); // piped stdin: echo each user line, for a readable transcript
#else
    int echo = 0;
#endif

    for (int asked = 0;; asked++) {
        // the user message: -i (one turn only), else one line of stdin per turn (empty line or EOF ends)
        char *user;
        if (cli_user_prompt) {
            if (asked) break;
            user = strdup(cli_user_prompt);
            if (!user) die("malloc failed!");
        } else {
            printf("\n> ");
            fflush(stdout);
            user = read_line(stdin);
            if (!user || !user[0]) { free(user); break; }
            if (echo) printf("%s\n", user);
            fflush(stdout);
        }
        turns = realloc(turns, (size_t)(n_turns + 1) * sizeof(ChatTurn));
        if (!turns) die("malloc failed!");
        int k = n_turns;
        ChatTurn *tn = &turns[k];
        memset(tn, 0, sizeof(*tn));
        check(rq_chat_user(m, user, enable_thinking, &tn->prompt), NULL);
        check(rq_chat_user_history(m, user, enable_thinking, &tn->phist), NULL);
        free(user);

        // the canonical conversation; context full: drop the oldest turns (see above)
        int j = j0;
        render_conversation(&want, &sys, turns, j, k, &close);
        if (want.n + reserve > seq_len)
            while (j < k && want.n > (seq_len - reserve) / 2)
                render_conversation(&want, &sys, turns, ++j, k, &close);
        if (want.n > seq_len) {
            fprintf(stderr, "(message too long: %d tokens with the template%s, context %d (-c); skipped)\n", want.n,
                    sys.n ? " and the system prompt" : "", seq_len);
            rq_tokens_free(&tn->prompt);
            rq_tokens_free(&tn->phist);
            continue;
        }
        n_turns++;
        if (j > j0)
            fprintf(stderr, "[context] full (-c %d): dropped the %d oldest turn(s), kept %s%d earlier turn(s)\n", seq_len,
                    j - j0, sys.n ? "the system prompt and " : "", k - j);
        j0 = j;

        // prefill what is not in the cache yet (the longest common prefix stays), then the reply:
        // sample, print, feed back; ends at <|im_end|> (sampled, not fed yet: the next turn's prefill
        // starts with it), at -n tokens, or at the end of the context
        // (Qwen3.5: the recurrent state cannot be rewound: the cache goes back to a checkpoint <= L, e.g. this
        // conversation's last assistant header, where a reasoning reply's history form diverges, and the rest is
        // prefilled again; the next turn's checkpoint: this prompt's assistant header)
        int L = rq_seq_common_prefix(s, want.v, want.n);
        check(rq_seq_truncate(s, L), c);
        L = rq_seq_len(s);
        cdump_truncate(L);
        int ckp = rq_chat_checkpoint_pos(m, want.v, want.n);
        if (ckp >= L) check(rq_seq_checkpoint_at(s, ckp), c);
        ReplyOut ro = { m, &tn->reply };
        RqCallbacks cb = { on_reply_token, on_reply_logits, &ro };
        if (draft.m) { // (the draft follows the same conversation: its common prefix kept, the same checkpoint)
            check(rq_seq_truncate(draft.s, rq_seq_common_prefix(draft.s, want.v, want.n)), draft.c);
            if (ckp >= rq_seq_len(draft.s) && ckp <= rq_seq_capacity(draft.s)) check(rq_seq_checkpoint_at(draft.s, ckp), draft.c);
        }
        if ((info.chat == RQ_CHAT_THINKING || info.chat == RQ_CHAT_QWEN35 || info.chat == RQ_CHAT_QWEN38) && enable_thinking)
            printf("<think>\n"); // (Thinking-2507, Qwen3.5 / 3.8: the prompt opened the block, the reply starts inside it)
        RqSpecStats sst;
        RqGenStats st;
        if (SPECULATIVE) {
            check(rq_generate_spec(c, s, draft.c, draft.s, want.v + L, want.n - L, cfg, max_new_tokens, &draft.o, &cb, &sst), c);
            st = sst.gen;
        } else {
            check(rq_generate(c, s, want.v + L, want.n - L, cfg, max_new_tokens, &cb, &st), c);
        }
        if (st.stop == RQ_STOP_CONTEXT)
            fprintf(stderr, "\n(context window full (-c %d): reply cut)", seq_len);
        printf("\n");
        report_timing(st.n_prompt, st.t_prefill, st.n_gen, st.t_gen);
        if (SPECULATIVE) report_spec(&sst);
        check(rq_chat_reply_history(m, tn->reply.v, tn->reply.n, enable_thinking, &tn->hist), NULL);
    }
    cdump_write(rq_seq_tokens(s), rq_seq_len(s));
    for (int i = 0; i < n_turns; i++) {
        rq_tokens_free(&turns[i].prompt);
        rq_tokens_free(&turns[i].phist);
        rq_tokens_free(&turns[i].reply);
        rq_tokens_free(&turns[i].hist);
    }
    free(turns);
    rq_tokens_free(&sys);
    rq_tokens_free(&close);
    rq_tokens_free(&want);
    free(cdump.pos);
    free(cdump.logits);
}

// ----------------------------------------------------------------------------
// test hooks: -m tokenize, -m logits, -m dequant (see tests/)

static void tokenize(const RqModel *m, char *text, double t_load) {
    // encode the raw text (no chat template), print the token ids space-separated on stdout;
    // timings on stderr (encode only, and the tokenizer load before it)
    RqTokens t = { 0 };
    double t0 = rq_now();
    check(rq_tokenize(m, text, -1, &t), NULL);
    double t_enc = rq_now() - t0;
    for (int i = 0; i < t.n; i++)
        printf(i ? " %d" : "%d", t.v[i]);
    printf("\n");
    fprintf(stderr, "[tokenize] %zu bytes -> %d tokens, encode %.3f ms, tokenizer load %.1f ms\n",
            strlen(text), t.n, t_enc * 1e3, t_load * 1e3);
    rq_tokens_free(&t);
}

static void render_one(const RqModel *m, const Js *a, int thinking) {
    // one conversation (a JSON array of messages) rendered: its ids on a line of stdout
    RqModelInfo info;
    rq_model_info(m, &info);
    RqTokens t = { 0 };
    if (info.chat == RQ_CHAT_INKLING || info.chat == RQ_CHAT_MISTRAL5) {
        // Inkling-2 / Mistral 5 template: render over the messages as given (its roles / contents / effort)
        JBuf req = { 0 }, b = { 0 };
        char err[300] = "";
        const char *eff = info.chat == RQ_CHAT_MISTRAL5 ? m5_effort_name(thinking) : ink_effort_name(thinking);
        jb_cstr(&req, "{\"messages\": ");
        jb_value(&req, a, ":", ", ");
        jb_printf(&req, ", \"reasoning_effort\": \"%s\"}", eff);
        JsDoc *doc = req.p ? json_parse(req.p, req.n, err, sizeof(err)) : NULL;
        int e = doc && !req.oom &&
                (info.chat == RQ_CHAT_MISTRAL5 ? m5_chat_render(json_root(doc), &b, err, sizeof(err))
                                               : ink_chat_render(json_root(doc), &b, err, sizeof(err))) == 0 && !b.oom
              ? rq_tokenize(m, b.p, (long)b.n, &t) : RQ_ERR_ARG;
        jb_free(&req);
        jb_free(&b);
        if (!doc)
            die("-m render: bad conversation JSON (Inkling)");
        json_free(doc);
        if (e != RQ_OK) { fprintf(stderr, "-m render: %s\n", e == RQ_ERR_ARG ? err[0] ? err : "cannot render" : rq_strerror(e)); exit(EXIT_FAILURE); }
    } else {
        RqMessage *msg = calloc(a->n + 1, sizeof(RqMessage));
        if (!msg) die("malloc failed!");
        for (int i = 0; i < a->n; i++) {
            const Js *r = json_get(a->v[i], "role"), *c = json_get(a->v[i], "content");
            if (!r || !c || c->t != JS_STR) die("-m render: each message needs a role and a string content");
            msg[i].role = json_str_eq(r, "system") || json_str_eq(r, "developer") ? RQ_ROLE_SYSTEM : json_str_eq(r, "user") ? RQ_ROLE_USER
                        : json_str_eq(r, "assistant") ? RQ_ROLE_ASSISTANT : -1;
            msg[i].content = c->s;
        }
        int e = rq_chat_render(m, msg, a->n, thinking, &t);
        if (e != RQ_OK) { fprintf(stderr, "-m render: %s\n", rq_strerror(e)); exit(EXIT_FAILURE); }
        free(msg);
    }
    for (int i = 0; i < t.n; i++)
        printf(i ? " %d" : "%d", t.v[i]);
    printf("\n");
    if (info.chat == RQ_CHAT_QWEN38 || info.chat == RQ_CHAT_INKLING || info.chat == RQ_CHAT_MISTRAL5) // (the effort: Qwen3.8 / Inkling / Mistral 5)
        fprintf(stderr, "[render] chat template %s, thinking %d (%s): %d tokens\n", rq_chat_name(info.chat), thinking != 0,
                info.chat == RQ_CHAT_MISTRAL5 ? m5_effort_name(thinking)
                : info.chat == RQ_CHAT_INKLING ? ink_effort_name(thinking) : rq_chat_effort_name(thinking), t.n);
    else
        fprintf(stderr, "[render] chat template %s, thinking %d: %d tokens\n", rq_chat_name(info.chat), thinking != 0, t.n);
    rq_tokens_free(&t);
}

static void render_request(RqModel *m, const Js *body) {
    // one chat completion request body rendered as gwenedeg serve renders it (tools, tool messages: serve.c, tools.c)
    RqTokens t = { 0 };
    char err[512] = "";
    int thinking = 0, e = serve_render(m, body, &t, &thinking, err, sizeof(err));
    if (e != RQ_OK) { fprintf(stderr, "-m render: %s\n", err[0] ? err : rq_strerror(e)); exit(EXIT_FAILURE); }
    for (int i = 0; i < t.n; i++)
        printf(i ? " %d" : "%d", t.v[i]);
    printf("\n");
    RqModelInfo info;
    rq_model_info(m, &info);
    fprintf(stderr, "[render] chat template %s, thinking %d (%s): %d tokens (request)\n", rq_chat_name(info.chat), thinking != 0,
            rq_chat_effort_name(thinking), t.n);
    rq_tokens_free(&t);
}

static void render_chat(const RqModel *m, const char *json, int thinking) {
    // -m render (test hook): the token ids of the conversation -i (a JSON array of {"role": system / user /
    // assistant, "content": text}) rendered by rq_chat_render with -r (and -e), space-separated on stdout; or of several
    // (-i: an array of {"messages": [...], "thinking": 0 / 1 (default -r), "reasoning_effort": xhigh / high / medium /
    // low (default -e)}) or {"request": a chat completion request body} (as gwenedeg serve renders it: tools), one line each
    char err[256];
    JsDoc *d = json_parse(json, strlen(json), err, sizeof(err));
    if (!d) { fprintf(stderr, "-m render: invalid JSON: %s\n", err); exit(EXIT_FAILURE); }
    const Js *a = json_root(d);
    if (a->t != JS_ARR) die("-m render: -i must be a JSON array of messages");
    if (a->n > 0 && (json_get(a->v[0], "messages") || json_get(a->v[0], "request"))) {
        for (int i = 0; i < a->n; i++) {
            if (json_get(a->v[i], "request")) {
                render_request((RqModel *)m, json_get(a->v[i], "request"));
                continue;
            }
            const Js *ms = json_get(a->v[i], "messages"), *th = json_get(a->v[i], "thinking");
            const Js *ef = json_get(a->v[i], "reasoning_effort");
            long long t = thinking != 0;
            int eff = thinking ? thinking : RQ_THINK_ON;
            if (!ms || ms->t != JS_ARR || (th && !json_is_int(th, &t))) die("-m render: bad conversation");
            if (ef && (ef->t != JS_STR || (eff = rq_chat_effort(ef->s)) < 0)) die("-m render: bad reasoning_effort");
            render_one(m, ms, t ? eff : 0);
        }
    } else {
        render_one(m, a, thinking);
    }
    json_free(d);
}

static int thinking_for(const RqModel *m, int thinking, int given) {
    // -r for the template variant: Instruct-2507 has no thinking mode, Thinking-2507 always thinks (a note
    // when -r asked for the other); thinking: 0 or the effort (RQ_THINK_*); Inkling-2's effort as given
    RqModelInfo info;
    rq_model_info(m, &info);
    if (info.chat == RQ_CHAT_INKLING || info.chat == RQ_CHAT_MISTRAL5) return thinking;
    if (info.chat == RQ_CHAT_INSTRUCT && thinking) {
        fprintf(stderr, "note: this model (chat template %s) has no thinking mode: -r 1 ignored\n", rq_chat_name(info.chat));
        return 0;
    }
    if (info.chat == RQ_CHAT_THINKING && !thinking) {
        if (given) fprintf(stderr, "note: this model (chat template %s) always thinks: -r 0 ignored\n", rq_chat_name(info.chat));
        return RQ_THINK_ON;
    }
    return thinking;
}

static int thinking_default(const RqModel *m, int thinking, int given, int effort, int effort_given, int note) {
    // Qwen3.8 / Inkling-2: thinking on unless -r 0 (its template's default); -e for another template: a note (chat)
    RqModelInfo info;
    rq_model_info(m, &info);
    if (info.chat == RQ_CHAT_QWEN38 || info.chat == RQ_CHAT_INKLING || info.chat == RQ_CHAT_MISTRAL5) return given ? thinking : effort;
    if (effort_given && note)
        fprintf(stderr, "note: this model (chat template %s) has no reasoning effort: -e ignored\n", rq_chat_name(info.chat));
    return thinking != 0;
}

static void dump_logits(const RqModel *m, RqCtx *c, RqSeq *s, char *text, char *out_path, const char *ids_arg) {
    // file format: int32 n_tokens, int32 vocab_size, int32 ids[n_tokens], float32 logits[n_tokens][vocab_size]
    // -b > 1: batched path (chunks of -b rows, the logits of every row), else one token at a time
    // through the decode path (rq_prefill chooses by the context's batch size)
    RqModelInfo info;
    rq_model_info(m, &info);
    int vocab_size = info.vocab_size, seq_len = rq_seq_capacity(s);
    RqTokens t = { 0 };
    if (ids_arg) { // (test fixtures whose tokenizer is synthetic: --ids 1,2,3)
        const char *q = ids_arg;
        while (*q) {
            char *end;
            long v = strtol(q, &end, 10);
            if (end == q || v < 0 || v >= vocab_size) die("--ids: bad token id list");
            check(rq_tokens_push(&t, (int[]){ (int)v }, 1), NULL);
            q = *end == ',' ? end + 1 : end;
        }
    } else {
        check(rq_tokenize(m, text, -1, &t), NULL);
    }
    int n_tokens = t.n;
    if (n_tokens < 1 || n_tokens > seq_len) {
        fprintf(stderr, "dump_logits: need 1..%d tokens, got %d\n", seq_len, n_tokens);
        exit(EXIT_FAILURE);
    }

    float *out = (float *)malloc((size_t)n_tokens * vocab_size * sizeof(float));
    if (!out) die("malloc failed!");
    check(rq_prefill(c, s, t.v, n_tokens, RQ_LOGITS_ALL, out, NULL), c);

    FILE *file = fopen(out_path, "wb");
    if (!file) { fprintf(stderr, "Couldn't open %s for writing\n", out_path); exit(EXIT_FAILURE); }
    int32_t header[2] = { n_tokens, vocab_size };
    int ok = fwrite(header, sizeof(int32_t), 2, file) == 2
          && fwrite(t.v, sizeof(int32_t), n_tokens, file) == (size_t)n_tokens
          && fwrite(out, sizeof(float), (size_t)n_tokens * vocab_size, file) == (size_t)n_tokens * vocab_size;
    if (fclose(file) != 0 || !ok) { fprintf(stderr, "Error writing %s\n", out_path); exit(EXIT_FAILURE); }
    free(out);
    rq_tokens_free(&t);
}

static void dump_dequant(const RqModel *m, const char *spec, const char *out_path) {
    // -m dequant -i NAME[:ROW0[:NROWS]] -o FILE (GGUF only) writes rows ROW0.. (default 0, 1 row) of the
    // matrix NAME (llama.cpp tensor name) dequantized from the file's blocks and, for the K-quants, also
    // from the repacked weights. FILE: int32 nrows, ncols, npacked (0 or 1), float32 [nrows][ncols]
    // from the blocks, then [nrows][ncols] from the repacked layout if npacked
    RqModelInfo info;
    rq_model_info(m, &info);
    if (!info.gguf) die("-m dequant: GGUF files only");
    size_t nlen = strcspn(spec, ":");
    long r0 = 0, nr = 1;
    if (spec[nlen]) {
        char *e;
        r0 = strtol(spec + nlen + 1, &e, 10);
        if (*e == ':') nr = strtol(e + 1, &e, 10);
        if (*e) { fprintf(stderr, "-m dequant: bad spec %s\n", spec); exit(EXIT_FAILURE); }
    }
    float *rows, *packed;
    int ncols, npacked;
    char err[256];
    int e = rq_dequant_rows(m, spec, nlen, r0, nr, &rows, &packed, &ncols, &npacked, err, sizeof(err));
    if (e == RQ_ERR_NOMEM) die("malloc failed!");
    if (e != RQ_OK) { fprintf(stderr, "-m dequant: %s\n", err); exit(EXIT_FAILURE); }
    FILE *f = fopen(out_path, "wb");
    if (!f) { fprintf(stderr, "Couldn't open %s for writing\n", out_path); exit(EXIT_FAILURE); }
    int32_t hdr[3] = { (int32_t)nr, ncols, npacked };
    size_t nv = (size_t)nr * ncols;
    int ok = fwrite(hdr, sizeof(int32_t), 3, f) == 3 && fwrite(rows, sizeof(float), nv, f) == nv &&
             (!npacked || fwrite(packed, sizeof(float), nv, f) == nv);
    if (fclose(f) != 0 || !ok) { fprintf(stderr, "Error writing %s\n", out_path); exit(EXIT_FAILURE); }
    free(rows);
    free(packed);
}

static void print_memory(const RqModel *m, int seq_len) {
    // --mem: the load's estimate (rq_model_mem) and what it was checked against
    RqModelMem mm;
    if (rq_model_mem(m, &mm) != RQ_OK) return;
    const double G = 1073741824.0;
    char st[96] = "";
    if (mm.seq.state)
        snprintf(st, sizeof(st), " + recurrent state %.1f MiB x (1 + %d checkpoints)", mm.seq.state / 1048576.0, mm.seq.checkpoints);
    fprintf(stderr, "[memory] estimate %.2f GiB: weights %.2f + runtime %.2f + a sequence of %d positions %.2f (KV cache %.2f%s); ",
            mm.total / G, mm.weights / G, mm.runtime / G, seq_len, mm.seq.total / G, mm.seq.kv / G, st);
    if (mm.budget_src) fprintf(stderr, "%s %.2f GiB\n", mm.budget_src == 2 ? "--mem" : "MemAvailable", mm.budget / G);
    else fprintf(stderr, "not checked\n");
}

// ----------------------------------------------------------------------------
// CLI

static void error_usage(void) {
    fprintf(stderr, "Usage:   gwenedeg <checkpoint> [options]\n");
    fprintf(stderr, "         checkpoint: a qwen3.c .bin (with its .tokenizer / .template* files) or a GGUF file (Q8_0, Q3_K_M .. Q5_K_M, i-quant mixes)\n");
    fprintf(stderr, "Example: gwenedeg Qwen3-0.6B-Q8_0.gguf -c 4096 -r 1\n");
    fprintf(stderr, "Options:\n");
    fprintf(stderr, "  -t <float>  temperature in [0,inf], default 1.0\n");
    fprintf(stderr, "  -p <float>  p value in top-p (nucleus) sampling in [0,1], default 0.9\n");
    fprintf(stderr, "  -K <int>    top-k: sample among the K most likely tokens (then top-p among them), 0 = off (default)\n");
    fprintf(stderr, "              (-t / -p / -K not given: the model's recommended values if its GGUF has them, general.sampling.*)\n");
    fprintf(stderr, "  -s <int>    random seed, default time(NULL)\n");
    fprintf(stderr, "  -c <int>    context window size, 0 (default) = the model's maximum, at most %d; chat: holds the whole conversation,\n", RQ_CTX_DEFAULT_MAX);
    fprintf(stderr, "              when full the oldest turns are dropped (the system prompt is kept)\n");
    fprintf(stderr, "  -m <string> mode: generate|chat|tokenize|logits|dequant|render, default: chat\n");
    fprintf(stderr, "              tokenize: print the token ids of -i (raw text, no template)\n");
    fprintf(stderr, "              render (test hook): the token ids of the chat template rendering of -i, a JSON array of\n");
    fprintf(stderr, "              messages ({\"role\": \"user\", \"content\": \"...\"}), with -r; or of [{\"request\": BODY}, ...]:\n");
    fprintf(stderr, "              chat completion request bodies as gwenedeg serve renders them (tools)\n");
    fprintf(stderr, "              logits: write the logits at every position of -i to -o (binary)\n");
    fprintf(stderr, "  --repack    store the IQ3_XXS / IQ3_S weights as 4-bit codes at load: lossless (bit-identical output), faster\n");
    fprintf(stderr, "              matmuls where compute-bound, +0.75 / +1.0 bit per such weight of RAM (AVX-512 builds)\n");
    fprintf(stderr, "  --repack=LIST  only these types: IQ3_S, IQ3_XXS (comma-separated)\n");
    fprintf(stderr, "  --repack-cache <dir>  disk-backed mmap cache for --repack weights (or GWENEDEG_REPACK_CACHE)\n");
    fprintf(stderr, "  --no-repack weights as in the file (default)\n");
    fprintf(stderr, "  --act256    one activation scale per 256 values (not 32): faster i-quant / K-quant prefill, slightly\n");
    fprintf(stderr, "              different results; default for files mostly of those types (--no-act256: per 32)\n");
    fprintf(stderr, "  --fast-act  opt-in 6-bit AVX2 activation quantization: faster IQ4_XS / Q8_0 / Q4T prefill on AVX2/Zen 2\n");
    fprintf(stderr, "              CPUs (slightly lossy; default off; ignored on AVX-512 VNNI)\n");
    fprintf(stderr, "  --moe-k <K> opt-in MoE active expert cap (1..n_used; default 0 = full n_used)\n");
    fprintf(stderr, "  --moe-mass <p>  opt-in adaptive MoE router probability mass pruning (0..1, e.g. 0.90; default 0 = off)\n");
    fprintf(stderr, "  --moe-min-k <K> minimum experts kept under --moe-mass (default 2)\n");
    fprintf(stderr, "  --repack-info  what --repack costs (RAM) and gains here (a decode step, a 4-row pass; the current threads)\n");
    fprintf(stderr, "              per type: loads and times the model with each choice in turn (~4 loads), then exits\n");
    fprintf(stderr, "  -i <string> input prompt (chat: one turn, then exit; without -i, one turn per stdin line,\n");
    fprintf(stderr, "              the conversation is kept until an empty line or EOF)\n");
    fprintf(stderr, "              dequant (GGUF, test hook): rows of the matrix -i NAME[:ROW0[:NROWS]] to -o (binary)\n");
    fprintf(stderr, "  -o <string> output file for -m logits / dequant\n");
    fprintf(stderr, "  -y <string> system prompt in chat mode, default is none\n");
    fprintf(stderr, "  -r <int>    reasoning mode, 0 (default) = no thinking, 1 = thinking (Qwen3-*-Instruct-2507: never,\n");
    fprintf(stderr, "              -Thinking-2507: always; Qwen3.8: 1 by default; the chat template variant is read from the GGUF)\n");
    fprintf(stderr, "  -e <string> reasoning effort (Qwen3.8 / Inkling / Mistral 5): xhigh | high (default) | medium | low | max (Mistral 5)\n");
    fprintf(stderr, "  -n <int>    max new tokens per response, 0 (default) = unlimited\n");
    fprintf(stderr, "  -b <int>    prefill chunk size (batched prompt processing), default %d, max %d;\n", RQ_BATCH_DEFAULT, RQ_BATCH_MAX);
    fprintf(stderr, "              0 or 1 = one token at a time\n");
    fprintf(stderr, "  -k <string> KV cache type: f32|bf16|f16|bf16-dot|f16-dot|q8|q4|q4k4 (+ -dot), default %s (16-bit: half the memory and bandwidth);\n", rq_kv_name(RQ_KV_DEFAULT));
    fprintf(stderr, "              bf16-dot / f16-dot: that cache with the bf16 dot-product attention (q, K, V and the softmax weights\n");
    fprintf(stderr, "              rounded to bf16, the products as vdpbf16ps: ~1.7x the prefill attention at long context on AVX512_BF16\n");
    fprintf(stderr, "              CPUs; less accurate, see the README; bf16-dot is the faster one)\n");
    fprintf(stderr, "              q8: an 8-bit cache, q4: 8-bit K + 4-bit V, q4k4: 4-bit K + V (Hadamard-rotated, per-32 scales;\n");
    fprintf(stderr, "              ~0.53 / 0.41 / 0.28 of f16's memory; q4k4 for Qwen3.5 / 3.8 only), the fp32 attention; q8-dot,\n");
    fprintf(stderr, "              q4-dot, q4k4-dot: with the bf16 dot-product attention (docs/kv-quant.md)\n");
    fprintf(stderr, "  --mem <GiB> refuse the load (before reading the weights) if its estimate (weights + runtime + the KV cache of -c\n");
    fprintf(stderr, "              positions) does not fit, default MemAvailable; 0 or force = no check; given: prints it ([memory])\n");
    fprintf(stderr, "  --page-cache auto|drop|keep  the model file's page cache after the load: auto (default) drops it if the file\n");
    fprintf(stderr, "              is >= 1/4 of the RAM\n");
    fprintf(stderr, "  -D <string> draft model for speculative decoding (generate, chat): a smaller model of the same vocabulary\n");
    fprintf(stderr, "              (e.g. Qwen3-0.6B for Qwen3-1.7B), or mtp: the file's own MTP block; it guesses, the model\n");
    fprintf(stderr, "              checks; the output is exactly plain decoding's\n");
    fprintf(stderr, "  -D mtp      the model file's MTP block (multi-token prediction: Qwen3.8-27B's blk.64) as the draft, fed the\n");
    fprintf(stderr, "              model's hidden states (a draft file named mtp: -D ./mtp)\n");
    fprintf(stderr, "  --mtp-vocab <int> with -D mtp: guess among the tokens 0..N-1 and the added ones only (a part of the\n");
    fprintf(stderr, "              classifier: faster guesses), default %d (if the vocabulary is larger); 0 = all\n", RQ_MTP_VOCAB_DEFAULT);
    fprintf(stderr, "  -G <int>    with -D: guesses per pass of the model, at most %d, default %d; 0 = plain decoding (no draft)\n", RQ_SPEC_K_MAX, SPEC_K_DEFAULT);
    fprintf(stderr, "  --tau <float> with -D: adaptive guess count, stop guessing at a draft top-1 probability < tau, default 0 (off)\n");
    fprintf(stderr, "  --lookup <int> prompt lookup (generate, chat): guess up to N tokens by copying what followed the latest match of\n");
    fprintf(stderr, "              the last tokens earlier in the context (no model; with -D: the draft model where none matches),\n");
    fprintf(stderr, "              at most %d, default 0 (off); the output is exactly plain decoding's\n", RQ_SPEC_K_MAX);
    fprintf(stderr, "  --lookup-min <int> with --lookup: the shortest match used, in tokens (>= 2), default %d\n", RQ_LOOKUP_MIN_DEFAULT);
    fprintf(stderr, "  --spec <mode> with -D / --lookup: fixed (default: -G / --lookup guesses, the lookup first) or auto: per pass the\n");
    fprintf(stderr, "              source and guess count from a cost model calibrated at the start (-G, --lookup: the maximums;\n");
    fprintf(stderr, "              a plain step when no guess pays off); the output is exactly plain decoding's either way\n");
    fprintf(stderr, "Threads: OMP_NUM_THREADS, default nproc - nproc/8 (Apple Silicon: the performance cores)\n");
    exit(EXIT_FAILURE);
}

int serve_main(int argc, char **argv); // serve.c: `gwenedeg serve <checkpoint> ...` (the HTTP server)

static void print_mtp_memory(const RqModel *v, int seq_len) {
    // --mem with -D mtp: the MTP view's estimate (rq_mtp_load's check; s9_gate.sh reads it)
    RqModelMem mm;
    if (rq_model_mem(v, &mm) != RQ_OK) return;
    const double G = 1073741824.0;
    fprintf(stderr, "[memory] mtp estimate %.2f GiB: weights %.2f + runtime %.2f + a sequence of %d positions %.2f (KV cache %.2f); ",
            mm.total / G, mm.weights / G, mm.runtime / G, seq_len, mm.seq.total / G, mm.seq.kv / G);
    if (mm.budget_src) fprintf(stderr, "%s %.2f GiB\n", mm.budget_src == 2 ? "--mem" : "MemAvailable", mm.budget / G);
    else fprintf(stderr, "not checked\n");
}

static void load_draft(const char *path, const RqModel *target, const char *target_path, const RqModelOpts *o, int kv_type,
                       int prefill_chunk, int mtp_vocab, int mem_given) {
    // -D: the draft model (the same load options as the model), its context and sequence; refused unless its
    // vocabulary is the model's. -D mtp: the model's own MTP block (rq_mtp_load; its estimate checked as the model's)
    char err[512];
    draft.mtp = -1;
    if (!strcmp(path, "mtp")) {
        RqModelInfo ti;
        rq_model_info(target, &ti);
        if (mtp_vocab < 0) mtp_vocab = ti.vocab_size > RQ_MTP_VOCAB_DEFAULT ? RQ_MTP_VOCAB_DEFAULT : 0;
        RqMtpOpts mo = { mtp_vocab, o->mem };
        if (!(draft.m = rq_mtp_load(target, &mo, err, sizeof(err)))) {
            if (strstr(err, "no MTP block")) fprintf(stderr, "-D mtp: %s has no MTP block\n", target_path);
            else fprintf(stderr, "-D mtp: %s\n", err);
            exit(EXIT_FAILURE);
        }
        draft.mtp = ti.n_layers;
        draft.vocab = mtp_vocab;
        if (mem_given) print_mtp_memory(draft.m, ti.seq_len);
    } else if (!(draft.m = rq_model_load(path, o, err, sizeof(err)))) {
        die(err);
    }
    RqModelInfo info;
    rq_model_info(draft.m, &info);
    if (info.warning) fprintf(stderr, "warning: draft: %s\n", info.warning);
    if (rq_spec_check(target, draft.m, err, sizeof(err)) != RQ_OK) {
        fprintf(stderr, "-D %s: %s\n", path, err);
        exit(EXIT_FAILURE);
    }
    int e;
    if (!(draft.s = rq_seq_new(draft.m, 0, kv_type, &e))) die(e == RQ_ERR_NOMEM ? "malloc failed!" : "-D: unsupported draft model shape");
    if (!(draft.c = rq_ctx_new(draft.m, prefill_chunk, 0, &e))) die("malloc failed!");
}

static int word_is(const char *v, size_t n, const char *w) {
    // v[0..n) == w, ASCII case-insensitive
    if (strlen(w) != n) return 0;
    for (size_t i = 0; i < n; i++)
        if ((v[i] | 32) != (w[i] | 32)) return 0;
    return 1;
}

int rq_repack_parse(const char *v) {
    // --repack=LIST: comma-separated IQ3_S / IQ3_XXS / all (any case) -> RqModelOpts.repack bits; -1 if unknown
    int bits = 0;
    while (*v) {
        size_t n = strcspn(v, ",");
        if (word_is(v, n, "iq3_s")) bits |= RQ_REPACK_IQ3_S;
        else if (word_is(v, n, "iq3_xxs")) bits |= RQ_REPACK_IQ3_XXS;
        else if (word_is(v, n, "all")) bits |= RQ_REPACK_ALL;
        else return -1;
        v += n + (v[n] == ',');
    }
    return bits ? bits : -1;
}

void rq_repack_note(const RqModel *m) {
    // --repack: a line on stderr (what was repacked and its cost; gwenedeg serve too)
    const double G = 1073741824.0;
    RqRepackInfo ri;
    if (rq_repack_info(m, &ri) != RQ_OK) return;
    char list[160] = "";
    size_t x = 0;
    for (int i = 0; i < ri.n; i++)
        if (ri.t[i].bit && ri.t[i].repacked) {
            size_t l = strlen(list);
            snprintf(list + l, sizeof(list) - l, "%s%s (%d)", l ? ", " : "", ri.t[i].type, ri.t[i].mats);
            x += ri.t[i].extra;
        }
    if (!ri.available) fprintf(stderr, "--repack: not available on this build (AVX-512 VNNI only): weights as in the file\n");
    else if (!*list) fprintf(stderr, "--repack: nothing to repack (no IQ3_XXS / IQ3_S matmul weights selected)\n");
    else fprintf(stderr, "[repack] %s as 4-bit codes: +%.2f GiB, weights %.2f GiB\n", list, x / G, ri.weights / G);
}

static int repack_measure(const char *path, RqModelOpts o, int bits, double *t1, double *t4, double *gib, char *err, size_t el) {
    // --repack-info: a load with RqModelOpts.repack = bits, its pass times (rq_pass_times) and weights (GiB), freed again
    o.repack = bits;
    RqModel *m = rq_model_load(path, &o, err, el);
    if (!m) return 0;
    RqModelMem mm;
    rq_model_mem(m, &mm);
    *gib = mm.weights / 1073741824.0;
    int e = rq_pass_times(m, 7, t1, t4);
    rq_model_free(m);
    if (e != RQ_OK) snprintf(err, el, "timing failed (%d)", e);
    return e == RQ_OK;
}

static void repack_report(const char *path, RqModelOpts o) {
    // --repack-info: the model loaded as in the file, with each repackable type alone (if it has two) and with all, one at
    // a time (the peak RAM: the largest of them), in two rounds, the second in reverse order (drift on a busy machine
    // affects every choice alike); per choice the fastest of 7 in either. The costs per type: rq_repack_info. The page
    // cache as any load's (--page-cache; a big file's dropped: keeping it pushed an idle server's memory into swap)
    const double G = 1073741824.0;
    char err[512];
    o.repack = 0;
    RqModel *m = rq_model_load(path, &o, err, sizeof(err));
    if (!m) die(err);
    RqModelInfo ri_info;
    rq_model_info(m, &ri_info);
    if (ri_info.inkling) { rq_model_free(m); die("--repack-info: inkling2_loop has no forward pass to time yet"); }
    RqRepackInfo ri;
    double c1, c4, w0 = 0, t1, t4, w;
    rq_repack_info(m, &ri);
    w0 = ri.weights / G;
    int e = rq_pass_times(m, 7, &c1, &c4), nr = 0;
    rq_model_free(m);
    if (e != RQ_OK) die("--repack-info: timing failed");
    for (int i = 0; i < ri.n; i++) nr += ri.t[i].bit != 0;
    printf("--repack: the IQ3_XXS / IQ3_S matmul weights stored as 4-bit codes at load. The same values (bit-identical\n"
           "output); less decode work per weight, more RAM.\n");
    if (!ri.available || !nr) {
        printf(!ri.available ? "Not available on this build (the repacked kernels are AVX-512 VNNI only).\n"
                             : "Nothing to repack in this model (no IQ3_XXS / IQ3_S matmul weights).\n");
        for (int i = 0; i < ri.n; i++)
            printf("  %-8s %4d matri%s %5.1f%% of the weights: always stored as codes (+%.2f GiB over the file)\n", ri.t[i].type,
                   ri.t[i].mats, ri.t[i].mats == 1 ? "x, " : "ces,", 100 * ri.t[i].share, ri.t[i].extra / G);
        return;
    }
    struct { int bits, ok; double t1, t4, w; char err[160]; } r[RQ_REPACK_TYPES + 1];
    int nrow = 0;
    for (int i = 0; i < ri.n && nr > 1; i++)
        if (ri.t[i].bit) r[nrow++].bits = ri.t[i].bit;
    r[nrow++].bits = RQ_REPACK_ALL;
    fprintf(stderr, "measuring: %d more loads of %s, %d threads...\n", 2 * nrow + 1, path, rq_threads());
    for (int i = 0; i < nrow; i++) {
        r[i].ok = 0;
        r[i].t1 = r[i].t4 = 1e30;
    }
    for (int round = 0; round < 2; round++) // (as in the file: first and between the rounds)
        for (int q = 0; q <= nrow; q++) {
            int i = round ? q - 1 : nrow - 1 - q; // (round 0: the rows in reverse, then the file's; round 1: forward)
            if (round == 0 && q == nrow) i = -1;
            if (round == 1 && q == 0) continue; // (the file's: once between the rounds)
            int bits = i < 0 ? 0 : r[i].bits;
            if (!repack_measure(path, o, bits, &t1, &t4, &w, err, sizeof(err))) {
                if (i >= 0 && !r[i].ok) snprintf(r[i].err, sizeof(r[i].err), "%.*s", (int)sizeof(r[i].err) - 1, err);
                continue;
            }
            double *a1 = i < 0 ? &c1 : &r[i].t1, *a4 = i < 0 ? &c4 : &r[i].t4;
            *a1 = t1 < *a1 ? t1 : *a1;
            *a4 = t4 < *a4 ? t4 : *a4;
            if (i >= 0) {
                r[i].ok = 1;
                r[i].w = w;
            }
        }
    printf("Measured on this machine, %d threads (OMP_NUM_THREADS), each choice loaded in turn (two rounds, the fastest):\n"
           "                                                     weights   decode step       4-row pass (MTP verify, -G 3)\n"
           "  as in the file                                  %6.2f GiB %6.1f ms          %6.1f ms\n", rq_threads(), w0,
           1e3 * c1, 1e3 * c4);
    for (int i = 0; i < nrow; i++) {
        char what[64];
        size_t x = 0;
        int mats = 0;
        double share = 0;
        for (int j = 0; j < ri.n; j++)
            if (ri.t[j].bit && (r[i].bits == RQ_REPACK_ALL || r[i].bits == ri.t[j].bit)) {
                x += ri.t[j].extra;
                mats += ri.t[j].mats;
                share += ri.t[j].share;
            }
        if (r[i].bits == RQ_REPACK_ALL) snprintf(what, sizeof(what), "--repack%s", nr > 1 ? " (all)" : "");
        else
            for (int j = 0; j < ri.n; j++)
                if (ri.t[j].bit == r[i].bits) snprintf(what, sizeof(what), "--repack=%s", ri.t[j].type);
        printf("  %-17s %3d matrices %5.1f%% +%.2f GiB ", what, mats, 100 * share, x / G);
        if (r[i].ok)
            printf("%6.2f GiB %6.1f ms %5.2fx   %6.1f ms %5.2fx\n", r[i].w, 1e3 * r[i].t1, c1 / r[i].t1, 1e3 * r[i].t4, c4 / r[i].t4);
        else
            printf("not loaded: %s\n", r[i].err);
    }
    for (int i = 0; i < ri.n; i++)
        if (!ri.t[i].bit)
            printf("  %-8s %4d matri%s %5.1f%% of the weights: always stored as codes (+%.2f GiB over the file, included)\n",
                   ri.t[i].type, ri.t[i].mats, ri.t[i].mats == 1 ? "x, " : "ces,", 100 * ri.t[i].share, ri.t[i].extra / G);
    double avail = rq_mem_available();
    if (avail >= 0) printf("  MemAvailable now (no model loaded): %.2f GiB\n", avail / G);
    printf("The gain depends on the machine and the threads: largest where the matmuls are compute-bound (fewer threads,\n"
           "verify passes, prefill), small where they are memory-bound. Timings on a busy machine vary by ~10%%.\n");
}

int main(int argc, char *argv[]) {
    if (argc >= 2 && !strcmp(argv[1], "serve")) return serve_main(argc - 1, argv + 1);
    // default parameters
    char *checkpoint_path = NULL;  // e.g. out/model.bin
    float temperature = 1.0f;   // 0 = greedy deterministic. 1.0 = original. don't set higher
    float topp = 0.9f;          // top-p in nucleus sampling. 1.0 = off. 0.9 works well, but slower
    int top_k = 0;              // top-k: 0 = off
    int samp_given = 0;         // RQ_SAMPLING_* of -t / -p / -K given (else the model's values, if any)
    char *prompt = NULL;        // prompt string
    unsigned long long rng_seed = 0; // seed rng with time by default
    char *mode = "chat";        // generate|chat
    char *system_prompt = NULL; // the (optional) system prompt to use in chat mode
    int enable_thinking = 0;    // 1 enables thinking
    int thinking_given = 0;     // -r given (Thinking-2507: a note for -r 0; Qwen3.8: on unless -r 0)
    int effort = RQ_THINK_ON;   // -e: the reasoning effort with thinking (Qwen3.8), RQ_THINK_*
    int effort_given = 0;
    int ctx_length = 0;         // context length
    char *out_path = NULL;      // output file for -m logits
    int prefill_chunk = RQ_BATCH_DEFAULT; // -b: rows per batched prefill chunk (0 / 1: token by token)
    int kv_type = RQ_KV_DEFAULT;
    double mem = 0;             // --mem: GiB, < 0 no check, 0 MemAvailable
    int mem_given = 0, page_cache = 0;
    char *draft_path = NULL;    // -D: the draft model (speculative decoding)
    int spec_k = -1;            // -G: guesses per pass (-1: SPEC_K_DEFAULT)
    float spec_tau = 0;         // --tau
    int lookup = 0, lookup_min = 0; // --lookup, --lookup-min (0: RQ_LOOKUP_MIN_DEFAULT)
    int spec_auto = 0;          // --spec auto (G7: the cost model's choice per pass)
    int spec_sample = 0;        // --spec-sample: exact Leviathan speculative sampling when temperature > 0
    int mtp_vocab = -1;         // --mtp-vocab (-D mtp: RqMtpOpts.vocab; 0 all; -1: RQ_MTP_VOCAB_DEFAULT)
    int repack = 0, repack_info = 0; // --repack[=LIST] / --no-repack (-1): RqModelOpts.repack; --repack-info
    const char *repack_cache = NULL; // --repack-cache <dir>: disk-backed mmap repack cache
    int act256 = 0;             // --act256 / --no-act256: RqModelOpts.act256 (0: the file's choice)
    int fast_act = 0;           // --fast-act: RqModelOpts.fast_act (opt-in 6-bit AVX2 prefill activation quant)
    int moe_k = 0, moe_min_k = 0; // --moe-k / --moe-min-k
    float moe_mass = 0.0f;      // --moe-mass <0..1>
    int load_only = 0;          // --load-only: validate the model and tensor headers, then exit
    const char *ids_arg = NULL; // --ids: -m logits' prompt as comma-separated token ids (test fixtures with a fake tokenizer)
    const char *loop_adapter = NULL; // --loop-adapter: optional Looped-Qwen3.8-Flash-Next safetensors overlay
    int loop_passes = 0;             // --loop-passes: T (0 = default 2 when --loop-adapter is given)

    // poor man's C argparse so we can override the defaults above from the command line
    if (argc >= 2) { checkpoint_path = argv[1]; } else { error_usage(); }
    for (int i = 2; i < argc; i+=2) {
        // the flags without a value (i - 1: the loop's step is 2)
        if (!strcmp(argv[i], "--act256")) { act256 = 1; i--; continue; }
        if (!strcmp(argv[i], "--no-act256")) { act256 = -1; i--; continue; }
        if (!strcmp(argv[i], "--fast-act")) { fast_act = 1; i--; continue; }
        if (!strcmp(argv[i], "--spec-sample")) { spec_sample = 1; i--; continue; }
        if (!strcmp(argv[i], "--load-only")) { load_only = 1; i--; continue; }
        if (!strcmp(argv[i], "--ids")) {
            if (i + 1 >= argc) error_usage();
            ids_arg = argv[i + 1];
            continue;
        }
        if (!strcmp(argv[i], "--loop-adapter")) {
            if (i + 1 >= argc) error_usage();
            loop_adapter = argv[i + 1];
            continue;
        }
        if (!strcmp(argv[i], "--loop-passes")) {
            if (i + 1 >= argc) error_usage();
            loop_passes = atoi(argv[i + 1]);
            continue;
        }
        if (!strcmp(argv[i], "--repack-cache")) {
            if (i + 1 >= argc) error_usage();
            repack_cache = argv[i + 1];
            continue;
        }
        if (!strcmp(argv[i], "--moe-k")) {
            if (i + 1 >= argc) error_usage();
            moe_k = atoi(argv[i + 1]);
            continue;
        }
        if (!strcmp(argv[i], "--moe-mass")) {
            if (i + 1 >= argc) error_usage();
            moe_mass = (float)atof(argv[i + 1]);
            continue;
        }
        if (!strcmp(argv[i], "--moe-min-k")) {
            if (i + 1 >= argc) error_usage();
            moe_min_k = atoi(argv[i + 1]);
            continue;
        }
        if (!strcmp(argv[i], "--repack") || !strcmp(argv[i], "--no-repack") || !strcmp(argv[i], "--repack-info") ||
            !strncmp(argv[i], "--repack=", 9)) {
            if (argv[i][2] == 'n') repack = -1;
            else if (argv[i][8] == '-') repack_info = 1;
            else if (argv[i][8] == '=' && (repack = rq_repack_parse(argv[i] + 9)) < 0) error_usage();
            else if (!argv[i][8]) repack = RQ_REPACK_ALL;
            i--;
            continue;
        }
        // do some basic validation
        if (i + 1 >= argc) { error_usage(); } // must have arg after flag
        if (argv[i][0] != '-') { error_usage(); } // must start with dash
        if (!strcmp(argv[i], "--mem")) {
            char *end;
            mem = strtod(argv[i + 1], &end);
            if (!strcmp(argv[i + 1], "force") || !strcmp(argv[i + 1], "off")) mem = -1;
            else if (end == argv[i + 1] || *end || !(mem >= 0)) error_usage();
            else if (mem == 0) mem = -1;
            mem_given = 1;
            continue;
        }
        if (!strcmp(argv[i], "--page-cache")) {
            const char *v = argv[i + 1];
            page_cache = !strcmp(v, "drop") ? 1 : !strcmp(v, "keep") ? -1 : !strcmp(v, "auto") ? 0 : 2;
            if (page_cache == 2) error_usage();
            continue;
        }
        if (!strcmp(argv[i], "--lookup") || !strcmp(argv[i], "--lookup-min")) {
            char *end;
            long v = strtol(argv[i + 1], &end, 10);
            int mn = argv[i][8] == '-';
            if (end == argv[i + 1] || *end || v < (mn ? 2 : 0) || v > (mn ? RQ_LOOKUP_LMAX : RQ_SPEC_K_MAX)) error_usage();
            *(mn ? &lookup_min : &lookup) = (int)v;
            continue;
        }
        if (!strcmp(argv[i], "--mtp-vocab")) {
            char *end;
            long v = strtol(argv[i + 1], &end, 10);
            if (end == argv[i + 1] || *end || v < 0 || v > 1 << 24) error_usage();
            mtp_vocab = (int)v;
            continue;
        }
        if (!strcmp(argv[i], "--spec")) {
            if (!strcmp(argv[i + 1], "auto")) spec_auto = 1;
            else if (!strcmp(argv[i + 1], "fixed")) spec_auto = 0;
            else error_usage();
            continue;
        }
        if (!strcmp(argv[i], "--tau")) {
            char *end;
            spec_tau = strtof(argv[i + 1], &end);
            if (end == argv[i + 1] || *end || !(spec_tau >= 0 && spec_tau <= 1)) error_usage();
            continue;
        }
        if (strlen(argv[i]) != 2) { error_usage(); } // must be -x (one dash, one letter)
        // read in the args
        if (argv[i][1] == 't') { temperature = atof(argv[i + 1]); samp_given |= RQ_SAMPLING_TEMP; }
        else if (argv[i][1] == 'p') { topp = atof(argv[i + 1]); samp_given |= RQ_SAMPLING_TOPP; }
        else if (argv[i][1] == 'K') { top_k = atoi(argv[i + 1]); samp_given |= RQ_SAMPLING_TOPK; }
        else if (argv[i][1] == 's') { rng_seed = atoi(argv[i + 1]); }
        else if (argv[i][1] == 'c') { ctx_length = atoi(argv[i + 1]); }
        else if (argv[i][1] == 'i') { prompt = argv[i + 1]; }
        else if (argv[i][1] == 'm') { mode = argv[i + 1]; }
        else if (argv[i][1] == 'y') { system_prompt = argv[i + 1]; }
        else if (argv[i][1] == 'r') { enable_thinking = atoi(argv[i + 1]); thinking_given = 1; }
        else if (argv[i][1] == 'e') {
            effort = rq_chat_effort(argv[i + 1]);
            if (effort < 0) error_usage();
            effort_given = 1;
        }
        else if (argv[i][1] == 'n') { max_new_tokens = atoi(argv[i + 1]); }
        else if (argv[i][1] == 'o') { out_path = argv[i + 1]; }
        else if (argv[i][1] == 'b') { prefill_chunk = atoi(argv[i + 1]); }
        else if (argv[i][1] == 'D') { draft_path = argv[i + 1]; }
        else if (argv[i][1] == 'G') {
            char *end;
            long k = strtol(argv[i + 1], &end, 10);
            if (end == argv[i + 1] || *end || k < 0 || k > RQ_SPEC_K_MAX) error_usage();
            spec_k = (int)k;
        }
        else if (argv[i][1] == 'k') {
            kv_type = rq_kv_parse(argv[i + 1]);
            if (kv_type < 0) error_usage();
        }
        else { error_usage(); }
    }

    // parameter validation/overrides
    if (rng_seed <= 0) rng_seed = (unsigned int)time(NULL);
    if (temperature < 0) temperature = 0;
    if (topp < 0 || 1.0 < topp) topp = 0.9;
    if (top_k < 0) top_k = 0;
    // --ids replaces a prompt for -m logits only (the fixtures whose tokenizer is synthetic); tokenize and render
    // take their text from -i / -r, so --ids without one is a usage error, never a NULL prompt
    if (ids_arg && strcmp(mode, "logits") != 0) die("--ids: only -m logits takes token ids in place of a prompt (-i)");
    if ((strcmp(mode, "tokenize") == 0 || strcmp(mode, "logits") == 0 || strcmp(mode, "render") == 0) && !prompt && !ids_arg)
        error_usage();
    if ((strcmp(mode, "logits") == 0 || strcmp(mode, "dequant") == 0) && (!out_path || (!prompt && !ids_arg))) { error_usage(); }
    if (prefill_chunk < 0) prefill_chunk = 0;
    if (prefill_chunk > RQ_BATCH_MAX) prefill_chunk = RQ_BATCH_MAX;
    if (ctx_length < 0) die("-c: the context size must be >= 0");
    if (spec_k > 0 && !draft_path) die("-G: speculative decoding needs a draft model (-D)");
    if (spec_k < 0) spec_k = SPEC_K_DEFAULT;
    enable_thinking = enable_thinking != 0 ? effort : 0; // (from here: 0 or the effort, RQ_THINK_*)

    char err[512];
    if (strcmp(mode, "tokenize") == 0 || strcmp(mode, "render") == 0) {
        // only the header and the tokenizer (GGUF: the metadata, the tensor data stays unread), on one
        // thread (one light process: the tests run many in parallel)
        rq_threads_init(1);
        double t0 = rq_now();
        RqModelOpts o = { 0, 1, 0 };
        RqModel *m = rq_model_load(checkpoint_path, &o, err, sizeof(err));
        if (!m) die(err);
        RqModelInfo mi;
        rq_model_info(m, &mi);
        (void)mi; // (-m render supports Inkling-2 via ink_chat_render too)
        enable_thinking = thinking_default(m, enable_thinking, thinking_given, effort, effort_given, 0);
        // (-m render: the library's rendering for -r as given, e.g. Thinking-2507 with thinking off as gwenedeg serve
        // renders a constrained request; the chat forces the variant's mode: thinking_for)
        if (rq_chat_check(m, enable_thinking, err, sizeof(err)) == RQ_ERR_LOAD) {
            fprintf(stderr, "Couldn't load prompt template %s\n", err);
            exit(EXIT_FAILURE);
        }
        if (strcmp(mode, "render") == 0)
            render_chat(m, prompt, enable_thinking);
        else
            tokenize(m, prompt, rq_now() - t0);
        rq_model_free(m);
        return 0;
    }

    // threads: OMP_NUM_THREADS, else the default (rq_threads_init)
    const char *warn = rq_threads_init(0);
    if (warn) fprintf(stderr, "%s\n", warn);

    // the model (weights, tokenizer, templates); -m dequant: the weights only
    int dequant = strcmp(mode, "dequant") == 0;
    if (repack == 0 && repack_cache) repack = RQ_REPACK_ALL;
    RqModelOpts o = { ctx_length, 0, dequant, mem, rq_kv_bits(kv_type), page_cache, 0, repack };
    o.act256 = act256;
    o.fast_act = fast_act;
    o.load_only = load_only;
    o.loop_adapter = loop_adapter;
    o.loop_passes = loop_passes;
    o.repack_cache = repack_cache;
    o.moe_k = moe_k;
    o.moe_mass = moe_mass;
    o.moe_min_k = moe_min_k;
    if (repack_info) { // (the model loaded and timed with each choice in turn)
        repack_report(checkpoint_path, o);
        return 0;
    }
    RqModel *m = rq_model_load(checkpoint_path, &o, err, sizeof(err));
    if (!m) die(err);
    RqModelInfo info;
    rq_model_info(m, &info);
    if (info.warning) fprintf(stderr, "warning: %s\n", info.warning);
    if (repack > 0) rq_repack_note(m);
    if (mem_given) print_memory(m, info.seq_len);
    if (load_only) {
        printf("load ok: %s\n", checkpoint_path);
        rq_model_free(m);
        return 0;
    }
    if (dequant) {
        dump_dequant(m, prompt, out_path);
        rq_model_free(m);
        return 0;
    }
    enable_thinking = thinking_default(m, enable_thinking, thinking_given, effort, effort_given, strcmp(mode, "chat") == 0);
    if (strcmp(mode, "chat") == 0)
        enable_thinking = thinking_for(m, enable_thinking, thinking_given);
    if (rq_chat_check(m, enable_thinking, err, sizeof(err)) == RQ_ERR_LOAD) {
        fprintf(stderr, "Couldn't load prompt template %s\n", err);
        exit(EXIT_FAILURE);
    }
    // -D (generate, chat; -G 0: plain decoding, not loaded)
    if (draft_path && spec_k > 0 && (strcmp(mode, "generate") == 0 || strcmp(mode, "chat") == 0)) {
        load_draft(draft_path, m, checkpoint_path, &o, kv_type, prefill_chunk, mtp_vocab, mem_given);
        draft.o.k = spec_k;
        draft.o.tau = spec_tau;
    }
    if (lookup > 0 && (strcmp(mode, "generate") == 0 || strcmp(mode, "chat") == 0)) {
        draft.o.lookup = lookup;
        draft.o.lookup_min = lookup_min;
    }
    draft.o.stochastic = spec_sample;

    // the sequence (KV cache of -c positions) and the compute context (batched buffers for -b rows)
    int e;
    RqSeq *seq = rq_seq_new(m, 0, kv_type, &e);
    if (!seq && e == RQ_ERR_ARG) {
        fprintf(stderr, "unsupported model shape (heads %d / %d, head_dim %d, dim %d, hidden %d, GS %d)\n", info.n_heads,
                info.n_kv_heads, info.head_dim, info.dim, info.hidden_dim, info.group_size);
        exit(EXIT_FAILURE);
    }
    if (!seq) die("malloc failed!");
    RqCtx *ctx = rq_ctx_new(m, prefill_chunk, 0, &e);
    if (!ctx) die("malloc failed!");
    if (spec_auto && SPECULATIVE) { // (--spec auto: both models' costs, on their empty sequences; emptied again)
        double t0 = rq_now();
        int L = rq_seq_capacity(seq) - 32 < 8192 ? rq_seq_capacity(seq) - 32 : 8192, r1 = RQ_ERR_ARG, r2 = RQ_OK;
        RqCtx *cc = rq_ctx_max_batch(ctx) >= 16 ? ctx : rq_ctx_new(m, 16, 0, &e), *dcc = NULL;
        if (cc) r1 = rq_pass_cost_measure(cc, seq, L, 5, &draft.tc);
        if (r1 == RQ_OK && draft.m && (dcc = rq_ctx_max_batch(draft.c) >= 16 ? draft.c : rq_ctx_new(draft.m, 16, 0, &e)))
            r2 = rq_pass_cost_measure(dcc, draft.s, L < rq_seq_capacity(draft.s) - 32 ? L : rq_seq_capacity(draft.s) - 32, 5, &draft.dc);
        if (cc && cc != ctx) rq_ctx_free(cc);
        if (dcc && dcc != draft.c) rq_ctx_free(dcc);
        if (r1 != RQ_OK || (draft.m && (!dcc || r2 != RQ_OK))) {
            rq_pass_cost_default(m, &draft.tc);
            if (draft.m) rq_pass_cost_default(draft.m, &draft.dc);
        }
        draft.o.cost = &draft.tc;
        draft.o.dcost = draft.m ? &draft.dc : NULL;
        fprintf(stderr, "[timing] spec-auto costs: target %.2f ms + %.3f / %.3f us x position (%s)%s", draft.tc.t_w * 1e3,
                draft.tc.att * 1e6, draft.tc.att_x * 1e6, draft.tc.calibrated ? "measured" : "estimated", draft.m ? "" : "\n");
        if (draft.m) fprintf(stderr, ", draft %.2f ms + %.3f us (%.1f s)\n", draft.dc.t_w * 1e3, draft.dc.att * 1e6, rq_now() - t0);
    }
    rq_seq_seed(seq, rng_seed);
    RqSampling cfg = { temperature, topp, NULL, top_k }, mcfg = cfg;
    int ms = rq_model_sampling(m, &mcfg) & ~samp_given; // (the file's values for the options not given; silent)
    if (ms & RQ_SAMPLING_TEMP) cfg.temperature = mcfg.temperature;
    if (ms & RQ_SAMPLING_TOPP) cfg.topp = mcfg.topp;
    if (ms & RQ_SAMPLING_TOPK) cfg.top_k = mcfg.top_k;

    if (!prompt)
        printf("hidden_size=%d, intermediate_size=%d, num_hidden_layers=%d, num_attention_heads=%d, num_kv_heads=%d, head_dim=%d, ctx_length=%d, vocab_size=%d, shared_classifier=%d, quantization_block_size=%d\n", info.dim, info.hidden_dim, info.n_layers, info.n_heads, info.n_kv_heads, info.head_dim, info.seq_len, info.vocab_size, info.shared_classifier, info.group_size);

    // run!
    if (strcmp(mode, "generate") == 0) {
        generate(m, ctx, seq, &cfg, prompt);
    } else if (strcmp(mode, "chat") == 0) {
        chat(m, ctx, seq, &cfg, prompt, system_prompt, enable_thinking);
    } else if (strcmp(mode, "logits") == 0) {
        dump_logits(m, ctx, seq, prompt, out_path, ids_arg);
    } else {
        fprintf(stderr, "Unknown mode: %s\n", mode);
        error_usage();
    }

    // -DGWENEDEG_PROFILE builds: time per batched-prefill phase
    const char *pn[16];
    double pt[16], pf_total = 0;
    int np = rq_ctx_profile(ctx, pn, pt, 16);
    for (int i = 0; i < np; i++) pf_total += pt[i];
    if (np) fprintf(stderr, "[profile] forward_batch total %.3f s\n", pf_total);
    for (int i = 0; i < np; i++)
        fprintf(stderr, "[profile]   %-18s %8.3f s  %5.1f%%\n", pn[i], pt[i], 100 * pt[i] / (pf_total > 0 ? pf_total : 1));

    // memory and file handles cleanup (the draft first: an MTP view shares the model's mapping, tokenizer and classifier)
    if (draft.m) {
        rq_ctx_free(draft.c);
        rq_seq_free(draft.s);
        rq_model_free(draft.m);
    }
    rq_ctx_free(ctx);
    rq_seq_free(seq);
    rq_model_free(m);
    return 0;
}
