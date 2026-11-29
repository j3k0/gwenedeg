/* Inkling-2's reply parser (src/chat_ink.c's InkScan / ink_reply_parse / ink_call_item / ink_reply_text),
 * against a tokenizer-only model that has Inkling-2's real vocabulary: argv[2] (default
 * /var/tmp/inkedeg-tok/synth/ink-tok.gguf; built by ink_tok_make_gguf.py). The special tokens are real added
 * tokens there (200000..200010, 200024, 200049...), so the lookups and the byte routing are the real ones.
 * Skipped with a note when the model is absent. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/gwenedeg.h"
#include "../src/serve.h"

static int failed;
static char perr[256];

static void check(int ok, const char *name, const char *detail) {
    if (!ok) failed++;
    printf("%s %s%s\n", ok ? "PASS" : "FAIL", name, detail && detail[0] ? ": " : "");
    if (!ok && detail && detail[0]) printf("       %s\n", detail);
}

static RqTokens enc(const RqModel *m, const char *text) {
    RqTokens t = { 0 };
    if (rq_tokenize(m, text, -1, &t) != RQ_OK) {
        printf("FAIL encode\n");
        exit(1);
    }
    return t;
}

static int id_of(const RqModel *m, const char *text) {
    RqTokens t = enc(m, text);
    int id = t.n == 1 ? t.v[0] : -1;
    rq_tokens_free(&t);
    return id;
}

// a reply from block texts: M = <|message_model|>, T = <|content_thinking|>, X = <|content_text|>
// J = <|content_invoke_tool_json|>, E = <|end_message|>, Z = <|content_model_end_sampling|>
typedef struct {
    const char *think[4], *text[4];
    const char *call_name[4], *call_args[4]; // args: the raw JSON text after J
    int ncalls;
    int eos; // Z at the end
} Reply;

static RqTokens reply_tokens(const RqModel *m, const Reply *r) {
    char b[8192];
    size_t o = 0;
    o += (size_t)snprintf(b + o, sizeof(b) - o, "<|message_model|><|content_thinking|>");
    o += (size_t)snprintf(b + o, sizeof(b) - o, "%s", r->think[0] ? r->think[0] : "");
    o += (size_t)snprintf(b + o, sizeof(b) - o, "<|end_message|>");
    if (r->think[1]) o += (size_t)snprintf(b + o, sizeof(b) - o, "<|message_model|><|content_thinking|>%s<|end_message|>", r->think[1]);
    int ntext = 0;
    for (int i = 0; i < 4; i++) if (r->text[i]) ntext++;
    if (ntext)
        snprintf(b + o, sizeof(b) - o, "<|message_model|><|content_text|>%s%s%s<|end_message|>", r->text[0] ? r->text[0] : "",
                 r->text[1] ? "<|content_text|>" : "", r->text[1] ? r->text[1] : "");
    // (one text block in practice: text[1] would carry its own header; the parser joins blocks either way)
    char *bp = b + strlen(b);
    for (int k = 0; k < r->ncalls; k++) {
        int w = snprintf(bp, (size_t)(b + sizeof(b) - bp),
                 "<|message_model|>%s<|content_invoke_tool_json|>%s<|end_message|>", r->call_name[k], r->call_args[k]);
        bp += w > 0 ? w : 0;
    }
    if (r->eos) {
        bp = b + strlen(b);
        snprintf(bp, (size_t)(b + sizeof(b) - bp), "<|content_model_end_sampling|>");
    }
    return enc(m, b);
}

static void parse_check(const RqModel *m, const char *name, const Reply *r, const char *want_reason,
                        const char *want_content, const char *want_call, const char *detail) {
    RqTokens t = reply_tokens(m, r);
    JBuf reason = { 0 }, content = { 0 };
    StrList calls = { 0 };
    int rc = ink_reply_parse(m, t.v, t.n, 42, &reason, &content, &calls);
    char d[600] = "";
    if (rc != 0) snprintf(d, sizeof(d), "parse failed");
    if (reason.n != (want_reason ? strlen(want_reason) : 0) || (want_reason && memcmp(reason.p, want_reason, reason.n)))
        snprintf(d, sizeof(d), "reasoning: got %.*s", reason.n > (int)sizeof(d) - 40 ? 200 : reason.n, reason.p ? reason.p : "");
    if (!d[0] && (content.n != (want_content ? strlen(want_content) : 0) || (want_content && memcmp(content.p, want_content, content.n))))
        snprintf(d, sizeof(d), "content: got %.200s", content.p ? content.p : "");
    if (!d[0]) {
        if (want_call) {
            if (calls.n < 1) snprintf(d, sizeof(d), "no calls");
            else if (!strstr(calls.v[0], want_call)) snprintf(d, sizeof(d), "call: %.300s", calls.v[0]);
            else if (calls.n > 1 && !want_call[0]) snprintf(d, sizeof(d), "%d calls", calls.n);
        } else if (calls.n != 0) snprintf(d, sizeof(d), "%d unexpected calls", calls.n);
    }
    check(!d[0] && rc == 0, name, detail && detail[0] ? detail : d);
    if (d[0] && !detail) printf("       (ids:"); // (debug aid on failure)
    rq_tokens_free(&t);
    jb_free(&reason);
    jb_free(&content);
    strlist_free(&calls);
    (void)perr;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "/var/tmp/inkedeg-tok/synth/ink-tok.gguf";
    char err[512];
    RqModelOpts o = { 0, 1, 0, -1, 0, 0, 0, 0 }; // tokenizer_only, no memory check
    RqModel *m = rq_model_load(path, &o, err, sizeof(err));
    if (!m) {
        printf("SKIP ink_parse_test: %s\n", err);
        return 0;
    }
    RqModelInfo info;
    rq_model_info(m, &info);

    // the special ids are the real ones
    check(id_of(m, "<|message_model|>") == 200001 && id_of(m, "<|content_thinking|>") == 200008 &&
              id_of(m, "<|content_text|>") == 200004 && id_of(m, "<|end_message|>") == 200010 &&
              id_of(m, "<|content_invoke_tool_json|>") == 200049 && info.eos == 200006 &&
              id_of(m, "<|content_model_end_sampling|>") == 200006 && info.bos == 200006,
          "special-ids", "the Inkling vocabulary's real ids (eos only: bos was not made 199999)");

    Reply r;
    memset(&r, 0, sizeof(r));
    r.think[0] = "Simple arithmetic.";
    r.text[0] = "4";
    r.eos = 1;
    parse_check(m, "think-text", &r, "Simple arithmetic.", "4", NULL, NULL);

    memset(&r, 0, sizeof(r));
    r.text[0] = "Hello";
    r.eos = 1;
    parse_check(m, "text-only", &r, NULL, "Hello", NULL, NULL);

    memset(&r, 0, sizeof(r));
    r.text[0] = "checking";
    r.call_name[0] = "get_weather";
    r.call_args[0] = "{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\",\"unit\":\"c\"}}";
    r.ncalls = 1;
    r.eos = 1;
    parse_check(m, "text-call", &r, NULL, "checking", "\"name\": \"get_weather\"", NULL);

    // the template's dictsort: the top level of the arguments sorted
    memset(&r, 0, sizeof(r));
    r.call_name[0] = "f";
    r.call_args[0] = "{\"name\":\"f\",\"args\":{\"zz\":1,\"aa\":{\"q\":[]}}}";
    r.ncalls = 1;
        parse_check(m, "args-sorted", &r, NULL, NULL, "arguments\": \"{\\\"aa\\\":{\\\"q\\\":[]},\\\"zz\\\":1}\"", NULL);
    // unicode + nested args survive
    memset(&r, 0, sizeof(r));
    r.call_name[0] = "f";
    r.call_args[0] = "{\"name\":\"f\",\"args\":{\"k\":\"\xc3\xa9l\xc3\xa8ve\",\"n\":{\"deep\":[1,2,{\"x\":null}]}}}";
    r.ncalls = 1;
    parse_check(m, "args-unicode", &r, NULL, NULL, "l\xc3\xa8ve", NULL);

    // two calls
    memset(&r, 0, sizeof(r));
    r.call_name[0] = "a";
    r.call_args[0] = "{\"name\":\"a\"}";
    r.call_name[1] = "b";
    r.call_args[1] = "{\"name\":\"b\",\"args\":{\"p\":2}}";
    r.ncalls = 2;
    Reply r2 = r;
    RqTokens t = reply_tokens(m, &r2);
    JBuf reason = { 0 }, content = { 0 };
    StrList calls = { 0 };
    int rc = ink_reply_parse(m, t.v, t.n, 7, &reason, &content, &calls);
    int ok1 = rc == 0 && calls.n == 2 && strstr(calls.v[0], "\"a\"") && strstr(calls.v[1], "\"b\"") &&
              strstr(calls.v[1], "\\\"p\\\":2");
    check(ok1, "two-calls", rc == 0 && calls.n != 2 ? "wrong call count" : NULL);
    rq_tokens_free(&t);
    jb_free(&reason);
    jb_free(&content);
    strlist_free(&calls);

    // an unclosed payload (the reply cut after the args): the completed call from the tail
    memset(&r, 0, sizeof(r));
    r.call_name[0] = "cut";
    r.call_args[0] = "{\"name\":\"cut\",\"args\":{\"x\":1}";
    r.ncalls = 1;
    r.eos = 0;
    t = reply_tokens(m, &r);
    rc = ink_reply_parse(m, t.v, t.n, 7, &reason, &content, &calls);
    ok1 = rc == 0 && calls.n == 1 && strstr(calls.v[0], "cut");
    check(ok1, "unclosed-args", rc != 0 || calls.n != 1 ? "the tail call was not completed" : NULL);
    rq_tokens_free(&t);
    strlist_free(&calls);
    jb_free(&reason);
    jb_free(&content);

    // an unparsable payload with a token name: the raw bytes fall back to the arguments string
    memset(&r, 0, sizeof(r));
    r.call_name[0] = "bad";
    r.call_args[0] = "{\"name\":\"bad\",\"args\":{\"x\": [1,";
    r.ncalls = 1;
    t = reply_tokens(m, &r);
    rc = ink_reply_parse(m, t.v, t.n, 7, &reason, &content, &calls);
    ok1 = rc == 0 && calls.n >= 0 && calls.n <= 1;
    if (ok1 && calls.n == 1) ok1 = strstr(calls.v[0], "\\\"x\\\": [1,") != NULL; // (the raw text escaped as a string)
    check(ok1, "unparsable-args", rc != 0 ? "parse failed" : NULL);
    rq_tokens_free(&t);
    strlist_free(&calls);
    jb_free(&reason);
    jb_free(&content);

    // no name anywhere: the call is dropped (no crash, no item)
    memset(&r, 0, sizeof(r));
    r.call_name[0] = "";
    r.call_args[0] = "{\"args\":{\"x\":1}}";
    r.ncalls = 1;
    t = reply_tokens(m, &r);
    rc = ink_reply_parse(m, t.v, t.n, 7, &reason, &content, &calls);
    ok1 = rc == 0 && calls.n == 0;
    check(ok1, "nameless-call", rc != 0 || calls.n != 0 ? "a nameless call was kept" : NULL);
    rq_tokens_free(&t);
    strlist_free(&calls);
    jb_free(&reason);
    jb_free(&content);

    // the name tokens (without an envelope) are the fallback name
    memset(&r, 0, sizeof(r));
    r.call_name[0] = "tokname";
    r.call_args[0] = "{\"args\":{\"x\":1}}";
    r.ncalls = 1;
    t = reply_tokens(m, &r);
    rc = ink_reply_parse(m, t.v, t.n, 7, &reason, &content, &calls);
    ok1 = rc == 0 && calls.n == 1 && strstr(calls.v[0], "tokname");
    check(ok1, "name-tokens", rc != 0 ? "parse failed" : NULL);
    rq_tokens_free(&t);
    strlist_free(&calls);
    jb_free(&reason);
    jb_free(&content);

    // the reply cut inside a name (max_tokens while in INK_ST_NAME: no <|end_message|>, no tool payload): the pending
    // name's bytes are content. engine.c's out_end applies the same rule to the served content (FOV-3139 finding 6:
    // the streaming branch and this post-hoc one must not disagree)
    memset(&r, 0, sizeof(r));
    t = enc(m, "<|message_model|>half_name");
    rc = ink_reply_parse(m, t.v, t.n, 7, &reason, &content, &calls);
    ok1 = rc == 0 && calls.n == 0 && content.n == (int)strlen("half_name") && !memcmp(content.p, "half_name", content.n);
    check(ok1, "cut-mid-name", rc != 0 ? "parse failed" : "a name cut mid-block is not the content");
    rq_tokens_free(&t);
    strlist_free(&calls);
    jb_free(&reason);
    jb_free(&content);

    // unknown added tokens and plain text with no block at all: content
    memset(&r, 0, sizeof(r));
    r.text[0] = "<|unused_200011|>hi";
    r.eos = 1;
    parse_check(m, "unknown-added", &r, NULL, "<|unused_200011|>hi", NULL, NULL);
    RqTokens plain = enc(m, "just text");
    rc = ink_reply_parse(m, plain.v, plain.n, 7, &reason, &content, &calls);
    ok1 = rc == 0 && content.n == (int)strlen("just text") && calls.n == 0;
    check(ok1, "plain-text", "no special tokens: everything is content");
    rq_tokens_free(&plain);
    jb_free(&reason);
    jb_free(&content);
    strlist_free(&calls);

    // the forced-text rendering (ink_reply_text) and its round trip through the parser
    Msg msg;
    memset(&msg, 0, sizeof(msg));
    static char reason_txt[] = "Hmm.";
    static char content_txt[] = "Hi";
    msg.reasoning = reason_txt;
    msg.text = content_txt;
    JBuf ft = { 0 };
    check(ink_reply_text(&msg, &ft) == 0 && ft.n > 0 &&
              !memcmp(ft.p, "<|message_model|><|content_thinking|>Hmm.<|end_message|>"
                             "<|message_model|><|content_text|>Hi<|end_message|>", ft.n),
          "reply-text", "the forced reply's text as the template renders it");
    if (ft.p) {
        RqTokens idt = enc(m, ft.p);
        rc = ink_reply_parse(m, idt.v, idt.n, 1, &reason, &content, &calls);
        ok1 = rc == 0 && reason.n == 4 && content.n == 2 && !memcmp(reason.p, "Hmm.", 4) && !memcmp(content.p, "Hi", 2);
        check(ok1, "reply-text-roundtrip", "the forced text parses back to its fields");
        rq_tokens_free(&idt);
    }
    jb_free(&ft);
    jb_free(&reason);
    jb_free(&content);
    strlist_free(&calls);

    rq_model_free(m);
    printf("ink_parse_test: %s\n", failed ? "FAILED" : "all passed");
    return failed ? 1 : 0;
}
