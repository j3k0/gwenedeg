/* Inkling-2's chat template renderer (src/chat_ink.c) against tests/golden/inkling/chat_golden.json (jinja2 renderings of
 * chat_template.jinja: "kwargs" = {messages, tools, reasoning_effort}, "text"), plus the template's error cases. No model.
 * Usage: build/ink_chat_test GOLDEN.json. Prints PASS / FAIL lines, exit status 1 if any failed. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/serve.h"

static int n_pass, n_fail;

static void report(int ok, const char *name, const char *detail) {
    printf("%s %s%s%s\n", ok ? "PASS" : "FAIL", name, detail && detail[0] ? "  " : "", detail ? detail : "");
    if (ok) n_pass++;
    else n_fail++;
}

static void text_case(const char *name, const char *json, const char *want, size_t wantn) {
    // a rendering compared byte for byte with an expected text that may hold a NUL (a name is a JSON string)
    char e[256] = "", pe[128];
    JsDoc *d = json_parse(json, strlen(json), pe, sizeof(pe));
    JBuf b = { 0 };
    int r = d ? ink_chat_render(json_root(d), &b, e, sizeof(e)) : 0;
    int ok = d && r == 0 && b.n == wantn && !memcmp(b.p, want, wantn);
    report(ok, name, ok ? "" : r ? e : "the rendering differs from the expected bytes");
    jb_free(&b);
    json_free(d);
}

static void err_case(const char *name, const char *json, const char *want) {
    char e[256] = "", pe[128];
    JsDoc *d = json_parse(json, strlen(json), pe, sizeof(pe));
    JBuf b = { 0 };
    int r = d ? ink_chat_render(json_root(d), &b, e, sizeof(e)) : 0;
    report(d && r == -1 && !strcmp(e, want), name, e);
    jb_free(&b);
    json_free(d);
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 2; }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = malloc(n + 1);
    if (!buf || fread(buf, 1, n, f) != (size_t)n) return 2;
    fclose(f);
    char pe[200];
    JsDoc *d = json_parse(buf, n, pe, sizeof(pe));
    if (!d) { fprintf(stderr, "%s\n", pe); return 2; }
    const Js *all = json_root(d);
    for (int i = 0; i < all->n; i++) {
        const Js *c = all->v[i], *name = json_get(c, "name"), *text = json_get(c, "text");
        JBuf b = { 0 };
        char e[256] = "";
        int r = ink_chat_render(json_get(c, "kwargs"), &b, e, sizeof(e));
        int ok = r == 0 && text && b.n == (size_t)text->n && !memcmp(b.p, text->s, text->n);
        report(ok, name->s, ok ? "" : r ? e : b.p);
        jb_free(&b);
    }
    err_case("error: unknown effort", "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"reasoning_effort\":\"bogus\"}", "Unknown reasoning_effort: bogus");
    err_case("error: effort 1.0", "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"reasoning_effort\":1.0}", "reasoning_effort must be in [0.0, 0.99]");
    err_case("error: unknown role", "{\"messages\":[{\"role\":\"tool_x\",\"content\":\"a\"}]}", "Unknown message role: tool_x");
    err_case("error: string arguments", "{\"messages\":[{\"role\":\"assistant\",\"tool_calls\":[{\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}}]}]}",
             "tool call arguments must be a parsed object, not a JSON string; canonicalize upstream");
    // the engine has no image path (PLAN-INKLING: images out of scope): marker tokens with no image behind them would
    // be a silent lie, so images are refused like audio (FOV-3139 finding 7)
    err_case("error: image part", "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\","
             "\"image_url\":{\"url\":\"data:image/png;base64,AA\"}}]}]}",
             "Inkling 2 does not accept image input (a text-only engine)");
    err_case("error: audio part", "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"input_audio\","
             "\"input_audio\":{\"data\":\"AA\",\"format\":\"wav\"}}]}]}",
             "Inkling 2 does not accept audio input");
    // a name with a NUL byte (valid JSON: \u0000) stays whole in the header: the header is written by length, never as
    // a C string, so nothing past the NUL is lost (FOV-3139 finding 8)
    {
        static const char want[] =
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
            "<|message_user|><|content_text|>x<|end_message|>"
            "<|message_tool|>a\0b<|content_text|>r<|end_message|>";
        text_case("name: NUL byte (tool)",
                  "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"},"
                  "{\"role\":\"tool\",\"name\":\"a\\u0000b\",\"content\":\"r\"}]}", want, sizeof(want) - 1);
    }
    {
        static const char want[] =
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
            "<|message_user|><|content_text|>x<|end_message|>"
            "<|message_model|>a\0b<|content_text|>r<|end_message|><|content_model_end_sampling|>";
        text_case("name: NUL byte (assistant)",
                  "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"},"
                  "{\"role\":\"assistant\",\"name\":\"a\\u0000b\",\"content\":\"r\"}]}", want, sizeof(want) - 1);
    }
    json_free(d);
    free(buf);
    printf("ink_chat_test: %d passed, %d failed\n", n_pass, n_fail);
    return n_fail ? 1 : 0;
}
