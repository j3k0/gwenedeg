/* Unit tests for Mistral 5 / NemoChonk chat template rendering and reply parsing (src/chat_m5.c).
 * Usage: m5_chat_test [optional_synth_m5.gguf]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/gwenedeg.h"
#include "../src/json.h"
#include "../src/serve.h"

static int fails = 0;

static void check_render(const char *name, const char *req_json, const char *want) {
    char err[256] = { 0 };
    JsDoc *doc = json_parse(req_json, strlen(req_json), err, sizeof(err));
    if (!doc) {
        fprintf(stderr, "FAIL [%s]: json_parse: %s\n", name, err);
        fails++;
        return;
    }
    JBuf out = { 0 };
    int rc = m5_chat_render(json_root(doc), &out, err, sizeof(err));
    if (want == NULL) {
        if (rc == 0) {
            fprintf(stderr, "FAIL [%s]: expected error, got: %s\n", name, out.p ? out.p : "");
            fails++;
        }
    } else {
        if (rc != 0) {
            fprintf(stderr, "FAIL [%s]: unexpected error: %s\n", name, err);
            fails++;
        } else if (!out.p || strcmp(out.p, want) != 0) {
            fprintf(stderr, "FAIL [%s]:\n  want: %s\n  got : %s\n", name, want, out.p ? out.p : "(null)");
            fails++;
        }
    }
    jb_free(&out);
    json_free(doc);
}

static void test_parse(const char *gguf_path) {
    char err[256] = { 0 };
    RqModelOpts opts = { .tokenizer_only = 1 };
    RqModel *m = rq_model_load(gguf_path, &opts, err, sizeof(err));
    if (!m) {
        fprintf(stderr, "FAIL [parse load]: %s\n", err);
        fails++;
        return;
    }
    const char *reply = "[THINK]let me check[/THINK]Sure![TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\"}[TOOL_CALLS]get_time[ARGS]{\"tz\":\"CET\"}";
    RqTokens t = { 0 };
    if (rq_tokenize(m, reply, (long)strlen(reply), &t) != RQ_OK) {
        fprintf(stderr, "FAIL [parse tokenize]\n");
        fails++;
        rq_model_free(m);
        return;
    }
    JBuf reas = { 0 }, cont = { 0 };
    StrList calls = { 0 };
    int rc = m5_reply_parse(m, t.v, t.n, 42ULL, &reas, &cont, &calls);
    if (rc != RQ_OK) {
        fprintf(stderr, "FAIL [m5_reply_parse]: rc=%d\n", rc);
        fails++;
    } else {
        if (!reas.p || strcmp(reas.p, "let me check") != 0) {
            fprintf(stderr, "FAIL [parse reasoning]: got '%s'\n", reas.p ? reas.p : "");
            fails++;
        }
        if (!cont.p || strcmp(cont.p, "Sure!") != 0) {
            fprintf(stderr, "FAIL [parse content]: got '%s'\n", cont.p ? cont.p : "");
            fails++;
        }
        if (calls.n != 2 ||
            !strstr(calls.v[0], "\"name\":\"get_weather\"") || !strstr(calls.v[0], "\\\"city\\\":\\\"Paris\\\"") ||
            !strstr(calls.v[1], "\"name\":\"get_time\"") || !strstr(calls.v[1], "\\\"tz\\\":\\\"CET\\\"")) {
            fprintf(stderr, "FAIL [parse calls]: n=%d c0=%s c1=%s\n", calls.n,
                    calls.n > 0 ? calls.v[0] : "", calls.n > 1 ? calls.v[1] : "");
            fails++;
        }
    }
    jb_free(&reas);
    jb_free(&cont);
    strlist_free(&calls);
    rq_tokens_free(&t);
    rq_model_free(m);
}

int main(int argc, char **argv) {
    check_render(
        "basic",
        "{\"messages\":[{\"role\":\"system\",\"content\":\"Be concise.\"},{\"role\":\"user\",\"content\":\"Hi\"}]}",
        "<s>[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hi[/INST]"
    );

    check_render(
        "effort_low_and_schema",
        "{\"reasoning_effort\":\"low\",\"json_schema\":{\"type\":\"object\"},\"messages\":[{\"role\":\"user\",\"content\":\"Go\"}]}",
        "<s>[MODEL_SETTINGS]{\"json_schema\": {\"type\": \"object\"}, \"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Go[/INST]"
    );

    check_render(
        "effort_max",
        "{\"reasoning_effort\":\"max\",\"messages\":[{\"role\":\"user\",\"content\":\"Go\"}]}",
        "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS][INST]Go[/INST]"
    );
    if (rq_chat_effort("max") != RQ_THINK_MAX || strcmp(rq_chat_effort_name(RQ_THINK_MAX), "max") != 0) {
        fprintf(stderr, "FAIL [effort_max CLI mapping]\n");
        fails++;
    }

    check_render(
        "bad_effort",
        "{\"reasoning_effort\":\"medium\",\"messages\":[{\"role\":\"user\",\"content\":\"Go\"}]}",
        NULL
    );

    check_render(
        "tools_and_reordered_results",
        "{\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f1\",\"description\":\"d1\",\"parameters\":{\"type\":\"object\"}}}],"
        "\"messages\":["
        "{\"role\":\"user\",\"content\":\"Call both\"},"
        "{\"role\":\"assistant\",\"reasoning_content\":\"think\",\"content\":\"ok\","
        "\"tool_calls\":[{\"id\":\"a\",\"function\":{\"name\":\"f1\",\"arguments\":\"{\\\"x\\\":1}\"}},"
        "{\"id\":\"b\",\"function\":{\"name\":\"f2\",\"arguments\":{\"y\":2}}}]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"b\",\"content\":\"resB\"},"
        "{\"role\":\"tool\",\"tool_call_id\":\"a\",\"content\":\"resA\"},"
        "{\"role\":\"user\",\"content\":\"Next\"}"
        "]}",
        "<s>[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"f1\", \"description\": \"d1\", \"parameters\": {\"type\": \"object\"}}}][/AVAILABLE_TOOLS]"
        "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
        "[INST]Call both[/INST]"
        "[THINK]think[/THINK]ok[TOOL_CALLS]f1[ARGS]{\"x\":1}[TOOL_CALLS]f2[ARGS]{\"y\": 2}</s>"
        "[TOOL_RESULTS]resA[/TOOL_RESULTS][TOOL_RESULTS]resB[/TOOL_RESULTS]"
        "[INST]Next[/INST]"
    );

    check_render(
        "prefix_assistant",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"},{\"role\":\"assistant\",\"content\":\"Pref\",\"prefix\":true}]}",
        "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hi[/INST]Pref"
    );

    if (argc > 1) test_parse(argv[1]);

    if (fails) {
        fprintf(stderr, "m5_chat_test: %d FAIL(s)\n", fails);
        return 1;
    }
    printf("m5_chat_test: ALL PASS%s\n", argc > 1 ? " (render + reply_parse)" : " (render)");
    return 0;
}
