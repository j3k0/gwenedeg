/* Inkling-2's chat template (chat_template.jinja of thinkingmachines/Inkling-2-Mini, rev c9d02830) rendered to text,
 * hand-written (no Jinja). The caller tokenizes the text with rq_tokenize (the special tokens are added tokens).
 *   - The prompt does NOT end with a generation prompt: it ends with the last message's <|end_message|>; the model
 *     writes <|message_model|> and its content token itself (assumption A6, PLAN-INKLING.md).
 *   - "<|message_system|><|content_text|>Thinking effort level: E<|end_message|>" comes right before the first
 *     non-system message (at the end if there is none); E: reasoning_effort (none 0, minimal 0.1, low 0.2, medium 0.7,
 *     high 0.9 (default), xhigh / max 0.99, or a number in [0, 0.99]; 0.0 prints as 0, else Python's repr(float)).
 *   - tools: "<|message_system|>tool_declare<|content_xml|>[{description,name,parameters,type},..]<|end_message|>" first,
 *     JSON compact, keys sorted recursively, not ASCII-escaped (Python's json.dumps(sort_keys, separators=(",", ":"))).
 *   - assistant: reasoning_content, then content, then each tool call (<|message_model|>NAME<|content_invoke_tool_json|>
 *     {"name":NAME,"args":{k:v,..}}<|end_message|>; args: top-level keys sorted, values compact in their own order),
 *     then <|content_model_end_sampling|>; tool: <|message_tool|>NAME<|content_text|>CONTENT<|end_message|>.
 * Input: a request-shaped JSON object {"messages":[..], "tools":[..], "reasoning_effort":..}. Golden: tests/golden/inkling/
 * chat_golden.json (26 conversations rendered by jinja2 with transformers' environment), tests/ink_chat_test.c. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "json.h"
#include "serve.h"

static int truthy(const Js *v) {
    if (!v) return 0;
    switch (v->t) {
        case JS_NULL: case JS_FALSE: return 0;
        case JS_TRUE: return 1;
        case JS_NUM: return v->num != 0;
        default: return v->n > 0;
    }
}

static int fail(char *err, size_t el, const char *a, const char *b, int bn) {
    snprintf(err, el, "%s%.*s", a, b ? bn : 0, b ? b : "");
    return -1;
}

static int key_cmp(const Js *o, int a, int b) {
    int n = o->kn[a] < o->kn[b] ? o->kn[a] : o->kn[b], c = memcmp(o->k[a], o->k[b], n);
    return c ? c : o->kn[a] - o->kn[b];
}

static int key_same(const Js *o, int a, int b) { return o->kn[a] == o->kn[b] && !memcmp(o->k[a], o->k[b], o->kn[a]); }

static void emit_json(JBuf *b, const Js *v, int sort);

static void emit_obj(JBuf *b, const Js *v, int sort, int child_sort) {
    // members: a repeated name once (json.loads keeps the last value); sorted by name, or at the first place
    int n = v->n, *idx = malloc((n + 1) * sizeof(int)), m = 0;
    if (!idx) { b->oom = 1; return; }
    for (int i = 0; i < n; i++) {
        int seen = 0;
        for (int k = 0; k < i && !seen; k++) seen = key_same(v, k, i);
        if (!seen) idx[m++] = i;
    }
    if (sort)
        for (int i = 1; i < m; i++) { // insertion sort (few members)
            int x = idx[i], k = i;
            for (; k > 0 && key_cmp(v, idx[k - 1], x) > 0; k--) idx[k] = idx[k - 1];
            idx[k] = x;
        }
    jb_raw(b, "{", 1);
    for (int j = 0; j < m; j++) {
        int last = idx[j];
        for (int k = last + 1; k < n; k++) if (key_same(v, k, last)) last = k;
        if (j) jb_raw(b, ",", 1);
        py_str(b, v->k[idx[j]], v->kn[idx[j]]);
        jb_raw(b, ":", 1);
        emit_json(b, v->v[last], child_sort);
    }
    jb_raw(b, "}", 1);
    free(idx);
}

static void emit_json(JBuf *b, const Js *v, int sort) {
    // json.dumps(v, ensure_ascii=False, separators=(",", ":"), sort_keys=sort)
    switch (v->t) {
        case JS_NULL: jb_cstr(b, "null"); break;
        case JS_TRUE: jb_cstr(b, "true"); break;
        case JS_FALSE: jb_cstr(b, "false"); break;
        case JS_NUM:
            if (strpbrk(v->s, ".eE")) py_float(b, v->num);
            else {
                const char *s = v->s;
                if (s[0] == '-' && strspn(s + 1, "0") == strlen(s + 1)) s++; // "-0": 0
                jb_cstr(b, s);
            }
            break;
        case JS_STR: py_str(b, v->s, v->n); break;
        case JS_ARR:
            jb_raw(b, "[", 1);
            for (int i = 0; i < v->n; i++) {
                if (i) jb_raw(b, ",", 1);
                emit_json(b, v->v[i], sort);
            }
            jb_raw(b, "]", 1);
            break;
        case JS_OBJ: emit_obj(b, v, sort, sort); break;
    }
}

static const Js *get(const Js *o, const char *k) { return o && o->t == JS_OBJ ? json_get(o, k) : NULL; }
static int is_str(const Js *v) { return v && v->t == JS_STR; }
static int str_is(const Js *v, const char *s) { return is_str(v) && json_str_eq(v, s); }

static int effort(const Js *req, JBuf *b, char *err, size_t el) {
    static const struct { const char *name; double v; } map[] = { { "none", 0.0 }, { "minimal", 0.1 }, { "low", 0.2 },
        { "medium", 0.7 }, { "high", 0.9 }, { "xhigh", 0.99 }, { "max", 0.99 } };
    const Js *e = get(req, "reasoning_effort");
    double num = 0.9;
    if (e && e->t != JS_NULL) {
        if (e->t == JS_STR) {
            const char *s = e->s;
            int n = e->n;
            while (n && (*s == ' ' || (*s >= '\t' && *s <= '\r'))) s++, n--;
            while (n && (s[n - 1] == ' ' || (s[n - 1] >= '\t' && s[n - 1] <= '\r'))) n--;
            int ok = 0;
            for (int i = 0; i < 7; i++)
                if ((int)strlen(map[i].name) == n && !memcmp(map[i].name, s, n)) { num = map[i].v; ok = 1; }
            if (!ok) return fail(err, el, "Unknown reasoning_effort: ", e->s, e->n);
        } else if (e->t == JS_NUM) num = e->num;
        else return fail(err, el, "reasoning_effort must be a string or a number", NULL, 0);
    }
    if (num < 0.0 || num > 0.99) return fail(err, el, "reasoning_effort must be in [0.0, 0.99]", NULL, 0);
    jb_cstr(b, "<|message_system|><|content_text|>Thinking effort level: ");
    if (num == 0.0) jb_cstr(b, "0");
    else py_float(b, num);
    jb_cstr(b, "<|end_message|>");
    return 0;
}

static void text_block(JBuf *b, const char *hdr, const char *kind, const char *s, int n) {
    jb_cstr(b, hdr);
    jb_cstr(b, kind);
    jb_raw(b, s, n);
    jb_cstr(b, "<|end_message|>");
}

static int tool_decl(const Js *tools, JBuf *b, char *err, size_t el) {
    jb_cstr(b, "<|message_system|>tool_declare<|content_xml|>[");
    for (int i = 0; i < tools->n; i++) {
        const Js *t = tools->v[i], *fn = get(t, "function");
        if (!fn) fn = t;
        const Js *name = get(fn, "name"), *desc = get(fn, "description"), *par = get(fn, "parameters"), *ty = get(t, "type");
        if (!name) return fail(err, el, "tool without a name", NULL, 0);
        if (i) jb_raw(b, ",", 1);
        // keys sorted: description, name, parameters, type
        jb_cstr(b, "{\"description\":");
        if (truthy(desc)) emit_json(b, desc, 1);
        else jb_cstr(b, "\"\"");
        jb_cstr(b, ",\"name\":");
        emit_json(b, name, 1);
        jb_cstr(b, ",\"parameters\":");
        if (truthy(par)) emit_json(b, par, 1);
        else jb_cstr(b, "{}");
        jb_cstr(b, ",\"type\":");
        if (truthy(ty)) emit_json(b, ty, 1);
        else jb_cstr(b, "\"function\"");
        jb_raw(b, "}", 1);
    }
    jb_cstr(b, "]<|end_message|>");
    return 0;
}

static int tool_call(const Js *msg, const Js *tc, JBuf *b, char *err, size_t el) {
    const Js *fn = get(tc, "function"), *name = get(fn, "name"), *args = get(fn, "arguments");
    if (!is_str(name)) return fail(err, el, "tool call function name must be a string", NULL, 0);
    const Js *mn = get(msg, "name");
    if (truthy(mn) && !(is_str(mn) && mn->n == name->n && !memcmp(mn->s, name->s, name->n)))
        return fail(err, el, "assistant name does not match its tool call ", name->s, name->n);
    if (!truthy(args)) args = NULL;
    if (args && args->t == JS_STR) return fail(err, el, "tool call arguments must be a parsed object, not a JSON string; canonicalize upstream", NULL, 0);
    if (args && args->t != JS_OBJ) return fail(err, el, "tool call arguments must be an object", NULL, 0);
    jb_cstr(b, "<|message_model|>");
    jb_raw(b, name->s, name->n);
    jb_cstr(b, "<|content_invoke_tool_json|>{\"name\":");
    py_str(b, name->s, name->n);
    jb_cstr(b, ",\"args\":");
    if (args) emit_obj(b, args, 1, 0); // (dictsort: the top level only; the values are tojson'd unsorted)
    else jb_cstr(b, "{}");
    jb_cstr(b, "}<|end_message|>");
    return 0;
}

int ink_chat_render(const Js *req, JBuf *out, char *err, size_t el) {
    // 0, or -1 with a message in err (the template's raise_exception texts)
    static const char *roles[] = { "user", "assistant", "system", "tool" };
    static const char *hdrs[] = { "<|message_user|>", "<|message_model|>", "<|message_system|>", "<|message_tool|>" };
    const Js *msgs = get(req, "messages"), *tools = get(req, "tools");
    if (!msgs || msgs->t != JS_ARR) return fail(err, el, "messages must be an array", NULL, 0);
    if (tools && tools->t == JS_ARR && tools->n > 0 && tool_decl(tools, out, err, el)) return -1;
    int emitted = 0;
    for (int mi = 0; mi < msgs->n; mi++) {
        const Js *msg = msgs->v[mi], *role = get(msg, "role");
        int r = -1;
        for (int i = 0; i < 4 && is_str(role); i++) if (json_str_eq(role, roles[i])) r = i;
        if (r < 0) return fail(err, el, "Unknown message role: ", is_str(role) ? role->s : "", is_str(role) ? role->n : 0);
        if (!emitted && r != 2) {
            if (effort(req, out, err, el)) return -1;
            emitted = 1;
        }
        JBuf h = { 0 };
        jb_cstr(&h, hdrs[r]);
        const Js *name = get(msg, "name"), *tcid = get(msg, "tool_call_id");
        if (r == 3) {
            if (truthy(name)) { if (is_str(name)) jb_raw(&h, name->s, name->n); }
            else if (truthy(tcid)) {
                for (int pi = 0; pi < msgs->n; pi++) {
                    const Js *prev = msgs->v[pi], *tcs = get(prev, "tool_calls");
                    if (!str_is(get(prev, "role"), "assistant") || !truthy(tcs) || tcs->t != JS_ARR) continue;
                    for (int k = 0; k < tcs->n; k++) {
                        const Js *id = get(tcs->v[k], "id"), *fname = get(get(tcs->v[k], "function"), "name");
                        if (is_str(id) && is_str(tcid) && id->n == tcid->n && !memcmp(id->s, tcid->s, id->n) && is_str(fname))
                            jb_raw(&h, fname->s, fname->n);
                    }
                }
            }
        } else if (r == 1 && truthy(name) && is_str(name)) jb_raw(&h, name->s, name->n);
        h.p[h.n] = 0;
        const Js *content = get(msg, "content"), *rc = get(msg, "reasoning_content"), *tcs = get(msg, "tool_calls");
        int asst = r == 1;
        if (asst && is_str(rc) && rc->n > 0) {
            jb_cstr(out, h.p);
            jb_cstr(out, "<|content_thinking|>");
            jb_raw(out, rc->s, rc->n);
            jb_cstr(out, "<|end_message|>");
        }
        if (is_str(content)) {
            if (content->n > 0 || !(asst && (truthy(tcs) || (is_str(rc) && rc->n > 0))))
                text_block(out, h.p, "<|content_text|>", content->s, content->n);
        } else if (truthy(content)) {
            if (content->t != JS_ARR) { jb_free(&h); return fail(err, el, "Unsupported message content", NULL, 0); }
            for (int i = 0; i < content->n; i++) {
                const Js *part = content->v[i], *pt = get(part, "type");
                if (is_str(part)) text_block(out, h.p, "<|content_text|>", part->s, part->n);
                else if (!pt || str_is(pt, "text") || str_is(pt, "input_text")) {
                    const Js *tx = get(part, "text");
                    if (is_str(tx)) text_block(out, h.p, "<|content_text|>", tx->s, tx->n);
                    else text_block(out, h.p, "<|content_text|>", "", 0);
                } else if (str_is(pt, "image") || str_is(pt, "input_image") || str_is(pt, "image_url")) {
                    if (r != 0 && r != 3) { jb_free(&h); return fail(err, el, "Image content is only supported for user and tool messages", NULL, 0); }
                    jb_cstr(out, h.p);
                    jb_cstr(out, "<|content_image|><|unused_200054|><|end_message|>");
                } else if (str_is(pt, "audio") || str_is(pt, "input_audio") || str_is(pt, "audio_url")) {
                    jb_free(&h);
                    return fail(err, el, "Inkling 2 does not accept audio input", NULL, 0);
                } else {
                    jb_free(&h);
                    return fail(err, el, "Unsupported content part type: ", is_str(pt) ? pt->s : "", is_str(pt) ? pt->n : 0);
                }
            }
        }
        if (asst && truthy(tcs) && tcs->t == JS_ARR)
            for (int k = 0; k < tcs->n; k++)
                if (tool_call(msg, tcs->v[k], out, err, el)) { jb_free(&h); return -1; }
        if (asst) jb_cstr(out, "<|content_model_end_sampling|>");
        jb_free(&h);
    }
    if (!emitted && effort(req, out, err, el)) return -1;
    return out->oom ? -1 : 0;
}
