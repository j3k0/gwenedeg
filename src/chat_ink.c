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

static void text_block(JBuf *b, const char *hdr, int hn, const char *kind, const char *s, int n) {
    // a block: the message's header (a role's, or a role's + a name: hn bytes, a name may hold any byte, NUL included),
    // its content marker, the text and the close. Lengths, never C strings: a name is a JSON string, not text
    jb_raw(b, hdr, (size_t)hn);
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
        const Js *content = get(msg, "content"), *rc = get(msg, "reasoning_content"), *tcs = get(msg, "tool_calls");
        int asst = r == 1;
        if (asst && is_str(rc) && rc->n > 0) {
            jb_raw(out, h.p, (size_t)h.n);
            jb_cstr(out, "<|content_thinking|>");
            jb_raw(out, rc->s, rc->n);
            jb_cstr(out, "<|end_message|>");
        }
        if (is_str(content)) {
            if (content->n > 0 || !(asst && (truthy(tcs) || (is_str(rc) && rc->n > 0))))
                text_block(out, h.p, h.n, "<|content_text|>", content->s, content->n);
        } else if (truthy(content)) {
            if (content->t != JS_ARR) { jb_free(&h); return fail(err, el, "Unsupported message content", NULL, 0); }
            for (int i = 0; i < content->n; i++) {
                const Js *part = content->v[i], *pt = get(part, "type");
                if (is_str(part)) text_block(out, h.p, h.n, "<|content_text|>", part->s, part->n);
                else if (!pt || str_is(pt, "text") || str_is(pt, "input_text")) {
                    const Js *tx = get(part, "text");
                    if (is_str(tx)) text_block(out, h.p, h.n, "<|content_text|>", tx->s, tx->n);
                    else text_block(out, h.p, h.n, "<|content_text|>", "", 0);
                } else if (str_is(pt, "image") || str_is(pt, "input_image") || str_is(pt, "image_url")) {
                    // (the HF template renders the two marker tokens; this engine has no image path - PLAN-INKLING's
                    // images are out of scope - so marker tokens with no image behind them would be a silent lie)
                    jb_free(&h);
                    return fail(err, el, "Inkling 2 does not accept image input (a text-only engine)", NULL, 0);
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

// ------------------------------------------------------------------ the reply's parser

void inkscan_init(InkScan *s, const RqModel *m, unsigned long long seed, int single) {
    // the special ids: rq_tokenize of each marker (one added token id; -1 where the vocabulary has none:
    // the tiny fixtures' synthetic vocabulary, where every reply then parses as plain content)
    memset(s, 0, sizeof(*s));
    s->m = m;
    s->st = INK_ST_HEAD;
    s->seed = seed;
    s->single = single;
    RqTokens t = { 0 };
    static const char *marks[5] = { "<|message_model|>", "<|content_thinking|>", "<|content_text|>",
                                    "<|content_invoke_tool_json|>", "<|end_message|>" };
    int *dst[5] = { &s->mmsg, &s->mthink, &s->mtext, &s->mtoolj, &s->mend };
    for (int i = 0; i < 5; i++) {
        rq_tokens_free(&t);
        *dst[i] = rq_tokenize(m, marks[i], -1, &t) == RQ_OK && t.n == 1 ? t.v[0] : -1;
    }
    rq_tokens_free(&t);
    RqModelInfo info;
    rq_model_info(m, &info);
    s->meos = info.eos;
}

void inkscan_free(InkScan *s) {
    jb_free(&s->name);
    jb_free(&s->args);
}

int inkscan_token(InkScan *s, int tok) {
    // one token of the reply. The state stays for plain tokens (their bytes belong to it); the events:
    // INK_EV_MEND a message closed, INK_EV_CALL the args payload ready (ink_call_item), INK_EV_DONE the eos
    if (tok == s->meos) { // <|content_model_end_sampling|>: the turn is over (an end token never reaches
        s->st = INK_ST_HEAD; // out_token; the CLI's post-hoc parse sees it)
        return INK_EV_DONE;
    }
    if (tok == s->mend) {
        int ev = INK_EV_MEND;
        if (s->st == INK_ST_ARGS) {
            ev |= INK_EV_CALL;
            s->st = INK_ST_HEAD;
        } else if (s->st == INK_ST_NAME || s->st == INK_ST_THINK || s->st == INK_ST_TEXT)
            s->st = INK_ST_HEAD; // (a NAME that never reached its tool content: its bytes go to content)
        return ev;
    }
    if (tok == s->mmsg) {
        jb_reset(&s->name);
        jb_reset(&s->args); // (an unclosed payload: dropped)
        s->st = INK_ST_NAME;
        return 0;
    }
    if (tok == s->mthink || tok == s->mtext || tok == s->mtoolj) {
        if (s->st == INK_ST_NAME) s->st = INK_ST_HEAD; // (the name's bytes: content, by the caller)
        if (tok == s->mtoolj) s->st = INK_ST_ARGS;
        else if (tok == s->mtext) s->st = INK_ST_TEXT;
        else s->st = INK_ST_THINK;
        return 0;
    }
    return 0; // (plain tokens and the other added tokens: literal bytes of the current state)
}

int ink_call_item(InkScan *s, JBuf *out) {
    // s->args ({"name": NAME, "args": {..}}) and s->name (the tokens before <|content_invoke_tool_json|>) as
    // one tool_calls member string, the id from the seed and s->ncalls (bumped on success). The arguments are
    // re-serialized as the template renders them (emit_obj: the top level sorted, the values in their own
    // order). -1 (nothing written) when there is no name; an unparsable payload falls back to the raw bytes
    // as the arguments string
    char perr[256];
    JsDoc *doc = json_parse(s->args.p, s->args.n, perr, sizeof(perr));
    const Js *root = doc ? json_root(doc) : NULL;
    if (root && root->t != JS_OBJ) root = NULL;
    const Js *nm = root ? json_get(root, "name") : NULL;
    const char *name = NULL;
    size_t nl = 0;
    if (nm && nm->t == JS_STR) {
        name = nm->s;
        nl = (size_t)nm->n;
    }
    if (!name && s->name.n > 0) { // (no envelope: the model emitted the name as tokens)
        name = s->name.p;
        nl = s->name.n;
    }
    if (!name) {
        json_free(doc);
        return -1;
    }
    const Js *args = root ? json_get(root, "args") : NULL;
    int bare = 0;
    if (!args && root && !json_get(root, "name")) { // (just the arguments object)
        args = root;
        bare = 1;
    }
    jb_printf(out, "\"id\": \"call_%016llx\", \"type\": \"function\", \"function\": {\"name\": ", tool_call_id(s->seed, s->ncalls));
    py_str(out, name, nl);
    // the arguments as the OpenAI tool_calls' JSON string (tool_parse_calls' form: vLLM's), whose value is the
    // template's rendering (the top level sorted)
    JBuf ab = { 0 };
    if (args && args->t == JS_OBJ) emit_obj(&ab, args, bare ? 0 : 1, 0);
    else if (args) emit_json(&ab, args, 0);
    else if (root) emit_json(&ab, root, 0);
    jb_cstr(out, ", \"arguments\": ");
    if (ab.p) jb_str(out, ab.p, ab.n);
    else py_str(out, s->args.p, s->args.n); // (unparsable: the raw bytes, escaped)
    jb_free(&ab);
    jb_cstr(out, "}");
    json_free(doc);
    s->ncalls++;
    jb_reset(&s->args);
    jb_reset(&s->name);
    return out->oom ? -1 : 0;
}

void ink_call_push(InkScan *s, StrList *calls, int *bad) {
    // a completed args payload (INK_EV_CALL) as its tool_calls item into calls (the engine: the job's list)
    JBuf item = { 0 };
    if (ink_call_item(s, &item) == 0) {
        if (!calls || strlist_push(calls, item.p) == 0) {
            if (!calls) jb_free(&item);
        } else
            *bad = 1; // (the push failed: it freed the string)
    } else
        jb_free(&item);
}

static void ink_parse_tail(InkScan *s, JBuf *reasoning, JBuf *content, StrList *calls, int *bad) {
    // the end of the reply (out_end, or the post-hoc parse): an unclosed args message still becomes its call
    // if its JSON made it; a name that never reached its tool content: content
    if (s->st == INK_ST_ARGS) {
        JBuf item = { 0 };
        if (ink_call_item(s, &item) == 0) {
            if (!calls || strlist_push(calls, item.p) == 0) {
                if (!calls) jb_free(&item);
            } else
                *bad = 1; // (the push failed: it freed the string)
        } else
            jb_free(&item);
        s->st = INK_ST_HEAD;
    }
    if (s->st == INK_ST_NAME && s->name.n > 0 && content) jb_raw(content, s->name.p, s->name.n);
    if (s->st == INK_ST_THINK && reasoning) {} // (a flush would publish trailing bytes: none here)
    (void)reasoning;
}

int ink_reply_parse(const RqModel *m, const int *toks, int n, unsigned long long seed, JBuf *reasoning, JBuf *content,
                    StrList *calls) {
    // a reply's tokens walked through the same state machine (no streaming): reasoning / content blocks
    // joined in order, the calls into calls (the tool_calls member strings). -1 on allocation failure
    InkScan s;
    inkscan_init(&s, m, seed, 0);
    int bad = 0;
    for (int i = 0; i < n; i++) {
        int tok = toks[i], st0 = s.st;
        int ev = inkscan_token(&s, tok);
        if (ev & INK_EV_CALL) {
            ink_call_push(&s, calls, &bad);
            continue;
        }
        if ((ev & INK_EV_MEND) && st0 == INK_ST_NAME && s.name.n > 0 && content) {
            jb_raw(content, s.name.p, s.name.n);
            jb_reset(&s.name);
        }
        if (ev & INK_EV_DONE) break;
        int known = tok == s.mmsg || tok == s.mthink || tok == s.mtext || tok == s.mtoolj || tok == s.mend || tok == s.meos;
        if (rq_token_is_added(m, tok) && (known || s.st == INK_ST_NAME || s.st == INK_ST_ARGS)) continue;
        int len;
        const char *b = rq_token_bytes(m, tok, &len);
        if (len <= 0) continue;
        switch (s.st) {
            case INK_ST_NAME: jb_raw(&s.name, b, (size_t)len); break;
            case INK_ST_ARGS: jb_raw(&s.args, b, (size_t)len); break;
            case INK_ST_THINK: if (reasoning) jb_raw(reasoning, b, (size_t)len); break;
            default: if (content) jb_raw(content, b, (size_t)len); break;
        }
        if (s.name.oom || s.args.oom || (reasoning && reasoning->oom) || (content && content->oom)) bad = 1;
    }
    ink_parse_tail(&s, reasoning, content, calls, &bad);
    if (s.name.oom || s.args.oom || (reasoning && reasoning->oom) || (content && content->oom)) bad = 1;
    inkscan_free(&s);
    return bad ? -1 : 0;
}

int ink_reply_text(const Msg *x, JBuf *out) {
    // an assistant message as the reply the model would have generated (what follows the prompt's last
    // <|end_message|>): each block gets its own <|message_model|> header (the template renders it that way,
    // chat_golden.json's multi_turn_thinking); no <|content_model_end_sampling|>: that is generated after the
    // reply. force_reply's message form
    if (x->reasoning && x->reasoning[0]) {
        jb_cstr(out, "<|message_model|><|content_thinking|>");
        jb_raw(out, x->reasoning, strlen(x->reasoning));
        jb_cstr(out, "<|end_message|>");
    }
    if (x->text && x->text[0]) {
        jb_cstr(out, "<|message_model|><|content_text|>");
        jb_raw(out, x->text, strlen(x->text));
        jb_cstr(out, "<|end_message|>");
    }
    for (int k = 0; k < x->ncalls; k++) {
        const MsgCall *tc = &x->calls[k];
        jb_cstr(out, "<|message_model|>");
        jb_raw(out, tc->name, strlen(tc->name));
        jb_cstr(out, "<|content_invoke_tool_json|>{\"name\":");
        py_str(out, tc->name, strlen(tc->name));
        jb_cstr(out, ",\"args\":");
        if (tc->args) emit_obj(out, tc->args, 1, 0);
        else jb_cstr(out, "{}");
        jb_cstr(out, "}<|end_message|>");
    }
    return out->oom ? -1 : 0;
}
