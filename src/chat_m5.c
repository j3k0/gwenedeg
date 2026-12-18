/* Mistral 5 / NemoChonk chat template (models/templates/mistralai-NemoChonk.jinja)
 * rendered to text + streaming reply parser (M5Scan) for reasoning ([THINK]...[/THINK])
 * and tool calls ([TOOL_CALLS]<name>[ARGS]<json>).
 * Mirrors src/chat_ink.c: no Jinja interpreter; the caller tokenizes with rq_tokenize.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "json.h"
#include "serve.h"

static const Js *m5_get(const Js *o, const char *k) { return o && o->t == JS_OBJ ? json_get(o, k) : NULL; }
static int m5_is_str(const Js *v) { return v && v->t == JS_STR; }
static int m5_str_is(const Js *v, const char *s) { return m5_is_str(v) && json_str_eq(v, s); }

static int m5_fail(char *err, size_t el, const char *a, const char *b, int bn) {
    snprintf(err, el, "%s%.*s", a, b ? bn : 0, b ? b : "");
    return -1;
}

static int m5_emit_content(const Js *msg, const char *role, JBuf *b, int *text_flag, char *err, size_t el) {
    const Js *c = m5_get(msg, "content");
    const char *sep = *text_flag ? "\n\n" : "";
    if (m5_is_str(c) && c->n > 0) {
        if (sep[0]) jb_raw(b, sep, strlen(sep));
        jb_raw(b, c->s, (size_t)c->n);
        *text_flag = 1;
        return 0;
    }
    if (c && c->t == JS_ARR && c->n > 0) {
        for (int i = 0; i < c->n; i++) {
            const Js *pt = c->v[i], *ty = m5_get(pt, "type");
            if (m5_str_is(ty, "text")) {
                const Js *tx = m5_get(pt, "text");
                if (m5_is_str(tx) && tx->n > 0) {
                    if (sep[0]) { jb_raw(b, sep, strlen(sep)); sep = ""; }
                    jb_raw(b, tx->s, (size_t)tx->n);
                    *text_flag = 1;
                }
            } else if ((m5_str_is(ty, "image") || m5_str_is(ty, "image_url")) &&
                       (!strcmp(role, "user") || !strcmp(role, "tool"))) {
                jb_cstr(b, "[IMG]");
                sep = "";
                *text_flag = 0;
            } else if (m5_str_is(ty, "thinking") && !strcmp(role, "assistant")) {
                const Js *th = m5_get(pt, "thinking");
                const Js *cl = m5_get(pt, "closed");
                jb_cstr(b, "[THINK]");
                if (m5_is_str(th) && th->n > 0) jb_raw(b, th->s, (size_t)th->n);
                sep = "";
                *text_flag = 0;
                if (!cl || cl->t == JS_TRUE) jb_cstr(b, "[/THINK]");
            } else {
                return m5_fail(err, el, "Unsupported content for ", role, (int)strlen(role));
            }
        }
    }
    return 0;
}

static int m5_render_effort(const Js *req, const char **out_eff, char *err, size_t el) {
    const Js *e = m5_get(req, "reasoning_effort");
    if (!e || e->t == JS_NULL) { *out_eff = "high"; return 0; }
    if (!m5_is_str(e)) return m5_fail(err, el, "reasoning_effort must be low, high or max", NULL, 0);
    if (json_str_eq(e, "low"))  { *out_eff = "low";  return 0; }
    if (json_str_eq(e, "high")) { *out_eff = "high"; return 0; }
    if (json_str_eq(e, "max"))  { *out_eff = "max";  return 0; }
    return m5_fail(err, el, "reasoning_effort must be low, high or max", NULL, 0);
}

int m5_chat_render(const Js *req, JBuf *out, char *err, size_t el) {
    if (!req || req->t != JS_OBJ) return m5_fail(err, el, "request must be a JSON object", NULL, 0);
    const Js *msgs = m5_get(req, "messages");
    if (!msgs || msgs->t != JS_ARR) return m5_fail(err, el, "'messages' must be an array", NULL, 0);
    const Js *tools = m5_get(req, "tools");
    const Js *jschema = m5_get(req, "json_schema");

    jb_cstr(out, "<s>");

    int first_user = 1;
    int text_flag = 0;
    const Js **calls = NULL;
    int n_calls = 0, cap_calls = 0;
    const Js **results = NULL;
    int n_results = 0, cap_results = 0;
    int rc = 0;

    for (int i = 0; i < msgs->n; i++) {
        const Js *msg = msgs->v[i];
        const Js *r = m5_get(msg, "role");
        if (!m5_is_str(r)) { rc = m5_fail(err, el, "each message needs a string role", NULL, 0); break; }
        const char *role = r->s;
        int first = (i == 0);
        if (!first) {
            const Js *pr = m5_get(msgs->v[i - 1], "role");
            first = !m5_is_str(pr) || strcmp(pr->s, role) != 0;
        }
        int last = (i == msgs->n - 1);
        if (!last) {
            const Js *nr = m5_get(msgs->v[i + 1], "role");
            last = !m5_is_str(nr) || strcmp(nr->s, role) != 0;
        }
        if (first || !strcmp(role, "system")) text_flag = 0;

        if (!strcmp(role, "system") || !strcmp(role, "developer")) {
            jb_cstr(out, "[SYSTEM_PROMPT]");
            if (m5_emit_content(msg, "system", out, &text_flag, err, el) != 0) { rc = -1; break; }
            jb_cstr(out, "[/SYSTEM_PROMPT]");
        } else if (!strcmp(role, "user")) {
            if (first_user) {
                first_user = 0;
                if (tools && tools->t == JS_ARR && tools->n > 0) {
                    jb_cstr(out, "[AVAILABLE_TOOLS][");
                    for (int ti = 0; ti < tools->n; ti++) {
                        if (ti) jb_cstr(out, ", ");
                        const Js *fn = m5_get(tools->v[ti], "function");
                        const Js *nm = m5_get(fn, "name");
                        const Js *ds = m5_get(fn, "description");
                        const Js *pm = m5_get(fn, "parameters");
                        jb_cstr(out, "{\"type\": \"function\", \"function\": {\"name\": ");
                        if (m5_is_str(nm)) py_str(out, nm->s, (size_t)nm->n);
                        else jb_cstr(out, "\"\"");
                        jb_cstr(out, ", \"description\": ");
                        if (m5_is_str(ds)) py_str(out, ds->s, (size_t)ds->n);
                        else jb_cstr(out, "\"\"");
                        jb_cstr(out, ", \"parameters\": ");
                        if (pm && pm->t == JS_OBJ) py_json(out, pm);
                        else jb_cstr(out, "{}");
                        jb_cstr(out, "}}");
                    }
                    jb_cstr(out, "][/AVAILABLE_TOOLS]");
                }
                const char *eff = "high";
                if (m5_render_effort(req, &eff, err, el) != 0) { rc = -1; break; }
                jb_cstr(out, "[MODEL_SETTINGS]{");
                if (jschema && jschema->t != JS_NULL) {
                    jb_cstr(out, "\"json_schema\": ");
                    py_json(out, jschema);
                    jb_cstr(out, ", ");
                }
                jb_printf(out, "\"reasoning_effort\": \"%s\"}[/MODEL_SETTINGS]", eff);
            }
            if (first) jb_cstr(out, "[INST]");
            if (m5_emit_content(msg, "user", out, &text_flag, err, el) != 0) { rc = -1; break; }
            if (last) jb_cstr(out, "[/INST]");
        } else if (!strcmp(role, "assistant")) {
            const Js *rcnt = m5_get(msg, "reasoning_content");
            if (m5_is_str(rcnt) && rcnt->n > 0) {
                jb_cstr(out, "[THINK]");
                jb_raw(out, rcnt->s, (size_t)rcnt->n);
                jb_cstr(out, "[/THINK]");
                text_flag = 0;
            }
            if (m5_emit_content(msg, "assistant", out, &text_flag, err, el) != 0) { rc = -1; break; }
            if (first) n_calls = 0;
            const Js *tc = m5_get(msg, "tool_calls");
            if (tc && tc->t == JS_ARR) {
                for (int ci = 0; ci < tc->n; ci++) {
                    if (n_calls >= cap_calls) {
                        int nc = cap_calls ? cap_calls * 2 : 8;
                        const Js **p = realloc(calls, (size_t)nc * sizeof(*p));
                        if (!p) { out->oom = 1; rc = -1; break; }
                        calls = p; cap_calls = nc;
                    }
                    calls[n_calls++] = tc->v[ci];
                }
                if (rc) break;
            }
            if (last) {
                for (int ci = 0; ci < n_calls; ci++) {
                    const Js *fn = m5_get(calls[ci], "function");
                    const Js *nm = m5_get(fn, "name");
                    const Js *ar = m5_get(fn, "arguments");
                    jb_cstr(out, "[TOOL_CALLS]");
                    if (m5_is_str(nm)) jb_raw(out, nm->s, (size_t)nm->n);
                    jb_cstr(out, "[ARGS]");
                    if (m5_is_str(ar)) jb_raw(out, ar->s, (size_t)ar->n);
                    else if (ar && ar->t != JS_NULL) py_json(out, ar);
                    else jb_cstr(out, "{}");
                }
                const Js *pfx = m5_get(msg, "prefix");
                if (!pfx || pfx->t != JS_TRUE) jb_cstr(out, "</s>");
            }
        } else if (!strcmp(role, "tool")) {
            if (n_results >= cap_results) {
                int nc = cap_results ? cap_results * 2 : 8;
                const Js **p = realloc(results, (size_t)nc * sizeof(*p));
                if (!p) { out->oom = 1; rc = -1; break; }
                results = p; cap_results = nc;
            }
            results[n_results++] = msg;
            if (last) {
                for (int ci = 0; ci < n_calls; ci++) {
                    const Js *cid = m5_get(calls[ci], "id");
                    if (!m5_is_str(cid) || cid->n == 0) continue;
                    for (int ri = 0; ri < n_results; ri++) {
                        const Js *rid = m5_get(results[ri], "tool_call_id");
                        if (m5_is_str(rid) && rid->n == cid->n && !memcmp(rid->s, cid->s, (size_t)cid->n)) {
                            int tf = 0;
                            jb_cstr(out, "[TOOL_RESULTS]");
                            if (m5_emit_content(results[ri], "tool", out, &tf, err, el) != 0) { rc = -1; break; }
                            jb_cstr(out, "[/TOOL_RESULTS]");
                        }
                    }
                    if (rc) break;
                }
                for (int ri = 0; ri < n_results && !rc; ri++) {
                    const Js *rid = m5_get(results[ri], "tool_call_id");
                    int matched = 0;
                    if (m5_is_str(rid) && rid->n > 0) {
                        for (int ci = 0; ci < n_calls; ci++) {
                            const Js *cid = m5_get(calls[ci], "id");
                            if (m5_is_str(cid) && rid->n == cid->n && !memcmp(rid->s, cid->s, (size_t)cid->n)) {
                                matched = 1; break;
                            }
                        }
                    }
                    if (!matched) {
                        int tf = 0;
                        jb_cstr(out, "[TOOL_RESULTS]");
                        if (m5_emit_content(results[ri], "tool", out, &tf, err, el) != 0) { rc = -1; break; }
                        jb_cstr(out, "[/TOOL_RESULTS]");
                    }
                }
                n_results = 0;
                n_calls = 0;
                if (rc) break;
            }
        } else {
            rc = m5_fail(err, el, "Unsupported role: ", role, (int)strlen(role));
            break;
        }
    }

    free(calls);
    free(results);
    return rc;
}

int m5_reply_text(const Msg *x, JBuf *out) {
    if (x->reasoning && x->reasoning[0]) {
        jb_cstr(out, "[THINK]");
        jb_cstr(out, x->reasoning);
        jb_cstr(out, "[/THINK]");
    }
    if (x->text && x->text[0]) jb_cstr(out, x->text);
    return out->oom ? RQ_ERR_NOMEM : RQ_OK;
}

// ---- M5Scan: streaming parser for [THINK]...[/THINK] and [TOOL_CALLS]<name>[ARGS]<json>

static int m5_find_tok(const RqModel *m, const char *s) {
    RqTokens t = { 0 };
    int id = -1;
    if (rq_tokenize(m, s, (long)strlen(s), &t) == RQ_OK && t.n == 1) id = t.v[0];
    rq_tokens_free(&t);
    return id;
}

void m5scan_init(M5Scan *s, const RqModel *m, unsigned long long seed, int single) {
    memset(s, 0, sizeof(*s));
    s->m = m;
    s->st = M5_ST_TEXT;
    s->seed = seed;
    s->single = single;
    s->mthink  = m5_find_tok(m, "[THINK]");
    s->mthinke = m5_find_tok(m, "[/THINK]");
    s->mcall   = m5_find_tok(m, "[TOOL_CALLS]");
    s->margs   = m5_find_tok(m, "[ARGS]");
}

void m5scan_free(M5Scan *s) {
    jb_free(&s->name);
    jb_free(&s->args);
}

int m5scan_token(M5Scan *s, int tok) {
    if (s->mthink >= 0 && tok == s->mthink) {
        s->st = M5_ST_THINK;
        return M5_EV_STATE;
    }
    if (s->mthinke >= 0 && tok == s->mthinke) {
        s->st = M5_ST_TEXT;
        return M5_EV_STATE;
    }
    if (s->mcall >= 0 && tok == s->mcall) {
        int ev = M5_EV_STATE;
        if (s->st == M5_ST_CALL_ARGS && s->name.n > 0) ev |= M5_EV_CALL;
        s->st = M5_ST_CALL_NAME;
        return ev;
    }
    if (s->margs >= 0 && tok == s->margs && s->st == M5_ST_CALL_NAME) {
        s->st = M5_ST_CALL_ARGS;
        return M5_EV_STATE;
    }
    return M5_EV_NONE;
}

void m5_call_push(M5Scan *s, StrList *calls, int *bad) {
    if (!s->name.n) { s->name.n = 0; s->args.n = 0; return; }
    JBuf item = { 0 };
    unsigned long long cid = tool_call_id(s->seed, s->ncalls++);
    jb_printf(&item, "\"id\":\"call_%016llx\",\"type\":\"function\",\"function\":{\"name\":", cid);
    py_str(&item, s->name.p, s->name.n);
    jb_cstr(&item, ",\"arguments\":");
    if (s->args.n > 0) py_str(&item, s->args.p, s->args.n);
    else jb_cstr(&item, "\"{}\"");
    jb_cstr(&item, "}");
    if (item.oom || !item.p) {
        jb_free(&item);
        if (bad) *bad = 1;
    } else if (!calls) {
        jb_free(&item);
    } else if (strlist_push(calls, item.p) < 0) {
        if (bad) *bad = 1;
    }
    s->name.n = 0;
    s->args.n = 0;
}

int m5_reply_parse(const RqModel *m, const int *toks, int n, unsigned long long seed, JBuf *reasoning, JBuf *content,
                   StrList *calls) {
    M5Scan sc;
    m5scan_init(&sc, m, seed, 0);
    RqDetok dt = { 0 };
    int bad = 0;
    for (int i = 0; i < n; i++) {
        int tok = toks[i];
        int st0 = sc.st;
        int ev = m5scan_token(&sc, tok);
        if (ev & M5_EV_STATE) {
            char fb[16];
            int fn = rq_detok_flush(&dt, fb, sizeof(fb));
            JBuf *dst = st0 == M5_ST_THINK ? reasoning : content;
            if (fn > 0 && dst) jb_raw(dst, fb, (size_t)fn);
            if (ev & M5_EV_CALL) m5_call_push(&sc, calls, &bad);
            continue;
        }
        int len = 0;
        const char *tb = rq_token_bytes(m, tok, &len);
        if (sc.st == M5_ST_CALL_NAME || sc.st == M5_ST_CALL_ARGS) {
            if (len > 0) jb_raw(sc.st == M5_ST_CALL_NAME ? &sc.name : &sc.args, tb, (size_t)len);
            continue;
        }
        char buf[256 + 16];
        char *big = len + 8 > (int)sizeof(buf) ? malloc((size_t)len + 8) : NULL;
        int dn = rq_detok_push(m, &dt, tok, big ? big : buf, big ? (size_t)len + 8 : sizeof(buf));
        JBuf *dst = sc.st == M5_ST_THINK ? reasoning : content;
        if (dn > 0 && dst) jb_raw(dst, big ? big : buf, (size_t)dn);
        free(big);
    }
    char fb[16];
    int fn = rq_detok_flush(&dt, fb, sizeof(fb));
    if (fn > 0 && (sc.st == M5_ST_THINK || sc.st == M5_ST_TEXT)) {
        JBuf *dst = sc.st == M5_ST_THINK ? reasoning : content;
        if (dst) jb_raw(dst, fb, (size_t)fn);
    }
    if (sc.st == M5_ST_CALL_ARGS && sc.name.n > 0) m5_call_push(&sc, calls, &bad);
    m5scan_free(&sc);
    return (bad || (reasoning && reasoning->oom) || (content && content->oom)) ? RQ_ERR_NOMEM : RQ_OK;
}
