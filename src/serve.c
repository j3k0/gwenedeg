/* gwenedeg serve: the OpenAI-compatible layer (serve.h): routes, request validation, chat template
 * rendering, Jobs for the engine, JSON / SSE responses, OpenAI-style errors, one log line per request.
 *
 *   GET  /, /index.html               (built-in dashboard & chat playground)
 *   POST /v1/chat/completions   (also /chat/completions)
 *   POST /v1/messages           (also /messages; Anthropic Messages API for Claude Code)
 *   POST /v1/messages/count_tokens
 *   GET  /v1/models, /v1/models/{id}   (also /models)
 *   GET  /health, /v1/health
 *   GET  /status, /v1/status          (live telemetry JSON for dashboard / monitoring)
 *   POST /shutdown: drain requests and exit (accept_new defaults to true until the server is idle)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "serve.h"

#ifdef _WIN32
int serve_main(int argc, char **argv) {
    (void)argc;
    (void)argv;
    fprintf(stderr, "gwenedeg serve: not available on Windows (the server uses POSIX sockets and threads)\n");
    return 1;
}

int serve_render(RqModel *m, const Js *body, RqTokens *out, int *thinking, char *err, size_t errlen) {
    (void)m;
    (void)body;
    (void)out;
    *thinking = 0;
    snprintf(err, errlen, "not available on Windows");
    return RQ_ERR_STATE;
}
#else
#include <unistd.h>
#include <strings.h>
#include <pthread.h>
#ifdef __APPLE__
#include <mach/mach.h>
#endif
#include "http.h"
#include "ui_html.h"

#define RECENT_MAX 24

typedef struct {
    unsigned long long seq;
    long long ts;
    int status, n_prompt, n_cached, n_gen, stream;
    double pp_tps, tg_tps, mtp_accept_pct, total_s;
    char finish[16];
    char model[128];
    char client[64];
    char peer[64];
    char ua[128];
} RecentReq;

typedef struct {
    RqModel *m;
    Engine *eng;
    RqModelInfo info;
    char model_id[256];
    const char *api_key;
    int ctx, verbose, def_max_tokens, def_topk;
    float def_temp, def_topp;
    double timeout;
    long long created;
    double t_boot;
    unsigned long long seq; // request counter (ids, seeds)
    pthread_mutex_t mu;
    pthread_cond_t cv;
    // HTTP drain: active includes chat handlers still parsing / writing, not just the engine's queued + running jobs.
    // The monitor and post_chat hold mu around the idle transition and admission, closing the last-request race.
    int active, draining, drain_accept_new, drain_exit;
    // speculative decoding: a draft model loaded, the defaults of requests (SPEC_*, model / lookup guesses, tau, min match)
    int has_draft, spec_mode, spec_k, spec_lookup, spec_lmin;
    float spec_tau;
    // dashboard / /status metadata & rolling telemetry (counters protected by mu)
    char kv_name[32], engine_desc[1024], admit_desc[1024];
    int draft_mtp, repack;
    double weights_gib, seq_mem_gib;
    unsigned long long req_total, req_ok, req_err;
    unsigned long long tok_prompt_total, tok_cached_total, tok_gen_total;
    double sum_prefill_s, sum_gen_s;
    unsigned long long sp_drafted_total, sp_accepted_total;
    double last_pp_tps, last_tg_tps;
    RecentReq recent[RECENT_MAX];
    int recent_n, recent_head;
} App;

static const char *gwenedeg_isa_name(void) {
#if defined(GWENEDEG_GENERIC)
    return "generic";
#elif defined(__AVX512BF16__) && defined(__AVX512VNNI__)
    return "AVX-512 BF16";
#elif defined(__AVX512VNNI__)
    return "AVX-512 VNNI";
#elif defined(__AVX512F__)
    return "AVX-512";
#elif defined(__AVX2__)
    return "AVX2";
#elif defined(__ARM_NEON) || defined(__aarch64__)
    return "ARM NEON";
#else
    return "SSE4.2 / scalar";
#endif
}

static double process_rss_bytes(void) {
#ifdef __APPLE__
    struct mach_task_basic_info info;
    mach_msg_type_number_t cnt = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &cnt) == KERN_SUCCESS)
        return (double)info.resident_size;
    return -1.0;
#else
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return -1.0;
    char line[256];
    double rss = -1.0;
    while (fgets(line, sizeof(line), f)) {
        if (!strncmp(line, "VmRSS:", 6)) {
            unsigned long long kb = 0;
            if (sscanf(line + 6, "%llu", &kb) == 1) rss = (double)kb * 1024.0;
            break;
        }
    }
    fclose(f);
    return rss;
#endif
}

static int ci_contains(const char *hay, const char *needle) {
    if (!hay || !needle || !needle[0]) return 0;
    size_t nl = strlen(needle);
    for (const char *p = hay; *p; p++) {
        size_t i = 0;
        while (i < nl && p[i]) {
            unsigned char a = (unsigned char)p[i], b = (unsigned char)needle[i];
            if (a >= 'A' && a <= 'Z') a = (unsigned char)(a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z') b = (unsigned char)(b - 'A' + 'a');
            if (a != b) break;
            i++;
        }
        if (i == nl) return 1;
    }
    return 0;
}

static void effective_peer(const HttpReq *r, char *out, size_t cap) {
    if (!out || cap == 0) return;
    out[0] = 0;
    if (!r) return;
    if (r->forwarded_for[0]) {
        const char *p = r->forwarded_for;
        while (*p == ' ' || *p == '\t') p++;
        const char *comma = strchr(p, ',');
        size_t len = comma ? (size_t)(comma - p) : strlen(p);
        while (len > 0 && (p[len - 1] == ' ' || p[len - 1] == '\t')) len--;
        if (len > 0) {
            if (len >= cap) len = cap - 1;
            memcpy(out, p, len);
            out[len] = 0;
            return;
        }
    }
    snprintf(out, cap, "%s", r->peer);
}

static void detect_client(const HttpReq *r, char *out, size_t cap) {
    if (!out || cap == 0) return;
    out[0] = 0;
    if (!r) return;
    if (r->client_hdr[0]) {
        snprintf(out, cap, "%s", r->client_hdr);
        return;
    }
    if (r->title_hdr[0]) {
        snprintf(out, cap, "%s", r->title_hdr);
        return;
    }
    const char *ua = r->user_agent;
    const char *ref = r->referer;
    const char *label = NULL;
    if (ci_contains(ua, "claude-cli") ||
        (!strcasecmp(r->x_app, "cli") && (ci_contains(ua, "anthropic") || ci_contains(r->path, "/messages"))))
        label = "Claude Code";
    else if (ci_contains(ua, "opencode") || ci_contains(ref, "opencode")) label = "OpenCode";
    else if (ci_contains(ua, "pi-coding-agent") || ci_contains(ua, "pi-agent") || ci_contains(ua, "pi-ai")) label = "Pi";
    else if (ci_contains(ua, "aider") || ci_contains(ref, "aider.chat")) label = "Aider";
    else if (ci_contains(ua, "codex_cli") || ci_contains(ua, "codex/")) label = "Codex CLI";
    else if (ci_contains(ua, "roo-code") || ci_contains(ua, "roocode") || ci_contains(ref, "roocode")) label = "Roo Code";
    else if (ci_contains(ua, "cline") || ci_contains(ref, "cline.bot")) label = "Cline";
    else if (ci_contains(ua, "kilocode") || ci_contains(ref, "kilocode")) label = "Kilo Code";
    else if (ci_contains(ua, "cursor")) label = "Cursor";
    else if (ci_contains(ua, "continue")) label = "Continue";
    else if (ci_contains(ua, "zed/")) label = "Zed";
    else if (ci_contains(ua, "open-webui") || ci_contains(ua, "openwebui") || ci_contains(ref, "openwebui")) label = "Open WebUI";
    else if (ci_contains(ua, "litellm")) label = "LiteLLM";
    else if (ci_contains(ua, "multica")) label = "Multica";
    else if (ci_contains(ua, "hermes")) label = "Hermes";
    else if (ci_contains(ua, "openclaw")) label = "OpenClaw";
    else if (ci_contains(ua, "langchain")) label = "LangChain";
    else if (ci_contains(ua, "ai-sdk")) label = "Vercel AI SDK";
    else if (ci_contains(ua, "anthropic/js") || ci_contains(ua, "anthropic-typescript")) label = "Anthropic JS";
    else if (ci_contains(ua, "anthropic/python") || ci_contains(ua, "anthropic-python")) label = "Anthropic Python";
    else if (ci_contains(ua, "openai/python") || ci_contains(ua, "asyncopenai/python")) label = "OpenAI Python";
    else if (ci_contains(ua, "openai/js") || ci_contains(ua, "openai/node")) label = "OpenAI JS";
    else if (ci_contains(ua, "curl/")) label = "curl";
    else if (ci_contains(ua, "httpie/")) label = "HTTPie";
    else if (ci_contains(ua, "python-httpx")) label = "httpx";
    else if (ci_contains(ua, "python-requests")) label = "requests";
    else if (ci_contains(ua, "aiohttp")) label = "aiohttp";
    else if (ci_contains(ua, "go-http-client")) label = "Go HTTP";
    else if (ci_contains(ua, "undici") || ci_contains(ua, "node/")) label = "Node.js";
    else if (ci_contains(ua, "mozilla/5.0")) label = "Browser";
    if (label) {
        snprintf(out, cap, "%s", label);
        return;
    }
    if (ua[0]) {
        const char *p = ua;
        while (*p == ' ' || *p == '\t') p++;
        size_t n = strcspn(p, " \t;");
        if (n > 0) {
            if (n >= cap) n = cap - 1;
            memcpy(out, p, n);
            out[n] = 0;
            return;
        }
    }
    effective_peer(r, out, cap);
}

static void record_job_stats(App *a, const HttpReq *r, const Job *j, int status, int stream, const char *finish) {
    int p_new = j->n_prompt > j->n_cached ? j->n_prompt - j->n_cached : 0;
    double pre = j->t_first > 0 ? j->t_first - j->t_start : 0.0;
    double gen = j->t_first > 0 && j->t_end > j->t_first ? j->t_end - j->t_first : 0.0;
    double pp_tps = (p_new > 0 && pre > 0.0) ? (p_new / pre) : 0.0;
    double tg_tps = (j->n_gen > 0 && gen > 0.0) ? (j->n_gen / gen) : 0.0;
    int drafted = j->sp_model[1] + j->sp_lookup[1];
    int accepted = j->sp_model[2] + j->sp_lookup[2];
    double mtp_pct = drafted > 0 ? (100.0 * accepted / drafted) : -1.0;
    double total_s = rq_now() - r->t0;

    pthread_mutex_lock(&a->mu);
    a->req_total++;
    if (status == 200) a->req_ok++;
    else a->req_err++;
    a->tok_prompt_total += (unsigned long long)(j->n_prompt > 0 ? j->n_prompt : 0);
    a->tok_cached_total += (unsigned long long)(j->n_cached > 0 ? j->n_cached : 0);
    a->tok_gen_total += (unsigned long long)(j->n_gen > 0 ? j->n_gen : 0);
    if (p_new > 0 && pre > 0.0) a->sum_prefill_s += pre;
    if (j->n_gen > 0 && gen > 0.0) a->sum_gen_s += gen;
    if (drafted > 0) {
        a->sp_drafted_total += (unsigned long long)drafted;
        a->sp_accepted_total += (unsigned long long)accepted;
    }
    if (pp_tps > 0.0) a->last_pp_tps = pp_tps;
    if (tg_tps > 0.0) a->last_tg_tps = tg_tps;
    RecentReq *slot = &a->recent[a->recent_head];
    slot->seq = a->req_total;
    slot->ts = (long long)time(NULL);
    slot->status = status;
    slot->n_prompt = j->n_prompt;
    slot->n_cached = j->n_cached;
    slot->n_gen = j->n_gen;
    slot->stream = stream;
    slot->pp_tps = pp_tps;
    slot->tg_tps = tg_tps;
    slot->mtp_accept_pct = mtp_pct;
    slot->total_s = total_s > 0.0 ? total_s : 0.0;
    snprintf(slot->finish, sizeof(slot->finish), "%s", finish ? finish : "");
    snprintf(slot->model, sizeof(slot->model), "%s", a->model_id);
    if (j->client[0]) snprintf(slot->client, sizeof(slot->client), "%s", j->client);
    else detect_client(r, slot->client, sizeof(slot->client));
    effective_peer(r, slot->peer, sizeof(slot->peer));
    snprintf(slot->ua, sizeof(slot->ua), "%s", r ? r->user_agent : "");
    a->recent_head = (a->recent_head + 1) % RECENT_MAX;
    if (a->recent_n < RECENT_MAX) a->recent_n++;
    pthread_mutex_unlock(&a->mu);
}

static void logline(App *a, HttpReq *r, int status, const Job *j, const char *note) {
    char ts[32];
    time_t t = time(NULL);
    struct tm tm;
    localtime_r(&t, &tm);
    strftime(ts, sizeof(ts), "%Y-%m-%d %H:%M:%S", &tm);
    double now = rq_now();
    char extra[256] = "";
    if (j && j->t_start > 0)
        snprintf(extra, sizeof(extra), " prompt=%d cached=%d completion=%d queue=%.3fs prefill=%.3fs", j->n_prompt, j->n_cached,
                 j->n_gen, j->t_start - j->t_submit, j->t_first > 0 ? j->t_first - j->t_start : 0.0);
    fprintf(stderr, "[%s] %s %s %s %d%s total=%.3fs%s%s\n", ts, r->peer, r->method, r->target, status, extra, now - r->t0,
            note && note[0] ? " " : "", note ? note : "");
    (void)a;
}

// ------------------------------------------------------------------------------------------ errors

static const char *err_type(int status) {
    return status == 401 ? "authentication_error" : status == 404 ? "not_found_error" : status >= 500 ? "server_error" : "invalid_request_error";
}

static void error_json(JBuf *b, int status, const char *msg, const char *param, const char *code) {
    jb_cstr(b, "{\"error\": {\"message\": ");
    jb_strz(b, msg);
    jb_cstr(b, ", \"type\": ");
    jb_strz(b, err_type(status));
    jb_cstr(b, ", \"param\": ");
    if (param) jb_strz(b, param);
    else jb_cstr(b, "null");
    jb_cstr(b, ", \"code\": ");
    if (code && code[0]) jb_strz(b, code);
    else jb_cstr(b, "null");
    jb_cstr(b, "}}");
}

static void send_err(App *a, HttpConn *c, HttpReq *r, int status, const char *msg, const char *param, const char *code) {
    JBuf b = { 0 };
    error_json(&b, status, msg, param, code);
    const char *extra = status == 503 ? "Retry-After: 1\r\n" : status == 401 ? "WWW-Authenticate: Bearer\r\n" : NULL;
    http_respond(c, r, status, "application/json", b.p ? b.p : "", b.n, extra);
    logline(a, r, status, NULL, msg);
    jb_free(&b);
}

// ------------------------------------------------------------------------------------- GET routes

static int model_named(const char *req, size_t n, const char *id) {
    // a request's model names this server's: its id (--name), or a prefix of it that ends where the id has a '-'
    // (qwen3.8-27b-iq3s: also qwen3.8-27b and qwen3.8, not qwen3 nor qwen3.8-2), so a gateway's generic name reaches it
    size_t k = strlen(id);
    return n <= k && !memcmp(req, id, n) && (n == k || (n > 0 && id[n] == '-'));
}

static void model_obj(App *a, JBuf *b) {
    jb_cstr(b, "{\"id\": ");
    jb_strz(b, a->model_id);
    jb_printf(b, ", \"object\": \"model\", \"created\": %lld, \"owned_by\": \"gwenedeg\", \"context_length\": %d, \"max_model_len\": %d}", a->created, a->ctx, a->ctx);
}

static void get_models(App *a, HttpConn *c, HttpReq *r, const char *id) {
    JBuf b = { 0 };
    if (id) {
        if (!model_named(id, strlen(id), a->model_id)) {
            char msg[512];
            snprintf(msg, sizeof(msg), "The model '%.200s' does not exist", id);
            send_err(a, c, r, 404, msg, "model", "model_not_found");
            return;
        }
        model_obj(a, &b);
    } else {
        jb_cstr(&b, "{\"object\": \"list\", \"data\": [");
        model_obj(a, &b);
        jb_cstr(&b, "]}");
    }
    http_respond(c, r, 200, "application/json", b.p, b.n, NULL);
    if (a->verbose) logline(a, r, 200, NULL, NULL);
    jb_free(&b);
}

static void get_health(App *a, HttpConn *c, HttpReq *r) {
    int running = 0, queued = engine_queued(a->eng, &running);
    pthread_mutex_lock(&a->mu);
    int draining = a->draining, accept_new = a->drain_accept_new;
    pthread_mutex_unlock(&a->mu);
    JBuf b = { 0 };
    int st = http_shutting_down() || draining ? 503 : 200;
    jb_printf(&b, "{\"status\": \"%s\", \"model\": ", st == 200 ? "ok" : "shutting down");
    jb_strz(&b, a->model_id);
    jb_printf(&b, ", \"running\": %d, \"queued\": %d", running, queued);
    if (draining) jb_printf(&b, ", \"accept_new\": %s", accept_new ? "true" : "false");
    EngineMem em;
    if (engine_mem(a->eng, &em)) { // (--admit bound / chunk, GiB)
        const double G = 1073741824.0;
        jb_printf(&b, ", \"mem\": {\"budget\": %.4f, \"live\": ", em.budget / G);
        if (em.has_live) jb_printf(&b, "%.4f", em.live / G);
        else jb_cstr(&b, "null");
        jb_printf(&b, ", \"committed\": %.4f, \"resident\": %.4f, \"waiting_for_memory\": %d", em.committed / G, em.resident / G, em.waiting);
        if (em.chunk) jb_printf(&b, ", \"parked\": %d, \"swapped_out\": %d", em.parked, em.swapped);
        if (em.yield) jb_printf(&b, ", \"yielded\": %d", em.yielded);
        jb_cstr(&b, "}");
    }
    jb_cstr(&b, "}");
    http_respond(c, r, st, "application/json", b.p, b.n, NULL);
    if (a->verbose) logline(a, r, st, NULL, NULL);
    jb_free(&b);
}

static void get_ui(App *a, HttpConn *c, HttpReq *r) {
    http_respond(c, r, 200, "text/html; charset=utf-8", (const char *)gwenedeg_ui_html, gwenedeg_ui_html_len,
                 "Cache-Control: no-cache\r\n");
    if (a->verbose) logline(a, r, 200, NULL, NULL);
}

static void get_status(App *a, HttpConn *c, HttpReq *r) {
    int running = 0, queued = engine_queued(a->eng, &running);
    EngineJobSnap jobs[ENGINE_SNAP_MAX];
    int njobs = engine_jobs(a->eng, jobs, ENGINE_SNAP_MAX);
    EngineMem em;
    int has_em = engine_mem(a->eng, &em);
    const double G = 1073741824.0;
    double now = rq_now();
    double rss = process_rss_bytes();
    double avail = rq_mem_available();

    RecentReq rec[RECENT_MAX];
    int rec_n = 0, active_http = 0, draining = 0;
    unsigned long long req_total, req_ok, req_err, tok_p, tok_c, tok_g, sp_d, sp_a;
    double sum_pre, sum_gen, last_pp, last_tg;
    pthread_mutex_lock(&a->mu);
    active_http = a->active;
    draining = a->draining;
    req_total = a->req_total;
    req_ok = a->req_ok;
    req_err = a->req_err;
    tok_p = a->tok_prompt_total;
    tok_c = a->tok_cached_total;
    tok_g = a->tok_gen_total;
    sum_pre = a->sum_prefill_s;
    sum_gen = a->sum_gen_s;
    sp_d = a->sp_drafted_total;
    sp_a = a->sp_accepted_total;
    last_pp = a->last_pp_tps;
    last_tg = a->last_tg_tps;
    rec_n = a->recent_n;
    int start = (a->recent_head - a->recent_n + RECENT_MAX) % RECENT_MAX;
    for (int i = 0; i < rec_n; i++) rec[i] = a->recent[(start + i) % RECENT_MAX];
    pthread_mutex_unlock(&a->mu);

    unsigned long long tok_p_new = tok_p > tok_c ? tok_p - tok_c : 0;
    double avg_pp = (tok_p_new > 0 && sum_pre > 0.0) ? ((double)tok_p_new / sum_pre) : 0.0;
    double avg_tg = (tok_g > 0 && sum_gen > 0.0) ? ((double)tok_g / sum_gen) : 0.0;
    double mtp_pct = sp_d > 0 ? (100.0 * (double)sp_a / (double)sp_d) : 0.0;
    int st = http_shutting_down() || draining ? 503 : 200;

    JBuf b = { 0 };
    jb_printf(&b, "{\"engine\": \"gwenedeg\", \"mode\": \"serve\", \"status\": \"%s\", \"boot_id\": %lld, \"uptime_s\": %.1f, \"isa\": ",
              st == 200 ? "ok" : "shutting down", a->created, rq_now() - a->t_boot);
    jb_strz(&b, gwenedeg_isa_name());
    jb_printf(&b, ", \"threads\": %d, \"model\": {\"id\": ", rq_threads());
    jb_strz(&b, a->model_id);
    jb_printf(&b, ", \"layers\": %d, \"dim\": %d, \"vocab_size\": %d, \"context\": %d, \"ctx_max\": %d, \"kv_type\": ",
              a->info.n_layers, a->info.dim, a->info.vocab_size, a->ctx, a->info.ctx_max);
    jb_strz(&b, a->kv_name);
    jb_cstr(&b, ", \"chat_template\": ");
    jb_strz(&b, rq_chat_name(a->info.chat));
    jb_printf(&b, ", \"repack\": %s, \"weights_gib\": %.3f, \"seq_mem_gib\": %.3f, \"speculative\": {\"enabled\": %s, \"mode\": \"%s\", \"mtp\": %s, \"k\": %d, \"tau\": %.2f, \"lookup\": %d}}",
              a->repack ? "true" : "false", a->weights_gib, a->seq_mem_gib,
              a->spec_mode != SPEC_OFF ? "true" : "false",
              a->spec_mode == SPEC_FIXED ? "fixed" : a->spec_mode == SPEC_AUTO ? "auto" : "off",
              a->draft_mtp ? "true" : "false", a->spec_k, (double)a->spec_tau, a->spec_lookup);
    jb_printf(&b, ", \"queue\": {\"running\": %d, \"queued\": %d, \"active_http\": %d}", running, queued, active_http);
    jb_printf(&b, ", \"memory\": {\"rss_gib\": %.4f, \"avail_gib\": %.4f", rss > 0 ? rss / G : -1.0, avail > 0 ? avail / G : -1.0);
    if (has_em) {
        jb_printf(&b, ", \"admit\": {\"budget\": %.4f, \"live\": ", em.budget / G);
        if (em.has_live) jb_printf(&b, "%.4f", em.live / G);
        else jb_cstr(&b, "null");
        jb_printf(&b, ", \"committed\": %.4f, \"resident\": %.4f, \"waiting_for_memory\": %d, \"parked\": %d, \"swapped_out\": %d}",
                  em.committed / G, em.resident / G, em.waiting, em.parked, em.swapped);
    }
    jb_printf(&b, "}, \"stats\": {\"requests_total\": %llu, \"requests_ok\": %llu, \"requests_err\": %llu, "
                  "\"prompt_tokens\": %llu, \"cached_tokens\": %llu, \"generated_tokens\": %llu, "
                  "\"last_prefill_tps\": %.2f, \"last_decode_tps\": %.2f, \"avg_prefill_tps\": %.2f, \"avg_decode_tps\": %.2f, "
                  "\"mtp_drafted\": %llu, \"mtp_accepted\": %llu, \"mtp_accept_pct\": %.2f}, \"engine_info\": ",
              req_total, req_ok, req_err, tok_p, tok_c, tok_g, last_pp, last_tg, avg_pp, avg_tg, sp_d, sp_a, mtp_pct);
    jb_strz(&b, a->engine_desc);
    jb_cstr(&b, ", \"admit_info\": ");
    jb_strz(&b, a->admit_desc);
    jb_cstr(&b, ", \"recent\": [");
    for (int i = 0; i < rec_n; i++) {
        if (i) jb_cstr(&b, ", ");
        jb_printf(&b, "{\"seq\": %llu, \"ts\": %lld, \"status\": %d, \"model\": ", rec[i].seq, rec[i].ts, rec[i].status);
        jb_strz(&b, rec[i].model);
        jb_cstr(&b, ", \"client\": ");
        jb_strz(&b, rec[i].client);
        jb_cstr(&b, ", \"peer\": ");
        jb_strz(&b, rec[i].peer);
        jb_cstr(&b, ", \"ua\": ");
        jb_strz(&b, rec[i].ua);
        jb_printf(&b, ", \"prompt_n\": %d, \"cache_n\": %d, \"gen_n\": %d, \"stream\": %s, "
                      "\"pp_tps\": %.2f, \"tg_tps\": %.2f, \"mtp_accept_pct\": %.1f, \"total_s\": %.3f, \"finish\": ",
                  rec[i].n_prompt, rec[i].n_cached, rec[i].n_gen, rec[i].stream ? "true" : "false",
                  rec[i].pp_tps, rec[i].tg_tps, rec[i].mtp_accept_pct, rec[i].total_s);
        jb_strz(&b, rec[i].finish);
        jb_cstr(&b, "}");
    }
    jb_cstr(&b, "], \"active_jobs\": [");
    for (int i = 0; i < njobs; i++) {
        const EngineJobSnap *s = &jobs[i];
        int is_pre = !strcmp(s->state, "prefill");
        int is_dec = !strcmp(s->state, "decode");
        double elapsed_s = s->t_start > 0 ? (now - s->t_start) : s->t_submit > 0 ? (now - s->t_submit) : 0.0;
        double queue_s = s->t_submit > 0 ? ((s->t_start > 0 ? s->t_start : now) - s->t_submit) : 0.0;
        double pre_s = (s->t_start > 0) ? ((s->t_first > 0 ? s->t_first : now) - s->t_start) : 0.0;
        double dec_s = (s->t_first > 0 && now > s->t_first) ? (now - s->t_first) : 0.0;
        double pp_tps = (s->prefill_done > 0 && pre_s > 0.05) ? ((double)s->prefill_done / pre_s) : 0.0;
        double tg_tps = (is_dec && s->gen_done > 0 && dec_s > 0.05) ? ((double)s->gen_done / dec_s) : 0.0;
        double pct = s->prefill_total > 0 ? (100.0 * (double)s->prefill_done / (double)s->prefill_total) : (is_pre ? 0.0 : 100.0);
        double eta_s = (is_pre && pp_tps > 0.0 && s->prefill_done < s->prefill_total)
                     ? ((double)(s->prefill_total - s->prefill_done) / pp_tps) : -1.0;
        double mtp_p = s->sp_drafted > 0 ? (100.0 * (double)s->sp_accepted / (double)s->sp_drafted) : -1.0;
        if (i) jb_cstr(&b, ", ");
        jb_printf(&b, "{\"id\": %d, \"slot\": %d, \"state\": ", s->id, s->slot);
        jb_strz(&b, s->state);
        jb_cstr(&b, ", \"model\": ");
        jb_strz(&b, a->model_id);
        jb_cstr(&b, ", \"client\": ");
        jb_strz(&b, s->client);
        jb_printf(&b, ", \"prompt_total\": %d, \"prompt_cached\": %d, \"prefill_done\": %d, \"prefill_total\": %d, "
                      "\"prefill_pct\": %.1f, \"prefill_tps\": %.2f, \"eta_s\": %.1f, "
                      "\"gen_done\": %d, \"gen_max\": %d, \"decode_tps\": %.2f, \"mtp_accept_pct\": %.1f, "
                      "\"elapsed_s\": %.1f, \"queue_s\": %.1f}",
                  s->prompt_total, s->prompt_cached, s->prefill_done, s->prefill_total,
                  pct, pp_tps, eta_s, s->gen_done, s->gen_max, tg_tps, mtp_p,
                  elapsed_s > 0 ? elapsed_s : 0.0, queue_s > 0 ? queue_s : 0.0);
    }
    jb_cstr(&b, "]}");
    http_respond(c, r, 200, "application/json", b.p, b.n, "Cache-Control: no-store\r\n");
    if (a->verbose) logline(a, r, 200, NULL, NULL);
    jb_free(&b);
}

// ------------------------------------------------------------------------------ chat: the request

// (Msg, serve.h: role 0 system, 1 user, 2 assistant, 3 tool; reasoning: Qwen3.8's, or with tools Qwen3.5's too, else NULL)

typedef struct {
    int status;
    char msg[512];
    const char *param, *code;
} ReqErr;

static int bad(ReqErr *e, const char *param, const char *fmt, const char *arg) {
    e->status = 400;
    snprintf(e->msg, sizeof(e->msg), fmt, arg ? arg : "");
    e->param = param;
    return -1;
}

static char *content_text(const Js *c, const char *sep, ReqErr *e) {
    // a message's content: a string, an array of text parts (joined with sep: "\n"; with tools "", as the Qwen3.5 / 3.8
    // templates join them), or null (""); malloc'd
    JBuf b = { 0 };
    if (!c || c->t == JS_NULL) jb_cstr(&b, "");
    else if (c->t == JS_STR) jb_raw(&b, c->s, c->n);
    else if (c->t == JS_ARR) {
        jb_cstr(&b, "");
        for (int i = 0; i < c->n; i++) {
            const Js *p = c->v[i], *ty = json_get(p, "type"), *tx = json_get(p, "text");
            if (!json_str_eq(ty, "text") || !tx || tx->t != JS_STR) {
                jb_free(&b);
                bad(e, "messages", "only text content parts ({\"type\": \"text\", \"text\": ...}) are supported%s", NULL);
                return NULL;
            }
            if (i) jb_cstr(&b, sep);
            jb_raw(&b, tx->s, tx->n);
        }
    } else {
        bad(e, "messages", "message content must be a string or an array of text parts%s", NULL);
        return NULL;
    }
    if (b.oom) { jb_free(&b); bad(e, NULL, "out of memory%s", NULL); return NULL; }
    if (strlen(b.p) != b.n) {
        jb_free(&b);
        bad(e, "messages", "message content must not contain NUL characters%s", NULL);
        return NULL;
    }
    return b.p;
}

static int tok_text(const RqModel *m, const char *a, const char *b, const char *c, RqTokens *out) {
    // the tokens of a + b + c (one piece: the chat template's literal parts around a message)
    size_t n = strlen(a) + strlen(b) + strlen(c);
    char *s = malloc(n + 1);
    if (!s) return RQ_ERR_NOMEM;
    snprintf(s, n + 1, "%s%s%s", a, b, c);
    int e = rq_tokenize(m, s, (long)n, out);
    free(s);
    return e;
}

static const char *after_think(const char *s) {
    // an assistant message as the history keeps it: the text after the last </think>, leading newlines stripped
    for (const char *p; (p = strstr(s, "</think>"));) s = p + 8;
    return s + strspn(s, "\n");
}

static int render38(const RqModel *m, const Msg *msg, int n, int thinking, RqTokens *out) {
    // Qwen3.8's template (gwenedeg.h): the leading system / developer messages merged with "\n" (empty ones skipped) after
    // the effort instruction (parse_chat refused later ones, as its template does); every assistant message in its think
    // form (rq_chat_reply; its reasoning_content, if given, as the reasoning: "<think>" R "</think>" C), after the
    // assistant header of the user turn before it (rq_chat_user_history) or its own; other sequences as render's
    size_t tot = 1;
    int i = 0, e = RQ_OK, open = 0;
    for (; i < n && msg[i].role == 0; i++) tot += strlen(msg[i].text) + 1;
    char *sys = malloc(tot);
    if (!sys) return RQ_ERR_NOMEM;
    sys[0] = 0;
    for (int j = 0; j < i; j++)
        if (msg[j].text[0]) {
            if (sys[0]) strcat(sys, "\n");
            strcat(sys, msg[j].text); // (trimmed by parse_chat)
        }
    e = rq_chat_system(m, sys[0] ? sys : NULL, thinking, out);
    free(sys);
    for (; i < n && e == RQ_OK; i++) {
        const Msg *x = &msg[i];
        if (x->role == 1) {
            if (i == n - 1 || msg[i + 1].role == 2) {
                e = i == n - 1 ? rq_chat_user(m, x->text, thinking, out) : rq_chat_user_history(m, x->text, thinking, out);
                open = 1;
                continue;
            }
            e = tok_text(m, "<|im_start|>user\n", x->text, "<|im_end|>\n", out);
        } else {
            char *t = x->text;
            if (x->reasoning) { // (reasoning_content: the text rq_chat_reply splits back into it and the content)
                size_t l = strlen(x->reasoning) + strlen(x->text) + 16;
                if (!(t = malloc(l))) return RQ_ERR_NOMEM;
                snprintf(t, l, "<think>%s</think>%s", x->reasoning, x->text);
            }
            if (!open) e = tok_text(m, "<|im_start|>assistant\n", "", "", out);
            if (e == RQ_OK) e = rq_chat_reply(m, t, thinking, out);
            if (e == RQ_OK) e = rq_chat_end(m, out);
            if (t != x->text) free(t);
        }
        open = 0;
    }
    if (e == RQ_OK && !open) e = rq_chat_assistant(m, thinking, out);
    return e;
}

static int render(const RqModel *m, int chat, const Msg *msg, int n, int thinking, RqTokens *out) {
    // Qwen3's template in the CLI chat's canonical form (rq_chat_render: [system] then user / assistant
    // turns, the empty think block with thinking off kept in every user turn); other sequences as HF's
    // template renders them: a later system message as a system block, a user message not followed
    // by an assistant one as a plain block, an assistant message not after a user one with its own
    // header; ends with the assistant header (+ empty think block with thinking off). The variants (gwenedeg.h):
    // Instruct-2507 keeps assistant messages verbatim (its template does), no think block anywhere;
    // Thinking-2507's generation prompt opens the think block
    int i = 0, e = RQ_OK, open = 0; // open: the last piece ends with the assistant header
    if (chat == RQ_CHAT_QWEN38) return render38(m, msg, n, thinking, out);
    if (n > 0 && msg[0].role == 0) {
        e = rq_chat_system(m, msg[0].text, thinking, out);
        i = 1;
    }
    for (; i < n && e == RQ_OK; i++) {
        const Msg *x = &msg[i];
        if (x->role == 1) {
            if (i == n - 1 || msg[i + 1].role == 2) { // (answered: the history form, rq_chat_user_history)
                e = i == n - 1 ? rq_chat_user(m, x->text, thinking, out) : rq_chat_user_history(m, x->text, thinking, out);
                open = 1;
                continue;
            }
            e = tok_text(m, "<|im_start|>user\n", x->text, "<|im_end|>\n", out);
        } else if (x->role == 2) {
            const char *t = chat == RQ_CHAT_INSTRUCT ? x->text : after_think(x->text);
            e = open ? rq_tokenize(m, t, -1, out) : tok_text(m, "<|im_start|>assistant\n", t, "", out);
            if (e == RQ_OK) e = rq_chat_end(m, out);
        } else {
            e = tok_text(m, "<|im_start|>system\n", x->text, "<|im_end|>\n", out);
        }
        open = 0;
    }
    if (e == RQ_OK && !open) e = rq_chat_assistant(m, thinking, out);
    return e;
}

typedef struct {
    int stream, include_usage, logprobs, n_msgs;
    int tmode;        // tools, tool messages or earlier tool calls: rendered by tools_render (Qwen3.5 / 3.8)
    char model[256];
    Msg *msgs;
    ConSet *con;
    ToolSet *tools;
    int has_force, force_raw; // force_reply: given; a raw text (force.text) rather than a message
    Msg force;
    const Js *ink_req;  // Inkling-2 (chat INKLING): the request body itself (ink_chat_render takes the
                        // messages / tools / reasoning_effort as sent; the Msg pipeline below is ChatML's)
    int skip_msgs;      // ...: the Msg pipeline skipped (its template does its own validation / rendering)
} Chat;

static void chat_free(Chat *ch) {
    for (int i = 0; i < ch->n_msgs; i++) {
        free(ch->msgs[i].text);
        free(ch->msgs[i].reasoning);
        for (int k = 0; k < ch->msgs[i].ncalls; k++) {
            free(ch->msgs[i].calls[k].name);
            json_free(ch->msgs[i].calls[k].doc);
        }
        free(ch->msgs[i].calls);
    }
    free(ch->msgs);
    free(ch->force.text);
    free(ch->force.reasoning);
    for (int k = 0; k < ch->force.ncalls; k++) {
        free(ch->force.calls[k].name);
        json_free(ch->force.calls[k].doc);
    }
    free(ch->force.calls);
    con_free(ch->con);
    tools_free(ch->tools);
}

static int get_bool(const Js *root, const char *key, int *out, ReqErr *e) {
    const Js *v = json_get(root, key);
    if (!v || v->t == JS_NULL) return 0;
    if (v->t != JS_TRUE && v->t != JS_FALSE) return bad(e, key, "'%s' must be a boolean", key);
    *out = v->t == JS_TRUE;
    return 0;
}

static int get_num(const Js *root, const char *key, double lo, double hi, double *out, ReqErr *e) {
    const Js *v = json_get(root, key);
    if (!v || v->t == JS_NULL) return 0;
    if (v->t != JS_NUM || !(v->num >= lo && v->num <= hi)) {
        char m[160];
        snprintf(m, sizeof(m), "'%s' must be a number in [%g, %g]", key, lo, hi);
        return bad(e, key, "%s", m);
    }
    *out = v->num;
    return 0;
}

static int get_int(const Js *root, const char *key, long long lo, long long hi, long long *out, ReqErr *e) {
    const Js *v = json_get(root, key);
    long long x;
    if (!v || v->t == JS_NULL) return 0;
    if (!json_is_int(v, &x) || x < lo || x > hi) {
        char m[160];
        snprintf(m, sizeof(m), "'%s' must be an integer in [%lld, %lld]", key, lo, hi);
        return bad(e, key, "%s", m);
    }
    *out = x;
    return 0;
}

static int parse_calls(const Js *tc, Msg *x, ReqErr *e) {
    // an assistant message's tool_calls (an array or absent) into x->calls
    if (!tc || tc->t != JS_ARR || tc->n == 0) return 0;
    if (!(x->calls = calloc(tc->n, sizeof(MsgCall)))) return bad(e, NULL, "out of memory%s", NULL);
    for (int k = 0; k < tc->n; k++) {
        const Js *c = tc->v[k], *ty = json_get(c, "type"), *f = json_get(c, "function");
        const Js *nm = json_get(f, "name"), *ar = json_get(f, "arguments");
        if (c->t != JS_OBJ || (ty && ty->t != JS_NULL && !json_str_eq(ty, "function")) || !f || f->t != JS_OBJ)
            return bad(e, "messages", "each tool call must be {\"type\": \"function\", \"function\": {\"name\": ..., \"arguments\": ...}}%s", NULL);
        if (!nm || nm->t != JS_STR || nm->n == 0 || (int)strlen(nm->s) != nm->n)
            return bad(e, "messages", "a tool call's function.name must be a non-empty string%s", NULL);
        MsgCall *mc = &x->calls[x->ncalls++];
        if (!(mc->name = strdup(nm->s))) return bad(e, NULL, "out of memory%s", NULL);
        if (ar && ar->t == JS_STR) { // (OpenAI's form: a JSON text; "" or blank: none)
            char perr[200];
            size_t bl = strspn(ar->s, " \t\r\n");
            if ((int)bl < ar->n) {
                if (!(mc->doc = json_parse(ar->s, ar->n, perr, sizeof(perr))) || json_root(mc->doc)->t != JS_OBJ)
                    return bad(e, "messages", "a tool call's function.arguments must be a JSON object (or its text)%s", NULL);
                mc->args = json_root(mc->doc);
            }
        } else if (ar && ar->t == JS_OBJ) mc->args = ar;
        else if (ar && ar->t != JS_NULL)
            return bad(e, "messages", "a tool call's function.arguments must be a JSON object (or its text)%s", NULL);
    }
    return 0;
}

static int parse_force(App *a, const Js *root, Chat *ch, ReqErr *e) {
    // force_reply (a benchmark hook: scripts/replay_sessions.py): the reply as the model's raw text (a string), or an
    // assistant message (content, reasoning_content, tool_calls; Qwen3.5 / 3.8) that the reply is to be as the template
    // renders it; tokenized in render_req
    const Js *fr = json_get(root, "force_reply");
    if (!fr || fr->t == JS_NULL) return 0;
    ch->has_force = 1;
    if (fr->t == JS_STR) {
        if ((int)strlen(fr->s) != fr->n) return bad(e, "force_reply", "'force_reply' must not contain NUL characters%s", NULL);
        if (!(ch->force.text = strdup(fr->s))) return bad(e, NULL, "out of memory%s", NULL);
        ch->force_raw = 1;
        return 0;
    }
    if (fr->t != JS_OBJ) return bad(e, "force_reply", "'force_reply' must be a string or an assistant message object%s", NULL);
    if (a->info.chat != RQ_CHAT_QWEN35 && a->info.chat != RQ_CHAT_QWEN38 && a->info.chat != RQ_CHAT_INKLING && a->info.chat != RQ_CHAT_MISTRAL5)
        return bad(e, "force_reply", "'force_reply' as a message needs the Qwen3.5 / Qwen3.8 / Inkling templates (a string works with any)%s", NULL);
    const Js *tc = json_get(fr, "tool_calls");
    if (tc && tc->t != JS_NULL && tc->t != JS_ARR) return bad(e, "force_reply", "'tool_calls' must be an array%s", NULL);
    if (parse_calls(tc, &ch->force, e)) return -1;
    if (!(ch->force.text = content_text(json_get(fr, "content"), "", e))) return -1;
    size_t tl;
    const char *t0 = rq_chat_trim(a->m, ch->force.text, &tl);
    memmove(ch->force.text, t0, tl);
    ch->force.text[tl] = 0;
    const Js *rc = json_get(fr, "reasoning_content");
    if (rc && rc->t == JS_STR && !(ch->force.reasoning = content_text(rc, "", e))) return -1;
    if (a->info.chat != RQ_CHAT_INKLING && a->info.chat != RQ_CHAT_MISTRAL5 &&
        ((ch->force.reasoning && strstr(ch->force.reasoning, "</think>")) || (ch->force.reasoning && strstr(ch->force.text, "</think>"))))
        return bad(e, "force_reply", "a reply with reasoning_content must not contain </think>%s", NULL);
    ch->force.role = MSG_ASSISTANT;
    return 0;
}

static int spec_mode_name(const Js *v) {
    return json_str_eq(v, "off") ? SPEC_OFF : json_str_eq(v, "auto") ? SPEC_AUTO : json_str_eq(v, "fixed") ? SPEC_FIXED : -1;
}

static int parse_spec(App *a, const Js *root, Job *j, ReqErr *e) {
    // speculative decoding (an extension; the output is plain decoding's either way): the server's defaults, or the
    // request's "speculative": false / true, "off" / "auto" / "fixed", or {"mode", "k", "tau", "lookup", "lookup_min"}
    // (the fields not given: the server's; true / auto with no source configured: the lookup, 3 guesses)
    j->spec = a->spec_mode;
    j->spec_k = a->spec_k;
    j->spec_tau = a->spec_tau;
    j->spec_lookup = a->spec_lookup;
    j->spec_lmin = a->spec_lmin;
    const Js *sp = json_get(root, "speculative");
    if (!sp || sp->t == JS_NULL) return 0;
    int mode = -1;
    if (sp->t == JS_FALSE) mode = SPEC_OFF;
    else if (sp->t == JS_TRUE) mode = SPEC_AUTO;
    else if (sp->t == JS_STR) mode = spec_mode_name(sp);
    else if (sp->t == JS_OBJ) {
        const Js *m = json_get(sp, "mode");
        long long k = j->spec_k, l = j->spec_lookup, lm = j->spec_lmin;
        double tau = j->spec_tau;
        if (get_int(sp, "k", 0, SPEC_GUESS_MAX, &k, e) || get_int(sp, "lookup", 0, SPEC_GUESS_MAX, &l, e) ||
            get_int(sp, "lookup_min", 0, RQ_LOOKUP_LMAX, &lm, e) || get_num(sp, "tau", 0, 1, &tau, e)) {
            char m2[sizeof(e->msg)];
            snprintf(m2, sizeof(m2), "speculative.%s", e->msg + 1); // ('k' must be ... -> speculative.k' must ...)
            snprintf(e->msg, sizeof(e->msg), "'%.*s", (int)sizeof(e->msg) - 2, m2);
            e->param = "speculative";
            return -1;
        }
        if (lm == 1) return bad(e, "speculative", "'lookup_min' must be 0 (the default) or 2..16%s", NULL);
        if (k > 0 && !a->has_draft) return bad(e, "speculative", "'speculative.k' needs a draft (gwenedeg serve --draft FILE|mtp)%s", NULL);
        j->spec_k = (int)k;
        j->spec_lookup = (int)l;
        j->spec_lmin = (int)lm;
        j->spec_tau = (float)tau;
        mode = m && m->t != JS_NULL ? spec_mode_name(m) : j->spec != SPEC_OFF ? j->spec : SPEC_AUTO;
    }
    if (mode < 0) return bad(e, "speculative", "'speculative' must be a boolean, \"off\", \"auto\", \"fixed\" or an object {mode, k, tau, "
                             "lookup, lookup_min}%s", NULL);
    j->spec = mode;
    if (mode != SPEC_OFF && j->spec_k == 0 && j->spec_lookup == 0 && !(sp->t == JS_OBJ && (json_get(sp, "k") || json_get(sp, "lookup"))))
        j->spec_lookup = 3;
    return 0;
}

static int parse_chat(App *a, const Js *root, Chat *ch, Job *j, ReqErr *e) {
    if (!root || root->t != JS_OBJ) return bad(e, NULL, "the request body must be a JSON object%s", NULL);
    const Js *v = json_get(root, "model");
    if (v && v->t == JS_STR) snprintf(ch->model, sizeof(ch->model), "%s", v->s);
    else snprintf(ch->model, sizeof(ch->model), "%s", a->model_id);

    // messages
    const Js *ms = json_get(root, "messages");
    if (!ms) return bad(e, "messages", "'messages' is required%s", NULL);
    if (ms->t != JS_ARR || ms->n == 0) return bad(e, "messages", "'messages' must be a non-empty array%s", NULL);
    // Inkling-2: its template renders the request itself (roles, contents incl. parts, effort validated there);
    // here only the generic request fields are parsed. thinking = 1: reasoning_content is in the reply whenever
    // the model thinks (the effort decides, not the request), so a multi-turn prompt carries it back for the KV
    if (a->info.chat == RQ_CHAT_INKLING || a->info.chat == RQ_CHAT_MISTRAL5) {
        ch->ink_req = root;
        ch->skip_msgs = 1;
        j->thinking = 1;
    }
    // tool mode (tools_render): tools, a tool message or an earlier tool call; the Qwen3.5 / Qwen3.8 templates only
    int tvar = a->info.chat == RQ_CHAT_QWEN35 || a->info.chat == RQ_CHAT_QWEN38;
    const Js *tools = json_get(root, "tools");
    if (tools && tools->t != JS_NULL && tools->t != JS_ARR) return bad(e, "tools", "'tools' must be an array%s", NULL);
    int ntools = tools && tools->t == JS_ARR ? tools->n : 0;
    ch->tmode = ntools > 0;
    for (int i = 0; i < ms->n; i++) {
        const Js *m = ms->v[i], *role = json_get(m, "role"), *tc = json_get(m, "tool_calls");
        if (json_str_eq(role, "tool") || (json_str_eq(role, "assistant") && tc && tc->t == JS_ARR && tc->n > 0)) ch->tmode = 1;
    }
    if (ch->tmode && !tvar && !ch->skip_msgs) { // (Inkling-2: its template handles tools itself)
        char msg[200];
        snprintf(msg, sizeof(msg), "tools / function calls are supported with the Qwen3.5 and Qwen3.8 chat templates only (this "
                 "model's: %s)", rq_chat_name(a->info.chat));
        return bad(e, ntools > 0 ? "tools" : "messages", "%s", msg);
    }
    const char *sep = ch->tmode ? "" : "\n";
    ch->msgs = calloc(ms->n, sizeof(Msg));
    if (!ch->msgs) return bad(e, NULL, "out of memory%s", NULL);
    for (int i = ch->skip_msgs ? ms->n : 0; i < ms->n; i++) {
        const Js *m = ms->v[i], *role = json_get(m, "role");
        if (!m || m->t != JS_OBJ || !role || role->t != JS_STR) return bad(e, "messages", "each message must be an object with a 'role'%s", NULL);
        int r = json_str_eq(role, "system") || json_str_eq(role, "developer") ? 0 : json_str_eq(role, "user") ? 1 : json_str_eq(role, "assistant") ? 2
              : json_str_eq(role, "tool") && tvar ? 3 : -1;
        if (r < 0) return bad(e, "messages", tvar ? "unsupported message role '%.40s' (system, developer, user, assistant, tool)"
                              : "unsupported message role '%.40s' (system, developer, user, assistant)", role->s);
        const Js *tc = json_get(m, "tool_calls");
        if (tc && tc->t != JS_NULL && (r != 2 || tc->t != JS_ARR)) return bad(e, "messages", "'tool_calls' must be an array, on an assistant message%s", NULL);
        if (parse_calls(tc, &ch->msgs[i], e)) return -1;
        const Js *c = json_get(m, "content");
        if (r != 2 && (!c || c->t == JS_NULL)) return bad(e, "messages", "a %s message needs 'content'", role->s);
        if (!(ch->msgs[i].text = content_text(c, sep, e))) return -1;
        size_t tl; // (Qwen3.5's template trims every message: rq_chat_trim, in place)
        const char *t0 = rq_chat_trim(a->m, ch->msgs[i].text, &tl);
        memmove(ch->msgs[i].text, t0, tl);
        ch->msgs[i].text[tl] = 0;
        ch->msgs[i].role = r;
        ch->n_msgs = i + 1;
        if (a->info.chat == RQ_CHAT_QWEN38 || ch->tmode) { // (its template: system / developer messages first; earlier reasoning kept)
            if (r == 0 && i > 0 && ch->msgs[i - 1].role != 0 && a->info.chat == RQ_CHAT_QWEN38)
                return bad(e, "messages", "system / developer messages must be at the beginning (Qwen3.8's chat template)%s", NULL);
            const Js *rc = json_get(m, "reasoning_content");
            if (r == 2 && rc && rc->t == JS_STR) {
                if (!(ch->msgs[i].reasoning = content_text(rc, sep, e))) return -1;
                if (strstr(ch->msgs[i].reasoning, "</think>") || strstr(ch->msgs[i].text, "</think>"))
                    return bad(e, "messages", "an assistant message with reasoning_content must not contain </think>%s", NULL);
            }
        }
    }
    if (parse_force(a, root, ch, e)) return -1;
    long long n = 1;
    if (get_int(root, "n", 1, 1000000, &n, e)) return -1;
    if (n != 1) return bad(e, "n", "only n = 1 is supported%s", NULL);
    const Js *fns = json_get(root, "functions");
    if (fns && fns->t != JS_NULL) return bad(e, "functions", "functions are not supported (use tools)%s", NULL);
    // tools: tool_choice auto (the default) or none (rendered, the reply not parsed); parallel_tool_calls false: one call
    int parse_calls = ntools > 0;
    const Js *tch = json_get(root, "tool_choice");
    if (tch && tch->t != JS_NULL) {
        if (json_str_eq(tch, "none")) parse_calls = 0;
        else if (!json_str_eq(tch, "auto"))
            return bad(e, "tool_choice", "tool_choice must be \"auto\" or \"none\" (\"required\" and a named function are not supported)%s", NULL);
    }
    if (ntools > 0) {
        if (!ch->skip_msgs) { // (Inkling-2: its template renders the declarations; the reply's calls are
                              // parsed by the reply parser, no ToolSet)
            char terr[300];
            if (!(ch->tools = tools_compile(tools, terr, sizeof(terr)))) return bad(e, "tools", "%s", terr);
            if (parse_calls) j->tools = ch->tools;
        }
        int par = 1;
        if (get_bool(root, "parallel_tool_calls", &par, e)) return -1;
        j->single_call = !par;
        pthread_mutex_lock(&a->mu);
        unsigned long long k = ++a->seq;
        pthread_mutex_unlock(&a->mu);
        j->call_seed = (unsigned long long)time(NULL) * 1000003ULL + k * 0x9e3779b97f4a7c15ULL + (unsigned long long)(rq_now() * 1e6);
    }

    // sampling and limits
    double temp = a->def_temp, topp = a->def_topp;
    long long topk = a->def_topk; // (an extension, as vLLM's / llama.cpp's: -1 or 0 = off)
    if (get_num(root, "temperature", 0, 2, &temp, e) || get_num(root, "top_p", 0, 1, &topp, e) ||
        get_int(root, "top_k", -1, 1 << 30, &topk, e))
        return -1;
    j->temperature = (float)temp;
    j->top_p = (float)topp;
    j->top_k = topk > 0 ? (int)topk : 0;
    long long seed = 0, maxt = 0, maxc = 0;
    int has_seed = json_get(root, "seed") && json_get(root, "seed")->t != JS_NULL;
    if (get_int(root, "seed", -(1LL << 53), 1LL << 53, &seed, e)) return -1;
    pthread_mutex_lock(&a->mu);
    unsigned long long k = ++a->seq;
    pthread_mutex_unlock(&a->mu);
    if (has_seed && seed > 0) j->seed = (unsigned long long)seed; // (as gwenedeg -s: positive seeds as given)
    else {
        unsigned long long x = has_seed ? (unsigned long long)seed : (unsigned long long)time(NULL) * 1000003ULL + k + (unsigned long long)(rq_now() * 1e6);
        x += 0x9e3779b97f4a7c15ULL; // (splitmix64: a nonzero xorshift state)
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        j->seed = (x ^ (x >> 31)) | 1;
    }
    if (get_int(root, "max_tokens", 1, 1LL << 30, &maxt, e) || get_int(root, "max_completion_tokens", 1, 1LL << 30, &maxc, e)) return -1;
    j->max_new = (int)(maxc ? maxc : maxt ? maxt : a->def_max_tokens);
    const Js *stop = json_get(root, "stop");
    if (stop && stop->t != JS_NULL) {
        int ns = stop->t == JS_STR ? 1 : stop->t == JS_ARR ? stop->n : -1;
        if (ns < 0 || ns > 16) return bad(e, "stop", "'stop' must be a string or an array of at most 16 strings%s", NULL);
        j->stop = calloc(ns ? ns : 1, sizeof(char *));
        if (!j->stop) return bad(e, NULL, "out of memory%s", NULL);
        for (int i = 0; i < ns; i++) {
            const Js *s = stop->t == JS_STR ? stop : stop->v[i];
            if (s->t != JS_STR || s->n < 1 || s->n > 256 || (int)strlen(s->s) != s->n)
                return bad(e, "stop", "each stop sequence must be a non-empty string of at most 256 bytes%s", NULL);
            j->stop[j->nstop++] = strdup(s->s);
        }
    }
    if (get_bool(root, "stream", &ch->stream, e) || get_bool(root, "logprobs", &ch->logprobs, e)) return -1;
    const Js *so = json_get(root, "stream_options");
    if (so && so->t == JS_OBJ && get_bool(so, "include_usage", &ch->include_usage, e)) return -1;
    long long tl = -1;
    if (get_int(root, "top_logprobs", 0, 20, &tl, e)) return -1;
    if (tl >= 0 && !ch->logprobs) return bad(e, "top_logprobs", "'top_logprobs' needs 'logprobs': true%s", NULL);
    if (ch->logprobs && ch->stream) return bad(e, "logprobs", "logprobs are not supported with stream%s", NULL);
    j->top_logprobs = ch->logprobs ? (int)(tl > 0 ? tl : 0) : -1;
    int cache = 1;
    if (get_bool(root, "cache_prompt", &cache, e)) return -1;
    j->no_cache = !cache;
    if (parse_spec(a, root, j, e)) return -1;

    // thinking: off unless reasoning_effort low / medium / high / xhigh or chat_template_kwargs.enable_thinking; Qwen3.8
    // (its template): on by default, the effort xhigh (= high), medium or low (RQ_THINK_*), also as
    // chat_template_kwargs.reasoning_effort (the template's variable: over the request's field).
    // Inkling-2: the effort goes into the request's reasoning_effort (any name / number in [0, 0.99], the
    // template's default 0.9 = high when absent) and thinking is 1 (set above)
    int q38 = a->info.chat == RQ_CHAT_QWEN38, thinking = q38, effort = RQ_THINK_ON;
    const Js *ck = json_get(root, "chat_template_kwargs");
    for (int k = ch->skip_msgs ? 2 : 0; k < 2; k++) {
        const Js *re = k == 0 ? json_get(root, "reasoning_effort") : ck && ck->t == JS_OBJ ? json_get(ck, "reasoning_effort") : NULL;
        if (!re || re->t == JS_NULL) continue;
        if (json_str_eq(re, "none") || json_str_eq(re, "minimal")) thinking = 0;
        else if (re->t == JS_STR && rq_chat_effort(re->s) > 0) {
            thinking = 1;
            effort = rq_chat_effort(re->s);
        } else return bad(e, "reasoning_effort", "'reasoning_effort' must be none, minimal, low, medium, high or xhigh%s", NULL);
    }
    if (ck && ck->t == JS_OBJ && get_bool(ck, "enable_thinking", &thinking, e)) return -1;
    if (thinking && q38) thinking = effort;

    // response_format
    const Js *rf = json_get(root, "response_format");
    if (rf && rf->t != JS_NULL) {
        const Js *ty = json_get(rf, "type");
        if (rf->t != JS_OBJ || !ty || ty->t != JS_STR) return bad(e, "response_format", "'response_format' must be an object with a 'type'%s", NULL);
        if (json_str_eq(ty, "json_schema")) {
            if (j->tools) return bad(e, "response_format", "response_format json_schema cannot be combined with tools (tool_choice none: it can)%s", NULL);
            const Js *js = json_get(rf, "json_schema"), *sc = js ? json_get(js, "schema") : NULL;
            if (!sc) return bad(e, "response_format", "response_format json_schema needs json_schema.schema%s", NULL);
            char err[400];
            if (!(ch->con = con_compile(sc, err, sizeof(err))))
                return bad(e, "response_format", "unsupported json_schema: %s (gwenedeg serve constrains the output only to schemas "
                           "with a finite set of outputs: enum, const, boolean, null, bounded integer, objects of those)", err);
            j->con = ch->con;
            thinking = 0; // (a constrained reply has no reasoning block; Thinking-2507: the empty think block)
        } else if (json_str_eq(ty, "json_object")) {
            return bad(e, "response_format", "response_format json_object is not supported: use json_schema with a schema that "
                       "has a finite set of outputs (enum, const, boolean, objects of those)%s", NULL);
        } else if (!json_str_eq(ty, "text")) {
            return bad(e, "response_format", "unknown response_format type '%.40s'", ty->s);
        }
    }
    // the template variant: Instruct-2507 never thinks, Thinking-2507 always (but under a constraint)
    if (a->info.chat == RQ_CHAT_INSTRUCT) thinking = 0;
    else if (a->info.chat == RQ_CHAT_THINKING && !j->con) thinking = 1;
    j->thinking = ch->skip_msgs ? 1 : thinking; // (Inkling-2: always; its reply decides whether to think)
    return 0;
}

// ------------------------------------------------------------------------------ chat: the response

static void chunk_head(App *a, JBuf *b, const char *id, const Chat *ch) {
    jb_printf(b, "data: {\"id\": \"%s\", \"object\": \"chat.completion.chunk\", \"created\": %lld, \"model\": ", id, (long long)time(NULL));
    jb_strz(b, ch->model);
    jb_cstr(b, ", \"system_fingerprint\": \"gwenedeg\", \"choices\": [");
    (void)a;
}

static void usage_json(JBuf *b, const Job *j) {
    jb_printf(b, "{\"prompt_tokens\": %d, \"completion_tokens\": %d, \"total_tokens\": %d, "
              "\"prompt_tokens_details\": {\"cached_tokens\": %d}}", j->n_prompt, j->n_gen, j->n_prompt + j->n_gen, j->n_cached);
}

static void timings_json(JBuf *b, const Job *j) {
    // llama.cpp's "timings" (prompt_n: the tokens prefilled, cache_n: reused; with speculation draft_n / draft_n_accepted:
    // the guesses verified and accepted) and gwenedeg's: the slot, its length at admission and its common prefix with the
    // prompt (so a rollback to a checkpoint shows as common_tokens > cache_n); "speculative": the decode passes, per source
    // (the draft model, the prompt lookup) the passes with guesses, the guesses and the accepted ones, the draft's rows (an
    // MTP view: its guesses' and its follow passes'), and with --draft mtp the view's rows that took zeros for an unknown
    // hidden state (mtp_approx)
    double pre = j->t_first > 0 ? j->t_first - j->t_start : 0, gen = j->t_first > 0 && j->t_end > j->t_first ? j->t_end - j->t_first : 0;
    jb_printf(b, "{\"prompt_n\": %d, \"prompt_ms\": %.3f, \"predicted_n\": %d, \"predicted_ms\": %.3f, \"cache_n\": %d, \"slot\": %d, "
              "\"slot_tokens\": %d, \"common_tokens\": %d, \"copied\": %s, \"queue_ms\": %.3f", j->n_prompt - j->n_cached, pre * 1e3, j->n_gen,
              gen * 1e3, j->n_cached, j->slot, j->n_slot, j->n_common, j->copied ? "true" : "false",
              j->t_start > 0 ? (j->t_start - j->t_submit) * 1e3 : 0.0);
    if (j->lease > 0) jb_printf(b, ", \"mem_wait_ms\": %.3f, \"lease_gib\": %.4f", j->mem_wait * 1e3, j->lease / 1073741824.0); // (--admit bound)
    if (j->chunked) // (--admit chunk)
        jb_printf(b, ", \"renewals\": %d, \"paused_ms\": %.3f, \"swaps\": %d, \"swap_ms\": %.3f, \"yields\": %d", j->renewals, j->paused * 1e3,
                  j->swaps, j->swapped * 1e3, j->yields);
    if (j->spec != SPEC_OFF) {
        jb_printf(b, ", \"draft_n\": %d, \"draft_n_accepted\": %d, \"speculative\": {\"mode\": \"%s\", \"passes\": %d, \"model\": "
                  "{\"passes\": %d, \"drafted\": %d, \"accepted\": %d}, \"lookup\": {\"passes\": %d, \"drafted\": %d, \"accepted\": %d}, "
                  "\"draft_rows\": %d, \"refed\": %d", j->sp_model[1] + j->sp_lookup[1], j->sp_model[2] + j->sp_lookup[2],
                  j->spec == SPEC_FIXED ? "fixed" : "auto", j->sp_passes, j->sp_model[0], j->sp_model[1], j->sp_model[2], j->sp_lookup[0],
                  j->sp_lookup[1], j->sp_lookup[2], j->sp_draft_rows, j->sp_refed);
        if (j->sp_mtp_approx >= 0) jb_printf(b, ", \"mtp_approx\": %d", j->sp_mtp_approx); // (--draft mtp)
        jb_cstr(b, "}");
    }
    jb_cstr(b, "}");
}

static const char *finish_name(const Job *j) {
    return j->finish == FINISH_LENGTH ? "length" : j->calls.n > 0 ? "tool_calls" : "stop";
}

static void tool_calls_json(JBuf *b, const Job *j, int from, int stream) {
    // "tool_calls": [...] items from..n (stream: with their index)
    jb_cstr(b, "\"tool_calls\": [");
    for (int i = from; i < j->calls.n; i++) {
        if (i > from) jb_cstr(b, ", ");
        if (stream) jb_printf(b, "{\"index\": %d, ", i);
        else jb_cstr(b, "{");
        jb_cstr(b, j->calls.v[i]);
        jb_cstr(b, "}");
    }
    jb_cstr(b, "]");
}

static void wait_job(HttpConn *c, Job *j, double *next_check) {
    // (under the job's lock) wait for news; every 100 ms: a client that went away cancels the job
    job_wait(j, 0.1);
    double now = rq_now();
    if (now < *next_check) return;
    *next_check = now + 0.1;
    job_unlock(j);
    int gone = http_peer_gone(c);
    job_lock(j);
    if (gone) __atomic_store_n(&j->cancel, 1, __ATOMIC_RELEASE);
}

static double sse_keepalive = 15; // seconds without a chunk before an SSE comment line (": keep-alive"; env GWENEDEG_SSE_KEEPALIVE)

static void run_stream(App *a, HttpConn *c, HttpReq *r, Chat *ch, Job *j, const char *id) {
    JBuf b = { 0 };
    size_t sent_c = 0, sent_r = 0;
    int status = 200, sent_t = 0;
    double next_check = 0;
    http_stream_start(c, r, 200, "text/event-stream");
    chunk_head(a, &b, id, ch);
    jb_cstr(&b, "{\"index\": 0, \"delta\": {\"role\": \"assistant\", \"content\": \"\"}, \"logprobs\": null, \"finish_reason\": null}]");
    if (ch->include_usage) jb_cstr(&b, ", \"usage\": null");
    jb_cstr(&b, "}\n\n");
    if (http_stream_write(c, b.p, b.n)) __atomic_store_n(&j->cancel, 1, __ATOMIC_RELEASE);
    double last = rq_now();
    job_lock(j);
    for (;;) {
        int done = j->state == JOB_DONE;
        if (!done && rq_now() - last > sse_keepalive) { // (a long queue wait or prefill: an SSE comment, so that clients'
            job_unlock(j);                               // idle timeouts, e.g. pi's 300 s, do not end the stream)
            if (http_stream_write(c, ": keep-alive\n\n", 14)) __atomic_store_n(&j->cancel, 1, __ATOMIC_RELEASE);
            last = rq_now();
            job_lock(j);
            continue;
        }
        if (j->content.n > sent_c || j->reasoning.n > sent_r) {
            jb_reset(&b);
            chunk_head(a, &b, id, ch);
            jb_cstr(&b, "{\"index\": 0, \"delta\": {");
            if (j->reasoning.n > sent_r) {
                jb_cstr(&b, "\"reasoning_content\": ");
                jb_str(&b, j->reasoning.p + sent_r, j->reasoning.n - sent_r);
                sent_r = j->reasoning.n;
            }
            if (j->content.n > sent_c) {
                if (b.p[b.n - 1] != '{') jb_cstr(&b, ", ");
                jb_cstr(&b, "\"content\": ");
                jb_str(&b, j->content.p + sent_c, j->content.n - sent_c);
                sent_c = j->content.n;
            }
            jb_cstr(&b, "}, \"logprobs\": null, \"finish_reason\": null}]");
            if (ch->include_usage) jb_cstr(&b, ", \"usage\": null");
            jb_cstr(&b, "}\n\n");
            job_unlock(j);
            if (http_stream_write(c, b.p, b.n)) __atomic_store_n(&j->cancel, 1, __ATOMIC_RELEASE);
            last = rq_now();
            job_lock(j);
            continue;
        }
        if (j->calls.n > sent_t) { // (each call whole in one delta, after the content before it)
            jb_reset(&b);
            chunk_head(a, &b, id, ch);
            jb_cstr(&b, "{\"index\": 0, \"delta\": {");
            tool_calls_json(&b, j, sent_t, 1);
            sent_t = j->calls.n;
            jb_cstr(&b, "}, \"logprobs\": null, \"finish_reason\": null}]");
            if (ch->include_usage) jb_cstr(&b, ", \"usage\": null");
            jb_cstr(&b, "}\n\n");
            job_unlock(j);
            if (http_stream_write(c, b.p, b.n)) __atomic_store_n(&j->cancel, 1, __ATOMIC_RELEASE);
            last = rq_now();
            job_lock(j);
            continue;
        }
        if (done) break;
        wait_job(c, j, &next_check);
    }
    jb_reset(&b);
    if (j->status) {
        status = j->status;
        jb_cstr(&b, "data: ");
        error_json(&b, j->status, j->errmsg, NULL, j->errcode);
        jb_cstr(&b, "\n\n");
    } else {
        chunk_head(a, &b, id, ch);
        jb_printf(&b, "{\"index\": 0, \"delta\": {}, \"logprobs\": null, \"finish_reason\": \"%s\"}]", finish_name(j));
        if (ch->include_usage) jb_cstr(&b, ", \"usage\": null");
        jb_cstr(&b, "}\n\n");
        if (ch->include_usage) {
            chunk_head(a, &b, id, ch);
            jb_cstr(&b, "], \"usage\": ");
            usage_json(&b, j);
            jb_cstr(&b, ", \"timings\": ");
            timings_json(&b, j);
            jb_cstr(&b, "}\n\n");
        }
    }
    jb_cstr(&b, "data: [DONE]\n\n");
    record_job_stats(a, r, j, status, 1, status != 200 ? "error" : finish_name(j));
    job_unlock(j);
    if (!http_stream_write(c, b.p, b.n)) http_stream_end(c);
    logline(a, r, status, j, status != 200 ? j->errmsg : "stream");
    jb_free(&b);
}

static void run_once(App *a, HttpConn *c, HttpReq *r, Chat *ch, Job *j, const char *id) {
    double next_check = 0;
    job_lock(j);
    while (j->state != JOB_DONE) wait_job(c, j, &next_check);
    job_unlock(j);
    if (j->status) {
        record_job_stats(a, r, j, j->status, 0, j->status == 499 ? "cancel" : "error");
        if (j->status == 499) { // (nobody to answer)
            logline(a, r, 499, j, j->errmsg);
            r->keep_alive = 0;
            return;
        }
        JBuf b = { 0 };
        error_json(&b, j->status, j->errmsg, NULL, j->errcode);
        http_respond(c, r, j->status, "application/json", b.p, b.n, j->status == 503 ? "Retry-After: 1\r\n" : NULL);
        logline(a, r, j->status, j, j->errmsg);
        jb_free(&b);
        return;
    }
    JBuf b = { 0 };
    jb_printf(&b, "{\"id\": \"%s\", \"object\": \"chat.completion\", \"created\": %lld, \"model\": ", id, (long long)time(NULL));
    jb_strz(&b, ch->model);
    jb_cstr(&b, ", \"system_fingerprint\": \"gwenedeg\", \"choices\": [{\"index\": 0, \"message\": {\"role\": \"assistant\", \"content\": ");
    if (j->calls.n > 0 && j->content.n == 0) jb_cstr(&b, "null"); // (as OpenAI: only tool calls)
    else jb_str(&b, j->content.p ? j->content.p : "", j->content.n);
    if (j->thinking) {
        jb_cstr(&b, ", \"reasoning_content\": ");
        jb_str(&b, j->reasoning.p ? j->reasoning.p : "", j->reasoning.n);
    }
    if (j->calls.n > 0) {
        jb_cstr(&b, ", ");
        tool_calls_json(&b, j, 0, 0);
    }
    jb_cstr(&b, "}, \"logprobs\": ");
    if (j->top_logprobs >= 0) {
        jb_cstr(&b, "{\"content\": [");
        if (j->logprobs.n) jb_raw(&b, j->logprobs.p, j->logprobs.n);
        jb_cstr(&b, "]}");
    } else
        jb_cstr(&b, "null");
    jb_printf(&b, ", \"finish_reason\": \"%s\"}], \"usage\": ", finish_name(j));
    usage_json(&b, j);
    jb_cstr(&b, ", \"timings\": ");
    timings_json(&b, j);
    jb_cstr(&b, "}");
    if (b.oom) {
        jb_free(&b);
        send_err(a, c, r, 500, "out of memory", NULL, NULL);
        return;
    }
    http_respond(c, r, 200, "application/json", b.p, b.n, NULL);
    record_job_stats(a, r, j, 200, 0, finish_name(j));
    if (a->verbose) fprintf(stderr, "[response] %s %.*s\n", r->peer, (int)(b.n < 65536 ? b.n : 65536), b.p);
    logline(a, r, 200, j, finish_name(j));
    jb_free(&b);
}

static int render_req(App *a, Chat *ch, Job *j, ReqErr *e) {
    // the prompt: ink_chat_render for Inkling-2 (the request body as sent), tools_render in tool mode, else
    // render; 0, or -1 with the error in e
    char msg[400] = "";
    char ierr[300] = "";
    int rc;
    JBuf it = { 0 };
    if (ch->skip_msgs) {
        rc = (a->info.chat == RQ_CHAT_MISTRAL5 ? m5_chat_render(ch->ink_req, &it, ierr, sizeof(ierr))
                                               : ink_chat_render(ch->ink_req, &it, ierr, sizeof(ierr))) ? RQ_ERR_ARG : RQ_OK;
        if (rc == RQ_OK && it.oom) rc = RQ_ERR_NOMEM;
        if (rc == RQ_OK) rc = rq_tokenize(a->m, it.p, (long)it.n, &j->prompt);
    } else
        rc = ch->tmode ? tools_render(a->m, a->info.chat, ch->tools, ch->msgs, ch->n_msgs, j->thinking, &j->prompt, msg, sizeof(msg))
                       : render(a->m, a->info.chat, ch->msgs, ch->n_msgs, j->thinking, &j->prompt);
    if (rc == RQ_OK && ch->has_force) { // (force_reply: its tokens, as one text after the prompt)
        if (j->con || j->top_logprobs >= 0) { jb_free(&it); return bad(e, "force_reply", "'force_reply' cannot be combined with json_schema or logprobs%s", NULL); }
        JBuf t = { 0 };
        if (ch->force_raw) jb_cstr(&t, ch->force.text);
        else if (ch->skip_msgs) rc = a->info.chat == RQ_CHAT_MISTRAL5 ? m5_reply_text(&ch->force, &t) : ink_reply_text(&ch->force, &t);
        else rc = tools_reply_text(a->m, a->info.chat, &ch->force, j->thinking, &t);
        if (rc == RQ_OK && t.oom) rc = RQ_ERR_NOMEM;
        if (rc == RQ_OK && t.n > 0) rc = rq_tokenize(a->m, t.p, (long)t.n, &j->force);
        jb_free(&t);
    }
    jb_free(&it);
    if (rc == RQ_OK) return 0;
    e->status = rc == RQ_ERR_NOMEM ? 500 : 400;
    if (msg[0]) snprintf(e->msg, sizeof(e->msg), "%s", msg);
    else if (ierr[0]) snprintf(e->msg, sizeof(e->msg), "%s", ierr);
    else snprintf(e->msg, sizeof(e->msg), "cannot render the conversation: %s", rq_strerror(rc));
    e->param = "messages";
    return -1;
}

int serve_render(RqModel *m, const Js *body, RqTokens *out, int *thinking, char *err, size_t errlen) {
    App a;
    memset(&a, 0, sizeof(a));
    pthread_mutex_init(&a.mu, NULL);
    a.m = m;
    rq_model_info(m, &a.info);
    a.def_temp = a.def_topp = 1;
    snprintf(a.model_id, sizeof(a.model_id), "render");
    Chat ch;
    memset(&ch, 0, sizeof(ch));
    ReqErr e;
    memset(&e, 0, sizeof(e));
    Job *j = job_new();
    int rc = RQ_ERR_NOMEM;
    if (j) {
        rc = parse_chat(&a, body, &ch, j, &e) == 0 && render_req(&a, &ch, j, &e) == 0 ? RQ_OK : RQ_ERR_ARG;
        if (rc == RQ_OK) rc = rq_tokens_push(out, j->prompt.v, j->prompt.n);
        else snprintf(err, errlen, "%s", e.msg);
        *thinking = j->thinking;
    }
    chat_free(&ch);
    job_release(j);
    pthread_mutex_destroy(&a.mu);
    return rc;
}

static void post_chat_run(App *a, HttpConn *c, HttpReq *r) {
    char err[300];
    if (a->verbose) fprintf(stderr, "[request] %s %s %.*s\n", r->peer, r->target, (int)(r->body_len < 65536 ? r->body_len : 65536), r->body ? r->body : "");
    JsDoc *doc = json_parse(r->body ? r->body : "", r->body_len, err, sizeof(err));
    if (!doc) {
        char msg[400];
        snprintf(msg, sizeof(msg), "invalid JSON in the request body: %s", err);
        send_err(a, c, r, 400, msg, NULL, "invalid_json");
        return;
    }
    // the request's model: absent (or null) for the served one, else its id (--name) or a prefix of it ending at a '-'
    // (model_named); render (serve_render) does not check it
    const Js *mv = json_get(json_root(doc), "model");
    if (mv && mv->t != JS_NULL && !(mv->t == JS_STR && model_named(mv->s, (size_t)mv->n, a->model_id))) {
        char msg[512];
        int str = mv->t == JS_STR;
        if (str) snprintf(msg, sizeof(msg), "The model '%.200s' does not exist (this server's: '%.200s')", mv->s, a->model_id);
        else snprintf(msg, sizeof(msg), "'model' must be a string (this server's: '%.200s')", a->model_id);
        json_free(doc);
        if (str) send_err(a, c, r, 404, msg, "model", "model_not_found");
        else send_err(a, c, r, 400, msg, "model", NULL);
        return;
    }
    Chat ch;
    memset(&ch, 0, sizeof(ch));
    ReqErr e;
    memset(&e, 0, sizeof(e));
    Job *j = job_new();
    if (!j) {
        json_free(doc);
        send_err(a, c, r, 500, "out of memory", NULL, NULL);
        return;
    }
    if (parse_chat(a, json_root(doc), &ch, j, &e) == 0 && render_req(a, &ch, j, &e) == 0) {
        if (j->prompt.n >= a->ctx) {
            e.status = 400;
            snprintf(e.msg, sizeof(e.msg), "This model's maximum context length is %d tokens. However, your messages resulted in %d tokens.", a->ctx,
                     j->prompt.n);
            e.param = "messages";
            e.code = "context_length_exceeded";
        } else {
            int room = a->ctx - j->prompt.n;
            if (j->max_new <= 0 || j->max_new > room) j->max_new = room;
            j->deadline = a->timeout > 0 ? rq_now() + a->timeout : 0;
        }
    }
    json_free(doc);
    if (e.status) {
        send_err(a, c, r, e.status, e.msg, e.param, e.code);
        chat_free(&ch);
        job_release(j);
        return;
    }
    detect_client(r, j->client, sizeof(j->client));
    int q = engine_submit(a->eng, j);
    if (q) {
        char msg[200];
        int running = 0, queued = engine_queued(a->eng, &running);
        if (q == -1) snprintf(msg, sizeof(msg), "server overloaded: %d requests queued, try again later", queued);
        send_err(a, c, r, 503, q == -1 ? msg : "the server is shutting down", NULL, q == -1 ? "overloaded" : "shutting_down");
        chat_free(&ch);
        job_release(j);
        return;
    }
    char id[64];
    pthread_mutex_lock(&a->mu);
    snprintf(id, sizeof(id), "chatcmpl-%llx%08llx", (unsigned long long)a->created, ++a->seq);
    pthread_mutex_unlock(&a->mu);
    if (ch.stream) run_stream(a, c, r, &ch, j, id);
    else run_once(a, c, r, &ch, j, id);
    chat_free(&ch); // (the engine is done with the job: its constraint can go)
    job_release(j);
}

static void post_chat(App *a, HttpConn *c, HttpReq *r) {
    // Admission and the drain monitor's idle transition use the same mutex. Thus a request either enters
    // before the transition (and is counted), or observes the closed gate; no request can slip in at zero.
    pthread_mutex_lock(&a->mu);
    int reject = http_shutting_down() || (a->draining && !a->drain_accept_new);
    if (!reject) a->active++;
    pthread_mutex_unlock(&a->mu);
    if (reject) {
        send_err(a, c, r, 503, "the server is shutting down", NULL, "shutting_down");
        return;
    }
    post_chat_run(a, c, r);
    pthread_mutex_lock(&a->mu);
    a->active--;
    pthread_cond_broadcast(&a->cv);
    pthread_mutex_unlock(&a->mu);
}

static void post_shutdown(App *a, HttpConn *c, HttpReq *r) {
    int accept_new = 1;
    if (r->body_len) {
        char err[300];
        JsDoc *doc = json_parse(r->body, r->body_len, err, sizeof(err));
        if (!doc) {
            char msg[400];
            snprintf(msg, sizeof(msg), "invalid JSON in the request body: %s", err);
            send_err(a, c, r, 400, msg, NULL, "invalid_json");
            return;
        }
        const Js *v = json_get(json_root(doc), "accept_new");
        if (v && v->t != JS_FALSE && v->t != JS_TRUE) {
            json_free(doc);
            send_err(a, c, r, 400, "'accept_new' must be a boolean", "accept_new", NULL);
            return;
        }
        if (v) accept_new = v->t == JS_TRUE;
        json_free(doc);
    }
    pthread_mutex_lock(&a->mu);
    // Repeated calls are idempotent, except that accept_new=false may tighten an earlier drain. It cannot
    // be reopened: a switch that has stopped admission must not hang on new direct traffic indefinitely.
    if (a->draining && !a->drain_accept_new) accept_new = 0;
    a->draining = 1;
    a->drain_accept_new = accept_new;
    pthread_cond_broadcast(&a->cv);
    pthread_mutex_unlock(&a->mu);
    JBuf b = { 0 };
    jb_printf(&b, "{\"status\": \"shutting down\", \"accept_new\": %s}", accept_new ? "true" : "false");
    http_respond(c, r, 202, "application/json", b.p, b.n, NULL);
    if (a->verbose) logline(a, r, 202, NULL, NULL);
    jb_free(&b);
}

static void *drain_main(void *arg) {
    App *a = arg;
    pthread_mutex_lock(&a->mu);
    for (;;) {
        while (!a->draining && !a->drain_exit) pthread_cond_wait(&a->cv, &a->mu);
        if (a->drain_exit || http_shutting_down()) break;
        if (a->draining && !a->active) {
            // Set the HTTP gate while still holding mu, before waking any would-be chat admission.
            http_shutdown();
            break;
        }
        pthread_cond_wait(&a->cv, &a->mu);
    }
    pthread_mutex_unlock(&a->mu);
    return NULL;
}

// ------------------------------------------------------------------------------ Anthropic Messages API

static const char *anthropic_err_type(int status) {
    return status == 401 ? "authentication_error" : status == 404 ? "not_found_error" : status == 429 ? "rate_limit_error"
         : status == 503 ? "overloaded_error" : status >= 500 ? "api_error" : "invalid_request_error";
}

static void anthropic_err_json(JBuf *b, int status, const char *msg) {
    jb_cstr(b, "{\"type\": \"error\", \"error\": {\"type\": ");
    jb_strz(b, anthropic_err_type(status));
    jb_cstr(b, ", \"message\": ");
    jb_strz(b, msg ? msg : "error");
    jb_cstr(b, "}}");
}

static void send_anthropic_err(App *a, HttpConn *c, HttpReq *r, int status, const char *msg) {
    JBuf b = { 0 };
    anthropic_err_json(&b, status, msg);
    const char *extra = status == 503 ? "Retry-After: 1\r\n" : NULL;
    http_respond(c, r, status, "application/json", b.p ? b.p : "", b.n, extra);
    logline(a, r, status, NULL, msg);
    jb_free(&b);
}

static const char *anthropic_stop_reason(const Job *j) {
    return j->calls.n > 0 ? "tool_use" : j->finish == FINISH_LENGTH ? "max_tokens" : "end_turn";
}

static int anthropic_push_msg(Chat *ch, int *cap, int role, char *text, Msg **out_msg) {
    if (ch->n_msgs >= *cap) {
        int ncap = *cap ? *cap * 2 : 8;
        Msg *nm = realloc(ch->msgs, (size_t)ncap * sizeof(Msg));
        if (!nm) { free(text); return -1; }
        ch->msgs = nm;
        *cap = ncap;
    }
    Msg *m = &ch->msgs[ch->n_msgs++];
    memset(m, 0, sizeof(*m));
    m->role = role;
    m->text = text;
    if (out_msg) *out_msg = m;
    return 0;
}

static int anthropic_text_blocks(const Js *v, const char *sep, JBuf *out, ReqErr *e) {
    if (!v || v->t == JS_NULL) return 0;
    if (v->t == JS_STR) {
        if ((int)strlen(v->s) != v->n) return bad(e, "messages", "content must not contain NUL characters%s", NULL);
        jb_raw(out, v->s, v->n);
        return out->oom ? bad(e, NULL, "out of memory%s", NULL) : 0;
    }
    if (v->t != JS_ARR) return bad(e, "messages", "content must be a string or an array of blocks%s", NULL);
    int any = 0;
    for (int i = 0; i < v->n; i++) {
        const Js *bl = v->v[i], *ty = json_get(bl, "type");
        if (!bl || bl->t != JS_OBJ || !ty || ty->t != JS_STR) continue;
        if (json_str_eq(ty, "text")) {
            const Js *tx = json_get(bl, "text");
            if (!tx || tx->t != JS_STR) return bad(e, "messages", "text block must have string 'text'%s", NULL);
            if ((int)strlen(tx->s) != tx->n) return bad(e, "messages", "content must not contain NUL characters%s", NULL);
            if (any && sep && *sep) jb_cstr(out, sep);
            jb_raw(out, tx->s, tx->n);
            any = 1;
        }
    }
    return out->oom ? bad(e, NULL, "out of memory%s", NULL) : 0;
}

static void trim_inplace(const RqModel *m, char *s) {
    if (!s) return;
    size_t tl;
    const char *t0 = rq_chat_trim(m, s, &tl);
    memmove(s, t0, tl);
    s[tl] = 0;
}

static ToolSet *anthropic_compile_tools(const Js *tools, char *err, size_t errlen) {
    // Convert Anthropic tools [{name, description?, input_schema?}] -> OpenAI tools array and reuse tools_compile.
    // Built-in server tools without input_schema (e.g. web_search_20250305) are skipped gracefully.
    JBuf b = { 0 };
    jb_cstr(&b, "[");
    int count = 0;
    for (int i = 0; i < tools->n; i++) {
        const Js *t = tools->v[i];
        if (!t || t->t != JS_OBJ) continue;
        const Js *nm = json_get(t, "name"), *sc = json_get(t, "input_schema");
        if (!nm || nm->t != JS_STR || nm->n == 0 || !sc || sc->t != JS_OBJ) continue;
        const Js *desc = json_get(t, "description");
        if (count++) jb_cstr(&b, ", ");
        jb_cstr(&b, "{\"type\": \"function\", \"function\": {\"name\": ");
        jb_str(&b, nm->s, (size_t)nm->n);
        if (desc && desc->t == JS_STR) {
            jb_cstr(&b, ", \"description\": ");
            jb_str(&b, desc->s, (size_t)desc->n);
        }
        jb_cstr(&b, ", \"parameters\": ");
        py_json(&b, sc);
        jb_cstr(&b, "}}");
    }
    jb_cstr(&b, "]");
    if (b.oom) { jb_free(&b); snprintf(err, errlen, "out of memory"); return NULL; }
    if (count == 0) { jb_free(&b); return NULL; }
    char perr[200];
    JsDoc *tdoc = json_parse(b.p, b.n, perr, sizeof(perr));
    jb_free(&b);
    if (!tdoc) { snprintf(err, errlen, "internal tool translation error: %s", perr); return NULL; }
    ToolSet *ts = tools_compile(json_root(tdoc), err, errlen);
    json_free(tdoc);
    return ts;
}

static int parse_anthropic(App *a, const Js *root, Chat *ch, Job *j, ReqErr *e) {
    if (!root || root->t != JS_OBJ) return bad(e, NULL, "the request body must be a JSON object%s", NULL);
    const Js *v = json_get(root, "model");
    if (v && v->t == JS_STR && v->n > 0) snprintf(ch->model, sizeof(ch->model), "%s", v->s);
    else snprintf(ch->model, sizeof(ch->model), "%s", a->model_id);

    const Js *ms = json_get(root, "messages");
    if (!ms || ms->t != JS_ARR || ms->n == 0) return bad(e, "messages", "'messages' must be a non-empty array%s", NULL);

    int tvar = a->info.chat == RQ_CHAT_QWEN35 || a->info.chat == RQ_CHAT_QWEN38;
    const Js *tools = json_get(root, "tools");
    if (tools && tools->t != JS_NULL && tools->t != JS_ARR) return bad(e, "tools", "'tools' must be an array%s", NULL);
    int has_custom_tools = 0;
    for (int i = 0; tools && tools->t == JS_ARR && i < tools->n; i++) {
        const Js *t = tools->v[i];
        if (t && t->t == JS_OBJ && json_get(t, "name") && json_get(t, "input_schema")) has_custom_tools = 1;
    }
    int has_tool_blocks = 0;
    for (int i = 0; i < ms->n && !has_tool_blocks; i++) {
        const Js *c = json_get(ms->v[i], "content");
        if (!c || c->t != JS_ARR) continue;
        for (int k = 0; k < c->n; k++) {
            const Js *ty = json_get(c->v[k], "type");
            if (json_str_eq(ty, "tool_use") || json_str_eq(ty, "tool_result")) { has_tool_blocks = 1; break; }
        }
    }
    ch->tmode = has_custom_tools || has_tool_blocks;
    if (ch->tmode && !tvar) {
        char msg[200];
        snprintf(msg, sizeof(msg), "tools / function calls are supported with the Qwen3.5, Qwen3.8 and Qwen4 chat templates only (this model's: %s)",
                 rq_chat_name(a->info.chat));
        return bad(e, "tools", "%s", msg);
    }

    int cap = 0;
    // top-level system (string or array of text blocks)
    const Js *sys = json_get(root, "system");
    if (sys && sys->t != JS_NULL) {
        JBuf sb = { 0 };
        if (anthropic_text_blocks(sys, "\n\n", &sb, e)) { jb_free(&sb); return -1; }
        if (sb.n > 0) {
            trim_inplace(a->m, sb.p);
            if (sb.p[0]) {
                if (anthropic_push_msg(ch, &cap, MSG_SYSTEM, sb.p, NULL)) return bad(e, NULL, "out of memory%s", NULL);
                sb.p = NULL;
            }
        }
        jb_free(&sb);
    }

    const char *sep = ch->tmode ? "" : "\n";
    for (int i = 0; i < ms->n; i++) {
        const Js *m = ms->v[i], *role = json_get(m, "role"), *c = json_get(m, "content");
        if (!m || m->t != JS_OBJ || !role || role->t != JS_STR)
            return bad(e, "messages", "each message must be an object with a 'role'%s", NULL);
        int is_sys = json_str_eq(role, "system") || json_str_eq(role, "developer");
        int is_user = json_str_eq(role, "user"), is_asst = json_str_eq(role, "assistant");
        if (!is_sys && !is_user && !is_asst)
            return bad(e, "messages", "unsupported message role '%.40s' (system, developer, user, assistant)", role->s);

        if (is_sys) {
            JBuf sb = { 0 };
            if (c && c->t != JS_NULL && anthropic_text_blocks(c, "\n\n", &sb, e)) { jb_free(&sb); return -1; }
            if (sb.n > 0) {
                trim_inplace(a->m, sb.p);
                if (sb.p[0]) {
                    int mrole = (ch->n_msgs == 0 || ch->msgs[ch->n_msgs - 1].role == MSG_SYSTEM) ? MSG_SYSTEM : MSG_USER;
                    if (anthropic_push_msg(ch, &cap, mrole, sb.p, NULL)) return bad(e, NULL, "out of memory%s", NULL);
                    sb.p = NULL;
                }
            }
            jb_free(&sb);
        } else if (is_user) {
            if (!c || c->t == JS_NULL) return bad(e, "messages", "a user message needs 'content'%s", NULL);
            if (c->t == JS_STR) {
                char *txt = content_text(c, sep, e);
                if (!txt) return -1;
                trim_inplace(a->m, txt);
                if (anthropic_push_msg(ch, &cap, MSG_USER, txt, NULL)) return bad(e, NULL, "out of memory%s", NULL);
            } else if (c->t == JS_ARR) {
                JBuf ut = { 0 };
                int ut_any = 0;
                for (int k = 0; k < c->n; k++) {
                    const Js *bl = c->v[k], *ty = json_get(bl, "type");
                    if (!bl || bl->t != JS_OBJ || !ty || ty->t != JS_STR) continue;
                    if (json_str_eq(ty, "tool_result")) {
                        if (ut_any) {
                            char *s = ut.p ? ut.p : strdup("");
                            ut.p = NULL; ut.n = ut.cap = 0; ut_any = 0;
                            if (!s) return bad(e, NULL, "out of memory%s", NULL);
                            trim_inplace(a->m, s);
                            if (anthropic_push_msg(ch, &cap, MSG_USER, s, NULL)) return bad(e, NULL, "out of memory%s", NULL);
                        }
                        JBuf tr = { 0 };
                        const Js *rc = json_get(bl, "content");
                        if (rc && rc->t != JS_NULL && anthropic_text_blocks(rc, "\n", &tr, e)) { jb_free(&tr); jb_free(&ut); return -1; }
                        char *s = tr.p ? tr.p : strdup("");
                        if (!s) { jb_free(&ut); return bad(e, NULL, "out of memory%s", NULL); }
                        trim_inplace(a->m, s);
                        if (anthropic_push_msg(ch, &cap, MSG_TOOL, s, NULL)) { jb_free(&ut); return bad(e, NULL, "out of memory%s", NULL); }
                    } else if (json_str_eq(ty, "text")) {
                        const Js *tx = json_get(bl, "text");
                        if (!tx || tx->t != JS_STR) { jb_free(&ut); return bad(e, "messages", "text block must have string 'text'%s", NULL); }
                        if ((int)strlen(tx->s) != tx->n) { jb_free(&ut); return bad(e, "messages", "content must not contain NUL characters%s", NULL); }
                        if (ut_any) jb_cstr(&ut, "\n");
                        jb_raw(&ut, tx->s, tx->n);
                        ut_any = 1;
                    } else if (json_str_eq(ty, "image") || json_str_eq(ty, "document")) {
                        jb_free(&ut);
                        return bad(e, "messages", "only text and tool_result content blocks are supported (no images/documents)%s", NULL);
                    }
                }
                if (ut_any || c->n == 0) {
                    char *s = ut.p ? ut.p : strdup("");
                    ut.p = NULL;
                    if (!s) return bad(e, NULL, "out of memory%s", NULL);
                    trim_inplace(a->m, s);
                    if (anthropic_push_msg(ch, &cap, MSG_USER, s, NULL)) return bad(e, NULL, "out of memory%s", NULL);
                }
                jb_free(&ut);
            } else {
                return bad(e, "messages", "message content must be a string or an array of blocks%s", NULL);
            }
        } else {
            // assistant: may contain thinking, text, and tool_use blocks
            JBuf at = { 0 }, rt = { 0 };
            int at_any = 0, rt_any = 0, ncalls = 0;
            if (c && c->t == JS_STR) {
                if ((int)strlen(c->s) != c->n) return bad(e, "messages", "content must not contain NUL characters%s", NULL);
                jb_raw(&at, c->s, c->n);
                at_any = 1;
            } else if (c && c->t == JS_ARR) {
                for (int k = 0; k < c->n; k++) {
                    const Js *bl = c->v[k], *ty = json_get(bl, "type");
                    if (!bl || bl->t != JS_OBJ || !ty || ty->t != JS_STR) continue;
                    if (json_str_eq(ty, "text")) {
                        const Js *tx = json_get(bl, "text");
                        if (tx && tx->t == JS_STR) {
                            if (at_any) jb_cstr(&at, sep);
                            jb_raw(&at, tx->s, tx->n);
                            at_any = 1;
                        }
                    } else if (json_str_eq(ty, "thinking")) {
                        const Js *th = json_get(bl, "thinking");
                        if (th && th->t == JS_STR) {
                            if (rt_any) jb_cstr(&rt, "\n");
                            jb_raw(&rt, th->s, th->n);
                            rt_any = 1;
                        }
                    } else if (json_str_eq(ty, "tool_use")) {
                        ncalls++;
                    }
                }
            }
            char *txt = at.p ? at.p : strdup("");
            at.p = NULL;
            if (!txt) { jb_free(&rt); return bad(e, NULL, "out of memory%s", NULL); }
            trim_inplace(a->m, txt);
            Msg *am = NULL;
            if (anthropic_push_msg(ch, &cap, MSG_ASSISTANT, txt, &am)) { jb_free(&rt); return bad(e, NULL, "out of memory%s", NULL); }
            if (rt_any && rt.p && (a->info.chat == RQ_CHAT_QWEN38 || ch->tmode)) {
                if (!strstr(rt.p, "</think>") && !strstr(txt, "</think>")) {
                    am->reasoning = rt.p;
                    rt.p = NULL;
                }
            }
            jb_free(&rt);
            if (ncalls > 0 && c && c->t == JS_ARR) {
                am->calls = calloc((size_t)ncalls, sizeof(MsgCall));
                if (!am->calls) return bad(e, NULL, "out of memory%s", NULL);
                for (int k = 0; k < c->n; k++) {
                    const Js *bl = c->v[k], *ty = json_get(bl, "type");
                    if (!bl || bl->t != JS_OBJ || !json_str_eq(ty, "tool_use")) continue;
                    const Js *nm = json_get(bl, "name"), *inp = json_get(bl, "input");
                    if (!nm || nm->t != JS_STR || nm->n == 0) return bad(e, "messages", "tool_use block needs non-empty 'name'%s", NULL);
                    MsgCall *mc = &am->calls[am->ncalls++];
                    if (!(mc->name = strdup(nm->s))) return bad(e, NULL, "out of memory%s", NULL);
                    if (inp && inp->t == JS_OBJ) mc->args = inp;
                }
            }
        }
    }

    // tools & tool_choice
    int parse_calls_flag = has_custom_tools;
    const Js *tch = json_get(root, "tool_choice");
    if (tch && tch->t == JS_OBJ) {
        const Js *tt = json_get(tch, "type");
        if (json_str_eq(tt, "none")) parse_calls_flag = 0;
        int dpar = 0;
        if (get_bool(tch, "disable_parallel_tool_use", &dpar, e)) return -1;
        j->single_call = dpar;
    }
    if (has_custom_tools) {
        char terr[300] = "";
        ch->tools = anthropic_compile_tools(tools, terr, sizeof(terr));
        if (!ch->tools && terr[0]) return bad(e, "tools", "%s", terr);
        if (ch->tools && parse_calls_flag) j->tools = ch->tools;
        pthread_mutex_lock(&a->mu);
        unsigned long long k = ++a->seq;
        pthread_mutex_unlock(&a->mu);
        j->call_seed = (unsigned long long)time(NULL) * 1000003ULL + k * 0x9e3779b97f4a7c15ULL + (unsigned long long)(rq_now() * 1e6);
    }

    // sampling & limits
    double temp = a->def_temp, topp = a->def_topp;
    long long topk = a->def_topk;
    if (get_num(root, "temperature", 0, 2, &temp, e) || get_num(root, "top_p", 0, 1, &topp, e) ||
        get_int(root, "top_k", -1, 1 << 30, &topk, e))
        return -1;
    j->temperature = (float)temp;
    j->top_p = (float)topp;
    j->top_k = topk > 0 ? (int)topk : 0;

    pthread_mutex_lock(&a->mu);
    unsigned long long k = ++a->seq;
    pthread_mutex_unlock(&a->mu);
    unsigned long long x = (unsigned long long)time(NULL) * 1000003ULL + k + (unsigned long long)(rq_now() * 1e6);
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    j->seed = (x ^ (x >> 31)) | 1;

    long long maxt = 0;
    if (get_int(root, "max_tokens", 1, 1LL << 30, &maxt, e)) return -1;
    j->max_new = (int)(maxt ? maxt : a->def_max_tokens);

    const Js *stop = json_get(root, "stop_sequences");
    if (stop && stop->t != JS_NULL) {
        if (stop->t != JS_ARR) return bad(e, "stop_sequences", "'stop_sequences' must be an array of strings%s", NULL);
        int lim = stop->n < 16 ? stop->n : 16;
        j->stop = calloc(lim ? (size_t)lim : 1, sizeof(char *));
        if (!j->stop) return bad(e, NULL, "out of memory%s", NULL);
        for (int i = 0; i < lim; i++) {
            const Js *s = stop->v[i];
            if (s->t != JS_STR || s->n > 256 || (int)strlen(s->s) != s->n)
                return bad(e, "stop_sequences", "each stop sequence must be a string of at most 256 bytes%s", NULL);
            if (s->n > 0) j->stop[j->nstop++] = strdup(s->s);
        }
    }
    if (get_bool(root, "stream", &ch->stream, e)) return -1;
    j->top_logprobs = -1;
    j->no_cache = 0;
    if (parse_spec(a, root, j, e)) return -1;

    // thinking: Anthropic {"type": "enabled"|"adaptive"|"disabled", "budget_tokens": N}
    int q38 = a->info.chat == RQ_CHAT_QWEN38, thinking = q38, effort = RQ_THINK_ON;
    const Js *th = json_get(root, "thinking");
    if (th && th->t == JS_OBJ) {
        const Js *tt = json_get(th, "type");
        if (json_str_eq(tt, "disabled")) thinking = 0;
        else if (json_str_eq(tt, "enabled") || json_str_eq(tt, "adaptive")) {
            thinking = 1;
            long long bt = 0;
            if (get_int(th, "budget_tokens", 0, 1LL << 30, &bt, e)) return -1;
            if (q38 && bt > 0) effort = bt <= 2048 ? RQ_THINK_LOW : bt <= 8192 ? RQ_THINK_MEDIUM : RQ_THINK_ON;
        }
    }
    const Js *oc = json_get(root, "output_config");
    if (oc && oc->t == JS_OBJ) {
        const Js *ef = json_get(oc, "effort");
        if (ef && ef->t == JS_STR && rq_chat_effort(ef->s) > 0) { thinking = 1; effort = rq_chat_effort(ef->s); }
    }
    if (thinking && q38) thinking = effort;
    if (a->info.chat == RQ_CHAT_INSTRUCT) thinking = 0;
    else if (a->info.chat == RQ_CHAT_THINKING) thinking = 1;
    j->thinking = thinking;
    return 0;
}

static int anthropic_parse_call_item(const char *item, char *id_out, size_t id_cap, char *name_out, size_t name_cap, char **args_out) {
    // Parse one OpenAI tool_calls member item ("id": "...", "type": "function", "function": {"name": ..., "arguments": "..."})
    size_t len = strlen(item);
    char *wrapped = malloc(len + 3);
    if (!wrapped) return -1;
    wrapped[0] = '{';
    memcpy(wrapped + 1, item, len);
    wrapped[len + 1] = '}';
    wrapped[len + 2] = 0;
    char perr[128];
    JsDoc *doc = json_parse(wrapped, len + 2, perr, sizeof(perr));
    free(wrapped);
    if (!doc) return -1;
    const Js *root = json_root(doc), *id = json_get(root, "id"), *fn = json_get(root, "function");
    const Js *nm = json_get(fn, "name"), *ar = json_get(fn, "arguments");
    if (!nm || nm->t != JS_STR) { json_free(doc); return -1; }
    if (id && id->t == JS_STR && !strncmp(id->s, "call_", 5))
        snprintf(id_out, id_cap, "toolu_%s", id->s + 5);
    else if (id && id->t == JS_STR)
        snprintf(id_out, id_cap, "%s", id->s);
    else
        snprintf(id_out, id_cap, "toolu_0");
    snprintf(name_out, name_cap, "%s", nm->s);
    const char *raw_args = (ar && ar->t == JS_STR && ar->n > 0) ? ar->s : "{}";
    // Verify raw_args is valid JSON object, else fallback to "{}"
    JsDoc *adoc = json_parse(raw_args, strlen(raw_args), perr, sizeof(perr));
    if (adoc && json_root(adoc)->t == JS_OBJ) *args_out = strdup(raw_args);
    else *args_out = strdup("{}");
    json_free(adoc);
    json_free(doc);
    return *args_out ? 0 : -1;
}

static void anthropic_close_blk(JBuf *b, int *cur_blk, int *blk_idx) {
    if (*cur_blk < 0) return;
    if (*cur_blk == 0) {
        jb_printf(b, "event: content_block_delta\ndata: {\"type\": \"content_block_delta\", \"index\": %d, "
                     "\"delta\": {\"type\": \"signature_delta\", \"signature\": \"gwenedeg\"}}\n\n", *blk_idx);
    }
    jb_printf(b, "event: content_block_stop\ndata: {\"type\": \"content_block_stop\", \"index\": %d}\n\n", *blk_idx);
    (*blk_idx)++;
    *cur_blk = -1;
}

static void run_anthropic_stream(App *a, HttpConn *c, HttpReq *r, Chat *ch, Job *j, const char *id) {
    JBuf b = { 0 };
    size_t sent_c = 0, sent_r = 0;
    int status = 200, sent_t = 0, cur_blk = -1, blk_idx = 0;
    double next_check = 0, last = rq_now();

    http_stream_start(c, r, 200, "text/event-stream");
    jb_printf(&b, "event: message_start\ndata: {\"type\": \"message_start\", \"message\": {\"id\": \"%s\", \"type\": \"message\", "
                  "\"role\": \"assistant\", \"model\": ", id);
    jb_strz(&b, ch->model);
    jb_printf(&b, ", \"content\": [], \"stop_reason\": null, \"stop_sequence\": null, "
                  "\"usage\": {\"input_tokens\": %d, \"cache_read_input_tokens\": 0, \"cache_creation_input_tokens\": 0, \"output_tokens\": 0}}}\n\n",
              j->prompt.n);
    if (http_stream_write(c, b.p, b.n)) __atomic_store_n(&j->cancel, 1, __ATOMIC_RELEASE);

    job_lock(j);
    for (;;) {
        int done = j->state == JOB_DONE;
        if (!done && j->reasoning.n == sent_r && j->content.n == sent_c && j->calls.n == sent_t) {
            if (sse_keepalive > 0 && rq_now() - last >= sse_keepalive) {
                const char *ping = "event: ping\ndata: {\"type\": \"ping\"}\n\n";
                job_unlock(j);
                if (http_stream_write(c, ping, strlen(ping))) __atomic_store_n(&j->cancel, 1, __ATOMIC_RELEASE);
                last = rq_now();
                job_lock(j);
                continue;
            }
            wait_job(c, j, &next_check);
            continue;
        }
        if (j->reasoning.n > sent_r) {
            jb_reset(&b);
            if (cur_blk != 0) {
                anthropic_close_blk(&b, &cur_blk, &blk_idx);
                jb_printf(&b, "event: content_block_start\ndata: {\"type\": \"content_block_start\", \"index\": %d, "
                              "\"content_block\": {\"type\": \"thinking\", \"thinking\": \"\"}}\n\n", blk_idx);
                cur_blk = 0;
            }
            jb_printf(&b, "event: content_block_delta\ndata: {\"type\": \"content_block_delta\", \"index\": %d, "
                          "\"delta\": {\"type\": \"thinking_delta\", \"thinking\": ", blk_idx);
            jb_str(&b, j->reasoning.p + sent_r, j->reasoning.n - sent_r);
            sent_r = j->reasoning.n;
            jb_cstr(&b, "}}\n\n");
            job_unlock(j);
            if (http_stream_write(c, b.p, b.n)) __atomic_store_n(&j->cancel, 1, __ATOMIC_RELEASE);
            last = rq_now();
            job_lock(j);
            continue;
        }
        if (j->content.n > sent_c) {
            jb_reset(&b);
            if (cur_blk != 1) {
                anthropic_close_blk(&b, &cur_blk, &blk_idx);
                jb_printf(&b, "event: content_block_start\ndata: {\"type\": \"content_block_start\", \"index\": %d, "
                              "\"content_block\": {\"type\": \"text\", \"text\": \"\"}}\n\n", blk_idx);
                cur_blk = 1;
            }
            jb_printf(&b, "event: content_block_delta\ndata: {\"type\": \"content_block_delta\", \"index\": %d, "
                          "\"delta\": {\"type\": \"text_delta\", \"text\": ", blk_idx);
            jb_str(&b, j->content.p + sent_c, j->content.n - sent_c);
            sent_c = j->content.n;
            jb_cstr(&b, "}}\n\n");
            job_unlock(j);
            if (http_stream_write(c, b.p, b.n)) __atomic_store_n(&j->cancel, 1, __ATOMIC_RELEASE);
            last = rq_now();
            job_lock(j);
            continue;
        }
        if (j->calls.n > sent_t) {
            jb_reset(&b);
            anthropic_close_blk(&b, &cur_blk, &blk_idx);
            char cid[64], cname[256], *cargs = NULL;
            if (anthropic_parse_call_item(j->calls.v[sent_t], cid, sizeof(cid), cname, sizeof(cname), &cargs) == 0) {
                jb_printf(&b, "event: content_block_start\ndata: {\"type\": \"content_block_start\", \"index\": %d, "
                              "\"content_block\": {\"type\": \"tool_use\", \"id\": ", blk_idx);
                jb_strz(&b, cid);
                jb_cstr(&b, ", \"name\": ");
                jb_strz(&b, cname);
                jb_cstr(&b, ", \"input\": {}}}\n\n");
                jb_printf(&b, "event: content_block_delta\ndata: {\"type\": \"content_block_delta\", \"index\": %d, "
                              "\"delta\": {\"type\": \"input_json_delta\", \"partial_json\": ", blk_idx);
                jb_strz(&b, cargs);
                jb_cstr(&b, "}}\n\n");
                jb_printf(&b, "event: content_block_stop\ndata: {\"type\": \"content_block_stop\", \"index\": %d}\n\n", blk_idx);
                blk_idx++;
                free(cargs);
            }
            sent_t++;
            job_unlock(j);
            if (http_stream_write(c, b.p, b.n)) __atomic_store_n(&j->cancel, 1, __ATOMIC_RELEASE);
            last = rq_now();
            job_lock(j);
            continue;
        }
        if (done) break;
        wait_job(c, j, &next_check);
    }

    jb_reset(&b);
    if (j->status) {
        status = j->status;
        jb_cstr(&b, "event: error\ndata: ");
        anthropic_err_json(&b, j->status, j->errmsg);
        jb_cstr(&b, "\n\n");
    } else {
        anthropic_close_blk(&b, &cur_blk, &blk_idx);
        int in_new = j->n_prompt > j->n_cached ? j->n_prompt - j->n_cached : 0;
        jb_printf(&b, "event: message_delta\ndata: {\"type\": \"message_delta\", \"delta\": {\"stop_reason\": \"%s\", \"stop_sequence\": null}, "
                      "\"usage\": {\"input_tokens\": %d, \"cache_read_input_tokens\": %d, \"output_tokens\": %d}}\n\n"
                      "event: message_stop\ndata: {\"type\": \"message_stop\"}\n\n",
                  anthropic_stop_reason(j), in_new, j->n_cached, j->n_gen);
    }
    record_job_stats(a, r, j, status, 1, status != 200 ? "error" : finish_name(j));
    job_unlock(j);
    if (!http_stream_write(c, b.p, b.n)) http_stream_end(c);
    logline(a, r, status, j, status != 200 ? j->errmsg : "anthropic-stream");
    jb_free(&b);
}

static void run_anthropic_once(App *a, HttpConn *c, HttpReq *r, Chat *ch, Job *j, const char *id) {
    double next_check = 0;
    job_lock(j);
    while (j->state != JOB_DONE) wait_job(c, j, &next_check);
    job_unlock(j);
    if (j->status) {
        record_job_stats(a, r, j, j->status, 0, j->status == 499 ? "cancel" : "error");
        if (j->status == 499) {
            logline(a, r, 499, j, j->errmsg);
            r->keep_alive = 0;
            return;
        }
        send_anthropic_err(a, c, r, j->status, j->errmsg);
        return;
    }
    JBuf b = { 0 };
    jb_printf(&b, "{\"id\": \"%s\", \"type\": \"message\", \"role\": \"assistant\", \"model\": ", id);
    jb_strz(&b, ch->model);
    jb_cstr(&b, ", \"content\": [");
    int nb = 0;
    if (j->thinking && j->reasoning.n > 0) {
        jb_cstr(&b, "{\"type\": \"thinking\", \"thinking\": ");
        jb_str(&b, j->reasoning.p, j->reasoning.n);
        jb_cstr(&b, ", \"signature\": \"gwenedeg\"}");
        nb++;
    }
    if (j->content.n > 0 || (nb == 0 && j->calls.n == 0)) {
        if (nb++) jb_cstr(&b, ", ");
        jb_cstr(&b, "{\"type\": \"text\", \"text\": ");
        jb_str(&b, j->content.p ? j->content.p : "", j->content.n);
        jb_cstr(&b, "}");
    }
    for (int i = 0; i < j->calls.n; i++) {
        char cid[64], cname[256], *cargs = NULL;
        if (anthropic_parse_call_item(j->calls.v[i], cid, sizeof(cid), cname, sizeof(cname), &cargs) == 0) {
            if (nb++) jb_cstr(&b, ", ");
            jb_cstr(&b, "{\"type\": \"tool_use\", \"id\": ");
            jb_strz(&b, cid);
            jb_cstr(&b, ", \"name\": ");
            jb_strz(&b, cname);
            jb_cstr(&b, ", \"input\": ");
            jb_cstr(&b, cargs);
            jb_cstr(&b, "}");
            free(cargs);
        }
    }
    int in_new = j->n_prompt > j->n_cached ? j->n_prompt - j->n_cached : 0;
    jb_printf(&b, "], \"stop_reason\": \"%s\", \"stop_sequence\": null, \"usage\": {\"input_tokens\": %d, "
                  "\"cache_read_input_tokens\": %d, \"cache_creation_input_tokens\": 0, \"output_tokens\": %d}}",
              anthropic_stop_reason(j), in_new, j->n_cached, j->n_gen);
    if (b.oom) {
        jb_free(&b);
        send_anthropic_err(a, c, r, 500, "out of memory");
        return;
    }
    http_respond(c, r, 200, "application/json", b.p, b.n, NULL);
    record_job_stats(a, r, j, 200, 0, finish_name(j));
    logline(a, r, 200, j, anthropic_stop_reason(j));
    jb_free(&b);
}

static void post_messages_run(App *a, HttpConn *c, HttpReq *r, int count_only) {
    char err[300];
    if (a->verbose) fprintf(stderr, "[request] %s %s %.*s\n", r->peer, r->target, (int)(r->body_len < 65536 ? r->body_len : 65536), r->body ? r->body : "");
    JsDoc *doc = json_parse(r->body ? r->body : "", r->body_len, err, sizeof(err));
    if (!doc) {
        char msg[400];
        snprintf(msg, sizeof(msg), "invalid JSON in the request body: %s", err);
        send_anthropic_err(a, c, r, 400, msg);
        return;
    }
    Chat ch;
    memset(&ch, 0, sizeof(ch));
    ReqErr e;
    memset(&e, 0, sizeof(e));
    Job *j = job_new();
    if (!j) {
        json_free(doc);
        send_anthropic_err(a, c, r, 500, "out of memory");
        return;
    }
    if (parse_anthropic(a, json_root(doc), &ch, j, &e) == 0 && render_req(a, &ch, j, &e) == 0) {
        if (count_only) {
            char buf[64];
            int n = snprintf(buf, sizeof(buf), "{\"input_tokens\": %d}", j->prompt.n);
            json_free(doc);
            chat_free(&ch);
            job_release(j);
            http_respond(c, r, 200, "application/json", buf, (size_t)n, NULL);
            if (a->verbose) logline(a, r, 200, NULL, "count_tokens");
            return;
        }
        if (j->prompt.n >= a->ctx) {
            e.status = 400;
            snprintf(e.msg, sizeof(e.msg), "prompt is too long: %d tokens > %d maximum", j->prompt.n, a->ctx);
        } else {
            int room = a->ctx - j->prompt.n;
            if (j->max_new <= 0 || j->max_new > room) j->max_new = room;
            j->deadline = a->timeout > 0 ? rq_now() + a->timeout : 0;
        }
    }
    json_free(doc);
    if (e.status) {
        send_anthropic_err(a, c, r, e.status, e.msg);
        chat_free(&ch);
        job_release(j);
        return;
    }
    detect_client(r, j->client, sizeof(j->client));
    int q = engine_submit(a->eng, j);
    if (q) {
        char msg[200];
        int running = 0, queued = engine_queued(a->eng, &running);
        if (q == -1) snprintf(msg, sizeof(msg), "server overloaded: %d requests queued, try again later", queued);
        send_anthropic_err(a, c, r, 503, q == -1 ? msg : "the server is shutting down");
        chat_free(&ch);
        job_release(j);
        return;
    }
    char id[64];
    pthread_mutex_lock(&a->mu);
    snprintf(id, sizeof(id), "msg_%llx%08llx", (unsigned long long)a->created, ++a->seq);
    pthread_mutex_unlock(&a->mu);
    if (ch.stream) run_anthropic_stream(a, c, r, &ch, j, id);
    else run_anthropic_once(a, c, r, &ch, j, id);
    chat_free(&ch);
    job_release(j);
}

static void post_messages(App *a, HttpConn *c, HttpReq *r, int count_only) {
    pthread_mutex_lock(&a->mu);
    int reject = http_shutting_down() || (a->draining && !a->drain_accept_new);
    if (!reject) a->active++;
    pthread_mutex_unlock(&a->mu);
    if (reject) {
        send_anthropic_err(a, c, r, 503, "the server is shutting down");
        return;
    }
    post_messages_run(a, c, r, count_only);
    pthread_mutex_lock(&a->mu);
    a->active--;
    pthread_cond_broadcast(&a->cv);
    pthread_mutex_unlock(&a->mu);
}

// ------------------------------------------------------------------------------------------ routes

static int key_matches(const char *want, const char *got) {
    size_t n = strlen(want), m = strlen(got);
    unsigned d = n != m;
    for (size_t i = 0; i < n; i++) d |= (unsigned char)want[i] ^ (unsigned char)(i < m ? got[i] : 0);
    return d == 0;
}

static int auth_ok(App *a, HttpReq *r) {
    if (!a->api_key) return 1;
    if (!strncasecmp(r->auth, "Bearer ", 7) && key_matches(a->api_key, r->auth + 7)) return 1;
    if (r->x_api_key[0] && key_matches(a->api_key, r->x_api_key)) return 1;
    return 0;
}

static void handle(void *app, HttpConn *c, HttpReq *r) {
    App *a = app;
    const char *p = r->path;
    int get = !strcmp(r->method, "GET") || !strcmp(r->method, "HEAD"), post = !strcmp(r->method, "POST");
    int is_ui = !strcmp(p, "/") || !strcmp(p, "/index.html");
    int is_health = !strcmp(p, "/health") || !strcmp(p, "/v1/health");
    int is_status = !strcmp(p, "/status") || !strcmp(p, "/v1/status");
    int is_models = !strcmp(p, "/v1/models") || !strcmp(p, "/models");
    const char *model_id = !strncmp(p, "/v1/models/", 11) ? p + 11 : !strncmp(p, "/models/", 8) ? p + 8 : NULL;
    int is_chat = !strcmp(p, "/v1/chat/completions") || !strcmp(p, "/chat/completions");
    int is_messages = !strcmp(p, "/v1/messages") || !strcmp(p, "/messages");
    int is_count_tokens = !strcmp(p, "/v1/messages/count_tokens") || !strcmp(p, "/messages/count_tokens");
    int is_shutdown = !strcmp(p, "/shutdown");
    if (!is_health && !is_ui && !auth_ok(a, r)) {
        if (is_messages || is_count_tokens)
            send_anthropic_err(a, c, r, 401, "invalid or missing API key (x-api-key or Authorization: Bearer ...)");
        else
            send_err(a, c, r, 401, "invalid or missing API key (Authorization: Bearer ...)", NULL, "invalid_api_key");
        return;
    }
    if (is_ui && get) get_ui(a, c, r);
    else if (is_health && get) get_health(a, c, r);
    else if (is_status && get) get_status(a, c, r);
    else if ((is_models || model_id) && get) get_models(a, c, r, model_id);
    else if (is_chat && post) post_chat(a, c, r);
    else if (is_messages && post) post_messages(a, c, r, 0);
    else if (is_count_tokens && post) post_messages(a, c, r, 1);
    else if (is_shutdown && post) post_shutdown(a, c, r);
    else if (is_ui || is_health || is_status || is_models || model_id || is_chat || is_messages || is_count_tokens || is_shutdown) {
        char msg[128];
        snprintf(msg, sizeof(msg), "method %s not allowed here (use %s)", r->method,
                 is_chat || is_messages || is_count_tokens || is_shutdown ? "POST" : "GET");
        if (is_messages || is_count_tokens) send_anthropic_err(a, c, r, 405, msg);
        else send_err(a, c, r, 405, msg, NULL, "method_not_allowed");
    } else {
        char msg[300];
        snprintf(msg, sizeof(msg), "unknown endpoint %.200s %.60s", r->method, p);
        send_err(a, c, r, 404, msg, NULL, "not_found");
    }
}

// -------------------------------------------------------------------------------------------- main

static void usage(void);

static int num_arg(const char *v, int lo, int hi) {
    // an integer option in [lo, hi], else the usage
    char *end;
    long x = strtol(v, &end, 10);
    if (end == v || *end || x < lo || x > hi) usage();
    return (int)x;
}

static void usage(void) {
    fprintf(stderr,
            "Usage:   gwenedeg serve <checkpoint> [options]\n"
            "An OpenAI-compatible HTTP server (POST /v1/chat/completions, GET /v1/models, GET /health, POST /shutdown).\n"
            "Options:\n"
            "  --host <addr>       address to bind, default 127.0.0.1 (no TLS, no auth unless --api-key)\n"
            "  --port <int>        port, default 8080 (0: any free port)\n"
            "  --api-key <key>     require 'Authorization: Bearer <key>' (not on /health); default: the environment\n"
            "                      variable GWENEDEG_API_KEY if set (not visible in ps; systemd: EnvironmentFile=)\n"
            "  --name <id>         model id in /v1/models and responses, default: the file name\n"
            "  -c, --ctx <int>     context (positions) per sequence, default 8192\n"
            "  -k <type>           KV cache type f16|bf16|f32|bf16-dot|f16-dot|q8|q4|q4k4 (+ -dot), default f16 (-dot: bf16\n"
            "                      dot-product attention; q8: 8-bit cache, q4: 8-bit K + 4-bit V, q4k4: 4-bit K + V\n"
            "                      (Qwen3.5 / 3.8 only); docs/kv-quant.md)\n"
            "  --parallel <int>    requests running at once (batched in each forward pass), default 16\n"
            "  --slots <int>       sequences in the pool: running requests + prefix caches, default parallel + 4\n"
            "  --kv-mem <GiB>      memory of the pool at most (slots x (KV cache of ctx positions + recurrent state and its\n"
            "                      checkpoints)), default half the RAM, at most MemAvailable after the load\n"
            "  --admit <mode>      worst|bound|chunk: worst (the default) sizes the pool for every slot at -c (--slots lowered\n"
            "                      to fit); bound admits a request on what it can ever use (prompt + max tokens, its state\n"
            "                      copies) within --kv-mem, idle slots reclaimed when needed, else it waits (FIFO); and only\n"
            "                      if its growth fits in MemAvailable - --admit-margin - the running requests' growth; chunk:\n"
            "                      as bound on the prompt + --admit-chunk tokens, renewed chunk by chunk as the reply grows\n"
            "                      (a renewal that does not fit parks the request until it does; the oldest never waits:\n"
            "                      younger ones are swapped out to --kv-disk, which chunk needs, with the budget free)\n"
            "  --admit-chunk <int> chunk: a lease's chunk in generated tokens, default 1024\n"
            "  --admit-yield <int> chunk: a request yields its running place after this many chunks when others wait for\n"
            "                      one (round-robin), default 0 = never\n"
            "  --admit-margin <GiB> bound, chunk: MemAvailable kept free for the rest of the system, default 1.5\n"
            "  --mem <GiB>         refuse to load if the estimate (weights, runtime, one sequence) does not fit, default\n"
            "                      MemAvailable; 0 or force = no check\n"
            "  --page-cache <mode> auto|drop|keep: the model file's page cache after the load, default auto (dropped if the\n"
            "                      file is >= 1/4 of the RAM)\n"
            "  --repack[=LIST]     store the IQ3_XXS / IQ3_S weights as 4-bit codes at load (LIST: IQ3_S, IQ3_XXS; default\n"
            "                      all): bit-identical output, faster where compute-bound, more RAM (gwenedeg M --repack-info)\n"
            "  --repack-cache <dir> disk-backed mmap cache for --repack weights (or GWENEDEG_REPACK_CACHE): instant warm\n"
            "                      loads / model switches and file-backed pages instead of anonymous swap\n"
            "  --moe-k <K>         opt-in MoE active expert cap (1..n_used; default 0 = full)\n"
            "  --moe-mass <p>      opt-in adaptive MoE cumulative router probability mass pruning (0..1; default 0 = off)\n"
            "  --moe-min-k <K>     minimum active experts kept under --moe-mass (default 2)\n"
            "  --no-repack         weights as in the file (default)\n"
            "  --act256            one activation scale per 256 values (not 32): faster i-quant / K-quant prefill,\n"
            "                      slightly different results (the draft model too); default for files mostly of\n"
            "                      those types (--no-act256: per 32)\n"
            "  --fast-act          opt-in 6-bit AVX2 activation quantization: faster IQ4_XS / Q8_0 / Q4T prefill on\n"
            "                      AVX2/Zen 2 CPUs (slightly lossy; default off; ignored on AVX-512 VNNI)\n"
            "  -b <int>            prompt tokens per pass when no request is decoding, default 512\n"
            "  --chunk <int>       prompt tokens per pass while others decode, default 64\n"
            "  --prefix-copy <int> copy a cached prompt prefix into another slot if that saves this many tokens, default 32\n"
            "                      (0: never)\n"
            "  --kv-disk <dir>     a disk tier for the KV cache: slots saved to <dir> when their tokens would be discarded\n"
            "                      (and at shutdown), loaded back when a prompt continues them (also after a restart);\n"
            "                      an SSD; one server per model and KV type (docs/server.md, \"KV cache on disk\")\n"
            "  --kv-disk-max <GiB> total disk-tier cap across --kv-disk (including unused other-model caches), default half the free space\n"
            "  --kv-disk-free <GiB> free space kept on --kv-disk's file system, default 5: checked every minute, the unused\n"
            "                      directories there (no server, no activity for 2 h) removed first, then the oldest saved\n"
            "                      sequences; room for one full session is kept whatever the free space\n"
            "  --kv-disk-min <int> save a slot when at least this many of its tokens would be discarded, default 1024\n"
            "  --checkpoints <int> Qwen3.5 / 3.8: recurrent-state checkpoints per slot (the end of the system prompt, the\n"
            "                      assistant header, the turn's first reply, the reply's end), 1..32, default 4\n"
            "  --queue <int>       requests waiting at most (more: 503), default 64\n"
            "  --max-conns <int>   connections at most (more: 503), default 128\n"
            "  --max-body <bytes>  request body limit (more: 413), default 33554432\n"
            "  --timeout <s>       time limit per request incl. queueing (504), default 600, 0 = none\n"
            "  -t <float>          default temperature (requests without one), default 1.0\n"
            "  -p <float>          default top_p, default 1.0\n"
            "  --top-k <int>       default top_k, default 0 = off (-t / -p / --top-k not given: the model's recommended\n"
            "                      values if its GGUF has them, general.sampling.*)\n"
            "  -n <int>            default max tokens (requests without one), default 0 = up to the context\n"
            "  -D, --draft <path>|mtp  draft model for speculative decoding (the same vocabulary; the output stays plain\n"
            "                      decoding's); mtp: the model file's own MTP block (Qwen3.8-27B's blk.64), fed the model's\n"
            "                      hidden states (every request followed; a draft file named mtp: --draft ./mtp)\n"
            "  --mtp-vocab <int>   with --draft mtp: guess among the tokens 0..N-1 and the added ones only, default 100000 (if\n"
            "                      the vocabulary is larger); 0 = all\n"
            "  -G <int>            with --draft: the draft model's guesses per pass at most, default 3 (--draft mtp -G 0: the\n"
            "                      block is not loaded)\n"
            "  --tau <float>       with --draft: stop guessing at a draft top-1 probability < tau, default 0 (off)\n"
            "  --lookup <int>      prompt lookup: guesses per pass at most copied after a match of the last tokens earlier in\n"
            "                      the context (no model), default 3 with --draft (auto), else 0 = off\n"
            "  --lookup-min <int>  the shortest match the lookup uses (>= 2), default: by the cost model (auto), 2 (fixed)\n"
            "  --spec <mode>       auto|fixed|off: auto (the default with --draft / --lookup) chooses the source and guess\n"
            "                      count per pass from the position, the batch and the measured costs (plain steps when no\n"
            "                      guess pays off); fixed: -G / --lookup as given (the lookup first); requests may override\n"
            "  --spec-calibrate <int> the cost model's calibration at the start: passes at this many positions, default\n"
            "                      8192 (0: estimates from the model's size)\n"
            "  --threads <int>     threads per forward pass, default OMP_NUM_THREADS or nproc - nproc/8\n"
            "  -v, --verbose       log request bodies and responses\n");
    exit(EXIT_FAILURE);
}

int serve_main(int argc, char **argv) {
    // argv[0] = "serve"
    if (argc < 2 || argv[1][0] == '-') usage();
    const char *ka = rq_getenv("GWENEDEG_SSE_KEEPALIVE"); // (seconds; tests use a short one)
    if (ka && atof(ka) > 0) sse_keepalive = atof(ka);
    const char *path = argv[1], *name = NULL, *host = "127.0.0.1", *key = NULL;
    int port = 8080, ctx = 8192, kv = RQ_KV_DEFAULT, batch = RQ_BATCH_DEFAULT, slots = 0, queue = 64, conns = 128, threads = 0, verbose = 0, maxtok = 0;
    int parallel = 16, chunk = 64, copy_min = 32, ckpts = 4;
    const char *draft_path = NULL, *kv_disk = NULL;
    int mtp_vocab = -1; // (--mtp-vocab; -1: RQ_MTP_VOCAB_DEFAULT if the vocabulary is larger, else all)
    int kv_disk_min = 1024, admit = ADMIT_WORST, admit_chunk = 1024, admit_yield = 0;
    double kv_disk_max = 0, kv_disk_free = 5, admit_margin = 1.5;
    int spec_k = 3, lookup = -1, lookup_min = 0, spec_mode = -1, calib = 8192;
    float spec_tau = 0;
    long long maxbody = 32LL << 20;
    double timeout = 600, temp = 1.0, topp = 1.0, kv_mem = 0, mem = 0;
    int page_cache = 0, repack = 0; // (--repack[=LIST] / --no-repack: RqModelOpts.repack)
    const char *repack_cache = NULL; // (--repack-cache <dir>: disk-backed mmap repack cache)
    int act256 = 0; // (--act256 / --no-act256: RqModelOpts.act256; 0: the file's choice)
    int fast_act = 0; // (--fast-act: opt-in 6-bit AVX2 prefill activation quant)
    int moe_k = 0, moe_min_k = 0;
    float moe_mass = 0.0f;
    const char *loop_adapter = NULL;
    int loop_passes = 0;
    int topk = 0, samp_given = 0; // (RQ_SAMPLING_* given: else the model's values, if any)
    for (int i = 2; i < argc; i++) {
        const char *f = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(f, "-v") || !strcmp(f, "--verbose")) { verbose = 1; continue; }
        if (!strcmp(f, "--repack")) { repack = RQ_REPACK_ALL; continue; }
        if (!strcmp(f, "--no-repack")) { repack = -1; continue; }
        if (!strcmp(f, "--act256")) { act256 = 1; continue; }
        if (!strcmp(f, "--no-act256")) { act256 = -1; continue; }
        if (!strcmp(f, "--fast-act")) { fast_act = 1; continue; }
        if (!strncmp(f, "--repack=", 9)) { if ((repack = rq_repack_parse(f + 9)) < 0) usage(); continue; }
        if (!v) usage();
        i++;
        if (!strcmp(f, "--host")) host = v;
        else if (!strcmp(f, "--port")) port = atoi(v);
        else if (!strcmp(f, "--api-key")) key = v;
        else if (!strcmp(f, "--name")) name = v;
        else if (!strcmp(f, "--loop-adapter")) loop_adapter = v;
        else if (!strcmp(f, "--loop-passes")) loop_passes = atoi(v);
        else if (!strcmp(f, "--repack-cache")) repack_cache = v;
        else if (!strcmp(f, "--moe-k")) moe_k = atoi(v);
        else if (!strcmp(f, "--moe-mass")) moe_mass = (float)atof(v);
        else if (!strcmp(f, "--moe-min-k")) moe_min_k = atoi(v);
        else if (!strcmp(f, "-c") || !strcmp(f, "--ctx")) ctx = atoi(v);
        else if (!strcmp(f, "-k")) { if ((kv = rq_kv_parse(v)) < 0) usage(); }
        else if (!strcmp(f, "-b")) batch = atoi(v);
        else if (!strcmp(f, "--slots")) slots = atoi(v);
        else if (!strcmp(f, "--parallel")) parallel = atoi(v);
        else if (!strcmp(f, "--kv-mem")) kv_mem = atof(v);
        else if (!strcmp(f, "--admit")) {
            if ((admit = !strcmp(v, "worst") ? ADMIT_WORST : !strcmp(v, "bound") ? ADMIT_BOUND : !strcmp(v, "chunk") ? ADMIT_CHUNK : -1) < 0) usage();
        }
        else if (!strcmp(f, "--admit-chunk")) {
            char *end;
            long x = strtol(v, &end, 10);
            if (end == v || *end || x < 1 || x > 1 << 24) usage();
            admit_chunk = (int)x;
        }
        else if (!strcmp(f, "--admit-yield")) admit_yield = num_arg(v, 0, 1 << 20);
        else if (!strcmp(f, "--admit-margin")) {
            char *end;
            admit_margin = strtod(v, &end);
            if (end == v || *end || !(admit_margin >= 0)) usage();
        }
        else if (!strcmp(f, "--mem")) {
            char *end;
            mem = strtod(v, &end);
            if (!strcmp(v, "force") || !strcmp(v, "off")) mem = -1;
            else if (end == v || *end || !(mem >= 0)) usage();
            else if (mem == 0) mem = -1;
        }
        else if (!strcmp(f, "--page-cache")) {
            page_cache = !strcmp(v, "drop") ? 1 : !strcmp(v, "keep") ? -1 : !strcmp(v, "auto") ? 0 : 2;
            if (page_cache == 2) usage();
        }
        else if (!strcmp(f, "--chunk")) chunk = atoi(v);
        else if (!strcmp(f, "--prefix-copy")) copy_min = atoi(v);
        else if (!strcmp(f, "--checkpoints")) ckpts = atoi(v);
        else if (!strcmp(f, "--kv-disk")) kv_disk = v;
        else if (!strcmp(f, "--kv-disk-max")) kv_disk_max = atof(v);
        else if (!strcmp(f, "--kv-disk-free")) kv_disk_free = atof(v);
        else if (!strcmp(f, "--kv-disk-min")) kv_disk_min = num_arg(v, 1, 1 << 30);
        else if (!strcmp(f, "--queue")) queue = atoi(v);
        else if (!strcmp(f, "--max-conns")) conns = atoi(v);
        else if (!strcmp(f, "--max-body")) maxbody = atoll(v);
        else if (!strcmp(f, "--timeout")) timeout = atof(v);
        else if (!strcmp(f, "-t")) { temp = atof(v); samp_given |= RQ_SAMPLING_TEMP; }
        else if (!strcmp(f, "-p")) { topp = atof(v); samp_given |= RQ_SAMPLING_TOPP; }
        else if (!strcmp(f, "--top-k")) { topk = atoi(v); samp_given |= RQ_SAMPLING_TOPK; }
        else if (!strcmp(f, "-n")) maxtok = atoi(v);
        else if (!strcmp(f, "--threads")) threads = atoi(v);
        else if (!strcmp(f, "-D") || !strcmp(f, "--draft")) draft_path = v;
        else if (!strcmp(f, "-G")) spec_k = num_arg(v, 0, SPEC_GUESS_MAX);
        else if (!strcmp(f, "--mtp-vocab")) mtp_vocab = num_arg(v, 0, 1 << 24); // (without --draft mtp: unused, as the CLI's)
        else if (!strcmp(f, "--tau")) { char *end; spec_tau = strtof(v, &end); if (end == v || *end || !(spec_tau >= 0 && spec_tau <= 1)) usage(); }
        else if (!strcmp(f, "--lookup")) lookup = num_arg(v, 0, SPEC_GUESS_MAX);
        else if (!strcmp(f, "--lookup-min")) { lookup_min = num_arg(v, 2, RQ_LOOKUP_LMAX); }
        else if (!strcmp(f, "--spec")) { if ((spec_mode = !strcmp(v, "off") ? SPEC_OFF : !strcmp(v, "auto") ? SPEC_AUTO : !strcmp(v, "fixed") ? SPEC_FIXED : -2) == -2) usage(); }
        else if (!strcmp(f, "--spec-calibrate")) calib = num_arg(v, 0, 1 << 30);
        else usage();
    }
    if (port < 0 || port > 65535 || ctx < 16 || slots < 0 || slots > 1024 || parallel < 1 || parallel > 256 || kv_mem < 0 || chunk < 1 ||
        copy_min < 0 || kv_disk_max < 0 || kv_disk_free < 0 || ckpts < 1 || ckpts > RQ_CHECKPOINTS_MAX || queue < 1 || conns < 1 || maxbody < 1024 || temp < 0 || temp > 2 || topp <= 0 || topp > 1 || topk < 0 || maxtok < 0 || batch < 1)
        usage();
    if (batch > RQ_BATCH_MAX) batch = RQ_BATCH_MAX;
    if (!key && (key = getenv("GWENEDEG_API_KEY")) && !*key) {
        // (set but empty: a broken EnvironmentFile= would otherwise leave the server open)
        fprintf(stderr, "gwenedeg serve: GWENEDEG_API_KEY is empty\n");
        return 1;
    }
    int draft_mtp = draft_path && !strcmp(draft_path, "mtp"); // (a draft file named mtp: --draft ./mtp)

    // signals first: every thread created from here on has SIGINT / SIGTERM blocked
    if (http_signals()) { fprintf(stderr, "gwenedeg serve: cannot install the signal handlers\n"); return 1; }
    const char *warn = rq_threads_init(threads);
    if (warn) fprintf(stderr, "%s\n", warn);
    char err[512];
    // (positions up to -c: the default cap of 40,960 would clamp a larger -c; the memory check counts one sequence of -c
    // positions, the pool is bounded by --kv-mem)
    if (repack == 0 && repack_cache) repack = RQ_REPACK_ALL;
    RqModelOpts mo = { ctx, 0, 0, mem, rq_kv_bits(kv), page_cache, ckpts, repack };
    mo.act256 = act256;
    mo.fast_act = fast_act;
    mo.loop_adapter = loop_adapter;
    mo.loop_passes = loop_passes;
    mo.repack_cache = repack_cache;
    mo.moe_k = moe_k;
    mo.moe_mass = moe_mass;
    mo.moe_min_k = moe_min_k;
    RqModel *m = rq_model_load(path, &mo, err, sizeof(err));
    if (!m) { fprintf(stderr, "%s\n", err); return 1; }
    if (repack > 0) rq_repack_note(m);
    App a;
    memset(&a, 0, sizeof(a));
    pthread_mutex_init(&a.mu, NULL);
    pthread_cond_init(&a.cv, NULL);
    a.m = m;
    rq_model_info(m, &a.info);
    if (a.info.inkling && (kv_disk || admit == ADMIT_CHUNK)) {
        // (a saved sequence file holds the KV cache, the tokens and Qwen3.5's recurrent state -- not
        // Inkling's conv histories, which a rewind cannot reconstruct; refusing until they are saved)
        fprintf(stderr, "gwenedeg serve: --kv-disk / --admit chunk does not save Inkling-2's conv state yet\n");
        rq_model_free(m);
        return 1;
    }
    if (a.info.warning) fprintf(stderr, "warning: %s\n", a.info.warning);
    if (rq_chat_check(m, 0, err, sizeof(err)) != RQ_OK || rq_chat_check(m, 1, err, sizeof(err)) != RQ_OK) {
        fprintf(stderr, "gwenedeg serve: the chat templates are missing (%s)\n", err);
        return 1;
    }
    if (ctx > a.info.seq_len) ctx = a.info.seq_len;
    a.ctx = ctx;
    // speculative decoding: the draft model (the same load options; --draft mtp: the model's MTP view, its estimate checked
    // against the same --mem; with -G 0 not loaded, as the CLI's -G 0 -D mtp), the defaults of requests
    RqModel *dm = NULL;
    char dname[160] = "";
    if (draft_mtp && spec_k > 0) {
        if (mtp_vocab < 0) mtp_vocab = a.info.vocab_size > RQ_MTP_VOCAB_DEFAULT ? RQ_MTP_VOCAB_DEFAULT : 0;
        RqMtpOpts mto = { mtp_vocab, mem };
        if (!(dm = rq_mtp_load(m, &mto, err, sizeof(err)))) {
            if (strstr(err, "no MTP block")) fprintf(stderr, "gwenedeg serve: --draft mtp: %s has no MTP block\n", path);
            else fprintf(stderr, "gwenedeg serve: --draft mtp: %s\n", err);
            rq_model_free(m);
            return 1;
        }
        RqModelInfo di;
        RqModelMem dmm = { 0 };
        rq_model_info(dm, &di);
        rq_model_mem(dm, &dmm);
        if (rq_spec_check(m, dm, err, sizeof(err)) != RQ_OK || di.seq_len < ctx) {
            if (di.seq_len < ctx) snprintf(err, sizeof(err), "its context (%d) is shorter than -c %d", di.seq_len, ctx);
            fprintf(stderr, "gwenedeg serve: --draft mtp: %s\n", err);
            rq_model_free(dm); // (the view first: it shares the model's parts)
            rq_model_free(m);
            return 1;
        }
        draft_mtp = a.info.n_layers; // (the block's index: blk.<n_layers>)
        snprintf(dname, sizeof(dname), "mtp (blk.%d, vocab %s%.0d; weights %.2f GiB)", draft_mtp, mtp_vocab ? "" : "all", mtp_vocab,
                 dmm.weights / 1073741824.0);
    } else if (draft_mtp) {
        draft_mtp = 0;
    } else if (draft_path) {
        if (!(dm = rq_model_load(draft_path, &mo, err, sizeof(err)))) { fprintf(stderr, "gwenedeg serve: draft: %s\n", err); return 1; }
        RqModelInfo di;
        rq_model_info(dm, &di);
        if (di.warning) fprintf(stderr, "warning: draft: %s\n", di.warning);
        if (rq_spec_check(m, dm, err, sizeof(err)) != RQ_OK) { fprintf(stderr, "gwenedeg serve: --draft %s: %s\n", draft_path, err); return 1; }
        if (di.seq_len < ctx) { fprintf(stderr, "gwenedeg serve: --draft %s: its context (%d) is shorter than -c %d\n", draft_path, di.seq_len, ctx); return 1; }
        snprintf(dname, sizeof(dname), "%s", draft_path);
    }
    if (spec_mode < 0) spec_mode = dm || lookup > 0 ? SPEC_AUTO : SPEC_OFF;
    if (lookup < 0) lookup = dm && spec_mode == SPEC_AUTO ? 3 : 0;
    a.has_draft = dm != NULL;
    a.spec_mode = spec_mode;
    a.spec_k = dm ? spec_k : 0;
    a.spec_lookup = lookup;
    a.spec_lmin = lookup_min;
    a.spec_tau = spec_tau;
    if (a.spec_k == 0 && a.spec_lookup == 0) a.spec_mode = SPEC_OFF;
    a.verbose = verbose;
    a.api_key = key;
    RqSampling ms = { (float)temp, (float)topp, NULL, topk };
    int mset = rq_model_sampling(m, &ms) & ~samp_given; // (the file's values for the options not given; silent)
    a.def_temp = (mset & RQ_SAMPLING_TEMP) && ms.temperature <= 2 ? ms.temperature : (float)temp;
    a.def_topp = mset & RQ_SAMPLING_TOPP ? ms.topp : (float)topp;
    a.def_topk = mset & RQ_SAMPLING_TOPK ? ms.top_k : topk;
    a.def_max_tokens = maxtok;
    a.timeout = timeout;
    a.created = (long long)time(NULL);
    a.t_boot = rq_now();
    a.draft_mtp = draft_mtp > 0;
    a.repack = repack > 0;
    snprintf(a.kv_name, sizeof(a.kv_name), "%s", rq_kv_name(kv));
    {
        RqModelMem mm = { 0 };
        if (rq_model_mem(m, &mm) == RQ_OK) {
            a.weights_gib = (double)mm.weights / 1073741824.0;
            a.seq_mem_gib = (double)mm.seq.total / 1073741824.0;
        }
    }
    if (name) snprintf(a.model_id, sizeof(a.model_id), "%s", name);
    else {
        const char *b = strrchr(path, '/');
        b = b ? b + 1 : path;
        size_t n = strlen(b);
        if (n > 5 && !strcmp(b + n - 5, ".gguf")) n -= 5;
        else if (n > 4 && !strcmp(b + n - 4, ".bin")) n -= 4;
        snprintf(a.model_id, sizeof(a.model_id), "%.*s", (int)n, b);
    }
    EngineOpts eo = { path, ctx, kv, batch, chunk, parallel, slots, kv_mem, copy_min, queue, verbose, ckpts, dm, calib,
                      a.spec_mode != SPEC_OFF, a.spec_k > a.spec_lookup ? a.spec_k : a.spec_lookup, draft_mtp, mtp_vocab > 0 ? mtp_vocab : 0,
                      kv_disk, kv_disk_max, kv_disk_free, kv_disk_min, admit, admit_margin, admit_chunk, admit_yield };
    double t0 = rq_now();
    a.eng = engine_start(m, &eo, err, sizeof(err));
    if (!a.eng) { // (the models freed: a sanitizer build's leak check at this exit)
        fprintf(stderr, "gwenedeg serve: %s\n", err);
        rq_model_free(dm);
        rq_model_free(m);
        return 1;
    }
    HttpOpts ho = { host, port, 16384, (size_t)maxbody, conns, 30.0, 120.0 };
    int bound = 0;
    int lfd = http_listen(&ho, &bound, err, sizeof(err));
    if (lfd < 0) { fprintf(stderr, "gwenedeg serve: %s\n", err); return 1; }
    pthread_t drain_th;
    if (pthread_create(&drain_th, NULL, drain_main, &a)) {
        fprintf(stderr, "gwenedeg serve: cannot start the shutdown monitor\n");
        close(lfd);
        engine_stop(a.eng, 0);
        engine_free(a.eng);
        rq_model_free(dm);
        rq_model_free(m);
        return 1;
    }
    engine_describe(a.eng, a.engine_desc, sizeof(a.engine_desc));
    fprintf(stderr, "gwenedeg serve: %s as '%s' (context %d of %d, KV %s, activations per %d%s, %d threads, chat template %s, "
            "vocab index %.0f ms)\ngwenedeg serve: %s\n", path, a.model_id, ctx, a.info.ctx_max, rq_kv_name(kv),
            a.info.act256 ? 256 : a.info.group_size, act256 ? "" : " (the file's choice)", rq_threads(), rq_chat_name(a.info.chat),
            (rq_now() - t0) * 1e3, a.engine_desc);
    if (engine_describe_admit(a.eng, a.admit_desc, sizeof(a.admit_desc)))
        fprintf(stderr, "gwenedeg serve: %s\n", a.admit_desc);
    if (a.spec_mode != SPEC_OFF || dm) {
        char sd[1024], lk[64] = "off";
        engine_describe_spec(a.eng, sd, sizeof(sd));
        if (a.spec_lookup > 0) snprintf(lk, sizeof(lk), "%d guesses (match >= %s%.0d)", a.spec_lookup, a.spec_lmin ? "" : "by cost", a.spec_lmin);
        fprintf(stderr, "gwenedeg serve: speculative decoding %s: draft %s (k <= %d, tau %g), lookup %s; %s\n",
                a.spec_mode == SPEC_AUTO ? "auto" : a.spec_mode == SPEC_FIXED ? "fixed" : "off (requests may ask)", dm ? dname : "none",
                a.spec_k, a.spec_tau, lk, sd);
    } else if (draft_path && !strcmp(draft_path, "mtp")) // (-G 0)
        fprintf(stderr, "gwenedeg serve: speculative decoding off (--draft mtp with -G 0: the MTP block not loaded)\n");
    fprintf(stderr, "gwenedeg serve: listening on http://%s%s%s:%d\n", strchr(host, ':') ? "[" : "", host, strchr(host, ':') ? "]" : "", bound);
    fflush(stderr);
    http_run(lfd, &ho, handle, &a);
    pthread_mutex_lock(&a.mu);
    a.drain_exit = 1;
    pthread_cond_broadcast(&a.cv);
    pthread_mutex_unlock(&a.mu);
    pthread_join(drain_th, NULL);
    fprintf(stderr, "gwenedeg serve: shutting down\n");
    engine_stop(a.eng, 10.0);
    if (!http_wait_conns(5.0)) {
        fprintf(stderr, "gwenedeg serve: connections still open, exiting anyway\n");
        return 0;
    }
    engine_free(a.eng);
    rq_model_free(dm);
    rq_model_free(m);
    pthread_cond_destroy(&a.cv);
    pthread_mutex_destroy(&a.mu);
    fprintf(stderr, "gwenedeg serve: stopped\n");
    return 0;
}
#endif
