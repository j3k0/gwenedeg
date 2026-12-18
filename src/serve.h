/* gwenedeg serve: an OpenAI-compatible HTTP server on the library (gwenedeg.h). Layers, one file each:
 *   http.c       HTTP/1.1 over POSIX sockets: accept loop, one thread per connection, request parsing
 *                (Content-Length bodies, limits), responses (fixed length or chunked), shutdown
 *   serve.c      the OpenAI layer: routes, request JSON -> a Job (chat template, sampling, stop strings,
 *                response_format), the Job's output -> JSON responses / SSE chunks, errors, logging
 *   engine.c     the engine: one thread running every Job on one compute context with continuous
 *                batching (one batched pass per step over all running jobs: decode rows + prompt
 *                chunks), a pool of sequences (slots) with prefix KV reuse; the only code calling
 *                forward passes
 *   constrain.c  constrained decoding for json_schema with a finite set of outputs: schema -> canonical
 *                strings -> byte trie; per step the forced tokens or the token mask
 *   tools.c      tool calls (Qwen3.5 / Qwen3.8): the conversation with tools rendered as their templates do, the
 *                reply's <tool_call> blocks parsed into OpenAI tool_calls as it is generated
 *   json.c       JSON parser / writer
 * serve.c and http.c do not depend on how Jobs are run (Step 10b replaced Step 9's one-job-at-a-time loop
 * with the scheduler behind the same Job interface).
 */
#ifndef GWENEDEG_SERVE_H
#define GWENEDEG_SERVE_H

#include "gwenedeg.h"
#include "json.h"

int serve_main(int argc, char **argv); // `gwenedeg serve ...` (cli.c dispatches here)
int rq_repack_parse(const char *v);     // cli.c: --repack=LIST -> RqModelOpts.repack bits, -1 if unknown
void rq_repack_note(const RqModel *m);  // cli.c: --repack's line on stderr (what was repacked, its cost)

// --------------------------------------------------------------------------- constrained decoding
// A finite set of output strings (the canonical JSON texts a schema allows) and the token-level view
// of it. Decisions are masked at the byte level: a token is allowed if its bytes keep the output a
// prefix of some valid string (any tokenization of a valid string can be produced). Where only one
// continuation is possible up to the next decision, the canonical tokens of that part are forced
// (appended without a forward pass of their own).
typedef struct ConSet ConSet;     // compiled schema (immutable, shared by the requests using it)
typedef struct ConVocab ConVocab; // token bytes -> ids (built once per model)

// schema: the JSON schema object (response_format.json_schema.schema). NULL with a message on error
ConSet *con_compile(const Js *schema, char *err, size_t errlen);
void con_free(ConSet *cs);
int con_count(const ConSet *cs);                  // number of valid strings
const char *con_string(const ConSet *cs, int i, int *len);

ConVocab *con_vocab_new(const RqModel *m);
void con_vocab_free(ConVocab *v);

typedef struct {
    const ConSet *cs;
    int node;     // trie node of the output so far
    int done;     // a complete valid string
} ConState;
void con_start(ConState *st, const ConSet *cs);
// tokens forced from the current state (appended to out; state advanced over them); RQ_OK or an error
int con_forced(ConState *st, const RqModel *m, RqTokens *out);
// the allowed tokens at the current state: allow[t] = 1 for each (listed in list[0..*n)); the caller
// clears them after the step (allow[list[i]] = 0). Returns the count (0: no token fits)
int con_mask(const ConState *st, const ConVocab *v, unsigned char *allow, int *list, int maxlist);
// advance over the bytes of a sampled token (0 if they leave the valid strings)
int con_advance(ConState *st, const char *bytes, int len);

// ---------------------------------------------------------------------------------------- tool calls
// a request's messages (serve.c parses them; texts trimmed as the Qwen3.5 / 3.8 templates do)
enum { MSG_SYSTEM = 0, MSG_USER = 1, MSG_ASSISTANT = 2, MSG_TOOL = 3 };
typedef struct { char *name; const Js *args; JsDoc *doc; } MsgCall; // an earlier call: args an object or NULL (doc: owned)
typedef struct { int role; char *text, *reasoning; MsgCall *calls; int ncalls; } Msg; // reasoning: reasoning_content or NULL

typedef struct ToolSet ToolSet;   // a request's tools: their rendering and parameter types (immutable)
ToolSet *tools_compile(const Js *tools, char *err, size_t errlen); // OpenAI's tools array; NULL with a message
void tools_free(ToolSet *ts);
int tools_count(const ToolSet *ts);
// the conversation (the Qwen3.5 / Qwen3.8 template with tools: tools.c), ending with the generation prompt; RQ_OK,
// else an error with a message in err (RQ_ERR_ARG: the request's fault)
int tools_render(const RqModel *m, int chat, const ToolSet *ts, const Msg *msg, int n, int thinking, RqTokens *out,
                 char *err, size_t errlen);
// an assistant message as the template renders it after the generation prompt (the reply the model would have
// written: [R "\n</think>\n\n"] C, the calls; no <|im_end|>), appended to out as text
int tools_reply_text(const RqModel *m, int chat, const Msg *x, int thinking, JBuf *out);

typedef struct { char **v; int n, cap; } StrList;
void strlist_free(StrList *l);
int strlist_push(StrList *l, char *s); // takes ownership of s; -1 on allocation failure (s freed)
unsigned long long tool_call_id(unsigned long long seed, int k); // the calls' ids ("call_%016llx")
// the inside of a <tool_call> block -> tool_calls items ('"id": ..., "type": "function", "function": {...}', the
// members without the braces) appended to calls; the number of calls, -1 if malformed (complete: the block was closed)
int tool_parse_calls(const ToolSet *ts, const char *s, size_t n, int complete, StrList *calls, unsigned long long seed);
// the reply's content scanned as it is generated: content that cannot be part of a call goes on to `content`, calls
// to `calls`; returns 1 once the generation should stop (text after the calls; one call done with single)
typedef struct {
    const ToolSet *ts;
    int state, ncalls, single;
    unsigned long long seed; // the calls' ids
    JBuf hold;               // text not decided yet
    JBuf ws;                 // the whitespace before the open block
} ToolScan;
void tscan_init(ToolScan *s, const ToolSet *ts, int single, unsigned long long seed);
int tscan_push(ToolScan *s, const char *bytes, size_t n, int final, JBuf *content, StrList *calls);
void tscan_free(ToolScan *s);
// Python's json.dumps(ensure_ascii=False) (transformers' tojson) of a value / a string / a float
void py_json(JBuf *b, const Js *v);
void py_str(JBuf *b, const char *s, size_t n);
void py_float(JBuf *b, double x);

// Inkling-2's chat template (src/chat_ink.c): the JSON object {messages, tools, reasoning_effort} rendered to text appended
// to out; 0, or -1 with the template's error message
int ink_chat_render(const Js *req, JBuf *out, char *err, size_t errlen);

// Inkling-2's reply parsing (chat_ink.c): the generated reply is a sequence of <|message_model|> messages, each
//   <|content_thinking|> TEXT <|end_message|>   reasoning (-> reasoning_content)
//   <|content_text|> TEXT <|end_message|>       the answer (-> content, stop strings)
//   NAME <|content_invoke_tool_json|> {"name": .., "args": {..}} <|end_message|>  a tool call
// then <|content_model_end_sampling|> (the eos). The parser walks the tokens (the special tokens are added
// tokens, one id each); the engine drives it per generated token, the CLI re-runs it over a reply.
typedef struct {
    const RqModel *m;
    int st;            // the state: INK_ST_* below
    int mmsg, mthink, mtext, mtoolj, mend, meos; // the special ids (-1: absent, never matched)
    JBuf name, args;   // a tool call's name (raw bytes of the tokens between the header and the tool content)
                       // and its payload (the bytes after <|content_invoke_tool_json|>)
    unsigned long long seed; // the calls' ids
    int ncalls, single;      // calls parsed; parallel_tool_calls: false (stop after the first)
} InkScan;
// the parser's states (which a token's bytes belong to)
enum { INK_ST_HEAD = 0, INK_ST_NAME, INK_ST_THINK, INK_ST_TEXT, INK_ST_ARGS };
// inkscan_token's events (a bitmask): the state changed / a call is complete / the reply is over
enum { INK_EV_NONE = 0, INK_EV_MEND = 1, INK_EV_CALL = 2, INK_EV_DONE = 4 };
void inkscan_init(InkScan *s, const RqModel *m, unsigned long long seed, int single); // looks up the special ids
int inkscan_token(InkScan *s, int tok);       // walk one token; the events (INK_EV_CALL: s->name / s->args ready;
                                              // INK_EV_DONE at <|content_model_end_sampling|>); the new state in s->st
void inkscan_free(InkScan *s);
// s->name / s->args -> one tool_calls item ('"id": ..., "type": "function", "function": {...}', without the braces)
// appended to out, the calls' id from the seed and s->ncalls (which it then bumps); the arguments re-serialized as the
// template renders them (the top level sorted). 0, or -1 if there is no usable call (nothing written)
int ink_call_item(InkScan *s, JBuf *out);
// ink_call_item (if it made a call) into calls; *bad set when the push failed. The engine uses it at the call's
// <|end_message|> and at out_end (a payload cut by the reply's end: the call if its JSON made it)
void ink_call_push(InkScan *s, StrList *calls, int *bad);
// a whole reply (the token ids) parsed after the fact: the reasoning and content blocks (joined in order) and the calls
int ink_reply_parse(const RqModel *m, const int *toks, int n, unsigned long long seed, JBuf *reasoning, JBuf *content,
                    StrList *calls);
// an assistant message (reasoning / content / tool_calls) as the template renders the reply the model generated
// (<|message_model|> per block, no trailing <|content_model_end_sampling|>: that is generated after it); force_reply
int ink_reply_text(const Msg *x, JBuf *out);

// Mistral 5 / NemoChonk chat template & streaming reply parser (src/chat_m5.c)
int m5_chat_render(const Js *req, JBuf *out, char *err, size_t errlen);
int m5_reply_text(const Msg *x, JBuf *out);
typedef struct {
    const RqModel *m;
    int st;
    int mthink, mthinke, mcall, margs;
    JBuf name, args;
    unsigned long long seed;
    int ncalls, single;
} M5Scan;
enum { M5_ST_TEXT = 0, M5_ST_THINK, M5_ST_CALL_NAME, M5_ST_CALL_ARGS };
enum { M5_EV_NONE = 0, M5_EV_STATE = 1, M5_EV_CALL = 2 };
void m5scan_init(M5Scan *s, const RqModel *m, unsigned long long seed, int single);
int m5scan_token(M5Scan *s, int tok);
void m5scan_free(M5Scan *s);
void m5_call_push(M5Scan *s, StrList *calls, int *bad);
int m5_reply_parse(const RqModel *m, const int *toks, int n, unsigned long long seed, JBuf *reasoning, JBuf *content,
                   StrList *calls);

// the conversation of a chat completion request as gwenedeg serve renders it (`gwenedeg -m render` with "request"); RQ_OK or
// an error with its message; *thinking: the request's thinking mode
int serve_render(RqModel *m, const Js *body, RqTokens *out, int *thinking, char *err, size_t errlen);

// ------------------------------------------------------------------------------------------- engine
enum { JOB_QUEUED = 0, JOB_RUNNING = 1, JOB_DONE = 2 };
enum { FINISH_NONE = 0, FINISH_STOP = 1, FINISH_LENGTH = 2 };

typedef struct Job Job;
struct Job {
    // request (filled by serve.c before job_submit; read-only for the engine)
    RqTokens prompt;            // the rendered conversation, ending with the assistant header
    int max_new;                // generated tokens at most (>= 1)
    float temperature, top_p;
    int top_k;                  // 0: off
    unsigned long long seed;
    int thinking;               // the reply starts in a <think> block: reasoning / content split
    const ConSet *con;          // json_schema constraint, or NULL
    char **stop;                // stop strings (content only)
    int nstop;
    int top_logprobs;           // < 0: no logprobs; else the number of alternatives per token (<= 20)
    int no_cache;               // prefill from position 0 (cache_prompt: false)
    int dk_tried;               // (engine.c) a load from the disk tier was planned for it once already
    int mem_waited;             // (engine.c) it waited for memory (--admit bound; logged once)
    double t_mw;                // (engine.c) since when it is refused for memory at the head of the queue (0: not)
    const ToolSet *tools;       // parse tool calls in the reply (tool_choice auto), or NULL
    int single_call;            // parallel_tool_calls: false (stop after the first call)
    unsigned long long call_seed; // the calls' ids
    double deadline;            // rq_now() time limit, 0 = none
    RqTokens force;             // force_reply (a benchmark hook, scripts/replay_sessions.py): the reply's tokens, fed as if
                                // sampled (in passes of several rows), then the end token; empty: generate
    // speculative decoding (engine.c, docs/server.md): SPEC_OFF / SPEC_AUTO / SPEC_FIXED, the draft model's guesses per
    // pass at most (0: none; needs EngineOpts.draft), tau, the prompt lookup's guesses at most (0: none), its shortest
    // match (0: the default). serve.c: the server's defaults, or the request's "speculative" object (engine_submit:
    // with --admit bound on Qwen3.5 / 3.8, the guesses capped at what one -c job can hold, >= the server's spec_kmax)
    int spec, spec_k, spec_lookup, spec_lmin;
    float spec_tau;
    char client[64];            // calling agent harness / client label (for /status telemetry)

    // output (written by the engine under mu; serve.c reads it under mu)
    void *mu, *cv;              // pthread mutex / condition (engine.c)
    JBuf content, reasoning;    // text so far (content: what passed the stop strings)
    JBuf logprobs;              // JSON array items (comma-separated) of the generated tokens
    StrList calls;              // tool calls parsed so far (tool_parse_calls' items)
    int state;                  // JOB_*
    int finish;                 // FINISH_*
    int status;                 // 0, or an HTTP error status (with errmsg / errcode)
    char errmsg[300], errcode[48];
    int n_prompt, n_cached, n_gen;
    int n_slot, n_common;       // the slot's (or the copy source's) length at admission, its common prefix with the prompt
    int copied;                 // the prefix was copied from another slot (rq_seq_copy)
    double mem_wait, lease;     // --admit bound / chunk: s of queue time refused for memory, the lease in bytes (0: worst)
    int chunked, renewals;      // --admit chunk: (engine.c) its lease renewed so many times
    double paused;              // --admit chunk: s parked (a renewal denied)
    int swaps;                  // --admit chunk: swapped out to disk so many times (the oldest job's renewal needed its memory)
    int yields;                 // --admit-yield: its seat given up so many times (paused includes the time without one)
    double swapped;             // ... and s out of memory (from the swap-out's start to the swap-in's end)
    double t_submit, t_start, t_first, t_end; // rq_now()
    int cancel;                 // set by the connection (client gone): the engine stops at the next step
    int refs;                   // the submitter and the engine
    int slot;                   // the sequence (slot) used
    // speculation's counters (timings): decode passes; per source the passes with guesses, guesses, accepted ones
    int sp_passes, sp_model[3], sp_lookup[3], sp_draft_rows, sp_refed; // (refed: positions fed again after a rollback: 0)
    int sp_mtp_approx;          // --draft mtp: the MTP view's rows that took zeros for an unknown hidden state (-1: no MTP view)
};

enum { SPEC_OFF = 0, SPEC_AUTO = 1, SPEC_FIXED = 2 };
// --admit (docs/memory-admission.md): worst: the pool sized for every slot at -c; bound: a job admitted on its lease
// (prompt + max tokens) within --kv-mem; chunk: on prompt + --admit-chunk tokens, renewed by chunks (parked if denied;
// --admit-yield: a long one gives its seat to a waiting one, round-robin)
enum { ADMIT_WORST = 0, ADMIT_BOUND = 1, ADMIT_CHUNK = 2 };

typedef struct {
    const char *model_path;
    int ctx;                    // positions per sequence (slot)
    int kv_type;
    int batch;                  // prompt tokens per pass when no job is decoding (-b)
    int chunk;                  // prompt tokens per pass while other jobs decode (--chunk)
    int parallel;               // running jobs at most (--parallel; 0: 16)
    int slots;                  // sequences in the pool (running jobs + prefix caches; 0: parallel + 4)
    double kv_mem;              // GiB for the pool at most (slots x rq_seq_mem of ctx positions; 0: half the RAM, at most MemAvailable)
    int copy_min;               // copy a cached prefix into another slot if that saves >= this many tokens (0: never)
    int queue;                  // queued jobs at most (waiting, not running)
    int verbose;
    int checkpoints;            // Qwen3.5: recurrent-state checkpoints per slot (0: 4; engine.c, ck_plan_job)
    // speculative decoding (engine.c): the draft model (NULL: none; rq_spec_check passed), the cost calibration's
    // context length (0: rq_pass_cost_default), whether a request may speculate at all (calibrate when set)
    RqModel *draft;
    int calib;
    int spec_used;              // requests speculate by default (the cost calibration runs at the start)
    int spec_kmax;              // the default guesses per pass at most (either source): the transient checkpoints counted
    int draft_mtp;              // the draft is the model's MTP view (--draft mtp, rq_mtp_load): its block's index (blk.N), else 0
    int mtp_vocab;              // ... its vocabulary subset (RqMtpOpts.vocab; 0: all)
    // the disk tier (engine.c, "the disk tier"): saved sequences in kv_disk/<model fingerprint>-<KV type>/ (NULL: off),
    // at most kv_disk_max GiB (0: half the free space at the start, our files included), a slot saved when a job would
    // discard >= kv_disk_min of its tokens (and at shutdown); kv_disk_free GiB of the file system kept free (the unused
    // directories next to ours removed first; room for one full session kept whatever the free space)
    const char *kv_disk;
    double kv_disk_max, kv_disk_free;
    int kv_disk_min;
    int admit;                  // ADMIT_*
    double admit_margin;        // GiB kept free of MemAvailable (bound, chunk: step 3's live budget)
    int admit_chunk;            // chunk: a lease's chunk in generated tokens (> 0)
    int admit_yield;            // chunk: a job yields its seat after this many chunks when others wait for one (0: never)
} EngineOpts;

typedef struct {                // --admit bound / chunk, /health (bytes; live: step 3's, has_live 0 without MemAvailable)
    double budget, live, committed, resident;
    int has_live, waiting;      // waiting: jobs refused for memory at the head of the queue (0 / 1)
    int chunk, parked, swapped; // --admit chunk; the jobs parked for memory, swapped out (yielded ones included)
    int yield, yielded;         // --admit-yield; the jobs without a seat (in their slot or swapped out)
} EngineMem;

#define ENGINE_SNAP_MAX 32
typedef struct {                // live in-flight / queued job progress snapshot for /status
    int id, slot;
    char state[16];             // "prefill", "decode", "queued", "waiting_mem", "parked", "swapped", "yielded"
    char client[64];            // calling agent harness / client label
    int prompt_total, prompt_cached;
    int prefill_done, prefill_total;
    int gen_done, gen_max;
    int sp_drafted, sp_accepted;
    double t_submit, t_start, t_first;
} EngineJobSnap;

typedef struct Engine Engine;
Engine *engine_start(RqModel *m, const EngineOpts *o, char *err, size_t errlen);
// queue the job (refs: the engine takes one); 0 = queued, -1 = queue full, -2 = shutting down
int engine_submit(Engine *e, Job *j);
void engine_stop(Engine *e, double grace); // reject the queue, let the running jobs finish (grace s), join
void engine_free(Engine *e);                // (after engine_stop, once no connection uses it)
int engine_queued(Engine *e, int *running); // waiting jobs; *running: jobs running
void engine_describe(Engine *e, char *buf, size_t n); // the effective pool / batching settings (one line)
void engine_describe_spec(Engine *e, char *buf, size_t n); // speculation: the cost model, the choice by position
int engine_describe_admit(Engine *e, char *buf, size_t n); // --admit bound / chunk: the budget, a lease's terms (0: worst, no line)
int engine_mem(Engine *e, EngineMem *out); // --admit bound / chunk: the memory as last published (0: worst, nothing)
int engine_jobs(Engine *e, EngineJobSnap *out, int cap); // live snapshot of running + queued jobs (returns count)
const ConVocab *engine_vocab(Engine *e);
#define SPEC_GUESS_MAX 16 // guesses per pass of a request at most (either source)

Job *job_new(void);
void job_release(Job *j);                    // drop a reference (freed at 0)
void job_lock(Job *j);
void job_unlock(Job *j);
// under the lock: one wait for news of at most `seconds` (monotonic; may wake early: re-check the job's
// state); 0 on timeout
int job_wait(Job *j, double seconds);

#endif
