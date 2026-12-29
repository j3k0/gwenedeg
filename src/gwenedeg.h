/* gwenedeg: Qwen3 (and Qwen3.5-0.8B) inference on the CPU, as a library (the engine of the gwenedeg CLI, src/cli.c).
 *
 * Three kinds of objects (docs/library.md):
 *   RqModel  the model: hyperparameters, weights (repacked for the kernels at load), tokenizer, chat
 *            templates. Loaded once, read-only afterwards: any number of sequences and compute
 *            contexts may use it. Several models can be loaded at once (a draft and a target model;
 *            tests/api_test.c --two: each gives the bits it gives alone) if they have the same
 *            activation group size, a process-wide setting of the kernels (GGUF 32, .bin 64:
 *            rq_model_load refuses another one while a model is loaded).
 *   RqSeq    a sequence: its own KV cache (capacity and element type chosen per sequence), the
 *            number of positions in it, the tokens at those positions, and an RNG state for sampling.
 *   RqCtx    a compute context: the activation / scratch buffers of the forward passes (decode and
 *            batched prefill, for up to max_batch rows), the threads' synchronization state, the
 *            logits of the last call, profiling. The threads are a process-wide pool (rq_threads_init)
 *            that runs one job at a time: one forward pass (or rq_sample_batch, rq_seq_copy, a load)
 *            at a time per process, so the passes of several contexts (models) alternate on one
 *            calling thread, never concurrently. A context and its sequences belong to one model.
 * The forward passes take the sequence(s) explicitly: rq_decode (one token of one sequence),
 * rq_prefill (tokens of one sequence, in chunks), rq_forward_batch (one chunk of rows from several
 * sequences, each row at its own sequence's next position).
 *
 * Results are bit-identical for any thread count, chunk size and batch composition: a sequence's
 * logits do not depend on what it is batched with (tests/api_test.c). Nothing here prints or exits;
 * errors are returned as RQ_ERR_* codes (negative), with a message where it helps.
 */
#ifndef GWENEDEG_H
#define GWENEDEG_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    RQ_OK = 0,
    RQ_ERR_ARG = -1,       // invalid argument (token id, length, mode, unknown name, ...)
    RQ_ERR_NOMEM = -2,     // allocation failed
    RQ_ERR_CONTEXT = -3,   // the tokens do not fit in the sequence's capacity (context length)
    RQ_ERR_STATE = -4,     // not possible on this object (e.g. a model loaded without weights)
    RQ_ERR_LOAD = -5,      // model file missing, unreadable, corrupt or unsupported
    RQ_ERR_IO = -6,        // a file could not be written or read (a saved sequence: rq_seq_save / rq_seq_load)
    RQ_ERR_MISMATCH = -7,  // not a saved sequence of this model and KV type (another file, model, layout; corrupt)
};
const char *rq_strerror(int err);
double rq_now(void); // monotonic clock, seconds

// ---------------------------------------------------------------------------------------- threads
// Threads per job of the process-wide pool: n > 0, else OMP_NUM_THREADS, else nproc - nproc/8
// (Apple Silicon: the performance cores). Call before loading a model; later calls do not resize a
// started pool, nor change the count once a compute context exists. Also reads the tuning knobs
// GWENEDEG_SPIN / GWENEDEG_SYNC (src/threads.h); returns a warning about them to show, or NULL
const char *rq_threads_init(int n);
int rq_threads(void);
// getenv(name), for a GWENEDEG_* name not set its deprecated RUNQ_* one (the names before 2026-11-22): every
// environment variable the library and the CLI read (GWENEDEG_CHAT_DUMP, GWENEDEG_SMB, ...) goes through it
const char *rq_getenv(const char *name);

// ------------------------------------------------------------------------------------------ model
typedef struct RqModel RqModel;

// The default context length cap (RqModelOpts.ctx_len 0): the model's maximum, at most this many positions
// (Qwen3's 40,960; the 2507 models' 262,144 would reserve 38.6 GB of KV cache address space per sequence)
#define RQ_CTX_DEFAULT_MAX 40960

typedef struct {
    int ctx_len;        // context length cap (0 = the model's maximum, at most RQ_CTX_DEFAULT_MAX; larger
                        // values up to the model's maximum are taken as given): the default sequence capacity
    int tokenizer_only; // only the header / metadata and the tokenizer (no weights, no forward passes)
    int no_tokenizer;   // only the weights (rq_dequant_rows)
    double mem;         // the memory check, before any weight is read (rq_model_mem): the estimate must fit in this many
                        // GiB; 0 = in MemAvailable (Linux /proc/meminfo; no check where it is unknown), < 0 = no check
    int kv_bits;        // bits per KV cache value of the sequence the check counts, K and V averaged (rq_kv_bits of its
                        // type: 32 f32, 16 f16 / bf16, 8 q8, 6 q4, 4 q4k4; 0: 16)
    int page_cache;     // the file's page cache after the repack (the loader reads it with pread): 0 = dropped
                        // if the file is >= 1/4 of the RAM, 1 = dropped, -1 = kept
    int checkpoints;    // Qwen3.5: the checkpoint slots of the sequence the check counts (rq_seq_set_checkpoints; 0: the
                        // default 2)
    int repack;         // the IQ3_XXS / IQ3_S matmul weights repacked losslessly as 4-bit codes (gwenedeg --repack): the same
                        // values and bit-identical results, less decode work per weight (faster where the matmuls are
                        // compute-bound), 4.19 bits per weight instead of 3.44 / 3.19 (more RAM; the memory check counts
                        // it). RQ_REPACK_ALL, or RQ_REPACK_IQ3_S / _IQ3_XXS bits: those types only; 0 / < 0: none
                        // (default). AVX-512 builds only (elsewhere ignored). rq_repack_info: what it costs
    int act256;         // one activation scale per 256 values instead of per 32 (docs/v4h.md sections 9-14): a different
                        // arithmetic definition (results differ slightly), faster Q2_K / i-quant and K-quant matmuls on
                        // AVX-512 (prefill GEMMs ~1.2x; Q4_K / Q5_K ~1.05x; the generic and NEON builds compute the same bits
                        // with the generic kernels). 0 (default): the file's choice, on for GGUF files whose matmul weights
                        // are mostly Q2_K / i-quants / K-quants, off for Q8_0 / F32 / BF16 / NariQ / .bin files (RqModelInfo
                        // .act256: what was taken); > 0 on (gwenedeg --act256), < 0 off (--no-act256). Every build and path
                        // gives the same results under either. Never on for NariQ (trellis) files or a hidden size not a
                        // multiple of 256 (> 0: a warning)
    int load_only;      // validate the metadata and every required tensor header / shape / type, then stop before
                        // reading tensor payloads or building the tokenizer (gwenedeg --load-only). The memory
                        // estimate is still computed, but not checked: no sequence or runtime buffers are needed
    const char *loop_adapter; // optional Looped-Qwen3.8-Flash-Next .safetensors adapter overlay (qwen4exp only)
    int loop_passes;    // number of core passes T when loop_adapter is set (0 = default 2; 1 = stock identity)
    float loop_cd_omega;// optional LoopCD-Hidden strength (0.0 = off)
    int fast_act;       // opt-in 6-bit AVX2 activation quantization (gwenedeg --fast-act; 0 = off/env, > 0 = on, < 0 = off):
                        // unlocks deferred vpmaddwd & removes vpsignb on AVX2/Zen 2 IQ4_XS/Q8_0/Q4T prefill (+50-120%,
                        // slightly lossy; ignored on AVX-512 VNNI / NEON / generic builds)
    const char *repack_cache; // optional directory for disk-backed mmap repack cache (gwenedeg --repack-cache <dir>
                              // or GWENEDEG_REPACK_CACHE): eliminates cold repack time & anonymous swap on q4e / m5
    int moe_k;          // opt-in MoE active expert cap (gwenedeg --moe-k <K>; 0 = model default n_used)
    float moe_mass;     // opt-in adaptive MoE cumulative router mass threshold (gwenedeg --moe-mass <0..1>; 0 = off)
    int moe_min_k;      // floor on active experts when --moe-mass is active (gwenedeg --moe-min-k <K>; 0 = default 2)
} RqModelOpts;
enum { RQ_REPACK_ALL = 1, RQ_REPACK_IQ3_S = 2, RQ_REPACK_IQ3_XXS = 4 };

// A qwen3.c .bin (with its .tokenizer / .template* side files) or a GGUF file (Q8_0, Q3_K_M .. Q5_K_M), by
// magic. NULL on failure, with the reason in err (e.g. "GGUF <path>: tensor ... not found"; a model whose
// estimate does not fit: "... needs ~N GiB ...", RqModelOpts.mem)
RqModel *rq_model_load(const char *path, const RqModelOpts *opts, char *err, size_t errlen);
void rq_model_free(RqModel *m);

// The MTP (multi-token prediction) block of a loaded qwen35 model (nextn_predict_layers 1: blk.<n_layers>, e.g.
// Qwen3.8-27B's blk.64) as a model of its own, for the speculative loop's guesses (TODO S9, docs/notes/qwen38-speculative.md):
// one gated full-attention layer whose input row is eh_proj([enorm(embedding) | hnorm(h)]), h = the target's final
// hidden state at the previous position (RqSegment.hidden of the target's pass, given as the view's RqSegment.h_in),
// and whose output goes through shared_head_norm and the target's classifier: row q (token x_q, h_{q-1}) predicts
// x_{q+1}. Its block is converted here (the target's load only validated it, and its estimate does not count it). It
// shares the target's mapping, tokenizer, token_embd and classifier: free its contexts, sequences and the view itself
// before the target. rq_seq_* / rq_ctx_* / the forward passes / seqfile take it as any model (its sequences: one
// attention layer's KV cache, truncatable anywhere); rq_model_info: n_layers 1, linear_layers 0, a fingerprint of its
// own; rq_model_mem: the block's weights, a context's buffers and one sequence (not the target's tokenizer / metadata).
// NULL with the reason in err ("no MTP block", "optional MTP tensors (nextn.embed_tokens / shared_head_head) not
// supported", the memory estimate as rq_model_load's)
// The logit of a row outside an MTP view's vocabulary subset (RqMtpOpts.vocab): finite, not -inf (the builds assume
// finite math: -Ofast / -ffast-math; clang calls an infinity there undefined), far below any real logit: an argmax never
// takes it, expf(it - max) is 0, it / temperature stays finite down to a temperature of 1e-8
#define RQ_LOGIT_OFF (-1e30f)
typedef struct {
    int vocab;   // classifier rows 0..vocab-1 and the added tokens (the tokenizer's first added id..vocab_size-1), both
                 // rounded out to 16-row blocks; the logits of the other rows are RQ_LOGIT_OFF. 0 (or a vocab reaching
                 // the added ones): all
    double mem;  // as RqModelOpts.mem: the view's estimate must fit in this many GiB; 0 = MemAvailable, < 0 = no check
} RqMtpOpts;
RqModel *rq_mtp_load(const RqModel *target, const RqMtpOpts *o, char *err, size_t errlen);
// RqMtpOpts.vocab for a larger vocabulary (gwenedeg -D mtp / gwenedeg serve --draft mtp without --mtp-vocab; Qwen3.8-27B: the
// acceptance of 151,643 and within 1% of all at -G 6 --tau 0.5, the most tok/s; TODO S9d)
#define RQ_MTP_VOCAB_DEFAULT 100000
// An MTP view's sequence followed by a caller that batches its rows itself (gwenedeg serve; rq_spec_run does this inside).
// The h inputs of the view's next n rows (positions rq_seq_len(view) ..): row q takes the target's final hidden state at
// q - 1 from H (hn rows for positions h0 ..; H NULL or hn 0: none), else the one kept with the sequence (rq_mtp_keep),
// else zeros (row 0: zeros, exact). Returns how many took zeros for an unknown state (RqSpecStats.mtp_approx's);
// RQ_ERR_ARG: not a view
struct RqSeq; // (the sequence API: below)
int rq_mtp_hin(const struct RqSeq *view, const float *H, int h0, int hn, int n, float *hin);
// the rows appended since length len0 (with rq_mtp_hin's inputs, or a guess's own h') are final (rq_seq_common_prefix
// keeps them): hvalid len0 -> the length, if hvalid == len0; else nothing
void rq_mtp_final(struct RqSeq *view, int len0);
// the target's final hidden state at pos (>= 0; may be past the view's end at its capacity) kept with the view's
// sequence: the h of row pos + 1. h NULL: none kept (pos ignored). RQ_ERR_ARG: not a view, pos < 0 with h
int rq_mtp_keep(struct RqSeq *view, int pos, const float *h);
// the kept state's position (-1: none, or not a view's sequence) and, if h != NULL and it has one, the state (dim floats)
int rq_mtp_kept(const struct RqSeq *view, float *h);

typedef struct {
    int dim, hidden_dim, n_layers, n_heads, n_kv_heads, head_dim, vocab_size;
    int seq_len;           // context length (the ctx_len cap applied)
    int ctx_max;           // the model's context length (metadata), before the cap
    int group_size;        // activation quantization group (64 .bin, 32 GGUF)
    int shared_classifier; // classifier tied to the token embeddings
    int gguf;              // loaded from a GGUF file
    int bos, eos;          // generation ends at either
    const char *warning;   // a load-time warning to show (e.g. weights not packable), or NULL
    int chat;              // chat template variant, RQ_CHAT_* (below)
    float rope_theta;      // RoPE base
    int linear_layers;     // Qwen3.5: linear-attention layers, whose recurrent state cannot be rewound (rq_seq_truncate,
                           // rq_seq_checkpoint_at); 0 for Qwen3
    unsigned long long fingerprint; // of the model file (its size, first MiB, last 64 KiB): the owner of saved sequences
    int act256;            // one activation scale per 256 (RqModelOpts.act256 as taken: the file's choice or forced)
    int fast_act;          // opt-in 6-bit AVX2 activation quantization (RqModelOpts.fast_act as taken)
    int inkling;           // an inkling2_loop model (the looped MoE; loader only until its forward pass lands)
    int hdim;              // MTP hidden state width (dim for Qwen3/3.5, hc * dim for qwen4exp)
} RqModelInfo;
void rq_model_info(const RqModel *m, RqModelInfo *info);

// Memory estimates, in bytes (docs/usage.md, "Memory check at load"). rq_model_load computes them from the tensor directory before
// reading any weight, and checks total against the budget (RqModelOpts.mem); a model loaded without weights
// has none (RQ_ERR_STATE)
typedef struct {
    size_t kv;          // KV cache (both halves, whole attention blocks) and the token array: address space, touched as used
    size_t state;       // Qwen3.5: the recurrent state of the linear-attention layers (0 for Qwen3)
    int checkpoints;    // copies of the state a sequence keeps at most (rq_seq_checkpoint_at; each allocated at its first use)
    size_t total;       // kv + (1 + checkpoints) x state
} RqSeqMem;
typedef struct {
    size_t weights;     // the weights in memory: repacked (or the mapped file a .bin on the generic kernels runs from), norms
    size_t runtime;     // the tokenizer, the file's metadata, a compute context of RQ_BATCH_MAX rows (rq_ctx_new)
    RqSeqMem seq;       // one sequence of the context length (RqModelOpts.ctx_len / kv_bits)
    size_t total;       // weights + runtime + seq.total: what the check counts
    double budget;      // what it was checked against (bytes; 0: no check)
    int budget_src;     // 0 none, 1 MemAvailable, 2 RqModelOpts.mem
    size_t read;        // the weights a one-row pass reads (rq_pass_cost_default): = weights for a loaded model; an MTP
                        // view (rq_mtp_load): its block + norms, the target's classifier rows it computes, an embedding row
} RqModelMem;
int rq_model_mem(const RqModel *m, RqModelMem *mem);
// the memory of one sequence (as rq_seq_new(m, capacity, kv_type) allocates it, checkpoints included); RQ_ERR_ARG
// as rq_seq_new
int rq_seq_mem(const RqModel *m, int capacity, int kv_type, RqSeqMem *mem);
// MemAvailable of /proc/meminfo in bytes (Linux), or -1 where unknown
double rq_mem_available(void);

// RqModelOpts.repack for a loaded model: per type of its matmul weights (the MTP block not counted) what the repack costs
// (exact, from the shapes), and IQ1_S / IQ1_M, which are always stored as codes (not optional: their cost is in every
// load). What it gains depends on the machine and the threads: gwenedeg --repack-info loads the model with each choice in
// turn and times it (rq_pass_times). RQ_ERR_STATE: no weights
#define RQ_REPACK_TYPES 4
typedef struct {
    const char *type;     // the file's type ("IQ3_S")
    int bit;              // its RqModelOpts.repack bit (RQ_REPACK_IQ3_S, ...); 0: always stored as codes (IQ1_S / IQ1_M)
    int repacked;         // the model was loaded with it repacked (bytes: repacked)
    int mats;             // its matmul weights
    double share;         // their share of the matmul weights' values
    size_t bytes, extra;  // their bytes in memory now; the repack's additional bytes (bit 0: over the file's)
} RqRepackType;
typedef struct {
    int available;        // 1: this build has the repacked kernels (AVX-512 VNNI); 0: RqModelOpts.repack does nothing
    int n;                // types below (the repackable ones first)
    RqRepackType t[RQ_REPACK_TYPES];
    size_t weights;       // the weights in memory now (rq_model_mem's)
    size_t extra;         // the repack's additional bytes for the types not repacked yet
} RqRepackInfo;
int rq_repack_info(const RqModel *m, RqRepackInfo *info);
// A decode step (rq_decode) and a 4-row pass with every row's logits (an MTP verify pass at -G 3, rq_prefill) of a loaded
// model at position 32 (rq_seq_fill_synthetic), the fastest of reps each (after a warm-up), seconds. On the caller's
// threads; its own context and sequence (~ a few MB)
int rq_pass_times(const RqModel *m, int reps, double *t1, double *t4);

// --------------------------------------------------------------------------------------- sequence
typedef struct RqSeq RqSeq;

// KV cache type of a sequence: the element type, and the attention's arithmetic. f32 / bf16 / f16: the fp32 attention
// on the exactly converted values. bf16-dot / f16-dot (opt-in, gwenedeg --attn bf16): the bf16 dot-product attention (q,
// K, the softmax weights and V rounded to bf16, the products as vdpbf16ps does them: ~2x the attention rate on an
// AVX512_BF16 CPU, less accurate; definition in kernels_avx512.h), on a bf16 cache (its own V layout) or an f16 cache
// (as f16, rounded again to bf16 when read: slower, a double rounding). q8 / q4 / q4k4 (TODO G3): an 8-bit cache, 8-bit
// K with 4-bit V, 4-bit K and V (int8, or Q4_0's 16 levels, per 32 dims of a position with a bf16 scale; K and V stored
// Walsh-Hadamard rotated, q rotated alike and the output back: definition in forward.c, "8-bit / 4-bit KV cache";
// docs/kv-quant.md): ~0.53 / ~0.41 / ~0.28 of the f16 cache's bytes; q8 / q4 / q4k4: the fp32 attention on the
// dequantized values, -dot: the bf16 dot-product attention on them. head_dim a power of two. q4k4's 4-bit K: for
// Qwen3.5 / 3.8 (KL there ~ q4's); Qwen3's 4-bit K is unusable. Every path of the sequence uses its type
enum { RQ_KV_F32 = 0, RQ_KV_BF16 = 1, RQ_KV_F16 = 2, RQ_KV_Q8 = 3, RQ_KV_BF16_DOT = 5, RQ_KV_F16_DOT = 6, RQ_KV_Q8_DOT = 7,
       RQ_KV_Q4 = 8, RQ_KV_Q4K4 = 9, RQ_KV_Q4_DOT = 12, RQ_KV_Q4K4_DOT = 13, RQ_KV_DEFAULT = RQ_KV_F16 };
const char *rq_kv_name(int kv_type);   // "f32", "bf16", "f16", "bf16-dot", "f16-dot", "q8", "q8-dot", "q4", "q4-dot", "q4k4", ...
int rq_kv_parse(const char *name);     // the type, or RQ_ERR_ARG
int rq_kv_bits(int kv_type);           // bits per cache value, K and V averaged, scales not counted (RqModelOpts.kv_bits):
                                       // 32, 16, 8, 6 (q4) or 4 (q4k4); 0 if not a type

// capacity: positions (0 = the model's seq_len); the KV cache is address space, touched as used
RqSeq *rq_seq_new(const RqModel *m, int capacity, int kv_type, int *err);
void rq_seq_free(RqSeq *s);
void rq_seq_reset(RqSeq *s);                   // empty (position 0)
// keep positions 0..n-1 (n <= the current length). A model with linear-attention layers (Qwen3.5,
// RqModelInfo.linear_layers) cannot rewind their state: unless n is the current length, the sequence goes back
// to its longest checkpoint at or below n (rq_seq_checkpoint_at), else to 0. Callers read rq_seq_len afterwards
// and prefill the rest again (the results are then those of an uninterrupted run)
int rq_seq_truncate(RqSeq *s, int n);
int rq_seq_keep(const RqSeq *s, int n);        // the length rq_seq_truncate(s, n) would keep (n for Qwen3)
// Qwen3.5: keep the recurrent state at length pos (>= the current length) as a checkpoint, taken by the forward
// pass that reaches it (or now, if the sequence is there; pos below the length: RQ_OK if one is held there, made a
// checkpoint of its own if it was one of rq_seq_checkpoint_rows'); several can be pending, inside one pass or later ones.
// The sequence keeps a set of them (rq_seq_set_checkpoints: 2 by default, ~19 MB each for the 0.8B, ~150 MiB for
// the 27B, allocated at first use); a new one takes a free slot, else the one at the lowest position. Checkpoints
// past a truncation are dropped; pending ones are forgotten by rq_seq_truncate / copy (dst) / reset. E.g. the
// start of the assistant turn, where the next request of a chat diverges. A no-op for Qwen3. RQ_ERR_ARG (pos below
// the length or past the capacity), RQ_ERR_NOMEM
int rq_seq_checkpoint_at(RqSeq *s, int pos);
// Qwen3.5: a checkpoint after each of rows pos..pos+n-1 of the next pass(es) (lengths pos + 1 .. pos + n; pos >= the
// length, 1 <= n <= RQ_CHECKPOINTS_MAX), e.g. the rows of a speculative verify segment, so that rq_seq_truncate
// lands exactly on any of them. They replace the previous call's (taken or pending; those of rq_seq_checkpoint_at
// stay): n + those slots keep them all. A no-op for Qwen3. RQ_ERR_ARG. rq_seq_checkpoint_at(s, pos) with pos at or
// below the length makes the one held at pos (if any) a checkpoint of its own, kept from then on (e.g. a verify row
// whose token closed a reasoning block); rq_seq_checkpoint_rows_drop forgets the rows' checkpoints (taken or
// pending; their slots become free), e.g. when the speculative loop of a sequence ends
int rq_seq_checkpoint_rows(RqSeq *s, int pos, int n);
void rq_seq_checkpoint_rows_drop(RqSeq *s);
// Qwen3.5: the number of checkpoint slots (1..RQ_CHECKPOINTS_MAX; default 2); fewer than in use: the checkpoints at
// the highest positions stay, the others' buffers are freed. RQ_ERR_ARG
#define RQ_CHECKPOINTS_MAX 32
int rq_seq_set_checkpoints(RqSeq *s, int n);
// Qwen3.5: the lengths of the checkpoints the sequence holds (taken; not the pending ones), ascending, at most max of
// them written to pos; returns their count (0 for Qwen3). With rq_seq_checkpoint_drop, a caller can keep the ones it
// values (e.g. the server: the end of the system prompt) from the lowest-first replacement
int rq_seq_checkpoints(const RqSeq *s, int *pos, int max);
// Qwen3.5: forget the checkpoint at length pos (its slot becomes free; the buffer stays allocated). RQ_ERR_ARG if the
// sequence holds none there
int rq_seq_checkpoint_drop(RqSeq *s, int pos);
int rq_seq_len(const RqSeq *s);                // positions in the cache = the next token's position
int rq_seq_capacity(const RqSeq *s);
const int *rq_seq_tokens(const RqSeq *s);      // the tokens at positions 0..len-1
int rq_seq_common_prefix(const RqSeq *s, const int *tokens, int n); // longest common prefix length
// Giving memory back (a sequence keeps what it touched until then: truncate / reset only move its length). The KV
// blocks of 256 positions wholly past max(keep, len) are given back to the system (Linux: madvise MADV_DONTNEED, 2 x
// the attention layers' calls at most; they read as a fresh sequence's afterwards), and so are the checkpoint
// buffers that hold no checkpoint; at length 0 the recurrent state's buffer too. The contents below max(keep, len)
// are untouched: the sequence continues exactly as before. Other Unix systems: MADV_FREE (the system takes the pages
// back under memory pressure). Where the system has no such call (Windows), only the checkpoint buffers go. RQ_OK, RQ_ERR_ARG (keep < 0)
int rq_seq_release(RqSeq *s, int keep);
// the memory the sequence holds (an upper bound): kv = rq_seq_kv_bytes up to its high-water mark (the longest length
// since its last release), state = one copy of the recurrent state, checkpoints = the checkpoint buffers allocated,
// total = kv + (checkpoints + the live state if touched since the last release at length 0) x state
void rq_seq_resident(const RqSeq *s, RqSeqMem *out);
// the KV bytes of positions 0..n-1 (n clamped to [0, capacity]): their whole blocks, in pages, + the token array; at
// the capacity rq_seq_mem's kv
size_t rq_seq_kv_bytes(const RqSeq *s, int n);
// dst := the first n positions of src (KV entries and tokens; n <= rq_seq_len(src), n <= dst's capacity, the
// same model and KV type; dst's RNG unchanged): e.g. a cached prompt prefix shared by several sequences.
// The copied entries are the same bits, so dst continues exactly as src would. Qwen3.5: unless n is src's
// length, as rq_seq_truncate: src's longest checkpoint <= n, else 0 (rq_seq_len(dst) tells)
int rq_seq_copy(RqSeq *dst, const RqSeq *src, int n);
// Sequences on disk (a KV cache tier: gwenedeg serve --kv-disk). rq_seq_save writes the sequence's positions
// 0..len-1 to a file: the KV entries (the blocks of 256 positions in use, as in memory), the tokens, the RNG state;
// Qwen3.5: the recurrent state and the checkpoints held. Written as path.tmp, synced, then renamed to path (a reader
// never sees a partial file); O_DIRECT where the file system takes it (the page cache is not filled). The bits are
// the sequence's: a sequence loaded from the file continues exactly as the saved one would. The file is tied to the
// model file (a fingerprint of its contents) and the KV type. len >= 1, else RQ_ERR_ARG; RQ_ERR_IO (e.g. no space;
// nothing is left at path then). An MTP view's sequence (rq_mtp_load) whose kept state is at its last row
// (rq_mtp_kept == len - 1) also saves that state (dim floats, under the file's hash: a newer file format, which builds
// before it refuse as RQ_ERR_MISMATCH); rq_seq_load restores it when it loads the whole file (rq_seq_copy keeps it
// when the copy includes its position). Every other sequence's file is as before
int rq_seq_save(const RqSeq *s, const char *path);
long long rq_seq_save_bytes(const RqSeq *s); // the size of the file rq_seq_save(s) would write (0: len 0, or Windows)
typedef struct {
    int len;                        // positions saved
    int kv_type;                    // the sequence's KV type (rq_seq_new)
    int linear;                     // a model with linear-attention layers (Qwen3.5): only checkpointed lengths kept
    int n_ck;                       // Qwen3.5: the checkpoints saved, their lengths ascending (0 for Qwen3)
    int ck[RQ_CHECKPOINTS_MAX];
    long long bytes;                // the file's size
} RqSeqFile;
// a saved sequence's header (and its tokens, if tokens != NULL: *tokens = malloc'd len ints, the caller frees them),
// checked against the model (the fingerprint, the shape); RQ_ERR_IO (unreadable), RQ_ERR_MISMATCH
int rq_seq_file_info(const RqModel *m, const char *path, RqSeqFile *info, int **tokens);
// the length rq_seq_load(dst, path, n) keeps of a saved sequence (as rq_seq_keep: n itself for Qwen3; Qwen3.5: the
// saved length if n is it, else the longest checkpoint <= n, else 0); n is clamped to [0, len]
int rq_seq_file_keep(const RqSeqFile *f, int n);
// dst := the first n positions of a saved sequence (as rq_seq_copy from it: rq_seq_file_keep's length, which
// rq_seq_len(dst) tells; only the blocks up to it are read); n <= the saved length and dst's capacity, the same model
// and KV type, else RQ_ERR_ARG / RQ_ERR_MISMATCH. dst's RNG := the saved one; Qwen3.5: the saved checkpoints at or
// below the kept length come along (the highest ones if dst has fewer slots), dst's pending ones are forgotten; an MTP
// view's: the kept state if saved and n is the saved length (rq_seq_save), else none. RQ_ERR_IO: dst is then empty
int rq_seq_load(RqSeq *dst, const char *path, int n);
void rq_seq_seed(RqSeq *s, unsigned long long seed);
// the sampling RNG state (xorshift), read / write: a copy of it predicts the sequence's next draws without
// consuming them (rq_rng_f32 on the copy); e.g. sampling another model's logits with this sequence's next draw
// (TODO S10): save that sequence's state, put this one's copy there, rq_sample, restore
unsigned long long *rq_seq_rng(RqSeq *s);
// the next uniform draw in [0, 1) of an RNG state, advancing it: rq_sample's coin (one per sampled token at
// temperature > 0)
float rq_rng_f32(unsigned long long *state);

// ---------------------------------------------------------------------------------- compute context
typedef struct RqCtx RqCtx;

#ifndef RQ_BATCH_DEFAULT
#define RQ_BATCH_DEFAULT 512 // default rows per batched forward pass (prefill chunk)
#endif
#ifndef RQ_BATCH_MAX // (-DRQ_BATCH_MAX=N: a build for measuring bigger chunks, PP-RESULTS.md)
#define RQ_BATCH_MAX 2048 // rows per batched forward pass (prefill chunk), at most
#endif

// max_batch: rows per batched pass (<= RQ_BATCH_MAX; 0 or 1: no batched buffers, prefill token by
// token through the decode path). max_ctx: positions the attention scratch is sized for (0 = the
// model's seq_len; a longer sequence grows it at its first use)
RqCtx *rq_ctx_new(const RqModel *m, int max_batch, int max_ctx, int *err);
void rq_ctx_free(RqCtx *c);
int rq_ctx_max_batch(const RqCtx *c);
const char *rq_ctx_error(const RqCtx *c); // details of the last error ("" if none)
// -DGWENEDEG_PROFILE builds: wall time per batched-prefill phase type, summed over the calls; returns the
// number of entries (0 otherwise)
int rq_ctx_profile(const RqCtx *c, const char **names, double *seconds, int max);

// ---------------------------------------------------------------------------------- forward passes
enum { RQ_LOGITS_NONE = 0, RQ_LOGITS_LAST = 1, RQ_LOGITS_ALL = 2 };

// One token at the sequence's next position (the decode path: GEMV, attention split over threads per
// 256 positions). logits != NULL: the next-token logits, *logits = the context's buffer (vocab_size
// floats, valid until the next call); NULL: the KV cache only
int rq_decode(RqCtx *c, RqSeq *s, int token, float **logits);
// rq_decode with the row's final hidden state (hidden != NULL: dim floats, as RqSegment.hidden) and, on an MTP view's
// sequence, its h input (h_in: dim floats, as RqSegment.h_in; NULL: zeros; RQ_ERR_ARG on other models). The same
// results, bit for bit, as a one-row rq_forward_batch with them
int rq_decode_hidden(RqCtx *c, RqSeq *s, int token, float **logits, float *hidden, const float *h_in);

// n >= 1 tokens at the sequence's next positions, in chunks of max_batch rows (max_batch <= 1: token
// by token through rq_decode). mode RQ_LOGITS_LAST: *logits = the last row's logits (the context's
// buffer); RQ_LOGITS_ALL: every row's logits into out (n x vocab_size floats), *logits = out
int rq_prefill(RqCtx *c, RqSeq *s, const int *tokens, int n, int mode, float *out, float **logits);

// One batched pass over the rows of several sequences (Step 10's multi-sequence decode, continuous
// batching): segment i appends its n tokens to seq at its next positions; a sequence at most once;
// at most max_batch rows in total. Each segment selects its logits rows (none, the last, all); the
// selected rows' logits go to out in row order (rows x vocab_size floats); with exactly one row
// selected and out == NULL, to the context's buffer. *logits (if not NULL) = where they went
// Each segment may also ask for every row's final hidden state (hidden) and, on an MTP view's sequence (rq_mtp_load),
// give each row's h input (h_in)
typedef struct {
    RqSeq *seq;
    const int *tokens;
    int n;
    int logits; // RQ_LOGITS_NONE / LAST / ALL
    float *hidden;      // optional: every row's final hidden state (after the final norm: output_norm for a model,
                        // shared_head_norm for an MTP view; the row the logits are computed from), n x dim floats;
                        // NULL: none. Independent of logits (the logits, cache and state are the same either way)
    const float *h_in;  // an MTP view's sequence: per row the target's final hidden state at the previous position
                        // (n x dim floats); NULL: zeros. Must be NULL for other models (RQ_ERR_ARG)
} RqSegment;
int rq_forward_batch(RqCtx *c, const RqSegment *seg, int nseg, float *out, float **logits);

// ----------------------------------------------------------------------------------------- sampling
typedef struct {
    float temperature;          // 0 = greedy (argmax)
    float topp;                 // nucleus sampling in (0, 1); else the full distribution
    const unsigned char *allow; // optional token mask (vocab_size entries, nonzero = allowed): constrained decoding
    int top_k;                  // sample among the top_k most likely tokens (then top-p among them); <= 0 or >=
                                // vocab_size: off (the full distribution / top-p as above)
} RqSampling;

// The next token from logits (modified in place when temperature > 0), with the sequence's RNG
// (one draw when temperature > 0). RQ_ERR_ARG if the mask allows no token. The order is exact (the same
// token for the same draw in every build): top-p takes the tokens by decreasing probability, ties by the
// lower id, until their sum exceeds topp; top-k (temperature > 0): the k largest logits (ties: the lower
// id), weights expf((l - max) x (1 / temperature)) summed in that order, top-p as the first prefix of them
// whose sum exceeds topp x the k's sum, then the draw u x that prefix's sum against the running sum
// (src/sampler.c, sample_topk; tests/sampler_ref.py replays it; this path leaves the logits as given)
int rq_sample(RqCtx *c, RqSeq *s, float *logits, const RqSampling *cfg);
// The model file's recommended settings (GGUF general.sampling.temp / top_p / top_k, as llama.cpp's converter
// writes them; e.g. Qwen3.8-27B: 1.0 / 0.95 / 20), for the options a user did not set: the fields the file has
// are written to *cfg (temperature, topp, top_k; the others untouched), and the return value says which:
// RQ_SAMPLING_TEMP | RQ_SAMPLING_TOPP | RQ_SAMPLING_TOPK (0: none; .bin files: none). Values out of range
// (temperature < 0, top_p outside (0, 1], top_k < 0) or of another type are ignored
enum { RQ_SAMPLING_TEMP = 1, RQ_SAMPLING_TOPP = 2, RQ_SAMPLING_TOPK = 4 };
int rq_model_sampling(const RqModel *m, RqSampling *cfg);
// The same for n rows at once, e.g. the logits of an rq_forward_batch pass: row i (logits + i * vocab_size,
// modified in place as by rq_sample) with seqs[i]'s RNG and cfg[i] (ncfg == n) or cfg[0] (ncfg == 1), on the
// thread pool; tokens[i] = rq_sample's result for that row (a token, or RQ_ERR_ARG). Returns RQ_OK, or an
// error for the call (RQ_ERR_ARG: n < 1 or ncfg not 1 / n; RQ_ERR_NOMEM)
int rq_sample_batch(RqCtx *c, RqSeq *const *seqs, float *logits, int n, const RqSampling *cfg, int ncfg, int *tokens);

// ------------------------------------------------------------------------------- tokens, tokenizer
typedef struct { int *v; int n, cap; } RqTokens; // growable token array (zero-initialize; rq_tokens_free)
int rq_tokens_push(RqTokens *t, const int *x, int n);
void rq_tokens_free(RqTokens *t);

// text (len bytes, len < 0: NUL-terminated) -> token ids appended to out (raw text, no template;
// added tokens such as <|im_start|> are recognized, NFC normalization as HF's tokenizer)
int rq_tokenize(const RqModel *m, const char *text, long len, RqTokens *out);
const char *rq_token_bytes(const RqModel *m, int token, int *len); // raw bytes (NUL-terminated too)
int rq_is_end_token(const RqModel *m, int token);                   // eos or bos
int rq_token_is_added(const RqModel *m, int token);                 // an added token (<|im_end|>, <think>, ...)

// Incremental detokenization for streaming: rq_detok_push appends a token's bytes and writes the
// part that ends at a UTF-8 character boundary (a character split over tokens comes out whole once
// complete; invalid bytes pass through); rq_detok_flush writes what is left. Return the bytes
// written, or RQ_ERR_ARG if cap is too small (the token's byte length + 8 always suffices)
typedef struct { unsigned char b[8]; int n; } RqDetok;
int rq_detok_push(const RqModel *m, RqDetok *d, int token, char *out, size_t cap);
int rq_detok_flush(RqDetok *d, char *out, size_t cap);

// --------------------------------------------------------------------------------------------- chat
// Qwen3's chat template (ChatML), as the CLI's chat keeps the conversation in the KV cache:
//   system block   "<|im_start|>system\n" SYS "<|im_end|>\n"
//   user turn      "<|im_start|>user\n" U "<|im_end|>\n<|im_start|>assistant\n"
//                  + "<think>\n\n</think>\n\n" with thinking off
//   reply          the assistant's text; with thinking on in the history form of HF's template (the
//                  part after the last </think>, leading newlines stripped)
//   end            "<|im_end|>\n" after every message
// (.bin files: the templates come from the .template* side files, GGUF: built in, identical)
// Variants (RqModelInfo.chat, detected from a GGUF's tokenizer.chat_template; .bin: hybrid):
//   RQ_CHAT_HYBRID    Qwen3 (0.6B .. 8B): as above, thinking on or off per call
//   RQ_CHAT_INSTRUCT  Qwen3-*-Instruct-2507: no think block ever; thinking is ignored (0), replies verbatim
//                     in the history
//   RQ_CHAT_THINKING  Qwen3-*-Thinking-2507: the user turn ends with "<think>\n" (the reply starts inside
//                     the reasoning, it has no opening tag; answered turns lose it: rq_chat_user_history);
//                     history as the hybrid with thinking. thinking 0
//                     gives the hybrid's empty think block instead, which is not in this model's template
//                     (gwenedeg serve uses it only for a constrained reply)
//   RQ_CHAT_QWEN35    Qwen3.5: thinking on or off per call, off by default in the CLI (as its template);
//                     on: rendered as Thinking-2507's ("<think>\n" opens the reply, answered turns lose it),
//                     off: as the hybrid's. Message texts are trimmed of surrounding whitespace (its template's
//                     |trim)
//   RQ_CHAT_QWEN38    Qwen3.8 (a qwen35 file whose template has reasoning_effort): thinking on by default in the CLI
//                     and gwenedeg serve (as its template); user turns and trimming as Qwen3.5's. With thinking on, the
//                     reasoning-effort instruction (thinking = RQ_THINK_*, below: medium has none) opens the system
//                     block: "<|im_start|>system\n" INSTR "\n\n" SYS "<|im_end|>\n", or INSTR alone without a system
//                     message (rq_chat_system with text NULL; leading system messages are merged with "\n" by
//                     rq_chat_render). Earlier replies keep their reasoning (the template's default, preserve_thinking):
//                     "<|im_start|>assistant\n<think>\n" REASONING "\n</think>\n\n" ANSWER, in both modes:
//                     rq_chat_user_history ends with the assistant header, rq_chat_reply_history is the generation
//                     suffix + the reply as generated (the KV cache never diverges from the history)
//   RQ_CHAT_INKLING   Inkling-2 (arch inkling2_loop): its own message format (<|message_user|> .. <|end_message|>),
//                     rendered by ink_chat_render (src/chat_ink.c) from a request's {messages, tools, reasoning_effort},
//                     the reply parsed from its blocks (chat_ink.c's InkScan; engine.c drives it per token). No
//                     generation prompt: the model emits <|message_model|> and its content token itself; the turn ends
//                     at the eos <|content_model_end_sampling|>. The rq_chat_* ChatML functions below refuse it
enum { RQ_CHAT_HYBRID = 0, RQ_CHAT_INSTRUCT = 1, RQ_CHAT_THINKING = 2, RQ_CHAT_QWEN35 = 3, RQ_CHAT_QWEN38 = 4, RQ_CHAT_INKLING = 5, RQ_CHAT_MISTRAL5 = 6 };
const char *rq_chat_name(int variant); // "qwen3", "instruct-2507", "thinking-2507", "qwen3.5", "qwen3.8", "inkling2", "mistral5"
// the thinking argument below: 0 off, nonzero on; Qwen3.8 and Mistral 5 read the reasoning effort from it:
// RQ_THINK_ON = xhigh/high, RQ_THINK_MEDIUM, RQ_THINK_LOW, RQ_THINK_MAX (Mistral 5; Inkling maps it to high)
enum { RQ_THINK_OFF = 0, RQ_THINK_ON = 1, RQ_THINK_MEDIUM = 2, RQ_THINK_LOW = 3, RQ_THINK_MAX = 4 };
int rq_chat_effort(const char *name); // "xhigh" / "high" -> RQ_THINK_ON, "medium", "low", "max"; else -1
const char *rq_chat_effort_name(int thinking); // "off", "xhigh", "medium", "low", "max"
enum { RQ_ROLE_SYSTEM = 0, RQ_ROLE_USER = 1, RQ_ROLE_ASSISTANT = 2 };
typedef struct { int role; const char *content; } RqMessage;

// a message text as the variant's template renders it (Qwen3.5: without surrounding whitespace, Python's
// str.strip(); the others: as is): its start in text and *len bytes. rq_chat_system / user / render apply it
const char *rq_chat_trim(const RqModel *m, const char *text, size_t *len);
// the system block (text NULL: the start of a conversation without a system message: nothing, except Qwen3.8's
// reasoning-effort instruction with thinking on)
int rq_chat_system(const RqModel *m, const char *text, int thinking, RqTokens *out);
int rq_chat_user(const RqModel *m, const char *text, int thinking, RqTokens *out);
int rq_chat_end(const RqModel *m, RqTokens *out);
// a user turn as it stays in the history once answered: rq_chat_user's piece without Thinking-2507's
// "<think>\n" (it opened the reasoning, which the history drops; HF's template renders earlier turns so).
// The same as rq_chat_user for the other variants (the hybrid's empty think block stays, as the CLI keeps it)
int rq_chat_user_history(const RqModel *m, const char *text, int thinking, RqTokens *out);
// the generation prompt alone: "<|im_start|>assistant\n" + what the variant adds for this thinking mode (the
// end of rq_chat_user's piece; e.g. after a message sequence rq_chat_user cannot express)
int rq_chat_assistant(const RqModel *m, int thinking, RqTokens *out);
// the history form of a reply generated as tokens (thinking: without its reasoning block; Qwen3.8: the generation
// suffix + the reply)
int rq_chat_reply_history(const RqModel *m, const int *reply, int n, int thinking, RqTokens *out);
// an earlier assistant message's text as the history renders it (rq_chat_render), without the end (rq_chat_end):
// thinking: the part after its last </think>, leading newlines stripped, else the text (trimmed as rq_chat_trim);
// Qwen3.8, either mode: "<think>\n" REASONING "\n</think>\n\n" ANSWER (the text split at its last </think>, the
// reasoning after a <think>, both trimmed; no </think>: the reasoning is empty), as its template renders
// reasoning_content and content (the part after the assistant header, rq_chat_user_history)
int rq_chat_reply(const RqModel *m, const char *text, int thinking, RqTokens *out);
// where a chat prompt's recurrent state is worth a checkpoint (rq_seq_checkpoint_at; Qwen3.5): the position of its
// last <|im_start|> (the assistant header: the next request of the conversation diverges after it when the
// reply is rendered from its text, without its reasoning or cut at a stop string), or -1
int rq_chat_checkpoint_pos(const RqModel *m, const int *tokens, int n);
// a whole conversation: an optional system message (Qwen3.8: system messages at the start, merged), then user /
// assistant alternating, ending with a user message (then the assistant header: the prompt to generate from) or an
// assistant one. Qwen3.8: an assistant text with "</think>" is its reasoning (before the last one, a leading
// "<think>" dropped) and its answer (after it), rendered as the template renders reasoning_content and content
int rq_chat_render(const RqModel *m, const RqMessage *msgs, int n, int thinking, RqTokens *out);
// RQ_OK if the templates of this thinking mode are available (else the missing file in err)
int rq_chat_check(const RqModel *m, int thinking, char *err, size_t errlen);

// --------------------------------------------------------------------------------------- generation
// Prefill tokens at the sequence's next positions, then sample and decode until an end token (not
// fed), max_new tokens (> 0) or a full context, as the CLI's chat does. The RNG pattern (temperature
// != 0): one draw per prefilled token but the last (rq_gen_start), then one per sampled token (rq_gen_step:
// every token sampled, fed or not: the end token, a token on_token refused or that found no room too). The
// callbacks (any may be NULL): on_logits before each sample (pos = the position of the token that produced
// them; the hook for equivalence tests: rq_logits_hash of each), on_token for each sampled token that is
// not an end token (return nonzero to stop: it is not fed then)
enum { RQ_STOP_END = 0, RQ_STOP_LIMIT = 1, RQ_STOP_CONTEXT = 2, RQ_STOP_CALLBACK = 3 };
typedef struct {
    int (*on_token)(void *user, int token);
    void (*on_logits)(void *user, int pos, const float *logits);
    void *user;
} RqCallbacks;
typedef struct {
    int n_prompt, n_gen;  // tokens prefilled; tokens generated and fed
    int stop;             // RQ_STOP_*
    double t_prefill, t_gen; // seconds
} RqGenStats;
int rq_generate(RqCtx *c, RqSeq *s, const int *tokens, int n, const RqSampling *cfg, int max_new,
                const RqCallbacks *cb, RqGenStats *st);

// rq_generate's loop one token at a time, for a loop that feeds the tokens itself, e.g. a speculative one: it
// verifies [last, d1..dk] in one pass (RQ_LOGITS_ALL) and steps through the rows in order while the sampled
// token equals the guess. rq_generate is built on these two calls, so such a loop gets its tokens, RNG draws
// and callbacks by construction:
//   rq_prefill(c, s, tokens, n, RQ_LOGITS_LAST, NULL, &logits);   // (or any chunking: the same bits)
//   RqGen g;
//   rq_gen_start(&g, s, cfg, max_new, cb, n);
//   for (int pos = rq_seq_len(s) - 1;; pos++) {
//       int r = rq_gen_step(&g, c, pos, logits);   // logits: those of the token at pos
//       if (r < 0) error; if (r == RQ_GEN_DONE) break;
//       rq_decode(c, s, g.token, r == RQ_GEN_LAST ? NULL : &logits);   // feed it at pos + 1
//       if (r == RQ_GEN_LAST) break;
//   }
// rq_gen_step: on_logits(pos), rq_sample (one draw at temperature > 0), then the checks in this order: an end
// token (RQ_GEN_DONE, stop RQ_STOP_END), on_token asks to stop (DONE, RQ_STOP_CALLBACK), no room for the token
// at pos + 1 (DONE, RQ_STOP_CONTEXT), the max_new-th token (RQ_GEN_LAST: feed it, its logits are not needed;
// stop RQ_STOP_LIMIT); else RQ_GEN_NEXT: feed g.token, then step on its logits. A token is not fed after
// RQ_GEN_DONE. Errors (< 0): those of rq_sample. The sequence's length is not read (pos is), so the rows of a
// verify pass that are already in the cache can be stepped through; the callbacks see what rq_generate's would
enum { RQ_GEN_DONE = 0, RQ_GEN_NEXT = 1, RQ_GEN_LAST = 2 };
typedef struct {
    RqSeq *s;
    const RqSampling *cfg;
    const RqCallbacks *cb;
    int max_new;  // as rq_generate's (0: no limit)
    int n_gen;    // tokens returned to feed so far (RQ_GEN_NEXT / LAST)
    int token;    // the last sampled token
    int stop;     // RQ_STOP_* once done, else -1
} RqGen;
// the state for a reply after n prompt tokens were prefilled: RNG draws for them (n - 1 at temperature != 0)
void rq_gen_start(RqGen *g, RqSeq *s, const RqSampling *cfg, int max_new, const RqCallbacks *cb, int n);
int rq_gen_step(RqGen *g, RqCtx *c, int pos, float *logits);

// a hash of a logits vector's bits (FNV-1a over the bytes; n floats): equal vectors, equal hashes. For tests
// comparing generation paths through on_logits (e.g. speculative == plain decoding)
unsigned long long rq_logits_hash(const float *logits, int n);

// ---------------------------------------------------------------------------- speculative decoding
// rq_generate with a draft model (src/spec.c, docs/notes/qwen38-speculative.md): the draft guesses up to k tokens greedily,
// the target verifies [last, d1..dk] in one pass (RQ_LOGITS_ALL) and steps through the rows with rq_gen_step while
// the sampled token equals the guess; the first mismatch's sample (or the bonus token after k accepted guesses) is
// the next token; both sequences are cut back to what was accepted. The output is rq_generate's exactly, for any
// draft, k and tau: the same tokens, RNG draws (the target sequence's; the draft draws none), callbacks (on_logits:
// the same positions and logits bits), stop and the target's cache afterwards. The draft only changes how many
// tokens a target pass yields (the speed).
// The draft model needs the target's vocabulary: the same size and token strings (rq_spec_check; e.g. Qwen3-0.6B
// for Qwen3-1.7B, Qwen3.5-0.8B for Qwen3.5 / 3.8). Its sequence (ds, on its own context dc) follows the target's:
// each call keeps its longest common prefix with the target's tokens and feeds the rest, so it can be reused across
// calls (a chat) or start empty. Qwen3.5 (target or draft): during the loop both sequences have at least k + 2
// checkpoint slots (rq_seq_set_checkpoints) and a checkpoint per guess row of each pass (rq_seq_checkpoint_rows), so
// that the rollbacks land exactly (RqSpecStats.refed counts the positions fed again where one did not); afterwards
// the target's are as rq_generate leaves them (the rows' dropped, its slot count back: a later rq_seq_truncate lands
// where it would after plain decoding), the draft keeps its k + 2
// Prompt lookup (TODO G6): the guesses can also come from the sequence itself, no model: at each pass, the most recent
// earlier occurrence of the sequence's last tokens (the last sampled one included; the longest match of up to
// RQ_LOOKUP_LMAX tokens among the RQ_LOOKUP_CHAIN most recent occurrences of the last two, rq_lookup_draft) and the
// tokens that followed it are the guesses, when the match has at least lookup_min tokens; else the draft model's (with
// a draft: combined) or none (a plain step). Agentic replies copy from their context (an edit's old text, paths,
// identifiers, tool output). The verify loop is the same, so the output is still rq_generate's exactly. ds / dc may be
// NULL with k 0 and lookup > 0
// The MTP drafter (TODO S9): the draft may be the target's own MTP block, an MTP view of it (rq_mtp_load(target); a
// view of another model: RQ_ERR_ARG). Its row q takes the target's final hidden state at q - 1 (RqSegment.hidden of
// the target's passes), so it follows the target in lockstep: over the whole prompt (rq_generate_spec, rq_prefill_spec:
// after each prompt chunk of the target its rows), and at every pass of the loop (MTP, lookup and plain rounds alike)
// its rows up to the target's sampled token, with the first guess's logits in the same pass; its further guesses feed
// its own hidden state (provisional rows, cut again after the verify pass). Every call ends with the view's sequence as
// long as the target's (to its capacity) and the target's hidden state at the last position kept with it, so that the
// next call (a chat's next turn) goes on exactly; rq_seq_common_prefix on it counts its final rows only. Where the
// target's hidden state at a row's previous position is not known (a cut that lands exactly where the kept rows end:
// the target does not compute that position again), the row takes zeros (RqSpecStats.mtp_approx): worse guesses for a
// while, the same output
#define RQ_SPEC_K_MAX 30
#define RQ_LOOKUP_MIN_DEFAULT 2
typedef struct {
    int k;       // guesses per pass of the draft model, at most (0..RQ_SPEC_K_MAX; 0 = no draft model; with lookup 0 too:
                 // plain decoding, rq_generate)
    float tau;   // adaptive length: stop drafting at the first guess whose draft top-1 probability is < tau (0 = off: k
                 // guesses per pass, fewer only before max_new or the end of the context)
    int lookup;  // guesses per pass of the prompt lookup, at most (0..RQ_SPEC_K_MAX; 0 = off)
    int lookup_min; // the shortest match the lookup uses, in tokens (>= 2; 0: RQ_LOOKUP_MIN_DEFAULT)
    // G7, auto (cost not NULL): per pass the source and the guess count from the cost models (target, draft; below,
    // rq_spec_choose) at the sequence's position, with the acceptance seen so far in this call (the model's per guess,
    // the lookup's per match length; priors prior and rq_lookup_prior): a plain step when no guess pays off. k and lookup
    // are then the maximums (the lookup's matches from 2 tokens unless lookup_min); the output is the same either way
    const struct RqPassCost *cost, *dcost;
    // a test hook (NULL in normal use): called at every guess of the draft (model or MTP), up to k per pass, with the
    // guess's position, its depth (0 for the first guess of a pass), the draft's own pick and its top-1 probability p1
    // (as rq_spec_pick gives it for tau); its return is the guess (an allowed token, else RQ_ERR_ARG), or -1 to stop
    // guessing; tau is not applied then. The output is the same for any guesses
    int (*guess_hook)(void *user, int pos, int depth, int guess, float p1);
    void *hook_user;
    double prior;   // auto: the prior acceptance per guess of the draft (0: 0.6 for a draft model, 0.8 for an MTP view)
    int stochastic; // 1: exact Leviathan/Chen speculative sampling when temperature > 0 (draft samples from p_draft,
                    // accept w.p. min(1, p_target/p_draft), residual resample on reject — 100% exact target distribution)
} RqSpecOpts;
typedef struct {
    RqGenStats gen;    // as rq_generate's (t_prefill: both models' prompt; t_gen: the loop)
    int passes;        // target passes after the prompt (each [last, guesses]; without a guess, a decode step)
    int drafted;       // guesses verified
    int accepted;      // guesses accepted (tokens that cost no target pass of their own: n_gen ~ passes + accepted)
    int draft_steps;   // draft forward passes (catching up on the accepted tokens included)
    int refed;         // positions fed again because a rollback landed short (Qwen3.5 without that checkpoint): 0
    double t_draft, t_verify; // seconds: the draft (passes, picking the guesses; the lookup's), the target's passes
    int lookup_passes, lookup_drafted, lookup_accepted; // the passes whose guesses came from the prompt lookup, their
                       // guesses and accepted ones (included in passes / drafted / accepted; the model's: the rest)
    int mtp_rows;      // an MTP view: its rows run by the loop (catching up, guesses, the last catch-up; draft_steps: its passes)
    int mtp_approx;    // its rows that took zeros for the target's unknown hidden state (the call's, its prompt's included)
} RqSpecStats;
// RQ_OK if draft can draft for target (vocabulary size and a hash of every token's bytes equal), else RQ_ERR_ARG with
// the reason in err (RQ_ERR_STATE: a model without its tokenizer). rq_generate_spec / rq_spec_run check it too
// (RQ_ERR_ARG, before any pass)
int rq_spec_check(const RqModel *target, const RqModel *draft, char *err, size_t errlen);
// auto's prior acceptance per guess of a draft (RqSpecOpts.prior 0): 0.8 for an MTP view (Qwen3.8-27B's block: 0.76-0.88
// at k 3, TODO S9d), else 0.6 (draft NULL too)
double rq_spec_prior(const RqModel *draft);
// rq_generate on (c, s) with the draft (dc, ds): prefills tokens on s (and brings ds up to s's tokens), then
// rq_spec_run. o NULL or o->k 0: rq_generate itself (dc, ds unused, may be NULL). st (may be NULL) is filled
int rq_generate_spec(RqCtx *c, RqSeq *s, RqCtx *dc, RqSeq *ds, const int *tokens, int n, const RqSampling *cfg,
                     int max_new, const RqSpecOpts *o, const RqCallbacks *cb, RqSpecStats *st);
// rq_prefill on (c, s) with the draft following it, for a caller that runs rq_spec_run itself: a draft model's sequence
// keeps its common prefix with s's tokens and is fed the rest (what fits); an MTP view's goes in lockstep, its rows after
// each chunk of the target's (the hidden states it needs exist only during the target's pass; rq_prefill alone leaves
// the loop's first pass to feed it the whole gap with zeros). The target's logits and cache are rq_prefill's. dc / ds
// NULL: rq_prefill
int rq_prefill_spec(RqCtx *c, RqSeq *s, RqCtx *dc, RqSeq *ds, const int *tokens, int n, int mode, float *out, float **logits);
// the loop alone, for a caller that prefills and starts the reply itself (rq_gen_start: e.g. the CLI's generate
// mode, which draws nothing for the prompt): g started on the target sequence g->s, logits = those of its last
// position; runs until g is done, as rq_generate's loop after rq_gen_start would. Adds to st's counters, sets
// st->gen.n_gen / stop / t_gen
int rq_spec_run(RqGen *g, RqCtx *c, float *logits, RqCtx *dc, RqSeq *ds, const RqSpecOpts *o, RqSpecStats *st);

// The draft model's guess from its logits (rq_spec_run's): the argmax (the lowest id among equals; among the tokens
// allow permits, if not NULL); *p1 = its probability, only compared with tau (tau > 0: 0 if it is below tau, else 1 or
// more exactly 1 / the softmax's sum; tau 0: 1). -1 if no token is allowed
int rq_spec_pick(const float *logits, int n, const unsigned char *allow, float tau, float *p1);

// The cost model of speculation (TODO G7: the source and the guess count per pass from the position and the measured
// costs). A model's forward pass of R rows takes
//     t_w x f(R) + att x S1 + att_x x S2   seconds
// t_w: a decode step's part that does not depend on the context (the weights' read); f(R): its growth with the rows of
// the pass (f(1) = 1; a table of measured points r[i] -> f[i], linear between them and, past the last, at the last
// segment's slope); att: the attention's time per position of context for the first row of a segment (S1: the sum of the
// segments' first positions; a decode step at L pays att x L), att_x: for each further row of a segment (S2: the sum of
// their positions; they share the first row's read of the KV cache, so att_x <= att; at long context on a model with
// many query heads per KV head they still pay most of it: G0 (b)). rq_pass_cost_measure calibrates it on a context and
// an empty sequence of its model (filled with synthetic values up to 16 and L positions, rq_seq_fill_synthetic, then
// emptied: a decode step and segments of 2-16 rows with every row's logits, the fastest of reps runs each);
// rq_pass_cost_default estimates it from the model's size (no pass). rq_spec_choose: for one sequence alone at position L, the best of a plain step, a pass with n <=
// lmax lookup guesses each accepted with p_lookup (lmax 0: no match), a pass with k <= kmax model guesses each
// accepted with p_model and their k draft steps (d NULL: no draft model); gain = its tokens per second / plain's. The
// expected accepted guesses of n are p + p^2 + ... + p^n (rq_spec_expect: each one is checked only if the previous
// ones were accepted); rq_lookup_prior(len): a prior p for a lookup match of len tokens (from pi's sessions)
#define RQ_PASS_COST_N 12
typedef struct RqPassCost {
    double t_w, att, att_x;         // seconds
    int n, r[RQ_PASS_COST_N];       // the table of f: rows (r[0] = 1)
    double f[RQ_PASS_COST_N];
    int calibrated;                 // 1: rq_pass_cost_measure, 0: rq_pass_cost_default
} RqPassCost;
double rq_pass_cost(const RqPassCost *pc, int rows, double pos_first, double pos_more);
int rq_pass_cost_measure(RqCtx *c, RqSeq *s, int L, int reps, RqPassCost *out);
void rq_pass_cost_default(const RqModel *m, RqPassCost *out);
enum { RQ_SPEC_PLAIN = 0, RQ_SPEC_LOOKUP = 1, RQ_SPEC_MODEL = 2 };
typedef struct {
    int src, n;            // RQ_SPEC_*, guesses
    double gain;           // expected tokens per second / plain decoding's (1 for plain)
    double t_plain, t_pass; // the cost model's plain step and this choice's pass (+ draft steps), seconds
} RqSpecChoice;
RqSpecChoice rq_spec_choose(const RqPassCost *t, const RqPassCost *d, int L, int kmax, double p_model, int lmax,
                            double p_lookup);
double rq_spec_expect(double p, int n);
double rq_lookup_prior(int len);

// The prompt-lookup index (rq_spec_run's; for tools that simulate the loop, e.g. tests/teacher_force.c): the
// positions of every pair of consecutive tokens of a sequence, a hash table of chains (the most recent first), O(1)
// per token added. rq_lookup_new: for sequences of up to capacity tokens (NULL: no memory). rq_lookup_add: index
// toks[0..n-1] (n <= capacity), given the toks[0..m-1] of the previous calls unchanged (m <= n; the new pairs only;
// rq_lookup_reset first otherwise). rq_lookup_draft: the guesses after the indexed tokens toks[0..n-1] and t (the next
// token, not indexed): among the RQ_LOOKUP_CHAIN most recent occurrences of (toks[n-1], t) in toks, the one whose
// match with the end of toks[0..n-1], t is the longest (counted up to RQ_LOOKUP_LMAX tokens; the most recent among
// equals); if it is >= min_len tokens (>= 2), the tokens that followed it in toks[0..n-1], t, at most kmax, go to
// guess; returns their count (0: no such match), *len the match's length (0: none)
#define RQ_LOOKUP_CHAIN 64
#define RQ_LOOKUP_LMAX 16
typedef struct RqLookup RqLookup;
RqLookup *rq_lookup_new(int capacity);
void rq_lookup_free(RqLookup *lk);
void rq_lookup_reset(RqLookup *lk);
int rq_lookup_add(RqLookup *lk, const int *toks, int n);
int rq_lookup_draft(const RqLookup *lk, const int *toks, int t, int kmax, int min_len, int *guess, int *len);

// ----------------------------------------------------------------------------------------- test hooks
// rows r0..r0+nr-1 of the matrix `name` (llama.cpp tensor name; GGUF only) dequantized from the file's
// blocks into rows (nr x *ncols), and for the K-quants also from the repacked layout into packed (if
// not NULL; *npacked = 1). rows / packed: malloc'd by the call
int rq_dequant_rows(const RqModel *m, const char *name, size_t name_len, long r0, long nr, float **rows,
                    float **packed, int *ncols, int *npacked, char *err, size_t errlen);
// a long context without prefilling it, for timing (tests/bench_long.c): the sequence becomes n positions long
// (1 <= n <= its capacity) with pseudo-random KV entries at positions 0..n-1 (from seed; |K| < 4, |V| < 1, in the
// cache's type; the pages touched as a prefill would) and, Qwen3.5, a pseudo-random recurrent state (|x| < 0.05);
// tokens arbitrary valid ids, checkpoints dropped. The forward passes' cost does not depend on the values (no
// data-dependent work), their results are meaningless. On the thread pool (as rq_seq_copy). RQ_ERR_ARG
int rq_seq_fill_synthetic(RqSeq *s, int n, unsigned long long seed);

#ifdef __cplusplus
}
#endif
#endif // GWENEDEG_H
