/* Internal definitions shared by the gwenedeg modules (the public API is gwenedeg.h):
 *   model.c      RqModel: loading (.bin, GGUF), weight conversion / repacking, chat templates
 *   gguf.c       the GGUF reader (untrusted input: every count, length and offset checked)
 *   forward.c    RqSeq, RqCtx and every numeric part of the forward passes (decode, batched
 *                prefill, attention and matmul dispatch, quantization, norms); one translation unit
 *                so that the -Ofast code generation of the exact arithmetic stays as measured
 *   tokenizer.c  the BPE tokenizer (HF-compatible: added tokens, NFC, Qwen2 / Qwen3.5 pre-tokenizer), detok
 *   sampler.c    greedy / top-p sampling
 *   chat.c       chat template rendering, the generation loop (rq_generate)
 *   spec.c       speculative decoding (rq_generate_spec: a draft model's guesses verified by the target)
 *   threads.c    the thread pool (threads.h: phase synchronization)
 *   cli.c        the gwenedeg command line (not part of the library)
 */
#ifndef GWENEDEG_INTERNAL_H
#define GWENEDEG_INTERNAL_H

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdarg.h>
#include <setjmp.h>
#include <time.h>
#include <math.h>
#include <string.h>
#include <fcntl.h>
#if defined _WIN32
    #include "win.h"
#else
    #include <unistd.h>
    #include <sys/mman.h>
#endif
#include "gwenedeg.h"
#include "kvtype.h"   // the KV cache types (RQ_KV_*): element formats, tile sizes
// AVX-512 VNNI kernels (defines GWENEDEG_VNNI when built for AVX-512 VNNI without -DGWENEDEG_GENERIC)
#include "kernels_avx512.h"
// AVX2 Q8_0 kernels (x86-64 without AVX-512 VNNI: defines GWENEDEG_Q8X there)
#include "kernels_avx2.h"
// NEON K-quant kernels (AArch64 with the dot product extension; defines GWENEDEG_NEON, GWENEDEG_KQX)
#include "kernels_neon.h"
// K-quants (GGUF Q3_K / Q4_K / Q5_K / Q6_K): block formats, repacked layouts, arithmetic, generic kernels
#include "kquants.h"
// Q2_K and the i-quants (IQ1_S .. IQ4_XS): block formats, repacked layouts, arithmetic, generic and AVX-512 kernels
#include "iquants.h"
// NariQ trellis-coded weights (GGUF TRL1 .. TRL6 with trellis.version 1): the format, its arithmetic, the kernels
#include "trellis.h"
// phase synchronization and the parallel region of a decode step / prefill chunk
#include "threads.h"
// the per-thread GEMM scratch bytes for k columns: a K-quant tile (KQX_SCRATCH), AVX-512: or a Q2_K / i-quant tile
// (IQX_SCRATCH), the larger
#ifdef GWENEDEG_IQX
#define GEMM_SCRATCH(k) (IQX_SCRATCH(k) > KQX_SCRATCH(k) ? IQX_SCRATCH(k) : KQX_SCRATCH(k))
#elif defined GWENEDEG_KQX
#define GEMM_SCRATCH(k) KQX_SCRATCH(k)
#endif

// Activation quantization group size of the loaded model (64 .bin, 32 GGUF): a process-wide
// setting of the kernels, read in their loops (a parameter would change the -Ofast code generation
// of the exact functions); set by rq_model_load, which rejects a second model with another one
extern int GS;
extern int rq_actq_sim; // GWENEDEG_ACTQ_SIM: 0 off, 1 V4H's hierarchical scales, 2 one scale per 256 (forward.c)
extern int rq_iq_gather; // GWENEDEG_IQ_GATHER (iquants.h)

static inline uint64_t fnv1a64(uint64_t h, const void *p, size_t n) {
    // FNV-1a over n bytes, continuing from h (start: 1469598103934665603)
    const unsigned char *b = p;
    for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

// Batched prefill: rows per chunk (-b, at most B_MAX); 0 or 1 = one token at a time through the decode
// path. Bigger chunks are faster (fewer barriers and weight passes per token): 8 threads, 1,500 /
// 3,000 tokens: -b 64 1,237 / 911 tok/s, 128 1,370 / 1,018, 256 1,467 / 1,093, 512 1,547 / 1,112, 1024
// within noise of 512. The chunk buffers take ~58 KB per row (~30 MB at 512)
#define B_MAX RQ_BATCH_MAX

// Qwen3.5: recurrent-state checkpoint slots per sequence (rq_seq_checkpoint_at): the default count and the most
// (rq_seq_set_checkpoints); also the most pending positions
#define RQ_SEQ_CK 2
#define RQ_SEQ_CK_MAX RQ_CHECKPOINTS_MAX


// ---------------------------------------------------------------------------------------- the model

typedef struct {
    // the header of a qwen3.c .bin file (its first 48 bytes; GGUF: filled from the metadata)
    int magic_number; // checkpoint magic number
    int version; // file format version
    int dim; // transformer dimension
    int hidden_dim; // for ffn layers
    int n_layers; // number of layers
    int n_heads; // number of query heads
    int n_kv_heads; // number of key/value heads (can be < query heads because of multiquery)
    int vocab_size; // vocabulary size
    int seq_len; // max sequence length
    int head_dim; // head dimension
    int shared_classifier; // 1 if wcls == q_tokens
    int group_size; // quantization group size (export.py uses 64; GGUF Q8_0: 32)
} Config;
#define BIN_MAGIC 0x616a6331

// Qwen3.5 (GGUF qwen35, docs/qwen35.md): the shapes of the hybrid layers (all 0 for Qwen3). Layer l is a
// gated full-attention layer if (l + 1) % interval == 0, else a linear-attention (Gated DeltaNet) layer
typedef struct {
    int on;        // a hybrid model: linear-attention layers, gated attention ([q | gate] per head in attn_q)
    int interval;  // full_attention_interval
    int conv;      // causal conv kernel (ssm.conv_kernel: 4); the state keeps the last conv - 1 inputs
    int dk, nk;    // key head dim (ssm.state_size: 128), key heads (ssm.group_count: 16)
    int dv, nv;    // value head dim (ssm.inner_size / nv: 128), value heads (ssm.time_step_rank: 16; a multiple of nk:
                   // 4B 32; value head h uses key head h % nk, the converter's tiled order)
    int conv_dim;  // 2 nk dk + nv dv: the qkv projection rows = the conv channels [q | k | v] (6144)
    int vdim;      // nv dv: the output gate z and the input of the output projection (2048)
    int n_lin;     // linear-attention layers (18 of 24)
    int nextn;     // MTP blocks (<arch>.nextn_predict_layers, either architecture: the last nextn of block_count, not
                   // counted in Config.n_layers; Qwen3.8-27B: 1, blk.64): qwen35 with 1 is validated as RqModel.mtp (a
                   // model of its own: rq_mtp_load), else refused
} Hybrid;

typedef struct {
    int8_t *q;    // quantized values
    float *s; // scaling factors
    uint8_t *p;   // weights only: the same matrix repacked for the SIMD Q8_0 kernels (Q8P layout,
                  // kernels_avx512.h; Q8N on AArch64, kernels_neon.h), or NULL (generic kernels on q / s)
    const uint8_t *b; // GGUF weights: the blocks in the file mapping (Q8_0: per 32 values an fp16
                  // scale + 32 int8, Q8_0_BLOCK bytes; Q3_K .. Q6_K: kquants.h), converted at load
                  // (prepare_weights); or NULL
    int type;     // weights: ggml type, GGML_Q8_0 (also the .bin's group-64 Q8), GGML_Q3_K / Q4_K / Q5_K / Q6_K, GGML_F32,
                  // GGML_BF16
    uint8_t *kp;  // K-quant weights: repacked (Q3P / Q4P / Q5P / Q6P layout, kquants.h; Q2_K and the i-quants: iquants.h), else NULL
    float *f;     // F32 / BF16 weights (ssm_alpha / ssm_beta only: Qwen3.8-27B's): the rows copied at load (prepare_weights;
                  // BF16 widened to F32, exact), applied to the fp32 activations (forward.c, f32_rows), else NULL
    uint8_t *raw; // compact native weights in packed buffer (Q4_0: 18 B/32, Q4_1: 20 B/32, F16: 2 B/elem; q4f16_kern.h), else NULL
    TrlMat *trl;  // NariQ coded weights (type TRL1 .. TRL6, trellis.h): the matrix (ntrl 1) or a banded classifier's ntrl bands
    int ntrl;     // (consecutive in RqModel.trl_mats), else NULL / 0. Run as whole coded linears (forward.c, trl_pass), never
                  // by matvec_rows / the GEMMs
    int act256;   // matmul weights of a model loaded with RqModelOpts.act256: the Q2_K / i-quant kernels take the
                  // activations' one scale per 256 (iquants.h iqf_*), the others read it per group as any scale
    int fast_act; // opt-in 6-bit AVX2 activation quantization (RqModelOpts.fast_act; 0 = off)
} QuantizedTensor;

// The MTP (multi-token prediction) block of a qwen35 file with nextn_predict_layers 1 (Qwen3.8-27B's blk.64, after the
// main layers): a full-attention layer (its own attn_* / ffn_* / norms) + nextn.eh_proj (dim, 2 dim) and the norms
// nextn.enorm / hnorm / shared_head_norm (dim); it shares token_embd and output with the main model. Validated at load
// (names, shapes, types: the file is untrusted) from the tensor directory only: nothing of it is read, converted or
// counted in the target's memory estimate, and the target's forward passes never use it. rq_mtp_load makes it a model
// of its own (an MTP view: RqModel.mtp_of, the drafter of TODO S9), which converts these matrices into its own buffer
// and copies the norms. The matrices are as gguf_matrix maps them (b, type in the mapping; Q8_0, the K-quants, the
// i-quants), the norms point into the mapping
typedef struct {
    int layer;                  // blk.<layer>: the block's index in the file (= Config.n_layers), -1 if none
    QuantizedTensor wq, wk, wv, wo, w1, w2, w3; // attn_q ([q | gate] per head), attn_k / v, attn_output, ffn_gate / down / up
    QuantizedTensor eh_proj;    // (dim, 2 dim): [enorm(embedding) | hnorm(hidden)] -> dim
    const float *attn_norm, *ffn_norm, *q_norm, *k_norm; // (dim), (dim) post_attention_norm, (head_dim) x 2
    const float *enorm, *hnorm, *head_norm;               // (dim) each: nextn.enorm / hnorm / shared_head_norm
} MtpBlock;

typedef struct {
    // (attention weights are per attention layer, RqModel.kv_layer: every layer for Qwen3, 6 of 24 for Qwen3.5)
    // token embedding table
    QuantizedTensor *q_tokens; // (vocab_size, dim); rows dequantized at lookup (embed_row)
    // weights for rmsnorms
    float *rms_att_weight; // (layer, dim) rmsnorm weights
    float *rms_ffn_weight; // (layer, dim)
    // weights for matmuls. note dim == n_heads * head_size
    QuantizedTensor *wq; // (layer, dim, n_heads * head_size); Qwen3.5: (layer, dim, n_heads * 2 head_size), [q | gate] per head
    QuantizedTensor *wk; // (layer, dim, n_kv_heads * head_size)
    QuantizedTensor *wv; // (layer, dim, n_kv_heads * head_size)
    QuantizedTensor *wo; // (layer, n_heads * head_size, dim)
    // QK-RMSNorm for Qwen3
    float *q_norm_weights; // (layer, head_dim)
    float *k_norm_weights;
    // weights for ffn
    QuantizedTensor *w1; // (layer, hidden_dim, dim)
    QuantizedTensor *w2; // (layer, dim, hidden_dim)
    QuantizedTensor *w3; // (layer, hidden_dim, dim)
    // final rmsnorm
    float *rms_final_weight; // (dim,)
    // (optional) classifier weights for the logits, on the last layer
    QuantizedTensor *wcls;
    // Qwen3.5's linear-attention layers (per linear layer, RqModel.lin_layer; NULL for Qwen3); Hybrid shapes
    QuantizedTensor *wqkv; // (conv_dim, dim): the q / k / v projection, the conv's input
    QuantizedTensor *wz;   // (vdim, dim): the output gate z
    QuantizedTensor *wa;   // (nv, dim): alpha, the decay's input
    QuantizedTensor *wb;   // (nv, dim): beta
    QuantizedTensor *wso;  // (dim, vdim): the output projection
    float *ssm_conv;       // the conv kernel (the GGUF's (conv_dim, conv) transposed) per channel group of a head's q / k / v (conv, n) rows
    float *ssm_a;          // (nv): -exp(A_log)
    float *ssm_dt;         // (nv): the dt bias
    float *ssm_norm;       // (dv): the gated RMSNorm's weight (shared by the heads)
    // an MTP view's input (rq_mtp_load; NULL otherwise): x = eh_proj [rmsnorm(embedding, enorm) | rmsnorm(h, hnorm)]
    QuantizedTensor *eh_proj; // (dim, 2 dim)
    float *enorm, *hnorm;  // (dim) each
    // one allocation holding the matmul weights converted at load (prepare_weights): VNNI build:
    // repacked (QuantizedTensor.p); generic kernels on a GGUF file: q / s arrays; else NULL
    uint8_t *packed;
    size_t packed_size;
    float *norms; // GGUF: the norm weights, copied in the .bin layout (NULL: .bin, in the mapping)
} TransformerWeights;

// Load errors: the loader's functions report with load_fail / gguf_fail, which format the message
// and longjmp back to rq_model_load (it frees what was allocated and returns NULL with the message)
#if defined(__GNUC__) || defined(__clang__)
    #define RQ_NORETURN __attribute__((noreturn))
#else
    #define RQ_NORETURN
#endif
typedef struct { jmp_buf jb; char *msg; size_t len; } LoadErr;
RQ_NORETURN void load_fail(LoadErr *e, const char *fmt, ...);

// GGUF files (llama.cpp's format, versions 2 and 3), read directly: hyperparameters and tokenizer
// from the metadata, Q8_0 / Q3_K / Q4_K / Q5_K / Q6_K / F32 tensors from the mapped file (layout: gguf.c)
#define GGUF_MAGIC 0x46554747u // "GGUF"
enum { GV_U8, GV_I8, GV_U16, GV_I16, GV_U32, GV_I32, GV_F32, GV_BOOL, GV_STR, GV_ARR, GV_U64, GV_I64, GV_F64, GV_N };
enum { GGML_F32 = 0, GGML_F16 = 1, GGML_Q4_0 = 2, GGML_Q4_1 = 3, GGML_Q5_0 = 6, GGML_Q5_1 = 7, GGML_Q8_0 = 8, GGML_I32 = 26, GGML_BF16 = 30, GGML_MXFP4 = 39, GGML_Q4T = 200 }; // tensor types (ggml numbering) used here
#define Q8_0_BLOCK 34 // ggml block_q8_0: fp16 scale d, int8 qs[32]; value = qs[i] * d
#define MXFP4_BLOCK 17 // ggml block_mxfp4: u8 e8m0 exponent, u8 qs[16]; value = kvalues_mxfp4[q] * e8m0_half(e)

static inline float mxfp4_e8m0_to_f32_half(uint8_t x) {
    uint32_t bits = x < 2 ? (0x00200000u << x) : ((uint32_t)(x - 1) << 23);
    float r;
    memcpy(&r, &bits, sizeof(r));
    return r;
}

#include "ink_kern.h" // (INK.4: the exact fp32 dot and the dequantizing GEMV of the file's block formats)

struct InkModel; // Inkling-2 (arch inkling2_loop): config, weights, schedule (inkling_model.h)
struct InkScratch; // Inkling-2: the forward pass's scratch (inkling.h), kept in the context
struct Q4eModel; // Qwen3.8-Flash-Next (arch qwen4exp): config, weights (q4e_model.h)
struct Q4eScratch; // Qwen3.8-Flash-Next: the forward pass's scratch (q4e.h), kept in the context
struct M5Model; // Mistral 5 / NemoChonk (arch nemochonk): config, weights (m5_model.h)
struct M5Scratch; // Mistral 5 / NemoChonk: the forward pass's scratch (m5.h), kept in the context

#define GGUF_MAX_SHARDS 64

typedef struct { const char *key; uint64_t key_len, off, n; uint32_t type, arr_type; } GgufKV; // off: value / first element
typedef struct { const char *name; uint64_t name_len, ne[4], off, size; uint32_t type, n_dims; const uint8_t *data; } GgufTensor; // data: in shard map
typedef struct {
    const uint8_t *map; uint64_t size; const char *path; // shard 0 (or whole file), mapped read-only
    const uint8_t *shard_map[GGUF_MAX_SHARDS];
    uint64_t shard_size[GGUF_MAX_SHARDS];
    int n_shards;
    uint32_t version;
    uint64_t alignment, data_off;
    GgufKV *kv; uint64_t n_kv;
    GgufTensor *t; uint64_t n_t;
    LoadErr *err; // where errors go (gguf_fail)
} Gguf;

// The op kinds of a layer application (PLAN-INKLING 2.2 / 2.3). The non-Qwen values (MIX_INK, FFN_MOE,
// GLUE_BLOCKS, HOOK_INK_MSG) are extension points (Inkling / qwen35moe, INK.3+): model.c builds only the
// Qwen kinds now, and 0 is always the Qwen kind (a zeroed LayerApp is a plain Qwen layer).
enum { MIX_ATT = 0, MIX_DN, MIX_INK }; // the mixer: attention (layers.h's attn ops), DeltaNet, Inkling's attention
enum { FFN_DENSE = 0, FFN_MOE };       // the FFN: SwiGLU (layers.h's ffn_dense ops), or the MoE FFN
enum { GLUE_PLAIN = 0, GLUE_BLOCKS };  // the glue: residual + rmsnorm, or Inkling's block residuals (the mixes)
enum { HOOK_NONE = 0, HOOK_INK_MSG };  // a hook between the ops: none, or Inkling's messages / controllers (passes 1-2)

// One application of a physical layer in the forward pass. Qwen: one per layer, phys = slot = index.
typedef struct LayerApp {
    int phys;  // the physical layer: its weights
    int slot;  // the application's index: its dependency counters and order
    int pass;  // loop pass (0: first)
    int kv;    // the application's KV state slot (its KV cache), or -1
    int lin;   // the application's DeltaNet state slot (RqSeq.ssm), or -1
    uint8_t mix;   // the mixer op kind (MIX_*)
    uint8_t ffn;   // the FFN op kind (FFN_*)
    uint8_t glue;  // the glue kind (GLUE_*)
    uint8_t hook;  // the hook kind (HOOK_*)
    // (the weights of the phys layer: RqModel.kv_layer[phys] / lin_layer[phys])
} LayerApp;
_Static_assert(MIX_ATT == 0 && FFN_DENSE == 0 && GLUE_PLAIN == 0 && HOOK_NONE == 0, "the Qwen kinds are the zero default");

// The attention op's variant (PLAN-INKLING 2.3): the arithmetic layers.h's attention ops run for one layer
// application. Only the Qwen variants are implemented (INK.1); the others are documented extension points
// for Inkling (INK.3), refused by layers.h's attn_spec_check. 0 is always the Qwen variant.
typedef struct AttnSpec {
    uint8_t rope;    // ATTN_ROPE_*: RoPE after the qk-norm, or none (Inkling: position from the distance bias)
    uint8_t qknorm;  // ATTN_QK_*: the per-head QK-RMSNorm, or the q / k clip hook (Inkling's attn_q_clip)
    uint8_t gate;    // ATTN_GATE_*: the output gate: none, in the q rows ([q | gate]: Qwen3.5), or its own matrix (Inkling)
    uint8_t bias;    // ATTN_BIAS_*: none, or the distance-bias hook (Inkling's attn_rel)
    uint8_t sink;    // ATTN_SINK_*: none, or the sink-score hook (Inkling's attn_sink)
    uint8_t conv;    // ATTN_CONV_*: none, or the K / V short-conv hook (Inkling's attn_{k,v}_conv)
    int kv;          // the application's KV state slot (LayerApp.kv)
    int window;      // sliding window in positions (the K / V a query sees), 0 = full attention
} AttnSpec;
enum { ATTN_ROPE_STD = 0, ATTN_ROPE_NONE };
enum { ATTN_QK_NORM = 0, ATTN_QK_CLIP };
enum { ATTN_GATE_NONE = 0, ATTN_GATE_QROWS, ATTN_GATE_OWN };
enum { ATTN_BIAS_NONE = 0, ATTN_BIAS_REL };
enum { ATTN_SINK_NONE = 0, ATTN_SINK_SCORE };
enum { ATTN_CONV_NONE = 0, ATTN_CONV_KV };
_Static_assert(ATTN_ROPE_STD == 0 && ATTN_QK_NORM == 0 && ATTN_GATE_NONE == 0 && ATTN_BIAS_NONE == 0 && ATTN_SINK_NONE == 0 &&
               ATTN_CONV_NONE == 0, "the Qwen variants are the zero default of an AttnSpec");

typedef struct {
    char **vocab;           // token bytes, NUL-terminated (the token for byte 0x00 reads as "")
    int *vocab_len;         // byte length of each token
    float *merge_scores;
    int vocab_size;
    unsigned int max_token_length;
    unsigned int bos_token_id;
    unsigned int eos_token_id;
    char *vocab_data;       // one buffer holding all the vocab strings
    int32_t *hash_ids;      // open-addressing hash map: token bytes -> id (-1 = empty slot);
    uint32_t *hash_tags;    // regular tokens only (no added tokens), so BPE never produces those
    uint32_t hash_mask;
    int byte_token[256];    // token id of each single byte
    int *added;             // added tokens (special or not), longest first
    int n_added;
    unsigned char added_first[256]; // 1 if some added token starts with this byte
    int pre;                // pre-tokenizer kind, TOK_PRE_*: Qwen2's regex (also the .bin files), Qwen3.5's (tokenizer.ggml.pre qwen35:
                            // \p{M} joins letters) or Inkling-2's (inkling2: no NFC, case-aware words, ignore_merges)
} Tokenizer;
enum { TOK_PRE_QWEN2 = 0, TOK_PRE_QWEN35 = 1, TOK_PRE_INKLING2 = 2, TOK_PRE_TEKKEN = 3, TOK_PRE_TEKKEN_NUM3 = 4 };

#define TMPL_MAX 1024 // bytes of a chat template (the .bin's .template* files are read up to this)

struct RqModel {
    Config config;              // seq_len: the ctx_len cap applied
    TransformerWeights weights; // (has_weights)
    Tokenizer tok;              // (has_tok)
    Gguf gguf;                  // gguf.map != NULL: a GGUF file (the mapping below)
    void *data;                 // the file mapping, or NULL
    size_t file_size;
    uint64_t fp;                // the file's fingerprint (its size, first MiB and last 64 KiB): saved sequences' owner
    int has_weights, has_tok, is_gguf;
    int gs_counted;             // counted in model.c's gs_models (one group size per process)
    char warning[256];          // a load-time warning for the caller to show ("" if none)
    int kq;                     // K-quant weights (Q3_K .. Q6_K): the activation sums xf are needed
    int repack;                 // RqModelOpts.repack (RQ_REPACK_*; 0 none): IQ3_XXS / IQ3_S matmul weights as 4-bit codes
                                // (iq_repack_type; an MTP view: its target's)
    int act256;                 // RqModelOpts.act256 as taken (forward.c quantize_act; an MTP view: its target's)
    int fast_act;               // RqModelOpts.fast_act as taken (6-bit AVX2 prefill activation quant; default 0)
    // derived shape parameters of the forward passes (checked at load)
    int kv_dim, all_heads_dim, kv_mul;
    int hdim;                   // hidden state width for MTP (config.dim for Qwen3/3.5, hc * dim for qwen4exp)
    int xs;                     // row stride of the batched xb / xq rows: max(dim, all_heads_dim)
    int ff_rows;                // hidden rows per decode ffn work item (w1 + w3 + swiglu + quantize)
    int att_rows;               // query rows per prefill attention work item
    float att_scale;            // 1 / sqrt(head_dim)
    float rope_theta;           // RoPE base (GGUF qwen3.rope.freq_base: Qwen3 1e6, the 2507 models 5e6; .bin 1e6)
    float rope_log_theta;       // (float)ln(rope_theta), the form rope_row uses
    int rope_dim;               // rotated dims per head (Qwen3: head_dim; Qwen3.5: 64 of 256, the rest passes through)
    Hybrid hy;                  // Qwen3.5's hybrid layers (hy.on), else all 0
    struct InkModel *ink;       // Inkling-2 (arch inkling2_loop): its config and weights (inkling_model.h), else NULL
    struct Q4eModel *q4e;       // Qwen3.8-Flash-Next (arch qwen4exp): its config and weights (q4e_model.h), else NULL
    struct M5Model *m5;         // Mistral 5 / NemoChonk (arch nemochonk): its config and weights (m5_model.h), else NULL
    MtpBlock mtp;               // an MTP block (mtp.layer >= 0; with weights only), not used by the model's forward passes
                                // (an MTP view's: rq_mtp_load)
    int n_attn;                 // attention layers: those with weights (Qwen3: n_layers)
    int n_kvs;                  // KV state slots: the applications with attention (= n_attn without a loop)
    int n_ssm;                  // DeltaNet state slots: the applications with a linear layer (= hy.n_lin without a loop)
    int n_apps;                 // layer applications (the schedule's length; Qwen: n_layers, one each)
    struct LayerApp *app;       // [n_apps]: per application its physical layer, state slot, pass (built by model_layers)
    int *kv_layer;              // [n_layers]: the layer's attention layer index (KV cache, attention weights), or -1
    int *lin_layer;             // [n_layers]: the layer's linear-attention layer index (state, weights), or -1
    int qh;                     // rows of wq per head: head_dim, Qwen3.5 2 x head_dim ([q | gate])
    size_t ssm_layer;           // floats of one linear layer's state in a sequence (conv inputs + S per head)
    int ctx_max;                // the model's context length (metadata) before the ctx_len cap
    int chat;                   // chat template variant (RQ_CHAT_*): from the GGUF's tokenizer.chat_template
    RqModelMem mem;             // the load-time memory estimate (model.c, rq_model_mem)
    float samp_temp, samp_topp; // the file's recommended sampling settings (general.sampling.*: rq_model_sampling),
    int samp_topk, samp_set;    // samp_set: which (RQ_SAMPLING_*), 0: none
    // chat templates per thinking mode (0 off, 1 on): the user turn + assistant header with one %s
    // (.template / .template.with-thinking), the system block with one %s (the start of
    // .template.with-system[-and-thinking]); tmpl_missing: the .bin side file that could not be read
    char user_tmpl[2][TMPL_MAX], sys_tmpl[2][TMPL_MAX];
    char tmpl_missing[2][TMPL_MAX + 64];
    // MTP views (rq_mtp_load: the MTP block as a one-layer model; model.c): mtp_of is the target (NULL for a loaded file),
    // whose mapping, GGUF directory, tokenizer, token_embd and classifier the view shares (borrowed: never freed by it);
    // its own: the block's converted matrices (weights.wq .. w3 of one layer, eh_proj), its norms, the layer maps
    const RqModel *mtp_of;
    int is_mtp_model;
    int borrowed;
    int gated;                  // the attention's output gate ([q | gate] per head in attn_q): hy.on for a loaded file, 1 for a view
    // the classifier rows a view computes (RqMtpOpts.vocab): cls_n[1] == 0: all of them (the model's own path); else
    // rows cls_lo[r] .. cls_lo[r] + cls_n[r] - 1 for r = 0, 1 (whole 16-row blocks; cls_lo[0] = 0, the second range
    // ends at vocab_size), each as a matrix of its own (cls_part: wcls's repacked rows from there on); the others RQ_LOGIT_OFF
    int cls_n[2], cls_lo[2];
    QuantizedTensor cls_part[2];
    char *path;                 // the file (a copy: rq_mtp_load reads the block from it), NULL for a view
    // NariQ coded weights (trellis.h; docs/nariq.md): trl 1 if the matrices are coded (all of them: checked at load); the
    // matrices (trl_n of trl_cap), their side vectors (one buffer, trl_load_sides), a banded classifier's bands
    int trl, trl_n, trl_cap;
    TrlMat *trl_mats;
    void *trl_side;
    QuantizedTensor *cls_bands;
    int n_bands;
    const int32_t *trl_vg;      // the banded classifier's vocab_gather in the mapping (logit t = banded row trl_vg[t])
};

// floats of a thread's attention score scratch for the batched passes (forward.c's attention_kv / attention_part,
// S) whose items hold up to vr query vectors over att_nb blocks of ATT_P positions: the AVX-512 kernel sweeps a long
// range ATT512_BC blocks at a time in groups of at most ATT512_NV vectors, the generic C one block and vector at a
// time; the NEON kernel scores a group over its whole range
static inline size_t att_scores_floats(size_t vr, size_t att_nb) {
#if defined(GWENEDEG_ATTNEON)
    return vr * att_nb * ATT_P;
#elif defined(GWENEDEG_ATT512)
    (void)vr; (void)att_nb;
    return (size_t)ATT512_NV * ATT512_BC * ATT_P;
#elif defined(GWENEDEG_ATT256)
    (void)vr; (void)att_nb;
    return (size_t)ATT256_NV * ATT256_BC * ATT_P;
#else
    (void)vr; (void)att_nb;
    return ATT_P;
#endif
}

// gguf.c
RQ_NORETURN void gguf_fail(const Gguf *g, const char *fmt, const char *arg);
uint64_t gguf_str(const Gguf *g, uint64_t *pos, const char **s, const char *what);
void gguf_parse(Gguf *g);
void gguf_parse_shards(Gguf *g);
int gguf_get_int(const Gguf *g, const char *key, int64_t *v);
int gguf_get_int_at(const Gguf *g, const char *key, uint64_t idx, int64_t *v);
int gguf_get_bool(const Gguf *g, const char *key, int *v);
int gguf_get_float(const Gguf *g, const char *key, float *v);
const char *gguf_get_str(const Gguf *g, const char *key, uint64_t *len);
const GgufKV *gguf_get_array(const Gguf *g, const char *key, uint32_t type);
const GgufTensor *gguf_tensor(const Gguf *g, const char *name);
const uint8_t *gguf_weight(const Gguf *g, const char *name, uint32_t type, uint64_t ne0, uint64_t ne1);
void gguf_config(const Gguf *g, Config *c, float *rope_theta, int *rope_dim, Hybrid *hy);
int gguf_chat_variant(const Gguf *g); // RQ_CHAT_* from tokenizer.chat_template (hybrid if absent / unknown)
int gguf_sampling(const Gguf *g, float *temp, float *topp, int *topk); // general.sampling.*: RQ_SAMPLING_* set
// model.c
const char *chat_gen_suffix(const RqModel *m, int thinking); // after the assistant header (the variant's)
void *alloc_big(size_t n);
void free_big(void *p, size_t n);
// tokenizer.c (errors: load_fail / gguf_fail)
void build_tokenizer(Tokenizer *t, const char *checkpoint_path, int vocab_size, LoadErr *e);
void build_tokenizer_gguf(Tokenizer *t, const Gguf *g, int vocab_size);
void free_tokenizer(Tokenizer *t);
// tokens[] capacity encode() needs for a text of n bytes: one token per byte of the NFC-normalized
// text, which is at most 3x as long (e.g. U+1D160: 4 bytes -> 3 code points, 12 bytes)
#define ENCODE_MAX_TOKENS(n) (3 * (size_t)(n) + 3)
int encode(const Tokenizer *t, const char *text, size_t len, int *tokens, int *n_tokens); // RQ_OK / RQ_ERR_NOMEM
// forward.c
void embed_row(float *x, const QuantizedTensor *t, int token, int dim);
void *ctx_sampler_scratch(RqCtx *c); // vocab_size * 8 bytes
void *ctx_sampler_scratch_threads(RqCtx *c, int nt); // nt x vocab_size * 8 bytes (rq_sample_batch), NULL: no memory
int ctx_vocab(const RqCtx *c);
// sampler.c
float random_f32(unsigned long long *state);
int rq_dist_from_logits(const float *logits, int V, const RqSampling *cfg, float *p_out, void *scratch, float *max_p_out);
int rq_sample_from_dist(const float *p, int V, float coin);
int rq_sample_residual(const float *p, const float *q, int V, float coin);
int rq_gen_accept(RqGen *g, int pos, int next);
int forward_model_init(RqModel *m); // the derived shape parameters; 0 if the shape is not supported

// forward.c: the bytes of a context's NariQ scratch for batches of nb rows on nt threads (rq_ctx_new's, trl_pass)
size_t trl_ctx_bytes(const RqModel *m, int nb, int nt);
// forward.c (inkling.h): the bytes of an Inkling model's own context buffers for batches of nb rows and cap positions
// on nt threads (RqCtx.ink: the pass's scratch, the MoE op, the rows; model.c's estimate adds them to ctx_mem's)
size_t rq_ink_ctx_bytes(const RqModel *m, int nb, int cap, int nt);
// forward.c (inkling.h): 1 if application layer l's MoE is one the shared op takes (model.c's load-time check)
int rq_ink_moe_ok(const RqModel *m, int l);
// forward.c: pre-fault the KV cache blocks of positions 0..n-1 of item it (attention layer it / 2, K / V: it % 2)
void seq_kv_populate(const RqSeq *s, int n, int it);
// forward.c: rq_prefill (its chunking: token by token through the decode path if the context's max_batch <= 1, else
// rq_forward_batch chunks) with every row's final hidden state into hidden (n x dim floats; NULL: none) and an MTP
// view's h input rows h_in (n x dim; NULL: zeros; RQ_ERR_ARG on another model): the same logits, cache and state as
// without them (the speculative loop's MTP drafter, spec.c; tests/api_test.c --mtp)
int fw_rows(RqCtx *c, RqSeq *s, const int *tokens, int n, int mode, float *out, float **logits, float *hidden, const float *h_in);
// Speculative tree verification (DFS preorder: parent[0] = -1, 0 <= parent[b] < b, depth[b] = depth[parent[b]] + 1)
#define RQ_TREE_MAX 16
typedef struct {
    int n;
    int tok[RQ_TREE_MAX];
    int parent[RQ_TREE_MAX];
    int depth[RQ_TREE_MAX];
} RqSpecTree;
int fw_rows_tree(RqCtx *c, RqSeq *s, const RqSpecTree *tree, float *out, float **logits, float *hidden);
int rq_tree_commit(RqCtx *c, RqSeq *s, const RqSpecTree *tree, const int *path, int path_len);
// spec.c: an MTP view sequence's hvalid, hpos and hprev (RqSeq above; tests/api_test.c --spec's mtp_lockstep)
void mtp_seq_state(const RqSeq *s, int *hvalid, int *hpos, const float **hprev);

// ------------------------------------------------------------------------------------- a sequence

// Qwen3.5: the checkpoints a forward pass takes for one sequence (ck_plan, forward.c), ascending: the length at[i]
// (the state after the pass's row row[i] = at[i] - 1 - its first position) into slot slot[i], whose buffer is st[i]
typedef struct {
    int n;
    int at[RQ_SEQ_CK_MAX], row[RQ_SEQ_CK_MAX], slot[RQ_SEQ_CK_MAX];
    float *st[RQ_SEQ_CK_MAX];
} CkPass;

struct RqSeq {
    const RqModel *m;
    int cap;            // positions
    int kv_len;         // cap rounded up to whole attention blocks (ATT_P positions: the cache layout)
    int att_nb;         // attention blocks of ATT_P positions in kv_len
    int kvt;            // cache element type: KV_F32, KV_BF16, KV_F16, KV_Q8, KV_Q4
    int att;            // the attention's type (rq_seq_new's kv_type): kvt, | KV_DOT for the bf16 dot products (the
                        // attention calls and the K / V stores take it: a bf16-dot cache has its own V layout)
    size_t kv_tb[2];    // bytes per cache tile of K / V (kv_tile_bytes): offsets in bytes = seq_kvb(elements, K / V)
    size_t kv_te;       // elements per tile (ATT_T x head_dim)
    size_t kv_size;     // elements per cache
    // kv cache: per layer kv_len / ATT_T tiles of ATT_T positions x n_kv_heads, layout in
    // kernels_avx512.h (attention)
    void *key_cache;    // (layer, kv_len, kv_dim) elements: float, or bf16 / f16 (uint16_t), or q8 / q4 tiles by kvt
    void *value_cache;  // (layer, kv_len, kv_dim)
    int len;            // positions in the cache
    int hwm;            // the high-water mark: the longest len since the last rq_seq_release (the cache is touched in
                        // the blocks below it at most; seq_grow); st_res: the live state touched since then
    int st_res;
    int *tokens;        // [cap]: the token at each position
    // Qwen3.5: the recurrent state of the linear-attention layers after position len - 1 (it cannot be rewound),
    // per linear layer RqModel.ssm_layer floats: the last conv - 1 inputs of the conv (per channel group (conv - 1, n) rows, as ssm_conv), then
    // per value head S (dk, dv); and a set of checkpoints of it (position + copy), for truncate / copy to an
    // earlier length (forward.c, rq_seq_checkpoint_at)
    float *ssm;
    size_t ssm_bytes;
    int nck;            // checkpoint slots in use: ck[0..nck-1] (rq_seq_set_checkpoints; default RQ_SEQ_CK)
    // pos: the length it holds the state of (-1: free); rows: taken for rq_seq_checkpoint_rows (its next call
    // frees it); wr: being written by the pass in progress (pos: its length; not usable yet); st: the buffer
    // (ssm_bytes, allocated at first use)
    struct { int pos, rows, wr; float *st; } ck[RQ_SEQ_CK_MAX];
    int npend;          // checkpoints to take when the sequence reaches these lengths, ascending (rows: as above)
    struct { int pos, rows; } pend[RQ_SEQ_CK_MAX];
    CkPass ckw;         // the checkpoints the pass in progress takes (n 0: none)
    unsigned long long rng; // sampling (xorshift)
    // an MTP view's sequence (the speculative loop's MTP drafter, spec.c): hvalid the leading rows that are final (their h
    // input the target's hidden state at the previous position, or zeros where the loop did not have it: RqSpecStats.
    // mtp_approx), the rows past it provisional (a guess's, fed the view's own hidden state); rq_seq_common_prefix keeps
    // at most hvalid rows, so a provisional row is never kept as a final one. hprev (dim floats, views only): the target's
    // hidden state at position hpos (-1: none), the next call's h for its row hpos + 1. rq_seq_truncate(n): hvalid =
    // min(hvalid, n), hpos > n - 1 -> -1; rq_seq_copy as a truncation of the source; reset: 0, -1; a saved view sequence
    // (seqfile.c) keeps hprev if hpos == len - 1 (a version 2 file); loaded: hvalid = its length, hpos len - 1 with
    // hprev from such a file loaded whole, else -1. The forward passes leave them as they are (spec.c sets them)
    int hvalid, hpos;
    float *hprev;
    // Inkling-2 (inkling2_loop): the four short convs' input histories of every layer application (n_apps x
    // 4 x (conv_k - 1) x S->convch floats, allocated by the first Inkling pass; ink_conv_state in inkling.h). They
    // cannot be rewound: a rewind has to clear them (rq_seq_truncate: no; a reset / a fresh sequence: zeroed)
    float *ink_conv;
    size_t ink_conv_n;
    // Qwen3.8-Flash-Next (qwen4exp): PLE dilated conv history and QSA indexer key cache (raw + pooled)
    float *q4e_ple_conv;
    size_t q4e_ple_conv_n;
    float *q4e_idx_raw;  // [n_attn][kpool][idx_head_dim]: raw indexer keys of the current incomplete block
    float *q4e_idx_pool; // [n_attn][cap / kpool][idx_head_dim]: pooled + normed + rotated indexer keys
    size_t q4e_idx_raw_n, q4e_idx_pool_n;
    // Qwen4 fast speculative rollback: saves S(P+1) once in ck[q4e_rb_ck] + lightweight DeltaNet inputs / convs
    // for rows b=1..q4e_rb_nd-1 instead of writing (nd-1)*62.9 MiB of SSM checkpoints during verify.
    int q4e_rb_on, q4e_rb_valid, q4e_rb_pos0, q4e_rb_nd, q4e_rb_ck, q4e_rb_cap;
    size_t q4e_rb_dn_stride, q4e_rb_conv_stride;
    float *q4e_rb_dn;    // [cap][n_ssm][nk*dk + nv*dv + 2*nv]
    float *q4e_rb_conv;  // [cap][n_ssm * ssm_conv_floats + q4e_extra_floats]
    // Mistral 5 / NemoChonk (nemochonk): per-token DSA Lightning Indexer key cache [n_attn][cap][idx_head_dim]
    uint16_t *m5_idx_k;  // stored as F16 (compact, matches llama.cpp FP16/FP8 indexer cache)
    size_t m5_idx_k_n;
};

// bytes of a cache offset of e elements (a whole number of tiles: layers, blocks of ATT_P positions, kv_tile) in the
// K (kv 0) or V (kv 1) cache
static inline size_t seq_kvb(const RqSeq *s, size_t e, int kv) { return e / s->kv_te * s->kv_tb[kv]; }

// a sequence's positions (and its state) are written up to n: the high-water mark (before the writes, so that a
// failed load counts too); seq_grow: and its length n (every place len grows goes through it)
static inline void seq_hwm(RqSeq *s, int n) {
    if (n > s->hwm) s->hwm = n;
    if (n > 0) s->st_res = 1;
}
static inline void seq_grow(RqSeq *s, int n) {
    seq_hwm(s, n);
    s->len = n;
}

// the memory accounting's pages (rq_seq_mem, rq_seq_kv_bytes: 4 KiB, whatever the system's)
static inline size_t mem_pages(size_t n) { return (n + 4095) / 4096 * 4096; }

#endif // GWENEDEG_INTERNAL_H
