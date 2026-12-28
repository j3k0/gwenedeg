/* Qwen3.8-Flash-Next (GGUF architecture qwen4exp: hybrid Gated DeltaNet + QSA sparse attention +
 * MoE + Hyper-Connections + PLE n-gram hash embeddings): config, weights and layer table, built by
 * the loader (model.c's q4e_* functions) from a single or multi-shard GGUF file.
 * Included after internal.h (QuantizedTensor, GGML_*, InkW).
 */
#ifndef GWENEDEG_Q4E_MODEL_H
#define GWENEDEG_Q4E_MODEL_H

#include "inkling_model.h" // InkW, ink_row_bytes, ink_expert_rows

#define Q4E_MAX_HC        16
#define Q4E_MAX_PLE_NGRAM 8
#define Q4E_MAX_PLE_HEADS 64

typedef struct {
    const float *norm;            // [hc * dim] F32 (grouped RMSNorm gamma per stream)
    QuantizedTensor down;         // [hc_lr, hc * dim]
    QuantizedTensor up;           // [hc * dim, hc_lr]
    QuantizedTensor inject;       // [hc, hc * dim] (absent on final head)
    QuantizedTensor down_inject;  // optional merged [hc_lr + hc, hc * dim]
    int has_inject;
} Q4eHc;

typedef struct {
    Q4eHc hc_attn, hc_ffn;
    uint8_t is_recr;              // 1 = Gated DeltaNet, 0 = full attention (with QSA when compress_ratio > 0)
    uint8_t is_ple;               // 1 = PLE n-gram embedding injection before attention
    int compress_ratio;           // QSA block pooling size (e.g. 4), or 0 for dense attention

    // Full attention (!is_recr): wq is [2 * n_heads * head_dim, dim] ([q | gate] per head)
    QuantizedTensor wq, wk, wv, wo;
    const float *q_norm, *k_norm; // [head_dim] F32
    // QSA indexer (!is_recr && compress_ratio > 0)
    QuantizedTensor idx_q;        // [idx_n_head * idx_head_dim, dim]
    QuantizedTensor idx_k;        // [idx_head_dim, dim]
    const float *idx_q_norm;      // [idx_head_dim] F32
    const float *idx_k_norm;      // [idx_head_dim] F32

    // Linear attention / Gated DeltaNet (is_recr)
    QuantizedTensor wqkv, wz, wqkv_z; // wqkv [conv_dim, dim], wz [vdim, dim], or merged wqkv_z
    QuantizedTensor wa, wb, wba;      // wa/wb [nv, dim], or merged wba [2*nv, dim]
    QuantizedTensor wso;              // [dim, vdim]
    const float *ssm_conv;            // [conv_dim * conv_k] F32 (channel-major: c * conv_k + k)
    const float *ssm_a;               // [nv] F32
    const float *ssm_dt;              // [nv] F32
    const float *ssm_norm;            // [dv] F32

    // PLE (is_ple)
    QuantizedTensor ple_key;          // [hc * dim, ple_dim]
    QuantizedTensor ple_value;        // [dim, ple_dim]
    const float *ple_norm_key;        // [hc * dim] F32
    const float *ple_norm_query;      // [hc * dim] F32
    const float *ple_norm_conv;       // [hc * dim] F32
    const float *ple_conv1d;          // [hc * dim * ple_conv_k] F32 (widened from F16/F32)

    // MoE FFN (every layer): routed experts + shared expert with sigmoid gate
    InkW router;                      // ffn_gate_inp [n_experts, dim]
    QuantizedTensor gate_exps;        // [n_experts, exp_ffn, dim] (separate)
    QuantizedTensor up_exps;          // [n_experts, exp_ffn, dim] (separate)
    QuantizedTensor gate_up_exps;     // [n_experts, 2 * exp_ffn, dim] (optional fused)
    QuantizedTensor down_exps;        // [n_experts, dim, exp_ffn]
    int exps_fused;
    const float *sh_gate_inp;         // [dim] F32
    QuantizedTensor sh_gate, sh_up, sh_down;
} Q4eLayer;

typedef struct Q4eModel {
    int hc, hc_lr;                    // hyper_connection.count (4), low_rank (320)
    int n_experts, n_used;            // expert_count (512), expert_used_count (10)
    int exp_ffn, shexp_ffn;           // expert_feed_forward_length (640), shared (640)

    // QSA indexer
    int idx_n_head, idx_head_dim;     // 4, 128
    int idx_top_k, idx_kpool;         // 2048, 4

    // PLE n-gram hash table
    int ple_on;                       // 1 if ple_n_heads > 0
    int ple_ngram;                    // 3
    int ple_heads_per_ngram;          // 8
    int ple_n_heads;                  // (ple_ngram - 1) * ple_heads_per_ngram = 16
    int ple_head_dim;                 // 160
    int ple_dim;                      // ple_n_heads * ple_head_dim = 2560
    int ple_conv_k;                   // 4
    int ple_eos, ple_img;             // eos_token_id, image_token_id
    uint64_t ple_mult[Q4E_MAX_PLE_NGRAM];
    uint32_t ple_off[Q4E_MAX_PLE_HEADS];
    uint32_t ple_vocab[Q4E_MAX_PLE_HEADS];
    int64_t ple_rows;
    float ple_scale;                  // 1.0f unless per_layer_token_embd.scale present

    QuantizedTensor embd;             // token_embd.weight [vocab, dim]
    QuantizedTensor head;             // output.weight [vocab, dim] (or tied to embd)
    QuantizedTensor ple_embd;         // per_layer_token_embd.weight [ple_rows, ple_head_dim]
    Q4eHc hc_head;                    // output_hc_norm / down / up

    Q4eLayer *layer;                  // [n_layers]
    uint8_t *buf;                     // one allocation for copied F32 norms/convs/routers
    size_t buf_bytes;
    uint8_t *repack_buf;              // 64-byte aligned 16-row VNNI-tiled repacked weights (--repack)
    size_t repack_bytes;
    void *repack_map;                 // optional file-backed mmap base (4 KiB header + repack_buf) when --repack-cache is used
    size_t repack_map_bytes;

    // MTP block (blk.<n_layers> when nextn_predict_layers == 1)
    int has_mtp;
    int is_mtp_view;
    Q4eLayer mtp_layer;
    QuantizedTensor mtp_eh_proj;      // [dim, 2 * dim]
    const float *mtp_enorm;           // [dim] F32
    const float *mtp_hnorm;           // [hc * dim] F32
    Q4eHc mtp_hc_head;                // nextn.hc_head_norm / down / up

    // Optional Looped-Qwen3.8-Flash-Next FP32 adapter overlay (--loop-adapter)
    struct Q4eLoop *loop;

    // Memory estimate accounting
    size_t read_mapped, read_experts, read_head, read_ple;
} Q4eModel;

typedef struct {
    const float *a;                   // [rank, in_dim] F32 (mmap'd)
    const float *b;                   // [out_dim, rank] F32 (pre-folded with scale * gate)
    int rank, in_dim, out_dim;
} Q4eLora;

typedef struct {
    // Gated DeltaNet
    Q4eLora in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj;
    // Full / QSA Attention
    Q4eLora q_proj, k_proj, v_proj, o_proj;
    // MoE router + shared expert
    Q4eLora router, sh_gate, sh_up, sh_down;
} Q4eLayerLora;

typedef struct {
    const float *norm_s, *norm_a;     // [hc_dim] F32 (mmap'd)
    const float *entry_a;             // [rank, 2 * hc_dim] F32 (mmap'd)
    const float *entry_b;             // [hc_dim, rank] F32 (mmap'd)
    const float *gs_eff, *gm_eff;     // [hc_dim] F32 (pre-folded for this pass)
    int rank;
} Q4eWorkEntry;

typedef struct {
    const float *norm;                // [hc_dim] F32 (mmap'd)
    const float *mix_a;               // [rank, hc_dim] F32 (mmap'd)
    const float *mix_b;               // [hc_dim, rank] F32 (mmap'd)
    const float *g_eff, *dk_eff;      // [hc_dim] F32 (pre-folded for this pass & layer)
    int rank;
} Q4eCrossMixer;

typedef struct Q4eLoop {
    int T;                            // total core passes (>= 1; T=1 bypasses adapter)
    int core_start, core_end;         // default 16, 32
    int coda_n;                       // default 8 (layers core_end .. core_end + coda_n - 1)
    int per_pass;                     // 1 if per_pass_conditioning
    int entry_rank, mixer_rank, max_lora_rank;
    float lora_alpha;                 // default 32.0f
    float cd_omega;                   // optional LoopCD-Hidden strength (default 0.0f)

    void *st_file;                    // StFile* owned by loader
    float *fold_buf;                  // single allocation for pre-folded vectors & B_eff matrices
    size_t fold_floats;

    Q4eWorkEntry *entry;              // [T - 1]
    Q4eCrossMixer *mixer;             // [(T - 1) * (core_end - core_start)]
    Q4eLayerLora *core_lora;          // [(T - 1) * (core_end - core_start)]
    Q4eLayerLora *coda_lora;          // [coda_n]

    size_t bytes;                     // mmap + pre-folded bytes (for memory accounting)
} Q4eLoop;

#endif // GWENEDEG_Q4E_MODEL_H
