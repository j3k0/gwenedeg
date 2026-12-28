/* Mistral 5 / NemoChonk (GGUF architecture "nemochonk"):
 * 3-stream Wide Residual + Gated DeltaProduct (GDP, P=3 Householder) +
 * NoPE Sparse MQA with DSA Lightning Indexer + Dense FFN / Latent Shortcut MoE
 * with tanh-clamped ReLU^2 (limit 16) + native MXFP4 routed experts + MTP.
 * Included after internal.h (QuantizedTensor, GGML_*, InkW).
 */
#ifndef GWENEDEG_M5_MODEL_H
#define GWENEDEG_M5_MODEL_H

#include "inkling_model.h"

#define M5_MAX_STREAMS 8
#define M5_FFN_NONE    0
#define M5_FFN_DENSE   1
#define M5_FFN_MOE     2

typedef struct {
    uint8_t is_recr;              // 1 = Gated DeltaProduct (GDP), 0 = NoPE Sparse MQA + DSA indexer
    uint8_t ffn_kind;             // M5_FFN_NONE, M5_FFN_DENSE, or M5_FFN_MOE
    int n_ff;                     // dense FFN hidden dim (when ffn_kind == M5_FFN_DENSE)
    int n_ff_exp;                 // MoE expert & shared expert hidden dim (when ffn_kind == M5_FFN_MOE)

    // Wide residual stream weights (NULL on MTP layer, which uses plain residual)
    const float *hc_attn_read;    // [n_stream] F32 (pre-sigmoided in GGUF)
    const float *hc_attn_write;   // [n_stream] F32 (pre-2*sigmoided in GGUF)
    const float *hc_attn_mix;     // [n_stream * n_stream] F32 (row-major [dst_s, src_s])
    const float *hc_ffn_read;     // [n_stream] F32 (when ffn_kind != NONE)
    const float *hc_ffn_write;    // [n_stream] F32
    const float *hc_ffn_mix;      // [n_stream * n_stream] F32
    const float *hc_moe_read;     // [n_stream] F32 (when ffn_kind == MOE)

    const float *attn_norm;       // [dim] F32

    // GDP linear attention (is_recr == 1)
    // h = ssm_n_group, d = ssm_d_state (128), v = ssm_d_inner / h (64), r = ssm_householder_count (3)
    QuantizedTensor wq;           // [h * d, dim]
    QuantizedTensor wk;           // [h * d * r, dim]
    QuantizedTensor wv;           // [h * v * r, dim]
    QuantizedTensor wo;           // [dim, h * v]
    QuantizedTensor wg;           // [h * v, dim]
    QuantizedTensor ssm_alpha;    // [h, dim]
    QuantizedTensor ssm_beta;     // [h * r, dim]
    const float *ssm_conv1d;      // [conv_dim * conv_k] F32 (channel-major: c * conv_k + t)
    const float *ssm_a;           // [h] F32 (already -exp(A_log) in GGUF)
    const float *ssm_dt_b;        // [h] F32
    const float *ssm_norm;        // [h * v] F32 (per-channel)

    // NoPE Sparse MQA + DSA Lightning Indexer (is_recr == 0)
    // Reuses wq [n_heads * hd, dim], wk [hd, dim], wv [hd, dim], wo [dim, n_heads * hd]
    QuantizedTensor idx_q_b;      // [idx_n_head * idx_head_dim, dim]
    QuantizedTensor idx_k;        // [idx_head_dim, dim]
    QuantizedTensor idx_proj;     // [idx_n_head, dim]
    const float *idx_q_norm;      // [dim] F32
    const float *idx_q_norm_b;    // [dim] F32
    const float *idx_k_norm;      // [idx_head_dim] F32
    const float *idx_k_norm_b;    // [idx_head_dim] F32

    // FFN (ffn_kind != NONE)
    const float *ffn_norm;        // [dim] F32

    // Dense FFN (ffn_kind == M5_FFN_DENSE)
    QuantizedTensor ffn_up;       // [n_ff, dim]
    QuantizedTensor ffn_down;     // [dim, n_ff]

    // Latent Shortcut MoE (ffn_kind == M5_FFN_MOE)
    const float *ffn_pre_exp_norm;// [dim] F32 (optional on MTP)
    QuantizedTensor router;       // ffn_gate_inp [n_experts, dim]
    const float *exp_probs_b;     // [n_experts] F32
    QuantizedTensor latent_down;  // [moe_latent_size, dim]
    QuantizedTensor latent_up;    // [dim, moe_latent_size]
    const float *routed_norm;     // [moe_latent_size] F32
    QuantizedTensor up_exps;      // [n_experts, n_ff_exp, moe_latent_size]
    QuantizedTensor down_exps;    // [n_experts, moe_latent_size, n_ff_exp]
    QuantizedTensor up_shexp;     // [n_ff_exp, dim]
    QuantizedTensor down_shexp;   // [dim, n_ff_exp]
} M5Layer;

typedef struct M5Model {
    int n_stream;                 // hyper_connection.count (3)
    int n_experts, n_used;        // expert_count (512), expert_used_count (10)
    int moe_latent_size;          // moe_latent_size (768 Nano, 1536 Flash)
    int expert_weights_norm;      // 1 = NORMALIZED_SIGMOID, 0 = SIGMOID
    int router_bias_on_logits;    // 1 = "logit", 0 = "score"
    float expert_weights_scale;   // routed_scale
    float rms_eps;                // attention.layer_norm_rms_epsilon
    float ln_eps;                 // attention.layer_norm_epsilon (DSA indexer LayerNorm)
    float relu_clamp;             // 16.0f (tanh clamp scale before ReLU^2)

    // GDP linear attention
    int ssm_householder;          // 3
    float ssm_decay_min;          // < 0.0f if active lower clamp, else 0.0f
    int max_n_ff;                 // max dense FFN width across layers
    int max_n_ff_exp;             // max MoE FFN width across layers

    // DSA Lightning Indexer
    int idx_n_head, idx_head_dim, idx_top_k;

    QuantizedTensor embd;         // token_embd.weight [vocab, dim]
    QuantizedTensor head;         // output.weight [vocab, dim] (or tied to embd)
    const float *output_norm;     // [dim] F32 (NULL if is_mtp_only)
    const float *hc_head_read;    // [n_stream] F32 (NULL if is_mtp_only)

    M5Layer *layer;               // [n_layers] (trunk layers; NULL if is_mtp_only)
    uint8_t *buf;                 // single allocation for copied F32 norms/biases/convs/hc weights
    size_t buf_bytes;
    uint8_t *repack_buf;          // 64-byte aligned 16-row VNNI/AVX2 repacked weights (--repack)
    size_t repack_bytes;
    void *repack_map;             // optional file-backed mmap base (4 KiB header + repack_buf) when --repack-cache is used
    size_t repack_map_bytes;

    // MTP block (either embedded blk.<n_layers> or standalone --mtp GGUF)
    int has_mtp;                  // 1 if embedded MTP layer is present
    int is_mtp_only;              // 1 if loaded from a standalone --mtp draft GGUF (no trunk layers)
    int is_mtp_view;              // 1 if created via rq_mtp_load() view over target trunk
    int mtp_block_idx;            // GGUF block index of the MTP layer
    M5Layer mtp_layer;
    QuantizedTensor mtp_eh_proj;  // [dim, 2 * dim]
    const float *mtp_enorm;       // [dim] F32
    const float *mtp_hnorm;       // [dim] F32
    const float *mtp_head_norm;   // [dim] F32

    // Memory accounting
    size_t read_mapped, read_experts, read_head;
} M5Model;

#endif // GWENEDEG_M5_MODEL_H
