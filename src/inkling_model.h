/* Inkling-2 (GGUF architecture inkling2_loop, a looped MoE; PLAN-INKLING.md): the model's config, its
 * weights and the layer-application schedule, as the loader (model.c's ink_* functions) builds them from
 * the file. Included after internal.h (QuantizedTensor, GGML_*).
 *
 * The schedule (RqModel.app, model_layers): layers 0 .. loop_start-1, then the loop layers
 * loop_start .. loop_end-1 loop_passes times (each application with its own state slot: KV and the four
 * short convs), then loop_end .. n_layers-1: 48 applications for Inkling-2-Mini (24 layers, loop 6..17 x 3).
 *
 * Weights: validated from the tensor directory at load (names, shapes, types: ink_map_weights), then
 *   - the matmul / BF16 matrices stay in the file's mapping (QuantizedTensor.b, type; nothing is repacked
 *     yet: the forward pass and its prepare step are INK.2/3's, the IQ4_NL / Q2_0 / i-quant repack paths
 *     of iquants.h take these types);
 *   - the F32 tensors (norms, conv taps, clips, relative bias, res / message queries, exp_probs_b) are
 *     copied into one buffer (ink->buf), values checked finite;
 *   - the routers (ffn_gate_inp) and the loop controllers (loop_*_ctrl_*), F32 in the files, are copied
 *     too and narrowed to BF16 when every value is exactly representable (they are bf16 by origin, A8 of
 *     the plan; InkW.bf16 says which form a tensor is in).
 * The expert tensors are 3-D: expert e's rows start at row e * rows-per-expert (gate_up: 2 * exp_ffn rows
 * of dim values, the gate rows 0 .. exp_ffn-1, the up rows after; down: dim rows of exp_ffn values).
 */
#ifndef GWENEDEG_INKLING_MODEL_H
#define GWENEDEG_INKLING_MODEL_H

// a copied weight: F32 rows, or BF16 (uint16) when the loader found every F32 value exactly bf16 (A8)
typedef struct { const void *p; int bf16; } InkW;

// value i of an InkW as a float (the exact widening for bf16)
static inline float ink_w_at(const InkW *w, size_t i) {
    if (!w->bf16) return ((const float *)w->p)[i];
    uint32_t u = (uint32_t)((const uint16_t *)w->p)[i] << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

typedef struct {
    // the attention projections (in the mapping; QuantizedTensor.b / type): attn_q / k / v / gate (rows
    // H*hd / KV*hd / KV*hd / H*hd, D columns), attn_output (D, H*hd)
    QuantizedTensor q, k, v, gate, o;
    // attn_rel (H*d_rel, D), attn_sink_proj (H, D): BF16 (or F32) rows in the mapping
    QuantizedTensor rel, sink_proj;
    // global layers: attn_{k,v}_conv_proj (KV*conv_k, D), BF16 / F32 rows in the mapping
    QuantizedTensor k_conv_proj, v_conv_proj;
    // the experts (in the mapping): ffn_gate_up_exps (2*exp_ffn rows x dim columns per expert, n_experts
    // experts), ffn_down_exps (dim x exp_ffn per expert); expert e: ink_expert_rows
    QuantizedTensor gate_up, down;
    InkW router;                                     // ffn_gate_inp (n_experts, dim)
    InkW ctrl_down[4], ctrl_forget[4], ctrl_gain[4]; // loop layers: the q / k / v / ffn controllers
    const float *attn_norm;                          // (dim): sliding layers (copied; NULL: global)
    const float *q_inp_norm, *k_inp_norm, *v_inp_norm; // (dim) each: global layers
    const float *k_conv, *v_conv;                    // (KV*hd, conv_k): the static taps, tap conv_k-1 = current
    const float *post_conv, *ffn_post_conv;          // (dim, conv_k)
    const float *q_clip, *rel_clip;                  // (H, hd), (H, d_rel): the L2 clip bounds per head
    const float *rel_bias;                           // (ext_l, d_rel): distance d's vector (d < ext_l = window / rel_ext)
    const float *attn_res_query, *ffn_res_query;     // (dim) / global (3, dim); attn: NULL at layer 0
    const float *ffn_norm;                           // (dim)
    const float *msg_query;                          // (4, dim): loop layers, rows q, k, v, ffn
    const float *exp_probs_b;                        // (n_experts): the router's selection bias
} InkLayer;

typedef struct InkModel {
    int n_experts, n_used, exp_ffn;   // expert_count, expert_used_count, expert_feed_forward_length
    int window, conv_k, blk_size;     // attention.sliding_window, shortconv.l_cache, attn_res.block_size
    int d_rel, rel_ext;               // attention.relative_length, relative_extent (global; sliding: window)
    int loop_start, loop_end, loop_passes, gate_rank; // loop.start / end / count, loop.gate_rank
    int vocab_unpadded;               // vocab_size_unpadded: the logits past it are dropped
    int log_floor;                    // attention.log_scale_floor (tau's position floor)
    float log_alpha;                  // attention.log_scale_alpha
    float qk_clip, rel_clip;          // attention.qk_clip, relative_clip (the L2 clip bounds)
    float situ_beta, situ_lin_beta;   // activation.situ_beta / situ_linear_beta (the expert activation)
    float route_scale;                // expert_weights_scale
    float softcap;                    // final_logit_softcapping
    uint8_t *sliding;                 // [n_layers]: 1 = sliding-window layer, 0 = global
    InkLayer *layer;                  // [n_layers]
    QuantizedTensor embd, head;       // token_embd.weight (BF16 / F32, a lookup), output.weight (mapping)
    const float *tok_norm, *out_norm, *out_res_query; // token_embd_norm, output_norm, output_res_query (copied)
    uint8_t *buf;                     // one allocation: the copied F32 tensors and the InkW rows
    size_t buf_bytes;
    // per-token bytes of the mapped weights (the memory estimate): the attention matrices and BF16 rows
    // of all layers, all experts, the classifier
    size_t read_mapped, read_experts, read_head;
} InkModel;

// bytes of one row of k values of this (file) type. Q8_0's blocks are 32 values x 34 bytes (Q8_0_BLOCK), the
// K-quants and the i-quants' super-blocks QK_K / IQ4_NL and Q2_0's 64 values (lq_unit); F16 would be 2 bytes per
// value (the loader takes no F16 tensors; Q2_K and Q3_K .. Q6_K: kq_block_bytes)
static inline size_t ink_row_bytes(int type, int k) {
    return type == GGML_F32 ? (size_t)k * sizeof(float)
         : type == GGML_BF16 ? (size_t)k * sizeof(uint16_t)
         : type == GGML_Q8_0 ? (size_t)(k / 32) * Q8_0_BLOCK
         : (size_t)(k / lq_unit(type)) * lq_block_bytes(type);
}

// expert e's rows of a 3-D expert tensor (rpe rows per expert, k columns): the file mapping's bytes
static inline const uint8_t *ink_expert_rows(const QuantizedTensor *t, int rpe, int k, int e) {
    return t->b + (size_t)e * rpe * ink_row_bytes(t->type, k);
}

#endif // GWENEDEG_INKLING_MODEL_H
