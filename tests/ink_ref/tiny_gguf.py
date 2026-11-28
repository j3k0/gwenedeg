"""Write tiny-out/tiny.safetensors (HF names) as a GGUF the way llama.cpp's conversion/inkling2.py would
(names, transposes, flips, merges, forced-F32 tensors), arch inkling2_loop, the real file's KV set (types copied from its header).
usage: venv/bin/python -I tiny_gguf.py TINYDIR OUT.gguf [f32|bf16|q8_0]
  f32  : every tensor F32 (exact vs ref.npz)       bf16 : the matrices BF16 (like --outtype bf16)
  q8_0 : the big matrices Q8_0; the tensors BF16 in the real file stay BF16 (embedding, attn_rel, attn_sink_proj, conv_proj); router F32.
The converter's rules, as in the real file's header: 1-D -> F32; *_conv.weight, *_clip.weight, *_res_query.weight, attn_rel_bias,
loop_msg_query, loop_*_ctrl_* -> F32; ffn_gate_inp F32 (real file)."""
import base64, json, os, struct, sys
import numpy as np
from safetensors.numpy import load_file
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # tests/ggufmini.py
import ggufmini as gm
HERE = os.path.dirname(os.path.abspath(__file__))

tdir, out = sys.argv[1], sys.argv[2]
mode = sys.argv[3] if len(sys.argv) > 3 else "f32"
W = load_file(f"{tdir}/tiny.safetensors")
C = json.load(open(f"{tdir}/config.json"))
L = C["num_hidden_layers"]; LS, LE = C["loop_layer_index_start"], C["loop_layer_index_end"]
glob = [t == "hybrid" for t in C["layer_types"]]

# ---------- tensors ----------
T = []   # (name, array in numpy (row-major) shape = reversed ggml ne, force_f32?, big?, bf16_in_real?)
def add(name, a, f32=False, bf16real=False):
    T.append((name, np.ascontiguousarray(a, dtype=np.float32), f32, bf16real))
g = W.__getitem__
add("token_embd.weight", g("model.embed_tokens.weight"), bf16real=True)
add("token_embd_norm.weight", g("model.embed_tokens.embed_norm.weight"), f32=True)
V, VU = C["vocab_size"], C["unpadded_vocab_size"]
pad = np.zeros((V, C["hidden_size"]), np.float32); pad[:VU] = g("lm_head.weight")        # the real file keeps the padded rows
add("output.weight", pad)
add("output_norm.weight", g("model.norm.weight"), f32=True)
add("output_res_query.weight", g("model.final_input.query"), f32=True)
for l in range(L):
    p, b = f"model.layers.{l}.", f"blk.{l}."
    a = p + "self_attn."
    add(b + "attn_q.weight", g(a + "q_proj.linear.weight")); add(b + "attn_k.weight", g(a + "k_proj.linear.weight"))
    add(b + "attn_v.weight", g(a + "v_proj.linear.weight"))
    add(b + "attn_gate.weight", g(a + "o_proj.gate_proj.weight")); add(b + "attn_output.weight", g(a + "o_proj.linear.weight"))
    add(b + "attn_q_clip.weight", g(a + "q_proj.norm.scale"), f32=True)                  # (H, hd) as is -> ne [hd, H]
    add(b + "attn_sink_proj.weight", g(a + "sink_proj.weight"), bf16real=True)
    add(b + "attn_rel.weight", g(a + "relative_position_bias.linear.weight"), bf16real=True)
    add(b + "attn_rel_bias.weight", g(a + "relative_position_bias.proj").T, f32=True)    # .T -> [ext, d_rel] -> ne [d_rel, ext]
    add(b + "attn_rel_clip.weight", g(a + "relative_position_bias.norm.scale"), f32=True)
    for k in "kv":
        if glob[l]:    # static_weight [4, C]: flip(0).T -> [C, 4], tap 3 = the current token; the dynamic taps projection as is
            add(b + f"attn_{k}_conv.weight", g(a + f"{k}_proj.sconv.static_weight")[::-1].T, f32=True)
            add(b + f"attn_{k}_conv_proj.weight", g(a + f"{k}_proj.sconv.weight_proj.weight"), bf16real=True)
        else:          # conv1d.weight [C, 1, 4] squeezed -> [C, 4], tap 3 = the current token
            add(b + f"attn_{k}_conv.weight", g(a + f"{k}_proj.sconv.conv1d.weight")[:, 0, :], f32=True)
    if glob[l]:
        for k in "qkv": add(b + f"attn_{k}_inp_norm.weight", g(p + f"{k}_input_layernorm.weight"), f32=True)
    else: add(b + "attn_norm.weight", g(p + "input_layernorm.weight"), f32=True)
    if l > 0:
        q = g(p + "attention_input.query")
        add(b + "attn_res_query.weight", q, f32=True)                                    # [D] or [3, D]
    add(b + "ffn_res_query.weight", g(p + "mlp_input.query"), f32=True)
    add(b + "attn_post_conv.weight", g(p + "post_attention_convolution.conv1d.weight")[:, 0, :], f32=True)
    add(b + "ffn_post_conv.weight", g(p + "post_mlp_convolution.conv1d.weight")[:, 0, :], f32=True)
    add(b + "ffn_norm.weight", g(p + "post_attention_layernorm.weight"), f32=True)
    add(b + "ffn_gate_inp.weight", g(p + "mlp.gate.weight"), f32=True)
    add(b + "exp_probs_b.bias", g(p + "mlp.gate.e_score_correction_bias"), f32=True)
    gu = g(p + "mlp.experts.gate_up_proj")      # [E, 2I, D]: HF layout = [gate | up] halves (= the converter's de-interleaved original)
    add(b + "ffn_gate_up_exps.weight", gu); add(b + "ffn_down_exps.weight", g(p + "mlp.experts.down_proj"))
    if LS <= l < LE:
        for hf, nm in (("q", "q"), ("k", "k"), ("v", "v"), ("mlp", "ffn")):
            m = p + f"{hf}_message_gate."
            add(b + f"loop_{nm}_ctrl_down.weight", g(m + "down_proj.weight"), f32=True)
            add(b + f"loop_{nm}_ctrl_forget.weight", g(m + "forget_gate_proj.weight"), f32=True)
            add(b + f"loop_{nm}_ctrl_gain.weight", g(m + "message_gate_proj.weight"), f32=True)
        add(b + "loop_msg_query.weight", g("model.message_input.query")[l - LS], f32=True)  # rows q, k, v, ffn (llama.cpp's stacking)

def encode(arr, typ):
    r = arr.reshape(-1, arr.shape[-1])
    if typ == gm.F32: return r.astype("<f4").tobytes()
    if typ == gm.BF16:                      # round to nearest even
        u = r.astype("<f4").view("<u4"); u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2"); return u.tobytes()
    if typ == gm.Q8_0:
        blk = r.reshape(-1, 32); d = np.abs(blk).max(1) / 127.0
        dd = d.astype(np.float16); dq = dd.astype(np.float32)
        q = np.where(dq[:, None] > 0, np.rint(blk / np.where(dq[:, None] > 0, dq[:, None], 1)), 0).clip(-127, 127).astype(np.int8)
        return np.concatenate([dd.view(np.uint8).reshape(-1, 2), q.view(np.uint8)], 1).tobytes()

tensors = []
for name, a, f32, bf16real in T:
    one_d = a.ndim == 1
    if f32 or one_d: typ = gm.F32
    elif mode == "f32": typ = gm.F32
    elif mode == "bf16": typ = gm.BF16
    else: typ = gm.BF16 if bf16real else gm.Q8_0
    if typ == gm.Q8_0 and a.shape[-1] % 32: typ = gm.F32
    ne = tuple(reversed(a.shape))
    tensors.append((name, ne, typ, encode(a, typ)))

# ---------- KV: the real file's keys and types, tiny values ----------
# real_kv.json: every KV entry of the real file's header (key, gguf type, element type, base64 of the raw value part
# incl. the type field), extracted from its first 32 MiB; raw is null for the entries this writer skips or replaces.
SC = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
real = []   # (key, type, elemtype or None, raw bytes of the value part incl. type, or None)
for e in json.load(open(os.path.join(HERE, "real_kv.json"))):
    real.append((e["key"], e["type"], e["elemtype"], None if e["raw"] is None else base64.b64decode(e["raw"])))

P = "inkling2_loop."
nh = [C["swa_num_attention_heads"] if t == "hybrid_sliding" else C["num_attention_heads"] for t in C["layer_types"]]
nkvh = [C["swa_num_key_value_heads"] if t == "hybrid_sliding" else C["num_key_value_heads"] for t in C["layer_types"]]
val = {
 "general.name": "tiny random inkling2_loop", "general.size_label": "tiny", "general.basename": "tiny-inkling2-loop",
 "general.file_type": {"f32": 0, "bf16": 32, "q8_0": 7}[mode],
 P + "block_count": L, P + "context_length": C["max_position_embeddings"], P + "embedding_length": C["hidden_size"],
 P + "feed_forward_length": C["moe_intermediate_size"], P + "attention.head_count": nh, P + "attention.head_count_kv": nkvh,
 P + "attention.layer_norm_rms_epsilon": C["rms_norm_eps"], P + "expert_count": C["n_routed_experts"],
 P + "expert_used_count": C["num_experts_per_tok"], P + "attention.key_length": C["head_dim"], P + "attention.value_length": C["head_dim"],
 P + "vocab_size": V, P + "vocab_size_unpadded": VU, P + "expert_feed_forward_length": C["moe_intermediate_size"],
 P + "attention.key_length_swa": C["swa_head_dim"], P + "attention.value_length_swa": C["swa_head_dim"], P + "rope.dimension_count": 0,
 P + "attention.sliding_window": C["sliding_window_size"], P + "attention.sliding_window_pattern": [t == "hybrid_sliding" for t in C["layer_types"]],
 P + "shortconv.l_cache": C["conv_kernel_size"], P + "expert_weights_scale": C["route_scale"],
 P + "activation.situ_beta": C["mlp_gate_softcap"], P + "activation.situ_linear_beta": C["mlp_up_softcap"],
 P + "attn_res.block_size": C["n_layers_per_attn_res_block"], P + "final_logit_softcapping": C["final_logit_softcapping"],
 P + "attention.relative_length": C["d_rel"], P + "attention.relative_extent": C["rel_extent"],
 P + "attention.qk_clip": C["qk_l2_clip_threshold"], P + "attention.relative_clip": C["rel_l2_clip_threshold"],
 P + "attention.log_scale_floor": C["log_scaling_n_floor"], P + "attention.log_scale_alpha": C["log_scaling_alpha"],
 P + "loop.start": LS, P + "loop.end": LE, P + "loop.count": C["loop_num_passes"], P + "loop.gate_rank": C["loop_gate_rank"],
 P + "loop.varying": False,
 "tokenizer.ggml.tokens": [f"t{i}".encode() for i in range(VU)], "tokenizer.ggml.token_type": [3 if i == VU - 1 else 1 for i in range(VU)],
 "tokenizer.ggml.eos_token_id": C["eos_token_id"], "tokenizer.ggml.eot_token_id": C["eos_token_id"], "tokenizer.ggml.padding_token_id": VU - 2,
}
skip = {"tokenizer.ggml.merges", "tokenizer.chat_template", "tokenizer.ggml.clean_spaces"} | {k for k, *_ in real if k.startswith(("quantize.", "general.sampling."))}
def enc(t, et, v):
    if t == 8: s = v.encode() if isinstance(v, str) else v; return struct.pack("<IQ", 8, len(s)) + s
    if t == 9:
        if et == 8:
            return struct.pack("<IIQ", 9, 8, len(v)) + b"".join(struct.pack("<Q", len(s)) + s for s in v)
        return struct.pack("<IIQ", 9, et, len(v)) + b"".join(struct.pack(SC[et], x) for x in v)
    return struct.pack("<I", t) + struct.pack(SC[t], v)
kvs, used = [], set()
for k, t, et, raw in real:
    if k in skip: continue
    if k in val: kvs.append((k, enc(t, et, val[k]))); used.add(k)
    else:
        assert raw is not None, f"real_kv.json has no raw value for {k}"
        if k.startswith(("general.",)): kvs.append((k, raw))
        elif k in ("tokenizer.ggml.model", "tokenizer.ggml.pre", "tokenizer.ggml.add_bos_token", "tokenizer.ggml.add_eos_token"): kvs.append((k, raw))
        elif k.startswith("tokenizer."): print("tokenizer key left out:", k)
        else: raise SystemExit(f"real key without a tiny value: {k}")
assert used == set(val), set(val) - used
gm.write_gguf(out, kvs, tensors)
print(f"{out}: {len(tensors)} tensors, {len(kvs)} kv, mode {mode}")
