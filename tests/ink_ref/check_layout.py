"""Compare the real GGUF's tensors with the ORIGINAL checkpoint pieces fetched into dl-orig (fetch_orig.py): decides the layout assumptions.
usage: python3 -I check_layout.py REAL.gguf DL_ORIG_DIR"""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "2"
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # tests/ggufmini.py
import numpy as np, ggufmini as gm
path, D = sys.argv[1], sys.argv[2]
F = gm.GgufFile(path); fd = os.open(path, os.O_RDONLY)
def rows(name, r0=0, n=None):
    ne, typ, off = F.tensors[name]; nr = int(np.prod(ne[1:])) if len(ne) > 1 else 1
    n = nr - r0 if n is None else n; rb = gm.row_bytes(typ, ne[0])
    b = np.frombuffer(os.pread(fd, n * rb, F.data_off + off + r0 * rb), np.uint8).reshape(n, rb)
    return gm.dequant(typ, b, n, ne[0])
def orig(key, dt, shape):
    a = np.fromfile(f"{D}/{key}.bin", dtype=np.uint8)
    if dt == "bf16": a = (a.view("<u2").astype(np.uint32) << 16).view(np.float32)
    else: a = a.view("<f4")
    return a.reshape(shape)
L = "model.llm.layers."
def cmp(label, g, o):
    ok = g.shape == o.shape and np.array_equal(g, o)
    print(f"{'OK  ' if ok else 'DIFF'} {label}: gguf {g.shape} vs orig {o.shape}" + ("" if ok else f" max|d| {np.abs(g.reshape(-1)[:o.size]-o.reshape(-1)[:g.size]).max() if g.size==o.size else 'shape'}"))
    return ok
q = orig("model.llm.middle_cycle_cross_pass_queries", "f32", (24, 2304)); kvq = orig("model.llm.middle_cycle_cross_pass_kv_queries", "f32", (24, 2304))
allok = True
for i in range(12):
    g = rows(f"blk.{6+i}.loop_msg_query.weight")
    exp = np.stack([q[2*i], kvq[2*i], kvq[2*i+1], q[2*i+1]])          # q, k, v, ffn (llama.cpp converter == HF merge)
    allok &= np.array_equal(g, exp)
print(("OK  " if allok else "DIFF"), "loop_msg_query blk 6..17 rows = [q[2i], kv[2i], kv[2i+1], q[2i+1]] (q,k,v,ffn)")
cmp("blk.0.attn_post_conv  == attn_sconv.weight[:,0,:] (tap 3 = current, no flip)", rows("blk.0.attn_post_conv.weight"), orig("model.llm.layers.0.attn_sconv.weight", "bf16", (2304, 1, 4))[:, 0, :])
cmp("blk.5.attn_post_conv", rows("blk.5.attn_post_conv.weight"), orig(L + "5.attn_sconv.weight", "bf16", (2304, 1, 4))[:, 0, :])
cmp("blk.11.ffn_post_conv == mlp_sconv", rows("blk.11.ffn_post_conv.weight"), orig(L + "11.mlp_sconv.weight", "bf16", (2304, 1, 4))[:, 0, :])
cmp("blk.6.attn_k_conv == k_sconv.weight[:,0,:]", rows("blk.6.attn_k_conv.weight"), orig(L + "6.attn.k_sconv.weight", "bf16", (1024, 1, 4))[:, 0, :])
sw = orig(L + "5.attn.k_sconv.static_w", "bf16", (4, 1024)); sv = orig(L + "5.attn.v_sconv.static_w", "bf16", (4, 1024))
cmp("blk.5.attn_k_conv == static_w.flip(0).T (global layer: tap 3 = current = static_w[0])", rows("blk.5.attn_k_conv.weight"), np.ascontiguousarray(sw[::-1].T))
cmp("blk.5.attn_v_conv == static_w.flip(0).T", rows("blk.5.attn_v_conv.weight"), np.ascontiguousarray(sv[::-1].T))
g = rows("blk.5.attn_k_conv.weight")
print("mean|tap| per index, blk.5 k_conv (global):", np.abs(g).mean(0).round(4), "| blk.6 k_conv:", np.abs(rows("blk.6.attn_k_conv.weight")).mean(0).round(4),
      "| blk.0 post_conv:", np.abs(rows("blk.0.attn_post_conv.weight")).mean(0).round(4))
cmp("blk.5.attn_k_conv_proj == weight_proj (rows head*4+lag, lag 0 current)", rows("blk.5.attn_k_conv_proj.weight"), orig(L + "5.attn.k_sconv.weight_proj", "bf16", (32, 2304)))
cmp("blk.9.exp_probs_b", rows("blk.9.exp_probs_b.bias")[0], orig(L + "9.mlp.gate.bias", "f32", (128,)))
cmp("blk.7.attn_q_clip == q_l2_clip.scale (24,128)", rows("blk.7.attn_q_clip.weight"), orig(L + "7.attn.q_l2_clip.scale", "bf16", (24, 128)))
cmp("blk.5.attn_res_query == attn_queries.4 [3,2304] (attn_queries.i feeds layer i+1)", rows("blk.5.attn_res_query.weight"), orig("model.llm.attn_res.attn_queries.4", "f32", (3, 2304)))
cmp("output_res_query", rows("output_res_query.weight")[0], orig("model.llm.attn_res.output_query", "f32", (2304,)))
cmp("blk.9.ffn_gate_inp == mlp.gate.weight [128,2304]", rows("blk.9.ffn_gate_inp.weight"), orig(L + "9.mlp.gate.weight", "bf16", (128, 2304)))
for nm, hf in (("q", "attn"), ("k", "k"), ("v", "v"), ("ffn", "mlp")):
    cmp(f"blk.7.loop_{nm}_ctrl_down == controllers.{hf}.down_weight [64,4608]", rows(f"blk.7.loop_{nm}_ctrl_down.weight"), orig(L + f"7.controllers.{hf}.down_weight", "bf16", (64, 4608)))
    cmp(f"blk.7.loop_{nm}_ctrl_forget == controllers.{hf}.forget_weight [2304,64]", rows(f"blk.7.loop_{nm}_ctrl_forget.weight"), orig(L + f"7.controllers.{hf}.forget_weight", "bf16", (2304, 64)))
    cmp(f"blk.7.loop_{nm}_ctrl_gain == controllers.{hf}.gain_weight", rows(f"blk.7.loop_{nm}_ctrl_gain.weight"), orig(L + f"7.controllers.{hf}.gain_weight", "bf16", (2304, 64)))
# A2: row order of ffn_gate_up_exps: expert 5 of layer 9 (IQ3_S in the GGUF, NVFP4 in the original)
E4 = np.arange(256, dtype=np.uint8); ex = ((E4 & 0x7F) >> 3).astype(np.int32); mt = (E4 & 7).astype(np.float32)
e4 = np.where(ex == 0, np.ldexp(mt, -9), np.ldexp(1 + mt / 8, ex - 7)); e4 = np.where(E4 & 0x80, -e4, e4).astype(np.float32)
E2 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
pk = np.fromfile(f"{D}/L9_w13_e5.bin", np.uint8).reshape(2304, 1152); sc = np.fromfile(f"{D}/L9_w13_scale_e5.bin", np.uint8).reshape(2304, 144)
v = np.empty((2304, 2304), np.float32); v[:, 0::2] = E2[pk & 15]; v[:, 1::2] = E2[pk >> 4]
v = (v.reshape(2304, -1, 16) * e4[sc][:, :, None]).reshape(2304, 2304)       # (the per-expert global factor does not change correlations)
print("blk.9 gate_up type", gm.TYPE_NAME[F.tensors["blk.9.ffn_gate_up_exps.weight"][1]])
G = rows("blk.9.ffn_gate_up_exps.weight", 5 * 2304, 2304)
Gn = G / np.linalg.norm(G, axis=1, keepdims=True); Vn = v / np.linalg.norm(v, axis=1, keepdims=True)
C = Gn @ Vn.T; am = C.argmax(1); best = C.max(1)
r = np.arange(2304)
interleave = np.where(r < 1152, 2 * r, 2 * (r - 1152) + 1)      # converter: GGUF row r = original row 2r (gate) / 2(r-1152)+1 (up)
print(f"A2: GGUF rows -> best-correlated original rows: min corr {best.min():.3f} mean {best.mean():.3f}")
print(f"    fraction with argmax == converter's expectation (gate rows 0..1151 = original even rows, up rows = odd): {(am == interleave).mean():.4f}")
print(f"    fraction with argmax == same index (no de-interleave): {(am == r).mean():.4f}")
print(f"    fraction with argmax == swapped (gate<->up of the expectation): {(am == (interleave ^ 1)).mean():.4f}")
