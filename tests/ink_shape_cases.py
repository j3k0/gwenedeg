#!/usr/bin/env python3
"""Synthetic inkling2_loop configs for the shape-dependent scratch of the Inkling pass (FOV-3139 findings 2 and 3),
built from the tiny F32 fixture's metadata with numpy only (no torch, no HF):

  manyprj     dim 32 and 256 heads of 32: nh * hd = 8192 >> dim, and the projection phase has 594 32-row blocks --
              more than the fixed 400-entry task list the forward used to fill (a stack overflow on the worker thread
              before the list was removed: the blocks are indexed from the count now)
  manyblocks  dim 32, 32 layers, one attention-residual block per layer, every layer sliding: nblk + 1 = 34 mix states
              against the cap-sized score scratch (a heap overflow for -c 8, where cap + 16 = 24; the scratch is
              max(cap, maxb + 1) now)
  badffn      the loader-legal config dim 48 (48 % 16 == 0, but not a multiple of the op's group size 32): the MoE
              shape check must refuse it at load, not in the first pass
  badscale    a Q8_0 attn_q whose first block's fp16 scale is NaN: the load-time spot check must refuse it

usage: python3 -I tests/ink_shape_cases.py TINY.gguf OUT_DIR
       (writes manyprj.gguf, manyblocks.gguf, badffn.gguf, badscale.gguf)

The weights are random (fixed seed) and only need to be loadable and finite: the tests check the paths' bit identity,
not a reference. Each config is validated by the loader (every shape, the tensor table's exact count) when the engine
opens it.
"""
import os
import struct
import sys

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ggufmini as G

F32 = G.F32
GV_I32, GV_BOOL, GV_ARR = G.GV_I32, G.GV_BOOL, G.GV_ARR


def kv_int(key, v):
    return key, struct.pack("<I", G.GV_I32) + struct.pack("<i", v)


def kv_arr(key, typ, values, fmt):
    return key, (struct.pack("<I", GV_ARR) + struct.pack("<I", typ) + struct.pack("<Q", len(values)) +
                 b"".join(struct.pack(fmt, v) for v in values))


def weights(D, V, VU, L, nh, nkv, hd, drel, ext_win, ext_rel, sliding, loop, ffn, E, ck, R, rng):
    """the tensor list of an inkling2_loop file (model.c's ink_weights), in file order, random F32"""
    def rnd(shape, std):
        return rng.standard_normal(shape).astype("<f4").astype(np.float32).tobytes()

    out = []

    def add(name, ne, std):
        out.append((name, list(ne), F32, rnd(tuple(ne), std)))

    add("token_embd.weight", (D, V), 1.0)
    add("token_embd_norm.weight", (D,), 0.1)
    add("output.weight", (D, V), D ** -0.5)  # (the padded vocabulary; VU is the unpadded row count)
    add("output_norm.weight", (D,), 0.1)
    add("output_res_query.weight", (D,), 0.1)
    for l in range(L):
        p = "blk.%d." % l
        glob = not sliding[l]
        ext = ext_rel if glob else ext_win
        add(p + "attn_q.weight", (D, nh * hd), D ** -0.5)
        add(p + "attn_k.weight", (D, nkv * hd), D ** -0.5)
        add(p + "attn_v.weight", (D, nkv * hd), D ** -0.5)
        add(p + "attn_gate.weight", (D, nh * hd), D ** -0.5)
        add(p + "attn_output.weight", (nh * hd, D), (nh * hd) ** -0.5)
        add(p + "attn_q_clip.weight", (hd, nh), 0.3)
        add(p + "attn_sink_proj.weight", (D, nh), 0.1)
        add(p + "attn_rel.weight", (D, nh * drel), 0.5)
        add(p + "attn_rel_bias.weight", (drel, ext), 0.5)
        add(p + "attn_rel_clip.weight", (drel, nh), 0.3)
        add(p + "attn_k_conv.weight", (ck, nkv * hd), 0.5)
        add(p + "attn_v_conv.weight", (ck, nkv * hd), 0.5)
        if glob:
            add(p + "attn_k_conv_proj.weight", (D, nkv * ck), 0.1)
            add(p + "attn_v_conv_proj.weight", (D, nkv * ck), 0.1)
            add(p + "attn_q_inp_norm.weight", (D,), 0.1)
            add(p + "attn_k_inp_norm.weight", (D,), 0.1)
            add(p + "attn_v_inp_norm.weight", (D,), 0.1)
        else:
            add(p + "attn_norm.weight", (D,), 0.1)
        if l:
            if glob:
                add(p + "attn_res_query.weight", (D, 3), 0.1)
            else:
                add(p + "attn_res_query.weight", (D,), 0.1)
        add(p + "ffn_res_query.weight", (D,), 0.1)
        add(p + "attn_post_conv.weight", (ck, D), 0.5)
        add(p + "ffn_post_conv.weight", (ck, D), 0.5)
        add(p + "ffn_norm.weight", (D,), 0.1)
        add(p + "ffn_gate_inp.weight", (D, E), 1.5 * D ** -0.5)
        add(p + "exp_probs_b.bias", (E,), 0.3)
        add(p + "ffn_gate_up_exps.weight", (D, 2 * ffn, E), D ** -0.5)
        add(p + "ffn_down_exps.weight", (ffn, D, E), ffn ** -0.5)
        if loop[0] <= l < loop[1]:
            for q in ("q", "k", "v", "ffn"):
                add(p + "loop_" + q + "_ctrl_down.weight", (2 * D, R), R ** -0.5)
                add(p + "loop_" + q + "_ctrl_forget.weight", (R, D), 0.3 * D ** -0.5)
                add(p + "loop_" + q + "_ctrl_gain.weight", (R, D), 0.3 * D ** -0.5)
            add(p + "loop_msg_query.weight", (D, 4), 0.3 * D ** -0.5)
    return out


def q8_0_nan(row_f32):
    """Q8_0 blocks of a float32 row (d = max |x| / 127, fp16), the first block's scale NaN"""
    v, b = G.BLOCK[G.Q8_0]
    out = bytearray()
    for off in range(0, len(row_f32), v):
        x = np.asarray(row_f32[off:off + v], dtype=np.float32)
        d = np.float32(np.abs(x).max() / 127.0 if np.abs(x).max() > 0 else 1e-8)
        q = np.clip(np.round(x / d), -127, 127).astype(np.int8)
        if not out:
            out += struct.pack("<H", 0x7E00)  # (fp16 NaN: what a broken quantizer writes)
        else:
            out += np.float16(d).tobytes()
        out += q.tobytes()
    return bytes(out)


def build(src, out_path, name, cfg, seed, q8_nan=None):
    """the tiny file's metadata with cfg's overrides and freshly shaped random weights (q8_nan: that tensor as Q8_0
    with a NaN scale in its first block)"""
    g = G.GgufFile(src)
    D, V, VU = cfg["D"], cfg["V"], cfg["VU"]
    L, nh, nkv, hd = cfg["L"], cfg["nh"], cfg["nkv"], cfg["hd"]
    sliding = cfg["sliding"]
    loop = (2, 6)  # (the tiny model's loop: start 2, end 6, 3 passes, all multiples of block_size 1 / 2)
    repl = {k: (k2, v2) for k, (k2, v2) in {
        "inkling2_loop.block_count": kv_int("inkling2_loop.block_count", L),
        "inkling2_loop.embedding_length": kv_int("inkling2_loop.embedding_length", D),
        "inkling2_loop.attention.head_count": kv_arr("inkling2_loop.attention.head_count", GV_I32, [nh] * L, "<i"),
        "inkling2_loop.attention.head_count_kv": kv_arr("inkling2_loop.attention.head_count_kv", GV_I32, [nkv] * L, "<i"),
        "inkling2_loop.attention.sliding_window_pattern":
            kv_arr("inkling2_loop.attention.sliding_window_pattern", GV_BOOL, sliding, "<?>".replace(">", "")),
        "inkling2_loop.attn_res.block_size": kv_int("inkling2_loop.attn_res.block_size", cfg["blk"]),
        "inkling2_loop.loop.start": kv_int("inkling2_loop.loop.start", loop[0]),
        "inkling2_loop.loop.end": kv_int("inkling2_loop.loop.end", loop[1]),
        "inkling2_loop.expert_feed_forward_length": kv_int("inkling2_loop.expert_feed_forward_length", cfg["ffn"]),
        "inkling2_loop.feed_forward_length": kv_int("inkling2_loop.feed_forward_length", cfg["ffn"]),
        "general.name": ("general.name", struct.pack("<I", G.GV_STR) + struct.pack("<Q", len(name)) + name.encode()),
    }.items()}
    kvs = []
    seen = set()
    for key, raw in g.kv_raw:
        if key in repl:
            kvs.append(repl[key])
            seen.add(key)
        else:
            kvs.append((key, raw))
    missing = set(repl) - seen
    if missing:
        raise SystemExit("metadata keys not found in %s: %s" % (src, sorted(missing)))
    rng = np.random.default_rng(seed)
    tens = weights(D, V, VU, L, nh, nkv, hd, cfg["drel"], cfg["win"], cfg["rel"], sliding, loop, cfg["ffn"], cfg["E"],
                   cfg["ck"], cfg["R"], rng)
    if q8_nan:
        for i, (nm, ne, typ, data) in enumerate(tens):
            if nm != q8_nan:
                continue
            f = np.frombuffer(data, dtype="<f4").reshape(ne[1], ne[0])  # (rows, columns)
            rows = [q8_0_nan(f[r]) for r in range(f.shape[0])]
            tens[i] = (nm, ne, G.Q8_0, b"".join(rows))
    G.write_gguf(out_path, kvs, tens)
    return out_path


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    common = dict(V=512, VU=500, ffn=64, E=16, ck=4, R=16, drel=8, win=8, rel=12)
    # manyprj: 594 projection blocks (q 256, gate 256, rel 64, sink 8, k 4, v 4, 2 conv taps) against the 400-entry
    # task list the forward used to fill; nkv 4 keeps kv_mul (64) within ATT_NV_MAX
    many = build(src, os.path.join(out, "manyprj.gguf"), "manyprj", dict(common, D=32, L=8, nh=256, nkv=4, hd=32, blk=2,
                                                                       sliding=[True, False, True, True, True, False, True, False]), 1)
    # manyblocks: 34 mix states (32 layers, one block each) against a cap of 8
    blocks = build(src, os.path.join(out, "manyblocks.gguf"), "manyblocks",
                   dict(common, D=32, L=32, nh=4, nkv=2, hd=32, blk=1, sliding=[True] * 32), 2)
    # badffn: a dim the loader accepts (48 % 16 == 0) but the MoE's group size does not (48 % 32 != 0)
    ffn = build(src, os.path.join(out, "badffn.gguf"), "badffn",
                dict(common, D=48, L=8, nh=4, nkv=2, hd=32, blk=2,
                     sliding=[True, False, True, True, True, False, True, False]), 3)
    # badscale: every shape of the tiny model, attn_q quantized to Q8_0 with a NaN fp16 scale in its first block
    scale = build(src, os.path.join(out, "badscale.gguf"), "badscale",
                  dict(common, D=128, L=8, nh=4, nkv=2, hd=32, blk=2,
                       sliding=[True, False, True, True, True, False, True, False]), 4, q8_nan="blk.0.attn_q.weight")
    print("ink_shape_cases: %s, %s, %s, %s" % (many, blocks, ffn, scale))


if __name__ == "__main__":
    main()
