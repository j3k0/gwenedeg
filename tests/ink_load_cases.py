#!/usr/bin/env python3
"""Generate inkling2_loop loader fixtures from report-np.md's tiny F32 GGUF.
usage: python3 -I tests/ink_load_cases.py TINY_DIR OUT_DIR
OUT_DIR must be empty. Uses only ggufmini/numpy; the source fixtures are never modified."""
import os
import struct
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(__file__))
import ggufmini as G
import numpy as np

src_dir, out = sys.argv[1:3]
if os.listdir(out):
    raise SystemExit("OUT_DIR must be empty")
g = G.GgufFile(os.path.join(src_dir, "tiny.gguf"))


def write(name, transform):
    tensors = []
    for n in g.order:
        ne, typ, off = g.tensors[n]
        item = transform(n, list(ne), typ, g.tensor_bytes(n).tobytes())
        if item is not None:
            tensors.append(item)
    G.write_gguf(os.path.join(out, name + ".gguf"), g.kv_raw, tensors)


def identity(n, ne, typ, data):
    return n, ne, typ, data


def bf16_exact(data):
    f = np.frombuffer(data, dtype="<f4")
    u = f.view(np.uint32)
    # round to nearest-even bf16, then widen: every stored F32 value is exactly representable
    bf = ((u + np.uint32(0x7FFF) + ((u >> 16) & 1)) >> 16).astype(np.uint32)
    return (bf << 16).view(np.float32).tobytes()


def is_router(n):
    return n.endswith("ffn_gate_inp.weight") or ".loop_" in n and "_ctrl_" in n


write("exact", lambda n, ne, typ, data: (n, ne, typ, bf16_exact(data) if is_router(n) else data))


def mixed(n, ne, typ, data):
    if is_router(n):
        data = bf16_exact(data)
    if n == "blk.2.loop_q_ctrl_gain.weight":
        a = np.frombuffer(data, dtype="<f4").copy()
        a[0] = np.float32(1.0000001)
        data = a.tobytes()
    return n, ne, typ, data


write("mixed", mixed)
write("missing", lambda n, ne, typ, data: None if n == "blk.2.attn_q.weight" else (n, ne, typ, data))
write("shape", lambda n, ne, typ, data: (n, [127, 128] if n == "blk.0.attn_q.weight" else ne, typ, data))
write("expert_shape", lambda n, ne, typ, data: (n, [128, 127, 16] if n == "blk.0.ffn_gate_up_exps.weight" else ne, typ, data))


def wrong_type(n, ne, typ, data):
    if n == "blk.0.attn_norm.weight":
        f = np.frombuffer(data, dtype="<f4")
        return n, ne, G.BF16, (f.view(np.uint32) >> 16).astype(np.uint16).tobytes()
    return n, ne, typ, data


write("type", wrong_type)


def extra(n, ne, typ, data):
    return n, ne, typ, data


tensors = [(n, list(g.tensors[n][0]), g.tensors[n][1], g.tensor_bytes(n).tobytes()) for n in g.order]
tensors.append(("ink_extra.weight", [1], G.F32, struct.pack("<f", 1.0)))
G.write_gguf(os.path.join(out, "extra.gguf"), g.kv_raw, tensors)


def nan_norm(n, ne, typ, data):
    if n == "blk.0.attn_norm.weight":
        a = bytearray(data)
        a[:4] = struct.pack("<I", 0x7FC00000)
        data = bytes(a)
    return n, ne, typ, data


write("nan", nan_norm)

# Review finding 1: the generic Qwen loader must reject 32/64-value-block embedding rows before
# forward.c's 256-value-block lookup can read them. Loading reaches token_embd before other matrices.
for typ, name in [(G.IQ4_NL, "qwen_iq4_embd"), (G.Q2_0, "qwen_q20_embd")]:
    kvs = [("general.architecture", G.raw_kv(G.GV_STR, "qwen3"))]
    for k, v in [("block_count", 1), ("embedding_length", 64), ("feed_forward_length", 64),
                 ("attention.head_count", 1), ("attention.head_count_kv", 1), ("context_length", 128)]:
        kvs.append(("qwen3." + k, G.raw_kv(G.GV_U32, v)))
    kvs.append(("qwen3.rope.freq_base", G.raw_kv(G.GV_F32, 1e6)))
    kvs.append(("qwen3.attention.layer_norm_rms_epsilon", G.raw_kv(G.GV_F32, 1e-6)))
    G.write_gguf(os.path.join(out, name + ".gguf"), kvs, [("token_embd.weight", [64, 16], typ, bytes(16 * 2 * 18))])

print("ink_load_cases: fixtures in", out)
