#!/usr/bin/env python3
"""Three tiny one-layer Qwen3 GGUFs exercising the native Q4_0 / Q4_1 / F16 model paths.
Only metadata/tokenizer come from Qwen3-0.6B-Q4_K_M.gguf; deterministic random matrices are quantized here.
Usage: tests/make_synth_q4f16.py [--src MODEL] [--out build/q4f16-models]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ggufmini as G  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "models", "Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q4_K_M.gguf")
OUT = os.path.join(ROOT, "build", "q4f16-models")
DIM, HEADS, KV_HEADS, HD, FFN = 64, 2, 1, 64, 128
TYPES = [(2, "q4_0"), (3, "q4_1"), (1, "f16")]


def quant(rows, typ):
    rows = np.asarray(rows, dtype=np.float32)
    if typ == 1:
        return np.ascontiguousarray(rows.astype("<f2")).tobytes()
    x = rows.reshape(-1, 32)
    if typ == 2:  # Q4_0: signed nibbles around 8, fp16 scale
        d = np.max(np.abs(x), axis=1) / 7.0
        d = np.where(d > 0, d, 1.0).astype(np.float32)
        q = np.clip(np.rint(x / d[:, None]) + 8, 0, 15).astype(np.uint8)
        m = np.zeros_like(d)
        bsz = 18
    else:  # Q4_1: unsigned nibbles, fp16 scale + min
        m = np.min(x, axis=1).astype(np.float32)
        d = (np.max(x, axis=1) - m) / 15.0
        d = np.where(d > 0, d, 1.0).astype(np.float32)
        q = np.clip(np.rint((x - m[:, None]) / d[:, None]), 0, 15).astype(np.uint8)
        bsz = 20
    # dequantization uses the rounded fp16 header, so quantization only needs to be deterministic, not optimal
    d16 = d.astype("<f2")
    m16 = m.astype("<f2")
    qs = q[:, :16] | (q[:, 16:] << 4)
    out = np.zeros((len(x), bsz), dtype=np.uint8)
    out[:, 0:2] = d16.view(np.uint8).reshape(-1, 2)
    if typ == 3:
        out[:, 2:4] = m16.view(np.uint8).reshape(-1, 2)
        out[:, 4:] = qs
    else:
        out[:, 2:] = qs
    return out.tobytes()


def metadata(f, name):
    over = {
        "general.name": (G.GV_STR, "gwenedeg-tiny-" + name),
        "qwen3.block_count": (G.GV_U32, 1),
        "qwen3.context_length": (G.GV_U32, 4096),
        "qwen3.embedding_length": (G.GV_U32, DIM),
        "qwen3.feed_forward_length": (G.GV_U32, FFN),
        "qwen3.attention.head_count": (G.GV_U32, HEADS),
        "qwen3.attention.head_count_kv": (G.GV_U32, KV_HEADS),
        "qwen3.attention.key_length": (G.GV_U32, HD),
        "qwen3.attention.value_length": (G.GV_U32, HD),
    }
    out, seen = [], set()
    for key, raw in f.kv_raw:
        if key in over:
            out.append((key, G.raw_kv(*over[key])))
            seen.add(key)
        else:
            out.append((key, raw))
    for key, (typ, val) in over.items():
        if key not in seen:
            out.append((key, G.raw_kv(typ, val)))
    return out


def build(f, path, typ, name):
    rng = np.random.default_rng(100 + typ)
    V = f.tensors["token_embd.weight"][0][1]
    mat = lambda r, c: quant(rng.normal(0, 0.08, (r, c)).astype(np.float32), typ)
    norm = lambda n: np.ones(n, dtype="<f4").tobytes()
    tensors = [("token_embd.weight", (DIM, V), typ, mat(V, DIM))]
    qd, kvd = HEADS * HD, KV_HEADS * HD
    for role, d, k in (("attn_q", qd, DIM), ("attn_k", kvd, DIM), ("attn_v", kvd, DIM),
                       ("attn_output", DIM, qd), ("ffn_gate", FFN, DIM), ("ffn_up", FFN, DIM),
                       ("ffn_down", DIM, FFN)):
        tensors.append((f"blk.0.{role}.weight", (k, d), typ, mat(d, k)))
    for role, n in (("attn_norm", DIM), ("ffn_norm", DIM), ("attn_q_norm", HD), ("attn_k_norm", HD)):
        tensors.append((f"blk.0.{role}.weight", (n,), G.F32, norm(n)))
    tensors.append(("output_norm.weight", (DIM,), G.F32, norm(DIM)))
    G.write_gguf(path, metadata(f, name), tensors)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    if not os.path.exists(a.src):
        print(f"missing {a.src}", file=sys.stderr)
        return 2
    os.makedirs(a.out, exist_ok=True)
    f = G.GgufFile(a.src)
    for typ, name in TYPES:
        path = os.path.join(a.out, "tiny-" + name + ".gguf")
        if not os.path.exists(path):
            build(f, path, typ, name)
    print(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
