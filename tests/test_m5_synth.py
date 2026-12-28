#!/usr/bin/env python3
"""Synthetic end-to-end verification for Mistral 5 / NemoChonk (arch nemochonk):
  - 4-layer trunk covering all sublayer combinations: M-, M (no FFN), *E (MXFP4), ME (MXFP4)
  - 3-stream Wide Residual (wide_res)
  - Gated DeltaProduct (GDP, P=3 Householder steps, decay_min clamp)
  - NoPE Sparse MQA + DSA Lightning Indexer (both dense pos < topk and sparse pos >= topk)
  - Dense FFN & Latent Shortcut MoE with tanh-clamped ReLU^2 (limit 16) and native MXFP4 experts
  - Both router_bias_space = "logit" and "score"
  - Standalone --mtp draft GGUF speculative decoding (-D <mtp.gguf> -G 3)
  - tekken and tekken-num3 pre-tokenizers + Mistral 5 chat template (-m render)
  - Bit-exact determinism (-b 1 == -b 3 == -b 10, 1T == 4T) and --repack MXFP4 parity
"""
import json
import math
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ggufmini as gm

MXFP4 = 39
KVAL_MXFP4 = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.int8)


def raw_kv_arr_u32(vals):
    return struct.pack("<IIQ", gm.GV_ARR, gm.GV_U32, len(vals)) + struct.pack(f"<{len(vals)}I", *vals)


def raw_kv_arr_i32(vals):
    return struct.pack("<IIQ", gm.GV_ARR, gm.GV_I32, len(vals)) + struct.pack(f"<{len(vals)}i", *vals)


def e8m0_to_f32_half(e):
    e = np.asarray(e, dtype=np.uint32)
    bits = np.where(e < 2, np.uint32(0x00200000) << e, (e - np.uint32(1)) << np.uint32(23))
    return bits.view(np.float32)


def pack_mxfp4(mat):
    """Pack float32 matrix [..., cols] (cols % 32 == 0) into raw MXFP4 blocks and return (bytes, dequantized f32)."""
    orig_shape = mat.shape
    rows = mat.reshape(-1, orig_shape[-1])
    nrows, ncols = rows.shape
    assert ncols % 32 == 0
    nb = ncols // 32
    out = np.empty((nrows, nb, 17), dtype=np.uint8)
    dq = np.empty_like(rows, dtype=np.float32)
    kv = KVAL_MXFP4.astype(np.float32)
    for r in range(nrows):
        for g in range(nb):
            blk = rows[r, g * 32:(g + 1) * 32]
            amax = float(np.max(np.abs(blk)))
            if amax == 0.0:
                e = 127
            else:
                # max representable value is 12 * 2^(e-128) = 6 * 2^(e-127)
                exp = int(math.ceil(math.log2(amax / 6.0))) + 127
                e = max(2, min(250, exp))
            d = float(e8m0_to_f32_half(e))
            out[r, g, 0] = e
            q = np.empty(32, dtype=np.uint8)
            for j in range(32):
                idx = int(np.argmin(np.abs(kv * d - blk[j])))
                q[j] = idx
                dq[r, g * 32 + j] = kv[idx] * d
            out[r, g, 1:] = q[:16] | (q[16:] << 4)
    return out.tobytes(), dq.reshape(orig_shape)


def pack_f32(arr):
    a = np.ascontiguousarray(arr, dtype=np.float32)
    return a.tobytes(), a


def pack_bf16(arr):
    a = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = a.view(np.uint32)
    # round to nearest even -> bf16
    u16 = ((u32 + np.uint32(0x7fff) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
    dq = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return u16.tobytes(), dq


def gpt2_byte_to_unicode():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def build_tekken_vocab(vocab_size=320):
    """Control tokens 0..19, single bytes 20..275, merged tokens 276..vocab_size-1."""
    b2u = gpt2_byte_to_unicode()
    controls = [
        "<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]",
        "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[IMG]", "[SYSTEM_PROMPT]",
        "[/SYSTEM_PROMPT]", "[THINK]", "[/THINK]", "[ARGS]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]",
        "<SPECIAL_18>", "<SPECIAL_19>",
    ]
    tokens = []
    ttypes = []
    for c in controls:
        tokens.append(c.encode("utf-8"))
        ttypes.append(3)
    for b in range(256):
        tokens.append(b2u[b].encode("utf-8"))
        ttypes.append(1)
    # Add some merges (including multi-digit tokens so tekken-num3 vs tekken can be tested!)
    merges = []
    def add_merge(a_str, b_str):
        a_u = "".join(b2u[b] for b in a_str.encode("utf-8"))
        b_u = "".join(b2u[b] for b in b_str.encode("utf-8"))
        merges.append(f"{a_u} {b_u}".encode("utf-8"))
        tokens.append((a_u + b_u).encode("utf-8"))
        ttypes.append(1)

    for a, b in [
        ("2", "3"), ("23", "4"), ("5", "6"), ("56", "7"), ("1", "2"), ("12", "3"),
        ("h", "e"), ("he", "l"), ("hel", "l"), ("hell", "o"),
        ("w", "o"), ("wo", "r"), ("wor", "l"), ("worl", "d"),
        (" ", "w"), (" w", "o"), (" wo", "r"), (" wor", "l"), (" worl", "d"),
    ]:
        if len(tokens) < vocab_size:
            add_merge(a, b)
    while len(tokens) < vocab_size:
        idx = len(tokens)
        tokens.append(f"<PAD_{idx}>".encode("utf-8"))
        ttypes.append(5)
    return tokens, ttypes, merges


def make_synth_nemochonk(path, mtp_path=None, embed_mtp_path=None, seed=42, bias_space="logit", pre="tekken-num3"):
    rng = np.random.default_rng(seed)
    D = 64
    H = 4
    HD = 64
    NS = 3
    H_SSM = 2
    D_SSM = 128
    V_SSM = 64
    R_SSM = 3
    K_CONV = 4
    CONV_DIM = H_SSM * (D_SSM + R_SSM * (D_SSM + V_SSM))  # 1408
    IH = 2
    ID = 32
    TOPK = 4
    LD = 32
    NE = 8
    NU = 2
    N_FF = 64
    N_EF = 32
    VOCAB = 320
    RMS_EPS = 1e-5
    LN_EPS = 1e-5
    DECAY_MIN = -5.0
    EXP_SCALE = 2.5
    EXP_NORM = True

    # 4 trunk layers: 0=M-, 1=M (no FFN), 2=*E, 3=ME
    trunk_spec = [
        ("M", "-"),
        ("M", ""),
        ("*", "E"),
        ("M", "E"),
    ]
    n_trunk = len(trunk_spec)
    tokens, ttypes, merges = build_tekken_vocab(VOCAB)

    def rmat(rows, cols, scale=0.15):
        return (rng.standard_normal((rows, cols)).astype(np.float32) * scale)

    def rvec(n, scale=0.2, bias=0.0):
        return (rng.standard_normal((n,)).astype(np.float32) * scale + bias)

    tensors = []
    w = {}  # dequantized reference weights

    def add_mat(name, arr, qtype="f32"):
        if qtype == "f32":
            b, dq = pack_f32(arr)
            t = gm.F32
        elif qtype == "bf16":
            b, dq = pack_bf16(arr)
            t = gm.BF16
        elif qtype == "mxfp4":
            b, dq = pack_mxfp4(arr)
            t = MXFP4
        else:
            raise ValueError(qtype)
        # GGUF ne is reversed from numpy row-major shape
        ne = tuple(reversed(arr.shape))
        tensors.append((name, ne, t, b))
        w[name] = dq

    def add_vec(name, arr):
        b, dq = pack_f32(arr)
        ne = tuple(reversed(arr.shape))
        tensors.append((name, ne, gm.F32, b))
        w[name] = dq

    add_mat("token_embd.weight", rmat(VOCAB, D, 0.3), "f32")
    add_mat("output.weight", rmat(VOCAB, D, 0.2), "bf16")
    add_vec("output_norm.weight", rvec(D, 0.1, 1.0))
    add_vec("hc_head_read.weight", np.array([0.4, 0.35, 0.25], dtype=np.float32))

    def build_layer(bid, mix_kind, ffn_kind, is_mtp=False):
        add_vec(f"blk.{bid}.attn_norm.weight", rvec(D, 0.1, 1.0))
        if not is_mtp:
            add_vec(f"blk.{bid}.hc_attn_read.weight", np.array([0.5, 0.3, 0.2], dtype=np.float32))
            add_vec(f"blk.{bid}.hc_attn_write.weight", np.array([0.8, 0.6, 0.9], dtype=np.float32))
            add_vec(f"blk.{bid}.hc_attn_mix.weight", np.diag(np.array([0.95, 0.9, 0.85], dtype=np.float32)))
        if mix_kind == "M":
            add_mat(f"blk.{bid}.attn_q.weight", rmat(H_SSM * D_SSM, D, 0.12), "bf16")
            add_mat(f"blk.{bid}.attn_k.weight", rmat(R_SSM * H_SSM * D_SSM, D, 0.12), "bf16")
            add_mat(f"blk.{bid}.attn_v.weight", rmat(R_SSM * H_SSM * V_SSM, D, 0.12), "bf16")
            add_mat(f"blk.{bid}.attn_output.weight", rmat(D, H_SSM * V_SSM, 0.12), "bf16")
            add_mat(f"blk.{bid}.attn_gate.weight", rmat(H_SSM * V_SSM, D, 0.12), "bf16")
            add_vec(f"blk.{bid}.ssm_conv1d.weight", rmat(CONV_DIM, K_CONV, 0.25))
            add_mat(f"blk.{bid}.ssm_alpha.weight", rmat(H_SSM, D, 0.15), "f32")
            add_mat(f"blk.{bid}.ssm_beta.weight", rmat(R_SSM * H_SSM, D, 0.15), "f32")
            add_vec(f"blk.{bid}.ssm_a.weight", -np.exp(rvec(H_SSM, 0.3, -0.5)).astype(np.float32))
            add_vec(f"blk.{bid}.ssm_dt.bias", rvec(H_SSM, 0.2, 0.0))
            add_vec(f"blk.{bid}.ssm_norm.weight", rvec(H_SSM * V_SSM, 0.1, 1.0))
        else:
            add_mat(f"blk.{bid}.attn_q.weight", rmat(H * HD, D, 0.12), "bf16")
            add_mat(f"blk.{bid}.attn_k.weight", rmat(HD, D, 0.12), "bf16")
            add_mat(f"blk.{bid}.attn_v.weight", rmat(HD, D, 0.12), "bf16")
            add_mat(f"blk.{bid}.attn_output.weight", rmat(D, H * HD, 0.12), "bf16")
            add_vec(f"blk.{bid}.indexer.q_norm.weight", rvec(D, 0.1, 1.0))
            add_vec(f"blk.{bid}.indexer.q_norm.bias", rvec(D, 0.05, 0.0))
            add_vec(f"blk.{bid}.indexer.k_norm.weight", rvec(ID, 0.1, 1.0))
            add_vec(f"blk.{bid}.indexer.k_norm.bias", rvec(ID, 0.05, 0.0))
            add_mat(f"blk.{bid}.indexer.attn_q_b.weight", rmat(IH * ID, D, 0.2), "f32")
            add_mat(f"blk.{bid}.indexer.attn_k.weight", rmat(ID, D, 0.2), "f32")
            add_mat(f"blk.{bid}.indexer.proj.weight", rmat(IH, D, 0.2), "f32")

        if ffn_kind == "":
            return
        add_vec(f"blk.{bid}.ffn_norm.weight", rvec(D, 0.1, 1.0))
        if not is_mtp:
            add_vec(f"blk.{bid}.hc_ffn_read.weight", np.array([0.3, 0.4, 0.3], dtype=np.float32))
            add_vec(f"blk.{bid}.hc_ffn_write.weight", np.array([0.7, 0.85, 0.65], dtype=np.float32))
            add_vec(f"blk.{bid}.hc_ffn_mix.weight", np.diag(np.array([0.92, 0.88, 0.94], dtype=np.float32)))
        if ffn_kind == "-":
            add_mat(f"blk.{bid}.ffn_up.weight", rmat(N_FF, D, 0.15), "bf16")
            add_mat(f"blk.{bid}.ffn_down.weight", rmat(D, N_FF, 0.15), "bf16")
        else:
            if not is_mtp:
                add_vec(f"blk.{bid}.hc_moe_read.weight", np.array([0.6, 0.2, 0.2], dtype=np.float32))
            add_vec(f"blk.{bid}.ffn_pre_exp_norm.weight", rvec(D, 0.1, 1.0))
            add_mat(f"blk.{bid}.ffn_gate_inp.weight", rmat(NE, D, 0.25), "f32")
            add_vec(f"blk.{bid}.exp_probs_b.bias", rvec(NE, 0.1, 0.0))
            add_mat(f"blk.{bid}.ffn_latent_down.weight", rmat(LD, D, 0.15), "bf16")
            add_mat(f"blk.{bid}.ffn_latent_up.weight", rmat(D, LD, 0.15), "bf16")
            add_vec(f"blk.{bid}.ffn_routed_norm.weight", rvec(LD, 0.1, 1.0))
            # Native MXFP4 3D experts: numpy [NE, rows, cols] -> GGUF ne [cols, rows, NE]
            add_mat(f"blk.{bid}.ffn_up_exps.weight", rng.standard_normal((NE, N_EF, LD)).astype(np.float32) * 0.2, "mxfp4")
            add_mat(f"blk.{bid}.ffn_down_exps.weight", rng.standard_normal((NE, LD, N_EF)).astype(np.float32) * 0.2, "mxfp4")
            add_mat(f"blk.{bid}.ffn_up_shexp.weight", rmat(N_EF, D, 0.15), "bf16")
            add_mat(f"blk.{bid}.ffn_down_shexp.weight", rmat(D, N_EF, 0.15), "bf16")

    for bid, (mk, fk) in enumerate(trunk_spec):
        build_layer(bid, mk, fk, is_mtp=False)

    def base_kvs(n_blocks, kv_arr, ff_arr, ffe_arr, nextn=0):
        kvs = [
            ("general.architecture", gm.raw_kv(gm.GV_STR, "nemochonk")),
            ("nemochonk.block_count", gm.raw_kv(gm.GV_U32, n_blocks)),
            ("nemochonk.embedding_length", gm.raw_kv(gm.GV_U32, D)),
            ("nemochonk.context_length", gm.raw_kv(gm.GV_U32, 256)),
            ("nemochonk.attention.head_count", gm.raw_kv(gm.GV_U32, H)),
            ("nemochonk.attention.head_count_kv", raw_kv_arr_u32(kv_arr)),
            ("nemochonk.attention.key_length", gm.raw_kv(gm.GV_U32, HD)),
            ("nemochonk.attention.value_length", gm.raw_kv(gm.GV_U32, HD)),
            ("nemochonk.attention.layer_norm_rms_epsilon", gm.raw_kv(gm.GV_F32, RMS_EPS)),
            ("nemochonk.attention.layer_norm_epsilon", gm.raw_kv(gm.GV_F32, LN_EPS)),
            ("nemochonk.attention.indexer.head_count", gm.raw_kv(gm.GV_U32, IH)),
            ("nemochonk.attention.indexer.key_length", gm.raw_kv(gm.GV_U32, ID)),
            ("nemochonk.attention.indexer.top_k", gm.raw_kv(gm.GV_U32, TOPK)),
            ("nemochonk.feed_forward_length", raw_kv_arr_u32(ff_arr)),
            ("nemochonk.expert_feed_forward_length", raw_kv_arr_u32(ffe_arr)),
            ("nemochonk.expert_count", gm.raw_kv(gm.GV_U32, NE)),
            ("nemochonk.expert_used_count", gm.raw_kv(gm.GV_U32, NU)),
            ("nemochonk.expert_shared_count", gm.raw_kv(gm.GV_U32, 1)),
            ("nemochonk.expert_weights_scale", gm.raw_kv(gm.GV_F32, EXP_SCALE)),
            ("nemochonk.expert_weights_norm", gm.raw_kv(gm.GV_BOOL, EXP_NORM)),
            ("nemochonk.expert_gating_func", gm.raw_kv(gm.GV_U32, 2)),
            ("nemochonk.router_bias_space", gm.raw_kv(gm.GV_STR, bias_space)),
            ("nemochonk.moe_latent_size", gm.raw_kv(gm.GV_U32, LD)),
            ("nemochonk.hyper_connection.count", gm.raw_kv(gm.GV_U32, NS)),
            ("nemochonk.ssm.conv_kernel", gm.raw_kv(gm.GV_U32, K_CONV)),
            ("nemochonk.ssm.state_size", gm.raw_kv(gm.GV_U32, D_SSM)),
            ("nemochonk.ssm.group_count", gm.raw_kv(gm.GV_U32, H_SSM)),
            ("nemochonk.ssm.time_step_rank", gm.raw_kv(gm.GV_U32, H_SSM)),
            ("nemochonk.ssm.inner_size", gm.raw_kv(gm.GV_U32, H_SSM * V_SSM)),
            ("nemochonk.ssm.decay_min", gm.raw_kv(gm.GV_F32, DECAY_MIN)),
            ("tokenizer.ggml.model", gm.raw_kv(gm.GV_STR, "gpt2")),
            ("tokenizer.ggml.pre", gm.raw_kv(gm.GV_STR, pre)),
            ("tokenizer.ggml.tokens", gm.raw_kv(gm.GV_ARR, tokens)),
            ("tokenizer.ggml.token_type", raw_kv_arr_i32(ttypes)),
            ("tokenizer.ggml.merges", gm.raw_kv(gm.GV_ARR, merges)),
            ("tokenizer.ggml.bos_token_id", gm.raw_kv(gm.GV_U32, 1)),
            ("tokenizer.ggml.eos_token_id", gm.raw_kv(gm.GV_U32, 2)),
        ]
        if nextn:
            kvs.append(("nemochonk.nextn_predict_layers", gm.raw_kv(gm.GV_U32, nextn)))
        return kvs

    kv_arr = [0 if mk == "M" else 1 for mk, _ in trunk_spec]
    ff_arr = [N_FF if fk == "-" else 0 for _, fk in trunk_spec]
    ffe_arr = [N_EF if fk == "E" else 0 for _, fk in trunk_spec]
    gm.write_gguf(path, base_kvs(n_trunk, kv_arr, ff_arr, ffe_arr, nextn=0), tensors)

    if mtp_path or embed_mtp_path:
        # Standalone --mtp GGUF: token_embd + output + blk.<n_trunk>.*
        # Embedded-MTP GGUF (ggml-org layout): all trunk tensors + blk.<n_trunk>.*
        saved_tensors = tensors
        tensors = []
        mbid = n_trunk
        build_layer(mbid, "*", "E", is_mtp=True)
        add_mat(f"blk.{mbid}.nextn.eh_proj.weight", rmat(D, 2 * D, 0.15), "bf16")
        add_vec(f"blk.{mbid}.nextn.enorm.weight", rvec(D, 0.1, 1.0))
        add_vec(f"blk.{mbid}.nextn.hnorm.weight", rvec(D, 0.1, 1.0))
        add_vec(f"blk.{mbid}.nextn.shared_head_norm.weight", rvec(D, 0.1, 1.0))
        mtp_only_tensors = [t for t in saved_tensors if t[0] in ("token_embd.weight", "output.weight")] + tensors
        mtp_kvs = base_kvs(n_trunk + 1, kv_arr + [1], ff_arr + [0], ffe_arr + [N_EF], nextn=1)
        if mtp_path:
            gm.write_gguf(mtp_path, mtp_kvs, mtp_only_tensors)
        if embed_mtp_path:
            gm.write_gguf(embed_mtp_path, mtp_kvs, saved_tensors + tensors)

    cfg = dict(
        D=D, H=H, HD=HD, NS=NS, H_SSM=H_SSM, D_SSM=D_SSM, V_SSM=V_SSM, R_SSM=R_SSM,
        K_CONV=K_CONV, IH=IH, ID=ID, TOPK=TOPK, LD=LD, NE=NE, NU=NU, N_FF=N_FF, N_EF=N_EF,
        VOCAB=VOCAB, RMS_EPS=RMS_EPS, LN_EPS=LN_EPS, DECAY_MIN=DECAY_MIN,
        EXP_SCALE=EXP_SCALE, EXP_NORM=EXP_NORM, bias_space=bias_space, trunk_spec=trunk_spec,
    )
    return cfg, w


def rmsnorm(x, weight, eps):
    ss = np.mean(x * x, axis=-1, keepdims=True)
    y = x / np.sqrt(ss + eps)
    return y * weight if weight is not None else y


def layernorm(x, weight, bias, eps):
    m = np.mean(x, axis=-1, keepdims=True)
    v = np.mean((x - m) ** 2, axis=-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * weight + bias


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


def clamped_relu2(x, limit=16.0):
    y = limit * np.tanh(x / limit)
    y = np.maximum(y, 0.0)
    return y * y


def ref_forward(cfg, w, token_ids):
    """Pure NumPy reference implementing src/models/nemochonk.cpp line-for-line."""
    T = len(token_ids)
    D, H, HD, NS = cfg["D"], cfg["H"], cfg["HD"], cfg["NS"]
    rms_eps, ln_eps = cfg["RMS_EPS"], cfg["LN_EPS"]
    emb = w["token_embd.weight"][token_ids]  # [T, D]
    streams = np.repeat(emb[:, None, :], NS, axis=1).astype(np.float32)  # [T, NS, D]

    def hc_read(st, wr, norm):
        s = np.einsum("s,tsd->td", wr, st)
        return rmsnorm(s, norm, rms_eps)

    def hc_write(st, mix, ww, upd):
        mixed = np.einsum("sk,tkd->tsd", mix, st)
        return mixed + ww[None, :, None] * upd[:, None, :]

    for bid, (mk, fk) in enumerate(cfg["trunk_spec"]):
        cur = hc_read(streams, w[f"blk.{bid}.hc_attn_read.weight"], w[f"blk.{bid}.attn_norm.weight"])
        shortcut = None
        if fk == "E":
            shortcut = hc_read(streams, w[f"blk.{bid}.hc_moe_read.weight"], w[f"blk.{bid}.ffn_pre_exp_norm.weight"])

        if mk == "M":
            h, d, v, r = cfg["H_SSM"], cfg["D_SSM"], cfg["V_SSM"], cfg["R_SSM"]
            q_r = cur @ w[f"blk.{bid}.attn_q.weight"].T
            k_r = cur @ w[f"blk.{bid}.attn_k.weight"].T
            v_r = cur @ w[f"blk.{bid}.attn_v.weight"].T
            z_r = cur @ w[f"blk.{bid}.attn_gate.weight"].T
            a_r = cur @ w[f"blk.{bid}.ssm_alpha.weight"].T
            b_r = cur @ w[f"blk.{bid}.ssm_beta.weight"].T
            qkv = np.concatenate([q_r, k_r, v_r], axis=-1)  # [T, conv_dim]
            cw = w[f"blk.{bid}.ssm_conv1d.weight"]  # [conv_dim, 4]
            pad = np.zeros((3, qkv.shape[1]), dtype=np.float32)
            seq = np.concatenate([pad, qkv], axis=0)
            conv_out = np.zeros_like(qkv)
            for t in range(T):
                conv_out[t] = (
                    seq[t] * cw[:, 0] + seq[t + 1] * cw[:, 1]
                    + seq[t + 2] * cw[:, 2] + seq[t + 3] * cw[:, 3]
                )
            mixed = silu(conv_out)
            q_part = mixed[:, :h * d].reshape(T, h, d)
            k_part = mixed[:, h * d:h * d * (1 + r)].reshape(T, r, h, d)
            v_part = mixed[:, h * d * (1 + r):].reshape(T, r, h, v)
            q_part = q_part / np.sqrt(np.sum(q_part ** 2, axis=-1, keepdims=True) + 1e-6)
            k_part = k_part / np.sqrt(np.sum(k_part ** 2, axis=-1, keepdims=True) + 1e-6)
            beta = sigmoid(b_r).reshape(T, r, h)
            g = softplus(a_r + w[f"blk.{bid}.ssm_dt.bias"][None, :]) * w[f"blk.{bid}.ssm_a.weight"][None, :]
            if cfg["DECAY_MIN"] < 0.0:
                g = np.clip(g, cfg["DECAY_MIN"], 0.0)
            S = np.zeros((h, v, d), dtype=np.float32)
            out = np.zeros((T, h, v), dtype=np.float32)
            q_scale = 1.0 / math.sqrt(d)
            for t in range(T):
                for ih in range(h):
                    for ir in range(r):
                        if ir == 0:
                            S[ih] *= math.exp(float(g[t, ih]))
                        kv = k_part[t, ir, ih]
                        vv = v_part[t, ir, ih]
                        pred = S[ih] @ kv
                        delta = (vv - pred) * float(beta[t, ir, ih])
                        S[ih] += np.outer(delta, kv)
                    out[t, ih] = (S[ih] @ q_part[t, ih]) * q_scale
            out = out.reshape(T, h * v) * silu(z_r)
            out = rmsnorm(out.reshape(T, h, v), None, rms_eps).reshape(T, h * v)
            out = out * w[f"blk.{bid}.ssm_norm.weight"][None, :]
            upd = out @ w[f"blk.{bid}.attn_output.weight"].T
        else:
            q = (cur @ w[f"blk.{bid}.attn_q.weight"].T).reshape(T, H, HD)
            k = (cur @ w[f"blk.{bid}.attn_k.weight"].T)  # [T, HD]
            v = (cur @ w[f"blk.{bid}.attn_v.weight"].T)  # [T, HD]
            # Indexer
            ih, idim, topk = cfg["IH"], cfg["ID"], cfg["TOPK"]
            ik = layernorm(cur @ w[f"blk.{bid}.indexer.attn_k.weight"].T,
                           w[f"blk.{bid}.indexer.k_norm.weight"], w[f"blk.{bid}.indexer.k_norm.bias"], ln_eps)
            ik = ik.astype(np.float16).astype(np.float32)
            iq_in = layernorm(cur, w[f"blk.{bid}.indexer.q_norm.weight"], w[f"blk.{bid}.indexer.q_norm.bias"], ln_eps)
            iq = (iq_in @ w[f"blk.{bid}.indexer.attn_q_b.weight"].T).reshape(T, ih, idim)
            iw = (cur @ w[f"blk.{bid}.indexer.proj.weight"].T) / math.sqrt(idim * ih)
            att = np.zeros((T, H, HD), dtype=np.float32)
            scale = 1.0 / math.sqrt(HD)
            for t in range(T):
                if t + 1 > topk:
                    dots = np.einsum("hd,kd->kh", iq[t], ik[:t + 1])  # [t+1, ih]
                    scores = np.sum(np.maximum(dots, 0.0) * iw[t][None, :], axis=-1)
                    # top-k indices, tie-broken by smaller index
                    idx = sorted(range(t + 1), key=lambda p: (-float(scores[p]), p))[:topk]
                    idx.sort()
                else:
                    idx = list(range(t + 1))
                kk = k[idx]  # [M, HD]
                vv = v[idx]
                for h_i in range(H):
                    sc = (kk @ q[t, h_i]) * scale
                    sc -= np.max(sc)
                    p = np.exp(sc)
                    p /= np.sum(p)
                    att[t, h_i] = p @ vv
            upd = att.reshape(T, H * HD) @ w[f"blk.{bid}.attn_output.weight"].T

        streams = hc_write(streams, w[f"blk.{bid}.hc_attn_mix.weight"], w[f"blk.{bid}.hc_attn_write.weight"], upd)

        if fk == "":
            continue
        cur_ff = hc_read(streams, w[f"blk.{bid}.hc_ffn_read.weight"], w[f"blk.{bid}.ffn_norm.weight"])
        if fk == "-":
            h_ff = clamped_relu2(cur_ff @ w[f"blk.{bid}.ffn_up.weight"].T)
            f_upd = h_ff @ w[f"blk.{bid}.ffn_down.weight"].T
        else:
            lg = shortcut @ w[f"blk.{bid}.ffn_gate_inp.weight"].T
            pr = sigmoid(lg)
            sel = (lg if cfg["bias_space"] == "logit" else pr) + w[f"blk.{bid}.exp_probs_b.bias"][None, :]
            lat = shortcut @ w[f"blk.{bid}.ffn_latent_down.weight"].T
            lat_out = np.zeros_like(lat)
            up_e = w[f"blk.{bid}.ffn_up_exps.weight"]
            dn_e = w[f"blk.{bid}.ffn_down_exps.weight"]
            for t in range(T):
                top = sorted(range(cfg["NE"]), key=lambda e: (-float(sel[t, e]), e))[:cfg["NU"]]
                ws = np.array([pr[t, e] for e in top], dtype=np.float32)
                if cfg["EXP_NORM"]:
                    ws /= max(float(np.sum(ws)), 6.103515625e-5)
                ws *= cfg["EXP_SCALE"]
                acc = np.zeros(cfg["LD"], dtype=np.float32)
                for e, wk in zip(top, ws):
                    eh = clamped_relu2(lat[t] @ up_e[e].T)
                    acc += wk * (eh @ dn_e[e].T)
                lat_out[t] = acc
            lat_out = rmsnorm(lat_out, w[f"blk.{bid}.ffn_routed_norm.weight"], rms_eps)
            routed = lat_out @ w[f"blk.{bid}.ffn_latent_up.weight"].T
            sh_h = clamped_relu2(cur_ff @ w[f"blk.{bid}.ffn_up_shexp.weight"].T)
            shared = sh_h @ w[f"blk.{bid}.ffn_down_shexp.weight"].T
            f_upd = shared + routed
        streams = hc_write(streams, w[f"blk.{bid}.hc_ffn_mix.weight"], w[f"blk.{bid}.hc_ffn_write.weight"], f_upd)

    final_h = hc_read(streams, w["hc_head_read.weight"], w["output_norm.weight"])
    return final_h @ w["output.weight"].T


def read_logits(path):
    with open(path, "rb") as f:
        n, v = struct.unpack("<ii", f.read(8))
        ids = np.frombuffer(f.read(4 * n), dtype=np.int32)
        lg = np.frombuffer(f.read(4 * n * v), dtype=np.float32).reshape(n, v)
    return ids, lg


def run_logits(binary, model, ids, out_path, extra_args=None, env_extra=None, kv="f32"):
    cmd = [binary, model, "-m", "logits", "--ids", ",".join(map(str, ids)), "-o", out_path, "-c", "64", "-k", kv]
    if extra_args:
        cmd += extra_args
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"cmd failed: {' '.join(cmd)}\nstdout: {r.stdout}\nstderr: {r.stderr}")
    return read_logits(out_path)


def cos_sim(a, b):
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    bin_nat = os.path.join(root, "gwenedeg")
    bin_gen = os.path.join(root, "gwenedeg-generic")

    with tempfile.TemporaryDirectory(prefix="m5_synth_") as td:
        for bias_space, pre in [("logit", "tekken-num3"), ("score", "tekken")]:
            gguf = os.path.join(td, f"m5_{bias_space}.gguf")
            mtp = os.path.join(td, f"m5_{bias_space}_mtp.gguf") if bias_space == "logit" else None
            emb_mtp = os.path.join(td, f"m5_{bias_space}_embed_mtp.gguf") if bias_space == "logit" else None
            cfg, w = make_synth_nemochonk(gguf, mtp_path=mtp, embed_mtp_path=emb_mtp,
                                          seed=42 if bias_space == "logit" else 99,
                                          bias_space=bias_space, pre=pre)
            ids = [1, 3, 276, 277, 85, 92, 100, 120, 4, 13]  # 10 tokens (> TOPK=4, tests dense & sparse!)
            ref = ref_forward(cfg, w, ids)

            # 1. Generic exact FP32 vs NumPy reference
            _, lg_gen_b1 = run_logits(bin_gen, gguf, ids, os.path.join(td, "gen_b1.bin"), ["-b", "1"], {"OMP_NUM_THREADS": "1"})
            _, lg_gen_b3 = run_logits(bin_gen, gguf, ids, os.path.join(td, "gen_b3.bin"), ["-b", "3"], {"OMP_NUM_THREADS": "4"})
            _, lg_gen_b10 = run_logits(bin_gen, gguf, ids, os.path.join(td, "gen_b10.bin"), ["-b", "10"], {"OMP_NUM_THREADS": "4"})
            max_diff = float(np.max(np.abs(lg_gen_b1 - ref)))
            c = cos_sim(lg_gen_b1, ref)
            print(f"[{bias_space}/{pre}] generic vs NumPy ref: cos={c:.8f}, max_abs={max_diff:.2e}")
            assert c > 0.999999 and max_diff < 5e-4, f"generic vs ref mismatch: cos={c}, max={max_diff}"
            assert np.array_equal(lg_gen_b1, lg_gen_b3), "generic -b 1 != -b 3"
            assert np.array_equal(lg_gen_b1, lg_gen_b10), "generic -b 1 != -b 10"

            # 2. Native AVX-512/AVX2 raw & --repack MXFP4 + determinism
            _, lg_nat_b1 = run_logits(bin_nat, gguf, ids, os.path.join(td, "nat_b1.bin"), ["-b", "1"], {"OMP_NUM_THREADS": "1"})
            _, lg_nat_b3 = run_logits(bin_nat, gguf, ids, os.path.join(td, "nat_b3.bin"), ["-b", "3"], {"OMP_NUM_THREADS": "4"})
            _, lg_nat_rp = run_logits(bin_nat, gguf, ids, os.path.join(td, "nat_rp.bin"), ["-b", "10", "--repack"], {"OMP_NUM_THREADS": "4"})
            c_nat = cos_sim(lg_nat_b1, ref)
            c_rp = cos_sim(lg_nat_rp, ref)
            _, lg_nat_q8 = run_logits(bin_nat, gguf, ids, os.path.join(td, "nat_q8.bin"), ["-b", "3"], {"OMP_NUM_THREADS": "4"}, kv="q8")
            c_q8 = cos_sim(lg_nat_q8, ref)
            print(f"[{bias_space}/{pre}] native raw cos={c_nat:.6f}, --repack MXFP4 cos={c_rp:.6f}, -k q8 cos={c_q8:.6f}")
            assert c_nat > 0.999 and c_rp > 0.999 and c_q8 > 0.999, f"native mismatch: raw={c_nat}, rp={c_rp}, q8={c_q8}"
            assert np.array_equal(lg_nat_b1, lg_nat_b3), "native -b 1 != -b 3"

            # 2b. Disk-backed mmap --repack-cache: cold build, warm hit, corrupt header fallback, 0-ULP parity
            if bias_space == "logit":
                cdir = os.path.join(td, "rpcache")
                _, lg_rc_cold = run_logits(bin_nat, gguf, ids, os.path.join(td, "rc_cold.bin"),
                                           ["-b", "10", "--repack-cache", cdir], {"OMP_NUM_THREADS": "4"})
                cfiles = [f for f in os.listdir(cdir) if f.endswith(".bin")]
                assert len(cfiles) == 1, f"expected 1 repack cache file, got {cfiles}"
                _, lg_rc_warm = run_logits(bin_nat, gguf, ids, os.path.join(td, "rc_warm.bin"),
                                           ["-b", "10", "--repack-cache", cdir], {"OMP_NUM_THREADS": "4"})
                assert np.array_equal(lg_nat_rp, lg_rc_cold), "--repack-cache cold != --repack"
                assert np.array_equal(lg_nat_rp, lg_rc_warm), "--repack-cache warm != --repack"
                # Corrupt magic byte -> must ignore corrupt file, rebuild, and stay bit-identical
                cpath = os.path.join(cdir, cfiles[0])
                with open(cpath, "r+b") as fh:
                    fh.seek(0)
                    fh.write(b"BADMAGIC")
                _, lg_rc_heal = run_logits(bin_nat, gguf, ids, os.path.join(td, "rc_heal.bin"),
                                           ["-b", "10", "--repack-cache", cdir], {"OMP_NUM_THREADS": "4"})
                assert np.array_equal(lg_nat_rp, lg_rc_heal), "--repack-cache corrupt-rebuild != --repack"
                print(f"[{bias_space}/{pre}] --repack-cache cold/warm/heal bit-exact OK ({cfiles[0]})")

            # 3. Pre-tokenizer test: tekken-num3 vs tekken on "1234567"
            r = subprocess.run([bin_nat, gguf, "-m", "tokenize", "-i", "[INST]1234567[/INST]"],
                               capture_output=True, text=True, check=True)
            toks = [int(x) for x in r.stdout.strip().split()]
            if pre == "tekken-num3":
                # [INST]=3, "1"=20+49=69, "234"=277, "567"=279, [/INST]=4
                assert toks == [3, 20 + ord("1"), 277, 279, 4], f"tekken-num3 failed: {toks}"
            else:
                # tekken splits single digits!
                expected = [3] + [20 + ord(ch) for ch in "1234567"] + [4]
                assert toks == expected, f"tekken failed: {toks} != {expected}"
            print(f"[{bias_space}/{pre}] tokenize '[INST]1234567[/INST]' -> {toks} OK")

            # 4. Mistral 5 chat template (-m render) + standalone MTP speculative decoding
            if mtp:
                req = [{
                    "request": {
                        "messages": [
                            {"role": "system", "content": "Be brief."},
                            {"role": "user", "content": "hello world"},
                        ],
                        "reasoning_effort": "low",
                    }
                }]
                r_ren = subprocess.run([bin_nat, gguf, "-m", "render", "-i", json.dumps(req)],
                                       capture_output=True, text=True, check=True)
                rtoks = [int(x) for x in r_ren.stdout.strip().split()]
                # Starts with <s> (1), [SYSTEM_PROMPT] (11), ..., [/SYSTEM_PROMPT] (12), [MODEL_SETTINGS] (16), ..., [/MODEL_SETTINGS] (17), [INST] (3), ..., [/INST] (4)
                assert rtoks[0] == 1 and 11 in rtoks and 12 in rtoks and 16 in rtoks and 17 in rtoks and 3 in rtoks and rtoks[-1] == 4, f"render failed: {rtoks}"
                print(f"[render] Mistral 5 template -> {len(rtoks)} tokens OK")

                # The CLI preserves Mistral 5's third effort level instead of folding max into high.
                conv = '[{"role":"user","content":"hello"}]'
                r_max = subprocess.run([bin_nat, gguf, "-m", "render", "-e", "max", "-i", conv],
                                       capture_output=True, text=True, check=True)
                max_text = '<s>[MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS][INST]hello[/INST]'
                r_max_ref = subprocess.run([bin_nat, gguf, "-m", "tokenize", "-i", max_text],
                                           capture_output=True, text=True, check=True)
                assert r_max.stdout == r_max_ref.stdout, "CLI -e max does not render Mistral 5's max effort"
                print("[render] CLI -e max preserved OK")

                # Standalone MTP draft GGUF speculative decoding vs plain decoding (greedy, temperature 0)
                r_plain = subprocess.run(
                    [bin_nat, gguf, "-m", "generate", "-i", "hello", "-n", "12", "-t", "0", "-c", "64"],
                    capture_output=True, check=True,
                )
                r_spec = subprocess.run(
                    [bin_nat, gguf, "-m", "generate", "-i", "hello", "-n", "12", "-t", "0", "-c", "64", "-D", mtp, "-G", "3"],
                    capture_output=True, check=True,
                )
                assert r_plain.stdout == r_spec.stdout, f"MTP spec mismatch:\nplain={r_plain.stdout!r}\nspec ={r_spec.stdout!r}"
                print("[spec] standalone MTP draft GGUF (-D mtp -G 3) bit-identical to plain decode OK")

                # Embedded MTP block (-D mtp -G 3, both raw and --repack, matching ggml-org single-file layout)
                r_emb = subprocess.run(
                    [bin_nat, emb_mtp, "-m", "generate", "-i", "hello", "-n", "12", "-t", "0", "-c", "64", "-D", "mtp", "-G", "3"],
                    capture_output=True, check=True,
                )
                assert r_plain.stdout == r_emb.stdout, f"Embedded MTP spec mismatch:\nplain={r_plain.stdout!r}\nemb  ={r_emb.stdout!r}"
                r_emb_rp = subprocess.run(
                    [bin_nat, emb_mtp, "-m", "generate", "-i", "hello", "-n", "12", "-t", "0", "-c", "64", "--repack", "-D", "mtp", "-G", "3"],
                    capture_output=True, check=True,
                )
                assert r_plain.stdout == r_emb_rp.stdout, f"Embedded MTP --repack spec mismatch"
                print("[spec] embedded MTP block (-D mtp -G 3, raw & --repack) bit-identical to plain decode OK")

                chat_bin = os.path.join(root, "build", "m5_chat_test")
                if os.path.exists(chat_bin):
                    r_chat = subprocess.run([chat_bin, gguf], capture_output=True, text=True, check=True)
                    print(f"[chat] {r_chat.stdout.strip()}")

    print("ALL MISTRAL 5 SYNTHETIC TESTS PASSED!")


if __name__ == "__main__":
    main()
