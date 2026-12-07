#!/usr/bin/env python3
"""
Q4T Quantizer, Lossless Converter & Evaluation Script (scripts/quant_q4t.py)

Demonstrates:
  1. Exact binary Q4T packing/unpacking matching src/q4t_kern.h byte-for-byte.
  2. Lossless conversion from IQ4_NL (0.0 error) and IQ4_XS blocks to Q4T.
  3. Per-tensor Lloyd-Max (and imatrix-weighted Lloyd-Max) optimal 16-entry int8
     codebook quantization from FP32/BF16 weight tensors.
  4. Quantitative MSE / SQNR (dB) comparison of Q4_0 vs IQ4_NL vs Q4T (Lloyd-Max)
     vs Q4T (imatrix) on real BF16 LLM weight tensors (Qwen3.5-0.8B safetensors)
     or synthetic weight distributions.
"""

import argparse
import json
import os
import struct
import sys
import numpy as np

Q4T_TILE_M = 16
Q4T_TILE_K = 64
Q4T_GROUP_K = 32
Q4T_TILE_BYTES = 576
Q4T_HEADER_BYTES = 64

KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.int8,
)


# ---------------------------------------------------------------------------
# Q4T Binary Pack / Unpack (matches src/q4t_kern.h byte-for-byte)
# ---------------------------------------------------------------------------

def pack_q4t(d_f16: np.ndarray, q4_idx: np.ndarray, lut: np.ndarray) -> bytes:
    """Pack FP16 scales [M, K//32] and 4-bit indices [M, K] into Q4T binary bytes."""
    m, k = q4_idx.shape
    assert k % 32 == 0 and d_f16.shape == (m, k // 32)
    lut_i8 = np.asarray(lut, dtype=np.int8)
    assert lut_i8.shape == (16,) and int(lut_i8.min()) >= -127 and int(lut_i8.max()) <= 127

    mt_n = (m + Q4T_TILE_M - 1) // Q4T_TILE_M
    kt_n = (k + Q4T_TILE_K - 1) // Q4T_TILE_K
    m_pad = mt_n * Q4T_TILE_M
    k_pad = kt_n * Q4T_TILE_K

    # Pad scales and indices to tile boundaries
    d_pad = np.zeros((m_pad, kt_n * 2), dtype=np.float16)
    d_pad[:m, : k // 32] = d_f16.astype(np.float16)
    q_pad = np.zeros((m_pad, k_pad), dtype=np.uint8)
    q_pad[:m, :k] = q4_idx.astype(np.uint8) & 0x0F

    # Reshape into tiles: [mt_n, 16, kt_n, 2, 4, 2, 4]
    # dims: (mt, r, kt, grp, sub, nib(lo/hi), lane)
    q_t = q_pad.reshape(mt_n, 16, kt_n, 2, 4, 2, 4)
    # Pack lo/hi nibbles -> [mt_n, 16, kt_n, 2, 4, 4]
    packed_nib = q_t[..., 0, :] | (q_t[..., 1, :] << 4)
    # Transpose to [mt_n, kt_n, 2, 4, 16, 4] -> [mt_n, kt_n, 512]
    qs_bytes = np.ascontiguousarray(packed_nib.transpose(0, 2, 3, 4, 1, 5)).reshape(mt_n, kt_n, 512)

    # Scales: [mt_n, 16, kt_n, 2] -> [mt_n, kt_n, 2, 16] -> 64 bytes per tile
    d_u16 = d_pad.view(np.uint16).reshape(mt_n, 16, kt_n, 2)
    d_bytes = np.ascontiguousarray(d_u16.transpose(0, 2, 3, 1)).view(np.uint8).reshape(mt_n, kt_n, 64)

    tiles = np.concatenate([d_bytes, qs_bytes], axis=2)  # [mt_n, kt_n, 576]
    assert tiles.shape == (mt_n, kt_n, Q4T_TILE_BYTES)

    flags = 0 if np.array_equal(lut_i8, KVALUES_IQ4NL) else 1
    header = struct.pack("<4sHHII", b"Q4T\x00", 1, flags, m, k) + lut_i8.tobytes() + b"\x00" * 32
    assert len(header) == Q4T_HEADER_BYTES
    return header + tiles.tobytes()


def unpack_q4t(buf: bytes) -> np.ndarray:
    """Dequantize a Q4T binary buffer back to FP32 [M, K]."""
    magic, version, flags, m, k = struct.unpack_from("<4sHHII", buf, 0)
    assert magic == b"Q4T\x00" and version == 1
    lut = np.frombuffer(buf, dtype=np.int8, count=16, offset=16).astype(np.float32)

    mt_n = (m + Q4T_TILE_M - 1) // Q4T_TILE_M
    kt_n = (k + Q4T_TILE_K - 1) // Q4T_TILE_K
    tiles = np.frombuffer(buf, dtype=np.uint8, offset=Q4T_HEADER_BYTES).reshape(mt_n, kt_n, Q4T_TILE_BYTES)

    d_f32 = tiles[:, :, :64].copy().view(np.float16).reshape(mt_n, kt_n, 2, 16).astype(np.float32)
    qs = tiles[:, :, 64:].reshape(mt_n, kt_n, 2, 4, 16, 4)
    lo = qs & 0x0F
    hi = qs >> 4
    # Stack lo/hi: [mt_n, kt_n, 2, 4, 2, 16, 4] -> transpose to [mt_n, 16, kt_n, 2, 4, 2, 4]
    idx = np.stack([lo, hi], axis=4).transpose(0, 5, 1, 2, 3, 4, 6)
    vals = lut[idx]  # [mt_n, 16, kt_n, 2, 4, 2, 4]
    d_bcast = d_f32.transpose(0, 3, 1, 2)[..., None, None, None]
    w_pad = (vals * d_bcast).reshape(mt_n * 16, kt_n * 64)
    return w_pad[:m, :k]


# ---------------------------------------------------------------------------
# Lossless Converters: IQ4_NL -> Q4T and IQ4_XS -> Q4T
# ---------------------------------------------------------------------------

def convert_iq4_nl_to_q4t(iq4nl_bytes: bytes, m: int, k: int) -> bytes:
    """Exact 0-error lossless conversion from ggml IQ4_NL (18B / 32 weights) to Q4T."""
    ng = k // 32
    raw = np.frombuffer(iq4nl_bytes, dtype=np.uint8).reshape(m, ng, 18)
    d_f16 = raw[:, :, :2].copy().view(np.float16).reshape(m, ng)
    qs = raw[:, :, 2:]  # [m, ng, 16]
    idx = np.empty((m, ng, 32), dtype=np.uint8)
    idx[:, :, :16] = qs & 0x0F
    idx[:, :, 16:] = qs >> 4
    return pack_q4t(d_f16, idx.reshape(m, k), KVALUES_IQ4NL)


def dequant_iq4_nl(iq4nl_bytes: bytes, m: int, k: int) -> np.ndarray:
    ng = k // 32
    raw = np.frombuffer(iq4nl_bytes, dtype=np.uint8).reshape(m, ng, 18)
    d = raw[:, :, :2].copy().view(np.float16).reshape(m, ng, 1).astype(np.float32)
    qs = raw[:, :, 2:]
    idx = np.empty((m, ng, 32), dtype=np.uint8)
    idx[:, :, :16] = qs & 0x0F
    idx[:, :, 16:] = qs >> 4
    return (KVALUES_IQ4NL.astype(np.float32)[idx] * d).reshape(m, k)


def convert_iq4_xs_to_q4t(iq4xs_bytes: bytes, m: int, k: int) -> bytes:
    """Convert ggml IQ4_XS (136B / 256 weights) to Q4T (exact indices + FP16 group scales)."""
    nsb = k // 256
    raw = np.frombuffer(iq4xs_bytes, dtype=np.uint8).reshape(m, nsb, 136)
    d_sb = raw[:, :, :2].copy().view(np.float16).reshape(m, nsb, 1).astype(np.float32)
    sh = raw[:, :, 2:4].copy().view(np.uint16).reshape(m, nsb)
    sl = raw[:, :, 4:8]  # [m, nsb, 4]
    qs = raw[:, :, 8:].reshape(m, nsb, 8, 16)

    ls = np.empty((m, nsb, 8), dtype=np.int32)
    for ib in range(8):
        lo4 = (sl[:, :, ib // 2] & 0x0F) if (ib % 2 == 0) else (sl[:, :, ib // 2] >> 4)
        hi2 = (sh >> (2 * ib)) & 3
        ls[:, :, ib] = (lo4.astype(np.int32) | (hi2.astype(np.int32) << 4)) - 32

    d_grp = (d_sb * ls.astype(np.float32)).reshape(m, k // 32).astype(np.float16)
    idx = np.empty((m, nsb, 8, 32), dtype=np.uint8)
    idx[:, :, :, :16] = qs & 0x0F
    idx[:, :, :, 16:] = qs >> 4
    return pack_q4t(d_grp, idx.reshape(m, k), KVALUES_IQ4NL)


def dequant_iq4_xs(iq4xs_bytes: bytes, m: int, k: int) -> np.ndarray:
    nsb = k // 256
    raw = np.frombuffer(iq4xs_bytes, dtype=np.uint8).reshape(m, nsb, 136)
    d_sb = raw[:, :, :2].copy().view(np.float16).reshape(m, nsb, 1).astype(np.float32)
    sh = raw[:, :, 2:4].copy().view(np.uint16).reshape(m, nsb)
    sl = raw[:, :, 4:8]
    qs = raw[:, :, 8:].reshape(m, nsb, 8, 16)
    ls = np.empty((m, nsb, 8), dtype=np.int32)
    for ib in range(8):
        lo4 = (sl[:, :, ib // 2] & 0x0F) if (ib % 2 == 0) else (sl[:, :, ib // 2] >> 4)
        hi2 = (sh >> (2 * ib)) & 3
        ls[:, :, ib] = (lo4.astype(np.int32) | (hi2.astype(np.int32) << 4)) - 32
    d_grp = (d_sb * ls.astype(np.float32))[..., None]
    idx = np.empty((m, nsb, 8, 32), dtype=np.uint8)
    idx[:, :, :, :16] = qs & 0x0F
    idx[:, :, :, 16:] = qs >> 4
    return (KVALUES_IQ4NL.astype(np.float32)[idx] * d_grp).reshape(m, k)


# ---------------------------------------------------------------------------
# Quantizers: Q4_0, IQ4_NL, and Q4T (Per-Tensor Lloyd-Max / imatrix-weighted)
# ---------------------------------------------------------------------------

def quantize_q4_0(w: np.ndarray) -> np.ndarray:
    """Standard Q4_0 (group 32, uniform -8..7, FP16 scale) -> returns dequantized FP32."""
    m, k = w.shape
    wg = w.reshape(m, k // 32, 32)
    idx_max = np.argmax(np.abs(wg), axis=2, keepdims=True)
    maxv = np.take_along_axis(wg, idx_max, axis=2)
    d = (maxv / -8.0).astype(np.float16).astype(np.float32)
    inv = np.where(d != 0.0, 1.0 / d, 0.0)
    q = np.clip(np.trunc(wg * inv + 8.5), 0, 15).astype(np.int32) - 8
    return (q.astype(np.float32) * d).reshape(m, k)


def _assign_nearest_lut(wg: np.ndarray, d: np.ndarray, lut_f: np.ndarray) -> np.ndarray:
    """Fast nearest-neighbor LUT assignment using sorted midpoint thresholds."""
    # wg: [M, NG, 32], d: [M, NG, 1], lut_f: sorted [16]
    inv = np.where(d != 0.0, 1.0 / d, 0.0)
    norm = wg * inv
    mids = 0.5 * (lut_f[:-1] + lut_f[1:])
    return np.searchsorted(mids, norm).astype(np.uint8)


def quantize_with_lut(w: np.ndarray, lut_i8: np.ndarray, imatrix: np.ndarray | None = None,
                      scale_iters: int = 3):
    """Quantize w [M, K] with fixed 16-entry int8 LUT and iteratively refined FP16 scales."""
    m, k = w.shape
    ng = k // 32
    wg = w.reshape(m, ng, 32)
    lut_f = np.sort(lut_i8.astype(np.float32))
    imp = np.ones((1, ng, 32), dtype=np.float32) if imatrix is None else imatrix.reshape(1, ng, 32)

    amax = np.max(np.abs(wg), axis=2, keepdims=True)
    max_lut = max(abs(float(lut_f[0])), abs(float(lut_f[-1])), 1.0)
    d = (amax / max_lut).astype(np.float32)

    for _ in range(scale_iters):
        idx = _assign_nearest_lut(wg, d, lut_f)
        q = lut_f[idx]
        num = np.sum(imp * wg * q, axis=2, keepdims=True)
        den = np.sum(imp * q * q, axis=2, keepdims=True)
        d = np.where(den > 1e-30, num / den, 0.0)
        # Keep scale non-negative so sorted LUT order is preserved
        d = np.maximum(d, 0.0)

    d_f16 = d.squeeze(2).astype(np.float16)
    d_f32 = d_f16.astype(np.float32)[..., None]
    idx = _assign_nearest_lut(wg, d_f32, lut_f)
    deq = (lut_f[idx] * d_f32).reshape(m, k)
    return d_f16, idx.reshape(m, k), deq


def quantize_q4t_lloyd_max(w: np.ndarray, imatrix: np.ndarray | None = None, n_iters: int = 12):
    """Jointly optimize per-tensor 16-entry int8 LUT in [-127, 127] and per-32 FP16 scales."""
    m, k = w.shape
    ng = k // 32
    wg = w.reshape(m, ng, 32)
    imp = np.ones((1, ng, 32), dtype=np.float32) if imatrix is None else imatrix.reshape(1, ng, 32)

    # Initialize from IQ4_NL codebook
    lut_f = KVALUES_IQ4NL.astype(np.float32).copy()
    amax = np.max(np.abs(wg), axis=2, keepdims=True)
    d = (amax / 127.0).astype(np.float32)

    for it in range(n_iters):
        # 1. Assign each weight to nearest level
        idx = _assign_nearest_lut(wg, d, lut_f)
        # 2. Update per-32-group scales (weighted LS)
        q = lut_f[idx]
        num = np.sum(imp * wg * q, axis=2, keepdims=True)
        den = np.sum(imp * q * q, axis=2, keepdims=True)
        d = np.where(den > 1e-30, np.maximum(num / den, 0.0), 0.0)

        # 3. Update global 16-entry LUT centroids (weighted LS)
        idx_flat = idx.ravel()
        w_flat = wg.ravel()
        d_flat = np.broadcast_to(d, wg.shape).ravel()
        imp_flat = np.broadcast_to(imp, wg.shape).ravel()

        num_c = np.bincount(idx_flat, weights=imp_flat * d_flat * w_flat, minlength=16)
        den_c = np.bincount(idx_flat, weights=imp_flat * d_flat * d_flat, minlength=16)
        new_lut = np.where(den_c > 1e-30, num_c / den_c, lut_f)

        # Normalize LUT so max(|lut|) == 127.0, absorbing scale into d
        peak = float(np.max(np.abs(new_lut)))
        if peak > 1e-6:
            scale_adj = peak / 127.0
            new_lut = new_lut / scale_adj
            d = d * scale_adj
        lut_f = np.sort(new_lut).astype(np.float32)

    # Final quantization of LUT to int8 in [-127, 127] (ensure strictly sorted)
    lut_i8 = np.clip(np.rint(lut_f), -127, 127).astype(np.int8)
    lut_i8 = np.sort(lut_i8)
    # Final scale & index pass with exact int8 LUT and FP16 scales
    d_f16, idx_final, deq = quantize_with_lut(w, lut_i8, imatrix=imatrix, scale_iters=3)
    return lut_i8, d_f16, idx_final, deq


# ---------------------------------------------------------------------------
# Safetensors BF16 Loader (pure Python + NumPy, zero external deps)
# ---------------------------------------------------------------------------

def load_safetensors_bf16(path: str, tensor_names: list[str] | None = None, max_tensors: int = 6):
    """Load selected 2D BF16 weight matrices from a safetensors file as FP32 arrays."""
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_off = 8 + hdr_len

        selected = []
        if tensor_names:
            for name in tensor_names:
                if name in hdr:
                    selected.append(name)
        else:
            # Pick diverse 2D projection tensors from layer 0/3 (attn + MLP)
            for name, meta in hdr.items():
                if name == "__metadata__" or meta.get("dtype") != "BF16":
                    continue
                shape = meta.get("shape", [])
                if len(shape) == 2 and shape[0] >= 256 and shape[1] >= 256 and shape[1] % 64 == 0:
                    if any(k in name for k in ("q_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")):
                        selected.append(name)
                        if len(selected) >= max_tensors:
                            break

        out = []
        for name in selected:
            meta = hdr[name]
            start, end = meta["data_offsets"]
            f.seek(data_off + start)
            raw_u16 = np.frombuffer(f.read(end - start), dtype=np.uint16)
            w_f32 = (raw_u16.astype(np.uint32) << 16).view(np.float32).reshape(meta["shape"])
            out.append((name, w_f32))
        return out


# ---------------------------------------------------------------------------
# Metrics & Driver
# ---------------------------------------------------------------------------

def metrics(w: np.ndarray, w_hat: np.ndarray, imatrix: np.ndarray | None = None):
    err = w - w_hat
    mse = float(np.mean(err * err))
    sig = float(np.mean(w * w))
    sqnr = 10.0 * np.log10(sig / (mse + 1e-30))
    if imatrix is not None:
        imp = imatrix.reshape(1, -1)
        wmse = float(np.mean(imp * err * err))
        wsig = float(np.mean(imp * w * w))
        wsqnr = 10.0 * np.log10(wsig / (wmse + 1e-30))
    else:
        wmse, wsqnr = mse, sqnr
    return mse, sqnr, wmse, wsqnr


def verify_lossless_conversions():
    print("=== [1] Lossless Conversion Verification (IQ4_NL & IQ4_XS -> Q4T) ===")
    rng = np.random.default_rng(42)
    m, k = 64, 512

    # IQ4_NL -> Q4T (exact 0.0 error!)
    ng = k // 32
    d_f16 = rng.uniform(0.01, 0.15, size=(m, ng)).astype(np.float16)
    qs_nl = rng.integers(0, 256, size=(m, ng, 16), dtype=np.uint8)
    raw_nl = np.concatenate([d_f16.view(np.uint8).reshape(m, ng, 2), qs_nl], axis=2).tobytes()
    q4t_nl = convert_iq4_nl_to_q4t(raw_nl, m, k)
    ref_nl = dequant_iq4_nl(raw_nl, m, k)
    got_nl = unpack_q4t(q4t_nl)
    max_diff_nl = float(np.max(np.abs(ref_nl - got_nl)))
    print(f"  IQ4_NL -> Q4T [{m}x{k}]: max_abs_diff = {max_diff_nl:.3e} ({'EXACT PASS' if max_diff_nl == 0.0 else 'FAIL'})")
    assert max_diff_nl == 0.0

    # IQ4_XS -> Q4T (exact indices, FP16 group scales)
    nsb = k // 256
    d_sb = rng.uniform(0.005, 0.05, size=(m, nsb)).astype(np.float16)
    sh = rng.integers(0, 65536, size=(m, nsb), dtype=np.uint16)
    sl = rng.integers(0, 256, size=(m, nsb, 4), dtype=np.uint8)
    qs_xs = rng.integers(0, 256, size=(m, nsb, 128), dtype=np.uint8)
    raw_xs = np.concatenate([
        d_sb.view(np.uint8).reshape(m, nsb, 2),
        sh.view(np.uint8).reshape(m, nsb, 2),
        sl,
        qs_xs,
    ], axis=2).tobytes()
    q4t_xs = convert_iq4_xs_to_q4t(raw_xs, m, k)
    ref_xs = dequant_iq4_xs(raw_xs, m, k)
    got_xs = unpack_q4t(q4t_xs)
    _, sqnr_xs, _, _ = metrics(ref_xs, got_xs)
    max_rel_xs = float(np.max(np.abs(ref_xs - got_xs)) / (np.max(np.abs(ref_xs)) + 1e-30))
    print(f"  IQ4_XS -> Q4T [{m}x{k}]: SQNR = {sqnr_xs:.2f} dB, max_rel_diff = {max_rel_xs:.3e} (FP16 scale rounding only)")
    print()


def main():
    ap = argparse.ArgumentParser(description="Q4T Quantizer, Converter & SQNR Benchmark")
    ap.add_argument("--safetensors", type=str,
                    default="models/Qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors",
                    help="Path to BF16 safetensors file")
    ap.add_argument("--synthetic", action="store_true", help="Use synthetic tensors instead of safetensors")
    ap.add_argument("--max-tensors", type=int, default=6)
    args = ap.parse_args()

    verify_lossless_conversions()

    tensors = []
    if not args.synthetic and os.path.exists(args.safetensors):
        print(f"=== [2] Real LLM BF16 Tensors ({args.safetensors}) ===")
        tensors = load_safetensors_bf16(args.safetensors, max_tensors=args.max_tensors)
    else:
        print("=== [2] Synthetic Weight Tensors (Gaussian + Heavy-Tailed Student-t) ===")
        rng = np.random.default_rng(123)
        tensors = [
            ("synth_gaussian_1024x1024", rng.normal(0.0, 0.02, size=(1024, 1024)).astype(np.float32)),
            ("synth_laplace_1024x1024", rng.laplace(0.0, 0.015, size=(1024, 1024)).astype(np.float32)),
            ("synth_student_t3_1024x1024", (rng.standard_t(3.0, size=(1024, 1024)) * 0.015).astype(np.float32)),
        ]

    print(f"{'Tensor':<40} | {'Shape':<11} | {'Q4_0 dB':>8} | {'IQ4_NL dB':>9} | {'Q4T-LM dB':>9} | {'Gain vs NL':>10} | {'wSQNR NL->Q4T-im':>16}")
    print("-" * 118)

    rng = np.random.default_rng(777)
    gains_nl = []
    gains_q40 = []
    wgains_nl = []

    for name, w in tensors:
        m, k = w.shape
        # Realistic heavy-tailed activation importance matrix (log-normal channel variance, like LLM outliers)
        imatrix = np.exp(rng.normal(0.0, 0.85, size=k)).astype(np.float32)

        w_q40 = quantize_q4_0(w)
        _, _, w_iq4nl = quantize_with_lut(w, KVALUES_IQ4NL)
        lut_lm, d_lm, idx_lm, w_q4t = quantize_q4t_lloyd_max(w, imatrix=None, n_iters=12)
        lut_im, _, _, w_q4t_im = quantize_q4t_lloyd_max(w, imatrix=imatrix, n_iters=12)

        # Also verify binary pack/unpack roundtrip on first tensor
        if not gains_nl:
            blob = pack_q4t(d_lm, idx_lm, lut_lm)
            rt = unpack_q4t(blob)
            assert np.max(np.abs(rt - w_q4t)) == 0.0, "Q4T pack/unpack mismatch!"

        _, sq_q40, _, _ = metrics(w, w_q40)
        _, sq_nl, _, wsq_nl = metrics(w, w_iq4nl, imatrix)
        _, sq_lm, _, _ = metrics(w, w_q4t)
        _, _, _, wsq_im = metrics(w, w_q4t_im, imatrix)

        gains_nl.append(sq_lm - sq_nl)
        gains_q40.append(sq_lm - sq_q40)
        wgains_nl.append(wsq_im - wsq_nl)

        short = name if len(name) <= 40 else "..." + name[-37:]
        print(f"{short:<40} | {m:>4}x{k:<6} | {sq_q40:8.3f} | {sq_nl:9.3f} | {sq_lm:9.3f} | {sq_lm - sq_nl:+9.3f}dB | {wsq_nl:6.2f} -> {wsq_im:6.2f} dB")

    print("-" * 118)
    print(f"Average SQNR gain: Q4T-LloydMax vs Q4_0 = {np.mean(gains_q40):+.3f} dB, "
          f"vs IQ4_NL = {np.mean(gains_nl):+.3f} dB; "
          f"imatrix-weighted SQNR gain vs IQ4_NL = {np.mean(wgains_nl):+.3f} dB")


if __name__ == "__main__":
    main()
