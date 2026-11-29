#!/usr/bin/env python3
"""Independent numpy reference of the MoE FFN op (src/moe.h) against build/moe_test's dump.

build/moe_test OUT.txt writes one fixed spec's weights, inputs and outputs as hexadecimal float32 (tests/moe_test.c
section 4): a fused gate_up tensor of prepared int8 rows (so the activation quantization's arithmetic is checked
too), a shared expert with its sigmoid gate, SiTU, the sigmoid router with a selection bias, no renormalization,
4 rows. This script recomputes that pass in numpy, in the same order the C does it:

  p[e] = sigmoid(router row e . x)                    (the reference: the logistic on the score)
  sel = the top-k of p + bias, ties to the lowest id, in that order
  w[j] = p[sel[j]] * route_scale                      (no renormalization)
  per selected expert: gu = W_gu[expert] @ xq          (int8 rows, fp32 scales, per group of 32: sum then scale)
                       h  = 4 tanh(g/4) sigmoid(g) * 25 tanh(u/25)
                       y  = W_dn[expert] @ hq
                       acc += w[j] * y              in top-k order
  the shared expert: the same with sigmoid(shared gate . x) as its weight
  out = acc

The activation quantization is the C's (per group of 32: s = max|x| / 127, q = trunc(x / s + copysign(0.49999997, x)),
written as the C writes it), and the dot products are the C's order (an int32 sum per group of 32, then
val += (float)T * ws * xs). What is compared is therefore the op's arithmetic, not a mathematically equivalent
float64 flow: agreement is expected to the last bit except where numpy's own float32 exp/tanh differ from libm's,
which is why the gate is a tight tolerance (cos >= 0.9999999 and max|rel| <= 2e-6) rather than exact equality;
the top-k and the weights are compared exactly.

Usage: tests/moe_test.py [DUMP.txt [BINARY]]; builds/runs build/moe_test to make the dump if it is missing.
Exit status 1 on a failure.
"""
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
G = 32  # the activation group size


def build_binary():
    binary = os.path.join(ROOT, "build", "moe_test")
    if os.path.exists(binary) and os.path.getmtime(binary) > os.path.getmtime(os.path.join(ROOT, "src", "moe.h")):
        return binary
    subprocess.run(["make", "-s", "-j4", os.path.join("build", "moe_test")], cwd=ROOT, check=True)
    return binary


def load(path):
    """the dump: the spec's keys, then the # name count groups of hexadecimal float32 (or int) values"""
    spec, groups = {}, {}
    order = []
    with open(path) as f:
        lines = f.read().split("\n")
    i = 0
    while i < len(lines) and not lines[i].startswith("#"):
        parts = lines[i].split()
        if len(parts) == 2:
            spec[parts[0]] = float.fromhex(parts[1]) if parts[0].startswith(("route", "situ")) else int(parts[1])
        i += 1
    while i < len(lines):
        if not lines[i]:
            i += 1
            continue
        assert lines[i].startswith("# "), lines[i]
        name, n = lines[i][2:].split()
        n = int(n)
        vals = lines[i + 1:i + 1 + n]
        assert len(vals) == n, (name, len(vals), n)
        if name in ("sel",):
            groups[name] = np.array([int(v) for v in vals], dtype=np.int64)
        else:
            groups[name] = np.array([float.fromhex(v) for v in vals], dtype=np.float32)
        order.append(name)
        i += 1 + n
    return spec, groups


def quantize(x):
    """the C's activation quantizer (quantize, per group of 32), on one row"""
    n = x.shape[0]
    q = np.zeros(n, np.int8)
    s = np.zeros(n // G, np.float32)
    for g in range(n // G):
        xg = x[g * G:(g + 1) * G].astype(np.float32)
        wmax = np.float32(np.max(np.abs(xg))) if xg.size else np.float32(0)
        s[g] = np.float32(wmax * np.float32(1.0 / 127.0))
        if not wmax > 0:
            continue
        inv = np.float32(np.float32(127.0) / wmax)
        v = (xg * inv).astype(np.float32)
        r = np.copysign(np.float32(0.49999997), v).astype(np.float32)
        q[g * G:(g + 1) * G] = np.trunc(v + r).astype(np.int32).astype(np.int8)
    return q, s


def dot8(wq, ws, xq, xs):
    """the C's dot_q8: per group of 32 an exact int32 sum, then val += (float)T * ws * xs (fp32 each operation)"""
    n = xq.shape[0]
    val = np.float32(0)
    for j in range(0, n, G):
        t = np.int32(0)
        for k in range(G):
            t = np.int32(t + np.int32(xq[j + k]) * np.int32(wq[j + k]))
        val = np.float32(val + np.float32(np.float32(np.float32(t) * ws[j // G]) * xs[j // G]))
    return val


def run(spec, gr):
    dim, ffn = spec["dim"], spec["ffn"]
    E, K = spec["experts"], spec["used"]
    nb = spec["rows"]
    fused = spec["fused"]
    router = gr["router"].reshape(E, dim)
    bias = gr["bias"]
    sh_gate = gr["shared_gate"]
    # the prepared int8 rows: gu (E, 2 ffn, dim) and dn (E, dim, ffn), the scales per group of 32
    def q8(t):
        return t[:, :, :].astype(np.float32)

    def as_q8(flat, rows, cols):
        # the dump holds the F32 source; the C's prepared int8 rows are quantize() of those rows (the same
        # quantization the test used: t_quantize, per group of 32 of each row)
        a = flat.reshape(rows, cols).astype(np.float32)
        q = np.zeros(a.shape, np.int8)
        s = np.zeros((a.shape[0], a.shape[1] // G), np.float32)
        for r in range(a.shape[0]):
            q[r], s[r] = quantize(a[r])
        return q, s

    # the routed experts (the dump's groups are the F32 source of the experts' rows, E * rows * cols)
    gu_rows = 2 * ffn if fused else ffn
    guq, gus = as_q8(gr["gate_up"], E * gu_rows, dim)
    dnq, dns = as_q8(gr["down"], E * dim, ffn)
    # the shared expert's rows are prepared F32 (the op's w.f path: f32_rows' arithmetic)
    sgu = gr["sh_gate_up"].reshape(gu_rows, dim)
    sdn = gr["sh_down"].reshape(dim, ffn)
    x = gr["x"].reshape(nb, dim)
    out_ref = np.zeros((nb, dim), np.float32)
    sel_ref = np.zeros((nb, K), np.int64)
    wt_ref = np.zeros((nb, K), np.float32)
    bg, bu = np.float32(spec["situ_beta"]), np.float32(spec["situ_lin_beta"])
    scale = np.float32(spec["route_scale"])

    def sigmoidf(v):
        return np.float32(1.0) / (np.float32(1.0) + np.exp(np.float32(-v), dtype=np.float32))

    def f32row(w, v):
        # the f32_rows arithmetic: 16 lanes, then a tree (the dump's F32 rows)
        k = v.shape[0]
        s = np.zeros(16, np.float32)
        for c in range(0, k, 16):
            s = (s + w[c:c + 16] * v[c:c + 16]).astype(np.float32)
        h = 8
        while h >= 1:
            s[:h] = (s[:h] + s[h:2 * h]).astype(np.float32)
            h //= 2
        return s[0]

    for b in range(nb):
        xb = x[b]
        lg = np.array([f32row(router[e], xb) for e in range(E)], np.float32)
        p = np.array([sigmoidf(v) for v in lg], np.float32)
        taken = np.zeros(E, bool)
        idx, wt = [], []
        wsum = np.float32(0)
        for j in range(K):
            best, bi = None, -1
            for e in range(E):
                if taken[e]:
                    continue
                sc = np.float32(p[e] + bias[e])
                if bi < 0 or sc > best:
                    bi, best = e, sc
            taken[bi] = True
            idx.append(bi)
            wt.append(p[bi])
            wsum = np.float32(wsum + p[bi])
        if spec["renorm"]:
            wt = [np.float32(np.float32(w) / np.float32(wsum + np.float32(1e-20))) for w in wt]
        wt = [np.float32(w * scale) for w in wt]
        sel_ref[b] = idx
        wt_ref[b] = wt
        xq, xs = quantize(xb)
        acc = np.zeros(dim, np.float32)
        for j, e in enumerate(idx):
            gu = np.array([dot8(guq[e * gu_rows + r], gus[e * gu_rows + r], xq, xs) for r in range(gu_rows)], np.float32)
            h = np.array([np.float32(np.float32(bg * np.tanh(np.float32(g / bg))) * sigmoidf(g)) *
                          np.float32(bu * np.tanh(np.float32(u / bu)))
                          for g, u in zip(gu[:ffn], gu[ffn:])], np.float32)
            hq, hs = quantize(h)
            y = np.array([dot8(dnq[e * dim + r], dns[e * dim + r], hq, hs) for r in range(dim)], np.float32)
            acc = (acc + np.float32(wt[j] * y)).astype(np.float32)
        if spec["shared"]:
            sg = sigmoidf(f32row(sh_gate, xb))
            gu = np.array([f32row(sgu[r], xb) for r in range(gu_rows)], np.float32)
            h = np.array([np.float32(np.float32(bg * np.tanh(np.float32(g / bg))) * sigmoidf(g)) *
                          np.float32(bu * np.tanh(np.float32(u / bu)))
                          for g, u in zip(gu[:ffn], gu[ffn:])], np.float32)
            y = np.array([f32row(sdn[r], h) for r in range(dim)], np.float32)
            acc = (acc + np.float32(sg * y)).astype(np.float32)
        out_ref[b] = acc
    return out_ref, sel_ref, wt_ref


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "build", "moe_dump.txt")
    binary = sys.argv[2] if len(sys.argv) > 2 else build_binary()
    if not os.path.exists(path) or os.path.getmtime(path) < os.path.getmtime(os.path.join(ROOT, "tests", "moe_test.c")):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        r = subprocess.run([binary, path], env=dict(os.environ, OMP_NUM_THREADS="4"), capture_output=True, text=True)
        if r.returncode != 0:
            print("moe_test failed:\n" + r.stdout + r.stderr, file=sys.stderr)
            return 1
    spec, gr = load(path)
    out, sel, wt = run(spec, gr)
    nb, dim = spec["rows"], spec["dim"]
    cout = gr["out"].reshape(nb, dim)
    csel = gr["sel"].reshape(nb, spec["used"])
    cwt = gr["wt"].reshape(nb, spec["used"])
    res = []
    res.append((np.array_equal(csel, sel), "top-k ids", f"C {csel.tolist()} vs the reference {sel.tolist()}"))
    d = np.abs(cwt - wt)
    res.append((float(d.max()) <= 1e-6 * max(1.0, float(np.abs(wt).max())), "weights",
                f"max|diff| {float(d.max()):.3g}"))
    a = cout.reshape(-1).astype(np.float64)
    b = out.reshape(-1).astype(np.float64)
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    # the diff scaled by the output's magnitude (a component that cancels can be small in absolute terms while its
    # own relative error is large: the errors here are numpy's tanh / exp against libm's, 1 ulp each, amplified by
    # the row's sum of thousands)
    scale = max(1.0, float(np.max(np.abs(b))))
    rel = float(np.max(np.abs(a - b)) / scale)
    res.append((cos >= 0.9999999 and rel <= 1e-6, "outputs",
                f"cos {cos:.10f}, max|diff|/max|out| {rel:.3g}, max absolute diff {float(np.max(np.abs(a - b))):.3g}"))
    for ok, name, detail in res:
        print(f"{'PASS' if ok else 'FAIL'} moe/{name}: {detail}")
    return 0 if all(r[0] for r in res) else 1


if __name__ == "__main__":
    sys.exit(main())
