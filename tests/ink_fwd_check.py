#!/usr/bin/env python3
"""INK.3's Inkling forward gate on the tiny models: every application's output vs tests/ink_ref/np_forward.py (the
numpy forward verified against HF), the logits' cos / top-1, and bit-identity across the paths (decode -b 1, the small
batch, prefill chunks), the thread counts and the two builds; plus nonfinite detection everywhere.

Fixtures (both made by tests/ink_ref/make_tiny.sh, verified against hash manifest):
  tiny   : nh * hd == dim (the default model: hidden 128, 4 heads of 32)
  tiny2  : nh * hd != dim (hidden 192, 4 heads of 32: nh * hd 128 < dim 192): the buffer-width class of bugs
  tiny_q8, tiny_bf16: the same model with Q8_0 / BF16 weights (the file types: Q8_0 rows, BF16 widening)

usage: python3 -I tests/ink_fwd_check.py [--work DIR] [--build DIR] [--np DIR] [--gwenedeg B] [--generic B]
Exit status 1 on a failure; at most 4 threads and one process at a time.
"""
import argparse
import hashlib
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

COS_APP = 0.9999      # per application, per row
COS_LOG = 0.9999


def run(cmd, env=None):
    e = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
    if env:
        e.update(env)
    p = subprocess.run(cmd, env=e, capture_output=True)
    if p.returncode != 0:
        raise SystemExit(f"{' '.join(cmd)}: rc {p.returncode}\n{p.stderr.decode(errors='replace')[-2000:]}")
    return p


def cos(a, b):
    a = a.reshape(a.shape[0], -1).astype(np.float64)
    b = b.reshape(b.shape[0], -1).astype(np.float64)
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


def engine(gw, model, ids, b, out, extra=(), env=None):
    run([gw, model, "-c", "4096", "-m", "logits", "-b", str(b), "-k", "f32", "--ids", ids, "-o", out] + list(extra), env)
    raw = np.fromfile(out, dtype=np.int32, count=2)
    n, v = int(raw[0]), int(raw[1])
    lg = np.fromfile(out, dtype=np.float32, count=n * v, offset=8 + 4 * n).reshape(n, v)
    return lg


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def np_dump(model, ids, dump, out):
    cmd = [sys.executable, "-I", os.path.join(HERE, "ink_ref", "np_forward.py"), model, out, "--ids", ids]
    if dump:
        cmd += ["--dump", dump]
    run(cmd)
    return np.load(os.path.join(out, "logits.npy"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gwenedeg", default=os.path.join(ROOT, "gwenedeg"))
    ap.add_argument("--generic", default=os.path.join(ROOT, "gwenedeg-generic"))
    ap.add_argument("--build", default=os.path.join(ROOT, "build", "ink_ref"),
                    help="make_tiny.sh's output (default; else the /var/tmp inkedeg-ref-hf fixtures, without tiny2)")
    ap.add_argument("--work", default="/var/tmp/inkedeg-ink-fwd")
    ap.add_argument("--np", default=None, help="np_forward.py's dumps for app comparisons (default: make them here)")
    a = ap.parse_args()
    bld = a.build
    if not os.path.exists(os.path.join(bld, "tiny.gguf")):
        bld = "/var/tmp/inkedeg-ref-hf"
        if not os.path.exists(os.path.join(bld, "tiny-out", "tiny.gguf")):
            print(f"ink_fwd_check: SKIP (no fixtures under {bld}; run tests/ink_ref/make_tiny.sh)")
            return 0
        print("note: no build/ink_ref fixtures: using the /var/tmp inkedeg-ref-hf set (no tiny2 there)")
    os.makedirs(a.work, exist_ok=True)
    os.chdir(ROOT)
    ok = True
    fails = []

    def check(cond, what):
        nonlocal ok
        print(("ok   " if cond else "FAIL ") + what)
        if not cond:
            ok = False
            fails.append(what)

    ids = ",".join(str(int(t)) for t in np.load(os.path.join(bld, "tiny", "ref.npz"))["input_ids"])
    R = np.load(os.path.join(bld, "tiny", "ref.npz"))
    T = len(R["input_ids"])

    tiny = None
    tiny2 = None
    if os.path.exists(os.path.join(bld, "tiny", "tiny.gguf")):
        tiny = os.path.join(bld, "tiny", "tiny.gguf")
    else:
        tiny = os.path.join(bld, "tiny.gguf")
    if os.path.exists(os.path.join(bld, "tiny2.gguf")):
        tiny2 = os.path.join(bld, "tiny2.gguf")
        C2 = np.load(os.path.join(bld, "tiny2", "ref.npz"))
        T2 = len(C2["input_ids"])

    # ---- 1. tiny: the paths' bit identity (decode rows, the small batch, prefill chunks; 1 and 4 threads; generic)
    paths = []
    for b in (1, 7, 64):
        for th in (1, 4):
            p = os.path.join(a.work, f"logits-b{b}-t{th}.bin")
            engine(a.gwenedeg, tiny, ids, b, p, ("-b", str(b)))
            paths.append(p)
    base = sha(paths[0])
    check(all(sha(p) == base for p in paths), f"tiny logits bit-identical over -b 1/7/64 and 1/4 threads ({base[:16]})")
    if os.path.exists(a.generic):
        p = os.path.join(a.work, "logits-generic.bin")
        engine(a.generic, tiny, ids, 7, p, ("-b", "7"))
        check(sha(p) == base, "the generic build's tiny logits identical to the AVX-512 build's")
    lg_native = np.fromfile(paths[0], dtype=np.float32, count=0), None
    raw = np.fromfile(paths[0], dtype=np.int32, count=2)
    n_, v_ = int(raw[0]), int(raw[1])
    lg_native = np.fromfile(paths[0], dtype=np.float32, count=n_ * v_, offset=8 + 4 * n_).reshape(n_, v_)

    # ---- 2. tiny: per application the C rows vs np_forward's dump; the logits vs np_forward; nonfinite checks
    npd = a.np or os.path.join(a.work, "np-tiny")
    if not os.path.exists(os.path.join(npd, "app00", "out.npy")):
        nlog = np_dump(tiny, ids, npd, os.path.join(a.work, "np-out-tiny"))
    else:
        nlog = np.load(os.path.join(a.work, "np-out-tiny", "logits.npy"))
    dump = os.path.join(a.work, "dump")
    for f in os.listdir(a.work):
        if f.startswith("dump.app"):
            os.unlink(os.path.join(a.work, f))
    # (the app dumps need a whole-prompt pass: the C engine writes each application's rows per pass, so -b T)
    engine(a.gwenedeg, tiny, ids, 24, paths[0], ("--ids", ids), {"GWENEDEG_INK_DUMP": dump})
    engine(a.gwenedeg, tiny, ids, 2, paths[0], ("-b", "2", "--ids", ids))
    worst = (1.0, None)
    napps = len([f for f in os.listdir(npd) if f.startswith("app")])
    for app in range(napps):
        c = np.fromfile(f"{dump}.app{app:02d}", dtype=np.float32).reshape(T, -1)
        if not np.isfinite(c).all():
            check(False, f"app {app:2d}: nonfinite rows in the C dump")
            continue
        r = np.load(os.path.join(npd, f"app{app:02d}", "out.npy")).astype(np.float32).reshape(T, -1)
        m = float(cos(c, r).min())
        if m < worst[0]:
            worst = (m, app)
        check(m >= COS_APP, f"tiny app {app:2d}: cos {m:.7f} >= {COS_APP}")
    print(f"tiny worst application: {worst[1]} at cos {worst[0]:.7f}")
    VU = nlog.shape[1]
    c = lg_native[:, :VU]
    cc = cos(c, nlog)
    top1 = (c.argmax(-1) == nlog.argmax(-1)).sum()
    check(np.isfinite(c).all(), "tiny: every logit of the unpadded vocabulary is finite")
    if lg_native.shape[1] > VU:
        check(np.isneginf(lg_native[:, VU:]).all(), "tiny: the padded rows are -inf")
    check(float(cc.min()) >= COS_LOG, f"tiny logits: cos min {cc.min():.7f} >= {COS_LOG}")
    check(top1 == T, f"tiny logits: top-1 {top1}/{T}")

    # ---- 3. tiny2 (nh * hd != dim): the same, per application
    if tiny2:
        for b in (1, 7):
            p = os.path.join(a.work, f"tiny2-b{b}.bin")
            engine(a.gwenedeg, tiny2, ids, b, p, ("-b", str(b)))
        p1, p7 = os.path.join(a.work, "tiny2-b1.bin"), os.path.join(a.work, "tiny2-b7.bin")
        check(sha(p1) == sha(p7), "tiny2: -b 1 and -b 7 identical")
        npd2 = a.np or os.path.join(a.work, "np-tiny2")
        if not os.path.exists(os.path.join(npd2, "app00", "out.npy")):
            nlog2 = np_dump(tiny2, ids, npd2, os.path.join(a.work, "np-out-tiny2"))
        else:
            nlog2 = np.load(os.path.join(a.work, "np-out-tiny2", "logits.npy"))
        dump2 = os.path.join(a.work, "dump2")
        for f in os.listdir(a.work):
            if f.startswith("dump2.app"):
                os.unlink(os.path.join(a.work, f))
        engine(a.gwenedeg, tiny2, ids, 24, p1, ("--ids", ids), {"GWENEDEG_INK_DUMP": dump2})
        worst = (1.0, None)
        napps2 = len([f for f in os.listdir(npd2) if f.startswith("app")])
        for app in range(napps2):
            c = np.fromfile(f"{dump2}.app{app:02d}", dtype=np.float32).reshape(T2, -1)
            if not np.isfinite(c).all():
                check(False, f"tiny2 app {app:2d}: nonfinite rows in the C dump")
                continue
            r = np.load(os.path.join(npd2, f"app{app:02d}", "out.npy")).astype(np.float32).reshape(T2, -1)
            m = float(cos(c, r).min())
            if m < worst[0]:
                worst = (m, app)
            check(m >= COS_APP, f"tiny2 app {app:2d} (nh*hd != dim): cos {m:.7f} >= {COS_APP}")
        print(f"tiny2 worst application: {worst[1]} at cos {worst[0]:.7f}")
        raw = np.fromfile(p7, dtype=np.int32, count=2)
        n2, v2 = int(raw[0]), int(raw[1])
        lg2 = np.fromfile(p7, dtype=np.float32, count=n2 * v2, offset=8 + 4 * n2).reshape(n2, v2)
        VU2 = nlog2.shape[1]
        check(np.isfinite(lg2[:, :VU2]).all(), "tiny2: every logit of the unpadded vocabulary is finite")
        if lg2.shape[1] > VU2:
            check(np.isneginf(lg2[:, VU2:]).all(), "tiny2: the padded rows are -inf")
        cc = cos(lg2[:, :VU2], nlog2)
        top1 = (lg2[:, :VU2].argmax(-1) == nlog2.argmax(-1)).sum()
        check(float(cc.min()) >= COS_LOG, f"tiny2 logits: cos min {cc.min():.7f} >= {COS_LOG}")
        check(top1 == T2, f"tiny2 logits: top-1 {top1}/{T2}")

    # ---- 4. tiny_q8 / tiny_bf16: correctness vs np_forward on the same file, and the paths' identity
    for f in ("tiny_q8.gguf", "tiny_bf16.gguf"):
        p = os.path.join(bld, f)
        if not os.path.exists(p):
            continue
        o1 = os.path.join(a.work, f + "-b1.bin")
        o7 = os.path.join(a.work, f + "-b7.bin")
        lgq = engine(a.gwenedeg, p, ids, 1, o1, ("--ids", ids))
        engine(a.gwenedeg, p, ids, 7, o7, ("--ids", ids))
        check(sha(o1) == sha(o7), f"{f}: -b 1 and -b 7 identical")
        npo = os.path.join(a.work, f"np-{f[:-5]}")
        if not os.path.exists(os.path.join(npo, "logits.npy")):
            nlogq = np_dump(p, ids, None, npo)
        else:
            nlogq = np.load(os.path.join(npo, "logits.npy"))
        VUq = nlogq.shape[1]
        cc = cos(lgq[:, :VUq], nlogq)
        top1 = (lgq[:, :VUq].argmax(-1) == nlogq.argmax(-1)).sum()
        check(np.isfinite(lgq[:, :VUq]).all(), f"{f}: every logit of the unpadded vocabulary is finite")
        check(float(cc.min()) >= COS_LOG, f"{f} logits: cos min {cc.min():.7f} >= {COS_LOG}")
        check(top1 == T, f"{f} logits: top-1 {top1}/{T}")

    # ---- 5. a q8 KV cache (rotated K' / V'): the attention must rotate q and unrotate its output, as the engine's.
    # Only row 0 is held close: from row 1 on, the cache's rounding (~0.6% of K / V) flips the tiny model's routers
    # (app 0's row 1 at cos 0.58 with the scores right to 1e-6). Measured row 0: 0.9993 (without the rotation 0.19)
    lf = engine(a.gwenedeg, tiny, ids, 1, os.path.join(a.work, "kv-f32.bin"))
    lq = engine(a.gwenedeg, tiny, ids, 1, os.path.join(a.work, "kv-q8.bin"), ("-k", "q8"))
    cc = cos(lq[:1, :VU], lf[:1, :VU])
    check(float(cc.min()) >= 0.99, f"tiny -k q8 vs -k f32, row 0: cos {cc.min():.4f} >= 0.99")

    # ---- 6. a 16-bit cache past one attention block (ATT_P = 256 positions): block b of a kv head is b * nkv
    # streams in. 400 positions, -k f16 vs -k f32; the router flips again, so the mean over positions 256-399:
    # measured 0.8225 (block b read b streams in, i.e. another head's keys: 0.2425)
    rng = np.random.default_rng(7)
    lids = ",".join(str(int(t)) for t in rng.integers(1, 500, 400))
    lf = engine(a.gwenedeg, tiny, lids, 64, os.path.join(a.work, "long-f32.bin"))
    lh = engine(a.gwenedeg, tiny, lids, 64, os.path.join(a.work, "long-f16.bin"), ("-k", "f16"))
    cc = cos(lh[256:, :VU], lf[256:, :VU])
    check(float(cc.mean()) >= 0.6, f"tiny -k f16 vs -k f32, positions 256-399: cos mean {cc.mean():.4f} >= 0.6")
    # the same with -k q4-dot (gwenedeg-meta's setting for Inkling): 4-bit V on hd 32 flips more routers, so a
    # lower bar: measured 0.4085 (without the rotation: 0.1982)
    lq = engine(a.gwenedeg, tiny, lids, 64, os.path.join(a.work, "long-q4-dot.bin"), ("-k", "q4-dot"))
    cc = cos(lq[256:, :VU], lf[256:, :VU])
    check(float(cc.mean()) >= 0.3, f"tiny -k q4-dot vs -k f32, positions 256-399: cos mean {cc.mean():.4f} >= 0.3")

    print(f"ink_fwd_check: {'PASS' if ok else 'FAIL (' + '; '.join(fails) + ')'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
