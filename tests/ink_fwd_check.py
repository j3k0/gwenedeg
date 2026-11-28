#!/usr/bin/env python3
"""INK.3's Inkling forward gate on the tiny model: every application's output vs tests/ink_ref/np_forward.py (the
numpy forward verified against HF), the logits' cos / top-1, and bit-identity across the paths (decode -b 1, the small
batch, prefill chunks), the thread counts and the two builds.

usage: python3 -I tests/ink_fwd_check.py [--gwenedeg ./gwenedeg] [--generic ./gwenedeg-generic]
       [--tiny DIR] [--work DIR] [--np DIR]
  TINY: the tiny GGUF directory (default /var/tmp/inkedeg-ref-hf/tiny-out, ours; make with tests/ink_ref/make_tiny.sh)
  NP:   np_forward.py's dump and logits, `--dump` and `--dumpatt` (regenerated here if absent)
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
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True

COS_APP = 0.9999      # per application, every row
COS_LOG = 0.9999
TOPK_FRAC = 1.0       # every position's top-1


def run(cmd, threads=2, env=None):
    e = dict(os.environ, OMP_NUM_THREADS=str(threads))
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


def ids_of(tiny):
    R = np.load(os.path.join(tiny, "ref.npz"))
    return ",".join(str(int(t)) for t in R["input_ids"]), R


def engine(gw, model, ids, b, out, threads, env=None, extra=()):
    run([gw, model, "-c", "4096", "-m", "logits", "-b", str(b), "-k", "f32", "--ids", ids, "-o", out] + list(extra), threads, env)
    raw = np.fromfile(out, dtype=np.int32, count=2)
    n, v = int(raw[0]), int(raw[1])
    lg = np.fromfile(out, dtype=np.float32, count=n * v, offset=8 + 4 * n).reshape(n, v)
    return lg


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gwenedeg", default=os.path.join(ROOT, "gwenedeg"))
    ap.add_argument("--generic", default=os.path.join(ROOT, "gwenedeg-generic"))
    ap.add_argument("--tiny", default="/var/tmp/inkedeg-ref-hf/tiny-out")
    ap.add_argument("--work", default="/var/tmp/inkedeg-ink-fwd")
    ap.add_argument("--np", default=None, help="np_forward.py's dump directory (regenerated here if absent)")
    a = ap.parse_args()
    model = os.path.join(a.tiny, "tiny.gguf")
    if not os.path.exists(model):
        print(f"ink_fwd_check: SKIP ({model} not found; tests/ink_ref/make_tiny.sh)")
        return 0
    os.makedirs(a.work, exist_ok=True)
    ids, R = ids_of(a.tiny)
    npos, VU = R["logits"].shape
    ok = True
    fails = []

    def check(cond, what):
        nonlocal ok
        print(("ok   " if cond else "FAIL ") + what)
        if not cond:
            ok = False
            fails.append(what)

    # ---- the numpy reference (np_forward.py's per-application dumps; regenerated if absent)
    npd = a.np or os.path.join(a.work, "np")
    if not os.path.exists(os.path.join(npd, "app00", "out.npy")):
        run([sys.executable, "-I", os.path.join(HERE, "ink_ref", "np_forward.py"), model, os.path.join(a.work, "np-out"),
             "--ids", ids, "--dump", npd], 2,
            {"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
    # (its logits: with the dumps in one run, else a separate np_forward run into np-out)
    nlogp = os.path.join(a.work, "np-out", "logits.npy")
    if not os.path.exists(nlogp):
        run([sys.executable, "-I", os.path.join(HERE, "ink_ref", "np_forward.py"), model, os.path.join(a.work, "np-out"),
             "--ids", ids], 2, {"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
    nlog = np.load(nlogp)
    napps = len([d for d in os.listdir(npd) if d.startswith("app")])

    # ---- 1. the paths' bit identity (decode rows, the small batch, prefill chunks; 1 and 4 threads; generic)
    paths = []
    for b in (1, 7, 64):
        for th in (1, 4):
            p = os.path.join(a.work, f"logits-b{b}-t{th}.bin")
            engine(a.gwenedeg, model, ids, b, p, th)
            paths.append(p)
    base = sha(paths[0])
    check(all(sha(p) == base for p in paths), f"logits bit-identical over -b 1/7/64 and 1/4 threads ({base[:16]})")
    if os.path.exists(a.generic):
        p = os.path.join(a.work, "logits-generic.bin")
        engine(a.generic, model, ids, 7, p, 2)
        check(sha(p) == base, "the generic build's logits identical to the AVX-512 build's")

    # ---- 2. per application: the C dump vs np_forward (every application's rows)
    dump = os.path.join(a.work, "dump")
    for f in os.listdir(a.work):
        if f.startswith("dump.app"):
            os.unlink(os.path.join(a.work, f))
    engine(a.gwenedeg, model, ids, 64, os.path.join(a.work, "logits-b64-t1.bin"), 2, {"GWENEDEG_INK_DUMP": dump})
    worst = (1.0, None)
    for app in range(napps):
        c = np.fromfile(f"{dump}.app{app:02d}", dtype=np.float32).reshape(npos, 128)
        r = np.load(os.path.join(npd, f"app{app:02d}", "out.npy")).astype(np.float32)
        m = float(cos(c, r).min())
        if m < worst[0]:
            worst = (m, app)
        check(m >= COS_APP, f"app {app:2d}: cos {m:.7f} >= {COS_APP}")
    print(f"worst application: {worst[1]} at cos {worst[0]:.7f}")

    # ---- 3. the logits vs np_forward on the same file (fp32 KV: no cache rounding on top)
    raw = np.fromfile(paths[0], dtype=np.int32, count=2)
    n, v = int(raw[0]), int(raw[1])
    lg = np.fromfile(paths[0], dtype=np.float32, count=n * v, offset=8 + 4 * n).reshape(n, v)[:, :VU]
    if nlog is not None:
        c = cos(lg, nlog)
        top1 = (lg.argmax(-1) == nlog.argmax(-1)).sum()
        check(float(c.min()) >= COS_LOG, f"logits: cos min {c.min():.7f} >= {COS_LOG}, top-1 {top1}/{npos}")
        check(top1 / npos >= TOPK_FRAC, f"logits: top-1 {top1}/{npos} >= {TOPK_FRAC}")
        # the unpadded rows: the engine writes the softcapped logits of the first vocab_size_unpadded (512 here), the
        # rows past it -inf (never sampled); np_forward drops them
        check(np.all(np.isfinite(lg)), "every logit of the unpadded vocabulary is finite")

    # ---- 4. the other tiny files load and run (Q8_0 / BF16 weights: the same row definition, different roundings)
    for f in ("tiny_q8.gguf", "tiny_bf16.gguf"):
        p = os.path.join(a.tiny, f)
        if not os.path.exists(p):
            continue
        o1 = os.path.join(a.work, f + "-b1.bin")
        o7 = os.path.join(a.work, f + "-b7.bin")
        engine(a.gwenedeg, p, ids, 1, o1, 2)
        engine(a.gwenedeg, p, ids, 7, o7, 2)
        check(sha(o1) == sha(o7), f"{f}: -b 1 and -b 7 identical")

    print(f"ink_fwd_check: {'PASS' if ok else 'FAIL (' + '; '.join(fails) + ')'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
